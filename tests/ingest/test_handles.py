"""Check each kind of handle's stored form, and the rows that say which handles are the user's."""
from __future__ import annotations

import dataclasses
import unicodedata

import pytest

from ingest import handles
from ingest.handles import KIND_EMAIL, KIND_NAME
from ingest.settings import Account
from ingest.spec import ItemError
from tests.ingest.conftest import read_row

EMAIL_ROWS = [
    ("me@example.test", "me@example.test"),
    ("  Me@Example.TEST \n", "me@example.test"),
    ("first.last+tag@example.test", "first.last+tag@example.test"),
    ("firstlast@example.test", "firstlast@example.test"),
    (unicodedata.normalize("NFD", "café@example.test"), "café@example.test"),
    ("me@Bücher.Example", "me@xn--bcher-kva.example"),
    ("me@xn--bcher-kva.example", "me@xn--bcher-kva.example"),
    ("straße@example.test", "straße@example.test"),
]
NAME_ROWS = [
    ("  Some Name ", "Some Name"),
    ("SOME name", "SOME name"),
    (unicodedata.normalize("NFD", "José"), "José"),
]
BAD_ROWS = [
    (KIND_EMAIL, "   "),
    (KIND_EMAIL, "Riley Zzname <someone@example.test>"),
    (KIND_EMAIL, "mailto:someone@example.test"),
    (KIND_EMAIL, '"someone@example.test"'),
    (KIND_EMAIL, "someone@example.test."),
    (KIND_EMAIL, "some@one@example.test"),
    (KIND_EMAIL, "someone@my domain.zzz"),
    (KIND_EMAIL, "someone@example.test\u200b"),
    (KIND_EMAIL, "notanaddress"),
    (KIND_EMAIL, "me@straße.test"),
    (KIND_EMAIL, "me@ς.test"),
    (KIND_NAME, ""),
    ("username", "someone"),
]
USER_ACCOUNTS = [
    Account("personal", {"mail": ("me@example.test", "alt@example.test"), "games": ("someone",)}),
    Account("work", {"mail": ("job@example.test",)}),
]


@pytest.mark.parametrize(("given", "stored"), EMAIL_ROWS)
def test_an_email_is_trimmed_nfc_and_lower_case_with_the_domain_in_idna_form(given, stored):
    """Pin the stored form of an email address, since that form is written to the table."""
    assert handles.make_stored_handle(given, KIND_EMAIL) == stored


def test_two_addresses_that_differ_in_dots_or_tags_stay_two_handles():
    """Check that the dot and `+tag` folding some mail providers do is never applied."""
    forms = {handles.make_stored_handle(text, KIND_EMAIL)
             for text in ("a.b@example.test", "ab@example.test", "ab+x@example.test")}
    assert len(forms) == 3


def test_the_local_part_is_lower_cased_not_case_folded():
    """Pin lower() over casefold(), which would turn `ß` into `ss` and make two people one."""
    plain = handles.make_stored_handle("strasse@example.test", KIND_EMAIL)
    assert handles.make_stored_handle("Straße@Example.test", KIND_EMAIL) != plain


def test_the_unicode_and_punycode_spellings_of_one_domain_are_one_handle():
    """Check that one person written two ways meets in one stored form."""
    unicode_form = handles.make_stored_handle("me@Bücher.example", KIND_EMAIL)
    assert unicode_form == handles.make_stored_handle("ME@xn--bcher-kva.example", KIND_EMAIL)


@pytest.mark.parametrize(("given", "stored"), NAME_ROWS)
def test_a_name_is_trimmed_and_nfc_with_its_case_kept(given, stored):
    """Pin the stored form of a name."""
    assert handles.make_stored_handle(given, KIND_NAME) == stored


@pytest.mark.parametrize(("kind", "given"), BAD_ROWS)
def test_a_handle_that_cant_be_stored_raises_without_quoting_it(kind, given):
    """Check each failure, and that the error has no chain and none of the handle's words."""
    with pytest.raises(ItemError) as raised:
        handles.make_stored_handle(given, kind)
    error = raised.value
    assert error.__cause__ is None and error.__context__ is None
    assert all(piece not in str(error) for piece in given.split() if len(piece) >= 4)
    assert "someone" not in str(error)


def test_the_kind_names_and_stored_words_are_pinned():
    """Pin the kind names and the words the table stores, since renaming one breaks stored rows."""
    assert (handles.KIND_EMAIL, handles.KIND_NAME, handles.KIND_PHONE) == (
        "email", "name", "phone")
    assert handles.KINDS == ("email", "name", "phone")
    assert (handles.WHO_USER, handles.SET_BY_USER, handles.SET_BY_SCRIPT) == (
        "user", "user", "script")


@pytest.fixture
def mine(ingest_settings):
    """Return settings read from an accounts.json that is there and holds two made-up accounts."""
    return dataclasses.replace(ingest_settings, accounts=tuple(USER_ACCOUNTS),
                               has_accounts_file=True)


def rows_of(store) -> list[tuple]:
    """Return every row of the handles table as (source, handle, who, set_by, label)."""
    found = store.connection.execute(
        "SELECT source, handle, who, set_by, label FROM handles ORDER BY source, handle")
    return [tuple(row) for row in found.fetchall()]


def test_every_handle_in_accounts_is_written_as_the_users_and_a_second_run_changes_nothing(
        store, mine):
    """Check the first write adds a row per handle and the second moves nothing."""
    assert handles.write_user_handles(store, mine) == 4
    row = read_row(store, "handles", source="mail", handle="alt@example.test")
    assert (row["who"], row["set_by"], row["label"]) == ("user", "user", "")
    assert handles.write_user_handles(store, mine) == 0
    assert store.connection.execute("SELECT COUNT(*) FROM handles").fetchone()[0] == 4


def test_a_handle_in_two_accounts_is_written_once(store, mine):
    """Check that the same handle under two accounts makes one row."""
    twice = dataclasses.replace(mine, accounts=(*mine.accounts, Account(
        "spare", {"mail": ("me@example.test",)})))
    assert handles.write_user_handles(store, twice) == 4


def test_the_pairs_listed_from_accounts_have_no_repeats_and_keep_the_files_order(mine):
    """Check list_user_handles on its own, so the dedupe is pinned apart from the write."""
    twice = dataclasses.replace(mine, accounts=(*mine.accounts, Account(
        "spare", {"mail": ("me@example.test", "last@example.test")})))
    assert handles.list_user_handles(twice) == [
        ("mail", "me@example.test"), ("mail", "alt@example.test"), ("games", "someone"),
        ("mail", "job@example.test"), ("mail", "last@example.test")]


def test_a_handle_taken_out_of_accounts_stops_being_the_users_and_counts_in_the_result(store, mine):
    """Check a typo fixed in the file: the stranger's row goes back to a script, label kept."""
    typo = dataclasses.replace(mine, accounts=(Account("personal", {
        "mail": ("typo@example.test", "me@example.test")}),))
    handles.write_script_handle(store, "mail", "me@example.test", "Me Myself")
    handles.write_script_handle(store, "mail", "typo@example.test", "Typo Name")
    handles.write_user_handles(store, typo)
    fixed = dataclasses.replace(mine, accounts=(Account("personal", {
        "mail": ("me@example.test",)}),))
    assert handles.write_user_handles(store, fixed) == 1
    assert rows_of(store) == [("mail", "me@example.test", "user", "user", "Me Myself"),
                              ("mail", "typo@example.test", "", "script", "Typo Name")]
    assert handles.write_user_handles(store, fixed) == 0


def test_a_failure_while_giving_back_a_row_undoes_the_rows_written_with_it(
        store, mine, monkeypatch):
    """Check that the new rows and the given-back ones commit together or not at all."""
    def failing(*_):
        """Stand in for the release step and raise."""
        raise RuntimeError("made-up failure")
    monkeypatch.setattr(handles, "release_dropped_handles", failing)
    with pytest.raises(RuntimeError, match="made-up failure"):
        handles.write_user_handles(store, mine)
    assert rows_of(store) == []


def test_a_script_can_label_a_handle_that_was_taken_out_of_accounts(store, mine):
    """Check the stranger's row accepts a script's label once it's no longer the user's."""
    handles.write_user_handles(store, mine)
    handles.write_user_handles(store, dataclasses.replace(mine, accounts=()))
    handles.write_script_handle(store, "mail", "me@example.test", "A Stranger")
    info = handles.read_handle(store, "mail", "me@example.test")
    assert (info.who, info.label) == ("", "A Stranger")


def test_a_missing_accounts_file_gives_none_of_the_users_rows_back(store, mine):
    """Check that no file says nothing about whose handles these are, so each row stays theirs."""
    handles.write_user_handles(store, mine)
    before = rows_of(store)
    missing = dataclasses.replace(mine, accounts=(), has_accounts_file=False)
    assert handles.write_user_handles(store, missing) == 0
    assert rows_of(store) == before


def test_an_empty_accounts_file_gives_every_one_of_the_users_rows_back(store, mine):
    """Check that a file that is there and lists nothing does release them, label kept."""
    handles.write_script_handle(store, "mail", "me@example.test", "Me Myself")
    handles.write_user_handles(store, mine)
    empty = dataclasses.replace(mine, accounts=(), has_accounts_file=True)
    assert handles.write_user_handles(store, empty) == 4
    assert ("mail", "me@example.test", "", "script", "Me Myself") in rows_of(store)
    assert {row[2:4] for row in rows_of(store)} == {("", "script")}


def test_a_row_set_to_a_persons_name_or_set_by_a_script_stays_when_the_handle_is_unlisted(
        store, mine):
    """Check that a release needs both `who` and `set_by` to say the user, never one of them."""
    handles.write_user_handles(store, mine)
    store.connection.execute(
        "UPDATE handles SET who = 'Some Person' WHERE handle = 'alt@example.test'")
    store.connection.execute(
        "UPDATE handles SET set_by = 'script' WHERE handle = 'job@example.test'")
    bare = dataclasses.replace(mine, accounts=(Account("personal", {
        "mail": ("me@example.test",)}),))
    handles.write_user_handles(store, bare)
    kept = {row[1]: row[2:4] for row in rows_of(store)}
    assert kept["alt@example.test"] == ("Some Person", "user")
    assert kept["job@example.test"] == ("user", "script")
    assert kept["someone"] == ("", "script") and kept["me@example.test"] == ("user", "user")


def test_a_handle_put_back_in_accounts_is_the_users_again(store, mine):
    """Check that taking a handle out and putting it back makes it the user's, as a new run says."""
    handles.write_user_handles(store, mine)
    gone = dataclasses.replace(mine, accounts=(mine.accounts[1],))
    assert handles.write_user_handles(store, gone) == 3
    assert handles.write_user_handles(store, mine) == 3
    assert read_row(store, "handles", handle="me@example.test")["who"] == "user"


def test_a_row_a_script_set_for_an_unlisted_handle_is_never_touched(store, mine):
    """Check that only a row the user set is released, so a script's own row stays as it is."""
    handles.write_script_handle(store, "mail", "friend@example.test", "A Friend")
    handles.write_user_handles(store, mine)
    assert read_row(store, "handles", handle="friend@example.test")["label"] == "A Friend"
    assert read_row(store, "handles", handle="friend@example.test")["set_by"] == "script"


def test_a_row_a_script_added_becomes_the_users_and_keeps_its_label(store, mine):
    """Check that a script's row for one of the user's handles is taken over, label kept."""
    handles.write_script_handle(store, "mail", "me@example.test", "Me Myself")
    assert read_row(store, "handles", handle="me@example.test")["set_by"] == "script"
    assert handles.write_user_handles(store, mine) == 4
    row = read_row(store, "handles", handle="me@example.test")
    assert (row["who"], row["set_by"], row["label"]) == ("user", "user", "Me Myself")
    assert handles.write_user_handles(store, mine) == 0


def test_a_script_never_changes_a_row_user_set(store, mine):
    """Check that a script's label and its write leave the user's row exactly as it was."""
    handles.write_user_handles(store, mine)
    handles.write_script_handle(store, "mail", "me@example.test", "A Label")
    row = read_row(store, "handles", handle="me@example.test")
    assert (row["who"], row["set_by"], row["label"]) == ("user", "user", "")


def test_a_new_label_replaces_a_scripts_old_one_and_an_empty_one_does_not(store):
    """Check the label rules on a row a script set earlier."""
    handles.write_script_handle(store, "mail", "friend@example.test", "First")
    handles.write_script_handle(store, "mail", "friend@example.test", "")
    assert handles.read_handle(store, "mail", "friend@example.test").label == "First"
    handles.write_script_handle(store, "mail", "friend@example.test", "  Second ")
    info = handles.read_handle(store, "mail", "friend@example.test")
    assert (info.who, info.label) == ("", "Second")


def test_a_label_is_stored_in_nfc(store):
    """Check that the same name in NFD and NFC is one label, not two."""
    handles.write_script_handle(store, "mail", "friend@example.test",
                                unicodedata.normalize("NFD", "José"))
    assert handles.read_handle(store, "mail", "friend@example.test").label == "José"


def test_a_handle_in_nfd_finds_the_row_written_in_nfc_in_every_function(store, mine):
    """Check that write, read and the user-handle check all put the handle in NFC first."""
    nfd = unicodedata.normalize("NFD", "José")
    handles.write_script_handle(store, "mail", nfd, "Jose")
    assert read_row(store, "handles", handle="José") is not None
    assert handles.read_handle(store, "mail", unicodedata.normalize("NFD", "José")).label == "Jose"
    theirs = dataclasses.replace(mine, accounts=(Account("personal", {"games": ("José",)}),))
    assert handles.is_user_handle(theirs, "games", nfd)


def test_the_same_handle_on_two_sources_is_two_rows(store):
    """Check that the table's key is the source and the handle together."""
    handles.write_script_handle(store, "mail", "friend@example.test", "On mail")
    handles.write_script_handle(store, "forum", "friend@example.test", "On the forum")
    assert handles.read_handle(store, "forum", "friend@example.test").label == "On the forum"
    assert handles.read_handle(store, "mail", "friend@example.test").label == "On mail"


def test_a_handle_with_no_row_reads_as_empty(store):
    """Check what reading an unknown handle gives."""
    assert handles.read_handle(store, "mail", "nobody@example.test") == handles.HandleInfo("", "")


@pytest.mark.parametrize(("source", "handle", "account", "expected"), [
    ("mail", "me@example.test", None, True),
    ("mail", "job@example.test", None, True),
    ("mail", "job@example.test", "personal", False),
    ("mail", "job@example.test", "work", True),
    ("mail", "me@example.test", "nothing", False),
    ("forum", "me@example.test", None, False),
    ("mail", "stranger@example.test", None, False),
    ("mail", "ME@example.test", None, False),
])
def test_whether_a_handle_is_the_users_for_a_source_on_one_account_or_any(
        mine, source, handle, account, expected):
    """Check the match across all accounts and on one, in stored form."""
    assert handles.is_user_handle(mine, source, handle, account) is expected


@pytest.mark.parametrize(("account", "source", "expected"), [
    ("personal", "mail", "me@example.test"),
    ("work", "mail", "job@example.test"),
    ("personal", "games", "someone"),
    ("work", "games", ""),
    ("nothing", "mail", ""),
])
def test_the_author_handle_is_the_first_one_or_empty(mine, account, source, expected):
    """Check that the first handle of an account's source is the author, and none gives ''."""
    assert handles.find_author_handle(mine, account, source) == expected
