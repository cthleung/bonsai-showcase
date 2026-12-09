"""Check how the ingest package reads its own settings, its switches and accounts.json."""
from __future__ import annotations

import unicodedata

import pytest

from common import config
from ingest import settings
from ingest.settings import load
from tests.ingest.conftest import write_accounts


def test_the_store_defaults_to_a_folder_under_the_state_folder(ingest_settings):
    """Check the default store folder and the paths worked out from it."""
    assert ingest_settings.store_dir == ingest_settings.state / "store"
    assert ingest_settings.db_path == ingest_settings.store_dir / "store.sqlite"
    assert ingest_settings.lock_path.parent == ingest_settings.store_dir
    assert ingest_settings.imports_dir("games") == ingest_settings.store_dir / "imports" / "games"
    assert ingest_settings.snapshots_dir("games").name == "games"


def test_bonsai_store_moves_the_store(tmp_path, make_settings, monkeypatch):
    """Check that BONSAI_STORE, from the environment, names the store's folder."""
    make_settings()
    monkeypatch.setenv("BONSAI_STORE", str(tmp_path / "elsewhere"))
    assert load(tmp_path / "test.env").store_dir == tmp_path / "elsewhere"


def test_a_switch_is_off_unless_it_says_1(make_settings):
    """Check that only the sources named in the settings file with a 1 are on."""
    switched = make_settings(("games",))
    assert switched.is_on("games") and not switched.is_on("media")
    assert settings.make_switch_name("chat_dms") == "BONSAI_INGEST_CHAT_DMS"


def test_a_real_environment_variable_wins_over_the_file(tmp_path, make_settings, monkeypatch):
    """Check that the environment turns a switch off and on over what the file says."""
    make_settings(("games",))
    monkeypatch.setenv("BONSAI_INGEST_GAMES", "0")
    monkeypatch.setenv("BONSAI_INGEST_MEDIA", "1")
    loaded = load(tmp_path / "test.env")
    assert not loaded.is_on("games") and loaded.is_on("media")


def test_a_switch_value_with_spaces_around_the_1_is_on(tmp_path, make_settings, monkeypatch):
    """Check that the 1 is read after the spaces around it are stripped."""
    make_settings()
    monkeypatch.setenv("BONSAI_INGEST_GAMES", " 1 ")
    assert load(tmp_path / "test.env").is_on("games")


def test_a_switch_set_to_anything_but_1_stays_off(tmp_path, make_settings):
    """Check that `true` and `yes` don't count, since going live is the user's call."""
    make_settings()
    (tmp_path / "test.env").write_text(
        f"BONSAI_VAULT={tmp_path / 'vault'}\nBONSAI_STATE={tmp_path / 'state'}\n"
        "BONSAI_INGEST_GAMES=true\nBONSAI_INGEST_MEDIA=yes\n", encoding="utf-8")
    assert not load(tmp_path / "test.env").switches_on


def test_accounts_name_their_handles_source_by_source(tmp_path, make_settings):
    """Check that accounts.json says which handles are the user's for each source."""
    built = make_settings()
    accounts = {"personal": {"handles": {"mail": [" Me@made-up.test ", "alt@made-up.test"],
                                         "calendar": ["me@made-up.test"]}},
                "my-phone": {}}
    write_accounts(built, accounts)
    loaded = load(tmp_path / "test.env")
    assert loaded.handles_of("personal", "mail") == ("me@made-up.test", "alt@made-up.test")
    assert loaded.handles_of("personal", "calendar") == ("me@made-up.test",)
    assert loaded.handles_of("personal", "games") == ()
    assert loaded.handles_of("nobody", "mail") == ()
    assert loaded.handles_of("my-phone", "mail") == ()


def test_handles_are_stored_in_nfc(tmp_path, make_settings):
    """Check that a handle written in NFD comes out in the one normal form."""
    built = make_settings()
    nfd = unicodedata.normalize("NFD", "é@made-up.test")
    write_accounts(built, {"personal": {"handles": {"mail": [nfd]}}})
    assert load(tmp_path / "test.env").handles_of("personal", "mail") == ("é@made-up.test",)


BROKEN_FILES = [
    "not json at all", "[1, 2]", '{"a": 5}', '{"a": {"handles": "x"}}',
    '{"a": {"handles": {"mail": "x@made-up.test"}}}', '{"a": {"handles": {"Mail": ["x"]}}}',
    '{"a": {"handles": {"mail": [""]}}}', '{"Personal": {}}', '{"my account": {}}',
    '{"a": {"handles": ["x@made-up.test"]}}',
]


@pytest.mark.parametrize("text", BROKEN_FILES)
def test_a_broken_accounts_file_is_refused_without_quoting_it(tmp_path, make_settings, text):
    """Fail with a fixed message that holds none of the file's text."""
    write_accounts(make_settings(), text)
    with pytest.raises(config.ConfigError) as caught:
        load(tmp_path / "test.env")
    assert "accounts.json" in str(caught.value) and "x@made-up" not in str(caught.value)


def test_a_key_the_file_does_not_know_is_an_error_that_names_it(tmp_path, make_settings):
    """Check that a typo like `handels` is named, so it can't silently leave an account bare."""
    write_accounts(make_settings(), '{"personal": {"handels": {"mail": ["x@made-up.test"]}}}')
    with pytest.raises(config.ConfigError, match="handels"):
        load(tmp_path / "test.env")


def test_an_account_name_may_hold_lower_case_letters_digits_and_hyphens(tmp_path, make_settings):
    """Check the names the design allows."""
    write_accounts(make_settings(), '{"home-archive": {}, "phone2": {}, "a1-b2": {}}')
    names = [account.name for account in load(tmp_path / "test.env").accounts]
    assert names == ["home-archive", "phone2", "a1-b2"]


STORED_FORMS = [
    ("Me@Example.TEST", "me@example.test"),
    ("me@Bücher.TEST", "me@xn--bcher-kva.test"),
    ("me@xn--bcher-kva.test", "me@xn--bcher-kva.test"),
    ("+82 10-0000-0000", "+821000000000"),
    ("+1 555 000 0000", "+15550000000"),
    ("+44 (0)20 7946 0000", "+442079460000"),
    ("+82.10.0000.0000", "+821000000000"),
    ("\N{FULLWIDTH PLUS SIGN}82 10-0000-0000", "+821000000000"),
    ("\N{HEAVY PLUS SIGN}82 10-0000-0000", "+821000000000"),
    ("(+82) 10-0000-0000", "+821000000000"), ("name+1@example.test", "name+1@example.test"),
    ("00821000000000", "00821000000000"),
    ("Profile 1", "Profile 1"),
    ("SomeUser", "SomeUser"),
    ("@SomeUser", "@SomeUser"),
    ("01000000000", "01000000000"),
    ("O'Brien@example.test", "o'brien@example.test"),
]
REFUSED_VALUES = [
    "010-0000-0000", "010 0000 0000", "(02) 0000 0000", "me@straße.test",
    "Name <me@example.test>", "<me@example.test>", "me @example.test", "me@example.test>",
    '"me@example.test"', "'me@example.test'", "me@example.test.", "a@b@example.test",
    "me@example.test\u200b", "+82 10 0000 0000 x12", "+82 10 abcd", "+", "+82 10",
    "+82‐10", "mailto:me@example.test", "82 10 0000 0000", "+1 800 FLOWERS", "+999 202 555 0100",
    "tel:+82 10 0000 0000", "TEL:+821000000000", "\N{FULLWIDTH PLUS SIGN}82 10 abcd", "+someone",
    "Mobile +82 10 0000 0000", "mobile +821000000000", "+82 2 000 00/00",
]


@pytest.mark.parametrize(("written", "stored"), STORED_FORMS)
def test_a_handle_in_the_file_gets_its_stored_form_when_it_is_read(
        tmp_path, make_settings, written, stored):
    """Check an address, a `+` number and every other kind of value, as the file is read."""
    write_accounts(make_settings(), {"personal": {"handles": {"mail": [written]}}})
    assert load(tmp_path / "test.env").handles_of("personal", "mail") == (stored,)


@pytest.mark.parametrize("written", REFUSED_VALUES)
def test_a_handle_that_cant_be_stored_is_refused_naming_the_account_and_source(
        tmp_path, make_settings, written):
    """Check the refusal is in fixed words that name the account and source, never the value."""
    write_accounts(make_settings(), {"my-phone": {"handles": {"messages": [written]}}})
    with pytest.raises(config.ConfigError) as caught:
        load(tmp_path / "test.env")
    message = str(caught.value)
    assert "my-phone" in message and "messages" in message and "accounts.json" in message
    assert all(piece not in message for piece in written.split() if len(piece) >= 4)
    assert "example" not in message and caught.value.__context__ is None


def test_settings_built_by_hand_count_as_read_from_a_file(tmp_path):
    """Pin the default, which says accounts.json was there, so hand-built settings release rows."""
    built = settings.IngestSettings(vault=tmp_path, state=tmp_path, store_dir=tmp_path)
    assert built.has_accounts_file is True


def test_a_missing_accounts_file_says_so_and_an_empty_one_does_not(tmp_path, make_settings):
    """Check `has_accounts_file`, which tells no file from a file that lists nothing."""
    ingest_settings = make_settings()
    assert load(tmp_path / "test.env").has_accounts_file is False
    write_accounts(ingest_settings, "{}")
    loaded = load(tmp_path / "test.env")
    assert (loaded.accounts, loaded.has_accounts_file) == ((), True)


def test_a_refusal_names_the_account_and_source_of_the_bad_value_not_the_good_ones(
        tmp_path, make_settings):
    """Check that the message points at the right entry when several are fine."""
    write_accounts(make_settings(), {
        "personal": {"handles": {"mail": ["me@made-up.test"]}},
        "work": {"handles": {"games": ["someone"], "mail": ["bad @made-up.test"]}}})
    with pytest.raises(config.ConfigError, match=r"account work, source mail"):
        load(tmp_path / "test.env")
