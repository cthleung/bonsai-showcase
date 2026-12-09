"""Check the rules file: each kind of rule, the order rule, the bad lines and the fingerprint."""
from __future__ import annotations

import re
import unicodedata

import pytest

from common import config
from ingest import visibility
from ingest.spec import HOST, Person
from tests.ingest.conftest import make_item

HOST_ROWS = [
    ("creative host example.test", {"host": "example.test"}, "creative"),
    ("creative host example.test", {"host": "Example.TEST"}, "creative"),
    ("creative host Example.TEST", {"host": "example.test"}, "creative"),
    ("creative host example.test", {"host": "a.example.test"}, "private"),
    ("creative host example.test", {}, "private"),
    ("creative host *.example.test", {"host": "example.test"}, "creative"),
    ("creative host *.example.test", {"host": "a.example.test"}, "creative"),
    ("creative host *.example.test", {"host": "a.b.example.test"}, "creative"),
    ("creative host *.example.test", {"host": "badexample.test"}, "private"),
    ("creative host *.example.test", {"host": "example.test.evil.test"}, "private"),
    ("creative host *.example.test", {"host": ""}, "private"),
]
# A host is cleaned the same way on both sides, and a host that isn't a host name matches nothing.
CLEANED_HOST_ROWS = [
    ("public host *.example.test", {"host": "evil.test\\.example.test"}, "private"),
    ("public host *.example.test", {"host": "evil.test/.example.test"}, "private"),
    ("public host *.example.test", {"host": "evil.test:80.example.test"}, "private"),
    ("public host *.example.test", {"host": "evil.test#.example.test"}, "private"),
    ("public host *.example.test", {"host": "evil.test@x.example.test"}, "private"),
    ("public host *.example.test", {"host": " a.example.test"}, "private"),
    ("public host *.example.test", {"host": "a.example.test "}, "private"),
    ("public host *.example.test", {"host": "a.example.test\n"}, "private"),
    ("public host example.test", {"host": "https://example.test"}, "private"),
    ("public host *.example.test", {"host": "a.example.test"}, "public"),
    ("public host *.example.test", {"host": "a.example.test."}, "public"),
    ("public host *.example.test", {"host": "A.Example.TEST:443"}, "public"),
    ("public host example.test", {"host": "example.test.:8080"}, "public"),
    ("public host example.test:443", {"host": "example.test"}, "public"),
    ("public host Example.Test.", {"host": "example.test"}, "public"),
    ("public host bücher.test", {"host": "xn--bcher-kva.test"}, "public"),
    ("public host xn--bcher-kva.test", {"host": "bücher.test"}, "public"),
    ("public host *.bücher.test", {"host": "a.xn--bcher-kva.test"}, "public"),
    ("public host example.test", {"host": "example.test.."}, "private"),
    ("public host example.test", {"host": "example.test:"}, "private"),
    # Python's IDNA codec folds these, and browsers don't, so a host holding one matches nothing.
    ("public host *.strasse.test", {"host": "evil.straße.test"}, "private"),
    ("public host *.strasse.test", {"host": "evil.strasse.test"}, "public"),
    ("public host *.strasse.test", {"host": "evil.xn--strae-oqa.test"}, "private"),
    ("public host *.xn--strae-oqa.test", {"host": "evil.xn--strae-oqa.test"}, "public"),
    ("public host *.sigma.test", {"host": "ς.sigma.test"}, "private"),
    ("public host *.test", {"host": "a\N{ZERO WIDTH JOINER}b.test"}, "private"),
    ("public host *.test", {"host": "a\N{ZERO WIDTH NON-JOINER}b.test"}, "private"),
]
EXCEPTION_ROWS = [
    ("public source made_up\nprivate host *.secret.test", {"host": "a.secret.test."}, "private"),
    ("public source made_up\nprivate host secret.test", {"host": "secret.test:443"}, "private"),
    ("public source made_up\nprivate host bücher.test", {"host": "xn--bcher-kva.test"},
     "private"),
    ("public source made_up\nprivate host *.secret.test", {"host": "a.example.test"}, "public"),
]
KEY_ROWS = [
    ("creative key notes/*", "notes/a", "creative"),
    ("creative key notes/*", "notes/private/diary", "private"),
    ("creative key notes/**", "notes/private/diary", "creative"),
    ("creative key notes/**", "notes/a", "creative"),
    ("creative key **/diary", "notes/private/diary", "creative"),
    ("creative key **/diary", "diary", "creative"),
    ("creative key **/diary", "a/diary", "creative"),
    ("creative key **/diary", "xdiary", "private"),
    ("creative key notes/**/secret.txt", "notes/secret.txt", "creative"),
    ("creative key notes/**/secret.txt", "notes/a/secret.txt", "creative"),
    ("creative key notes/**/secret.txt", "notes/a/b/secret.txt", "creative"),
    ("creative key notes/**/secret.txt", "notes/xsecret.txt", "private"),
    ("creative key notes/**/secret.txt", "other/secret.txt", "private"),
    ("creative key a/**/b", "a/b", "creative"),
    ("creative key a/**/b", "a//b", "creative"),
    ("creative key a/**/b", "ab", "private"),
    ("creative key **/**/x", "x", "creative"),
    ("creative key a**/b", "a/b", "creative"),
    ("creative key a**/b", "axy/b", "creative"),
    ("creative key a**/b", "b", "private"),
    ("creative key a**/b", "ab", "private"),
    ("creative key **x", "a/x", "creative"),
    ("creative key notes/**", "notes", "private"),
    ("creative key notes/*.txt", "notes/a.txt", "creative"),
    ("creative key notes/*.txt", "notes/a/b.txt", "private"),
    ("creative key notes/a*", "notes/a", "creative"),
    ("creative key *", "a", "creative"),
    ("creative key *", "a/b", "private"),
    ("creative key files/[Draft] plan.txt", "files/[Draft] plan.txt", "creative"),
    ("creative key files/[Draft] plan.txt", "files/D plan.txt", "private"),
    ("creative key notes/?.txt", "notes/a.txt", "private"),
    ("creative key notes/?.txt", "notes/?.txt", "creative"),
    ("creative key a.b", "aXb", "private"),
    ("creative key a.b", "a.b", "creative"),
    ("creative key (a|b)", "a", "private"),
    ("creative key (a|b)", "(a|b)", "creative"),
    ("creative key a+b", "a+b", "creative"),
    ("creative key notes/a", "NOTES/A", "private"),
    ("creative key notes/a b", "notes/a b", "creative"),
    ("creative key a\\b", "a\\b", "creative"),
]
HANDLE_ROWS = [
    ("public handle +82 10-0000-0000", "+821000000000", "public"),
    ("public handle +821000000000", "+821000000000", "public"),
    ("public handle Me@Bücher.TEST", "me@xn--bcher-kva.test", "public"),
    ("public handle me@xn--bcher-kva.test", "me@xn--bcher-kva.test", "public"),
    ("public handle Some Name", "Some Name", "public"),
    ("public handle Some Name", "some name", "private"),
    ("public handle @SomeUser", "@SomeUser", "public"),
    ("public handle @SomeUser", "@someuser", "private"),
    ("public handle O'Brien@Example.TEST", "o'brien@example.test", "public"),
]
ITEM_ROWS = [
    ("creative source made_up", {}, "creative"),
    ("creative source forum", {}, "private"),
    ("career account personal", {"account": "personal"}, "career"),
    ("career account personal", {"account": "work"}, "private"),
    ("career account personal", {}, "private"),
    ("creative thread th_abc", {"thread": "th_abc"}, "creative"),
    ("creative thread th_abc", {"thread": "th_abcd"}, "private"),
    ("public handle me@example.test", {"author": "me@example.test"}, "public"),
    ("public handle ME@Example.TEST", {"author": "me@example.test"}, "public"),
    ("public handle me@example.test", {"people": (Person("me@example.test", "cc"),)}, "public"),
    ("public handle me@example.test", {"author": "other@example.test"}, "private"),
    ("public handle me@example.test", {}, "private"),
    ("public handle Some Name", {"author": "Some Name"}, "public"),
    ("public handle some name", {"author": "Some Name"}, "private"),
    ("creative key notes/*", {"item_key": "notes/a"}, "creative"),
    ("creative key notes/*", {"item_key": "other/a"}, "private"),
    ("creative key notes/a", {"item_key": "Notes/a"}, "private"),
    ("creative key notes/café", {"item_key": unicodedata.normalize("NFD", "notes/café")},
     "creative"),
    ("creative thread café", {"thread": unicodedata.normalize("NFD", "café")}, "creative"),
    (unicodedata.normalize("NFD", "creative key notes/café"), {"item_key": "notes/café"},
     "creative"),
    (unicodedata.normalize("NFD", "creative thread café"), {"thread": "café"}, "creative"),
]
ORDER_ROWS = [
    ("creative source made_up\nprivate thread th_abc", {"thread": "th_abc"}, "private"),
    ("creative source made_up\nprivate thread th_abc", {"thread": "th_other"}, "creative"),
    ("private thread th_abc\ncreative source made_up", {"thread": "th_abc"}, "creative"),
    ("creative source made_up\ncareer source made_up\npublic source made_up", {}, "public"),
    ("", {}, "private"),
    ("# only a comment\n\n   \n", {}, "private"),
]
BAD_ROWS = [
    ("zzword source forum", 1),
    ("excluded source forum", 1),
    ("creative zzwhat forum", 1),
    ("creative excluded zzpattern", 1),
    ("creative source", 1),
    ("creative", 1),
    ("# fine\n\ncreative host a*b.test", 3),
    ("creative host *.", 1),
    ("creative host *zzpattern.test", 1),
    ("creative host a.*.zzpattern.test", 1),
    ("creative source made_up\r\nzzword thread t1", 2),
    ("creative host https://zzsecret.test", 1),
    ("creative host zzsecret.test/", 1),
    ("creative host zzsecret.test/path", 1),
    ("creative host zz secret.test", 1),
    ("creative host *.zzsecret.test/", 1),
    ("creative host zzsecret.test..", 1),
    ("creative host zzstraße.test", 1),
    ("creative host *.zzς.test", 1),
    ("creative host zz\N{ZERO WIDTH JOINER}secret.test", 1),
    ("private handle 010-0000-0000", 1),
    ("private handle (02) 0000 0000", 1),
    ("private handle zzme@straße.test", 1),
    ("creative thread zzabc # the secret one", 1),
    ("creative thread zzabc\t# a note", 1),
    ("creative key notes/zz # old", 1),
    ("creative source zz_Made_Up", 1),
    ("creative source zz-made-up", 1),
    ("creative account zzPersonal", 1),
    ("creative account zz_account", 1),
    ("creative handle +82 (0)10 zz0000", 1),
    ("creative handle +82.10", 1),
    ("creative handle Riley <zzme@example.test>", 1),
    ("creative handle zzme@example.test.", 1),
    ("creative handle 'zzme@example.test'", 1),
    ("creative handle zzme@exa mple.test", 1),
    ("creative handle Team @Home", 1),
    ("creative handle a@b@zz.test", 1),
    ("creative source made_up\u2028zzword thread t1", 2),
    ("creative source made_up\x85zzword thread t1", 2),
    ("creative source made_up\x0czzword thread t1", 2),
    ("creative source made_up\n\nzzword thread t1 \u2029", 3),
]
FIXED_REASONS = (
    "doesn't start with a visibility",
    "doesn't say what to look at",
    "has no pattern",
    "has a host pattern that isn't a host or *. and a host",
    "has a # after a space, and a comment goes on a line of its own",
    "has a source pattern that isn't a source's name",
    "has an account pattern that isn't an account's name",
    "has a handle pattern that isn't an address, a + and digits, or a plain name",
)


def pick(text: str, source: str = "made_up", **changes) -> str:
    """Return the visibility the rules in the text give to a made-up item with the changes."""
    extra = {HOST: changes.pop("host")} if "host" in changes else {}
    item = make_item(**{**changes, "extra": extra})
    return visibility.pick_visibility(visibility.parse_rules(text), source, item)


@pytest.mark.parametrize(("text", "changes", "expected"), HOST_ROWS)
def test_a_host_rule_is_exact_or_takes_the_domain_and_every_subdomain(text, changes, expected):
    """Check the exact host rule and the three cases of the `*.` rule."""
    assert pick(text, **changes) == expected


@pytest.mark.parametrize(("text", "changes", "expected"), CLEANED_HOST_ROWS + EXCEPTION_ROWS)
def test_a_host_is_cleaned_on_both_sides_and_an_odd_one_matches_nothing(text, changes, expected):
    """Check the port, the trailing dot, the case, IDNA and the hosts that aren't host names."""
    assert pick(text, **changes) == expected


@pytest.mark.parametrize(("text", "key", "expected"), KEY_ROWS)
def test_a_key_pattern_has_its_own_wildcards_and_every_other_character_is_itself(
        text, key, expected):
    """Check `*` stays in one path part, `**` crosses `/` and `[`, `?` and the like are literal."""
    assert pick(text, item_key=key) == expected


@pytest.mark.parametrize(("text", "handle", "expected"), HANDLE_ROWS)
def test_a_handle_pattern_is_in_stored_form_for_an_address_or_a_number_and_exact_otherwise(
        text, handle, expected):
    """Check addresses and numbers are cleaned like accounts.json, and names keep their case."""
    assert pick(text, author=handle) == expected


def test_a_pattern_is_stored_in_the_form_it_is_matched_in():
    """Check the parsed rule for a host, an address and a number, which the fingerprint covers."""
    rules = visibility.parse_rules(
        "creative host *.Bücher.TEST:443\ncreative handle Me@Bücher.TEST\n"
        "creative handle +82 10-0000-0000\ncreative handle Some Name")
    assert [rule.pattern for rule in rules.rules] == [
        "*.xn--bcher-kva.test", "me@xn--bcher-kva.test", "+821000000000", "Some Name"]


def test_two_spellings_of_one_rule_have_one_fingerprint():
    """Check that rewriting a host or an address in another form re-tags nothing."""
    plain = visibility.parse_rules("creative host *.example.test\ncreative handle me@example.test")
    messy = visibility.parse_rules(
        "creative host *.EXAMPLE.test.\ncreative handle  ME@Example.test")
    assert messy.fingerprint == plain.fingerprint


def test_a_hash_at_the_start_of_a_pattern_is_part_of_the_pattern():
    """Check that only a `#` after whitespace is taken for a comment, so `#general` can be named."""
    assert pick("creative thread #general", thread="#general") == "creative"


def test_a_line_separator_inside_the_file_ends_a_line_like_a_newline_does():
    """Check that U+2028, NEL, form feed and the paragraph separator can't join two rules."""
    for separator in ("\u2028", "\x85", "\x0c", "\u2029", "\x0b", "\x1c"):
        rules = visibility.parse_rules(f"creative source made_up{separator}career thread t1")
        assert rules.rules == (visibility.Rule("creative", "source", "made_up"),
                               visibility.Rule("career", "thread", "t1"))


@pytest.mark.parametrize(("text", "changes", "expected"), ITEM_ROWS)
def test_each_kind_of_rule_matches_and_misses(text, changes, expected):
    """Check source, account, handle, thread and key rules, each matching and not matching."""
    assert pick(text, **changes) == expected


@pytest.mark.parametrize(("text", "changes", "expected"), ORDER_ROWS)
def test_the_last_matching_line_wins_and_no_match_is_private(text, changes, expected):
    """Check last-match-wins, an exception after a broad rule and no match at all."""
    assert pick(text, **changes) == expected


def test_a_host_that_isnt_text_matches_nothing():
    """Check that a source's odd `host` value can't break the match or match a rule."""
    item = make_item(extra={HOST: 5})
    rules = visibility.parse_rules("creative host *.example.test")
    assert visibility.pick_visibility(rules, "made_up", item) == "private"


def test_every_visibility_word_in_the_config_can_start_a_rule():
    """Check that each visibility in common.config can be given, so a new one needs no edit here."""
    for word in config.VISIBILITIES:
        assert pick(f"{word} source made_up") == word


@pytest.mark.parametrize("text", [
    "creative source made_up\n",
    "\ufeffcreative source made_up",
    "creative\tsource\tmade_up",
    "creative \t  source   made_up\t\t",
    "creative source made_up\r\n",
    "# note\r\n\r\ncreative source made_up\r\n",
    "creative source made_up\r",
    "   creative source made_up",
])
def test_a_bom_tabs_crlf_and_ragged_spacing_all_read_the_same_rule(text):
    """Check that the file's layout doesn't change what a rule says."""
    assert visibility.parse_rules(text).rules == (visibility.Rule("creative", "source", "made_up"),)


def test_a_pattern_is_the_rest_of_the_line_trimmed():
    """Check that a pattern with a space in it stays whole and its edges are trimmed."""
    rules = visibility.parse_rules("creative thread  two words here \t")
    assert rules.rules[0].pattern == "two words here"


def test_a_file_with_a_bom_loads_from_the_store_folder(ingest_settings):
    """Check load_rules on a UTF-8 file with a BOM and CRLF ends, written as bytes."""
    ingest_settings.store_dir.mkdir(parents=True)
    path = ingest_settings.store_dir / "visibility.txt"
    path.write_bytes("\ufeff# note\r\ncareer source code_activity\r\n".encode("utf-8"))
    rules = visibility.load_rules(ingest_settings)
    assert rules.rules == (visibility.Rule("career", "source", "code_activity"),)


def test_a_missing_or_empty_file_gives_no_rules(ingest_settings):
    """Check that no file and an empty file mean the same thing."""
    assert visibility.load_rules(ingest_settings) == visibility.Rules()
    ingest_settings.store_dir.mkdir(parents=True)
    (ingest_settings.store_dir / "visibility.txt").write_bytes(b"")
    assert visibility.load_rules(ingest_settings) == visibility.Rules()


def test_a_file_that_isnt_utf8_raises_in_fixed_words(ingest_settings):
    """Check that bytes that aren't UTF-8 give a ConfigError with no chain and no text in it."""
    ingest_settings.store_dir.mkdir(parents=True)
    (ingest_settings.store_dir / "visibility.txt").write_bytes(
        b"creative source \xff\xfe\xfdzzword")
    with pytest.raises(config.ConfigError) as raised:
        visibility.load_rules(ingest_settings)
    assert raised.value.__context__ is None and "zzword" not in str(raised.value)


def test_a_file_that_cant_be_opened_raises_in_fixed_words(ingest_settings):
    """Check that a read error, not only a decode error, is a ConfigError with no chain or path."""
    (ingest_settings.store_dir / "visibility.txt").mkdir(parents=True)
    with pytest.raises(config.ConfigError) as raised:
        visibility.load_rules(ingest_settings)
    assert str(raised.value) == "visibility.txt can't be read as UTF-8 text"
    assert raised.value.__context__ is None


@pytest.mark.parametrize(("text", "number"), BAD_ROWS)
def test_a_bad_line_raises_with_its_number_and_never_its_text(text, number):
    """Check each kind of bad line: the number and the file's name are there, the text isn't."""
    with pytest.raises(config.ConfigError) as raised:
        visibility.parse_rules(text)
    fixed = "|".join(re.escape(words) for words in FIXED_REASONS)
    assert re.fullmatch(rf"visibility\.txt line {number} ({fixed})", str(raised.value))
    assert raised.value.__context__ is None


def test_the_names_the_rules_file_is_read_by_are_pinned():
    """Pin the file's name and the six things a rule can look at."""
    assert visibility.FILE_NAME == "visibility.txt"
    assert visibility.WHATS == ("source", "account", "host", "handle", "thread", "key")
    assert HOST == "host"


def test_the_fingerprint_is_sixteen_hex_digits_and_pinned_for_no_rules_and_one_rule():
    """Pin the fingerprint, since it's saved in the store and a change re-tags every item."""
    assert visibility.Rules().fingerprint == "4f53cda18c2baa0c"
    one = visibility.parse_rules("creative source made_up").fingerprint
    assert len(one) == 16 and one.strip("0123456789abcdef") == ""
    assert one == visibility.Rules((visibility.Rule("creative", "source", "made_up"),)).fingerprint


def test_the_fingerprint_ignores_comments_spacing_and_line_ends():
    """Check that only the parsed rules count, so touching the file's layout re-tags nothing."""
    plain = visibility.parse_rules("creative source made_up\nprivate thread t1").fingerprint
    messy = visibility.parse_rules(
        "\ufeff# top\r\n\r\ncreative\tsource   made_up  \r\n  # middle\r\nprivate thread t1\r\n")
    assert messy.fingerprint == plain


@pytest.mark.parametrize("other", [
    "private thread t1\ncreative source made_up",
    "creative source made_up\nprivate thread t2",
    "career source made_up\nprivate thread t1",
    "creative source made_up",
    "creative source made_up\nprivate thread t1\nprivate thread t1",
    "creative account made-up\nprivate thread t1",
    "creative thread made_up\nprivate thread t1",
])
def test_the_fingerprint_changes_with_order_and_with_any_part_of_a_rule(other):
    """Check that reordering, editing, dropping or adding a rule gives another fingerprint."""
    plain = visibility.parse_rules("creative source made_up\nprivate thread t1").fingerprint
    assert visibility.parse_rules(other).fingerprint != plain
