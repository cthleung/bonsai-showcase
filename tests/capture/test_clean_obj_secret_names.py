"""Check that clean_obj reads a value's own key name before it decides what to redact.

A loose credential needs its name and its value in one string (`password=hunter2hunter2`), so
`{"password": "hunter2hunter2"}` used to pass through whole. Every secret here is made up.
"""
from __future__ import annotations

import pytest

from capture import claude_code_drop, sessionnote

MADE_UP = "hunter2hunter2"
GONE = "[REDACTED:SECRET_VALUE]"
ORDINARY_VALUE = "v2.0.12345678 release"


def clean(data, secrets=None):
    """Return the cleaned data and the total of its loose redactions."""
    hits: list = []
    return sessionnote.clean_obj(data, secrets or {}, hits), sum(hits)


def test_a_value_under_a_password_key_is_redacted_and_counted():
    """Redact the value of a `password` key, and count it once."""
    assert clean({"password": MADE_UP}) == ({"password": GONE}, 1)


def test_a_value_under_an_environment_variable_name_is_redacted():
    """Redact the value of a key like EXAMPLE_KEY, nested in another dict."""
    data = {"env": {"EXAMPLE_KEY": "abc12345xyz", "HOME": "/home/someone1234"}}
    assert clean(data) == ({"env": {"EXAMPLE_KEY": GONE, "HOME": "/home/someone1234"}}, 1)


def test_the_other_names_the_loose_patterns_use_redact_too():
    """Redact under each family of name: secret, camelCase, a flag, a bare token and a password."""
    data = {"client_secret": "s3cretvalue99", "apiKey": "k3yvalue9999", "--api-key": "k3y45678901",
            "token": "abc12345xyz", "AWS_SECRET_ACCESS_KEY": "x1" * 20, "Password": MADE_UP,
            "DB_PASSWORD": MADE_UP, "GH_TOKEN": "ghp12345xyz"}
    cleaned, count = clean(data)
    assert cleaned == {name: GONE for name in data}
    assert count == len(data)


@pytest.mark.parametrize("name", ["aws_secret_access_key", "Aws_Secret_Access_Key",
                                  "AWS_SECRET_ACCESS_KEY"])
def test_the_aws_secret_key_name_redacts_in_any_case(name):
    """Redact a 40-character AWS secret under its name in lowercase, mixed case and capitals."""
    assert clean({name: "aB3" * 13 + "x"}) == ({name: GONE}, 1)


def test_a_list_of_values_under_a_credential_key_is_redacted():
    """Redact every string in a list that sits under a credential key."""
    assert clean({"password": [MADE_UP, "second99second"]}) == ({"password": [GONE, GONE]}, 2)


def test_a_value_with_several_words_under_a_credential_key_is_redacted_whole():
    """Redact the whole value, so nothing of a password with spaces is left behind."""
    assert clean({"password": f"{MADE_UP} and the rest"}) == ({"password": GONE}, 1)


PUNCTUATED = ["Pa;ss,w0rd99xx", "(fake)Pw0rd99", "hunter2 hunter2 two-words", "it's \"w0rd\" 99]}"]


@pytest.mark.parametrize("password", PUNCTUATED)
def test_a_password_with_punctuation_or_spaces_is_redacted_whole(password):
    """Redact the whole of a made-up password that has commas, brackets, quotes or spaces."""
    assert clean({"password": password}) == ({"password": GONE}, 1)


def test_a_value_already_redacted_by_value_is_not_redacted_or_counted_again():
    """Leave a value alone that a by-value scrub replaced, even when its label has a digit."""
    cleaned, count = clean({"password": "fakeR2value1234"}, {"fakeR2value1234": "R2_SECRET"})
    assert cleaned == {"password": "[REDACTED:R2_SECRET]"}
    assert count == 0


def test_a_value_redacted_by_the_loose_patterns_is_not_redacted_or_counted_again():
    """Count a name-and-value text under a credential key once, and leave no stray bracket."""
    assert clean({"token": "GH2_TOKEN=abc12345xyz"}) == ({"token": f"GH2_TOKEN={GONE}"}, 1)


def test_the_key_names_stay_as_they_are():
    """Keep every key name the same, since frontmatter and raw payload keys are stored names."""
    cleaned, _ = clean({"password": MADE_UP, "EXAMPLE_KEY": "abc12345xyz", "title": "a"})
    assert list(cleaned) == ["password", "EXAMPLE_KEY", "title"]


def test_a_key_that_holds_a_loose_pair_is_redacted_and_the_value_under_it_is_kept():
    """Redact the key's own secret and leave a digit-bearing value alone under an ordinary key."""
    cleaned, count = clean({"password=hunter2hunter2": ORDINARY_VALUE})
    assert cleaned == {"password=[REDACTED:SECRET_VALUE]": ORDINARY_VALUE}
    assert count == 1


def test_cleaning_twice_changes_nothing():
    """Return the same data and no new redactions when cleaned data is cleaned again."""
    secrets = {"fakeR2value1234": "R2_SECRET"}
    data = {"password": MADE_UP, "token": "GH2_TOKEN=abc12345xyz",
            "env": {"EXAMPLE_KEY": "abc12345xyz", "GH_TOKEN": "fakeR2value1234"}}
    once, _ = clean(data, secrets)
    assert clean(once, secrets) == (once, 0)


# --- ordinary values under ordinary names stay as they are -------------------------------------

def test_a_password_hint_keeps_its_text():
    """Keep a hint, because `password_hint` names a hint and not a password."""
    data = {"password_hint": "birthday19990101", "passwords": "rotate2026rotate"}
    assert clean(data) == (data, 0)


def test_a_token_count_keeps_its_number_or_its_digits():
    """Keep a count of tokens, whether it's stored as a number or as text."""
    data = {"token_count": 1234567890, "token_count_text": "1234567890", "token_type": "bearer0001"}
    assert clean(data) == (data, 0)


def test_a_key_named_key_in_ordinary_data_keeps_its_value():
    """Keep the value under a plain `key` name, like a shortcut or a lookup key."""
    data = {"key": "abc12345xyz", "Key": "ctrl+shift+9999", "KEY": "abc12345xyz",
            "shortcut": {"key": "F12345678"}}
    assert clean(data) == (data, 0)


def test_ordinary_names_keep_their_values():
    """Keep values with digits under names like title and path."""
    data = {"title": "Release 2.0.12345678", "path": "C:/work/run20261208/log.txt",
            "id": "t_9f8e7d6c5"}
    assert clean(data) == (data, 0)


@pytest.mark.parametrize("name", ["PWD", "pwd", "OLDPWD"])
def test_a_working_folder_keeps_its_path(name):
    """Keep the path under `PWD`, which every environment dump has, in capitals or not."""
    data = {name: "/workspace/bonsai2/src", "other": "C:/work/run2"}
    assert clean(data) == (data, 0)


@pytest.mark.parametrize("name", ["HOTKEY", "MONKEY", "TURKEY", "KEYBOARD", "PUBLIC_KEY",
                                  "SSH_PUBLIC_KEY", "PRIMARY_KEY", "PARTITION_KEY", "SORT_KEY",
                                  "OBJECT_KEY", "S3_KEY", "CACHE_KEY", "IDEMPOTENCY_KEY", "KEY"])
def test_capital_names_that_aren_t_credentials_keep_their_values(name):
    """Keep a value with a digit and 8 or more characters under a name that only ends in KEY."""
    data = {name: "row_20261208_0001"}
    assert clean(data) == (data, 0)


def test_a_credential_key_over_text_that_isnt_a_loose_value_keeps_it():
    """Keep a value with no digit, or with fewer than 8 characters, as the loose patterns do."""
    data = {"password": "correct horse battery", "secret": "abc1234"}
    assert clean(data) == (data, 0)


def test_a_credential_key_over_a_number_keeps_the_number():
    """Leave a number under a credential key as it is, so a value's type never changes."""
    assert clean({"password": 123456789012}) == ({"password": 123456789012}, 0)


def test_a_dict_under_a_credential_key_is_cleaned_by_its_own_keys():
    """Don't pass a credential key down into a nested dict: its own keys decide."""
    data = {"password": {"hint": "birthday19990101", "note": "none"}}
    assert clean(data) == (data, 0)


# --- names the loose patterns don't match are still missed -------------------------------------

def test_prefixed_and_camel_case_names_pass_through_as_they_do_in_text():
    """Pin the gap: `db_password` and `dbPassword` have no word boundary before `password`."""
    data = {"db_password": MADE_UP, "dbPassword": MADE_UP, "openai_api_key": "k3yvalue9999"}
    assert clean(data) == (data, 0)


# --- the callers -------------------------------------------------------------------------------

def test_the_drop_copy_redacts_and_counts_a_value_under_a_credential_key():
    """Redact a password in a Claude Code drop record and count it."""
    record = {"type": "user", "input": {"password": MADE_UP, "env": {"EXAMPLE_KEY": "abc12345xyz"}}}
    cleaned, redacted = claude_code_drop.scrub_record(record, {})
    assert cleaned["input"] == {"password": GONE, "env": {"EXAMPLE_KEY": GONE}}
    assert redacted == 2
