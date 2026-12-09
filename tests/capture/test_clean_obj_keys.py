"""Check that clean_obj cleans dict keys as well as values.

A loose credential with no known shape, like `password=...` with a made-up value, used to pass
through as a dict key into the Claude Code drop copy and went uncounted. Every secret here is made
up.
"""
from __future__ import annotations

from capture import claude_code_drop, sessionnote

LOOSE_KEY = "password=hunter2hunter2"
OTHER_LOOSE_KEY = "password=zebra9zebra9"
REDACTED_KEY = "password=[REDACTED:SECRET_VALUE]"


def test_a_loose_credential_used_as_a_key_is_redacted_and_counted():
    """Redact a loose credential in a dict key and count it like one in a value."""
    hits: list = []
    cleaned = sessionnote.clean_obj({LOOSE_KEY: "value", "note": f"also {LOOSE_KEY}"}, {}, hits)
    assert cleaned == {REDACTED_KEY: "value", "note": f"also {REDACTED_KEY}"}
    assert sum(hits) == 2


def test_a_loose_credential_in_a_key_nested_in_a_list_is_redacted():
    """Redact a loose credential key in a dict inside a list inside another dict."""
    cleaned = sessionnote.clean_obj({"turns": [{LOOSE_KEY: {LOOSE_KEY: "x"}}]}, {}, [])
    assert cleaned == {"turns": [{REDACTED_KEY: {REDACTED_KEY: "x"}}]}


def test_two_keys_that_clean_the_same_both_keep_their_values():
    """Keep both values when two loose credential keys clean to the same name."""
    cleaned = sessionnote.clean_obj({LOOSE_KEY: "first", OTHER_LOOSE_KEY: "second"}, {}, [])
    assert list(cleaned.items()) == [(REDACTED_KEY, "first"), (f"{REDACTED_KEY} (2)", "second")]


def test_a_key_that_cleaning_leaves_alone_keeps_its_name_after_a_collision():
    """Keep a clean key's name when a loose credential key before it cleans to the same text."""
    data = {LOOSE_KEY: "secret", REDACTED_KEY: "clean", "title": "x"}
    cleaned = sessionnote.clean_obj(data, {}, [])
    assert list(cleaned.items()) == [(f"{REDACTED_KEY} (2)", "secret"),
                                     (REDACTED_KEY, "clean"), ("title", "x")]


def test_keys_that_are_not_strings_stay_as_they_are():
    """Leave a number or None used as a key alone."""
    assert sessionnote.clean_obj({1: "a", None: "b"}, {}, []) == {1: "a", None: "b"}


def test_cleaning_twice_changes_nothing():
    """Return the same data when the cleaned result is cleaned again."""
    once = sessionnote.clean_obj({LOOSE_KEY: "first", OTHER_LOOSE_KEY: "second"}, {}, [])
    hits: list = []
    assert sessionnote.clean_obj(once, {}, hits) == once
    assert sum(hits) == 0


def test_the_drop_copy_redacts_and_counts_a_loose_credential_key():
    """Redact a loose credential key in a Claude Code drop record and count it."""
    record = {"type": "user", "input": {LOOSE_KEY: "x", OTHER_LOOSE_KEY: "y"}}
    cleaned, redacted = claude_code_drop.scrub_record(record, {})
    assert cleaned["input"] == {REDACTED_KEY: "x", f"{REDACTED_KEY} (2)": "y"}
    assert redacted == 2
