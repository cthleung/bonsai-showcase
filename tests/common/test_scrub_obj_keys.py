"""Check that scrub_obj scrubs dict keys as well as values.

A secret used as a JSON key used to pass straight through to the raw dump. Every key here is made
up and built at run time, so no key-shaped string sits in git.
"""
from __future__ import annotations

from common import notes, scrub

FAKE = "x9Q2" * 8
TAVILY_KEY = "tvly-" + FAKE
HF_KEY = "hf_" + FAKE


def test_a_key_shaped_secret_used_as_a_key_is_redacted():
    """Redact a secret that's caught by its shape when it's a dict key."""
    cleaned = scrub.scrub_obj({TAVILY_KEY: "value"}, secrets={})
    assert cleaned == {"[REDACTED:TAVILY_API_KEY]": "value"}


def test_a_secret_from_the_config_used_as_a_key_is_redacted():
    """Redact a secret that's caught by its value from the config files when it's a dict key."""
    cleaned = scrub.scrub_obj({FAKE: 1}, secrets={FAKE: "WEIRD_TOKEN"})
    assert cleaned == {"[REDACTED:WEIRD_TOKEN]": 1}


def test_a_secret_inside_a_longer_key_is_redacted():
    """Redact only the secret part of a key and keep the words around it."""
    cleaned = scrub.scrub_obj({f"token {TAVILY_KEY} here": True}, secrets={})
    assert cleaned == {"token [REDACTED:TAVILY_API_KEY] here": True}


def test_a_secret_key_nested_in_a_list_is_redacted():
    """Redact a secret key in a dict that sits inside a list inside another dict."""
    cleaned = scrub.scrub_obj({"turns": [{HF_KEY: {TAVILY_KEY: "x"}}]}, secrets={})
    assert cleaned == {"turns": [{"[REDACTED:HF_TOKEN]": {"[REDACTED:TAVILY_API_KEY]": "x"}}]}


def test_two_keys_that_scrub_the_same_both_keep_their_values():
    """Keep both values when two secret keys scrub to the same name, numbering the second."""
    other_key = "tvly-" + FAKE[::-1]
    cleaned = scrub.scrub_obj({TAVILY_KEY: "first", other_key: "second"}, secrets={})
    assert list(cleaned.items()) == [("[REDACTED:TAVILY_API_KEY]", "first"),
                                     ("[REDACTED:TAVILY_API_KEY] (2)", "second")]


def test_a_key_the_scrub_leaves_alone_keeps_its_name_after_a_collision():
    """Keep a clean key's name even when a secret key before it scrubs to the same text."""
    data = {TAVILY_KEY: "secret", "[REDACTED:TAVILY_API_KEY]": "clean", "other": 3}
    cleaned = scrub.scrub_obj(data, secrets={})
    assert list(cleaned.items()) == [("[REDACTED:TAVILY_API_KEY] (2)", "secret"),
                                     ("[REDACTED:TAVILY_API_KEY]", "clean"),
                                     ("other", 3)]


def test_a_numbered_name_that_is_already_taken_is_skipped():
    """Move on to the next number when the numbered name is already a key."""
    data = {"[REDACTED:TAVILY_API_KEY] (2)": "clean", TAVILY_KEY: "first",
            "tvly-" + FAKE[::-1]: "second"}
    cleaned = scrub.scrub_obj(data, secrets={})
    assert list(cleaned.items()) == [("[REDACTED:TAVILY_API_KEY] (2)", "clean"),
                                     ("[REDACTED:TAVILY_API_KEY]", "first"),
                                     ("[REDACTED:TAVILY_API_KEY] (3)", "second")]


def test_keys_that_are_not_strings_pass_through():
    """Leave number, None and tuple keys as they are, since only text can hold a key."""
    data = {1: TAVILY_KEY, None: "x", (2, 3): "y"}
    cleaned = scrub.scrub_obj(data, secrets={})
    assert cleaned == {1: "[REDACTED:TAVILY_API_KEY]", None: "x", (2, 3): "y"}


def test_scrubbing_twice_gives_the_same_result():
    """Return the same data when scrubbed data is scrubbed again.

    A tool that compares a note's saved frontmatter with a fresh scrub of the new frontmatter
    has to see the same keys both times, so a second scrub that renamed keys again would make
    every note look changed.
    """
    data = {TAVILY_KEY: "a", "tvly-" + FAKE[::-1]: "b", "[REDACTED:TAVILY_API_KEY]": "c"}
    once = scrub.scrub_obj(data, secrets={})
    assert scrub.scrub_obj(once, secrets={}) == once


def test_write_note_keeps_a_secret_key_out_of_the_frontmatter(tmp_path):
    """Keep a secret used as a frontmatter key out of the note file that write_note saves."""
    note_path = tmp_path / "note.md"
    notes.write_note(note_path, {"title": "keys", TAVILY_KEY: "value"}, "body\n")
    saved = note_path.read_text(encoding="utf-8")
    assert TAVILY_KEY not in saved
    assert "[REDACTED:TAVILY_API_KEY]" in saved


def test_many_keys_that_scrub_the_same_are_numbered_in_order_around_a_taken_name():
    """Number a long run of colliding keys one after another, skipping a name a clean key holds."""
    data = {"[REDACTED:TAVILY_API_KEY] (4)": "clean"}
    data.update({f"tvly-{FAKE}{number:03d}": number for number in range(40)})
    cleaned = scrub.scrub_obj(data, secrets={})
    names = list(cleaned)
    assert len(names) == 41
    assert names[1] == "[REDACTED:TAVILY_API_KEY]"
    assert names[2:5] == ["[REDACTED:TAVILY_API_KEY] (2)", "[REDACTED:TAVILY_API_KEY] (3)",
                          "[REDACTED:TAVILY_API_KEY] (5)"]
    assert names[-1] == "[REDACTED:TAVILY_API_KEY] (41)"
    assert [cleaned[name] for name in names[1:]] == list(range(40))
