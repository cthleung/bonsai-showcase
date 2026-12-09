"""Check a long title or search term is scrubbed first and cut after, so no piece of a key stays."""
from __future__ import annotations

import json

import pytest

from ingest.sources.chrome_history.visit_item import (LONG_TEXT, UNCUT_TEXT, cut_at_safe_place,
                                                      scrub_text_value)
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import Options

MOMENT = chrome_time("2026-12-01 10:00:00")
LIMIT = 2_000
# Made-up keys in the four shapes the scrub knows, none of them a real value.
SECRETS = {
    "Google API key": "AIza" + "S" * 34 + "Z",
    "GitHub token": "ghp_" + "G" * 29 + "Z" * 7,
    "OpenAI-style key": "sk-" + "O" * 19 + "Z" * 5,
    "JWT": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJtYWRlLXVwIn0." + "S" * 9 + "Z" * 30,
}
LONGEST_SAFE_PART = 8


def make_straddling_title(secret: str, kept_before_the_cut: int) -> str:
    """Return a title with `kept_before_the_cut` characters of the secret before character 2,000."""
    padding = ("w " * 1_200)[: LIMIT - kept_before_the_cut]
    padding = padding if padding.endswith(" ") else padding[:-1] + " "
    return padding + secret + " tail"


def find_parts_left(stored: str, secret: str) -> list[str]:
    """Return every part of the secret, longer than 8 characters, that the stored text holds."""
    size = LONGEST_SAFE_PART + 1
    return [secret[start:start + size] for start in range(len(secret) - size + 1)
            if secret[start:start + size] in stored]


@pytest.mark.parametrize("label", sorted(SECRETS))
def test_a_key_across_the_cut_of_a_title_leaves_no_part_longer_than_8_characters(loading, label):
    """Check the store's bytes hold no part of the key, whichever place the cut would have been."""
    secret = SECRETS[label]
    titles = [make_straddling_title(secret, kept) for kept in range(2, len(secret), 2)]
    visits = [MadeVisit(MOMENT + number, f"https://e.test/{number}", title)
              for number, title in enumerate(titles)]
    loading.add_copy("2026-12-01", visits)
    loading.load()
    stored = json.dumps([list(row) for row in loading.read_items()])
    assert find_parts_left(stored, secret) == []
    assert all(0 < len(row["title"]) <= LIMIT for row in loading.read_items())


@pytest.mark.parametrize("label", sorted(SECRETS))
def test_a_key_across_the_cut_of_a_search_term_leaves_no_part_longer_than_8_characters(
        loading, label):
    """Check the same for a search term, which is cut by the same rule."""
    secret = SECRETS[label]
    visits = [MadeVisit(MOMENT + number, f"https://search.example.test/{number}", "Search",
                        term=make_straddling_title(secret, kept))
              for number, kept in enumerate(range(2, len(secret), 3))]
    loading.add_copy("2026-12-01", visits)
    loading.load()
    stored = json.dumps([list(row) for row in loading.read_items()])
    assert find_parts_left(stored, secret) == []


def test_the_scrub_runs_before_the_cut_so_a_shorter_redacted_text_keeps_its_tail():
    """Check a text over 2,000 characters raw and under it scrubbed is kept to its last word."""
    title = ("w " * 900) + SECRETS["GitHub token"] + " " + ("end " * 42)
    assert len(title) > LIMIT
    stored = scrub_text_value(title.encode()).text
    assert len(stored) <= LIMIT and stored.count("end") == 42
    assert "[REDACTED:GITHUB_TOKEN]" in stored


def test_the_cut_falls_at_the_last_space_before_the_limit():
    """Check the text is cut at a space, which leaves no word and no marker in two."""
    text = ("word " * 600).rstrip() + " [REDACTED:JWT] " + "x" * 50
    cut = cut_at_safe_place(text)
    assert len(cut) <= LIMIT and text.startswith(cut) and text[len(cut)] == " "
    assert cut_at_safe_place("short text") == "short text"


def test_a_space_right_after_the_limit_is_a_safe_place_and_a_word_across_it_is_not():
    """Check a space right after the limit is a place to cut, and a word across it is not."""
    assert cut_at_safe_place("a" * LIMIT + " tail") == "a" * LIMIT
    assert cut_at_safe_place("a" * (LIMIT - 1) + "bc tail") is None


@pytest.mark.parametrize("language, unit", [("Japanese", "東京の天気と観光案内"),
                                            ("Thai", "ภาษาไทย"), ("Chinese", "中文标题")])
def test_a_title_in_a_language_written_without_spaces_keeps_its_first_2000_characters(
        language, unit):
    """Check the gap after a character that isn't a token character is a safe place to cut."""
    title = unit * (2_100 // len(unit) + 1)
    stored = scrub_text_value(title.encode())
    assert stored.text == title[:LIMIT] and stored.emptied == "", language


def test_a_text_of_token_characters_alone_has_no_place_to_cut_and_is_stored_empty():
    """Check 2,100 token characters come back empty with the rule that did it."""
    stored = scrub_text_value(("a1" * 1_050).encode())
    assert stored.text == "" and stored.emptied == UNCUT_TEXT


def test_the_place_to_cut_is_looked_for_in_the_200_characters_before_the_limit():
    """Check a space at character 1,799 is found, and one at 1,798 is too far back."""
    assert cut_at_safe_place("a" * 1_799 + " " + "b" * 400) == "a" * 1_799
    assert cut_at_safe_place("a" * 1_798 + " " + "b" * 400) is None


@pytest.mark.parametrize("label", sorted(SECRETS))
def test_a_key_across_the_cut_of_a_text_with_no_spaces_leaves_no_part_longer_than_8_characters(
        label):
    """Check Japanese text around a key, with the key at every place it could cross the cut."""
    secret = SECRETS[label]
    for kept in range(1, len(secret)):
        title = "あ" * (LIMIT - kept) + secret + "い" * 100
        stored = scrub_text_value(title.encode()).text
        assert find_parts_left(stored, secret) == [], (label, kept)
        assert stored and len(stored) <= LIMIT


def test_a_redaction_marker_is_never_cut_in_two():
    """Check a marker that straddles the limit stays whole or leaves with the words after it."""
    text = scrub_text_value(("w " * 995 + "AIza" + "S" * 34 + "Z " + "tail " * 40).encode()).text
    assert "[REDACTED:GOOGLE_API_KEY]" in text or "[REDACTED" not in text
    assert "[REDACTED:GOOGLE_API_KEY" not in text.replace("[REDACTED:GOOGLE_API_KEY]", "")


def test_a_cut_never_falls_inside_a_marker_even_where_the_neighbors_are_not_token_characters():
    """Check the brackets and the colon of a marker don't count as places to cut."""
    text = "あ" * 1_990 + "[REDACTED:LINK_LOGIN]" + "い" * 100
    cut = cut_at_safe_place(text)
    assert cut == "あ" * 1_990


def test_a_cut_right_after_a_marker_keeps_the_marker_whole():
    """Check the place just after a marker's closing bracket is a place to cut."""
    text = "あ" * 1_979 + "[REDACTED:LINK_LOGIN]" + "い" * 100
    assert cut_at_safe_place(text) == text[:LIMIT]


def test_a_value_just_over_20000_characters_comes_back_empty_and_flagged():
    """Check the limit of the scrub: 20,000 characters is scrubbed, one more is left out."""
    inside = scrub_text_value(("a " * 10_000).encode())
    over = scrub_text_value(("a " * 10_000 + "a").encode())
    assert inside.text and not inside.emptied
    assert over.text == "" and over.emptied == LONG_TEXT


def test_each_rule_that_stores_text_as_no_text_has_its_own_line_in_both_kinds_of_run(loading):
    """Check the log counts a long title and an uncuttable one, in a dry run and a real run."""
    visits = [MadeVisit(MOMENT, "https://a.example.test/", "a1" * 10_001),
              MadeVisit(MOMENT + 1, "https://b.example.test/", "a1" * 1_050),
              MadeVisit(MOMENT + 2, "https://c.example.test/", "東京" * 1_050)]
    loading.add_copy("2026-12-01", visits)
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    expected = [f"{UNCUT_TEXT}: 1", f"{LONG_TEXT}: 1"]
    for run in (dry, real):
        assert [line for line in run.lines if "stored as no text" in line] == expected
    assert [row["title"] for row in loading.read_items()] == ["", "", "東京" * 1_000]
