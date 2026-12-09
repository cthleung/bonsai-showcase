"""Pin which note find_chat_note returns for a chat, and which it passes over.

These were written before find_chat_note's loops were flattened. Every note here is made up.
"""
from __future__ import annotations

import pytest

from common import notes

CHAT_ID = "AbCdEfGh1234567"


def put(vault, folder, name, meta, body="body\n"):
    """Write a note into a vault folder, and return its path."""
    path = vault / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    notes.write_note(path, meta, body)
    return path


def live_folder(source="chatgpt", year="2026"):
    """Return the vault folder of one source's chats for a year."""
    return notes.CHATS_DIR / source / year


def test_a_live_note_is_found_by_its_id_suffix_and_chat_id(tmp_path):
    """Check a live note is found when its name ends in the id suffix and its chat_id matches."""
    path = put(tmp_path, live_folder(), "2026-11-10 hello (AbCdEfGh).md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == path


def test_a_note_named_the_old_way_is_still_found(tmp_path):
    """Check a note named with square brackets is still found."""
    path = put(tmp_path, live_folder(), "2026-11-10 hello [AbCdEfGh].md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == path


def test_a_note_with_the_right_suffix_and_another_chat_id_is_passed_over(tmp_path):
    """Check a note with the right suffix but another chat_id is passed over."""
    put(tmp_path, live_folder(), "2026-11-10 hello (AbCdEfGh).md", {"chat_id": "AbCdEfGhOTHER"})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) is None


def test_a_note_that_cannot_be_read_is_passed_over_and_the_next_one_found(tmp_path):
    """Check a note that can't be read is passed over, and the next match is found."""
    broken = tmp_path / live_folder() / "2026-11-01 broken (AbCdEfGh).md"
    broken.parent.mkdir(parents=True)
    broken.write_text("---\nchat_id: [unclosed\n---\nbody\n", encoding="utf-8")
    good = put(tmp_path, live_folder(), "2026-11-10 hello (AbCdEfGh).md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == good


def test_a_file_without_the_suffix_is_never_opened(tmp_path):
    """Check a file whose name lacks the id suffix is skipped, even with a matching chat_id."""
    put(tmp_path, live_folder(), "2026-11-10 other (ZzZzZzZz).md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) is None


def test_the_first_match_in_sorted_order_wins_inside_one_folder(tmp_path):
    """Check the first match in sorted order wins when several notes match."""
    first = put(tmp_path, live_folder(year="2025"), "2025-01-01 a (AbCdEfGh).md",
                {"chat_id": CHAT_ID})
    put(tmp_path, live_folder(year="2026"), "2026-01-01 b (AbCdEfGh).md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == first


def test_the_live_folder_is_searched_before_the_excluded_one(tmp_path):
    """Check a live note is returned before a matching one in the excluded folder."""
    live = put(tmp_path, live_folder(), "2026-11-10 live (AbCdEfGh).md", {"chat_id": CHAT_ID})
    put(tmp_path, notes.EXCLUDED_DIR / "junk", "2026-11-10 sorted (AbCdEfGh).md",
        {"chat_id": CHAT_ID, "source": "chatgpt"})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == live


def test_an_excluded_note_is_found_only_when_its_source_matches(tmp_path):
    """Check an excluded note is found only for the source its frontmatter names."""
    archived = put(tmp_path, notes.EXCLUDED_DIR / "junk", "2026-11-10 sorted (AbCdEfGh).md",
                   {"chat_id": CHAT_ID, "source": "chatgpt"})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) == archived
    assert notes.find_chat_note(tmp_path, "claude", CHAT_ID) is None


def test_an_excluded_note_with_no_source_is_not_found(tmp_path):
    """Check an excluded note that names no source is never found."""
    put(tmp_path, notes.EXCLUDED_DIR / "junk", "2026-11-10 sorted (AbCdEfGh).md",
        {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) is None


def test_a_live_note_of_another_source_is_not_found(tmp_path):
    """Check a live note under another source's folder is not found."""
    put(tmp_path, live_folder("claude"), "2026-11-10 hello (AbCdEfGh).md", {"chat_id": CHAT_ID})
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) is None


def test_a_vault_with_no_chat_folders_gives_none(tmp_path):
    """Check a vault with no chat folders gives None."""
    assert notes.find_chat_note(tmp_path, "chatgpt", CHAT_ID) is None


@pytest.mark.parametrize("source", ["", "Bad Source", "../x", "a" * 41])
def test_a_bad_source_name_raises_before_any_search(tmp_path, source):
    """Check a source name that isn't a safe folder name raises before anything is searched."""
    with pytest.raises(ValueError, match="bad chat source"):
        notes.find_chat_note(tmp_path, source, CHAT_ID)


def test_the_chat_id_is_compared_as_text(tmp_path):
    """Check a chat_id that YAML reads as a number still matches its text form."""
    path = put(tmp_path, live_folder(), "2026-11-10 hello (12345678).md", {"chat_id": 12345678})
    assert notes.find_chat_note(tmp_path, "chatgpt", "12345678") == path
