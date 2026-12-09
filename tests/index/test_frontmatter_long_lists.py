"""A long, honest frontmatter list is not an alias bomb (index/chunking.py).

The first cap was 1,000 items for every value, which made real notes "unreadable": 1,000 tags, a
TaskNotes `timeEntries` list of 112 entries, `complete_instances` after a few years of a daily
habit. `type` keeps the small cap, since the rules read it.
The rest of a note's frontmatter gets VALUE_MAX_ITEMS in all, which a bomb still crosses at once,
whether it sits under one key or is spread over thousands.
"""
from __future__ import annotations

import datetime

import pytest

from common.notes import render
from index import chunking


def note(meta: dict) -> str:
    """Return a note with this frontmatter and a one-line body."""
    return render(meta, "body\n")


def time_entries(count: int) -> list[dict]:
    """Return `count` TaskNotes time entries, four keys each."""
    start = datetime.datetime(2026, 1, 1, 9, 0)
    return [{"startTime": (start + datetime.timedelta(days=day)).isoformat(),
             "endTime": (start + datetime.timedelta(days=day, minutes=25)).isoformat(),
             "description": "a work session", "duration": 25} for day in range(count)]


def days(count: int) -> list[str]:
    """Return `count` dates in a row, as a daily habit's `complete_instances` holds them."""
    first = datetime.date(2022, 1, 1)
    return [(first + datetime.timedelta(days=day)).isoformat() for day in range(count)]


def ten_million_bomb(key: str) -> str:
    """Return a note whose `key` is an alias tree of 10^7 scalars once walked."""
    lines = ["b0: &b0 [x,x,x,x,x,x,x,x,x,x]"]
    for level in range(1, 7):
        aliases = ",".join(f"*b{level - 1}" for _ in range(10))
        lines.append(f"b{level}: &b{level} [{aliases}]")
    return "---\n" + "\n".join(lines) + f"\n{key}: *b6\n---\nbody\n"


LONG_BUT_REAL = {
    "1,000 tags": {"title": "a", "tags": [f"tag{number}" for number in range(1000)]},
    "112 time entries": {"title": "a task", "type": "task", "timeEntries": time_entries(112)},
    "1,500 completed days": {"title": "a habit", "complete_instances": days(1500)},
    "20,000 plain items": {"title": "a", "log": list(range(20_000))},
}


@pytest.mark.parametrize("name", list(LONG_BUT_REAL))
def test_a_long_real_list_is_kept(name):
    """Check that a long real list is kept."""
    assert chunking.skip_reason(note(LONG_BUT_REAL[name])) is None


def test_type_keeps_the_small_cap():
    """Check that `type` keeps the small cap."""
    under = [f"kind{number}" for number in range(chunking.FLAT_MAX_ITEMS - 100)]
    over = [f"kind{number}" for number in range(chunking.FLAT_MAX_ITEMS + 100)]
    assert chunking.skip_reason(note({"type": under})) is None
    assert chunking.skip_reason(note({"type": over})) == "unreadable"
    assert chunking.skip_reason(note({"Types": over})) == "unreadable"


def test_the_rest_of_the_note_is_capped_far_above_any_real_list():
    """Check that the rest of the note is capped far above any real list."""
    assert chunking.VALUE_MAX_ITEMS == 50_000
    over = list(range(chunking.VALUE_MAX_ITEMS + 100))
    assert chunking.skip_reason(note({"log": over})) == "unreadable"


def test_a_bomb_spread_over_two_thousand_keys_is_unreadable():
    """Check a bomb is unreadable when 2,000 keys alias one 44,445 item tree, each under the cap."""
    lines = ["b0: &b0 [x,x,x,x,x,x,x,x,x,x]"]
    for level in range(1, 4):
        aliases = ",".join(f"*b{level - 1}" for _ in range(10))
        lines.append(f"b{level}: &b{level} [{aliases}]")
    lines.append("big: &big [*b3,*b3,*b3,*b3]")
    lines += [f"k{number}: *big" for number in range(2000)]
    text = "---\n" + "\n".join(lines) + "\n---\nbody\n"
    assert chunking.skip_reason(text) == "unreadable"


def test_many_type_keys_share_the_small_cap():
    """Check that many type keys share the small cap."""
    most = [f"kind{number}" for number in range(chunking.FLAT_MAX_ITEMS - 100)]
    assert chunking.skip_reason(note({"type": most})) is None
    assert chunking.skip_reason(note({"type": most, "Type": most})) == "unreadable"


def test_a_diary_type_in_a_long_note_still_excludes():
    """Check that a diary type in a long note still excludes."""
    meta = {"type": "profile-diary", "timeEntries": time_entries(112)}
    assert chunking.skip_reason(note(meta)) == "excluded"


@pytest.mark.parametrize("key", ["title", "type", "anything"])
def test_a_ten_million_element_bomb_is_still_unreadable_under_any_key(key):
    """Check that a ten million element bomb is still unreadable under any key."""
    assert chunking.skip_reason(ten_million_bomb(key)) == "unreadable"


def test_the_bomb_is_refused_after_a_bounded_walk(monkeypatch):
    """Check the bomb is refused after a bounded walk, counting the items `_flat` looks at.

    The bomb holds 10^7 items, and a count is steadier than a timing.
    """
    walked = []
    real_isinstance = isinstance

    def counting_isinstance(value, classes):
        """Count the call, then answer like isinstance."""
        walked.append(1)
        return real_isinstance(value, classes)
    monkeypatch.setattr(chunking, "isinstance", counting_isinstance, raising=False)
    assert chunking.skip_reason(ten_million_bomb("title")) == "unreadable"
    assert len(walked) < 10 * chunking.VALUE_MAX_ITEMS
