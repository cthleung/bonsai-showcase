"""A YAML alias bomb under any frontmatter key makes a note unreadable (index/chunking.py).

Loading a bomb is cheap, because every alias is the same object. Walking it is what costs: under
`title`, 10^8 elements took 3.9 s and 10^9 ran out of memory.
None of these tests walks a bomb, so none of them asserts on time.
"""
from __future__ import annotations

import pytest

from common import notes
from index import chunking


def bomb(levels: int, leaf: str = "[x,x,x,x,x,x,x,x,x,x]", fanout: int = 10) -> list[str]:
    """Return frontmatter lines anchoring a tree of `fanout` ** `levels` leaves as `&b<levels>`."""
    lines = [f"b0: &b0 {leaf}"]
    for level in range(1, levels + 1):
        aliases = ",".join(f"*b{level - 1}" for _ in range(fanout))
        lines.append(f"b{level}: &b{level} [{aliases}]")
    return lines


def note_with(*lines: str) -> str:
    """Return a note whose frontmatter is the given lines."""
    return "---\n" + "\n".join(lines) + "\n---\nbody\n"


BILLION = bomb(8)                           # 10^9 scalars once walked
EMPTY_LISTS = bomb(5, leaf="[]")            # 10^5 lists and not one scalar: small enough to walk
PLANTED = {
    "under title": note_with(*BILLION, "title: *b8", "type: note"),
    "under a key nothing reads": note_with(*BILLION, "whatever: *b8"),
    "inside a mapping": note_with(*BILLION, "title: {deep: {deeper: *b8}}"),
    "as a mapping key's value twice over": note_with(*BILLION, "tags: [*b8, *b8]"),
    "empty lists under title": note_with(*EMPTY_LISTS, "title: *b5"),
    "empty lists under type": note_with(*EMPTY_LISTS, "type: *b5"),
    "a title that holds itself": note_with("title: &a [*a]"),
}


@pytest.mark.parametrize("name", list(PLANTED))
def test_a_bomb_under_any_key_is_unreadable(name):
    """Check that a bomb under any key is unreadable."""
    assert chunking.skip_reason(PLANTED[name]) == "unreadable"


def test_a_bomb_note_makes_no_chunks_and_never_reaches_the_title(tmp_path):
    """Check a bomb note makes no chunks, using a bomb of 10^5 elements the old code walked.

    The old code walked this one into the chunk's title.
    """
    vault = tmp_path / "vault"
    note = vault / "2 Areas" / "Health" / "planted.md"
    note.parent.mkdir(parents=True)
    note.write_text(note_with(*bomb(4), "title: *b4", "type: note"), encoding="utf-8")
    assert chunking.note_chunks(vault, note, "memory") is None


def test_ordinary_frontmatter_still_passes():
    """Check that ordinary frontmatter still passes."""
    tags = ", ".join(f"tag{number}" for number in range(200))
    text = note_with("title: a long list of tags", f"tags: [{tags}]",
                     "sources: {chats: [a, b, c], notes: {first: [d, e], second: [f]}}",
                     "type: project")
    assert chunking.skip_reason(text) is None


def test_the_cap_counts_every_item_in_one_value():
    """Check that the cap counts every item in one value."""
    under = ", ".join("x" for _ in range(chunking.FLAT_MAX_ITEMS - 100))
    over = ", ".join("x" for _ in range(chunking.FLAT_MAX_ITEMS + 100))
    assert chunking.skip_reason(note_with(f"type: [{under}]")) is None
    assert chunking.skip_reason(note_with(f"type: [{over}]")) == "unreadable"


def test_the_cap_is_for_the_whole_note_not_for_each_key():
    """Check that the cap is for the whole note not for each key."""
    third = ", ".join("x" for _ in range(chunking.VALUE_MAX_ITEMS // 5))
    most = ", ".join("x" for _ in range(chunking.VALUE_MAX_ITEMS // 2))
    fits = note_with(f"tags: [{third}]", f"aliases: [{third}]", f"sources: [{third}]")
    spills = note_with(f"tags: [{most}]", f"aliases: [{most}]", f"sources: [{most}]")
    assert chunking.skip_reason(fits) is None
    assert chunking.skip_reason(spills) == "unreadable"


def test_a_diary_type_still_excludes_and_a_plain_one_still_passes():
    """Check that a diary type still excludes a note and a plain type still passes."""
    assert chunking.skip_reason(note_with("title: a", 'type: "[[diary]]"')) == "excluded"
    assert chunking.skip_reason(note_with("title: a", "type: [[profile-diary]]")) == "excluded"
    assert chunking.skip_reason(note_with("title: [diary]", "type: note")) is None


def test_flat_counts_lists_and_mappings_as_well_as_scalars():
    """Check that _flat counts lists and mappings as well as scalars."""
    assert sorted(chunking._flat({"a": ["b", ["c"]], "d": "e"})) == ["a", "b", "c", "d", "e"]
    lists_only = [[] for _ in range(chunking.FLAT_MAX_ITEMS + 1)]
    with pytest.raises(ValueError, match="too big"):
        chunking._flat(lists_only)
    nested: list = []
    for _ in range(chunking.FLAT_MAX_DEPTH + 2):
        nested = [nested]
    with pytest.raises(ValueError, match="too deep"):
        chunking._flat(nested)


def test_the_rules_version_went_up_so_indexed_notes_get_checked_again(monkeypatch):
    """Check that the rules version went up, so indexed notes get checked again."""
    now = chunking.rules_id()
    monkeypatch.setattr(chunking, "RULES_VERSION", "3")
    assert chunking.rules_id() != now


def test_the_strict_parser_refuses_a_bomb_used_as_a_key_without_walking_it():
    """Check that the strict parser refuses a bomb used as a key without walking it."""
    text = note_with(*bomb(3), "? *b3", ": value")
    assert chunking.skip_reason(text) == "unreadable"
    with pytest.raises(Exception, match="unhashable key"):
        notes.parse(text)
