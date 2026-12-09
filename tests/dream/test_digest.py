"""Check the digest's line format, its writing-rules check and how it appends within a day."""
import re

import pytest

from common.notes import read_note
from dream import digest, guards

DAY = "2026-11-18"
LINE_RX = re.compile(r"^- \[ \] (add|merge|move|flag|profile) \| [^|]+ \| [^|]+ \| source: "
                     r"(\[\[[^\n]+?\]\])(, \[\[[^\n]+?\]\])* \^p\d\d$")


def props():
    """Return five made-up proposals, one of each action."""
    return [
        {"action": "add", "target": "1 Projects/Garden/memory/tomatoes.md",
         "reason": "The user picked a spot",
         "sources": ["0 Inbox/win/garden idea.md"], "links": ["garden idea"],
         "visibility": "private",
         "name": "tomatoes", "description": "where the tomatoes go", "type": "project",
         "date": "2026-11-12",
         "text": "Tomatoes go along the south fence.\n**Why:** sun.\n**How to apply:** plant "
                 "there."},
        {"action": "profile", "target": "2 Areas/Profile/likes-ramen.md", "reason": "said it twice",
         "sources": ["c.md"], "links": ["2026-11-10 ramen (AbCdEfGh)", "garden idea"],
         "visibility": "private",
         "name": "likes-ramen", "description": "food", "type": "user", "date": "2026-11-10",
         "text": "The user likes ramen."},
        {"action": "merge", "target": "1 Projects/Garden/memory/water.md", "reason": "adds a time",
         "sources": ["c.md"], "links": ["x"], "visibility": "private",
         "text": "Water before 07:00 in summer."},
        {"action": "move", "target": "0 Inbox/win/garden idea.md",
         "reason": "belongs with the garden",
         "sources": ["c.md"], "links": ["garden idea"], "visibility": "private",
         "move_to": "1 Projects/Garden/"},
        {"action": "flag", "target": "1 Projects/Garden/memory/water.md",
         "reason": "times disagree",
         "sources": ["c.md"], "links": ["x"], "visibility": "private",
         "text": "The note says 08:00, the chat says 06:00."},
    ]


@pytest.mark.parametrize("text", [
    "a " + chr(0x2014) + " b", "a " + chr(0x2013) + " b", "half the time", "it adds weight",
    "the gravity of it",
    "a structural fix", "the load-bearing part", "some scaffolding", "a new framework",
    "the architecture",
    "said it yesterday", "due tomorrow", "set last week", "maybe later", "it might work",
    "probably fine",
    "it seems right",
])
def test_bans_are_caught(text):
    """Check each banned word or character in a proposal's text is caught."""
    assert digest.check_text(text)


@pytest.mark.parametrize("text", ["The user likes ramen.", "Water before 07:00.",
                                  "set on 2026-11-17", "a full hour"])
def test_plain_text_passes(text):
    """Check ordinary text passes the ban check."""
    assert digest.check_text(text) == []


def test_digest_lines_follow_the_format_and_pass_the_ban_check(vault_root, state):
    """Check every digest line matches the line format, and the digest passes its own check."""
    path, text = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "03:00", props(), [],
                                               [{"link": "garden idea", "turns": None}],
                                               "Read 0 chats and 1 inbox note on 2026-11-18: 5 "
                                               "proposals. Cost $0.01."))
    assert path == vault_root / "0 Inbox" / f"digest {DAY}.md"
    meta, body = read_note(path)
    assert meta["visibility"] == "private" and meta["date"] == DAY
    boxes = [line for line in body.splitlines() if line.startswith("- [ ]")]
    assert len(boxes) == 5
    for line in boxes:
        assert LINE_RX.match(line), line
    assert "    > Tomatoes go along the south fence." in body
    assert "Moves to 1 Projects/Garden/" in body
    assert digest.check_digest(body) == []
    side = guards.load_json(digest.sidecar_path(state, DAY), {})
    assert [proposal["id"] for proposal in side["proposals"]] == ["p01", "p02", "p03", "p04", "p05"]


def test_note_names_in_links_and_paths_are_not_prose(vault_root, state):
    """Check a banned word inside a note name or a path doesn't stop the digest."""
    proposal = props()[0]
    proposal["links"] = ["maybe tomorrow"]
    proposal["target"] = "1 Projects/Garden/memory/half-moon.md"
    _, text = digest.write(
        vault_root,
        state,
        digest.DigestRun(DAY, "03:00", [proposal], [], [], "Stats."),
        dry_run=True,
    )
    assert digest.check_digest(text) == []


def test_bad_words_in_prose_hold_that_item_and_bad_static_text_stops_the_digest(vault_root, state):
    """Check a bad word holds back its item, and a bad word in the fixed text stops the digest."""
    proposal = props()[0]
    proposal["text"] = "It might rain."
    path, text = digest.write(
        vault_root, state, digest.DigestRun(DAY, "03:00", [proposal, props()[1]], [], [], "Stats.")
    )
    assert "might" not in text and "- [ ] profile" in text and "- [ ] add" not in text
    assert "Held back for wording" in text
    side = guards.load_json(digest.sidecar_path(state, DAY), {})
    assert [held_item["id"] for held_item in side["held"]] == ["p01"]
    with pytest.raises(ValueError, match="writing rules"):
        digest.write(vault_root, state,
                     digest.DigestRun("2026-11-19", "03:00", [props()[1]], [], [],
                                      "Read it today."))
    assert not (vault_root / "0 Inbox" / "digest 2026-11-19.md").exists()


def test_held_items_show_no_text_and_no_box(vault_root, state):
    """Check a held item shows no text and no tick box."""
    held_item = props()[0]
    held_item["text"] = "It might rain."
    held_item["held"] = ['hedging: "might"']
    _, text = digest.write(
        vault_root, state, digest.DigestRun(DAY, "03:00", [], [held_item], [], "Stats.")
    )
    assert "might" not in text and "Held back for wording" in text
    assert "- [ ]" not in text


def test_dry_run_writes_nothing(vault_root, state):
    """Check a dry run returns the text and writes no digest and no sidecar."""
    path, text = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "03:00", props(), [], [], "Stats."),
                              dry_run=True)
    assert path is None and "- [ ] add" in text
    assert not (vault_root / "0 Inbox" / f"digest {DAY}.md").exists()
    assert not digest.sidecar_path(state, DAY).exists()


def test_second_run_same_day_appends_and_keeps_ticks(vault_root, state):
    """Check a second run on the same day appends to the digest and keeps the ticks."""
    path, _ = digest.write(vault_root, state,
                           digest.DigestRun(DAY, "03:00", props()[:1], [], [], "First."))
    path.write_text(path.read_text(encoding="utf-8").replace("- [ ] add", "- [x] add"),
                    encoding="utf-8")
    digest.write(vault_root, state, digest.DigestRun(DAY, "05:00", props()[1:2], [], [], "Second."))
    body = path.read_text(encoding="utf-8")
    assert "- [x] add" in body and "# Run at 05:00" in body and "^p02" in body
    assert digest.pending_keys(state) == {("add", props()[0]["target"]),
                                          ("profile", props()[1]["target"])}


def test_banned_words_in_note_names_do_not_stop_the_digest(vault_root, state):
    """Check banned words in note names, folders and held items don't stop the digest."""
    named = props()[0]
    named["target"] = "1 Projects/Garden/memory/software-architecture.md"
    named["name"] = "software-architecture"
    mover = props()[3]
    mover["move_to"] = "2 Areas/Weight training/"
    held = props()[1]
    held["target"] = "2 Areas/Profile/half-marathon.md"
    held["held"] = ['hedging: "maybe"']
    path, text = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "03:00", [named, mover], [held], [], "Stats."))
    assert path.exists() and digest.check_digest(text) == []
    assert "- [ ] add | 1 Projects/Garden/memory/software-architecture.md |" in text
    assert "Moves to 2 Areas/Weight training/" in text
    assert "- profile | 2 Areas/Profile/half-marathon.md | broke: hedging" in text
