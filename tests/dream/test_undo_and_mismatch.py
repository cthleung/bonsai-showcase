"""Check undo with targets that differ in letter case, and ticked lines that don't match.

All content is made up.
"""
import os

import pytest

from dream import apply, guards
from tests.dream.conftest import INBOX_REL, MEMORY_REL
from tests.dream.test_apply import real_items, setup_digest, tick
from tests.dream.test_digest import DAY


def quiet(_message):
    """Swallow a log message, for the tests that don't read the log."""
    pass


def names(folder):
    """Return the sorted names in a folder."""
    return sorted(os.listdir(folder))


# --- item A: undo and letter case -------------------------------------------------------------

def test_itemA_undo_handles_targets_that_differ_only_in_letter_case(vault_root, state):
    """Check undo puts back notes whose digest targets differ from the disk only in letter case."""
    if not (vault_root / MEMORY_REL.upper()).exists():
        pytest.skip("this file system tells letter case apart, so the bug can't happen here")
    items = real_items()
    # the folder is Garden on disk
    items[0]["target"] = "1 Projects/garden/memory/tomatoes.md"
    # the note is water-in-the-morning.md
    items[2]["target"] = "1 Projects/Garden/memory/Water-In-the-morning.md"
    # the note is garden idea.md
    items[3]["target"] = "0 Inbox/win/Garden Idea.md"
    path = setup_digest(vault_root, state, items)
    tick(path, "p01", "p03", "p04")
    memory_before = (vault_root / MEMORY_REL).read_bytes()
    memory_dir = (vault_root / MEMORY_REL).parent
    inbox_dir = (vault_root / INBOX_REL).parent
    garden_dir = vault_root / "1 Projects/Garden"
    memory_names, inbox_names, garden_names = names(memory_dir), names(inbox_dir), names(garden_dir)

    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=quiet)
    assert len(rep["done"]) == 3 and rep["failed"] == []
    assert (vault_root / MEMORY_REL).read_bytes() != memory_before

    result = apply.undo_last(
        guards.VaultPlaces(vault_root, state, state / "vault-history"), log=quiet
    )
    assert result["kept"] == []
    assert (vault_root / MEMORY_REL).read_bytes() == memory_before          # the merge is reverted
    assert names(memory_dir) == memory_names                           # the added note is gone
    # the moved note is back, once
    assert names(inbox_dir) == inbox_names
    # and not left at the new place
    assert names(garden_dir) == garden_names


# --- item E: a tick on a line that doesn't match is logged and shown ---------------------------

def edit_line(path, pid, change):
    """Change the digest line that ends in ^pid with the change function."""
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = [change(line) if line.endswith(f"^{pid}") else line for line in lines]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_itemE_a_ticked_line_that_doesnt_match_is_logged_not_applied(vault_root, state):
    """Check a ticked line that doesn't match is logged and skipped, but harmless edits count."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01", "p03", "p04")
    edit_line(path, "p01", lambda line: "  " + line)  # indented
    edit_line(
        path, "p03", lambda line: line.replace("adds a time", "adds the time")
    )  # an edited reason
    edit_line(path, "p04", lambda line: line.replace("- [x]", "- [X]")
              + "   ")        # harmless: still counts
    # CRLF, harmless too
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    said = []
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=said.append)
    assert rep["done"] == ["moved 0 Inbox/win/garden idea.md to 1 Projects/Garden/"]
    assert not (vault_root / "1 Projects/Garden/memory/tomatoes.md").exists()
    hits = [message for message in said if "ticked but the line doesn't match" in message]
    assert len(hits) == 2
    assert any(
        "ticked but the line doesn't match: p01" in message and DAY in message for message in hits
    )
    assert any("ticked but the line doesn't match: p03" in message for message in hits)
    assert not any("The user picked a spot" in message
                   for message in said)                   # the id only, never the line
    assert apply.mismatched(vault_root, state) == [(DAY, "p01"), (DAY, "p03")]


def test_itemE_the_next_digest_shows_the_mismatch_at_the_top(settings, fake):
    """Check the next digest lists a mismatched tick at the top, under a heading of its own."""
    import datetime
    from dream import guards, night
    from tests.dream.conftest import write
    from tests.dream.test_night import NOW, answer
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    first = settings.vault / "0 Inbox" / f"digest {DAY}.md"
    edit_line(first, "p01", lambda line: "    "
              + line.replace("- [ ]", "- [x]"))    # ticked, but indented
    write(settings.vault, "0 Inbox/win/new idea.md", "Try a rain barrel by the shed.\n")
    later = NOW + datetime.timedelta(days=1)
    assert night.run(settings, runner=fake(), now=later) == 0
    assert not (settings.vault / "1 Projects/Garden/memory/tomatoes-by-the-fence.md").exists()
    log = (guards.dream_root(settings.state) / "night.log").read_text(encoding="utf-8")
    assert f"ticked but the line doesn't match: p01 (digest {DAY})" in log
    text = (settings.vault / "0 Inbox" / f"digest {later.date().isoformat()}.md").read_text(
        encoding="utf-8"
    )
    notice = text.index(f"ticked but the line doesn't match: p01 in [[digest {DAY}]]")
    assert notice < text.index("Read ") and "## Ticks that didn't count" in text
