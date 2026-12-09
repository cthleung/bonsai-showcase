"""Check the night run end to end on made-up vaults, from copy runs to locks and caps."""
import datetime
import json
import os
import stat
import time

from common import config
from dream import digest, guards, night
from tests.dream.conftest import CHAT_REL, INBOX_REL

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
DAY = "2026-11-18"


def answer():
    """Return a made-up model answer with one proposal."""
    return {"proposals": [{"action": "add",
                           "target": "1 Projects/Garden/memory/tomatoes-by-the-fence.md",
                           "reason": "The user picked a spot", "sources": ["S1"],
                           "description": "where the tomatoes go",
                           "type": "project", "date": "2026-11-12",
                           "text": "Tomatoes go along the south fence."}]}


def test_copy_run_writes_the_digest_on_the_copy_only(settings, fake):
    """Check a copy run writes its digest and state on the copy and leaves the real vault alone."""
    claude = fake(answer())
    assert night.run(settings, on_copy=True, runner=claude, now=NOW) == 0
    copy = guards.dream_root(settings.state) / "vault-copy"
    assert (copy / "0 Inbox" / f"digest {DAY}.md").exists()
    assert not (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists()
    assert guards.rehearsed(settings.state)
    vault_state_dir = guards.vault_state_dir(settings.state, copy, settings.vault)
    assert vault_state_dir != guards.dream_root(settings.state)
    assert not (guards.dream_root(settings.state) / "state.json").exists()
    assert claude.calls[0][2] == guards.dream_root(settings.state) / "work"
    claude2 = fake(answer())
    assert night.run(settings, on_copy=True, runner=claude2, now=NOW) == 0
    assert len(claude2.calls) == 1, "a second copy run reads everything again"
    assert "^p01" in (copy / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8")


def test_a_second_copy_run_replaces_read_only_folders_and_files(settings, fake):
    """Check a second copy run replaces a copy whose folders and files are read-only."""
    # A sync client can mark vault folders read-only on Windows, and copytree keeps the mark
    ro_dir = settings.vault / "1 Projects" / "Garden" / "memory"
    ro_file = ro_dir / "water-in-the-morning.md"
    os.chmod(ro_file, stat.S_IREAD)
    os.chmod(ro_dir, stat.S_IREAD | stat.S_IEXEC)
    try:
        assert night.run(settings, on_copy=True, runner=fake(answer()), now=NOW) == 0
        assert night.run(settings, on_copy=True, runner=fake(answer()), now=NOW) == 0
        copy = guards.dream_root(settings.state) / "vault-copy"
        assert (copy / "1 Projects" / "Garden" / "memory" / "water-in-the-morning.md").exists()
    finally:
        os.chmod(ro_dir, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
        os.chmod(ro_file, stat.S_IWRITE | stat.S_IREAD)


def test_real_vault_refused_before_a_copy_run(settings, fake):
    """Check the real vault is refused until a copy run has finished cleanly."""
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW) == 2
    assert claude.calls == []


def test_full_night_then_nothing_new(settings, fake):
    """Check a full night writes its digest and state, and a second run finds nothing new."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW) == 0
    text = (settings.vault / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8")
    assert ("- [ ] add | 1 Projects/Garden/memory/tomatoes-by-the-fence.md | "
            "The user picked a spot | source: [[garden idea]] ^p01") in text
    assert "Read 1 chat and 1 inbox note on 2026-11-18: 1 proposal." in text
    night_state = guards.load_json(guards.dream_root(settings.state) / "state.json", {})
    assert (
        set(night_state["seen"]) == {CHAT_REL, INBOX_REL}
        and night_state["watermark"] == "2026-11-18T03:00:00"
    )
    assert night.run(settings, runner=claude, now=NOW) == 0
    assert len(claude.calls) == 1   # nothing new the second time


def test_ticks_are_applied_at_the_start_of_the_next_night(settings, fake):
    """Check a ticked box is applied at the start of the next night."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    night.run(settings, runner=fake(answer()), now=NOW)
    path = settings.vault / "0 Inbox" / f"digest {DAY}.md"
    path.write_text(path.read_text(encoding="utf-8").replace("- [ ] add", "- [x] add"),
                    encoding="utf-8")
    night.run(settings, runner=fake(), now=NOW + datetime.timedelta(days=1))
    assert (settings.vault / "1 Projects/Garden/memory/tomatoes-by-the-fence.md").exists()
    assert (settings.state / "vault-history" / "HEAD").exists()


def test_dry_run_writes_nothing_and_moves_no_watermark(settings, fake, capsys):
    """Check a dry run prints the digest and writes nothing."""
    claude = fake(answer())
    assert night.run(settings, dry_run=True, runner=claude, now=NOW) == 0
    assert "- [ ] add" in capsys.readouterr().out
    assert not (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists()
    assert not (guards.dream_root(settings.state) / "state.json").exists()


def test_stop_file_stops_it(settings, fake):
    """Check a STOP file in the inbox or in the dream folder stops the night."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    (settings.vault / "0 Inbox" / "STOP dream.md").write_text("", encoding="utf-8")
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW) == 2 and claude.calls == []
    (settings.vault / "0 Inbox" / "STOP dream.md").unlink()
    (guards.dream_root(settings.state) / "STOP").write_text("", encoding="utf-8")
    assert night.run(settings, runner=claude, now=NOW) == 2 and claude.calls == []


def test_lock_held_by_a_live_run_stops_a_second(settings, fake):
    """Check a live run's lock stops a second night, and a lock seven hours old doesn't."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    lock = guards.dream_root(settings.state) / "lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "started": NOW.isoformat()}), encoding="utf-8")
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW) == 2 and claude.calls == []
    lock.write_text(json.dumps({"pid": os.getpid(),
                                "started": (NOW - datetime.timedelta(hours=7)).isoformat()}),
                    encoding="utf-8")
    seven_hours_ago = time.time() - 7 * 3600     # the lock's age is the file's own time now
    os.utime(lock, (seven_hours_ago, seven_hours_ago))
    assert night.run(settings, runner=claude, now=NOW) == 0 and not lock.exists()


def test_only_the_pc_runs_it(settings, fake):
    """Check a night on the Mac is refused."""
    mac = config.Config(
        vault=settings.vault, state=settings.state, machine="mac"
    )
    assert night.run(mac, on_copy=True, runner=fake(answer()), now=NOW) == 2


def test_cap_reached_means_no_digest_and_notes_wait(settings, fake):
    """Check a spent cap means no model call, no digest and no state change."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    guards.Budget(settings.state, DAY, 1.0).add(1.0)
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW, cap_usd=1.0) == 1
    assert claude.calls == []
    assert not (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists()
    assert not (guards.dream_root(settings.state) / "state.json").exists()


def test_empty_answer_still_writes_a_short_digest(settings, fake):
    """Check an empty answer still writes a short digest that passes its own check."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    assert night.run(settings, runner=fake({"proposals": []}), now=NOW) == 0
    text = (settings.vault / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8")
    assert "0 proposals" in text and "- [ ]" not in text and digest.check_digest(text) == []
