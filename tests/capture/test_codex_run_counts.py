"""Pin the counts and holds of capture/codex.py's run that other Codex tests leave open."""
from pathlib import Path

import pytest

from capture import codex
from capture import sessionnote
from tests.capture.test_codex import SUB, TID, Rollout, basic, codex_notes, load


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """Make a Codex sessions folder and set it as the only input."""
    root = tmp_path / "codex-home" / "sessions"
    root.mkdir(parents=True)
    monkeypatch.setenv("BONSAI_CODEX_SESSIONS", str(root))
    return root


def run(**options):
    """Run the Codex reader on the test settings, as the other Codex tests do."""
    return codex.run(load(), today="2026-11-19", host="testhost", **options)


def test_the_report_counts_files_bytes_and_subagent_threads(settings, sessions):
    """The report counts files, bytes and subagent threads."""
    main = basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    sub = Rollout(thread=SUB, parent_thread_id=TID, source={"subagent": {"other": "guardian"}},
                  thread_source="guardian_review")
    sub.turn().user("review this action").say('{"risk_level":"low"}')
    sub_path = sub.write(sessions, f"rollout-2026-11-10T12-00-00-{SUB}.jsonl")
    report = run()
    assert report.files == 2 and report.changed_files == 2 and report.sessions == 2
    assert report.source_bytes == main.stat().st_size + sub_path.stat().st_size
    assert report.kinds["codex"] == 1 and report.kinds["codex subagent"] == 1
    assert report.counts["skipped"] == 1 and report.read == 2


def test_a_thread_with_no_turns_is_counted_as_empty(settings, sessions):
    """A thread with no turns is counted as empty."""
    Rollout().turn().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    report = run()
    assert report.counts["empty"] == 1 and report.counts["new"] == 0 and not codex_notes(settings)


def test_a_thread_with_an_unreadable_file_waits_and_counts_as_failed(
    settings, sessions, monkeypatch
):
    """A thread with an unreadable file waits and counts as failed."""
    first = basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    assert run().counts["new"] == 1
    later = Rollout(start="2026-11-10T16:00:00.000Z", ordinal=50).turn()
    later.user("one more thing").say("Done.")
    later.write(sessions, f"rollout-2026-11-10T16-00-00-{TID}.jsonl")
    real = sessionnote.FileCursor.stamp

    def locked(path):
        """Fail for the file the cursor already knows, and stamp the rest as usual."""
        if Path(path) == first:
            raise PermissionError("locked by sync")
        return real(path)
    monkeypatch.setattr(sessionnote.FileCursor, "stamp", staticmethod(locked))
    report = run()
    assert report.counts["unreadable files"] == 1 and report.counts["failed"] == 1
    assert report.read == 0 and report.counts["updated"] == 0


def test_a_dry_run_failure_goes_in_the_report_not_the_log(settings, sessions, monkeypatch):
    """A dry-run failure goes in the report, not in the log."""
    basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")

    def broken(segments, host, today, repos=None):
        """Fail the way a bad rollout would, with text that must never be shown."""
        raise ValueError("secret text")
    monkeypatch.setattr(codex, "build_session", broken)
    report = run(dry_run=True)
    assert report.counts["failed"] == 1
    assert f"thread {TID[:8]} failed (ValueError)" in report.notes_
    assert not (settings.state / "capture.log").exists()


def test_a_run_never_prints_its_secrets(settings, sessions):
    """A run never prints its secrets."""
    run_state = sessionnote.SessionRun(load(), "codex", today="2026-11-19", host="testhost")
    run_state.secrets = {"sk-made-up-value": "OPENAI_API_KEY"}
    assert "sk-made-up-value" not in repr(run_state)
