"""Pin the counts and holds of capture/claude_code.py's run."""
from pathlib import Path

import pytest

from capture import claude_code
from capture import sessionnote
from tests.capture.test_claude_code import agent, load, notes_in, specstory, user, write


@pytest.fixture
def novel(tmp_path, monkeypatch):
    """Make a repo named Novel with a SpecStory history folder, set as the only input."""
    history = tmp_path / "Novel" / ".specstory" / "history"
    history.mkdir(parents=True)
    monkeypatch.setenv("BONSAI_SPECSTORY_DIRS", str(history))
    return history


def run(**options):
    """Run the SpecStory reader on the test settings, as the other claude_code tests do."""
    return claude_code.run(load(), today="2026-11-19", host="testhost", **options)


def test_a_session_with_an_unreadable_known_file_waits_and_counts_as_failed(settings, novel,
                                                                             monkeypatch):
    """A session with an unreadable known file waits and counts as failed."""
    first = write(novel, "2026-11-10_15-00-00Z-a.md", specstory(body=user("a") + agent("A.")))
    assert run().counts["new"] == 1
    write(novel, "2026-11-11_09-00-00Z-a.md",
          specstory(body=user("more", when="2026-11-11 09:00:00Z")
                    + agent("More.", when="2026-11-11 09:01:00Z")))
    real = sessionnote.FileCursor.stamp

    def locked(path):
        """Fail for the file the cursor already knows, and stamp the rest as usual."""
        if Path(path) == first:
            raise PermissionError("locked by sync")
        return real(path)
    monkeypatch.setattr(sessionnote.FileCursor, "stamp", staticmethod(locked))
    report = run()
    assert report.counts["unreadable files"] == 1 and report.counts["failed"] == 1
    assert report.counts["updated"] == 0 and report.read == 0
    monkeypatch.setattr(sessionnote.FileCursor, "stamp", staticmethod(real))
    assert run().counts["updated"] == 1                     # the next run reads the whole session


def test_a_codex_cli_session_left_to_capture_codex_is_counted_by_name(settings, novel, tmp_path,
                                                                      monkeypatch):
    """A Codex CLI session left to Codex capture is counted by name."""
    thread_id = "0f00d001-aaaa-7bbb-8ccc-000000000001"
    write(novel, "2026-11-10_15-00-00Z-c.md",
          specstory(sid=thread_id, kind="Codex CLI", body=user("c") + agent("C.")))
    sessions = tmp_path / "codex-sessions" / "2026" / "11" / "10"
    sessions.mkdir(parents=True)
    (sessions / f"rollout-2026-11-10T10-00-00-{thread_id}.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setenv("BONSAI_CODEX_SESSIONS", str(tmp_path / "codex-sessions"))
    report = run()
    assert report.counts["codex-cli left to capture codex"] == 1
    assert report.kinds["codex-cli"] == 1 and report.read == 0


def test_the_report_counts_bytes_read_and_names_a_file_with_no_header(settings, novel):
    """The report counts bytes read and names a file with no header."""
    good = write(novel, "2026-11-10_15-00-00Z-a.md", specstory(body=user("a") + agent("A.")))
    write(novel, "2026-11-10_15-00-00Z-x.md", "# just some markdown\n")
    report = run()
    assert report.source_bytes == good.stat().st_size
    assert "no session header: 2026-11-10_15-00-00Z-x.md" in report.notes_
    assert report.files == 2 and report.changed_files == 2 and report.sessions == 1
    assert len(notes_in(settings)) == 1
