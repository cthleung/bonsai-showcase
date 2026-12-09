"""Share the fixtures that every capture test uses: a temp vault and no real agent sessions."""

import io
import sys

import pytest

from common import config


@pytest.fixture(autouse=True)
def no_real_sessions(tmp_path, monkeypatch):
    """Keep every capture test off the real agent sessions and the real repos.

    SpecStory history, Codex transcripts, Claude Code's own transcripts, the drop folder and the
    secret repos all point at folders that don't exist.
    """
    missing = tmp_path / "no-sessions-here"
    monkeypatch.setenv("BONSAI_SPECSTORY_DIRS", str(missing / "specstory" / "history"))
    monkeypatch.setenv("BONSAI_CODEX_SESSIONS", str(missing / "sessions"))
    # nor Claude Code's own transcripts, nor a real drop folder; the source stays off
    monkeypatch.setenv("BONSAI_CLAUDE_PROJECTS", str(missing / "claude-projects"))
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(missing / "claude-drop"))
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    monkeypatch.setenv("BONSAI_SECRET_REPOS", str(missing / "secret-repo"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    for key in ("BONSAI_SPECSTORY_AGENTS", "BONSAI_REPO_VISIBILITY", "CODEX_HOME"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def no_real_ingest_child(monkeypatch):
    """Keep every hourly capture test from starting the real `python -m ingest run`.

    The hook's child is swapped for a Python that exits at once, and its clock for 12:20, so the
    time to the next hourly start never limits a test by the hour it happens to run in.
    tests/capture/test_ingest_child.py puts its own commands and times in.
    """
    import datetime

    from capture import ingest_child
    monkeypatch.setattr(ingest_child, "COMMAND", (sys.executable, "-c", "pass"))
    monkeypatch.setattr(ingest_child, "read_now", lambda: datetime.datetime(2026, 1, 1, 12, 20))


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Return settings that point at a temp vault and state folder, never the real vault."""
    vault, state = tmp_path / "vault", tmp_path / "state"
    vault.mkdir()
    monkeypatch.setenv("BONSAI_VAULT", str(vault))
    monkeypatch.setenv("BONSAI_STATE", str(state))
    monkeypatch.setenv("BONSAI_MACHINE", "win")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    return config.load().require()


@pytest.fixture
def ascii_console(monkeypatch):
    """Return a function that swaps stdout for an ASCII console and returns a reader for it.

    Windows gives a redirected stdout cp1252 when PYTHONUTF8 isn't set, where one emoji stops a
    capture command with UnicodeEncodeError unless capture switches stdout to UTF-8 first.
    The test calls it in its own body, because pytest puts its capture back on sys.stdout after
    the fixtures run, and the reader decodes UTF-8 because capture switches to it.
    """
    def use_ascii_console():
        """Swap stdout for an ASCII console and return a function that reads what it printed."""
        raw_bytes = io.BytesIO()
        console = io.TextIOWrapper(raw_bytes, encoding="ascii")
        monkeypatch.setattr(sys, "stdout", console)

        def read_printed() -> str:
            """Return everything printed so far."""
            console.flush()
            return raw_bytes.getvalue().decode("utf-8")
        return read_printed
    return use_ascii_console
