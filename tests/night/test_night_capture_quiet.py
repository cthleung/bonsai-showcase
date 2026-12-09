"""The night run's warning when capture has gone quiet, and the reader behind it."""

import datetime
import os

import night.run
from capture import status
from common import notes
from tests.night.test_night import Clock, make_night, settings  # noqa: F401  (a fixture)

NOW = Clock().current_time   # the made-up night the night tests use, 2026-11-20 03:30


def night_log(config) -> str:
    """Return what the night wrote to its log."""
    path = config.state / "night-run.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def write_chat_note(vault, source: str, name: str, when: datetime.datetime):
    """Write one chat note under a source's folder and set its file time."""
    folder = vault / notes.CHATS_DIR / source / str(when.year)
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / name
    note.write_text("---\ntitle: x\n---\nbody\n", encoding="utf-8")
    os.utime(note, (when.timestamp(), when.timestamp()))
    return note


def test_the_reader_gives_each_source_its_newest_note(settings):
    """Check the reader gives each source the time of its newest chat note."""
    write_chat_note(settings.vault, "chatgpt", "old.md", NOW - datetime.timedelta(days=3))
    write_chat_note(settings.vault, "chatgpt", "new.md", NOW - datetime.timedelta(hours=2))
    write_chat_note(settings.vault, "codex", "one.md", NOW - datetime.timedelta(days=1))
    newest = status.newest_notes(settings.vault)
    assert set(newest) == {"chatgpt", "codex"}
    assert newest["chatgpt"] == (NOW - datetime.timedelta(hours=2)).timestamp()


def test_a_missing_chats_folder_and_a_dot_folder_give_nothing(settings):
    """Check a missing chats folder and a folder starting with a dot give no sources."""
    assert status.newest_notes(settings.vault) == {}
    write_chat_note(settings.vault, ".trash", "x.md", NOW)
    assert status.newest_notes(settings.vault) == {}


def test_a_quiet_day_logs_a_warning_naming_each_source(settings):
    """Check a day with no new note logs a warning that names each source and its newest note."""
    write_chat_note(settings.vault, "chatgpt", "a.md", NOW - datetime.timedelta(hours=30))
    write_chat_note(settings.vault, "claude-code", "b.md", NOW - datetime.timedelta(hours=26))
    calls = []
    assert make_night(settings, calls, clock=Clock()).run() == 0
    text = night_log(settings)
    assert "capture: warning, no source has written a chat note in 26 hours" in text
    assert "chatgpt 2026-11-18 21:30" in text and "claude-code 2026-11-19 01:30" in text


def test_a_source_that_wrote_today_means_no_warning(settings):
    """Check one source with a note from the last day keeps the warning off."""
    write_chat_note(settings.vault, "chatgpt", "a.md", NOW - datetime.timedelta(days=5))
    write_chat_note(settings.vault, "claude-code", "b.md", NOW - datetime.timedelta(hours=3))
    calls = []
    make_night(settings, calls, clock=Clock()).run()
    assert "capture: warning" not in night_log(settings)


def test_an_empty_vault_says_so(settings):
    """Check a vault with no chat notes yet gets its own warning."""
    calls = []
    make_night(settings, calls, clock=Clock()).run()
    assert "capture: warning, the vault has no chat notes yet" in night_log(settings)


def test_a_reader_that_fails_never_fails_the_night(settings):
    """Check a reader that raises is logged and the night still ends with exit code 0."""
    def broken(vault):
        """Raise the PermissionError a synced folder gives when it says no."""
        raise PermissionError("the synced folder says no")

    calls = []
    assert make_night(settings, calls, clock=Clock(), newest_notes=broken).run() == 0
    expected = "capture: couldn't read when the chat notes last changed (PermissionError)"
    assert expected in night_log(settings)


def test_the_line_lists_sources_in_name_order():
    """Check the warning line lists the sources in name order."""
    stamp = datetime.datetime(2026, 11, 21, 9, 5).timestamp()
    line = night.run.newest_notes_line({"codex": stamp, "chatgpt": stamp})
    assert line == "chatgpt 2026-11-21 09:05, codex 2026-11-21 09:05"


def test_the_reader_ignores_other_files_empty_folders_and_the_archive(settings):
    """Check the reader skips stray files, empty folders, note-like folders and the archive."""
    write_chat_note(settings.vault, "chatgpt", "a.md", NOW - datetime.timedelta(days=2))
    (settings.vault / notes.CHATS_DIR / "chatgpt" / "stray.json").write_text("{}", encoding="utf-8")
    (settings.vault / notes.CHATS_DIR / "claude").mkdir(parents=True)
    (settings.vault / notes.CHATS_DIR / "chatgpt" / "folder.md").mkdir()
    archived = settings.vault / notes.EXCLUDED_DIR / "riley" / "b.md"
    archived.parent.mkdir(parents=True)
    archived.write_text("---\ntitle: x\n---\nbody\n", encoding="utf-8")
    newest = status.newest_notes(settings.vault)
    assert set(newest) == {"chatgpt"}
    assert newest["chatgpt"] == (NOW - datetime.timedelta(days=2)).timestamp()


def test_a_note_that_vanishes_mid_walk_is_skipped(settings, monkeypatch):
    """Check a note deleted while the reader walks the folder is skipped."""
    write_chat_note(settings.vault, "chatgpt", "a.md", NOW - datetime.timedelta(hours=5))
    gone = write_chat_note(settings.vault, "chatgpt", "b.md", NOW)
    real_stat = type(gone).stat

    def stat_or_gone(path, *args, **kwargs):
        """Raise FileNotFoundError for b.md and stat every other path as usual."""
        if path.name == "b.md" and not kwargs:
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(type(gone), "stat", stat_or_gone)
    newest = status.newest_notes(settings.vault)
    assert newest["chatgpt"] == (NOW - datetime.timedelta(hours=5)).timestamp()


def test_exactly_a_day_is_quiet_enough_only_once_it_has_passed(settings):
    """Check a note exactly 24 hours old gives no warning and one second older does."""
    note = write_chat_note(settings.vault, "chatgpt", "a.md", NOW - datetime.timedelta(hours=24))
    make_night(settings, [], clock=Clock()).run()
    assert "capture: warning, no source" not in night_log(settings)
    stamp = (NOW - datetime.timedelta(hours=24, seconds=1)).timestamp()
    os.utime(note, (stamp, stamp))
    make_night(settings, [], clock=Clock()).run()
    assert "capture: warning, no source has written a chat note in 24 hours" in night_log(settings)
