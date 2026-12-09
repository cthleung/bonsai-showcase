"""The capture log, and the newest-note reader that `capture status` and the night run share."""
import os

from capture import status
from common import notes


def test_log_is_scrubbed(settings):
    """The log is scrubbed of keys."""
    fake = "sk-ant-" + "y" * 30
    status.log(settings, f"oops {fake}")
    assert fake not in (settings.state / "capture.log").read_text(encoding="utf-8")


def test_log_adds_one_stamped_line_each_time(settings):
    """Each call adds one line that starts with the time, and a line's own newlines are trimmed."""
    status.log(settings, "codex: first\n")
    status.log(settings, "codex: second")
    lines = (settings.state / "capture.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0][4] == "-" and lines[0].endswith(" codex: first")
    assert lines[1].endswith(" codex: second")


def make_note(settings, source: str, name: str, stamp: float):
    """Write a chat note under a source's folder and set its file time."""
    path = settings.vault / notes.CHATS_DIR / source / name
    notes.write_note(path, {"title": name}, "body")
    os.utime(path, (stamp, stamp))
    return path


def test_newest_notes_gives_each_sources_latest_file_time(settings):
    """Each source's folder name maps to the newest file time in it, in any subfolder."""
    make_note(settings, "chatgpt", "a.md", 1_700_000_000)
    make_note(settings, "chatgpt", "2026/b.md", 1_700_000_500)
    make_note(settings, "codex", "c.md", 1_700_000_100)
    assert status.newest_notes(settings.vault) == {"chatgpt": 1_700_000_500, "codex": 1_700_000_100}


def test_newest_notes_skips_hidden_folders_and_loose_files(settings):
    """A hidden folder and a file next to the source folders count for nothing."""
    make_note(settings, ".hidden", "a.md", 1_700_000_000)
    (settings.vault / notes.CHATS_DIR / "stray.md").write_text("x", encoding="utf-8")
    assert status.newest_notes(settings.vault) == {}


def test_newest_notes_is_empty_with_no_chats_folder(tmp_path):
    """A vault with no chats folder yet has no newest notes."""
    assert status.newest_notes(tmp_path) == {}


def test_note_time_is_none_for_a_missing_file_or_a_folder(tmp_path):
    """A folder, or a file that's gone, has no change time."""
    assert status.note_time(tmp_path) is None
    assert status.note_time(tmp_path / "gone.md") is None
