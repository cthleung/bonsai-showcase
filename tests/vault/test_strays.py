"""The check for files in the vault that aren't notes."""

import json
import os
import subprocess
import sys

import pytest

from dream import apply
from dream import night as dream_night
from night import run as night_run
from vault import strays


def make_file(root, relative: str, text: str = "x"):
    """Write one file under a temp vault, making its folders."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_notes_and_obsidian_files_are_not_strays(tmp_path):
    """Check notes and Obsidian's own files are not strays."""
    make_file(tmp_path, "1 Projects/a.md")
    make_file(tmp_path, "1 Projects/board.canvas")
    make_file(tmp_path, "Tasks/tasks.base")
    make_file(tmp_path, "3 Resources/chats/chatgpt/2026/b.MD")
    assert strays.find_strays(tmp_path) == []


def test_a_photo_and_a_leftover_json_are_strays_in_name_order(tmp_path):
    """Check a photo and a leftover JSON file are strays, listed in name order."""
    make_file(tmp_path, "1 Projects/Bonsai/manifesto photos/photo.jpg")
    make_file(tmp_path, "3 Resources/chats/google-ai-mode/2026/probe.json")
    assert strays.find_strays(tmp_path) == [
        "1 Projects/Bonsai/manifesto photos/photo.jpg",
        "3 Resources/chats/google-ai-mode/2026/probe.json",
    ]


def test_dot_folders_dot_files_and_junk_are_left_alone(tmp_path):
    """Check dot folders, dot files and junk names are left alone."""
    make_file(tmp_path, ".obsidian-win/plugins/tasknotes/main.js")
    make_file(tmp_path, ".trash/old.png")
    make_file(tmp_path, "0 Inbox/.DS_Store")
    make_file(tmp_path, "0 Inbox/desktop.ini")
    make_file(tmp_path, "0 Inbox/~$draft.docx")
    make_file(tmp_path, "0 Inbox/.note.md.1234.tmp")
    make_file(tmp_path, "0 Inbox/note.tmp")
    assert strays.find_strays(tmp_path) == []


def test_the_junk_names_cover_the_snapshot_file_patterns():
    """Check every file pattern the snapshot excludes is also a junk name or a dot name."""
    file_patterns = [pattern for pattern in apply.EXCLUDES if not pattern.endswith("/")]
    for pattern in file_patterns:
        covered = pattern.startswith(".") or pattern in strays.JUNK_NAMES
        assert covered, f"{pattern} is in dream/apply.py EXCLUDES but not in vault/strays.py"


def test_the_record_holds_tonight_and_only_new_strays_are_unreported(tmp_path):
    """Check the record holds tonight's strays, so only new ones are unreported."""
    state = tmp_path / "state"
    assert strays.unreported(state, ["a.jpg", "b.mp4"]) == ["a.jpg", "b.mp4"]
    strays.remember(state, ["a.jpg", "b.mp4"])
    assert strays.unreported(state, ["a.jpg", "b.mp4", "c.pdf"]) == ["c.pdf"]
    strays.remember(state, ["c.pdf"])
    assert json.loads((state / strays.SEEN_FILE).read_text(encoding="utf-8")) == ["c.pdf"]
    assert strays.unreported(state, ["a.jpg"]) == ["a.jpg"]


def test_a_broken_record_counts_every_stray_as_new(tmp_path):
    """Check a broken record counts every stray as new."""
    state = tmp_path / "state"
    (state / strays.SEEN_FILE).parent.mkdir(parents=True)
    (state / strays.SEEN_FILE).write_text("{not json", encoding="utf-8")
    assert strays.unreported(state, ["a.jpg"]) == ["a.jpg"]


class Settings:
    """The three settings the real report needs, pointed at a temp folder."""

    def __init__(self, root):
        """Point the vault and state at folders in this root, with the inbox name win."""
        self.vault, self.state, self.inbox_name = root / "vault", root / "state", "win"


def test_the_real_report_writes_the_note_then_the_record_and_clears_it(tmp_path):
    """Check the real report writes the note, then the record, and clears it when the strays go."""
    settings = Settings(tmp_path)
    assert night_run.report_strays(settings, ["1 Projects/photo.jpg"]) == ["1 Projects/photo.jpg"]
    inbox = list((settings.vault / "0 Inbox" / "win").glob("*.md"))
    assert len(inbox) == 1 and "1 Projects/photo.jpg" in inbox[0].read_text(encoding="utf-8")
    assert night_run.report_strays(settings, ["1 Projects/photo.jpg"]) == []
    assert len(list((settings.vault / "0 Inbox" / "win").glob("*.md"))) == 1
    assert night_run.report_strays(settings, []) == []
    assert night_run.report_strays(settings, ["1 Projects/photo.jpg"]) == ["1 Projects/photo.jpg"]


def test_a_note_that_fails_leaves_the_strays_unreported(tmp_path, monkeypatch):
    """Check a note that can't be written leaves the strays unreported."""
    settings = Settings(tmp_path)

    def locked(*args, **kwargs):
        """Fail the way a file that a sync client holds does."""
        raise PermissionError("a sync client holds the file")

    monkeypatch.setattr(strays, "write_notice", locked)
    with pytest.raises(PermissionError):
        night_run.report_strays(settings, ["a.jpg"])
    assert strays.unreported(settings.state, ["a.jpg"]) == ["a.jpg"]


def test_a_second_note_on_the_same_day_gets_its_own_file(tmp_path):
    """Check a second note on the same day gets its own file name."""
    settings = Settings(tmp_path)
    first = strays.write_notice(settings, ["a.jpg"], today="2026-11-22")
    second = strays.write_notice(settings, ["b.mp4"], today="2026-11-22")
    assert first != second and second.name == "files that aren't notes 2026-11-22 (2).md"
    assert "a.jpg" in first.read_text(encoding="utf-8")


def test_a_folder_the_walk_cannot_list_raises(tmp_path, monkeypatch):
    """Check a folder the walk can't list raises instead of being skipped."""
    make_file(tmp_path, "1 Projects/photo.jpg")

    def refuse(path):
        """Fail the way a folder without permission does."""
        raise PermissionError(path)

    monkeypatch.setattr(os, "scandir", refuse)
    with pytest.raises(PermissionError):
        strays.find_strays(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS junctions are Windows only")
def test_a_junction_out_of_the_vault_is_not_followed(tmp_path):
    """Check a junction that leads out of the vault is not followed."""
    vault_root, outside = tmp_path / "vault", tmp_path / "outside"
    make_file(outside, "sub/pic.png")
    vault_root.mkdir()
    link = vault_root / "link"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True,
                   capture_output=True)
    try:
        assert strays.find_strays(vault_root) == []
    finally:
        subprocess.run(["cmd", "/c", "rmdir", str(link)], check=True, capture_output=True)


def test_the_dream_copy_leaves_out_the_snapshot_junk_names():
    """Check the dream's copy leaves out the junk names the snapshot excludes."""
    file_patterns = [pattern for pattern in apply.EXCLUDES if not pattern.endswith("/")]
    sample_names = {"*.tmp": "a.tmp", ".*.tmp": ".a.tmp", "desktop.ini": "desktop.ini",
                    ".DS_Store": ".DS_Store", "Icon?": "Icon\r", "~$*": "~$draft.docx"}
    names = [sample_names[pattern] for pattern in file_patterns]
    assert set(dream_night.COPY_IGNORE("vault", names)) == set(names)


def test_the_notice_lists_each_stray_in_this_computers_inbox(tmp_path):
    """Check the notice lists each stray, and lands in this computer's inbox."""
    class Settings:
        vault = tmp_path / "vault"
        inbox_name = "win"

    path = strays.write_notice(Settings, ["1 Projects/photo.jpg"], today="2026-11-22")
    assert path == tmp_path / "vault" / "0 Inbox" / "win" / "files that aren't notes 2026-11-22.md"
    text = path.read_text(encoding="utf-8")
    assert "visibility: private" in text and "- `1 Projects/photo.jpg`" in text


def test_the_mac_folder_icon_file_is_junk():
    """Check the Mac's folder icon file counts as junk."""
    assert strays.is_note_or_junk("Icon\r")
