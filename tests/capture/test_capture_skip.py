"""Check that chats moved out of the vault never come back through capture.

The skip list stops the export importer, and write_chat leaves an archived note alone. The tests
use made-up chats, with no network.
"""
import shutil

from capture import chatgpt_export
from capture.chatnote import Chat, Turn, write_chat
from common import capture_skip, notes
from tests.capture.test_chatgpt_export import ID_A, ID_B, export_conv, make_zip

JUNK = "conv-junkjunk-1"
KEEP = "conv-keepkeep-2"


def archive(settings, source, chat_id, label="junk"):
    """Archive one chat the way a sorting step does.

    That moves the note, sets excluded and adds the skip entry.
    """
    note_path = notes.find_chat_note(settings.vault, source, chat_id)
    meta, body = notes.read_note(note_path)
    meta.update(excluded=label, sorted="2026-11-19")
    dest = settings.vault / notes.EXCLUDED_DIR / label / note_path.name
    notes.write_note(dest, meta, body)
    note_path.unlink()
    capture_skip.add(
        settings.state, source, chat_id, {"label": label, "when": "2026-11-19", "note": "x"}
    )
    return dest


def chats_dir_files(settings):
    """Return every note under the vault's chats folder."""
    return sorted((settings.vault / notes.CHATS_DIR).rglob("*.md"))


def test_write_chat_leaves_an_archived_note_alone_without_the_skip_list(settings):
    """The Mac has no skip entry (BONSAI_STATE differs per computer), but the note is archived."""
    chat = Chat("chatgpt", JUNK, "Junk", "https://x.invalid", "2026-11-10", "2026-11-10",
                [Turn("q", "a", "2026-11-10")], "chatgpt-export")
    write_chat(settings, chat, {}, today="2026-11-10")
    dest = archive(settings, "chatgpt", JUNK)
    capture_skip.remove(settings.state, "chatgpt", JUNK)
    before = dest.read_bytes()
    chat.updated, chat.turns = "2026-11-15", chat.turns * 2
    path, wrote = write_chat(settings, chat, {}, today="2026-11-15", force=True)
    assert path == dest and not wrote and dest.read_bytes() == before
    assert chats_dir_files(settings) == []


def test_write_chat_on_the_skip_list_writes_nothing_even_with_no_note(settings):
    """Writing a chat that's on the skip list writes nothing, even when no note exists."""
    capture_skip.add(settings.state, "chatgpt", JUNK, {"label": "junk"})
    chat = Chat("chatgpt", JUNK, "Junk", "https://x.invalid", "2026-11-10", "2026-11-10",
                [Turn("q", "a", "2026-11-10")], "chatgpt-export")
    path, wrote = write_chat(settings, chat, {}, today="2026-11-10", force=True)
    assert not wrote and not path.exists() and chats_dir_files(settings) == []
    assert not (settings.state / "raw").exists()


def test_a_rewrite_keeps_the_sorted_date_and_the_written_by_line(settings):
    """A rewrite keeps the sorted date and the `written_by` line the user set by hand."""
    chat = Chat("chatgpt", KEEP, "Keep", "https://x.invalid", "2026-11-10", "2026-11-10",
                [Turn("q", "a", "2026-11-10")], "chatgpt-export")
    path, _ = write_chat(settings, chat, {}, today="2026-11-10")
    meta, body = notes.read_note(path)
    notes.write_note(path, {**meta, "sorted": "2026-11-19", "written_by": "user"}, body)
    chat.updated, chat.turns = "2026-11-20", chat.turns * 2
    assert write_chat(settings, chat, {}, today="2026-11-20")[1]
    assert notes.read_note(path)[0]["sorted"] == "2026-11-19"
    assert notes.read_note(path)[0]["written_by"] == "user"


def test_the_export_importer_skips_listed_chats(settings, tmp_path):
    """The export importer skips listed chats."""
    zip_path = make_zip(tmp_path / "export.zip", {"conversations.json": [
        export_conv(ID_A, "Junk", "2026-11-10"), export_conv(ID_B, "Keep", "2026-11-11")]})
    capture_skip.add(settings.state, "chatgpt", ID_A, {"label": "junk"})
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-19")
    assert report.counts["sorted-out"] == 1 and report.counts["new"] == 1
    assert notes.find_chat_note(settings.vault, "chatgpt", ID_A) is None
    assert notes.find_chat_note(settings.vault, "chatgpt", ID_B) is not None


def test_find_chat_note_finds_an_archived_note_and_checks_its_source(settings):
    """find_chat_note finds an archived note and checks its source."""
    chat = Chat("chatgpt", JUNK, "Junk", "https://x.invalid", "2026-11-10", "2026-11-10",
                [Turn("q", "a", "2026-11-10")], "chatgpt-export")
    write_chat(settings, chat, {}, today="2026-11-10")
    dest = archive(settings, "chatgpt", JUNK)
    shutil.rmtree(settings.vault / notes.CHATS_DIR)            # no chatgpt folder left at all
    assert notes.find_chat_note(settings.vault, "chatgpt", JUNK) == dest
    assert notes.find_chat_note(settings.vault, "claude", JUNK) is None
    assert notes.is_excluded(settings.vault, dest)
