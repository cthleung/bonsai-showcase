"""Check the ChatGPT export import against small made-up exports built here.

The exports are a ZIP or a folder. The tests use no real export and no network.
"""
import json
import zipfile

import pytest

from capture import __main__ as cli
from capture import chatgpt_export
from capture.chatnote import Chat, Turn, write_chat
from capture.pull import Cursor
from common import notes
from tests.capture.test_chatgpt_parse import ts

ID_A = "aaaaaaaa-1111-4000-8000-000000000001"
ID_B = "bbbbbbbb-2222-4000-8000-000000000002"
ID_C = "cccccccc-3333-4000-8000-000000000003"
ID_BAD = "dddddddd-4444-4000-8000-000000000004"


def node(nid, parent, children, role=None, text=None, created=None, parts=None, metadata=None):
    """Build one node of an exported conversation tree."""
    entry = {"id": nid, "parent": parent, "children": children, "message": None}
    if role:
        entry["message"] = {"id": nid, "author": {"role": role}, "create_time": created,
                        "content": {"content_type": "text", "parts": parts or [text]},
                        "metadata": metadata or {}}
    return entry


def export_conv(chat_id, title, day, turns=1, hour=12, **extra):
    """Build a conversation shaped like the export: the web tree plus the export's own fields."""
    updated = ts(day, hour)
    nodes = [node("root", None, ["u0"])]
    for number in range(turns):
        nodes.append(
            node(
                f"u{number}",
                "root" if number == 0 else f"a{number - 1}",
                [f"a{number}"],
                "user",
                f"question {number}",
                updated,
            )
        )
        nodes.append(
            node(
                f"a{number}",
                f"u{number}",
                [f"u{number + 1}"] if number + 1 < turns else [],
                "assistant",
                f"answer {number}",
                updated,
                metadata={"model_slug": "gpt-test"},
            )
        )
    conv = {
        "title": title,
        "create_time": ts(day, 9),
        "update_time": updated,
        "mapping": {entry["id"]: entry for entry in nodes},
        "current_node": f"a{turns - 1}",
        "conversation_id": chat_id,
        "id": chat_id,
        "is_archived": False,
        "gizmo_id": None,
        "gizmo_type": None,
    }
    conv.update(extra)
    return conv


def make_zip(path, files: dict, assets=()):
    """Write a ZIP holding the given JSON files and asset files, and return its path."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data if isinstance(data, str) else json.dumps(data))
        for name in assets:
            archive.writestr(name, b"fake bytes")
    return path


def split_export(tmp_path, a_day="2026-11-10", name="export.zip"):
    """Two shards and a manifest, the newer export layout."""
    ramen_chat = export_conv(ID_A, "Ramen", a_day, turns=2)
    project_chat = export_conv(
        ID_B,
        "Project chat",
        "2026-11-11",
        gizmo_id="g-p-123abc",
        gizmo_type="snorlax",
        conversation_template_id="g-p-123abc",
    )
    archived_chat = export_conv(ID_C, "Archived chat", "2026-11-09", is_archived=True)
    archived_chat["mapping"]["u0"]["message"]["metadata"]["attachments"] = [
        {"id": "file-x", "name": "menu.pdf"}
    ]
    return make_zip(tmp_path / name, {
        "conversations-000.json": [ramen_chat, project_chat],
        "conversations-001.json": [archived_chat],
        "export_manifest.json": {"export_files": [{"path": "conversations-000.json"},
                                                  {"path": "conversations-001.json"}]},
        "chat.html": "<html></html>",
    }, assets=["file-AbC123-menu.pdf", "dalle-generations/pic.webp"])


def snapshot(root):
    """Return every file under the folder as a path-to-bytes dict, so runs can be compared."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def note_of(settings, chat_id):
    """Return the vault note for a ChatGPT chat ID."""
    return notes.find_chat_note(settings.vault, "chatgpt", chat_id)


# --- reading the export ----------------------------------------------------------------------

def test_split_files_are_all_read(settings, tmp_path):
    """All the split files are read."""
    report = chatgpt_export.import_export(settings, split_export(tmp_path), today="2026-11-18")
    assert report.files == ["conversations-000.json", "conversations-001.json"]
    assert report.counts["new"] == 3 and report.total == 3
    for chat_id in (ID_A, ID_B, ID_C):
        meta, _ = notes.read_note(note_of(settings, chat_id))
        assert meta["capture"] == "chatgpt-export" and meta["chat_id"] == chat_id
        assert meta["visibility"] == "private" and "project" not in meta
        assert (settings.state / meta["raw"]).exists()
    assert not list(settings.vault.rglob("*.zip")) and not list(settings.vault.rglob("*.json"))


def test_shard_number_order_and_single_file_layout(tmp_path):
    """Shards are read in number order, and the single-file layout works too."""
    names = [
        "x/conversations-010.json",
        "x/conversations-002.json",
        "x/conversations-1.json",
        "chat.html",
    ]
    assert chatgpt_export.conversation_files(names) == [
        "x/conversations-1.json", "x/conversations-002.json", "x/conversations-010.json"]
    assert chatgpt_export.conversation_files(["conversations.json", "user.json"]) == [
        "conversations.json"
    ]


def test_old_single_file_export_and_a_folder_both_work(settings, tmp_path):
    """An old single-file export and a folder both work."""
    folder = tmp_path / "unzipped"
    (folder / "nested").mkdir(parents=True)
    (folder / "nested" / "conversations.json").write_text(
        json.dumps([export_conv(ID_A, "Ramen", "2026-11-10")]), encoding="utf-8")
    report = chatgpt_export.import_export(settings, folder, today="2026-11-18")
    assert report.counts["new"] == 1 and note_of(settings, ID_A)


def test_note_body_matches_the_chat_note_format(settings, tmp_path):
    """The note body matches the chat note format."""
    chatgpt_export.import_export(settings, split_export(tmp_path), today="2026-11-18")
    meta, body = notes.read_note(note_of(settings, ID_A))
    assert (
        meta["message_count"] == 2
        and meta["model"] == "gpt-test"
        and meta["updated"] == "2026-11-10"
    )
    assert meta["url"] == f"https://chatgpt.com/c/{ID_A}"
    assert "## 1. You (2026-11-10)\n\nquestion 0\n\n### ChatGPT\n\nanswer 0" in body
    _, archived = notes.read_note(note_of(settings, ID_C))
    assert "[file: menu.pdf]" in archived


def test_keys_are_scrubbed_in_note_and_raw(settings, tmp_path):
    """Keys are scrubbed in the note and in the raw file."""
    fake = "sk-" + "y" * 30
    conv = export_conv(ID_A, "Keys", "2026-11-10")
    conv["mapping"]["u0"]["message"]["content"]["parts"] = [f"my key is {fake}"]
    chatgpt_export.import_export(
        settings, make_zip(tmp_path / "e.zip", {"conversations.json": [conv]}), today="2026-11-18"
    )
    path = note_of(settings, ID_A)
    raw = settings.state / notes.read_note(path)[0]["raw"]
    assert fake not in path.read_text(encoding="utf-8") and fake not in raw.read_text(
        encoding="utf-8"
    )


# --- dedupe, reruns and never rolling back ---------------------------------------------------

def test_rerun_changes_nothing(settings, tmp_path):
    """A rerun changes nothing."""
    zip_path = split_export(tmp_path)
    chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    before = snapshot(settings.vault), snapshot(settings.state)
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-19")
    assert report.counts["unchanged"] == 3 and report.counts["new"] == report.counts["updated"] == 0
    assert not report.cursor_changed
    assert (snapshot(settings.vault), snapshot(settings.state)) == before
    assert len(list((settings.vault / "3 Resources/chats/chatgpt").rglob("*.md"))) == 3


def test_a_chat_in_two_shards_keeps_its_newest_copy(settings, tmp_path):
    """A chat in two shards keeps its newest copy."""
    old = export_conv(ID_A, "Old title", "2026-11-10")
    new = export_conv(ID_A, "New title", "2026-11-12", turns=2)
    zip_path = make_zip(
        tmp_path / "e.zip", {"conversations-000.json": [new], "conversations-001.json": [old]}
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.duplicates == 1 and report.counts["new"] == 1
    meta, _ = notes.read_note(note_of(settings, ID_A))
    assert meta["title"] == "New title" and meta["message_count"] == 2


def test_older_export_never_rolls_back_a_newer_note(settings, tmp_path):
    """An older export never rolls back a newer note."""
    newer = make_zip(
        tmp_path / "new.zip",
        {"conversations.json": [export_conv(ID_A, "Ramen", "2026-11-12", turns=3)]},
    )
    older = make_zip(
        tmp_path / "old.zip",
        {"conversations.json": [export_conv(ID_A, "Ramen", "2026-11-10", turns=1)]},
    )
    chatgpt_export.import_export(settings, newer, today="2026-11-18")
    path = note_of(settings, ID_A)
    before = path.read_text(encoding="utf-8"), snapshot(settings.state)
    report = chatgpt_export.import_export(settings, older, today="2026-11-19")
    assert report.counts["skipped-older"] == 1 and report.counts["updated"] == 0
    assert (path.read_text(encoding="utf-8"), snapshot(settings.state)) == before
    assert Cursor(settings, "chatgpt").chats[ID_A] == ts("2026-11-12")


def test_older_export_never_rolls_back_a_newer_note(settings, tmp_path):
    """A note written by an earlier capture on another computer has no cursor entry here."""
    earlier = Chat(
        source="chatgpt",
        chat_id=ID_A,
        title="Ramen earlier",
        url=f"https://chatgpt.com/c/{ID_A}",
        created="2026-11-10",
        updated="2026-11-14",
        capture="chatgpt-export",
        turns=[
            Turn(prompt=f"q{number}", answer=f"a{number}", date="2026-11-14") for number in range(4)
        ],
    )
    path, _ = write_chat(settings, earlier, {"earlier": True}, today="2026-11-14")
    before = path.read_text(encoding="utf-8")
    report = chatgpt_export.import_export(
        settings,
        make_zip(
            tmp_path / "e.zip", {"conversations.json": [export_conv(ID_A, "Ramen", "2026-11-12")]}
        ),
        today="2026-11-18",
    )
    assert report.counts["skipped-older"] == 1
    assert path.read_text(encoding="utf-8") == before
    assert ID_A not in Cursor(settings, "chatgpt").chats


def test_same_day_with_no_cursor_entry_goes_by_turn_count(settings, tmp_path):
    """On the same day with no cursor entry, the chat with more turns wins."""
    earlier = Chat(
        source="chatgpt",
        chat_id=ID_A,
        title="Ramen",
        url="u",
        created="2026-11-10",
        updated="2026-11-10",
        capture="chatgpt-export",
        turns=[
            Turn(prompt=f"q{number}", answer=f"a{number}", date="2026-11-10") for number in range(2)
        ],
    )
    write_chat(settings, earlier, {}, today="2026-11-10")
    fewer = make_zip(
        tmp_path / "f.zip",
        {"conversations.json": [export_conv(ID_A, "Ramen", "2026-11-10", turns=1)]},
    )
    more = make_zip(
        tmp_path / "m.zip",
        {"conversations.json": [export_conv(ID_A, "Ramen", "2026-11-10", turns=3)]},
    )
    assert (
        chatgpt_export.import_export(settings, fewer, today="2026-11-18").counts["skipped-older"]
        == 1
    )
    assert chatgpt_export.import_export(settings, more, today="2026-11-18").counts["updated"] == 1
    assert notes.read_note(note_of(settings, ID_A))[0]["message_count"] == 3


def test_newer_export_updates_and_keeps_the_existing_note_path_and_hand_edits(settings, tmp_path):
    """A newer export updates the note and keeps its path and hand edits."""
    earlier = Chat(
        source="chatgpt",
        chat_id=ID_A,
        title="first title",
        url=f"https://chatgpt.com/c/{ID_A}",
        created="2026-11-10",
        updated="2026-11-10",
        capture="chatgpt-export",
        turns=[Turn(prompt="q", answer="a", date="2026-11-10")],
    )
    path, _ = write_chat(settings, earlier, {}, today="2026-11-10")
    meta, body = notes.read_note(path)
    meta["visibility"], meta["project"] = "career", "[[Food]]"
    notes.write_note(path, meta, body)
    zip_path = make_zip(
        tmp_path / "e.zip",
        {"conversations.json": [export_conv(ID_A, "renamed later", "2026-11-12", turns=2)]},
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.counts["updated"] == 1
    assert note_of(settings, ID_A) == path and len(list(path.parent.glob("*.md"))) == 1
    meta, _ = notes.read_note(path)
    assert meta["title"] == "renamed later" and meta["capture"] == "chatgpt-export"
    assert (
        meta["visibility"] == "career"
        and meta["project"] == "[[Food]]"
        and meta["message_count"] == 2
    )


# --- dry run ---------------------------------------------------------------------------------

def test_dry_run_writes_nothing_and_counts_like_the_real_run(settings, tmp_path):
    """A dry run writes nothing and counts like the real run."""
    zip_path = split_export(tmp_path)
    before = snapshot(settings.vault), snapshot(settings.state)
    dry = chatgpt_export.import_export(settings, zip_path, dry_run=True, today="2026-11-18")
    assert (snapshot(settings.vault), snapshot(settings.state)) == before
    assert dry.lines()[0].startswith("Dry run, nothing written.")
    real = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert dry.counts == real.counts and dry.counts["new"] == 3


def test_cli_dry_run_writes_nothing(settings, tmp_path, capsys):
    """The CLI dry run writes nothing."""
    zip_path = split_export(tmp_path)
    before = snapshot(settings.vault), snapshot(settings.state)
    assert cli.main(["chatgpt-import", str(zip_path), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "3 new, 0 updated, 0 unchanged" in printed and "Dry run" in printed
    assert (snapshot(settings.vault), snapshot(settings.state)) == before


def test_an_emoji_in_the_path_prints_on_an_ascii_console(settings, tmp_path, ascii_console):
    """Check a dry run of an export path with an emoji prints its error on an ASCII stdout.

    The error names the path, and before the switch to UTF-8 it raised UnicodeEncodeError on a
    redirected cp1252 stdout 
    """
    missing = tmp_path / "export-\U0001f600"
    read_printed = ascii_console()
    assert cli.main(["chatgpt-import", str(missing), "--dry-run"]) == 1
    assert f"no such file or folder: {missing}" in read_printed()


def test_cli_real_run_logs_and_releases_the_lock(settings, tmp_path, capsys):
    """The CLI real run logs and releases the lock."""
    assert cli.main(["chatgpt-import", str(split_export(tmp_path))]) == 0
    assert "chatgpt-export: 3 chats in the export, 3 new" in (
        settings.state / "capture.log"
    ).read_text(encoding="utf-8")
    assert not (settings.state / "capture.lock").exists()
    assert cli.main(["chatgpt-import", str(tmp_path / "missing.zip")]) == 1


# --- bad input -------------------------------------------------------------------------------

def test_malformed_conversations_are_skipped_and_reported(settings, tmp_path):
    """Malformed conversations are skipped and reported."""
    broken = export_conv(ID_BAD, "Broken", "2026-11-11")
    broken["mapping"] = "a-distinctive-payload-text"            # not a tree
    weird = export_conv(ID_C, "Weird", "2026-11-11")
    weird["mapping"]["a0"]["message"]["author"] = "not a dict"   # makes the parser raise
    zip_path = make_zip(
        tmp_path / "e.zip",
        {
            "conversations-000.json": [
                export_conv(ID_A, "Good", "2026-11-10"),
                broken,
                "not a conversation",
                {"title": "no id", "mapping": {}},
            ],
            "conversations-001.json": "{ this is not json",
            "conversations-002.json": [weird, export_conv(ID_B, "Also good", "2026-11-12")],
        },
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.counts["new"] == 2 and report.counts["failed"] == 4
    assert note_of(settings, ID_A) and note_of(settings, ID_B)
    assert not note_of(settings, ID_BAD) and not note_of(settings, ID_C)
    text = "\n".join(report.lines())
    assert "conversations-001.json (JSONDecodeError)" in text
    assert f"({ID_BAD}): no message tree" in text and "no conversation id" in text
    assert f"({ID_C}): AttributeError" in text
    assert "a-distinctive-payload-text" not in text

    # an unreadable file and an id-less chat can't be placed, so the watermark stays at None, and
    # with no watermark nothing is held either (the oldest hold would cut the listing short)
    cursor = Cursor(settings, "chatgpt")
    assert set(cursor.chats) == {ID_A, ID_B}
    assert cursor.watermark is None and cursor.failures == {} and report.held == 0
    assert report.unplaced == 3 and "watermark stays where it was" in text


def test_failed_chats_with_id_and_time_are_held_and_the_watermark_moves(settings, tmp_path):
    """Failed chats with an ID and a time are held, and the watermark moves on."""
    broken = export_conv(ID_BAD, "Broken", "2026-11-11")
    broken["mapping"] = "a-distinctive-payload-text"
    weird = export_conv(ID_C, "Weird", "2026-11-11")
    weird["mapping"]["a0"]["message"]["author"] = "not a dict"
    zip_path = make_zip(
        tmp_path / "e.zip",
        {
            "conversations.json": [
                export_conv(ID_A, "Good", "2026-11-10"),
                broken,
                weird,
                export_conv(ID_B, "Also good", "2026-11-12"),
            ]
        },
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.counts["failed"] == 2 and report.unplaced == 0
    cursor = Cursor(settings, "chatgpt")
    assert ID_BAD not in cursor.chats and ID_C not in cursor.chats
    assert set(cursor.failures) == {ID_BAD, ID_C} and report.held == 2
    assert cursor.floor() <= ts("2026-11-11") and cursor.watermark == ts("2026-11-12")


def test_a_failed_chat_with_no_time_keeps_the_watermark(settings, tmp_path):
    """A failed chat with no time keeps the watermark."""
    timeless = export_conv(ID_BAD, "No time", "2026-11-11")
    timeless["update_time"] = timeless["create_time"] = None
    zip_path = make_zip(
        tmp_path / "e.zip",
        {"conversations.json": [export_conv(ID_A, "Good", "2026-11-10"), timeless]},
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.counts["failed"] == 1 and report.unplaced == 1
    cursor = Cursor(settings, "chatgpt")
    assert cursor.watermark is None and ID_A in cursor.chats and cursor.failures == {}


def test_an_unreadable_file_keeps_the_watermark(settings, tmp_path):
    """A file that won't read leaves the watermark alone and counts the chats it couldn't place."""
    good = export_conv(ID_A, "Good", "2026-11-12")
    zip_path = make_zip(tmp_path / "e.zip", {"conversations-000.json": [good],
                                             "conversations-001.json": "[{ broken"})
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    cursor = Cursor(settings, "chatgpt")
    assert cursor.watermark is None and ID_A in cursor.chats and report.unplaced == 1
    assert note_of(settings, ID_A)


def test_full_ids_sharing_the_first_8_characters_get_two_notes(settings, tmp_path):
    """Full IDs that share their first 8 characters get two notes."""
    one, two = "samepref-aaaa-0001", "samepref-bbbb-0002"
    zip_path = make_zip(
        tmp_path / "e.zip",
        {
            "conversations.json": [
                export_conv(one, "First chat", "2026-11-10"),
                export_conv(two, "Second chat", "2026-11-11"),
            ]
        },
    )
    report = chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    assert report.counts["new"] == 2
    assert note_of(settings, one) != note_of(settings, two)
    assert notes.read_note(note_of(settings, two))[0]["title"] == "Second chat"
    assert (
        chatgpt_export.import_export(settings, zip_path, today="2026-11-19").counts["unchanged"]
        == 2
    )


def test_a_bad_path_is_an_export_error(settings, tmp_path):
    """A bad path is an export error."""
    with pytest.raises(chatgpt_export.ExportError):
        chatgpt_export.import_export(settings, tmp_path / "nope.zip")
    (tmp_path / "x.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(chatgpt_export.ExportError):
        chatgpt_export.import_export(settings, tmp_path / "x.txt")
    with pytest.raises(chatgpt_export.ExportError):
        chatgpt_export.import_export(settings, make_zip(tmp_path / "e.zip", {"user.json": {}}))


# --- coverage and the cursor afterwards ------------------------------------------------------

def test_coverage_report(settings, tmp_path):
    """The coverage report counts the projects, archived chats, attachments and asset files."""
    report = chatgpt_export.import_export(settings, split_export(tmp_path), today="2026-11-18")
    assert (report.projects, report.archived, report.gpts) == (1, 1, 0)
    assert report.attachments == 1 and report.asset_files == 2
    text = "\n".join(report.lines())
    assert "1 project chats" in text and "1 archived chats" in text and "temporary chats" in text
    for bad in (chr(0x2014), chr(0x2013), "ha" + "lf"):     # the vault writing rules (AGENTS.md)
        assert bad not in text.lower()


def test_coverage_says_when_a_field_is_missing(settings, tmp_path):
    """The coverage report says when a field is missing."""
    conv = export_conv(ID_A, "Plain", "2026-11-10")
    for key in ("is_archived", "gizmo_id", "gizmo_type"):
        conv.pop(key)
    report = chatgpt_export.import_export(
        settings, make_zip(tmp_path / "e.zip", {"conversations.json": [conv]}), today="2026-11-18"
    )
    assert report.archived is None and report.projects is None
    assert "archived chats: field not in this export" in "\n".join(report.lines())


def test_the_cursor_records_what_the_export_covered(settings, tmp_path):
    """The cursor holds each imported chat's time, and a rerun of the export changes nothing."""
    convs = [export_conv(ID_A, "Ramen", "2026-11-10"), export_conv(ID_B, "Other", "2026-11-11")]
    zip_path = make_zip(tmp_path / "e.zip", {"conversations.json": convs})
    chatgpt_export.import_export(settings, zip_path, today="2026-11-18")
    cursor = Cursor(settings, "chatgpt")
    assert cursor.watermark == ts("2026-11-11") and not cursor.first_run
    assert set(cursor.chats) == {ID_A, ID_B}
    before = cursor.path.read_bytes()
    chatgpt_export.import_export(settings, zip_path, today="2026-11-19")
    assert cursor.path.read_bytes() == before
