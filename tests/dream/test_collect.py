"""Check what the dream's collect step reads from the vault and what it leaves out."""
from common.notes import render
from dream import collect
from tests.dream.conftest import CHAT_REL, INBOX_REL, MEMORY_REL, chat_body, chat_meta, write


def test_collect_reads_chats_and_both_inboxes_not_the_digest(vault_root):
    """Check collect reads the chat and both inboxes, and skips the digest and the raw JSON."""
    write(vault_root, "0 Inbox/mac/from the mac.md", "A note from the Mac.\n")
    write(vault_root, "0 Inbox/digest 2026-11-17.md", "- [ ] add | x | y | source: [[z]] ^p01\n")
    write(vault_root, "3 Resources/chats/google-ai-mode/2026/raw.json", "{}")
    note_paths = {piece.note_path for piece in collect.collect(vault_root, {})}
    assert note_paths == {CHAT_REL, INBOX_REL, "0 Inbox/mac/from the mac.md"}


def test_chat_piece_has_turns_and_visibility_from_the_note(vault_root):
    """Check a chat piece carries the note's turns, visibility and link."""
    write(vault_root, CHAT_REL, render(chat_meta(visibility="career"), chat_body(3)))
    [chat] = [piece for piece in collect.collect(vault_root, {}) if piece.kind == "chat"]
    assert chat.turns == (1, 3) and chat.turns_total == 3
    assert chat.visibility == "career"
    assert "question 1" in chat.text and "answer 3" in chat.text
    assert chat.link == "2026-11-10 ramen in sapporo (AbCdEfGh)"


def test_missing_or_odd_visibility_is_private(vault_root):
    """Check an unknown visibility is read as private."""
    write(vault_root, CHAT_REL, render(chat_meta(visibility="everyone"), chat_body(1)))
    pieces = collect.collect(vault_root, {})
    assert {piece.visibility for piece in pieces} == {"private"}


def test_seen_notes_are_skipped_and_new_turns_only_are_sent(vault_root):
    """Check a seen chat is skipped, and an edited one sends only its new turns."""
    seen = collect.mark_seen({}, collect.collect(vault_root, {}))
    assert collect.collect(vault_root, seen) == []
    write(vault_root, CHAT_REL, render(chat_meta(updated="2026-11-12"), chat_body(5)))
    [piece] = collect.collect(vault_root, seen)
    assert piece.turns == (4, 5)
    assert "question 3" not in piece.text and "question 4" in piece.text


def test_captured_date_alone_does_not_count_as_a_change(vault_root):
    """Check changing only the captured date doesn't make a seen chat count as changed."""
    seen = collect.mark_seen({}, collect.collect(vault_root, {}))
    meta = chat_meta()
    meta["captured"] = "2026-11-17"
    write(vault_root, CHAT_REL, render(meta, chat_body(3)))
    assert collect.collect(vault_root, seen) == []


def test_edited_inbox_note_is_read_again(vault_root):
    """Check an inbox note edited after it was seen comes back as a piece."""
    seen = collect.mark_seen({}, collect.collect(vault_root, {}))
    write(vault_root, INBOX_REL, "Plant tomatoes along the north fence instead.\n")
    [piece] = collect.collect(vault_root, seen)
    assert piece.note_path == INBOX_REL and "north fence" in piece.text


def test_long_chat_splits_by_turn_and_the_cap_rolls_the_rest_over(vault_root):
    """Check a long chat splits by turn and the night cap leaves the rest for the next night."""
    write(vault_root, CHAT_REL, render(chat_meta(), chat_body(10, size=400)))
    pieces = [
        piece for piece in collect.collect(vault_root, {}, max_piece=2_000) if piece.kind == "chat"
    ]
    assert len(pieces) > 1
    assert pieces[0].turns[0] == 1 and pieces[-1].turns[1] == 10
    batches, left = collect.pack(pieces, max_call=2_100, max_night=2 * 2_100)
    assert left, "the night cap leaves some pieces for later"
    read = [piece for batch in batches for piece in batch.pieces]
    seen = collect.mark_seen({}, read)
    nxt = [
        piece
        for piece in collect.collect(vault_root, seen, max_piece=2_000)
        if piece.kind == "chat"
    ]
    assert nxt[0].turns[0] == read[-1].turns[1] + 1


def test_pack_keys_sources_per_call(vault_root):
    """Check pack numbers the sources in each call S1, S2 and so on."""
    batches, left = collect.pack(collect.collect(vault_root, {}))
    assert not left and len(batches) == 1
    assert [piece.key for piece in batches[0].pieces] == ["S1", "S2"]


def test_keys_in_notes_are_scrubbed_before_the_model_sees_them(vault_root):
    """Check an API key in an inbox note is redacted in the piece text."""
    fake_key = "sk-ant-" + "Zq7" * 10
    write(vault_root, INBOX_REL, f"my key is {fake_key}\n")
    [piece] = [piece for piece in collect.collect(vault_root, {}) if piece.kind == "inbox"]
    assert fake_key not in piece.text and "[REDACTED" in piece.text


def test_existing_notes_and_homes(vault_root):
    """Check existing_notes lists the memory note and homes lists the folders a note can go in."""
    (vault_root / "2 Areas" / "Health").mkdir()
    existing = collect.existing_notes(vault_root)
    assert [note["rel"] for note in existing] == [MEMORY_REL]
    assert existing[0]["description"] == "garden watering time"
    assert collect.homes(vault_root) == ["1 Projects/Garden/memory/", "2 Areas/Health/",
                                         "2 Areas/Profile/"]


def test_existing_notes_leave_out_what_search_never_shows(vault_root):
    """Check the diary, the long view, rejected claims and excluded notes never reach the model."""
    write(vault_root, "2 Areas/Profile/diary/2026-11-10.md", "A private diary entry.\n")
    write(vault_root, "2 Areas/Profile/Long view.md", "The long view.\n")
    write(vault_root, "2 Areas/Profile/rejected.md", "- a claim the user said no to\n")
    write(vault_root, "2 Areas/Health/typed diary.md", render({"type": "diary"}, "Dear diary.\n"))
    write(vault_root, "2 Areas/Health/sorted out.md", render({"excluded": "2026-11-10"}, "Gone.\n"))
    write(vault_root, "2 Areas/Health/sleep.md", "Sleep by eleven.\n")
    note_paths = [note["rel"] for note in collect.existing_notes(vault_root)]
    assert note_paths == [MEMORY_REL, "2 Areas/Health/sleep.md"]


def test_drafts_and_capture_notices_in_the_inbox_are_skipped(vault_root):
    """Check drafts and capture notices are skipped, and a draft is read once it's ready."""
    write(vault_root, "0 Inbox/win/North Star.md",
          render({"title": "North Star", "status": "draft"}, "Draft words.\n"))
    write(vault_root, "0 Inbox/win/capture login needed - chatgpt 2026-11-18.md",
          render({"source": "capture", "tags": ["capture"]}, "Log in again.\n"))
    write(
        vault_root, "0 Inbox/mac/tagged notice.md", render({"tags": ["capture"]}, "Log in again.\n")
    )
    write(vault_root, "0 Inbox/win/finished.md",
          render({"title": "Finished", "status": "done"}, "Ready.\n"))
    note_paths = {piece.note_path for piece in collect.collect(vault_root, {})}
    assert note_paths == {CHAT_REL, INBOX_REL, "0 Inbox/win/finished.md"}
    write(vault_root, "0 Inbox/win/North Star.md",
          render({"title": "North Star", "status": "ready"}, "Final words.\n"))
    assert "0 Inbox/win/North Star.md" in {
        piece.note_path for piece in collect.collect(vault_root, {})
    }


def test_a_draft_chat_note_is_skipped_too(vault_root):
    """Check a chat note marked as a draft is skipped as well."""
    meta = chat_meta()
    meta["status"] = "draft"
    write(vault_root, CHAT_REL, render(meta, chat_body(3)))
    assert CHAT_REL not in {piece.note_path for piece in collect.collect(vault_root, {})}
