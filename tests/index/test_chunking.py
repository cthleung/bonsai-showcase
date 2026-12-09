"""Chunking tests: how notes become chunks, and which note files count."""

from common.notes import render
from index import chunking
from index.chunking import est_tokens
from tests.index.conftest import CHAT_REL, MEMORY_REL, PROFILE_REL, chat_body, chat_meta, write


def _chunks(vault, note_path, kind="chat"):
    """Return the chunked note at note_path in the vault."""
    return chunking.note_chunks(vault, vault / note_path, kind)


def test_one_chunk_per_turn_with_prefix_and_turn_dates(vault):
    """Check that a chat gives one chunk per turn, with the prefix and that turn's date."""
    note = _chunks(vault, CHAT_REL)
    assert [chunk.turn for chunk in note.chunks] == [1, 2]
    first, second = note.chunks
    assert first.text.startswith(
        "[ChatGPT | 2025-03-02 | home server plans]\nYou: how should I set up raid")
    assert "ChatGPT: Use SHR with two drives" in first.text
    assert second.date == "2025-03-03"
    assert note.kind == "chat" and note.source == "chatgpt" and note.date == "2025-03-02"


def test_sources_lists_and_link_urls_are_dropped(vault):
    """Check that the Sources list and the link URLs are dropped from the chunks."""
    text = _chunks(vault, CHAT_REL).chunks[0].text
    assert "Sources" not in text and "example.invalid" not in text


def test_quoted_answer_lines_are_left_out_of_the_prompt(vault):
    """Check that quoted answer lines are left out of the prompt."""
    body = ("# t\n\nChatGPT chat.\n\n## 1. You (2025-01-01)\n\n> the model said this\n\n"
            "my own words\n\n### ChatGPT\n\nreply\n")
    write(vault, "3 Resources/chats/chatgpt/2025/q.md",
          render(chat_meta("t", "chatgpt", "q1", "2025-01-01"), body))
    [chunk] = _chunks(vault, "3 Resources/chats/chatgpt/2025/q.md").chunks
    assert "You: my own words" in chunk.text and "the model said this" not in chunk.text


def test_long_turn_is_windowed_with_overlap_and_the_prompt_repeated(vault):
    """Check that a long turn is windowed with overlap and the prompt repeated in each window."""
    answer = "\n".join(f"Line {number} about drives, pools and backups for the home server."
                       for number in range(400))
    body = chat_body("long", "ChatGPT",
                     [("2025-02-02", "explain everything about my nas please", answer)])
    note_path = "3 Resources/chats/chatgpt/2025/long.md"
    write(vault, note_path, render(chat_meta("long", "chatgpt", "long1", "2025-02-02"), body))
    chunks = _chunks(vault, note_path).chunks
    assert len(chunks) > 3
    assert {chunk.turn for chunk in chunks} == {1}
    assert [chunk.part for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks[1:]:
        assert chunk.text.startswith(
            "[ChatGPT | 2025-02-02 | long]\nYou: explain everything about my nas please\n[...]\n")
    for chunk in chunks:
        assert est_tokens(chunk.text) < 1100
    # the windows overlap: the last line of one window shows up again in the next
    last_line = chunks[0].text.strip().split("\n")[-1]
    assert last_line in chunks[1].text


def test_cjk_text_without_spaces_is_windowed_by_characters():
    """Check that CJK text without spaces is windowed by characters."""
    text = "信用卡" * 2000
    pieces = chunking.windows(text, 800, 100)
    assert len(pieces) > 5 and all(est_tokens(piece) <= 801 for piece in pieces)
    for earlier, later in zip(pieces, pieces[1:]):
        # Each window starts with the last piece of the one before.
        assert earlier.endswith(later[:50])
    assert sum(len(piece) for piece in pieces) > len(text)


def test_memory_and_profile_notes_are_one_chunk_each(vault):
    """Check that memory and profile notes are one chunk each."""
    [memory_chunk] = _chunks(vault, MEMORY_REL, "memory").chunks
    assert memory_chunk.text.startswith(
        "[memory: Garden | 2026-10-01 | water-in-the-morning]\ngarden watering time")
    assert "tomatoes" in memory_chunk.text and memory_chunk.turn is None
    [profile_chunk] = _chunks(vault, PROFILE_REL, "memory").chunks
    assert profile_chunk.source == "profile"
    assert chunking.memory_source("2 Areas/People/Sam.md") == "people"


def test_note_files_cover_chats_and_memory_but_not_archive_or_inbox(vault):
    """Check that note_files covers chats and memory, but not the archive or the inbox."""
    write(vault, "3 Resources/chats/chatgpt/.hidden.md", "x")
    note_paths = {path.relative_to(vault).as_posix(): kind
                  for path, kind in chunking.note_files(vault)}
    assert note_paths == {
        CHAT_REL: "chat",
        "3 Resources/chats/google-ai-mode/2026/2026-10-10 dumplings (ZZyyXXww).md": "chat",
        MEMORY_REL: "memory", PROFILE_REL: "memory"}


def test_excluded_chat_gives_no_chunks(vault):
    """Check that an excluded chat gives no chunks."""
    note_path = "3 Resources/chats/chatgpt/2025/x.md"
    write(vault, note_path, render(chat_meta("x", "chatgpt", "x1", "2025-01-01", excluded="junk"),
                                   chat_body("x", "ChatGPT", [("2025-01-01", "q", "a")])))
    assert _chunks(vault, note_path) is None


def test_chat_without_turn_headings_is_still_indexed(vault):
    """Check that a chat without turn headings is still indexed."""
    note_path = "3 Resources/chats/chatgpt/2025/flat.md"
    write(vault, note_path, render(chat_meta("flat", "chatgpt", "f1", "2025-01-01"),
                                   "# flat\n\nJust some text.\n"))
    [chunk] = _chunks(vault, note_path).chunks
    assert chunk.turn is None and "Just some text." in chunk.text
