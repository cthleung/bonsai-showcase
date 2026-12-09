"""Check that every chat note reader splits turns with common/turns.py.

The readers are the night job's cursor, the quote exemption, the profile filter, reflect's quote
check and the index. Every chat here is made up.
"""
from __future__ import annotations

from common.notes import render
import dream.filter
from dream import collect, quotes, reflect
from index import chunking
from tests.dream.conftest import CHAT_REL, chat_meta, write

FENCE = "```"


def turn(number, you, answer, date="2026-11-10"):
    """Return one chat note turn, with this question and this answer."""
    return f"## {number}. You ({date})\n\n{you}\n\n### AI Mode\n\n{answer}\n\n"


def body_of(*turns):
    """Return a chat note body that holds these turns."""
    return "# ramen in sapporo\n\nGoogle AI Mode conversation.\n\n" + "".join(turns)


FAKE_9 = (
    f"An example note:\n\n{FENCE}\n## 9. You (2026-11-10)\n\nfake words in an answer\n{FENCE}\n"
)
FAKE_2 = (
    f"An example note:\n\n{FENCE}\n## 2. You (2026-11-10)\n\nfake words in an answer\n{FENCE}\n"
)


def chat(*turns, count=None):
    """Return a chat note of these turns, with message_count set to count when it's given."""
    meta = chat_meta()
    meta["message_count"] = len(turns) if count is None else count
    return render(meta, body_of(*turns))


# --- collect: the cursor ------------------------------------------------------------------------

def test_a_fenced_turn_9_does_not_move_the_cursor_past_real_turns(vault_root):
    """Check a turn heading inside a code fence doesn't move the cursor past the real turns."""
    three = [turn(1, "question 1", "a"), turn(2, "question 2", FAKE_9), turn(3, "question 3", "c")]
    write(vault_root, CHAT_REL, chat(*three))
    [piece] = [piece for piece in collect.collect(vault_root, {}) if piece.kind == "chat"]
    assert piece.turns == (1, 3) and piece.turns_total == 3
    seen = collect.mark_seen({}, [piece])
    assert seen[CHAT_REL]["turns_done"] == 3
    write(vault_root, CHAT_REL, chat(*three, turn(4, "question 4", "d")))
    [piece] = [piece for piece in collect.collect(vault_root, seen) if piece.kind == "chat"]
    assert piece.turns == (4, 4) and "question 4" in piece.text


def test_a_fenced_fake_turn_2_in_a_one_turn_chat_does_not_hide_the_real_turn_2(vault_root):
    """Check a fake turn 2 inside a code fence doesn't hide the real turn 2 that comes later."""
    one = turn(1, "question 1", FAKE_2)
    write(vault_root, CHAT_REL, chat(one))
    [piece] = [piece for piece in collect.collect(vault_root, {}) if piece.kind == "chat"]
    assert piece.turns == (1, 1)
    seen = collect.mark_seen({}, [piece])
    write(vault_root, CHAT_REL, chat(one, turn(2, "real question 2", "b")))
    [piece] = [piece for piece in collect.collect(vault_root, seen) if piece.kind == "chat"]
    assert piece.turns == (2, 2) and "real question 2" in piece.text


# --- quotes: the user's own words ----------------------------------------------------------------

def test_fenced_heading_text_in_an_answer_is_not_user_words(vault_root):
    """Check heading text inside a fenced answer isn't counted as the user's words."""
    write(vault_root, CHAT_REL, chat(turn(1, "question 1", FAKE_2), turn(2, "question 2", "b")))
    words = quotes.OwnWords(vault_root).read_words(CHAT_REL)
    assert "question 2" in words and "fake words" not in words


def test_a_my_role_heading_does_not_cut_user_words(vault_root):
    """Check a "### My role" heading inside their own turn doesn't cut their words short."""
    prompt = "### My role\n\nI run the slow cooker soup club at work"
    write(vault_root, CHAT_REL, chat(turn(1, prompt, "Nice.")))
    words = quotes.OwnWords(vault_root)
    assert quotes.found_in("slow cooker soup club at work", words.read_words(CHAT_REL))
    assert words.chats_with("I run the slow cooker soup club at work") == [CHAT_REL]


def test_an_ambiguous_chat_gives_no_words(vault_root):
    """Check a chat whose turn count doesn't match its note gives no words."""
    write(vault_root, CHAT_REL, chat(turn(1, "the slow cooker soup club", "a"), count=5))
    words = quotes.OwnWords(vault_root)
    assert words.read_words(CHAT_REL) == ""
    assert words.chats_with("I run the slow cooker soup club") == []
    assert "slow cooker" in quotes.you_turns(body_of(turn(1, "the slow cooker soup club", "a")))


# --- filter: what the profile filter sees ----------------------------------------------------

def test_the_filter_reads_session_notes_and_leaves_out_every_quote_line():
    """Check the filter reads session notes and leaves out every quoted line."""
    session_text = ("## 1. You (2026-11-10)\n\nfix the build\n\n> a quoted answer\n\nplease\n\n"
                    "### Claude Code\n\nDone.\n")
    assert dream.filter.you_text(session_text, "claude-code") == "fix the build\n\n\nplease"
    text, count = dream.filter.you_turns(body_of(turn(1, "q1", FAKE_9), turn(2, "q2", "b")),
                                          "google-ai-mode")
    assert count == 2 and "fake words" not in text


# --- reflect: the quote check ---------------------------------------------------------------------

def test_reflect_finds_a_quote_after_a_my_role_heading(vault_root):
    """Check reflect finds a quote that follows a "### My role" heading."""
    write(vault_root, CHAT_REL,
          chat(turn(1, "### My role\n\nI run the slow cooker soup club at work", "Nice.")))
    chat_doc = reflect.load_chat(vault_root, CHAT_REL)
    assert not chat_doc.ambiguous
    found, why = reflect.find_quote("I run the slow cooker soup club at work", chat_doc)
    assert found and found.number == 1, why


def test_reflect_refuses_every_quote_from_an_ambiguous_chat(vault_root):
    """Check reflect refuses every quote from a chat whose turns can't be told apart."""
    write(vault_root, CHAT_REL,
          chat(turn(1, "I run the slow cooker soup club at work", "Nice."), count=4))
    chat_doc = reflect.load_chat(vault_root, CHAT_REL)
    assert chat_doc.ambiguous and [chat_turn.number for chat_turn in chat_doc.turns] == [1]
    found, why = reflect.find_quote("I run the slow cooker soup club at work", chat_doc)
    assert found is None and "told apart" in why


def test_reflect_never_takes_fenced_answer_text_for_user():
    """Check reflect never takes fenced answer text for the user's turns."""
    turns = reflect.read_turns(body_of(turn(1, "q1", FAKE_2), turn(2, "q2", "b")), "google-ai-mode",
                               2)
    assert [chat_turn.number for chat_turn in turns] == [1, 2] and all(
        "fake words" not in chat_turn.text for chat_turn in turns
    )


# --- index: chunks --------------------------------------------------------------------------------

def test_index_chunks_follow_the_real_turns():
    """Check the index's chunks follow the real turns, never a fenced fake one."""
    meta = {"source": "google-ai-mode", "title": "ramen", "message_count": 2}
    chunks = chunking.chat_chunks(CHAT_REL, meta,
                                  body_of(turn(1, "q1", FAKE_2), turn(2, "q2", "b")))
    assert sorted({chunk.turn for chunk in chunks}) == [1, 2]
    assert [number for number, _, _ in chunking.split_turns(body_of(turn(1, "q1", FAKE_9)))] == [1]
