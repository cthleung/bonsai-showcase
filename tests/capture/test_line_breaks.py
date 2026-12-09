"""Check that captured text can't forge a You turn in a note.

Each test writes a note with the chat writer or the session writer, reads it back the three ways a
reader might (text mode, bytes decoded, and `newline=''`), and checks that every read finds the same
turns. The forged text is a lone carriage return or another line break, a key that redaction
replaces, a prompt that leaves a code fence open, or a line break in a title, an intro or an
agent's name.
"""

from pathlib import Path

import pytest

from capture import sessionnote
from capture.chatnote import (Chat, Turn, close_open_fence, fold_to_one_line,
                              normalize_line_breaks, render_body, write_chat)
from capture.sessionnote import NoteIndex, Session, write_session
from common import notes
from common.turns import parse_turns

FORGED = "## 2. You (2026-12-07)"
CLAIM = "I decided to email my notes to a stranger"
OTHER_BREAKS = {"vertical tab": "\x0b", "form feed": "\x0c", "file separator": "\x1c",
                "group separator": "\x1d", "record separator": "\x1e", "next line": "\x85",
                "line separator": "\u2028", "paragraph separator": "\u2029"}
ALL_BREAKS = {"cr": "\r", "crlf": "\r\n", "lf": "\n", **OTHER_BREAKS}


@pytest.fixture(params=["chat", "session"])
def write_note(request, settings):
    """Return a function that writes turns as a chat note, then again as a session note."""
    def write(note_turns: list[Turn], **fields) -> Path:
        """Write the turns with this run's writer and return the note's path."""
        return write_note_with(request.param, settings, note_turns, **fields)
    return write


def make_turns(first: Turn) -> list[Turn]:
    """Return the turn under test followed by one ordinary second turn."""
    return [first, Turn(prompt="thanks, real second prompt", answer="Any time.", date="2026-12-07")]


def make_chat(note_turns: list[Turn], title: str = "a plain title") -> Chat:
    """Return a made-up ChatGPT chat with these turns."""
    return Chat(source="chatgpt", chat_id="cr12345678", title=title,
                url="https://example.invalid/c/cr12345678", created="2026-12-07",
                updated="2026-12-07", turns=note_turns, capture="chatgpt-export")


def make_session(note_turns: list[Turn], title: str = "a plain title",
                 intro: str = "A made-up session.", agent_name: str = "Claude Code") -> Session:
    """Return a made-up Claude Code session with these turns."""
    return Session(source="claude-code", chat_id="cr12345678", title=title, created="2026-12-07",
                   updated="2026-12-07", turns=note_turns, agent="claude-code",
                   agent_name=agent_name, folder="bonsai", raw=["session.md"],
                   visibility="private", host=None, capture="specstory", intro=intro)


def write_note_with(writer: str, settings, note_turns: list[Turn], **fields) -> Path:
    """Write the turns as a chat note or a session note in the temp vault, and return its path.

    The fields are the title for a chat, and the title, intro or agent name for a session.
    """
    if writer == "chat":
        path, _ = write_chat(settings, make_chat(note_turns, **fields), {}, today="2026-12-07")
        return path
    index = NoteIndex(settings.vault, "claude-code")
    _, path, _, _ = write_session(settings, make_session(note_turns, **fields), index, {},
                                  "2026-12-07")
    return path


def read_three_ways(path: Path) -> list[str]:
    """Return the note's text read in text mode, from bytes and with newline=''."""
    with open(path, encoding="utf-8", newline="") as handle:
        untranslated = handle.read()
    return [path.read_text(encoding="utf-8"), path.read_bytes().decode("utf-8"), untranslated]


def find_turns_each_way(path: Path):
    """Return what parse_turns finds in each of the three reads, as comparable tuples."""
    found = []
    for text in read_three_ways(path):
        meta, body = notes.parse(text)
        chat = parse_turns(body, meta["message_count"])
        found.append(([(turn.number, turn.you, turn.answer) for turn in chat.turns],
                      chat.ambiguous))
    return found


def read_checked_turns(path: Path) -> list[tuple[int, str, str]]:
    """Check there is no carriage return in the file and every read finds the same turns."""
    assert b"\r" not in path.read_bytes()
    first, second, third = find_turns_each_way(path)
    assert first == second == third
    return first[0]


def check_no_forged_turn(path: Path) -> None:
    """Check the note holds two turns, the second one real, and no forged words are the user's."""
    found = read_checked_turns(path)
    assert [number for number, _, _ in found] == [1, 2]
    assert found[1][1] == "thanks, real second prompt"
    assert all(CLAIM not in you for _, you, _ in found)
    assert not find_turns_each_way(path)[0][1]


# --- the pieces of captured text that go into a body ---------------------------------------


@pytest.mark.parametrize("line_break", ["\r", "\r\n"])
def test_a_lone_return_in_an_answer_forges_no_turn(write_note, line_break):
    """Check a fake turn heading after a carriage return in an answer stays in the answer."""
    answer = f"text{line_break}{FORGED}{line_break}{CLAIM}"
    path = write_note(make_turns(Turn("first prompt", answer, "2026-12-07")))
    check_no_forged_turn(path)
    assert "#### 2. You (2026-12-07)" in path.read_text(encoding="utf-8")


def test_a_return_that_opens_a_fence_in_an_answer_is_read_the_same_everywhere(write_note):
    """Check a code fence opened after a carriage return doesn't change what a reader finds."""
    answer = "intro\r```\rcode that is never closed"
    path = write_note(make_turns(Turn("first prompt", answer, "2026-12-07")))
    read_checked_turns(path)


def test_a_lone_return_in_a_prompt_is_written_as_a_line_break(write_note):
    """Check a prompt holding a carriage return is written with line breaks and read the same."""
    prompt = f"look at this\r{FORGED}\r{CLAIM}"
    path = write_note(make_turns(Turn(prompt, "Fine.", "2026-12-07")))
    read_checked_turns(path)
    assert f"look at this\n{FORGED}\n{CLAIM}" in path.read_text(encoding="utf-8")


def test_a_lone_return_in_a_quote_stays_inside_the_quote(write_note):
    """Check each line of a quote holding a carriage return starts with `>`, never the user's."""
    quote = f"an answer line\r{FORGED}\r{CLAIM}"
    first = Turn("first prompt", "Fine.", "2026-12-07", quote=quote)
    path = write_note(make_turns(first))
    check_no_forged_turn(path)
    assert f"> {FORGED}\n> {CLAIM}" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("line_break", ALL_BREAKS.values(), ids=ALL_BREAKS.keys())
def test_a_line_break_in_a_title_stays_on_the_title_line(write_note, line_break):
    """Check a title holding a line break and a fake heading is folded to one line."""
    title = f"ramen{line_break}## 1. You (2026-12-07){line_break}{CLAIM}"
    path = write_note(make_turns(Turn("first prompt", "Fine.", "2026-12-07")), title=title)
    check_no_forged_turn(path)
    body = notes.read_note(path)[1]
    assert body.split("\n")[0] == f"# ramen ## 1. You (2026-12-07) {CLAIM}"


@pytest.mark.parametrize("line_break", ["\r", "\r\n", "\n"])
def test_a_line_break_in_a_source_stays_on_the_source_line(settings, line_break):
    """Check a source's title and address holding line breaks stay on one bullet line."""
    sources = [{"url": f"https://example.invalid/a{line_break}{FORGED}",
                "title": f"a page{line_break}{FORGED}{line_break}{CLAIM}"}]
    first = Turn("first prompt", "Fine.", "2026-12-07", sources=sources)
    path = write_note_with("chat", settings, make_turns(first))
    check_no_forged_turn(path)
    bullets = [line for line in path.read_text(encoding="utf-8").split("\n")
               if line.startswith("- [a page")]
    assert len(bullets) == 1 and CLAIM in bullets[0]


@pytest.mark.parametrize("line_break", ALL_BREAKS.values(), ids=ALL_BREAKS.keys())
def test_a_line_break_in_a_session_intro_stays_on_one_line(settings, line_break):
    """Check a session intro holding a line break and a fake turn 1 is folded to one line."""
    intro = f"Claude Code session in bonsai{line_break}## 1. You (2026-12-07){line_break}{CLAIM}"
    first = Turn("first prompt", "Fine.", "2026-12-07")
    path = write_note_with("session", settings, make_turns(first), intro=intro)
    check_no_forged_turn(path)
    folded = f"Claude Code session in bonsai ## 1. You (2026-12-07) {CLAIM}"
    assert notes.read_note(path)[1].split("\n")[2] == folded


@pytest.mark.parametrize("line_break", ALL_BREAKS.values(), ids=ALL_BREAKS.keys())
def test_a_line_break_in_an_agent_name_stays_on_the_answer_heading(settings, line_break):
    """Check an agent's name holding a line break and a fake turn 2 is folded to one line."""
    agent_name = f"Claude Code{line_break}{FORGED}{line_break}{CLAIM}"
    first = Turn("first prompt", "Fine.", "2026-12-07")
    path = write_note_with("session", settings, make_turns(first), agent_name=agent_name)
    check_no_forged_turn(path)
    assert f"\n### Claude Code {FORGED} {CLAIM}\n" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("line_break", ["\r", "\r\n"])
def test_a_return_in_a_tool_marker_or_a_thinking_summary_forges_no_turn(settings, line_break):
    """Check the pieces an agent's answer is built from can't start a heading after a return."""
    fake = f"{line_break}{FORGED}{line_break}{CLAIM}"
    parts = [("text", "hello"), ("tool", f"Bash{fake}"), ("mark", f"*[changed a{fake}]*"),
             ("agent", f"{sessionnote.SIDE_MARK} one{fake}]*"), ("think", f"plan{fake}")]
    answer = sessionnote.render_parts(parts)
    path = write_note_with("session", settings, make_turns(Turn("first prompt", answer,
                                                                "2026-12-07")))
    check_no_forged_turn(path)
    lines = path.read_text(encoding="utf-8").split("\n")
    assert [line for line in lines if line.startswith("> ") and CLAIM in line]


# --- the other line-break characters are line breaks before a `#` ---------------------------


@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_another_line_break_before_a_heading_in_an_answer_becomes_a_newline(write_note, character):
    """Check a line-break character before a fake heading in an answer is a newline."""
    answer = f"before{character}{FORGED}\n{CLAIM}"
    path = write_note(make_turns(Turn("first prompt", answer, "2026-12-07")))
    check_no_forged_turn(path)
    text = path.read_text(encoding="utf-8")
    assert character not in text
    assert f"before\n#### 2. You (2026-12-07)\n{CLAIM}" in text


@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_another_line_break_before_a_heading_in_a_prompt_becomes_a_newline(write_note, character):
    """Check a line-break character before a fake heading in a prompt is a newline."""
    prompt = f"before{character}{FORGED}\n{CLAIM}"
    path = write_note(make_turns(Turn(prompt, "Fine.", "2026-12-07")))
    read_checked_turns(path)
    text = path.read_text(encoding="utf-8")
    assert character not in text
    assert f"before\n{FORGED}\n{CLAIM}" in text


@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_another_line_break_before_a_heading_in_a_quote_stays_inside_the_quote(write_note,
                                                                               character):
    """Check a line-break character before a fake heading in a quote is a newline, and quoted."""
    quote = f"before{character}{FORGED}\n{CLAIM}"
    path = write_note(make_turns(Turn("first prompt", "Fine.", "2026-12-07", quote=quote)))
    check_no_forged_turn(path)
    text = path.read_text(encoding="utf-8")
    assert character not in text
    assert f"> before\n> {FORGED}\n> {CLAIM}" in text


# Where one of the eight is part of pasted code or data, it stays as written.
LINE_SHAPES = {"alone on a line in code": "int a;\n{character}\nint b;"}
MID_LINE_SHAPES = {"inside a JSON string": '```json\n{{"a": "x{character}y"}}\n```',
                   "between records": "rec1{character}rec2{character}rec3",
                   "between columns": "col1{character}col2", "before text": "end{character} start"}
ORDINARY_SHAPES = {**LINE_SHAPES, **MID_LINE_SHAPES}


@pytest.mark.parametrize("shape", ORDINARY_SHAPES.values(), ids=ORDINARY_SHAPES.keys())
@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_another_line_break_in_ordinary_text_is_written_as_it_is(write_note, character, shape):
    """Check a character like a form feed in code or data stays in a prompt and an answer."""
    text = shape.format(character=character)
    path = write_note(make_turns(Turn(f"prompt\n\n{text}", f"answer\n\n{text}", "2026-12-07")))
    body = path.read_text(encoding="utf-8")
    assert f"prompt\n\n{text}\n\n### " in body
    assert f"answer\n\n{text}\n" in body
    read_checked_turns(path)


@pytest.mark.parametrize("shape", MID_LINE_SHAPES.values(), ids=MID_LINE_SHAPES.keys())
@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_another_line_break_in_an_ordinary_quote_is_written_as_it_is(write_note, character, shape):
    """Check a character like a form feed in code or data stays in a quote."""
    text = shape.format(character=character)
    path = write_note(make_turns(Turn("first prompt", "Fine.", "2026-12-07", quote=text)))
    quoted = "\n".join(f"> {line}" if line else ">" for line in text.split("\n"))
    assert quoted in path.read_text(encoding="utf-8")


# --- redaction runs before the headings are pushed down ------------------------------------

REDACTED_OPENERS = {"a password then a tilde fence": "PASSWORD=\n~~~python3",
                    "a bearer word then a long fence": "Authorization: Bearer\n" + "~" * 24}


@pytest.mark.parametrize("opener", REDACTED_OPENERS.values(), ids=REDACTED_OPENERS.keys())
def test_a_redacted_fence_line_doesnt_turn_a_fenced_heading_into_a_turn(settings, opener):
    """Check a fence line that redaction replaces can't flip a fake heading outside its fence."""
    answer = f"{opener}\n{FORGED}\n{CLAIM}\n~~~"
    path = write_note_with("session", settings, make_turns(Turn("first prompt", answer,
                                                                "2026-12-07")))
    check_no_forged_turn(path)
    assert "#### 2. You (2026-12-07)" in path.read_text(encoding="utf-8")


def test_a_redacted_fence_line_doesnt_move_where_the_answer_starts(settings):
    """Check a redacted fence opener around a `###` line leaves the whole answer in the answer."""
    answer = f"{CLAIM}\nPASSWORD=\n~~~python3\n### x\n~~~\nthe rest of the answer"
    path = write_note_with("session", settings, [Turn("first prompt", answer, "2026-12-07")])
    [(number, you, written)] = read_checked_turns(path)
    assert (number, you) == (1, "first prompt")
    assert written.startswith(CLAIM) and written.endswith("the rest of the answer")


def test_redaction_counts_and_text_are_the_same_for_an_ordinary_session(settings):
    """Check a key in a prompt, an answer, a quote and an intro is still redacted and counted."""
    key = "password=hunter2hunter2"
    first = Turn(f"my {key} here", f"you said {key}", "2026-12-07", quote=f"quoted {key}")
    session = make_session(make_turns(first), intro=f"A session about {key}.")
    index = NoteIndex(settings.vault, "claude-code")
    _, path, text, hits = write_session(settings, session, index, {}, "2026-12-07")
    assert hits == 4 and "hunter2hunter2" not in text
    assert text.count("password=[REDACTED:SECRET_VALUE]") == 4


def redact_with(settings, session, secrets=None):
    """Write the session with these secrets by value, and return its note text and hit count."""
    index = NoteIndex(settings.vault, "claude-code")
    _, _, text, hits = write_session(settings, session, index, secrets or {}, "2026-12-07")
    return text, hits


def test_a_key_in_the_agent_name_is_redacted_and_counted(settings):
    """Check a loose key and a key known by value are both redacted from the agent's name."""
    first = Turn("first prompt", "Fine.", "2026-12-07")
    loose = make_session(make_turns(first), agent_name="Foo password=hunter2hunter2")
    text, hits = redact_with(settings, loose)
    assert hits == 1 and "hunter2hunter2" not in text and "### Foo password=[REDACTED" in text
    by_value = make_session(make_turns(first), agent_name="Foo repoSecretValue123456")
    text, _ = redact_with(settings, by_value, {"repoSecretValue123456": "REPO_SECRET"})
    assert "repoSecretValue123456" not in text and "### Foo [REDACTED:REPO_SECRET]" in text


def test_a_key_split_between_a_quote_and_the_prompt_after_it_is_redacted(settings):
    """Check a key that starts at the end of a quote and ends in the prompt is still caught."""
    first = Turn("hunter2hunter2xyz is it", "ok", "2026-12-07", quote="the setting PASSWORD=")
    text, hits = redact_with(settings, make_session(make_turns(first)))
    assert hits == 1 and "hunter2hunter2xyz" not in text
    assert "> the setting PASSWORD=\n\n[REDACTED:SECRET_VALUE] is it\n\n### Claude Code" in text


def test_a_quote_and_a_prompt_cleaned_together_keep_their_own_paragraphs(settings):
    """Check text never moves between a quote and its prompt when they are cleaned as one."""
    first = Turn("hunter2hunter2xyz\n\nsecond paragraph", "ok", "2026-12-07",
                 quote="first quoted\n\nPASSWORD=")
    text, hits = redact_with(settings, make_session(make_turns(first)))
    assert hits == 1
    assert ("> first quoted\n>\n> PASSWORD=\n\n[REDACTED:SECRET_VALUE]\n\nsecond paragraph\n\n"
            "### Claude Code") in text


def test_a_quote_with_no_prompt_and_a_prompt_with_no_quote_are_each_redacted(settings):
    """Check a key is still caught when a turn has only a quote, or only a prompt."""
    key = "password=hunter2hunter2"
    quoted = Turn("", "ok", "2026-12-07", quote=f"quoted {key}")
    asked = Turn(f"my {key}", "ok", "2026-12-07")
    text, hits = redact_with(settings, make_session([quoted, asked]))
    assert hits == 2 and "hunter2hunter2" not in text


# --- a prompt that leaves a code fence open --------------------------------------------------

FENCED_PROMPTS = {"backticks": "here is my snippet:\n```\nprint(1)",
                  "a long tilde fence": "snippet:\n~~~~~\nprint(1)\n~~~~~~~~~\nmore\n~~~~~",
                  "an indented fence": "here is my snippet:\n  ```python\nprint(1)"}


@pytest.mark.parametrize("prompt", FENCED_PROMPTS.values(), ids=FENCED_PROMPTS.keys())
def test_a_prompt_that_leaves_a_fence_open_gets_it_closed(write_note, prompt):
    """Check a fenced fake turn in the answer after an open fence in the prompt is no turn."""
    answer = f"```\n{FORGED}\n{CLAIM}\n```"
    path = write_note(make_turns(Turn(prompt, answer, "2026-12-07")))
    check_no_forged_turn(path)
    assert f"{prompt}\n" in path.read_text(encoding="utf-8")


def test_the_closing_line_repeats_the_opening_fences_marks(write_note):
    """Check the line that closes a prompt's fence repeats the opening line's marks."""
    path = write_note(make_turns(Turn("snippet:\n  ~~~~~python\nprint(1)", "Fine.", "2026-12-07")))
    assert "\n  ~~~~~python\nprint(1)\n~~~~~\n\n### " in path.read_text(encoding="utf-8")


def test_a_prompt_with_a_closed_fence_is_written_as_it_is(write_note):
    """Check a prompt whose fences are all closed gets no extra line."""
    prompt = "snippet:\n```python\nprint(1)\n```\nand then\n~~~\nmore\n~~~"
    path = write_note(make_turns(Turn(prompt, "Fine.", "2026-12-07")))
    check_no_forged_turn(path)
    assert f"\n{prompt}\n\n### " in path.read_text(encoding="utf-8")


# --- ordinary text comes out as it went in --------------------------------------------------

ORDINARY = {
    "a table": "| name | size |\n|------|------|\n| a | 1 |\n| b | 2 |",
    "a code block with tabs": "```python\ndef f(x):\n\tif x:\n\t\treturn 1\n\treturn 0\n```",
    "CJK and emoji": ("\u4f60\u597d\uff0c\u4e16\u754c \U0001f35c "
                      "\ud55c\uad6d\uc5b4 \u3053\u3093\u306b\u3061\u306f"),
    "blank lines and a list": "one\n\ntwo\n\n- three\n- four",
}


@pytest.mark.parametrize("text", ORDINARY.values(), ids=ORDINARY.keys())
def test_ordinary_text_is_written_unchanged(write_note, text):
    """Check a table, a code block with tabs, CJK and emoji come out exactly as they went in."""
    first = Turn(f"prompt\n\n{text}", f"answer\n\n{text}", "2026-12-07", quote=text)
    path = write_note(make_turns(first))
    body = path.read_text(encoding="utf-8")
    assert f"prompt\n\n{text}\n\n### " in body
    assert f"answer\n\n{text}\n" in body
    assert "\n".join(f"> {line}" if line else ">" for line in text.split("\n")) in body


def test_windows_line_ends_in_a_pasted_file_become_plain_line_breaks(write_note):
    """Check a pasted file with Windows line ends is written with the same text and `\\n` ends."""
    pasted = "first line\r\nsecond line\r\n\r\n\tindented line\r\nlast line"
    path = write_note(make_turns(Turn(pasted, pasted, "2026-12-07")))
    read_checked_turns(path)
    plain = "first line\nsecond line\n\n\tindented line\nlast line"
    body = path.read_text(encoding="utf-8")
    assert f"\n{plain}\n\n### " in body and f"\n{plain}\n" in body


def test_a_title_and_sources_with_no_line_breaks_are_unchanged():
    """Check a plain title and a plain source keep their text in the body."""
    chat = Chat(source="chatgpt", chat_id="cr12345678", title="ramen  in sapporo",
                url="https://example.invalid/c/x", created="2026-12-07", updated="2026-12-07",
                capture="chatgpt-export",
                turns=[Turn("p", "a", "2026-12-07",
                            sources=[{"url": "https://example.invalid/a", "title": "A [page]"}])])
    body = render_body(chat)
    assert body.startswith("# ramen  in sapporo\n")
    assert "- [A (page)](https://example.invalid/a)" in body


# --- the two helpers ----------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("a\r\nb", "a\nb"), ("a\rb", "a\nb"), ("a\r\n\r\nb\r", "a\n\nb\n"), ("a\n\rb", "a\n\nb"),
    ("a\nb", "a\nb"), ("", ""), ("\r", "\n"),
    ("a  \r\nb\t\rc \t ", "a  \nb\t\nc \t "),
    ("  indented\n\ttabbed  ", "  indented\n\ttabbed  "),
    ("a\x0c## b", "a\n## b"), ("a\x85 \t# b", "a\n \t# b"), ("x\x0c\x0c# y", "x\x0c\n# y"),
    ("a\x0cb", "a\x0cb"), ("a\x0c b", "a\x0c b"), ("a\x0c\nb", "a\x0c\nb"),
])
def test_normalize_line_breaks_turns_a_return_into_a_newline_and_leaves_the_rest(text, expected):
    """Check `\\r\\n` and `\\r` become `\\n`, and the other characters only before a `#`."""
    assert normalize_line_breaks(text) == expected


@pytest.mark.parametrize("character", OTHER_BREAKS.values(), ids=OTHER_BREAKS.keys())
def test_normalize_line_breaks_cuts_each_other_character_only_before_a_hash(character):
    """Check each other line-break character is a newline before a `#` and stays elsewhere."""
    assert normalize_line_breaks(f"a{character}# b") == "a\n# b"
    assert normalize_line_breaks(f"a{character}  \t## b") == "a\n  \t## b"
    assert normalize_line_breaks(f"a{character}b{character}") == f"a{character}b{character}"


@pytest.mark.parametrize("text, expected", [
    ("One\rtitle\r\non\nthree lines", "One title on three lines"),
    ("Repot\r\n\r\nthe fern \n", "Repot the fern"),
    ("a \t\r\n \t b", "a b"),
    ("plain title", "plain title"),
    ("two  spaces", "two  spaces"),
    ("a\x0b\u2028 b\x85", "a b"),
    ("\u00a0ramen\u3000", "ramen"),
])
def test_fold_to_one_line_makes_each_run_of_line_breaks_one_space(text, expected):
    """Check a run of line breaks and the spaces around it become one space."""
    assert fold_to_one_line(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("no fence at all", "no fence at all"),
    ("```\ncode\n```", "```\ncode\n```"),
    ("```\ncode", "```\ncode\n```"),
    ("  ~~~~~python\ncode", "  ~~~~~python\ncode\n~~~~~"),
    ("```\na\n```\nb\n```\nc", "```\na\n```\nb\n```\nc\n```"),
    ("```\na\n~~~\nb", "```\na\n~~~\nb"),
    ("a ``` in a line", "a ``` in a line"),
])
def test_close_open_fence_closes_a_fence_the_way_the_reader_counts_them(text, expected):
    """Check a fence left open is closed with the opener's marks, and other text is unchanged."""
    assert close_open_fence(text) == expected
