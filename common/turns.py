"""Split a captured chat note into turns: one parser for everything that reads chat notes.

    from common.turns import parse_turns
    chat = parse_turns(body, meta.get("message_count"))
    for turn in chat.turns:
        turn.number, turn.date, turn.you, turn.answer
        # turn.text is the raw turn, heading included
    if chat.ambiguous:                             # still fine to read, never fine to quote from
        ...

Both writers (capture/chatnote.py and capture/sessionnote.py, `render_body`) write each turn as

    ## 3. You (2026-11-10)
    > the bit of an answer the user quoted back, if any
    the user's prompt
    ### ChatGPT                           (or Claude Code, Codex...)
    the answer, its own headings pushed down to #### or deeper outside code fences

An answer or a prompt can hold text that looks like a turn heading, most often inside a code block
(an answer showing the note format). Two signals settle which headings are real, because each one
alone gets some cases wrong:

- Sequence: a `## N. You` line counts only when N is the previous turn's number plus 1. That
  drops a fake heading with the wrong number (`## 9. You` inside turn 2).
- Fences: when two lines could be turn N, the one outside a code fence wins. That drops a fake
  heading with the right number (`## 2. You` inside a code block in turn 1's answer).

Fence state is tracked the way capture's `push_headings` tracks it (`chatnote._FENCE`: a line that
starts with ``` or ~~~ opens or closes a fence), and it starts closed again at every real turn
heading, since the writers always write those outside a fence. So a fence one answer never closes
can't flip the rest of the note.

When the fences can't settle it, the chat is marked ambiguous:
- two lines outside a fence could both be turn N (a note pasted into a prompt);
- no line outside a fence could be turn N, and either several fenced ones could, or there's no
  `message_count` to say whether the lone fenced one is real (a real heading after a fence an
  answer never closed) or a fake (a note-format example in the last answer). With a
  `message_count`, the reading whose count matches it wins;
- the note has no `## 1. You`, but has other turn headings (read from the first one anyway);
- the number of turns found isn't the frontmatter `message_count` (both writers set it to the
  number of turns), the backstop for anything the rules above miss;
- in one turn, the place the answer starts can't be told (see `split_turn_lines`).

An ambiguous chat is still read (the night job, the filter, the index), but its turns
are never used as the user's own words: dream/quotes.py gives it no words for the quote exemption
or provenance, and dream/reflect.py's quote check refuses every quote from it.

The user's side of a turn (`you`) is everything from the heading to the answer heading, minus every
`>` line (those quote an AI answer back, so they're never the user's words), stripped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from capture.chatnote import _FENCE

TURN_RX = re.compile(r"^## (\d+)\. You\b")
DATE_RX = re.compile(r"^## \d+\. You \((\d{4}-\d{2}-\d{2})[^)]*\)")
ANSWER_RX = re.compile(r"^### ")


@dataclass
class Turn:
    """Hold one turn of a chat: the user's words, the answer, and the raw text they came from."""

    number: int
    # The date in the heading, or None when it carries none.
    date: str | None
    # The `## N. You (...)` line.
    heading: str
    # The raw turn: its heading line and every line up to the next turn.
    text: str
    # the user's words: everything up to the answer heading, with the `>` lines left out.
    you: str
    # Everything after the answer heading, or '' when there's none.
    answer: str
    # True when the answer heading couldn't be told for sure.
    ambiguous: bool = False


@dataclass
class ChatTurns:
    """Hold the turns of one chat note, and whether reading them took a guess."""

    turns: list[Turn] = field(default_factory=list)
    ambiguous: bool = False
    # What made the chat ambiguous, kept for logs and tests.
    why: list[str] = field(default_factory=list)


def _count(message_count) -> int | None:
    """Frontmatter `message_count` as an int, or None when it's missing or not a plain number."""
    text = str(message_count).strip() if message_count is not None else ""
    return int(text) if text.isdigit() else None


def _fence_flags(lines: list[str]) -> list[bool]:
    """Return, for each line, whether it sits inside a code fence, starting closed at lines[0].

    A fence line itself counts as inside.
    """
    flags, fenced = [], False
    for line in lines:
        if _FENCE.match(line):
            fenced = not fenced
            flags.append(True)
        else:
            flags.append(fenced)
    return flags


def split_turn_lines(lines: list[str]) -> tuple[str, str, bool]:
    """Split the lines after a turn heading into the user's words, the answer and an ambiguous flag.

    The answer starts at the last `### ` line outside a code fence (capture pushes every heading of
    an answer to #### or deeper outside fences, so a `### My role` the user typed in a prompt comes
    before it). With no `### ` line outside a fence, the last `### ` line of any kind. With no
    `### ` line at all, the whole turn is the user's.

    When the fence state is still open at the end of the turn, the fences may be read the wrong way
    round (a prompt that opened a fence and never closed it). If reading them the other way round
    would move the answer heading, the turn is ambiguous.
    """
    flags = _fence_flags(lines)
    heads = [position for position, line in enumerate(lines) if ANSWER_RX.match(line)]
    outside = [position for position in heads if not flags[position]]
    cut = (outside or heads or [None])[-1]
    ambiguous = False
    if heads and flags and _open_at_end(lines):
        inside = [position for position in heads if flags[position]]
        ambiguous = (inside or heads)[-1] != cut
    mine = lines if cut is None else lines[:cut]
    answer = [] if cut is None else lines[cut + 1:]
    you = "\n".join(line for line in mine if not line.lstrip().startswith(">")).strip()
    return you, "\n".join(answer).strip(), ambiguous


def _open_at_end(lines: list[str]) -> bool:
    """Return True when the lines leave a code fence open at the end."""
    return sum(1 for line in lines if _FENCE.match(line)) % 2 == 1


def split_turn(text: str) -> tuple[str, str, bool]:
    """Split one turn's text like split_turn_lines, with or without its `## N. You` heading line."""
    lines = text.split("\n")
    if lines and TURN_RX.match(lines[0]):
        lines = lines[1:]
    return split_turn_lines(lines)


def _scan(lines: list[str], start: int, number: int):
    """Look for the heading of one turn number from lines[start], with the fence closed there.

    It returns four things: the heading's line index or None, whether that line is outside a
    fence, how many fenced candidates it saw, and a duplicate flag. The flag is True when a
    heading for turn number - 1 turned up outside a fence before any fenced candidate, which
    only counts when start is past the first line.
    """
    fenced, first_fenced, fenced_count, duplicate = False, None, 0, False
    for position in range(start, len(lines)):
        line = lines[position]
        if _FENCE.match(line):
            fenced = not fenced
            continue
        match = TURN_RX.match(line)
        if not match:
            continue
        heading_number = int(match.group(1))
        if heading_number == number:
            if not fenced:
                return position, True, fenced_count, duplicate
            fenced_count += 1
            if first_fenced is None:
                first_fenced = position
        elif (heading_number == number - 1 and not fenced and first_fenced is None
              and start > 0):
            duplicate = True
        elif heading_number == number + 1 and not fenced and first_fenced is not None:
            # The next turn's heading is outside a fence, so the fenced one is the only candidate.
            break
    return first_fenced, False, fenced_count, duplicate


def _flag(chat: ChatTurns, why: str) -> None:
    """Mark the chat ambiguous and record why, once per reason."""
    chat.ambiguous = True
    if why not in chat.why:
        chat.why.append(why)


def _find_starts(lines: list[str], count: int | None, chat: ChatTurns) -> list[int]:
    """Find the line each turn starts on, each one numbered one past the last, flagging guesses."""
    starts: list[int] = []
    number, search_from = 1, 0
    while True:
        start, clean, fenced_count, duplicate = _scan(lines, search_from, number)
        if duplicate:
            _flag(chat, f"two headings outside a fence could be turn {number - 1}")
        if start is None and number == 1:
            first = next((line_number for line_number, line in enumerate(lines)
                          if TURN_RX.match(line)), None)
            if first is None:
                break
            _flag(chat, "no turn 1")
            number = int(TURN_RX.match(lines[first]).group(1))
            start, clean, fenced_count = first, True, 0
        if start is None:
            break
        if not clean:
            if count is not None and count == number - 1:
                # The count says the chat ends here, so the lone fenced heading is a fake.
                break
            if count is None:
                _flag(chat, f"turn {number} is only inside a code fence, and there's no "
                            f"message_count")
            elif fenced_count > 1:
                _flag(chat, f"several headings inside code fences could be turn {number}")
        starts.append(start)
        number, search_from = number + 1, start + 1
    return starts


def _read_turn(lines: list[str], start: int, end: int) -> Turn:
    """Read the turn that runs from the heading at lines[start] up to lines[end]."""
    heading = lines[start]
    you, answer, unsure = split_turn_lines(lines[start + 1:end])
    date = DATE_RX.match(heading)
    return Turn(int(TURN_RX.match(heading).group(1)), date.group(1) if date else None,
                heading, "\n".join(lines[start:end]), you, answer, unsure)


def parse_turns(body: str, message_count=None) -> ChatTurns:
    """Split a chat note's body into turns, by the rules in this module's docstring.

    message_count is the note's frontmatter value, of any type, and it's ignored when it isn't a
    plain number.
    """
    lines = str(body or "").split("\n")
    count = _count(message_count)
    chat = ChatTurns()
    # 1. Find the line each turn starts on.
    starts = _find_starts(lines, count, chat)
    # 2. Split each turn into the user's words and the answer.
    for place, start in enumerate(starts):
        end = starts[place + 1] if place + 1 < len(starts) else len(lines)
        turn = _read_turn(lines, start, end)
        if turn.ambiguous:
            _flag(chat, f"turn {turn.number}: where the answer starts can't be told")
        chat.turns.append(turn)
    # 3. Check the count against message_count, the backstop for anything the rules above miss.
    if count is not None and chat.turns and len(chat.turns) != count:
        _flag(chat, f"{len(chat.turns)} turns found, message_count says {count}")
    return chat
