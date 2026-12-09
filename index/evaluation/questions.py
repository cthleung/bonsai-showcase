"""Read the eval's questions file: one numbered question per line, with the words to grep for.

The user writes the file before seeing any results, at `0 Inbox/index eval questions.md` in the
vault. Each question is a numbered line, and a `grep:` line under it lists the words they would try
with grep, split by commas:

    1. When did I first look into a standing desk?
       grep: standing desk, sit-stand, desk riser
    2. what have I said about my commute
       grep: commute, bus, train

Every numbered line that starts at the left edge is a question. Frontmatter, headings and any
other line are left alone, so the file can hold notes too. A question with no `grep:` line gets
its own words in their place, the same words the keyword search uses, and the run and the
scores both say so.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from index.search import terms

QUESTION_LINE = re.compile(r"^(\d+)[.)]\s+(\S.*?)\s*$")
GREP_LINE = re.compile(r"^\s*(?:[-*]\s+)?grep:\s*(.*?)\s*$", re.IGNORECASE)
FRONTMATTER_FENCE = "---"


class QuestionsError(ValueError):
    """Say what's wrong with a questions file, naming the line when there is one."""


@dataclass(frozen=True)
class Question:
    """Hold one eval question, its number in the file and the words grep looks for."""

    number: int
    text: str
    grep_words: tuple[str, ...]
    grep_words_given: bool


@dataclass
class DraftQuestion:
    """Collect one question while the file is read, before its grep words are all in."""

    number: int
    text: str
    line_number: int
    grep_words: list[str] = field(default_factory=list)


def read_questions(path: Path) -> list[Question]:
    """Read a questions file and return its questions in file order."""
    return parse_questions(path.read_text(encoding="utf-8"))


def parse_questions(text: str) -> list[Question]:
    """Turn the text of a questions file into its questions, in file order.

    It raises QuestionsError for a number used twice, a `grep:` line with no question above it,
    or a file with no questions at all, since any of those would score the wrong thing.
    """
    drafts: list[DraftQuestion] = []
    for line_number, line in list_body_lines(text):
        question_match = QUESTION_LINE.match(line)
        if question_match:
            number, question_text = int(question_match.group(1)), question_match.group(2)
            drafts.append(DraftQuestion(number, question_text, line_number))
            continue
        grep_match = GREP_LINE.match(line)
        if grep_match:
            if not drafts:
                raise QuestionsError(f"line {line_number}: a grep: line with no question above it")
            drafts[-1].grep_words.extend(split_words(grep_match.group(1)))
    check_drafts(drafts)
    return [finish_question(draft) for draft in drafts]


def list_body_lines(text: str) -> list[tuple[int, str]]:
    """Return the file's lines with their line numbers, leaving out frontmatter at the top."""
    lines = text.splitlines()
    numbered = list(enumerate(lines, 1))
    if not lines or lines[0].strip() != FRONTMATTER_FENCE:
        return numbered
    for position in range(1, len(lines)):
        if lines[position].strip() == FRONTMATTER_FENCE:
            return numbered[position + 1:]
    return numbered


def split_words(raw: str) -> list[str]:
    """Split a grep line into its words or phrases, dropping empty ones."""
    return [word.strip() for word in raw.split(",") if word.strip()]


def check_drafts(drafts: list[DraftQuestion]) -> None:
    """Raise QuestionsError when there are no questions or a number turns up twice."""
    if not drafts:
        raise QuestionsError("no questions found: each one is a numbered line like `1. ...`")
    first_line_numbers: dict[int, int] = {}
    for draft in drafts:
        if draft.number in first_line_numbers:
            first_line_number = first_line_numbers[draft.number]
            raise QuestionsError(f"question {draft.number} is on line {first_line_number} "
                                 f"and again on line {draft.line_number}")
        first_line_numbers[draft.number] = draft.line_number


def finish_question(draft: DraftQuestion) -> Question:
    """Freeze a draft, giving it the question's own words when it had no grep line."""
    if draft.grep_words:
        return Question(draft.number, draft.text, tuple(draft.grep_words), True)
    return Question(draft.number, draft.text, tuple(terms(draft.text)), False)
