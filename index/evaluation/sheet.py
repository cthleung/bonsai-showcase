"""Pool every setup's top 10 into one marking sheet with the setups hidden, and read the marks back.

A question gets one entry per note, whichever setups found it. The pool is gathered in an order
that doesn't depend on the setups, shuffled with the seed kept in run.json, and numbered after the
shuffle, so an entry's id, place and snippets say nothing about who found it. Every turn any
setup pointed at is shown, in turn order, since cutting some would hide the turn one setup found.
The user ticks the relevant entries and then the question's done box: an empty box under a done
question means not relevant, and one under a question that isn't done means not marked yet.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

from index.evaluation.questions import Question
from index.evaluation.runner import EvalRun, QuestionRun, RunInfo
from index.search import Hit

SHEET_NAME = "marking sheet.md"
TICKED = "xX"
ENTRY_LINE = re.compile(r"^\s*[-*] \[([ xX])\] \*\*(\d+\.\d+)\*\*")
PATH_LINE = re.compile(r"^\s+[-*] .*`([^`]+)`\s*$")
DONE_LINE = re.compile(r"^\s*[-*] \[([ xX])\] \*\*Question (\d+) done\*\*")


class SheetError(ValueError):
    """Say what's wrong with a marking sheet, so nothing gets scored from a broken one."""


@dataclass(frozen=True)
class TurnSnippet:
    """Hold one turn a setup pointed at inside a note, with its snippet."""

    turn: int | None
    snippet: str


@dataclass(frozen=True)
class Entry:
    """Hold one pooled result on the sheet: its id, the note and the turns the setups found."""

    entry_id: str
    path: str
    title: str
    date: str
    source: str
    turns: tuple[TurnSnippet, ...]


@dataclass(frozen=True)
class EntryMark:
    """Hold what the sheet says about one entry: whether it's ticked and the note it shows."""

    ticked: bool
    path: str


@dataclass(frozen=True)
class Marks:
    """Hold what a marked sheet says: every entry on it by id, and which questions are done."""

    entries: dict[str, EntryMark]
    done: frozenset[int]


def pool_run(evaluation: EvalRun, seed: int) -> dict[int, list[Entry]]:
    """Pool and shuffle every question's results, keyed by question number."""
    shuffler = random.Random(seed)
    return {question_run.question.number: pool_question(question_run, shuffler)
            for question_run in evaluation.questions}


def pool_question(question_run: QuestionRun, shuffler: random.Random) -> list[Entry]:
    """Pool every setup's top 10 for one question into one shuffled list, one entry per note.

    The setups are read in name order and the notes sorted before the shuffle, so the order the
    setups ran in can't leak into the sheet.
    """
    first_hits: dict[str, Hit] = {}
    snippets: dict[str, dict[int | None, str]] = {}
    for setup_name in sorted(question_run.answers):
        for hit in question_run.answers[setup_name].hits:
            first_hits.setdefault(hit.path, hit)
            snippets.setdefault(hit.path, {}).setdefault(hit.turn, hit.snippet)
    paths = sorted(first_hits)
    shuffler.shuffle(paths)
    width = max(2, len(str(len(paths))))
    number = question_run.question.number
    return [make_entry(f"{number}.{position:0{width}d}", first_hits[path], snippets[path])
            for position, path in enumerate(paths, 1)]


def make_entry(entry_id: str, hit: Hit, snippets: dict[int | None, str]) -> Entry:
    """Make one sheet entry from a note's first hit and the snippet of every turn found."""
    turns = tuple(TurnSnippet(turn, snippets[turn]) for turn in sorted(snippets, key=order_turn))
    title = " ".join(str(hit.title).split()) or Path(hit.path).stem
    return Entry(entry_id, hit.path, title, hit.date, hit.source, turns)


def order_turn(turn: int | None) -> tuple[bool, int]:
    """Return a sort key that puts a memory note's single chunk first, then turns by number."""
    return (turn is not None, turn or 0)


def render_sheet(evaluation: EvalRun, pools: dict[int, list[Entry]], info: RunInfo,
                 out_dir: Path) -> str:
    """Return the marking sheet's text: how to mark it, then each question with its results."""
    count = len(evaluation.questions)
    lines = [
        "# Search eval marking sheet",
        "",
        f"Made {info.made} from `{info.questions_file}`, with {count} questions. Every result "
        "here came from at least one setup, and which one is hidden, so leave `run.json` shut "
        "until the whole sheet is marked.",
        "",
        "Tick the box of every result that answers the question, and leave the rest empty. When "
        "a question is done, tick its done box at the bottom, so its empty boxes count as not "
        "relevant. Then score the sheet:",
        "",
        f'    python -m index.evaluation score --out "{out_dir}"',
    ]
    for question_run in evaluation.questions:
        question = question_run.question
        lines += render_question(question, pools[question.number])
    return "\n".join(lines) + "\n"


def render_question(question: Question, entries: list[Entry]) -> list[str]:
    """Return the sheet lines for one question: the question, its entries and its done box."""
    lines = ["", f"## Question {question.number}", "", f"> {question.text}", ""]
    if not entries:
        lines.append("No setup found anything for this question.")
    for entry in entries:
        lines += render_entry(entry)
    lines += ["", f"- [ ] **Question {question.number} done**"]
    return lines


def render_entry(entry: Entry) -> list[str]:
    """Return the lines for one entry: its box and title, where the note is, and its snippets."""
    lines = [f"- [ ] **{entry.entry_id}** {entry.title}",
             f"    - {entry.date}, {entry.source}, `{entry.path}`"]
    for turn_snippet in entry.turns:
        label = "note" if turn_snippet.turn is None else f"turn {turn_snippet.turn}"
        lines.append(f"    - {label}: {turn_snippet.snippet}")
    return lines


def read_marks(text: str) -> Marks:
    """Read every entry's tick and note path, and the done boxes, from a marking sheet.

    The path comes from the line under the entry's box, so the scores can check each id still
    shows the note run.json gave it. It raises SheetError when an entry id turns up twice, since
    a copied line would count twice.
    """
    entries: dict[str, EntryMark] = {}
    done: set[int] = set()
    lines = text.splitlines()
    for position, line in enumerate(lines):
        entry_match = ENTRY_LINE.match(line)
        if entry_match:
            entry_id = entry_match.group(2)
            if entry_id in entries:
                raise SheetError(f"entry {entry_id} is on the sheet twice")
            ticked = entry_match.group(1) in TICKED
            entries[entry_id] = EntryMark(ticked, find_entry_path(lines, position + 1))
            continue
        done_match = DONE_LINE.match(line)
        if done_match and done_match.group(1) in TICKED:
            done.add(int(done_match.group(2)))
    return Marks(entries, frozenset(done))


def find_entry_path(lines: list[str], position: int) -> str:
    """Return the note path on the line under an entry's box, or "" when that line isn't one."""
    if position >= len(lines):
        return ""
    path_match = PATH_LINE.match(lines[position])
    return path_match.group(1) if path_match else ""
