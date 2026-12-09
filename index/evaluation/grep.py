"""Run the grep setup: the question's grep words, looked for in the full text of each indexed note.

It does what `rg --ignore-case --fixed-strings --files-with-matches` does with one run per word: a
note matches when it holds any of the words as plain text, case ignored. Grep searches the notes
the configured index holds, with any note that has no chunks left out, so grep and the index
setups compete over the same notes and every note on the marking sheet has a turn and a snippet.
It reads the whole file where the index trims long answers. rg lists files in no useful order, so
grep's top 10 is the notes holding the most of the words, then the most matches, then the newest.
The full list of matches is kept as well, since "a chat grep missed" can mean missing from grep's
top 10 or from everything it matched.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

from index import chunking, search, store
from index.evaluation.questions import Question
from index.evaluation.setups import DEPTH, Answer
from index.evaluation.snapshot import (IndexBehind, describe_notes, hash_note, list_differences,
                                       list_note_hashes)


@dataclass(frozen=True)
class NoteText:
    """Hold one indexed note's vault path, its text with case folded and its date."""

    path: str
    folded: str
    date: str


@dataclass(frozen=True)
class GrepMatch:
    """Record one note grep matched, with the counts its place in the list comes from."""

    path: str
    words_found: int
    occurrences: int
    date: str


@dataclass(frozen=True)
class GrepAnswer:
    """Hold grep's answer to one question: its top 10 as hits, and every note it matched."""

    answer: Answer
    matched_paths: list[str]


def read_notes(vault: Path, database: sqlite3.Connection) -> list[NoteText]:
    """Read every note the index covers once, and refuse a vault the index is behind on.

    Every question greps the same texts, so each file is read only once, and the same bytes are
    hashed against the index's notes table. A note captured, changed or removed since the last
    build raises IndexBehind, since only some setups could find it. A note the index holds with
    no chunks (a chat with no turns) is left out, because no index setup can return it.
    """
    rows = store.note_rows(database)
    vault_hashes: dict[str, str] = {}
    texts = []
    for note_file, _ in chunking.note_files(vault):
        data = note_file.read_bytes()
        text = chunking.decode(data)
        if chunking.skip_reason(text):
            continue
        note_path = note_file.relative_to(vault).as_posix()
        vault_hashes[note_path] = hash_note(data)
        row = rows.get(note_path)
        if row is not None and row["chunks"]:
            texts.append(NoteText(note_path, text.casefold(), row["date"] or ""))
    behind = list_differences(list_note_hashes(database), vault_hashes)
    if behind:
        raise IndexBehind(f"the index doesn't match the vault on {describe_notes(behind)}, so "
                          "only some setups could find them: run `python -m index build`, then "
                          "the eval again")
    return texts


def fold_words(words: tuple[str, ...]) -> list[str]:
    """Return the grep words with case folded, leaving out empty ones."""
    return [word.casefold() for word in words if word.strip()]


def grep_notes(notes: list[NoteText], words: tuple[str, ...]) -> list[GrepMatch]:
    """Return every note holding any of the words, best first.

    Python's sort keeps ties in place, so sorting by path, then newest date, then the counts puts
    the counts first and breaks their ties by date and then by path.
    """
    folded_words = fold_words(words)
    matches = []
    for note in notes:
        counts = [note.folded.count(word) for word in folded_words]
        words_found = sum(1 for count in counts if count)
        if words_found:
            matches.append(GrepMatch(note.path, words_found, sum(counts), note.date))
    matches.sort(key=attrgetter("path"))
    matches.sort(key=attrgetter("date"), reverse=True)
    matches.sort(key=rank_by_counts)
    return matches


def rank_by_counts(match: GrepMatch) -> tuple[int, int]:
    """Return a sort key that puts the most words found first, then the most matches."""
    return (-match.words_found, -match.occurrences)


def answer_with_grep(question: Question, notes: list[NoteText],
                     database: sqlite3.Connection) -> GrepAnswer:
    """Grep for one question and turn its top 10 into hits like the index setups give."""
    started = time.perf_counter()
    matches = grep_notes(notes, question.grep_words)
    milliseconds = int((time.perf_counter() - started) * 1000)
    hits = [make_grep_hit(database, match, question) for match in matches[:DEPTH]]
    return GrepAnswer(Answer(hits, milliseconds), [match.path for match in matches])


def make_grep_hit(database: sqlite3.Connection, match: GrepMatch, question: Question) -> search.Hit:
    """Make a grep match look like any other hit, pointing at the first turn with a grep word.

    The snippet comes from that turn's chunk through search.snippet(), the same way the index
    setups make theirs, so nothing on the marking sheet gives away which setup found a note.
    read_notes() only hands grep notes with chunks, so a note with none means the index changed
    during the run, and it raises IndexBehind rather than put an entry with no snippet on the sheet.
    """
    rows = database.execute("SELECT id, title, date, source, turn, text FROM chunks WHERE path = ? "
                            "ORDER BY id", (match.path,)).fetchall()
    if not rows:
        raise IndexBehind(f"{match.path} lost its chunks in the index during the run: run the "
                          "eval again")
    folded_words = fold_words(question.grep_words)
    row = next((candidate for candidate in rows if holds_any(candidate["text"], folded_words)),
               rows[0])
    snippet = search.snippet(row["text"], search.terms(question.text))
    return search.Hit(match.path, row["title"], row["date"], row["turn"], row["source"], snippet,
                      float(match.occurrences), row["id"])


def holds_any(text: str, folded_words: list[str]) -> bool:
    """Say whether a text holds any of the words, case ignored."""
    folded = text.casefold()
    return any(word in folded for word in folded_words)
