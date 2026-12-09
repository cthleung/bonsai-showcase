"""Write and read run.json, the eval's hidden record of which setup found what.

run.json keeps every setup's ranked hits for every question, grep's full list of matches, the
query times, the setups that couldn't run and the ids on the marking sheet, so the scores can be
worked out once the sheet is marked. It sits next to the sheet in a BONSAI_STATE folder, never in
the repo or the vault, because the hits hold chat text. Its keys are stored names, so changing
one needs a migration for the runs already on disk.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from index.evaluation.runner import EvalRun, QuestionRun, RunInfo
from index.evaluation.setups import DEPTH, Setup
from index.evaluation.sheet import Entry

RECORD_NAME = "run.json"
RECORD_FORMAT = 1


class RecordError(ValueError):
    """Say why a run.json can't be scored."""


@dataclass(frozen=True)
class RecordedQuestion:
    """Hold what run.json says about one question, in the shape the scores need."""

    number: int
    text: str
    grep_words: tuple[str, ...]
    grep_words_given: bool
    ranked: dict[str, list[str]]
    milliseconds: dict[str, int]
    grep_matches: frozenset[str]
    entries: dict[str, str]


@dataclass(frozen=True)
class RunRecord:
    """Hold a whole run.json: when it was made, the setups that ran and every question."""

    made: str
    setups: list[Setup]
    not_run: dict[str, str]
    questions: list[RecordedQuestion]


def make_record(evaluation: EvalRun, pools: dict[int, list[Entry]], info: RunInfo) -> dict:
    """Return the run as the JSON-ready dict that goes into run.json."""
    return {
        "format": RECORD_FORMAT,
        "made": info.made,
        "questions_file": info.questions_file,
        "seed": info.seed,
        "depth": DEPTH,
        "models": info.model_files,
        "setups": [asdict(setup) for setup in evaluation.list_ran()],
        "not_run": evaluation.not_run,
        "questions": [record_question(question_run, pools[question_run.question.number])
                      for question_run in evaluation.questions],
    }


def record_question(question_run: QuestionRun, entries: list[Entry]) -> dict:
    """Return one question's part of run.json."""
    question = question_run.question
    answers = {
        setup_name: {"ms": answer.milliseconds, "hits": [asdict(hit) for hit in answer.hits]}
        for setup_name, answer in question_run.answers.items()
    }
    return {
        "number": question.number,
        "text": question.text,
        "grep_words": list(question.grep_words),
        "grep_words_given": question.grep_words_given,
        "grep_matches": question_run.grep_matches,
        "answers": answers,
        "entries": [{"id": entry.entry_id, "path": entry.path} for entry in entries],
    }


def write_record(path: Path, record: dict) -> None:
    """Write run.json, readable and with the chat text left as it is."""
    text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def read_record(path: Path) -> RunRecord:
    """Read run.json back for scoring, refusing a format this code doesn't know."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("format") != RECORD_FORMAT:
        raise RecordError(f"{path} has format {record.get('format')}, and this code reads "
                          f"format {RECORD_FORMAT}")
    ran_setups = [Setup(**setup) for setup in record["setups"]]
    recorded = [read_question(question) for question in record["questions"]]
    return RunRecord(record["made"], ran_setups, record["not_run"], recorded)


def read_question(question: dict) -> RecordedQuestion:
    """Turn one question's part of run.json into a RecordedQuestion."""
    answers = question["answers"]
    ranked = {name: [hit["path"] for hit in answer["hits"]] for name, answer in answers.items()}
    milliseconds = {name: int(answer["ms"]) for name, answer in answers.items()}
    entries = {entry["id"]: entry["path"] for entry in question["entries"]}
    return RecordedQuestion(question["number"], question["text"], tuple(question["grep_words"]),
                            question["grep_words_given"], ranked, milliseconds,
                            frozenset(question["grep_matches"]), entries)
