"""Run the search eval, or score its marking sheet.

python -m index.evaluation <command>

    check [--model KEY=PATH]
        List every setup with the model files and indexes it needs, and whether each one is on
        this computer. It starts nothing and needs no GPU.
    run [--questions FILE] [--out DIR] [--setups NAME,NAME] [--model KEY=PATH] [--seed N]
        Answer every question with every setup, then write `marking sheet.md` and `run.json`
        to DIR, which is BONSAI_STATE/index/eval/<today> unless --out says otherwise. Grep always
        runs. It needs the GPU, and it refuses a folder that already holds a sheet, so a marked
        sheet is never written over. It also refuses to start when the index is behind the
        vault, so run `python -m index build` just before it.
    score [--out DIR]
        Score the marked sheet in DIR (the newest run unless --out says otherwise) and write
        `scores.md` beside it.

The questions file is `0 Inbox/index eval questions.md` in the vault unless --questions names
another, and index/evaluation/questions.py has its format. --model points a model key at another
GGUF file, and `check` lists the keys.
"""
from __future__ import annotations

import argparse
import datetime
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

import index.settings
from index.evaluation.live import LiveModels, list_model_files
from index.evaluation.questions import read_questions
from index.evaluation.record import RECORD_NAME, make_record, read_record, write_record
from index.evaluation.runner import RunInfo, run_eval
from index.evaluation.scoring import SCORES_NAME, render_scores, score_run
from index.evaluation.setups import (GREP, SETUPS, ModelSource, SetupFailed, find_setups,
                                     list_model_keys)
from index.evaluation.sheet import SHEET_NAME, pool_run, read_marks, render_sheet
from index.settings import Settings

QUESTIONS_FILE = Path("0 Inbox") / "index eval questions.md"
EVAL_FOLDER = "eval"
SEED_RANGE = 1_000_000


@dataclass(frozen=True)
class RunOptions:
    """Carry what one `run` was asked for: the questions, the folder, the setups and the models."""

    questions_file: Path
    out_dir: Path
    setup_names: list[str]
    seed: int
    model_files: dict[str, Path] = field(default_factory=dict)


def parse_model_overrides(values: list[str]) -> dict[str, Path]:
    """Turn the --model KEY=PATH values into a dict, refusing a key no setup uses."""
    keys = list_model_keys(SETUPS)
    overrides = {}
    for value in values:
        key, _, path = value.partition("=")
        if key not in keys or not path:
            raise ValueError(f"--model wants KEY=PATH with KEY one of {', '.join(sorted(keys))}, "
                             f"not {value!r}")
        overrides[key] = Path(path)
    return overrides


def list_check_lines(model_source: LiveModels) -> list[str]:
    """Return one line per setup saying whether each model file and index it needs is here."""
    lines = []
    for setup in SETUPS:
        needs = []
        for key in setup.list_models():
            model_file = model_source.model_files[key]
            needs.append(f"{key} {describe_file(model_file)}")
        if setup.embedder:
            needs.append(f"index {describe_index(model_source, setup.embedder)}")
        lines.append(f"{setup.name}: {'; '.join(needs) or 'no model'}")
    return lines


def describe_file(path: Path) -> str:
    """Say where a file is and whether it's there."""
    state = "here" if path.is_file() else "missing"
    return f"at {path} ({state})"


def describe_index(model_source: LiveModels, embedder_key: str) -> str:
    """Say where an embedding model's index is, and who makes it when it isn't there yet."""
    db_path = model_source.make_model_settings(embedder_key).db_path
    if db_path.is_file():
        return f"at {db_path} (here)"
    if model_source.is_configured(embedder_key):
        return f"at {db_path} (missing: run `python -m index build`)"
    return f"at {db_path} (the run builds it)"


def run_command(options: RunOptions, index_settings: Settings, model_source: ModelSource) -> Path:
    """Answer every question with the chosen setups, then write the marking sheet and run.json."""
    # 1. Refuse a folder that already holds a sheet, so a marked one is never written over.
    sheet_path = options.out_dir / SHEET_NAME
    if sheet_path.exists():
        raise FileExistsError(f"{sheet_path} already exists; pass another --out")
    # 2. Read the questions and the setups before any model starts, so a typo stops the run early.
    asked = read_questions(options.questions_file)
    chosen = find_setups([GREP, *(options.setup_names or [setup.name for setup in SETUPS])])
    without_grep_line = [str(question.number) for question in asked
                         if not question.grep_words_given]
    if without_grep_line:
        print(f"eval: no grep line for question {', '.join(without_grep_line)}, so grep uses its "
              "words")
    # 3. Answer every question with every setup, grep always among them.
    evaluation = run_eval(asked, chosen, index_settings.vault, model_source)
    # 4. Pool and shuffle the answers, then write the hidden record and the blind sheet.
    used_keys = list_model_keys(chosen)
    model_files = {key: str(path) for key, path in options.model_files.items() if key in used_keys}
    made = datetime.datetime.now().isoformat(timespec="minutes")
    info = RunInfo(made, str(options.questions_file), options.seed, model_files)
    pools = pool_run(evaluation, options.seed)
    options.out_dir.mkdir(parents=True, exist_ok=True)
    write_record(options.out_dir / RECORD_NAME, make_record(evaluation, pools, info))
    sheet_text = render_sheet(evaluation, pools, info, options.out_dir)
    sheet_path.write_text(sheet_text, encoding="utf-8", newline="\n")
    return options.out_dir


def score_command(out_dir: Path) -> str:
    """Score the marked sheet in a run folder, write scores.md there and return the report."""
    run_record = read_record(out_dir / RECORD_NAME)
    marks = read_marks((out_dir / SHEET_NAME).read_text(encoding="utf-8"))
    report = render_scores(score_run(run_record, marks))
    (out_dir / SCORES_NAME).write_text(report, encoding="utf-8", newline="\n")
    return report


def find_newest_run(eval_root: Path) -> Path:
    """Return the run folder whose name sorts last, the newest one for dated names."""
    runs = []
    if eval_root.is_dir():
        runs = sorted(folder for folder in eval_root.iterdir() if (folder / RECORD_NAME).is_file())
    if not runs:
        raise FileNotFoundError(f"no eval run under {eval_root}: run `python -m index.evaluation "
                                "run` first")
    return runs[-1]


def make_parser() -> argparse.ArgumentParser:
    """Build the command line: check, run and score."""
    parser = argparse.ArgumentParser(prog="python -m index.evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--model", action="append", default=[])
    run = commands.add_parser("run")
    run.add_argument("--questions", type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument("--setups", default="")
    run.add_argument("--model", action="append", default=[])
    run.add_argument("--seed", type=int)
    score = commands.add_parser("score")
    score.add_argument("--out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return 0 when it worked and 1 when it stopped on a problem."""
    arguments = make_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    index_settings = index.settings.load()
    eval_root = index_settings.index_dir / EVAL_FOLDER
    try:
        if arguments.command == "score":
            print(score_command(arguments.out or find_newest_run(eval_root)), end="")
            return 0
        overrides = parse_model_overrides(arguments.model)
        model_files = list_model_files(index_settings, overrides)
        model_source = LiveModels(index_settings, model_files)
        if arguments.command == "check":
            print("\n".join(list_check_lines(model_source)))
            return 0
        today = datetime.date.today().isoformat()
        names = [name.strip() for name in arguments.setups.split(",") if name.strip()]
        seed = arguments.seed if arguments.seed is not None else secrets.randbelow(SEED_RANGE)
        options = RunOptions(arguments.questions or index_settings.vault / QUESTIONS_FILE,
                             arguments.out or eval_root / today, names, seed, model_files)
        out_dir = run_command(options, index_settings, model_source)
        print(f"eval: wrote {out_dir / SHEET_NAME}; mark it, then run `python -m index.evaluation "
              f'score --out "{out_dir}"`')
        return 0
    except (ValueError, SetupFailed, OSError) as error:
        print(f"eval: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
