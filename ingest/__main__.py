"""Show the sources and run them, from the hourly job or by hand.

python -m ingest <command>

    status                     print each source with its switch, whether it's on and how many
                               items the store holds for it, without importing any source
    run [--dry-run] [--seconds N] [SOURCE]
                               run every source whose switch is on, or the one named even when its
                               switch is off. --dry-run reads the real input, prints the counts
                               and writes nothing. --seconds is the time the run shares among its
                               sources (18 minutes without it)

`capture hourly` starts `python -m ingest run --seconds N` as a child process once it has
finished, when no other job holds capture's or the night's lock. The exit code is 0 when the run
went well, including a run with no switch on. It's 1 when a source stopped on an error, the
store wouldn't open, the visibility rules step failed or the name matched no source, and it's 2 for
a usage error, which is argparse's own code. It's 3 when another run holds the lock, so the hourly
job can tell that apart.
"""
from __future__ import annotations

import argparse
import sys

from common import config
from ingest import registry, runner
from ingest.catalog import Catalog
from ingest.runner import RunOutcome, UnknownSourceError
from ingest.settings import IngestSettings, load

LOCK_HELD_EXIT = 3
DRY_RUN_NOTE = ("note: a real run re-tags the stored items first, so an item counted as updated "
                "here may already be right when a real run's source writes it")


def read_seconds(text: str) -> int:
    """Return a whole number of seconds more than 0, or raise the error argparse reports."""
    if not text.isdigit() or int(text) == 0:
        raise argparse.ArgumentTypeError("a whole number of seconds, more than 0")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser, with one subcommand for each command."""
    parser = argparse.ArgumentParser(prog="python -m ingest",
                                     description=__doc__.split("\n\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="list the sources and their switches")
    run_parser = subparsers.add_parser("run", help="run the sources that are switched on")
    run_parser.add_argument("source", nargs="?", help="run only this source, switch or not")
    run_parser.add_argument("--dry-run", action="store_true",
                            help="read the input, print the counts and write nothing")
    run_parser.add_argument("--seconds", type=read_seconds, default=runner.TOTAL_BUDGET_SECONDS,
                            help="the time the run shares among its sources")
    return parser


def show_status(ingest_settings: IngestSettings) -> None:
    """Print one line for each source: its name, switch, state and item count."""
    store = Catalog.open(ingest_settings.db_path, read_only=True)
    try:
        for entry in registry.list_sources():
            state = "on" if ingest_settings.is_on(entry.name) else "off"
            count = store.count_items(entry.name)
            print(f"{entry.name:20} {entry.switch:32} {state:4} {count} items")
    finally:
        store.close()


def print_outcome(outcome: RunOutcome) -> None:
    """Print what each source did, the counts only and never any text from the data."""
    if outcome.lock_held:
        print("another ingest run holds the lock; try again when it's done")
    if outcome.store_error:
        print(f"the store didn't open ({outcome.store_error})")
    if outcome.rules_error:
        print(f"the visibility rules step stopped the run ({outcome.rules_error})")
    for result in outcome.results:
        if result.failed_kind:
            print(f"{result.source}: stopped ({result.failed_kind})")
        elif result.skipped_reason:
            print(f"{result.source}: skipped, {result.skipped_reason}")
        else:
            print("\n".join(f"{result.source}: {line}" for line in result.report.list_lines()))
    if not (outcome.results or outcome.lock_held or outcome.store_error or outcome.rules_error):
        print("no source is switched on")


def run_command(ingest_settings: IngestSettings, args: argparse.Namespace) -> int:
    """Run the sources the command line asks for, and return the exit code."""
    names = (args.source,) if args.source else ()
    try:
        outcome = runner.run_sources(ingest_settings, names, args.dry_run, args.seconds)
    except UnknownSourceError as error:
        print(f"no source called {error}; `python -m ingest status` lists them")
        return 1
    print_outcome(outcome)
    if args.dry_run and outcome.results:
        print(DRY_RUN_NOTE)
    if outcome.lock_held:
        return LOCK_HELD_EXIT
    return 1 if outcome.failures or outcome.store_error or outcome.rules_error else 0


def main(argv: list[str] | None = None) -> int:
    """Run one ingest command and return its exit code (see the module docstring)."""
    args = build_parser().parse_args(argv)
    try:
        ingest_settings = load()
    except config.ConfigError as error:
        print(error)
        return 1
    if args.command == "status":
        show_status(ingest_settings)
        return 0
    return run_command(ingest_settings, args)


if __name__ == "__main__":
    sys.exit(main())
