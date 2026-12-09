"""Run the sources whose switches are on, each inside its time budget, under the runner's own lock.

    outcome = run_sources(ingest_settings)                    # every source that's switched on
    outcome = run_sources(ingest_settings, ("games",), True)  # a dry run of one source by name

A source is imported only when its switch is on or when it's named. A source that raises
(ImportError included) or calls sys.exit is logged as that source's failure by the error's kind
only, never by its message, because a parser's error can quote a mail or a DM, and the sources
after it still run. A source whose `needs` name a package that isn't installed is skipped, with
the package's name, and the others run. The budgets are shares of one total that stays under the
hourly job's 20-minute limit, and a source keeps to its share by checking `context.out_of_time()`
between batches. With every switch off the runner returns before it touches the disk.

Once the store is open and every source is imported, and before the first pull, the runner applies
the user's visibility rules (ingest/apply_rules.py): it loads them once, writes their handles,
re-tags what's stored and sets the catalog's picker, which stays set for every source of the run.
A real run's store also gets the function that keeps units in step with their items, as soon as
it's open. A failure in the step is logged by its kind and ends the run before any source writes,
and a rules file that can't be read is one of those, logged with the number of the bad line and
never its text. Nothing stored changes in that case.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from common import events, pidlock
from ingest import apply_rules, registry
from ingest.catalog import Catalog, CatalogError
from ingest.registry import SourceEntry
from ingest.settings import IngestSettings
from ingest.spec import PullReport, SourceContext, SourceSpec

JOB = "ingest"
# The most characters of a package name from a source's `needs` that a skip line shows.
MAX_NAME_SHOWN = 100
# Why a source is skipped when its `needs` isn't a list of package names. The words are fixed.
WRONG_NEEDS = "its `needs` isn't a list of package names"
LOCK_LABEL = "lock"
# What opening the store can raise: SQLite's errors, a newer schema, a folder that can't be made.
STORE_ERRORS = (sqlite3.Error, CatalogError, OSError)
# What a run shares among its sources when nothing says otherwise, by hand. The hourly job passes
# `--seconds` with what it has, which is never more than the 20 minutes it gives the child.
TOTAL_BUDGET_SECONDS = 18 * 60


class UnknownSourceError(Exception):
    """Say a name on the command line matches no module under ingest/sources/."""


@dataclass(frozen=True)
class SourceResult:
    """Say how one source ended: its report, or the kind of error that stopped it."""

    source: str
    report: PullReport = PullReport()
    failed_kind: str = ""
    skipped_reason: str = ""


@dataclass(frozen=True)
class RunOutcome:
    """Hold what one run did: a result for each source, and whether another run held the lock.

    `store_error` and `rules_error` say what ended the run before any source started, from opening
    the store and from applying the visibility rules: the error's kind, and for a bad line in the
    rules file the line's number too.
    """

    results: tuple[SourceResult, ...] = ()
    lock_held: bool = False
    store_error: str = ""
    rules_error: str = ""

    @property
    def failures(self) -> list[SourceResult]:
        """Return the results of the sources that stopped on an error."""
        return [result for result in self.results if result.failed_kind]


def pick_entries(listed: list[SourceEntry], ingest_settings: IngestSettings,
                 names: Sequence[str]) -> list[SourceEntry]:
    """Return the sources to run: the ones named, or every one whose switch is on."""
    if not names:
        return [entry for entry in listed if ingest_settings.is_on(entry.name)]
    by_name = {entry.name: entry for entry in listed}
    for name in names:
        if name not in by_name:
            raise UnknownSourceError(name)
    return [by_name[name] for name in names]


def make_log(event_log: events.RunLog | None, source: str) -> Callable[[str], None]:
    """Return the log function a source gets: a printed line on a dry run, else an event."""
    def log(line: str) -> None:
        """Write one line the source wants kept, never text from its data."""
        if event_log is None:
            print(f"{source}: {line}")
        else:
            event_log.write("source.note", f"ingest {source}: {line}", data={"source": source})
    return log


def write_result(event_log: events.RunLog | None, result: SourceResult) -> None:
    """Write the one event that says how a source ended, unless this is a dry run."""
    if event_log is None:
        return
    name = result.source
    if result.failed_kind:
        event_log.write("step.failed", f"ingest {name}: stopped ({result.failed_kind})", "warn",
                        {"source": name, "error": result.failed_kind})
    elif result.skipped_reason:
        event_log.write("step.skipped", f"ingest {name}: skipped, {result.skipped_reason}",
                        data={"source": name})
    else:
        text = f"ingest {name}: done, {result.report.make_summary()}"
        event_log.write("step.done", text, data={"source": name, **result.report.make_event_data()})


def load_all(entries: list[SourceEntry]) -> dict[str, SourceSpec | str]:
    """Import every source of the run before the first one is pulled.

    All of a run's code comes from one moment, so an update to the checkout can't move the code
    under a source that hasn't been imported yet. An import that fails, `sys.exit` included, is
    kept as the error's kind, and that source is skipped when its turn comes.
    """
    specs: dict[str, SourceSpec | str] = {}
    for entry in entries:
        try:
            specs[entry.name] = registry.load_spec(entry)
        except BaseException as error:
            if isinstance(error, KeyboardInterrupt):
                raise
            specs[entry.name] = type(error).__name__
    return specs


def find_needs_problem(needs: object) -> str:
    """Return why a source can't run for what it needs, or '' when every package is installed.

    Only the part of a name before its first dot is looked up (`pkg.sub` looks up `pkg`), with
    `find_spec`, which reads where packages are installed and runs no package's code. A `needs`
    given as one string counts as one name, and not as a list of letters. An empty name, a name
    that isn't a string, or a `needs` that isn't a list of names means the source is wrong, and
    its skip has fixed words.
    """
    names = (needs,) if isinstance(needs, str) else needs
    if not isinstance(names, (tuple, list)):
        return WRONG_NEEDS
    for name in names:
        top = name.split(".")[0].strip() if isinstance(name, str) else ""
        if not top:
            return WRONG_NEEDS
        try:
            found = importlib.util.find_spec(top)
        except (ImportError, ValueError):
            found = None
        if found is None:
            return f"needs the package {show_name(top)}, which isn't installed here"
    return ""


def show_name(name: str) -> str:
    """Return a package name as a line may show it: no control character, 100 characters at most.

    The name is the source's own text, so a line break in it would start a line of its own in the
    log, and a very long one would fill it. A control character becomes a space.
    """
    return "".join(char if char.isprintable() else " " for char in name)[:MAX_NAME_SHOWN]


def run_one(entry: SourceEntry, context: SourceContext,
            spec_or_failure: SourceSpec | str) -> SourceResult:
    """Pull one already imported source, and return how it ended whatever it did.

    `spec_or_failure` is the source's SPEC, or the kind of the error its import raised. A source
    with a package in its `needs` that isn't installed is skipped, with the package's name, and
    the others carry on. The check of `needs` sits inside the same `try` as the pull, so nothing it
    raises can stop the run. Anything a pull does, `sys.exit` included, ends as a failure that
    names the error's kind and nothing from its message, which can quote private text. Only
    Ctrl+C gets past.
    """
    if context.out_of_time():
        return SourceResult(entry.name, skipped_reason="the run's time was already spent")
    if isinstance(spec_or_failure, str):
        return SourceResult(entry.name, failed_kind=spec_or_failure)
    try:
        problem = find_needs_problem(spec_or_failure.needs)
        if problem:
            return SourceResult(entry.name, skipped_reason=problem)
        report = spec_or_failure.pull(context)
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            raise
        return SourceResult(entry.name, failed_kind=type(error).__name__)
    checked = report if isinstance(report, PullReport) else PullReport()
    return SourceResult(entry.name, report=checked)


def run_rules_step(store: Catalog, ingest_settings: IngestSettings, run_seconds: float,
                   event_log: events.RunLog | None, dry_run: bool) -> str:
    """Apply the visibility rules before the sources, and return what stopped the step, if anything.

    The answer is empty when the step went through. Otherwise it's the error's kind, with the
    number of the bad line for a rules file that can't be read, and never the error's message. A
    real run writes one event: the step's counts, or the failure. Only Ctrl+C gets past.
    """
    try:
        if dry_run:
            step = apply_rules.load_rules_for_dry_run(store, ingest_settings)
        else:
            step = apply_rules.apply_rules(store, ingest_settings, run_seconds)
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            raise
        described = apply_rules.describe_error(error)
        if event_log is not None:
            event_log.write("step.failed", f"ingest {apply_rules.STEP_NAME}: stopped ({described})",
                            "warn", {"step": apply_rules.STEP_NAME, "error": described})
        return described
    if event_log is not None:
        apply_rules.write_step_event(event_log, step)
    return ""


def run_entries(entries: list[SourceEntry], ingest_settings: IngestSettings, dry_run: bool,
                budget_seconds: float, event_log: events.RunLog | None) -> RunOutcome:
    """Pull each source in turn, and give each an equal share of the time that's left.

    A source that finishes early leaves its time to the ones after it, and the re-tag's share
    comes out of the same budget. A dry run opens the store read-only and has no event log. A
    store that won't open ends the run with one event that names the error's kind, and so does
    a failure in the rules step.
    """
    try:
        store = Catalog.open(ingest_settings.db_path, read_only=dry_run)
    except STORE_ERRORS as error:
        kind = type(error).__name__
        if event_log is not None:
            event_log.write("step.failed", f"ingest: the store didn't open ({kind})", "warn",
                            {"error": kind})
        return RunOutcome(store_error=kind)
    results = []
    try:
        if not dry_run:
            apply_rules.install_unit_follower(store)
        specs = load_all(entries)
        deadline = time.monotonic() + budget_seconds
        rules_error = run_rules_step(store, ingest_settings, budget_seconds, event_log, dry_run)
        if rules_error:
            return RunOutcome(rules_error=rules_error)
        for position, entry in enumerate(entries):
            share = max(0.0, deadline - time.monotonic()) / (len(entries) - position)
            context = SourceContext(entry.name, ingest_settings, store,
                                    make_log(event_log, entry.name),
                                    time.monotonic() + share, dry_run)
            results.append(run_one(entry, context, specs[entry.name]))
            write_result(event_log, results[-1])
    finally:
        store.close()
    return RunOutcome(tuple(results))


def note_left_out_phones(ingest_settings: IngestSettings,
                         event_log: events.RunLog | None) -> None:
    """Say once that phone numbers were left out, as a printed line on a dry run or else an event.

    Nothing is said when none were, so a computer with the package, or a file with no number in
    it, stays quiet. The line has a count and the install commands and never a number.
    """
    line = ingest_settings.make_left_out_line()
    if not line:
        return
    if event_log is None:
        print(line)
        return
    event_log.write("ingest.phones-left-out", line, "warn",
                    {"count": ingest_settings.phones_left_out})


def run_sources(ingest_settings: IngestSettings, names: Sequence[str] = (), dry_run: bool = False,
                budget_seconds: float = TOTAL_BUDGET_SECONDS,
                package: str | None = None) -> RunOutcome:
    """Run the sources that are switched on, or the one named, and return what happened.

    A real run takes the runner's lock and skips when another run holds it. A dry run takes no
    lock and writes nothing. It raises UnknownSourceError for a name that matches no source.
    """
    entries = pick_entries(registry.list_sources(package), ingest_settings, names)
    if not entries:
        return RunOutcome()
    if dry_run:
        note_left_out_phones(ingest_settings, None)
        return run_entries(entries, ingest_settings, True, budget_seconds, None)
    event_log = events.RunLog(ingest_settings.state, JOB)
    lock_log = make_log(event_log, LOCK_LABEL)
    # No max_age: a live holder is never stopped, since it may be a long import the user started
    # by hand. A dead one is taken over, and a hung child is stopped by the hourly job's timeout.
    with pidlock.pid_lock(ingest_settings.lock_path, log=lock_log) as got:
        if not got:
            return RunOutcome(lock_held=True)
        note_left_out_phones(ingest_settings, event_log)
        return run_entries(entries, ingest_settings, False, budget_seconds, event_log)
