"""Print what each Bonsai job did lately, read from the event log.

python -m night.status [--days N] [--state FOLDER]

For each job it prints the last run, what started it, how it ended and when it's due next. Then
come the warnings and errors of the past days, and any time a job missed its window while the PC
was on. After those it shows what the model calls cost: each day's total with its parts by job,
and this month's and last month's totals. A day's parts add up to its total in whole cents, and a
ledger line with no usable amount is skipped and counted at the end. The only ledger names it
prints are the four known jobs, so each day's other jobs are counted in an "and N more" part and
the keys with no date in one count of lines. It reads
BONSAI_STATE/logs/events-YYYY-MM.jsonl and the spend ledger and writes nothing, and nothing goes
in the vault, because the vault is memory. It reads only the days asked for and the
month before them, so a year of kept events doesn't slow it down.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import re
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Callable

from capture.status import escape_controls
from common import config, events, notify, runs
from dream import guards

DEFAULT_DAYS = 7
# The most days --days takes. Far more than this made the start of the report fall before year 1
# and raise OverflowError.
MAX_DAYS = 3650
# How far before the days asked for the report still looks for each job's last run.
LAST_RUN_LOOK_BACK = datetime.timedelta(days=31)
# The newest warnings and errors shown. Past this the report says how many earlier ones it left out.
SHOWN_PROBLEMS = 20
TIME_SHAPE = "%Y-%m-%d %H:%M"
# The ledger every model call is charged to, under BONSAI_STATE/dream (dream/guards.py, Budget).
SPEND_NAME = "spend.json"
# The jobs with lines in the ledger, in the order a day's parts are shown. A job's name is the text
# after the date in its ledger key, and the real dream's line is the bare date.
SPEND_JOBS = ("dream", "rehearsal", "profile", "daily update")
DREAM_JOB = "dream"
# A key counts for a day only when it's a real date, alone or followed by a space and a job name.
LEDGER_KEY = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?: (\S.*))?")


def describe_end(job_run: runs.JobRun, now: datetime.datetime) -> str:
    """Return how a run ended, as the end of a sentence."""
    outcome = runs.find_outcome(job_run, now)
    took = ""
    if job_run.seconds is not None:
        took = f" after {runs.describe_seconds(job_run.seconds)}"
    if outcome == runs.CRASHED:
        return f"crashed ({escape_controls(job_run.error)}){took}"
    if outcome == runs.ENDED:
        return f"ended with code {job_run.exit_code}{took}"
    if outcome == runs.NO_START:
        return "has no start or end line"
    if outcome == runs.NO_END:
        limit = runs.describe_seconds(runs.find_limit(job_run.job).total_seconds())
        return f"has no end line, and its time limit of {limit} has passed"
    running_for = runs.describe_seconds((now - job_run.started).total_seconds())
    return f"is still running, {running_for} so far"


def describe_job(job: str, job_run: runs.JobRun | None, now: datetime.datetime,
                 read_from: datetime.datetime) -> str:
    """Return one line about a job: its last run and how it ended, and when it's due next."""
    if job_run is None:
        line = f"no runs in the event log since {read_from:%Y-%m-%d}."
    else:
        trigger = escape_controls(job_run.trigger) or "an unknown start"
        line = (f"last run {job_run.started:{TIME_SHAPE}} by {trigger}, "
                f"{describe_end(job_run, now)}.")
    schedule = runs.find_schedule(job)
    if schedule is not None:
        line += f" Next due {runs.find_next_due(schedule, now):{TIME_SHAPE}}."
    return f"  {escape_controls(job)}: {line}"


def list_jobs(latest: dict[str, runs.JobRun]) -> list[str]:
    """Return the scheduled jobs in schedule order, then every other job that ran, by name."""
    scheduled = [schedule.job for schedule in runs.SCHEDULES]
    return scheduled + sorted(job for job in latest if job not in scheduled)


def list_problem_lines(found: list[events.Event], since: datetime.datetime) -> list[str]:
    """Return one line per warning or error from `since` on, newest last, capped at the newest."""
    problems = [event for event in found
                if event.when >= since and event.level in ("warn", "error")]
    lines = [f"  {event.when:{TIME_SHAPE}} {event.level}: {escape_controls(event.text)}"
             for event in problems[-SHOWN_PROBLEMS:]]
    left_out = len(problems) - len(lines)
    if left_out:
        lines.insert(0, f"  ({left_out} earlier ones left out)")
    return lines or ["  none"]


def list_missed_lines(review: runs.RunReview) -> list[str]:
    """Return one line per time a job missed its window from `since` on."""
    lines = [f"  {job} was due {due:{TIME_SHAPE}} and didn't start within the hour, "
             "while the PC was on."
             for job, due in runs.find_missed_windows(review)]
    return lines or ["  none"]


def find_read_start(now: datetime.datetime, days: int) -> datetime.datetime:
    """Return the earliest moment the report reads events from."""
    return now - datetime.timedelta(days=days) - LAST_RUN_LOOK_BACK


def make_report(found: list[events.Event], now: datetime.datetime, days: int) -> str:
    """Return the whole report for the events found, as of now."""
    since = now - datetime.timedelta(days=days)
    read_from = find_read_start(now, days)
    review = runs.RunReview(runs.group_runs(found), now, since)
    latest = runs.find_latest_runs(review.job_runs)
    lines = [f"Bonsai jobs at {now:{TIME_SHAPE}}", ""]
    lines += [describe_job(job, latest.get(job), now, read_from) for job in list_jobs(latest)]
    lines += ["", f"Warnings and errors since {since:{TIME_SHAPE}}:"]
    lines += list_problem_lines(found, since)
    lines += ["", f"Missed windows since {since:{TIME_SHAPE}}:"]
    lines += list_missed_lines(review)
    return "\n".join(lines)


class LedgerUnreadable(ValueError):
    """Say why spend.json couldn't be read at all, so the section shows one line about it."""


@dataclass
class Spend:
    """Hold the ledger sorted for the report: each day's dollars by job, and the keys with no date.

    `by_day` maps a date to each job's dollars on that date, `undated` maps every key that doesn't
    start with a real date to its dollars, and `skipped` lists the keys whose value wasn't a usable
    amount.
    """

    by_day: dict[datetime.date, dict[str, float]] = field(default_factory=dict)
    undated: dict[str, float] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    def add(self, key: str, amount: float) -> None:
        """Count one ledger line under its day and job, or under `undated` when it has no date."""
        dated = split_ledger_key(key)
        if dated is None:
            self.undated[key] = amount
            return
        day, job = dated
        parts = self.by_day.setdefault(day, {})
        parts[job] = parts.get(job, 0.0) + amount

    def sum_month(self, month_start: datetime.date) -> float:
        """Return what every dated line spent in the calendar month that `month_start` is in."""
        return sum(sum(parts.values()) for day, parts in self.by_day.items()
                   if (day.year, day.month) == (month_start.year, month_start.month))


def split_ledger_key(key: str) -> tuple[datetime.date, str] | None:
    """Return a ledger key's date and job, or None when the key doesn't start with a real date.

    The bare date is the real dream's line, and any other job is named by the text after its date.
    The report only prints a job it knows, and counts the rest.
    """
    match = LEDGER_KEY.fullmatch(key)
    if match is None:
        return None
    try:
        day = datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return None
    return day, (match.group(2) or DREAM_JOB).strip()


# A ledger line above this many dollars can't be a real charge, so the report skips it.
MAX_AMOUNT = 1_000_000


def is_usable_amount(value: object) -> bool:
    """Return True when a ledger value is a number of dollars from 0 up to MAX_AMOUNT.

    JSON's true is an int to Python, and json.loads lets NaN, Infinity and 1e400 through, so the
    range check is the one that refuses NaN and the infinities too. It runs on the raw value,
    because turning a 400-digit integer into a float raises OverflowError.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return 0 <= value <= MAX_AMOUNT


# How long to wait before reading the ledger a second time, when the first read was refused.
LEDGER_RETRY_WAIT = 0.2


def wait_a_moment(seconds: float) -> None:
    """Wait for a number of seconds before the ledger's second read."""
    time.sleep(seconds)


def load_ledger(state: Path) -> object:
    """Return the ledger's JSON, reading it a second time when the first read is refused.

    On Windows the writer's os.replace can hold the file for a moment, and a read in that moment
    raises PermissionError, so one more try after a short wait usually finds it free.
    """
    path = guards.dream_root(state) / SPEND_NAME
    try:
        return guards.load_json(path, {})
    except PermissionError:
        wait_a_moment(LEDGER_RETRY_WAIT)
        return guards.load_json(path, {})


def read_spend(state: Path) -> Spend:
    """Return the spend ledger sorted by day and job, or an empty one when there's no ledger yet.

    It takes no lock and writes nothing, so a status check never holds up a model call's charge.
    A value that isn't a usable amount is skipped and listed in `skipped`, so one bad value
    doesn't hide the rest. It raises LedgerUnreadable when the file can't be read, isn't a map,
    or can't be parsed at all (broken JSON, or an integer too long for Python to read).
    """
    try:
        ledger = load_ledger(state)
    except (OSError, ValueError, RecursionError) as error:
        raise LedgerUnreadable(type(error).__name__) from None
    if not isinstance(ledger, dict):
        raise LedgerUnreadable("it isn't a map of lines to dollars")
    spend = Spend()
    for key, value in ledger.items():
        if is_usable_amount(value):
            spend.add(key, float(value))
        else:
            spend.skipped.append(key)
    return spend


def share_cents(amounts: list[float | Decimal]) -> list[int]:
    """Return whole cents for each amount, adding up to their sum rounded once to the cent.

    Every amount gets its cents rounded down, and the leftover cents go one at a time to the
    amounts with the largest remainders, the earlier amount first when two are tied.
    """
    exact = [Decimal(amount) * 100 for amount in amounts]
    cents = [int(value) for value in exact]
    leftover = int(sum(exact, Decimal(0)).quantize(Decimal(1))) - sum(cents)
    by_remainder = sorted(range(len(exact)), key=lambda place: (cents[place] - exact[place], place))
    for place in by_remainder[:leftover]:
        cents[place] += 1
    return cents


def format_cents(cents: int) -> str:
    """Return whole cents as dollars, like $1.04."""
    return f"${cents // 100}.{cents % 100:02d}"


def format_dollars(amount: float) -> str:
    """Return dollars the way the night log shows them, like $0.78."""
    return f"${amount:.2f}"


def format_month_total(amount: float) -> str:
    """Return a month's dollars, or "under $0.01" when it's more than zero but rounds to nothing."""
    text = format_dollars(amount)
    return "under $0.01" if amount and text == "$0.00" else text


def describe_cents(cents: int) -> str:
    """Return whole cents as dollars, or "under $0.01" for an amount that ended with none."""
    return format_cents(cents) if cents else "under $0.01"


def list_shown_parts(parts: dict[str, float]) -> list[tuple[str, Decimal | float]]:
    """Return the name and dollars of each part a day line shows, in the order it shows them.

    The only names printed are the four known jobs, in their usual order. Every other job name,
    however plain it looks, goes into one "and N more" part that holds its dollars, so no word
    from the ledger can reach the report.
    """
    shown = [(job, parts[job]) for job in SPEND_JOBS if parts.get(job)]
    left_out = [amount for job, amount in parts.items() if amount and job not in SPEND_JOBS]
    if left_out:
        shown.append((f"and {len(left_out)} more",
                      sum((Decimal(amount) for amount in left_out), Decimal(0))))
    return shown


def make_spend_line(label: str, parts: dict[str, float]) -> str:
    """Return "  label: $1.04 (dream $0.42, ...)" with parts that add up to the total.

    The total is the sum of that line's amounts, rounded once to the cent, and the parts share its
    cents out with share_cents. Each day is rounded to the cent, so the days can differ from the
    month's total by under a cent a day. An amount that ends with no cents shows as "under $0.01",
    never "$0.00".
    """
    shown = list_shown_parts(parts)
    cents = share_cents([amount for _, amount in shown])
    texts = [f"{name} {describe_cents(spent)}" for (name, _), spent in zip(shown, cents)]
    return f"  {label}: {describe_cents(sum(cents))} ({', '.join(texts)})"


def make_other_line(undated: dict[str, float]) -> str:
    """Return the line for keys with no date: their total and how many there are, with no names."""
    amounts = [amount for amount in undated.values() if amount]
    total = describe_cents(sum(share_cents(amounts)))
    return f"  other lines: {total} ({runs.plural(len(amounts), 'line')})"


def list_day_lines(spend: Spend, first_day: datetime.date, last_day: datetime.date) -> list[str]:
    """Return one line per day from first_day to last_day that spent anything, oldest first."""
    return [make_spend_line(day.isoformat(), parts)
            for day, parts in sorted(spend.by_day.items())
            if first_day <= day <= last_day and any(parts.values())]


# The most skipped ledger keys the Spend section names.
MAX_SKIPPED_NAMED = 5


def find_printable_key(key: str) -> str | None:
    """Return a ledger key as a real date alone or a real date and a known job, else None."""
    dated = split_ledger_key(key)
    if dated is None:
        return None
    day, job = dated
    if key == day.isoformat():
        return key
    return f"{day.isoformat()} {job}" if job in SPEND_JOBS else None


def describe_skipped(skipped: list[str]) -> str:
    """Return the line that says how many ledger lines were skipped.

    It names the first few keys that find_printable_key can print, and counts every other key
    in "and N more" without printing it.
    """
    printable = [name for name in map(find_printable_key, skipped) if name]
    named = printable[:MAX_SKIPPED_NAMED]
    left_out = len(skipped) - len(named)
    if named and left_out:
        named.append(f"and {left_out} more")
    start = f"  skipped {runs.plural(len(skipped), 'line')} with no usable amount"
    return f"{start}: {', '.join(named)}." if named else f"{start}."


def list_spend_lines(state: Path, now: datetime.datetime, days: int) -> list[str]:
    """Return the Spend section: each of the last `days` days that spent, then the month totals.

    The ledger keeps no times, so the days are whole dates, today included. Keys that don't start
    with a date get one "other" line that counts them, and lines with no usable amount get one
    "skipped" line at the end. A ledger that can't be read at all gets one line instead of all of
    these, so the rest of the report still prints.
    """
    today = now.date()
    first_day = today - datetime.timedelta(days=days - 1)
    lines = [f"Spend on model calls since {first_day.isoformat()}:"]
    try:
        spend = read_spend(state)
    except LedgerUnreadable as error:
        return [*lines, f"  {SPEND_NAME} couldn't be read ({error}), so no spend is shown."]
    lines += list_day_lines(spend, first_day, today) or ["  nothing spent on these days"]
    this_month = today.replace(day=1)
    last_month = (this_month - datetime.timedelta(days=1)).replace(day=1)
    this_total = format_month_total(spend.sum_month(this_month))
    last_total = format_month_total(spend.sum_month(last_month))
    lines.append(f"  this month ({this_month.isoformat()[:7]}) so far: {this_total}")
    lines.append(f"  last month ({last_month.isoformat()[:7]}): {last_total}")
    if any(spend.undated.values()):
        lines.append(make_other_line(spend.undated))
    if spend.skipped:
        lines.append(describe_skipped(spend.skipped))
    return lines


def list_notice_lines(state: Path) -> list[str]:
    """Return one line per notice that's still open, with when it began and whether it was told."""
    records = notify.read_notices(state)
    lines = []
    for key, record in sorted(records.items()):
        if not record.is_open:
            continue
        told = f"told {record.told:{TIME_SHAPE}}" if record.told else "not told yet"
        lines.append(f"  {escape_controls(key)}: since {record.since:{TIME_SHAPE}}, {told}")
    return lines or ["  none"]


def make_state_report(state: Path, now: datetime.datetime | None = None,
                      days: int = DEFAULT_DAYS) -> str:
    """Return the report for a state folder: the jobs, what they spent, then the open notices.

    It reads only the events it needs. `python -m capture status` prints this too, so one look
    shows every job.
    """
    now = now or datetime.datetime.now()
    found = events.read_events(state, since=find_read_start(now, days))
    lines = [make_report(found, now, days), "", *list_spend_lines(state, now, days), "",
             "Open notices:", *list_notice_lines(state)]
    return "\n".join(lines)


def read_days(text: str) -> int:
    """Return the --days value, refusing a count below 1 or above MAX_DAYS."""
    try:
        days = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a whole number of days") from None
    if not 1 <= days <= MAX_DAYS:
        raise argparse.ArgumentTypeError(f"--days takes 1 to {MAX_DAYS}")
    return days


def find_state(given: str | None) -> Path:
    """Return the state folder: the one given on the command line, else BONSAI_STATE."""
    if given:
        return Path(given).expanduser()
    return config.load().state


def main(argv: list[str] | None = None,
         clock: Callable[[], datetime.datetime] = datetime.datetime.now) -> int:
    """Print the report. It returns 0 when it printed and 1 when the settings didn't load."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m night.status",
                                     description=__doc__.split("\n\n")[2])
    days_help = ("how many days of warnings, missed windows and spend to show "
                 f"(default {DEFAULT_DAYS})")
    parser.add_argument("--days", type=read_days, default=DEFAULT_DAYS, help=days_help)
    parser.add_argument("--state", help="the state folder to read, instead of BONSAI_STATE")
    args = parser.parse_args(argv)
    try:
        state = find_state(args.state)
    except config.ConfigError as error:
        print(f"night.status: {error}", file=sys.stderr)
        return 1
    print(make_state_report(state, clock(), args.days))
    return 0


if __name__ == "__main__":
    sys.exit(main())
