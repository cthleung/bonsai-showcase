"""Turn the event log back into runs, and find the runs that need the user.

    from common import events, runs
    review = runs.RunReview(runs.group_runs(events.read_events(state)), now, since)
    runs.find_run_problems(review)   # a notices.Problem for each crash, run with no end and miss

`python -m night.status` prints these. Each run checks the others when it ends, so the hourly
capture notices a missed night within the hour.

A job missed its window when it has no run.started within START_WINDOW of a time it was due while
the PC was on, and the PC counts as on when a capture run started in that stretch. So a night the
PC missed at 03:30 starts at the next logon and counts as on time. The times in SCHEDULES are the
defaults a Task Scheduler setup registers.
"""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass

from common.events import Event
from common.notices import Problem

START_WINDOW = datetime.timedelta(hours=1)
PC_ON_JOB = "capture"

RUNNING = "running"
ENDED = "ended"
CRASHED = "crashed"
NO_END = "no end"
NO_START = "no start"


@dataclass(frozen=True)
class Schedule:
    """Say when Task Scheduler starts a job, how often, and how long it lets a run go."""

    job: str
    first: str
    every: datetime.timedelta
    limit: datetime.timedelta


# Task Scheduler starts the hourly capture at 00:05 and repeats it every hour, and a capture run
# gets 2 hours before it counts as one with no end. The night starts once a day.
SCHEDULES = (
    Schedule("capture", "00:05", datetime.timedelta(hours=1), datetime.timedelta(hours=2)),
    Schedule("night", "03:30", datetime.timedelta(days=1), datetime.timedelta(hours=6)),
)
# Dream, filter, reflect and the index run inside the night, so a run of theirs gets the night's
# limit.
INNER_LIMIT = datetime.timedelta(hours=6)


@dataclass
class JobRun:
    """Hold one run of one job, put back together from its events."""

    job: str
    run_id: str
    started: datetime.datetime
    trigger: str = ""
    finished: datetime.datetime | None = None
    exit_code: int | None = None
    error: str = ""
    seconds: float | None = None
    has_start: bool = False

    def add(self, event: Event) -> None:
        """Fill in what a run.started, run.ended or run.crashed event says about this run."""
        if event.name == "run.started":
            self.has_start = True
            self.started = event.when
            self.trigger = str(event.data.get("trigger", ""))
        elif event.name in ("run.ended", "run.crashed"):
            self.finished = event.when
            self.seconds = read_number(event.data.get("seconds"))
            self.error = str(event.data.get("error", ""))
            exit_code = read_number(event.data.get("exit_code"))
            self.exit_code = None if exit_code is None else int(exit_code)


def read_number(value) -> float | None:
    """Return a number saved in an event's data, or None when it isn't one.

    JSON reads NaN, Infinity and integers past a float's range as numbers, and each one made int(),
    round() or a division raise.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        is_finite = math.isfinite(value)
    except OverflowError:
        return None
    if not is_finite:
        return None
    return value


def group_runs(found: list[Event]) -> list[JobRun]:
    """Put the events back together into runs, in the order the runs began.

    A run with no run.started line (a crash before the first line) begins at its first event.
    """
    by_id: dict[str, JobRun] = {}
    for event in found:
        if event.run not in by_id:
            by_id[event.run] = JobRun(event.job, event.run, event.when)
        by_id[event.run].add(event)
    return sorted(by_id.values(), key=lambda job_run: job_run.started)


def find_schedule(job: str) -> Schedule | None:
    """Return the schedule Task Scheduler runs a job on, or None when it runs inside another."""
    return next((schedule for schedule in SCHEDULES if schedule.job == job), None)


def find_limit(job: str) -> datetime.timedelta:
    """Return how long a run of this job may go before Task Scheduler stops it."""
    schedule = find_schedule(job)
    if schedule is None:
        return INNER_LIMIT
    return schedule.limit


def find_outcome(job_run: JobRun, now: datetime.datetime) -> str:
    """Say how a run ended: ended, crashed, still running, or no end past its time limit.

    Lines with no start and no end (a job that wrote before its start, or a RunLog never started)
    come back as NO_START, so they never count as a run that hung.
    """
    if job_run.error:
        return CRASHED
    if job_run.finished is not None:
        return ENDED
    if not job_run.has_start:
        return NO_START
    if now - job_run.started > find_limit(job_run.job):
        return NO_END
    return RUNNING


def find_latest_runs(job_runs: list[JobRun]) -> dict[str, JobRun]:
    """Return each job's newest run, keyed by the job, leaving out lines with no start or end."""
    return {job_run.job: job_run for job_run in job_runs
            if job_run.has_start or job_run.finished is not None}


def list_due_times(schedule: Schedule, start: datetime.datetime,
                   end: datetime.datetime) -> list[datetime.datetime]:
    """Return every time a schedule was due from `start` to `end`, both included."""
    hour, minute = (int(part) for part in schedule.first.split(":"))
    due = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
    due -= schedule.every * ((due - start) // schedule.every + 1)
    times = []
    while due <= end:
        if due >= start:
            times.append(due)
        due += schedule.every
    return times


def find_next_due(schedule: Schedule, now: datetime.datetime) -> datetime.datetime:
    """Return the next time a schedule is due after now."""
    return list_due_times(schedule, now, now + schedule.every)[-1]


def started_between(job_runs: list[JobRun], job: str, start: datetime.datetime,
                    end: datetime.datetime) -> bool:
    """Say whether a run of the job started from `start` to `end`, both included."""
    return any(job_run.job == job and start <= job_run.started <= end for job_run in job_runs)


@dataclass(frozen=True)
class RunReview:
    """Hold the runs being judged, the moment they're judged at, and how far back to look."""

    job_runs: list[JobRun]
    now: datetime.datetime
    since: datetime.datetime


def find_missed_windows(review: RunReview) -> list[tuple[str, datetime.datetime]]:
    """Return each job and due time, from `since` on, that had no start while the PC was on.

    A due time less than START_WINDOW ago isn't judged yet, since its job can still start. A due
    time from before the first event read isn't judged either. Without that, the first run after
    the event log was switched on would report every job that ran before it as missed.
    """
    if not review.job_runs:
        return []
    log_began = min(job_run.started for job_run in review.job_runs)
    missed = []
    for schedule in SCHEDULES:
        if schedule.job == PC_ON_JOB:
            continue
        for due in list_due_times(schedule, max(review.since, log_began),
                                  review.now - START_WINDOW):
            window_end = due + START_WINDOW
            pc_on = started_between(review.job_runs, PC_ON_JOB, due, window_end)
            if pc_on and not started_between(review.job_runs, schedule.job, due, window_end):
                missed.append((schedule.job, due))
    return missed


def describe_seconds(seconds: float) -> str:
    """Return a span as a person says it: "40 seconds", "3 minutes" or "2 hours 5 minutes"."""
    whole = round(seconds)
    if whole < 90:
        return plural(whole, "second")
    minutes = round(seconds / 60)
    if minutes < 90:
        return plural(minutes, "minute")
    hours, minutes = divmod(minutes, 60)
    if minutes == 0:
        return plural(hours, "hour")
    return f"{plural(hours, 'hour')} {plural(minutes, 'minute')}"


def plural(count: int, word: str) -> str:
    """Return "1 hour" or "3 hours", depending on the count."""
    if count == 1:
        return f"{count} {word}"
    return f"{count} {word}s"


def find_run_problems(review: RunReview) -> list[Problem]:
    """Return a notice for each job whose newest run crashed or has no end past its limit.

    It also returns one for a job whose newest missed window from `since` on has had no run of
    that job since, so the notice clears as soon as the job runs again.
    """
    problems = []
    for job, job_run in find_latest_runs(review.job_runs).items():
        outcome = find_outcome(job_run, review.now)
        started = f"{job_run.started:%Y-%m-%d %H:%M}"
        if outcome == CRASHED:
            problems.append(Problem(f"{job}.crashed", f"Bonsai {job}: the run of {started} "
                                    f"crashed ({job_run.error}). python -m night.status shows "
                                    "the latest runs."))
        elif outcome == NO_END:
            limit = describe_seconds(find_limit(job).total_seconds())
            problems.append(Problem(f"{job}.no-end", f"Bonsai {job}: the run of {started} has "
                                    f"no end line, and its time limit of {limit} has passed. "
                                    "Its own log says how far it got."))
    newest_missed = dict(find_missed_windows(review))
    for job, due in newest_missed.items():
        if not started_between(review.job_runs, job, due, review.now):
            problems.append(Problem(f"{job}.missed-window", f"Bonsai {job}: it was due at "
                                    f"{due:%Y-%m-%d %H:%M} and didn't start within the hour "
                                    "while the PC was on. Check its task in Task Scheduler."))
    return problems
