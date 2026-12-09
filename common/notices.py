"""Decide which problems reach the user, each one once until it clears.

    from common import notices
    records = notices.read_records(json.loads(path.read_text()))
    decision = notices.decide(problems, records, now, checked=("capture",))
    decision.tell        # the problems to post and put in the inbox now
    decision.cleared     # the keys that were told and are gone now
    path.write_text(json.dumps(notices.write_records(decision.records)))

Everything here is pure: no file, no clock, no Discord. The caller reads and writes
BONSAI_STATE/notices.json and does the telling, so the rule can be tested on its own.

A notice key is `<job>.<kind>` with an optional detail after it, like `capture.source-stopped.codex`
or `night.step-failed`. Only the kinds in TOLD_KINDS reach the user. Everything else, like a
step skipped for its flag or a wait for the GPU, stays in the log. A key that clears and comes back
within WAIT_AFTER_CLEAR waits out the rest of it, so a problem that comes and goes every run can't
post every run. A key of a job that runs once a day waits DAILY_WAIT_AFTER_CLEAR instead. The keys
in notices.json are stored names once they ship.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field, replace

WAIT_AFTER_CLEAR = datetime.timedelta(hours=24)
# The jobs Task Scheduler starts once a day (common/runs.py SCHEDULES). Their problems can only
# come back about a day after they cleared, so a 24-hour wait would swallow a failure on the night
# after a recovery: a night that starts a few minutes earlier than the one that cleared it waits,
# and the next good night closes it untold. Twelve hours is still far longer than an hourly flap
# needs.
DAILY_JOBS = frozenset({"night"})
DAILY_WAIT_AFTER_CLEAR = datetime.timedelta(hours=12)

# The kinds that reach the user. Each needs their hand.
TOLD_KINDS = frozenset({
    "strays",                # new files in the vault that aren't notes
    "quiet",                 # no capture source wrote a chat note for 24 hours
    "stale",                 # the index wasn't built for more than 2 days
    "step-failed",           # a night or dream step failed
    "source-stopped",        # a capture source failed on its second run in a row
    "refused",               # dream refused by a guard while its flag is on
    "stopped-hung",          # a lock stopped a hung process
    "cap-reached",           # a day's cost cap stopped a run
    "crashed",               # a job crashed, maybe before its first line
    "missed-window",         # a job didn't start in its window while the PC was on
    "no-end",                # a run has no end line past its task's time limit
})


@dataclass(frozen=True)
class Problem:
    """Hold one problem a job found: its notice key and the fixed text the user gets.

    The text goes to Discord, a third party, so it says the job, what broke and the fix, and never
    quotes a log line or an error's message.
    """

    key: str
    text: str


@dataclass(frozen=True)
class Findings:
    """Hold what one check found, and the key prefixes it really looked at.

    A prefix goes in `checked` only when the check could have seen that problem, so a run that
    never got that far can't clear it. A night that never reached its steps leaves their keys out,
    and a job that didn't run at all checked nothing.
    """

    problems: tuple[Problem, ...] = ()
    checked: tuple[str, ...] = ()


@dataclass(frozen=True)
class NoticeRecord:
    """Hold what notices.json keeps about one key.

    `since` is when the current or last spell of the problem began, `told` is when the user heard
    about this spell, and `cleared` is when the last spell ended.
    """

    is_open: bool
    since: datetime.datetime
    told: datetime.datetime | None = None
    cleared: datetime.datetime | None = None


@dataclass
class Decision:
    """Hold what one check decided, and the records to save for the next one."""

    tell: list[Problem] = field(default_factory=list)
    cleared: list[str] = field(default_factory=list)
    waiting: list[Problem] = field(default_factory=list)
    log_only: list[Problem] = field(default_factory=list)
    records: dict[str, NoticeRecord] = field(default_factory=dict)


def kind_of(key: str) -> str:
    """Return the kind in a notice key: "source-stopped" for "capture.source-stopped.codex"."""
    parts = key.split(".")
    if len(parts) < 2:
        return ""
    return parts[1]


def reaches_user(key: str) -> bool:
    """Say whether a notice key's kind is one that tells the user."""
    return kind_of(key) in TOLD_KINDS


def find_wait(key: str) -> datetime.timedelta:
    """Return how long a key waits after it clears before a new spell of it is told."""
    if key.split(".")[0] in DAILY_JOBS:
        return DAILY_WAIT_AFTER_CLEAR
    return WAIT_AFTER_CLEAR


def is_checked(key: str, checked: tuple[str, ...]) -> bool:
    """Say whether a key falls under one of the prefixes this check looked at."""
    return any(key == prefix or key.startswith(prefix + ".") for prefix in checked)


def open_spell(record: NoticeRecord | None, now: datetime.datetime) -> NoticeRecord:
    """Return the record for a problem seen now, starting a new spell when none is open."""
    if record is not None and record.is_open:
        return record
    last_cleared = record.cleared if record else None
    return NoticeRecord(is_open=True, since=now, cleared=last_cleared)


def decide(problems: list[Problem], records: dict[str, NoticeRecord], now: datetime.datetime,
           checked: tuple[str, ...]) -> Decision:
    """Decide which problems to tell now, which notices cleared, and what to save.

    `checked` names the key prefixes this check looked at, like ("capture",) or
    ("night.step-failed",). Only an open key under one of them can clear, so the hourly capture
    never clears a notice that only the night can see. The records passed in are left unchanged.
    """
    decision = Decision(records=dict(records))
    present = {problem.key: problem for problem in problems}
    # 1. Tell each new problem once, unless it cleared less than its wait ago (find_wait).
    for key, problem in present.items():
        if not reaches_user(key):
            decision.log_only.append(problem)
            continue
        record = open_spell(decision.records.get(key), now)
        if record.told is None and record.cleared and now - record.cleared < find_wait(key):
            decision.waiting.append(problem)
        elif record.told is None:
            decision.tell.append(problem)
            record = replace(record, told=now)
        decision.records[key] = record
    # 2. Close every open key this check looked at and didn't see, and say so if it was told.
    for key, record in records.items():
        if record.is_open and key not in present and is_checked(key, checked):
            # A flapping problem keeps its last told clear time, so it's still told once a day.
            cleared = now if record.told is not None else record.cleared
            decision.records[key] = replace(record, is_open=False, cleared=cleared)
            if record.told is not None:
                decision.cleared.append(key)
    # 3. Forget a closed key once its wait is over, so notices.json doesn't grow forever.
    decision.records = {key: record for key, record in decision.records.items()
                        if is_worth_keeping(record, now)}
    return decision


def is_worth_keeping(record: NoticeRecord, now: datetime.datetime) -> bool:
    """Say whether a record still matters: it's open, or it cleared too recently to forget."""
    if record.is_open:
        return True
    return record.cleared is not None and now - record.cleared < WAIT_AFTER_CLEAR


def read_time(value) -> datetime.datetime | None:
    """Return a saved time, or None when it's missing or not a time."""
    try:
        return datetime.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def read_records(saved) -> dict[str, NoticeRecord]:
    """Turn the contents of notices.json into records, skipping any entry that doesn't read.

    A broken entry is dropped rather than stopping the check, so the worst case is one notice told
    a second time.
    """
    if not isinstance(saved, dict):
        return {}
    records = {}
    for key, entry in saved.items():
        since = read_time(entry.get("since")) if isinstance(entry, dict) else None
        if since is None:
            continue
        told, cleared = read_time(entry.get("told")), read_time(entry.get("cleared"))
        records[str(key)] = NoticeRecord(bool(entry.get("open")), since, told, cleared)
    return records


def write_time(value: datetime.datetime | None) -> str | None:
    """Return a time as saved text, to the second, or None."""
    if value is None:
        return None
    return value.isoformat(timespec="seconds")


def write_records(records: dict[str, NoticeRecord]) -> dict:
    """Turn records into what notices.json holds, with its stored key names."""
    return {key: {"open": record.is_open, "since": write_time(record.since),
                  "told": write_time(record.told), "cleared": write_time(record.cleared)}
            for key, record in sorted(records.items())}
