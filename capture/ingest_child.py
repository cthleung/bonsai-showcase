"""Start `python -m ingest run` after the hourly capture, as a child process that can't hurt it.

`capture hourly` finishes its own work, writes its end and calls start_after_hourly, which runs
the ingest runner with a timeout, ignores the child's exit code and writes one line to the capture
log. A source that crashes, hangs or calls `sys.exit` can only end the child, so it can't change
capture's exit code or run into the hourly task's next start.

The child is skipped while a live process holds `capture.lock` or `night.lock`, because the night
and the update need the checkout the child imports from, and when under a minute is left. Its
timeout is the smallest of 20 minutes, what's left of 55 minutes since the run started and the time
to the next hourly start, less a minute. When it runs out, the child and everything it started
are stopped: through a job object on Windows, with `taskkill /T` as the fallback, and through the
child's process group elsewhere. The runner is told its seconds, so a source stops before the kill.

The package isn't imported here, so a broken source module can't stop capture before it starts.
"""
from __future__ import annotations

import contextlib
import ctypes
import datetime
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from common import config, pidlock
from common.events import RunLog
from index import procs

COMMAND = (sys.executable, "-m", "ingest", "run")
# The hourly task starts again 60 minutes after it began and ignores that start while one runs,
# so the child has to be over well before then.
TASK_SECONDS = 55 * 60
MARGIN_SECONDS = 60
CHILD_LIMIT_SECONDS = 20 * 60
MIN_CHILD_SECONDS = 60
# The runner is told it has this much less than the child's timeout, so it ends on its own.
SHUTDOWN_SECONDS = 30
STOP_WAIT_SECONDS = 10
# The hourly task starts at this minute of each hour, and a run that starts late must still be
# over before the next one.
TASK_START_MINUTE = 5
LOCK_NAMES = ("capture.lock", "night.lock")
# What starting the child can raise: no such program or folder, a bad argument.
START_ERRORS = (OSError, ValueError, subprocess.SubprocessError)
# What a call into Windows through ctypes, or a process call, can raise as a Python error. The real
# calls report a failure by returning False, so these are the unexpected ones.
TREE_ERRORS = (OSError, ValueError, TypeError, AttributeError, ctypes.ArgumentError)
# Exit 0 is a good run and 3 is a run skipped because another one held its lock. Anything else,
# 2 (a usage error) included, is a failure.
EXIT_EVENTS = {0: "step.done", 3: "step.skipped"}


def count_seconds_to_next_start(now: datetime.datetime) -> float:
    """Return how many seconds are left until the hourly task's next start, after `now`."""
    start = now.replace(minute=TASK_START_MINUTE, second=0, microsecond=0)
    if start <= now:
        start += datetime.timedelta(hours=1)
    return (start - now).total_seconds()


def read_now() -> datetime.datetime:
    """Return the local time now, which tests replace to move the hour."""
    return datetime.datetime.now()


def find_child_seconds(elapsed_seconds: float, to_next_start: float = math.inf) -> float:
    """Return how long the child may run, less a minute's margin.

    That's the smallest of 20 minutes, what's left of the task's 55 minutes and the seconds until
    the next hourly start. A result under MIN_CHILD_SECONDS means there's no time.
    """
    return min(CHILD_LIMIT_SECONDS, TASK_SECONDS - MARGIN_SECONDS - elapsed_seconds,
               to_next_start - MARGIN_SECONDS)


def find_busy_lock(state: Path) -> str:
    """Return the name of a lock a live process holds, or an empty string when both are free."""
    held = [name for name in LOCK_NAMES if pidlock.held(Path(state) / name)]
    return held[0] if held else ""


def make_child_command(seconds: float) -> list[str]:
    """Return the command line for the child, telling the runner the seconds it has."""
    return [*COMMAND, "--seconds", str(int(seconds - SHUTDOWN_SECONDS))]


def pick_platform_options() -> dict:
    """Return the Popen options that hide a console window, or start a process group, per system.

    On Windows the child gets no window. Elsewhere it leads a new session, so one signal can
    reach everything it started.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


@dataclass(frozen=True)
class ChildResult:
    """Say how the child ended: an event name, a line for the log and what held its tree."""

    event: str
    line: str
    held_by: str = ""


class ChildTree:
    """Hold the child and everything it starts, so they can be stopped together.

    On Windows that's a job object that kills its processes when its handle closes, and when the
    job can't be made or the child can't be put in it, `taskkill /T` stands in. Elsewhere it's the
    child's own process group. `held_by` says which one is in force, and end_tree() ends it.
    """

    def __init__(self, process: subprocess.Popen) -> None:
        """Hold the process, putting it in a job object on Windows when that works."""
        self.process = process
        self.problems: list[str] = []
        if sys.platform != "win32":
            self.held_by = "process group"
        else:
            self.held_by = "job object" if self.tie() else "taskkill"

    def tie(self) -> bool:
        """Put the child in a job object, and say whether that worked.

        An error from the call counts as not tied, so the `taskkill` fallback is used and the
        child still gets its timeout. The error's kind goes in the log line.
        """
        try:
            return procs.tie_to_me(self.process.pid)
        except TREE_ERRORS as error:
            self.problems.append(f"the job object failed: {type(error).__name__}")
            return False

    def describe(self) -> str:
        """Return what held the tree, and any error from holding or ending it, for the log line."""
        return ", ".join([self.held_by, *self.problems])

    def stop(self) -> None:
        """Stop the child and everything it started, then wait a bounded time for it to go."""
        self.end_tree()
        if self.held_by == "taskkill":
            with contextlib.suppress(*START_ERRORS):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                               check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=STOP_WAIT_SECONDS)
        with contextlib.suppress(*START_ERRORS):
            self.process.kill()
            self.process.wait(timeout=STOP_WAIT_SECONDS)

    def end_tree(self) -> None:
        """End the job or the group, which stops anything the child left running.

        It runs on every way out: a normal end, a timeout and an error. The `taskkill` fallback
        has nothing to do here, since it needs the child still alive to walk its tree.
        """
        try:
            if self.held_by == "job object":
                procs.kill_tied(self.process.pid)
            elif self.held_by == "process group":
                os.killpg(self.process.pid, signal.SIGKILL)
        except TREE_ERRORS as error:
            # An empty group is no problem: it means the child left nothing behind.
            if not isinstance(error, ProcessLookupError):
                self.problems.append(f"ending it failed: {type(error).__name__}")


def run_child(seconds: float) -> ChildResult:
    """Run the ingest runner for at most `seconds`, and return how it ended.

    The child's output is thrown away, since it logs through the event log, and its exit code
    only goes in the line.
    """
    try:
        process = subprocess.Popen(
            make_child_command(seconds), cwd=config.REPO, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **pick_platform_options())
    except START_ERRORS as error:
        return ChildResult("step.failed", f"ingest: couldn't start ({type(error).__name__})")
    tree = ChildTree(process)
    try:
        code = process.wait(timeout=seconds)
        result = (EXIT_EVENTS.get(code, "step.failed"), f"ingest: finished, exit code {code}")
    except subprocess.TimeoutExpired:
        tree.stop()
        result = ("step.failed", f"ingest: stopped at its limit of {seconds:.0f} seconds")
    finally:
        tree.end_tree()
    return ChildResult(*result, tree.describe())


def start_after_hourly(run_log: RunLog, command: str, started: float) -> None:
    """Run the ingest runner after the hourly capture, and log one line about it.

    `started` is the time.monotonic() value from the top of the capture run, since the wall clock
    steps at a daylight-saving change. The wall clock only says how far off the next hourly start
    is. Any other command does nothing here, and nothing in here changes the exit code of the
    capture run that called it.
    """
    if command != "hourly":
        return
    to_next_start = count_seconds_to_next_start(read_now())
    seconds = find_child_seconds(time.monotonic() - started, to_next_start)
    busy = find_busy_lock(run_log.state)
    if busy:
        run_log.write("step.skipped", f"capture hourly: ingest skipped, {busy} is held",
                      data={"step": "ingest"})
    elif seconds < MIN_CHILD_SECONDS:
        run_log.write("step.skipped", "capture hourly: ingest skipped, no time left", "warn",
                      {"step": "ingest"})
    else:
        result = run_child(seconds)
        level = "warn" if result.event == "step.failed" else "info"
        suffix = f" ({result.held_by})" if result.held_by else ""
        run_log.write(result.event, f"capture hourly: {result.line}{suffix}", level,
                      {"step": "ingest", "held_by": result.held_by})
