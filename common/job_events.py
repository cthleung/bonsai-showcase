"""Put each scheduled job's start and end in the event log, and tell the user what went wrong.

    from common import job_events
    run_log = job_events.make_run_log("night")
    run_log.start("schedule", "night: the night run of 2026-11-25 starts")
    code = job_events.guard(run_log, body)
    job_events.check_after_run(run_log, findings, settings)
    run_log.end(code, "night: done, exit code 0")

The hourly capture and the night use these. A job that raises still leaves run.crashed. The check
after a crash runs in the crashing process, since the job's next run writes its own start before it
checks, and the run review only judges each job's newest run.

This module imports only the standard library and common's own modules that need nothing more, so
a job imports it before anything that could be missing after a requirements.txt change, and
watch_imports can log that crash too.

A run's trigger is "schedule" for the commands Task Scheduler runs, and "by-hand" for a night run
with --any-time. Task Scheduler starts the same command line a person would type, so a plain run of
one of those commands by hand also says "schedule".
"""
from __future__ import annotations

import contextlib
import datetime
import os
import sys
from pathlib import Path
from typing import Callable, TypeVar

from common import config, events, notices, notify, runs
from common.events import RunLog

# How far back the end-of-run check reads events. Each job's newest run within it is judged.
LOOK_BACK = datetime.timedelta(days=2)
RUN_KINDS = ("crashed", "no-end", "missed-window")
CTRL_C_CODE = 130
NO_FINDINGS = notices.Findings()
Result = TypeVar("Result")


def find_state() -> Path:
    """Return the state folder to log in, even when the settings won't load.

    That's BONSAI_STATE as written (the environment first, then .env), or else the repo's own
    state/ folder, which git ignores. Under conhost --headless nobody sees stderr, so the log is
    the only place an error shows.
    """
    try:
        raw = (os.environ.get("BONSAI_STATE")
               or config.read_env_file(config.ENV_FILE).get("BONSAI_STATE"))
    except OSError:
        raw = ""
    return Path(raw).expanduser() if raw else config.REPO / "state"


def make_run_log(job: str, clock: Callable[[], datetime.datetime] = datetime.datetime.now
                 ) -> RunLog:
    """Return a RunLog for one run of a job, in the state folder find_state gives."""
    return RunLog(find_state(), job, events.TEXT_LOGS[job], clock=clock)


def read_config():
    """Load the Bonsai config from the environment and .env, the one place a job loads it."""
    return config.load().require()


def load_settings():
    """Return the Bonsai config, or None when it doesn't load, for a check that needs the vault.

    Any error counts as not loading, so a .env that isn't UTF-8 (a UnicodeDecodeError) still lets
    the crash notice reach Discord.
    """
    try:
        return read_config()
    except Exception:   # noqa: BLE001  (without settings the check still posts to Discord)
        return None


def load_job_settings(run_log: RunLog):
    """Return the Bonsai config for a job, or None after writing why it didn't load.

    A job whose settings don't load never runs, so this writes run.crashed and tells the user. A
    ConfigError's text is Bonsai's own and safe to log, and any other error is logged by its kind
    only, since its message could quote anything.
    """
    try:
        return read_config()
    except Exception as error:   # noqa: BLE001  (a job that can't load its settings must still log)
        kind = type(error).__name__
        what = f"{kind}: {error}" if isinstance(error, config.ConfigError) else kind
        print(what, file=sys.stderr)
        run_log.crash(error, f"{run_log.job}: didn't start, the settings didn't load ({what})")
        check_after_run(run_log)
        return None


def list_run_prefixes() -> tuple[str, ...]:
    """Return the notice key prefixes every end-of-run check judges, for every scheduled job."""
    return tuple(f"{schedule.job}.{kind}" for schedule in runs.SCHEDULES for kind in RUN_KINDS)


def find_run_problems(state: Path, now: datetime.datetime) -> list[notices.Problem]:
    """Return the crashes, runs with no end and missed windows in the last LOOK_BACK of events."""
    since = now - LOOK_BACK
    found = events.read_events(state, since=since)
    return runs.find_run_problems(runs.RunReview(runs.group_runs(found), now, since))


def check_after_run(run_log: RunLog, findings: notices.Findings = NO_FINDINGS,
                    settings=None) -> None:
    """Judge every job's runs, add what this run found itself, and tell the user the new problems.

    It never raises into the job, whatever the error, since it runs before the job's end line and
    after a crash. Without settings it loads them, and when they don't load the notice still goes
    to Discord, since only the inbox note needs the vault.
    """
    try:
        problems = find_run_problems(Path(run_log.state), run_log.clock())
        checked = list_run_prefixes() + tuple(findings.checked)
        all_found = notices.Findings(tuple(problems) + tuple(findings.problems), checked)
        notify.check_notices(settings or load_settings(), run_log, all_found)
    except Exception as error:   # noqa: BLE001  (the check is the job's last line of defence)
        run_log.write("step.failed", f"{run_log.job}: the notice check failed "
                      f"({type(error).__name__})", "warn", {"step": "notices"})


def guard(run_log: RunLog, body: Callable[[], Result],
          after_crash: Callable[[], None] | None = None) -> Result:
    """Run a job's body and return what it returns, writing run.crashed first when it raises.

    The error is raised again, so the job still ends with Python's own traceback and exit code.
    `after_crash` runs between the two, for the job's notice check. Ctrl+C and a sys.exit write
    run.ended instead, since neither one is a crash.
    """
    try:
        return body()
    except KeyboardInterrupt:
        run_log.end(CTRL_C_CODE, f"{run_log.job}: stopped by Ctrl+C", level="warn")
        raise
    except SystemExit as request:
        if run_log.started is not None:
            code = request.code if isinstance(request.code, int) else 1
            run_log.end(code, f"{run_log.job}: stopped, exit code {code}")
        raise
    except BaseException as error:
        run_log.crash(error)
        if after_crash is not None:
            after_crash()
        raise


@contextlib.contextmanager
def watch_imports(job: str, active: bool):
    """Write run.crashed when the imports inside the with block fail, then raise the error again.

    A package missing after a requirements.txt change used to stop a job with a traceback on a
    console nobody sees. `active` is False when the module is imported rather
    than run, so a test or another job importing it never logs a crash for this job.
    """
    try:
        yield
    except BaseException as error:
        if active:
            run_log = make_run_log(job)
            run_log.crash(error, f"{job}: crashed before it started ({type(error).__name__})")
            check_after_run(run_log)
        raise
