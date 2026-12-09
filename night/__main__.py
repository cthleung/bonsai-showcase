"""Run the night jobs: the index build, then dream when its flag is on, then the daily update.

The night runs the incremental index build (waiting until BONSAI_NIGHT_GPU_UNTIL when another
program holds the GPU), then dream when BONSAI_NIGHT_DREAM=1, then the daily Discord update when
BONSAI_NIGHT_UPDATE=1. Both flags are off by default. A scheduled task runs it at 03:30. The
log is BONSAI_STATE/night-run.log, and night/run.py has the details.

python -m night [--any-time]

It exits with 0 when no step failed, 1 when a step failed, and 2 when the night didn't run because
its lock stayed held.
"""
from __future__ import annotations

import argparse
import functools
import sys

from common import job_events


def main(argv: list[str] | None = None) -> int:
    """Read the command line, run one night and return its exit code.

    The help text is the module docstring's second paragraph. An error before the night starts,
    in its import or its settings, still leaves run.crashed in the event log.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="python -m night",
                                     description=__doc__.split("\n\n")[1])
    parser.add_argument("--any-time", action="store_true",
                        help="run dream even after BONSAI_NIGHT_LATEST_START "
                             "(for a run by hand)")
    args = parser.parse_args(argv)
    run_log = job_events.make_run_log("night")
    start = job_events.guard(run_log, lambda: load_night(run_log),
                             after_crash=lambda: job_events.check_after_run(run_log))
    if start is None:
        return 1
    return start(any_time=args.any_time)


def load_night(run_log):
    """Import the night's code and load its settings, and return the night's run, ready to call.

    It returns None when the settings didn't load. Only this part runs inside the crash wrapper
    here, because the night writes its own start, end and crash once it runs, and a second wrapper
    around it wrote every crash twice.
    """
    import night.run
    settings = job_events.load_job_settings(run_log)
    if settings is None:
        return None
    return functools.partial(night.run.run, settings)


if __name__ == "__main__":
    sys.exit(main())
