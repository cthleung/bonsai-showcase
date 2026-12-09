"""python -m night.status: what ran, when, and how it ended, per job."""

import datetime
import json

import pytest

from common import events
from night import status
from tests.common.test_events import FakeClock

NOW = datetime.datetime(2026, 11, 25, 10, 0)


def write_runs(state) -> None:
    """Write a made-up day of runs: a capture, a filter run, a night that warned, and a crash."""
    clock = FakeClock(datetime.datetime(2026, 11, 25, 3, 5))
    capture = events.RunLog(state, "capture", clock=clock)
    capture.start("schedule", "capture: starts")
    clock.now = datetime.datetime(2026, 11, 25, 3, 15)
    filter_log = events.RunLog(state, "filter", clock=clock)
    filter_log.start("schedule", "filter: starts")
    clock.advance(seconds=3)
    filter_log.end(2, "filter: didn't score")
    clock.now = datetime.datetime(2026, 11, 25, 3, 30)
    night_log = events.RunLog(state, "night", clock=clock)
    night_log.start("schedule", "night: starts")
    clock.advance(minutes=1)
    night_log.write("step.failed", "night: index failed (OSError)", "error")
    clock.advance(minutes=40)
    night_log.end(1, "night: done, a step failed")
    clock.now = datetime.datetime(2026, 11, 25, 3, 45)
    events.RunLog(state, "dream", clock=clock).crash(ImportError())


def test_an_empty_log_says_so_for_every_scheduled_job():
    """Check an empty log says there were no runs, for every scheduled job."""
    report = status.make_report([], NOW, 7)
    assert ("  capture: no runs in the event log since 2026-10-18. "
            "Next due 2026-11-25 10:05.") in report
    assert ("  night: no runs in the event log since 2026-10-18. "
            "Next due 2026-11-26 03:30.") in report
    assert report.count("  none") == 2


def test_the_report_shows_each_job_and_how_its_last_run_ended(tmp_path, capsys):
    """Check the report shows each job and how its last run ended."""
    write_runs(tmp_path)
    assert status.main(["--state", str(tmp_path)], clock=lambda: NOW) == 0
    report = capsys.readouterr().out
    assert ("  filter: last run 2026-11-25 03:15 by schedule, "
            "ended with code 2 after 3 seconds.") in report
    assert ("  night: last run 2026-11-25 03:30 by schedule, ended with code 1 after 41 minutes. "
            "Next due 2026-11-26 03:30.") in report
    assert "  capture: last run 2026-11-25 03:05 by schedule, has no end line" in report
    assert ("  dream: last run 2026-11-25 03:45 by an unknown start, "
            "crashed (ImportError).") in report
    assert "  2026-11-25 03:31 error: night: index failed (OSError)" in report
    assert "  2026-11-25 03:15 error: filter: didn't score" in report


def test_a_run_still_going_says_how_long_so_far(tmp_path):
    """Check a run still going says how long it has run so far."""
    clock = FakeClock(datetime.datetime(2026, 11, 25, 9, 5))
    events.RunLog(tmp_path, "capture", clock=clock).start("by-hand", "capture: starts")
    report = status.make_report(events.read_events(tmp_path), NOW, 7)
    assert ("  capture: last run 2026-11-25 09:05 by by-hand, is still running, "
            "55 minutes so far.") in report


def test_a_missed_window_is_listed(tmp_path):
    """Check a job that missed its window is listed."""
    for start in (datetime.datetime(2026, 11, 24, 2, 5), datetime.datetime(2026, 11, 24, 4, 5)):
        events.RunLog(tmp_path, "capture", clock=FakeClock(start)).start("schedule", "capture")
    report = status.make_report(events.read_events(tmp_path), NOW, 7)
    assert "  night was due 2026-11-24 03:30 and didn't start within the hour" in report


def test_only_the_newest_problems_are_shown(tmp_path):
    """Check only the newest problems are shown, and the report says how many were left out."""
    clock = FakeClock(datetime.datetime(2026, 11, 25, 1, 0))
    run_log = events.RunLog(tmp_path, "capture", clock=clock)
    for number in range(status.SHOWN_PROBLEMS + 3):
        clock.advance(seconds=1)
        run_log.write("notice", f"capture: warning {number}", "warn")
    week_ago = NOW - datetime.timedelta(days=7)
    lines = status.list_problem_lines(events.read_events(tmp_path), week_ago)
    assert lines[0] == "  (3 earlier ones left out)"
    assert lines[-1].endswith(f"capture: warning {status.SHOWN_PROBLEMS + 2}")


def test_old_problems_fall_outside_the_days_asked_for(tmp_path):
    """Check problems older than the days asked for are left out."""
    clock = FakeClock(datetime.datetime(2026, 11, 20, 1, 0))
    run_log = events.RunLog(tmp_path, "night", clock=clock)
    run_log.write("step.failed", "night: old failure", "error")
    assert "old failure" not in status.make_report(events.read_events(tmp_path), NOW, 2)
    assert "old failure" in status.make_report(events.read_events(tmp_path), NOW, 7)


def test_missing_settings_end_with_code_1(tmp_path, monkeypatch, capsys):
    """Check missing settings end with exit code 1 and name BONSAI_STATE."""
    monkeypatch.delenv("BONSAI_VAULT", raising=False)
    monkeypatch.delenv("BONSAI_STATE", raising=False)
    monkeypatch.setattr(status.config, "ENV_FILE", tmp_path / "no.env")
    assert status.main([], clock=lambda: NOW) == 1
    assert "BONSAI_STATE" in capsys.readouterr().err


def test_numbers_json_reads_but_python_cant_use_dont_stop_the_report(tmp_path, capsys):
    """Check numbers that JSON reads but Python can't use don't stop the report."""
    folder = tmp_path / "logs"
    folder.mkdir()
    started = {"ts": "2026-11-25T03:30:00", "job": "night", "run": "r1", "event": "run.started"}
    lines = [json.dumps(started),
             '{"ts": "2026-11-25T03:40:00", "job": "night", "run": "r1", "event": "run.ended", '
             '"data": {"seconds": NaN, "exit_code": Infinity}}',
             '{"ts": "2026-11-25T03:45:00", "job": "update", "run": "r2", "event": "run.ended", '
             '"data": {"seconds": 1e400, "exit_code": ' + "9" * 400 + '}}']
    (folder / "events-2026-11.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert status.main(["--state", str(tmp_path)], clock=lambda: NOW) == 0
    report = capsys.readouterr().out
    assert "  night: last run 2026-11-25 03:30 by an unknown start, ended with code None." in report


def test_days_past_the_limit_are_refused(tmp_path, capsys):
    """Check --days values past the limit are refused."""
    for days in ("1000000", "0", "lots"):
        with pytest.raises(SystemExit):
            status.main(["--state", str(tmp_path), "--days", days], clock=lambda: NOW)
    assert "--days" in capsys.readouterr().err


def test_a_run_from_before_the_look_back_isnt_read(tmp_path, capsys):
    """Check a run from before the look-back isn't read."""
    clock = FakeClock(datetime.datetime(2026, 9, 1, 3, 30))
    events.RunLog(tmp_path, "night", clock=clock).start("schedule", "night: starts")
    assert status.main(["--state", str(tmp_path)], clock=lambda: NOW) == 0
    assert "  night: no runs in the event log since 2026-10-18." in capsys.readouterr().out
