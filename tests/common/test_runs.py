"""Runs put back together from the event log, and the runs that need the user."""

import datetime

from common import events, runs
from tests.common.test_events import FakeClock

NOW = datetime.datetime(2026, 11, 25, 10, 0)


def november(day: int, hour: int, minute: int = 0) -> datetime.datetime:
    """Return a time in November 2026."""
    return datetime.datetime(2026, 11, day, hour, minute)


def write_run(state, job: str, start: datetime.datetime, ending: str = "ended", code: int = 0):
    """Write one run of a job into the event log: started, then ended, crashed or nothing."""
    clock = FakeClock(start)
    run_log = events.RunLog(state, job, clock=clock)
    run_log.start("schedule", f"{job}: starts")
    clock.advance(minutes=1)
    if ending == "ended":
        run_log.end(code, f"{job}: done")
    elif ending == "crashed":
        run_log.crash(ImportError("secret text"))


def review_of(state, since: datetime.datetime = november(18, 10)) -> runs.RunReview:
    """Return a review of everything in the event log, as of NOW."""
    return runs.RunReview(runs.group_runs(events.read_events(state)), NOW, since)


def test_runs_come_back_with_how_they_ended(tmp_path):
    """Check runs come back from the event log with how they ended."""
    write_run(tmp_path, "night", november(25, 3, 30), code=2)
    write_run(tmp_path, "dream", november(25, 3, 40), ending="crashed")
    write_run(tmp_path, "capture", november(25, 9, 5), ending="running")
    write_run(tmp_path, "index", november(24, 3, 40), ending="running")
    latest = runs.find_latest_runs(review_of(tmp_path).job_runs)
    assert runs.find_outcome(latest["night"], NOW) == runs.ENDED
    assert latest["night"].trigger == "schedule" and latest["night"].seconds == 60.0
    assert latest["night"].exit_code == 2
    assert runs.find_outcome(latest["dream"], NOW) == runs.CRASHED
    assert latest["dream"].error == "ImportError"
    assert runs.find_outcome(latest["capture"], NOW) == runs.RUNNING
    assert runs.find_outcome(latest["index"], NOW) == runs.NO_END


def test_a_crash_with_no_start_line_is_its_own_run(tmp_path):
    """Check a crash with no start line is its own run."""
    events.RunLog(tmp_path, "night", clock=FakeClock(november(25, 3, 30))).crash(ImportError())
    (job_run,) = review_of(tmp_path).job_runs
    assert job_run.started == november(25, 3, 30) and job_run.error == "ImportError"


def test_a_window_counts_as_missed_only_while_the_pc_was_on(tmp_path):
    """Check a window counts as missed only while the PC was on."""
    write_run(tmp_path, "capture", november(24, 3, 5))
    write_run(tmp_path, "capture", november(24, 4, 5))
    missed = runs.find_missed_windows(review_of(tmp_path, since=november(24, 0)))
    assert missed == [("night", november(24, 3, 30))]


def test_a_late_start_after_a_logon_is_on_time(tmp_path):
    """Check a job that started late because of a logon is on time."""
    write_run(tmp_path, "capture", november(24, 8, 5))
    write_run(tmp_path, "night", november(24, 8, 6))
    assert runs.find_missed_windows(review_of(tmp_path, since=november(24, 0))) == []


def test_a_due_time_less_than_an_hour_ago_isnt_judged_yet(tmp_path):
    """Check a due time less than an hour ago isn't judged yet."""
    write_run(tmp_path, "capture", november(25, 2, 5))
    write_run(tmp_path, "capture", november(25, 3, 50))
    review = runs.RunReview(runs.group_runs(events.read_events(tmp_path)), november(25, 4, 20),
                            november(25, 0))
    assert runs.find_missed_windows(review) == []
    later = runs.RunReview(review.job_runs, november(25, 4, 45), november(25, 0))
    assert runs.find_missed_windows(later) == [("night", november(25, 3, 30))]


def test_a_due_time_from_before_the_first_event_isnt_judged(tmp_path):
    """Check a due time from before the first event isn't judged."""
    # Before the event log was switched on nothing was written, so earlier times aren't judged.
    write_run(tmp_path, "capture", november(24, 4, 5))
    write_run(tmp_path, "night", november(25, 3, 30))
    write_run(tmp_path, "capture", november(25, 4, 5))
    review = runs.RunReview(runs.group_runs(events.read_events(tmp_path)), november(25, 5, 5),
                            november(24, 0))
    assert runs.find_missed_windows(review) == []
    assert runs.find_missed_windows(runs.RunReview([], november(25, 5, 5), november(24, 5))) == []


def test_the_problems_are_crashes_runs_with_no_end_and_missed_windows(tmp_path):
    """Check the problems are crashes, runs with no end and missed windows, minus the crash text."""
    write_run(tmp_path, "dream", november(25, 3, 40), ending="crashed")
    write_run(tmp_path, "index", november(24, 3, 40), ending="running")
    write_run(tmp_path, "capture", november(24, 3, 5))
    write_run(tmp_path, "capture", november(24, 4, 5))
    found = runs.find_run_problems(review_of(tmp_path))
    problems = {problem.key: problem.text for problem in found}
    assert set(problems) == {"dream.crashed", "index.no-end", "night.missed-window"}
    assert "ImportError" in problems["dream.crashed"] and "secret" not in problems["dream.crashed"]
    assert "6 hours" in problems["index.no-end"]
    assert "2026-11-24 03:30" in problems["night.missed-window"]


def test_a_missed_window_clears_once_the_job_runs_again(tmp_path):
    """Check a missed window clears once the job runs again."""
    write_run(tmp_path, "capture", november(24, 3, 5))
    write_run(tmp_path, "capture", november(24, 4, 5))
    write_run(tmp_path, "night", november(24, 9, 0))
    assert runs.find_run_problems(review_of(tmp_path)) == []


def test_next_due_follows_each_schedule():
    """Check the next due time follows each job's schedule."""
    night = runs.find_schedule("night")
    assert runs.find_next_due(night, november(25, 3, 0)) == november(25, 3, 30)
    assert runs.find_next_due(night, november(25, 3, 30)) == november(26, 3, 30)
    assert runs.find_next_due(night, november(25, 10, 0)) == november(26, 3, 30)
    assert runs.find_next_due(runs.find_schedule("capture"), november(25, 10, 7)) == november(25,
                                                                                              11, 5)
    assert runs.find_schedule("dream") is None
    assert runs.find_limit("dream") == runs.INNER_LIMIT


def test_spans_read_the_way_a_person_says_them():
    """Check a span of seconds reads the way a person says it."""
    assert runs.describe_seconds(1) == "1 second"
    assert runs.describe_seconds(41) == "41 seconds"
    assert runs.describe_seconds(41 * 60) == "41 minutes"
    assert runs.describe_seconds(6 * 3600) == "6 hours"
    assert runs.describe_seconds(2 * 3600 + 5 * 60) == "2 hours 5 minutes"


def test_lines_with_no_start_never_count_as_a_hung_run(tmp_path):
    """Check lines with no start never count as a hung run."""
    clock = FakeClock(november(25, 1, 0))
    events.RunLog(tmp_path, "capture", clock=clock).write("step.skipped", "capture: lock held")
    review = review_of(tmp_path)
    (job_run,) = review.job_runs
    assert runs.find_outcome(job_run, NOW) == runs.NO_START
    assert runs.find_latest_runs(review.job_runs) == {}
    assert runs.find_run_problems(review) == []