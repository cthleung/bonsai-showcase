"""Check that the hourly capture starts the ingest runner as a child it can't be changed by.

Most tests run capture's `run_command(["hourly"])` with the capture work replaced by a fake that
returns a chosen exit code, and a stand-in for the child that succeeds, fails, hangs or can't
start. The real command line is checked on its own, and so is the process start.
"""
import datetime
import importlib
import json
import subprocess
import sys
import textwrap
import time

import pytest

from capture import ingest_child
from capture.ingest_child import ChildResult
from common import config, events, pidlock
from index import procs

capture_cli = importlib.import_module("capture.__main__")

# What the hourly job really runs, read before the autouse fixture swaps in a harmless one.
REAL_COMMAND = ingest_child.COMMAND
CAPTURE_CODES = (0, 1, 2)
SUCCEEDS = (sys.executable, "-c", "pass")
FAILS = (sys.executable, "-c", "import sys; sys.exit(7)")
USAGE_ERROR = (sys.executable, "-c", "import sys; sys.exit(2)")
LOCK_HELD = (sys.executable, "-c", "import sys; sys.exit(3)")
HANGS = (sys.executable, "-c", "import time; time.sleep(60)")
MISSING = ("no-such-program-for-the-tests",)
NULL_BYTE = ("a\x00b",)
def read_capture_log(settings) -> str:
    """Return the text of the capture log in the test's state folder."""
    return (settings.state / "capture.log").read_text(encoding="utf-8")


def run_hourly(monkeypatch, code: int) -> int:
    """Run the hourly command with capture's own work replaced, and return its exit code."""
    monkeypatch.setattr(capture_cli, "main", lambda argv: code)
    return capture_cli.run_command(["hourly"])


def make_run_log(settings) -> events.RunLog:
    """Return a capture run log in the test's state folder, the way run_command makes one."""
    return events.RunLog(settings.state, "capture", events.TEXT_LOGS["capture"])


def test_the_real_command_runs_the_ingest_runner_with_the_interpreter_that_runs_capture():
    """Check the command the hourly job starts, which every other test replaces."""
    assert REAL_COMMAND == (sys.executable, "-m", "ingest", "run")


def test_the_child_is_told_the_seconds_it_has_less_a_moment_to_shut_down():
    """Check that `--seconds` goes on the command line, ahead of the kill at the timeout."""
    assert ingest_child.make_child_command(1200)[-2:] == ["--seconds", "1170"]


def test_the_child_gets_the_smaller_of_twenty_minutes_and_what_is_left_of_55_minutes():
    """Check the timeout at the start, near the end and with the minute's margin."""
    assert ingest_child.find_child_seconds(0) == 20 * 60
    assert ingest_child.find_child_seconds(30 * 60) == 20 * 60
    assert ingest_child.find_child_seconds(40 * 60) == 14 * 60
    assert ingest_child.find_child_seconds(50 * 60) == 4 * 60
    assert ingest_child.find_child_seconds(54 * 60 + 30) < ingest_child.MIN_CHILD_SECONDS


def test_the_child_starts_in_the_repo_with_its_output_thrown_away_and_no_window(
        settings, monkeypatch):
    """Spy on the process start: its folder, its three streams and the system's own options."""
    seen = {}

    class FakeProcess:
        """Stand in for a started process that ends at once."""

        pid = 4242

        def wait(self, timeout=None):
            """Say the child exited with 0."""
            return 0

    def spy(command, **options):
        """Record how the child was started."""
        seen.update(command=command, **options)
        return FakeProcess()
    monkeypatch.setattr(subprocess, "Popen", spy)
    monkeypatch.setattr(ingest_child, "COMMAND", REAL_COMMAND)
    assert run_hourly(monkeypatch, 0) == 0
    assert seen["command"][:4] == list(REAL_COMMAND) and seen["command"][4] == "--seconds"
    assert seen["cwd"] == config.REPO
    assert seen["stdin"] == seen["stdout"] == seen["stderr"] == subprocess.DEVNULL
    if sys.platform == "win32":
        assert seen["creationflags"] == subprocess.CREATE_NO_WINDOW
    else:
        assert seen["start_new_session"] is True


def test_run_command_takes_the_monotonic_clock_before_capture_does_any_work(
        settings, monkeypatch):
    """Check that the hook's `started` is from before main ran, not from when the hook was called.

    The fake main waits a little and notes the clock, so a `started` taken at the call, or after
    the run's work, comes out later than what main saw and fails here.
    """
    given, inside = [], []

    def slow_main(argv):
        """Do a little work, then note what the clock says."""
        time.sleep(0.05)
        inside.append(time.monotonic())
        return 0
    monkeypatch.setattr(capture_cli, "main", slow_main)
    monkeypatch.setattr(ingest_child, "start_after_hourly",
                        lambda run_log, command, started: given.append(started))
    before = time.monotonic()
    capture_cli.run_command(["hourly"])
    assert before <= given[0] < inside[0]


@pytest.mark.parametrize("code", CAPTURE_CODES)
@pytest.mark.parametrize("child", [SUCCEEDS, FAILS, USAGE_ERROR, MISSING, NULL_BYTE])
def test_capture_keeps_its_exit_code_whatever_the_child_does_or_cant_do(
        settings, monkeypatch, code, child):
    """Check the capture exit code with a child that succeeds, fails or can't start."""
    monkeypatch.setattr(ingest_child, "COMMAND", child)
    assert run_hourly(monkeypatch, code) == code


@pytest.mark.parametrize("code", CAPTURE_CODES)
def test_capture_keeps_its_exit_code_when_the_child_hangs_past_the_timeout(
        settings, monkeypatch, code):
    """Check that a child that never ends is stopped at its limit, and capture's code stays."""
    monkeypatch.setattr(ingest_child, "COMMAND", HANGS)
    monkeypatch.setattr(ingest_child, "CHILD_LIMIT_SECONDS", 1)
    monkeypatch.setattr(ingest_child, "MIN_CHILD_SECONDS", 0)
    started = time.monotonic()
    assert run_hourly(monkeypatch, code) == code
    assert time.monotonic() - started < 30
    assert "ingest: stopped at its limit of 1 seconds" in read_capture_log(settings)


def test_one_line_says_how_the_child_ended_in_each_case(settings, monkeypatch):
    """Check the line in the capture log for a child that succeeds, fails and can't start."""
    wanted = {SUCCEEDS: "capture hourly: ingest: finished, exit code 0",
              FAILS: "capture hourly: ingest: finished, exit code 7",
              MISSING: "capture hourly: ingest: couldn't start (FileNotFoundError)",
              NULL_BYTE: "capture hourly: ingest: couldn't start (ValueError)"}
    for command, line in wanted.items():
        monkeypatch.setattr(ingest_child, "COMMAND", command)
        run_hourly(monkeypatch, 0)
        assert line in read_capture_log(settings)


def test_the_event_for_a_child_is_done_skipped_or_failed_by_its_exit_code(settings, monkeypatch):
    """Check that 0 is done, 3 (the runner's lock was held) is skipped, and 2 or 7 are failures."""
    for command in (FAILS, SUCCEEDS, LOCK_HELD, USAGE_ERROR):
        monkeypatch.setattr(ingest_child, "COMMAND", command)
        run_hourly(monkeypatch, 0)
    steps = [event for event in events.read_events(settings.state)
             if event.data.get("step") == "ingest"]
    assert [(event.name, event.level) for event in steps] == [
        ("step.failed", "warn"), ("step.done", "info"), ("step.skipped", "info"),
        ("step.failed", "warn")]


def test_capture_ends_its_own_run_before_the_child_starts(settings, monkeypatch):
    """Check that run.ended is written first, so a child killed late can't leave capture unended."""
    monkeypatch.setattr(ingest_child, "COMMAND", SUCCEEDS)
    run_hourly(monkeypatch, 0)
    names = [event.name for event in events.read_events(settings.state)]
    assert names == ["run.started", "run.ended", "step.done"]


def test_the_child_starts_after_capture_has_let_go_of_its_lock(settings, monkeypatch):
    """Run the real main, and have the child fail if capture.lock is still there."""
    lock_file = settings.state / "capture.lock"
    check = f"import pathlib, sys; sys.exit(9 if pathlib.Path(r'{lock_file}').exists() else 0)"
    monkeypatch.setattr(ingest_child, "COMMAND", (sys.executable, "-c", check))
    monkeypatch.setattr(capture_cli, "run_jobs", lambda settings, args: 0)
    assert capture_cli.run_command(["hourly"]) == 0
    assert "ingest: finished, exit code 0" in read_capture_log(settings)


@pytest.mark.parametrize("lock_name", ["capture.lock", "night.lock"])
def test_the_child_is_skipped_while_a_live_process_holds_capture_or_the_night_lock(
        settings, monkeypatch, lock_name):
    """Check that another job's lock keeps the child from starting, and capture's code stays."""
    monkeypatch.setattr(ingest_child, "COMMAND", MISSING)
    with pidlock.pid_lock(settings.state / lock_name) as got:
        assert got
        assert run_hourly(monkeypatch, 0) == 0
    log = read_capture_log(settings)
    assert f"ingest skipped, {lock_name} is held" in log and "couldn't start" not in log


def test_a_lock_left_by_a_dead_process_does_not_keep_the_child_from_starting(
        settings, monkeypatch):
    """Check that only a live holder counts."""
    (settings.state / "night.lock").write_text(json.dumps({"pid": 999999999, "token": "gone"}),
                                               encoding="utf-8")
    monkeypatch.setattr(ingest_child, "COMMAND", SUCCEEDS)
    run_hourly(monkeypatch, 0)
    assert "ingest: finished, exit code 0" in read_capture_log(settings)


def test_a_run_that_ended_with_code_2_for_another_reason_still_starts_the_child(
        settings, monkeypatch):
    """Check that a dead login (code 2, no lock held) doesn't stop ingest."""
    monkeypatch.setattr(ingest_child, "COMMAND", SUCCEEDS)
    assert run_hourly(monkeypatch, 2) == 2
    assert "ingest: finished, exit code 0" in read_capture_log(settings)


def test_a_command_other_than_hourly_starts_no_child(settings, monkeypatch):
    """Check that a run by hand leaves the ingest runner alone."""
    monkeypatch.setattr(ingest_child, "COMMAND", MISSING)
    monkeypatch.setattr(capture_cli, "main", lambda argv: 0)
    assert capture_cli.run_command(["codex"]) == 0
    assert capture_cli.run_command(["status"]) == 0
    assert not (settings.state / "capture.log").exists()


def test_the_time_that_has_gone_by_shortens_the_childs_timeout(settings, monkeypatch):
    """Start the hook 50 minutes into a run, and check the child gets about what's left."""
    given = []
    monkeypatch.setattr(
        ingest_child, "run_child",
        lambda seconds: given.append(seconds) or ChildResult("step.done", "ingest: ok"))
    started = time.monotonic() - 50 * 60
    ingest_child.start_after_hourly(make_run_log(settings), "hourly", started)
    assert 4 * 60 - 5 < given[0] <= 4 * 60


def test_a_run_with_under_a_minute_left_skips_the_child_and_reports_no_failure(
        settings, monkeypatch):
    """Check that a capture run that used 54 minutes starts no child, and keeps its code."""
    monkeypatch.setattr(ingest_child, "COMMAND", MISSING)
    started = time.monotonic() - (54 * 60 + 30)
    ingest_child.start_after_hourly(make_run_log(settings), "hourly", started)
    logged = [(event.name, event.level) for event in events.read_events(settings.state)]
    assert logged == [("step.skipped", "warn")]
    assert "ingest skipped, no time left" in read_capture_log(settings)


def test_a_wall_clock_that_steps_back_does_not_give_the_child_more_time(settings, monkeypatch):
    """Use a run log whose wall clock says 4 minutes have gone by when 56 real minutes have.

    An hour repeats at the end of daylight-saving time, and the hook goes by the monotonic clock,
    so it skips the child instead of giving it 20 minutes.
    """
    run_log = events.RunLog(settings.state, "capture",
                            clock=lambda: datetime.datetime(2026, 11, 1, 1, 1))
    run_log.started = datetime.datetime(2026, 11, 1, 1, 5)
    monkeypatch.setattr(ingest_child, "COMMAND", MISSING)
    ingest_child.start_after_hourly(run_log, "hourly", time.monotonic() - 56 * 60)
    assert [event.name for event in events.read_events(settings.state)] == ["step.skipped"]


def test_the_seconds_to_the_next_hourly_start_count_from_five_past_the_hour():
    """Check the distance to :05 from before it, on it and after it."""
    def seconds_left(minute: int, second: int = 0) -> float:
        """Return the seconds to the next start from a made-up moment in the 12 o'clock hour."""
        moment = datetime.datetime(2026, 1, 1, 12, minute, second)
        return ingest_child.count_seconds_to_next_start(moment)
    assert seconds_left(50) == 15 * 60
    assert seconds_left(3) == 2 * 60
    assert seconds_left(5) == 60 * 60
    assert seconds_left(5, 30) == 59 * 60 + 30


@pytest.mark.parametrize("minute, expected", [(50, 14 * 60), (3, 60), (30, 20 * 60)])
def test_a_run_that_starts_late_is_capped_at_the_next_hourly_start(
        settings, monkeypatch, minute, expected):
    """Check that a run at :50 gets about 14 minutes, one at :03 about 1, and :30 its full 20."""
    given = []
    monkeypatch.setattr(ingest_child, "read_now",
                        lambda: datetime.datetime(2026, 1, 1, 12, minute))
    monkeypatch.setattr(ingest_child, "run_child",
                        lambda seconds: given.append(seconds) or ChildResult("step.done", "ok"))
    ingest_child.start_after_hourly(make_run_log(settings), "hourly", time.monotonic())
    assert given == [expected]


def test_a_run_with_less_than_a_minute_before_the_next_start_skips_the_child(
        settings, monkeypatch):
    """Check that :04 leaves a minute, less the margin, which is nothing."""
    monkeypatch.setattr(ingest_child, "read_now", lambda: datetime.datetime(2026, 1, 1, 12, 4))
    monkeypatch.setattr(ingest_child, "COMMAND", MISSING)
    ingest_child.start_after_hourly(make_run_log(settings), "hourly", time.monotonic())
    assert "ingest skipped, no time left" in read_capture_log(settings)


# Three small programs for the process-tree tests: a grandchild that holds a file open and writes
# its own pid, a middle process that starts the grandchild and exits, and the child itself, which
# waits for the grandchild's pid file and then hangs or exits.
GRANDCHILD = """
import os, sys, time
held = open(sys.argv[1], "w")
open(sys.argv[2], "w").write(str(os.getpid()))
time.sleep(120)
"""
MIDDLE = """
import subprocess, sys
subprocess.Popen([sys.executable, sys.argv[3], sys.argv[1], sys.argv[2]])
"""
CHILD = """
import os, subprocess, sys, time
held, pid_file, grandchild, middle, mode = sys.argv[1:6]
if mode == "middle":
    subprocess.run([sys.executable, middle, held, pid_file, grandchild])
else:
    subprocess.Popen([sys.executable, grandchild, held, pid_file])
while not os.path.exists(pid_file) or not open(pid_file).read():
    time.sleep(0.05)
if mode == "leaves":
    sys.exit(0)
time.sleep(120)
"""


def make_tree_command(tmp_path, mode: str) -> tuple:
    """Write the three programs and return the child's command, plus the held and pid files."""
    names = {"grandchild.py": GRANDCHILD, "middle.py": MIDDLE, "child.py": CHILD}
    for name, text in names.items():
        (tmp_path / name).write_text(textwrap.dedent(text), encoding="utf-8")
    held, pid_file = tmp_path / "held.txt", tmp_path / "grandchild.pid"
    command = (sys.executable, str(tmp_path / "child.py"), str(held), str(pid_file),
               str(tmp_path / "grandchild.py"), str(tmp_path / "middle.py"), mode)
    return command, held, pid_file


def wait_until_dead(pid: int, seconds: float = 10) -> bool:
    """Wait up to `seconds` for a process to be gone, and say whether it is."""
    deadline = time.monotonic() + seconds
    while procs.start_token(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    return procs.start_token(pid) is None


def delete_when_free(path, seconds: float = 10) -> None:
    """Delete a file a stopped process held open, waiting while Windows lets go of its handle."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            path.unlink()
            return
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def limit_child_to_eight_seconds(monkeypatch, command: tuple) -> None:
    """Make `command` the child, and give it 8 seconds, with no minimum, before it's stopped."""
    monkeypatch.setattr(ingest_child, "COMMAND", command)
    monkeypatch.setattr(ingest_child, "CHILD_LIMIT_SECONDS", 8)
    monkeypatch.setattr(ingest_child, "MIN_CHILD_SECONDS", 0)


def read_pid(pid_file) -> int:
    """Return the pid a made-up grandchild wrote, failing loudly when it never started."""
    assert pid_file.exists(), "the grandchild never started, so the test proved nothing"
    return int(pid_file.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["hangs", "middle"])
def test_a_timeout_stops_every_descendant_even_one_whose_middle_process_exited(
        settings, monkeypatch, tmp_path, mode):
    """Check that a child that hangs takes its grandchild down, and so does one whose parent left.

    In the `middle` case the grandchild's parent is gone, so walking the tree from the child can't
    find it. Capture's exit code and its "run ended" line stay as they were.
    """
    command, held, pid_file = make_tree_command(tmp_path, mode)
    limit_child_to_eight_seconds(monkeypatch, command)
    assert run_hourly(monkeypatch, 1) == 1
    assert wait_until_dead(read_pid(pid_file))
    delete_when_free(held)
    names = [event.name for event in events.read_events(settings.state)]
    assert names == ["run.started", "run.ended", "step.failed"]


def test_a_child_that_exits_0_and_leaves_a_grandchild_running_has_it_stopped(
        settings, monkeypatch, tmp_path):
    """Check that a normal end doesn't leave a descendant behind with its file open."""
    command, held, pid_file = make_tree_command(tmp_path, "leaves")
    monkeypatch.setattr(ingest_child, "COMMAND", command)
    assert run_hourly(monkeypatch, 0) == 0
    assert wait_until_dead(read_pid(pid_file))
    delete_when_free(held)
    assert "ingest: finished, exit code 0" in read_capture_log(settings)


def test_the_line_says_which_way_the_tree_was_held(settings, monkeypatch):
    """Check the line names the job object or the process group, per system."""
    monkeypatch.setattr(ingest_child, "COMMAND", SUCCEEDS)
    run_hourly(monkeypatch, 0)
    way = "job object" if sys.platform == "win32" else "process group"
    assert f"exit code 0 ({way})" in read_capture_log(settings)


@pytest.mark.skipif(sys.platform != "win32", reason="the job object is a Windows thing")
def test_without_a_job_object_the_taskkill_fallback_runs_and_the_line_says_so(
        settings, monkeypatch, tmp_path):
    """Check that when the child can't be put in a job, taskkill stops the tree on a timeout."""
    command, held, pid_file = make_tree_command(tmp_path, "hangs")
    monkeypatch.setattr(procs, "tie_to_me", lambda pid: False)
    limit_child_to_eight_seconds(monkeypatch, command)
    assert run_hourly(monkeypatch, 0) == 0
    assert wait_until_dead(read_pid(pid_file))
    delete_when_free(held)
    assert "limit of 8 seconds (taskkill)" in read_capture_log(settings)


@pytest.mark.skipif(sys.platform != "win32", reason="the job object is a Windows thing")
def test_with_no_job_and_no_taskkill_the_childs_own_kill_still_stops_it(
        settings, monkeypatch, tmp_path):
    """Make taskkill unavailable and the job off, and check that the child itself is stopped."""
    pid_file = tmp_path / "child.pid"
    program = f"import os, time; open(r'{pid_file}', 'w').write(str(os.getpid())); time.sleep(120)"

    def missing_program(*arguments, **options):
        """Fail the way a PC with no taskkill on its path would."""
        raise FileNotFoundError("taskkill")
    monkeypatch.setattr(procs, "tie_to_me", lambda pid: False)
    monkeypatch.setattr(subprocess, "run", missing_program)
    limit_child_to_eight_seconds(monkeypatch, (sys.executable, "-c", program))
    assert run_hourly(monkeypatch, 0) == 0
    assert wait_until_dead(read_pid(pid_file))


@pytest.mark.skipif(sys.platform != "win32", reason="the job object is a Windows thing")
def test_an_error_from_the_job_object_call_uses_the_fallback_and_the_child_still_times_out(
        settings, monkeypatch, tmp_path):
    """Make tie_to_me raise, and check capture's code, the child's limit and the line."""
    command, held, pid_file = make_tree_command(tmp_path, "hangs")

    def refuse(pid):
        """Fail the way an unexpected Python-level error in the call would."""
        raise OSError("no job for you")
    monkeypatch.setattr(procs, "tie_to_me", refuse)
    limit_child_to_eight_seconds(monkeypatch, command)
    assert run_hourly(monkeypatch, 1) == 1
    assert wait_until_dead(read_pid(pid_file))
    delete_when_free(held)
    log = read_capture_log(settings)
    assert "limit of 8 seconds (taskkill, the job object failed: OSError)" in log
    assert [event.name for event in events.read_events(settings.state)] == [
        "run.started", "run.ended", "step.failed"]


@pytest.mark.parametrize("code", CAPTURE_CODES)
def test_an_error_while_ending_the_tree_never_reaches_capture(settings, monkeypatch, code):
    """Make ending the job (or the group) raise, and check capture's code and the line."""
    def refuse(*arguments):
        """Fail the way an unexpected Python-level error would."""
        raise OSError("can't end it")
    if sys.platform == "win32":
        monkeypatch.setattr(procs, "kill_tied", refuse)
    else:
        monkeypatch.setattr(ingest_child.os, "killpg", refuse)
    monkeypatch.setattr(ingest_child, "COMMAND", SUCCEEDS)
    assert run_hourly(monkeypatch, code) == code
    assert "ending it failed: OSError" in read_capture_log(settings)
