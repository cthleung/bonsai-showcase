"""Pin the lines and the yes-or-no answers pid_lock gives while it tries to take a busy lock.

These were written before pid_lock's contention branch moved into its own function, to prove the
log lines, the kill calls and the number of tries stayed the same. procs is faked, so nothing real
is stopped.
"""
from __future__ import annotations

import json
import os
import time

from common import pidlock

HUNG = {"pid": 4242, "token": "hung since last week"}


def write(path, data, age=0.0):
    """Write a lock file, and make it this many seconds old."""
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    if age:
        old = time.time() - age
        os.utime(path, (old, old))


def test_a_holder_that_is_gone_by_the_time_it_is_stopped_is_logged_and_taken_over(
        tmp_path, monkeypatch):
    """Check a holder that's gone by the time it's stopped is logged, and the lock taken over."""
    path, lines, kills, running = tmp_path / "x.lock", [], [], [True]
    write(path, HUNG, age=13 * 3600)
    monkeypatch.setattr(pidlock.procs, "alive", lambda pid, token: running[0])

    def kill(pid, token):
        """Say the holder was already gone, and mark it as no longer running."""
        kills.append((pid, token))
        running[0] = False
        return False
    monkeypatch.setattr(pidlock.procs, "kill", kill)
    with pidlock.pid_lock(path, max_age=12 * 3600, log=lines.append) as got:
        assert got is True
    assert kills == [(4242, HUNG["token"])]
    assert lines == [
        "lock: STOPPING pid 4242, which has held x.lock for 13.0 hours (over the 12 hour limit), "
        "and taking over",
        "lock: pid 4242 was gone by the time it was stopped",
    ]


def test_a_lock_that_still_names_this_process_is_taken_back_with_a_line(tmp_path):
    """Check a lock that still names this process is taken back with one log line."""
    path, lines = tmp_path / "x.lock", []
    this_process = pidlock.procs.identify_this_process()
    write(path, {"pid": this_process[0], "token": this_process[1]})
    with pidlock.pid_lock(path, log=lines.append) as got:
        assert got is True
    assert lines == ["lock: x.lock still named this process from an earlier release; "
                     "taking it back"]


def test_a_live_holder_under_the_limit_gives_false_with_no_line_and_no_kill(
        tmp_path, monkeypatch):
    """Check a live holder under the limit gives False, with no log line and no kill."""
    path, lines = tmp_path / "x.lock", []
    write(path, HUNG, age=3600)
    monkeypatch.setattr(pidlock.procs, "alive", lambda pid, token: True)
    monkeypatch.setattr(pidlock.procs, "kill", lambda pid, token: lines.append("killed"))
    with pidlock.pid_lock(path, max_age=12 * 3600, log=lines.append) as got:
        assert got is False
    assert lines == [] and json.loads(path.read_text(encoding="utf-8")) == HUNG


def test_a_lock_file_nobody_can_remove_gives_false_after_the_attempts(tmp_path, monkeypatch):
    """Check a lock file nobody can remove gives False after the set number of attempts."""
    path, creates = tmp_path / "x.lock", []
    write(path, {"pid": 4243, "token": "gone"})
    monkeypatch.setattr(pidlock.procs, "alive", lambda pid, token: False)
    monkeypatch.setattr(pidlock, "_remove_dead", lambda *args: creates.append("remove"))
    monkeypatch.setattr(pidlock.time, "sleep", lambda seconds: None)
    with pidlock.pid_lock(path) as got:
        assert got is False
    assert creates == ["remove"] * pidlock.ATTEMPTS


def test_a_holder_with_no_pid_in_a_fresh_file_is_busy_and_gives_false(tmp_path):
    """Check a fresh file with no pid in it counts as busy and gives False."""
    path = tmp_path / "x.lock"
    write(path, "")
    with pidlock.pid_lock(path) as got:
        assert got is False
