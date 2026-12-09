"""The dream lock (dream/guards.Lock) on common/pidlock.py.

A run that still runs keeps its lock however long it takes, a dead run's lock is taken at once, and
leaving removes the file only when it still names this run. Real child processes stand in for a
live holder. Temp folders only.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
import types

import pytest

from common import pidlock
import dream.filter
from dream import guards
from index import procs

NOW = datetime.datetime(2026, 11, 21, 3, 30, 0)
SEVEN_HOURS = 7 * 3600


@pytest.fixture
def child():
    """Start a live process that isn't this one, and give its pid and start token."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    token = None
    for _ in range(50):
        token = procs.start_token(process.pid)
        if token:
            break
        time.sleep(0.05)
    yield types.SimpleNamespace(pid=process.pid, token=token)
    process.kill()
    process.wait(10)


def write_lock(state, holder: dict, age: float = 0.0):
    """Write dream/lock naming `holder`, and make the file `age` seconds old."""
    path = guards.dream_root(state) / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(holder), encoding="utf-8")
    if age:
        old = time.time() - age
        os.utime(path, (old, old))
    return path


def test_a_run_that_still_runs_keeps_its_lock_past_six_hours(tmp_path, child):
    """Write the file the way the new code does: a start token, plus `started` for old code."""
    started = (NOW - datetime.timedelta(hours=7)).isoformat()
    holder = {"pid": child.pid, "token": child.token, "started": started}
    path = write_lock(tmp_path, holder, age=SEVEN_HOURS)
    with pytest.raises(guards.Refused, match="another dream run holds the lock"):
        with guards.Lock(tmp_path, NOW):
            pass
    assert json.loads(path.read_text(encoding="utf-8")) == holder


def test_leaving_never_removes_a_lock_that_names_another_run(tmp_path, child):
    """Check leaving the lock never removes a file that names another run."""
    theirs = {"pid": child.pid, "token": child.token, "started": NOW.isoformat()}
    with guards.Lock(tmp_path, NOW) as lock:
        lock.path.write_text(json.dumps(theirs), encoding="utf-8")   # as if another run took over
    assert json.loads(lock.path.read_text(encoding="utf-8")) == theirs


def test_the_lock_file_names_this_process_by_pid_and_start_token(tmp_path):
    """Check the lock file names this process by its pid and start token, and leaving removes it."""
    pid, token = procs.identify_this_process()
    with guards.Lock(tmp_path, NOW) as lock:
        assert pidlock.read(lock.path) == {"pid": pid, "token": token}
        assert lock.path == guards.dream_root(tmp_path) / "lock"
    assert not lock.path.exists()


def test_a_second_lock_in_the_same_process_is_refused_and_leaves_the_first(tmp_path):
    """Check a second lock in the same process is refused and leaves the first one held."""
    with guards.Lock(tmp_path, NOW) as first:
        with pytest.raises(guards.Refused):
            with guards.Lock(tmp_path, NOW):
                pass
        assert first.path.exists()
    assert not first.path.exists()
    with guards.Lock(tmp_path, NOW):
        pass


@pytest.mark.parametrize("holder", [
    {"pid": 999999, "token": "a run that ended long ago"},
    {"pid": 999999, "started": NOW.isoformat()},
    {"pid": os.getpid(), "token": "released"},
])
def test_a_lock_nobody_holds_is_taken_at_once(tmp_path, holder):
    """Check a lock whose holder is gone is taken at once."""
    path = write_lock(tmp_path, holder)
    with guards.Lock(tmp_path, NOW):
        assert pidlock.read(path)["pid"] == os.getpid()
    assert not path.exists()


def test_a_lock_file_from_the_older_code_keeps_its_six_hour_rule(tmp_path, child):
    """Read a file from before the switch, which holds {"pid", "started"} and no token."""
    holder = {"pid": child.pid, "started": NOW.isoformat()}
    write_lock(tmp_path, holder)
    with pytest.raises(guards.Refused):
        with guards.Lock(tmp_path, NOW):
            pass
    holder["started"] = (NOW - datetime.timedelta(hours=7)).isoformat()
    write_lock(tmp_path, holder, age=SEVEN_HOURS)
    with guards.Lock(tmp_path, NOW):
        pass


def test_the_profile_lock_keeps_its_own_file(tmp_path):
    """Check the profile lock uses its own file, apart from the dream lock."""
    lock = dream.filter.profile_lock(tmp_path, NOW)
    with lock:
        assert lock.path == tmp_path / dream.filter.PROFILE_DIR / "lock"
        assert lock.path.exists()
        assert not (guards.dream_root(tmp_path) / "lock").exists()
        with guards.Lock(tmp_path, NOW):       # the dream lock is a different file
            pass
    assert not lock.path.exists()


def test_a_refused_lock_can_be_tried_again_once_the_holder_is_gone(tmp_path, child):
    """Check a refused lock can be tried again once its holder is gone."""
    write_lock(tmp_path, {"pid": child.pid, "token": child.token, "started": NOW.isoformat()})
    lock = guards.Lock(tmp_path, NOW)
    with pytest.raises(guards.Refused):
        lock.__enter__()
    write_lock(tmp_path, {"pid": 999999, "token": "gone"})
    with lock:
        assert pidlock.read(lock.path)["pid"] == os.getpid()
    assert not lock.path.exists()
