"""Check a dream lock written by the new code is still respected by older code.

While two checkouts run different code, the older `guards.Lock` reads `started` from the file and
treats a file without it as stale, so it takes over a live new-format lock. So the dream lock keeps
writing `started` beside pidlock's own fields.
"""
from __future__ import annotations

import datetime
import json
import os

from common import pidlock
import dream.filter
from dream import guards
from index import procs

NOW = datetime.datetime(2026, 11, 22, 3, 30, 0)
OLD_STALE_HOURS = 6


def never_unlink(path) -> bool:
    """Stand in for a delete that Windows keeps refusing."""
    return False


def old_code_calls_it_stale(path, now: datetime.datetime) -> bool:
    """Judge a lock file the way `guards.Lock._stale` did before the lock moved to pidlock.

    The body is that method, copied from main at 961f838. `procs.start_token` stands in for its
    `_pid_alive`, which asked the same question.
    """
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        started = datetime.datetime.fromisoformat(info["started"])
        pid = int(info["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return True
    if now - started > datetime.timedelta(hours=OLD_STALE_HOURS):
        return True
    return procs.start_token(pid) is None


def test_the_old_code_respects_a_lock_the_new_code_holds(tmp_path):
    """Check the old stale check leaves a lock the new code holds alone, even hours later."""
    with guards.Lock(tmp_path, NOW) as lock:
        assert not old_code_calls_it_stale(lock.path, NOW)
        assert not old_code_calls_it_stale(lock.path, NOW + datetime.timedelta(hours=5))


def test_the_old_code_respects_a_held_profile_lock_too(tmp_path):
    """Check the old stale check also leaves the filter's profile lock alone."""
    with dream.filter.profile_lock(tmp_path, NOW) as lock:
        assert not old_code_calls_it_stale(lock.path, NOW)


def test_the_lock_file_carries_started_beside_the_pid_and_token(tmp_path):
    """Check the lock file keeps writing started beside the pid and the token."""
    pid, token = procs.identify_this_process()
    with guards.Lock(tmp_path, NOW) as lock:
        written = json.loads(lock.path.read_text(encoding="utf-8"))
    assert written["started"] == NOW.isoformat(timespec="seconds")
    assert (written["pid"], written["token"]) == (pid, token)
    assert "since" in written


def test_other_locks_get_no_started_key(tmp_path):
    """Check a lock that isn't the dream's gets no started key."""
    path = tmp_path / "capture.lock"
    with pidlock.pid_lock(path) as got:
        assert got
        assert set(json.loads(path.read_text(encoding="utf-8"))) == {"pid", "token", "since"}


def test_a_dream_lock_that_cant_be_deleted_is_still_marked_released(tmp_path, monkeypatch):
    """Check a lock file that can't be deleted is marked released, and a later run clears it."""
    monkeypatch.setattr(pidlock, "_unlink", never_unlink)
    with guards.Lock(tmp_path, NOW) as lock:
        pass
    assert pidlock.read(lock.path) == {"pid": os.getpid(), "token": pidlock.RELEASED}
    monkeypatch.undo()
    with guards.Lock(tmp_path, NOW):
        pass
    assert not lock.path.exists()
