"""A release that can't delete its own lock file marks it released (common/pidlock.py).

Windows refuses to delete a file another process has open, so a release under constant reads used
to leave a lock that named a live process. Real child processes stand in for the reader and for the
next taker. Temp folders only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from common import pidlock
from index import procs

REPO = Path(__file__).resolve().parents[2]

HOLD_OPEN = textwrap.dedent("""
    import sys, time
    with open(sys.argv[1], encoding="utf-8") as handle:
        print("open", flush=True)
        time.sleep(60)
""")

TAKE_ONCE = textwrap.dedent("""
    import sys
    sys.path.insert(0, sys.argv[1])
    from common import pidlock
    with pidlock.pid_lock(sys.argv[2]) as got:
        print("got" if got else "refused", flush=True)
""")


def my_holder() -> dict:
    """Return the holder this process writes into a lock file."""
    pid, token = procs.identify_this_process()
    return {"pid": pid, "token": token}


def never_unlink(path) -> bool:
    """Stand in for a delete that Windows keeps refusing."""
    return False


def take_from_another_process(path: Path) -> str:
    """Try the lock once from a fresh process, and return "got" or "refused"."""
    done = subprocess.run([sys.executable, "-I", "-c", TAKE_ONCE, str(REPO), str(path)],
                          capture_output=True, text=True, timeout=60)
    return done.stdout.strip()


def test_a_release_that_cant_delete_its_file_marks_it_released(tmp_path, monkeypatch):
    """Check a release that can't delete its file marks the file released and logs it."""
    path, lines = tmp_path / "x.lock", []
    monkeypatch.setattr(pidlock, "_unlink", never_unlink)
    with pidlock.pid_lock(path, log=lines.append) as got:
        assert got
    assert pidlock.read(path) == {"pid": os.getpid(), "token": pidlock.RELEASED}
    assert not pidlock.held(path)
    assert any("couldn't remove x.lock on the way out" in line and "marked released" in line
               for line in lines)


def test_another_process_takes_a_released_lock_at_once(tmp_path, monkeypatch):
    """Check another process takes a released lock at once."""
    path = tmp_path / "x.lock"
    monkeypatch.setattr(pidlock, "_unlink", never_unlink)
    with pidlock.pid_lock(path) as got:
        assert got
    monkeypatch.undo()
    assert take_from_another_process(path) == "got"
    assert not path.exists()


def test_this_process_takes_its_own_released_lock_back(tmp_path, monkeypatch):
    """Check this process takes its own released lock back."""
    path = tmp_path / "x.lock"
    monkeypatch.setattr(pidlock, "_unlink", never_unlink)
    with pidlock.pid_lock(path) as got:
        assert got
    monkeypatch.undo()
    with pidlock.pid_lock(path) as again:
        assert again
        assert pidlock.read(path) == my_holder()
    assert not path.exists()


def test_a_released_lock_is_free_however_new_it_is_and_whatever_limit_applies(tmp_path):
    """Check a released lock is free however new it is, and whatever limit applies."""
    path = tmp_path / "x.lock"
    path.write_text(json.dumps({"pid": os.getpid(), "token": pidlock.RELEASED}), encoding="utf-8")
    with pidlock.pid_lock(path, max_age=12 * 3600) as got:
        assert got
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to delete an open file")
def test_a_reader_holding_the_file_open_no_longer_leaves_a_held_lock(tmp_path):
    """Check a reader holding the lock file open no longer leaves a held lock behind.

    The reader keeps the file open from another process while its holder lets go.
    """
    path, lines = tmp_path / "x.lock", []
    reader = None
    try:
        with pidlock.pid_lock(path, log=lines.append) as got:
            assert got
            reader = subprocess.Popen([sys.executable, "-I", "-c", HOLD_OPEN, str(path)],
                                      stdout=subprocess.PIPE, text=True)
            assert reader.stdout.readline().strip() == "open"
        assert any("marked released" in line for line in lines), lines
        assert pidlock.read(path) == {"pid": os.getpid(), "token": pidlock.RELEASED}
        assert not pidlock.held(path)
    finally:
        if reader is not None:
            reader.kill()
            reader.wait(10)
    assert take_from_another_process(path) == "got"
    assert not path.exists()


def test_the_marker_never_replaces_a_lock_that_names_someone_else(tmp_path):
    """Check the released marker never replaces a lock that names someone else."""
    path = tmp_path / "x.lock"
    theirs = json.dumps({"pid": 4242, "token": "another run"})
    path.write_text(theirs, encoding="utf-8")
    assert pidlock._mark_released(path, my_holder()) is False
    assert path.read_text(encoding="utf-8") == theirs


def test_the_marker_never_creates_a_file(tmp_path):
    """Check the released marker never creates a file."""
    path = tmp_path / "x.lock"
    assert pidlock._mark_released(path, my_holder()) is False
    assert not path.exists()


def test_the_marker_leaves_no_old_text_behind_it(tmp_path):
    """Check the released marker leaves no old text behind it."""
    path = tmp_path / "x.lock"
    path.write_text(json.dumps({**my_holder(), "since": "2026-11-21 03:30:00"}), encoding="utf-8")
    assert pidlock._mark_released(path, my_holder()) is True
    assert json.loads(path.read_text(encoding="utf-8")) == {"pid": os.getpid(),
                                                            "token": pidlock.RELEASED}


def test_a_release_that_can_mark_nothing_still_says_so(tmp_path, monkeypatch):
    """Check a release that can neither delete nor mark the file still says it will take it back."""
    path, lines = tmp_path / "x.lock", []
    monkeypatch.setattr(pidlock, "_unlink", never_unlink)
    monkeypatch.setattr(pidlock, "_mark_released", lambda path, mine: False)
    with pidlock.pid_lock(path, log=lines.append) as got:
        assert got
    assert pidlock.read(path) == my_holder()
    assert any("this process takes it back next time" in line for line in lines)


def test_a_healthy_release_still_removes_the_file(tmp_path):
    """Check a normal release still removes the file, without waiting."""
    path = tmp_path / "x.lock"
    started = time.time()
    with pidlock.pid_lock(path) as got:
        assert got
    assert not path.exists()
    assert time.time() - started < 5
