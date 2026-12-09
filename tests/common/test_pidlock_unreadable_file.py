"""A lock file that isn't UTF-8 counts as a holder still writing it, then as nobody's.

`pidlock.read` only caught OSError, so bytes that don't decode raised UnicodeDecodeError out of
every attempt to take the lock, for good. Temp folders only.
"""
from __future__ import annotations

import datetime
import os
import time

import pytest

from common import pidlock
from dream import guards

NOT_UTF8 = b"\xff\xfe\x00{"
NOW = datetime.datetime(2026, 11, 22, 3, 30, 0)


def write_bytes(path, age: float = 0.0):
    """Write bytes no UTF-8 reader accepts, and make the file `age` seconds old."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(NOT_UTF8)
    if age:
        old = time.time() - age
        os.utime(path, (old, old))
    return path


def test_a_file_that_isnt_utf8_reads_as_an_unreadable_holder(tmp_path):
    """Check a file that isn't UTF-8 reads as an unreadable holder, and counts as held."""
    path = write_bytes(tmp_path / "x.lock")
    assert pidlock.read(path) == {}
    assert pidlock.held(path)


def test_it_is_held_for_the_grace_and_then_taken(tmp_path):
    """Check the lock is held during the grace, then taken once the file is older."""
    path = write_bytes(tmp_path / "x.lock")
    with pidlock.pid_lock(path) as got:
        assert not got
    assert path.read_bytes() == NOT_UTF8
    write_bytes(path, age=pidlock.EMPTY_GRACE + 5)
    with pidlock.pid_lock(path) as got:
        assert got
        assert pidlock.read(path)["pid"] == os.getpid()
    assert not path.exists()


def test_the_dream_lock_refuses_then_takes_it_the_same_way(tmp_path):
    """Check the dream's lock refuses an unreadable file, then takes it the same way."""
    path = write_bytes(guards.dream_root(tmp_path) / "lock")
    with pytest.raises(guards.Refused):
        with guards.Lock(tmp_path, NOW):
            pass
    write_bytes(path, age=pidlock.EMPTY_GRACE + 5)
    with guards.Lock(tmp_path, NOW):
        pass
    assert not path.exists()
