"""Check the dream lock's backstop for a hung run (dream/guards.Lock with `max_age`).

A dream run started by hand that hangs used to keep the lock until someone killed it, so every
daily update skipped. The night and the update now stop a
live holder older than BONSAI_LOCK_MAX_HOURS, by pid and start token, and take over. procs.alive
and procs.kill are fakes here: nothing real is stopped.
"""
from __future__ import annotations

import datetime
import json
import os
import time
import types

import pytest

from common import config, pidlock
from dream import guards, night
from tests.common.test_pidlock_backstop import HUNG, fake_procs  # noqa: F401  (a fixture)
from tests.dream.test_night import answer

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
LIMIT = 12 * 3600


def write_lock(state, holder: dict, hours_old: float):
    """Write dream/lock naming `holder`, and make the file that many hours old."""
    path = guards.dream_root(state) / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(holder), encoding="utf-8")
    old = time.time() - hours_old * 3600
    os.utime(path, (old, old))
    return path


def test_a_hung_run_past_the_limit_is_stopped_and_taken_over(tmp_path, fake_procs):
    """Check a lock held past the limit gets its holder stopped and the new run takes over."""
    path, lines = write_lock(tmp_path, HUNG, hours_old=13), []
    with guards.Lock(tmp_path, NOW, max_age=LIMIT, say=lines.append):
        assert pidlock.read(path)["pid"] == os.getpid()
    assert fake_procs.killed == [4242]
    assert any("STOPPING pid 4242" in line and "12 hour limit" in line for line in lines)


def test_a_run_under_the_limit_is_left_alone(tmp_path, fake_procs):
    """Check a lock held under the limit is refused and nothing is killed."""
    write_lock(tmp_path, HUNG, hours_old=11)
    with pytest.raises(guards.Refused):
        with guards.Lock(tmp_path, NOW, max_age=LIMIT):
            pass
    assert fake_procs.killed == []


def test_without_a_limit_a_live_run_is_never_stopped(tmp_path, fake_procs):
    """Check a live run is never stopped when no limit is set, however old its lock is."""
    write_lock(tmp_path, HUNG, hours_old=30 * 24)
    with pytest.raises(guards.Refused):
        with guards.Lock(tmp_path, NOW):
            pass
    assert fake_procs.killed == []


def test_a_lock_from_the_older_code_is_never_stopped(tmp_path, fake_procs, monkeypatch):
    """Kill nothing for a file with no start token: it can't prove which process it names."""
    write_lock(tmp_path, {"pid": HUNG["pid"], "started": NOW.isoformat()}, hours_old=2)
    monkeypatch.setattr(pidlock.procs, "start_token", lambda pid: "running")
    with pytest.raises(guards.Refused):
        with guards.Lock(tmp_path, NOW, max_age=60):
            pass
    assert fake_procs.killed == []


def test_the_limit_comes_from_the_settings():
    """Check lock_max_age reads the settings' hours and falls back to the default."""
    settings = types.SimpleNamespace(lock_max_hours=2.0)
    assert guards.lock_max_age(settings) == 2 * 3600
    assert guards.lock_max_age(types.SimpleNamespace()) == config.DEFAULT_LOCK_MAX_HOURS * 3600


def test_the_nights_dream_stops_a_hung_run_and_goes_ahead(settings, fake, fake_procs):
    """Check the night stops a hung run past the limit, then goes ahead and finishes."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    write_lock(settings.state, HUNG, hours_old=13)
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    assert fake_procs.killed == [4242]
    log_text = (guards.dream_root(settings.state) / "night.log").read_text(encoding="utf-8")
    assert "STOPPING pid 4242" in log_text


def test_the_nights_dream_still_waits_for_a_run_under_the_limit(settings, fake, fake_procs):
    """Check the night is refused, and calls no model, while a live run holds the lock."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    write_lock(settings.state, HUNG, hours_old=11)
    claude = fake(answer())
    assert night.run(settings, runner=claude, now=NOW) == 2 and claude.calls == []
    assert fake_procs.killed == []
