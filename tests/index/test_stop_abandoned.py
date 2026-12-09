"""index.server.stop_abandoned: the servers a killed run left with nobody using them.

A gateway killed on the Mac has no job object to take its servers along, so the next gateway
stops them as it starts. No real process is started or stopped: procs.alive and procs.kill are
fakes.
"""
from __future__ import annotations

import time

import pytest

from index import server
from tests.index.test_release_dead import read_servers_file, write_servers_file

DEAD_RUN, LIVE_RUN = [111, "dead"], [222, "live"]


@pytest.fixture
def killed(monkeypatch) -> list[int]:
    """Count pids 10, 20 and the live run as running, and record every kill."""
    running = {(10, "e"), (20, "r"), tuple(LIVE_RUN)}
    kills = []
    monkeypatch.setattr(server.procs, "alive", lambda pid, token: (pid, token) in running)
    monkeypatch.setattr(server.procs, "kill", lambda pid, token: kills.append(pid) or True)
    return kills


def test_stops_an_auto_stop_server_nobody_uses(index_settings, killed):
    """Check that it stops an auto-stop server nobody uses."""
    write_servers_file(index_settings, {
        "embed": {"pid": 10, "token": "e", "auto_stop": True, "users": [DEAD_RUN]},
        "rerank": {"pid": 20, "token": "r", "auto_stop": True, "users": []},
    })
    assert server.stop_abandoned(index_settings) == ["embed", "rerank"]
    assert killed == [10, 20] and read_servers_file(index_settings) == {}


def test_keeps_a_serve_server_and_one_a_live_run_uses(index_settings, killed):
    """Check that it keeps a serve server and one a live run uses."""
    write_servers_file(index_settings, {
        # `index serve`
        "embed": {"pid": 10, "token": "e", "auto_stop": False, "users": []},
        "rerank": {"pid": 20, "token": "r", "auto_stop": True, "users": [DEAD_RUN, LIVE_RUN]},
    })
    assert server.stop_abandoned(index_settings) == []
    assert killed == []
    assert read_servers_file(index_settings)["rerank"]["users"] == [LIVE_RUN]
    assert read_servers_file(index_settings)["embed"]["auto_stop"] is False


def test_keeps_a_start_still_under_way(index_settings, killed):
    """Check that it keeps a start that is still under way."""
    write_servers_file(index_settings, {"embed": {
        "pid": 10, "token": "e", "auto_stop": True, "users": [], "starting": True,
        "starter": LIVE_RUN, "until": time.time() + 60}})
    assert server.stop_abandoned(index_settings) == [] and killed == []
    assert "embed" in read_servers_file(index_settings)


def test_stops_a_start_whose_starter_died(index_settings, killed):
    """Check that it stops a start whose starter died."""
    write_servers_file(index_settings, {"embed": {
        "pid": 10, "token": "e", "auto_stop": True, "users": [], "starting": True,
        "starter": DEAD_RUN, "until": time.time() + 60}})
    assert server.stop_abandoned(index_settings) == ["embed"] and killed == [10]


def test_drops_entries_whose_server_is_gone(index_settings, killed):
    """Check that it drops the entries whose server is gone."""
    write_servers_file(index_settings,
            {"embed": {"pid": 30, "token": "gone", "auto_stop": False, "users": []}})
    assert server.stop_abandoned(index_settings) == [] and killed == []
    assert read_servers_file(index_settings) == {}


def test_no_servers_file_means_nothing_to_do(index_settings, killed):
    """Check that a missing servers file means there is nothing to do."""
    assert server.stop_abandoned(index_settings) == []
    assert not index_settings.servers_file.exists()
    assert not (index_settings.index_dir / "servers.lock").exists()


def test_an_unchanged_file_is_left_as_it_was(index_settings, killed):
    """Check that an unchanged file is left as it was."""
    write_servers_file(index_settings, {
        "embed": {"pid": 10, "token": "e", "auto_stop": False, "users": []}})
    written = index_settings.servers_file.stat().st_mtime_ns
    time.sleep(0.02)
    assert server.stop_abandoned(index_settings) == []
    assert index_settings.servers_file.stat().st_mtime_ns == written
