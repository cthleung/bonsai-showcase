"""Check index.server.release_dead, which clears the servers a killed run left behind.

No real process is started or stopped: procs.alive and procs.kill are fakes.
"""
from __future__ import annotations

import json

import pytest

from index import server


def write_servers_file(index_settings, server_entries):
    """Write the servers.json entries the test wants into the index folder."""
    index_settings.index_dir.mkdir(parents=True, exist_ok=True)
    index_settings.servers_file.write_text(json.dumps(server_entries), encoding="utf-8")


def read_servers_file(index_settings) -> dict:
    """Return the entries still in servers.json."""
    return json.loads(index_settings.servers_file.read_text(encoding="utf-8"))


def test_stops_only_auto_stop_servers_the_dead_run_used(index_settings, monkeypatch):
    """Check that it stops only the auto-stop servers the dead run used."""
    dead, live = [111, "dead"], [222, "live"]
    alive = {(10, "e"), (20, "r"), (222, "live")}
    killed = []
    monkeypatch.setattr(server.procs, "alive", lambda pid, token: (pid, token) in alive)
    monkeypatch.setattr(server.procs, "kill", lambda pid, token: killed.append(pid) or True)
    write_servers_file(index_settings, {
        "embed": {"pid": 10, "token": "e", "auto_stop": True, "users": [dead]},
        "rerank": {"pid": 20, "token": "r", "auto_stop": True, "users": [dead, live]},
    })
    assert server.release_dead(index_settings, dead) == ["embed"]
    assert killed == [10]
    assert list(read_servers_file(index_settings)) == ["rerank"]
    # The second server is still in use, so it stays.
    assert read_servers_file(index_settings)["rerank"]["users"] == [live]


def test_leaves_a_serve_server_and_other_runs_servers(index_settings, monkeypatch):
    """Check that it leaves a serve server and other runs' servers alone."""
    dead = [111, "dead"]
    monkeypatch.setattr(server.procs, "alive", lambda pid, token: pid in (10, 20))
    monkeypatch.setattr(server.procs, "kill", lambda pid, token: pytest.fail("nothing to stop"))
    write_servers_file(index_settings, {
        # From `index serve`.
        "embed": {"pid": 10, "token": "e", "auto_stop": False, "users": [dead]},
        # Not the dead run's.
        "rerank": {"pid": 20, "token": "r", "auto_stop": True, "users": [[333, "x"]]},
    })
    assert server.release_dead(index_settings, dead) == []
    assert set(read_servers_file(index_settings)) == {"embed", "rerank"}


def test_drops_entries_whose_server_is_gone(index_settings, monkeypatch):
    """Check that it drops the entries whose server is gone."""
    monkeypatch.setattr(server.procs, "alive", lambda pid, token: False)
    monkeypatch.setattr(server.procs, "kill", lambda pid, token: pytest.fail("nothing to stop"))
    write_servers_file(index_settings,
            {"embed": {"pid": 10, "token": "e", "auto_stop": True, "users": [[111, "dead"]]}})
    assert server.release_dead(index_settings, [111, "dead"]) == []
    assert read_servers_file(index_settings) == {}
