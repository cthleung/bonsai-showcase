"""Check index/server.py's lock and starts.

The lock is never held while a server loads, a lock left by a dead run is cleared by its pid (not
its age), a run that arrives during another's start waits on it instead of killing it, and a
server tied to a process dies with it on Windows.
"""
import dataclasses
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from common import pidlock
from index import procs, server

FAKE = Path(__file__).with_name("fake_llama_server.py")
REPO = Path(__file__).resolve().parents[2]


def quiet_log(*arguments, **options):
    """Ignore a log line."""


def _free_port() -> int:
    """Return a port nothing is listening on."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.fixture
def server_settings(index_settings):
    """Return Settings that run the fake llama-server on free ports, and stop its servers after."""
    model = index_settings.state / "fake-embed.gguf"
    model.write_bytes(b"x")
    fixed_settings = dataclasses.replace(index_settings, llama_server=FAKE, embed_model=model,
                                         embed_port=_free_port(), rerank_port=_free_port())
    fixed_settings.index_dir.mkdir(parents=True, exist_ok=True)
    yield fixed_settings
    for role in ("embed", "rerank"):
        server.stop(fixed_settings, role)


def _lock(server_settings) -> Path:
    """Return the path of the servers.json lock file."""
    return server_settings.index_dir / "servers.lock"


def _dead_pid() -> tuple[int, str]:
    """Return the pid and start token of a process that has already exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    token = procs.start_token(process.pid) or "gone"
    process.wait()
    return process.pid, token


def test_a_lock_left_by_a_dead_run_is_cleared_at_once(server_settings, monkeypatch):
    """Check that a lock left by a dead run is cleared at once."""
    pid, token = _dead_pid()
    _lock(server_settings).write_text(json.dumps({"pid": pid, "token": token}), encoding="utf-8")
    monkeypatch.setattr(server, "LOCK_WAIT", 2.0)
    started = time.time()
    with server._Lock(server_settings):
        this_process = procs.identify_this_process()
        assert pidlock.read(_lock(server_settings)) == {"pid": this_process[0],
                                                        "token": this_process[1]}
    assert time.time() - started < 1.5 and not _lock(server_settings).exists()


def test_a_lock_held_by_a_live_run_is_waited_on_however_old(server_settings, monkeypatch):
    """Check that a lock held by a live run is waited on however old."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        for _ in range(50):
            if procs.start_token(other.pid):
                break
            time.sleep(0.1)
        holder = {"pid": other.pid, "token": procs.start_token(other.pid)}
        _lock(server_settings).write_text(json.dumps(holder), encoding="utf-8")
        old = time.time() - 10_000
        os.utime(_lock(server_settings), (old, old))
        monkeypatch.setattr(server, "LOCK_WAIT", 1.0)
        with pytest.raises(server.ServerError):
            with server._Lock(server_settings):
                pass
        assert _lock(server_settings).exists()          # never removed from under a live holder
    finally:
        other.kill()


def test_a_run_never_removes_a_lock_that_isnt_its_own(server_settings):
    """Check that a run never removes a lock that isn't its own."""
    lock = server._Lock(server_settings)
    with lock:
        _lock(server_settings).write_text('{"pid": 1, "token": "someone else"}', encoding="utf-8")
    assert pidlock.read(_lock(server_settings)) == {"pid": 1, "token": "someone else"}


def test_the_lock_is_free_while_a_server_loads_and_a_second_run_waits_on_it(server_settings,
                                                                            monkeypatch):
    """Check that the lock is free while a server loads and a second run waits on it."""
    monkeypatch.setenv("FAKE_LLAMA_MODE", "hang")
    outcome = {}
    thread = threading.Thread(target=lambda: outcome.update(
        ok=server.start(server_settings, "embed", wait=4, log=quiet_log, keep=False)))
    thread.start()
    deadline = time.time() + 5
    while time.time() < deadline and not server_settings.servers_file.exists():
        time.sleep(0.05)
    time.sleep(0.5)
    entry = json.loads(server_settings.servers_file.read_text(encoding="utf-8"))["embed"]
    assert entry["starting"] is True
    # Nobody holds the lock during the wait.
    assert not _lock(server_settings).exists()
    other, user = None, None
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        user = [other.pid, procs.start_token(other.pid)]
        started = time.time()
        assert server.start(server_settings, "embed", wait=1, log=quiet_log, user=user,
                            keep=False) is False
        assert time.time() - started < 3
        # The joiner gave up, it didn't kill the start.
        assert procs.alive(entry["pid"], entry["token"])
        thread.join(10)
        assert outcome["ok"] is False and not procs.alive(entry["pid"], entry["token"])
        assert "embed" not in json.loads(server_settings.servers_file.read_text(encoding="utf-8"))
    finally:
        other.kill()


def test_a_server_that_comes_up_is_no_longer_marked_starting(server_settings):
    """Check that a server that comes up is no longer marked as starting."""
    assert server.start(server_settings, "embed", wait=20, log=quiet_log, keep=False,
                        user=procs.identify_this_process())
    entry = json.loads(server_settings.servers_file.read_text(encoding="utf-8"))["embed"]
    assert "starting" not in entry
    assert server.release(server_settings, "embed", procs.identify_this_process())


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_a_tied_server_dies_when_its_process_is_killed_outright(server_settings):
    """Check that a tied server dies with the child process that started it.

    The child starts a hanging server with tie=True and is then killed. The next run must find the
    lock free.
    """
    script = textwrap.dedent(f"""
        import dataclasses, os, sys, time
        sys.path.insert(0, {str(REPO)!r})
        os.environ["FAKE_LLAMA_MODE"] = "hang"
        from pathlib import Path
        from index import server
        from index.settings import Settings
        s = Settings(vault=Path({str(server_settings.vault)!r}),
                     state=Path({str(server_settings.state)!r}),
                     llama_server=Path({str(FAKE)!r}),
                     embed_model=Path({str(server_settings.embed_model)!r}),
                     rerank_model=None, embed_port={server_settings.embed_port},
                     rerank_port={server_settings.rerank_port})
        server.start(s, "embed", wait=60, log=lambda *a: None, keep=False, tie=True)
    """)
    child = subprocess.Popen([sys.executable, "-c", script])
    try:
        deadline = time.time() + 15
        entry = None
        while time.time() < deadline:
            entry = _read_entry(server_settings)
            if entry and procs.alive(entry["pid"], entry["token"]):
                break
            time.sleep(0.1)
        assert entry and procs.alive(entry["pid"], entry["token"])
        time.sleep(0.5)
        child.kill()
        child.wait(10)
        deadline = time.time() + 10
        while time.time() < deadline and procs.alive(entry["pid"], entry["token"]):
            time.sleep(0.1)
        assert not procs.alive(entry["pid"], entry["token"])
        assert not _lock(server_settings).exists()
        with server._Lock(server_settings):
            pass
    finally:
        if child.poll() is None:
            child.kill()
        if entry:
            procs.kill(entry["pid"], entry["token"])


def test_tie_to_me_is_a_no_op_off_windows(monkeypatch):
    """Check that tie_to_me does nothing off Windows."""
    monkeypatch.setattr(sys, "platform", "darwin")
    assert procs.tie_to_me(os.getpid()) is False


def test_a_lock_token_with_spaces_is_read_whole(server_settings, monkeypatch):
    """On macOS the start token is `ps -o lstart=` output, with spaces in it."""
    mac = "Thu Nov 20 01:06:45 2026"
    monkeypatch.setattr(procs, "alive", lambda pid, token: pid == 4242 and token == mac)
    _lock(server_settings).write_text(json.dumps({"pid": 4242, "token": mac}), encoding="utf-8")
    assert pidlock.held(_lock(server_settings)) is True
    _lock(server_settings).write_text(json.dumps({"pid": 4243, "token": mac}), encoding="utf-8")
    assert pidlock.held(_lock(server_settings)) is False


def _child_start(server_settings, tie: bool, untie_after: bool = False) -> subprocess.Popen:
    """Start a child process that starts an embed server with the given tie, and return it.

    The server hangs unless untie_after is set, in which case it comes up healthy and the child
    unties it.
    """
    script = textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {str(REPO)!r})
        os.environ["FAKE_LLAMA_MODE"] = "hang"
        from pathlib import Path
        from index import procs, server
        from index.settings import Settings
        s = Settings(vault=Path({str(server_settings.vault)!r}),
                     state=Path({str(server_settings.state)!r}),
                     llama_server=Path({str(FAKE)!r}),
                     embed_model=Path({str(server_settings.embed_model)!r}),
                     rerank_model=None, embed_port={server_settings.embed_port},
                     rerank_port={server_settings.rerank_port})
        if {untie_after!r}:
            os.environ["FAKE_LLAMA_MODE"] = ""
            server.start(s, "embed", wait=20, log=lambda *a: None, keep=False, tie=True)
            procs.untie()
        else:
            server.start(s, "embed", wait=60, log=lambda *a: None, keep=False, tie={tie!r})
    """)
    return subprocess.Popen([sys.executable, "-c", script])


def _read_entry(server_settings):
    """Return the embed entry in servers.json, or None when the file is missing or unreadable."""
    try:
        servers = json.loads(server_settings.servers_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return servers.get("embed")


def _wait_entry(server_settings, timeout=15) -> dict:
    """Wait for a live server entry in servers.json, and return it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        entry = _read_entry(server_settings)
        if entry and procs.alive(entry["pid"], entry["token"]):
            return entry
        time.sleep(0.1)
    raise AssertionError("no server entry")


def test_a_start_left_by_a_killed_run_is_replaced_not_waited_on(server_settings):
    """Check that a start left by a killed run is replaced not waited on."""
    child = _child_start(server_settings, tie=False)
    old = None
    try:
        old = _wait_entry(server_settings)
        assert old["starting"] is True
        child.kill()
        child.wait(10)
        # Untied: the stand-in outlived its starter.
        assert procs.alive(old["pid"], old["token"])
        started = time.time()
        assert server.start(server_settings, "embed", wait=20, log=quiet_log, keep=False,
                            user=procs.identify_this_process())
        assert time.time() - started < 15
        assert not procs.alive(old["pid"], old["token"])     # replaced, not joined
        assert server.release(server_settings, "embed", procs.identify_this_process())
    finally:
        if child.poll() is None:
            child.kill()
        if old:
            procs.kill(old["pid"], old["token"])


def test_a_joiner_whose_start_dies_tries_once_on_its_own(server_settings, monkeypatch):
    """Check that a joiner whose start dies tries once on its own."""
    monkeypatch.setenv("FAKE_LLAMA_MODE", "hang")
    first = threading.Thread(target=lambda: server.start(server_settings, "embed", wait=2,
                                                         log=quiet_log, keep=False))
    first.start()
    entry = _wait_entry(server_settings)
    # The second try gets a healthy stand-in.
    monkeypatch.delenv("FAKE_LLAMA_MODE")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        user = [other.pid, procs.start_token(other.pid)]
        assert server.start(server_settings, "embed", wait=15, log=quiet_log, keep=False, user=user)
        first.join(10)
        now = _wait_entry(server_settings)
        assert now["pid"] != entry["pid"] and "starting" not in now
    finally:
        other.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_an_untied_server_outlives_a_clean_exit(server_settings):
    """Check that an untied server outlives a clean exit."""
    child = _child_start(server_settings, tie=True, untie_after=True)
    entry = None
    try:
        child.wait(30)
        entry = json.loads(server_settings.servers_file.read_text(encoding="utf-8")).get("embed")
        assert entry and procs.alive(entry["pid"], entry["token"])
    finally:
        if entry:
            procs.kill(entry["pid"], entry["token"])
