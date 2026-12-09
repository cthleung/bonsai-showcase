"""Check the llama-server bookkeeping against a small stand-in server (fake_llama_server.py).

No GPU or real llama-server is needed.
"""
import dataclasses
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from index import procs, server

FAKE = Path(__file__).with_name("fake_llama_server.py")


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
    yield fixed_settings
    for role in ("embed", "rerank"):        # never leave a stand-in running
        server.stop(fixed_settings, role)


def _entry(server_settings, role="embed"):
    """Return the servers.json entry for a role, or None."""
    return json.loads(server_settings.servers_file.read_text(encoding="utf-8")).get(role)


def _other_user():
    """Start a live process that isn't this one, to stand in for a second run."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    for _ in range(50):
        if procs.start_token(process.pid):
            break
        time.sleep(0.1)
    return process, [process.pid, procs.start_token(process.pid)]


def test_servers_stop_their_own_server_when_the_run_ends(server_settings):
    """Check that servers stop their own server when the run ends."""
    options = server.StartOptions(keep=False, log=lambda message: None)
    with server.Servers(server_settings, ["embed"], options) as servers:
        assert servers.up["embed"]
        entry = _entry(server_settings)
        assert entry["auto_stop"] and procs.alive(entry["pid"], entry["token"])
    assert _entry(server_settings) is None and not procs.alive(entry["pid"], entry["token"])
    assert not server.healthy(server_settings.embed_url)


def test_a_second_run_joins_and_the_last_one_out_stops_it(server_settings):
    """Check that a second run joins and the last one out stops it."""
    other, user = _other_user()
    try:
        assert server.start(server_settings, "embed", user=user, keep=False,
                            log=lambda message: None)
        first = _entry(server_settings)
        options = server.StartOptions(keep=False, log=lambda message: None)
        with server.Servers(server_settings, ["embed"], options):
            entry = _entry(server_settings)
            # Joined, not replaced.
            assert entry["pid"] == first["pid"] and len(entry["users"]) == 2
        # The other run still has it.
        assert procs.alive(first["pid"], first["token"])
        assert server.release(server_settings, "embed", user)
        assert not procs.alive(first["pid"], first["token"])
    finally:
        other.kill()


def test_keep_and_serve_leave_it_running(server_settings):
    """Check that keep and serve leave the server running."""
    options = server.StartOptions(keep=True, log=lambda message: None)
    with server.Servers(server_settings, ["embed"], options):
        pass
    entry = _entry(server_settings)
    assert entry and not entry["auto_stop"] and procs.alive(entry["pid"], entry["token"])
    # The probe sees a live listener, so a True later means something.
    assert not _nothing_listens(server_settings.embed_port)
    assert server.stop(server_settings, "embed") and not procs.alive(entry["pid"], entry["token"])


def test_a_server_that_never_gets_healthy_is_killed_and_forgotten(server_settings, monkeypatch):
    """Check that a server that never gets healthy is killed and forgotten."""
    monkeypatch.setenv("FAKE_LLAMA_MODE", "hang")
    logs = []
    assert not server.start(server_settings, "embed", wait=2, log=logs.append)
    assert _entry(server_settings) is None and any("not up after" in message for message in logs)
    time.sleep(0.5)
    # The port is free again: the process is gone.
    assert _nothing_listens(server_settings.embed_port)


def _nothing_listens(port: int) -> bool:
    """Return True when no process is listening on the port, checked two ways.

    The health checks leave connections in TIME_WAIT on the server's port, and macOS refuses a
    plain bind over those for 30 s, so on macOS and Linux the bind sets SO_REUSEADDR,
    which gets past TIME_WAIT but still fails while a listener is up. On Windows SO_REUSEADDR
    would let the bind take a port that's still being listened on, and a plain bind already gets
    past TIME_WAIT there, so it's left off.
    """
    with socket.socket() as probe:
        if sys.platform != "win32":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def test_a_server_that_exits_early_is_forgotten(server_settings, monkeypatch):
    """Check that a server that exits early is forgotten."""
    monkeypatch.setenv("FAKE_LLAMA_MODE", "exit")
    logs = []
    assert not server.start(server_settings, "embed", wait=10, log=logs.append)
    assert _entry(server_settings) is None and any("exited" in message for message in logs)


def test_a_start_that_fails_after_the_launch_stops_its_server(server_settings, monkeypatch):
    """Check a failed save of the new entry, under the lock, stops the server and leaves no entry.

    The lock is held from the launch until the entry is saved, so a KeyboardInterrupt there has
    to stop the server the run just launched, or nothing would ever stop it.
    """
    launched = {}
    real_write = server._write

    def write_then_fail(index_settings, entries):
        """Save normally, except for the new starting entry, which fails like Ctrl+C."""
        entry = entries.get("embed") or {}
        if entry.get("starting"):
            launched.update(entry)
            raise KeyboardInterrupt
        real_write(index_settings, entries)

    monkeypatch.setattr(server, "_write", write_then_fail)
    with pytest.raises(KeyboardInterrupt):
        server.start(server_settings, "embed", wait=10, log=lambda message: None)
    monkeypatch.setattr(server, "_write", real_write)
    assert launched and not procs.alive(launched["pid"], launched["token"])
    saved = server_settings.servers_file.exists() and _entry(server_settings)
    assert not saved


def test_a_reused_pid_is_never_killed(server_settings):
    """Check that a reused pid is never killed."""
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        time.sleep(0.3)
        server_settings.index_dir.mkdir(parents=True, exist_ok=True)
        entry = {"pid": victim.pid, "token": "not its start time", "users": [], "auto_stop": True}
        server_settings.servers_file.write_text(json.dumps({"embed": entry}), encoding="utf-8")
        assert not server.stop(server_settings, "embed")
        assert victim.poll() is None
    finally:
        victim.kill()


def test_the_launch_env_drops_llama_arg_variables(server_settings, monkeypatch, tmp_path):
    """Check that the launch environment drops the LLAMA_ARG_ variables."""
    env_path = tmp_path / "env.json"
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("llama_arg_port", "1")
    monkeypatch.setenv("FAKE_LLAMA_ENV_OUT", str(env_path))
    assert server.start(server_settings, "embed", log=lambda message: None)
    names = [name.upper() for name in json.loads(env_path.read_text(encoding="utf-8"))]
    assert not any(name.startswith("LLAMA_ARG_") for name in names)
    assert "FAKE_LLAMA_ENV_OUT" in names


def test_a_server_on_the_port_with_another_model_is_not_used(server_settings):
    """Check that a server on the port with another model is not used."""
    other = dataclasses.replace(server_settings, embed_model=server_settings.state / "other.gguf")
    (server_settings.state / "other.gguf").write_bytes(b"x")
    assert server.start(other, "embed", log=lambda message: None)
    logs = []
    assert not server.start(server_settings, "embed", log=logs.append)
    assert any("isn't running" in message for message in logs)
    server.stop(other, "embed")


def test_command_flags(index_settings):
    """Check the flags the llama-server command has."""
    cmd = server.command(index_settings, "embed")
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--no-slots" in cmd and "--no-webui" in cmd
