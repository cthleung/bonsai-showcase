"""Run the real `python -m gateway` process over stdio, on a made-up vault.

The tests do initialize, tools/list and tools/call, and check that every line on stdout is
JSON-RPC. The process starts from a folder outside the repo, the way Claude Code starts it in
another project, with its settings from its own env file.
"""
import dataclasses
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="the gateway needs the mcp package (requirements.txt)")

from index import procs, server  # noqa: E402
from tests.gateway.conftest import CHAT_REL, EXCLUDED_PATH_NOTES, make_vault  # noqa: E402
from tests.index.conftest import LOAD_BOUND  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FAKE = REPO / "tests" / "index" / "fake_llama_server.py"
PROTOCOL = "2025-06-18"


def _strict(text: str):
    """Parse JSON text, refusing NaN and Infinity the way strict JSON does."""
    def refuse_constant(constant):
        """Raise for a constant like NaN that strict JSON doesn't allow."""
        raise ValueError(f"not strict JSON: {constant}")
    return json.loads(text, parse_constant=refuse_constant)


class Client:
    def __init__(self, env_file: Path, cwd: Path, env: dict):
        """Start the gateway process, and read its stdout and stderr on background threads."""
        # the registered form: isolated, by file path, with no PYTHONPATH
        self.proc = subprocess.Popen([sys.executable, "-I", str(REPO / "gateway" / "__main__.py"),
                                      "--env-file", str(env_file)],
                                     cwd=str(cwd), env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        self.lines: queue.Queue = queue.Queue()
        self.raw: list[bytes] = []
        self.err: list[bytes] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: self.err.extend(self.proc.stderr), daemon=True).start()
        self.next_id = 0

    def _read(self):
        """Queue every line the gateway prints, then a None when it closes stdout."""
        for line in self.proc.stdout:
            self.raw.append(line)
            self.lines.put(line)
        self.lines.put(None)

    def send(self, message) -> None:
        """Write one JSON-RPC message, or a raw line, to the gateway's stdin."""
        self.proc.stdin.write(
            ((message if isinstance(message, str) else json.dumps(message)) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def wait_for(self, request_id: int, timeout: float = LOAD_BOUND) -> dict:
        """Return the reply with this id, skipping every other line the gateway prints."""
        while True:
            line = self.lines.get(timeout=timeout)
            assert line is not None, (
                f"the server exited: {b''.join(self.err).decode(errors='replace')}")
            reply = json.loads(line)
            if reply.get("id") == request_id:
                return reply

    def request(self, method: str, params: dict | None = None,
                timeout: float = LOAD_BOUND) -> dict:
        """Send a request and return its reply."""
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method,
                   **({"params": params} if params else {})})
        return self.wait_for(self.next_id, timeout)

    def start(self) -> None:
        """Do the initialize handshake, then send the initialized notification."""
        init = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "pytest", "version": "0"}})
        assert init["result"]["serverInfo"]["name"] == "bonsai"
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def close(self, timeout: float = LOAD_BOUND) -> int:
        """Close the gateway's stdin and return its exit code, killing it if it doesn't leave."""
        self.proc.stdin.close()
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise


def _env_file(path: Path, index_settings, **extra) -> Path:
    """Write the gateway's env file for these index settings, and return its path."""
    lines = {"BONSAI_VAULT": index_settings.vault, "BONSAI_STATE": index_settings.state,
             "BONSAI_LLAMA_SERVER": index_settings.llama_server,
             "BONSAI_EMBED_MODEL": index_settings.embed_model, "BONSAI_RERANK_MODEL": "none",
             "BONSAI_EMBED_PORT": index_settings.embed_port,
             "BONSAI_RERANK_PORT": index_settings.rerank_port, "BONSAI_GATEWAY_WAIT": 2,
             **extra}
    path.write_text("".join(f"{name}={value}\n" for name, value in lines.items()), encoding="utf-8")
    return path


@pytest.fixture
def decoy(tmp_path):
    """Return another vault, set in the process environment the way a project could.

    The gateway must ignore it.
    """
    return make_vault(tmp_path / "decoy vault")


def write_fake_nvidia_smi(folder: Path, used: int, total: int) -> Path:
    """Write an nvidia-smi stand-in that reports this much VRAM used, and return its folder.

    The gateway reads the GPU before it starts a llama server. It runs here as a real
    process, out of monkeypatch's reach, and the real nvidia-smi sits in System32, so the stand-in
    goes first on the PATH instead, and no test depends on what the GPU holds right now.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "nvidia-smi.bat").write_text(f"@echo {used}, {total}\n", encoding="utf-8")
    posix_script = folder / "nvidia-smi"
    posix_script.write_text(f"#!/bin/sh\necho '{used}, {total}'\n", encoding="utf-8",
                            newline="\n")
    posix_script.chmod(0o755)
    return folder


def _client(built, tmp_path, decoy, gpu_used: int = 0, **extra) -> Client:
    """Return a gateway client that starts in another project's folder, with a decoy vault set."""
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("BONSAI_", "PYTHON"))}
    fake_gpu = write_fake_nvidia_smi(tmp_path / "fake gpu", gpu_used, 16376)
    env["PATH"] = str(fake_gpu) + os.pathsep + env.get("PATH", "")
    env.update({"PYTHONPATH": str(tmp_path / "nothing here"), "PYTHONIOENCODING": "utf-8",
                "BONSAI_VAULT": str(decoy), "BONSAI_STATE": str(tmp_path / "decoy state"),
                "BONSAI_LLAMA_SERVER": str(tmp_path / "evil.exe")})
    env.update({name: str(value) for name, value in extra.pop("process_env", {}).items()})
    elsewhere = tmp_path / "some other project"
    elsewhere.mkdir(exist_ok=True)
    return Client(_env_file(tmp_path / "gateway.env", built, **extra), elsewhere, env)


@pytest.fixture
def client(built, tmp_path, decoy):
    """Return a gateway client, and kill its process when the test ends."""
    gateway = _client(built, tmp_path, decoy)
    yield gateway
    if gateway.proc.poll() is None:
        gateway.proc.kill()


def _payload(result: dict) -> dict:
    """Return the JSON that a tool call sent back as text."""
    return json.loads(result["content"][0]["text"])


def test_stdio_round_trip(client, built, tmp_path, decoy):
    """Check initialize, tools/list and tools/call work over stdio, with only protocol on stdout."""
    client.start()
    tools = client.request("tools/list")["result"]["tools"]
    assert {tool["name"] for tool in tools} == {"search", "read_note", "recent"}
    assert all(tool["annotations"]["readOnlyHint"] is True for tool in tools)

    reply = client.request("tools/call",
                           {"name": "search", "arguments": {"query": "synology nas"}})["result"]
    assert not reply.get("isError")
    assert reply.get("structuredContent") is None      # the result goes once, as text, not twice
    answer = _payload(reply)
    assert answer["mode_asked"] == "hybrid" and answer["mode_used"] == "bm25"
    assert any("keyword search only" in note for note in answer["notes"])
    assert [hit["path"] for hit in answer["hits"]] == [CHAT_REL]

    refused = client.request("tools/call", {
        "name": "read_note", "arguments": {"path": EXCLUDED_PATH_NOTES["0 Inbox/"]}})["result"]
    assert (refused["isError"] is True
            and "no note an agent can read" in refused["content"][0]["text"])

    # A NaN in the raw JSON (Python's json and pydantic both accept it) is refused, and logged
    # strictly.
    client.send('{"jsonrpc":"2.0","id":900,"method":"tools/call",'
                '"params":{"name":"recent","arguments":{"days":NaN}}}')
    nan = client.wait_for(900)
    assert nan.get("error") or nan["result"]["isError"] is True

    assert client.close() == 0
    for line in client.raw:                       # nothing but the protocol went to stdout
        assert json.loads(line)["jsonrpc"] == "2.0"
    log = (built.state / "gateway" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    calls = [_strict(line) for line in log]
    assert [call["tool"] for call in calls][:2] == ["search", "read_note"]
    assert (calls[0]["results"] == 1 and calls[0]["args"]["query"] == "synology nas"
            and "ms" in calls[0])
    assert calls[1]["results"] == 0 and calls[1]["error"].startswith("refused: ")
    # the project's environment pointed at another vault and state folder: both untouched
    assert not (tmp_path / "decoy state").exists()


def _wait_entry(gateway: Client, state: Path, timeout: float = LOAD_BOUND) -> dict:
    """Wait for the gateway to record its stand-in server in servers.json, and return the entry.

    The wait ends the moment the gateway exits, since then the entry can't come. The bound only
    matters on a loaded computer, where the gateway's start-up took longer than 20 seconds.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if gateway.proc.poll() is not None:
            raise AssertionError("the gateway exited before it started the stand-in llama-server: "
                                 + b"".join(gateway.err).decode(errors="replace"))
        try:
            entry = json.loads(
                (state / "index" / "servers.json").read_text(encoding="utf-8")).get("embed")
            if entry and procs.alive(entry["pid"], entry["token"]):
                return entry
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    raise AssertionError(f"the gateway never started the stand-in llama-server in {timeout} s")


def _gone(entry: dict, timeout: float = LOAD_BOUND) -> bool:
    """Wait for the stand-in server the entry names to stop, and say whether it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not procs.alive(entry["pid"], entry["token"]):
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def hanging(built, tmp_path, decoy):
    """Start a gateway whose llama-server never gets healthy, with a long wait, mid-search."""
    model = built.state / "fake-embed.gguf"
    model.write_bytes(b"x")
    index_settings = dataclasses.replace(built, llama_server=FAKE)
    gateway = _client(index_settings, tmp_path, decoy, BONSAI_GATEWAY_WAIT=60,
                      process_env={"FAKE_LLAMA_MODE": "hang"})
    gateway.start()
    gateway.next_id += 1
    gateway.send({"jsonrpc": "2.0", "id": gateway.next_id, "method": "tools/call",
                  "params": {"name": "search", "arguments": {"query": "hometown"}}})
    entry = _wait_entry(gateway, built.state)
    yield gateway, entry
    if gateway.proc.poll() is None:
        gateway.proc.kill()
    procs.kill(entry["pid"], entry["token"])


def test_the_gateway_exits_at_once_when_stdin_closes_and_stops_its_server(hanging, built):
    """Check the gateway exits within seconds of stdin closing, and its server goes with it."""
    gateway, entry = hanging
    started = time.time()
    assert gateway.close(timeout=15) == 0
    assert time.time() - started < 10
    assert _gone(entry)
    assert not (built.state / "index" / "servers.lock").exists()


@pytest.mark.skipif(sys.platform != "win32",
                    reason="the job object that takes the server along is Windows only")
def test_a_killed_gateway_takes_its_server_along(hanging, built):
    """Check a killed gateway takes its server along, through the job object on Windows."""
    gateway, entry = hanging
    gateway.proc.kill()
    gateway.proc.wait(10)
    assert _gone(entry)
    assert not (built.state / "index" / "servers.lock").exists()


def test_a_full_gpu_gives_a_keyword_search_and_starts_no_server(built, tmp_path, decoy):
    """Check a full GPU gives a keyword search and starts no server.

    The stand-in nvidia-smi says 16,000 MiB of 16,376 are in use, so the cold start is skipped.
    """
    (built.state / "fake-embed.gguf").write_bytes(b"x")
    index_settings = dataclasses.replace(built, llama_server=FAKE)
    gateway = _client(index_settings, tmp_path, decoy, gpu_used=16000, BONSAI_GATEWAY_WAIT=60,
                      process_env={"FAKE_LLAMA_MODE": "hang"})
    try:
        gateway.start()
        started = time.time()
        reply = gateway.request("tools/call",
                                {"name": "search", "arguments": {"query": "synology nas"}})
        answer = _payload(reply["result"])
        assert time.time() - started < 10
        assert (answer["mode_used"] == "bm25"
                and [hit["path"] for hit in answer["hits"]] == [CHAT_REL])
        assert any("MiB free" in note and "keyword search only" in note for note in answer["notes"])
        assert not (built.state / "index" / "servers.json").exists()
        assert gateway.close() == 0
    finally:
        if gateway.proc.poll() is None:
            gateway.proc.kill()


def _wait_until_dropped(servers_file: Path, role: str, timeout: float = LOAD_BOUND) -> bool:
    """Wait for the role to leave servers.json, which the gateway rewrites once its kill is done.

    The test can see the stand-in gone first (on the Mac, pytest reaps its own child), so one read
    right after would race the gateway.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if role not in json.loads(servers_file.read_text(encoding="utf-8")):
                return True
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    return False


def test_a_new_gateway_stops_the_server_a_dead_run_left_behind(built, tmp_path, decoy):
    """Check a new gateway stops the server a dead run left behind, on every system.

    A run that died without releasing leaves an `auto_stop` server with no live user, the way a
    gateway killed on the Mac does.
    """
    (built.state / "fake-embed.gguf").write_bytes(b"x")
    index_settings = dataclasses.replace(built, llama_server=FAKE)
    dead_run = [999_999, "a run that's gone"]
    assert server.start(index_settings, "embed", wait=LOAD_BOUND, log=lambda *args: None,
                        user=dead_run, keep=False)
    entry = json.loads(index_settings.servers_file.read_text(encoding="utf-8"))["embed"]
    gateway = _client(index_settings, tmp_path, decoy)
    try:
        gateway.start()
        assert _gone(entry)
        assert _wait_until_dropped(index_settings.servers_file, "embed")
        assert gateway.close() == 0
    finally:
        if gateway.proc.poll() is None:
            gateway.proc.kill()
        procs.kill(entry["pid"], entry["token"])
