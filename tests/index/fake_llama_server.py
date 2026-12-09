"""A stand-in for llama-server in the tests: answers /health and /props on 127.0.0.1.

    python fake_llama_server.py -m MODEL ... --port N

FAKE_LLAMA_MODE=hang answers /health with 503 forever, FAKE_LLAMA_MODE=exit quits at once.
FAKE_LLAMA_ENV_OUT=<file> writes the names of the environment variables it got to that file.
FAKE_LLAMA_OWNER=<JSON [pid, start token]> names the process it follows: it exits on its own once
that process is gone. tests/conftest.py sets it to the pytest process, so a killed pytest can't
leave stand-ins running.
"""
import json
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # -I leaves the repo off the path.
from index import procs  # noqa: E402

OWNER_POLL_SECONDS = 0.5

args = sys.argv[1:]
model = args[args.index("-m") + 1]
port = int(args[args.index("--port") + 1])
mode = os.environ.get("FAKE_LLAMA_MODE", "")
if os.environ.get("FAKE_LLAMA_ENV_OUT"):
    with open(os.environ["FAKE_LLAMA_ENV_OUT"], "w", encoding="utf-8") as handle:
        json.dump(sorted(os.environ), handle)
if mode == "exit":
    sys.exit(3)


def exit_when_owner_dies(owner_pid: int, owner_token: str) -> None:
    """Exit this process once the owner is gone on two checks in a row.

    The owner is the pytest process, not this stand-in's parent, because on Windows a venv's
    python.exe starts the real Python as a child, and that launcher outlives a killed pytest.
    One miss isn't enough, because on a Mac a `ps` call that fails under load looks like a dead
    owner.
    """
    misses = 0
    while misses < 2:
        misses = 0 if procs.alive(owner_pid, owner_token) else misses + 1
        time.sleep(OWNER_POLL_SECONDS)
    os._exit(0)


if os.environ.get("FAKE_LLAMA_OWNER"):
    owner_pid, owner_token = json.loads(os.environ["FAKE_LLAMA_OWNER"])
    threading.Thread(target=exit_when_owner_dies, args=(owner_pid, owner_token),
                     daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    """Answer the two requests the tests make to a llama-server."""

    def do_GET(self):
        """Answer /health and /props the way llama-server does, and 404 anything else."""
        if self.path == "/health":
            code, body = (503, {"status": "loading"}) if mode == "hang" else (200, {"status": "ok"})
        elif self.path == "/props":
            code, body = 200, {"model_path": model}
        else:
            code, body = 404, {}
        reply_bytes = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply_bytes)))
        self.end_headers()
        self.wfile.write(reply_bytes)

    def log_message(self, *_):
        """Print nothing, so the tests' output stays quiet."""
        pass


class Server(HTTPServer):
    """Serve the fake llama-server's requests without a reverse DNS lookup."""

    def server_bind(self):
        """Bind to the address without the reverse DNS lookup HTTPServer does."""
        # HTTPServer.server_bind looks up socket.getfqdn(), a reverse DNS lookup that took about
        # 35 s on the macOS CI runner. The stand-in never uses the name, so it skips the lookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


Server(("127.0.0.1", port), Handler).serve_forever()
