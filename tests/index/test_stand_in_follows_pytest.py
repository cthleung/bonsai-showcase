"""Check that the stand-in llama-server exits on its own when the pytest that started it is killed.

A pytest that died on 2026-12-02 left 20 stand-ins running on one computer. They held the embed
port, so the stand-in the gateway tests start next couldn't bind it and four tests in
test_stdio.py failed on every run.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from index import procs, server
from tests.index.conftest import LOAD_BOUND, free_port

REPO = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("orphan_probe.py")


def wait_until(condition, timeout: float) -> bool:
    """Poll the condition every 0.2 seconds, and say whether it came true within the timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return condition()


def stop_what_the_probe_started(report_file: Path) -> None:
    """Kill the probe's pytest and its stand-in when its report says who they are."""
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    procs.kill(*report["stand_in"])
    procs.kill(*report["pytest"])


def test_a_killed_pytest_does_not_leave_its_stand_in_running(tmp_path):
    """Kill the pytest that started a stand-in, and check the stand-in exits by itself."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    report_file = tmp_path / "report.json"
    env = {**os.environ, "ORPHAN_PROBE_PORT": str(port), "ORPHAN_PROBE_REPORT": str(report_file)}
    inner = subprocess.Popen([sys.executable, "-m", "pytest", str(PROBE), "-q", "-s",
                              "-p", "no:cacheprovider"], cwd=str(REPO), env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_until(lambda: report_file.exists() and server.healthy(url), LOAD_BOUND)
        pytest_ids = json.loads(report_file.read_text(encoding="utf-8"))["pytest"]
        if sys.platform == "win32":
            # Kills only the real pytest process: its launcher stays behind a moment.
            assert procs.kill(*pytest_ids)
        else:
            # The test is the inner pytest's parent, so it has to reap the process it killed.
            # An unreaped one stays in the process list, and the stand-in would take it for alive.
            inner.kill()
            inner.wait(timeout=LOAD_BOUND)
        assert wait_until(lambda: not server.healthy(url), LOAD_BOUND), \
            "the stand-in is still answering after its pytest was killed"
    finally:
        stop_what_the_probe_started(report_file)
        inner.kill()
        inner.wait(timeout=LOAD_BOUND)
