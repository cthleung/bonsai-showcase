"""A throwaway test that test_stand_in_follows_pytest.py runs as its own pytest, then kills.

It starts a stand-in llama-server the way the index tests do, writes down its own ids, and waits
to be killed. Its name doesn't start with `test_`, so the normal run never collects it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from index import procs

STAND_IN = Path(__file__).with_name("fake_llama_server.py")


def test_start_a_stand_in_and_wait_to_be_killed():
    """Start a stand-in, report this pytest's ids and the stand-in's, and sleep until killed."""
    stand_in = subprocess.Popen([sys.executable, "-I", str(STAND_IN), "-m", "unused.gguf",
                                 "--port", os.environ["ORPHAN_PROBE_PORT"]])
    report = {"pytest": procs.identify_this_process(),
              "stand_in": [stand_in.pid, procs.start_token(stand_in.pid)]}
    Path(os.environ["ORPHAN_PROBE_REPORT"]).write_text(json.dumps(report), encoding="utf-8")
    stand_in.wait(timeout=300)
