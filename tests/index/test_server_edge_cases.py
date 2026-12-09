"""Index server and rule edge cases: the servers.json lock under load, unfinished starts,
per-server ties and the frontmatter rules.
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

from index import chunking, procs, server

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


# --- the lock under load ------------------------------------------------------------------------

HAMMER = textwrap.dedent("""
    import json, os, random, sys, time
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from common import pidlock
    from index import server
    from index.settings import Settings
    ghosts = []
    state, rounds, die = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "die"
    s = Settings(vault=state, state=state, llama_server=state / "x", embed_model=state / "m",
                 rerank_model=None)
    server.LOCK_WAIT = 20.0
    inside, both, errors = state / "inside", 0, []
    for _ in range(rounds):
        lk = server._Lock(s)
        try:
            lk.__enter__()
        except Exception as e:
            errors.append(type(e).__name__)
            continue
        try:
            fd = os.open(inside, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); mine = True
        except FileExistsError:
            both += 1; mine = False
        if mine:
            os.unlink(inside)
        # Leave a lock naming a dead process, as a killed run would.
        if die and random.random() < 0.3:
            # Never finalized, so its cleanup never runs: a real death.
            ghosts.append(lk._cm)
            lk._cm = None
            pidlock._held.discard(pidlock._key(lk.path))
            lk._thread_lock.release()            # a dead process holds no thread locks either
            lk.path.write_text(json.dumps({"pid": 4000001, "token": "1234"}), encoding="utf-8")
            continue
        try:
            lk.__exit__(None, None, None)
        except Exception as e:
            errors.append(type(e).__name__)
    print(json.dumps({"both": both, "errors": errors}))
""")


@pytest.mark.parametrize("die", ["live", "die"])
def test_the_lock_holds_under_load_and_never_sticks(tmp_path, die):
    """Check three processes taking the lock over and over never overlap and never error.

    No lock file may be left behind either, because on Windows a waiter's read used to make the
    holder's delete fail.
    """
    script = tmp_path / "hammer.py"
    script.write_text(HAMMER, encoding="utf-8")
    state = tmp_path / "state"
    (state / "index").mkdir(parents=True)
    kids = [subprocess.Popen([sys.executable, "-I", str(script), str(REPO), str(state), "300", die],
                             stdout=subprocess.PIPE, text=True) for _ in range(3)]
    results = [json.loads(process.communicate(timeout=240)[0].strip().splitlines()[-1])
               for process in kids]
    assert all(result["both"] == 0 for result in results), results
    assert all(result["errors"] == [] for result in results), results
    lock = state / "index" / "servers.lock"
    assert not lock.exists() or json.loads(lock.read_text(encoding="utf-8"))["pid"] == 4000001


# --- a start that fails before it finishes can't hold the role ----------------------------------

def test_an_error_right_after_launch_stops_the_server_and_forgets_it(server_settings, monkeypatch):
    """Check that an error right after launch stops the server and forgets it."""
    real_write = server._write
    seen = {}

    def failing(current_settings, entries):
        """Fail when the new starting entry is saved, the way a full disk would."""
        if (entries.get("embed") or {}).get("starting"):
            seen["pid"], seen["token"] = entries["embed"]["pid"], entries["embed"]["token"]
            raise OSError("disk full")
        return real_write(current_settings, entries)

    monkeypatch.setattr(server, "_write", failing)
    with pytest.raises(OSError):
        server.start(server_settings, "embed", wait=20, log=quiet_log, keep=False,
                     user=procs.identify_this_process())
    monkeypatch.setattr(server, "_write", real_write)
    assert seen and not procs.alive(seen["pid"], seen["token"])
    assert "embed" not in server._read(server_settings)
    assert server.start(server_settings, "embed", wait=20, log=quiet_log, keep=False,
                        user=procs.identify_this_process())   # role still usable
    assert server.release(server_settings, "embed", procs.identify_this_process())


def test_a_start_past_its_wait_is_replaced_even_with_its_starter_alive(server_settings,
                                                                       monkeypatch):
    """Check a start that went wrong can't hold its role while its starter, the gateway, lives."""
    monkeypatch.setenv("FAKE_LLAMA_MODE", "hang")
    stuck = subprocess.Popen(server.command(server_settings, "embed"), stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    # reap it as soon as it's stopped: an unreaped child still shows in `ps` on macOS, and
    # procs.kill would wait for it to go
    threading.Thread(target=stuck.wait, daemon=True).start()
    try:
        for _ in range(50):
            if procs.start_token(stuck.pid):
                break
            time.sleep(0.1)
        server._write(server_settings, {"embed": {
            "pid": stuck.pid, "token": procs.start_token(stuck.pid), "users": [],
            "auto_stop": True, "starting": True, "starter": procs.identify_this_process(),
            "until": time.time() - server.START_GRACE - 1}})
        monkeypatch.delenv("FAKE_LLAMA_MODE")
        started = time.time()
        assert server.start(server_settings, "embed", wait=20, log=quiet_log, keep=False,
                            user=procs.identify_this_process())
        assert time.time() - started < 15
        deadline = time.time() + 10                         # replaced: the stuck one was stopped
        while stuck.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        assert stuck.poll() is not None
        assert server.release(server_settings, "embed", procs.identify_this_process())
    finally:
        if stuck.poll() is None:
            stuck.kill()


def test_threads_of_one_process_never_hold_the_lock_together(server_settings):
    """Check two threads of one process never hold the lock together.

    The gateway's search worker and its shutdown can both take the lock with the same pid and token
    in the file, so a thread lock keeps them apart while another process contends too.
    """
    script = server_settings.state / "hammer.py"
    script.write_text(HAMMER, encoding="utf-8")
    other = subprocess.Popen([sys.executable, "-I", str(script), str(REPO),
                              str(server_settings.state), "200", "live"],
                             stdout=subprocess.PIPE, text=True)
    inside = server_settings.state / "inside"
    tally = {"both": 0, "errors": []}

    def hammer():
        """Take and drop the lock 200 times, counting double holders and errors."""
        for _ in range(200):
            try:
                with server._Lock(server_settings):
                    try:
                        file_descriptor = os.open(inside, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        os.close(file_descriptor)
                        os.unlink(inside)
                    except FileExistsError:
                        tally["both"] += 1
            except Exception as error:   # noqa: BLE001
                tally["errors"].append(type(error).__name__)

    threads = [threading.Thread(target=hammer) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(240)
    theirs = json.loads(other.communicate(timeout=240)[0].strip().splitlines()[-1])
    assert tally == {"both": 0, "errors": []} and theirs == {"both": 0, "errors": []}
    assert not (server_settings.index_dir / "servers.lock").exists()


# --- one job per server: a release that leaves other users unties it ----------------------------

CHILD = textwrap.dedent("""
    import sys, time
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from index import procs, server
    from index.settings import Settings
    st, role, port = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    s = Settings(vault=st, state=st, llama_server=Path(sys.argv[5]),
                 embed_model=st / "fake-embed.gguf", rerank_model=None, embed_port=port,
                 rerank_port=port + 1)
    this_process = procs.identify_this_process()
    ok = server.start(s, "embed", wait=30, log=lambda *a: None, keep=False, user=this_process,
                      tie=(role == "G"))
    print(role, "up", ok, flush=True)
    if role == "G":
        while not (st / "go").exists():
            time.sleep(0.05)
        server.release(s, "embed", this_process)
        print("G released", flush=True)
    time.sleep(120)
""")


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_a_released_server_another_run_uses_survives_the_gateway_being_killed(server_settings,
                                                                              tmp_path):
    """Check that a released server another run uses survives the gateway being killed."""
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")

    def child(role):
        """Start a child process that runs CHILD with the given role."""
        return subprocess.Popen([sys.executable, "-I", str(script), str(REPO),
                                 str(server_settings.state), role, str(server_settings.embed_port),
                                 str(FAKE)], stdout=subprocess.PIPE, text=True)

    gateway = night = None
    entry = None
    try:
        gateway = child("G")
        assert gateway.stdout.readline().strip() == "G up True"
        night = child("N")
        assert night.stdout.readline().strip() == "N up True"
        (server_settings.state / "go").write_text("1")
        assert gateway.stdout.readline().strip() == "G released"
        entry = server._read(server_settings)["embed"]
        gateway.kill()
        gateway.wait(10)
        time.sleep(1.5)
        assert procs.alive(entry["pid"], entry["token"])      # N's server lives on
    finally:
        for process in (gateway, night):
            if process and process.poll() is None:
                process.kill()
        if entry:
            procs.kill(entry["pid"], entry["token"])


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_untie_closes_only_that_servers_job():
    """Check that untie closes only that server's job."""
    first = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    second = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert procs.tie_to_me(first.pid) and procs.tie_to_me(second.pid)
        assert procs.untie(first.pid) and first.pid not in procs._jobs and second.pid in procs._jobs
        assert not procs.untie(first.pid)
    finally:
        procs.untie(second.pid)
        first.kill()
        second.kill()


# --- frontmatter the rules must refuse ----------------------------------------------------------

REFUSED = {
    "dots closer then a type block": "---\ntitle: a\n...\ntype: diary\n---\nbody\n",
    "exact duplicate type": "---\ntype: diary\ntype: note\n---\nbody\n",
    "self-referencing alias": "---\ntype: &a [*a]\n---\nbody\n",
    "alias bomb": ("---\na: &a [x,x,x,x,x,x,x,x,x,x]\nb: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a,*a]\n"
                   "c: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b,*b]\nd: &d [*c,*c,*c,*c,*c,*c,*c,*c,*c,*c]\n"
                   "e: &e [*d,*d,*d,*d,*d,*d,*d,*d,*d,*d]\ntype: *e\n---\nbody\n"),
}
EXCLUDED = {
    "case duplicate Type then type": "---\nType: diary\ntype: note\n---\nbody\n",
    "case duplicate type then Type": "---\ntype: note\nType: diary\n---\nbody\n",
    "merge key": "---\nbase: &b {type: diary}\n<<: *b\n---\nbody\n",
    "anchor": "---\nx: &d diary\ntype: *d\n---\nbody\n",
}
PASSES = {
    "ordinary": "---\ntitle: a\ntype: note\n---\nbody\n",
    "dots closer alone": "---\ntitle: a\n...\nbody\n",
    "rule pair with a colon in prose": "---\nNote: this is prose.\n---\nbody\n",
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_ambiguous_or_runaway_frontmatter_is_unreadable(name):
    """Check that ambiguous or runaway frontmatter is unreadable, and fast."""
    started = time.time()
    assert chunking.skip_reason(REFUSED[name]) == "unreadable"
    assert time.time() - started < 2


@pytest.mark.parametrize("name", list(EXCLUDED))
def test_every_key_that_folds_to_type_counts(name):
    """Check that every key that folds to `type` counts as one."""
    assert chunking.skip_reason(EXCLUDED[name]) == "excluded"


@pytest.mark.parametrize("name", list(PASSES))
def test_plain_frontmatter_still_passes(name):
    """Check that plain frontmatter still passes."""
    assert chunking.skip_reason(PASSES[name]) is None


def test_skip_reason_never_raises(monkeypatch):
    """Check that skip_reason never raises."""
    def boom(meta):
        """Raise a RecursionError, as a deeply nested frontmatter would."""
        raise RecursionError("deep")
    monkeypatch.setattr(chunking, "excluded_meta", boom)
    assert chunking.skip_reason("---\ntype: note\n---\nbody\n") == "unreadable"


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_a_job_left_for_a_reused_pid_is_replaced_not_trusted():
    """Check that a job left for a reused pid is replaced, not trusted."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                        ctypes.POINTER(wintypes.BOOL)]
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        # An entry from an earlier process with this pid.
        procs._jobs[process.pid] = kernel32.CreateJobObjectW(None, None)
        assert procs.tie_to_me(process.pid)
        # 0x1000 is PROCESS_QUERY_LIMITED_INFORMATION.
        process_handle = kernel32.OpenProcess(0x1000, False, process.pid)
        inside = wintypes.BOOL()
        assert kernel32.IsProcessInJob(process_handle, procs._jobs[process.pid],
                                       ctypes.byref(inside)) and inside.value
        kernel32.CloseHandle(process_handle)
    finally:
        procs.untie(process.pid)
        process.kill()
