"""Start and stop the local llama-server processes (one for embeddings, one for reranking).

Both bind to 127.0.0.1 only, so nothing outside this computer can reach them. They run with
`--no-slots` (no slot monitoring endpoint) and with any LLAMA_ARG_* variables removed from their
environment, so nothing set outside this package can change their flags.

    python -m index serve            # start both and leave them running
    python -m index serve --stop     # stop the ones this package started
    python -m index serve --status

**Bookkeeping.** BONSAI_STATE/index/servers.json has one entry per role this package started:
the pid with its start token (index/procs.py, so a reused pid is never mistaken for it), the
port, the model, `auto_stop`, and `users`, the runs using it right now. Every read-modify-write
of the file happens under a lock file (`servers.lock`), so two overlapping runs can't overwrite
each other's entries. The lock names its holder (pid and start token) and is never held while a
server loads, so a run killed at any point leaves a lock the next run sees is stale and removes.

- A live entry is never overwritten. A second run joins it as another user, also while it's still
  `starting` (then it waits on that start instead of making its own).
- A server that exits early, or isn't healthy within the wait, is killed and its entry removed,
  so no untracked server is left holding VRAM.
- A run leaves with `release()`. A server with `auto_stop` stops when its last user leaves, so
  one search never stops a server another run is still using. `serve` and `--keep-server` turn
  `auto_stop` off.
- A server already answering on the port that this package didn't start is used only if its
  /props names the expected model file, and it's never stopped.

**Logs.** Each server writes to BONSAI_STATE/index/llama-<role>.log. A start that launches a new
server first moves a log past LOG_LIMIT_BYTES to llama-<role>.1.log, so one old copy is kept. A
run that joins a running server never touches its log.

Settings per server (measured on a 16 GB card, 2026-11-19): a context of 4096 split over 2
slots of 2048 tokens each, and batch and ubatch of 2048. An embedding input has to fit in one slot,
so 2048 tokens is the longest input; the chunker aims for about 1,100 and the embed client shortens
anything that still doesn't fit. With these settings the 4B embedder takes about 5.2 GB of VRAM and
the bge-reranker-v2-m3 reranker about 0.7 GB more (measured 2026-12-03). The Qwen3-Reranker-4B,
which BONSAI_RERANK_MODEL can still point at, takes about 5.2 GB.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from common import pidlock
from index import procs, vram
from index.localhttp import urlopen
from index.settings import Settings

COMMON = ["--host", "127.0.0.1", "-ngl", "999", "-c", "4096", "-np", "2", "-b", "2048",
          "-ub", "2048", "--no-webui", "--no-slots"]
ROLES = {
    "embed": ["--embedding", "--pooling", "last"],
    "rerank": ["--reranking", "--pooling", "rank"],
}
# How long a run waits for the lock, which is held only for servers.json updates and stops.
LOCK_WAIT = 120.0
# How big llama-<role>.log may get before the next server start rolls it over.
LOG_LIMIT_BYTES = 10 * 1024 * 1024


class ServerError(RuntimeError):
    """Say that the servers.json lock couldn't be taken in time."""


def _url(index_settings: Settings, role: str) -> str:
    """Return the address of the role's server."""
    return index_settings.embed_url if role == "embed" else index_settings.rerank_url


def _port(index_settings: Settings, role: str) -> int:
    """Return the port the role's server listens on."""
    return index_settings.embed_port if role == "embed" else index_settings.rerank_port


def _model(index_settings: Settings, role: str) -> Path | None:
    """Return the model file the role's server runs, or None when reranking is off."""
    return index_settings.embed_model if role == "embed" else index_settings.rerank_model


def healthy(url: str, timeout: float = 2.0) -> bool:
    """Say whether a llama-server at this address answers /health with ok."""
    try:
        with urlopen(f"{url}/health", timeout=timeout) as reply:
            return reply.status == 200 and b"ok" in reply.read()
    except (urllib.error.URLError, OSError, ValueError):
        return False


def serving_model(url: str, timeout: float = 2.0) -> str | None:
    """Return the file name of the model a llama-server is running, from its /props, or None."""
    try:
        with urlopen(f"{url}/props", timeout=timeout) as reply:
            path = json.load(reply).get("model_path") or ""
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        return None
    return Path(str(path).replace("\\", "/")).name or None


def ready(index_settings: Settings, role: str) -> bool:
    """Say whether the role's server is up and running the model this role expects."""
    model = _model(index_settings, role)
    return (healthy(_url(index_settings, role)) and model is not None
            and serving_model(_url(index_settings, role)) == model.name)


def count_vram_needed(index_settings: Settings, roles: list[str]) -> int:
    """Count the MiB of VRAM these roles' servers take once they're up, from their model files."""
    return sum(vram.estimate_server_mib(_model(index_settings, role)) for role in roles)


# --- servers.json under a lock --------------------------------------------------------------

class _Lock:
    """Hold servers.json's lock for a read-modify-write of servers.json, or a stop.

    It's never held while a server loads. It's common/pidlock.py's lock, the one capture's run
    lock uses: the file names its holder (pid and start token), a dead holder's lock is taken
    over, and Windows' file-in-use errors on create and delete are retried. It waits up to
    LOCK_WAIT for a live holder, then raises ServerError.

    The file names a process, not a thread, so threads of one process (the gateway's search worker
    and its shutdown) first take a thread lock for that file. Without it, one thread's cleanup
    could delete the lock another thread of the same process had just taken.
    """

    _threads: dict[str, threading.Lock] = {}
    _threads_guard = threading.Lock()

    def __init__(self, index_settings: Settings):
        """Find the lock file, and the thread lock this process shares for it."""
        self.path = index_settings.index_dir / "servers.lock"
        index_settings.index_dir.mkdir(parents=True, exist_ok=True)
        self._cm = None
        key = os.path.normcase(os.path.abspath(self.path))
        with _Lock._threads_guard:
            self._thread_lock = _Lock._threads.setdefault(key, threading.Lock())

    def __enter__(self):
        """Take the thread lock, then the file lock, or raise ServerError after LOCK_WAIT."""
        deadline = time.time() + LOCK_WAIT
        if not self._thread_lock.acquire(timeout=LOCK_WAIT):
            raise ServerError(f"another thread of this process holds {self.path}")
        try:
            while True:
                file_lock = pidlock.pid_lock(self.path)
                if file_lock.__enter__():
                    self._cm = file_lock
                    return self
                file_lock.__exit__(None, None, None)
                if time.time() > deadline:
                    raise ServerError(f"another run holds {self.path}")
                time.sleep(random.uniform(0.02, 0.08))
        except BaseException:
            self._thread_lock.release()
            raise

    def __exit__(self, *exc):
        """Let go of the file lock, then the thread lock."""
        try:
            self._leave()
        finally:
            self._thread_lock.release()

    def _leave(self):
        """Let go of the file lock, and make sure no lock file naming this process is left."""
        file_lock, self._cm = self._cm, None
        if file_lock is not None:
            file_lock.__exit__(None, None, None)
        # pid_lock leaves the file when its delete keeps failing, or when its last read hit a
        # waiter's open (Windows reads it as {}). A file still naming this process would hold every
        # other run off until this one takes the lock again, so make sure it's gone.
        pid, token = procs.identify_this_process()
        mine = {"pid": pid, "token": token}
        for _ in range(100):
            info = pidlock.read(self.path)
            if info is None or (info and info != mine):      # Gone, or someone else's now.
                break
            if info == mine and pidlock._unlink(self.path):
                break
            time.sleep(0.02)


def _read(index_settings: Settings) -> dict:
    """Return servers.json as a dict, or an empty one when it's missing or unreadable."""
    try:
        data = json.loads(index_settings.servers_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(index_settings: Settings, data: dict) -> None:
    """Replace servers.json through a temporary file, so no reader sees a partly written one."""
    index_settings.index_dir.mkdir(parents=True, exist_ok=True)
    tmp = index_settings.servers_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, index_settings.servers_file)


def _entry_alive(entry: dict | None) -> bool:
    """Say whether an entry's server is still running as the process the entry names."""
    return bool(entry) and procs.alive(int(entry.get("pid") or 0), entry.get("token"))


def _live_users(entry: dict) -> list:
    """Return the entry's users whose runs are still alive."""
    return [user for user in entry.get("users") or [] if procs.alive(int(user[0]), user[1])]


# --- starting and stopping ------------------------------------------------------------------

def command(index_settings: Settings, role: str) -> list[str]:
    """Return the command line that starts the role's server.

    A llama_server ending in `.py` is the tests' stand-in server, run with this Python.
    """
    model = _model(index_settings, role)
    exe = [str(index_settings.llama_server)]
    if index_settings.llama_server.suffix == ".py":
        exe = [sys.executable, "-I", str(index_settings.llama_server)]
    return [*exe, "-m", str(model), *ROLES[role], "--port", str(_port(index_settings, role)),
            *COMMON]


def launch_env() -> dict[str, str]:
    """Return this process's environment without LLAMA_ARG_*, which llama-server reads as flags."""
    return {key: value for key, value in os.environ.items()
            if not key.upper().startswith("LLAMA_ARG_")}


def roll_over_log(log_path: Path, limit: int, log: Callable[[str], object]) -> None:
    """Move a log past `limit` bytes to llama-<role>.1.log, replacing the old copy there.

    llama-server's lines carry no time, so common/retention.py can't cut these logs by age. When
    Windows refuses the move because another process still has the file open, the log stays and
    the new server appends to it. Either way the run's `log` gets one line saying what happened,
    and a log under the limit or not there yet gets none.
    """
    try:
        if log_path.stat().st_size <= limit:
            return
        old_copy = log_path.with_name(f"{log_path.stem}.1{log_path.suffix}")
        os.replace(log_path, old_copy)
    except FileNotFoundError:
        return
    except OSError as move_error:
        reason = type(move_error).__name__
        log(f"index: couldn't roll {log_path.name} over ({reason}); appending")
        return
    log(f"index: {log_path.name} was past {limit} bytes, so it moved to {old_copy.name}")


def _wait_healthy(proc, url: str, wait: float) -> str:
    """Wait for a server this run started to answer, and return 'up', 'exited' or 'timeout'."""
    deadline = time.time() + wait
    while time.time() < deadline:
        if proc.poll() is not None:
            return "exited"
        if healthy(url):
            return "up"
        time.sleep(0.25)
    return "timeout"


def _wait_joined(pid: int, token: str | None, url: str, wait: float) -> str:
    """Wait for a server another run is starting, and return 'up', 'exited' or 'timeout'."""
    deadline = time.time() + wait
    while time.time() < deadline:
        if not procs.alive(pid, token):
            return "exited"
        if healthy(url):
            return "up"
        time.sleep(0.25)
    return "timeout"


def _leave(index_settings: Settings, role: str, user: list | None) -> None:
    """Take `user` off the role's entry, when a run waited on another run's start and gave up."""
    if not user:
        return
    with _Lock(index_settings):
        data = _read(index_settings)
        entry = data.get(role)
        if entry:
            entry["users"] = [live_user for live_user in _live_users(entry)
                              if list(live_user) != list(user)]
            _write(index_settings, data)


@dataclass
class StartOptions:
    """Say how a run starts a role's server, and what happens to the server afterwards.

    `wait` is how long the server gets to come up. `user` ([pid, token]) joins the entry's users,
    so release() knows the run is using it. `keep=True` (serve, --keep-server) leaves it running
    after the last user goes; `keep=False` lets the last user stop it. `tie=True` ties a server
    this run starts to this process (procs.tie_to_me), so it dies with it however it ends: the
    gateway uses that.
    """

    keep: bool
    wait: float = 120.0
    log: Callable[[str], object] = print
    user: list | None = None
    tie: bool = False


def start(s: Settings, role: str, wait: float = 120.0, log=print, user: list | None = None,
          keep: bool = True, tie: bool = False) -> bool:
    """Make sure the role's server is up, starting it if needed, and say whether it's up.

    See _start_once and StartOptions. When the start this run joined dies, it tries once more on
    its own.
    """
    options = StartOptions(keep=keep, wait=wait, log=log, user=user, tie=tie)
    for _ in range(2):
        outcome = _start_once(s, role, options)
        if outcome is not None:
            return outcome
    return False


START_GRACE = 10.0   # How long past its own wait a start still counts as in progress.


def _start_live(entry: dict) -> bool:
    """Say whether a `starting` entry is another run's start still under way.

    It is while its starter runs and its wait (`until`) plus START_GRACE hasn't passed. Past that,
    whatever happened to the starter, it's a leftover.
    """
    starter = entry.get("starter") or [0, None]
    return (procs.alive(int(starter[0] or 0), starter[1])
            and time.time() < float(entry.get("until") or 0) + START_GRACE)


def is_starting(index_settings: Settings, role: str) -> bool:
    """Say whether another run is starting the role's server right now.

    It reads servers.json without the lock, like status(), because the answer is only a hint: a
    run that then calls start() joins that start under the lock instead of making its own.
    """
    entry = _read(index_settings).get(role)
    return isinstance(entry, dict) and bool(entry.get("starting")) and _start_live(entry)


def _start_once(index_settings: Settings, role: str, options: StartOptions) -> bool | None:
    """Try once to bring the role's server up, for start().

    It returns True when it's up, False when it isn't, and None when the start this run joined
    ended, so start() can try again.

    The lock is held only to read and write servers.json, never during the wait for the server to
    get healthy, so a run killed while it waits can't leave the lock behind for everyone else. An
    entry marked `starting` is another run's start in progress (`starter` is that run, `until`
    when its wait ends): while that start is live (_start_live) this run joins it as a user and
    waits on it, and only the starter ever stops it for being slow. A `starting` entry that isn't
    live any more is replaced like any server that isn't answering.

    If anything fails between launching the server and handing it on (the lock, servers.json), the
    server is stopped and its entry removed before the error goes up, so no unfinished start is
    left to hold the role.
    """
    attempt = _StartAttempt(index_settings, role, options)
    # 1. Under the lock, use a healthy server, join another run's start or launch our own.
    try:
        with _Lock(index_settings):
            outcome = attempt.claim()
    except BaseException:
        if attempt.proc is not None:
            _abandon(index_settings, role, attempt.proc)
        raise
    if outcome is not None:
        return outcome
    # 2. Wait on another run's start, or on our own server.
    if attempt.proc is None:
        return attempt.wait_joined()
    return attempt.wait_own()


class _StartAttempt:
    """Hold one try at bringing a role's server up, from the claim under the lock to the wait.

    `proc` is the server this try launched, and `joined` the pid and start token of another run's
    start it joined instead.
    """

    def __init__(self, index_settings: Settings, role: str, options: StartOptions):
        """Remember the role and how to start it, with nothing launched or joined yet."""
        self.index_settings, self.role, self.options = index_settings, role, options
        self.url = _url(index_settings, role)
        self.proc: subprocess.Popen | None = None
        self.joined: tuple[int, str | None] = (0, None)

    def claim(self) -> bool | None:
        """Use a healthy server, join another run's live start, or launch a server of our own.

        The caller holds the lock. It returns True or False when that settles the start, and None
        when there's a start to wait on.
        """
        # 1. Drop an entry left over from a server that's gone, then use one that's healthy.
        entries = _read(self.index_settings)
        entry = entries.get(self.role)
        if entry and not _entry_alive(entry):
            entries.pop(self.role)
            entry = None
            _write(self.index_settings, entries)
        if healthy(self.url):
            return self._use_healthy(entries, entry)
        # 2. Join another run's live start, or replace the entry with a server of our own.
        if entry and entry.get("starting") and _start_live(entry):
            self._join(entries, entry)
            self.joined = (int(entry["pid"]), entry.get("token"))
            return None
        return self._launch(entries, entry)

    def _use_healthy(self, entries: dict, entry: dict | None) -> bool:
        """Use a server that already answers, when it runs the right model, and say whether."""
        if not ready(self.index_settings, self.role):
            port = _port(self.index_settings, self.role)
            model = _model(self.index_settings, self.role)
            self.options.log(f"index: port {port} answers but isn't running {model}; not using it")
            return False
        if entry:                                   # Ours: join it, never replace it.
            self._join(entries, entry)
        return True                                 # Someone else's: use it, never stop it.

    def _join(self, entries: dict, entry: dict) -> None:
        """Add this run to the entry's live users, keep the server when asked, and save that."""
        user = self.options.user
        entry["users"] = _live_users(entry) + ([user] if user else [])
        if self.options.keep:
            entry["auto_stop"] = False
        _write(self.index_settings, entries)

    def _launch(self, entries: dict, entry: dict | None) -> bool | None:
        """Replace whatever holds the role with a server of our own, recorded before the wait.

        It returns False when there's no model file or llama-server to launch, and None once the
        server is launched and recorded.
        """
        role, log = self.role, self.options.log
        # A server that isn't answering, or a start that died, gets replaced.
        if entry:
            log(f"index: {role} server pid {entry['pid']} is running but not answering; "
                "stopping it")
            procs.kill(int(entry["pid"]), entry.get("token"))
            entries.pop(role)
            _write(self.index_settings, entries)
        model = _model(self.index_settings, role)
        if model is None or not model.is_file():
            log(f"index: no {role} model at {model}")
            return False
        if not self.index_settings.llama_server.is_file():
            log(f"index: llama-server not found at {self.index_settings.llama_server}")
            return False
        self._launch_process()
        if self.options.tie and not procs.tie_to_me(self.proc.pid) and sys.platform == "win32":
            log(f"index: couldn't tie the {role} server (pid {self.proc.pid}) to this process; "
                "it won't stop by itself if this process is killed")
        entries[role] = {"pid": self.proc.pid, "token": procs.start_token(self.proc.pid),
                         "port": _port(self.index_settings, role), "model": str(model),
                         "since": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "auto_stop": not self.options.keep,
                         "users": [self.options.user] if self.options.user else [],
                         "starting": True, "starter": procs.identify_this_process(),
                         "until": time.time() + self.options.wait}
        # Recorded before the wait, so a crash here still leaves it tracked.
        _write(self.index_settings, entries)
        return None

    def _launch_process(self) -> None:
        """Launch the role's llama-server as `proc`, with its output going to llama-<role>.log.

        A log past LOG_LIMIT_BYTES is rolled over first. The role's old server is already stopped
        or gone by now, so the file being moved belongs to no running server of ours.
        """
        logpath = self.index_settings.index_dir / f"llama-{self.role}.log"
        roll_over_log(logpath, LOG_LIMIT_BYTES, self.options.log)
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(logpath, "ab") as logf:
            self.proc = subprocess.Popen(command(self.index_settings, self.role), stdout=logf,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=flags, env=launch_env(),
                                         cwd=str(self.index_settings.llama_server.parent))

    def wait_joined(self) -> bool | None:
        """Wait on the start this try joined, and leave it when it doesn't come up.

        It returns None when that start's server exited, so start() can try again.
        """
        role, log, wait = self.role, self.options.log, self.options.wait
        pid, token = self.joined
        state = _wait_joined(pid, token, self.url, wait)
        if state == "up":
            return True
        _leave(self.index_settings, role, self.options.user)
        if state == "timeout":
            log(f"index: {role} server another run is starting wasn't up after {wait:.0f}s")
            return False
        log(f"index: {role} server another run was starting has exited; trying again")
        return None

    def wait_own(self) -> bool:
        """Wait for the server this try launched, and stop it when it exits or misses the wait."""
        role, log, wait = self.role, self.options.log, self.options.wait
        try:
            state = _wait_healthy(self.proc, self.url, wait)
        except BaseException:
            _abandon(self.index_settings, role, self.proc)
            raise
        if state == "up":
            self._clear_starting_mark()
            return True
        if state == "exited":
            log(f"index: {role} server exited with code {self.proc.returncode}, "
                f"see {self.index_settings.index_dir / f'llama-{role}.log'}")
        else:
            log(f"index: {role} server not up after {wait:.0f}s; stopped it")
        _abandon(self.index_settings, role, self.proc)
        return False

    def _clear_starting_mark(self) -> None:
        """Take the starting mark off our server's entry now that it's up."""
        try:
            with _Lock(self.index_settings):
                entries = _read(self.index_settings)
                entry = entries.get(self.role) or {}
                if entry.get("pid") == self.proc.pid:
                    entries[self.role] = {key: value for key, value in entry.items()
                                          if key not in ("starting", "starter", "until")}
                    _write(self.index_settings, entries)
        except (ServerError, OSError) as update_error:
            # It's up, and the mark expires with `until` anyway.
            self.options.log(f"index: {self.role} server is up, but servers.json couldn't be "
                             f"updated ({update_error})")


def _abandon(index_settings: Settings, role: str, proc) -> None:
    """Stop a server this run launched and forget its entry.

    It never raises, since it runs on the way out of an error too.
    """
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)
    except Exception:            # noqa: BLE001
        pass
    procs.untie(proc.pid)
    try:
        with _Lock(index_settings):
            data = _read(index_settings)
            if (data.get(role) or {}).get("pid") == proc.pid:
                data.pop(role)
                _write(index_settings, data)
    except Exception:            # noqa: BLE001  The entry names a dead pid, so the next run drops it.
        pass


def stop(index_settings: Settings, role: str) -> bool:
    """Stop the role's server if this package started it, whoever is using it.

    `serve --stop` runs it. It returns True when it stopped one.
    """
    with _Lock(index_settings):
        data = _read(index_settings)
        entry = data.pop(role, None)
        _write(index_settings, data)
        return bool(entry) and procs.kill(int(entry["pid"]), entry.get("token"))


def release(index_settings: Settings, role: str, user: list) -> bool:
    """Take `user` off the role's server, and stop it when it's `auto_stop` and nobody else uses it.

    It returns True when it stopped the server. When other runs are still using it, a tie this
    process made to it (procs.tie_to_me) is undone, so this process dying later doesn't take their
    server.
    """
    with _Lock(index_settings):
        data = _read(index_settings)
        entry = data.get(role)
        if not entry:
            return False
        if not _entry_alive(entry):
            data.pop(role)
            _write(index_settings, data)
            return False
        entry["users"] = [live_user for live_user in _live_users(entry)
                          if list(live_user) != list(user)]
        if entry.get("auto_stop") and not entry["users"]:
            data.pop(role)
            _write(index_settings, data)
            stopped = procs.kill(int(entry["pid"]), entry.get("token"))
            procs.untie(int(entry["pid"]))
            return stopped
        _write(index_settings, data)
        if entry["users"]:
            procs.untie(int(entry["pid"]))
        return False


def release_dead(index_settings: Settings, user: list) -> list[str]:
    """Stop the servers a dead run left behind, and return the roles stopped.

    `user` ([pid, token]) was a run that died without releasing its servers (one a scheduler
    killed, say). Each server that run was using stops when it's `auto_stop` and no live run
    uses it any more. A server from `serve` (not `auto_stop`) or one still in use stays.
    """
    stopped = []
    with _Lock(index_settings):
        data = _read(index_settings)
        for role in list(data):
            entry = data[role]
            if not _entry_alive(entry):
                data.pop(role)
                continue
            if list(user) not in [list(entry_user) for entry_user in entry.get("users") or []]:
                continue
            entry["users"] = _live_users(entry)
            if not entry.get("auto_stop") or entry["users"]:
                continue
            data.pop(role)
            if procs.kill(int(entry["pid"]), entry.get("token")):
                stopped.append(role)
        _write(index_settings, data)
    return stopped


def _is_abandoned(entry: dict) -> bool:
    """Say whether a live server is `auto_stop`, done starting and used by no live run."""
    starting = entry.get("starting") and _start_live(entry)
    return bool(entry.get("auto_stop")) and not starting and not _live_users(entry)


def stop_abandoned(index_settings: Settings) -> list[str]:
    """Stop each server that no live run is using, and return the roles stopped.

    A run killed outright never calls release(), and on the Mac there's no job object to take its
    servers along, so they linger until a later run replaces them. The gateway calls this as it
    starts. It works like release_dead() for runs whose pid nobody kept: a server stops only when
    it's `auto_stop`, its start isn't still under way and no live run is using it, so a server
    from `serve` always stays.
    """
    if not index_settings.servers_file.exists():
        return []
    stopped = []
    with _Lock(index_settings):
        servers_before = _read(index_settings)
        servers_after = {}
        for role, entry in servers_before.items():
            if not _entry_alive(entry):
                continue
            if not _is_abandoned(entry):
                servers_after[role] = {**entry, "users": _live_users(entry)}
            elif procs.kill(int(entry["pid"]), entry.get("token")):
                stopped.append(role)
        if servers_after != servers_before:
            _write(index_settings, servers_after)
    return stopped


def status(index_settings: Settings) -> dict:
    """Return what `serve --status` shows for each role, read without the lock."""
    data = _read(index_settings)
    statuses = {}
    for role in ROLES:
        entry = data.get(role) or {}
        url = _url(index_settings, role)
        statuses[role] = {"up": healthy(url), "serving": serving_model(url),
                          "ours": _entry_alive(entry), "auto_stop": entry.get("auto_stop"),
                          "users": len(_live_users(entry)) if entry else 0,
                          "port": _port(index_settings, role),
                          "model": str(_model(index_settings, role))}
    return statuses


class Servers:
    """Make sure the roles' servers are up for this run, and release them on exit.

    A server is stopped on exit only when it's `auto_stop` and this run was its last user.
    """

    def __init__(self, index_settings: Settings, roles: list[str], options: StartOptions):
        """Remember the roles and how to start them, with this process as their user.

        The user is always this process, so a `user` in the options is replaced, never used.
        """
        self.index_settings, self.roles = index_settings, roles
        self.options = replace(options, user=procs.identify_this_process())
        self.up: dict[str, bool] = {}

    def __enter__(self) -> "Servers":
        """Start each role's server, and record in `up` which ones came up."""
        options = self.options
        for role in self.roles:
            self.up[role] = start(self.index_settings, role, wait=options.wait, log=options.log,
                                  user=options.user, keep=options.keep, tie=options.tie)
        return self

    def __exit__(self, *exc) -> None:
        """Release every server that came up."""
        for role, ok in self.up.items():
            if ok:
                release(self.index_settings, role, self.options.user)
