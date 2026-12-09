"""The servers.json lock under 30 seconds of load from four processes, with holders that "die".

Skipped unless BONSAI_SLOW=1, since each case runs for 30 seconds. It stresses the lock with
asserts: a run made 4,671 acquisitions with no double holder. The lock is index.server._Lock,
which sits on common/pidlock.py.

A simulated death leaves the lock file naming a pid that isn't running and drops this process's
own hold (the thread lock, pidlock's memory of it, and the context manager, which is kept alive so
its cleanup never runs). That is what the other processes would see after a real death. Inside the
lock each worker creates a sentinel file with O_EXCL: a create that fails means two holders.

What each case proves:
- "one thread each": four processes never hold the lock together, through about 1,300 takeovers
  of a dead holder's file and about 3,100 ordinary releases that delete the file.
- "two threads each": the same with eight takers, two per process, so the thread lock inside
  _Lock is in play as well.
- "every release marks": every ordinary release has its delete refused, so it goes down
  pidlock's `_mark_released` path and the next taker has to clear a "released" file. The first
  two cases never reach that path: in them the delete works within its first few tries.

What it doesn't prove. With every live holder treated as dead it fails within 30 seconds (138
double holders, 2026-11-22), so it does catch a lock that stops excluding. With only the "does the
file still name the dead holder" re-check taken out of `_remove_dead`, it still passed, so it is
blind to that narrower race, which needs a taker to act on a stale judgement inside a few
microseconds. tests/common/test_pidlock.py covers that one by hand
(test_two_takers_never_remove_a_fresh_lock).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from common import pidlock

pytestmark = pytest.mark.skipif(os.environ.get("BONSAI_SLOW") != "1", reason="set BONSAI_SLOW=1")

REPO = Path(__file__).resolve().parents[2]
PROCESSES = 4
SECONDS = 30
MIN_ACQUISITIONS = 200      # a floor far under what any machine manages, so an idle run still fails
MIN_MARKED = 100            # the same for releases that went down the marker path
DEAD_PID = 4000001

WORKER = textwrap.dedent("""
    import json, os, random, sys, threading, time
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from common import pidlock
    from index import server
    from index.settings import Settings

    state, seconds, thread_count = Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    always_mark = sys.argv[5] == "mark"
    index_settings = Settings(vault=state, state=state, llama_server=state / "x",
                              embed_model=state / "m", rerank_model=None)
    server.LOCK_WAIT = 20.0
    sentinel = state / "inside"
    never_finalized = []
    marked = []
    releasing = threading.local()
    real_unlink, real_release, real_mark = pidlock._unlink, pidlock._release, pidlock._mark_released


    def unlink_refused_while_releasing(path):
        # Only the release's own delete is refused. A taker clearing a dead or released file, and
        # _Lock's own cleanup, still delete for real, or nothing would ever be cleared.
        if getattr(releasing, "now", False):
            return False
        return real_unlink(path)


    def release_through_the_marker(path, mine, log):
        releasing.now = True
        try:
            real_release(path, mine, log)
        finally:
            releasing.now = False


    def counted_mark(path, mine):
        written = real_mark(path, mine)
        if written:
            marked.append(1)
        return written


    if always_mark:
        pidlock._unlink = unlink_refused_while_releasing
        pidlock._release = release_through_the_marker
    pidlock._mark_released = counted_mark


    def die_holding(lock):
        # Leave the file naming a dead process and forget the hold, as a killed run would.
        failed = 0
        try:
            lock.path.write_text(json.dumps({"pid": %(dead_pid)d, "token": "1234"}),
                                 encoding="utf-8")
        except OSError:
            failed = 1
        never_finalized.append(lock._cm)
        pidlock._held.discard(pidlock._key(lock.path))
        lock._cm = None
        lock._thread_lock.release()
        return failed


    def work(stats):
        deadline = time.time() + seconds
        while time.time() < deadline:
            lock = server._Lock(index_settings)
            try:
                lock.__enter__()
            except server.ServerError:
                stats["timeouts"] += 1
                continue
            except Exception as error:
                name = type(error).__name__
                stats["errors"][name] = stats["errors"].get(name, 0) + 1
                continue
            stats["acquisitions"] += 1
            try:
                os.close(os.open(sentinel, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                alone = True
            except FileExistsError:
                stats["double_holders"] += 1
                alone = False
            time.sleep(0.002)
            if alone:
                try:
                    os.unlink(sentinel)
                except OSError:
                    stats["sentinel_stuck"] += 1
            if random.random() < 0.3:
                stats["deaths"] += 1
                stats["death_writes_failed"] += die_holding(lock)
            else:
                try:
                    lock.__exit__(None, None, None)
                except Exception as error:
                    name = type(error).__name__
                    stats["errors"][name] = stats["errors"].get(name, 0) + 1


    def new_stats():
        return {"acquisitions": 0, "double_holders": 0, "timeouts": 0, "deaths": 0,
                "death_writes_failed": 0, "sentinel_stuck": 0, "marked_released": 0, "errors": {}}


    all_stats = [new_stats() for _ in range(thread_count)]
    threads = [threading.Thread(target=work, args=(stats,)) for stats in all_stats]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    all_stats[0]["marked_released"] = len(marked)
    print(json.dumps(all_stats), flush=True)
    os._exit(0)      # skip interpreter cleanup, so the never-finalized holds stay that way
""") % {"dead_pid": DEAD_PID}

COUNTERS = ("acquisitions", "double_holders", "timeouts", "deaths", "death_writes_failed",
            "sentinel_stuck", "marked_released")


def run_workers(tmp_path: Path, threads_each: int, release: str) -> tuple[Path, list[dict]]:
    """Run the worker in PROCESSES processes at once, and return the state folder and every stat."""
    script = tmp_path / "lock_stress_worker.py"
    script.write_text(WORKER, encoding="utf-8")
    state = tmp_path / "state"
    (state / "index").mkdir(parents=True)
    command = [sys.executable, "-I", str(script), str(REPO), str(state), str(SECONDS),
               str(threads_each), release]
    workers = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for _ in range(PROCESSES)]
    stats: list[dict] = []
    for worker in workers:
        printed, errors = worker.communicate(timeout=SECONDS + 120)
        assert worker.returncode == 0, errors[-2000:]
        stats += json.loads(printed.strip().splitlines()[-1])
    return state, stats


def total(stats: list[dict], name: str) -> int:
    """Add one counter up across every worker thread."""
    return sum(one[name] for one in stats)


@pytest.mark.parametrize("threads_each, release", [(1, "delete"), (2, "delete"), (1, "mark")],
                         ids=["one thread each", "two threads each", "every release marks"])
def test_four_processes_never_hold_the_lock_together(tmp_path, threads_each, release):
    """Check that four processes never hold the lock together, under load."""
    state, stats = run_workers(tmp_path, threads_each, release)
    summary = {name: total(stats, name) for name in COUNTERS}
    print(f"lock stress, {PROCESSES} processes x {threads_each} threads, {SECONDS} s, "
          f"release by {release}: {summary}")

    assert summary["double_holders"] == 0, summary
    assert [one["errors"] for one in stats if one["errors"]] == [], stats
    assert summary["timeouts"] == 0, summary
    assert summary["sentinel_stuck"] == 0, summary
    assert summary["acquisitions"] >= MIN_ACQUISITIONS, summary
    assert summary["deaths"] > 0, summary                      # the takeover path really ran
    assert all(one["acquisitions"] > 0 for one in stats), stats   # nobody was starved out
    if release == "mark":
        assert summary["marked_released"] >= MIN_MARKED, summary   # the marker path really ran

    lock = state / "index" / "servers.lock"
    assert not pidlock.held(lock), lock.read_text(encoding="utf-8")
    leftovers = [entry.name for entry in (state / "index").iterdir() if "takeover" in entry.name]
    assert leftovers == []
    assert not (state / "inside").exists()
