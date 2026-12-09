"""Lock files that belong to a live process.

    with pid_lock(Path(state) / "capture.lock", max_age=12 * 3600, log=print) as got:
        if not got:
            ...   # another live process holds it

The file holds {"pid", "token", "since"}, where the token is the process's start time
(index/procs.py), so a reused pid is never mistaken for the holder. A lock is taken over when its
holder is gone. Leaving unlinks the file only when it still names this process. When the file
can't be deleted, leaving overwrites it with {"pid", "token": "released"}, which no running process
matches, so the next taker clears it as soon as no other process has the file open. A caller can
add fields of its own to the file (`extra`); the dream lock adds `started`.

The backstop for a hung holder: when the holder still runs but its lock is older than `max_age`
seconds, the taker stops that process (procs.kill, which checks the token, so it never stops a
process that only reuses the pid), logs one loud line naming the pid, and takes over. Without
`max_age` a live holder is never touched.

Files written before 2026-11-20 hold a bare pid (capture.lock) or {"pid", "started"} (the dream
lock), with no token. Those count as held while that pid runs and the file is younger than
`legacy_stale` seconds, the age rule they were written under. They are never killed.

The races:
  - The holder lets go between our create and our read: the read finds nothing, and we try again.
  - A file another process has open can't be deleted on Windows, and a file being deleted can't
    be created: a PermissionError counts as "held right now" and the create is tried again.
  - Two processes find the same dead holder: a short-lived guard file (`<lock>.takeover`, made with
    O_EXCL) lets one remove the dead lock, and only if the file still names that dead holder. The
    normal create then picks the winner. A guard left by a taker that died is renamed to a name of
    its own before it's deleted, and deleted only when the renamed file is the one judged stale.
  - A release that couldn't remove its own file (Windows kept it open, say) marks it released
    (_mark_released). Only when that write fails too does the file still name this process, and
    then this process takes it back next time unless it really holds it right now.
  - One lock file reached through two spellings of its folder (a junction, a symlink, an 8.3 short
    name) is one lock: this process remembers what it holds by the file's real path (_key).
  - The lock is between processes. Inside one process a second taker is refused while the first
    holds the lock or is still letting go, but threads that share a lock need a lock of their own
    around it, as index/server._Lock has.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from pathlib import Path

from index import procs

# A lock with no token that's older than this is from a crash (the old capture rule).
LEGACY_STALE = 3 * 3600
# An empty or unreadable file younger than this belongs to a holder that's still writing it.
EMPTY_GRACE = 60
ATTEMPTS = 5
# The token a release writes when it can't delete its own lock file.
RELEASED = "released"

# The locks this process holds right now, by real path, case folded.
_held: set[str] = set()


def _key(path: Path) -> str:
    """Return the name this process remembers a held lock by: its real path, case folded.

    The key used to be the path as spelled, so a second spelling of the same file (a junction, a
    symlink, a Windows 8.3 short name) looked like a lock left over from an earlier release, and
    this process took it back while it still held it.
    """
    return os.path.normcase(os.path.realpath(path))


def read(path: Path) -> dict | None:
    """Return the lock's holder as {"pid", "token"}, or None when there's no file.

    An empty or unreadable file gives {}.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:  # On Windows this means the file is open elsewhere, so someone is there.
        return {}
    except UnicodeDecodeError:
        # Bytes that aren't UTF-8 are a file nobody can read, the same as an empty one. Without
        # this the error came out of every attempt to take the lock, for good: "UnicodeDecodeError:
        # 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte" (2026-11-22).
        return {}
    return _holder(text)


def _holder(text: str) -> dict:
    """Return the holder a lock file's text names as {"pid", "token"}, or {} when it names none."""
    text = text.strip()
    if not text:
        return {}
    if text.isdigit():
        return {"pid": int(text), "token": None}
    try:
        data = json.loads(text)
        return {"pid": int(data["pid"]), "token": data.get("token")}
    except (ValueError, KeyError, TypeError):
        return {}


def _age(path: Path) -> float:
    """Return how many seconds ago the file was last written, or 0 when that can't be read."""
    try:
        return time.time() - Path(path).stat().st_mtime
    except OSError:
        return 0.0


def holder_alive(path: Path, info: dict, legacy_stale: float = LEGACY_STALE) -> bool:
    """Return True while the process that info names still runs.

    An empty file counts as alive for EMPTY_GRACE seconds, since its holder is still writing it.
    A holder with no token counts as alive while its pid runs and the file is younger than
    legacy_stale.
    """
    pid = info.get("pid")
    if not pid:
        return _age(path) < EMPTY_GRACE
    token = info.get("token")
    if token:
        return procs.alive(int(pid), token)
    return procs.start_token(int(pid)) is not None and _age(path) < legacy_stale


def held(path: Path, legacy_stale: float = LEGACY_STALE) -> bool:
    """Return True when a live process holds the lock at path."""
    info = read(path)
    return info is not None and holder_alive(path, info, legacy_stale)


def _unlink(path: Path) -> bool:
    """Remove the file, trying again briefly while Windows says another process has it open.

    It returns True when it removed the file, and it never raises.
    """
    for _ in range(10):
        try:
            Path(path).unlink()
            return True
        except FileNotFoundError:
            return False
        except PermissionError:
            time.sleep(0.05)
        except OSError:
            return False
    return False


def _identity(path: Path):
    """Return what tells one version of a file from another: its inode, write time and size."""
    file_stat = Path(path).stat()
    return file_stat.st_ino, file_stat.st_mtime_ns, file_stat.st_size


def _break_stale_guard(guard: Path) -> None:
    """Remove a takeover guard left by a taker that died, without ever removing a fresh one.

    It renames the guard to a name of its own, then deletes it only if the renamed file is the one
    judged stale.
    """
    try:
        judged = _identity(guard)
    except OSError:
        return
    if time.time() - judged[1] / 1e9 <= EMPTY_GRACE:
        return
    mine = guard.with_name(f"{guard.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stale")
    try:
        os.rename(guard, mine)
    except OSError:
        return  # Someone else got there first.
    try:
        same = _identity(mine) == judged
    except OSError:
        return
    if same:
        _unlink(mine)
        return
    with contextlib.suppress(OSError):  # A fresh guard came in between, so give it back.
        if not guard.exists():
            os.rename(mine, guard)


def _remove_dead(path: Path, dead: dict, legacy_stale: float) -> None:
    """Delete the lock if it still names the dead holder `dead`, under the takeover guard."""
    guard = Path(str(path) + ".takeover")
    try:
        descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except (FileExistsError, PermissionError):
        _break_stale_guard(guard)
        return
    os.close(descriptor)
    try:
        now = read(path)
        if now is not None and now == dead and not holder_alive(path, now, legacy_stale):
            _unlink(path)
    finally:
        _unlink(guard)


def _say(log, line: str) -> None:
    """Pass the line to log when there is one, and ignore any error from it."""
    if log:
        with contextlib.suppress(Exception):
            log(line)


def _mark_released(path: Path, mine: dict) -> bool:
    """Overwrite this process's own lock file with a marker that reads as a dead holder.

    It returns True when the marker was written, and it never creates a file or touches a lock
    that names another holder. Windows refuses to delete a file a reader has open ("PermissionError:
    [WinError 32] The process cannot access the file because it is being used by another process",
    reproduced 2026-11-22) but lets it be written, so a release that couldn't delete used to leave
    a live holder's name behind: 15 times in 120 releases.
    """
    marker = json.dumps({"pid": mine["pid"], "token": RELEASED})
    try:
        with open(path, "r+", encoding="utf-8") as handle:
            text = handle.read()
            if _holder(text) != mine:
                return False
            # Padding to the old length replaces the text in one write, so no reader sees a mix.
            handle.seek(0)
            handle.write(marker.ljust(len(text)))
            handle.truncate()
    except (OSError, ValueError):
        return False
    return True


def _release(path: Path, mine: dict, log) -> None:
    """Let go of a lock on the way out: delete the file, but only when it still names this process.

    A file that can't be deleted is marked released instead, and a file that names another holder
    is left alone.
    """
    now = read(path)
    if now == mine:
        if _unlink(path):
            return
        if _mark_released(path, mine):
            _say(log, f"lock: couldn't remove {path.name} on the way out, so it was marked "
                      f"released; the next run that wants it clears it")
            return
        _say(log, f"lock: couldn't remove {path.name} on the way out; this process takes "
                  f"it back next time, any other once this process ends")
    elif now not in (None, {}):
        _say(log, f"lock: {path.name} names pid {now.get('pid')} on the way out, so it was "
                  f"left alone")


def _let_go(path: Path, mine: dict, key: str, log) -> None:
    """Release the lock file, and only then forget that this process held it.

    Forgetting first let a second taker in this process see a lock that named this process and
    that it didn't hold, take it back, and have this release delete or mark it from under them.
    """
    try:
        _release(path, mine, log)
    finally:
        _held.discard(key)


def _this_process_holder() -> dict:
    """Return how a lock file names this process: its pid and its start token."""
    this_process = procs.identify_this_process()
    return {"pid": this_process[0], "token": this_process[1]}


def _clear_busy_lock_unless_held(path: Path, legacy_stale: float, max_age: float | None,
                                 log) -> bool:
    """Clear a lock file that's already there, and return True when a live holder keeps it.

    It returns False when the caller should try to create the file again: the holder let go, the
    file still named this process from an earlier release, or the holder was dead or has just been
    stopped as a hung run.
    """
    holder = read(path)
    if holder is None:  # The holder let go just now, so try again.
        return False
    mine = _this_process_holder()
    if holder == mine and _key(path) not in _held:
        _say(log, f"lock: {path.name} still named this process from an earlier release; "
                  f"taking it back")
        _unlink(path)
        return False
    if holder_alive(path, holder, legacy_stale):
        age = _age(path)
        if not (max_age and holder.get("token") and holder != mine and age > max_age):
            return True
        _say(log, f"lock: STOPPING pid {holder['pid']}, which has held {path.name} for "
                  f"{age / 3600:.1f} hours (over the {max_age / 3600:.0f} hour limit), "
                  f"and taking over")
        if not procs.kill(int(holder["pid"]), holder["token"]):
            _say(log, f"lock: pid {holder['pid']} was gone by the time it was stopped")
    _remove_dead(path, holder, legacy_stale)
    time.sleep(0.02)
    return False


@contextlib.contextmanager
def pid_lock(path: Path, legacy_stale: float = LEGACY_STALE, max_age: float | None = None,
             log=None, extra: dict | None = None):
    """Take the lock at path for a with block, yielding True when it's held.

    It yields False when a live process holds it, or when it still hasn't got the lock after
    ATTEMPTS tries. max_age, in seconds, turns on the hung-holder backstop, log(line) gets the
    lines worth keeping, and extra is more fields to write into the file beside the pid, the
    token and `since`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mine = _this_process_holder()
    key = _key(path)
    for _ in range(ATTEMPTS):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            if _clear_busy_lock_unless_held(path, legacy_stale, max_age, log):
                yield False
                return
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({**mine, "since": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})},
                      handle)
        _held.add(key)
        try:
            yield True
        finally:
            _let_go(path, mine, key, log)
        return
    yield False
