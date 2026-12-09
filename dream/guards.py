"""Keep the night job's guards and state: the STOP file, the lock, the cost cap and the run log.

State lives under BONSAI_STATE/dream/, outside the vault and outside git:

    dream/lock              one run at a time (common/pidlock.py: pid plus start token, taken
                            over once its process is gone; the night and the update stop a
                            hung holder first, after BONSAI_LOCK_MAX_HOURS)
    dream/STOP              if it exists, nothing runs (and the same goes for
                            "0 Inbox/STOP dream.md" in the vault)
    dream/spend.json        {"2026-11-18": 0.42, "2026-11-18 rehearsal": 0.29, ...} dollars spent
                            per line, for the caps: the real night run's line is its run date, and
                            rehearsals and the profile each have a line of their own
    dream/spend.lock        held for the moment Budget.add reads and writes spend.json
    dream/night.log         one line per event, scrubbed
    dream/rehearsed.json    set after a clean run on a copy, with the commit it ran on; the real
                            vault is refused before that, and again once dream/ changes
                            (rehearsal_problem)
    dream/                  per-vault state for the real vault: state.json, proposals/,
                            vault-history
    dream/copy-<id>/        the same for any other vault (a copy), so a copy run never moves the
                            real vault's watermark
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from common import config, pidlock
from common.config import DEFAULT_LOCK_MAX_HOURS, REPO
from common.notes import write_text_atomic
from common.scrub import scrub_obj, scrub_text

LOCK_STALE_HOURS = 6        # Only for a lock file from older code, with no start token.
SPEND_LOCK_WAIT = 5.0       # Seconds Budget.add waits for spend.lock.
SPEND_LOCK_STALE = 30.0     # Seconds; an older spend.lock was left by a run that died mid-write.
DEFAULT_CAP_USD = 1.00
VAULT_STOP = Path("0 Inbox") / "STOP dream.md"


class Refused(RuntimeError):
    """A guard said no (STOP file, lock held, cap reached, real vault before a copy run)."""


# --- paths ----------------------------------------------------------------------------------

def dream_root(state: Path) -> Path:
    """Return BONSAI_STATE/dream, where the dream keeps its state."""
    return Path(state) / "dream"


def same_path(first: Path, second: Path) -> bool:
    """Return whether two paths name the same place, ignoring letter case where the system does."""
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))


def vault_state_dir(state: Path, vault: Path, real_vault: Path) -> Path:
    """Return the vault's state folder: dream/ for the real vault, dream/copy-<id>/ for others."""
    root = dream_root(state)
    if same_path(vault, real_vault):
        return root
    tag = hashlib.sha256(os.path.normcase(os.path.abspath(vault)).encode()).hexdigest()[:8]
    return root / f"copy-{tag}"


def history_dir(state: Path, vault: Path, real_vault: Path) -> Path:
    """Return the snapshot git folder, which is BONSAI_STATE/vault-history for the real vault.

    The snapshots stay outside the vault, so a sync client never uploads the git folder.
    """
    if same_path(vault, real_vault):
        return Path(state) / "vault-history"
    return vault_state_dir(state, vault, real_vault) / "vault-history"


@dataclass(frozen=True)
class VaultPlaces:
    """Hold the three places a vault's dream files live: the vault, its state and its snapshots."""

    vault_root: Path
    vault_state_dir: Path
    git_dir: Path

    @classmethod
    def locate(cls, state: Path, vault_root: Path, real_vault: Path) -> "VaultPlaces":
        """Return the places for a vault, which is the real one or a copy of it."""
        return cls(Path(vault_root), vault_state_dir(state, vault_root, real_vault),
                   history_dir(state, vault_root, real_vault))


# --- json state -----------------------------------------------------------------------------

def load_json(path: Path, default):
    """Read a JSON file, or return `default` when the file isn't there."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_json(path: Path, data) -> None:
    """Scrub secrets out of the data and write it as JSON, replacing the file in one step.

    The scrub renames a dict key that holds a secret to "[REDACTED:NAME]", which no later lookup by
    the original text can find, so a run that loads, misses and adds the raw key again used to get
    " (2)", " (3)" and one more entry per run. Now a raw key that scrubs to a redacted name
    already in the same dict, wherever that entry came from, replaces it and takes its place. That
    goes by position, so even a different secret replaces the entry and its value is gone, which
    code that walks the state (like month_counts in dream/filter.py) can lose. Two different raw
    keys saved together both stay, numbered as common/scrub.py numbers them.
    """
    clean = scrub_obj(_without_replaced_redactions(data, {}))
    write_text_atomic(path, json.dumps(clean, indent=1, ensure_ascii=False) + "\n")


def _without_replaced_redactions(data, scrubbed_keys: dict[str, str]):
    """Return a copy of the data with each raw secret key in the place of the entry it replaces.

    It looks inside lists and dicts too, because the rule holds for every dict in the data.
    `scrubbed_keys` remembers what each string key scrubbed to for the whole call, because a big
    state file repeats the same keys in many dicts and scrub_text is slow.
    """
    if isinstance(data, list):
        return [_without_replaced_redactions(item, scrubbed_keys) for item in data]
    if not isinstance(data, dict):
        return data
    names = {}
    for key in data:
        if isinstance(key, str):
            if key not in scrubbed_keys:
                scrubbed_keys[key] = scrub_text(key)
            names[key] = scrubbed_keys[key]
    replaced = _replaced_redactions(names)
    placed = set(replaced.values())
    copy = {}
    for key, value in data.items():
        if key in placed:
            continue    # It was already written at the position of the entry it replaces.
        if key in replaced:
            key = replaced[key]
            value = data[key]
        copy[key] = _without_replaced_redactions(value, scrubbed_keys)
    return copy


def _replaced_redactions(names: dict[str, str]) -> dict[str, str]:
    """Return {redacted key: raw key that replaces it} for one dict.

    `names` maps each string key of the dict to what the scrub makes of it. A redacted name that
    N raw keys scrub to gives up its first N entries (the plain name, then " (2)",
    " (3)"), handed to the raw keys in the dict's order, so a run that adds the same two raw secret
    keys every time finds them in the same two places and the file stops growing.
    """
    raw_keys: dict[str, list[str]] = {}
    for key, name in names.items():
        if name != key:
            raw_keys.setdefault(name, []).append(key)
    replaced = {}
    for name, keys in raw_keys.items():
        candidates = [name] + [f"{name} ({number})" for number in range(2, len(keys) + 1)]
        present = [candidate for candidate in candidates if names.get(candidate) == candidate]
        replaced.update(zip(present, keys))
    return replaced


# --- STOP -----------------------------------------------------------------------------------

def stop_files(state: Path, vault: Path) -> list[Path]:
    """Return the two STOP files: BONSAI_STATE/dream/STOP and "0 Inbox/STOP dream.md"."""
    return [dream_root(state) / "STOP", Path(vault) / VAULT_STOP]


def check_stop(state: Path, vault: Path) -> None:
    """Raise Refused when either STOP file is there."""
    for path in stop_files(state, vault):
        if path.exists():
            raise Refused(f"STOP file is there, so nothing runs: {path}")


# --- lock -----------------------------------------------------------------------------------

def lock_max_age(settings) -> float:
    """Return how many seconds a dream run may hold the lock before it counts as hung.

    It is BONSAI_LOCK_MAX_HOURS, the limit capture's lock and the night lock already use.
    """
    return getattr(settings, "lock_max_hours", DEFAULT_LOCK_MAX_HOURS) * 3600


class Lock:
    """Hold dream/lock for one run: `with Lock(state):` raises Refused while another run holds it.

    It is common/pidlock.py's lock: a holder that still runs is never taken over by age alone, and
    leaving removes the file only when it still names this process. `max_age` (seconds) turns on
    pidlock's backstop for a hung holder: every dream night and the daily update pass it,
    and `python -m dream.apply` and the profile lock don't. The file also carries `started`, which
    older code reads, so a checkout on that code respects this lock for LOCK_STALE_HOURS.
    """

    def __init__(self, state: Path, now: datetime.datetime | None = None,
                 max_age: float | None = None, say=None):
        """Work out where the lock file lives. Nothing is taken until the `with` starts."""
        self.state = Path(state)
        self.path = dream_root(state) / "lock"
        self.now = now or datetime.datetime.now()
        self.max_age = max_age
        self.say = say
        self._holding: contextlib.ExitStack | None = None

    def __enter__(self):
        """Take the lock, or raise Refused when a live process holds it."""
        # filter.profile_lock() points `path` at a file of its own after __init__, so the path is
        # read here and never earlier.
        holding = contextlib.ExitStack()
        taken = holding.enter_context(pidlock.pid_lock(
            self.path, legacy_stale=LOCK_STALE_HOURS * 3600, max_age=self.max_age, log=self._say,
            extra={"started": self.now.isoformat(timespec="seconds")}))
        if not taken:
            holding.close()
            raise Refused(f"another dream run holds the lock: {self.path}")
        self._holding = holding
        return self

    def _say(self, line: str) -> None:
        """Pass one of pidlock's lines to the caller's log, or to dream/night.log without one."""
        if self.say is not None:
            self.say(line)
        else:
            log(self.state, line)

    def __exit__(self, *exc):
        """Let go of the lock. An error raised inside the `with` block carries on."""
        holding, self._holding = self._holding, None
        if holding is not None:
            holding.close()
        return False


# --- cost cap -------------------------------------------------------------------------------

def read_cap(key: str, value: str, fallback: float, say, job: str) -> float:
    """Return the dollar cap a setting names, or `fallback` when it's unset or isn't an amount.

    A value that isn't an amount gets a warning line that names the fallback, so a typo in .env
    shows in the night log and never stops the night. `job` starts the line ("night" or "update").
    """
    amount, problem = config.parse_dollars(key, value)
    if problem:
        say(f"{job}: warning, {problem}; using ${fallback:.2f}")
    if amount is None:
        return fallback
    return amount


class Budget:
    """Hold the dollar cap of one line of spend.json, for every claude call that spends from it.

    `day` is the line's key: the run date for the real night run, and "<date> rehearsal",
    "<date> rehearsal" or "<date> profile" for the jobs with lines of their own.
    """

    MIN_CALL_USD = 0.05   # No call starts with less than this left.

    def __init__(self, state: Path, day: str, cap_usd: float = DEFAULT_CAP_USD):
        """Point at spend.json and remember the line's key and its cap."""
        self.path = dream_root(state) / "spend.json"
        self.day = day
        self.cap = float(cap_usd)

    def spent(self) -> float:
        """Return the dollars spent from this line so far."""
        return float(load_json(self.path, {}).get(self.day, 0.0))

    def remaining(self) -> float:
        """Return what's left of the cap, never below zero."""
        return max(0.0, self.cap - self.spent())

    def can_call(self) -> bool:
        """Return whether at least MIN_CALL_USD is left, so a call may start."""
        return self.remaining() >= self.MIN_CALL_USD

    def add(self, usd: float) -> None:
        """Add `usd` to this line of the ledger.

        The read and the write happen under spend.lock, because every key shares one file. Without
        it, two jobs adding at once (the night job and a profile run, say) each write back what they
        read, and one charge is lost.
        """
        with _ledger_lock(self.path.with_name("spend.lock")):
            data = load_json(self.path, {})
            data[self.day] = round(float(data.get(self.day, 0.0)) + float(usd or 0.0), 6)
            save_json(self.path, data)


def _lock_age(path: Path) -> float | None:
    """Return how many seconds ago the file last changed, or None when it can't be read."""
    try:
        return time.time() - Path(path).stat().st_mtime
    except OSError:
        return None


def _break_stale(path: Path) -> None:
    """Remove a spend.lock left by a run that died.

    It's renamed to a name of its own first and deleted only when the renamed file is still the old
    one, so two takers never delete a fresh lock the other just made.
    """
    mine = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stale")
    try:
        os.rename(path, mine)
    except OSError:
        return
    age = _lock_age(mine)
    if age is None or age > SPEND_LOCK_STALE:
        with contextlib.suppress(OSError):
            mine.unlink()
        return
    with contextlib.suppress(OSError):   # A fresh lock came in between, so give it back.
        if not path.exists():
            os.rename(mine, path)
            return
        mine.unlink()


@contextlib.contextmanager
def _ledger_lock(path: Path):
    """Hold `path` (made with O_EXCL) for a short read and write, and yield whether it was taken.

    It waits up to SPEND_LOCK_WAIT seconds, and a lock older than SPEND_LOCK_STALE is taken over.
    When the wait runs out on a fresh lock, the write goes ahead without it: the call behind it is
    already paid for, and leaving the charge off the ledger would do more harm to the cap than the
    rare lost update.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + SPEND_LOCK_WAIT
    got = False
    while True:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            got = True
            break
        except (FileExistsError, PermissionError):   # Windows raises PermissionError mid-delete.
            pass
        age = _lock_age(path)
        if age is not None and age > SPEND_LOCK_STALE:
            _break_stale(path)
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)
    try:
        yield got
    finally:
        if got:
            with contextlib.suppress(OSError):
                path.unlink()


# --- the copy gate --------------------------------------------------------------------------
#
# A rehearsal vouches for the code it ran, not for every later version. rehearsed.json
# stores the commit the copy run started on and anything uncommitted under the watched folders at
# that point. The real vault is refused when the rehearsal has no commit (the file from before
# 2026-11-19), ran on uncommitted watched code, names a commit this checkout can't find, or when a
# watched folder differs between that commit and HEAD, or has uncommitted changes now. The check
# compares the files, not the history, so a merge or a squash that leaves them the same still
# passes.
# common/ is watched too because dream/ imports it, so a change there changes what the night runs.

WATCHED = ("dream", "common")    # The folders where a change needs a new rehearsal.
WATCHED_NAMES = " or ".join(f"{folder}/" for folder in WATCHED)


def folder_of(repo_path: str) -> str:
    """Return the top folder of a repo-relative path with its slash, like "dream/"."""
    return repo_path.replace("\\", "/").split("/", 1)[0] + "/"


class GitError(RuntimeError):
    """Raised when git doesn't run or fails."""


def _git(repo: Path, *args: str) -> str:
    """Run git in the repo and return its output, raising GitError when it doesn't run or fails."""
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise GitError(f"git didn't run: {type(error).__name__}") from error
    if done.returncode != 0:
        raise GitError(f"git {args[0]} failed: {done.stderr.strip()[:200]}")
    return done.stdout


def code_state(repo: Path | None = None) -> dict:
    """Return the checkout's HEAD and its uncommitted or untracked paths under WATCHED.

    The dict's keys are "commit" and "dirty". It raises GitError when git can't tell.
    """
    repo = Path(repo or REPO)
    commit = _git(repo, "rev-parse", "HEAD").strip()
    dirty = [line[3:].strip() for line in
             _git(repo, "status", "--porcelain", "--untracked-files=all", "--",
                  *WATCHED).splitlines()
             if line.strip()]
    return {"commit": commit, "dirty": dirty}


def rehearsed(state: Path) -> bool:
    """Return whether rehearsed.json says a copy run finished cleanly, whatever code it ran on."""
    return bool(load_json(dream_root(state) / "rehearsed.json", {}).get("ok"))


def mark_rehearsed(state: Path, copy: Path, when: str, code: dict | None = None) -> None:
    """Record a clean copy run and the code it ran on.

    `code` comes from code_state at the run's start, and is worked out now when it isn't given.
    When git can't tell, the commit is left empty, so the gate stays closed.
    """
    if code is None:
        try:
            code = code_state()
        except GitError as error:
            code = {"commit": None, "dirty": [], "git_error": str(error)}
    save_json(dream_root(state) / "rehearsed.json",
              {"ok": True, "copy": str(copy), "when": when, **code})


def rehearsal_problem(state: Path, repo: Path | None = None) -> str | None:
    """Return why the real vault can't run this code yet, or None when the rehearsal covers it."""
    rerun = "run python -m dream.night --on-copy first"
    info = load_json(dream_root(state) / "rehearsed.json", {})
    if not info.get("ok"):
        return f"the real vault waits for one clean run on a copy: {rerun}"
    commit = str(info.get("commit") or "")
    if not commit:
        return (f"rehearsed.json names no commit "
                f"(it's from before rehearsals followed the code), so {rerun}")
    if info.get("dirty"):
        return (f"the rehearsal ran with uncommitted changes under {WATCHED_NAMES} "
                f"({len(info['dirty'])} files), "
                f"so it vouches for no commit: commit them, then {rerun}")
    repo = Path(repo or REPO)
    try:
        changed = [line for line in _git(repo, "diff", "--name-only", commit, "HEAD", "--",
                                   *WATCHED).splitlines() if line]
        now = code_state(repo)
    except GitError as error:
        return f"can't check the code against the rehearsal on {commit[:8]} ({error}), so {rerun}"
    if changed:
        return (f"{folder_of(changed[0])} changed since the rehearsal on {commit[:8]} "
                f"({len(changed)} files, {changed[0]} first), so {rerun}")
    if now["dirty"]:
        return (f"{folder_of(now['dirty'][0])} has uncommitted changes "
                f"({len(now['dirty'])} files, {now['dirty'][0]} first) "
                f"that no rehearsal ran, so commit them and {rerun}")
    return None


# --- log ------------------------------------------------------------------------------------

def log(state: Path, message: str, echo: bool = True) -> None:
    """Add a scrubbed line with the time to dream/night.log, and print it unless `echo` is off."""
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {scrub_text(message)}"
    path = dream_root(state) / "night.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
    if echo:
        print(line, flush=True)
