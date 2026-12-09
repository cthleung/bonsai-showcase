"""Run the night's steps in turn: the index, dream and the daily update, with checks around them.

    python -m night            (a scheduled task at 03:30 daily)

Steps, in order:
  1. index: `index build`, incremental (only notes that changed). Before it starts, the GPU is
     checked. When the embedding server isn't already up and the card has less than MIN_FREE_MB
     of VRAM free (another program that uses the GPU at night can fill most of a 16 GB card), the
     night waits, checking every GPU_POLL seconds, until BONSAI_NIGHT_GPU_UNTIL (06:30). A night
     that starts after that checks once. If the GPU never frees up, the build is skipped with one
     log line, and when the index is more than STALE_DAYS old, a warning line says so. When
     nvidia-smi is missing or doesn't answer, the build goes ahead (an unknown reading counts as
     no other user).
  2. dream: `dream.night`, only when BONSAI_NIGHT_DREAM=1. It applies the ticked digest boxes
     first, and refuses the real vault until a copy run has finished cleanly. It reads chats and
     writes a digest only on the weekdays in BONSAI_DREAM_PROPOSE_DAYS (every night when unset);
     on the other nights it applies the ticks and stops.
  3. update: `night.daily_update`, only when BONSAI_NIGHT_UPDATE=1. It posts one message set to the
     user's Discord webhook: what each step above did, the digest's proposals, and a few
     sentences on their day written from their own chat turns by the cheap model. It runs last,
     on a late night too, and its failure is its own.

Between the index and the dream, the night also looks for two things and logs a warning for each
(neither is a step, and neither can fail the night): a capture that has gone quiet, and files in
the vault that aren't notes (`vault/strays.py`, which lists new ones in the inbox once). After the
steps it cuts the logs to the time the user chose to keep (`common/retention.py`), and it tells
the user once about anything that needs them (`common/notify.py`).

The two times and the propose days are read leniently by config.load and checked here: a value
that isn't a time like 06:30 falls back to its default with a warning line, and propose days that
aren't weekdays mean every night, so a typo never stops capture.
The dream flag is off by default, and the log says so when the step is skipped for it. A night
that starts at or after BONSAI_NIGHT_LATEST_START (06:00; a PC that was off at 03:30) runs the
index and update steps only. `python -m night --any-time` turns that rule off for a run by hand.

A step that fails never stops the next one. At the end, any llama server the night left running
that wasn't up before it started is released (stopped when it's ours, `auto_stop`, and nobody else
uses it), so a server the user started with `index serve` stays up. A night that was killed leaves
its marker (BONSAI_STATE/night-run.json) behind, and the next night releases the servers it was
using before anything else.

The locks (common/pidlock.py: taken over only when the holder's process is gone):
  - BONSAI_STATE/night.lock for the whole run, so two nights never overlap. The night waits up
    to LOCK_WAIT seconds for it.
  - capture's lock (BONSAI_STATE/capture.lock) around dream, so capture never writes chats while
    it reads them. An hourly capture that starts then skips with one log line and the next hour
    catches up. The index step doesn't take it: notes are written whole
    (common/notes.write_text_atomic) and the next build picks up any note that changes.
  - dream also takes the dream lock itself, as it always does.

The log: one line per event in BONSAI_STATE/night-run.log, scrubbed. Dream keeps its own detail
in BONSAI_STATE/dream/night.log.

The run exits with 0 when no step failed (a step that's off or late, or an index build skipped for
the GPU, isn't a failure), with 1 when a step failed (dream refused by one of its guards counts
as failed, since the user turned it on and it didn't run), and with 2 when the night didn't run
because its lock stayed held.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
import re
import time
from pathlib import Path

from common import config, events, job_events, pidlock, retention
from common.notices import Findings, Problem
from index.vram import gpu_memory
from night.log_lines import write_line

LOG_NAME = "night-run.log"
LOCK_NAME = "night.lock"
MARKER_NAME = "night-run.json"
# The embedding server needs about 5.2 GB of VRAM (measured, index/server.py) and the build uses
# nothing else on the GPU. 6500 MiB free leaves about 1.3 GB over that for the CUDA context and
# the desktop moving around. On a 16 GB card that means skipping when more than about 9.6 GB is
# in use: the desktop alone used 3.9 GB on 2026-11-19, and another program's large model can fill
# the card to about 15 GB.
MIN_FREE_MB = 6500
GPU_POLL = 300          # This is how many seconds pass between GPU checks while that program runs.
STALE_DAYS = 2          # The index gets a warning line when it's older than this and didn't build.
QUIET_HOURS = 24        # Capture gets a warning line when no source has written a note this long.
STRAYS_SHOWN = 10       # This is how many of the vault's non-note files the warning line names.
# The night waits this many seconds for a lock, since an hourly capture takes a minute or two.
LOCK_WAIT = 600
LOCK_POLL = 15

OK, SKIPPED, FAILED = "ok", "skipped", "failed"
STEP_EVENTS = {OK: "step.done", SKIPPED: "step.skipped", FAILED: "step.failed"}
# The daily update's switch (BONSAI_NIGHT_UPDATE, read by night/daily_update.py) is off unless .env
# or the environment says one of these words, because the update sends text written from the
# user's chats to Discord.
ON_WORDS = {"1", "true", "yes", "on"}
UPDATE_FLAG = "BONSAI_NIGHT_UPDATE"
# The notice kinds the night finds itself. Each night that reaches its steps judges all four.
NIGHT_KINDS = ("step-failed", "refused", "stale", "quiet")


def log(state, line: str) -> None:
    """Write one scrubbed line to BONSAI_STATE/night-run.log, and print it for a run by hand."""
    write_line(state, LOG_NAME, line)


def clock_setting(value: str, default: str) -> str | None:
    """Return the setting as written when it's a time like 06:30, or None when it isn't one.

    The caller falls back to its default on None.
    """
    return value if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value or "") else None


def setting_value(name: str, env_file: Path = config.ENV_FILE) -> str:
    """Return a setting from the environment, else from the .env file, else "".

    The environment wins over the .env file, as with the Discord webhook. The night steps read their
    own switches and caps here rather than in common/config.py, because a change under common/
    sends the dream back to a copy run.
    """
    value = os.environ.get(name)
    if value is None:
        value = config.read_env_file(env_file).get(name, "")
    return value.strip()


def flag_on(flag: str, env_file: Path = config.ENV_FILE) -> bool:
    """Say whether a night step's switch is on: only when the flag is 1, true, yes or on.

    A step's switch is read here and not in the step's own module, so the switch works without
    importing a module that may not load.
    """
    return setting_value(flag, env_file).lower() in ON_WORDS


def update_on(env_file: Path = config.ENV_FILE) -> bool:
    """Say whether the night posts the daily update: only when BONSAI_NIGHT_UPDATE is 1."""
    return flag_on(UPDATE_FLAG, env_file)


def same_day_at(now: datetime, hhmm: str) -> datetime:
    """Return the clock time `hhmm` on the same day as `now`."""
    hour, minute = (int(part) for part in hhmm.split(":"))
    return now.replace(hour=hour, minute=minute, second=0, microsecond=0)


# --- what the steps read --------------------------------------------------------------------

def our_errors() -> tuple:
    """Return the error classes whose message is ours to log in full.

    Any other error is logged by its kind only, since its text can quote a note.
    """
    error_classes: list[type[Exception]] = [config.ConfigError]
    with contextlib.suppress(Exception):   # An index that won't import fails its own step.
        from index.build import BuildError
        error_classes.append(BuildError)
    with contextlib.suppress(Exception):   # An update that won't import fails its own step.
        from night.daily_update import UpdateError
        error_classes.append(UpdateError)
    return tuple(error_classes)


def index_last_build(index_settings) -> str | None:
    """Return when the index was last built, from its meta table, or None when there's no index."""
    if not index_settings.db_path.exists():
        return None
    from index import store
    database = store.connect(index_settings.db_path)
    try:
        return store.get_meta(database, "last_build")
    finally:
        database.close()


def newest_chat_notes(vault_root) -> dict[str, float]:
    """Return each capture source's newest chat note time, using capture's own reader."""
    from capture import status
    return status.newest_notes(vault_root)


def newest_notes_line(newest: dict[str, float]) -> str:
    """Return the newest note's date and time for each source, as one line for the log."""
    stamps = [f"{source} {datetime.fromtimestamp(stamp):%Y-%m-%d %H:%M}"
              for source, stamp in sorted(newest.items())]
    return ", ".join(stamps)


def vault_strays(vault_root) -> list[str]:
    """Return the vault's files that aren't notes, using the vault package's own check."""
    from vault import strays
    return strays.find_strays(vault_root)


def report_strays(bonsai_config, found: list[str]) -> list[str]:
    """Return the strays not reported before, after writing them in an inbox note.

    The record is saved only once the note is written, so a note that fails leaves them
    unreported for the next night, and an empty list clears the record.
    """
    from vault import strays
    fresh = strays.unreported(bonsai_config.state, found)
    if fresh:
        strays.write_notice(bonsai_config, fresh)
    strays.remember(bonsai_config.state, found)
    return fresh


# --- the night ------------------------------------------------------------------------------

@dataclass
class NightOptions:
    """Hold a night's options and every outside thing it uses, so the tests can pass fakes.

    A None in settings, build, servers, dream or capture_lock means the real one, which
    Night.load imports, and a None update_outside means the daily update's own.
    """

    settings: Callable | None = None
    build: Callable | None = None
    servers: object = None
    gpu: Callable = gpu_memory
    dream: Callable | None = None
    capture_lock: Callable | None = None
    last_build: Callable = index_last_build
    any_time: bool = False
    lock_wait: float = LOCK_WAIT
    poll: float = LOCK_POLL
    gpu_poll: float = GPU_POLL
    sleep: Callable = time.sleep
    now: Callable = datetime.now
    newest_notes: Callable = newest_chat_notes
    find_strays: Callable = vault_strays
    report_new_strays: Callable = report_strays
    update_outside: object | None = None


class Night:
    """Hold one night run, with its options and outside things given as a NightOptions."""

    def __init__(self, bonsai_config, options: NightOptions | None = None):
        """Store the options and the night times, which check_settings resets when bad."""
        options = options or NightOptions()
        self.bonsai_config = bonsai_config
        self.settings, self.build, self.servers = options.settings, options.build, options.servers
        self.gpu, self.dream = options.gpu, options.dream
        self.capture_lock, self.last_build = options.capture_lock, options.last_build
        self.any_time = options.any_time
        self.lock_wait, self.poll, self.gpu_poll = options.lock_wait, options.poll, options.gpu_poll
        self.sleep, self.now = options.sleep, options.now
        self.update_outside = options.update_outside
        self.newest_notes = options.newest_notes
        self.find_strays = options.find_strays
        self.report_new_strays = options.report_new_strays
        self.index_settings = None     # The index settings go here once they're loaded.
        # This maps each llama server's role to True when it was up before the build.
        self.up_before: dict = {}
        self.state = Path(bonsai_config.state)
        self.gpu_until = bonsai_config.night_gpu_until
        self.latest_start = bonsai_config.night_latest_start
        # The run's start, steps and end go in the event log, and what needs the user is told once.
        self.run_log = events.RunLog(self.state, "night", events.TEXT_LOGS["night"],
                                     clock=options.now)
        self.problems: list[Problem] = []
        self.checked: list[str] = []
        self.refused: set[str] = set()

    def check_settings(self) -> None:
        """Log a warning line for each bad night setting that config.load kept as written.

        The checks live here, not in config.load, so a typo stops nothing else (capture reads the
        same .env). A bad time falls back to its default. A bad BONSAI_DREAM_PROPOSE_DAYS means the
        dream proposes every night, and the dream reads the value again for its own log.
        """
        for attr, key, default in (
                ("gpu_until", "BONSAI_NIGHT_GPU_UNTIL", config.DEFAULT_GPU_UNTIL),
                ("latest_start", "BONSAI_NIGHT_LATEST_START", config.DEFAULT_LATEST_START)):
            value = getattr(self, attr)
            if clock_setting(value, default) is None:
                self.say(f"night: warning, {key} is {value!r}, not a time like {default}; "
                         f"using {default}")
                setattr(self, attr, default)
        if self.bonsai_config.night_dream:
            _, problem = config.parse_propose_days(self.bonsai_config.dream_propose_days)
            if problem:
                self.say(f"night: warning, {problem}")

    def say(self, line: str) -> None:
        """Write one line to the night log."""
        log(self.state, line)

    def load(self) -> None:
        """Import every step's code now, before any wait.

        The checkout may change while the night waits for its lock, and this way the night runs
        one version throughout.
        """
        if self.settings is None:
            from index import settings
            self.settings = settings.load
        if self.build is None:
            from index.build import build

            def run_build(index_settings, log):
                """Run the index build, letting the servers it starts stop once nobody uses them."""
                return build(index_settings, keep_server=False, log=log)
            self.build = run_build
        if self.servers is None:
            from index import server
            self.servers = server
        if self.dream is None:
            from dream.night import run as dream_run
            self.dream = dream_run
        if self.capture_lock is None:
            from capture.__main__ import run_lock
            self.capture_lock = run_lock
        # An update that won't import, or a .env that can't be read here, fails its own step too.
        with contextlib.suppress(Exception):
            if update_on():
                import night.daily_update  # noqa: F401  (loaded now, used by update_step)
        our_errors()
        from index import procs, store  # noqa: F401  (loaded now, used later)
        # Dream's own step reports a vault index that's really broken.
        with contextlib.suppress(Exception):
            import vault.index  # noqa: F401  (dream/apply.py imports it late)

    # --- locks ------------------------------------------------------------------------------

    @contextlib.contextmanager
    def waiting(self, make_lock, what: str):
        """Take a lock, waiting up to lock_wait seconds for it.

        It yields True once the lock is held, and False when a live process held it the whole time.
        """
        deadline = time.monotonic() + self.lock_wait
        told = False
        while True:
            stack = contextlib.ExitStack()
            if stack.enter_context(make_lock()):
                with stack:
                    yield True
                return
            stack.close()
            if time.monotonic() >= deadline:
                yield False
                return
            if not told:
                self.say(f"night: {what} is held, waiting up to {self.lock_wait / 60:.0f} minutes")
                told = True
            self.sleep(self.poll)

    def with_capture_lock(self, name: str, run_step) -> str:
        """Run a step holding capture's lock, so capture writes no chats while the step reads."""
        with self.waiting(lambda: self.capture_lock(self.bonsai_config), "capture's lock") as got:
            if not got:
                self.say(f"{name}: failed, capture's lock stayed held "
                         "(an hourly capture still going?)")
                return FAILED
            return run_step()

    # --- a killed night -----------------------------------------------------------------------

    def marker(self) -> Path:
        """Return the path of the marker file that names the running night."""
        return self.state / MARKER_NAME

    def heal(self) -> None:
        """Release the servers a killed night was using, found through the process its marker names.

        Nothing happens when there's no marker, or when the night that wrote it is still running.
        """
        info = pidlock.read(self.marker())
        if not info or not info.get("pid"):
            return
        if pidlock.holder_alive(self.marker(), info):
            return
        try:
            index_settings = self.index_settings = self.index_settings or self.settings()
            stopped = self.servers.release_dead(index_settings, [info["pid"], info["token"]])
            self.say("night: the last night was stopped before it finished"
                     + (f"; stopped the {' and '.join(stopped)} server it left running"
                        if stopped else ""))
        except Exception as error:   # noqa: BLE001
            self.say(f"night: couldn't release the last night's servers ({type(error).__name__})")

    def write_marker(self) -> None:
        """Write the marker naming this process, so the next night can heal a killed one."""
        from index import procs
        pid, token = procs.identify_this_process()
        self.marker().write_text(json.dumps({"pid": pid, "token": token,
                                             "since": self.now().isoformat(timespec="seconds")}),
                                 encoding="utf-8")

    # --- the steps ----------------------------------------------------------------------------

    def gpu_free(self):
        """Return the GPU's free and total MiB, None with no nvidia-smi, or the error's kind."""
        try:
            mem = self.gpu()
        except Exception as error:   # noqa: BLE001  (TimeoutExpired, OSError, a bad line)
            return type(error).__name__
        if mem is None:
            return None
        used, total = mem
        return total - used, total

    def gpu_ready(self) -> bool:
        """Say whether the build may start, waiting for a busy GPU until the GPU deadline.

        A GPU that can't be read counts as free, since an unknown reading means no other user.
        """
        started = self.now()
        until = same_day_at(started, self.gpu_until)
        told = False
        while True:
            got = self.gpu_free()
            if isinstance(got, str):
                self.say(f"index: couldn't read the GPU ({got}), so the build goes ahead")
                return True
            if got is None:
                self.say("index: no nvidia-smi on this computer, so the build goes ahead "
                         "without a GPU check")
                return True
            free, total = got
            if free >= MIN_FREE_MB:
                waited = (self.now() - started).total_seconds() / 60
                self.say(f"index: the GPU has {free} MiB free of {total}, so the build goes ahead"
                         + (f" (after waiting {waited:.0f} minutes)" if told else ""))
                return True
            if self.now() >= until:
                why = (f"waited until {self.gpu_until}" if told
                       else f"it's past {self.gpu_until}, so no wait")
                self.say(f"index: skipped, the GPU has {free} MiB free of {total} and the build "
                         f"wants {MIN_FREE_MB} MiB free; {why}")
                return False
            if not told:
                self.say(f"index: the GPU has {free} MiB free of {total} and the build wants "
                         f"{MIN_FREE_MB}; waiting for it until {self.gpu_until}")
                told = True
            self.sleep(self.gpu_poll)

    def update_step(self, step_results: dict[str, str], started: datetime) -> str:
        """Post the daily update to Discord once, when BONSAI_NIGHT_UPDATE turned it on.

        `step_results` is how each step before it ended, which the update's first part lists,
        and `started` gives the night's date. It runs on a late night too, and it skips itself
        when no Discord webhook is set, so a computer without one sees no failure every night.
        """
        if not update_on():
            self.say("update: skipped, it's off (BONSAI_NIGHT_UPDATE=1 in .env turns it on)")
            return SKIPPED
        from night.daily_update import UpdateError, on_pc, post_update
        if not on_pc(self.bonsai_config):
            self.say("update: skipped, it runs on the PC only")
            return SKIPPED
        try:
            outcome = post_update(self.bonsai_config, f"{started:%Y-%m-%d}", step_results,
                                  self.update_outside)
        except UpdateError as error:
            for line in error.lines:
                self.say(f"update: {line}")
            raise
        for line in outcome.lines:
            self.say(f"update: {line}")
        return SKIPPED if outcome.skipped else OK

    def index_step(self) -> str:
        """Run the index build, unless the GPU stays busy past the GPU deadline.

        It first notes which llama servers were up, so stop_servers leaves those running. When the
        embedding server is already up and serving its model, the build needs no more VRAM and the
        GPU check is skipped.
        """
        index_settings = self.index_settings = self.index_settings or self.settings()
        servers = self.servers
        self.up_before = {role: bool(info.get("up"))
                          for role, info in servers.status(index_settings).items()}
        if self.up_before.get("embed") and servers.ready(index_settings, "embed"):
            self.say("index: the embedding server is already up, so the build needs no more VRAM")
        elif not self.gpu_ready():
            return SKIPPED
        build_report = self.build(index_settings, self.say)
        for line in build_report.lines():
            self.say(f"index: {line}")
        return OK

    def stale_warning(self) -> None:
        """Log a warning line when the index is more than STALE_DAYS old, or when there's none.

        The night calls it when tonight's build was skipped or failed, and it never fails the
        night.
        """
        try:
            if self.index_settings is None:
                return
            last = self.last_build(self.index_settings)
            if not last:
                self.say("index: warning, there's no index yet")
                self.problems.append(Problem("night.stale", "Bonsai night: there's no search "
                                             "index yet. night-run.log says why the build didn't "
                                             "run."))
                return
            age = self.now() - datetime.fromisoformat(last)
            if age > timedelta(days=STALE_DAYS):
                self.say(f"index: warning, the index was last built on {last[:10]}, "
                         f"{age.days} days ago; it waits for a night with the GPU free")
                self.problems.append(Problem("night.stale", f"Bonsai night: the search index "
                                             f"was last built on {last[:10]}, {age.days} days "
                                             "ago. It waits for a night with the GPU free, and "
                                             "night-run.log says why tonight's build didn't run."))
        except Exception as error:   # noqa: BLE001
            self.say(f"index: couldn't read when the index was last built "
                     f"({type(error).__name__})")

    def capture_quiet_warning(self) -> None:
        """Log a warning when no capture source has written a chat note for QUIET_HOURS.

        Nobody could tell from the vault whether capture had stopped or the account had no
        new chats. This catches capture as a whole going quiet, such as a PC that
        was off; `python -m capture status` shows each source's newest note, since one source
        can be quiet just because it wasn't used. It never fails the night.
        """
        try:
            newest = self.newest_notes(self.bonsai_config.vault)
            if not newest:
                self.say("capture: warning, the vault has no chat notes yet")
                return
            quiet_seconds = self.now().timestamp() - max(newest.values())
            if quiet_seconds > QUIET_HOURS * 3600:
                hours = int(quiet_seconds // 3600)
                self.say(f"capture: warning, no source has written a chat note in {hours} hours; "
                         f"newest per source: {newest_notes_line(newest)}")
                self.problems.append(Problem("night.quiet", f"Bonsai night: no capture source "
                                             f"has written a chat note in {hours} hours. python "
                                             "-m capture status shows each source's newest note."))
        except Exception as error:   # noqa: BLE001
            self.say(f"capture: couldn't read when the chat notes last changed "
                     f"({type(error).__name__})")

    def stray_files_warning(self) -> None:
        """Log the vault's files that aren't notes, and note new ones in the inbox once.

        The vault holds memory only, so a photo or other working file copied into it by mistake
        gets listed.
        It never fails the night.
        """
        try:
            found = self.find_strays(self.bonsai_config.vault)
            if found:
                shown = ", ".join(found[:STRAYS_SHOWN])
                extra = len(found) - STRAYS_SHOWN
                more = f" and {extra} more" if extra > 0 else ""
                self.say(f"vault: warning, {len(found)} files that aren't notes: {shown}{more}")
            fresh = self.report_new_strays(self.bonsai_config, found)
            if fresh:
                self.say(f"vault: {len(fresh)} of them are new, listed in the inbox")
        except Exception as error:   # noqa: BLE001
            self.say(f"vault: couldn't look for files that aren't notes ({type(error).__name__})")

    def late(self, name: str, started: datetime) -> bool:
        """Say whether the night started too late for this step, and log the skip when it did.

        A night that starts at or after BONSAI_NIGHT_LATEST_START is late, unless --any-time
        turned the rule off.
        """
        if self.any_time or started < same_day_at(started, self.latest_start):
            return False
        self.say(f"{name}: skipped, the night started at {started:%H:%M}, at or after "
                 f"BONSAI_NIGHT_LATEST_START ({self.latest_start})")
        return True

    def dream_step(self, started) -> str:
        """Run dream under capture's lock, unless its flag is off or the night started late."""
        if not self.bonsai_config.night_dream:
            self.say("dream: skipped, it's off (BONSAI_NIGHT_DREAM=1 in .env turns it on)")
            return SKIPPED
        if self.late("dream", started):
            return SKIPPED
        return self.with_capture_lock(
            "dream", lambda: self._code("dream", self.dream(self.bonsai_config)))

    def _code(self, name: str, code: int) -> str:
        """Turn the exit code of dream into the step's result, with one log line.

        Exit code 2 means one of its guards refused, and that counts as failed, since the user
        turned the step on and it didn't run.
        """
        if code == 0:
            self.say(f"{name}: done (details in dream/night.log)")
            return OK
        if code == 2:
            self.refused.add(name)
        what = "refused by one of its guards" if code == 2 else f"stopped with exit code {code}"
        self.say(f"{name}: failed, {what} (see dream/night.log)")
        return FAILED

    def step(self, name: str, run_step) -> str:
        """Run one step, then write its step event and note a failure for the user."""
        result = self.try_step(name, run_step)
        level = "error" if result == FAILED else "info"
        self.run_log.write(STEP_EVENTS[result], f"night: {name} {result}", level, {"step": name},
                           text_line=False)
        if result == FAILED:
            self.problems.append(self.describe_failure(name))
        return result

    def try_step(self, name: str, run_step) -> str:
        """Run one step, so an error stops only that step, with one log line.

        The night's own errors are logged with their message, and any other error by its kind
        only, since its text can quote a note.
        """
        try:
            return run_step()
        except our_errors() as error:      # ours: the message says what happened, no note text
            self.say(f"{name}: failed ({type(error).__name__}: {error})")
        except Exception as error:   # noqa: BLE001  (its text can quote a note, so the kind only)
            self.say(f"{name}: failed ({type(error).__name__})")
        return FAILED

    def describe_failure(self, name: str) -> Problem:
        """Return the notice for a failed step: refused by a guard, or failed some other way."""
        day = f"{self.run_log.started or self.now():%Y-%m-%d}"
        if name in self.refused:
            return Problem(f"night.refused.{name}", f"Bonsai night: {name} was refused by one of "
                           f"its guards in the night run of {day}, while its flag is on. "
                           "dream/night.log in BONSAI_STATE says which guard.")
        return Problem(f"night.step-failed.{name}", f"Bonsai night: the {name} step failed in "
                       f"the night run of {day}. night-run.log in BONSAI_STATE says why.")

    def stop_servers(self) -> None:
        """Release, for this process, every llama server that wasn't up before the build.

        That stops a server only when it's `auto_stop` and no other run is using it, so a server
        someone started with `index serve` stays up.
        """
        if self.index_settings is None or not self.up_before:
            return
        servers = self.servers
        try:
            from index import procs
            this_process = procs.identify_this_process()
            for role in self.up_before:
                if not self.up_before[role] and servers.release(self.index_settings, role,
                                                                this_process):
                    self.say(f"index: stopped the {role} server the night left running")
            states = []
            for role, info in servers.status(self.index_settings).items():
                state = "up" if info.get("up") else "down"
                states.append(f"{role} {state}")
            self.say("index: llama servers after the night: " + ", ".join(states))
        except Exception as error:   # noqa: BLE001
            self.say(f"index: couldn't check the llama servers at the end "
                     f"({type(error).__name__})")

    # --- the run ------------------------------------------------------------------------------

    def trigger(self) -> str:
        """Return what started this night: "by-hand" with --any-time, else "schedule"."""
        if self.any_time:
            return "by-hand"
        return "schedule"

    def check_and_tell(self) -> None:
        """Tell the user, once each, about what this night found and about every job's runs."""
        findings = Findings(tuple(self.problems), tuple(self.checked))
        job_events.check_after_run(self.run_log, findings, self.bonsai_config)

    def finish(self, code: int, text: str, level: str = "") -> int:
        """Tell the user what needs them, write the run's end line, and return the exit code."""
        self.check_and_tell()
        self.run_log.end(code, text, level=level)
        return code

    def run(self) -> int:
        """Run the night under the night lock and return its exit code.

        It returns 0 when no step failed, 1 when a step failed or the run stopped on an error, and
        2 when the night lock stayed held. An error that escapes the run still leaves run.crashed,
        and Ctrl+C leaves run.ended.
        """
        return job_events.guard(self.run_log, self._run, after_crash=self.check_and_tell)

    def _run(self) -> int:
        """Start the night, take the night lock and run the steps, returning the exit code.

        An error in the lock or the log stops the run with one line naming its kind, written as
        run.crashed so the user hears about it.
        """
        try:
            started = self.now()
            self.run_log.start(self.trigger(),
                               f"night: the night run of {started.date().isoformat()} starts")
            self.check_settings()
            self.load()
            max_age = getattr(self.bonsai_config, "lock_max_hours",
                              config.DEFAULT_LOCK_MAX_HOURS) * 3600
            with self.waiting(lambda: pidlock.pid_lock(self.state / LOCK_NAME, max_age=max_age,
                                                       log=self.say),
                              "the night lock") as got:
                if not got:
                    return self.finish(2, "night: skipped, another night run or update holds the "
                                       "night lock; the next night tries again", level="warn")
                return self._steps(started)
        except Exception as error:   # noqa: BLE001  (a lock or log failed: the kind only)
            self.run_log.crash(error, f"night: stopped ({type(error).__name__})")
            self.check_and_tell()
            return 1

    def _steps(self, started) -> int:
        """Run the steps in order, then release the servers and remove the marker.

        It returns 1 when any step failed and 0 when none did.
        """
        self.heal()
        self.write_marker()
        self.checked += [f"night.{kind}" for kind in NIGHT_KINDS]
        results = {}
        try:
            results["index"] = self.step("index", self.index_step)
            if results["index"] != OK:
                self.stale_warning()
            self.capture_quiet_warning()
            self.stray_files_warning()
            results["dream"] = self.step("dream", lambda: self.dream_step(started))
            results["update"] = self.step(
                "update", lambda: self.update_step(dict(results), started))
        finally:
            self.stop_servers()
            with contextlib.suppress(OSError):
                self.marker().unlink()
        self.cut_logs()
        failed = [name for name, result in results.items() if result == FAILED]
        code = 1 if failed else 0
        summary = ", ".join(f"{name} {result}" for name, result in results.items())
        return self.finish(code, f"night: done, {summary}; exit code {code}")

    def cut_logs(self) -> None:
        """Cut the logs to the time the user chose to keep, once per night, under the night lock.

        It never fails the night. A log it can't cut tonight waits for the next night.
        """
        try:
            for line in retention.apply_retention(self.state, self.now(), self.cut_log):
                self.say(line)
        except events.WRITE_ERRORS as error:
            self.say(f"retention: stopped ({type(error).__name__}), trying next night")

    def cut_log(self, state: Path, cut: retention.LogCut) -> str:
        """Cut one log, holding capture's lock for capture.log, and return what happened.

        The night lock doesn't cover an hourly capture, and a line capture appended between the
        cut's size check and its swap would be lost. When a capture holds its lock, capture.log
        waits for the next night.
        """
        if cut.name != retention.CAPTURE_LOG:
            return retention.cut_log(state, cut)
        with self.capture_lock(self.bonsai_config) as got:
            if not got:
                return (f"retention: left {cut.name} as it is, a capture holds its lock, "
                        "trying next night")
            return retention.cut_log(state, cut)


def run(bonsai_config, **deps) -> int:
    """Run one night with the Bonsai config, taking the NightOptions fields as keywords.

    It returns the night's exit code. night/__main__.py passes any_time this way, through
    functools.partial.
    """
    return Night(bonsai_config, NightOptions(**deps)).run()
