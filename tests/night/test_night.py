"""Check the night run: its steps, flags, GPU wait, latest start, locks and llama servers.

The tests use fakes, a fake clock and temp folders, so they touch no vault, GPU, llama-server or
model.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import types
from pathlib import Path

import pytest

import night.run
from capture import __main__ as capture_cli
from common import config, pidlock


def read_free_gpu():
    """Return the GPU's used and total memory in MiB with only the desktop on it (2026-11-19)."""
    return (3899, 16376)


def read_busy_gpu():
    """Return the GPU's used and total memory in MiB with another program's model on the card."""
    return (15300, 16376)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Return settings for a temp vault and state folder, with the dream step off."""
    vault_root, state = tmp_path / "vault", tmp_path / "state"
    vault_root.mkdir()
    monkeypatch.setenv("BONSAI_VAULT", str(vault_root))
    monkeypatch.setenv("BONSAI_STATE", str(state))
    monkeypatch.setenv("BONSAI_MACHINE", "win")
    # Every night setting is pinned, so a real .env can't change a test.
    for key, value in (("BONSAI_NIGHT_DREAM", "0"), ("BONSAI_NIGHT_GPU_UNTIL", "06:30"),
                       ("BONSAI_NIGHT_LATEST_START", "06:00")):
        monkeypatch.setenv(key, value)
    return config.load().require()


def copy_with_steps(settings, dream_on=False):
    """Return the settings with the dream step switched on or off."""
    return dataclasses.replace(settings, night_dream=dream_on)


class Clock:
    """now() and sleep() on a made-up night, 03:30 by default."""

    def __init__(self, hhmm="03:30"):
        """Start the clock at this time on the night of 2026-11-20."""
        hour, minute = (int(part) for part in hhmm.split(":"))
        self.current_time = datetime.datetime(2026, 11, 20, hour, minute)
        self.slept = 0.0

    def now(self):
        """Return the made-up time."""
        return self.current_time

    def sleep(self, seconds):
        """Move the made-up time forward by these seconds without waiting."""
        self.slept += seconds
        self.current_time += datetime.timedelta(seconds=seconds)


class Report:
    """Stand in for the report an index build returns."""

    def lines(self):
        """Return the one summary line a real report gives."""
        return ["notes scanned 3: 1 indexed, 2 unchanged, 0 skipped, 0 removed"]


class FakeServers:
    """Stand in for index.server's status, ready, release and release_dead.

    `running` says what's up before the night. A build can start one, and release stops it unless
    it was a keeper.
    """

    def __init__(self, running=(), keeper=()):
        """Start with these servers running, and these staying up when released."""
        self.up = set(running)
        self.keeper = set(keeper)
        self.released = []
        self.dead_users = []

    def status(self, index_settings):
        """Say which servers are up."""
        return {role: {"up": role in self.up} for role in ("embed", "rerank")}

    def ready(self, index_settings, role):
        """Say whether this server is up."""
        return role in self.up

    def release(self, index_settings, role, user_process):
        """Record the release, and stop the server unless it is a keeper."""
        self.released.append(role)
        if role in self.up and role not in self.keeper:
            self.up.discard(role)
            return True
        return False

    def release_dead(self, index_settings, user):
        """Record the dead night's user, and stop every server that is not a keeper."""
        self.dead_users.append(list(user))
        stopped = sorted(self.up - self.keeper)
        self.up -= set(stopped)
        return stopped


def make_night(settings, calls, gpu=read_free_gpu, build_step=None, servers=None, dream_step=None,
               clock=None, **options):
    """Return a night wired to fakes, where each step adds its name to `calls` unless replaced."""
    def default_build(index_settings, log):
        """Record the index step and return a made-up report."""
        calls.append("index")
        return Report()

    def default_dream(night_settings):
        """Record the dream step and say it finished."""
        calls.append("dream")
        return 0

    clock = clock or Clock()
    options = {"lock_wait": 0, "poll": 0, "sleep": clock.sleep, "now": clock.now,
               "last_build": lambda index_settings: "2026-11-19T03:40:00", **options}
    return night.run.Night(settings, night.run.NightOptions(
        settings=lambda: types.SimpleNamespace(), build=build_step or default_build,
        servers=servers or FakeServers(), gpu=gpu, dream=dream_step or default_dream, **options))


def log_text(settings) -> str:
    """Return what the night wrote to its log."""
    return (settings.state / night.run.LOG_NAME).read_text(encoding="utf-8")


# --- the settings ---------------------------------------------------------------------------

def test_flags_and_times_read_from_env(monkeypatch, tmp_path):
    """Check the night's flags and times come from the environment and the .env file."""
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path))
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path / "state"))
    for key in ("BONSAI_NIGHT_DREAM", "BONSAI_NIGHT_GPU_UNTIL", "BONSAI_NIGHT_LATEST_START"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("BONSAI_VAULT=x\nBONSAI_STATE=y\n", encoding="utf-8")
    loaded = config.load(env)
    assert (loaded.night_dream, loaded.night_gpu_until,
            loaded.night_latest_start) == (False, "06:30", "06:00")
    env.write_text("BONSAI_VAULT=x\nBONSAI_STATE=y\nBONSAI_NIGHT_DREAM=1\n"
                   "BONSAI_NIGHT_GPU_UNTIL=07:15\nBONSAI_NIGHT_LATEST_START=05:30\n",
                   encoding="utf-8")
    loaded = config.load(env)
    assert (loaded.night_dream, loaded.night_gpu_until,
            loaded.night_latest_start) == (True, "07:15", "05:30")
    monkeypatch.setenv("BONSAI_NIGHT_DREAM", "0")
    assert config.load(env).night_dream is False
    monkeypatch.setenv("BONSAI_NIGHT_GPU_UNTIL", "6:30")
    # A typo never stops config.load, because capture uses it.
    assert config.load(env).night_gpu_until == "6:30"


def test_a_bad_time_falls_back_to_its_default_with_a_warning(settings):
    """Check a time that isn't HH:MM falls back to its default and logs a warning."""
    calls, clock = [], Clock("06:10")
    bad_times = dataclasses.replace(copy_with_steps(settings, True), night_gpu_until="6:30",
                                    night_latest_start="25:00")
    tonight = make_night(bad_times, calls, gpu=read_busy_gpu, clock=clock, gpu_poll=300)
    assert tonight.run() == 0
    text = log_text(settings)
    assert ("night: warning, BONSAI_NIGHT_GPU_UNTIL is '6:30', not a time like 06:30; using "
            "06:30") in text
    assert ("night: warning, BONSAI_NIGHT_LATEST_START is '25:00', not a time like 06:00; using "
            "06:00") in text
    # It waited until the default.
    assert clock.current_time == datetime.datetime(2026, 11, 20, 6, 30)
    # 06:10 is after the default latest start.
    assert calls == []


def test_a_bad_night_time_never_stops_the_settings_capture_reads(settings, monkeypatch):
    """Check a bad night time never stops the settings that capture reads.

    capture/__main__.py calls config.load().require() first, so a raise there would stop every
    hourly run.
    """
    monkeypatch.setenv("BONSAI_NIGHT_GPU_UNTIL", "6:30")
    monkeypatch.setenv("BONSAI_NIGHT_LATEST_START", "late")
    loaded = config.load().require()
    assert (loaded.night_gpu_until, loaded.night_latest_start) == ("6:30", "late")


def test_load_brings_in_what_dream_imports_late(settings, monkeypatch):
    """Check Night.load imports vault.index, which dream imports late."""
    import sys
    import vault
    monkeypatch.delitem(sys.modules, "vault.index", raising=False)
    monkeypatch.delattr(vault, "index", raising=False)
    tonight = night.run.Night(settings, night.run.NightOptions(gpu=read_free_gpu))
    tonight.load()
    assert "vault.index" in sys.modules


def test_env_example_documents_the_settings():
    """Check .env.example lists the night's flags and times."""
    text = (Path(night.run.__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    for line in ("BONSAI_NIGHT_DREAM=0", "# BONSAI_NIGHT_GPU_UNTIL=06:30",
                 "# BONSAI_NIGHT_LATEST_START=06:00"):
        assert line in text


# --- the steps and the flags ----------------------------------------------------------------

def test_with_the_flags_off_only_the_index_runs(settings):
    """Check with the dream flag off only the index step runs, and the log says so."""
    calls = []
    assert make_night(settings, calls).run() == 0
    assert calls == ["index"]
    text = log_text(settings)
    assert "dream: skipped, it's off (BONSAI_NIGHT_DREAM=1" in text
    assert "night: done, index ok, dream skipped, update skipped; exit code 0" in text


def test_with_the_flags_on_the_steps_run_in_order(settings):
    """Check with the dream flag on the index and dream steps run in that order."""
    calls = []
    assert make_night(copy_with_steps(settings, True), calls).run() == 0
    assert calls == ["index", "dream"]


def test_the_real_dream_step_gets_the_night_settings(settings, monkeypatch):
    """Check the night calls the real dream step with its settings."""
    from dream import night as dream_night
    got = []
    monkeypatch.setattr(dream_night, "run", lambda given: got.append(("dream", given)) or 0)
    dream_on = copy_with_steps(settings, True)
    clock = Clock()
    tonight = night.run.Night(dream_on, night.run.NightOptions(
        settings=lambda: types.SimpleNamespace(), build=lambda index_settings, log: Report(),
        servers=FakeServers(), gpu=read_free_gpu, lock_wait=0, poll=0, now=clock.now,
        sleep=clock.sleep))
    assert tonight.run() == 0
    assert got == [("dream", dream_on)]


@pytest.mark.parametrize("hhmm, ran", [("05:59", ["index", "dream"]), ("06:00", ["index"]),
                                       ("09:40", ["index"])])
def test_a_late_start_runs_the_index_only(settings, hhmm, ran):
    """Check a night starting at or after the latest start time runs only the index step."""
    calls = []
    assert make_night(copy_with_steps(settings, True), calls, clock=Clock(hhmm)).run() == 0
    assert calls == ran
    if ran == ["index"]:
        said = (f"dream: skipped, the night started at {hhmm}, "
                "at or after BONSAI_NIGHT_LATEST_START (06:00)")
        assert said in log_text(settings)


def test_any_time_turns_the_late_rule_off(settings):
    """Check --any-time lets the dream run at 14:00."""
    calls = []
    night_run = make_night(copy_with_steps(settings, True), calls, clock=Clock("14:00"),
                           any_time=True)
    assert night_run.run() == 0
    assert calls == ["index", "dream"]


# --- failures -------------------------------------------------------------------------------

def test_a_failing_step_never_stops_the_next(settings):
    """Check a failing step doesn't stop the next one, and the log names only the kind of error."""
    calls = []

    def broken_build(index_settings, log):
        """Raise an error whose text quotes a private note."""
        raise OSError("C:/vault/some private note.md")

    night_run = make_night(copy_with_steps(settings, True), calls, build_step=broken_build)
    assert night_run.run() == 1
    assert calls == ["dream"]
    text = log_text(settings)
    assert "index: failed (OSError)" in text
    assert "private note" not in text           # an error's text can quote a note, so the kind only
    assert "night: done, index failed, dream ok, update skipped; exit code 1" in text


def test_a_build_error_is_logged_with_its_message(settings):
    """Check a BuildError is logged with its message."""
    from index.build import BuildError

    def broken_build(index_settings, log):
        """Raise the BuildError a build gives when the embedding server won't start."""
        raise BuildError("the embedding server didn't start")

    assert make_night(settings, [], build_step=broken_build).run() == 1
    assert "index: failed (BuildError: the embedding server didn't start)" in log_text(settings)


def test_bad_settings_fail_the_index_step_only(settings):
    """Check settings that fail to load fail the index step and nothing else."""
    calls = []
    tonight = make_night(copy_with_steps(settings, True), calls)

    def bad():
        """Raise the ConfigError a missing BONSAI_STATE gives."""
        raise config.ConfigError("missing BONSAI_STATE")
    tonight.settings = bad
    assert tonight.run() == 1
    assert calls == ["dream"]
    assert "index: failed (ConfigError: missing BONSAI_STATE)" in log_text(settings)


@pytest.mark.parametrize("code, word", [(1, "stopped with exit code 1"),
                                        (2, "refused by one of its guards")])
def test_dream_not_finishing_counts_as_failed(settings, code, word):
    """Check a dream that exits with code 1 or 2 counts as failed and the night goes on."""
    calls = []
    tonight = make_night(copy_with_steps(settings, True), calls,
                         dream_step=lambda night_settings: code)
    assert tonight.run() == 1
    assert calls == ["index"]
    assert f"dream: failed, {word}" in log_text(settings)


def test_a_dream_that_raises_still_ends_the_night(settings):
    """Check a dream that raises is logged and the night still ends with exit code 1."""
    def boom(night_settings):
        """Raise an error from the dream step."""
        raise RuntimeError("x")
    assert make_night(copy_with_steps(settings, True), [], dream_step=boom).run() == 1
    assert "dream: failed (RuntimeError)" in log_text(settings)


def test_an_error_in_the_lock_is_logged(settings, monkeypatch):
    """Check an error from the night lock is logged and the night ends with exit code 1."""
    def broken_lock(path, **kwargs):
        """Raise a PermissionError when the lock is asked for."""
        raise PermissionError("C:/somewhere")
    monkeypatch.setattr(pidlock, "pid_lock", broken_lock)
    assert make_night(settings, []).run() == 1
    assert "night: stopped (PermissionError)" in log_text(settings)


def test_a_config_error_reaches_the_fallback_log(tmp_path, monkeypatch):
    """Check settings that don't load are logged to the fallback log in the state folder."""
    from night import __main__ as cli
    state = tmp_path / "state"
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path / "no vault here"))
    monkeypatch.setenv("BONSAI_STATE", str(state))
    assert cli.main([]) == 1
    text = (state / night.run.LOG_NAME).read_text(encoding="utf-8")
    assert ("night: didn't start, the settings didn't load (ConfigError: BONSAI_VAULT is not a "
            "folder") in text


# --- the GPU --------------------------------------------------------------------------------

def test_a_gpu_that_stays_busy_skips_the_build_at_the_deadline(settings):
    """Check a GPU busy until 06:30 skips the build, and the log marks the wait's start and end."""
    calls, clock = [], Clock("03:30")
    assert make_night(settings, calls, gpu=read_busy_gpu, clock=clock, gpu_poll=300).run() == 0
    assert calls == []
    assert clock.current_time == datetime.datetime(2026, 11, 20, 6, 30)
    lines = [line for line in log_text(settings).splitlines()
             if " index: " in line and "llama servers" not in line]
    assert len(lines) == 2      # one when the wait starts, one when it ends
    assert "waiting for it until 06:30" in lines[0]
    assert ("index: skipped, the GPU has 1076 MiB free of 16376 and the build wants 6500 MiB free; "
            "waited until 06:30") in lines[1]


def test_the_build_starts_once_the_gpu_frees_up(settings):
    """Check the build starts once the GPU frees up, and the log says how long it waited."""
    calls, clock = [], Clock("03:30")

    def gpu():
        """Return a busy GPU reading until 06:02 and a free one after that."""
        busy = clock.current_time < datetime.datetime(2026, 11, 20, 6, 2)
        return (15300, 16376) if busy else (3900, 16376)
    assert make_night(settings, calls, gpu=gpu, clock=clock, gpu_poll=300).run() == 0
    assert calls == ["index"]
    assert "so the build goes ahead (after waiting 155 minutes)" in log_text(settings)


def test_a_night_after_the_gpu_deadline_checks_once(settings):
    """Check a night starting after the GPU deadline looks once and doesn't wait."""
    calls, clock = [], Clock("07:00")
    assert make_night(settings, calls, gpu=read_busy_gpu, clock=clock).run() == 0
    assert calls == [] and clock.slept == 0
    assert "it's past 06:30, so no wait" in log_text(settings)


def test_the_threshold_is_on_free_memory(settings):
    """Check the build runs with exactly the free memory it wants and skips with 1 MiB less."""
    total = 16376
    calls = []
    make_night(settings, calls, gpu=lambda: (total - night.run.MIN_FREE_MB, total),
         clock=Clock("07:00")).run()
    make_night(settings, calls, gpu=lambda: (total - night.run.MIN_FREE_MB + 1, total),
         clock=Clock("07:00")).run()
    assert calls == ["index"]


@pytest.mark.parametrize("last, warned", [("2026-11-17T03:40:00", True),
                                          ("2026-11-19T03:40:00", False), (None, True)])
def test_a_stale_index_gets_a_warning_when_it_didnt_build(settings, last, warned):
    """Check a night that skips the build warns when the index is over 2 days old or never built."""
    make_night(settings, [], gpu=read_busy_gpu, clock=Clock("07:00"),
         last_build=lambda index_settings: last).run()
    text = log_text(settings)
    assert ("index: warning" in text) == warned
    if last == "2026-11-17T03:40:00":
        assert "the index was last built on 2026-11-17, 3 days ago" in text


def test_an_embed_server_already_up_needs_no_gpu_check(settings):
    """Check the build skips the GPU check when the embed server is already up."""
    calls = []
    fake_servers = FakeServers(running={"embed"}, keeper={"embed"})
    night_run = make_night(settings, calls, gpu=lambda: pytest.fail("no GPU check"),
                     servers=fake_servers)
    assert night_run.run() == 0
    assert calls == ["index"]
    assert "already up" in log_text(settings)


@pytest.mark.parametrize("gpu, said", [
    (lambda: None, "no nvidia-smi"),
    (lambda: (_ for _ in ()).throw(OSError("nvidia-smi exited 9")),
     "couldn't read the GPU (OSError)")])
def test_an_unknown_gpu_reading_builds_anyway(settings, gpu, said):
    """Check a GPU reading that fails or is missing lets the build run, and the log says why."""
    calls = []
    assert make_night(settings, calls, gpu=gpu).run() == 0
    assert calls == ["index"]
    assert said in log_text(settings)


def test_gpu_memory_reads_nvidia_smi():
    """Check gpu_memory reads the first GPU, gives None without nvidia-smi and raises on errors."""
    seen = {}

    def fake_run(cmd, **kwargs):
        """Record the command and answer the way nvidia-smi does with two GPUs."""
        seen["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="3899, 16376\n812, 8192\n")
    assert night.run.gpu_memory(run=fake_run, which=lambda _: "nvidia-smi.exe") == (3899, 16376)
    assert seen["cmd"][1:] == ["--query-gpu=memory.used,memory.total",
                               "--format=csv,noheader,nounits"]
    assert night.run.gpu_memory(run=fake_run, which=lambda _: None) is None
    with pytest.raises(OSError):
        night.run.gpu_memory(
            run=lambda cmd, **kwargs: types.SimpleNamespace(returncode=6, stdout=""),
            which=lambda _: "nvidia-smi.exe")


# --- the llama servers ----------------------------------------------------------------------

def test_a_server_the_build_started_is_stopped_at_the_end(settings):
    """Check a server the build left running is stopped at the end, and the log says so."""
    fake_servers = FakeServers()

    def leave_embed_up(index_settings, log):
        """Leave the embed server up, as a build does when its own release didn't happen."""
        fake_servers.up.add("embed")        # a leftover, say the build's own release didn't happen
        return Report()

    assert make_night(settings, [], build_step=leave_embed_up, servers=fake_servers).run() == 0
    assert fake_servers.released == ["embed", "rerank"]
    assert "embed" not in fake_servers.up
    text = log_text(settings)
    assert "stopped the embed server the night left running" in text
    assert "llama servers after the night: embed down, rerank down" in text


def test_servers_that_were_up_before_are_left_alone(settings):
    """Check servers that were up before the night aren't released."""
    fake_servers = FakeServers(running={"embed", "rerank"})
    assert make_night(settings, [], servers=fake_servers).run() == 0
    assert fake_servers.released == []
    assert fake_servers.up == {"embed", "rerank"}


def test_servers_are_checked_even_when_the_build_fails(settings):
    """Check the night stops the servers a failed build left up."""
    fake_servers = FakeServers()

    def fail_with_embed_up(index_settings, log):
        """Start the embed server and then fail."""
        fake_servers.up.add("embed")
        raise RuntimeError("mid-embed")

    assert make_night(settings, [], build_step=fail_with_embed_up, servers=fake_servers).run() == 1
    assert "embed" not in fake_servers.up


def test_a_killed_night_has_its_servers_released_by_the_next(settings):
    """Check a night releases the servers a killed night left up, using the marker it left."""
    marker = settings.state / night.run.MARKER_NAME
    settings.state.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"pid": 999999, "token": "gone", "since": "2026-11-19T03:30:00"}),
                      encoding="utf-8")
    # The killed night's server is still holding VRAM.
    fake_servers = FakeServers(running={"embed"})
    calls = []
    assert make_night(settings, calls, servers=fake_servers).run() == 0
    assert fake_servers.dead_users == [[999999, "gone"]]
    assert calls == ["index"]
    assert ("the last night was stopped before it finished; stopped the embed server it left "
            "running") in log_text(settings)
    assert not marker.exists()               # a clean end removes this night's marker


def test_a_clean_night_leaves_no_marker_and_heals_nothing(settings):
    """Check a clean night leaves no marker behind and finds no dead night to heal."""
    fake_servers = FakeServers()
    assert make_night(settings, [], servers=fake_servers).run() == 0
    assert fake_servers.dead_users == []
    assert not (settings.state / night.run.MARKER_NAME).exists()


# --- the locks ------------------------------------------------------------------------------

def test_dream_holds_captures_lock_and_the_index_does_not(settings):
    """Check capture's lock is held in the dream step and free in the index step."""
    seen = {}

    def try_capture(name):
        """Try to take capture's lock and record whether it was free."""
        with capture_cli.run_lock(settings) as got:
            seen[name] = got

    def build_and_try_capture(index_settings, log):
        """Try capture's lock from inside the index step."""
        try_capture("index")
        return Report()

    def dream_and_try_capture(night_settings):
        """Try capture's lock from inside the dream step."""
        try_capture("dream")
        return 0

    assert make_night(copy_with_steps(settings, True), [], build_step=build_and_try_capture,
                dream_step=dream_and_try_capture).run() == 0
    # An hourly run skips only during the dream.
    assert seen == {"index": True, "dream": False}
    assert not (settings.state / "capture.lock").exists()


def test_a_held_night_lock_means_the_night_does_not_run(settings):
    """Check a held night lock ends the night with exit code 2 before any step runs."""
    calls = []
    with pidlock.pid_lock(settings.state / night.run.LOCK_NAME) as got:
        assert got
        assert make_night(copy_with_steps(settings, True), calls).run() == 2
    assert calls == []
    assert "night: skipped, another night run or update holds the night lock" in log_text(settings)


def test_dream_fails_when_captures_lock_stays_held(settings):
    """Check the dream fails when capture's lock stays held, and the index step still runs."""
    calls = []
    with capture_cli.run_lock(settings) as got:
        assert got
        assert make_night(copy_with_steps(settings, True), calls).run() == 1
    assert calls == ["index"]
    assert "dream: failed, capture's lock stayed held" in log_text(settings)


def test_the_night_waits_for_captures_lock(settings):
    """Check the night waits for capture's lock and runs the dream once an hourly run lets go."""
    calls = []
    lock = capture_cli.run_lock(settings)
    assert lock.__enter__()
    waits = []

    def sleep(_):
        """Let go of capture's lock on the second wait, as an hourly run finishing does."""
        waits.append(1)
        if len(waits) == 2:
            lock.__exit__(None, None, None)     # the hourly run finishes

    tonight = make_night(copy_with_steps(settings, True), calls, lock_wait=60)
    tonight.sleep = sleep
    assert tonight.run() == 0
    assert calls == ["index", "dream"] and len(waits) == 2
    assert "night: capture's lock is held, waiting up to 1 minutes" in log_text(settings)


# --- the command line ------------------------------------------------------------------------

def test_main_runs_the_night(settings, monkeypatch):
    """Check python -m night passes its settings and --any-time to the night run."""
    from night import __main__ as cli
    got = {}
    monkeypatch.setattr(night.run, "run", lambda night_settings, any_time: got.update(
        state=night_settings.state, any_time=any_time) or 7)
    assert cli.main(["--any-time"]) == 7
    assert got == {"state": settings.state, "any_time": True}
