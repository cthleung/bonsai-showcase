"""The scheduled jobs' start, end and crash events, and the check that tells the user.

Temp folders, fake clocks and a fake webhook only: nothing posts to Discord or writes the real
vault.
"""
import datetime
import json

import pytest

from common import config, events, job_events, notify
from tests.common.test_events import FakeClock

START = datetime.datetime(2026, 11, 25, 3, 30)
# The real find_state, taken before the guard in tests/conftest.py swaps it for each test.
REAL_FIND_STATE = job_events.find_state


def make_settings(tmp_path, monkeypatch):
    """Return settings for a temp vault and state folder, with the inbox folder made."""
    vault, state = tmp_path / "vault", tmp_path / "state"
    (vault / "0 Inbox" / "win").mkdir(parents=True)
    monkeypatch.setenv("BONSAI_VAULT", str(vault))
    monkeypatch.setenv("BONSAI_STATE", str(state))
    monkeypatch.setenv("BONSAI_MACHINE", "win")
    return config.load(env_file=tmp_path / "no.env").require()


def fake_webhook(monkeypatch) -> list[str]:
    """Point the notices at a fake webhook, and return the list each post's text goes into."""
    sent = []

    def post(url, text, opener=None):
        """Keep the post's text, and say Discord took it."""
        sent.append(text)
        return True
    monkeypatch.setattr(notify, "webhook_url", lambda: "https://discord.test/hook")
    monkeypatch.setattr(notify, "post_discord", post)
    return sent


def event_names(state) -> list[str]:
    """Return the event names in the log, in order."""
    return [event.name for event in events.read_events(state)]


def test_a_body_that_returns_gives_its_exit_code(tmp_path):
    """Check guard returns the job's exit code and writes no event of its own."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock(START))
    assert job_events.guard(run_log, lambda: 2) == 2
    assert event_names(tmp_path) == []


def test_a_crash_writes_run_crashed_by_kind_then_raises_again(tmp_path):
    """Check a crash logs run.crashed with only the error kind, then raises the error again."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock(START))
    run_log.start("schedule", "night: starts")
    told = []

    def crash():
        """Raise an error whose message quotes a note."""
        raise ValueError("a line quoted from a private note")
    with pytest.raises(ValueError):
        job_events.guard(run_log, crash, after_crash=lambda: told.append(True))
    (crashed,) = [event for event in events.read_events(tmp_path) if event.name == "run.crashed"]
    assert crashed.data["error"] == "ValueError" and crashed.level == "error"
    assert "private note" not in (tmp_path / "logs" / "events-2026-11.jsonl").read_text("utf-8")
    assert told == [True]


def test_ctrl_c_ends_the_run_instead_of_crashing_it(tmp_path):
    """Check Ctrl+C ends the run with a warning instead of logging a crash."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock(START))
    run_log.start("schedule", "night: starts")

    def press_ctrl_c():
        """Stop the way Ctrl+C does."""
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        job_events.guard(run_log, press_ctrl_c)
    found = events.read_events(tmp_path)
    assert [event.name for event in found] == ["run.started", "run.ended"]
    assert found[-1].data["exit_code"] == job_events.CTRL_C_CODE and found[-1].level == "warn"


def test_a_log_that_cant_be_written_never_stops_the_job(tmp_path):
    """Check a log that can't be written never stops the job or the notice check."""
    blocked = tmp_path / "a file, not a folder"
    blocked.write_text("", encoding="utf-8")
    run_log = events.RunLog(blocked, "night", events.TEXT_LOGS["night"], clock=FakeClock(START))
    assert run_log.start("schedule", "night: starts") is False
    assert job_events.guard(run_log, lambda: 0) == 0
    job_events.check_after_run(run_log)       # it fails quietly too
    assert run_log.end(0, "night: done") is False


def test_a_failed_import_in_a_job_that_runs_writes_run_crashed(tmp_path, monkeypatch):
    """Check a failed import in a job that runs logs run.crashed, and writes the text log line."""
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path))
    with pytest.raises(ModuleNotFoundError):
        with job_events.watch_imports("night", active=True):
            import a_package_missing_after_a_requirements_change  # noqa: F401
    (crashed,) = [event for event in events.read_events(tmp_path) if event.name == "run.crashed"]
    assert crashed.job == "night"
    assert crashed.data["error"] == "ModuleNotFoundError"
    assert "night: crashed before it started (ModuleNotFoundError)" in \
        (tmp_path / "night-run.log").read_text(encoding="utf-8")


def test_a_failed_import_in_a_module_imported_by_another_logs_nothing(tmp_path, monkeypatch):
    """Check a failed import in a module another job imports logs nothing."""
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path))
    with pytest.raises(ModuleNotFoundError):
        with job_events.watch_imports("night", active=False):
            import a_package_missing_after_a_requirements_change  # noqa: F401
    assert event_names(tmp_path) == []


def test_find_state_finds_the_folder_config_load_finds(tmp_path, monkeypatch):
    """Check find_state finds the same state folder as config.load."""
    make_settings(tmp_path, monkeypatch)
    assert REAL_FIND_STATE() == config.load(env_file=tmp_path / "no.env").state


def test_settings_that_dont_load_write_run_crashed_with_their_reason(tmp_path, monkeypatch):
    """Check settings that don't load log run.crashed with the reason, and give None."""
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path / "no vault here"))
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path))
    run_log = job_events.make_run_log("night", clock=FakeClock(START))
    assert job_events.load_job_settings(run_log) is None
    (crashed,) = [event for event in events.read_events(tmp_path) if event.name == "run.crashed"]
    assert crashed.data["error"] == "ConfigError"
    assert "night: didn't start, the settings didn't load (ConfigError" in crashed.text


def test_a_crash_is_told_once_and_clears_on_the_next_good_run(tmp_path, monkeypatch):
    """Check a crash is told once, and the next clean run clears it with nothing more posted."""
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    clock = FakeClock(START)
    crashed = events.RunLog(settings.state, "night", clock=clock)
    crashed.start("schedule", "night: starts")
    crashed.crash(ImportError("text from a private note"))
    job_events.check_after_run(crashed, settings=settings)
    job_events.check_after_run(crashed, settings=settings)
    assert len(sent) == 1
    assert sent[0].startswith("Bonsai night: the run of 2026-11-25 03:30 crashed (ImportError)")
    assert "private note" not in sent[0]
    (note,) = (settings.vault / "0 Inbox" / "win").iterdir()
    assert note.name == "bonsai notice - night.crashed 2026-11-25.md"
    assert "type: notice" in note.read_text(encoding="utf-8")
    saved = json.loads((settings.state / notify.NOTICES_FILE).read_text(encoding="utf-8"))
    assert saved["night.crashed"]["open"] is True and saved["night.crashed"]["told"]
    # The next night starts and ends cleanly, so the notice clears and nothing more is posted.
    clock.advance(days=1)
    good = events.RunLog(settings.state, "night", clock=clock)
    good.start("schedule", "night: starts")
    good.end(0, "night: done")
    job_events.check_after_run(good, settings=settings)
    assert len(sent) == 1
    assert "notice.cleared" in event_names(settings.state)
    saved = json.loads((settings.state / notify.NOTICES_FILE).read_text(encoding="utf-8"))
    assert saved["night.crashed"]["open"] is False


def test_a_check_that_fails_never_raises_into_the_job(tmp_path, monkeypatch):
    """Check a notice check that raises an OS error logs step.failed and never reaches the job."""
    def broken_check(*args):
        """Fail the way an unreadable notices lock would."""
        raise PermissionError("C:/somewhere")
    monkeypatch.setattr(notify, "check_notices", broken_check)
    run_log = events.RunLog(tmp_path, "capture", clock=FakeClock(START))
    job_events.check_after_run(run_log)
    (failed,) = events.read_events(tmp_path)
    assert failed.name == "step.failed" and failed.data == {"step": "notices"}
    assert "capture: the notice check failed (PermissionError)" == failed.text


def test_a_check_that_hits_any_error_still_never_raises(tmp_path, monkeypatch):
    """Check a notice check that raises any error logs step.failed and never reaches the job."""
    # The check runs before the job's end line, so an error it didn't expect would stop the job
    # with a traceback and no run.ended.
    def broken_check(*args):
        """Fail with an error that isn't a file error."""
        raise NameError("not a file error")
    monkeypatch.setattr(notify, "check_notices", broken_check)
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock(START))
    job_events.check_after_run(run_log)
    (failed,) = events.read_events(tmp_path)
    assert failed.text == "night: the notice check failed (NameError)"


def test_settings_that_cant_be_decoded_still_let_the_crash_reach_discord(tmp_path, monkeypatch):
    """Check a crash still reaches Discord when the .env can't be decoded."""
    def undecodable():
        """Fail the way a .env that isn't UTF-8 does."""
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    monkeypatch.setattr(job_events, "read_config", undecodable)
    sent = fake_webhook(monkeypatch)
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock(START))
    run_log.start("schedule", "night: starts")
    run_log.crash(RuntimeError("boom"))
    job_events.check_after_run(run_log)
    assert len(sent) == 1 and "night" in sent[0]
