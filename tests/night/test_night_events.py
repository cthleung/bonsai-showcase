"""The night's start, steps and end in the event log, its notices and its one retention pass.

Fakes, a fake clock and temp folders only, from the night's own tests.
"""
import pytest

import night.__main__
import night.run
from common import events, notify, pidlock
from tests.night.test_night import (  # noqa: F401  (settings is a fixture)
    Clock, copy_with_steps, make_night, read_busy_gpu, settings)


def read_events(settings) -> list[events.Event]:
    """Return every event the night wrote in the test's state folder."""
    return events.read_events(settings.state)


def read_log(settings) -> str:
    """Return the night's text log."""
    return (settings.state / night.run.LOG_NAME).read_text(encoding="utf-8")


def inbox_names(settings) -> list[str]:
    """Return the names of the notes in this computer's inbox folder."""
    inbox = settings.vault / "0 Inbox" / settings.inbox_name
    return sorted(path.name for path in inbox.glob("*.md")) if inbox.exists() else []


def fail_dream(dream_settings) -> int:
    """Stop the way a dream that failed does."""
    return 1


def refuse_dream(dream_settings) -> int:
    """Stop the way a dream refused by one of its guards does."""
    return 2


def test_a_night_writes_its_start_one_event_per_step_and_its_end(settings):
    """Check a night writes a start event, one event per step and an end event under one run id."""
    assert make_night(copy_with_steps(settings, True), []).run() == 0
    found = read_events(settings)
    assert len({event.run for event in found}) == 1
    started, ended = found[0], found[-1]
    assert started.name == "run.started" and started.data == {"trigger": "schedule"}
    assert ended.name == "run.ended" and ended.data["exit_code"] == 0 and ended.level == "info"
    steps = [(event.name, event.data["step"]) for event in found if event.name.startswith("step.")]
    assert steps == [("step.done", "index"), ("step.done", "dream"), ("step.skipped", "update")]
    text = read_log(settings)
    assert "night: index ok" not in text      # the step event has no text line of its own
    assert "night: done, index ok, dream ok, update skipped; exit code 0" in text


def test_a_night_run_by_hand_says_so(settings):
    """Check a night run with --any-time says it started by hand."""
    make_night(settings, [], any_time=True).run()
    assert read_events(settings)[0].data == {"trigger": "by-hand"}


def test_a_failed_step_is_told_once_and_clears_when_it_works_again(settings):
    """Check a failed step is told once in the inbox, and the notice clears when it works again."""
    clock = Clock()
    night_run = make_night(copy_with_steps(settings, True), [], dream_step=fail_dream, clock=clock)
    assert night_run.run() == 1
    assert inbox_names(settings) == ["bonsai notice - night.step-failed.dream 2026-11-20.md"]
    failed = [event for event in read_events(settings) if event.name == "step.failed"]
    assert failed[0].data == {"step": "dream"} and failed[0].level == "error"
    clock.current_time = clock.current_time.replace(day=21)
    night_run = make_night(copy_with_steps(settings, True), [], dream_step=fail_dream, clock=clock)
    assert night_run.run() == 1
    assert len(inbox_names(settings)) == 1          # still failing, so nothing new is told
    clock.current_time = clock.current_time.replace(day=22)
    assert make_night(copy_with_steps(settings, True), [], clock=clock).run() == 0
    cleared = [event for event in read_events(settings) if event.name == "notice.cleared"]
    assert [event.data["key"] for event in cleared] == ["night.step-failed.dream"]


def test_a_refused_dream_has_its_own_notice(settings):
    """Check a dream refused by its guards gets its own notice."""
    make_night(copy_with_steps(settings, True), [], dream_step=refuse_dream).run()
    assert inbox_names(settings) == ["bonsai notice - night.refused.dream 2026-11-20.md"]


def test_a_stale_index_is_told(settings):
    """Check a stale index gets a notice in the inbox."""
    make_night(settings, [], gpu=read_busy_gpu, clock=Clock("07:00"),
         last_build=lambda index_settings: "2026-11-17T03:40:00").run()
    assert inbox_names(settings) == ["bonsai notice - night.stale 2026-11-20.md"]


def test_retention_runs_once_per_night_under_the_lock(settings, monkeypatch):
    """Check the retention pass runs once a night, and not while the night lock is held."""
    calls = []

    def count_retention(state, now, cut_one):
        """Count the call and say the night cut one log."""
        calls.append(state)
        return ["retention: cut capture.log to 3 months"]
    monkeypatch.setattr(night.run.retention, "apply_retention", count_retention)
    make_night(settings, []).run()
    assert calls == [settings.state]
    assert "retention: cut capture.log to 3 months" in read_log(settings)
    with pidlock.pid_lock(settings.state / night.run.LOCK_NAME) as got:
        assert got
        assert make_night(settings, []).run() == 2
    assert calls == [settings.state]


def test_retention_that_fails_never_fails_the_night(settings, monkeypatch):
    """Check a retention pass that raises is logged and the night still ends with exit code 0."""
    def broken_retention(state, now, cut_one):
        """Fail the way a log held open by another program does."""
        raise PermissionError("C:/somewhere")
    monkeypatch.setattr(night.run.retention, "apply_retention", broken_retention)
    assert make_night(settings, []).run() == 0
    assert "retention: stopped (PermissionError), trying next night" in read_log(settings)


def test_ctrl_c_in_a_step_leaves_one_end_and_one_run(settings):
    """Check Ctrl+C in a step still leaves one run with a start and an end event."""
    def press_ctrl_c(index_settings, log):
        """Stop the build the way Ctrl+C does."""
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        make_night(settings, [], build_step=press_ctrl_c).run()
    found = read_events(settings)
    assert len({event.run for event in found}) == 1
    assert [event.name for event in found if event.name.startswith("run.")] == \
        ["run.started", "run.ended"]


def test_settings_that_dont_load_leave_one_crash(tmp_path, monkeypatch):
    """Check settings that don't load leave one run.crashed event."""
    state = tmp_path / "state"
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path / "no vault here"))
    monkeypatch.setenv("BONSAI_STATE", str(state))
    assert night.__main__.main([]) == 1
    found = events.read_events(state)
    assert [event.name for event in found if event.name.startswith("run.")] == ["run.crashed"]


def test_the_notices_stay_out_of_the_vault(settings):
    """Check the notices go to the state folder and no JSON reaches the vault."""
    make_night(copy_with_steps(settings, True), [], dream_step=fail_dream).run()
    assert (settings.state / notify.NOTICES_FILE).exists()
    assert not list(settings.vault.rglob("*.json"))


def write_old_capture_log(settings):
    """Write a capture.log whose first line is older than the text logs keep."""
    log = settings.state / "capture.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("2026-01-02 03:05:00 old line\n2026-11-20 03:05:00 new line\n",
                   encoding="utf-8")
    return log


def test_capture_log_is_cut_only_while_the_night_holds_captures_lock(settings):
    """Check capture.log is cut only while the night holds capture's lock."""
    log = write_old_capture_log(settings)
    with pidlock.pid_lock(settings.state / "capture.lock") as got:
        assert got
        night_run = make_night(settings, [])
        night_run.load()
        cut = next(cut for cut in night.run.retention.list_cuts(Clock().now())
                   if cut.name == "capture.log")
        line = night_run.cut_log(settings.state, cut)
    assert line == ("retention: left capture.log as it is, a capture holds its lock, "
                    "trying next night")
    assert "old line" in log.read_text(encoding="utf-8")
    assert "dropped" in night_run.cut_log(settings.state, cut)
    assert log.read_text(encoding="utf-8") == "2026-11-20 03:05:00 new line\n"
