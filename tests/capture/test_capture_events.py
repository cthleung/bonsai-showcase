"""The hourly capture's start and end in the event log, and the job report in `capture status`.

The capture command itself is replaced by a fake, so no source runs.
"""
import datetime

import pytest

from capture import __main__ as capture_cli
from common import events, notices, notify


def run_events(settings) -> list[events.Event]:
    """Return the run.* events in the test's state folder."""
    return [event for event in events.read_events(settings.state) if event.name.startswith("run.")]


@pytest.mark.parametrize("code, level", [(0, "info"), (1, "warn"), (2, "info")])
def test_a_scheduled_capture_writes_its_start_and_its_end(settings, monkeypatch, code, level):
    """A scheduled capture writes its start and its end."""
    monkeypatch.setattr(capture_cli, "main", lambda argv: code)
    assert capture_cli.run_command(["hourly"]) == code
    started, ended = run_events(settings)
    assert started.data == {"trigger": "schedule"} and started.run == ended.run
    assert ended.data["exit_code"] == code and ended.level == level
    assert "capture hourly: starts" in (settings.state / "capture.log").read_text(encoding="utf-8")


def test_a_command_by_hand_writes_no_run(settings, monkeypatch):
    """A command by hand writes no run."""
    monkeypatch.setattr(capture_cli, "main", lambda argv: 0)
    assert capture_cli.run_command(["status"]) == 0
    assert capture_cli.run_command(["codex"]) == 0
    assert run_events(settings) == []


def test_a_capture_that_crashes_still_ends_in_the_log(settings, monkeypatch):
    """A capture that crashes still ends in the log."""
    def crash(argv):
        """Fail the way a broken source module would."""
        raise ImportError("text from a chat")
    monkeypatch.setattr(capture_cli, "main", crash)
    with pytest.raises(ImportError):
        capture_cli.run_command(["hourly"])
    assert [event.name for event in run_events(settings)] == ["run.started", "run.crashed"]
    logged = "".join(path.read_text(encoding="utf-8")
                     for path in (settings.state / "logs").glob("*.jsonl"))
    assert "ImportError" in logged and "text from a chat" not in logged


def test_a_state_folder_that_cant_be_written_never_stops_capture(tmp_path, monkeypatch):
    """A state folder that can't be written never stops capture."""
    blocked = tmp_path / "a file, not a folder"
    blocked.write_text("", encoding="utf-8")
    monkeypatch.setenv("BONSAI_STATE", str(blocked))
    monkeypatch.setattr(capture_cli, "main", lambda argv: 0)
    assert capture_cli.run_command(["hourly"]) == 0


def test_capture_status_prints_every_jobs_report(settings, capsys):
    """Capture status prints every job's report."""
    capture_cli.show_status(settings)
    printed = capsys.readouterr().out
    assert "Bonsai jobs at " in printed and "Open notices:" in printed


def test_a_broken_job_report_still_lets_capture_status_print_its_log(settings, capsys, monkeypatch):
    """A broken job report still lets capture status print its log."""
    import night.status

    def broken_report(state):
        """Fail the way an event folder that can't be listed would."""
        raise PermissionError("C:/somewhere")
    monkeypatch.setattr(night.status, "make_state_report", broken_report)
    (settings.state / "capture.log").parent.mkdir(parents=True, exist_ok=True)
    (settings.state / "capture.log").write_text("2026-11-25 03:05:00 capture hourly: starts\n",
                                           encoding="utf-8")
    capture_cli.show_status(settings)
    printed = capsys.readouterr().out
    assert "job report unavailable (PermissionError)" in printed
    assert "capture hourly: starts" in printed


def test_capture_status_prints_emoji_to_an_ascii_console(settings, ascii_console):
    """Check capture status prints non-ASCII event, notice and log text to an ASCII stdout.

    Before the switch to UTF-8, one emoji in the job report raised UnicodeEncodeError there, and
    the log tail never printed.
    """
    night_log = events.RunLog(settings.state, "night")
    assert night_log.write("step.failed", "night: café \U0001f600 failed", "warn")
    opened = datetime.datetime.now() - datetime.timedelta(hours=1)
    stuck = {"night.stuck.\U0001f600": notices.NoticeRecord(True, opened)}
    assert notify.save_notices(settings.state, stuck)
    log_line = "2026-11-25 03:05:00 capture hourly: é \U0001f600\n"
    (settings.state / "capture.log").write_text(log_line, encoding="utf-8")
    read_printed = ascii_console()
    assert capture_cli.main(["status"]) == 0
    printed = read_printed()
    assert "night: café \U0001f600 failed" in printed
    assert "night.stuck.\U0001f600: since " in printed
    assert "capture hourly: é \U0001f600" in printed


def test_a_bad_byte_in_the_capture_log_still_prints_its_tail(settings, capsys):
    """Check a capture log with a byte that isn't UTF-8 still gets its tail printed.

    A write that got cut off can leave one, and a strict read stopped `status` with
    UnicodeDecodeError right where the tail prints.
    """
    log_bytes = b"2026-11-25 03:05:00 capture hourly: starts \xff\n2026-11-25 03:06:00 done\n"
    settings.state.mkdir(parents=True, exist_ok=True)
    (settings.state / "capture.log").write_bytes(log_bytes)
    capture_cli.show_status(settings)
    printed = capsys.readouterr().out
    assert "capture hourly: starts �" in printed and "03:06:00 done" in printed
