"""The shared event log helper: one call writes the text line and the event line."""

import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

from common import events

START = datetime.datetime(2026, 11, 24, 3, 30, 0)
FAKE_KEY = "sk-ant-" + "a1B2c3D4" * 4


class FakeClock:
    """Return a set time that the test moves forward by hand."""

    def __init__(self, start: datetime.datetime = START):
        """Start the clock at this time."""
        self.now = start

    def __call__(self) -> datetime.datetime:
        """Return the clock's current time."""
        return self.now

    def advance(self, **span) -> None:
        """Move the clock forward by a timedelta given as keyword arguments."""
        self.now += datetime.timedelta(**span)


def read_lines(path: Path) -> list[str]:
    """Return a file's lines."""
    return path.read_text(encoding="utf-8").splitlines()


def read_records(state: Path, month: str = "2026-11") -> list[dict]:
    """Return the event lines of one month's file as dicts."""
    return [json.loads(line) for line in read_lines(state / "logs" / f"events-{month}.jsonl")]


def test_a_run_writes_the_text_line_and_the_event_line(tmp_path):
    """Check a run writes both its text log lines and its event records, in order."""
    clock = FakeClock()
    run_log = events.RunLog(tmp_path, "night", events.TEXT_LOGS["night"], clock=clock, host="pc")
    assert run_log.start("schedule", "night: the night run of 2026-11-24 starts")
    clock.advance(seconds=5)
    assert run_log.write("step.done", "  night: index built  ", data={"chats": 12})
    clock.advance(minutes=41)
    assert run_log.end(0, "night: done")

    assert read_lines(tmp_path / "night-run.log") == [
        "2026-11-24 03:30:00 night: the night run of 2026-11-24 starts",
        "2026-11-24 03:30:05 night: index built",
        "2026-11-24 04:11:05 night: done",
    ]
    records = read_records(tmp_path)
    assert [list(record) for record in records] == [list(events.EVENT_KEYS)] * 3
    first, middle, last = records
    assert first == {"ts": "2026-11-24T03:30:00", "host": "pc", "job": "night",
                     "run": run_log.run_id, "event": "run.started", "level": "info",
                     "text": "night: the night run of 2026-11-24 starts",
                     "data": {"trigger": "schedule"}}
    assert run_log.run_id.startswith("night 2026-11-24T03:30:00 ")
    assert middle["event"] == "step.done" and middle["data"] == {"chats": 12}
    assert middle["text"] == "night: index built"
    assert last["event"] == "run.ended" and last["level"] == "info"
    assert last["data"] == {"exit_code": 0, "seconds": 2465.0}
    assert {record["run"] for record in records} == {run_log.run_id}


def test_a_failed_exit_code_is_an_error(tmp_path):
    """Check a run that ends with a nonzero exit code is logged at the error level."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock())
    run_log.start("schedule", "night: starts")
    run_log.end(1, "night: failed")
    last = read_records(tmp_path)[-1]
    assert last["level"] == "error" and last["data"]["exit_code"] == 1


def test_each_job_keeps_its_own_time_shape_and_echo(tmp_path, capsys):
    """Check each job's text log keeps its own time format, and only some jobs echo."""
    clock = FakeClock()
    events.RunLog(tmp_path, "dream", events.TEXT_LOGS["dream"], clock=clock).write(
        "step.done", "dream: wrote the digest ")
    events.RunLog(tmp_path, "capture", events.TEXT_LOGS["capture"], clock=clock).write(
        "step.done", "chatgpt: 3 chats")
    assert read_lines(tmp_path / "dream" / "night.log") == [
        "2026-11-24T03:30:00 dream: wrote the digest "]
    assert read_lines(tmp_path / "capture.log") == ["2026-11-24 03:30:00 chatgpt: 3 chats"]
    printed = capsys.readouterr().out
    assert "dream: wrote the digest" in printed and "chatgpt" not in printed


def test_a_run_across_midnight_at_the_month_end_uses_both_files(tmp_path):
    """Check a run that crosses a month end writes to both months' event files."""
    clock = FakeClock(datetime.datetime(2026, 11, 30, 23, 59, 50))
    run_log = events.RunLog(tmp_path, "night", clock=clock)
    run_log.start("by-hand", "night: starts")
    clock.advance(seconds=20)
    run_log.end(0, "night: done")
    assert len(read_records(tmp_path, "2026-11")) == 1
    assert len(read_records(tmp_path, "2026-12")) == 1
    found = events.read_events(tmp_path)
    assert [event.name for event in found] == ["run.started", "run.ended"]
    assert {event.run for event in found} == {run_log.run_id}


def test_keys_are_scrubbed_in_both_lines_and_in_the_data(tmp_path):
    """Check a key is scrubbed from the text line, the event line and the event data."""
    run_log = events.RunLog(tmp_path, "capture", events.TEXT_LOGS["capture"], clock=FakeClock())
    run_log.write("notice", f"capture: saw {FAKE_KEY}", "warn", {"nested": [f"x {FAKE_KEY}"]})
    for path in (tmp_path / "capture.log", tmp_path / "logs" / "events-2026-11.jsonl"):
        text = path.read_text(encoding="utf-8")
        assert FAKE_KEY not in text and "[REDACTED:ANTHROPIC_KEY]" in text


def test_data_json_cant_hold_still_gets_written(tmp_path):
    """Check event data that JSON can't hold directly is still written, as text."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock())
    data = {"path": Path("a") / "b", "when": START, "ratio": float("nan"), 3: "number key"}
    assert run_log.write("step.done", "night: odd data", data=data)
    written = read_records(tmp_path)[0]["data"]
    assert written["path"] == str(Path("a") / "b") and written["ratio"] == "nan"
    assert written["when"] == "2026-11-24 03:30:00" and written["3"] == "number key"


def test_writing_never_raises(tmp_path):
    """Check every write method returns False instead of raising when the log can't be written."""
    blocked = tmp_path / "state"
    blocked.write_text("a file where the state folder should be", encoding="utf-8")
    run_log = events.RunLog(blocked, "night", events.TEXT_LOGS["night"], clock=FakeClock())
    assert run_log.start("schedule", "night: starts") is False
    assert run_log.end(0, "night: done") is False
    assert run_log.crash(OSError("boom")) is False

    looped: dict = {}
    looped["self"] = looped
    assert events.RunLog(tmp_path, "night", clock=FakeClock()).write("x", "y", data=looped) is False

    def broken_clock():
        """Fail the way a clock that broke does."""
        raise ValueError("the clock broke")

    assert events.RunLog(tmp_path, "night", clock=broken_clock).start("schedule", "x") is False


def test_a_text_log_that_cant_be_written_still_leaves_the_event_line(tmp_path):
    """Check the event line is still written when the text log can't be."""
    (tmp_path / "night-run.log").mkdir()
    run_log = events.RunLog(tmp_path, "night", events.TEXT_LOGS["night"], clock=FakeClock())
    assert run_log.write("step.done", "night: done") is False
    assert read_records(tmp_path)[0]["text"] == "night: done"


def test_a_crash_before_the_start_keeps_only_the_error_kind(tmp_path):
    """Check a crash before the run started logs only the error's kind, never its message."""
    run_log = events.RunLog(tmp_path, "night", events.TEXT_LOGS["night"], clock=FakeClock())
    assert run_log.crash(ModuleNotFoundError("No module named 'yaml' from a note's text"))
    record = read_records(tmp_path)[0]
    assert record["event"] == "run.crashed" and record["level"] == "error"
    assert record["data"] == {"error": "ModuleNotFoundError", "seconds": None}
    assert record["run"].startswith("night 2026-11-24T03:30:00 ")
    assert "note" not in (tmp_path / "night-run.log").read_text(encoding="utf-8")


def test_the_reader_skips_torn_lines_and_reads_an_offset(tmp_path):
    """Check the reader skips torn and odd lines, and turns an offset time into local time."""
    folder = tmp_path / "logs"
    folder.mkdir()
    good = {"ts": "2026-11-24T03:30:00", "host": "pc", "job": "night", "run": "r1",
            "event": "run.started", "level": "info", "text": "t", "data": {"trigger": "schedule"}}
    with_offset = {**good, "ts": "2026-11-24T04:00:00+00:00", "data": "not a dict"}
    lines = [json.dumps(good), '{"ts": "2026-11-24T03:31', "[1, 2]", json.dumps(with_offset)]
    (folder / "events-2026-11.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "events-notes.jsonl").write_text("not a month\n", encoding="utf-8")
    found = events.read_events(tmp_path)
    assert len(found) == 2
    assert sorted(len(event.data) for event in found) == [0, 1]
    offset_event = next(event for event in found if event.data == {})
    expected = datetime.datetime(2026, 11, 24, 4, tzinfo=datetime.timezone.utc).astimezone()
    assert offset_event.when == expected.replace(tzinfo=None)


def test_reading_from_a_date_skips_older_months_and_events(tmp_path):
    """Check reading from a date skips older months and older events in the same month."""
    clock = FakeClock(datetime.datetime(2026, 10, 31, 12, 0))
    run_log = events.RunLog(tmp_path, "night", clock=clock)
    run_log.write("step.done", "october")
    clock.now = datetime.datetime(2026, 11, 2, 12, 0)
    run_log.write("step.done", "november second")
    clock.now = datetime.datetime(2026, 11, 20, 12, 0)
    run_log.write("step.done", "november twentieth")
    found = events.read_events(tmp_path, since=datetime.datetime(2026, 11, 10))
    assert [event.text for event in found] == ["november twentieth"]
    assert events.read_events(tmp_path / "nowhere") == []


class BrokenText:
    """Raise when anything asks for this value's text."""

    def __str__(self) -> str:
        """Raise when anything asks for this value's text."""
        raise RuntimeError("no text for you")


def test_hostile_inputs_never_raise(tmp_path):
    """Check odd inputs (no state folder, a number, an object with no text) never raise."""
    assert events.RunLog(None, "night", events.TEXT_LOGS["night"], clock=FakeClock()).write(
        "step.done", "x") is False
    run_log = events.RunLog(tmp_path, "night", events.TEXT_LOGS["night"], clock=FakeClock())
    assert run_log.write("step.done", 12345) is True
    assert run_log.write("step.done", "x", data={"bad": BrokenText()}) is False
    assert run_log.write("step.done", BrokenText()) is False
    assert events.RunLog(tmp_path, "night", clock=lambda: "not a time").start("x", "y") is False
    assert read_records(tmp_path)[0]["text"] == "12345"


def test_a_run_that_had_nothing_to_do_can_end_as_info(tmp_path):
    """Check a run can end with a nonzero code and still be logged at the info level."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock())
    run_log.start("schedule", "night: starts")
    run_log.end(2, "night: nothing to do", level="info")
    assert read_records(tmp_path)[-1]["level"] == "info"

# Each child waits for a shared start time, then appends its lines as fast as it can.
APPEND_SCRIPT = """
import sys, time
from pathlib import Path
from common import events
path, writer, count, start = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
while time.time() < start:
    pass
for number in range(count):
    events.append_line(path, f'{{"writer": {writer}, "number": {number}, "pad": "{"x" * 150}"}}')
"""


def test_several_processes_appending_at_once_lose_no_lines(tmp_path):
    """Check several processes appending at once lose no lines and don't mix their text."""
    path = tmp_path / "logs" / "events-2026-11.jsonl"
    writers, count = 4, 500
    repo = Path(__file__).resolve().parents[2]
    start = time.time() + 2
    children = [subprocess.Popen([sys.executable, "-c", APPEND_SCRIPT, str(path), str(writer),
                                  str(count), str(start)], cwd=repo)
                for writer in range(writers)]
    assert [child.wait(timeout=120) for child in children] == [0] * writers
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines.pop() == ""
    written = {(record["writer"], record["number"]) for record in map(json.loads, lines)}
    assert len(lines) == writers * count
    assert written == {(writer, number) for writer in range(writers) for number in range(count)}


def test_a_line_separator_in_the_text_doesnt_split_the_event(tmp_path):
    """Check a Unicode line separator in the text doesn't split one event into two."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock())
    run_log.start("schedule", "night: starts")
    assert run_log.end(0, "done here and\x85there")
    found = events.read_events(tmp_path)
    assert [event.name for event in found] == ["run.started", "run.ended"]
    assert found[-1].text == "done here and\x85there"


def test_a_lone_surrogate_becomes_a_question_mark_instead_of_losing_the_line(tmp_path):
    """Check a lone surrogate turns into a ? instead of losing the line."""
    run_log = events.RunLog(tmp_path, "capture", events.TEXT_LOGS["capture"], clock=FakeClock())
    assert run_log.write("notice", "capture: title \ud800 broken", data={"title": "\udfff"})
    found = events.read_events(tmp_path)
    assert found[0].text == "capture: title ? broken" and found[0].data == {"title": "?"}
    assert "title ? broken" in (tmp_path / "capture.log").read_text(encoding="utf-8")


def test_a_time_out_of_range_skips_the_line(tmp_path):
    """Check an event time that can't be shown in local time skips that line."""
    folder = tmp_path / "logs"
    folder.mkdir()
    good = {"ts": "2026-11-24T03:30:00", "run": "r1", "event": "run.started"}
    far_times = ("0001-01-01T00:00:00+01:00", "9999-12-31T23:00:00-05:00",
                 "1900-01-01T00:00:00+00:00")
    lines = [json.dumps(good)] + [json.dumps({**good, "ts": when}) for when in far_times]
    (folder / "events-2026-11.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    found = events.read_events(tmp_path)
    assert datetime.datetime(2026, 11, 24, 3, 30) in [event.when for event in found]
    assert events.read_local_time("0001-01-01T00:00:00+01:00") is None


def test_a_caller_passing_the_wrong_kinds_gets_false_instead_of_an_error(tmp_path):
    """Check wrong argument kinds make the call return False or True without raising."""
    run_log = events.RunLog(tmp_path, "night", clock=FakeClock())
    assert run_log.end(0, "x", data=["a"]) is True
    assert run_log.end(0, "x", data="abc") is True
    assert read_records(tmp_path)[-1]["data"] == {"exit_code": 0, "seconds": None}
    wrong_text_log = events.RunLog(tmp_path, "night", Path("night-run.log"), clock=FakeClock())
    assert wrong_text_log.write("step.done", "x") is False
