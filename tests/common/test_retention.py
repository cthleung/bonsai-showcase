"""Retention: old event months deleted, other logs cut by copy and swap."""

import datetime
import json
import os

from common import retention

NOW = datetime.datetime(2026, 11, 25, 3, 30)


def write_lines(path, lines: list[str]) -> None:
    """Write lines to a file, making its folder first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))


def read_lines(path) -> list[str]:
    """Return a file's lines."""
    return path.read_text(encoding="utf-8").splitlines()


def test_going_back_months_lands_on_a_real_day():
    """Check going back some months gives a real day, and clamps to the month's last day."""
    assert retention.go_back_months(NOW, 3) == datetime.datetime(2026, 8, 25, 3, 30)
    may_end, mid_january = datetime.datetime(2026, 5, 31), datetime.datetime(2026, 1, 15)
    assert retention.go_back_months(may_end, 3) == datetime.datetime(2026, 2, 28)
    assert retention.go_back_months(mid_january, 1) == datetime.datetime(2025, 12, 15)


def test_an_event_month_goes_once_it_ended_more_than_twelve_months_ago(tmp_path):
    """Check an event month is deleted once it ended more than twelve months ago."""
    folder = tmp_path / "logs"
    for month in ("2025-09", "2025-10", "2025-11", "2025-12", "2026-11"):
        write_lines(folder / f"events-{month}.jsonl", ["{}"])
    write_lines(folder / "notes.txt", ["not an event file"])
    lines = retention.delete_old_event_files(tmp_path, NOW)
    assert lines == ["retention: deleted events-2025-09.jsonl",
                     "retention: deleted events-2025-10.jsonl"]
    assert sorted(path.name for path in folder.iterdir()) == [
        "events-2025-11.jsonl", "events-2025-12.jsonl", "events-2026-11.jsonl", "notes.txt"]
    first_of_december = datetime.datetime(2026, 12, 1)
    assert retention.delete_old_event_files(tmp_path, first_of_december) == [
        "retention: deleted events-2025-11.jsonl"]


def test_a_text_log_keeps_its_recent_lines_and_their_continuations(tmp_path):
    """Check a text log keeps its recent lines, plus the continuation lines under them."""
    log = tmp_path / "night-run.log"
    write_lines(log, ["2026-07-01 03:30:00 night: old", "Traceback line with no time",
                      "2026-08-24 03:30:00 night: just too old",
                      "2026-08-25 03:30:00 night: kept", "  a continuation",
                      "2026-11-25 03:30:00 night: today"])
    lines = retention.apply_retention(tmp_path, NOW)
    assert lines == ["retention: cut night-run.log to the lines from 2026-08-25 on (3 dropped)"]
    assert read_lines(log) == ["2026-08-25 03:30:00 night: kept", "  a continuation",
                               "2026-11-25 03:30:00 night: today"]
    assert not (tmp_path / "night-run.log.cut").exists()


def test_the_dream_log_time_shape_is_read_too(tmp_path):
    """Check the dream log's own time format is read too."""
    log = tmp_path / "dream" / "night.log"
    write_lines(log, ["2026-01-01T03:30:00 dream: old", "2026-11-01T03:30:00 dream: new"])
    retention.apply_retention(tmp_path, NOW)
    assert read_lines(log) == ["2026-11-01T03:30:00 dream: new"]


def test_a_log_with_no_times_or_nothing_old_is_left_alone(tmp_path):
    """Check a log with no times, or with nothing old, is left alone."""
    no_times = tmp_path / "night-run.log"
    write_lines(no_times, ["output with no time", "more output"])
    recent = tmp_path / "capture.log"
    write_lines(recent, ["some header", "2026-11-20 10:00:00 chatgpt: 3 chats"])
    assert retention.apply_retention(tmp_path, NOW) == []
    assert read_lines(no_times) == ["output with no time", "more output"]
    assert read_lines(recent) == ["some header", "2026-11-20 10:00:00 chatgpt: 3 chats"]


def test_the_llama_and_gateway_logs_are_left_out(tmp_path):
    """Check the llama and gateway logs are never cut."""
    cut_names = {cut.name for cut in retention.list_cuts(NOW)}
    assert not {name for name in cut_names if "llama" in name or name.startswith("gateway/")}
    calls = tmp_path / "gateway" / "calls.jsonl"
    old = json.dumps({"ts": "2026-01-01T10:00:00", "tool": "search"})
    write_lines(calls, [old])
    assert retention.apply_retention(tmp_path, NOW) == []
    assert read_lines(calls) == [old]


def test_a_log_with_only_old_lines_is_emptied(tmp_path):
    """Check a log with only old lines is emptied."""
    log = tmp_path / "night-run.log"
    write_lines(log, ["2026-01-01 03:30:00 night: old", "2026-02-01 03:30:00 night: old"])
    retention.apply_retention(tmp_path, NOW)
    assert log.read_bytes() == b""


def test_the_search_log_keeps_ninety_days(tmp_path):
    """Check the search log keeps its last ninety days, and drops lines with a broken time."""
    queries = tmp_path / "index" / "queries.jsonl"
    old = json.dumps({"ts": "2026-08-01T10:00:00", "query": "old search"})
    new = json.dumps({"ts": "2026-08-28T10:00:00", "query": "new search"})
    far = json.dumps({"ts": "0001-01-01T00:00:00+01:00", "query": "a broken time"})
    write_lines(queries, [old, "not json", far, new, '{"no": "time"}'])
    lines = retention.apply_retention(tmp_path, NOW)
    assert len(lines) == 1
    assert read_lines(queries) == [new, '{"no": "time"}']


def test_a_log_that_grew_is_left_for_the_next_run(tmp_path):
    """Check a log that grew while it was being cut is left for the next run."""
    log = tmp_path / "capture.log"
    write_lines(log, ["2026-01-01 03:15:00 old", "2026-11-25 03:15:00 new"])
    size = log.stat().st_size
    assert retention.swap_in(log, b"new\n", size - 1) == "it grew while it was being cut"
    assert log.stat().st_size == size
    assert not (tmp_path / "capture.log.cut").exists()


def test_a_refused_swap_gives_up_with_one_line(tmp_path, monkeypatch):
    """Check a refused swap gives up with one log line and leaves the log as it was."""
    log = tmp_path / "capture.log"
    write_lines(log, ["2026-01-01 03:15:00 old", "2026-11-25 03:15:00 new"])

    def refuse(source, destination):
        """Fail the way a swap does when another process holds the file open."""
        raise PermissionError("another process holds it open")

    monkeypatch.setattr(os, "replace", refuse)
    assert retention.apply_retention(tmp_path, NOW) == [
        "retention: left capture.log as it is, the swap failed (PermissionError), trying next run"]
    assert len(read_lines(log)) == 2
    assert not (tmp_path / "capture.log.cut").exists()


def test_a_missing_state_folder_changes_nothing(tmp_path):
    """Check a missing state folder changes nothing."""
    assert retention.apply_retention(tmp_path / "nowhere", NOW) == []
