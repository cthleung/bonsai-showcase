"""Check python -m night.status shows control characters from the event and notice files as escapes.

An event's text, trigger, error and job, and a notice's key, come from files, so a line in one can
hold an ANSI sequence, a carriage return, a bell or a newline. Each test plants one such line and
runs the command.
"""

import datetime
import json
import re

import pytest

from common import events, notices, notify
from night import status

NOW = datetime.datetime(2026, 12, 8, 10, 0)
# An ANSI color, a carriage return, a backspace, a bell, a C1 control and a newline that tries to
# start a second line, and the way the report shows them.
HOSTILE = "\x1b[31mRED\x1b[0m\rfake\x08\x07\x9b\nFORGED line"
ESCAPED = "\\x1b[31mRED\\x1b[0m\\x0dfake\\x08\\x07\\x9b\\x0aFORGED line"
# Every control character except tab and the newline between lines.
LOOSE_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def plant_event(state, **fields) -> None:
    """Add one line to the month's event file, with the given fields over made-up ones."""
    record = {"ts": "2026-12-08T09:30:00", "host": "pc", "job": "night", "run": "night 1",
              "event": "step.failed", "level": "warn", "text": "night: index failed", "data": {}}
    path = events.event_file(state, NOW)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({**record, **fields}) + "\n")


def plant_problem_text_and_get_line(state) -> str:
    """Plant a warning with hostile text, and return the line the report should show for it."""
    plant_event(state, text=HOSTILE)
    return f"  2026-12-08 09:30 warn: {ESCAPED}"


def plant_trigger_and_get_line(state) -> str:
    """Plant a run that started by a hostile trigger, and return its line in the report."""
    plant_event(state, event="run.started", data={"trigger": HOSTILE})
    return f"  night: last run 2026-12-08 09:30 by {ESCAPED}, is still running, 30 minutes so far."


def plant_crash_error_and_get_line(state) -> str:
    """Plant a crash with a hostile error, and return the start of its line in the report."""
    plant_event(state, event="run.crashed", data={"error": HOSTILE})
    return f"  night: last run 2026-12-08 09:30 by an unknown start, crashed ({ESCAPED})"


def plant_job_name_and_get_line(state) -> str:
    """Plant a run of a job with a hostile name, and return the start of its line."""
    plant_event(state, job="evil\x1b[31m job", run="evil 1", event="run.started")
    return "  evil\\x1b[31m job: last run 2026-12-08 09:30 by an unknown start"


def plant_notice_key_and_get_line(state) -> str:
    """Plant an open notice with a hostile key, and return its line in the report."""
    opened = datetime.datetime(2026, 12, 7, 8, 0)
    stuck = {f"night.stuck.{HOSTILE}": notices.NoticeRecord(True, opened)}
    assert notify.save_notices(state, stuck)
    return f"  night.stuck.{ESCAPED}: since 2026-12-07 08:00, not told yet"


PLANTERS = [plant_problem_text_and_get_line, plant_trigger_and_get_line,
            plant_crash_error_and_get_line, plant_job_name_and_get_line,
            plant_notice_key_and_get_line]


@pytest.mark.parametrize("plant", PLANTERS)
def test_the_command_shows_control_characters_from_a_file_as_escapes(tmp_path, capsys, plant):
    """Check each kind of line from a file prints its control characters as escapes, on one line."""
    expected = plant(tmp_path)
    assert status.main(["--state", str(tmp_path)], clock=lambda: NOW) == 0
    printed = capsys.readouterr().out
    assert not LOOSE_CONTROLS.search(printed)
    assert any(line.startswith(expected) for line in printed.split("\n"))
    assert not any(line.startswith("FORGED") for line in printed.split("\n"))


def test_a_clean_report_keeps_its_line_breaks_and_its_accents_emoji_and_cjk(tmp_path):
    """Check text with no control characters, in any script, prints as it is, tab included."""
    text = "night: caf\u00e9 \U0001f600 \u65e5\u672c\u8a9e\tindex failed"
    plant_event(tmp_path, text=text)
    report = status.make_state_report(tmp_path, NOW)
    assert f"  2026-12-08 09:30 warn: {text}" in report
    assert report.split("\n")[0] == "Bonsai jobs at 2026-12-08 10:00"
    assert report.count("\n") > 10 and "\\x0a" not in report
