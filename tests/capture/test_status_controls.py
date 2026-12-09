"""Check `python -m capture status` shows control characters from files as escapes.

A cursor, a chat note's folder, the job report and the capture log tail are all text from files,
so each test plants one hostile line and runs the command.
"""
import datetime
import json
import re
import time

import pytest

import capture.__main__
from capture import status

# An ANSI color, a backspace, a bell and a C1 control, then the same with a newline that tries to
# start a second line, and the way `status` shows each one.
CONTROLS = "\x1b[31mRED\x1b[0m\x08\x07\x9b"
CONTROLS_SHOWN = "\\x1b[31mRED\\x1b[0m\\x08\\x07\\x9b"
WITH_NEWLINE = CONTROLS + "\nFORGED line"
WITH_NEWLINE_SHOWN = CONTROLS_SHOWN + "\\x0aFORGED line"
# Every control character except tab and the newline between lines.
LOOSE_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def plant_cursor(settings, name: str, saved: dict) -> None:
    """Write a cursor file in the state folder with this JSON in it."""
    path = settings.state / "cursors" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved), encoding="utf-8")


def plant_cursor_last_run_and_get_line(settings, monkeypatch) -> str:
    """Plant a cursor whose last run is hostile text, and return the line `status` shows."""
    plant_cursor(settings, "codex-testhost.json", {"chats": {}, "last_run": WITH_NEWLINE})
    return f"cursor codex-testhost: 0 chats, last run {WITH_NEWLINE_SHOWN}"


def plant_source_folder_and_get_line(settings, monkeypatch) -> str:
    """Plant a chat note folder with a hostile name, and return the line `status` shows for it."""
    stamp = time.mktime(datetime.datetime(2026, 12, 8, 9, 0).timetuple())
    monkeypatch.setattr(status, "newest_notes", lambda vault: {f"evil{WITH_NEWLINE}": stamp})
    return f"newest note evil{WITH_NEWLINE_SHOWN}: 2026-12-08 09:00"


def plant_job_report_and_get_line(settings, monkeypatch) -> str:
    """Plant a job report with a hostile line, and return the line `status` shows for it."""
    import night.status
    report = f"first\nbad{CONTROLS}\nlast"
    monkeypatch.setattr(night.status, "make_state_report", lambda state: report)
    return f"bad{CONTROLS_SHOWN}"


def plant_log_tail_and_get_line(settings, monkeypatch) -> str:
    """Plant a capture log with hostile text and a lone carriage return, and return its line."""
    settings.state.mkdir(parents=True, exist_ok=True)
    log_bytes = f"2026-12-08 09:00:00 capture hourly: bad{CONTROLS}\rmore\n".encode()
    (settings.state / "capture.log").write_bytes(log_bytes)
    return f"2026-12-08 09:00:00 capture hourly: bad{CONTROLS_SHOWN}\\x0dmore"


PLANTERS = [plant_cursor_last_run_and_get_line, plant_source_folder_and_get_line,
            plant_job_report_and_get_line, plant_log_tail_and_get_line]


@pytest.mark.parametrize("plant", PLANTERS)
def test_status_shows_control_characters_from_a_file_as_escapes(
        settings, capsys, monkeypatch, plant):
    """Check each kind of file text prints its control characters as escapes, on one line."""
    expected = plant(settings, monkeypatch)
    capture.__main__.show_status(settings)
    lines = capsys.readouterr().out.split("\n")
    assert not LOOSE_CONTROLS.search("\n".join(lines))
    assert any(line.startswith(expected) for line in lines)
    assert not any(line.startswith("FORGED") for line in lines)


def test_status_keeps_the_job_reports_line_breaks(settings, capsys, monkeypatch):
    """Check the lines of a job report stay separate lines, with the escapes only inside them."""
    plant_job_report_and_get_line(settings, monkeypatch)
    capture.__main__.show_status(settings)
    lines = capsys.readouterr().out.split("\n")
    assert lines[lines.index("first") + 2] == "last"


def test_status_prints_a_c1_control_to_an_ascii_console_as_an_escape(settings, ascii_console):
    """Check an 8-bit control in the log reaches a redirected console as an escape, not a byte.

    Since the output switched to UTF-8, U+009B (the 8-bit escape) gets through where a cp1252
    stream used to stop the command first.
    """
    settings.state.mkdir(parents=True, exist_ok=True)
    log_line = "2026-12-08 capture: bad\x9b31m\n"
    (settings.state / "capture.log").write_text(log_line, encoding="utf-8")
    read_printed = ascii_console()
    assert capture.__main__.main(["status"]) == 0
    printed = read_printed()
    assert "\x9b" not in printed
    assert "capture: bad\\x9b31m" in printed


def test_status_prints_accents_emoji_cjk_and_tabs_as_they_are(settings, capsys):
    """Check text with no control characters prints unchanged, whatever its script or line ending.

    The log's tab stays a tab, and a log edited on Windows, with a carriage return before each
    newline, still prints one plain line each.
    """
    settings.state.mkdir(parents=True, exist_ok=True)
    log_line = "2026-12-08 capture: caf\u00e9 \U0001f600 \u65e5\u672c\u8a9e\tdone"
    (settings.state / "capture.log").write_bytes((log_line + "\r\n").encode("utf-8"))
    capture.__main__.show_status(settings)
    assert log_line in capsys.readouterr().out.split("\n")


def test_every_control_character_but_tab_becomes_a_two_digit_escape():
    """Check each C0, DEL and C1 control, and only tab, passes through unchanged."""
    for code in [*range(0x00, 0x20), *range(0x7F, 0xA0)]:
        expected = "\t" if code == 0x09 else f"\\x{code:02x}"
        assert status.escape_controls(chr(code)) == expected


def test_each_invisible_unicode_character_becomes_a_four_digit_escape():
    """Check the soft hyphen, zero-width space, separator, bidi override and isolate characters."""
    invisible = [0xAD, 0x61C, 0x180E, 0x200B, 0x2028, 0x2029, *range(0x202A, 0x202F),
                 *range(0x2060, 0x2065), *range(0x2066, 0x2070), 0xFEFF, *range(0xFFF9, 0xFFFC)]
    for code in invisible:
        assert status.escape_controls(f"a{chr(code)}b") == f"a\\u{code:04x}b"


def test_each_tag_character_becomes_an_eight_digit_escape():
    """Check every character from U+E0000 to U+E007F, the ones that hide text, is escaped."""
    for code in range(0xE0000, 0xE0080):
        assert status.escape_controls(f"a{chr(code)}b") == f"a\\U{code:08x}b"


def test_a_tag_run_after_ordinary_text_is_escaped_whole():
    """Check a sentence spelled in tag characters after plain text can't hide from a person."""
    hidden = "".join(chr(0xE0000 + ord(letter)) for letter in "hi")
    escaped = status.escape_controls("note" + hidden + chr(0xE007F))
    assert escaped == "note\\U000e0068\\U000e0069\\U000e007f"


def test_the_england_scotland_and_wales_flags_print_as_they_are():
    """Check a flag emoji, a black flag followed by tags up to the cancel tag, is left alone."""
    for region in ("gbeng", "gbsct", "gbwls"):
        tags = "".join(chr(0xE0000 + ord(letter)) for letter in region) + chr(0xE007F)
        flag = chr(0x1F3F4) + tags
        assert status.escape_controls(f"go {flag} go") == f"go {flag} go"


def test_a_flag_with_no_cancel_tag_is_not_a_flag():
    """Check tags after a black flag that never end in the cancel tag are escaped."""
    unfinished = chr(0x1F3F4) + chr(0xE0067) + chr(0xE0062)
    assert status.escape_controls(unfinished) == chr(0x1F3F4) + "\\U000e0067\\U000e0062"


def test_the_marks_and_joiners_that_real_text_uses_print_as_they_are():
    """Check Persian, Hebrew and emoji text keeps U+200C to U+200F, family emoji included."""
    persian = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
    hebrew = "\u05e9\u05dc\u05d5\u05dd\u200f \u05e2\u05d5\u05dc\u05dd"
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    for text in (persian, hebrew, family, "a\u200eb"):
        assert status.escape_controls(text) == text


def test_the_characters_next_to_the_escaped_ones_print_as_they_are():
    """Check the neighbors of each escaped range, and a plain flag character, pass."""
    neighbors = [0x20, 0x7E, 0xA0, 0xAE, 0x180D, 0x200A, 0x200C, 0x200D, 0x200E, 0x200F, 0x2010,
                 0x2027, 0x202F, 0x205F, 0x2065, 0x2070, 0xFEFE, 0xFF00, 0xFFF8, 0xFFFC, 0xDFFFF,
                 0xE0080, 0x1F3F4]
    for code in neighbors:
        assert status.escape_controls(chr(code)) == chr(code)
    text = "caf\u00e9 \u65e5\u672c\u8a9e"
    assert status.escape_controls(text) == text


def test_status_shows_the_invisible_characters_in_the_log_as_escapes(settings, capsys):
    """Check a right-to-left override and a line separator in the log print as escapes."""
    settings.state.mkdir(parents=True, exist_ok=True)
    log_line = "2026-12-08 capture: \u202etxet\u2028done"
    (settings.state / "capture.log").write_bytes((log_line + "\n").encode("utf-8"))
    capture.__main__.show_status(settings)
    printed = capsys.readouterr().out
    assert "2026-12-08 capture: \\u202etxet\\u2028done" in printed.split("\n")
    assert "\u202e" not in printed and "\u2028" not in printed


def test_status_prints_only_the_last_fifteen_lines_of_the_log(settings, capsys):
    """Check the log tail is the last 15 lines, with the older ones left out."""
    settings.state.mkdir(parents=True, exist_ok=True)
    numbered = "".join(f"log line {number}\n" for number in range(1, 21))
    (settings.state / "capture.log").write_bytes(numbered.encode("utf-8"))
    capture.__main__.show_status(settings)
    lines = capsys.readouterr().out.split("\n")
    assert "log line 5" not in lines
    newest = [f"log line {number}" for number in range(6, 21)]
    assert lines[lines.index("log line 6"):][:15] == newest
