"""The capture log: BONSAI_STATE/capture.log, one scrubbed line per event.

Every capture source writes here: what it read, what it wrote, and why it stopped. A line names an
error by its kind only (capture/pull.py's error_kind), never its text, since a YAML or JSON error
quotes the note or transcript it choked on. Nothing here ever writes a cookie, token or header
value.

The `status` commands print text that came from files, so escape_controls is here for both of them
to show a control character as an escape instead of sending it to the terminal.
"""
from __future__ import annotations

import datetime
import re
from pathlib import Path

from common import notes
from common.scrub import scrub_text

LOG_NAME = "capture.log"
# Newline is in the set on purpose, because each line is printed whole and a newline in one
# starts a line. The zero-width joiner and non-joiner and the left-to-right and right-to-left marks
# (U+200C to U+200F) are left out, because ordinary Persian, Hebrew and Arabic text and emoji
# sequences use them and they can't override or hide text. A flag emoji's tag run is left alone too.
CONTROL_CHARACTERS = re.compile(
    r"(?P<flag>\U0001f3f4[\U000e0020-\U000e007e]+\U000e007f)"
    r"|[\x00-\x08\x0a-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b\u2028\u2029\u202a-\u202e"
    r"\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000e0000-\U000e007f]")


def spell_out_control(match: re.Match) -> str:
    """Return a match as its escape, or a flag emoji's tag run as it is.

    A control gets `\\x1b`, any other character up to U+FFFF gets `\\u202e`, and the tag
    characters above that get `\\U000e0041`.
    """
    if match.lastgroup == "flag":
        return match.group()
    code = ord(match.group())
    if code <= 0x9F:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


def escape_controls(text: str) -> str:
    """Return the text with each control and invisible character shown as an escape.

    A line from a log or an event file can hold an ANSI sequence, a carriage return, a backspace
    or text hidden in tag characters, which would recolor the terminal, overwrite what's on
    screen or reach an agent that reads the output, so the `status` commands print file text
    through this. Tab, accents, emoji and CJK pass as they are.
    """
    return CONTROL_CHARACTERS.sub(spell_out_control, text)


def now() -> str:
    """Return the local time as `YYYY-MM-DD HH:MM:SS`, the stamp on each log line."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(settings, line: str) -> None:
    """Add one line to BONSAI_STATE/capture.log, scrubbed so a stray key can't land there either."""
    path = Path(settings.state) / LOG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{now()} {scrub_text(line.strip())}\n")


def newest_notes(vault: Path) -> dict[str, float]:
    """Return each capture source's newest chat note file time, keyed by the source's folder name.

    A cursor file says when a source last ran, not when it last wrote, and a note whose text
    didn't change is never rewritten, so the newest file time is close to the last write. A file
    that disappears or is locked mid-walk is skipped.
    """
    chats_folder = Path(vault) / notes.CHATS_DIR
    newest: dict[str, float] = {}
    if not chats_folder.is_dir():
        return newest
    for source_folder in sorted(chats_folder.iterdir()):
        if not source_folder.is_dir() or source_folder.name.startswith("."):
            continue
        times = [stamp for stamp in map(note_time, source_folder.rglob("*.md")) if stamp]
        if times:
            newest[source_folder.name] = max(times)
    return newest


def note_time(path: Path) -> float | None:
    """Return a note file's change time, or None for a folder or a file that's gone or locked."""
    try:
        return path.stat().st_mtime if path.is_file() else None
    except OSError:
        return None
