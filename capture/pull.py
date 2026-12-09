"""What the capture sources share: a cursor per source, API times, and how an error may be logged.

The cursor is BONSAI_STATE/cursors/<source>.json: {"watermark": <epoch seconds or null>,
"chats": {chat_id: <update time captured>}, "failures": {chat_id: {"tries": n, "updated": t}},
"gave_up": {...}, "last_run": "..."}. It is saved after every change, so a run that stops partway
through keeps what it did. A cursor file that can't be read stops its source with one log line and
is left as it is (read_cursor_file), so a damaged file never sends a source back to capture
everything again.

A chat that fails (a note that won't parse, say) doesn't block the others: the source holds it in
the cursor (Cursor.hold) and goes on. The cursor's floor (Cursor.floor) is the older of the
watermark and the oldest held chat, so a source that lists by update time reads from below it. A
source that counts tries can use Cursor.fail instead, which gives a chat up after MAX_TRIES runs
and marks it done.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

from common import notes

MAX_TRIES = 3              # runs in a row a single chat may fail before it's given up on


class CursorError(RuntimeError):
    """Report that a cursor file can't be read as a cursor.

    The message is fixed text that names the file and the source and never quotes the file, so the
    capture log and `capture status` can print it whole.
    """


def read_cursor_file(path: Path, source: str) -> dict:
    """Return a cursor file's JSON object, an empty one when the file doesn't exist yet.

    A file that's empty, isn't JSON, holds something other than an object, or can't be read raises
    CursorError, so the source stops with one plain line instead of starting from an empty cursor
    and capturing everything again. Until 2026-11-25 a corrupt file stopped `capture status` with
    "json.decoder.JSONDecodeError", and the local sources quietly started over. A file saved
    with a byte order mark still reads, since Windows PowerShell 5 adds one when a file is fixed by
    hand.
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as read_failure:
        problem = f"can't be read ({type(read_failure).__name__})"
        raise CursorError(cursor_problem(path, source, problem)) from None
    except (ValueError, RecursionError):     # deeply nested brackets overflow the JSON parser
        data = None
    if not isinstance(data, dict):
        raise CursorError(cursor_problem(path, source, "isn't a JSON object"))
    return data


def cursor_problem(path: Path, source: str, problem: str) -> str:
    """Return the line that says what's wrong with a cursor file and what to do about it."""
    return (f"the cursor file cursors/{path.name} {problem}; {source} capture stops until you fix "
            f"it or delete it to start over")


class Cursor:
    """Hold one source's cursor: the watermark, the chats captured, and the ones that failed."""

    def __init__(self, settings, source: str):
        """Read the source's cursor file, which stops the source when it can't be read."""
        self.path = Path(settings.state) / "cursors" / f"{source}.json"
        data = read_cursor_file(self.path, source)
        self.watermark: float | None = data.get("watermark")
        self.chats: dict = data.get("chats", {})
        self.failures: dict = data.get("failures", {})
        self.gave_up: dict = data.get("gave_up", {})

    @property
    def first_run(self) -> bool:
        """Say whether the source has never captured a chat."""
        return self.watermark is None and not self.chats

    def is_new(self, chat_id: str, updated: float | None) -> bool:
        """Say whether a chat was never captured, or changed after its captured update time."""
        seen = self.chats.get(chat_id)
        return seen is None or (updated is not None and updated > float(seen))

    def floor(self, skip=()) -> float | None:
        """Return where listing may stop: the watermark, or an older failure's update time.

        The floor is the older of the watermark and the update time of the oldest chat that failed
        and hasn't been given up on. Failed chats in `skip` don't count, so a source can leave out
        the ones it reads some other way.
        """
        times = [self.watermark] + [failure.get("updated")
                                    for chat_id, failure in self.failures.items()
                                    if chat_id not in skip]
        times = [updated for updated in times if updated is not None]
        return min(times) if times else None

    def mark(self, chat_id: str, updated: float | None) -> None:
        """Record a chat as captured at its update time, move the watermark up, and save."""
        self.chats[chat_id] = updated
        self.failures.pop(chat_id, None)
        if updated is not None and (self.watermark is None or updated > self.watermark):
            self.watermark = updated
        self.save()

    def fail(self, chat_id: str, updated: float | None) -> tuple[int, bool]:
        """Count a failed try and return the tries so far and whether the chat was given up on.

        Giving up marks the chat done, so it no longer holds the floor.
        """
        tries = int((self.failures.get(chat_id) or {}).get("tries", 0)) + 1
        if tries >= MAX_TRIES:
            self.gave_up[chat_id] = {"tries": tries, "updated": updated,
                                     "when": datetime.datetime.now().isoformat(timespec="seconds")}
            self.mark(chat_id, updated)
            return tries, True
        self.failures[chat_id] = {"tries": tries, "updated": updated}
        self.save()
        return tries, False

    def hold(self, chat_id: str, updated: float | None) -> None:
        """Keep a failed chat in failures, so the floor stays at it, without counting a try."""
        tries = int((self.failures.get(chat_id) or {}).get("tries", 0))
        self.failures[chat_id] = {"tries": tries, "updated": updated}
        self.save()

    def save(self) -> None:
        """Write the cursor file with this run's time."""
        notes.write_text_atomic(self.path, json.dumps({
            "watermark": self.watermark, "chats": self.chats, "failures": self.failures,
            "gave_up": self.gave_up,
            "last_run": datetime.datetime.now().isoformat(timespec="seconds")}, indent=1))


def epoch(value) -> float | None:
    """Return an API time as epoch seconds, from epoch seconds or an ISO string.

    An ISO time with no zone is read as UTC, and anything that won't parse gives None.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        parsed = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.timestamp()


def local_date(value) -> str | None:
    """Return an API time as this computer's local date, YYYY-MM-DD, or None when it won't parse."""
    seconds = epoch(value)
    return (datetime.datetime.fromtimestamp(seconds).date().isoformat() if seconds is not None
            else None)


def error_kind(exception: BaseException) -> str:
    """Return what a log line may say about an error: its class and HTTP status, never its text.

    A YAML or JSON error quotes the note or payload it choked on.
    """
    http_status = getattr(exception, "status", None)
    return type(exception).__name__ + (f" HTTP {http_status}" if http_status else "")
