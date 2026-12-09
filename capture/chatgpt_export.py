"""Import ChatGPT history from the official data export (Settings > Data controls > Export).

    python -m capture chatgpt-import PATH [--dry-run]     PATH: the export ZIP, or its folder

The export brings in the whole ChatGPT history in one go, read from a file on this computer: no
network, no login.

Each conversation (a `mapping` tree plus `current_node`) goes through
chatgpt_parse.chat_from_conversation and chatnote.write_chat, like every other source: same note
path, same key scrubbing, same raw JSON file under BONSAI_STATE, with `capture: chatgpt-export`.

The export: older ones have one `conversations.json`; newer ones split it into
`conversations-000.json`, `conversations-001.json` and so on (some tools see `conversations-0.json`
too), plus an `export_manifest.json`, the attachment files and a `chat.html` viewer. Every file
named like that, at any depth, is read. A ZIP is read in place with zipfile: nothing is extracted or
copied, so the export never lands in the vault or in git.

What it does with each chat:
- Dedupes by full conversation id (a chat in two files keeps its newest copy), and finds an existing
  note with notes.find_chat_note, so a chat imported before keeps its note and file name.
- Never rolls a note back. The note's `updated` day is compared first (the vault is shared between
  computers, so the note is the truth); on the same day, this computer's cursor gives the exact
  time; with no cursor entry, the export rewrites the note only when it has more turns. See
  classify().
- A chat that won't parse is skipped and reported (by its id and the error's kind, never its text),
  and the rest go on.

The cursor (BONSAI_STATE/cursors/chatgpt.json, the shape in capture/pull.py) is updated once, at
the end, from what was actually written or confirmed: each such chat's time goes into `chats`, and
the watermark moves up to the newest of them, so anything that reads the cursor later (another
import, say) knows where the vault stands. A chat that failed here and that a chat list would show
(not archived, not in a project) is held in `failures`, so the cursor's floor stays at it and a
later import that writes the chat clears the hold. Chats the import skipped as older are left out of
the cursor, so their newer time there stays. When something in the export can't be placed (a file
that won't read, a failed chat with no id or no time), the watermark doesn't move. A rerun of the
same export changes nothing, the cursor file included.

--dry-run reads the export and the vault and reports the same counts, and writes nothing at all.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from capture import chatgpt_parse
from capture.chatnote import write_chat
from capture.pull import Cursor, epoch, error_kind, local_date
from common import capture_skip, notes

SOURCE = chatgpt_parse.SOURCE
CAPTURE = "chatgpt-export"
# Seconds: update times this close count as the same capture, since one side can be an ISO time
# and the other a float.
SAME = 1.0
OUTCOMES = ("new", "updated", "unchanged", "skipped-older", "sorted-out", "empty", "failed")
_CONV_FILE = re.compile(r"^conversations(?:-(\d+))?\.json$")

NOT_IN_EXPORT = [
    "temporary chats and deleted chats (the export doesn't have them)",
    ("project names and project files (a project chat carries only the project's id, so notes get "
     "no `project:`)"),
    ("attachment and image files (notes show a [file: name] or [image] line; the files stay in the "
     "export)"),
    ("other branches of a chat (the note follows the branch last seen; the raw JSON keeps the "
     "whole tree)"),
]


# --- reading the export ----------------------------------------------------------------------

class ExportError(RuntimeError):
    """Report a path that isn't an export we can read: missing, not a ZIP or folder, or empty."""


@contextlib.contextmanager
def open_export(path: Path | str):
    """Yield every file in the export as a relative posix path, plus a function that reads one.

    The function takes a name and returns its bytes. A ZIP is read in place, never extracted.
    """
    path = Path(path)
    if path.is_dir():
        names = sorted(entry.relative_to(path).as_posix() for entry in path.rglob("*")
                       if entry.is_file())
        yield names, lambda name: (path / name).read_bytes()
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = sorted(info.filename for info in archive.infolist() if not info.is_dir())
            yield names, archive.read
    elif path.exists():
        raise ExportError(f"not a ZIP file or a folder: {path}")
    else:
        raise ExportError(f"no such file or folder: {path}")


def conversation_files(names: list[str]) -> list[str]:
    """Return each `conversations.json` and `conversations-NNN.json` by folder, then number."""
    found = []
    for name in names:
        match = _CONV_FILE.match(PurePosixPath(name).name)
        if match:
            found.append((str(PurePosixPath(name).parent),
                          int(match.group(1)) if match.group(1) else -1, name))
    return [name for _, _, name in sorted(found)]


def is_asset(name: str) -> bool:
    """Say whether a file in the export is an attachment, an image or a project file.

    Those are everything but the JSON data and the HTML viewer.
    """
    return not name.lower().endswith((".json", ".html"))


@dataclass
class Item:
    """Hold one conversation from the export, with where it came from and what's wrong with it."""

    chat_id: str | None
    updated: float | None
    conv: dict | None
    where: str
    problem: str | None = None


def conversation_id(conv: dict) -> str | None:
    """Return the conversation's id, or None when it has no id that's a non-empty string."""
    chat_id = conv.get("conversation_id") or conv.get("id")
    return chat_id.strip() if isinstance(chat_id, str) and chat_id.strip() else None


def check_conversation(conv, where: str) -> Item:
    """Return the Item for one conversation, with a problem set when it can't be imported.

    Its time is the update time, or the create time when that's missing. A boolean never counts as
    a time.
    """
    if not isinstance(conv, dict):
        return Item(None, None, None, where, "not a conversation object")
    chat_id = conversation_id(conv)
    updated = (epoch(conv.get("update_time")) if not isinstance(conv.get("update_time"), bool)
               else None)
    if updated is None:
        updated = (epoch(conv.get("create_time")) if not isinstance(conv.get("create_time"), bool)
                   else None)
    if chat_id is None:
        return Item(None, updated, None, where, "no conversation id")
    where = f"{where} ({chat_id})"
    if not isinstance(conv.get("mapping"), dict) or not conv.get("mapping"):
        return Item(chat_id, updated, conv, where, "no message tree")
    if updated is None:
        return Item(chat_id, None, conv, where, "no update_time or create_time")
    return Item(chat_id, updated, conv, where)


def read_items(names: list[str], read, report: "Report") -> list[Item]:
    """Return every conversation in the export, deduped by id with the newest copy kept.

    Bad items are kept, with their problem, so they get reported and held. A file that won't parse
    is reported and skipped.
    """
    best: dict[str, Item] = {}
    bad: list[Item] = []
    for name in conversation_files(names):
        report.files.append(name)
        try:
            data = json.loads(read(name).decode("utf-8-sig"))
        except Exception as error:   # noqa: BLE001  (one bad file must not stop the others)
            report.bad_files.append(f"{name} ({error_kind(error)})")
            continue
        if not isinstance(data, list):
            report.bad_files.append(f"{name} (not a list of conversations)")
            continue
        for position, conv in enumerate(data):
            item = check_conversation(conv, f"{PurePosixPath(name).name} item {position}")
            if item.chat_id is None:
                bad.append(item)
                continue
            keep_newest(best, item, report)
    return bad + sorted(best.values(), key=lambda kept: (kept.updated or 0, kept.chat_id))


def keep_newest(best: dict[str, Item], item: Item, report: "Report") -> None:
    """Keep an item under its id, unless the copy kept already is good and at least as new.

    Every copy after the first counts as a duplicate in the report.
    """
    old = best.get(item.chat_id)
    if old is not None:
        report.duplicates += 1
        if old.problem is None and (item.problem or (item.updated or 0) <= (old.updated or 0)):
            return
    best[item.chat_id] = item


# --- coverage --------------------------------------------------------------------------------

def is_project_chat(conv: dict) -> bool:
    """Say whether the chat sits in a ChatGPT project."""
    return (conv.get("gizmo_type") == "snorlax"
            or str(conv.get("conversation_template_id") or "").startswith("g-p-")
            or str(conv.get("gizmo_id") or "").startswith("g-p-"))


def is_gpt_chat(conv: dict) -> bool:
    """Say whether the chat is with a custom GPT rather than in a project."""
    gizmo = str(conv.get("gizmo_id") or "")
    return gizmo.startswith("g-") and not is_project_chat(conv)


def attachment_refs(conv: dict) -> int:
    """Count the attachments and images referenced anywhere in the chat's tree, on every branch."""
    count = 0
    for node in (conv.get("mapping") or {}).values():
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict):
            continue
        count += len((message.get("metadata") or {}).get("attachments") or [])
        for part in ((message.get("content") or {}).get("parts") or []):
            if isinstance(part, dict) and (part.get("asset_pointer") or part.get("content_type") in
                                           ("image_asset_pointer", "file_asset_pointer")):
                count += 1
    return count


@dataclass
class Report:
    """Hold what an import found and did, for the printed report and the log line."""

    dry_run: bool = False
    files: list[str] = field(default_factory=list)
    bad_files: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 0))
    problems: list[str] = field(default_factory=list)       # "<where>: <what>", never chat text
    duplicates: int = 0
    total: int = 0
    archived: int | None = None             # None: the field never appears in this export
    projects: int | None = None
    gpts: int | None = None
    attachments: int = 0
    asset_files: int = 0
    held: int = 0
    no_id: int = 0                          # failed chats with no id: the cursor can't hold them
    unplaced: int = 0                       # see update_cursor
    cursor_changed: bool = False
    watermark_moved: bool = False

    def count(self, conv: dict) -> None:
        """Add one chat to the coverage counts.

        A count whose field never appears in the export stays None, so the report can say the field
        is missing instead of claiming zero.
        """
        self.total += 1
        if "is_archived" in conv:
            self.archived = (self.archived or 0) + bool(conv.get("is_archived"))
        if any(key in conv for key in ("gizmo_type", "gizmo_id", "conversation_template_id")):
            self.projects = (self.projects or 0) + is_project_chat(conv)
            self.gpts = (self.gpts or 0) + is_gpt_chat(conv)
        try:
            self.attachments += attachment_refs(conv)
        except Exception:   # noqa: BLE001  (coverage is a count, so a strange tree can't stop it)
            pass

    def summary(self) -> str:
        """Return the outcome counts as one line, the one the capture log gets."""
        counts = self.counts
        return (f"{counts['new']} new, {counts['updated']} updated, "
                f"{counts['unchanged']} unchanged, "
                f"{counts['skipped-older']} skipped (older than the note), "
                f"{counts['sorted-out']} sorted out (on the skip list), "
                f"{counts['empty']} empty, {counts['failed']} failed")

    def lines(self) -> list[str]:
        """Return the printed report: counts, coverage, what the notes lack and what failed."""
        def field_count(count, what):
            """Return the count and what it counts, or say the export has no such field."""
            return f"{count} {what}" if count is not None else f"{what}: field not in this export"
        printed = [("Dry run, nothing written. " if self.dry_run else "") +
                   f"ChatGPT export: {len(self.files)} conversation file(s), {self.total} chats "
                   f"({self.duplicates} duplicate copies dropped)",
                   f"  {self.summary()}",
                   "Coverage:",
                   (f"  {field_count(self.projects, 'project chats')} "
                    f"(imported like any other chat)"),
                   f"  {field_count(self.gpts, 'custom GPT chats')} (imported like any other chat)",
                   (f"  {field_count(self.archived, 'archived chats')} "
                    f"(imported like any other chat)"),
                   f"  {self.attachments} attachment or image references in the chats, "
                   f"{self.asset_files} attachment files in the export (not copied)",
                   "Not in the notes:"] + [f"  {line}" for line in NOT_IN_EXPORT]
        if self.bad_files:
            printed += (["Files that couldn't be read:"]
                        + [f"  {bad_file}" for bad_file in self.bad_files])
        if self.problems:
            printed += ["Chats skipped:"] + [f"  {problem}" for problem in self.problems]
        if not self.dry_run:
            cursor_state = "updated" if self.cursor_changed else "unchanged"
            printed.append(f"Cursor: {cursor_state}"
                           + (f", {self.held} failed chat(s) held in it until an import writes them"
                              if self.held else ""))
        if self.unplaced:
            watermark_stays = "would stay" if self.dry_run else "stays"
            printed.append(f"Cursor watermark {watermark_stays} where it was: {self.unplaced} "
                           f"file(s) or chat(s) couldn't be placed (an unreadable file, or a "
                           f"failed chat with no id or time)")
        return printed


# --- deciding and writing --------------------------------------------------------------------

def classify(settings, cursor: Cursor, chat_id: str, updated: float, n_turns: int) -> str:
    """Return "new", "updated", "unchanged" or "skipped-older" for one chat in the export.

    It decides from the note and this computer's cursor, and the note comes first: the vault is
    shared between computers, and its `updated` day is the truth about what's there. An export day
    before the note's day is older, and one after it is an update. On the same day, the cursor's
    exact time decides when this computer has one. With no cursor entry, the export rewrites the
    note only when it has more turns, because the day alone can't tell two captures on the same day
    apart, and fewer turns would roll the note back.
    """
    path = notes.find_chat_note(settings.vault, SOURCE, chat_id)
    known = cursor.chats.get(chat_id)
    known = float(known) if known is not None else None
    if path is None:
        if known is not None and updated < known - SAME:
            return "skipped-older"
        return "new"
    meta, _ = notes.read_note(path)
    note_day, export_day = str(meta.get("updated") or ""), local_date(updated) or ""
    if note_day and export_day < note_day:
        return "skipped-older"
    if note_day and export_day > note_day:
        return "updated"
    if known is not None:
        if updated > known + SAME:
            return "updated"
        return "skipped-older" if updated < known - SAME else "unchanged"
    try:
        count = int(meta.get("message_count"))
    except (TypeError, ValueError):
        count = 0
    if n_turns > count:
        return "updated"
    return "skipped-older" if n_turns < count else "unchanged"


def can_be_listed(conv: dict | None) -> bool:
    """Say whether ChatGPT's main chat list would show this chat.

    That means it's not archived and not a project chat. Only those are held at the cursor's floor,
    because the main chat list is the one ordered by update time, and archived and project chats
    sit outside that order.
    """
    return isinstance(conv, dict) and not conv.get("is_archived") and not is_project_chat(conv)


@dataclass
class ImportRun:
    """Carry what every chat of one import needs, and what the import has placed so far.

    done holds the chats written or confirmed in the vault, at their export time. held holds the
    ones that failed here, which stay held in the cursor for a later run.
    """

    settings: object
    cursor: Cursor
    skip: set[str]
    today: str
    dry_run: bool
    report: Report
    done: dict[str, float] = field(default_factory=dict)
    held: dict[str, float | None] = field(default_factory=dict)


def read_export(path: Path | str, report: Report) -> list[Item]:
    """Return every conversation in the export, and count its attachment files in the report.

    It raises ExportError when the export holds no conversations file.
    """
    with open_export(path) as (names, read):
        if not conversation_files(names):
            raise ExportError(f"no conversations.json or conversations-NNN.json in {path}")
        report.asset_files = sum(1 for name in names if is_asset(name))
        return read_items(names, read, report)


def record_failure(run: ImportRun, item: Item, problem: str) -> None:
    """Count a chat that failed here, and hold it when it has an id and a chat list shows it."""
    run.report.counts["failed"] += 1
    run.report.problems.append(f"{item.where}: {problem}")
    if not item.chat_id:
        run.report.no_id += 1
    elif can_be_listed(item.conv):
        run.held[item.chat_id] = item.updated


def write_item(run: ImportRun, item: Item) -> str:
    """Return a readable chat's outcome, and write its note when it's new or updated."""
    chat = chatgpt_parse.chat_from_conversation(item.chat_id, item.conv, run.today)
    chat.capture = CAPTURE
    if item.chat_id in run.skip:
        return "sorted-out"
    if not chat.turns:
        return "empty"
    outcome = classify(run.settings, run.cursor, item.chat_id, item.updated, len(chat.turns))
    if outcome in ("new", "updated") and not run.dry_run:
        write_chat(run.settings, chat, item.conv, today=run.today, force=True)
    return outcome


def import_item(run: ImportRun, item: Item) -> None:
    """Import one chat from the export, counting it in the report and placing it in done or held."""
    if isinstance(item.conv, dict):
        run.report.count(item.conv)
    else:
        run.report.total += 1
    if item.problem:
        record_failure(run, item, item.problem)
        return
    try:
        outcome = write_item(run, item)
    except Exception as error:   # noqa: BLE001  (one bad chat must not stop the rest)
        record_failure(run, item, error_kind(error))
        return
    run.report.counts[outcome] += 1
    if outcome != "skipped-older":
        run.done[item.chat_id] = item.updated


def import_export(cfg, path: Path | str, dry_run: bool = False,
                  today: str | None = None) -> Report:
    """Import every chat in the export and return the report.

    It raises ExportError when there's nothing to import.
    """
    # 1. Read every conversation out of the export.
    report = Report(dry_run=dry_run)
    cursor = Cursor(cfg, SOURCE)
    # A chat sorted out of the vault is never written again.
    run = ImportRun(cfg, cursor, capture_skip.ids(cfg.state, SOURCE),
                    today or datetime.date.today().isoformat(), dry_run, report)
    items = read_export(path, report)

    # 2. Decide each chat's outcome and write the new and updated notes, unless it's a dry run.
    for item in items:
        import_item(run, item)

    # 3. Count what can't be placed, and update the cursor once, unless it's a dry run.
    report.unplaced = len(report.bad_files) + report.no_id + sum(
        1 for chat_id, updated in run.held.items()
        if updated is None and chat_id not in cursor.chats)
    if not dry_run:
        report.held, report.cursor_changed, report.watermark_moved = update_cursor(
            cfg, cursor, run.done, run.held, report.unplaced)
    return report


def update_cursor(settings, cursor: Cursor, done: dict[str, float], held: dict[str, float | None],
                  unplaced: int = 0) -> tuple[int, bool, bool]:
    """Record what the import wrote or confirmed, once, at the end.

    It returns how many chats it held, whether the cursor changed and whether the watermark moved.

    - `chats[id]` goes up to the export's time for every chat in `done` (never down).
    - A chat that failed here and that a chat list would show is held in `failures` with its
      time, so the floor (Cursor.floor) stays at it. A failed project or archived chat is
      only reported (see can_be_listed). A failed chat already in `chats` isn't held: the vault has
      it, and a hold would keep the floor down for good.
    - The watermark goes up to the newest time in `done` (never down), but only when every chat in
      the export was placed. `unplaced` counts what can't be: a conversation file that wouldn't
      read, a failed chat with no id, a failed chat a chat list would show but with no time to hold
      it at. Then the watermark stays where it was. When it stays at None, no chat is held either
      (the floor would be the oldest hold and cut any listing there).
    - Nothing is saved when nothing changed, so a rerun leaves the cursor file as it was.
    """
    changed, n_held, moved = False, 0, False
    for chat_id, updated in done.items():
        known = cursor.chats.get(chat_id)
        if known is None or updated > float(known) + SAME:
            cursor.chats[chat_id] = updated
            changed = True
        if chat_id in cursor.failures:
            cursor.failures.pop(chat_id)
            changed = True
    if done and not unplaced:
        newest = max(done.values())
        if cursor.watermark is None or newest > cursor.watermark + SAME:
            cursor.watermark = newest
            changed = moved = True
    if cursor.watermark is not None:
        for chat_id, updated in held.items():
            if chat_id in cursor.chats or chat_id in done or updated is None:
                continue
            n_held += 1
            if chat_id not in cursor.failures:
                cursor.failures[chat_id] = {"tries": 0, "updated": updated}
                changed = True
    if changed:
        cursor.save()
    return n_held, changed, moved
