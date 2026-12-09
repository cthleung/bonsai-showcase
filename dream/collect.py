"""Gather the new notes the night job reads, plus the existing notes and homes the model sees.

It reads inbox notes and chat notes that are new or changed since the last run, plus the existing
memory notes and PARA homes the model needs to spot duplicates.

The watermark is per note, in <vault state>/state.json:

    {"watermark": "2026-11-18T02:00:05",
     "seen": {"<vault-relative path>": {"hash": ..., "turns_done": 12, "turns_total": 12}}}

A note is read again when its hash changes (frontmatter minus `captured` and `sorted`, plus
body). For a chat note only the turns after `turns_done` are sent, so a chat that grew by two turns
costs two turns. A long chat is split into pieces by turn, and pieces the night's cap leaves out
roll to the next night. The watermark only moves after a night that read everything it found, so
they stay inside the window.

Only new material is read. Inbox notes are always looked at. A chat note is looked at
only when it's new since the last finished night run (`since`, the watermark's date):

    captured on or after `since`              capture wrote it after the last run
    updated on or after `since` - 2 days      and the chat itself changed lately

The second rule is what keeps the backfill out. Capture's ChatGPT trickle writes old chats every
hour with a fresh `captured` date, so `captured` alone can't tell a 2023 chat from a new one. The
2 days cover capture's lag (it runs hourly) and a short capture outage. A chat captured since
`since` whose last update is older is history: the profile spike reads it, not the night job.
The first run (no watermark) looks back BONSAI_DREAM_FIRST_DAYS days, 3 by default.

Chats moved out of the vault are never read: anything with `excluded:` set,
and anything under `4 Archive/chats-excluded/` (that folder isn't in the read list at all).

`visibility` comes from the source note's frontmatter (capture sets it for chats), else "private".
The model never sees or sets it.
"""
from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from common.notes import CHATS_DIR, EXCLUDED_DIR, parse
from common.scrub import scrub_text
from common.turns import parse_turns
from index import chunking

INBOX_DIRS = ("0 Inbox/win", "0 Inbox/mac")
VISIBILITIES = ("private", "creative", "career", "public")
MAX_PIECE_CHARS = 100_000     # One piece of a note, about 25k tokens.
MAX_CALL_CHARS = 120_000      # The sources in one claude call.
MAX_NIGHT_CHARS = 400_000     # The sources in one night, across calls.
MAX_INDEX_NOTES = 500
FIRST_DAYS = 3                # How far back the first night run looks, without a watermark.
UPDATED_LAG_DAYS = 2          # How long before `since` a chat's last update can be and still count.


@dataclass
class Piece:
    """Hold one chunk of one source note, as the model will read it."""

    note_path: str               # The vault-relative path, with forward slashes.
    kind: str                    # "chat" or "inbox".
    title: str
    link: str                    # The file stem, for [[link]].
    visibility: str
    date: str                    # The note's updated or created date, or the file's date.
    hash: str
    text: str
    turns: tuple[int, int] | None = None     # The first and last turn in this piece.
    turns_total: int | None = None
    key: str = ""                # S1, S2 and so on, set when the piece is packed into a call.


@dataclass
class Batch:
    """Hold the pieces that go into one claude call."""

    pieces: list[Piece] = field(default_factory=list)

    @property
    def chars(self) -> int:
        """Return how many characters of text the batch's pieces hold."""
        return sum(len(piece.text) for piece in self.pieces)


def rel_path(vault: Path, path: Path) -> str:
    """Return the path relative to the vault, with forward slashes."""
    return Path(path).relative_to(vault).as_posix()


def visibility_of(meta: dict) -> str:
    """Return the note's visibility from its frontmatter, or private when it's unset or unknown."""
    value = str(meta.get("visibility", "")).strip().lower()
    return value if value in VISIBILITIES else "private"


AUTHOR_KEY = "written_by"   # the user sets this by hand on a chat: "user" or "other".
AUTHOR_VALUES = ("user", "other")
# Scripts set `captured` and `sorted`, and the user sets `written_by` by hand, so none of them is a
# change in what the note says.
HASH_SKIP = ("captured", "sorted", AUTHOR_KEY)


def note_hash(meta: dict, body: str) -> str:
    """Return a short hash of the note's frontmatter and body, leaving out the HASH_SKIP keys."""
    meta = {key: value for key, value in meta.items() if key not in HASH_SKIP}
    blob = yaml.safe_dump(meta, sort_keys=True, allow_unicode=True) + "\n---\n" + body
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _file_date(path: Path) -> str:
    """Return the date the file last changed, as YYYY-MM-DD."""
    return datetime.date.fromtimestamp(path.stat().st_mtime).isoformat()


def _cut(text: str, limit: int) -> str:
    """Return the text cut to `limit` characters, with a line saying how much was left out."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[cut here: {len(text) - limit} more characters not shown]\n"


def split_turns(body: str, message_count=None) -> list[tuple[int, str]]:
    """Return (turn number, turn text) for each turn in a chat note, or [] with no turn headings.

    The turns are common.turns.parse_turns's, so a turn heading inside a code block doesn't start a
    turn. Pass the note's `message_count` so a lone fenced heading can be told from a real one.
    """
    return [(turn.number, turn.text.rstrip() + "\n")
            for turn in parse_turns(body, message_count).turns]


def skip_note(meta: dict) -> bool:
    """Return whether dream leaves this note alone.

    That's any draft the user is still editing (`status: draft`, inbox or chat), capture's login
    notices (`source: capture` or a `capture` tag), every other notice a job wrote (`type:
    notice`), and chats moved out of the vault (`excluded:` set). Without the notice type, the
    dream would read the night's stray-files note as an inbox note and pay to send it to Claude.
    """
    tags = meta.get("tags") or []
    tags = [tags] if isinstance(tags, str) else tags
    return (bool(meta.get("excluded"))
            or str(meta.get("status", "")).strip().lower() == "draft"
            or str(meta.get("source", "")).strip().lower() == "capture"
            or str(meta.get("type", "")).strip().lower() == "notice"
            or "capture" in [str(tag).lower() for tag in tags])


def author_override(meta: dict, note_path: str = "", log=None) -> str:
    """Return the user's own ruling on who wrote a chat: "user", "other", or "" for none.

    They set it by hand in the note's frontmatter (`written_by: other`), and it beats whatever
    dream.filter marked, both ways. Any other value is ignored, and with `log` it gets one line
    naming the note and the value, so a typo doesn't pass in silence.
    """
    raw = meta.get(AUTHOR_KEY)
    value = "" if raw is None else str(raw).strip().lower()
    if value in AUTHOR_VALUES:
        return value
    if value and log:
        log(f"can't read {AUTHOR_KEY}: {raw!r} in {note_path or 'a note'}, so it's ignored "
            f"(it should be {' or '.join(AUTHOR_VALUES)})")
    return ""


def is_written_by_someone_else(override: str, note_path: str, marked: set[str]) -> bool:
    """Return whether a chat was written by someone else, so profile and dream leave it alone.

    `override` is the user's `written_by` ruling (author_override), and it decides when it's there.
    Otherwise the chat counts when dream.filter marked its path in `marked`.
    """
    if override:
        return override == "other"
    return note_path in marked


def day_of(value) -> str:
    """Return 'YYYY-MM-DD' from a frontmatter date, or '' when there's none.

    YAML may give a date object, so the value is read as text.
    """
    text = str(value or "").strip()[:10]
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else ""


def since_date(watermark: str | None, today: datetime.date, first_days: int = FIRST_DAYS) -> str:
    """Return the first day a chat counts as new.

    That's the watermark's date, or `first_days` back on a first run, which has no watermark.
    """
    day = day_of(watermark)
    return day or (today - datetime.timedelta(days=max(0, int(first_days)))).isoformat()


def chat_window(meta: dict, since: str) -> str:
    """Return where a chat falls against `since`: 'new', 'history' or 'old'.

    It's 'new' when the chat counts as new material since `since`, 'history' when capture wrote it
    since then but the chat itself is older (the backfill), and 'old' when capture wrote it before.
    A note with no dates counts as new, so nothing is dropped for a missing field.
    """
    captured = day_of(meta.get("captured"))
    if captured and captured < since:
        return "old"
    updated = day_of(meta.get("updated")) or day_of(meta.get("created"))
    lag = (datetime.date.fromisoformat(since)
           - datetime.timedelta(days=UPDATED_LAG_DAYS)).isoformat()
    if updated and updated < lag:
        return "history"
    return "new"


def source_files(vault: Path) -> list[Path]:
    """Return the inbox notes from both computers and the chat notes outside the excluded folder.

    Only .md files count. The digest itself sits in 0 Inbox/, not in win/ or mac/, so it's never
    read back.
    """
    vault = Path(vault)
    files: list[Path] = []
    for folder in INBOX_DIRS:
        root = vault / folder
        if root.is_dir():
            files += sorted(path for path in root.rglob("*.md") if path.is_file())
    chats = vault / CHATS_DIR
    if chats.is_dir():
        files += sorted(path for path in chats.rglob("*.md") if path.is_file())
    excluded = (vault / EXCLUDED_DIR).as_posix() + "/"
    return [path for path in files
            if not path.name.startswith(".") and not path.as_posix().startswith(excluded)]


@dataclass(frozen=True)
class _SourceNote:
    """Hold one source note as read from the vault: its path, frontmatter, body and content hash."""

    note_path: str      # The vault-relative path, with forward slashes.
    path: Path
    meta: dict
    body: str
    content_hash: str

    @property
    def is_chat(self) -> bool:
        """Return whether the note sits in the chats folder."""
        return self.note_path.startswith(CHATS_DIR.as_posix() + "/")


def _chat_pieces(note: _SourceNote, seen_entry: dict | None, max_piece: int) -> list[Piece]:
    """Split the unread turns of one chat note into pieces of at most `max_piece` characters.

    Only the turns after `turns_done` are read, so a chat that grew costs only its new turns.
    """
    meta, path = note.meta, note.path
    chat_turns = split_turns(note.body, meta.get("message_count"))
    title = str(meta.get("title") or path.stem)
    visibility = visibility_of(meta)
    date = str(meta.get("updated") or meta.get("created") or _file_date(path))
    if not chat_turns:   # With no turn headings, the chat is read like a plain note.
        return [Piece(note.note_path, "chat", title, path.stem, visibility, date,
                      note.content_hash, _cut(note.body, max_piece))]
    total = max(number for number, _ in chat_turns)
    done = int(seen_entry.get("turns_done", 0)) if seen_entry else 0
    if done > total:   # The note was rewritten shorter, so it's all read again.
        done = 0
    todo = [(number, turn_text) for number, turn_text in chat_turns if number > done]
    head = (f"Chat: {title}\nsource: {meta.get('source', '')}, created {meta.get('created', '')}, "
            f"updated {meta.get('updated', '')}, {total} turns in all\n\n")
    pieces: list[Piece] = []
    gathered: list[tuple[int, str]] = []
    size = len(head)

    def flush():
        """Add the turns gathered so far as one piece."""
        if gathered:
            text = head + "".join(turn_text for _, turn_text in gathered)
            pieces.append(Piece(note.note_path, "chat", title, path.stem, visibility, date,
                                note.content_hash, text, (gathered[0][0], gathered[-1][0]),
                                total))

    for number, turn_text in todo:
        turn_text = _cut(turn_text, max_piece - len(head))
        if gathered and size + len(turn_text) > max_piece:
            flush()
            gathered, size = [], len(head)
        gathered.append((number, turn_text))
        size += len(turn_text)
    flush()
    return pieces


def _inbox_piece(note: _SourceNote, max_piece: int) -> Piece:
    """Return the one piece an inbox note makes: its whole text, cut to `max_piece` characters."""
    meta, path = note.meta, note.path
    title = str(meta.get("title") or path.stem)
    date = str(meta.get("date") or meta.get("updated") or _file_date(path))
    text = f"Inbox note: {note.note_path}\n\n" + path.read_text(encoding="utf-8")
    return Piece(note.note_path, "inbox", title, path.stem, visibility_of(meta), date,
                 note.content_hash, _cut(text, max_piece))


def _read_source(vault: Path, path: Path) -> _SourceNote | None:
    """Read one source note, or return None when it can't be read or dream leaves it alone."""
    try:
        meta, body = parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError):
        return None
    if skip_note(meta):
        return None
    return _SourceNote(rel_path(vault, path), path, meta, body, note_hash(meta, body))


def _chat_in_window(note: _SourceNote, since: str, history: list[str] | None) -> bool:
    """Return whether a chat is new since `since`, adding it to `history` when it's old news.

    A chat that capture wrote lately but that is itself older goes on `history` when there is one.
    """
    window = chat_window(note.meta, since)
    if window == "history" and history is not None:
        history.append(note.note_path)
    return window == "new"


def _chat_is_read(entry: dict | None, content_hash: str) -> bool:
    """Return whether the night already read every turn of the chat as it is now."""
    return bool(entry and entry.get("hash") == content_hash
                and entry.get("turns_done", 0) >= (entry.get("turns_total") or 0))


def collect(vault: Path, seen: dict, max_piece: int = MAX_PIECE_CHARS, since: str | None = None,
            history: list[str] | None = None) -> list[Piece]:
    """Return every piece of every source note that's new or changed since `seen`.

    With `since` (a 'YYYY-MM-DD'), chat notes outside the window (chat_window) are left out, and the
    ones that are history (captured lately, but old) go on `history` when a list is given, for the
    log.
    """
    vault = Path(vault)
    pieces: list[Piece] = []
    for path in source_files(vault):
        note = _read_source(vault, path)
        if note is None:
            continue
        entry = seen.get(note.note_path)
        if note.is_chat:
            if since and not _chat_in_window(note, since, history):
                continue
            if not _chat_is_read(entry, note.content_hash):
                pieces += _chat_pieces(note, entry, max_piece)
        elif not (entry and entry.get("hash") == note.content_hash):
            pieces.append(_inbox_piece(note, max_piece))
    for piece in pieces:
        piece.text = scrub_text(piece.text)   # Keys never go to the model either.
    return pieces


def pack(pieces: list[Piece], max_call: int = MAX_CALL_CHARS,
         max_night: int = MAX_NIGHT_CHARS) -> tuple[list[Batch], list[Piece]]:
    """Group pieces into calls, and return the batches and the pieces left for another night.

    Pieces of one chat stay in order: once one piece of a chat is left over, the later ones are too.
    """
    batches: list[Batch] = []
    left: list[Piece] = []
    blocked: set[str] = set()
    total = 0
    batch = Batch()
    for piece in pieces:
        if piece.note_path in blocked or total + len(piece.text) > max_night:
            left.append(piece)
            blocked.add(piece.note_path)
            continue
        if batch.pieces and batch.chars + len(piece.text) > max_call:
            batches.append(batch)
            batch = Batch()
        batch.pieces.append(piece)
        total += len(piece.text)
    if batch.pieces:
        batches.append(batch)
    for packed in batches:
        for number, piece in enumerate(packed.pieces, 1):
            piece.key = f"S{number}"
    return batches, left


def mark_seen(seen: dict, pieces: list[Piece]) -> dict:
    """Record the pieces as read in `seen`, and return it.

    Only pieces whose call worked belong here.
    """
    for piece in pieces:
        if piece.turns:   # Pieces of one chat arrive in turn order, so the last one read wins.
            seen[piece.note_path] = {"hash": piece.hash, "turns_done": piece.turns[1],
                                     "turns_total": piece.turns_total}
        else:
            seen[piece.note_path] = {"hash": piece.hash, "turns_done": 0, "turns_total": 0}
    return seen


# --- what's already in the vault ------------------------------------------------------------

def memory_files(vault: Path) -> list[Path]:
    """Return the memory notes: each project's memory folder, and everything under 2 Areas.

    Paths that search never shows (index/chunking.py's off_limits: the diary, the long view and
    rejected claims) are left out, because existing_notes sends this list to the model.
    """
    vault = Path(vault)
    files: list[Path] = []
    projects = vault / "1 Projects"
    if projects.is_dir():
        for mem in sorted(projects.glob("*/memory")):
            files += sorted(path for path in mem.rglob("*.md") if path.is_file())
    areas = vault / "2 Areas"
    if areas.is_dir():
        files += sorted(path for path in areas.rglob("*.md") if path.is_file())
    return [path for path in files
            if not path.name.startswith(".") and not chunking.off_limits(rel_path(vault, path))]


def existing_notes(vault: Path, limit: int = MAX_INDEX_NOTES) -> list[dict]:
    """Describe each memory note in a dict, for the model's duplicate checks.

    Each dict has "rel", "name", "type", "description", "visibility" and "snippet". The snippet is
    the body's first 200 characters once every run of whitespace is a single space, with keys
    scrubbed. A note search leaves out (one marked `excluded`, or a diary) is left out here too.
    """
    memory_notes = []
    for path in memory_files(vault)[:limit]:
        try:
            text = path.read_text(encoding="utf-8")
            meta, body = parse(text)
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError):
            continue
        if chunking.skip_reason(text) is not None:
            continue
        snippet = " ".join(body.split())[:200]
        memory_notes.append({
            "rel": rel_path(vault, path),
            "name": str(meta.get("name") or path.stem),
            "type": str(meta.get("type") or ""),
            "description": scrub_text(str(meta.get("description") or "")),
            "visibility": visibility_of(meta),
            "snippet": scrub_text(snippet),
        })
    return memory_notes


def homes(vault: Path) -> list[str]:
    """Return the folders a new memory note can go in: project memory folders, areas and Profile."""
    vault = Path(vault)
    folders = []
    if (vault / "1 Projects").is_dir():
        folders += [f"1 Projects/{folder.name}/memory/"
                    for folder in sorted((vault / "1 Projects").iterdir())
                if folder.is_dir() and not folder.name.startswith(".")]
    if (vault / "2 Areas").is_dir():
        folders += [f"2 Areas/{folder.name}/" for folder in sorted((vault / "2 Areas").iterdir())
                if folder.is_dir() and not folder.name.startswith(".")]
    if "2 Areas/Profile/" not in folders:
        folders.append("2 Areas/Profile/")
    return folders
