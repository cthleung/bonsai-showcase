"""Capture local Codex sessions as one vault note per thread.

    python -m capture codex [--dry-run]     # also part of `python -m capture hourly`

Reads only the session transcripts: `$CODEX_HOME/sessions/**/rollout-*.jsonl`, and the
`rollout-*.jsonl.zst` files Codex compresses older sessions to (BONSAI_CODEX_SESSIONS to point
elsewhere; by default ~/.codex/sessions). Nothing else in `.codex` is opened: not the login file,
the SQLite databases, their WAL files, the logs or any other device state. Nothing is copied or
synced; `raw:` points at the rollout file(s) on this computer.

A note makes a Codex thread searchable and readable by agents everywhere. It doesn't make the thread
resumable in Codex on another computer: Codex Remote and Handoff do that, and this doesn't try to.

What a rollout file holds (as of Codex 0.169):
- One JSON record a line: {timestamp, ordinal, type, payload}. The first is `session_meta`: the
  thread `id` (a UUID v7, made on the computer that started the thread), `cwd`, `source`,
  `thread_source`, and for a subagent thread `parent_thread_id`.
- `response_item` records are what the model saw and said: `message` (role user, assistant or
  developer), `reasoning` (`summary` holds the reasoning summaries shown in the app; the rest is
  encrypted and dropped), tool calls (`custom_tool_call`, `function_call` and any other `*_call`)
  and their output (`*_output`), and `compaction`.
- `event_msg` records repeat the same content for the app (`item_completed` with UserMessage,
  AgentMessage, Reasoning, CommandExecution, McpToolCall, FileChange and ContextCompaction items,
  `task_complete`, token counts). Only FileChange is read from them, for the changed-file marker.
- `turn_context` (the model), `compacted` (a compaction, with a replay of old messages that's
  skipped), `world_state`, `token_usage_record`: settings and bookkeeping, not kept.

What's kept: the user's messages, the assistant's replies (progress notes and final answers) and the
reasoning summaries. Tool calls become one marker line per run of calls, file changes a marker with
the file names, and a compaction a marker. Injected context (`<environment_context>` and the like)
is dropped. A message the user wrote around a quote (the app's "Response annotations") keeps the
quoted text and the comment; one that brings in a ChatGPT chat keeps the request and the chat's
title.

Continued threads: a thread can go on in a second file, `rollout-<time>-<thread>_<segment>.jsonl`,
whose `session_meta` has the same thread id and a `history_base` with `end_ordinal_exclusive`. The
second file picks up from that point of the first: the first file's records from that ordinal on are
a branch the thread left (the last turn, redone, say), so they're dropped and the second
file's records follow. Any number of segments join this way, in time order, into the parent's note.

Compressed sessions: Codex compresses older rollout files to `.jsonl.zst` in the same folder
(a reader that only looked for `.jsonl` files missed them). A compressed file reads the same as
a plain one, and a thread can mix the two, like a compressed first file and a plain continuation.
When one file is there in both forms, only the plain copy is read, which is the rule Codex follows
itself (`codex-rs/rollout/src/compression.rs`), since Codex writes a compressed file back out as
plain `.jsonl` before adding to it.

Subagent threads (`source` is a subagent, like the guardian reviews of `thread_source:
guardian_review`) are skipped and counted: their "user" is Codex, not the user.

Not seen yet, so not handled specially: archived threads (Codex moves their files out of
`sessions/`; the note stays as last captured), renamed threads (the name isn't in the rollout, so
the title stays the first message's), and whether a thread id is the same on another computer after
a handoff (a UUID v7 is unique, and the note's file name is fixed by it, so a second host would
rewrite the same note and set `host:` to itself).
"""
from __future__ import annotations

import datetime
import importlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from capture import sessionnote
from capture.chatnote import Turn
from capture.pull import error_kind
from common import config

SOURCE = "codex"
CAPTURE = "codex-rollout"
AGENT_NAME = "Codex"
FILE_RX = re.compile(r"^rollout-(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})-"
                     r"(?P<id>[0-9A-Fa-f-]{36})"
                     r"(?:_(?P<segment>[0-9A-Fa-f-]{36}))?\.jsonl(?:\.zst)?$")
COMPRESSED_SUFFIX = ".zst"
# The largest plain rollout seen was 7.2 MB, so this leaves a wide margin.
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
FEED_BYTES = 4096
WRITE_BYTES = 16 * 1024 * 1024
INJECTED = re.compile(r"^\s*<(?P<tag>[A-Za-z_][\w -]*)>.*</(?P=tag)>\s*$", re.S)
INJECTED_PREFIXES = ("# AGENTS.md instructions", "<environment_context>", "<user_instructions>")
REQUEST = re.compile(r"(?:^|\n)## My request:\s*\n")


def sessions_dir(settings) -> Path:
    """Return Codex's sessions folder: the setting, $CODEX_HOME/sessions or ~/.codex/sessions."""
    if getattr(settings, "codex_sessions", None):
        return Path(settings.codex_sessions)
    home = os.environ.get("CODEX_HOME")
    return (Path(home) if home else Path.home() / ".codex") / "sessions"


def parse_time(value) -> datetime.datetime | None:
    """Return an ISO time as an aware datetime, in UTC when it names no zone, or None."""
    if not value:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=datetime.timezone.utc)


def list_rollouts(root: Path) -> list[Path]:
    """Return every rollout file under Codex's sessions folder, plain or compressed, by name.

    A file that's there both as `.jsonl` and as `.jsonl.zst` is listed once, as the plain copy,
    because that's the one Codex adds to.
    """
    paths = [path for path in sorted(root.rglob("rollout-*.jsonl*")) if FILE_RX.match(path.name)]
    plain = {path for path in paths if path.suffix != COMPRESSED_SUFFIX}
    return [path for path in paths
            if path.suffix != COMPRESSED_SUFFIX or path.with_suffix("") not in plain]


def decompress_zstd(data: bytes) -> bytes:
    """Return what every zstd frame in the data holds, raising an error for a bad file.

    An empty file, a cut-off one and one that unpacks past MAX_DECOMPRESSED_BYTES all fail their
    thread, which the next run tries again. Both readers are imported here, so a computer with
    neither only fails its compressed threads.
    """
    if not data:
        raise ValueError("the .jsonl.zst file is empty")
    # Python before 3.14 must not import compression, since a stray package by that name would run.
    if sys.version_info >= (3, 14):
        try:
            zstd_module = importlib.import_module("compression.zstd")
        except ImportError:
            return decompress_with_zstandard(data)
        return decompress_with_standard_library(data, zstd_module)
    return decompress_with_zstandard(data)


def refuse_past_the_limit(total: int) -> None:
    """Raise an error when the unpacked size so far is over MAX_DECOMPRESSED_BYTES."""
    if total > MAX_DECOMPRESSED_BYTES:
        raise ValueError(f"the .jsonl.zst file unpacks past the {MAX_DECOMPRESSED_BYTES} "
                         "byte limit")


def decompress_with_standard_library(data: bytes, zstd_module) -> bytes:
    """Decompress zstd frames with Python 3.14's compression.zstd, each frame to its end.

    Each call may produce at most one byte past the limit, so a file that unpacks to gigabytes
    stops early instead of filling memory.
    """
    pieces, remaining, total = [], data, 0
    while remaining:
        reader = zstd_module.ZstdDecompressor()
        piece = reader.decompress(remaining, max_length=MAX_DECOMPRESSED_BYTES - total + 1)
        total += len(piece)
        refuse_past_the_limit(total)
        if not reader.eof:
            raise ValueError("the .jsonl.zst file ends part way through a zstd frame")
        pieces.append(piece)
        remaining = reader.unused_data
    return b"".join(pieces)


def decompress_with_zstandard(data: bytes) -> bytes:
    """Decompress zstd frames with the zstandard package, for Python before 3.14.

    Its stream reader returns nothing for a cut-off file, so each frame is read on its own, 4 KB
    at a time, and has to reach its end. The big write size is there because the default takes 15
    seconds to unpack 200 MB.
    """
    try:
        import zstandard
    except ImportError as error:
        raise ImportError("reading a .jsonl.zst rollout needs zstd: Python 3.14 or newer built "
                          "with zstd, or the zstandard package (pip install -r requirements.txt, "
                          "or pip install zstandard on a Python 3.14 that has no zstd)") from error
    pieces, remaining, total = [], data, 0
    while remaining:
        reader = zstandard.ZstdDecompressor().decompressobj(write_size=WRITE_BYTES)
        fed = 0
        while fed < len(remaining) and not reader.eof:
            piece = reader.decompress(remaining[fed:fed + FEED_BYTES])
            fed += FEED_BYTES
            total += len(piece)
            refuse_past_the_limit(total)
            pieces.append(piece)
        if not reader.eof:
            raise ValueError("the .jsonl.zst file ends part way through a zstd frame")
        remaining = reader.unused_data + remaining[fed:]
    return b"".join(pieces)


# --- one file -> records --------------------------------------------------------------------------

@dataclass
class Segment:
    """Hold one rollout file: its session_meta, its other records and how many lines were bad."""

    path: Path
    meta: dict
    records: list[dict]
    bad: int = 0
    size: int = 0

    @property
    def thread_id(self) -> str:
        """Return the thread id from session_meta, else from the file name, else the file's stem."""
        match = FILE_RX.match(self.path.name)
        return str(self.meta.get("id") or (match.group("id") if match else self.path.stem))

    @property
    def started(self) -> datetime.datetime:
        """Return when the file started: session_meta's time, the file name's or its mtime."""
        parsed = parse_time(self.meta.get("timestamp"))
        if parsed:
            return parsed
        match = FILE_RX.match(self.path.name)
        if match:
            return datetime.datetime.strptime(match.group("ts"), "%Y-%m-%dT%H-%M-%S").astimezone()
        return datetime.datetime.fromtimestamp(self.path.stat().st_mtime, datetime.timezone.utc)


def read_segment(path: Path) -> Segment:
    """Read a plain or compressed rollout file, keeping every record that parses.

    A bad line (a partial last line on a live file, say) is counted instead. The segment's size is
    the file's size on disk.
    """
    records, meta, bad = [], {}, 0
    raw = path.read_bytes()
    contents = decompress_zstd(raw) if path.suffix == COMPRESSED_SUFFIX else raw
    # Split on "\n" only, since splitlines() also breaks on U+2028 and friends, which JSON strings
    # may hold.
    for line in contents.decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(record, dict):
            bad += 1
            continue
        if record.get("type") == "session_meta" and not meta:
            meta = record.get("payload") if isinstance(record.get("payload"), dict) else {}
            continue
        records.append(record)
    return Segment(path, meta, records, bad, len(raw))


def join_segments(segments: list[Segment]) -> list[dict]:
    """Return one thread's records in order, from its segments in time order.

    Each continued segment cuts the records before it at its history_base.end_ordinal_exclusive,
    then adds its own.
    """
    records: list[dict] = []
    for segment in sorted(segments, key=lambda segment: segment.started):
        base = segment.meta.get("history_base") or {}
        end = base.get("end_ordinal_exclusive") if isinstance(base, dict) else None
        if records and isinstance(end, int) and base.get("thread_id") in (None, segment.thread_id):
            records = [record for record in records
                       if not isinstance(record.get("ordinal"), int) or record["ordinal"] < end]
        records += segment.records
    return records


def is_subagent(meta: dict) -> bool:
    """Tell whether a thread is a subagent's, such as a guardian review, whose "user" is Codex."""
    source = meta.get("source")
    return (isinstance(source, dict) and "subagent" in source) \
        or bool(meta.get("parent_thread_id")) \
        or str(meta.get("thread_source") or "") == "guardian_review"


# --- records -> turns -----------------------------------------------------------------------------

def content_text(payload: dict) -> str:
    """Return a message's text, with `[image]` or `[file: name]` for each image or file in it."""
    pieces = []
    for part in payload.get("content") or []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type") or ""
        if kind in ("input_text", "output_text", "text") and isinstance(part.get("text"), str):
            pieces.append(part["text"])
        elif kind in ("input_image", "image"):
            pieces.append("[image]")
        elif kind in ("input_file", "file"):
            pieces.append(f"[file: {part.get('filename') or 'file'}]")
    return "\n\n".join(piece for piece in pieces if piece.strip())


def annotation_lead(before: str) -> list[str]:
    """Return the lead for the app's response annotations: each quoted text and its comment.

    When no annotation can be read, the lead is one marker saying an earlier answer was quoted.
    """
    lead = []
    found = re.search(r"<response-annotations>\s*(\[.*?\])\s*</response-annotations>", before,
                      re.S)
    try:
        quotes = json.loads(found.group(1)) if found else []
    except ValueError:
        quotes = []
    for quote in quotes if isinstance(quotes, list) else []:
        if not isinstance(quote, dict) or not str(quote.get("text") or "").strip():
            continue
        lead.append(sessionnote.quote_block(str(quote["text"])))
        if str(quote.get("annotation") or "").strip():
            lead.append(f"On that: {str(quote['annotation']).strip()}")
    return lead or ["*[quoted an earlier answer]*"]


def referenced_chat_title(before: str) -> str:
    """Return the title of the ChatGPT chat a message brings in, from its first JSON line."""
    for line in before.splitlines():
        if not line.strip().startswith("{"):
            continue
        try:
            return str((json.loads(line) or {}).get("title") or "")
        except (ValueError, AttributeError):
            return ""
    return ""


def unwrap_user(text: str) -> tuple[str | None, str]:
    """Return a user message as the note shows it, or None for injected context, and its title text.

    A message built around `## My request:` keeps the request as its title text. What came before
    the request becomes a short lead: the quoted text and comment of the app's response
    annotations, the title of a ChatGPT chat it brings in, or else the text as written.
    """
    stripped = text.strip()
    if not stripped or stripped.startswith(INJECTED_PREFIXES) or INJECTED.match(stripped):
        return None, ""
    match = REQUEST.search(text)
    if not match:
        return stripped, stripped
    before, request = text[:match.start()], text[match.end():].strip()
    if "# Response annotations:" in before:
        lead = annotation_lead(before)
    elif "## Referenced ChatGPT conversation:" in before:
        title = referenced_chat_title(before)
        title_note = ": " + title if title else ""
        lead = [f"*[brought in a ChatGPT chat{title_note}]*"]
    else:
        lead = [before.strip()]
    return "\n\n".join(part for part in lead + [request] if part), request


def changed_files_marker(item: dict) -> str | None:
    """Return one line naming the files a FileChange item changed, or None when it names none."""
    changes = item.get("changes")
    if not isinstance(changes, dict) or not changes:
        return None
    names = []
    for path in changes:
        name = re.split(r"[\\/]", str(path))[-1]
        if name and name not in names:
            names.append(name)
    shown = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
    return f"*[changed files: {shown}]*"


def response_part(payload: dict) -> tuple | None:
    """Return what one response_item record adds, or None when it adds nothing.

    A message from the user comes back as ("user", shown, plain) from unwrap_user, and everything
    else as an answer part: ("text", ...), ("think", ...), ("mark", ...) or ("tool", name).
    """
    payload_type = str(payload.get("type") or "")
    if payload_type == "message":
        role = payload.get("role")
        text = content_text(payload)
        if role == "user":
            shown, plain = unwrap_user(text)
            return ("user", shown, plain) if shown is not None else None
        return ("text", text) if role == "assistant" and text.strip() else None
    if payload_type == "reasoning":
        summary = "\n\n".join(str(part.get("text") or "")
                              for part in payload.get("summary") or []
                              if isinstance(part, dict) and part.get("text"))
        return ("think", summary) if summary.strip() else None
    if payload_type == "compaction":
        return ("mark", "*[context compacted]*")
    if payload_type.endswith("_call"):
        return ("tool", str(payload.get("name")
                            or payload_type.replace("_call", "").replace("_", " ")))
    return None


def record_part(record_type, payload: dict) -> tuple | None:
    """Return what one rollout record adds, or None when it adds nothing.

    A turn_context record gives ("model", name or None), and the rest give what response_part
    gives, or a marker.
    """
    if record_type == "turn_context":
        return ("model", payload.get("model"))
    if record_type == "compacted":
        return ("mark", "*[context compacted]*")
    if record_type == "event_msg" and payload.get("type") == "item_completed":
        item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
        marker = changed_files_marker(item) if item.get("type") == "FileChange" else None
        return ("mark", marker) if marker else None
    if record_type == "response_item":
        return response_part(payload)
    return None


def add_user_message(turns: list[sessionnote.TurnDraft], shown: str, when) -> None:
    """Start a turn with the user's message, or join it to a turn that has only a message so far."""
    if turns and not turns[-1].parts and turns[-1].prompt:
        turns[-1].prompt += "\n\n" + shown
    else:
        turns.append(sessionnote.TurnDraft(shown, when))


def turns_from_records(records: list[dict]) -> tuple[list[Turn], str, str,
                                                     list[datetime.datetime]]:
    """Return the turns, the model, the first message for the title and the records' times.

    Only a record with a payload and a timestamp that parses gives a time.
    """
    turns: list[sessionnote.TurnDraft] = []
    model, first, times = "unknown", "", []
    # 1. Put each record's words or marker into the turn it belongs to.
    for record in records:
        payload = record.get("payload")
        if not isinstance(payload, dict):
            continue
        when = parse_time(record.get("timestamp"))
        if when:
            times.append(when)
        part = record_part(record.get("type"), payload)
        if part is None:
            continue
        if part[0] == "model":
            model = str(part[1] or model)
        elif part[0] == "user":
            _, shown, plain = part
            first = first or plain
            add_user_message(turns, shown, when)
        else:
            # An answer that comes before any message still needs a turn, or it would be lost.
            if not turns:
                turns.append(sessionnote.TurnDraft("", None))
            turns[-1].parts.append(part)
    # 2. Render the turns, leaving out one with no message and nothing but tool calls.
    finished = [turn.finish() for turn in turns
                if turn.prompt or any(kind != "tool" for kind, _ in turn.parts)]
    return finished, model, first, times


def visibility_for(cwd: str, repos: dict | None = None) -> str:
    """Return a session's visibility from the repo it ran in, the way capture/claude_code.py does.

    A session that ran inside a repo named in `repos` (BONSAI_REPO_VISIBILITY) gets that repo's,
    and the rest are private. Without `repos`, config.REPO_VISIBILITY is used.
    """
    repos = config.REPO_VISIBILITY if repos is None else repos
    for part in re.split(r"[\\/]", cwd or ""):
        if part.lower() in repos:
            return repos[part.lower()]
    return "private"


def build_session(segments: list[Segment], host: str, today: str,
                  repos: dict | None = None) -> sessionnote.Session | None:
    """Build one thread's session note from its segments, or return None when it has no turns."""
    segments = sorted(segments, key=lambda segment: segment.started)
    head = segments[0]
    turns, model, first, times = turns_from_records(join_segments(segments))
    if not turns:
        return None
    started = head.started
    created = sessionnote.local_date(started) or today
    updated = sessionnote.local_date(max(times)) if times else created
    cwd = str(head.meta.get("cwd") or "")
    title = sessionnote.short_title(first) or "untitled Codex session"
    return sessionnote.Session(
        source=SOURCE, chat_id=head.thread_id, title=title, created=created,
        updated=max(updated, created), turns=turns, agent="codex", agent_name=AGENT_NAME,
        folder=created[:4], raw=[sessionnote.posix(segment.path) for segment in segments],
        visibility=visibility_for(cwd, repos), host=host, capture=CAPTURE, model=model,
        intro=(f"Codex session, captured from its local transcript. The user's messages, the "
               f"replies and the reasoning summaries are kept as written; tool calls and their "
               f"output are cut to one-line markers, and the full transcript is the `raw:` file "
               f"on the `host:` computer. This note makes the session searchable and readable by "
               f"agents everywhere; it doesn't make the thread resumable in Codex on another "
               f"computer."),
        extra={"cwd": cwd})


# --- the run --------------------------------------------------------------------------------------

def list_thread_files(session_run: sessionnote.SessionRun) -> sessionnote.FileGroups:
    """Group every rollout file in Codex's sessions folder by thread, counting them in the report.

    A thread with a file that can't be read is held back, since the file is gone since the listing
    or locked.
    """
    report, cursor = session_run.report, session_run.cursor
    threads = sessionnote.FileGroups()
    root = sessions_dir(session_run.settings)
    if not root.is_dir():
        return threads
    for path in list_rollouts(root):
        match = FILE_RX.match(path.name)
        key = sessionnote.posix(path)
        report.files += 1
        thread_id = match.group("id").lower()
        try:
            stamp = sessionnote.FileCursor.stamp(path)
        except OSError as error:
            report.counts["unreadable files"] += 1
            report.notes_.append(f"couldn't read {path.name} ({error_kind(error)}), skipped "
                                 f"this run")
            threads.held.add(thread_id)
            continue
        threads.groups.setdefault(thread_id, {})[key] = (path, stamp)
        if cursor.changed(key, stamp):
            report.changed_files += 1
            threads.changed.add(thread_id)
    return threads


def capture_thread(session_run: sessionnote.SessionRun, group: dict) -> str | None:
    """Read one changed thread and write its note, and return the note's path in the vault.

    A subagent thread is counted and skipped, and a thread with no turns gets no note.
    """
    report = session_run.report
    segments = [read_segment(path) for path, _ in group.values()]
    report.read += 1
    report.source_bytes += sum(segment.size for segment in segments)
    report.malformed += sum(segment.bad for segment in segments)
    head = min(segments, key=lambda segment: segment.started)
    if is_subagent(head.meta):
        report.counts["skipped"] += 1
        report.counts["subagent threads"] += 1
        report.kinds["codex subagent"] += 1
        return None
    report.kinds["codex"] += 1
    if session_run.secrets is None:
        # Secrets are matched by value only from the repos in Bonsai's own settings, never from a
        # folder a transcript names.
        from capture.claude_code import repo_of
        session_run.secrets = sessionnote.secrets_for(
            [repo_of(folder) for folder, _ in session_run.settings.specstory_dirs])
    session = build_session(segments, session_run.host, session_run.today,
                            session_run.settings.repo_visibilities)
    if session is None:
        report.counts["empty"] += 1
        return None
    _, path, _ = session_run.write(session)
    return session_run.note_path(path)


def run(cfg, dry_run: bool = False, today: str | None = None,
        host: str | None = None) -> sessionnote.Report:
    """Write a note for every thread whose rollout files changed, and return the run's report.

    A dry run reads everything and writes no note, cursor or log line. A thread that fails is
    counted, and the next run tries it again.
    """
    # 1. List the rollout files by thread, holding back a thread with a file that can't be read.
    session_run = sessionnote.SessionRun(cfg, SOURCE, dry_run, today, host)
    report = session_run.report
    threads = list_thread_files(session_run)
    report.sessions = len(threads.groups)
    report.counts["failed"] += len(threads.held & threads.changed)
    # 2. Read and write each changed thread, skipping subagent threads.
    for number, thread_id in enumerate(sorted(threads.changed - threads.held), 1):
        group = threads.groups[thread_id]
        try:
            note = capture_thread(session_run, group)
            session_run.mark(group, thread_id, note, number)
        except Exception as error:   # noqa: BLE001  (one bad thread must not stop the rest)
            session_run.count_failure("thread", thread_id, error)
    # 3. Save the cursor and log the counts.
    session_run.finish()
    return report
