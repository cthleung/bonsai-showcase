"""Capture Claude Code sessions from Claude Code's own transcripts, one vault note per session.

    python -m capture claude-code-transcripts [--dry-run]
    python -m capture hourly          # only when BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS=1

Claude Code keeps a transcript of every session on the computer it runs on, in every repo:
`~/.claude/projects/<project folder>/<session id>.jsonl` (BONSAI_CLAUDE_PROJECTS points elsewhere,
and so does CLAUDE_CONFIG_DIR). The Mac's transcripts come through a synced folder outside the vault
(BONSAI_CLAUDE_TRANSCRIPT_DROP): the Mac's drop job (capture/claude_code_drop.py) scrubs each one
and copies it to `<drop>/<mac host>/<project folder>/<session id>.jsonl`, and this module reads that
folder beside its own. The PC writes every note, so capture's folder keeps one writer.

What a transcript holds (as of Claude Code 2.1):
one JSON record a line, with a top-level `type`. This module reads five kinds and skips the rest
(api-request logs, file-history backups, session-owner ids, cost and mode bookkeeping):
- `user`: the user's message when `origin.kind` is `human` (or when there's no `origin` and it isn't
  `isMeta`, which a terminal session may do), and otherwise injected text: a tool result, a skill
  body, a task notification, a message from another session, a compaction summary. A record with no
  `origin` falls back to its `turnOrigin`, which says `sdk` for a prompt a script sent through
  `claude -p` or the Agent SDK: that's never the user's, and a session with only those is skipped.
- `assistant`: one content block a record (text, thinking, tool_use), several records a reply.
- `attachment` of type `queued_command`: a message the user typed while Claude was working, which
  never becomes a `user` record.
- `system` of subtype `compact_boundary`: a compaction.
- `ai-title` and `custom-title`: the session's title, rewritten often; a rename wins.

Subagents run in `<session id>/subagents/agent-<id>.jsonl` and carry the parent's session id, so
only the main file of each session is read, and each Agent call in it becomes one marker line
(`*[a subagent worked: <what it was asked> (<agent type>)]*`).

Trimming follows capture/claude_code.py: the user's messages and the replies are kept as written,
reasoning that isn't empty is a quote, every run of tool calls is one marker line, and editor and
system text is dropped or cut to a marker.

The note: `3 Resources/chats/claude-code/<repo>/<YYYY-MM-DD> <title> (<id8>).md`, `source:
claude-code` like the SpecStory notes, `capture: claude-code-transcript`, `host:` the computer the
session ran on, `repo:` and `cwd:` from the folder the session started in, and `project:` the
project note whose `repo:` URL ends in that repo's name. Visibility comes from that folder too: the
`=<visibility>` of a BONSAI_SPECSTORY_DIRS entry for that repo, else by the repo's entry in
BONSAI_REPO_VISIBILITY. The folder a session started in decides all of these, since the shell
wanders.

No session twice: a session SpecStory also recorded already has a SpecStory note with the same
`chat_id`, and this source rewrites that note in place (same file, its visibility, tags and sorted
kept). From then on the note says `capture: claude-code-transcript`, and while this source is on,
capture/claude_code.py leaves that session alone (left_to_transcripts). A session this source
wrote no note for stays with SpecStory, so a session never ends up with nobody capturing it.

Sessions started in a temp folder (test runs and harness scratchpads) and scripted sessions are
skipped and counted.

The cursor is BONSAI_STATE/cursors/claude-code-transcripts-<host>.json, one per computer the
sessions ran on, in the shape capture/sessionnote.py describes. A partial last line (a live file, or
a copy still syncing) is skipped and counted, and the file is read again once it changes.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

import yaml

from capture import claude_code, codex, sessionnote
from capture.chatnote import NoteConflict, Turn
from capture.pull import CursorError, error_kind
from capture.status import log
from common import notes

SOURCE = "claude-code"
CAPTURE = "claude-code-transcript"
CURSOR_NAME = "claude-code-transcripts"
AGENT = "claude-code"
AGENT_NAME = "Claude Code"
UNTITLED = "untitled Claude Code session"
SAVE_EVERY = 25
PROJECTS_DIR = Path("1 Projects")

# Lines that start like these are never read, so the api-request logs (about a fifth of the bytes
# in the biggest file) skip json.loads. It only saves time: keep_record decides what's read.
SKIPPED_LINE_STARTS = ('{"type":"api-request', '{"type":"file-history', '{"type":"data-flow',
                       '{"type":"queue-operation', '{"type":"session-owner')
TITLE_TYPES = {"ai-title": "aiTitle", "custom-title": "customTitle"}
SUBAGENT_TOOLS = {"Agent", "Task"}
SYNTHETIC_MODEL = "<synthetic>"
# The fields slim_record keeps, which are every field this module reads.
RECORD_FIELDS = ("type", "subtype", "uuid", "parentUuid", "timestamp", "cwd", "sessionId",
                 "isSidechain", "isMeta", "isCompactSummary", "isApiErrorMessage", "origin",
                 "turnOrigin", "aiTitle", "customTitle", "gitBranch", "version", "entrypoint")
MESSAGE_FIELDS = ("role", "model", "id", "content")
ATTACHMENT_FIELDS = ("type", "commandMode", "timestamp")
AGENT_INPUT_FIELDS = ("description", "subagent_type")

COMPACTED = "*[context compacted: the session went on from a summary]*"
MARKER_LINE = re.compile(r"^\*\[[^\n]*\]\*$")
INTERRUPTED = "*[the user stopped the reply]*"
API_ERROR = "*[an API error]*"
INJECTED_OTHER = "*[a message the user didn't write]*"
INJECTED_BY_ORIGIN = {
    "task-notification": "*[a background task finished]*",
    "peer": "*[a message from another Claude session]*",
    "coordinator": "*[a message from the workflow]*",
}
DROPPED_IN_REPLIES = re.compile(r"<(system-reminder)>.*?</\1>", re.S)
# `turnOrigin` spells one kind differently from `origin.kind`, and says `sdk` for a script's prompt.
TURN_ORIGIN_KINDS = {"task_notification": "task-notification"}
SDK = "sdk"
SCRIPTED = "*[a prompt a script sent]*"
DESCRIPTION_JUNK = re.compile(r"[\[\]*`\s]+")
# Output of a command the user ran from the prompt, the same greedy span capture/claude_code.py
# clean_user cuts. The drop copy keeps only the first tag, emptied, which clean_user turns into the
# same marker, so no .env printed there leaves the Mac.
COMMAND_OUTPUT = claude_code.COMMAND_OUTPUT
# A JSON escape for a surrogate. json.loads keeps a lone one (text cut inside an emoji) as is, and
# writing it out later fails with "surrogates not allowed".
SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F][0-9a-fA-F]{2}")
TEMP_PREFIXES = ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")

# One session failing with any of these is counted and logged, and the rest still run. A record
# nested just short of what json.loads refuses can still raise RecursionError in the steps that
# walk it (the surrogate cleanup, the scrub), so that's one session's failure too.
ONE_SESSION_ERRORS = (OSError, ValueError, LookupError, TypeError, AttributeError, NoteConflict,
                      yaml.YAMLError, RecursionError)


# --- where the transcripts are -------------------------------------------------------------------

def projects_dir(settings) -> Path:
    """Return Claude Code's projects folder: the setting, $CLAUDE_CONFIG_DIR, or ~/.claude."""
    if getattr(settings, "claude_projects", None):
        return Path(settings.claude_projects)
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(config_dir) if config_dir else Path.home() / ".claude") / "projects"


def is_inside(path: Path, folder: Path) -> bool:
    """Tell whether path is the folder or sits under it, ignoring case and the kind of slash."""
    inner = Path(path).expanduser().resolve().as_posix().lower().rstrip("/")
    outer = Path(folder).expanduser().resolve().as_posix().lower().rstrip("/")
    return inner == outer or inner.startswith(outer + "/")


def drop_dir(settings) -> Path | None:
    """Return the synced folder the Mac drops its transcripts in, or None when there's none to use.

    A drop folder inside the vault is never used: the vault holds notes only, and raw
    transcripts in it would be indexed as notes.
    """
    folder = getattr(settings, "claude_transcript_drop", None)
    if not folder or is_inside(Path(folder), Path(settings.vault)):
        return None
    return Path(folder)


def has_input(settings) -> bool:
    """Tell whether this computer has a projects folder or a drop folder to read."""
    drop = drop_dir(settings)
    return projects_dir(settings).is_dir() or bool(drop and drop.is_dir())


def session_files(folder: Path) -> list[Path]:
    """Return the main transcript of every session under a projects folder, never a subagent's."""
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*/*.jsonl"))


def note_capture(note_index: sessionnote.NoteIndex, session_id: str) -> str | None:
    """Return the `capture:` value of the session's existing note, or None when it has no note."""
    path = note_index.find(session_id)
    if path is None:
        return None
    try:
        meta, _ = notes.read_note(path)
    except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return str(meta.get("capture") or "") or None


def left_to_transcripts(settings, note_index, session_id: str, claimed: dict | None = None) -> bool:
    """Tell whether SpecStory should leave a session alone: this source is on and wrote its note.

    capture/claude_code.py asks this for every changed Claude Code session, with claimed read once a
    run (list_claimed_sessions). The claim is the note this source wrote, never the transcript file,
    so a session that came out empty, started in a temp folder, was scripted or failed to write
    stays with SpecStory. The cursors name those notes without a read from the synced vault, and a
    session they don't name is checked by its note's own `capture:`, so a lost cursor still leaves
    its notes alone. A note this source wrote stays its note after Claude Code prunes the
    transcript, and turning the source off hands it back.
    """
    if not getattr(settings, "capture_claude_code_transcripts", False):
        return False
    if claimed is None:
        claimed = list_claimed_sessions(settings)
    if str(session_id).lower() in claimed:
        return True
    return note_capture(note_index, session_id) == CAPTURE


def list_claimed_sessions(settings) -> dict[str, str]:
    """Return {session id: note path} for every note this source wrote, from each host's cursor.

    SpecStory never marks a session it leaves to this source, so it asks again every hourly run, and
    until 2026-11-24 each ask read the session's note from the synced vault. A cursor that can't be
    read is skipped: left_to_transcripts still finds those sessions by their note's own `capture:`,
    and this source stops when it reads that cursor itself, so SpecStory needn't stop with it.
    """
    claimed: dict[str, str] = {}
    prefix = f"{CURSOR_NAME}-"
    for path in sorted((Path(settings.state) / "cursors").glob(f"{prefix}*.json")):
        try:
            cursor = sessionnote.FileCursor(settings, CURSOR_NAME, host=path.stem[len(prefix):])
        except CursorError:
            continue
        claimed.update({str(key).lower(): note for key, note in cursor.sessions.items()})
    return claimed


# --- reading a transcript ------------------------------------------------------------------------

def keep_record(record) -> bool:
    """Tell whether a record is one this source reads. The Mac's drop job copies only these."""
    if not isinstance(record, dict):
        return False
    kind = record.get("type")
    if kind in ("user", "assistant") or kind in TITLE_TYPES:
        return True
    if kind == "system":
        return record.get("subtype") == "compact_boundary"
    if kind == "attachment":
        return is_queued_prompt(record.get("attachment"))
    return False


def is_queued_prompt(attachment) -> bool:
    """Tell whether an attachment is a message the user typed while Claude was still working."""
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return False
    origin = attachment.get("origin") or {}
    return attachment.get("commandMode") == "prompt" and origin.get("kind") == "human"


def slim_record(record: dict) -> dict:
    """Return a record with only the fields this source reads, for the Mac's drop job.

    Tool output, tool inputs (bar an Agent call's description and agent type), pasted images,
    command output, the text of a message the reader turns into a marker, and the rendered copies of
    a message stay on the Mac, so less passes through the synced folder and a note made from the
    copy comes out the same as one made from the original.
    """
    slim = {key: record[key] for key in RECORD_FIELDS if key in record}
    if isinstance(record.get("origin"), dict):
        # Another session's message carries its whole report in `origin`; only the kind is read.
        slim["origin"] = {"kind": record["origin"].get("kind")}
    if isinstance(record.get("attachment"), dict):
        slim["attachment"] = slim_attachment(record["attachment"])
    message = record.get("message")
    if isinstance(message, dict):
        slim["message"] = {key: message[key] for key in MESSAGE_FIELDS if key in message}
        content = message.get("content")
        if isinstance(content, list):
            content = [slim_block(block) for block in content]
        if record.get("type") == "user":
            # Only the user's side holds command output; a reply quoting the tags stays as written.
            content = cut_command_output(content)
            if is_marker_record(record):
                content = ""
        if "content" in message:
            slim["message"]["content"] = content
    return slim


def is_marker_record(record: dict) -> bool:
    """Tell whether Conversation.add_user turns a user record into a marker without its text.

    That's a compaction summary and a message from another session, a script or a finished task.
    Their text (a summary of a whole session, a subagent's report quoting a file) never reaches
    the note, so the drop copy leaves it on the Mac. An `isMeta` record with no origin keeps its
    text, since the reader reads it to tell a marker-only message (an open file) from the rest.
    """
    message = record.get("message")
    if holds_tool_result(message.get("content") if isinstance(message, dict) else None):
        return False
    return bool(record.get("isCompactSummary")) or find_origin(record) not in (None, "human")


def slim_attachment(attachment: dict) -> dict:
    """Return a queued prompt's attachment with only what the reader uses, its prompt slimmed too.

    A prompt typed while Claude worked can be a list of blocks with a pasted image in it, which
    would otherwise reach the synced folder whole.
    """
    slim = {key: attachment[key] for key in ATTACHMENT_FIELDS if key in attachment}
    origin = attachment.get("origin")
    if isinstance(origin, dict):
        slim["origin"] = {"kind": origin.get("kind")}
    prompt = attachment.get("prompt")
    if isinstance(prompt, list):
        prompt = [slim_block(block) for block in prompt]
    if "prompt" in attachment:
        slim["prompt"] = cut_command_output(prompt)
    return slim


def cut_command_output(content):
    """Return a message's content with its command output cut down to the first tag, emptied.

    It takes a string or a list of slimmed blocks, and cuts the text blocks of a list.
    """
    if isinstance(content, str):
        return COMMAND_OUTPUT.sub(empty_tag, content)
    if isinstance(content, list):
        return [cut_block_output(block) for block in content]
    return content


def cut_block_output(block: dict) -> dict:
    """Return a text block with its command output cut, and any other block as it is."""
    if block.get("type") != "text":
        return block
    return dict(block, text=COMMAND_OUTPUT.sub(empty_tag, str(block.get("text") or "")))


def empty_tag(match: re.Match) -> str:
    """Return the first tag of the matched command output with nothing inside it."""
    return f"<{match.group(1)}></{match.group(1)}>"


def slim_block(block) -> dict:
    """Return one content block with only what a note shows of it."""
    if not isinstance(block, dict):
        return {}
    kind = block.get("type")
    if kind in ("text", "thinking"):
        return {"type": kind, kind: block.get(kind)}
    if kind in ("tool_use", "server_tool_use"):
        tool_input = block.get("input") if block.get("name") in SUBAGENT_TOOLS else None
        tool_input = tool_input if isinstance(tool_input, dict) else {}
        kept = {key: tool_input[key] for key in AGENT_INPUT_FIELDS if key in tool_input}
        return {"type": kind, "name": block.get("name"), "input": kept}
    return {"type": kind}


@dataclass
class TranscriptFile:
    """Hold the records of one transcript that this source reads, and the lines it left out."""

    path: Path
    size: int = 0
    records: list[dict] = field(default_factory=list)
    bad_lines: int = 0          # lines that don't parse, like a live file's partial last line
    other_lines: int = 0        # records this source never reads (keep_record says no)


def read_transcript(path: Path) -> TranscriptFile:
    """Read a transcript line by line, keeping the records keep_record wants.

    The Mac's drop job reads through this too, so its copy holds exactly what the PC would read. It
    splits on "\\n" only, since splitlines() also breaks on U+2028, which JSON strings may hold.
    """
    transcript = TranscriptFile(path)
    with open(path, encoding="utf-8", errors="replace", newline="\n") as handle:
        for line in handle:
            transcript.size += len(line.encode("utf-8"))
            if not line.strip():
                continue
            if line.startswith(SKIPPED_LINE_STARTS):
                transcript.other_lines += 1
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                # A line nested deeper than Python's stack raises RecursionError, which once
                # stopped the whole run.
                transcript.bad_lines += 1
                continue
            if not keep_record(record):
                transcript.other_lines += 1
                continue
            if SURROGATE_ESCAPE.search(line):
                record = drop_lone_surrogates(record)
            transcript.records.append(record)
    return transcript


def drop_lone_surrogates(value):
    """Return a parsed record with every lone surrogate in its strings turned into "?".

    A pair that makes up an emoji is already one character after json.loads, so only a surrogate
    with no partner is changed.
    """
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {key: drop_lone_surrogates(item) for key, item in value.items()}
    if isinstance(value, list):
        return [drop_lone_surrogates(item) for item in value]
    return value


# --- records -> turns ----------------------------------------------------------------------------

def is_marker_only(text: str) -> bool:
    """Tell whether text is only marker lines, like `*[had outline.md open in the editor]*`."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return bool(lines) and all(MARKER_LINE.match(line) for line in lines)


def message_text(content) -> str:
    """Return the words in a message's content, each block cleaned like a SpecStory message.

    Editor blocks (the open file, a selection) become markers and system text is dropped, block by
    block, since one message often holds an editor block and then what the user typed.
    """
    if isinstance(content, str):
        return claude_code.clean_user(content)
    pieces = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            pieces.append(claude_code.clean_user(str(block.get("text") or "")))
        elif block.get("type") == "image":
            pieces.append("[image]")
    return "\n\n".join(piece for piece in pieces if piece)


def holds_tool_result(content) -> bool:
    """Tell whether a user record holds a tool's output, which the tool's marker stands for."""
    if not isinstance(content, list):
        return False
    return any(isinstance(block, dict) and block.get("type") == "tool_result" for block in content)


def find_origin(record: dict) -> str | None:
    """Return who a user record came from: `origin.kind`, else `turnOrigin`, else None.

    Some records carry only `turnOrigin` (a peer message, a task notice, a script's prompt), and
    without the fallback they read as the user's own words.
    """
    origin = record.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else None
    kind = kind or record.get("turnOrigin")
    return TURN_ORIGIN_KINDS.get(kind, kind) if kind else None


def tool_label(name: str) -> str:
    """Return a tool's name for its marker, `mcp__exa__web_search_exa` as `exa/web_search_exa`."""
    if name.startswith("mcp__") and name.count("__") >= 2:
        _, server, tool = name.split("__", 2)
        return f"{server}/{tool}"
    return name or "tool"


def subagent_marker(tool_input) -> str:
    """Return the one line a subagent run becomes, from what the Agent call asked for."""
    tool_input = tool_input if isinstance(tool_input, dict) else {}
    description = DESCRIPTION_JUNK.sub(" ", str(tool_input.get("description") or "")).strip()
    agent_type = DESCRIPTION_JUNK.sub(" ", str(tool_input.get("subagent_type") or "")).strip()
    what = description[:80].strip() or "a task"
    if agent_type:
        what = f"{what} ({agent_type[:40]})"
    return f"{sessionnote.SIDE_MARK} {what}]*"


@dataclass
class Conversation:
    """Turn one transcript's records into turns, a title, a start folder and the times seen."""

    drafts: list[sessionnote.TurnDraft] = field(default_factory=list)
    titles: dict = field(default_factory=dict)
    cwd: str = ""
    times: list = field(default_factory=list)
    model: str = "unknown"
    seen: set = field(default_factory=set)
    human_prompts: int = 0      # the user's messages: tagged human, or untagged and starting a turn
    scripted_prompts: int = 0   # prompts a script sent (`turnOrigin: sdk`)

    def read(self, records: list[dict]) -> "Conversation":
        """Read every record in file order, which keeps parallel tool calls in the order run."""
        handlers = {"user": self.add_user, "assistant": self.add_assistant,
                    "attachment": self.add_queued_prompt, "system": self.add_compaction}
        for record in records:
            kind = record.get("type")
            if kind in TITLE_TYPES:
                self.titles[kind] = record.get(TITLE_TYPES[kind]) or self.titles.get(kind)
                continue
            skipped = record.get("isSidechain") or not keep_record(record)
            if skipped or not self.first_time(record):
                continue
            self.remember_folder_and_time(record)
            if kind in handlers:
                handlers[kind](record)
        return self

    def first_time(self, record: dict) -> bool:
        """Tell whether a record is new here, so one written twice shows once."""
        key = record.get("uuid")
        if not key:
            return True
        if key in self.seen:
            return False
        self.seen.add(key)
        return True

    def remember_folder_and_time(self, record: dict) -> None:
        """Keep the first folder the session ran in and every time a record carries."""
        if not self.cwd and record.get("cwd"):
            self.cwd = str(record["cwd"])
        when = codex.parse_time(record.get("timestamp"))
        if when:
            self.times.append(when)

    def get_or_start_turn(self, when=None) -> sessionnote.TurnDraft:
        """Return the turn being written, starting one with no message when there's none yet."""
        if not self.drafts:
            self.drafts.append(sessionnote.TurnDraft("", when))
        return self.drafts[-1]

    def add_mark(self, marker: str, when=None) -> None:
        """Add a one-line marker to the answer of the turn being written."""
        self.get_or_start_turn(when).parts.append(("mark", marker))

    def is_scripted(self) -> bool:
        """Tell whether every prompt in the session came from a script, so it isn't the user's."""
        return self.scripted_prompts > 0 and self.human_prompts == 0

    def add_message(self, text: str, when) -> bool:
        """Start a turn with the user's message, or add a marker when the message is only markers.

        It returns True when the message started a turn.
        """
        text = text.strip()
        if not text:
            return False
        if text.startswith("[Request interrupted"):
            self.add_mark(INTERRUPTED, when)
        elif is_marker_only(text):
            self.add_mark(text, when)
        else:
            self.drafts.append(sessionnote.TurnDraft(text, when))
            return True
        return False

    def add_user(self, record: dict) -> None:
        """Read a user record: the user's message, or injected text that becomes a marker."""
        message = record.get("message") or {}
        content = message.get("content")
        when = codex.parse_time(record.get("timestamp"))
        origin = find_origin(record)
        if holds_tool_result(content):
            return
        if origin == "human":
            self.human_prompts += 1
        if record.get("isCompactSummary"):
            self.add_mark(COMPACTED, when)
        elif origin == SDK:
            self.scripted_prompts += 1
            self.add_mark(SCRIPTED, when)
        elif origin and origin != "human":
            self.add_mark(INJECTED_BY_ORIGIN.get(origin, INJECTED_OTHER), when)
        elif record.get("isMeta"):
            text = message_text(content)
            if is_marker_only(text):
                self.add_mark(text, when)
        else:
            started = self.add_message(message_text(content), when)
            if started and origin is None:
                # A message with no origin is the user typing in a terminal, so a session a script
                # started and they went on with (`claude -p`, then `--resume`) isn't skipped.
                self.human_prompts += 1

    def add_queued_prompt(self, record: dict) -> None:
        """Read a message the user typed while Claude was working, kept only as an attachment."""
        attachment = record.get("attachment") or {}
        when = codex.parse_time(attachment.get("timestamp") or record.get("timestamp"))
        self.human_prompts += 1
        self.add_message(message_text(attachment.get("prompt")), when)

    def add_compaction(self, record: dict) -> None:
        """Mark a compaction, which the summary record after it marks the same way."""
        self.add_mark(COMPACTED, codex.parse_time(record.get("timestamp")))

    def add_assistant(self, record: dict) -> None:
        """Read one block of a reply: its text, its reasoning, or a tool call as a marker."""
        message = record.get("message") or {}
        if message.get("model") == SYNTHETIC_MODEL:
            return
        if message.get("model"):
            self.model = str(message["model"])
        parts = self.get_or_start_turn(codex.parse_time(record.get("timestamp"))).parts
        if record.get("isApiErrorMessage"):
            parts.append(("mark", API_ERROR))
            return
        for block in message.get("content") or []:
            if isinstance(block, dict):
                parts.extend(reply_parts(block))

    def turns(self) -> list[Turn]:
        """Return the finished turns, leaving out ones with no message and only markers."""
        finished = []
        for draft in self.drafts:
            answer = sessionnote.render_parts(draft.parts)
            if draft.prompt or (answer and not is_marker_only(answer)):
                date = sessionnote.local_date(draft.when)
                finished.append(Turn(prompt=draft.prompt, answer=answer, date=date))
        return finished

    def title(self, turns: list[Turn]) -> str:
        """Return the rename when there is one, else Claude Code's title, else the first message."""
        for kind in ("custom-title", "ai-title"):
            if str(self.titles.get(kind) or "").strip():
                return str(self.titles[kind]).strip()[:200]
        first = next((turn.prompt for turn in turns if turn.prompt), "")
        return sessionnote.short_title(first) or UNTITLED


def reply_parts(block: dict) -> list[tuple[str, str]]:
    """Return the parts one reply block adds to the answer, in sessionnote.render_parts's terms."""
    kind = block.get("type")
    if kind == "text":
        return [("text", DROPPED_IN_REPLIES.sub("", str(block.get("text") or "")).strip())]
    if kind == "thinking" and str(block.get("thinking") or "").strip():
        return [("think", str(block["thinking"]))]
    if kind == "tool_use" and block.get("name") in SUBAGENT_TOOLS:
        return [("agent", subagent_marker(block.get("input")))]
    if kind in ("tool_use", "server_tool_use"):
        return [("tool", tool_label(str(block.get("name") or "")))]
    return []


# --- repo, project and folder --------------------------------------------------------------------

def path_parts(cwd: str) -> tuple[str, ...]:
    """Split a folder written on either computer into its parts."""
    if "\\" in cwd or re.match(r"^[A-Za-z]:", cwd):
        return PureWindowsPath(cwd).parts
    return PurePosixPath(cwd).parts


def name_start_folder(cwd: str) -> str:
    """Return the last part of the folder a session started in, which its notes are filed under.

    That's the repo's name when the session started at the repo's top, and a subfolder's name
    (drafts for C:/novel/posting/drafts) when it started lower down, since transcripts don't say
    where the repo begins. A worktree under `<repo>-wt/` (C:/tidy-wt/<name>) gives `<repo>`.
    """
    parts = [part for part in path_parts(cwd or "") if part.strip("\\/")]
    if not parts:
        return "unknown"
    if len(parts) >= 2 and parts[-2].lower().endswith("-wt"):
        return parts[-2][:-len("-wt")]
    return parts[-1].rstrip(":") or "unknown"


def is_throwaway(cwd: str) -> bool:
    """Tell whether a session started in a temp folder, where test runs and scratchpads live."""
    folder = make_folder_text(cwd)
    if "/appdata/local/temp/" in folder or folder.startswith(TEMP_PREFIXES):
        return True
    return folder.startswith(make_folder_text(tempfile.gettempdir()))


def make_folder_text(path) -> str:
    """Return a folder as lowercased text with forward slashes and one slash at the end."""
    return str(path or "").replace("\\", "/").lower().rstrip("/") + "/"


def choose_visibility(settings, cwd: str) -> str:
    """Return a new note's visibility: its BONSAI_SPECSTORY_DIRS `=<visibility>`, else by repo.

    The SpecStory reader honours that explicit value, so a repo marked `=career` there gets the same
    visibility from both readers. Without one, codex.visibility_for decides.
    """
    folder = make_folder_text(cwd)
    for history, explicit in getattr(settings, "specstory_dirs", ()):
        if explicit and folder.startswith(make_folder_text(claude_code.repo_of(history))):
            return explicit
    return codex.visibility_for(cwd, settings.repo_visibilities)


def read_projects(vault: Path) -> dict[str, str]:
    """Return {repo name: "[[Project]]"} from each project note's `repo:` URL.

    A project note is `1 Projects/<P>/<P>.md`. Only its frontmatter is read, once a run.
    """
    projects = {}
    root = Path(vault) / PROJECTS_DIR
    if not root.is_dir():
        return projects
    for folder in sorted(root.iterdir()):
        project_note = folder / f"{folder.name}.md"
        if not project_note.is_file():
            continue
        try:
            meta, _ = notes.read_note(project_note)
        except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
            continue
        repo_url = str(meta.get("repo") or "").strip().rstrip("/")
        if repo_url:
            projects[repo_url.rsplit("/", 1)[-1].lower()] = f"[[{folder.name}]]"
    return projects


def project_for(repo: str, projects: dict[str, str]) -> str | None:
    """Return the project link for a repo, also for a folder named `<repo>-<word>`."""
    name = repo.lower()
    if name in projects:
        return projects[name]
    if "-" in name:
        return projects.get(name.rsplit("-", 1)[0])
    return None


def list_repo_folders(vault: Path) -> dict[str, str]:
    """Return {lowercased name: name} for the repo folders under the claude-code notes.

    A session that started in c:\\novel then goes in the existing `Novel` folder, whatever the case.
    """
    root = Path(vault) / notes.CHATS_DIR / SOURCE
    if not root.is_dir():
        return {}
    return {folder.name.lower(): folder.name for folder in root.iterdir() if folder.is_dir()}


# --- one session -> one note ---------------------------------------------------------------------

@dataclass
class Candidate:
    """Name one session's main transcript and the computer it ran on."""

    session_id: str
    path: Path
    host: str
    stamp: dict

    @property
    def key(self) -> str:
        """Return the file's key in its cursor."""
        return sessionnote.posix(self.path)


@dataclass
class TranscriptRun:
    """Carry what every session of one run needs, so each step takes the run and one session."""

    settings: object
    dry_run: bool
    today: str
    report: sessionnote.Report
    note_index: sessionnote.NoteIndex
    # The secrets map holds real key values, so the printed form of a run leaves it out.
    secrets: dict = field(repr=False)
    projects: dict
    repo_folders: dict
    cursors: dict = field(default_factory=dict)

    def cursor(self, host: str) -> sessionnote.FileCursor:
        """Return the cursor for sessions that ran on host, loading it the first time."""
        if host not in self.cursors:
            self.cursors[host] = sessionnote.FileCursor(self.settings, CURSOR_NAME, host=host)
        return self.cursors[host]

    def save(self) -> None:
        """Save every cursor, unless this is a dry run."""
        if not self.dry_run:
            for cursor in self.cursors.values():
                cursor.save()


def build_session(conversation: Conversation, candidate: Candidate, run_state: TranscriptRun):
    """Return the session's note as a sessionnote.Session, or None when it has no turns."""
    turns = conversation.turns()
    if not turns:
        return None
    times = conversation.times
    created = sessionnote.local_date(min(times)) if times else run_state.today
    updated = sessionnote.local_date(max(times)) if times else created
    repo = name_start_folder(conversation.cwd)
    folder = run_state.repo_folders.get(repo.lower(), repo)
    visibility = choose_visibility(run_state.settings, conversation.cwd)
    return sessionnote.Session(
        source=SOURCE, chat_id=candidate.session_id, title=conversation.title(turns),
        created=created, updated=max(updated, created), turns=turns, agent=AGENT,
        agent_name=AGENT_NAME, folder=folder, raw=[candidate.key],
        visibility=visibility, host=candidate.host, capture=CAPTURE,
        model=conversation.model, intro=intro_for(folder),
        extra={"repo": folder, "cwd": conversation.cwd},
        project=project_for(repo, run_state.projects))


def intro_for(repo: str) -> str:
    """Return the note's one-paragraph intro."""
    return (f"Claude Code session in {repo}, captured from Claude Code's own transcript. The "
            f"user's messages and the replies are kept as written; tool calls and their output "
            f"are cut to one-line markers, each subagent run is one marker, and the full "
            f"transcript is the `raw:` file. This note makes the session searchable and readable "
            f"by agents everywhere; it doesn't make it resumable on another computer.")


def capture_session(run_state: TranscriptRun, candidate: Candidate) -> str | None:
    """Read one session and write its note, returning the note's path in the vault, if any."""
    report = run_state.report
    transcript = read_transcript(candidate.path)
    report.read += 1
    report.source_bytes += transcript.size
    report.malformed += transcript.bad_lines
    conversation = Conversation().read(transcript.records)
    if is_throwaway(conversation.cwd):
        report.counts["skipped"] += 1
        report.counts["started in a temp folder"] += 1
        return None
    if conversation.is_scripted():
        # A `claude -p` or Agent SDK run: its prompts are a script's, never the user's words.
        report.counts["skipped"] += 1
        report.counts["scripted sessions"] += 1
        return None
    report.kinds[f"{AGENT} on {candidate.host}"] += 1
    session = build_session(conversation, candidate, run_state)
    if session is None:
        report.counts["empty"] += 1
        return None
    before = note_capture(run_state.note_index, candidate.session_id)
    outcome, path, text, redacted = sessionnote.write_session(
        run_state.settings, session, run_state.note_index, run_state.secrets, run_state.today,
        run_state.dry_run)
    report.add_note(outcome, path, text, redacted)
    if outcome in ("new", "updated") and before == claude_code.CAPTURE:
        report.counts["SpecStory notes taken over"] += 1
    return sessionnote.posix(path.relative_to(run_state.settings.vault))


# --- the run -------------------------------------------------------------------------------------

def list_folders(settings, pc_host: str, report: sessionnote.Report) -> list[tuple[Path, str]]:
    """Return (projects folder, host) for this computer and for each host folder in the drop."""
    folders = [(projects_dir(settings), pc_host)]
    if getattr(settings, "claude_transcript_drop", None) and drop_dir(settings) is None:
        report.notes_.append("BONSAI_CLAUDE_TRANSCRIPT_DROP is inside the vault, so it isn't read")
    drop = drop_dir(settings)
    if drop and drop.is_dir():
        hosts = [folder for folder in sorted(drop.iterdir()) if folder.is_dir()]
        folders += [(folder, sessionnote.make_safe_host(folder.name)) for folder in hosts]
    return folders


def stat_candidates(folders: list, report: sessionnote.Report) -> list[Candidate]:
    """Return a Candidate for every main transcript in the folders that can be looked at now."""
    candidates = []
    for folder, host in folders:
        for path in session_files(folder):
            report.files += 1
            try:
                stamp = sessionnote.FileCursor.stamp(path)
            except OSError as error:
                report.counts["unreadable files"] += 1
                report.notes_.append(f"couldn't read {path.name} ({error_kind(error)}), skipped")
                continue
            candidates.append(Candidate(path.stem.lower(), path, host, stamp))
    return candidates


def list_candidates(run_state: TranscriptRun, folders: list) -> tuple[dict, set]:
    """Return {session id: Candidate} for every session found, and the ids that changed.

    A session found twice (a copied project folder) keeps the bigger file, and the run says so.
    """
    report = run_state.report
    found: dict[str, Candidate] = {}
    for candidate in stat_candidates(folders, report):
        earlier = found.get(candidate.session_id)
        if earlier:
            report.notes_.append(f"session {candidate.session_id[:8]} is in two folders; "
                                 f"the bigger file is read")
        if not earlier or candidate.stamp["size"] > earlier.stamp["size"]:
            found[candidate.session_id] = candidate
    changed = set()
    for session_id, candidate in found.items():
        if run_state.cursor(candidate.host).changed(candidate.key, candidate.stamp):
            report.changed_files += 1
            changed.add(session_id)
    return found, changed


def list_secret_repos(settings) -> list[Path]:
    """Return the repos whose .env values are scrubbed: BONSAI_SECRET_REPOS, then SpecStory's.

    This reader, the SpecStory reader (capture/claude_code.py) and the Mac's drop job all scrub with
    these, so a key is caught on every way a session reaches the vault or the synced folder. Only
    repos named in Bonsai's own settings are read, never a folder a transcript names, so a session
    can't point the scrub at a file it wants read.
    """
    repos = list(getattr(settings, "secret_repos", ()) or ())
    repos += [claude_code.repo_of(folder) for folder, _ in settings.specstory_dirs]
    return repos


def start_run(settings, dry_run: bool, today: str | None) -> TranscriptRun:
    """Set up one run: the report, the note finder, the secrets and the project table."""
    return TranscriptRun(
        settings=settings, dry_run=dry_run, today=today or datetime.date.today().isoformat(),
        report=sessionnote.Report(CURSOR_NAME, dry_run=dry_run),
        note_index=sessionnote.NoteIndex(settings.vault, SOURCE),
        secrets=sessionnote.secrets_for(list_secret_repos(settings)),
        projects=read_projects(settings.vault), repo_folders=list_repo_folders(settings.vault))


def run(settings, dry_run: bool = False, today: str | None = None,
        pc_host: str | None = None) -> sessionnote.Report:
    """Capture every new or changed session, and return the run's report.

    A dry run reads everything and writes no note, cursor or log line. pc_host names this computer
    (tests set it); a drop folder's sessions take their host from the folder's name.
    """
    # 1. Set up the run and list every session on this computer and in the drop.
    run_state = start_run(settings, dry_run, today)
    report = run_state.report
    pc_host = pc_host or sessionnote.host_name()
    found, changed = list_candidates(run_state, list_folders(settings, pc_host, report))
    report.sessions = len(found)
    # 2. Read and write each changed session; one that fails is read again next run.
    for number, session_id in enumerate(sorted(changed), 1):
        candidate = found[session_id]
        try:
            note_path = capture_session(run_state, candidate)
        except ONE_SESSION_ERRORS as error:
            report.counts["failed"] += 1
            report.notes_.append(f"session {session_id[:8]} failed ({error_kind(error)})")
            continue
        cursor = run_state.cursor(candidate.host)
        cursor.mark({candidate.key: candidate.stamp}, session_id, note_path)
        if number % SAVE_EVERY == 0:
            run_state.save()
    # 3. Save the cursors and log the counts.
    run_state.save()
    report.notes_ += [f"{name}: {count}" for name, count in sorted(report.counts.items())
                      if name in ("SpecStory notes taken over", "started in a temp folder",
                                  "scripted sessions")]
    if not dry_run:
        log(settings, f"{CURSOR_NAME}: {report.summary()}")
        for line in report.notes_[:20]:
            log(settings, f"{CURSOR_NAME}: {line}")
    return report
