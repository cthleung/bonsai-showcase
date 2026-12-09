"""Capture Claude Code sessions, and the other agents SpecStory records, as one note per session.

    python -m capture claude-code [--dry-run]     # also part of `python -m capture hourly`

Reads `.specstory/history/*.md` in each folder of BONSAI_SPECSTORY_DIRS (no default; entries split
on `;`, each with an optional `=<visibility>`). SpecStory writes one Markdown file per session
there, already synced through each repo's git.

What a SpecStory file looks like (Markdown v2.1):
    <!-- Claude Code Session <id> (<UTC time>) -->      the agent and the session id
    _**User (2026-11-19 02:42:55Z)**_                    a message from the user
    _**Agent (claude-opus-5-5 2026-11-19 02:43:02Z)**_   a reply (`copilot/<model>` in VS Code)
    <tool-use data-tool-type="shell" data-tool-name="Bash"><details> ... </details></tool-use>
    <think><details><summary>Thought Process</summary> ... </details></think>
The history holds four agents: Claude Code, VS Code Copilot, Copilot CLI and Codex CLI. All four are
captured under this source by default, each note with `agent:` set and its own answer heading;
BONSAI_SPECSTORY_AGENTS (comma separated: claude-code, copilot, copilot-cli, codex-cli) narrows it.
A Codex CLI session whose rollout file is in Codex's own sessions folder is left to `capture codex`,
so the same thread doesn't get two notes. In the same way, while `capture claude-code-transcripts`
is on, a Claude Code session whose note that source wrote (its note says `capture:
claude-code-transcript`) is left to it. A session it wrote no note for (an empty main file, a temp
folder, a scripted run, a failed write) stays here (capture/claude_code_transcripts.py).

Trimming: the user's messages and the agent's replies are kept, and so is the agent's reasoning, as
a quote. Every tool call and its output becomes one marker line (`*[3 tool calls: Bash x2, Read]*`),
since a tool block holds file dumps and command output. A tool block is skipped with its code fences
and nested tool blocks tracked, so a transcript quoted inside a tool's output (a role line, a
`</tool-use>`) can't end it early. Text the editor injects into a message (system reminders, the
open file, a selection, local command output) becomes a short marker or is dropped, in replies too.
A subagent's steps (`_**Agent - sidechain (...)**_`, interleaved with the main thread) become one
marker per run (`*[a subagent worked: 12 steps]*`), so they never fold into the main answer.

Duplicates: SpecStory sometimes writes one session to two or more files (a second file name for the
same session, or a resumed session in a new file). Files are grouped by session id. A file whose
turns are all in a bigger file of the group is dropped, and the rest are joined in time order.

The note: `3 Resources/chats/claude-code/<repo>/<YYYY-MM-DD> <title> (<id8>).md`, `capture:
specstory`, `raw:` the SpecStory file(s) on this computer (never copied). Visibility is set by repo:
the folder's `=<visibility>`, else the repo's entry in BONSAI_REPO_VISIBILITY (`novel=creative`,
say), else private.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from capture import sessionnote
from capture.chatnote import Turn
from capture.pull import error_kind
from common import config

SOURCE = "claude-code"
CAPTURE = "specstory"
HEAD_BYTES = 4096

# SpecStory's name for each agent, with the agent key and the answer heading it gets.
KINDS = {
    "claude code": ("claude-code", "Claude Code"),
    "vs code copilot ide": ("copilot", "Copilot"),
    "copilot cli": ("copilot-cli", "Copilot CLI"),
    "codex cli": ("codex-cli", "Codex"),
}

HEADER = re.compile(r"<!--\s*(?P<kind>[^<>]*?)\s+Session\s+(?P<id>[A-Za-z0-9_-]+)\s*"
                    r"(?:\((?P<when>[^)]*)\))?\s*-->")
# `_**Agent - sidechain (...)**_` is a subagent's step (Claude Code's Task tool), interleaved with
# the main thread. A long session can hold thousands of these lines.
ROLE = re.compile(r"^_\*\*(?P<role>User|Agent)(?P<side>\s*-\s*sidechain)?"
                  r"(?:\s*\((?P<info>[^)]*)\))?\*\*_\s*$")
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})Z?\s*$")
FENCE_CHARS = ("`", "~")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
TOOL_NAME = re.compile(r'data-tool-name="([^"]*)"')
# It doesn't match `<tool-use-id>`, which task notifications hold.
TOOL_OPEN = re.compile(r"^<tool-use[\s>]")
FILE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}Z-?")


def kind_of(name: str) -> tuple[str, str]:
    """Return the agent key and the answer heading for SpecStory's name of an agent.

    An agent KINDS doesn't list gets a slug of its name as the key, and its name as the heading.
    """
    key = (name or "").strip().lower()
    if key in KINDS:
        return KINDS[key]
    slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-") or "unknown"
    return slug, name.strip() or "Agent"


def parse_stamp(text: str | None) -> datetime.datetime | None:
    """Return the UTC time a text ends with, like `2026-11-19 02:42:55Z`, or None."""
    match = STAMP.search(text or "")
    if not match:
        return None
    return datetime.datetime.fromisoformat(f"{match.group(1)}T{match.group(2)}+00:00")


# --- one file -> blocks ------------------------------------------------------------------------

@dataclass
class Block:
    """Hold one role block of a SpecStory file: who wrote it, when, the model and its parts."""

    role: str                   # User, Agent or Sidechain
    when: datetime.datetime | None
    model: str | None
    parts: list = field(default_factory=list)   # ("text", s) | ("tool", name) | ("think", s)

    def add_text(self, line: str) -> None:
        """Add a line of text, joining it to the text part before it when there is one."""
        if self.parts and self.parts[-1][0] == "text":
            self.parts[-1] = ("text", self.parts[-1][1] + "\n" + line)
        else:
            self.parts.append(("text", line))

    def text(self) -> str:
        """Return the block's text parts joined, without its tool calls and reasoning."""
        return "\n".join(value for kind, value in self.parts if kind == "text")


@dataclass
class Header:
    """Hold what a SpecStory file's header says: the agent, the session id and its start time."""

    kind: str = ""
    session_id: str = ""
    when: datetime.datetime | None = None


def read_header(path: Path) -> Header | None:
    """Return the session header in a file's first HEAD_BYTES, or None when there isn't one."""
    with open(path, "rb") as handle:
        head = handle.read(HEAD_BYTES).decode("utf-8", errors="replace").replace("\x00", "")
    match = HEADER.search(head)
    if not match:
        return None
    return Header(match.group("kind"), match.group("id"), parse_stamp(match.group("when")))


def _closing_mark(line: str) -> tuple[str, int] | None:
    """Return the character and length of a line that can close a code fence, or None.

    A closing line holds nothing but one fence character, however many times.
    """
    stripped = line.strip()
    mark = stripped[:1]
    if mark in FENCE_CHARS and not stripped.strip(mark):
        return mark, len(stripped)
    return None


def _closes_fence(line: str, fence: tuple[str, int]) -> bool:
    """Tell whether a line closes a code fence.

    A closing line holds nothing but the fence's character, repeated at least as many times as in
    the line that opened the fence.
    """
    closing = _closing_mark(line)
    return closing is not None and closing[0] == fence[0] and closing[1] >= fence[1]


class BlockReader:
    """Read a SpecStory file line by line into role blocks, minding tool blocks and reasoning.

    mode says what the current line sits in: None for plain text, "tool" inside a tool block (depth
    tool blocks deep, inside fence when a code fence is open) and "think" inside reasoning.
    A line inside a tool block can close it, because the reader watches every line for that.
    """

    def __init__(self) -> None:
        """Start with no blocks, outside any tool block, reasoning or code fence."""
        self.blocks: list[Block] = []
        self.current: Block | None = None
        self.mode: str | None = None
        self.depth = 0
        self.fence: tuple[str, int] | None = None
        self.think: list[str] = []

    def read(self, line: str) -> None:
        """Read one line, as tool block content, reasoning, a role line or text in a block."""
        if self.mode == "tool":
            self.read_tool_line(line)
            return
        match = ROLE.match(line)
        if self.mode == "think" and not self.read_think_line(line, match):
            return
        if match:
            self.start_block(match)
        elif self.current is not None:
            self.read_block_line(line)

    def read_tool_line(self, line: str) -> None:
        """Skip one line inside a tool block, minding the code fences in it, until it closes."""
        if self.fence:
            self.read_fenced_line(line)
            return
        match = FENCE.match(line)
        if match:
            self.fence = (match.group(1)[0], len(match.group(1)))
            return
        stripped = line.strip()
        if TOOL_OPEN.match(stripped):
            self.depth += 1
        if stripped.endswith("</tool-use>"):
            self.close_tool()

    def read_fenced_line(self, line: str) -> None:
        """Skip one line inside a code fence in a tool block, closing the fence at its end."""
        if _closes_fence(line, self.fence):
            self.fence = None
        elif self.fence[1] == 3 and line.rstrip().endswith("</details></tool-use>"):
            # SpecStory doesn't always lengthen its fence around content with fences in it (tool
            # arguments, seen 2026-03-25), which leaves a plain ``` fence open. Its own closing
            # line ends the block anyway. A transcript quoted in a tool's output sits in a ````
            # fence (or longer), where this line stays content.
            self.fence = None
            self.close_tool()

    def close_tool(self) -> None:
        """Close one tool block, and leave tool mode once the outermost one closes."""
        self.depth -= 1
        if self.depth <= 0:
            self.mode = None

    def read_think_line(self, line: str, match) -> bool:
        """Collect one reasoning line, and say whether the line still needs reading as a role line.

        A think block left open ends at the next turn.
        """
        if "</think>" not in line and not match:
            self.think.append(line)
            return False
        if not match:
            self.think.append(line.split("</think>", 1)[0])
        self.current.parts.append(("think", _think_text(self.think)))
        self.mode, self.think = None, []
        return bool(match)

    def start_block(self, match) -> None:
        """Start a new block from a role line, with its time and, for the agent, its model."""
        info = match.group("info") or ""
        when = parse_stamp(info)
        model = ((STAMP.sub("", info).strip() or None)
                 if match.group("role") == "Agent" and not match.group("side") else None)
        # VS Code Copilot names the model like `copilot/claude-haiku-4.5`.
        if model and "/" in model:
            model = model.split("/", 1)[1] or model
        self.current = Block("Sidechain" if match.group("side") else match.group("role"), when,
                             model)
        self.blocks.append(self.current)

    def read_block_line(self, line: str) -> None:
        """Read a line in a block: it opens a tool block or reasoning, or it's text."""
        stripped = line.strip()
        if TOOL_OPEN.match(stripped):
            name = TOOL_NAME.search(line)
            self.current.parts.append(("tool", name.group(1) if name else "tool"))
            if not stripped.endswith("</tool-use>"):
                self.mode, self.depth, self.fence = "tool", 1, None
            return
        if stripped.startswith("<think>"):
            rest = stripped[len("<think>"):]
            if "</think>" in rest:
                self.current.parts.append(("think", _think_text([rest.split("</think>", 1)[0]])))
            else:
                self.mode, self.think = "think", [rest]
            return
        self.current.add_text(line)

    def finish(self, stats: dict | None) -> None:
        """Close reasoning left open at the end, and count the file's problems in stats.

        A tool block that never closed is counted once per file.
        """
        if self.mode == "think" and self.current is not None and self.think:
            self.current.parts.append(("think", _think_text(self.think)))
        if stats is not None and self.mode == "tool":
            # A tool block that never closed means the rest of the file was skipped.
            stats["open_tool"] = stats.get("open_tool", 0) + 1


def parse_blocks(text: str, stats: dict | None = None) -> list[Block]:
    """Return the role blocks in a SpecStory file, each tool block and reasoning block one part.

    A tool block becomes ("tool", name) and reasoning ("think", text). stats, when given, counts a
    file that ends inside a tool block.
    """
    lines = text.replace("\x00", "").replace("\r\n", "\n").split("\n")
    reader = BlockReader()
    for line in lines:
        reader.read(line)
    reader.finish(stats)
    return reader.blocks


def _think_text(lines: list[str]) -> str:
    """Return reasoning lines as one text, without the details tags or the summary line."""
    text = "\n".join(lines)
    text = re.sub(r"</?details>|<summary>.*?</summary>", "", text)
    return text.strip()


# --- cleaning ----------------------------------------------------------------------------------

_DROP = re.compile(r"<(system-reminder|browser_instruction|local-command-caveat|"
                   r"user-prompt-submit-hook)>.*?</\1>", re.S)


def _file_name(path: str) -> str:
    """Return the last part of a path written on any computer.

    PureWindowsPath splits on both kinds of slash, so a PC path in SpecStory history captured on
    the Mac still comes down to outline.md.
    """
    return PureWindowsPath(path.strip()).name


# Output of a command the user ran from the prompt (a slash command, or `! cmd` in bash mode), which
# can print a whole .env: from the first opening tag to the last closing tag, stdout and stderr
# together. It's greedy because the output can hold a closing tag of its own (a JSON file quoting
# one), and a lazy match once left the rest of the output in the note as the user's words. Group 1
# is the first tag's name. The drop copy cuts the same span.
COMMAND_OUTPUT_TAG = r"(?:local-command|bash)-std(?:out|err)"
COMMAND_OUTPUT = re.compile(rf"<({COMMAND_OUTPUT_TAG})>.*</{COMMAND_OUTPUT_TAG}>", re.S)

_MARKS = [
    (re.compile(r"<ide_opened_file>.*?opened the file (.+?) in the IDE.*?</ide_opened_file>",
                re.S),
     lambda match: f"*[had {_file_name(match.group(1))} open in the editor]*"),
    (re.compile(r"<ide_opened_file>.*?</ide_opened_file>", re.S),
     lambda match: "*[had a file open in the editor]*"),
    (re.compile(r"<ide_selection>.*?</ide_selection>", re.S),
     lambda match: "*[selected text in the editor]*"),
    (COMMAND_OUTPUT, lambda match: "*[command output]*"),
    (re.compile(r"<bash-input>(.*?)</bash-input>", re.S),
     lambda match: f"! {match.group(1).strip()}"),
    (re.compile(r"<persisted-output>.*?</persisted-output>", re.S),
     lambda match: "*[tool output]*"),
    (re.compile(r"<task-notification>.*?</task-notification>", re.S),
     lambda match: "*[a background task finished]*"),
    (re.compile(r"<command-message>.*?</command-message>", re.S), lambda match: ""),
    (re.compile(r"<command-name>(.*?)</command-name>", re.S),
     lambda match: match.group(1).strip()),
    (re.compile(r"<command-args>(.*?)</command-args>", re.S),
     lambda match: match.group(1).strip()),
    (re.compile(r"\[Image: source: [^\]\n]*\]"), lambda match: "[image]"),
]


# Whole "user" messages that the user didn't write: the agent's own summary after compaction,
# another agent's message, Codex's history handoff and a skill's instructions. Each becomes one
# marker, so the profile and dream jobs never read them as the user's words.
_NOT_USER = [
    (re.compile(r"^This session is being continued from a previous conversation"),
     "*[context compacted: the session went on from a summary]*"),
    (re.compile(r"^Another Claude session sent a message:"),
     "*[a message from another Claude session]*"),
    (re.compile(r"^The following is the Codex agent history"),
     "*[Codex added its agent history]*"),
    (re.compile(r"^(?:Base directory for this skill:|# [^\n]{1,60} Skill\n)"),
     "*[skill instructions loaded]*"),
]


def clean_user(text: str) -> str:
    """Return a message with the editor's and the system's text dropped or cut to markers.

    A whole message the user didn't write (_NOT_USER) becomes its one marker.
    """
    text = _DROP.sub("", text)
    for pattern, replacement in _MARKS:
        text = pattern.sub(replacement, text)
    text = _trim(text)
    for pattern, marker in _NOT_USER:
        if pattern.match(text):
            return marker
    return text


def _trim(text: str) -> str:
    """Drop SpecStory's `---` turn separators and blank lines at the ends of a block."""
    lines = text.strip("\n").split("\n")
    while lines and lines[-1].strip() in ("", "---"):
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).strip()


# --- a session (one or more files) -> turns ----------------------------------------------------

@dataclass
class ParsedFile:
    """Hold one parsed SpecStory file, with its size and time for choosing between copies."""

    path: Path
    header: Header
    blocks: list[Block]
    size: int
    mtime: float

    def signature(self) -> set:
        """Return a file's turns as (role, time) pairs, to spot a file another one holds whole."""
        return {(block.role, block.when) for block in self.blocks if block.when is not None}

    def first(self) -> datetime.datetime:
        """Return the file's first turn time, else its header's time, else its modified time."""
        times = ([block.when for block in self.blocks if block.when]
                 or ([self.header.when] if self.header.when else []))
        return (min(times) if times
                else datetime.datetime.fromtimestamp(self.mtime, datetime.timezone.utc))


def pick_files(files: list[ParsedFile]) -> list[ParsedFile]:
    """Return the files to join, in time order, leaving out any whose turns bigger ones hold."""
    kept, seen = [], set()
    for parsed_file in sorted(files, key=lambda parsed_file: (len(parsed_file.signature()),
                                                              parsed_file.size,
                                                              parsed_file.mtime), reverse=True):
        signature = parsed_file.signature()
        if kept and signature <= seen:
            continue
        kept.append(parsed_file)
        seen |= signature
    return sorted(kept, key=lambda parsed_file: parsed_file.first())


def turns_from_blocks(blocks: list[Block]) -> tuple[list[Turn], str, list[datetime.datetime]]:
    """Return the turns, the model, and the time of every block that has one.

    Each run of a subagent's steps becomes one marker in the answer.
    """
    turns: list[sessionnote.TurnDraft] = []
    model, times = "unknown", []
    for block in blocks:
        if block.when:
            times.append(block.when)
        if block.role == "User":
            text = clean_user(block.text())
            if not text:
                continue
            # A message can come in two blocks (text, then an image), so the second joins it.
            if turns and not turns[-1].parts:
                turns[-1].prompt = f"{turns[-1].prompt}\n\n{text}".strip()
                continue
            turns.append(sessionnote.TurnDraft(text, block.when))
            continue
        if not turns:
            turns.append(sessionnote.TurnDraft("", block.when))
        # A subagent's step adds to one marker for each run of them.
        if block.role == "Sidechain":
            turns[-1].parts.append(("side", ""))
            continue
        if block.model:
            model = block.model
        for kind, value in block.parts:
            if kind in ("text", "think"):
                value = _DROP.sub("", value)
            if kind == "text":
                value = _trim(value)
            turns[-1].parts.append((kind, value))
    return [turn.finish() for turn in turns], model, times


def title_from(path: Path, turns: list[Turn]) -> str:
    """Return a title from the file's name, else the first message, else the first reply line."""
    slug = FILE_DATE.sub("", path.stem).replace("-", " ").strip()
    if slug and slug.lower() != "untitled":
        return slug
    first = next((turn.prompt for turn in turns if turn.prompt), "")
    # A subagent's session has no message from the user, so its first reply line is the title.
    if not first:
        lines = (line for turn in turns for line in turn.answer.split("\n"))
        first = next((line for line in lines
                      if line.strip() and not line.startswith(("*[", ">"))), "")
    return sessionnote.short_title(first) or "untitled session"


def repo_of(folder: Path) -> Path:
    """Return the repo a history folder belongs to: `<repo>/.specstory/history` gives `<repo>`."""
    folder = Path(folder)
    if folder.name == "history" and folder.parent.name == ".specstory":
        return folder.parent.parent
    return folder.parent


def visibility_for(folder: Path, explicit: str | None, repos: dict | None = None) -> str:
    """Return the folder's own visibility, else the one `repos` gives its repo.

    `repos` is BONSAI_REPO_VISIBILITY, and config.REPO_VISIBILITY when it's left out. A repo neither
    of them names is private.
    """
    if explicit:
        return explicit
    repos = config.REPO_VISIBILITY if repos is None else repos
    return repos.get(repo_of(folder).name.lower(), "private")


def build_session(files: list[ParsedFile], folder: Path, visibility: str, host: str | None,
                  today: str) -> sessionnote.Session | None:
    """Build one session from its files, or return None when it has no turns.

    host isn't recorded: the SpecStory history syncs through git, so the computer reading it isn't
    where the session ran.
    """
    kept = pick_files(files)
    blocks: list[Block] = []
    earlier: set = set()
    # A block a joined file repeats from an earlier file is dropped; a repeat in one file stays.
    for parsed_file in kept:
        keys = []
        for block in parsed_file.blocks:
            key = (block.role, block.when, repr(block.parts)[:500])
            keys.append(key)
            if block.when is None or key not in earlier:
                blocks.append(block)
        earlier.update(keys)
    turns, model, times = turns_from_blocks(blocks)
    if not turns:
        return None
    head = kept[0].header
    agent, agent_name = kind_of(head.kind)
    primary = max(kept, key=lambda parsed_file: (parsed_file.size, parsed_file.mtime))
    created = sessionnote.local_date(min(times) if times else kept[0].first()) or today
    updated = sessionnote.local_date(max(times)) if times else created
    repo = repo_of(folder)
    return sessionnote.Session(
        source=SOURCE, chat_id=head.session_id, title=title_from(primary.path, turns)[:200],
        created=created, updated=max(updated, created), turns=turns, agent=agent,
        agent_name=agent_name, folder=repo.name or "unknown",
        raw=[sessionnote.posix(parsed_file.path) for parsed_file in kept],
        visibility=visibility, host=None, capture=CAPTURE, model=model,
        intro=(f"{agent_name} session in {repo.name}, captured from SpecStory. The user's messages "
               f"and the replies are kept as written; tool calls, their output and subagent steps "
               f"are cut to one-line markers, and the full transcript is the `raw:` file. This "
               f"note makes the session searchable and readable by agents everywhere; it doesn't "
               f"make it resumable on another computer."),
        extra={"repo": repo.name})


def parse_file(path: Path, header: Header, stats: dict | None = None) -> ParsedFile:
    """Read and parse one SpecStory file, keeping its size and modified time."""
    raw = path.read_bytes()
    file_stat = path.stat()
    return ParsedFile(path, header, parse_blocks(raw.decode("utf-8", errors="replace"), stats),
                      file_stat.st_size, file_stat.st_mtime)


# --- the run -----------------------------------------------------------------------------------

def codex_ids(settings) -> set[str]:
    """Return the ids of the threads with a rollout file in Codex's sessions folder.

    capture/codex.py writes those threads' notes, compressed ones included, so this source leaves
    them alone.
    """
    from capture import codex
    root = codex.sessions_dir(settings)
    if not root.is_dir():
        return set()
    return {match.group("id").lower() for path in codex.list_rollouts(root)
            if (match := codex.FILE_RX.match(path.name))}


def inputs(settings) -> list[tuple[Path, str | None]]:
    """Return each BONSAI_SPECSTORY_DIRS folder on this computer, with its `=<visibility>`."""
    return [(Path(folder), visibility) for folder, visibility in settings.specstory_dirs
            if Path(folder).is_dir()]


@dataclass
class SpecStoryRun:
    """Carry what every SpecStory session of one run needs, beside the shared SessionRun.

    wanted is the agents BONSAI_SPECSTORY_AGENTS keeps (empty keeps every one), codex_ids the
    threads capture/codex.py writes, and claimed the sessions the transcripts reader has taken.
    stats counts the files that end inside a tool block.
    """

    session_run: sessionnote.SessionRun
    wanted: set[str]
    codex_ids: set[str]
    claimed: dict
    stats: dict = field(default_factory=dict)


def group_files(session_run: sessionnote.SessionRun, folder: Path) -> sessionnote.FileGroups:
    """Group a folder's files by session, noting which sessions changed and which wait.

    Each group maps a file's cursor key to its path, its stamp and its header when it was read. A
    session with a file that couldn't be read this run waits for the next one.
    """
    report, cursor = session_run.report, session_run.cursor
    files = sessionnote.FileGroups()
    for path in sorted(folder.glob("*.md")):
        key = sessionnote.posix(path)
        report.files += 1
        session_id, header = cursor.known_id(key), None
        try:
            stamp = sessionnote.FileCursor.stamp(path)
            if cursor.changed(key, stamp) or not session_id:
                header = read_header(path)
        except OSError as error:
            # The file is locked by a sync, or gone since the listing, so only it is skipped.
            report.counts["unreadable files"] += 1
            report.notes_.append(f"couldn't read {path.name} ({error_kind(error)}), skipped "
                                 f"this run")
            if session_id:
                files.held.add(session_id)
            continue
        if cursor.changed(key, stamp) or not session_id:
            report.changed_files += 1
            if header is None:
                report.counts["skipped"] += 1
                report.notes_.append(f"no session header: {path.name}")
                continue
            session_id = header.session_id
            files.changed.add(session_id)
        files.groups.setdefault(session_id, {})[key] = (path, stamp, header)
    return files


def read_headers(group: dict[str, tuple[Path, dict, Header | None]]) -> dict[str, Header]:
    """Return the header of each file in a session's group, reading the ones not read yet.

    A file with no header is left out.
    """
    headers = {}
    for key, (path, _, header) in group.items():
        header = header or read_header(path)
        if header is not None:
            headers[key] = header
    return headers


def skip_if_taken(spec_run: SpecStoryRun, headers: dict[str, Header], session_id: str) -> bool:
    """Count the session's agent, and skip the session when a setting or another reader takes it.

    It returns True for a skipped session, which is counted as skipped along with its reason. A
    session taken this way isn't marked in the cursor, so a later change of setting (or a rollout
    that goes away) brings it back. Its headers are read again each run, which is cheap.
    """
    from capture.claude_code_transcripts import left_to_transcripts
    session_run = spec_run.session_run
    counts = session_run.report.counts
    agent, _ = kind_of(next(iter(headers.values())).kind)
    session_run.report.kinds[agent] += 1
    if spec_run.wanted and agent not in spec_run.wanted:
        counts["skipped"] += 1
        return True
    if agent == "codex-cli" and session_id.lower() in spec_run.codex_ids:
        counts["skipped"] += 1
        counts["codex-cli left to capture codex"] += 1
        return True
    if agent == "claude-code" and left_to_transcripts(session_run.settings, session_run.note_index,
                                                      session_id, spec_run.claimed):
        counts["skipped"] += 1
        counts["claude-code left to the transcripts"] += 1
        return True
    return False


def write_group(spec_run: SpecStoryRun, folder: Path, visibility: str, group: dict,
                headers: dict[str, Header]) -> str | None:
    """Parse a session's files and write its note, and return the note's path in the vault.

    A session with no turns gets no note.
    """
    session_run = spec_run.session_run
    report = session_run.report
    parsed = []
    for key, header in headers.items():
        path, stamp, _ = group[key]
        parsed.append(parse_file(path, header, spec_run.stats))
        report.source_bytes += stamp["size"]
    report.read += 1
    session = build_session(parsed, folder, visibility, session_run.host, session_run.today)
    if session is None:
        report.counts["empty"] += 1
        return None
    outcome, path, text = session_run.write(session)
    if outcome in ("new", "updated"):
        report.counts["sidechain markers"] += text.count(sessionnote.SIDE_MARK)
    return session_run.note_path(path)


def capture_folder(spec_run: SpecStoryRun, folder: Path, explicit: str | None) -> None:
    """Write the note of each changed session in one SpecStory folder.

    A session that fails is counted, and the next run tries it again.
    """
    session_run = spec_run.session_run
    report = session_run.report
    visibility = visibility_for(folder, explicit, session_run.settings.repo_visibilities)
    files = group_files(session_run, folder)
    report.sessions += len(files.groups)
    report.counts["failed"] += len(files.held & files.changed)
    for number, session_id in enumerate(sorted(files.changed - files.held), 1):
        group = files.groups[session_id]
        try:
            headers = read_headers(group)
            if not headers or skip_if_taken(spec_run, headers, session_id):
                continue
            note = write_group(spec_run, folder, visibility, group, headers)
            session_run.mark(group, session_id, note, number)
        except Exception as error:   # noqa: BLE001  (one bad session must not stop the rest)
            session_run.count_failure("session", session_id, error)


def note_file_problems(spec_run: SpecStoryRun) -> None:
    """Add a line to the report for each kind of file the block reader couldn't read cleanly."""
    notes_, stats = spec_run.session_run.report.notes_, spec_run.stats
    if stats.get("open_tool"):
        notes_.append(f"{stats['open_tool']} file(s) end inside a tool block that never closes; "
                      f"anything after it in those files is missing from the note")


def run(cfg, dry_run: bool = False, today: str | None = None,
        host: str | None = None) -> sessionnote.Report:
    """Write a note for every session whose SpecStory files changed, and return the run's report.

    A dry run reads everything and writes no note, cursor or log line. A session that fails is
    counted, and the next run tries it again.
    """
    # 1. Set up the cursor, the note index, the secrets and the sessions other sources take.
    session_run = sessionnote.SessionRun(cfg, SOURCE, dry_run, today, host)
    report = session_run.report
    folders = inputs(cfg)
    from capture.claude_code_transcripts import list_claimed_sessions, list_secret_repos
    # The same repos as the transcripts reader, so a key in a BONSAI_SECRET_REPOS repo's .env is
    # caught by value whichever reader writes the session's note.
    session_run.secrets = sessionnote.secrets_for(list_secret_repos(cfg))
    # The claimed sessions are read once a run, so a session left to the transcripts isn't looked
    # up in the vault each run.
    spec_run = SpecStoryRun(session_run, set(cfg.specstory_agents or ()), codex_ids(cfg),
                            list_claimed_sessions(cfg))
    # 2. Write each changed session's note, folder by folder.
    for folder, explicit in folders:
        capture_folder(spec_run, folder, explicit)
    # 3. Save the cursor and log the counts.
    note_file_problems(spec_run)
    session_run.finish()
    return report
