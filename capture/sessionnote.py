"""What the local agent-session sources share: the note, the cursor, the note finder and the report.

The sources are capture/claude_code.py and capture/codex.py, and they also share the scrubbing.
They read files on this computer (SpecStory's Markdown, Codex's rollout JSONL) and write one note
per session to `3 Resources/chats/<source>/<folder>/<YYYY-MM-DD> <title> (<id8>).md`,
where the folder is the repo for claude-code and the year for codex. The note follows
docs/note-format.md, with three changes for local sessions:
- `raw:` points at the source file (or a list of files) on this computer. Nothing is copied: the
  SpecStory history alone is well over 100 MB, and the transcripts stay where the agent keeps them.
- `agent:` names the agent that ran it, and for codex and Claude Code's own transcripts `host:` the
  computer the session ran on. A SpecStory note leaves `host` out: SpecStory history syncs through
  git, so the computer reading it isn't where the session ran.
- There's no `url:`, since a local session has none.

A note makes a session searchable and readable by agents on every device. It doesn't make the
session resumable in the agent on another computer.

Rewrites: a session's note is rendered again whenever one of its files changed (the cursor below),
and written only when the text differs from the file, `captured`, `raw` and `host` aside (the PC
and the Mac read the same SpecStory history at different paths, so they'd take turns rewriting
it). So a run with no new records writes nothing, and a turn that grew mid-answer still gets filled
in. The note's own `visibility`, `project`, `tags` and `sorted` survive a rewrite, as in
capture/chatnote.py. A session moved out of the vault (the skip list, `4 Archive/chats-excluded/`,
or `excluded:`) is never written again.

The cursor is BONSAI_STATE/cursors/<source>-<host>.json:
    {"host": "...", "files": {"<path>": {"mtime": ..., "size": ..., "id": "<session id>"}},
     "sessions": {"<session id>": "<note path in the vault>"}, "last_run": "..."}
A session's files are marked only after its note was written (or found unchanged), so a session
that failed is read again on the next run, and a source that stops partway through keeps what it
did. A cursor file that can't be read stops the source and is left as it is (capture/pull.py
read_cursor_file): until 2026-11-25 it quietly started over from an empty cursor and read every
session again.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from capture.chatnote import (NoteConflict, Turn, close_open_fence, fold_to_one_line,
                              normalize_line_breaks, push_headings)
from capture.pull import error_kind, read_cursor_file
from capture.status import log
from common import capture_skip, notes
from common.scrub import load_secrets, number_cleaned_keys, scrub_text

# Credentials with no fixed prefix, which common/scrub.py can't catch by shape: an AWS secret key, a
# bearer token, `password = ...` style pairs, the same pairs under an environment variable's name
# (`EXAMPLE_KEY=...`, `"CLOUDFLARE_API_TOKEN": "..."`) and a key passed as a flag (`--api-key ...`).
# A value counts only when it has a digit, so `password = os.environ` stays. Agent sessions print
# config and commands, so whatever these match is redacted before every write (redact_loose) and
# counted in the run's log line. Group 1 is kept, group 2 is the value.
# The lowercase names start at a word boundary, so snake_case code like
# `self._session_token = token_for(user1)` stays as written. The capitals form is case-sensitive and
# takes any name that ends in KEY, TOKEN, SECRET or PASSWORD, which a `\b` before `api_key` can't
# catch in `EXAMPLE_API_KEY` (`_` is a word character).
SECRET_NAMES = (r"api[_-]?key|secret(?:[_-]?key)?|client[_-]?secret|access[_-]?token|"
                r"auth[_-]?token|refresh[_-]?token|session[_-]?token|password|passwd|pwd")
ENV_SECRET_NAME = r"[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)"
SECRET_FLAG = r"--(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)"
NAME_TO_VALUE = r"\b[\"']?\s*[:=]\s*[\"']?"      # `=`, `: ` or `": "` between a name and its value
LOOSE_VALUE = r"(?!\[REDACTED)(?=[^\s\"'`,;)\]}]*\d)([^\s\"'`,;)\]}]{8,})"
LOOSE = [
    ("AWS_SECRET_KEY", re.compile(r"(?i)(aws_secret_access_key[\"']?\s*[:=]\s*[\"']?)"
                                  r"([A-Za-z0-9/+=]{40})")),
    ("BEARER_TOKEN", re.compile(r"(?i)(\bbearer\s+)(?!\[REDACTED)([A-Za-z0-9_\-.=+/~]{20,})")),
    ("SECRET_VALUE", re.compile(rf"(?i)(\b(?:{SECRET_NAMES}){NAME_TO_VALUE})" + LOOSE_VALUE)),
    ("SECRET_VALUE", re.compile(rf"(\b{ENV_SECRET_NAME}{NAME_TO_VALUE})" + LOOSE_VALUE)),
    ("SECRET_VALUE", re.compile(rf"(?i)({SECRET_FLAG}(?:=|\s+)[\"']?)" + LOOSE_VALUE)),
]


def redact_loose(text: str) -> tuple[str, int]:
    """Return the text with every LOOSE match's value redacted, and how many were."""
    total = 0
    for name, pattern in LOOSE:
        text, count = pattern.subn(
            lambda match, name=name: f"{match.group(1)}[REDACTED:{name}]", text)
        total += count
    return text, total


def clean(text: str, secrets: dict) -> tuple[str, int]:
    """Scrub by value and shape (common/scrub.py), then redact the loose shapes.

    It returns the clean text and how many loose shapes were redacted.
    """
    return redact_loose(scrub_text(text, secrets))


# A dict key that names a credential, so the whole value under it is one even when the value has no
# shape of its own. The names are the ones the loose patterns above take, at the end of the key and
# starting at a word boundary, in any case, plus a bare `token` and `aws_secret_access_key`, which
# only count as names here. `pwd` stays out, because `PWD` is the working folder in every
# environment dump. `token_count` and `password_hint` don't end in a name.
KEY_NAMES = (SECRET_NAMES.replace("|pwd", "") + r"|token|aws_secret_access_key")
# A name in capitals has the word after an underscore (`GH_TOKEN`), so `HOTKEY` and `MONKEY` are
# left out, and the database and cache kinds of key (`PRIMARY_KEY`, `S3_KEY`) never held a secret.
CAPS_KEY_NAME = r"[A-Z0-9_]*_(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)"
CREDENTIAL_KEY = re.compile(rf"(?:\b(?i:{KEY_NAMES})|\b{CAPS_KEY_NAME})\Z")
PLAIN_CAPS_KEY = re.compile(
    r"(?:\A|_)(?:PUBLIC|PRIMARY|PARTITION|SORT|OBJECT|S3|CACHE|IDEMPOTENCY)_KEY\Z")
REDACTED_MARK = "[REDACTED:"
LOOSE_VALUE_SIZE = 8


def names_credential(key) -> bool:
    """Say whether a dict key is a string that names a credential, like `password` or `GH_TOKEN`.

    Its value is redacted whole because the loose patterns need the name and the value in one
    string. A nested dict under the key doesn't inherit the name, since its own keys decide.
    """
    if not isinstance(key, str) or not CREDENTIAL_KEY.search(key):
        return False
    return PLAIN_CAPS_KEY.search(key) is None


def redact_value_under_key(text: str) -> tuple[str, int]:
    """Return the text redacted whole when it's a loose value, and how many redactions that was.

    A loose value is 8 or more characters with a digit in them, the same size the loose patterns
    take, but all of it goes, since a password can hold spaces and punctuation. A text that already
    holds a redaction is left as it is, so nothing is redacted or counted twice.
    """
    if REDACTED_MARK in text or len(text.strip()) < LOOSE_VALUE_SIZE:
        return text, 0
    if not any(character.isdigit() for character in text):
        return text, 0
    return "[REDACTED:SECRET_VALUE]", 1


def clean_obj(obj, secrets: dict, hits: list, under_credential_key: bool = False):
    """Return a copy of a JSON-like value with every string in it cleaned, dict keys included.

    Each string's count of loose redactions, a key's included, is added to `hits`. Two keys that
    clean to the same name keep both values, numbered the way common.scrub.scrub_obj numbers them,
    and a key that cleaning leaves alone keeps its name because frontmatter keys are stored names.
    A string under a key that names a credential, or in a list under one, is redacted whole.
    """
    if isinstance(obj, str):
        text, count = clean(obj, secrets)
        if under_credential_key:
            text, key_count = redact_value_under_key(text)
            count += key_count
        hits.append(count)
        return text
    if isinstance(obj, dict):
        cleaned_names = {key: clean_obj(key, secrets, hits) for key in obj}
        final_names = number_cleaned_keys(cleaned_names)
        return {final_names[key]: clean_obj(value, secrets, hits, names_credential(key))
                for key, value in obj.items()}
    if isinstance(obj, list):
        return [clean_obj(value, secrets, hits, under_credential_key) for value in obj]
    return obj


UNTITLED = "untitled session"


def clean_title(title: str, secrets: dict) -> str:
    """Return the title, or UNTITLED when it holds anything key-shaped.

    The title becomes the file name and the cursor's note path, which nothing scrubs later. A
    SpecStory slug has its hyphens turned into spaces, so a key there only shows its shape once the
    spaces are hyphens again.
    """
    for form in (title, title.replace(" ", "-")):
        text, _ = clean(form, secrets)
        if text != form:
            return UNTITLED
    return title


def host_name() -> str:
    """Return this computer's name, lowercased, safe for a file name."""
    name = (platform.node() or os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME")
            or "unknown")
    return make_safe_host(name)


def make_safe_host(name: str) -> str:
    """Return a computer's name lowercased, with anything but letters, digits, _ and - as a hyphen.

    The Mac's drop job names its folder with this, and the PC turns that folder's name back into the
    note's host, so both sides clean a name in this one place.
    """
    return re.sub(r"[^a-z0-9_-]", "-", name.lower()).strip("-") or "unknown"


def posix(path: Path | str) -> str:
    """Return a path with forward slashes."""
    return Path(path).as_posix()


def local_date(when: datetime.datetime | None) -> str | None:
    """Return a UTC or zoned time as this computer's local date, YYYY-MM-DD.

    A time with no zone is read as UTC.
    """
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    return when.astimezone().date().isoformat()


def short_title(text: str, max_len: int = 60) -> str:
    """Return a message's first line as a note title, without markdown, cut at a word to max_len."""
    for line in (text or "").splitlines():
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)        # [label](url) -> label
        line = re.sub(r"[#*_`>]+", " ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            if len(line) > max_len:
                cut = line[:max_len]
                line = cut.rsplit(" ", 1)[0] if " " in cut else cut
            return line.rstrip(" .,;:")
    return ""


# --- the answer: text, reasoning and collapsed tool calls ------------------------------------

def tool_marker(names: list[str]) -> str:
    """Return one line for a run of tool calls, like `*[3 tool calls: Bash x2, Read]*`."""
    counts = Counter(names)
    listed = ", ".join(f"{name} x{count}" if count > 1 else name for name, count in counts.items())
    what = "tool call" if len(names) == 1 else f"{len(names)} tool calls"
    return f"*[{what}: {listed}]*"


def quote_block(text: str, label: str | None = None) -> str:
    """Return the text as a markdown quote, with an italic label in front of its first line."""
    lines = normalize_line_breaks(text).strip().split("\n")
    if label:
        lines[0] = f"*{label}:* {lines[0]}"
    return "\n".join(f"> {line}" if line.strip() else ">" for line in lines)


SIDE_MARK = "*[a subagent worked:"


def side_marker(steps: int) -> str:
    """Return the one line that stands for a run of subagent steps."""
    plural = "s" if steps != 1 else ""
    return f"{SIDE_MARK} {steps} step{plural}]*"


@dataclass
class TurnDraft:
    """Collect one turn while the records go by: the user's message and the parts of the answer."""

    prompt: str
    when: datetime.datetime | None
    parts: list = field(default_factory=list)

    def finish(self) -> Turn:
        """Return the finished turn, with the answer's parts rendered and the local day it began."""
        return Turn(prompt=self.prompt, answer=render_parts(self.parts),
                    date=local_date(self.when))


def render_parts(parts: list[tuple[str, str]]) -> str:
    """Return an answer's markdown from its parts, with runs of tool calls folded into markers.

    The parts are ("text", s) the agent's reply, ("think", s) a reasoning summary, ("tool", name) a
    tool call, ("side", "") a subagent's step, ("mark", s) a one-line marker (a file change, a
    compaction) and ("agent", s) one subagent run's line. A run of tool calls becomes one marker
    line, a run of subagent steps another (the two interleave, so a run is broken only by text),
    and the same marker twice in a row shows once. An "agent" line is never folded, since two
    parallel subagents given the same task are two runs.
    """
    rendered: list[str] = []
    tools: list[str] = []
    side = [0]

    def flush():
        """Write out the pending tool-call and subagent markers, and start both runs over."""
        if tools:
            rendered.append(tool_marker(tools))
            tools.clear()
        if side[0]:
            rendered.append(side_marker(side[0]))
            side[0] = 0
    for kind, value in parts:
        if kind == "tool":
            tools.append(value or "tool")
            continue
        if kind == "side":
            side[0] += 1
            continue
        value = (value or "").strip()
        if not value:              # an empty reply between two tool calls doesn't split their run
            continue
        flush()
        if kind == "think":
            value = quote_block(value, "thinking")
        if rendered and rendered[-1] == value and kind == "mark":
            continue
        rendered.append(value)
    flush()
    return "\n\n".join(rendered)


# --- one session -> one note ------------------------------------------------------------------

@dataclass
class Session:
    """Hold one local agent session: what its note's frontmatter says, plus its turns."""

    source: str                 # claude-code | codex (the folder under 3 Resources/chats/)
    chat_id: str                # the session id
    title: str
    created: str                # YYYY-MM-DD, local
    updated: str
    turns: list[Turn]
    agent: str                  # claude-code | copilot | copilot-cli | codex-cli | codex
    agent_name: str             # the answer heading: "Claude Code", "Copilot", "Codex"
    folder: str                 # under the source folder: the repo (claude-code) or year (codex)
    raw: list[str]              # the source files on this computer, never copied
    visibility: str             # set by the script for a new note: by repo, never by a model
    # The computer the session ran on, when the source says (codex); None leaves it out.
    host: str | None
    capture: str                # specstory | codex-rollout | claude-code-transcript
    intro: str
    model: str = "unknown"
    extra: dict = field(default_factory=dict)   # more frontmatter (repo, cwd), after host
    project: str | None = None  # a "[[Project]]" link for a new note; a note's own project wins


def clean_field(text: str | None, secrets: dict) -> tuple[str | None, int]:
    """Return the text cleaned and its count of redactions, and empty text as it is."""
    if not text:
        return text, 0
    return clean(text, secrets)


def clean_quote_and_prompt(quote: str | None, prompt: str,
                           secrets: dict) -> tuple[str | None, str, int]:
    """Return a turn's quote and prompt cleaned, and how many loose shapes were redacted.

    The note writes the prompt right after the quote, so a key can start at the end of one and
    finish at the start of the other. Both are cleaned as one text and cut apart again at the
    blank line between them, which a redaction never adds or removes. If the count of paragraphs
    still differs, each is cleaned alone so that no text can move from one to the other.
    """
    if quote and prompt:
        quote_pieces = quote.strip().split("\n\n")
        prompt_pieces = prompt.strip().split("\n\n")
        joined, hits = clean("\n\n".join(quote_pieces + prompt_pieces), secrets)
        pieces = joined.split("\n\n")
        if len(pieces) == len(quote_pieces) + len(prompt_pieces):
            cut = len(quote_pieces)
            return "\n\n".join(pieces[:cut]), "\n\n".join(pieces[cut:]), hits
    quote, quote_hits = clean_field(quote, secrets)
    prompt, prompt_hits = clean_field(prompt, secrets)
    return quote, prompt, quote_hits + prompt_hits


def clean_session(session: Session, secrets: dict) -> tuple[Session, int]:
    """Return the session with the text of its note cleaned, and how many loose shapes went.

    The text is cleaned before render_body runs, so the heading step sees the final text. Cleaning
    after it could erase a fence line it had counted, which turns a fenced heading into a real one.
    """
    hits = 0
    turns = []
    for turn in session.turns:
        quote, prompt, pair_hits = clean_quote_and_prompt(turn.quote, turn.prompt, secrets)
        answer, answer_hits = clean_field(turn.answer, secrets)
        turns.append(replace(turn, quote=quote, prompt=prompt, answer=answer))
        hits += pair_hits + answer_hits
    fields = {}
    for name in ("title", "intro", "agent_name"):
        fields[name], field_hits = clean_field(getattr(session, name), secrets)
        hits += field_hits
    return replace(session, turns=turns, **fields), hits


def render_body(session: Session) -> str:
    """Return the session note's markdown body: the title, the intro, then each turn and answer."""
    markdown = [f"# {fold_to_one_line(session.title)}", "", fold_to_one_line(session.intro), ""]
    for number, turn in enumerate(session.turns, 1):
        markdown += [f"## {number}. You ({turn.date or session.updated})", ""]
        if turn.quote:
            markdown += [quote_block(turn.quote), ""]
        if turn.prompt:
            markdown += [close_open_fence(normalize_line_breaks(turn.prompt).strip()), ""]
        answer = push_headings(normalize_line_breaks(turn.answer).strip())
        agent_name = fold_to_one_line(session.agent_name)
        markdown += [f"### {agent_name}", "", answer or "(no answer text)", ""]
    return "\n".join(markdown).rstrip() + "\n"


def render_clean_body(session: Session, secrets: dict) -> tuple[str, int]:
    """Return the note's body with its keys redacted, and how many loose shapes were redacted."""
    cleaned_session, hits = clean_session(session, secrets)
    return render_body(cleaned_session), hits


def build_meta(session: Session, captured: str, existing: dict | None = None) -> dict:
    """Return the session note's frontmatter, keeping an old note's own fields.

    Those are its visibility, project, tags, sorted, and the `written_by` line the user sets by
    hand.
    """
    existing = existing or {}
    meta = {
        "title": session.title,
        "source": session.source,
        "chat_id": session.chat_id,
        "created": session.created,
        "updated": session.updated,
        "captured": captured,
        "model": session.model or "unknown",
        "agent": session.agent,
    }
    if session.host:
        meta["host"] = session.host
    meta.update({key: value for key, value in session.extra.items() if value not in (None, "")})
    project = existing.get("project") or session.project
    if project:
        meta["project"] = project
    meta.update({
        "message_count": len(session.turns),
        "capture": session.capture,
        "raw": session.raw[0] if len(session.raw) == 1 else list(session.raw),
        "visibility": existing.get("visibility") or session.visibility,
        "tags": existing.get("tags") or ["chat"],
    })
    if existing.get("sorted"):
        meta["sorted"] = existing["sorted"]
    if existing.get("written_by"):   # the user's ruling on who wrote the chat (dream/collect.py)
        meta["written_by"] = existing["written_by"]
    return meta


class NoteIndex:
    """Find a session's existing note by its ` (<id8>).md` suffix, confirmed by chat_id.

    It works like notes.find_chat_note, but lists the folders once per run instead of once per
    session, since the vault sits in a synced folder and a SpecStory history can hold hundreds of
    sessions.
    """

    _SUFFIX = re.compile(r"\(([A-Za-z0-9_-]{1,8})\)\.md$")

    def __init__(self, vault: Path, source: str):
        """List the source's chat notes and the excluded notes once, by the id8 in their names."""
        self.vault, self.source = Path(vault), source
        self.by_id8: dict[str, list[tuple[Path, bool]]] = defaultdict(list)
        self.planned: set[str] = set()
        for root, archived in ((self.vault / notes.CHATS_DIR / source, False),
                               (self.vault / notes.EXCLUDED_DIR, True)):
            self._add_folder(root, archived)

    def _add_folder(self, root: Path, archived: bool) -> None:
        """List the notes one folder down in root by the id8 in their names, if root exists."""
        if not root.is_dir():
            return
        for path in sorted(root.glob("*/*.md")):
            match = self._SUFFIX.search(path.name)
            if match:
                self.by_id8[match.group(1)].append((path, archived))

    def find(self, chat_id: str) -> Path | None:
        """Return the note whose frontmatter has this chat_id, or None when there's none.

        An excluded note counts only when its source is this one. A note that won't parse is
        passed over.
        """
        for path, archived in self.by_id8.get(notes.chat_id8(chat_id), []):
            try:
                meta, _ = notes.read_note(path)
            except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
                continue
            if str(meta.get("chat_id")) != str(chat_id):
                continue
            if archived and str(meta.get("source")) != self.source:
                continue
            return path
        return None

    def add(self, path: Path, chat_id: str) -> None:
        """Add a note this run wrote, so a later session in the same run finds it."""
        self.by_id8[notes.chat_id8(chat_id)].append((path, False))

    def plan(self, path: Path) -> None:
        """Keep a path a dry run would have written.

        A dry run writes nothing, so it keeps the paths here to find the same name clashes a real
        run would.
        """
        self.planned.add(str(path).lower())

    def taken(self, path: Path) -> bool:
        """Say whether a dry run already planned a note at this path, ignoring case."""
        return str(path).lower() in self.planned


def note_path(vault: Path, session: Session, tell_apart: bool = False) -> Path:
    """Return the new note's path, with the end of the id after the title when tell_apart is set.

    A Codex id is a UUID v7, whose first 8 characters are its start time, so sessions started within
    the same minute (parallel subagents, say) can share date, title and id8. The ` (<id8>).md`
    ending stays, so the note is still found by its id.
    """
    folder = notes.safe_filename(session.folder, 60)
    title = session.title
    if tell_apart:
        title = f"{session.title} {notes._ID_CHARS.sub('', session.chat_id)[-6:]}"
    return (Path(vault) / notes.CHATS_DIR / session.source / folder
            / notes.chat_note_name(session.created, title, session.chat_id))


def write_session(cfg, session: Session, index: NoteIndex, secrets: dict, today: str,
                  dry_run: bool = False) -> tuple[str, Path, str, int]:
    """Write one session's note, and return the outcome, its path, its text and the redactions.

    The outcome is "new", "updated", "unchanged" or "sorted-out", and a dry run returns the same
    without writing. It raises NoteConflict when another file sits at the new note's path.
    """
    session = replace(session, title=clean_title(session.title, secrets))
    path = index.find(session.chat_id)
    if capture_skip.skipped(cfg.state, session.source, session.chat_id):
        return "sorted-out", path or note_path(cfg.vault, session), "", 0
    existing: dict = {}
    old_text = None
    if path:
        old_text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        existing, _ = notes.parse(old_text)
        if notes.is_excluded(cfg.vault, path, existing):
            return "sorted-out", path, "", 0
    body, hits = render_clean_body(session, secrets)

    def text_for(captured: str, keep_origin: bool = False) -> tuple[str, int]:
        """Return the note's full text and how many redactions its frontmatter needed."""
        meta = build_meta(session, captured, existing)
        if keep_origin:          # compare with the note's own raw and host: a new reader isn't news
            for key in ("raw", "host"):
                if key in existing and key in meta:
                    meta[key] = existing[key]
        counted: list = []
        meta = clean_obj(meta, secrets, counted)
        return notes.render(meta, body), sum(counted)
    if path and old_text == text_for(str(existing.get("captured") or today), keep_origin=True)[0]:
        return "unchanged", path, old_text, 0
    text, meta_hits = text_for(today)
    outcome = "updated" if path else "new"
    if not path:
        path = note_path(cfg.vault, session)
        if path.exists() or (dry_run and index.taken(path)):
            path = note_path(cfg.vault, session, tell_apart=True)
            if path.exists() or (dry_run and index.taken(path)):
                raise NoteConflict("a file that isn't this session's note is already at the note's "
                                   "path")
        if dry_run:
            index.plan(path)
    if not dry_run:
        meta, body_again = notes.parse(text)
        notes.write_note(path, meta, body_again)   # It scrubs again, with the default secrets.
        index.add(path, session.chat_id)
    return outcome, path, text, hits + meta_hits


SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".specstory", ".mypy_cache",
             ".pytest_cache"}


def env_files(repo: Path, max_depth: int = 5) -> list[Path]:
    """Return a repo's `.env` files down to max_depth folders, plus `.claude/settings.local.json`.

    A tool in a subfolder can keep its own `.env`. It skips .git, node_modules and the like.
    """
    repo = Path(repo)
    found = [repo / ".claude" / "settings.local.json"]
    if not repo.is_dir():
        return []
    base = len(repo.parts)
    for root, dirs, files in os.walk(repo):
        depth = len(Path(root).parts) - base
        dirs[:] = [folder for folder in dirs if folder not in SKIP_DIRS and depth < max_depth]
        if ".env" in files:
            found.append(Path(root) / ".env")
    return [candidate for candidate in found if candidate.is_file()]


def secrets_for(repos: list[Path]) -> dict:
    """Return Bonsai's own secrets plus the ones in each configured repo, as {value: NAME}.

    A repo's secrets come from its `.env` files and `.claude/settings.local.json`, so a value pasted
    or printed in a session is caught by value, not only by shape. Only repos from Bonsai's own
    settings are read, never a path a transcript names.
    """
    return load_secrets_with_bonsais(list_env_files(repos))


def list_env_files(repos: list[Path]) -> list[Path]:
    """Return every repo's secret files as env_files finds them, repo by repo."""
    files = []
    for repo in repos:
        files += env_files(repo)
    return files


def load_secrets_with_bonsais(files: list[Path]) -> dict:
    """Return Bonsai's own secrets plus the ones in files, as {value: NAME}."""
    found = load_secrets()
    found.update(load_secrets(files))
    return found


def count_suspects(text: str) -> int:
    """Count the LOOSE shapes still in a note after redaction, 0 unless redact_loose missed one."""
    return sum(len(pattern.findall(text)) for _, pattern in LOOSE)


# --- cursor -----------------------------------------------------------------------------------

class FileCursor:
    """Hold one source's per-file cursor on this computer: each file's stamp and its session."""

    def __init__(self, settings, source: str, host: str | None = None):
        """Read the cursor file for this source and host, stopping the source if it's unreadable."""
        self.host = host or host_name()
        self.path = Path(settings.state) / "cursors" / f"{source}-{self.host}.json"
        data = read_cursor_file(self.path, source)
        self.files: dict = data.get("files") or {}
        self.sessions: dict = data.get("sessions") or {}

    @staticmethod
    def stamp(path: Path) -> dict:
        """Return a file's change time and size, which together say whether it changed."""
        file_stat = path.stat()
        return {"mtime": file_stat.st_mtime, "size": file_stat.st_size}

    def changed(self, key: str, stamp: dict) -> bool:
        """Say whether a file is new or its change time or size differs from the cursor's."""
        seen = self.files.get(key)
        return not seen or seen.get("mtime") != stamp["mtime"] or seen.get("size") != stamp["size"]

    def known_id(self, key: str) -> str | None:
        """Return the session id the cursor has for a file, or None when it has none."""
        return (self.files.get(key) or {}).get("id")

    def mark(self, files: dict[str, dict], session_id: str, note: str | None) -> None:
        """Record a session's files as read with their stamps, and its note's path when given."""
        for key, stamp in files.items():
            self.files[key] = dict(stamp, id=session_id)
        if note:
            self.sessions[session_id] = note

    def save(self) -> None:
        """Write the cursor file with this run's time."""
        notes.write_text_atomic(self.path, json.dumps({
            "host": self.host, "files": self.files, "sessions": self.sessions,
            "last_run": datetime.datetime.now().isoformat(timespec="seconds")}, indent=1))


# --- the run report ---------------------------------------------------------------------------

@dataclass
class Report:
    """Hold what one local source's run found and wrote, for the printed report and the log."""

    source: str
    dry_run: bool = False
    files: int = 0              # source files found
    changed_files: int = 0      # new or changed since the cursor
    sessions: int = 0           # sessions found across all files
    read: int = 0               # sessions read this run (they had a new or changed file)
    # The outcomes: new, updated, unchanged, sorted-out, empty, failed and the rest.
    counts: Counter = field(default_factory=Counter)
    kinds: Counter = field(default_factory=Counter)       # sessions by agent
    note_bytes: int = 0         # the notes this run would write (new and updated)
    biggest: tuple = (0, "")
    source_bytes: int = 0       # the source files read
    redacted: int = 0           # LOOSE key-shaped strings redacted in the notes this run wrote
    suspects: int = 0           # LOOSE shapes still there after redaction (should stay 0)
    malformed: int = 0          # unreadable records (codex: bad JSON lines)
    notes_: list = field(default_factory=list)            # extra lines for the report

    def add_note(self, outcome: str, path: Path, text: str, redacted: int = 0) -> None:
        """Count one session's outcome, and the size and redactions of a note it wrote."""
        self.counts[outcome] += 1
        if outcome in ("new", "updated"):
            self.redacted += redacted
            size = len(text.encode("utf-8"))
            self.note_bytes += size
            self.suspects += count_suspects(text)
            if size > self.biggest[0]:
                self.biggest = (size, path.name)

    def summary(self) -> str:
        """Return the run's counts as one line, the one the capture log gets."""
        counts = self.counts
        return (f"{self.files} files ({self.changed_files} new or changed), "
                f"{self.sessions} sessions, "
                f"{self.read} read: {counts['new']} new, {counts['updated']} updated, "
                f"{counts['unchanged']} unchanged, "
                f"{counts['sorted-out']} sorted out, {counts['empty']} empty, "
                f"{counts['skipped']} skipped, "
                f"{counts['failed']} failed; "
                f"{self.redacted} key-shaped strings redacted")

    def lines(self) -> list[str]:
        """Return the printed report: the summary, then sizes, agents, markers and leftovers."""
        def megabytes(count):
            """Return a byte count in megabytes, to one decimal place."""
            return f"{count / 1_000_000:.1f} MB"
        printed = [("Dry run, nothing written. " if self.dry_run else "")
                   + f"{self.source}: {self.summary()}"]
        if self.kinds:
            by_agent = ", ".join(f"{agent} {count}" for agent, count in self.kinds.most_common())
            printed.append("  sessions by agent: " + by_agent)
        which_notes = "that would be written" if self.dry_run else "written"
        printed.append(f"  read {megabytes(self.source_bytes)} of source files; the notes "
                       f"{which_notes} come to {megabytes(self.note_bytes)}"
                       + (f", the biggest {self.biggest[0] // 1000} KB ({self.biggest[1]})"
                          if self.biggest[0] else ""))
        if c_side := self.counts.get("sidechain markers"):
            printed.append(f"  subagent (sidechain) runs cut to markers: {c_side}")
        printed.append(f"  key-shaped strings left after scrubbing and redaction: {self.suspects}"
                       + (" (a real run must wait until the scrubber catches them)"
                          if self.suspects else ""))
        if self.malformed:
            printed.append(f"  {self.malformed} unreadable records skipped")
        printed += [f"  {line}" for line in self.notes_]
        return printed


# --- one run of a local source ----------------------------------------------------------------

# Sessions between cursor saves, so a run that's cut short keeps most of its work.
SAVE_EVERY = 25


@dataclass
class FileGroups:
    """Hold a source's files grouped by session, and which sessions changed or wait for a later run.

    Each group maps a file's cursor key to a tuple that starts with the file's path and stamp.
    """

    groups: dict[str, dict[str, tuple]] = field(default_factory=dict)
    changed: set[str] = field(default_factory=set)
    held: set[str] = field(default_factory=set)


@dataclass
class SessionRun:
    """Carry what every session of one local source's run needs: the report, cursor and notes.

    today defaults to the real day, and host to this computer's name, as the cursor gives it.
    secrets starts empty when the source loads them only once a session needs them.
    """

    settings: object
    source: str
    dry_run: bool = False
    today: str | None = None
    host: str | None = None
    # The secrets map holds real key values, so the printed form of a run leaves it out.
    secrets: dict | None = field(default=None, repr=False)
    report: Report = field(init=False)
    cursor: FileCursor = field(init=False)
    note_index: NoteIndex = field(init=False)

    def __post_init__(self) -> None:
        """Start the report, read the source's cursor and list its notes already in the vault."""
        self.today = self.today or datetime.date.today().isoformat()
        self.report = Report(self.source, dry_run=self.dry_run)
        self.cursor = FileCursor(self.settings, self.source, self.host)
        self.host = self.cursor.host
        self.note_index = NoteIndex(self.settings.vault, self.source)

    def write(self, session: Session) -> tuple[str, Path, str]:
        """Write a session's note, count it in the report, and return its outcome, path and text."""
        outcome, path, text, redacted = write_session(
            self.settings, session, self.note_index, self.secrets, self.today, self.dry_run)
        self.report.add_note(outcome, path, text, redacted)
        return outcome, path, text

    def note_path(self, path: Path) -> str:
        """Return a note's path inside the vault, the way the cursor records it."""
        return posix(path.relative_to(self.settings.vault))

    def mark(self, group: dict[str, tuple], session_id: str, note: str | None,
             number: int) -> None:
        """Record a session's files in the cursor, and save it every SAVE_EVERY sessions."""
        self.cursor.mark({key: entry[1] for key, entry in group.items()}, session_id, note)
        if not self.dry_run and number % SAVE_EVERY == 0:
            self.cursor.save()

    def count_failure(self, what: str, session_id: str, error: BaseException) -> None:
        """Count a session that failed, in the log on a real run and in the report on a dry one."""
        self.report.counts["failed"] += 1
        if not self.dry_run:
            log(self.settings, f"{self.source}: {what} {session_id[:8]} failed "
                               f"({error_kind(error)}), will try again next run")
        else:
            self.report.notes_.append(f"{what} {session_id[:8]} failed ({error_kind(error)})")

    def finish(self) -> None:
        """Save the cursor, then log the counts and the report's first notes, on a real run only."""
        if not self.dry_run:
            self.cursor.save()
            log(self.settings, f"{self.source}: {self.report.summary()}")
            for line in self.report.notes_[:20]:
                log(self.settings, f"{self.source}: {line}")
