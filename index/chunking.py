"""Vault notes -> chunks for the index.

- **Chat notes** (`3 Resources/chats/`): one chunk per turn, the user's prompt plus the answer, with
  the answer cleaned (source lists and link URLs dropped). A turn longer than MAX_TOKENS is cut into
  windows of WINDOW_TOKENS that overlap by OVERLAP_TOKENS, and every window after the first repeats
  the start of the user's prompt so it still says what was asked.
- **Memory notes** (`1 Projects/<P>/memory/`, everything in `2 Areas/`, so the profile and people
  notes too): one chunk per note, windowed the same way if one ever runs long.
- Every chunk starts with `[<source> | <date> | <title>]`, the free version of contextual retrieval.
  A chat's source is named by who answered (pick_answer_name), so an agent session says "Copilot"
  or "Codex" instead of its folder's raw key.

Skipped: everything on EXCLUDED_PATHS (the inbox, the archive, the profile diary, the long view
and rejected claims), notes with an `excluded` key or a `type` containing a word on EXCLUDED_TYPES
(excluded_meta), notes whose frontmatter won't parse or that aren't UTF-8, and files whose names
start with a dot. Token counts are estimates (a CJK or Hangul character is about one token, other
text about 3.5 characters a token), good enough to keep each chunk well inside the server's
context.
"""
from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from capture.chatnote import AGENT_NAMES, SOURCE_NAMES
from common import notes, turns

MAX_TOKENS = 1000          # A turn up to this size stays one chunk.
WINDOW_TOKENS = 800        # Longer turns are cut into windows this big,
OVERLAP_TOKENS = 100       # that overlap by this much.
PROMPT_HEAD_TOKENS = 150   # Each later window repeats this much of the prompt.

CHATS_DIR = notes.CHATS_DIR
MEMORY_GLOBS = ("1 Projects/*/memory/**/*.md", "2 Areas/**/*.md")

# Never indexed: agents never load the diary or the long view, rejected claims must never come
# back, and the inbox holds unreviewed agent output and digests. A path ending in "/" is a folder,
# anything else is one file. Matching ignores case. A note already in the index that matches is
# removed on the next build.
EXCLUDED_PATHS = (
    "0 Inbox/",
    "4 Archive/",
    "2 Areas/Profile/diary/",
    "2 Areas/Profile/Long view.md",
    "2 Areas/Profile/rejected.md",
)
# A `type:` containing one of these is never indexed (excluded_meta).
EXCLUDED_TYPES = ("diary",)


def excluded_path(note_path: str) -> bool:
    """Say whether a vault path is on EXCLUDED_PATHS, ignoring case."""
    note_path = note_path.lower()
    for excluded in EXCLUDED_PATHS:
        excluded = excluded.lower()
        if note_path == excluded or (excluded.endswith("/") and note_path.startswith(excluded)):
            return True
    return False


def hidden_path(note_path: str) -> bool:
    """Say whether any part of the path starts with a dot, like `.trash/` or `.draft.md`."""
    return any(part.startswith(".") for part in Path(note_path).parts)


def off_limits(note_path: str) -> bool:
    """Say whether a path is off limits: on EXCLUDED_PATHS, or hidden.

    The path rules live in this one place. note_files() and the gateway (gateway/access.py) both
    use it, so what agents can read never drifts from what's indexed.
    """
    return excluded_path(note_path) or hidden_path(note_path)


FLAT_MAX_DEPTH = 20     # Nesting deeper than this in one value is refused as unreadable,
FLAT_MAX_ITEMS = 1000   # and so are a note's `type` values with more items than this in all.
VALUE_MAX_ITEMS = 50_000   # The same for the rest of a note's frontmatter, far above a real note.


def _flat(value, limit: int = FLAT_MAX_ITEMS) -> list:
    """Return every scalar in one frontmatter value, with lists and mappings flattened."""
    return _flat_all([value], limit)


def _flat_all(values: list, limit: int) -> list:
    """Return every scalar in several frontmatter values, under one cap for all of them.

    It raises ValueError past FLAT_MAX_DEPTH levels in one value or `limit` items in all, lists and
    mappings counted, so an alias bomb can't hang the rules, whether it is made of empty lists or
    spread over thousands of keys (2,000 keys on one 44,445 item tree took 37 s under a cap for
    each key, 2026-11-22).
    """
    scalars: list = []
    waiting = [(value, 0) for value in values]
    visited = 0
    while waiting:
        item, depth = waiting.pop()
        visited += 1
        if depth > FLAT_MAX_DEPTH:
            raise ValueError("frontmatter value nested too deep")
        if isinstance(item, dict):
            for key, inner in item.items():
                waiting += [(key, depth + 1), (inner, depth + 1)]
        elif isinstance(item, (list, tuple, set)):
            waiting += [(inner, depth + 1) for inner in item]
        else:
            scalars.append(item)
        # Everything still waiting gets visited, so the total is known before it's walked.
        if visited + len(waiting) > limit:
            raise ValueError("frontmatter value too big")
    return scalars


def excluded_meta(meta: dict) -> bool:
    """Say whether a note's frontmatter keeps it out of the index.

    Keys are compared without case, and every key that folds to the same name counts (`Type` and
    `type` both). A note is excluded when:
    - an `excluded` key is there at all, whatever its value (a chat moved out);
    - any `type` (or `types`) value contains a word on EXCLUDED_TYPES once `[[ ]]` link brackets
      are stripped and lists flattened: `diary`, `profile-diary`, `"[[diary]]"`, `[Diary]` all
      count.

    It raises ValueError for a value _flat_all() refuses, and skip_reason() treats that as
    unreadable. Every value is walked under a cap (_flat_all), whatever its key, because the
    callers str() the title and the other fields afterwards: the `type` values get FLAT_MAX_ITEMS
    in all, and the rest of the note gets VALUE_MAX_ITEMS, far above a real note's long lists.
    """
    if not isinstance(meta, dict):
        return False
    type_values: list = []
    other_values: list = []
    for key, value in meta.items():
        name = str(key).strip().lower()
        if name == "excluded":
            return True
        if name in ("type", "types"):
            type_values.append(value)
        else:
            other_values.append(value)
    _flat_all(other_values, VALUE_MAX_ITEMS)
    kinds = _flat_all(type_values, FLAT_MAX_ITEMS)
    words = [str(kind).replace("[", "").replace("]", "").strip().lower()
             for kind in kinds if kind is not None]
    return any(excluded_type in word for word in words for excluded_type in EXCLUDED_TYPES)


# Bump CHUNKER_VERSION whenever a change here alters chunk text (2: claude-code and codex chunks
# open with the agent's name instead of the raw source): the next build then re-chunks every
# note (vectors of chunks whose text came out the same are reused). rules_id() covers the
# exclusion lists and the folders scanned: when it changes, the next build re-reads every note's
# frontmatter, so a note indexed before a rule existed is removed even if the file never changed.
# Bump RULES_VERSION when how the lists are applied changes (2: type matched as a substring,
# keys without case, any `excluded` key, lenient frontmatter, files that aren't UTF-8 refused;
# 3: duplicate keys, an ambiguous `...` closer and frontmatter the strict parser refuses are all
# unreadable, every key that folds to `type` counts, and runaway values are refused;
# 4: runaway values are refused under every key, with lists and mappings counted and a far higher
# cap, for the whole note, outside `type`; and a note whose real path leaves the vault or is off
# limits is dropped).
CHUNKER_VERSION = "2"
RULES_VERSION = "4"


def rules_id() -> str:
    """Return a short hash of the exclusion lists, the folders scanned and RULES_VERSION.

    A build that finds a different one re-reads every note's frontmatter (see CHUNKER_VERSION).
    """
    blob = repr((sorted(EXCLUDED_PATHS), sorted(EXCLUDED_TYPES), sorted(MEMORY_GLOBS),
                 str(CHATS_DIR), RULES_VERSION))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def decode(data: bytes) -> str | None:
    """Return a note's bytes as text, or None when they aren't valid UTF-8.

    The rules can't read a file that isn't UTF-8 (a UTF-16 file, say), so it never passes them.
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def skip_reason(text: str | None) -> str | None:
    """Return why a note's text keeps it out of the index and away from agents, or None.

    The reason is "excluded" or "unreadable", and a text of None (a file that wasn't valid UTF-8,
    from decode()) is unreadable. It never raises. Both readings must work: what the strict parser
    (the one notes are written with) refuses stays refused, and the lenient one sees frontmatter
    the strict one would miss. Either reading being excluded excludes.
    """
    if text is None:
        return "unreadable"
    try:
        strict, _ = notes.parse(text)
        lenient, _ = notes.parse_lenient(text)
        return "excluded" if excluded_meta(strict) or excluded_meta(lenient) else None
    except Exception:            # RecursionError and MemoryError included: refused, never a crash
        return "unreadable"

CJK_RX = re.compile(r"[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-䶿一-鿿가-힯豈-﫿]")
LINK_RX = re.compile(r"!?\[([^\]]*)\]\((?:[^)\s]+)\)")
BARE_URL_RX = re.compile(r"https?://\S{60,}")


@dataclass
class Chunk:
    """Hold one chunk: the text that gets embedded and searched, and the note it came from."""

    path: str                  # vault-relative, forward slashes
    kind: str                  # chat | memory
    source: str                # chatgpt, google-ai-mode, claude, memory, profile, people...
    title: str
    date: str                  # YYYY-MM-DD
    turn: int | None           # chat turn number, None for a memory note
    part: int                  # window number within the turn, from 0
    text: str                  # what's embedded and searched: prefix plus content
    visibility: str = "private"

    @property
    def text_hash(self) -> str:
        """Return a short sha256 of the text, which lets an unchanged chunk keep its vector."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:24]


@dataclass
class NoteChunks:
    """Hold one note's chunks, with the fields its row in the notes table gets."""

    path: str
    kind: str
    title: str
    date: str
    source: str
    visibility: str
    chunks: list[Chunk] = field(default_factory=list)


def est_tokens(text: str) -> int:
    """Estimate a text's tokens: one per CJK character, and one per 3.5 characters of the rest."""
    cjk = len(CJK_RX.findall(text))
    return cjk + int((len(text) - cjk) / 3.5) + 1


def has_cjk(text: str) -> bool:
    """Say whether the text has any Chinese, Japanese or Korean in it."""
    return bool(CJK_RX.search(text))


# --- finding the notes ----------------------------------------------------------------------

class PathRefused(Exception):
    """Say why a file's real path is refused: missing, outside the vault, or off limits."""


def real_note_path(vault_root: Path, note_file: Path) -> tuple[Path, str]:
    """Return a file's real path and its real vault-relative path, or raise PathRefused.

    A junction, a symlink or a short name can make a path under `2 Areas/` lead into `0 Inbox/`
    or out of the vault altogether, and the globs follow them.
    `vault_root` is the vault already resolved, so a vault that is itself reached through a link
    isn't mistaken for an escape. `Path.resolve` does the work because `os.path.isjunction` needs
    Python 3.12 and the floor is 3.11.
    """
    try:
        real = Path(note_file).resolve(strict=True)
    except (OSError, RuntimeError):
        raise PathRefused("no such file") from None
    try:
        note_path = real.relative_to(vault_root).as_posix()
    except ValueError:
        raise PathRefused("leads outside the vault") from None
    if off_limits(note_path):
        raise PathRefused("off limits once resolved")
    return real, note_path


def real_path_allowed(vault_root: Path, note_file: Path) -> bool:
    """Say whether a file's real path is inside the vault and not off limits."""
    try:
        real_note_path(vault_root, note_file)
    except PathRefused:
        return False
    return True


def note_files(vault: Path) -> list[tuple[Path, str]]:
    """List (file, kind) for every note the index covers, sorted by path.

    Off-limits paths are left out twice over: as the path is spelled, and as it really is once
    every link is resolved. The files come back as found, so `file.relative_to(vault)` still works.
    """
    vault = Path(vault)
    try:
        vault_root = vault.resolve(strict=True)
    except (OSError, RuntimeError):
        return []
    found: dict[Path, str] = {}
    chats = vault / CHATS_DIR
    if chats.is_dir():
        for note_file in chats.rglob("*.md"):
            found[note_file] = "chat"
    for pattern in MEMORY_GLOBS:
        for note_file in vault.glob(pattern):
            found.setdefault(note_file, "memory")
    kept = []
    for note_file, kind in found.items():
        if not note_file.is_file() or off_limits(note_file.relative_to(vault).as_posix()):
            continue
        if real_path_allowed(vault_root, note_file):
            kept.append((note_file, kind))
    return sorted(kept, key=lambda note: note[0].as_posix())


# --- cleaning and windowing -----------------------------------------------------------------

def clean_answer(text: str) -> str:
    """Drop the `#### Sources` lists, keep link labels without their URLs, squeeze blank lines."""
    text = re.split(r"^#{2,6} Sources\s*$", text, maxsplit=1, flags=re.M)[0]
    text = LINK_RX.sub(lambda match: match.group(1), text)
    text = BARE_URL_RX.sub("[link]", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pieces(text: str, budget: int) -> list[str]:
    """Split text into lines, and lines into words or character runs, each under `budget` tokens."""
    pieces: list[str] = []
    for line in text.split("\n"):
        line = line + "\n"
        if est_tokens(line) <= budget:
            pieces.append(line)
            continue
        for word in re.split(r"(?<=\s)", line):
            if est_tokens(word) <= budget:
                pieces.append(word)
                continue
            # A run with no spaces (Chinese, or a long URL or blob): small pieces, so windows can
            # still overlap inside it.
            small = max(1, min(budget, 50))
            step = small if has_cjk(word) else int(small * 3.5)
            pieces += [word[position:position + step] for position in range(0, len(word), step)]
    return pieces


def windows(text: str, size: int = WINDOW_TOKENS, overlap: int = OVERLAP_TOKENS) -> list[str]:
    """Cut text into greedy windows of whole lines (or words), each up to `size` tokens.

    Each window repeats the last `overlap` tokens of the one before.
    """
    pieces = _pieces(text, size)
    cost = [est_tokens(piece) for piece in pieces]
    window_texts, start = [], 0
    while start < len(pieces):
        end, total = start, 0
        while end < len(pieces) and (end == start or total + cost[end] <= size):
            total += cost[end]
            end += 1
        window_texts.append("".join(pieces[start:end]).strip())
        if end >= len(pieces):
            break
        back, kept = end, 0
        while back - 1 > start and kept + cost[back - 1] <= overlap:
            back -= 1
            kept += cost[back]
        start = back
    return [window for window in window_texts if window]


def _head(text: str, tokens: int) -> str:
    """Return the start of a text, about `tokens` long, with " ..." on the end when it was cut."""
    if est_tokens(text) <= tokens:
        return text.strip()
    return windows(text, tokens, 0)[0].strip() + " ..."


# --- chat notes -----------------------------------------------------------------------------

def split_turns(body: str, message_count=None) -> list[tuple[int, str | None, str]]:
    """Return (turn number, date or None, the turn's text without its heading) for each turn.

    The turns come from common.turns.parse_turns, so a turn heading inside a code block doesn't
    start a turn.
    """
    return [(turn.number, turn.date, turn.text[len(turn.heading):])
            for turn in turns.parse_turns(body, message_count).turns]


def split_turn(text: str, source: str) -> tuple[str, str]:
    """Return (the user's prompt, the answer) from one turn's text.

    Every `>` line of the prompt (the quoted bit of an answer) is left out, since it's the model's
    words. common.turns finds the answer heading, and `source` stays for callers.
    """
    you, answer, _ = turns.split_turn(text)
    return you, answer


# Only the SpecStory source holds more than one agent, so only its notes are named by their own
# `agent:` key (capture/chatnote.py AGENT_NAMES).
NAMED_BY_AGENT = ("claude-code",)


def pick_answer_name(source: str, meta: dict) -> str:
    """Return the name a chat's chunks give whoever answered, like "ChatGPT" or "Copilot".

    One name for each source would call every SpecStory session "Claude Code", Copilot and Codex
    CLI ones included, so a note from a source on NAMED_BY_AGENT is named by its `agent:` key.
    A key or a source with no name on the lists keeps its raw spelling, as every source did before.
    """
    agent = str(meta.get("agent") or "").strip()
    if source in NAMED_BY_AGENT and agent:
        return AGENT_NAMES.get(agent, agent)
    return SOURCE_NAMES.get(source, source)


@dataclass
class _ChatNote:
    """Hold what every chunk of one chat note carries: its path, title, source and visibility.

    `who` is the name the chunks give whoever answered, from pick_answer_name().
    """

    note_path: str
    title: str
    source: str
    visibility: str
    who: str


def _turn_chunks(chat: _ChatNote, turn_number: int | None, date: str, prompt: str,
                 answer: str) -> list[Chunk]:
    """Return one turn's chunks, cut into windows when the turn runs past MAX_TOKENS.

    Every chunk starts with a `[who | date | title]` prefix, and every window after the first
    repeats the start of the user's prompt, so it still says what was asked.
    """
    prefix = f"[{chat.who} | {date} | {chat.title}]"
    body = f"You: {prompt}\n\n{chat.who}: {answer}" if prompt or answer else ""
    if not body:
        return []
    if est_tokens(body) <= MAX_TOKENS:
        parts = [f"{prefix}\n{body}"]
    else:
        body_windows = windows(body)
        head = f"You: {_head(prompt, PROMPT_HEAD_TOKENS)}" if prompt else ""
        parts = [f"{prefix}\n{body_windows[0]}"] + [
            f"{prefix}\n{head}\n[...]\n{window}" if head else f"{prefix}\n{window}"
            for window in body_windows[1:]]
    return [Chunk(chat.note_path, "chat", chat.source, chat.title, date, turn_number, part,
                  chunk_text, chat.visibility)
            for part, chunk_text in enumerate(parts)]


def chat_chunks(note_path: str, meta: dict, body: str) -> list[Chunk]:
    """Return a chat note's chunks, turn by turn, with each answer cleaned first.

    A chat with no turn headings is indexed whole, in windows.
    """
    source = str(meta.get("source") or "chat")
    chat = _ChatNote(note_path, str(meta.get("title") or Path(note_path).stem), source,
                     str(meta.get("visibility") or "private"), pick_answer_name(source, meta))
    fallback = str(meta.get("created") or meta.get("updated") or "")
    chat_turns = turns.parse_turns(body, meta.get("message_count")).turns
    if not chat_turns:
        return _turn_chunks(chat, None, fallback, "", clean_answer(body))
    chunks: list[Chunk] = []
    for turn in chat_turns:
        chunks += _turn_chunks(chat, turn.number, turn.date or fallback, turn.you,
                               clean_answer(turn.answer))
    return chunks


# --- memory notes ---------------------------------------------------------------------------

def memory_source(note_path: str) -> str:
    """Return the source a memory note's chunks name, from the folder the note sits in."""
    parts = note_path.split("/")
    if note_path.startswith("2 Areas/Profile/"):
        return "profile"
    if note_path.startswith("2 Areas/People/"):
        return "people"
    if len(parts) > 2 and parts[0] == "1 Projects":
        return f"memory: {parts[1]}"
    if len(parts) > 2 and parts[0] == "2 Areas":
        return f"area: {parts[1]}"
    return "memory"


def memory_chunks(note_path: str, meta: dict, body: str, file_date: str) -> list[Chunk]:
    """Return a memory note's chunks: its description and body, in windows when it runs long."""
    title = str(meta.get("name") or meta.get("title") or Path(note_path).stem)
    date = str(meta.get("date") or meta.get("updated") or meta.get("created") or file_date)
    source = memory_source(note_path)
    visibility = str(meta.get("visibility") or "private")
    desc = str(meta.get("description") or "").strip()
    content = (desc + "\n\n" if desc else "") + clean_answer(body)
    prefix = f"[{source} | {date} | {title}]"
    parts = [content] if est_tokens(content) <= MAX_TOKENS else windows(content)
    return [Chunk(note_path, "memory", source, title, date, None, part, f"{prefix}\n{part_text}",
                  visibility)
            for part, part_text in enumerate(parts) if part_text.strip()]


# --- one note -------------------------------------------------------------------------------

def note_chunks(vault: Path, path: Path, kind: str, text: str | None = None) -> NoteChunks | None:
    """Return the chunks for one note, or None when the note is skipped.

    A note is skipped when skip_reason() keeps it out (`excluded:` set, or frontmatter that won't
    parse).
    """
    note_path = path.relative_to(vault).as_posix()
    if text is None:
        text = path.read_text(encoding="utf-8", errors="replace")
    if skip_reason(text):
        return None
    try:
        meta, body = notes.parse(text)
    except Exception:
        return None
    file_date = datetime.date.fromtimestamp(path.stat().st_mtime).isoformat()
    if kind == "chat":
        chunks = chat_chunks(note_path, meta, body)
        title = str(meta.get("title") or path.stem)
        date = str(meta.get("created") or meta.get("updated") or file_date)
        source = str(meta.get("source") or "chat")
    else:
        chunks = memory_chunks(note_path, meta, body, file_date)
        title = str(meta.get("name") or meta.get("title") or path.stem)
        date = str(meta.get("date") or file_date)
        source = memory_source(note_path)
    return NoteChunks(note_path, kind, title, date, source,
                      str(meta.get("visibility") or "private"), chunks)
