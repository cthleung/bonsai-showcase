"""One captured chat -> one vault note (docs/note-format.md) plus its raw JSON under BONSAI_STATE.

    chat = Chat(source="chatgpt", chat_id="...", title="...", url="...", created="2026-11-10",
                updated="2026-11-12", turns=[Turn(prompt="...", answer="...", date="2026-11-10")],
                capture="chatgpt-export")
    path, wrote = write_chat(settings, chat, raw_obj)

Rules this follows:
- The file name is fixed by chat_id: an existing note is found with notes.find_chat_note and kept,
  even if the chat was renamed. A file at the new note's path that find_chat_note didn't confirm
  (frontmatter that won't parse, or another chat's id) is never written over: NoteConflict.
- A note is rewritten only when `updated` or `message_count` changed. `captured` changes on every
  run, so without this check every hourly run would rewrite every note and the sync client would
  upload them all again.
- visibility is set here, never by a model: `private` for a new note. On a rewrite, the note's own
  `visibility`, `project` and `tags` are kept, so an edit the user made by hand survives.
- The raw JSON is scrubbed and goes to BONSAI_STATE/raw/<source>/<chat_id>.json; `raw:` holds that
  path relative to BONSAI_STATE (the state folder differs between the PC and the Mac).
- A chat moved out of the vault (to `4 Archive/chats-excluded/`) is never written again: its id is
  on the capture skip list (common/capture_skip.py), or its note sits in `4 Archive/chats-excluded/`
  or has `excluded:` set. The skip list lives in BONSAI_STATE, which differs per computer, so the
  note check covers the other computer. A kept chat's `sorted:` date and the `written_by:` line the
  user sets by hand survive a rewrite.
"""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from common import capture_skip, notes
from common.scrub import scrub_obj

# Codex is here for the index, which labels each chunk with its source's name
# (index/chunking.py). Their notes get their answer heading from capture/sessionnote.py.
SOURCE_NAMES = {"google-ai-mode": "AI Mode", "chatgpt": "ChatGPT", "claude": "Claude",
                "codex": "Codex"}
# The claude-code source holds every agent SpecStory records, Copilot and Codex CLI included, so the
# index names its chunks by the note's `agent:` key instead, with the answer heading that
# capture/claude_code.py KINDS gives the agent. That's why claude-code isn't in SOURCE_NAMES.
AGENT_NAMES = {"claude-code": "Claude Code", "copilot": "Copilot", "copilot-cli": "Copilot CLI",
               "codex-cli": "Codex"}
INTROS = {
    "google-ai-mode": ("Google AI Mode chat, captured automatically. The answers are Google's "
                       "text, kept as written."),
    "chatgpt": ("ChatGPT chat, captured automatically. The answers are ChatGPT's text, kept as "
                "written."),
    "claude": ("Claude chat, captured automatically. The answers are Claude's text, kept as "
               "written."),
}
DEFAULT_VISIBILITY = "private"


@dataclass
class Turn:
    """Hold one prompt and its answer, the day it was asked and the sources the answer cited."""

    prompt: str
    answer: str
    date: str | None = None                 # "YYYY-MM-DD"
    quote: str | None = None                # the bit of an answer the user quoted back, if any
    sources: list[dict] = field(default_factory=list)   # [{"url": ..., "title": ...}]


@dataclass
class Chat:
    """Hold one captured chat: what its note's frontmatter says, plus its turns."""

    source: str
    chat_id: str
    title: str
    url: str
    created: str
    updated: str
    turns: list[Turn]
    # How it was captured: chatgpt-export, specstory or codex-rollout.
    capture: str
    model: str = "unknown"
    project: str | None = None              # e.g. "[[Food]]"
    # ChatGPT marks a chat archived there, and the note's `archived:` key is written only when true.
    archived: bool = False


_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def raw_rel_path(source: str, chat_id: str) -> str:
    """Return `raw/<source>/<chat_id>.json`, with the id cleaned to [A-Za-z0-9_-].

    common/notes.py cleans ids for file names the same way (full length here), so an id like `../x`
    or `a:b` can't leave the raw folder.
    """
    return f"raw/{source}/{_ID_CHARS.sub('', str(chat_id)) or 'noid'}.json"


# --- markdown -------------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})(\s)", re.M)
_FENCE = re.compile(r"^\s*(```|~~~)")


def push_headings(text: str, top: int = 4) -> str:
    """Shift the answer's headings so its biggest one is `top` (####), keeping their order.

    The note's turns use `##` and `###`, so an answer's headings go under them. Lines inside code
    fences are left alone.
    """
    lines = text.split("\n")
    fenced, levels = False, []
    for line in lines:
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced and (match := _HEADING.match(line)):
            levels.append(len(match.group(1)))
    if not levels or min(levels) >= top:
        return text
    shift = top - min(levels)
    shifted, fenced = [], False
    for line in lines:
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced and (match := _HEADING.match(line)):
            line = "#" * min(6, len(match.group(1)) + shift) + line[len(match.group(1)):]
        shifted.append(line)
    return "\n".join(shifted)


# The characters a reader or a model can take for the end of a line: `\r\n` and a lone `\r`, which
# a text-mode read turns into a line break, and the ones str.splitlines() also cuts on (vertical
# tab, form feed, the file, group and record separators, NEL, U+2028 and U+2029).
_OTHER_BREAK_CHARS = "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
_LINE_BREAK_CHARS = "\r\n" + _OTHER_BREAK_CHARS
_LINE_BREAK = re.compile(f"\r\n|\r|[{_OTHER_BREAK_CHARS}](?=[ \t]*#)")
_FENCE_MARKS = re.compile(r"`+|~+")


def normalize_line_breaks(text: str) -> str:
    """Return the text with `\\r\\n` and `\\r` made `\\n`, and other line breaks too before a `#`.

    A text-mode read turns a lone `\\r` into a line break, so one in captured text can start a
    `## 2. You` line the writers never saw. A model may read the other characters in
    `_LINE_BREAK_CHARS` as line breaks too, so one followed by `#` (after any spaces and tabs)
    becomes `\\n`. Anywhere else it stays as written, because it can be part of pasted code or data.
    """
    return _LINE_BREAK.sub("\n", text)


def fold_to_one_line(text: str) -> str:
    """Return the text on one line, with every run of line breaks folded into one space.

    A title, a source's label and a source's address sit on one line of the note with no heading
    push after them, so a line break kept there would put a heading at the start of a line. The
    text is also stripped, which takes off every kind of space at its ends.
    """
    breaks = _LINE_BREAK_CHARS
    return re.sub(f"[ \t]*[{breaks}][{breaks}\t ]*", " ", text).strip()


def close_open_fence(text: str) -> str:
    """Return the text, with a closing fence line added when it ends inside a code fence.

    The turn reader in common/turns.py carries a fence from a prompt into the answer after it, but
    push_headings starts every answer outside a fence. A fake heading in that answer would look
    fenced to the writer and real to the reader. The closing line repeats the opening line's marks.
    """
    opener = None
    for line in text.split("\n"):
        if _FENCE.match(line):
            opener = None if opener else line.lstrip()
    if opener is None:
        return text
    return f"{text}\n{_FENCE_MARKS.match(opener).group(0)}"


def render_body(chat: Chat) -> str:
    """Return the note's markdown body: the title, an intro line, then each turn and its sources."""
    who = SOURCE_NAMES.get(chat.source, chat.source)
    intro = INTROS.get(chat.source, f"{who} chat, captured automatically.")
    markdown = [f"# {fold_to_one_line(chat.title)}", "", intro, ""]
    for number, turn in enumerate(chat.turns, 1):
        markdown += [f"## {number}. You ({turn.date or chat.updated})", ""]
        if turn.quote:
            quote_lines = normalize_line_breaks(turn.quote).split("\n")
            markdown += [f"> {line}" if line else ">" for line in quote_lines] + [""]
        if turn.prompt:
            markdown += [close_open_fence(normalize_line_breaks(turn.prompt).strip()), ""]
        answer = push_headings(normalize_line_breaks(turn.answer).strip())
        markdown += [f"### {who}", "", answer or "(no answer text)", ""]
        if turn.sources:
            markdown += ["#### Sources", ""]
            for source in turn.sources:
                address = fold_to_one_line(str(source["url"]))
                title = fold_to_one_line(source.get("title") or "")
                label = title.replace("[", "(").replace("]", ")") or address
                markdown.append(f"- [{label}]({address})")
            markdown.append("")
    return "\n".join(markdown).rstrip() + "\n"


def build_meta(chat: Chat, captured: str, existing: dict | None = None) -> dict:
    """Return the note's frontmatter, keeping an old note's visibility, project, tags and sorted."""
    existing = existing or {}
    meta = {
        "title": chat.title,
        "source": chat.source,
        "chat_id": chat.chat_id,
        "url": chat.url,
        "created": chat.created,
        "updated": chat.updated,
        "captured": captured,
        "model": chat.model or "unknown",
    }
    project = existing.get("project") or chat.project
    if project:
        meta["project"] = project
    if chat.archived:
        meta["archived"] = True
    meta.update({
        "message_count": len(chat.turns),
        "capture": chat.capture,
        "raw": raw_rel_path(chat.source, chat.chat_id),
        "visibility": existing.get("visibility") or DEFAULT_VISIBILITY,
        "tags": existing.get("tags") or ["chat"],
    })
    if existing.get("sorted"):   # the date the user checked the chat; a rewrite keeps it
        meta["sorted"] = existing["sorted"]
    if existing.get("written_by"):   # the user's ruling on who wrote the chat (dream/collect.py)
        meta["written_by"] = existing["written_by"]
    return meta


def needs_rewrite(existing: dict, chat: Chat) -> bool:
    """Say whether the chat's update day, turn count or archived mark differs from its note's."""
    return (str(existing.get("updated")) != chat.updated
            or str(existing.get("message_count")) != str(len(chat.turns))
            or bool(existing.get("archived")) != chat.archived)


class NoteConflict(RuntimeError):
    """Report a file that sits where this chat's note would go and isn't confirmed as its note.

    Its frontmatter won't parse, or its chat_id is another chat's. Capture never writes over it,
    and the caller counts a failed try for the chat.
    """


def write_chat(settings, chat: Chat, raw_obj, today: str | None = None,
               force: bool = False) -> tuple[Path, bool]:
    """Write the chat's note, or leave it alone, and return its path and whether it was written.

    force=True rewrites an unchanged note too, to bring an older note into the current shape. A
    chat that was sorted out (on the skip list, or its note archived or marked `excluded:`) is left
    alone, force or not. When a file sits at the new note's path and find_chat_note didn't confirm
    it as this chat's note, it raises NoteConflict and writes nothing, not even the raw JSON.
    """
    captured = today or datetime.date.today().isoformat()
    path = notes.find_chat_note(settings.vault, chat.source, chat.chat_id)
    if capture_skip.skipped(settings.state, chat.source, chat.chat_id):
        return (path or notes.chat_note_path(settings.vault, chat.source, chat.created, chat.title,
                                             chat.chat_id), False)
    existing: dict = {}
    if path:
        existing, _ = notes.read_note(path)
        if notes.is_excluded(settings.vault, path, existing):
            return path, False
        if not force and not needs_rewrite(existing, chat):
            return path, False
    else:
        path = notes.chat_note_path(settings.vault, chat.source, chat.created, chat.title,
                                    chat.chat_id)
        if path.exists():
            raise NoteConflict("a file that isn't this chat's note is already at the note's path")
    raw_path = Path(settings.state) / raw_rel_path(chat.source, chat.chat_id)
    notes.write_text_atomic(raw_path, json.dumps(scrub_obj(raw_obj), ensure_ascii=False, indent=1))
    notes.write_note(path, build_meta(chat, captured, existing), render_body(chat))
    return path, True
