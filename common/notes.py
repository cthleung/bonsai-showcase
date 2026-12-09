"""Read and write vault notes: YAML frontmatter + markdown body, written safely for a synced folder.

    from common import notes
    meta, body = notes.read_note(path)
    notes.write_note(path, meta, body)           # scrubs keys, writes a temp file, then renames it
    name = notes.chat_note_name("2026-11-10", "best ramen in sapporo", "AbCdEfGh1234567")
    existing = notes.find_chat_note(vault, "chatgpt", "AbCdEfGh1234567")

Dates: frontmatter dates are read and written as plain "YYYY-MM-DD" strings, never datetime.date,
so `meta["updated"] > cursor` compares strings and a date round-trips unchanged. Pass dates in as
strings too (date.isoformat()); a date object is converted on write.

Quoting is left to YAML: `project: "[[Food]]"` comes back quoted (bare [[Food]] would be a list),
`tags: [chat]` stays a flow list, plain titles come out unquoted. Key order is kept as given.

write_note skips the write when the file already holds the same text, so a sync client doesn't
re-sync unchanged notes. It returns True when it wrote.
"""
from __future__ import annotations

import datetime
import os
import re
import time
from pathlib import Path

import yaml

from common.scrub import scrub_obj, scrub_text

CHATS_DIR = Path("3 Resources") / "chats"
# Chats moved out as a person's or as junk.
EXCLUDED_DIR = Path("4 Archive") / "chats-excluded"


# --- YAML that keeps dates as strings -------------------------------------------------------

def _without_timestamps(cls):
    """Take YAML's timestamp reading off a loader or dumper class, so dates stay strings."""
    cls.yaml_implicit_resolvers = {
        first_char: [(tag, pattern) for tag, pattern in resolvers
                     if tag != "tag:yaml.org,2002:timestamp"]
        for first_char, resolvers in cls.yaml_implicit_resolvers.copy().items()
    }
    return cls


@_without_timestamps
class _Loader(yaml.SafeLoader):
    """Load frontmatter with dates kept as strings."""


@_without_timestamps
class _Dumper(yaml.SafeDumper):
    """Dump frontmatter with dates kept as strings."""


def _date_repr(dumper, value):
    """Write a date or a datetime as a plain ISO string."""
    return dumper.represent_scalar("tag:yaml.org,2002:str", value.isoformat())


def _list_repr(dumper, value):
    """Write a list of plain values inline (`tags: [chat]`), and anything nested in block style."""
    flat = all(not isinstance(item, (list, dict)) for item in value)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=flat)


_Dumper.add_representer(datetime.date, _date_repr)
_Dumper.add_representer(datetime.datetime, _date_repr)
_Dumper.add_representer(list, _list_repr)


def dump_frontmatter(meta: dict) -> str:
    """Dump frontmatter as a block-style mapping, one `key: value` line per field.

    One line per field is what lets `grep "^visibility: private"` find a note.
    """
    if not meta:
        return ""
    return yaml.dump(meta, Dumper=_Dumper, sort_keys=False, allow_unicode=True,
                     default_flow_style=False, width=10_000)


def parse(text: str) -> tuple[dict, str]:
    """Split a note's text into its frontmatter dict and its body.

    A note without frontmatter gives ({}, text), and frontmatter that isn't a mapping raises
    ValueError.
    """
    text = text.lstrip("﻿").replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return {}, text
    end = re.search(r"^---[ \t]*$", text[4:], re.M)
    if not end:
        return {}, text
    meta = yaml.load(text[4:4 + end.start()], Loader=_Loader) or {}
    if not isinstance(meta, dict):
        raise ValueError("frontmatter is not a mapping")
    body = text[4 + end.end():]
    return meta, body[1:] if body.startswith("\n") else body


@_without_timestamps
class _RulesLoader(yaml.SafeLoader):
    """Load frontmatter for the off-limits rules, refusing a key that appears twice in a mapping.

    Which of the two counts would be a guess (`type: diary` then `type: note`).
    """

    def construct_mapping(self, node, deep=False):
        """Build a mapping as SafeLoader does, after checking its keys.

        A key that appears twice, or that's a list or a mapping, raises ConstructorError.
        """
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=True)
                if isinstance(key, (list, dict)):
                    # The parent class refuses an unhashable key anyway, so refuse it here, before
                    # anything walks it: repr() of a key that was a YAML alias bomb built a string
                    # of every element.
                    raise yaml.constructor.ConstructorError(
                        None, None, "found a list or a mapping used as a key", key_node.start_mark)
                marker = ("k", key)
                if marker in seen:
                    raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}",
                                                            key_node.start_mark)
                seen.add(marker)
        return super().construct_mapping(node, deep=deep)


def parse_lenient(text: str) -> tuple[dict, str]:
    """Split a note like parse() does, for deciding what's off limits rather than for writing.

    It also sees frontmatter whose fences carry trailing spaces or that sits after blank lines. It
    raises, so the caller refuses the note as unreadable, wherever the reading would be a guess:

    - an opening fence with no closing one;
    - a `...` closing line with a `---` line anywhere after it, since which of the two ends the
      frontmatter is ambiguous (`...` alone is the YAML end marker and is accepted);
    - a key that appears twice in one mapping;
    - frontmatter that isn't a mapping.
    """
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines) or lines[start].rstrip() != "---":
        return {}, "\n".join(lines)
    for end in range(start + 1, len(lines)):
        closer = lines[end].rstrip()
        if closer in ("---", "..."):
            if closer == "..." and any(line.rstrip() == "---" for line in lines[end + 1:]):
                raise ValueError("frontmatter ends with `...` and a `---` line follows: ambiguous")
            meta = yaml.load("\n".join(lines[start + 1:end]), Loader=_RulesLoader) or {}
            if not isinstance(meta, dict):
                raise ValueError("frontmatter is not a mapping")
            return meta, "\n".join(lines[end + 1:])
    raise ValueError("frontmatter has no closing fence")


def render(meta: dict, body: str) -> str:
    """Return a note's full text from its frontmatter and body.

    A body that has text always ends in a newline, and an empty body stays empty.
    """
    body = body if body.endswith("\n") or not body else body + "\n"
    if not meta:
        return body
    return f"---\n{dump_frontmatter(meta)}---\n{body}"


def read_note(path: Path | str) -> tuple[dict, str]:
    """Read a note file into its frontmatter dict and its body."""
    return parse(Path(path).read_text(encoding="utf-8"))


# --- safe writes ----------------------------------------------------------------------------

def replace_with_retry(source: Path, target: Path, retries: int = 5, delay: float = 0.2) -> None:
    """Move a file onto its target name, trying again while a sync client holds it.

    A sync client locks a file for a moment while it syncs it, and Windows answers a move in that
    moment with PermissionError. The last try lets that error out.
    """
    for attempt in range(retries):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def write_text_atomic(path: Path | str, text: str, retries: int = 5, delay: float = 0.2) -> None:
    """Write text to a temp file beside the target, then move it into place.

    That way a sync client never syncs a partly written file. The move is tried a few times, since
    a sync client briefly locks files it's syncing, and the temp file is deleted when the last try
    fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        replace_with_retry(tmp, path, retries, delay)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise


def write_note(path: Path | str, meta: dict, body: str, scrub_keys: bool = True) -> bool:
    """Write a note, with keys scrubbed from its frontmatter and body unless scrub_keys is False.

    It returns False and leaves the file alone when the file already holds this exact text, so
    A sync client doesn't sync an unchanged note again.
    """
    if scrub_keys:
        meta, body = scrub_obj(meta), scrub_text(body)
    text = render(meta, body)
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8").replace("\r\n", "\n") == text:
        return False
    write_text_atomic(path, text)
    return True


# --- file names -----------------------------------------------------------------------------

# What Windows forbids in a file name, what breaks Obsidian links, and every character
# str.splitlines() breaks a line on.
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f\x85  #^\[\]]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{number}" for number in range(1, 10)),
             *(f"LPT{number}" for number in range(1, 10))}
_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_SOURCE_RX = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_DATE_RX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_reserved(name: str) -> bool:
    """Return True for a Windows device name (con, nul, com1 ...), with or without an extension."""
    return name.split(".")[0].strip().upper() in _RESERVED


def is_safe_part(part: str) -> bool:
    """Return True when part works as one file or folder name on Windows, macOS and in Obsidian.

    That means it isn't empty, `.` or `..`, has no control characters and none of
    `<>:"/\\|?*#^[]`, has no space at either end and no dot at the end, and isn't a Windows
    reserved name.
    """
    return (bool(part) and part not in (".", "..") and not _BAD_CHARS.search(part)
            and part == part.strip(" ") and not part.endswith(".") and not is_reserved(part))


def safe_filename(name: str, max_len: int = 100) -> str:
    """Make a title safe to use in a file name on Windows, macOS and in Obsidian links.

    No extension is added, and it never returns an empty string.
    """
    name = _BAD_CHARS.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip()
    if len(name) > max_len:
        name = name[:max_len].rsplit(" ", 1)[0] if " " in name[:max_len] else name[:max_len]
    name = name.rstrip(" .")
    if not name:
        name = "untitled"
    if is_reserved(name):
        name = f"_{name}"
    return name


def chat_id8(chat_id: str) -> str:
    """Return the id part of a chat file name, which is never empty.

    It's the first 8 characters of chat_id once anything but letters, digits, `_` and `-` is
    dropped.
    """
    return _ID_CHARS.sub("", str(chat_id))[:8] or "noid"


def chat_note_name(created: str, title: str, chat_id: str) -> str:
    """Return a chat note's file name, `<YYYY-MM-DD> <title> (<id8>).md`.

    The brackets are round because Obsidian ends a `[[...]]` link at the first `]]`, so a name
    ending in `]` can't be linked. The title is scrubbed first: write_note scrubs the body and
    frontmatter, but nothing scrubs a path, so a key pasted into a chat title would otherwise end
    up in the vault as a file name.
    """
    if not _DATE_RX.fullmatch(str(created)):
        raise ValueError(f"created must be YYYY-MM-DD, got {created!r}")
    return f"{created} {safe_filename(scrub_text(str(title)), 80)} ({chat_id8(chat_id)}).md"


def _check_source(source: str) -> None:
    """Raise ValueError unless source is a chat source name like `claude-code`."""
    if not _SOURCE_RX.fullmatch(str(source)):
        raise ValueError(f"bad chat source {source!r}")


def chat_note_path(vault: Path, source: str, created: str, title: str, chat_id: str) -> Path:
    """Return where a new chat note goes.

    Use find_chat_note first, since a chat's file name stays put once it's written.
    """
    _check_source(source)
    return Path(vault) / CHATS_DIR / source / created[:4] / chat_note_name(created, title, chat_id)


def find_chat_note(vault: Path, source: str, chat_id: str) -> Path | None:
    """Find the existing note for a chat by its ` (<id8>).md` suffix, confirmed by chat_id.

    It also finds a note still named the old way (` [<id first 8>].md`), so a chat captured before
    the 2026-11-18 rename never gets a second note. A chat moved out to
    `4 Archive/chats-excluded/<label>/` is found there too, confirmed by source as well since that
    folder has no source level, so capture never writes a second copy of it. It returns None when
    there's no note.
    """
    _check_source(source)
    suffixes = (f"({chat_id8(chat_id)}).md", f"[{str(chat_id)[:8]}].md")
    roots = [(Path(vault) / CHATS_DIR / source, False), (Path(vault) / EXCLUDED_DIR, True)]
    for root, archived in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*/*.md")):
            if not path.name.endswith(suffixes):
                continue
            if _is_note_of_chat(path, chat_id, source if archived else None):
                return path
    return None


def _is_note_of_chat(path: Path, chat_id: str, archived_source: str | None) -> bool:
    """Return True when the note's frontmatter names this chat, and its source too when given.

    An unreadable note is never the one. The source is only checked for a note moved out to
    `4 Archive/chats-excluded/`, which has no source folder level.
    """
    try:
        meta, _ = read_note(path)
    except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
        return False
    if str(meta.get("chat_id")) != str(chat_id):
        return False
    return archived_source is None or str(meta.get("source")) == archived_source


def is_excluded(vault: Path, path: Path, meta: dict | None = None) -> bool:
    """Return True for a chat that was moved out.

    That's a chat under `4 Archive/chats-excluded/`, or one whose frontmatter has `excluded:` set.
    """
    try:
        Path(path).resolve().relative_to((Path(vault) / EXCLUDED_DIR).resolve())
        return True
    except ValueError:
        pass
    return bool((meta or {}).get("excluded"))
