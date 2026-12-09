"""What a trusted client may read from the vault, and the two tools that read it directly.

The rules are the index's own (index/chunking.py), never a copy, so what an agent can read can't
drift from what's indexed:
- the path rules, `chunking.off_limits()`: everything on EXCLUDED_PATHS (the inbox `0 Inbox/`, all
  of `4 Archive/` with `chats-excluded/` in it, the profile diary, the long view and
  `rejected.md`), plus any dot folder or dot file (`.obsidian-win/`, `.trash/`);
- the frontmatter rules, `chunking.skip_reason()`: an `excluded` key, a `type` containing `diary`
  (`profile-diary`, `[[diary]]`, any key case), frontmatter that won't parse (also with odd fences),
  or a file that isn't UTF-8. Nobody can tell what an unreadable note says, so it's refused.

A path is checked twice: as asked (with trailing dots and spaces taken off each part, as Windows
does), and as it really is once every link, junction, short name and case difference is resolved.
Only `.md` files inside the vault with a single hard link are served. Every refusal gives the
client the same message, so a refusal never says whether a note exists; the reason goes to the
call log. The vault is only read.
"""
from __future__ import annotations

import time
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from common import notes
from index import chunking
from index.models import trim_tokens

# The most text one read_note call returns, in the chunker's token estimate (a CJK character is
# about one token, other text about 3.5 characters a token). Claude Code warns on a tool result over
# 10,000 tokens and cuts one over 25,000 (MAX_MCP_OUTPUT_TOKENS), so a page stays under both even
# for Chinese or Korean. `start` pages through the rest.
PAGE_TOKENS = 8_000

REFUSED = ("no note an agent can read at that path (it's missing, outside the vault, not a .md "
           "note, or off limits)")


class Refused(Exception):
    """Signal a path or note the gateway won't serve.

    str() is the one message the client sees, the same for every refusal, so a refusal never says
    whether a note exists. `reason` says why, for the call log only.
    """

    def __init__(self, reason: str):
        """Keep the reason for the call log and give the client the one fixed message."""
        super().__init__(REFUSED)
        self.reason = reason


def _clean_path(path: str) -> str:
    """Return the path as asked, in forward slashes, with trailing dots and spaces off each part.

    Windows ignores those, so the rules have to check the name Windows really opens. Anything
    empty, absolute, with a `:`, a NUL or a `..` in it is refused.
    """
    raw = str(path if isinstance(path, str) else "").strip().replace("\\", "/")
    if not raw:
        raise Refused("empty path")
    # A `:` means a drive letter, a URL or an NTFS stream (`x.md::$DATA`), never a note path.
    if "\x00" in raw or ":" in raw:
        raise Refused("a `:` or NUL in the path")
    if raw.startswith("/") or PureWindowsPath(raw).drive or PureWindowsPath(raw).is_absolute() \
            or PurePosixPath(raw).is_absolute():
        raise Refused("an absolute path")
    parts = []
    for part in raw.split("/"):
        if part == "..":
            raise Refused("`..` in the path")
        # Windows ignores trailing dots and spaces, so the rules have to ignore them too.
        part = part.rstrip(" .")
        if part:
            parts.append(part)
    if not parts:
        raise Refused("empty path")
    return "/".join(parts)


def resolve(vault: Path, path: str) -> tuple[Path, str]:
    """Return the real file and its vault-relative path in forward slashes, or raise Refused.

    The path is checked as asked and again once every link and case difference is resolved, so
    another name for an off-limits note is refused too. The second check is the index's own
    (chunking.real_note_path, the one note_files uses), so what's served and what's indexed can't
    drift apart.
    """
    raw = _clean_path(path)
    if chunking.off_limits(raw):
        raise Refused("off limits as asked")
    try:
        root = Path(vault).resolve(strict=True)
    except (OSError, RuntimeError):
        raise Refused("no such file") from None
    try:
        real, note_path = chunking.real_note_path(root, root / raw)
    except chunking.PathRefused as refusal:
        raise Refused(str(refusal)) from None
    if real.suffix.lower() != ".md" or not real.is_file():
        raise Refused("not a .md file")
    try:
        # A second hard link could give the same note another name inside an excluded folder.
        if real.stat().st_nlink > 1:
            raise Refused("more than one hard link")
    except OSError:
        raise Refused("can't stat it") from None
    return real, note_path


def load(vault: Path, path: str) -> tuple[str, str, dict]:
    """Return the vault-relative path, text and frontmatter of a note an agent may read.

    Any other note raises Refused, and the frontmatter rules run on the same bytes that are
    returned. Anything that goes wrong on the way raises Refused too, with the same message, never
    an error of another kind.
    """
    try:
        real, note_path = resolve(vault, path)
        raw_bytes = real.read_bytes()
        text = chunking.decode(raw_bytes)
        reason = chunking.skip_reason(text)
        if reason:
            raise Refused(f"frontmatter rule: {reason}")
        frontmatter, _ = notes.parse_lenient(text)
        return note_path, text, frontmatter
    except Refused:
        raise
    except Exception as error:   # noqa: BLE001  RecursionError, OSError, anything: refused
        raise Refused(f"failed: {type(error).__name__}") from None


def readable(vault: Path, note_path: str) -> bool:
    """Say whether read_note would serve this vault-relative path."""
    try:
        load(vault, note_path)
        return True
    except Refused:
        return False


def read_note(vault: Path, path: str, start: int = 0, page_tokens: int = PAGE_TOKENS) -> dict:
    """Return one page of a readable note, starting at character `start`.

    A page holds at most PAGE_TOKENS, so a long note comes back in pieces, and `more` says when
    there's another page starting at `end`.
    """
    note_path, text, frontmatter = load(vault, path)
    start = max(0, int(start))
    page_tokens = max(1, min(int(page_tokens), PAGE_TOKENS))
    page = trim_tokens(text[start:start + page_tokens * 4], page_tokens)
    # A page before the end of the note holds at least one character, so paging never stalls.
    if not page and start < len(text):
        page = text[start]
    end = start + len(page)
    return {"path": note_path,
            "title": str(frontmatter.get("title") or frontmatter.get("name")
                         or PurePosixPath(note_path).stem),
            "chars": len(text), "start": start, "end": end, "more": end < len(text), "text": page}


@dataclass
class Recent:
    """Hold the details of one note the recent tool lists.

    The fields leave as JSON through asdict, so callers see their names.
    """

    path: str
    title: str
    kind: str          # chat | memory
    source: str
    date: str
    modified: str      # local time, to the second


def recent(vault: Path, days: float = 2, limit: int = 20) -> list[Recent]:
    """List the chats and memory notes changed in the last `days`, newest first.

    The candidates come from chunking.note_files(), which has already applied the path rules, and
    each one goes through load() before it counts.
    """
    vault = Path(vault)
    cutoff = time.time() - float(days) * 86400
    found = []
    for path, kind in chunking.note_files(vault):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime >= cutoff:
            found.append((mtime, path, kind))
    # Notes with the same change time sort by path, so the order never depends on the folder walk.
    found.sort(key=lambda entry: (-entry[0], entry[1].as_posix()))
    recent_notes: list[Recent] = []
    for mtime, path, kind in found:
        if len(recent_notes) >= limit:
            break
        try:
            note_path, _, frontmatter = load(vault, path.relative_to(vault).as_posix())
        except Refused:
            continue
        if kind == "chat":
            title = str(frontmatter.get("title") or path.stem)
            source = str(frontmatter.get("source") or "chat")
            date = str(frontmatter.get("updated") or frontmatter.get("created") or "")
        else:
            title = str(frontmatter.get("name") or frontmatter.get("title") or path.stem)
            source = chunking.memory_source(note_path)
            date = str(frontmatter.get("date") or frontmatter.get("updated") or "")
        recent_notes.append(Recent(note_path, title, kind, source, date,
                                   datetime.fromtimestamp(mtime).isoformat(timespec="seconds")))
    return recent_notes
