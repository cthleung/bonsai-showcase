"""Rebuild `Index.md` at the vault root, one line per note, short enough to load into every session.

    python -m vault.index            # write Index.md
    python -m vault.index --print    # print it instead

Left out, so the file stays short: chat notes (one count line per source instead), templates,
`4 Archive/` (one count line), dot folders, and Index.md itself. Chats sorted out of the vault
(`excluded:` set, or anywhere under `4 Archive/chats-excluded/`) aren't counted at all. Each line is
`- [[<path>|<title>]] - <description>`, where the description is the note's `description`
field, else its project or task status, else nothing. Anything with an `@` is put in backticks,
because Claude Code reads a bare `@path` in an imported file as another import.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from common import config, notes
from vault.templates import TEMPLATES_DIR

INDEX = "Index.md"
CHATS = ("3 Resources", "chats")
ARCHIVE = "4 Archive"
EXCLUDED = tuple(notes.EXCLUDED_DIR.parts)
MAX_LINES = 150          # Claude Code warns when a memory file passes 200 lines.
DESC_LEN = 110
ORDER = ["North Star.md", "0 Inbox", "1 Projects", "2 Areas", "3 Resources", "Tasks"]


def _top_rank(note_path: Path) -> tuple[int, str]:
    """Return the sort key of the note's top folder, so the sections follow ORDER."""
    top = note_path.parts[0]
    return (ORDER.index(top) if top in ORDER else len(ORDER), top)


def _clean(text: str) -> str:
    """Return the text on one line, cut to DESC_LEN, with anything holding an `@` in backticks.

    Claude Code reads a bare `@path` in an imported file as another import.
    """
    text = re.sub(r"\s+", " ", str(text)).strip().replace("`", "'")
    if len(text) > DESC_LEN:
        text = text[:DESC_LEN].rsplit(" ", 1)[0] + " ..."
    return re.sub(r"(\S*@\S*)", r"`\1`", text)


def _describe(meta: dict) -> str:
    """Return the note's index description: its `description`, else its project or task status."""
    if meta.get("description"):
        return _clean(meta["description"])
    if "project" in (meta.get("tags") or []) and meta.get("status"):
        return _clean(f"project, {meta['status']}")
    if "task" in (meta.get("tags") or []) and meta.get("status"):
        return _clean(f"task, {meta['status']}")
    return ""


def _skip(note_path: Path) -> bool:
    """Say whether the note is one of those the module docstring leaves out of the list."""
    return (any(part.startswith(".") for part in note_path.parts)
            or note_path.parts[0] == TEMPLATES_DIR
            or note_path.parts[:2] == CHATS
            or note_path.parts[0] == ARCHIVE
            or note_path.as_posix() == INDEX)


def _excluded(path: Path) -> bool:
    """Say whether the chat note's frontmatter has `excluded:` set."""
    try:
        meta, _ = notes.read_note(path)
    except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
        return False
    return bool(meta.get("excluded"))


@dataclass
class _Tally:
    """Hold what one pass over the vault found: the listed lines, and the counts for the rest.

    `rows` pairs each listed note's path inside the vault with its line, and `chats` counts chat
    notes by source.
    """

    rows: list[tuple[Path, str]] = field(default_factory=list)
    chats: Counter = field(default_factory=Counter)
    archived: int = 0


def _note_line(path: Path, note_path: Path) -> str:
    """Return the note's line in the list, with its title and description when it has them."""
    try:
        meta, _ = notes.read_note(path)
    except (OSError, ValueError, yaml.YAMLError):
        meta = {}
    title = _clean(meta.get("title") or meta.get("name") or path.stem).replace("|", "-")
    link = note_path.with_suffix("").as_posix()
    line = f"- [[{link}|{title}]]" if title != path.stem else f"- [[{link}]]"
    description = _describe(meta)
    return f"{line} - {description}" if description else line


def _tally_notes(vault_root: Path) -> _Tally:
    """Sort every note in the vault into a listed line, a count, or nothing."""
    tally = _Tally()
    for path in sorted(vault_root.rglob("*.md")):
        note_path = path.relative_to(vault_root)
        if note_path.parts[:2] == EXCLUDED:
            continue
        if note_path.parts[:2] == CHATS and len(note_path.parts) > 2:
            if not _excluded(path):
                tally.chats[note_path.parts[2]] += 1
            continue
        if note_path.parts[0] == ARCHIVE:
            tally.archived += 1
            continue
        if _skip(note_path):
            continue
        tally.rows.append((note_path, _note_line(path, note_path)))
    return tally


def _section_lines(rows: list[tuple[Path, str]]) -> list[str]:
    """Return the listed lines in order, under one `## ` heading per top folder."""
    rows = sorted(rows, key=lambda row: (_top_rank(row[0]), row[0].as_posix().lower()))
    lines: list[str] = []
    section = None
    for note_path, line in rows:
        top = note_path.parts[0] if len(note_path.parts) > 1 else "Root"
        if top != section:
            if section is not None:
                lines.append("")
            lines += [f"## {top}", ""]
            section = top
        lines.append(line)
    return lines


def _counts_section(tally: _Tally) -> list[str]:
    """Return the lines under `## Counts`: one for each kind of note counted instead of listed."""
    counts = []
    for source, count in sorted(tally.chats.items()):
        counts.append(f"- Chats from {source}: {count} in `3 Resources/chats/{source}/`")
    if tally.archived:
        counts.append(f"- Archived notes: {tally.archived} in `4 Archive/`")
    return counts


def build(vault_root: Path) -> str:
    """Return the text of Index.md for the vault."""
    tally = _tally_notes(Path(vault_root))
    index_lines = ["# Index", "",
                   "One line per note in this vault, rebuilt by `python -m vault.index`. "
                   "Chats, templates and the archive are counted, not listed. "
                   "The vault holds memory: images and other working files stay in their own "
                   "folders and repos, and a note names them by path.", ""]
    index_lines += _section_lines(tally.rows)
    counts = _counts_section(tally)
    if counts:
        index_lines += ["", "## Counts", "", *counts]
    return "\n".join(index_lines) + "\n"


def write(vault_root: Path) -> tuple[bool, int]:
    """Write Index.md, and return whether it changed and how many lines it has."""
    text = build(vault_root)
    lines = text.count("\n")
    changed = notes.write_note(Path(vault_root) / INDEX, {}, text)
    return changed, lines


def main(argv: list[str] | None = None) -> int:
    """Write Index.md for the vault from .env, or print it with --print."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print", action="store_true", dest="print_only")
    args = parser.parse_args(argv)
    vault_root = config.load().require().vault
    if args.print_only:
        sys.stdout.write(build(vault_root))
        return 0
    changed, lines = write(vault_root)
    outcome = "wrote" if changed else "unchanged"
    print(f"{outcome}: {INDEX} ({lines} lines)")
    if lines > MAX_LINES:
        print(f"warning: {INDEX} is over {MAX_LINES} lines; every session pays for it",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
