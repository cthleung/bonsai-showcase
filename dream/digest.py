"""Write the morning digest, `0 Inbox/digest <YYYY-MM-DD>.md`, with one box per proposal.

The format is in docs/note-format.md:

    - [ ] add | 1 Projects/Bonsai/memory/night-job.md | the user set it | source: [[<note>]] ^p01
        > The night job runs at 02:00 on the PC.

The `^p01` at the end is an Obsidian block id, which Obsidian hides. The sidecar,
`<vault state>/proposals/<date>.json`, is what gets applied, and it stores each box line exactly as
written (`line`). apply.py counts a tick only when one line of the digest equals that stored line
except for the box character, so a line smuggled in elsewhere can't tick anything. A proposal whose
box line would hold a line break or other control character is held, never shown as a box.
The quoted text under each box shows the user what gets written.

check_text() is the plain grep for the vault's writing bans. Grep can't tell a metaphor from a
literal use, so the banned words are banned outright. What a run adds to the digest is checked
before it's written.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from common.notes import read_note, write_note
from common.scrub import scrub_text
from dream.quotes import strip_quoted

DIGEST_DIR = "0 Inbox"
ORDER = ("add", "profile", "merge", "move", "flag")
HEADINGS = {"add": "New notes", "profile": "Profile facts", "merge": "Additions to notes you have",
            "move": "Moves", "flag": "Contradictions to look at"}

BANS = [
    ("dash", re.compile("[" + chr(0x2014) + chr(0x2013) + "]")),   # The em and en dash.
    ("banned word", re.compile(r"\bhal(f|ves)\b", re.I)),
    ("banned word", re.compile(r"\bweigh", re.I)),
    ("banned word", re.compile(r"\bgravit", re.I)),
    ("banned word", re.compile(r"\bstructural", re.I)),
    ("banned word", re.compile(r"\bload[- ]?bearing", re.I)),
    ("banned word", re.compile(r"\bscaffold", re.I)),
    ("banned word", re.compile(r"\bframeworks?\b", re.I)),
    ("banned word", re.compile(r"\barchitectur", re.I)),
    ("relative date", re.compile(r"\b(yesterday|today|tonight|tomorrow|last night|(last|next|this) "
                                 r"(week|month|year))\b", re.I)),
    ("hedging", re.compile(r"\b(maybe|perhaps|probably|possibly|might|likely|seems?|seemingly|"
                           r"apparently|i think|i guess|sort of|kind of)\b", re.I)),
]
_LINK_RX = re.compile(r"\[\[[^\n]*?\]\]+")
_ITEM_RX = re.compile(r"^\s*- (\[.\] )?\w+ \| ")
_MOVES_RX = re.compile(r"(Moves to ).*$")


def wikilink(stem: str) -> str:
    """Return the link to a note by its file stem.

    Every link dream writes is built here, so a change to the link form is one line. Chat names end
    in ` (<id8>)` (docs/note-format.md).
    """
    return f"[[{stem}]]"


def check_text(text: str) -> list[str]:
    """Return a line like 'hedging: "maybe"' for each ban the text breaks, or [] when it's clean."""
    hits = []
    for label, pattern in BANS:
        for match in pattern.finditer(text):
            hits.append(f'{label}: "{match.group(0)}"')
    return hits


def check_digest(text: str, quoted=()) -> list[str]:
    """Run check_text over the digest's own words.

    Note names are left out (links, the target column of any item line, the folder after "Moves
    to"), since those are names, not prose. So are `quoted` spans in quote marks: quotes the night
    job checked against the user's own words (dream/quotes.py).
    """
    text = strip_quoted(text, quoted)
    lines = []
    for line in text.splitlines():
        if _ITEM_RX.match(line):
            parts = line.split(" | ")
            line = " | ".join([parts[0]]
                              + [part for part in parts[2:] if not part.startswith("source:")])
        line = _MOVES_RX.sub(lambda match: match.group(1), line)
        lines.append(_LINK_RX.sub("", line))
    return check_text("\n".join(lines))


# --- paths and the sidecar ------------------------------------------------------------------

def digest_rel(day: str) -> str:
    """Return the path of a day's digest note inside the vault."""
    return f"{DIGEST_DIR}/digest {day}.md"


def sidecar_path(vault_state_dir: Path, day: str) -> Path:
    """Return the path of a day's sidecar, the JSON file that holds the digest's proposals."""
    return Path(vault_state_dir) / "proposals" / f"{day}.json"


def pending_keys(vault_state_dir: Path) -> set[tuple[str, str]]:
    """Return (action, target) for every proposal not yet applied in any sidecar.

    A night then doesn't propose the same thing twice while the user hasn't got to it.
    """
    from dream.guards import load_json
    keys = set()
    folder = Path(vault_state_dir) / "proposals"
    if not folder.is_dir():
        return keys
    for sidecar in folder.glob("*.json"):
        for proposal in load_json(sidecar, {}).get("proposals", []):
            if not proposal.get("applied") and not proposal.get("undone"):
                keys.add((proposal["action"], proposal["target"]))
    return keys


# --- rendering ------------------------------------------------------------------------------

def _quote(text: str, indent: str = "    ") -> str:
    """Return the text as indented quote lines, the way it sits under a box."""
    return "".join(f"{indent}> {line}".rstrip() + "\n"
                   for line in str(text).strip().splitlines() or [""])


# Every character str.splitlines() breaks a line on, plus the other control characters.
CONTROL_RX = re.compile("[" + "".join(re.escape(chr(code))
                                      for code in [*range(32), 0x7f, 0x85, 0x2028, 0x2029]) + "]")


def printable(text: str) -> str:
    """Return the text with control characters shown as `?`, for lines that only report."""
    return CONTROL_RX.sub("?", str(text))


def box_line(proposal: dict) -> str:
    """Return the unticked box line for a proposal, with no line break at the end."""
    links = ", ".join(wikilink(link) for link in proposal["links"])
    return (f"- [ ] {proposal['action']} | {proposal['target']} | {proposal['reason']} | "
            f"source: {links} ^{proposal['id']}")


def render_item(proposal: dict) -> str:
    """Return a proposal's box line and the quoted text under it that shows what gets written."""
    text = box_line(proposal) + "\n"
    action = proposal["action"]
    if action in ("add", "profile"):
        text += _quote(f"{proposal['description']} "
                       f"({proposal['type']}, {proposal['date']}, {proposal['visibility']})")
        text += _quote(proposal["text"])
    elif action == "merge":
        text += _quote(f"Adds to the note:\n{proposal['text']}")
    elif action == "move":
        text += _quote(f"Moves to {proposal['move_to']}")
    elif action == "flag":
        text += _quote(f"{proposal['text']}\nTicking this changes nothing. It marks it as seen.")
    return text


MISMATCH_INTRO = ("These boxes are ticked, but their line changed after the digest wrote it, "
                  "so nothing was applied. To apply one, put its line back the way it was "
                  "(no indent, the same words and links) and leave the tick.\n\n")


def render_section(proposals: list[dict], held: list[dict], read: list[dict], stats: str,
                   mismatched: list[tuple[str, str]] = ()) -> str:
    """Return the body of one run.

    That's the ticks that didn't count, the stats, the proposals by action, the held items and what
    was read.
    """
    parts = []
    if mismatched:
        parts.append("## Ticks that didn't count\n\n" + MISMATCH_INTRO)
        parts += [f"- ticked but the line doesn't match: {printable(pid)} "
                f"in {wikilink('digest ' + printable(day))}\n"
                for day, pid in mismatched]
        parts.append("\n")
    parts.append(stats.strip() + "\n")
    for action in ORDER:
        items = [proposal for proposal in proposals if proposal["action"] == action]
        if items:
            parts.append(f"\n## {HEADINGS[action]}\n\n")
            parts += [render_item(proposal) for proposal in items]
    if held:
        parts.append("\n## Held back for wording\n\n"
                   "These broke the writing rules twice, so they aren't up for a tick. "
                   "Their text is kept in the sidecar under BONSAI_STATE.\n\n")
        for proposal in held:
            labels = sorted({hit.split(":")[0] for hit in proposal.get("held", [])})
            parts.append(f"- {printable(proposal['action'])} | {printable(proposal['target'])} | "
                       f"broke: {', '.join(labels)} ({proposal['id']})\n")
    if read:
        parts.append("\n## Read\n\n")
        for entry in read:
            turns = (f" (turns {entry['turns'][0]} to {entry['turns'][1]})"
                     if entry.get("turns") else "")
            parts.append(f"- {wikilink(printable(entry['link']))}{turns}\n")
    return "".join(parts)


INTRO = ("Tick a box to approve it. The next night run applies ticked boxes, or run "
         "`python -m dream.apply` on the PC. It snapshots the vault first, "
         "so `python -m dream.apply --undo` puts things back. "
         "The quoted text under a box is what gets written; "
         "to change the words, tick it and edit the note after.\n")


def _number_and_screen(proposals: list[dict], held: list[dict], number: int) -> None:
    """Give each proposal its id, counting on from `number`, and hold the ones that break the rules.

    A banned word in a name costs one proposal, not the night, so it moves from `proposals` to
    `held`, in place.
    """
    for proposal in proposals + held:
        number += 1
        proposal["id"] = f"p{number:02d}"
    for proposal in list(proposals):
        line = box_line(proposal)
        hits = (["control character"] if CONTROL_RX.search(line)
                else check_digest(render_item(proposal), proposal.get("quoted")))
        proposal["line"] = scrub_text(line)   # This is what write_note will leave in the file.
        if hits:
            proposal.pop("line")
            proposal["held"] = hits
            proposals.remove(proposal)
            held.append(proposal)


@dataclass
class DigestRun:
    """Hold what one run adds to a day's digest: its proposals, held items, reads and stats line.

    `mismatched` is (day, id) for ticked boxes whose line doesn't match, listed at the top of this
    run. The proposals and held lists belong to the caller: write gives each an id and moves the
    ones that break the writing rules from `proposals` to `held`, in place.
    """

    day: str
    run_time: str
    proposals: list[dict]
    held: list[dict]
    read: list[dict]
    stats: str
    mismatched: list[tuple[str, str]] = ()


def write(vault: Path, vault_state_dir: Path, run: DigestRun,
          dry_run: bool = False) -> tuple[Path | None, str]:
    """Give each proposal its id, save the sidecar, and write the digest note or add to it.

    It returns the digest's path (None for a dry run) and the text written. It raises ValueError
    when the words this run adds break the writing rules.
    """
    from dream.guards import load_json, save_json
    day, proposals, held = run.day, run.proposals, run.held
    side = sidecar_path(vault_state_dir, day)
    data = load_json(side, {"day": day, "proposals": [], "held": []})
    _number_and_screen(proposals, held, len(data["proposals"]) + len(data["held"]))
    section = render_section(proposals, held, run.read, run.stats, run.mismatched)
    path = Path(vault) / digest_rel(day)
    if path.exists():
        meta, body = read_note(path)
        new = f"# Run at {run.run_time}\n\n" + section
        body = body.rstrip() + "\n\n" + new
    else:
        meta = {"title": f"digest {day}", "date": day, "visibility": "private", "tags": ["digest"]}
        new = body = f"# Digest {day}\n\n{INTRO}\n" + section
    # Only what this run adds is checked, against this run's quotes: earlier sections were checked
    # when they were written, a copy run's sidecar doesn't hold the real run's quotes, and a word
    # the user typed into the digest by hand is theirs to keep.
    quoted = [quote for proposal in proposals for quote in proposal.get("quoted") or ()]
    hits = check_digest(new, quoted)
    if hits:
        raise ValueError(f"the digest breaks the writing rules: {hits}")
    if dry_run:
        return None, body
    data["proposals"] += proposals
    data["held"] += held
    save_json(side, data)
    write_note(path, meta, body)
    return path, body
