"""Find the user's own words, for two checks on what the model proposes.

1. Quotes are exempt from the writing rules. A span inside double quotes ("..." or the curly kind)
   is left out of the ban check when its words really appear in the user's own words in one of the
   proposal's sources. The user's own words are the "You" turns of a chat note (not the answers, and
   not the `> quote` lines where the user quoted an answer back), and the body of a note the user
   wrote (`source: author`, or no `source`). A quote found only in an AI answer, in an agent's note,
   or nowhere gets no exemption, so the model can't get a banned word through by quoting itself.

An ambiguous chat note (common.turns: its turn headings or answer headings can't be told for sure)
gives no words at all, so nothing in it can be taken for the user's.

2. Provenance. When a source is a note an agent wrote (`source: codex`, `source: agent`, anything
   but `author`) and a quote in the proposal is found in a "You" turn of a captured chat, that chat
   is added as a source, and the proposal's visibility is worked out again with it.

Matching ignores case, runs of spaces, the kind of quote mark or apostrophe, and the spacing
around a hyphen or dash (tidy() turns a dash into " - "). It matches whole words only, and a quote
needs at least MIN_EXEMPT_WORDS (2) words to be exempt, so "might" in quote marks doesn't pass just
because the user wrote "might" once.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from common.notes import CHATS_DIR, EXCLUDED_DIR, parse
from common.turns import parse_turns

OPEN_QUOTE, CLOSE_QUOTE = chr(0x201C), chr(0x201D)   # The curly double quotes.
# The curly apostrophes, the prime and the backtick.
SINGLE_MARKS = "".join(map(chr, (0x2018, 0x2019, 0x201B, 0x2032, 0x60)))
DOUBLE_MARKS = "".join(map(chr, (0x201C, 0x201D, 0x201E, 0x2033)))
DASH_MARKS = "-" + "".join(map(chr, range(0x2010, 0x2016)))   # The hyphen and the unicode dashes.
QUOTE_RX = re.compile('"([^"\\n]+)"|'
                      + OPEN_QUOTE + "([^" + OPEN_QUOTE + CLOSE_QUOTE + "\\n]+)" + CLOSE_QUOTE)
MIN_PROVENANCE_CHARS = 20     # A quote shorter than this is too common to name a chat by.
# A one-word "quote" is a scare quote, and would let any banned word the user ever used through
# ("might"), so it gets no exemption.
MIN_EXEMPT_WORDS = 2
MAX_PROVENANCE_CHATS = 3
AUTHOR_SOURCES = ("", "author")


def norm(text: str) -> str:
    """Return the text lowercased, with quote marks, dashes and spaces evened out, for matching."""
    normalized = str(text or "").lower()
    normalized = re.sub("[" + SINGLE_MARKS + "]", "'", normalized)
    normalized = re.sub("[" + DOUBLE_MARKS + "]", '"', normalized)
    normalized = re.sub(r"\s*[" + DASH_MARKS + r"]\s*", "-", normalized)
    return " ".join(normalized.split())


def found_in(quote: str, words: str) -> bool:
    """Return whether the normalized quote appears in the normalized words as whole words.

    A quote then can't match the middle of a longer word.
    """
    normalized = norm(quote)
    if not normalized:
        return False
    return re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", words) is not None


def quotes_in(text: str) -> list[str]:
    """Return the text inside each pair of double quotes on one line."""
    return [(match.group(1) or match.group(2)).strip()
            for match in QUOTE_RX.finditer(str(text or ""))]


def you_turns(body: str, message_count=None) -> str:
    """Return the user's side of a chat note: each "You" turn up to its answer, minus `>` lines.

    The turns come from common.turns.parse_turns. This reads an ambiguous chat too, and OwnWords
    leaves those out.
    """
    return "\n".join(turn.you for turn in parse_turns(body, message_count).turns)


def own_chat_words(body: str, message_count=None) -> str:
    """Return you_turns for the quote checks, or '' when the chat's turns are ambiguous.

    A quote from an ambiguous chat is then never exempt and never names it as a source.
    """
    chat = parse_turns(body, message_count)
    return "" if chat.ambiguous else "\n".join(turn.you for turn in chat.turns)


def is_chat(note_path: str) -> bool:
    """Return whether the note sits in the chats folder."""
    return note_path.startswith(CHATS_DIR.as_posix() + "/")


class OwnWords:
    """Hold the user's own words per vault note, read on first use."""

    def __init__(self, vault: Path):
        """Remember the vault, and read nothing until a note is asked for."""
        self.vault = Path(vault)
        self._notes: dict[str, tuple[str, dict]] = {}
        self._chats: list[str] | None = None

    def _load(self, note_path: str) -> tuple[str, dict]:
        """Return a note's own words, normalized, and its frontmatter, reading it the first time.

        A chat gives its "You" turns, a note the user wrote gives its body, and an agent's note
        gives nothing.
        """
        if note_path not in self._notes:
            try:
                meta, body = parse((self.vault / note_path).read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError):
                meta, body = {}, ""
            if is_chat(note_path):
                words = own_chat_words(body, meta.get("message_count"))
            elif str(meta.get("source") or "").strip().lower() in AUTHOR_SOURCES:
                words = body
            else:
                words = ""
            self._notes[note_path] = (norm(words), meta)
        return self._notes[note_path]

    def read_words(self, note_path: str) -> str:
        """Return the user's words in the note, normalized, or '' for an agent's note."""
        return self._load(note_path)[0]

    def meta(self, note_path: str) -> dict:
        """Return the note's frontmatter."""
        return self._load(note_path)[1]

    def agent_written(self, note_path: str) -> bool:
        """Return whether an agent wrote the note: it isn't a chat and its `source` isn't author."""
        return (not is_chat(note_path)
                and str(self.meta(note_path).get("source") or "").strip().lower()
                not in AUTHOR_SOURCES)

    def chats(self) -> list[str]:
        """Return every captured chat outside the excluded folder, listed on first use."""
        if self._chats is None:
            root = self.vault / CHATS_DIR
            excluded = (self.vault / EXCLUDED_DIR).as_posix() + "/"
            files = (sorted(path for path in root.rglob("*.md") if path.is_file())
                     if root.is_dir() else [])
            self._chats = [path.relative_to(self.vault).as_posix() for path in files
                           if not path.name.startswith(".")
                           and not path.as_posix().startswith(excluded)]
        return self._chats

    def chats_with(self, quote: str) -> list[str]:
        """Return up to MAX_PROVENANCE_CHATS captured chats whose "You" turns hold the quote.

        Excluded chats never count, and a quote shorter than MIN_PROVENANCE_CHARS finds none.
        """
        normalized = norm(quote)
        if len(normalized) < MIN_PROVENANCE_CHARS:
            return []
        found = []
        for note_path in self.chats():
            if self.meta(note_path).get("excluded"):
                continue
            if found_in(normalized, self.read_words(note_path)):
                found.append(note_path)
                if len(found) >= MAX_PROVENANCE_CHATS:
                    break
        return found


def _texts(proposal: dict) -> str:
    """Return the proposal's own words: its reason, description and text."""
    return "\n".join(str(proposal.get(key, "")) for key in ("reason", "description", "text"))


def verify(proposal: dict, words: OwnWords) -> list[str]:
    """Set proposal["quoted"] to the quotes found in the user's words in its sources, return them.

    The quotes match as whole words, and a quote of fewer than MIN_EXEMPT_WORDS words never counts.
    """
    own = [words.read_words(note_path) for note_path in proposal.get("sources", [])]
    found = []
    for quote in quotes_in(_texts(proposal)):
        if len(norm(quote).split()) < MIN_EXEMPT_WORDS:
            continue
        if quote not in found and any(found_in(quote, source_words) for source_words in own):
            found.append(quote)
    proposal["quoted"] = found
    return found


def add_provenance(proposal: dict, words: OwnWords, visibility_of) -> list[str]:
    """Add the chats a quote came from when a source is an agent's note, and return them.

    `visibility_of(meta)` is collect.visibility_of. When chats are added, the visibility is worked
    out again with them in it.
    """
    if not any(words.agent_written(note_path) for note_path in proposal.get("sources", [])):
        return []
    added = []
    for quote in quotes_in(_texts(proposal)):
        if any(found_in(quote, words.read_words(note_path)) for note_path in proposal["sources"]):
            continue
        for note_path in words.chats_with(quote):
            if note_path not in proposal["sources"]:
                proposal["sources"].append(note_path)
                proposal["links"].append(Path(note_path).stem)
                added.append(note_path)
    if added:
        visibilities = ({proposal["visibility"]}
                        | {visibility_of(words.meta(note_path)) for note_path in added})
        proposal["visibility"] = visibilities.pop() if len(visibilities) == 1 else "private"
    return added


def strip_quoted(text: str, quoted) -> str:
    """Return the text with each verified quote taken out, marks and all, for the ban check."""
    allowed = {norm(quote) for quote in quoted or ()}
    if not allowed:
        return text
    return QUOTE_RX.sub(lambda match: '""' if norm(match.group(1) or match.group(2)) in allowed
                        else match.group(0), text)
