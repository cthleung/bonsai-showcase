"""Say whether a text holds a web link, so the daily update can drop what a model wrote with one.

A link counts when it has a scheme (`https://`, `ftp://`, `discord://`), starts with `www.`, is an
IP address with a path, is a markdown link, or is written in one of the usual disguises: `hxxp`,
a dot written as `[.]` or `(dot)`, a colon written as `[:]`, and full-width or invisible characters
inside it. A bare domain like `claude.ai` or `logger.info` isn't a link, because a developer's day
is full of such names and a filter that dropped them would silence the update most mornings.
"""
from __future__ import annotations

import re
import unicodedata

# Characters that cost nothing to read but break a pattern: the soft hyphen, a combining grapheme
# joiner, the Mongolian vowel separator, zero-width spaces and joiners, direction marks, the word
# joiner and invisible math operators, the Hangul fillers, the byte order mark and the tag block.
INVISIBLE = dict.fromkeys(map(ord,
    "\u00ad\u034f\u115f\u1160\u180e\u200b\u200c"
    "\u200d\u200e\u200f\u2060\u2061\u3164\ufeff"))
INVISIBLE.update(dict.fromkeys(range(0xE0000, 0xE0080)))
BRACKETED_DOT = re.compile(
    r"\s*(?:\[\s*(?:\.|dot)\s*\]|\(\s*(?:\.|dot)\s*\)|\{\s*(?:\.|dot)\s*\})\s*", re.IGNORECASE)
BRACKETED_COLON = re.compile(r"[\[({]\s*:\s*[\])}]")

LINK_PATTERNS = (
    re.compile(r"://"),
    re.compile(r"\bhxxps?\b", re.IGNORECASE),
    re.compile(r"\bwww\.\w", re.IGNORECASE),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?/"),
    re.compile(r"\[[^\]]*\]\([^)]*\)"),
)


def undisguise(text: str) -> str:
    """Return the text with its link disguises undone, so a single set of patterns can read it."""
    # The translate comes after normalizing, because normalizing turns some invisible letters into
    # others (U+FFA0 and U+3164 into U+1160), and the table lists the result.
    plain = unicodedata.normalize("NFKC", text).translate(INVISIBLE)
    plain = plain.replace("\u3002", ".")
    return BRACKETED_COLON.sub(":", BRACKETED_DOT.sub(".", plain))


def holds_link(text: str) -> bool:
    """Say whether the text holds a web link, written plainly or disguised."""
    plain = undisguise(text)
    return any(pattern.search(plain) for pattern in LINK_PATTERNS)
