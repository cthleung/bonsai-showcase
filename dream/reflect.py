"""Replay a few months of chats into diary entries, a facts digest and a gist of questions.

This is the profile spike, with every claim checked by script and by a cold fact-checker.

    python -m dream.reflect --vault <copy> --pick 3 --out <folder> --cap-usd 4.50
    python -m dream.reflect --vault <copy> --from 2025-07 --to 2025-07 --out <folder> --cap-usd 2

Per month, in date order (replay):

1. **Pick chats.** The chats dream.filter scored as the user's and about the user
   (filter.reads_chat), best score first, up to MAX_CHATS and MAX_CALL_CHARS. A chat the filter
   marked as written by someone else is left out, and the run says how many (the user's `written_by`
   line in a note overrules the mark either way). `--pick N` takes filter.pick_months.
2. **Extract.** One `claude -p` call (propose.call: tools off, pinned model, JSON schema, a dollar
   cap) reads the user's turns in full (trimmed answers as context only), the People and Profile
   notes, the rejected list, and the facts already kept from earlier months (never their
   interpretations). It returns claims: said, told, did (facts), interpretation, contradiction or
   unknown, each with a theme and quotes `{chat, quote}`. "Today" is the month's last day.
3. **Script checks.** Each quote must appear word for word (same whitespace, quote marks and case
   folding on both sides, nothing fuzzy) in a "You" turn of the chat it names, with quoted answer
   lines left out, and be at least MIN_QUOTE_WORDS words. One bad quote drops the claim. Then:
   interpretations and contradictions need quotes from 2 or more chats; interpretations, unknowns
   and contradictions can't name a motive, feeling or trait (FEELING_RX); claims matching
   `2 Areas/Profile/rejected.md` or an excluded topic are dropped; the writing bans get one reword
   call (propose.reword) and anything still failing is held. The script sets the date (the turn the
   quote came from), the confidence (distinct chats: 2 low, 3 or 4 medium, 5+ high) and visibility.
4. **Fact-checker.** A separate cold call that sees only the claims and their quotes, the cited
   chats' "You" turns, the People and Profile notes, the rejected list and the ChatGPT memory
   exports (a second opinion only). It never sees the extractor's prompt or output beyond the
   claims. Statuses: supported, unsupported, invented, contradicted, answered. A claim with no
   verdict counts as unsupported. Only supported and answered claims are kept.

Then one gist call turns the kept interpretations, contradictions, unknowns and working rules into
3 to 5 questions; each must quote the user back with a quote the script already checked, and the
script drops leading or feelings questions. Contradictions go first.

Outputs are rendered by the script from the kept claims, never written by a model, and go only to
`--out` as new files (an existing file is never overwritten, and `2 Areas/Profile/` is refused):
one diary entry per month (five fixed headings), a facts digest (a box per
fact, sources linked), a gist, a list of claims to label, and a README with the counts and cost.

Every model call's result is cached under `<vault state>/profile/reflect/`, keyed by its prompt, so
a rerun pays only for what changed. Spend goes on the ledger line "<day> profile" (shared with
dream.filter). It exits 0 when the run finished, 1 when it failed and 2 when a guard refused it.
"""
from __future__ import annotations

import argparse
import datetime
import calendar
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import dream.filter
from common import config
from common.notes import read_note, write_note
from common.scrub import scrub_text
from common.turns import parse_turns, split_turn
from dream import collect, digest, guards, propose

EXTRACT_MODEL = propose.MODEL
CHECK_MODEL = propose.MODEL
MAX_CHATS = 25
MAX_CALL_CHARS = 100_000
MAX_TURN_CHARS = 2_500
MAX_CHAT_CHARS = 12_000
ANSWER_CONTEXT_CHARS = 200
MAX_IMPORT_CHARS = 30_000
MAX_CONTEXT_CHARS = 8_000
MIN_QUOTE_WORDS = 4
MIN_QUOTE_CJK = 6
MIN_FRAGMENT_WORDS = 3
MAX_QUESTIONS = 5
MIN_QUESTIONS = 3
EXTRACT_CALL_USD = 1.00
CHECK_CALL_USD = 1.00
GIST_CALL_USD = 0.50
REWORD_CALL_USD = 0.25
REJECTED_REL = "2 Areas/Profile/rejected.md"
IMPORTS_DIR = "3 Resources/imports"
PROFILE_REL = "2 Areas/Profile"
CONTEXT_DIRS = ("2 Areas/People", "2 Areas/Profile")

# Only these kinds are the user's own words, so only they feed headings 1 and 3 and the digest.
FACT_KINDS = ("said", "told")
KINDS = FACT_KINDS + ("did", "interpretation", "contradiction", "unknown")
MULTI_CHAT_KINDS = ("interpretation", "contradiction")
# The motive and feeling ban covers only these kinds, since a did claim can say "stress test".
FEELING_KINDS = ("interpretation", "unknown", "contradiction")
THEMES = ("work", "code", "ai", "writing", "school", "taste", "health", "money", "people", "plans",
          "life", "other")
STATUSES = ("supported", "unsupported", "invented", "contradicted", "answered")
KEEP = ("supported", "answered")
QUESTION_KINDS = ("contradiction", "working", "interesting")

HEADINGS = [
    ("said", "What you created or said"),
    ("did", "What Bonsai observed"),
    ("told", "What you explicitly told it"),
    ("interpretation", "What Bonsai inferred, with confidence"),
    ("open", "What Bonsai does not know"),
]

# Words that name a motive, feeling, trait or diagnosis. Banned in interpretations, unknowns,
# contradictions and questions: those are the user's to say,
# not Bonsai's.
FEELING_RX = re.compile(
    r"\b(feel|feels|felt|feeling|feelings|emotion\w*|afraid|fears?|fearful|anxi\w+|insecur\w+|passion\w*|"
    r"perfectionis\w*|personality|traits?|deep down|motiv\w+|proud|pride|ashamed|shame|lonely|"
    r"loneliness|"
    r"stress\w*|frustrat\w+|happy|happiness|unhappy|sad|sadness|excit\w+|worr\w+|nervous|guilt\w*|"
    r"self-esteem|identity|diagnos\w+|adhd|autis\w+|depress\w+|values|cares? about|deeply|"
    r"wants? to be seen|"
    r"struggles? with|insists?|obsess\w*|craves?|longs? for|enjoys?|loves?|hates?)\b", re.I)
# Matched on text with straight quote marks. `right?` has its own branch: a `\b` after `?` would
# need a letter next to it, so "right?" at the end of a question never matched.
LEADING_RX = re.compile(r"\b(?:don't you|do you not|isn't it|aren't you|wouldn't you|surely|"
                        r"why do you|why did you|what made you|how do you feel|how did you feel)\b"
                        r"|\bright\s*\?", re.I)
_QUOTE_SPAN_RX = re.compile(r"[\"“]([^\"“”]+)[\"”]")
# 'like this', not it's; an apostrophe between two letters stays inside ('I don't know')
_SINGLE_QUOTE_RX = re.compile(r"(?<!\w)['‘]((?:[^'‘’\n]|(?<=\w)['’](?=\w))+)['’](?!\w)")
_CJK_RX = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_ELLIPSIS_RX = re.compile(r"\.{3,}|…")
_QMAP = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"',
                       "”": '"', "„": '"', " ": " ", "‐": "-", "‑": "-"})

SYSTEM_PROMPT = propose.SYSTEM_PROMPT

EXTRACT_INSTRUCTIONS = """\
You read one month of the user's AI chats and list what they show about the user. A script checks
every quote you give against the chat, and a separate checker reads every claim, so write only what
the user's own words show. Use they/them for the user.

Evidence is the user's own words only: the "You" turns. The AI's answers are cut short and shown
only as context. They are never evidence, and nothing the AI said about the user counts. Text the
user pasted in (code, errors, someone else's writing) isn't a statement about the user. Take the
user's words at face value and literally. Jokes and hypotheticals aren't facts. A one-off question
shows a topic, not a preference. If a statement could mean two things, write it as an unknown
instead of picking one.

Kinds of claim:
- said: a fact the user stated about themself: background, history, what they use, like, own,
  plans or decided.
- told: a preference or working rule the user told the AI about how they want it (or their tools)
  to work with them.
- did: something the user plainly did in the chats: what they built, asked for, corrected or chose.
- interpretation: a pattern in what the user said or did across 2 or more different chats. Write it
  as the pattern ("asked for X in two separate chats"), never as a motive, feeling, personality
  trait, value or diagnosis. It needs quotes from 2 or more different chats. Don't put chat keys
  (C1, C2...) in the text: the quotes already say which chats.
- contradiction: two things the user said in different chats that pull different ways. Quote both.
- unknown: something the chats raise about the user but don't settle. Quote what raises it.

Rules:
- Every claim has at least one quote. A quote is the user's exact words copied from one "You" turn
  of the chat you name: at least 5 words, character for character, no changes, no [brackets], no
  ellipsis. Never quote the AI's answer.
- One idea per claim, in one short plain sentence about the user.
- No compliments and no flattery. A pattern that isn't flattering stays if the quotes show it.
- Nothing about health, identity, money trouble or relationships unless the user stated it plainly.
- Nothing about the people in the People notes. Their chats aren't the user's.
- theme: one of {themes}.
- Already noted lists facts kept from earlier months. Don't repeat one unless this month says it
  again; then copy its text exactly and add this month's quote.
- An empty list is a good answer. Most chats are lookups and show nothing about the user.

{rules}
Today is {today}.
"""

CHECK_INSTRUCTIONS = """\
You check claims about the user that were drawn from their AI chats. You report only. Never rewrite
a claim. Give every claim exactly one status:

- answered: the claim matches something in the People or Profile notes below (those are things
  the user told us themself).
- supported: the user's own words in the cited turns say this, read literally. For an
  interpretation, the cited turns really show the same pattern in each chat it names. For an
  unknown, the turns really raise the question and don't settle it. For a contradiction, the two
  quotes really pull different ways.
- unsupported: the words are real but don't say this. The claim reads more into them, generalizes
  from one remark, takes a joke or a hypothetical literally, or names a motive, feeling, value or
  personality trait.
- invented: nothing in the user's turns says anything like this, or it rests on the AI's side of the
  chat, or it's about someone else.
- contradicted: the user's turns, the People or Profile notes, or the rejected list say otherwise.

The ChatGPT memory exports are a second opinion only. They never make a claim supported, but say so
in evidence when they agree or disagree. evidence: under 25 words, what's true. source: the chat
key (C1...), a note name, or "imports". Return one verdict for every claim id (K1, K2...).

The user goes by they/them: write "they", never "he" or "she". Use they/them for anyone else whose
pronouns aren't stated.

{rules}"""

GIST_INSTRUCTIONS = """\
You write 3 to 5 questions for the user about what was noticed in their chats, so the user can
confirm or correct it in a sentence. The user can ignore any of them.

Rules for each question:
- Quote the user back: include at least one of the quotes given below, copied exactly, inside double
  quotes, and name the claim ids it's based on in based_on.
- Neutral wording. Never leading, never suggest the answer, no "don't you", "isn't it", "right?".
- Only about what the user said or did. Never about feelings, motives, personality or why.
- Answerable in one sentence.
- kind: contradiction (two of the user's statements pull different ways), working (a preference or
  working rule that would change what an agent does), or interesting. Contradictions first.
- Model them on: You said "X" (in one chat) and "Y" (in another). Did your view change, or were
  these about different things?

{rules}"""

CHECK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["verdicts"],
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "status", "evidence", "source"],
        "properties": {"id": {"type": "string"},
                       "status": {"type": "string", "enum": list(STATUSES)},
                       "evidence": {"type": "string"}, "source": {"type": "string"}}}}},
}

EXTRACT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["claims"],
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["kind", "theme", "text", "quotes"],
        "properties": {
            "kind": {"type": "string", "enum": list(KINDS)},
            "theme": {"type": "string", "enum": list(THEMES)},
            "text": {"type": "string"},
            "quotes": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["chat", "quote"],
                "properties": {"chat": {"type": "string"}, "quote": {"type": "string"}}}},
        }}}},
}

GIST_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["questions"],
    "properties": {"questions": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["kind", "based_on", "text"],
        "properties": {"kind": {"type": "string", "enum": list(QUESTION_KINDS)},
                       "based_on": {"type": "array", "items": {"type": "string"}},
                       "text": {"type": "string"}}}}},
}


class ReflectError(RuntimeError):
    """Name an error in the profile spike (nothing raises it at the moment)."""


# --- the user's turns ----------------------------------------------------------------------------

@dataclass
class Turn:
    """Hold one turn of a chat: the user's words, with the start of the answer as context."""

    number: int
    date: str
    text: str            # the user's words, quoted answer lines left out
    answer: str          # the start of the answer, context only


@dataclass
class ChatDoc:
    """Hold one chat's details and turns for the prompts and the quote check."""

    note_path: str
    stem: str
    title: str
    date: str
    source: str
    visibility: str
    score: int
    turns: list[Turn]
    key: str = ""
    # common.turns couldn't tell its turns apart for sure, so no quote from the chat passes.
    ambiguous: bool = False


def evidence_text(turn_text: str, source: str) -> tuple[str, str]:
    """Return the user's words in one `## n. You` turn, and the start of the answer.

    Every `>` line in the user's part is left out: those quote the AI's answer, so they're never
    the user's words. The answer heading is found by common.turns; `source` stays for callers.
    """
    mine, answer, _ = split_turn(turn_text)
    return mine, " ".join(answer.split())


def read_chat(body: str, message_count=None) -> tuple[list[Turn], bool]:
    """Return the chat's turns, and whether common.turns found them ambiguous."""
    chat = parse_turns(body, message_count)
    return ([Turn(turn.number, turn.date or "", turn.you, " ".join(turn.answer.split()))
             for turn in chat.turns],
            chat.ambiguous)


def read_turns(body: str, source: str, message_count=None) -> list[Turn]:
    """Return just the turns of a chat (see read_chat)."""
    return read_chat(body, message_count)[0]


def load_chat(vault: Path, note_path: str, score: int = 0) -> ChatDoc | None:
    """Read a chat note into a ChatDoc, or return None when it can't be read or has no turns."""
    try:
        meta, body = read_note(Path(vault) / note_path)
    except Exception:
        return None
    source = str(meta.get("source") or "")
    chat_turns, ambiguous = read_chat(body, meta.get("message_count"))
    if not chat_turns:
        return None
    date = str(meta.get("created") or meta.get("updated") or "")[:10]
    for turn in chat_turns:
        turn.date = turn.date or date
        # Keys are scrubbed at load, so the prompts and the quote check see the same text.
        turn.text, turn.answer = scrub_text(turn.text), scrub_text(turn.answer)
    return ChatDoc(note_path, Path(note_path).stem,
                   scrub_text(str(meta.get("title") or Path(note_path).stem)),
                   date, source, collect.visibility_of(meta), int(score), chat_turns,
                   ambiguous=ambiguous)


# --- the quote check ----------------------------------------------------------------------------

def norm(text: str) -> str:
    """Normalize text the same way on both sides of the quote check.

    That is NFKC, curly quotes made straight, no-break spaces made plain, whitespace collapsed and
    case folded. Nothing is fuzzy.
    """
    text = unicodedata.normalize("NFKC", str(text)).translate(_QMAP)
    return " ".join(text.split()).casefold()


def clean_quote(quote: str) -> str:
    """Return the quote minus its outer whitespace, outer quote marks and trailing punctuation.

    The rest is the quote as the model gave it. Taking those off keeps it a substring of what it
    quoted.
    """
    quote = str(quote or "").strip()
    quote = quote.strip("\"'“”‘’ ")
    return quote.rstrip(".,;:!? ").lstrip(" ")


def long_enough(quote: str) -> bool:
    """Return whether the quote has MIN_QUOTE_WORDS words or MIN_QUOTE_CJK CJK characters."""
    return (len(re.findall(r"\w+", quote)) >= MIN_QUOTE_WORDS
            or len(_CJK_RX.findall(quote)) >= MIN_QUOTE_CJK)


# A letter or digit that isn't CJK. CJK writing has no spaces between words, so a CJK neighbour
# counts as a word edge and `Rust写代码` matches inside `我用Rust写代码`.
_NON_CJK_WORD = r"(?!" + _CJK_RX.pattern + r")\w"


def _needs_edge(character: str) -> bool:
    """Return whether a character is a letter or digit that isn't CJK, and so needs a word edge."""
    return bool(re.match(r"\w", character)) and not _CJK_RX.match(character)


def _piece_rx(piece: str) -> re.Pattern:
    """Return a pattern for a normalized piece, with word edges where it ends on a non-CJK letter.

    A piece that starts or stops on a non-CJK letter gets a word edge there, so `like tomatoes`
    can't match inside `dislike tomatoes`.
    """
    head = r"(?<!" + _NON_CJK_WORD + r")" if _needs_edge(piece[0]) else ""
    tail = r"(?!" + _NON_CJK_WORD + r")" if _needs_edge(piece[-1]) else ""
    return re.compile(head + re.escape(piece) + tail)


def quote_pieces(quote: str) -> tuple[list[str], str]:
    """Split a quote into its normalized pieces, or return [] and why it can't be checked.

    An ellipsis splits a quote into pieces, each MIN_FRAGMENT_WORDS words or more.
    """
    cleaned = clean_quote(quote)
    if not cleaned:
        return [], "empty quote"
    if not long_enough(_ELLIPSIS_RX.sub(" ", cleaned)):
        return [], "quote too short"
    pieces = [piece.strip() for piece in _ELLIPSIS_RX.split(cleaned)]
    pieces = [piece for piece in pieces if piece]
    if len(pieces) > 1 and any(len(re.findall(r"\w+", piece)) < MIN_FRAGMENT_WORDS
                               and len(_CJK_RX.findall(piece)) < MIN_QUOTE_CJK for piece in pieces):
        return [], "quote piece too short around an ellipsis"
    return [norm(piece) for piece in pieces], ""


def pieces_in(pieces: list[str], hay: str) -> bool:
    """Return whether every piece is in `hay` (normalized), in order, each with word edges.

    It is the one matcher behind the quote check, the question check and the writing-ban exemption.
    """
    pos = 0
    for piece in pieces:
        if not piece:
            return False
        match = _piece_rx(piece).search(hay, pos)
        if not match:
            return False
        pos = match.end()
    return bool(pieces)


def find_quote(quote: str, chat: ChatDoc) -> tuple[Turn | None, str]:
    """Return the turn the quote is in, or None and why it isn't.

    An ellipsis splits the quote into pieces that must all be in the same turn, in order, each
    MIN_FRAGMENT_WORDS words or more. A chat whose turns can't be told apart for sure
    (common/turns.py) gives no quotes at all.
    """
    if chat.ambiguous:
        return None, "that chat's turns can't be told apart for sure"
    wanted, why = quote_pieces(quote)
    if not wanted:
        return None, why
    for turn in chat.turns:
        if pieces_in(wanted, norm(turn.text)):
            return turn, ""
    return None, "not found in a You turn of that chat"


@dataclass
class Claim:
    """Hold one claim about the user, with its quotes and what the checks said about it."""

    claim_id: str
    month: str
    kind: str
    theme: str
    text: str
    quotes: list[dict] = field(default_factory=list)   # {rel, stem, turn, date, quote}
    status: str = ""          # fact-checker status
    evidence: str = ""
    checker_source: str = ""
    checker_note: str = ""    # the checker's note when it broke the writing rules (run record only)
    dropped: str = ""         # why the script or the checker dropped it
    visibility: str = "private"

    @property
    def chats(self) -> list[str]:
        """Return the paths of the chats the claim quotes, without repeats."""
        return list(dict.fromkeys(quote["rel"] for quote in self.quotes))

    @property
    def stems(self) -> list[str]:
        """Return the file stems of the chats the claim quotes, without repeats."""
        return list(dict.fromkeys(quote["stem"] for quote in self.quotes))

    @property
    def date(self) -> str:
        """Return the claim's earliest quote date, or an empty string when no quote has one."""
        dates = sorted(quote["date"] for quote in self.quotes if quote.get("date"))
        return dates[0] if dates else ""

    @property
    def is_fact(self) -> bool:
        """Return whether the claim is a fact in the user's own words (said or told)."""
        return self.kind in FACT_KINDS

    def to_dict(self) -> dict:
        """Return the claim's stored fields as a dict, for the run record."""
        stored = {"id": self.claim_id}   # the record keeps the key "id"
        stored.update({key: getattr(self, key) for key in (
            "month", "kind", "theme", "text", "quotes", "status", "evidence",
            "checker_source", "checker_note", "dropped", "visibility")})
        return stored


def confidence(n_chats: int) -> str:
    """Return the confidence for a count of separate chats (Honcho's floor).

    Two chats give low, three or four medium and five or more high. One chat gives "one chat".
    """
    if n_chats >= 5:
        return "high"
    if n_chats >= 3:
        return "medium"
    if n_chats == 2:
        return "low"
    return "one chat"


def rejected_lines(vault: Path, topics: list[str] | None = None) -> list[str]:
    """Return the bullets in rejected.md.

    With `topics`, this is the copy that goes into a prompt: the excluded topics are taken out first
    (filter.redact_topics). matches_rejected always gets the full list.
    """
    path = Path(vault) / REJECTED_REL
    if not path.is_file():
        return []
    try:
        _, body = read_note(path)
    except Exception:
        return []
    body = scrub_text(dream.filter.redact_topics(body, topics or []))
    bullets = []
    for line in body.splitlines():
        match = re.match(r"^\s*[-*]\s+(?:\[.\]\s+)?(.+)$", line)
        if match:
            bullets.append(match.group(1).strip())
    return bullets


def _words(text: str) -> set[str]:
    """Return the set of words in the text, normalized."""
    return set(re.findall(r"\w+", norm(text)))


def matches_rejected(text: str, rejected: list[str]) -> str | None:
    """Return the rejected line this claim matches, or None.

    A match is the same words, or 60% or more of them shared.
    """
    mine = _words(text)
    for rejected_line in rejected:
        theirs = _words(rejected_line)
        if not mine or not theirs:
            continue
        if norm(rejected_line) in norm(text) or len(mine & theirs) / len(mine | theirs) >= 0.6:
            return rejected_line
    return None


@dataclass(frozen=True)
class ClaimRules:
    """Hold the rejected list and the excluded topics, which every claim rule check takes together.

    `rejected` is the full list of lines in rejected.md, not the shorter copy a prompt gets.
    """

    rejected: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)


def rule_drop(claim: Claim, rules: ClaimRules, links: bool = False) -> str | None:
    """Return why the script's claim rules drop this claim, or None.

    It runs again on every reworded claim, since a reword can bring a banned word back. For that
    pass links=True leaves out the chat links name_chats made, since a chat's title isn't the
    claim's words.
    """
    text = digest._LINK_RX.sub(" ", claim.text) if links else claim.text
    if claim.kind in FEELING_KINDS:
        match = FEELING_RX.search(text)
        if match:
            return f"names a motive, feeling or trait: {match.group(0)!r}"
    rejected_line = matches_rejected(text, rules.rejected)
    if rejected_line:
        return f"matches the rejected list: {rejected_line[:80]}"
    blob = claim.text + "\n" + "\n".join(quote["quote"] for quote in claim.quotes)
    if dream.filter.excluded_topic(blob, rules.topics):
        return "an excluded topic"
    return None


def claim_from_item(item: dict, month: str, number: int) -> Claim:
    """Return a claim built from one of the extractor's items, with a known kind and theme."""
    kind = item.get("kind")
    return Claim(f"{month}#{number:02d}", month, kind if kind in KINDS else str(kind),
                 item.get("theme") if item.get("theme") in THEMES else "other",
                 str(item.get("text") or "").strip())


def check_quotes(claim: Claim, item: dict, by_key: dict[str, ChatDoc],
                 counts: Counter) -> tuple[str | None, bool]:
    """Check a claim's kind, text and quotes, and return (why it's dropped or None, a quote failed).

    Every quote that is found goes on the claim, and one bad quote drops the claim.
    """
    if item.get("kind") not in KINDS:
        return "unknown kind", False
    if not claim.text:
        return "no text", False
    quotes = item.get("quotes") or []
    if not quotes:
        return "quote check: no quote", True
    for quote in quotes:
        counts["quotes"] += 1
        chat = by_key.get(str(quote.get("chat", "")).strip())
        turn, miss = (find_quote(quote.get("quote", ""), chat) if chat
                      else (None, "names a chat that isn't in the month"))
        if not turn:
            counts["quotes failed"] += 1
            return f"quote check: {miss}", True
        claim.quotes.append({"rel": chat.note_path, "stem": chat.stem, "turn": turn.number,
                             "date": turn.date,
                             "quote": " ".join(clean_quote(quote.get("quote", "")).split())})
    return None, False


def merge_if_repeat(claim: Claim, chats: list[ChatDoc], seen: dict[str, Claim],
                    counts: Counter) -> bool:
    """Merge a claim that passed into the first one with the same words, and return whether it did.

    A repeat keeps one claim, so the digest shows one line with every quote behind it. A claim
    that is new goes into `seen` instead.
    """
    by_key = {chat.key: chat for chat in chats}
    claim.visibility = chats_visibility(claim.chats, chats)
    claim.text = name_chats(propose.tidy(claim.text).replace("\n", " "), by_key)
    key = norm(claim.text) + "|" + claim.kind
    if key not in seen:
        seen[key] = claim
        return False
    old = seen[key]
    old.quotes += [quote for quote in claim.quotes if quote not in old.quotes]
    # The merged quotes can come from more chats, so the visibility is worked out again.
    old.visibility = chats_visibility(old.chats, chats)
    counts["merged repeats"] += 1
    return True


def check_claims(raw: dict, month: str, chats: list[ChatDoc], rules: ClaimRules,
                 start: int = 1) -> tuple[list[Claim], list[Claim], Counter]:
    """Check the extractor's claims and return (claims that passed, claims dropped, counts).

    Quotes are checked on the raw model output, before any tidying, and never changed.
    """
    by_key = {chat.key: chat for chat in chats}
    kept, dropped = [], []
    counts: Counter = Counter()
    seen: dict[str, Claim] = {}
    for number, item in enumerate(raw.get("claims") or [], start):
        counts["extracted"] += 1
        claim = claim_from_item(item, month, number)
        why, quote_failed = check_quotes(claim, item, by_key, counts)
        if quote_failed:
            counts["dropped by quote check"] += 1
        # A pattern or a contradiction needs two chats to be one, so a single-chat claim of those
        # kinds is dropped here, before the rules give it a second reason.
        if not why and claim.kind in MULTI_CHAT_KINDS and len(claim.chats) < 2:
            why = "needs quotes from 2 or more chats"
        if not why:
            why = rule_drop(claim, rules)
        if why:
            claim.dropped = why
            dropped.append(claim)
            if not quote_failed:
                counts["dropped by rules"] += 1
        elif not merge_if_repeat(claim, chats, seen, counts):
            kept.append(claim)
    return kept, dropped, counts


# --- prompts ------------------------------------------------------------------------------------

def profile_context(vault: Path, topics: list[str] | None = None) -> str:
    """Return the People and Profile notes, with each note's source, capped at MAX_CONTEXT_CHARS.

    rejected.md is left out, since it's passed on its own. Excluded `topics` come out before the
    cap: a note whose name holds one is skipped, and filter.redact_topics takes them out of the
    rest.
    """
    parts = []
    for folder_path in CONTEXT_DIRS:
        folder = Path(vault) / folder_path
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.md")):
            if f"{folder_path}/{path.name}" == REJECTED_REL:
                continue
            try:
                meta, body = read_note(path)
            except Exception:
                continue
            if meta.get("excluded") or dream.filter.excluded_topic(path.stem, topics or []):
                continue
            # Keys are scrubbed before the cut, so none is cut in two first.
            body = scrub_text(dream.filter.redact_topics(body, topics or []))
            parts.append(f"## {folder_path}/{path.stem} "
                         f"(source: {meta.get('source', 'unknown')})\n\n"
                         f"{body.strip()}\n")
    return "\n".join(parts)[:MAX_CONTEXT_CHARS]


def imports_text(vault: Path, topics: list[str] | None = None) -> str:
    """Return the memory exports under IMPORTS_DIR, capped at MAX_IMPORT_CHARS.

    Excluded `topics` are taken out before the cap, as in profile_context.
    """
    folder = Path(vault) / IMPORTS_DIR
    if not folder.is_dir():
        return ""
    parts = []
    for path in sorted(folder.glob("*.md")):
        if dream.filter.excluded_topic(path.stem, topics or []):
            continue
        try:
            _, body = read_note(path)
        except Exception:
            continue
        # Keys are scrubbed before the cut, so none is cut in two first.
        body = scrub_text(dream.filter.redact_topics(body, topics or []))
        parts.append(f"## {path.stem}\n\n{body.strip()}\n")
    return "\n".join(parts)[:MAX_IMPORT_CHARS]


def _cut(text: str, limit: int) -> str:
    """Return the text stripped and cut to `limit` characters, with " [cut]" added when it was."""
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " [cut]"


def chat_block(chat: ChatDoc, answers: bool = True, turn_numbers: set[int] | None = None) -> str:
    """Return one chat's block of a prompt: its heading, then each of the user's turns.

    Each turn carries the start of the AI's answer as context when `answers` is on.
    `turn_numbers` limits the block to those turn numbers, and MAX_CHAT_CHARS caps its size.
    """
    lines = [f"## {chat.key}\n\ntitle: {chat.title}\n"
             f"started {chat.date}, {len(chat.turns)} turns\n"]
    size = 0
    shown = [turn for turn in chat.turns if turn_numbers is None or turn.number in turn_numbers]
    for position, turn in enumerate(shown):
        block = (f"\nTurn {turn.number} ({turn.date}), You:\n"
                 f"{_cut(turn.text, MAX_TURN_CHARS) or '(no text)'}\n")
        if answers and turn.answer:
            block += f"(AI answer, context only: {_cut(turn.answer, ANSWER_CONTEXT_CHARS)})\n"
        if size and size + len(block) > MAX_CHAT_CHARS:
            lines.append(f"\n[{len(shown) - position} more turns not shown]\n")
            break
        lines.append(block)
        size += len(block)
    return "".join(lines)


def real_month(month) -> bool:
    """Return whether the month is a real one written YYYY-MM (2025-07).

    strptime alone would take 2025-7.
    """
    if not isinstance(month, str) or not re.fullmatch(r"\d{4}-\d{2}", month):
        return False
    try:
        datetime.datetime.strptime(month, "%Y-%m")
    except ValueError:
        return False
    return True


def month_end(month: str) -> str:
    """Return the last day of a YYYY-MM month as YYYY-MM-DD."""
    year, month_number = int(month[:4]), int(month[5:7])
    return f"{month}-{calendar.monthrange(year, month_number)[1]:02d}"


def select_chats(vault: Path, scores: dict, kept_note_paths: set[str], month: str,
                 max_chats: int = MAX_CHATS) -> list[ChatDoc]:
    """Return the chats about the user with turns in `month`, best score first, keyed C1, C2...

    They stay within the size caps. Only the turns dated in that month are kept (shown to the model
    and searched by the quote check), so a chat started in July and picked up again in December
    gives its July turns to July and its December turns to December, and no month sees a later
    month's words.

    A chat the filter marked as written by someone else isn't about the user and is left out.
    The user's `written_by` ruling, when `scores` carries it (filter.add_overrides), beats the mark
    and the score both ways.
    """
    rows = [(note_path, entry) for note_path, entry in scores.items()
            if note_path in kept_note_paths and str(entry.get("month", "")) <= month
            and dream.filter.reads_chat(entry)]
    rows.sort(key=lambda row: (-int(row[1].get("score", 0)), row[1].get("date", ""), row[0]))
    chats, size = [], 0
    for note_path, entry in rows:
        if len(chats) >= max_chats:
            break
        chat = load_chat(vault, note_path, int(entry.get("score", 0)))
        if not chat:
            continue
        chat.turns = [turn for turn in chat.turns if turn.date[:7] == month]
        if not chat.turns:
            continue
        chat.key = f"C{len(chats) + 1}"
        block_size = len(chat_block(chat))
        if chats and size + block_size > MAX_CALL_CHARS:
            continue
        chats.append(chat)
        size += block_size
    return chats


def extract_prompt(month: str, chats: list[ChatDoc], noted: list[str], context: str,
                   rejected: list[str]) -> str:
    """Return the extractor's prompt for one month.

    It holds the instructions, the People and Profile notes, the rejected list, the facts already
    noted from earlier months and the month's chats.
    """
    parts = [EXTRACT_INSTRUCTIONS.format(themes=", ".join(THEMES), rules=propose.WRITING_RULES,
                                         today=month_end(month))]
    if context:
        parts.append("\n# People and Profile notes (what the user has told us)\n\n" + context)
    parts.append("\n# Rejected (the user said these are wrong; never propose them again)\n\n"
                 + ("".join(f"- {rejected_line}\n" for rejected_line in rejected) or "(none)\n"))
    parts.append("\n# Already noted (facts kept from earlier months)\n\n"
                 + ("".join(f"- {fact}\n" for fact in noted) or "(none)\n"))
    parts.append(f"\n# Chats from {month}\n\n")
    parts += [chat_block(chat) + "\n" for chat in chats]
    return "".join(parts)


def check_prompt(claims: list[Claim], chats: list[ChatDoc], context: str, rejected: list[str],
                 imports: str) -> tuple[str, dict[str, Claim]]:
    """Return the fact-checker's prompt and the claims it shows, by their ids K1, K2 and on.

    Each quote is cited by the key of the chat block that holds its turn. The one-shot in
    dream.harness shows a chat picked up again in a later month once per month, so one chat can
    have two blocks, and citing every quote by the chat's last block would send the checker to a
    block that doesn't hold the earlier turns. Replay shows each chat once a month, so its prompts
    come out the same either way.
    """
    by_rel = {chat.note_path: chat for chat in chats}
    block_keys = {(chat.note_path, turn.number): chat.key for chat in chats for turn in chat.turns}
    ids = {f"K{number}": claim for number, claim in enumerate(claims, 1)}
    parts = [CHECK_INSTRUCTIONS.format(rules=propose.WRITING_RULES), "\n# Claims\n\n"]
    for kid, claim in ids.items():
        quotes_text = "; ".join(
            f'{block_keys.get((quote["rel"], quote["turn"]), by_rel[quote["rel"]].key)} '
            f'turn {quote["turn"]}: "{quote["quote"]}"' for quote in claim.quotes)
        parts.append(f"- {kid} [{claim.kind}] {claim.text} | quotes: {quotes_text}\n")
    parts.append("\n# The cited chats (the user's turns only)\n\n")
    for chat in chats:
        if any(chat.note_path in claim.chats for claim in claims):
            parts.append(chat_block(chat, answers=False) + "\n")
    parts.append("\n# People and Profile notes\n\n" + (context or "(none)\n"))
    parts.append("\n# Rejected list\n\n"
                 + ("".join(f"- {rejected_line}\n" for rejected_line in rejected) or "(none)\n"))
    parts.append("\n# ChatGPT memory exports (a second opinion only)\n\n" + (imports or "(none)\n"))
    return "".join(parts), ids


_KEY_RX = re.compile(r"\bC(\d+)\b")


def name_chats(text: str, by_key: dict[str, "ChatDoc"]) -> str:
    """Turn chat keys (C3) in model text into links to the chat.

    A key means nothing outside the call it was made for.
    """
    return _KEY_RX.sub(
        lambda match: (link(by_key[match.group(0)].stem) if match.group(0) in by_key
                       else match.group(0)), text)


def apply_verdicts(raw: dict, ids: dict[str, Claim],
                   by_key: dict[str, "ChatDoc"] | None = None) -> Counter:
    """Copy the fact-checker's verdicts onto the claims, and return the counts.

    A claim with no verdict counts as unsupported, and a claim whose status isn't in KEEP is marked
    dropped.
    """
    counts: Counter = Counter()
    seen = set()
    for verdict in raw.get("verdicts") or []:
        kid = str(verdict.get("id", "")).strip()
        if kid not in ids or kid in seen or verdict.get("status") not in STATUSES:
            continue
        seen.add(kid)
        claim = ids[kid]
        claim.status = verdict["status"]
        claim.evidence = name_chats(propose._one_line(verdict.get("evidence", ""))[:300],
                                    by_key or {})
        # A checker note that breaks the writing rules is left out, and the run record keeps it.
        if check_written(claim.evidence):
            claim.evidence = ("(the checker's note broke the writing rules, so it's left out; "
                              "it's in the run record)")
            claim.checker_note = propose._one_line(verdict.get("evidence", ""))[:300]
        claim.checker_source = propose._one_line(verdict.get("source", ""))[:80]
    for kid, claim in ids.items():
        if kid not in seen:
            claim.status = "unsupported"
            claim.evidence = "the fact-checker gave no verdict"
            counts["no verdict"] += 1
        counts[claim.status] += 1
        if claim.status not in KEEP:
            claim.dropped = f"fact-checker: {claim.status}"
    return counts


# --- questions ----------------------------------------------------------------------------------

def question_candidates(claims: list[Claim]) -> dict[str, Claim]:
    """Return up to 30 claims the gist call may ask about, keyed G1, G2 and on.

    Contradictions come first, then told claims, interpretations and unknowns, and within a kind
    the claims quoting the most chats.
    """
    order = {"contradiction": 0, "told": 1, "interpretation": 2, "unknown": 3}
    pool = [claim for claim in claims if claim.kind in order]
    pool.sort(key=lambda claim: (order[claim.kind], -len(claim.chats), claim.claim_id))
    return {f"G{number}": claim for number, claim in enumerate(pool[:30], 1)}


def gist_prompt(candidates: dict[str, Claim]) -> str:
    """Return the gist call's prompt: the instructions, then each candidate with its quotes."""
    parts = [GIST_INSTRUCTIONS.format(rules=propose.WRITING_RULES), "\n# What was noticed\n\n"]
    for gid, claim in candidates.items():
        quotes_text = "; ".join(f'"{quote["quote"]}" ({quote["date"]})' for quote in claim.quotes)
        parts.append(f"- {gid} [{claim.kind}] {claim.text} | quotes: {quotes_text}\n")
    return "".join(parts)


def quote_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, words inside) for every quoted span, in order.

    The double-quoted spans come first and then the single-quoted ones in what's left, so the
    apostrophe in a double-quoted `don't` is never read as the start of a single-quoted span.
    """
    spans = [(match.start(), match.end(), match.group(1))
             for match in _QUOTE_SPAN_RX.finditer(text)]
    rest = _QUOTE_SPAN_RX.sub(lambda match: " " * len(match.group(0)), text)
    spans += [(match.start(), match.end(), match.group(1))
              for match in _SINGLE_QUOTE_RX.finditer(rest)]
    return sorted(spans)


def outside_quotes(text: str, transform, keep_quotes: bool = True) -> str:
    """Return `text` with `transform` applied to every stretch outside a quoted span.

    A span can be double or single quoted. With keep_quotes=False the quoted spans are taken out.
    """
    pieces, last = [], 0
    for start, end, _ in quote_spans(text):
        pieces += [transform(text[last:start]), text[start:end] if keep_quotes else " "]
        last = end
    pieces.append(transform(text[last:]))
    return " ".join("".join(pieces).split())


def check_question(item: dict, candidates: dict[str, Claim]) -> tuple[dict | None, str]:
    """Return a question the script can stand behind, or (None, why not).

    Every quoted span, double or single, must be inside a quote the script already checked for the
    claims the question is based on.
    """
    kind = item.get("kind")
    based = [candidate_id for candidate_id in dict.fromkeys(item.get("based_on") or [])
             if candidate_id in candidates]
    text = " ".join(str(item.get("text") or "").split())
    if kind not in QUESTION_KINDS:
        return None, "unknown kind"
    if not based:
        return None, "based on no known claim"
    if not text.endswith("?"):
        return None, "not a question"
    spans = [span for _, _, span in quote_spans(text)]
    if not spans:
        return None, "doesn't quote the user"
    pool = [norm(quote["quote"]) for candidate_id in based
            for quote in candidates[candidate_id].quotes]
    for span in spans:
        pieces, _ = quote_pieces(span)
        if not pieces or not any(pieces_in(pieces, checked_quote) for checked_quote in pool):
            return None, "a quote isn't one of the checked quotes"
    outside = outside_quotes(text, lambda piece: piece, keep_quotes=False)
    if FEELING_RX.search(outside):
        return None, ("asks about a motive or feeling: "
                      f"{FEELING_RX.search(outside).group(0)!r}")
    straight = outside.translate(_QMAP)     # so a curly "don’t you" is caught too
    if LEADING_RX.search(straight):
        return None, f"leading: {LEADING_RX.search(straight).group(0)!r}"
    # Dashes outside the quotes become spaced hyphens, and the quotes stay exactly as written.
    fixed = outside_quotes(
        text, lambda piece: re.sub(r"\s*[" + propose.DASHES + r"]\s*", " - ", piece))
    hits = digest.check_text(outside_quotes(fixed, lambda piece: piece, keep_quotes=False))
    if hits:
        return None, "breaks the writing rules: " + ", ".join(hits)
    return {"kind": kind, "based_on": based, "text": fixed,
            "stems": list(dict.fromkeys(stem for candidate_id in based
                                        for stem in candidates[candidate_id].stems)),
            "months": sorted({candidates[candidate_id].month for candidate_id in based}),
            "visibility": visibility([candidates[candidate_id] for candidate_id in based])}, ""


def pick_questions(raw: dict, candidates: dict[str, Claim]) -> tuple[list[dict], list[str]]:
    """Check the gist call's questions and return the good ones and why the others failed.

    The good ones are ordered by kind and held to MAX_QUESTIONS.
    """
    good, bad = [], []
    for item in raw.get("questions") or []:
        question, why = check_question(item, candidates)
        if question:
            good.append(question)
        else:
            bad.append(why)
    good.sort(key=lambda question: QUESTION_KINDS.index(question["kind"]))
    return good[:MAX_QUESTIONS], bad


# --- the cached call ----------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelCall:
    """Describe one cached model call: its cache name, prompt, JSON schema and dollar cap."""

    name: str
    prompt: str
    schema: dict
    call_usd: float
    model: str = propose.MODEL


def cached_call(cache_dir: Path, call: ModelCall,
                access: dream.filter.ModelAccess) -> tuple[dict, float, bool]:
    """Return (structured output, cost, came from the cache) for a model call.

    A cached answer reports what it cost when it was paid for, so the README's costs cover every
    call behind the notes, and only new calls charge the ledger. Keys are scrubbed from the prompt
    first (a hand-edited note, or a value added to .env since capture, can hold one), so neither
    the model nor the cache key sees one.
    """
    prompt = scrub_text(call.prompt)
    key = hashlib.sha256((call.model + "\n" + json.dumps(call.schema, sort_keys=True) + "\n"
                          + prompt).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{call.name}.json"
    hit = guards.load_json(path, {})
    if hit.get("key") == key and isinstance(hit.get("output"), dict):
        access.log(f"reflect: {call.name} from the cache "
                   f"(paid ${hit.get('cost', 0):.4f} on {hit.get('when', '?')})")
        return hit["output"], float(hit.get("cost") or 0.0), True
    output, cost, models = access.call(prompt, call.schema, call.model, call.call_usd)
    guards.save_json(path, {"key": key, "output": output, "cost": cost, "models": models,
                            "when": datetime.datetime.now().isoformat(timespec="seconds")})
    return output, cost, False


# --- rendering ----------------------------------------------------------------------------------

def link(stem: str) -> str:
    """Return the wikilink for a note's file stem."""
    return digest.wikilink(stem)


def quote_lines(claim: Claim, indent: str = "    ") -> str:
    """Return one `>` line for each of the claim's quotes, with its chat, turn and date."""
    lines = []
    for quote in claim.quotes:
        lines.append(f'{indent}> "{quote["quote"]}" '
                     f'({link(quote["stem"])}, turn {quote["turn"]}, {quote["date"]})\n')
    return "".join(lines)


def claim_label(claim: Claim) -> str:
    """Return the short label a claim carries in the notes, such as fact or observed."""
    if claim.is_fact:
        return "fact"
    if claim.kind == "did":
        return "observed"
    if claim.kind == "interpretation":
        return (f"interpretation, {confidence(len(claim.chats))} confidence: "
                f"{len(claim.chats)} chats")
    return "contradiction" if claim.kind == "contradiction" else "open"


def heading_of(claim: Claim) -> str:
    """Return the diary heading key a claim goes under: its kind, or open for the other kinds."""
    return claim.kind if claim.kind in ("said", "did", "told", "interpretation") else "open"


def combine_visibility(values) -> str:
    """Return one visibility for things drawn from several sources.

    It is their shared value, or private when they differ or there are none. An unknown value
    counts as private (private wins).
    """
    visibilities = {value if value in config.VISIBILITIES else "private" for value in values}
    return visibilities.pop() if len(visibilities) == 1 else "private"


def visibility(claims: list[Claim]) -> str:
    """Return the one visibility for these claims (see combine_visibility)."""
    return combine_visibility(claim.visibility for claim in claims)


def chats_visibility(rels, chats: list[ChatDoc]) -> str:
    """Return the visibility of a claim quoting the chats in `rels`, from every one of them."""
    rels = set(rels)
    return combine_visibility(chat.visibility for chat in chats if chat.note_path in rels)


def render_diary(month: str, claims: list[Claim], n_chats: int, today: str,
                 questions: list[dict] | None = None) -> tuple[dict, str]:
    """Return the diary entry for one month, as (frontmatter, body).

    A question can quote another month's chats, so it carries the visibility of the claims it's
    based on (check_question), and the entry's visibility covers its questions too.
    """
    mine = [question for question in questions or [] if month in question.get("months", [])]
    visibilities = ([claim.visibility for claim in claims]
                    + [question.get("visibility") or "private" for question in mine])
    meta = {"title": f"Profile diary {month}", "date": month_end(month), "type": "profile-diary",
            "source": "agent", "learned": today, "visibility": combine_visibility(visibilities),
            "tags": ["profile", "diary", "spike"]}
    body = [f"# Profile diary, {month}\n\n",
            f"Replay entry for {month}, written {today} by the profile spike from {n_chats} of "
            f"your chats from that month. Only your own turns count as evidence. A script checked "
            f"every quote below against the chat it links, and a separate fact-checker read every "
            f"line. Facts (your own words) sit under the first and third headings, what Bonsai saw "
            f"you do under the second, and interpretations only under the fourth, with a "
            f"confidence from the number of chats behind each.\n"]
    for key, head in HEADINGS:
        rows = [claim for claim in claims if heading_of(claim) == key]
        body.append(f"\n## {head}\n\n")
        if not rows:
            body.append(f"Nothing in {month}.\n")
            continue
        for claim in sorted(rows, key=lambda claim: (claim.date, claim.claim_id)):
            body.append(f"- [{claim_label(claim)}] {claim.text} "
                        f"({', '.join(link(stem) for stem in claim.stems)}, {claim.date})\n")
            body.append(quote_lines(claim))
    body.append("\n## Questions\n\n")
    if not mine:
        body.append(f"None from {month}. The gist next to this note has the questions for the "
                    "whole run.\n")
    for number, question in enumerate(mine, 1):
        body.append(f"{number}. {question['text']} "
                    f"({', '.join(link(stem) for stem in question['stems'])})\n")
    return meta, "".join(body)


@dataclass
class MergedFact:
    """Hold one fact that several claims word the same way, with every source behind it."""

    text: str
    kind: str
    theme: str
    claims: list[Claim] = field(default_factory=list)

    @property
    def chats(self) -> list[str]:
        """Return the note paths of every chat behind the fact, each once."""
        return list(dict.fromkeys(note_path for claim in self.claims for note_path in claim.chats))

    @property
    def stems(self) -> list[str]:
        """Return the file stem of every chat behind the fact, each once."""
        return list(dict.fromkeys(stem for claim in self.claims for stem in claim.stems))

    @property
    def dates(self) -> list[str]:
        """Return the dates the fact was said on, oldest first."""
        return sorted({claim.date for claim in self.claims if claim.date})


def merge_facts(claims: list[Claim]) -> list[MergedFact]:
    """Merge facts with the same words across months into one digest line with every source."""
    facts_by_text: dict[str, MergedFact] = {}
    for claim in claims:
        if not claim.is_fact:
            continue
        row = facts_by_text.setdefault(norm(claim.text),
                                       MergedFact(claim.text, claim.kind, claim.theme))
        row.claims.append(claim)
    return list(facts_by_text.values())


def render_digest(facts: list[MergedFact], months: list[str], today: str) -> tuple[dict, str]:
    """Return the facts digest as (frontmatter, body): one box per fact, grouped by theme."""
    meta = {"title": f"Profile spike facts {today}", "date": today, "type": "digest",
            "source": "agent",
            "visibility": (visibility([claim for fact in facts
                                       for claim in fact.claims]) if facts
                           else "private"),
            "tags": ["profile", "digest", "spike"]}
    body = [f"# Profile spike facts, {today}\n\n",
            f"Facts about you from your chats in {', '.join(months)}, one box each, grouped by "
            f"theme. Each one passed the script's quote check and the fact-checker. Ticking a box "
            f"changes nothing yet: this is a spike, so nothing goes into `{PROFILE_REL}/` on its "
            f"own. The date is when you said it; every fact was learned {today}.\n"]
    themes = [theme for theme in THEMES if any(fact.theme == theme for fact in facts)]
    if not facts:
        body.append("\nNo facts passed both checks.\n")
    for theme in themes:
        body.append(f"\n## {theme.capitalize()}\n\n")
        for fact in sorted((fact for fact in facts if fact.theme == theme),
                           key=lambda fact: (-len(fact.chats), fact.dates)):
            chat_count = len(fact.chats)
            sources = ", ".join(link(stem) for stem in fact.stems)
            when = (fact.dates[0] if len(fact.dates) == 1
                    else f"{fact.dates[0]} to {fact.dates[-1]}")
            suffix = "s" if chat_count != 1 else ""
            body.append(f"- [ ] {fact.text} | {fact.kind} | {when} | "
                        f"{chat_count} chat{suffix} | sources: {sources}\n")
            for claim in fact.claims:
                body.append(quote_lines(claim))
    return meta, "".join(body)


def short_gist_note(question_count: int) -> str:
    """Return the note that says the gist is short, or nothing when it has enough questions."""
    if question_count >= MIN_QUESTIONS:
        return ""
    suffix = "s" if question_count != 1 else ""
    return (f"Only {question_count} question{suffix} passed the "
            f"checks (the rule is 3 to 5), so this gist is short.")


def render_gist(questions: list[dict], facts: list[MergedFact], kept: list[Claim],
                months: list[str], today: str) -> tuple[dict, str]:
    """Return the gist as (frontmatter, body): what's new, the top facts and the questions.

    A gist with fewer than MIN_QUESTIONS questions ends with a note that says so.
    """
    meta = {"title": f"Profile spike gist {today}", "date": today, "type": "gist",
            "source": "agent", "visibility": visibility(kept) if kept else "private",
            "tags": ["profile", "gist", "spike"]}
    n_int = sum(1 for claim in kept if claim.kind == "interpretation")
    body = [f"# Profile spike gist, {today}\n\n", "## What's new\n\n",
            f"- From your chats in {', '.join(months)}: {len(facts)} facts and {n_int} "
            f"interpretations kept after the quote check and the fact-checker. They're in the "
            f"diary entries and the facts digest next to this note.\n"]
    for fact in sorted(facts, key=lambda fact: -len(fact.chats))[:3]:
        body.append(f"- {fact.text} ({', '.join(link(stem) for stem in fact.stems)})\n")
    body.append("\n## Questions\n\nAnswer any of these under the question in a sentence, or "
                "ignore them. Ignoring one changes nothing.\n")
    if not questions:
        body.append("\nNo questions passed the checks this time.\n")
    for number, question in enumerate(questions, 1):
        body.append(f"\n{number}. {question['text']} "
                    f"({', '.join(link(stem) for stem in question['stems'])})\n\n"
                    "   Your answer:\n")
    note = short_gist_note(len(questions))
    if note:
        body.append(f"\n{note}\n")
    return meta, "".join(body)


def render_labels(claims: list[Claim], today: str) -> tuple[dict, str]:
    """Return the claims-to-label note as (frontmatter, body), so the user can label each claim."""
    meta = {"title": f"Profile spike claims to label {today}", "date": today, "type": "review",
            "source": "agent", "visibility": visibility(claims) if claims else "private",
            "tags": ["profile", "spike", "labels"]}
    body = [f"# Profile spike claims to label, {today}\n\n",
            "Every claim whose quotes passed the script's quote check, with the fact-checker's "
            "verdict, kept or not. To label one, put true, unsupported, invented or wrong after "
            "`label:` (MirageBench's four buckets). Claims whose "
            "quotes weren't found are left out of the vault; their count is in the README.\n"]
    for status in STATUSES:
        rows = [claim for claim in claims if claim.status == status]
        if not rows:
            continue
        body.append(f"\n## Fact-checker said {status} ({len(rows)})\n\n")
        for claim in sorted(rows, key=lambda claim: claim.claim_id):
            body.append(f"- {claim.claim_id} [{claim_label(claim)}] {claim.text} "
                        f"({', '.join(link(stem) for stem in claim.stems)})\n"
                        f"    - checker: {claim.evidence or '(no evidence given)'}\n    - label:\n")
            body.append(quote_lines(claim))
    return meta, "".join(body)


def check_written(text: str) -> list[str]:
    """Return the writing-ban hits in the script's and the model's words.

    Quoted lines (the user's own words, kept exactly) and links are left out.
    """
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith(">"):
            continue
        line = _SINGLE_QUOTE_RX.sub(" ", _QUOTE_SPAN_RX.sub(" ", line))
        lines.append(digest._LINK_RX.sub("", line))
    return digest.check_text("\n".join(lines))


# --- the run ------------------------------------------------------------------------------------

def _refuse_out(notes_folder: Path, vault: Path, real_vault: Path) -> None:
    """Raise guards.Refused when `notes_folder` is inside either vault's Profile folder."""
    for vault_path in {Path(vault), Path(real_vault)}:
        prof = (vault_path / PROFILE_REL).resolve()
        try:
            Path(notes_folder).resolve().relative_to(prof)
            raise guards.Refused(f"the spike never writes under {PROFILE_REL}/: {notes_folder}")
        except ValueError:
            pass


def write_new(notes_folder: Path, files: dict[str, tuple[dict, str]]) -> list[Path]:
    """Write each file as new, and return the paths. It refuses before writing if one exists."""
    notes_folder = Path(notes_folder)
    clash = [file_name for file_name in files if (notes_folder / file_name).exists()]
    if clash:
        raise guards.Refused(f"these already exist in {notes_folder}, and the spike never "
                             f"overwrites: {', '.join(clash)}")
    written = []
    for name, (meta, body) in files.items():
        path = notes_folder / name
        write_note(path, meta, body)
        written.append(path)
    return written


@dataclass
class SpikeRequest:
    """Hold what one run of the spike is asked to do, before any guard has looked at it.

    `months` of None means pick them from the filter's scores (`pick` of them, 3 when that is
    None), and `output_dir` is the folder the notes go in. `runner`, `now` and `log` are what a
    test passes in: a fake claude, a fixed clock and a log that doesn't write the night log.
    """

    vault: Path | None = None
    months: list[str] | None = None
    pick: int | None = None
    output_dir: Path | None = None
    cap_usd: float | None = None
    dry_run: bool = False
    runner: propose.Runner | None = None
    now: datetime.datetime | None = None
    log: Callable[[str], None] | None = None
    max_chats: int = MAX_CHATS


def run(settings, request: SpikeRequest) -> int:
    """Run the profile spike under the guards and the profile lock, and return the exit code.

    It returns 0 when it finished, 1 when a call failed or no chats were scored, and 2 when a guard
    refused it: a missing vault, cap or output folder, an output folder inside the Profile folder,
    an empty or bad month list, notes that already exist, a STOP file or a lock that is held.
    """
    now = request.now or datetime.datetime.now()
    state = Path(settings.state)
    state.mkdir(parents=True, exist_ok=True)
    say = request.log or (lambda message: guards.log(state, message))
    try:
        vault = Path(request.vault) if request.vault else settings.vault
        if not vault.is_dir():
            raise guards.Refused(f"no vault at {vault}")
        if request.cap_usd is None:
            raise guards.Refused("pass --cap-usd: reflect has no default cap")
        if request.output_dir is None and not request.dry_run:
            raise guards.Refused("pass --out: the folder the spike's notes go in")
        if request.output_dir is not None:
            _refuse_out(request.output_dir, vault, settings.vault)
        dream.filter.check_stops(state, vault, settings.vault)
        with dream.filter.profile_lock(state, now):
            return _Spike(settings, request, state, vault, now.date().isoformat(), say).run()
    except guards.Refused as error:
        say(f"reflect: refused: {error}")
        return 2


@dataclass
class _Spike:
    """Carry one profile spike from its guards to its written notes, one method for each step."""

    settings: config.Config
    request: SpikeRequest
    state: Path
    vault: Path
    day: str
    say: Callable[[str], None]
    months: list[str] | None = None
    stats: Counter = field(default_factory=Counter)
    costs: dict[str, float] = field(default_factory=lambda: {
        "extract": 0.0, "reword": 0.0, "fact-check": 0.0, "gist": 0.0})
    per_month: dict[str, dict] = field(default_factory=dict)
    noted: list[str] = field(default_factory=list)
    all_kept: list[Claim] = field(default_factory=list)
    all_checked: list[Claim] = field(default_factory=list)
    all_dropped: list[Claim] = field(default_factory=list)
    error: str | None = None
    pstate: Path = field(init=False)
    cache: Path = field(init=False)
    budget: guards.Budget = field(init=False)
    access: dream.filter.ModelAccess = field(init=False)
    scores: dict = field(init=False)
    topics: list[str] = field(init=False)
    kept_chats: list = field(init=False)
    kept_note_paths: set[str] = field(init=False)
    stale: set[str] = field(init=False)
    fresh_note_paths: set[str] = field(init=False)
    counts_by_month: dict = field(init=False)
    context: str = field(init=False)
    rejected_shown: list[str] = field(init=False)
    rules: ClaimRules = field(init=False)
    imports: str = field(init=False)

    def __post_init__(self) -> None:
        """Start from the months the request names, which stay None when they are to be picked."""
        self.months = self.request.months

    def run(self) -> int:
        """Replay each month, ask the questions and write the notes, and return the exit code.

        It returns 0 when the notes were written (or printed, for a dry run) and 1 when no scored
        chats were found or a call failed. It raises guards.Refused for a bad month list, a STOP
        file or notes that already exist.
        """
        self.check_months()
        self.set_up_run()
        self.pick_months()
        if not self.months:
            self.say("reflect: no scored chats, so nothing to reflect on "
                     "(run dream.filter first)")
            return 1
        self.say(f"reflect: months {', '.join(self.months)}")
        other_authors = dream.filter.skipped_other_authors(
            self.kept_chats, self.scores, self.months, self.fresh_note_paths)
        if other_authors:
            self.say(f"reflect: skipped {len(other_authors)} chats written by someone else")
        self.read_notes()
        for month in self.months:
            if not self.replay_month(month):
                break
        questions, questions_dropped = self.ask_gist()
        facts, files = self.render_notes(questions)
        record_path = self.cache / f"run {self.day}.json"
        record = self.run_record(questions_dropped)
        guards.save_json(record_path, record)
        # Partial notes would read as "nothing found", and the cache makes a rerun cheap.
        if self.error:
            self.say("reflect: stopped early, so no notes were written; the run record is at "
                     f"{record_path}")
            return 1
        files["README.md"] = render_readme(record, self.scores, self.kept_note_paths, len(facts),
                                           record_path)
        return self.write_notes(files)

    def check_months(self) -> None:
        """Raise guards.Refused for an empty or bad month list, since only None means pick."""
        if self.months is None:
            return
        if not self.months:
            raise guards.Refused("no months to reflect on (an empty month list)")
        bad = [month_text for month_text in self.months if not real_month(month_text)]
        if bad:
            raise guards.Refused(f"not a month, as YYYY-MM: {', '.join(map(str, bad))}")

    def check_stops(self) -> None:
        """Raise guards.Refused when a STOP file is there."""
        dream.filter.check_stops(self.state, self.vault, self.settings.vault)

    def set_up_run(self) -> None:
        """Set up the folders, the budget, the filter's scores and the excluded topics.

        A chat that changed after the filter scored it is skipped, since it would be read on a
        stale score until dream.filter rescores it.
        """
        self.pstate = dream.filter.profile_state(self.state, self.vault, self.settings.vault)
        self.cache = self.pstate / "reflect"
        cwd = self.state / dream.filter.PROFILE_DIR / "work"
        self.budget = guards.Budget(self.state, dream.filter.spend_key(self.day),
                                    self.request.cap_usd)
        self.access = dream.filter.ModelAccess(self.budget, cwd, self.request.runner,
                                               self.check_stops, self.say)
        self.scores = dream.filter.load_scores(self.pstate)
        self.topics = dream.filter.exclude_topics(self.state)
        self.kept_chats, _ = dream.filter.kept_chats(self.vault, self.topics, self.say)
        self.kept_note_paths = {chat.note_path for chat in self.kept_chats}
        self.stale = {chat.note_path for chat in dream.filter.to_score(self.kept_chats, self.scores)
                      if chat.note_path in self.scores}
        if self.stale:
            self.say(f"reflect: skipped {len(self.stale)} chats that changed or were scored by an "
                     "older filter")
        self.fresh_note_paths = self.kept_note_paths - self.stale
        self.scores = dream.filter.add_overrides(self.scores, self.kept_chats)
        self.counts_by_month = dream.filter.month_counts(self.scores, self.fresh_note_paths)

    def pick_months(self) -> None:
        """Pick the months by their scored chats when the request named none."""
        if self.months is None:
            self.months = dream.filter.pick_months(self.counts_by_month, self.request.pick or 3)

    def read_notes(self) -> None:
        """Read the notes, the rejected list and the memory exports that go into the prompts."""
        self.context = profile_context(self.vault, self.topics)
        # The full rejected list is for matches_rejected, and the prompts get the shorter copy.
        rejected = rejected_lines(self.vault)
        self.rejected_shown = rejected_lines(self.vault, self.topics)
        self.rules = ClaimRules(rejected, self.topics)
        self.imports = imports_text(self.vault, self.topics)

    def replay_month(self, month: str) -> bool:
        """Replay one month, and return False when a model call failed and the run must stop."""
        chats = select_chats(self.vault, self.scores, self.fresh_note_paths, month,
                             self.request.max_chats)
        self.per_month[month] = {"chats": len(chats),
                                 "about": self.counts_by_month.get(month, {}).get("about", 0)}
        self.stats["chats read"] += len(chats)
        if not chats:
            self.say(f"reflect: {month} has no chats about the user")
            return True
        try:
            self.extract_check_and_keep(month, chats)
        except propose.ProposeError as call_error:
            self.error = f"{month}: {call_error}"
            self.say(f"reflect: {self.error}")
            return False
        return True

    def extract_check_and_keep(self, month: str, chats: list[ChatDoc]) -> None:
        """Extract a month's claims, check the quotes and rules, reword, then fact-check them."""
        extract = ModelCall(f"{month} extract",
                            extract_prompt(month, chats, self.noted, self.context,
                                           self.rejected_shown),
                            EXTRACT_SCHEMA, EXTRACT_CALL_USD, EXTRACT_MODEL)
        raw, cost, _ = cached_call(self.cache, extract, self.access)
        self.costs["extract"] += cost
        kept, dropped, claim_counts = check_claims(raw, month, chats, self.rules)
        self.stats.update(claim_counts)
        # These are added before the reword call, so a failure there keeps them.
        self.all_dropped += dropped
        kept, held, ruled, cost = reword_claims(kept, month, self.cache, self.access, self.rules)
        self.costs["reword"] += cost
        self.stats["held by writing rules"] += len(held)
        self.stats["dropped by rules"] += len(ruled)
        self.all_dropped += held + ruled
        if kept:
            self.fact_check(month, chats, kept)
        self.all_checked += kept
        month_kept = [claim for claim in kept if claim.status in KEEP]
        self.all_kept += month_kept
        self.per_month[month]["kept"] = len(month_kept)
        self.noted += [f"{claim.text} ({claim.date})" for claim in month_kept if claim.is_fact]
        self.say(f"reflect: {month}: {len(chats)} chats, {claim_counts['extracted']} claims, "
                 f"{claim_counts['dropped by quote check']} dropped by the quote check, "
                 f"{len(kept)} to the checker, {len(month_kept)} kept")

    def fact_check(self, month: str, chats: list[ChatDoc], kept: list[Claim]) -> None:
        """Send the claims to the cold fact-checker, and put its verdicts on them."""
        prompt, ids = check_prompt(kept, chats, self.context, self.rejected_shown, self.imports)
        check = ModelCall(f"{month} check", prompt, CHECK_SCHEMA, CHECK_CALL_USD, CHECK_MODEL)
        raw_verdicts, cost, _ = cached_call(self.cache, check, self.access)
        self.costs["fact-check"] += cost
        counts = apply_verdicts(raw_verdicts, ids, {chat.key: chat for chat in chats})
        self.stats.update({f"checker {status}": count for status, count in counts.items()})

    def ask_gist(self) -> tuple[list[dict], list[str]]:
        """Ask for the gist's questions about the kept claims, unless a call already failed.

        It returns the questions that passed and why the others were dropped.
        """
        questions: list[dict] = []
        questions_dropped: list[str] = []
        candidates = question_candidates(self.all_kept)
        if candidates and not self.error:
            try:
                gist = ModelCall("gist " + "+".join(self.months), gist_prompt(candidates),
                                 GIST_SCHEMA, GIST_CALL_USD, CHECK_MODEL)
                raw_questions, cost, _ = cached_call(self.cache, gist, self.access)
                self.costs["gist"] += cost
                questions, questions_dropped = pick_questions(raw_questions, candidates)
            except propose.ProposeError as call_error:
                self.error = f"gist: {call_error}"
                self.say(f"reflect: {self.error}")
        self.stats["questions kept"] = len(questions)
        self.stats["questions dropped"] = len(questions_dropped)
        return questions, questions_dropped

    def render_notes(self, questions: list[dict]) -> tuple[list[MergedFact], dict]:
        """Render the notes from the kept claims, and return the merged facts and the files."""
        facts = merge_facts(self.all_kept)
        files: dict[str, tuple[dict, str]] = {}
        for month in self.months:
            files[f"spike diary {month}.md"] = render_diary(
                month, [claim for claim in self.all_kept if claim.month == month],
                self.per_month.get(month, {}).get("chats", 0), self.day, questions)
        files["spike facts digest.md"] = render_digest(facts, self.months, self.day)
        files["spike gist.md"] = render_gist(questions, facts, self.all_kept, self.months,
                                             self.day)
        files["spike claims to label.md"] = render_labels(self.all_checked, self.day)
        return facts, files

    def run_record(self, questions_dropped: list[str]) -> dict:
        """Return the run record: the counts, costs, claims and drops that the README reads."""
        return {"day": self.day, "vault": str(self.vault), "months": self.months,
                "per_month": self.per_month, "stats": dict(self.stats),
                "costs": dict(self.costs), "spent_on_ledger": self.budget.spent(),
                "cap": self.request.cap_usd, "error": self.error,
                "questions_dropped": questions_dropped,
                "claims": [claim.to_dict() for claim in self.all_checked],
                "dropped": [claim.to_dict() for claim in self.all_dropped],
                "month_table": self.counts_by_month, "excluded_topics": len(self.topics),
                "stale_chats": len(self.stale),
                "codex_chats": sum(1 for chat in self.kept_chats if chat.source == "codex"),
                "filter_runs": guards.load_json(self.pstate / dream.filter.FILTER_RUNS, []),
                "models": {"extract": EXTRACT_MODEL, "check": CHECK_MODEL, "gist": CHECK_MODEL,
                           "filter": dream.filter.FILTER_MODEL}}

    def write_notes(self, files: dict[str, tuple[dict, str]]) -> int:
        """Check the notes against the writing bans, then print them or write them as new files."""
        hits = {name: check_written(body) for name, (_, body) in files.items()}
        hits = {file_name: found for file_name, found in hits.items() if found}
        if hits:
            self.say(f"reflect: writing-rule hits in the output: {hits}")
        notes_folder = self.request.output_dir
        if self.request.dry_run or notes_folder is None:
            for name, (_, body) in files.items():
                print(f"===== {name}\n{body}")
            self.say(f"reflect: dry run, nothing written; ${self.budget.spent():.4f} of "
                     f"${self.budget.cap:.2f} spent")
            return 0
        self.check_stops()
        written = write_new(Path(notes_folder), files)
        self.say(f"reflect: wrote {len(written)} notes to {notes_folder}; "
                 f"${self.budget.spent():.4f} of ${self.budget.cap:.2f} spent on profile work "
                 f"on {self.day}")
        return 0


def ban_text(text: str, quotes: list[dict]) -> str:
    """Return the words in a claim that the writing bans apply to.

    `[[links]]` are taken out (a chat's title isn't the claim's words), and so is a quoted span, but
    only when it's inside one of the claim's own checked quotes (the user's words, kept exactly). An
    unchecked quoted span still counts.
    """
    text = digest._LINK_RX.sub(" ", text)
    pool = [norm(quote.get("quote", "")) for quote in quotes]

    def own(span: str) -> bool:
        """Return whether a quoted span sits inside one of the claim's checked quotes."""
        normalized = norm(clean_quote(span))
        return bool(normalized) and any(pieces_in([normalized], checked_quote)
                                        for checked_quote in pool)

    parts, last = [], 0
    for start, end, span in quote_spans(text):
        parts += [text[last:start], " " if own(span) else text[start:end]]
        last = end
    parts.append(text[last:])
    return "".join(parts)


def claim_hits(text: str, quotes: list[dict]) -> list[str]:
    """Return the writing-ban hits in a claim's text, once its own checked quotes are left out."""
    return propose.prose_hits({"text": ban_text(text, quotes)})


def tidy_outside_links(text: str) -> str:
    """Fix dashes like propose.tidy does, everywhere except inside `[[links]]`.

    A chat's name can hold a dash, and the link must keep it to still point at the chat.
    """

    def fix(piece: str) -> str:
        """Turn each dash in a piece of text into a spaced hyphen."""
        return re.sub(r"\s*[" + propose.DASHES + r"]\s*", " - ", piece)

    parts, last = [], 0
    for match in digest._LINK_RX.finditer(str(text or "")):
        parts += [fix(text[last:match.start()]), match.group(0)]
        last = match.end()
    parts.append(fix(str(text or "")[last:]))
    return "".join(parts).strip()


def reword_claims(claims: list[Claim], month: str, cache: Path,
                  access: dream.filter.ModelAccess,
                  rules: ClaimRules) -> tuple[list[Claim], list[Claim], list[Claim], float]:
    """Reword the claims that break the writing bans, and return (kept, held, dropped, cost).

    This is propose.reword's pass, cached like the other calls so a rerun gets the same words. One
    call rewrites the claims whose text breaks a ban, and any still failing, or whose links the
    reword changed, is held. A reworded claim goes through rule_drop again, and one it drops is
    in the third list. A failed call raises ProposeError: that fails the run, and the claims are
    never counted as held by the writing rules.
    """
    bad = [claim for claim in claims if claim_hits(claim.text, claim.quotes)]
    if not bad:
        return claims, [], [], 0.0
    lines = ["Rewrite these so they follow the writing rules. Keep the meaning and the facts, and "
             "keep every [[link]] exactly as written. Return every item with its id.\n\n",
             propose.WRITING_RULES, "\n"]
    for position, claim in enumerate(bad):
        lines.append(json.dumps({"id": str(position), "reason": "", "description": "",
                                 "text": claim.text,
                                 "broken rules": claim_hits(claim.text, claim.quotes)},
                                ensure_ascii=False) + "\n")
    try:
        reword = ModelCall(f"{month} reword", "".join(lines), propose.REWORD_SCHEMA,
                           REWORD_CALL_USD)
        output, cost, _ = cached_call(cache, reword, access)
    except propose.ProposeError as error:
        raise propose.ProposeError(f"the reword call failed: {error}") from error
    fixed = {str(item.get("id")): item for item in output.get("items") or []}
    held, ruled = [], []
    for position, claim in enumerate(bad):
        new = tidy_outside_links(
            (fixed.get(str(position)) or {}).get("text", "")).replace("\n", " ")
        hits = claim_hits(new or claim.text, claim.quotes)
        if (new and not hits and sorted(digest._LINK_RX.findall(new))
                != sorted(digest._LINK_RX.findall(claim.text))):
            claim.dropped = "writing rules: the reword changed a link"
            held.append(claim)
        elif new and not hits:
            claim.text = new
            why = rule_drop(claim, rules, links=True)
            if why:
                claim.dropped = why
                ruled.append(claim)
        else:
            claim.dropped = "writing rules: " + ", ".join(hits)
            held.append(claim)
    gone = {id(claim) for claim in held + ruled}
    return [claim for claim in claims if id(claim) not in gone], held, ruled, cost


def count_noun(count: int, word: str) -> str:
    """Return "1 fact" or "3 facts", depending on the count."""
    suffix = "" if count == 1 else "s"
    return f"{count} {word}{suffix}"


def kept_count(record: dict, *kinds: str) -> int:
    """Return how many kept claims in the run record have one of these kinds."""
    return sum(1 for claim in record["claims"]
               if claim["status"] in KEEP and claim["kind"] in kinds)


def readme_files(record: dict) -> list[str]:
    """Return the README's title, what the spike did and the list of the notes it wrote."""
    day = record["day"]
    return [f"# Profile spike, {day}\n\n",
            "What the profile spike did, "
            "run on a copy of the vault. Nothing here changed any other note, and nothing went "
            f"into `{PROFILE_REL}/`.\n\n",
            "## Files\n\n",
            "".join(f"- [[spike diary {month}]]: the diary entry for {month}\n"
                    for month in record["months"]),
            "- [[spike facts digest]]: one box per fact that passed both checks\n",
            "- [[spike gist]]: what's new and the questions\n",
            "- [[spike claims to label]]: every claim that passed the quote check, with the "
            "fact-checker's verdict, ready for your labels\n\n"]


def readme_counts(record: dict, scores: dict, kept_note_paths: set[str],
                  fact_count: int) -> list[str]:
    """Return the README's Counts section, from the run record and the filter's scores."""
    stats = record["stats"]
    scored = sum(1 for note_path in scores if note_path in kept_note_paths)
    about = sum(1 for note_path, entry in scores.items()
                if note_path in kept_note_paths and dream.filter.reads_chat(entry))
    checker = {key[len("checker "):]: value for key, value in stats.items()
               if key.startswith("checker ")}
    return ["## Counts\n\n",
            f"- Chats scored by the filter: {scored} "
            f"(of {len(kept_note_paths)} kept chats in the copy); "
            f"{about} of them scored {dream.filter.PROFILE_MIN} or more and were labelled yours.\n",
            f"- Skipped because they changed or were scored by an older filter: "
            f"{record.get('stale_chats', 0)} (run dream.filter again to rescore them).\n",
            f"- Months picked: {', '.join(record['months'])}. The rule, set before any scores were "
            f"seen: the 3 months in a row with the most chats about you, and a tie goes to the "
            f"more recent run.\n",
            "".join(f"    - {month}: {figures.get('about', 0)} chats about you, "
                    f"{figures.get('chats', 0)} read, "
                    f"{figures.get('kept', 0)} claims kept\n"
                    for month, figures in record["per_month"].items()),
            f"- Claims extracted: {stats.get('extracted', 0)} "
            f"(quotes checked: {stats.get('quotes', 0)}, "
            f"quotes not found: {stats.get('quotes failed', 0)}).\n",
            f"- Dropped by the quote check: {stats.get('dropped by quote check', 0)} claims.\n",
            f"- Dropped by the other script rules (2-chat floor, motive or feeling words, "
            f"rejected list, excluded topics): {stats.get('dropped by rules', 0)}; held by the "
            f"writing rules: "
            f"{stats.get('held by writing rules', 0)}; "
            f"repeats merged: {stats.get('merged repeats', 0)}.\n",
            "- Fact-checker verdicts: "
            + (", ".join(f"{status} {count}" for status, count in sorted(checker.items()))
               or "none")
            + ".\n",
            f"- Kept: {count_noun(fact_count, 'fact')} in the digest, "
            f"{count_noun(kept_count(record, 'did'), 'observation')}, "
            f"{count_noun(kept_count(record, 'interpretation'), 'interpretation')}, "
            f"{count_noun(kept_count(record, 'unknown', 'contradiction'), 'open item')}.\n",
            f"- Questions in the gist: {stats.get('questions kept', 0)} "
            f"(dropped by the question checks: {stats.get('questions dropped', 0)}).\n\n"]


def readme_cost(record: dict) -> list[str]:
    """Return the README's Cost section: each stage's cost, the filter's and the ledger line."""
    filter_cost = sum(float(filter_run.get("cost") or 0)
                      for filter_run in record.get("filter_runs") or [])
    return ["## Cost\n\n",
            "The calls behind these notes, by stage (a cached answer counts what it cost when it "
            "was paid for):\n\n",
            "".join(f"- {stage}: ${cost:.4f}\n" for stage, cost in record["costs"].items()),
            f"- filter (every run on this copy): ${filter_cost:.4f}\n",
            f"- On the spend ledger line `{dream.filter.spend_key(record['day'])}`, which also "
            f"holds trial runs while the spike was being tuned: "
            f"${record['spent_on_ledger']:.4f} of a ${record['cap']:.2f} cap.\n",
            f"- Models: extract {record['models']['extract']}, fact-check and gist "
            f"{record['models']['check']}, filter {record['models']['filter']}.\n\n"]


def readme_unverified(record: dict, record_path: Path) -> list[str]:
    """Return the README's section on what isn't verified, and where the run record is."""
    return ["## What isn't verified\n\n",
            "- The fact-checker is a model. It hasn't been run against a gold set of claims you "
            "labelled, so its false alarm rate is unknown. Your labels in "
            "[[spike claims to label]] are that gold set.\n",
            "- The quote check proves the words are in your turn of that chat. It doesn't prove "
            "the claim reads them right; that's the fact-checker's job and yours.\n",
            "- The filter's scores are from a cheap model and weren't checked by hand. A chat it "
            "scored low never reached the extractor.\n",
            "- Other people's chats that weren't sorted yet are kept out only by the filter's "
            "`whose` label and the People notes.\n",
            "- No web checks were run (dates, companies, schools) in this spike.\n",
            f"- The exclusion list (`BONSAI_STATE/{dream.filter.EXCLUDE_FILE}`) "
            + ("was empty for this run, so health and other personal facts you stated plainly in a "
               "chat were kept. Add topics there to keep them away from the model next time.\n"
               if not record.get("excluded_topics") else
               f"held {record['excluded_topics']} topics.\n"),
            ("- The comparison with Codex's own reflections wasn't run: there are no Codex chat "
             "notes in the copy yet.\n"
             if not record.get("codex_chats") else ""),
            "- A chat's turns go to the month they're dated in, so a chat picked up again months "
            "later gives only its in-month turns to each month.\n",
            "- Quotes are your words exactly as captured, so they skip the writing rules.\n",
            f"- The run record with every claim, verdict and drop reason is in BONSAI_STATE, at "
            f"`{record_path}`.\n"]


def render_readme(record: dict, scores: dict, kept_note_paths: set[str], fact_count: int,
                  record_path: Path) -> tuple[dict, str]:
    """Return the run's README as (frontmatter, body): files, counts, costs and what isn't verified.

    The numbers come from the run record, and the scores say how many chats the filter scored.
    """
    day = record["day"]
    meta = {"title": f"Profile spike {day}", "date": day, "type": "report", "source": "agent",
            "visibility": "private", "tags": ["profile", "spike"]}
    body = (readme_files(record) + readme_counts(record, scores, kept_note_paths, fact_count)
            + readme_cost(record) + readme_unverified(record, record_path))
    return meta, "".join(body)


def main(argv: list[str] | None = None) -> int:
    """Run the command line, and return the exit code.

    The first paragraph of the module docstring is the --help text.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="python -m dream.reflect",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--vault", help="read this vault instead of BONSAI_VAULT (a copy)")
    parser.add_argument("--from", dest="first", help="first month, YYYY-MM")
    parser.add_argument("--to", dest="last", help="last month, YYYY-MM")
    parser.add_argument("--pick", type=int,
                        help="pick this many months in a row from the filter's scores")
    parser.add_argument("--out", help="the folder the notes go in (new files only)")
    parser.add_argument("--cap-usd", type=float,
                        help="dollar cap for profile work on this day (required)")
    parser.add_argument("--max-chats", type=int, default=MAX_CHATS, help="chats read per month")
    parser.add_argument("--dry-run", action="store_true",
                        help="call the models but print the notes, write nothing")
    args = parser.parse_args(argv)
    months = None
    if args.first or args.last:
        if (not (args.first and args.last)
                or not all(real_month(month) for month in (args.first, args.last))):
            parser.error("--from and --to go together, as YYYY-MM with a month from 01 to 12")
        if args.first > args.last:
            parser.error(f"--from {args.first} comes after --to {args.last}")
        months = dream.filter.months_between(args.first, args.last)
    elif not args.pick:
        parser.error("pass --from and --to, or --pick N")
    try:
        settings = config.load()
    except config.ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    return run(settings, SpikeRequest(
        vault=Path(args.vault) if args.vault else None, months=months, pick=args.pick,
        output_dir=Path(args.out) if args.out else None, cap_usd=args.cap_usd,
        max_chats=args.max_chats, dry_run=args.dry_run))


if __name__ == "__main__":
    sys.exit(main())
