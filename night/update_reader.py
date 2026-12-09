"""Find the chat notes the daily update may read, and read the user's own turns of one day.

Every note the update reads or quotes goes through here, so the skip rules live in one place and
are the ones the index and the dream already use: paths that are off limits (as spelled and as
they really resolve, so a junction into the archive is refused), text that isn't valid UTF-8 or
whose frontmatter can't be read the same way twice (a duplicate key), `excluded` and diary notes,
drafts and notices, a `visibility` that isn't one plain known word, chats someone else wrote
(`written_by: other`, or marked by the dream filter when its sidecar has them) and notes that name
a topic in `profile-exclude.txt`.

A chat with an ambiguous turn split is counted and never read, since its turns can't be told
from an answer's text. The user's turns come from `common/turns.py`, which drops the `>` lines
that quote an answer back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

import dream.filter
from common import config, notes
from common.scrub import scrub_text
from common.turns import parse_turns
from dream import collect, propose
from index import chunking

HEAD_LIMIT = 16_384         # The most characters read from a note to find its frontmatter.
TURN_LIMIT = 3_000          # One pasted-in turn is cut here so it can't fill the prompt alone.
TITLE_LIMIT = 120
CREATIVE = "creative"
NOTE_ERRORS = (OSError, ValueError, yaml.YAMLError)
RULE_ERRORS = (OSError, ValueError, AttributeError)
# The frontmatter keys the rules read. The strict and the lenient reading must agree on every one.
RULE_KEYS = ("visibility", "written_by", "type", "excluded", "status", "source", "tags")


class RulesUnreadable(RuntimeError):
    """Say the filter's scores or profile-exclude.txt couldn't be read, so nothing may be read."""


@dataclass(frozen=True)
class ChatHead:
    """Hold one chat note's path, source folder and frontmatter, with no body read."""

    path: Path
    note_path: str
    source: str
    meta: dict
    modified: float


@dataclass(frozen=True)
class ReadableNote:
    """Hold a note that passed every skip rule: its real path in the vault, text and author."""

    note_path: str
    meta: dict
    body: str
    visibility: str
    override: str


@dataclass
class DayChat:
    """Hold one chat's heading for the prompt and source with the user's turns of one day.

    The label is the chat's title, or "a creative chat" for a creative chat, since a title can
    give away the story. The turns are scrubbed and cut.
    """

    label: str
    source: str
    override: str
    turns: list[str] = field(default_factory=list)


@dataclass
class DayTurns:
    """Hold the user's turns of one day by chat, oldest chat first, and how many were held back."""

    chats: list[DayChat] = field(default_factory=list)
    held_turns: int = 0

    def turn_count(self) -> int:
        """Return how many turns the chats hold."""
        return sum(len(chat.turns) for chat in self.chats)


def shorten_to_one_line(text: str, limit: int) -> str:
    """Return the text scrubbed of keys, then on one line with its dashes tidied and cut to a limit.

    The scrub comes first, so a cut can't leave half a key that no pattern recognizes.
    """
    return " ".join(propose.tidy(scrub_text(text)).split())[:limit]


def plain_visibility(meta: dict) -> str | None:
    """Return the note's visibility, "private" when it has none, or None when it isn't a known word.

    A list, a mapping or an unknown word makes the note unreadable instead of private, because a
    creative chat marked `[creative]` must never read as private.
    """
    value = meta.get("visibility", "private")
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if value in collect.VISIBILITIES else None


class ChatReader:
    """Read chat notes for the daily update, under the skip rules in this module's docstring."""

    def __init__(self, settings: config.Config, yesterday: str, say: Callable[[str], None]):
        """Remember the vault, the state folder, the day to read and where to log what's held."""
        self.vault = Path(settings.vault)
        self.state = Path(settings.state)
        self.yesterday = yesterday
        self.say = say
        self.heads: list[ChatHead] | None = None
        self.marked: set[str] | None = None
        self.scores: dict = {}
        self.topics: list[str] = []
        self.rules_error = ""
        try:
            self.real_vault: Path | None = self.vault.resolve(strict=True)
        except (OSError, RuntimeError):
            self.real_vault = None

    def load_rules(self) -> None:
        """Load the filter's scores and the excluded topics together, once, or fail closed.

        Both are loaded into locals and kept only when both worked, so a topics file that can't be
        read (UTF-16 from Notepad, a sync lock) never leaves the topics empty for the rest of the
        run, and it raises RulesUnreadable on that call and every later one, after one log line.
        """
        if self.rules_error:
            raise RulesUnreadable(self.rules_error)
        if self.marked is not None:
            return
        try:
            profile = dream.filter.profile_state(self.state, self.vault, self.vault)
            scores = dream.filter.load_scores(profile)
            marked = dream.filter.other_author_paths(scores)
            topics = dream.filter.exclude_topics(self.state)
        except RULE_ERRORS as error:
            self.rules_error = type(error).__name__
            self.say("warning, the filter's scores or profile-exclude.txt couldn't be read "
                     f"({self.rules_error}), so no note is read and every proposal is held back")
            raise RulesUnreadable(self.rules_error) from error
        self.scores, self.marked, self.topics = scores, marked, topics

    def is_vouched(self, note: ReadableNote) -> bool:
        """Say whether a chat is known to be the user's: their `written_by` or a clean score.

        A chat the filter never scored could have been typed by someone else, since the dream's
        reading doesn't check, and a score for an older version of the chat or of the filter
        says nothing about the text now, so only a score for this text, without the other-author
        mark, vouches for it.
        """
        self.load_rules()
        if note.override == "user":
            return True
        entry = self.scores.get(note.note_path)
        if not isinstance(entry, dict) or entry.get("written_by_other") is not False:
            return False
        return dream.filter.is_current(entry, dream.filter.chat_hash(note.meta, note.body))

    def topic_in(self, text: str) -> bool:
        """Say whether the text names a topic the user excluded.

        A hyphen or an underscore counts as a space on both sides, so the topic `garden-plans`
        matches the file name `garden-plans-2026` and the words "garden plans 2026".
        """
        self.load_rules()
        spaced = re.sub(r"[-_]+", " ", text)
        topics = [*self.topics, *(re.sub(r"[-_]+", " ", topic) for topic in self.topics)]
        return any(dream.filter.excluded_topic(candidate, topics) for candidate in (text, spaced))

    def chat_heads(self) -> list[ChatHead]:
        """Return every chat note's frontmatter, read once and kept, leaving out refused paths.

        Only the top of each note is read, and its own dates are used and never the file's times,
        because a sync client changes those when it syncs. The file's time is kept only to order
        notes that share a date.
        """
        if self.heads is not None or self.real_vault is None:
            return self.heads or []
        heads = []
        for path in dream.filter.chat_files(self.vault):
            note_path = collect.rel_path(self.vault, path)
            if chunking.off_limits(note_path) or not chunking.real_path_allowed(self.real_vault,
                                                                                path):
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    meta, _ = notes.parse(handle.read(HEAD_LIMIT))
                modified = path.stat().st_mtime
            except NOTE_ERRORS:
                continue
            relative = path.relative_to(self.vault / notes.CHATS_DIR)
            source = relative.parts[0] if len(relative.parts) > 1 else ""
            heads.append(ChatHead(path, note_path, source, meta, modified))
        self.heads = heads
        return heads

    def open_note(self, path: Path) -> ReadableNote | None:
        """Return the note when it passes every skip rule, or None when it must not be read."""
        if self.real_vault is None:
            return None
        try:
            spelled_path = collect.rel_path(self.vault, path)
            _, note_path = chunking.real_note_path(self.real_vault, path)
        except (ValueError, chunking.PathRefused):
            return None
        if chunking.off_limits(spelled_path):
            return None
        try:
            text = chunking.decode(Path(path).read_bytes())
        except OSError:
            return None
        if chunking.skip_reason(text) is not None:
            return None
        return self.judge(note_path, text)

    def judge(self, note_path: str, text: str) -> ReadableNote | None:
        """Apply the rules that need the note's frontmatter, and return the note or None.

        The frontmatter is read both ways, and a note whose two readings differ on any key the
        rules use is refused, since one reading could say creative or someone else's where the other
        says plain private.
        """
        self.load_rules()
        try:
            meta, body = notes.parse(text)
            lenient, _ = notes.parse_lenient(text)
        except NOTE_ERRORS:
            return None
        if [meta.get(key) for key in RULE_KEYS] != [lenient.get(key) for key in RULE_KEYS]:
            return None
        visibility = plain_visibility(meta)
        if visibility is None or collect.skip_note(meta) or collect.skip_note(lenient):
            return None
        override = collect.author_override(meta, note_path)
        if collect.is_written_by_someone_else(override, note_path, self.marked or set()):
            return None
        if self.topic_in(f"{meta.get('title') or ''}\n{body}"):
            return None
        return ReadableNote(note_path, meta, body, visibility, override)

    def is_recent(self, head: ChatHead) -> bool:
        """Say whether a note's own dates allow a turn from yesterday, since a note is never older.

        A note whose `captured` and `updated` are both before yesterday can't hold a turn of that
        day, and this cheap look keeps the full read to a few notes.
        """
        newest = max(collect.day_of(head.meta.get("captured")),
                     collect.day_of(head.meta.get("updated")))
        return newest >= self.yesterday

    def is_new_capture(self, head: ChatHead) -> bool:
        """Say whether a note was captured yesterday and holds yesterday's chat, new or continued.

        A note captured yesterday whose chat last changed before then came from a backfill of old
        chats, so it isn't counted.
        """
        meta = head.meta
        if collect.day_of(meta.get("captured")) != self.yesterday:
            return False
        newest = max(collect.day_of(meta.get("created")), collect.day_of(meta.get("updated")))
        return newest >= self.yesterday

    def day_turns(self) -> DayTurns:
        """Return the user's own turns dated yesterday, grouped by chat, in the order they happened.

        Notes are ordered by the date of their last change and then by the file's time, since a
        note's own dates carry no hour. A chat's ambiguous turns are counted and not read.
        """
        day_turns = DayTurns()
        recent = [head for head in self.chat_heads() if self.is_recent(head)]
        recent.sort(key=lambda head: (collect.day_of(head.meta.get("updated")), head.modified,
                                      head.note_path))
        for head in recent:
            note = self.open_note(head.path)
            if note is not None:
                self.add_chat(day_turns, head, note)
        if day_turns.held_turns:
            self.say(f"{day_turns.held_turns} turns of {self.yesterday} were held back "
                     "because their chat can't be split into turns for certain")
        return day_turns

    def add_chat(self, day_turns: DayTurns, head: ChatHead, note: ReadableNote) -> None:
        """Add one note's turns dated yesterday to the day's turns, holding back ambiguous ones."""
        parsed = parse_turns(note.body, note.meta.get("message_count"))
        dated = [turn for turn in parsed.turns if turn.date == self.yesterday]
        if parsed.ambiguous:
            day_turns.held_turns += len(dated)
            return
        day_turns.held_turns += sum(1 for turn in dated if turn.ambiguous)
        mine = [scrub_text(turn.you)[:TURN_LIMIT] for turn in dated
                if not turn.ambiguous and turn.you.strip()]
        if not mine:
            return
        title = shorten_to_one_line(str(note.meta.get("title") or head.path.stem), TITLE_LIMIT)
        if self.topic_in(title):
            return
        label = "a creative chat" if note.visibility == CREATIVE else title
        day_turns.chats.append(DayChat(label, head.source, note.override, mine))
