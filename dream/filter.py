"""Score each kept chat for "does it say something about the user", the first step of the profile.

    python -m dream.filter --vault <copy> --cap-usd 1.50     score every chat not scored yet
    python -m dream.filter --vault <copy> --limit 15         a small smoke run
    python -m dream.filter --vault <copy> --table            print the per-month table, no calls

What gets scored: every chat note under `3 Resources/chats/` (so nothing under `4 Archive/`), minus
notes with `excluded:` set, drafts and capture notices (collect.skip_note), and chats that match a
topic in `BONSAI_STATE/profile-exclude.txt` (one topic per line, `#` comments). Excluded topics
never reach the model.

What the model sees: the title and the user's own turns (the "You" turns, trimmed, quoted answer
lines left out), plus the People and Profile notes (vault_context) so it can tell
someone else's homework from the user's chat. The answers are never shown. It returns, per chat:

    score   0 to 10, how much the chat says about the user (who they are, what they want, how they
            work, their taste, their history). Someone else's chat is 0.
    whose   user | other | unclear
    written_by_other
            true when the person typing the "You" turns is someone other than the user (a different
            student or a relative on their account), false for every chat the user wrote, pasted-in
            text and talk about their family included
    reason  one short line, and for a marked chat what shows it

Scores go to a sidecar, `<vault state>/profile/scores.json`, keyed by the note path, with the
note's hash, so a chat is scored again only when it changes. Nothing is written into the notes,
so the mark `written_by_other` lives in the sidecar too, set by the script from the model's answer.
A marked chat keeps its own score and whose, and the mark alone keeps it out. The user overrules the
mark by hand with a `written_by: user` or `written_by: other` line in the chat's frontmatter
(collect.author_override): `user` reads the chat as if the filter hadn't marked it, so its score
decides, and `other` leaves it out whatever the filter said. The filter only reads that line and
never writes it. The mark is for old chats from when the user shared their account, and new chats
are theirs. A marked chat is left out of the profile replay, the blind A/B's two arms and the
stability check, and each of those logs how many it skipped. A run ends by listing every marked
chat with its month and the model's reason, so a false mark shows without opening the sidecar. The
sidecar is saved after every call, so a failed run never pays twice.

The call is propose.call (pinned model, no tools, no MCP, no settings, no session, JSON schema, a
dollar cap), on the cheap model FILTER_MODEL. Its cost goes on the spend ledger line
"<day> profile", shared with dream.reflect, so the profile work has one cap.

It exits with 0 when it finished, 1 when it failed and 2 when a guard refused.
"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from common import config
from common.notes import CHATS_DIR, parse, read_note
from common.scrub import scrub_text
from common.turns import parse_turns, split_turn
from dream import collect, guards, propose
from index import chunking

FILTER_MODEL = "claude-haiku-5-5"   # The current Haiku on 2026-11-19.
BATCH_CHATS = 20
MAX_CALL_USD = 0.25
SPEND_KEY = "{day} profile"
PROFILE_DIR = "profile"
SCORES = "scores.json"
FILTER_RUNS = "filter-runs.json"   # One record per run: when, how many it scored, the cost.
EXCLUDE_FILE = "profile-exclude.txt"
WHOSE = ("user", "other", "unclear")
MAX_REASON_CHARS = 200
# Chosen before any scores were seen (2026-11-19): a chat is "about the user" when it's the user's
# (whose = user) and scores PROFILE_MIN or more. dream.reflect reads only those.
PROFILE_MIN = 5
# Bump this when the filter's prompt or answer changes, so every chat is scored again: a score from
# an older version is stale (to_score). Version 2 added `written_by_other`.
FILTER_VERSION = 2

INSTRUCTIONS = """\
You score chats from the user's AI chat accounts. For each chat, say how much the user's own side
of it says about the user: who they are, what they want, how they work, their taste, their history,
their plans and decisions. Use they/them for the user.

score, 0 to 10:
- 0: nothing about the user, or it's someone else's chat (see the People notes below).
- 1 to 3: a lookup or task with only a small hint about the user (a tool they use, a topic).
- 4 to 6: shows what the user works on, makes or likes, in some detail.
- 7 to 10: the user says things about themself: their goals, choices, working rules, likes and
  dislikes, background or history.
whose: user, other (a person from the People notes, or clearly not the user), or unclear.
written_by_other: true only when the person typing the "You" turns is someone other than the user:
a different student, or a relative or friend using their account, who writes in the first person
about an age, school or name that isn't the user's (a high-school student's courses, someone else's
homework). False for every chat the user wrote. That includes a chat where they paste in someone
else's text (an email, a job post, a friend's essay to edit, a story sample) and a chat where they
talk about their family in their own voice ("my uncle..."), because the user is the one writing.
False when you can't tell.
reason: one short line naming what decided it (a topic, a phrase), and for written_by_other true
what shows it.

Only the user's side of each chat is shown (the "You" turns, trimmed); the answers are left out.
Return one item for each chat, with its key (C1, C2...).
"""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chats"],
    "properties": {
        "chats": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["key", "score", "whose", "written_by_other", "reason"],
                "properties": {
                    "key": {"type": "string"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 10},
                    "whose": {"type": "string", "enum": list(WHOSE)},
                    "written_by_other": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


# --- shared with dream.reflect -----------------------------------------------------------------

def spend_key(day: str) -> str:
    """Return the spend ledger key for a day's profile work, "<day> profile"."""
    return SPEND_KEY.format(day=day)


@dataclass
class ModelAccess:
    """Hold what every model call of a profile run needs: the budget, where claude runs and how.

    `runner` is the fake claude a test passes (None runs the real one), `stop` raises
    guards.Refused when a STOP file is there, and `log` takes each progress line.
    """

    budget: guards.Budget
    cwd: Path
    runner: propose.Runner | None = None
    stop: Callable[[], None] | None = None
    log: Callable[[str], None] = print

    def call(self, prompt: str, schema: dict, model: str,
             max_call_usd: float) -> tuple[dict, float, list[str]]:
        """Make one propose.call under this budget, and return its output, cost and models."""
        return propose.call(prompt, schema, self.budget, self.cwd, self.runner, self.stop,
                            model=model, max_call_usd=max_call_usd)


def profile_state(state: Path, vault: Path, real_vault: Path) -> Path:
    """Return the profile state folder, `<vault state>/profile/`.

    That's dream/profile for the real vault and dream/copy-<id>/profile for a copy.
    """
    return guards.vault_state_dir(state, vault, real_vault) / PROFILE_DIR


def profile_lock(state: Path, now: datetime.datetime | None = None) -> guards.Lock:
    """Return a lock of its own for profile runs, BONSAI_STATE/profile/lock.

    Profile runs then never block the night job, and two profile runs never overlap.
    """
    lock = guards.Lock(state, now)
    lock.path = Path(state) / PROFILE_DIR / "lock"
    return lock


def check_stops(state: Path, vault: Path, real_vault: Path) -> None:
    """Raise Refused when a dream STOP file is there, for the vault being read or the real vault."""
    guards.check_stop(state, vault)
    guards.check_stop(state, real_vault)


def exclude_topics(state: Path) -> list[str]:
    """Return the excluded topics from BONSAI_STATE/profile-exclude.txt, in lower case.

    There's one topic per line, and `#` starts a comment.
    """
    path = Path(state) / EXCLUDE_FILE
    if not path.is_file():
        return []
    topics = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = " ".join(line.split("#", 1)[0].split())
        if line:
            topics.append(line.lower())
    return topics


def excluded_topic(text: str, topics: list[str]) -> str | None:
    """Return the first excluded topic found in `text`, or None.

    Topics match as whole words in any case, with whitespace collapsed on both sides, so a topic
    wrapped over two lines still counts.
    """
    if not topics:
        return None
    low = " ".join(text.split()).lower()
    for topic in topics:
        topic = " ".join(topic.split()).lower()
        if topic and re.search(r"(?<!\w)" + re.escape(topic) + r"(?!\w)", low):
            return topic
    return None


_HEADING_RX = re.compile(r"^(#{1,6})\s")
_BULLET_RX = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s")
_FENCE_RX = re.compile(r"^\s*(```|~~~)")


def _plain(line: str) -> bool:
    """Return whether a line carries on the block above it: no blank, heading, bullet or fence."""
    return bool(line.strip()) and not (_HEADING_RX.match(line) or _BULLET_RX.match(line)
                                       or _FENCE_RX.match(line))


def _blocks(text: str) -> list[tuple[str, int, list[str]]]:
    """Split markdown into (kind, level, lines) blocks.

    The kinds are "heading" (level 1 to 6), "bullet" (its indent is the level, and it holds the
    bullet line plus the plain lines after it), "para" (its indent, and a run of plain lines or a
    whole fenced code block) and "blank".
    """
    blocks: list[tuple[str, int, list[str]]] = []
    lines = text.split("\n")
    position = 0
    while position < len(lines):
        line = lines[position]
        indent = len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())
        fence = _FENCE_RX.match(line)
        if fence:
            end = position + 1
            while end < len(lines) and not lines[end].strip().startswith(fence.group(1)):
                end += 1
            blocks.append(("para", indent, lines[position:end + 1]))
            position = end + 1
            continue
        if not line.strip():
            blocks.append(("blank", 0, [line]))
            position += 1
            continue
        heading = _HEADING_RX.match(line)
        if heading:
            blocks.append(("heading", len(heading.group(1)), [line]))
            position += 1
            continue
        end = position + 1
        while end < len(lines) and _plain(lines[end]):
            end += 1
        blocks.append(("bullet" if _BULLET_RX.match(line) else "para", indent, lines[position:end]))
        position = end
    return blocks


def find_section_end(blocks: list[tuple[str, int, list[str]]], position: int, level: int) -> int:
    """Return the position of the next heading at `level` or higher, or where the blocks end."""
    while position < len(blocks) and not (blocks[position][0] == "heading"
                                          and blocks[position][1] <= level):
        position += 1
    return position


def find_sub_items_end(blocks: list[tuple[str, int, list[str]]], position: int, level: int) -> int:
    """Return the position after a bullet's sub-items, the blocks indented deeper than `level`.

    Blank lines between sub-items belong to the bullet, and blank lines after the last one don't.
    """
    while True:
        end = position
        while end < len(blocks) and blocks[end][0] == "blank":
            end += 1
        if not (end < len(blocks) and blocks[end][0] in ("bullet", "para")
                and blocks[end][1] > level):
            return position
        position = end + 1


def redact_topics(text: str, topics: list[str]) -> str:
    """Return the markdown with the excluded topics taken out, for notes that go into a prompt.

    A bullet or paragraph that names a topic is dropped, a bullet along with its indented
    sub-items, and a heading that names one is dropped with everything under it, up to the next
    heading of the same or a higher level. Everything else stays as it was. Call it before any
    length cut, so a cut never decides what's left.
    """
    if not excluded_topic(text, topics):
        return text
    blocks = _blocks(text)
    keep: list[str] = []
    position = 0
    while position < len(blocks):
        kind, level, lines = blocks[position]
        position += 1
        if kind == "blank" or not excluded_topic("\n".join(lines), topics):
            keep += lines
        elif kind == "heading":
            position = find_section_end(blocks, position, level)
        elif kind == "bullet":
            position = find_sub_items_end(blocks, position, level)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep))


# --- reading the chats ---------------------------------------------------------------------------

MAX_TURN_CHARS = 500        # Of one "You" turn.
MAX_CHAT_CHARS = 2_500      # Of one chat's "You" turns together.
MAX_TITLE_CHARS = 150
CONTEXT_DIRS = ("2 Areas/People", "2 Areas/Profile")
MAX_CONTEXT_CHARS = 6000


def _cut(text: str, limit: int) -> str:
    """Return the text on one line, cut to `limit` characters with " [cut]" added when it was."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rstrip() + " [cut]"


def you_text(turn: str, source: str) -> str:
    """Return the user's words in one turn of a chat note.

    The turn starts with its `## n. You` heading line. The words are the lines up to the answer
    heading, with every `>` line (the quoted bit of an answer) left out. The answer heading is found
    by common.turns, which doesn't need the chat's source.
    """
    return split_turn(turn)[0]


def you_turns(body: str, source: str, message_count=None) -> tuple[str, int]:
    """Return the user's side of the chat, trimmed to MAX_CHAT_CHARS, and its number of turns."""
    chat_turns = parse_turns(body, message_count).turns
    # Without "You" headings there's no telling the user's words from the answers.
    if not chat_turns:
        return "(no turns found)", 0
    lines, size = [], 0
    for position, turn in enumerate(chat_turns):
        line = f"Turn {turn.number}: {_cut(turn.you, MAX_TURN_CHARS) or '(no text)'}"
        if lines and size + len(line) > MAX_CHAT_CHARS:
            lines.append(f"[{len(chat_turns) - position} more turns not shown]")
            break
        lines.append(line)
        size += len(line)
    return "\n".join(lines), len(chat_turns)


def chat_files(vault_root: Path) -> list[Path]:
    """Return every chat note under 3 Resources/chats/, sorted, leaving out hidden files."""
    root = Path(vault_root) / CHATS_DIR
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*.md")
                  if path.is_file() and not path.name.startswith("."))


def _context_part(folder_path: str, path: Path, topics: list[str] | None) -> str | None:
    """Return one People or Profile note as a section of the context, or None when it stays out.

    A note search never shows (index/chunking.py's off_limits, such as the rejected claims and the
    long view) stays out, because the prompt calls these notes what the user has told us.
    """
    if chunking.off_limits(f"{folder_path}/{path.name}"):
        return None
    try:
        meta, body = read_note(path)
    except Exception:
        return None
    if meta.get("excluded"):
        return None
    if topics:
        if excluded_topic(path.stem, topics):
            return None
        body = redact_topics(body, topics)
    return f"## {folder_path}/{path.stem}\n\n{body.strip()}\n"


def vault_context(vault_root, topics: list[str] | None = None) -> str:
    """Return what the user has told the vault about themself and the people in their chats.

    That is the body of each note in 2 Areas/People and 2 Areas/Profile, capped at
    MAX_CONTEXT_CHARS. It is empty when there are none.

    A note whose name holds one of the excluded `topics` is skipped, and redact_topics takes the
    topics out of the rest before the cap.
    """
    parts = []
    for folder_path in CONTEXT_DIRS:
        folder = Path(vault_root) / folder_path
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.md")):
            part = _context_part(folder_path, path, topics)
            if part is not None:
                parts.append(part)
    return "\n".join(parts)[:MAX_CONTEXT_CHARS]


def chat_hash(meta: dict, body: str) -> str:
    """Return the chat's hash, the same one collect.note_hash gives."""
    return collect.note_hash(meta, body)


@dataclass
class Chat:
    """Hold one chat to score, with the user's side of it ready for the prompt."""

    note_path: str
    source: str
    chat_id: str
    title: str
    date: str           # The created date, YYYY-MM-DD.
    stem: str
    # The chat's `sorted:` frontmatter value goes to the sidecar and never into the prompt, because
    # it says nothing about whose chat it is.
    sorted: bool
    visibility: str
    hash: str
    text: str           # the user's side, trimmed and scrubbed, for the filter prompt.
    turns: int
    key: str = ""
    author_override: str = ""   # the user's `written_by` line: "user", "other" or "".


def kept_chats(vault: Path, topics: list[str], log=print) -> tuple[list[Chat], Counter]:
    """Return the chats to score, oldest first, and counts of what was skipped and why."""
    vault = Path(vault)
    chats: list[Chat] = []
    skipped: Counter = Counter()
    for path in chat_files(vault):
        note_path = collect.rel_path(vault, path)
        try:
            meta, body = parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as error:
            log(f"filter: can't read {note_path}, so it's skipped: {type(error).__name__}")
            skipped["unreadable"] += 1
            continue
        if collect.skip_note(meta) or not meta.get("chat_id") or not meta.get("source"):
            skipped["excluded or not a chat"] += 1
            continue
        # The whole title and body, answers included, before any trim: reflect shows more of a chat
        # than the filter does, so a topic past the filter's cut must still keep the chat out.
        if excluded_topic(f"{meta.get('title') or path.stem}\n{body}", topics):
            skipped["excluded topic"] += 1
            continue
        source = str(meta["source"])
        text, turn_count = you_turns(body, source, meta.get("message_count"))
        if not turn_count:
            skipped["no turns"] += 1
            continue
        title = _cut(meta.get("title") or path.stem, MAX_TITLE_CHARS)
        date = str(meta.get("created") or meta.get("updated") or "")[:10]
        chats.append(Chat(note_path, source, str(meta["chat_id"]), scrub_text(title), date,
                          path.stem, bool(meta.get("sorted")), collect.visibility_of(meta),
                          chat_hash(meta, body), scrub_text(text), turn_count,
                          author_override=collect.author_override(meta, note_path, log)))
    chats.sort(key=lambda chat: (chat.date, chat.note_path))
    return chats, skipped


# --- scores sidecar -----------------------------------------------------------------------------

def scores_path(pstate: Path) -> Path:
    """Return the path of the scores sidecar."""
    return Path(pstate) / SCORES


def load_scores(pstate: Path) -> dict:
    """Read the scores sidecar, or return {} when there's none yet."""
    return guards.load_json(scores_path(pstate), {})


def save_scores(pstate: Path, scores: dict) -> None:
    """Write the scores sidecar."""
    guards.save_json(scores_path(pstate), scores)


def to_score(chats: list[Chat], scores: dict) -> list[Chat]:
    """Return the chats with no score yet, whose note changed since, or an older filter scored."""
    return [chat for chat in chats
            if not is_current(scores.get(chat.note_path) or {}, chat.hash)]


def is_current(entry: dict, current_hash: str) -> bool:
    """Return whether a score is for this version of the note and of the filter."""
    return entry.get("hash") == current_hash and entry.get("filter_version") == FILTER_VERSION


def other_author_paths(scores: dict) -> set[str]:
    """Return the note paths the filter marked as written by someone else."""
    return {note_path for note_path, entry in scores.items() if entry.get("written_by_other")}


def add_overrides(scores: dict, chats: list[Chat]) -> dict:
    """Return the scores with the user's `written_by` ruling added to each chat that has one.

    The sidecar never holds that line, since only the user sets it, so readers add it after they
    load the scores and before they pick chats with reads_chat.
    """
    overrides = {chat.note_path: chat.author_override for chat in chats if chat.author_override}
    return {note_path: {**entry, collect.AUTHOR_KEY: overrides[note_path]}
            if note_path in overrides else entry
            for note_path, entry in scores.items()}


def skipped_other_authors(chats: list[Chat], scores: dict, months: list[str] | None = None,
                          fresh: set[str] | None = None) -> list[str]:
    """Return the paths of the scored chats that a run leaves out as another's.

    That's every chat the user ruled `written_by: other`, and every marked chat the user didn't
    rule `written_by: user`. With `months`, only the chats that started in those months count, and
    with `fresh`, only the chats whose score is current (a stale one is left out anyway). A chat
    with no score yet is never counted, since nothing would have read it.
    """
    marked = other_author_paths(scores)
    return [chat.note_path for chat in chats
            if chat.note_path in scores
            and (months is None or chat.date[:7] in months)
            and (fresh is None or chat.note_path in fresh)
            and collect.is_written_by_someone_else(chat.author_override, chat.note_path, marked)]


def marked_report(chats: list[Chat], scores: dict) -> list[str]:
    """Return one line for each kept chat the filter marked as written by someone else.

    Each line has the chat's month, its title and the model's reason, so a false mark shows
    without opening the sidecar. The list is empty when nothing is marked.
    """
    lines = []
    for chat in chats:
        entry = scores.get(chat.note_path) or {}
        if entry.get("written_by_other"):
            lines.append(f"{entry.get('month') or chat.date[:7] or 'no date'}  {chat.title}: "
                         f"{entry.get('reason') or 'no reason given'}")
    if lines:
        lines.insert(0, f"marked as written by someone else ({len(lines)}):")
    return lines


# --- the call -----------------------------------------------------------------------------------

def build_prompt(batch: list[Chat], context: str = "") -> str:
    """Return the prompt for one batch of chats, with the People and Profile notes when given."""
    parts = [INSTRUCTIONS]
    if context:
        parts.append("\n# People and Profile notes "
                     "(what the user has told us; these override any guess)\n\n"
                     + context)
    parts.append("\n# Chats\n")
    for chat in batch:
        # The prompt leaves `sorted:` out, since it's set on unsure chats too.
        parts.append(f"\n## {chat.key}\n\ntitle: {chat.title}\n"
                     f"source: {chat.source}, started {chat.date or 'unknown'}, "
                     f"{chat.turns} turns\n\n{chat.text}\n")
    return "".join(parts)


def validate(raw: dict, batch: list[Chat], log=print) -> dict[str, dict]:
    """Return {key: {score, whose, written_by_other, reason}} for the answers that make sense.

    Unknown or repeated keys and bad values are dropped and logged, and a chat with no answer waits
    for the next run.
    """
    by_key = {chat.key: chat for chat in batch}
    answers: dict[str, dict] = {}
    seen: set[str] = set()
    for item in raw.get("chats") or []:
        key = str(item.get("key", ""))
        if key not in by_key or key in seen:
            log(f"filter: dropped an answer for key {key[:20]!r} (unknown or repeated)")
            continue
        seen.add(key)
        score, whose = item.get("score"), item.get("whose")
        if (not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 10
                or whose not in WHOSE):
            log(f"filter: dropped {key}: bad score or whose")
            continue
        written_by_other = item.get("written_by_other")
        if not isinstance(written_by_other, bool):
            log(f"filter: dropped {key}: bad written_by_other")
            continue
        answers[key] = {"score": score, "whose": whose, "written_by_other": written_by_other,
                    "reason": propose._one_line(item.get("reason", ""))[:MAX_REASON_CHARS]}
    for chat in batch:
        if chat.key not in answers:
            log(f"filter: no answer for {chat.note_path}, so it waits for the next run")
    return answers


@dataclass
class ScoreJob:
    """Hold how one scoring run saves and calls: the sidecar folder, the day and the model access.

    `context` is the People and Profile notes the prompts carry, and `batch_size` is how many
    chats go in one call.
    """

    pstate: Path
    day: str
    access: ModelAccess
    context: str = ""
    batch_size: int = BATCH_CHATS


@dataclass
class ScoreResult:
    """Hold what one scoring run did: how many chats it scored, in how many calls and at what cost.

    `error` is the first failed call's message, or None when every call worked.
    """

    scored: int = 0
    cost: float = 0.0
    models: list[str] = field(default_factory=list)
    error: str | None = None
    calls: int = 0


def score_chats(chats: list[Chat], scores: dict, job: ScoreJob) -> ScoreResult:
    """Score `chats` batch by batch, saving the sidecar after each call.

    It stops at the first failed call or when the cap runs out, and returns what the run did.
    """
    result = ScoreResult()
    models_used: set[str] = set()
    log = job.access.log
    size = job.batch_size
    groups = [chats[start:start + size] for start in range(0, len(chats), size)]
    for number, batch in enumerate(groups, 1):
        for position, chat in enumerate(batch, 1):
            chat.key = f"C{position}"
        try:
            raw, cost, models = job.access.call(build_prompt(batch, job.context), SCHEMA,
                                                FILTER_MODEL, MAX_CALL_USD)
        except propose.ProposeError as error:
            result.error = f"call {number} of {len(groups)}: {error}"
            log(f"filter: {result.error}")
            break
        result.calls += 1
        got = validate(raw, batch, log)
        for chat in batch:
            if chat.key in got:
                scores[chat.note_path] = {
                    **got[chat.key], "hash": chat.hash, "chat_id": chat.chat_id,
                    "date": chat.date, "month": chat.date[:7], "sorted": chat.sorted,
                    "model": FILTER_MODEL, "filter_version": FILTER_VERSION,
                    "scored": job.day}
        save_scores(job.pstate, scores)
        result.scored += len(got)
        result.cost += cost
        models_used.update(models)
        log(f"filter: call {number} of {len(groups)} scored {len(got)} of {len(batch)} chats, "
            f"${cost:.4f}")
    result.models = sorted(models_used)
    return result


# --- months -------------------------------------------------------------------------------------

def scored_as_user(entry: dict) -> bool:
    """Return whether a score says the chat is the user's and worth PROFILE_MIN or more."""
    return entry.get("whose") == "user" and int(entry.get("score", 0)) >= PROFILE_MIN


def about_user(entry: dict) -> bool:
    """Return whether a score says the chat is about the user.

    It's the user's, scored PROFILE_MIN or more, and not marked as written by someone else.
    """
    return scored_as_user(entry) and not entry.get("written_by_other")


def reads_chat(entry: dict) -> bool:
    """Return whether the profile reads a scored chat, with the user's `written_by` ruling if any.

    The user's ruling (added by add_overrides) decides first. "other" never reads the chat, whatever
    the filter said. "user" reads it as if the filter hadn't marked it, so its own score decides
    like any other chat's. Without a ruling, the chat is read when it's about the user.
    """
    override = entry.get(collect.AUTHOR_KEY)
    if override == "other":
        return False
    if override == "user":
        return scored_as_user(entry)
    return about_user(entry)


def month_counts(scores: dict, rels: set[str] | None = None) -> dict[str, dict]:
    """Count the scored chats, and the ones the profile reads, per month, over `rels` when given.

    The profile reads a chat by the rule of reads_chat, which honors the user's `written_by` ruling
    when `scores` carries it (add_overrides). It returns {"2025-07": {"scored": n, "about": n}},
    sorted by month.
    """
    counts: dict[str, dict] = {}
    for note_path, entry in scores.items():
        if rels is not None and note_path not in rels:
            continue
        month = str(entry.get("month") or "")
        if not re.fullmatch(r"\d{4}-\d{2}", month):
            continue
        row = counts.setdefault(month, {"scored": 0, "about": 0})
        row["scored"] += 1
        row["about"] += 1 if reads_chat(entry) else 0
    return dict(sorted(counts.items()))


def next_month(month: str) -> str:
    """Return the month after a "YYYY-MM" month."""
    year, month_number = int(month[:4]), int(month[5:7])
    next_number = 1 if month_number == 12 else month_number + 1
    return f"{year + (month_number == 12)}-{next_number:02d}"


def months_between(first: str, last: str) -> list[str]:
    """Return every month from `first` to `last`, both included."""
    months, month = [], first
    while month <= last:
        months.append(month)
        month = next_month(month)
    return months


def pick_months(counts: dict[str, dict], length: int = 3) -> list[str]:
    """Pick the run of `length` consecutive calendar months with the most chats about the user.

    The rule was set on 2026-11-19, before any scores were seen. A tie goes to the most recent run,
    and months with no chats count as 0.
    """
    if not counts:
        return []
    months = months_between(min(counts), max(counts))
    if len(months) <= length:
        return months
    best, best_sum = None, -1
    for start in range(len(months) - length + 1):
        run = months[start:start + length]
        total = sum(counts.get(month, {}).get("about", 0) for month in run)
        if total >= best_sum:   # A later run wins a tie, which is why this is >=.
            best, best_sum = run, total
    return best or []


def table(counts: dict[str, dict]) -> str:
    """Return the per-month table of scored chats and chats about the user."""
    lines = ["month    scored  about the user"]
    for month, row in counts.items():
        lines.append(f"{month}  {row['scored']:>6}  {row['about']:>6}")
    return "\n".join(lines)


# --- the run ------------------------------------------------------------------------------------

@dataclass
class ScoreRequest:
    """Hold what one run of the filter is asked to do, before any guard has looked at it.

    `limit` caps how many chats are scored, `only_table` prints the per-month table and scores
    nothing, and `runner` and `now` are what a test passes in: a fake claude and a fixed clock.
    """

    vault: Path | None = None
    cap_usd: float | None = None
    limit: int | None = None
    only_table: bool = False
    batch_size: int = BATCH_CHATS
    runner: propose.Runner | None = None
    now: datetime.datetime | None = None


def run(settings, request: ScoreRequest) -> int:
    """Score the chats not scored yet, or only print the per-month table with `only_table`.

    It returns 0 when it finished, 1 when a call failed and 2 when a guard refused.
    """
    now = request.now or datetime.datetime.now()
    state = Path(settings.state)
    state.mkdir(parents=True, exist_ok=True)
    scoring = _Scoring(settings, request, state, now)
    try:
        return scoring.run()
    except guards.Refused as error:
        scoring.say(f"filter: refused: {error}")
        return 2


@dataclass
class _Scoring:
    """Carry one filter run from its guards to its saved scores, one method for each step."""

    settings: config.Config
    request: ScoreRequest
    state: Path
    now: datetime.datetime

    def say(self, message: str) -> None:
        """Write one line to the night log."""
        guards.log(self.state, message)

    def run(self) -> int:
        """Check the guards, then score the chats under the profile lock.

        It raises guards.Refused for a missing vault or cap, a STOP file or a held lock.
        """
        request = self.request
        vault = Path(request.vault) if request.vault else self.settings.vault
        if not vault.is_dir():
            raise guards.Refused(f"no vault at {vault}")
        pstate = profile_state(self.state, vault, self.settings.vault)
        topics = exclude_topics(self.state)
        chats, skipped = kept_chats(vault, topics, self.say)
        if request.only_table:   # It only reads, so it takes no lock.
            print(table(month_counts(add_overrides(load_scores(pstate), chats),
                                     {chat.note_path for chat in chats})))
            return 0
        if request.cap_usd is None:
            raise guards.Refused("pass --cap-usd: the filter has no default cap")
        check_stops(self.state, vault, self.settings.vault)
        with profile_lock(self.state, self.now):
            return self.score_unscored(vault, pstate, topics, chats, skipped)

    def score_unscored(self, vault: Path, pstate: Path, topics: list[str], chats: list[Chat],
                       skipped: Counter) -> int:
        """Score the kept chats that have no current score, and return the exit code."""
        request = self.request
        day = self.now.date().isoformat()
        # The scores load under the lock, so another run's scores are never saved over.
        scores = load_scores(pstate)
        todo = to_score(chats, scores)
        if request.limit is not None:
            todo = todo[:max(0, request.limit)]
        self.say(f"filter: {len(chats)} chats kept ({dict(skipped) or 'none skipped'}), "
                 f"{len(todo)} to score")
        if not todo:
            self.print_results(chats, scores)
            return 0
        budget = guards.Budget(self.state, spend_key(day), request.cap_usd)
        access = ModelAccess(budget, self.state / PROFILE_DIR / "work", request.runner,
                             lambda: check_stops(self.state, vault, self.settings.vault), self.say)
        job = ScoreJob(pstate, day, access,
                       scrub_text(vault_context(vault, topics)), request.batch_size)
        result = score_chats(todo, scores, job)
        runs = guards.load_json(pstate / FILTER_RUNS, [])
        runs.append({"when": self.now.isoformat(timespec="seconds"), "scored": result.scored,
                     "calls": result.calls, "cost": round(result.cost, 6),
                     "models": result.models, "error": result.error})
        guards.save_json(pstate / FILTER_RUNS, runs)
        self.say(f"filter: scored {result.scored} chats in {result.calls} calls, "
                 f"models {result.models}, ${result.cost:.4f}; "
                 f"${budget.spent():.4f} of ${budget.cap:.2f} spent on profile work on {day}")
        self.print_results(chats, scores)
        return 1 if result.error else 0

    def print_results(self, chats: list[Chat], scores: dict) -> None:
        """Print the per-month table, then every chat marked as written by someone else."""
        print(table(month_counts(add_overrides(scores, chats), {chat.note_path for chat in chats})))
        for line in marked_report(chats, scores):
            print(line)


def main(argv: list[str] | None = None) -> int:
    """Read the command line and run the filter.

    It returns run's exit code, or 1 when the settings can't be loaded.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="python -m dream.filter",
                                 description=__doc__.split("\n\n")[0])
    parser.add_argument("--vault", help="score this vault instead of BONSAI_VAULT (a copy)")
    parser.add_argument("--cap-usd", type=float,
                    help="dollar cap for profile work on this day (required to call)")
    parser.add_argument("--limit", type=int, help="score at most this many chats")
    parser.add_argument("--batch", type=int, default=BATCH_CHATS, help="chats per call")
    parser.add_argument("--table", action="store_true", help="print the per-month table and stop")
    args = parser.parse_args(argv)
    try:
        settings = config.load()
    except config.ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    return run(settings, ScoreRequest(
        vault=Path(args.vault) if args.vault else None, cap_usd=args.cap_usd, limit=args.limit,
        only_table=args.table, batch_size=args.batch))


if __name__ == "__main__":
    sys.exit(main())
