"""Ask Claude what the new notes mean for the user's memory, and check what comes back.

One `claude -p` call per batch of sources (see collect.pack), with:

    claude -p --model claude-sonnet-5-5      pinned full model ID, no fallback model
          --tools ""                         no built-in tools
          --strict-mcp-config                no MCP servers (and so no MCP tools)
          --setting-sources ""               no user or project settings (hooks, plugins)
          --disable-slash-commands           no skills
          --no-session-persistence           the vault text isn't saved as a resumable session
          --output-format json --json-schema <SCHEMA>
          --max-budget-usd <what's left of the night's cap, rounded down to the cent>
          --system-prompt <one line>

A call whose estimated cost won't fit what's left isn't started (see call()).

The instructions and the notes go on stdin, never on the command line. The child runs in a folder
under BONSAI_STATE, so no CLAUDE.md or AGENTS.md from the repo or the vault is picked up.

The model returns proposals keyed to sources S1, S2...; validate() turns them into checked
proposals: real sources, safe paths under the PARA homes, no add over an existing note, and
`visibility` set here from the sources, never by the model. An empty answer is fine.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

from common.notes import is_reserved, is_safe_part
from common.scrub import scrub_text
from dream import digest, guards, quotes
from dream.collect import Batch, Piece, visibility_of

MODEL = "claude-sonnet-5-5"
MACHINE_NAMES = {"win": "PC", "mac": "Mac"}
DASHES = chr(0x2014) + chr(0x2013)   # em and en dash
CALL_TIMEOUT_S = 20 * 60
# What a call costs before it runs, from its prompt length. A trial run paid about $2 per million
# prompt characters on Sonnet; this pads that, so a call that won't fit what's left of the cap isn't
# started. The CLI's --max-budget-usd only stops a call between turns, and one turn can pass it.
EST_BASE_USD = 0.01
EST_USD_PER_CHAR = 2.5e-6
REWORD_RESERVE_USD = 0.05     # Kept back from the batch calls, so the wording pass can still run.
ACTIONS =("add", "merge", "move", "flag", "profile")
TYPES = ("user", "feedback", "project", "reference")
SYSTEM_PROMPT = ("You are Bonsai's night job. "
                 "Read the input and answer only in the given JSON schema.")

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposals"],
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["action", "target", "reason", "sources"],
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "target": {"type": "string"},
                    "reason": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                    "type": {"type": "string", "enum": list(TYPES)},
                    "date": {"type": "string"},
                    "text": {"type": "string"},
                    "move_to": {"type": "string"},
                },
            },
        }
    },
}

REWORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "reason", "description", "text"],
                "properties": {
                    "id": {"type": "string"},
                    "reason": {"type": "string"},
                    "description": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        }
    },
}

WRITING_RULES = """\
Writing rules for every word you write (reason, description, text):
- Plain, casual, short words.
- No em dashes or en dashes. Use a spaced hyphen ( - ) instead.
- Never use these words, not even literally: half, weight, gravity, structural, load-bearing,
  scaffolding, framework, architecture.
- No hedging. Don't write maybe, perhaps, probably, possibly, might, likely, seems, apparently.
  State a fact plainly or leave it out.
- Absolute dates like 2026-11-15. Never today, tonight, yesterday, tomorrow, last week, next week.
- Use they/them for anyone whose pronouns aren't stated, the user included.
- The one exception to the wording rules above: the user's own words, copied exactly inside double
  quotes ("like this"), from a "You" turn of a chat or a note the user wrote. When a name or phrase
  the user used breaks a rule (a team name or a job title, say), quote it exactly or leave it out.
  Quotes of the AI's answers or of an agent's notes get no exception.
- Never copy a key, password, token or cookie, not even inside quotes of the user's words.
"""

INSTRUCTIONS = """\
You read new notes and AI chats from Bonsai, the user's personal notes vault, and propose changes to
the user's memory notes. The user reads your proposals in a morning digest and ticks the ones
they want. Nothing you propose happens unless the user ticks it.

A memory note holds one durable fact that will help the user or an agent in a later session: a
decision the user made, a rule they set, a preference, a plan, a fact about a project, or a fact
about the user themself. Keep only what is still useful in a month.

Chats: the "You" turns are the user's words. The answers are the AI's text, not the user's views.
General knowledge from an answer is not a memory. A fact counts when the user stated it, decided it,
or clearly adopted it. A one-off question shows curiosity, not a fact. Proposing nothing is fine
and common: return an empty list when nothing is worth keeping.

Actions:
- add: a new memory note. target is "<home>/<kebab-case-name>.md", with <home> taken from the Homes
  list (or a new "1 Projects/<Name>/memory/" or "2 Areas/<Name>/" folder when none fits). Fill
  description (one line, used to decide relevance), type (user, feedback, project or reference),
  date (YYYY-MM-DD, when the fact was made or said) and text (the fact; for feedback and project
  notes, follow it with a "**Why:** ..." line and a "**How to apply:** ..." line).
- profile: a fact about the user themself (who they are, how they work, what they like). target is
  "2 Areas/Profile/<kebab-case-name>.md". Fill description, date and text like add.
- merge: an existing note already covers this, and the source adds to or updates it. target is that
  note's path from Existing notes. text is the lines to add to it.
- flag: a source contradicts an existing note. target is that note's path. text says what
  conflicts, quoting both sides briefly. The user settles it by hand.
- move: a note in this computer's inbox (under 0 Inbox/{inbox}/) or an existing note outside the
  inbox is in the wrong place. target is its path; move_to is the folder it belongs in (under
  1 Projects/, 2 Areas/, 3 Resources/ or 4 Archive/). A note in the other computer's inbox
  ({other_inbox}) can't be moved from here: propose the move anyway and it shows as a flag.

Don't add a note that duplicates an existing one: use merge if the source adds something, or skip
it. One fact per proposal. reason is one short line saying why. sources lists the keys (S1, S2...)
of the sources the proposal comes from. Use only paths that appear below, or new paths for add and
profile.

{rules}
Today is {today}.
"""


class ProposeError(RuntimeError):
    """Raised when a claude call fails or gives back nothing usable."""


Runner = Callable[[list[str], str, Path], dict]


# --- the claude call ------------------------------------------------------------------------

def claude_exe() -> str:
    """Return the claude CLI to run: CLAUDE_CLI when it's set, else the one on PATH.

    It raises NotStarted when there's neither, so the missing CLI is never charged as a call.
    """
    exe = os.environ.get("CLAUDE_CLI") or shutil.which("claude")
    if not exe:
        raise NotStarted("the claude CLI isn't on PATH (set CLAUDE_CLI to its full path)")
    return exe


def floor_cents(usd: float) -> float:
    """Round down to the cent, so the CLI never gets more than what's left ($0.0774 is 0.07)."""
    return math.floor(round(float(usd) * 100, 6)) / 100


def estimate_usd(prompt: str) -> float:
    """Return what a call with this prompt costs, padded (see EST_USD_PER_CHAR)."""
    return EST_BASE_USD + len(prompt) * EST_USD_PER_CHAR


class CapReached(ProposeError):
    """Raised when the night's cap has no room for a call.

    It isn't a failure: what's left waits for another night.
    """


class NotStarted(ProposeError):
    """The call never ran (no claude CLI), so nothing is charged for it."""


def claude_args(schema: dict, budget_usd: float, model: str = MODEL) -> list[str]:
    """Return the flags that go after the executable. Nothing from the vault goes here."""
    return [
        "-p",
        "--model", model,
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "json",
        "--json-schema", json.dumps(schema, separators=(",", ":")),
        "--max-budget-usd", f"{floor_cents(budget_usd):.2f}",
        "--system-prompt", SYSTEM_PROMPT,
    ]


def subprocess_runner(args: list[str], stdin_text: str, cwd: Path) -> dict:
    """Run claude with the prompt on stdin and return its parsed --output-format json result."""
    cwd.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run([claude_exe(), *args], input=stdin_text, capture_output=True,
                              encoding="utf-8", errors="replace", cwd=str(cwd),
                              timeout=CALL_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise ProposeError(f"claude took longer than {CALL_TIMEOUT_S} s") from error
    try:
        return json.loads(proc.stdout)
    except ValueError:
        tail = (proc.stderr or proc.stdout or "")[-500:]
        raise ProposeError(f"claude exited {proc.returncode} without a JSON result: {tail}")


def call(prompt: str, schema: dict, budget, cwd: Path, runner: Runner | None = None,
         stop: Callable[[], None] | None = None, reserve: float = 0.0, model: str = MODEL,
         max_call_usd: float | None = None) -> tuple[dict, float, list[str]]:
    """Make one structured claude call and return its output, its cost and the models it used.

    The cost goes on the night's ledger whether the call worked or not. `stop` runs first
    (guards.check_stop), so a STOP file made mid-night raises guards.Refused before the next call
    starts. `model` is the pinned model ID for this call, and `max_call_usd` caps this one call
    below what's left of the cap.

    Holding the cap: no call starts with less than Budget.MIN_CALL_USD left, or when
    its estimated cost plus `reserve` (kept for a later call, the reword) is more than what's left.
    Both raise CapReached. The CLI gets what's left as --max-budget-usd, or `max_call_usd` when
    that's smaller. When the call times out or gives back no usable result, its cost is unknown,
    so what it was allowed to spend goes on the ledger.
    """
    if stop:
        stop()
    # Every caller scrubs its sources, and this catches anything they missed.
    prompt = scrub_text(prompt)
    left = budget.remaining()
    if not budget.can_call():
        raise CapReached(f"the night's cap is reached (${budget.spent():.2f} of ${budget.cap:.2f})")
    est = estimate_usd(prompt)
    if est + reserve > left:
        reserve_note = f" plus ${reserve:.2f} kept back" if reserve else ""
        raise CapReached(f"the next call needs about ${est:.2f}{reserve_note} "
                         f"and ${left:.2f} is left of the ${budget.cap:.2f} cap")
    allowed = floor_cents(left if max_call_usd is None else min(left, float(max_call_usd)))
    try:
        result = (runner or subprocess_runner)(claude_args(schema, allowed, model), prompt, cwd)
    except NotStarted:
        raise
    except ProposeError as error:
        budget.add(allowed)
        raise ProposeError(f"{error} "
                           f"(charged ${allowed:.2f}, what the call was allowed)") from error
    if not isinstance(result, dict) or result.get("total_cost_usd") is None:
        budget.add(allowed)
        raise ProposeError(f"claude gave back no cost "
                           f"(charged ${allowed:.2f}, what the call was allowed)")
    cost = float(result.get("total_cost_usd") or 0.0)
    budget.add(cost)
    models = sorted((result.get("modelUsage") or {}).keys())
    if result.get("subtype") != "success" or result.get("is_error"):
        raise ProposeError(f"claude stopped: {result.get('subtype')} (cost ${cost:.4f})")
    output = result.get("structured_output")
    if not isinstance(output, dict):
        raise ProposeError(f"claude gave no structured output (cost ${cost:.4f})")
    return output, cost, models


@dataclass(frozen=True)
class ModelCalls:
    """Hold how a job calls the model: the night's budget, the work folder, the runner and STOP.

    `runner` stands in for the claude CLI in tests, and `stop` is guards.check_stop, which raises
    guards.Refused when a STOP file shows up between calls.
    """

    budget: guards.Budget
    cwd: Path
    runner: Runner | None = None
    stop: Callable[[], None] | None = None

    def ask(self, prompt: str, schema: dict, **options) -> tuple[dict, float, list[str]]:
        """Make one call with these settings and return what call() returns.

        The options are call()'s own: `reserve`, `model` and `max_call_usd`.
        """
        return call(prompt, schema, self.budget, self.cwd, self.runner, self.stop, **options)


@dataclass(frozen=True)
class ProposalContext:
    """Hold what the prompt and the checks need to know about the vault on the night they run.

    `inbox` is this computer's inbox folder name (settings.inbox_name), `existing` is
    collect.existing_notes and `homes` is collect.homes.
    """

    vault: Path
    existing: list[dict]
    homes: list[str]
    today: str
    inbox: str = "win"


# --- the prompt -----------------------------------------------------------------------------

def build_prompt(batch: Batch, context: ProposalContext) -> str:
    """Return the prompt for one batch: instructions, homes, existing notes and sources."""
    other = "0 Inbox/" + ("mac" if context.inbox == "win" else "win") + "/"
    parts = [INSTRUCTIONS.format(rules=WRITING_RULES, today=context.today, inbox=context.inbox,
                                 other_inbox=other),
             "\n# Homes\n"]
    parts += [f"- {home}\n" for home in context.homes]
    parts.append("\n# Existing notes\n")
    if context.existing:
        for note in context.existing:
            parts.append(f"- {note['rel']} | {note['type']} | {note['description']} | "
                         f"{note['snippet']}\n")
    else:
        parts.append("(none yet)\n")
    parts.append("\n# Sources\n")
    for piece in batch.pieces:
        turns = (f", turns {piece.turns[0]} to {piece.turns[1]} of {piece.turns_total}"
                 if piece.turns else "")
        parts.append(f"\n## {piece.key}: {piece.kind} note {piece.note_path} "
                     f"(dated {piece.date}{turns})\n\n{piece.text}\n")
    return "".join(parts)


# --- checking what came back ----------------------------------------------------------------

_DATE_RX = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NAME_RX = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")
_MEMORY_HOME_RX = re.compile(r"^(1 Projects/[^/]+/memory|2 Areas/[^/]+(/[^/]+)*)/[^/]+\.md$")
_MOVE_FROM = ("0 Inbox/win/", "0 Inbox/mac/", "1 Projects/", "2 Areas/", "3 Resources/",
              "4 Archive/")
_MOVE_TO = ("1 Projects/", "2 Areas/", "3 Resources/", "4 Archive/")
# Capture and the excluded archive own these folders, so nothing moves in or out of them.
_NO_MOVE = ("3 Resources/chats/", "4 Archive/chats-excluded/")


def clean_path(value: str, folder: bool = False) -> str | None:
    """Return the value as a vault-relative posix path, or None when it's unsafe.

    Unsafe means absolute, a drive, `..`, a hidden or empty part, or any part that fails
    common.notes.is_safe_part (control characters such as a newline, `|`, `[ ]`, a trailing dot or
    space, a Windows reserved name). Rejecting control characters here is what stops a target from
    smuggling a second, pre-ticked line into the digest.
    """
    cleaned = str(value or "").strip(" ").replace("\\", "/").strip("/")
    if not cleaned or ":" in cleaned or cleaned.startswith("~"):
        return None
    parts = cleaned.split("/")
    # This also catches the line breaks is_safe_part doesn't know (NEL, U+2028 and U+2029).
    if digest.CONTROL_RX.search(cleaned):
        return None
    if any(part.startswith(".") or not is_safe_part(part) for part in parts):
        return None
    return "/".join(parts) + ("/" if folder else "")


def tidy(text: str) -> str:
    """Turn each em or en dash into a spaced hyphen, as the writing rules ask."""
    text = re.sub(r"\s*[" + DASHES + r"]\s*", " - ", str(text or ""))
    return text.strip()


def _one_line(text: str) -> str:
    """Return the tidied text on one line, with `|` made `/` so it can't break a digest line."""
    return " ".join(tidy(text).replace("|", "/").split())


def _visibility(pieces: list[Piece]) -> str:
    """Return the visibility every piece shares, or private when they differ or there are none."""
    visibilities = {piece.visibility for piece in pieces}
    return visibilities.pop() if len(visibilities) == 1 else "private"


def _hold_private_merge(prop: dict, existing_vis: dict[str, str]) -> None:
    """Turn a merge into a flag when its sources are more private than the note it goes into.

    Private facts never go into a less private note, so the user decides by hand. Anything that
    isn't a merge is left alone, so a merge already held isn't held twice.
    """
    if prop.get("action") != "merge":
        return
    tvis = existing_vis.get(prop["target"], "private")
    if tvis != "private" and tvis != prop["visibility"]:
        prop["action"] = "flag"
        prop["reason"] = (f"{prop['reason']} (merge held: the note is {tvis}, "
                          f"the source is {prop['visibility']})")


def _start_proposal(item: dict, by_key: dict[str, Piece]) -> tuple[dict, list[Piece]]:
    """Return the fields every proposal has, whatever its action, and the pieces it cites."""
    keys = [key for key in (item.get("sources") or []) if key in by_key]
    pieces = [by_key[key] for key in dict.fromkeys(keys)]
    prop = {
        "action": item.get("action"),
        "target": clean_path(item.get("target")),
        "reason": _one_line(item.get("reason", "")),
        "sources": list(dict.fromkeys(piece.note_path for piece in pieces)),
        "links": list(dict.fromkeys(piece.link for piece in pieces)),
        "visibility": _visibility(pieces),
    }
    return prop, pieces


def _trace_quote(prop: dict, item: dict, words: quotes.OwnWords) -> None:
    """Add the chat a quote in an agent's note came from, and its visibility, to the proposal.

    The probe shares the sources and links lists with the proposal, so only the visibility and the
    list of traced chats are copied back.
    """
    probe = dict(prop, description=item.get("description", ""), text=tidy(item.get("text", "")))
    traced = quotes.add_provenance(probe, words, visibility_of)
    if traced:
        prop["visibility"] = probe["visibility"]
        prop["traced"] = traced


@dataclass
class _Candidate:
    """Hold one proposal from the model while it is checked.

    It holds the raw item, the proposal built from it, the pieces it cites and the night's context.
    """

    item: dict
    prop: dict
    pieces: list[Piece]
    context: ProposalContext

    def problem(self, existing_vis: dict[str, str]) -> str | None:
        """Return why the proposal is rejected, or None when it passes.

        The first problem found wins, and the checks for the proposal's action also fill in its
        fields, so a proposal that passes is ready for the sidecar and the digest.
        """
        action, target = self.prop["action"], self.prop["target"]
        if action not in ACTIONS:
            return f"unknown action {action!r}"
        if not self.pieces:
            return "no known source"
        if not target or not target.endswith(".md"):
            return f"bad target {self.item.get('target')!r}"
        if not self.prop["reason"]:
            return "no reason"
        if action in ("add", "profile"):
            return self.new_note_problem()
        if action in ("merge", "flag"):
            return self.edit_problem(existing_vis)
        if action == "move":
            return self.move_problem()
        return None

    def new_note_problem(self) -> str | None:
        """Fill in an add or profile proposal and return what's wrong with it, if anything."""
        item, prop = self.item, self.prop
        stem = PurePosixPath(prop["target"]).stem
        if prop["action"] == "profile":
            prop["target"] = f"2 Areas/Profile/{PurePosixPath(prop['target']).name}"
        target = prop["target"]
        date = str(item.get("date") or "")
        prop.update(name=stem, description=_one_line(item.get("description", "")),
                    type="user" if prop["action"] == "profile" else item.get("type", ""),
                    date=date if _DATE_RX.fullmatch(date)
                    else max(piece.date for piece in self.pieces)[:10] or self.context.today,
                    text=tidy(item.get("text", "")))
        if not _NAME_RX.fullmatch(stem) or is_reserved(stem):
            return f"note name isn't kebab-case: {stem!r}"
        if not _MEMORY_HOME_RX.fullmatch(target):
            return f"not a memory home: {target}"
        if (self.context.vault / target).exists():
            return f"already exists: {target}"
        if prop["type"] not in TYPES:
            return f"bad type {prop['type']!r}"
        if not prop["description"] or not prop["text"]:
            return "no description or text"
        return None

    def edit_problem(self, existing_vis: dict[str, str]) -> str | None:
        """Fill in a merge or flag proposal and return what's wrong with it, if anything."""
        prop = self.prop
        prop["text"] = tidy(self.item.get("text", ""))
        if not (self.context.vault / prop["target"]).is_file():
            return f"no such note: {prop['target']}"
        if not prop["text"]:
            return "no text"
        if prop["action"] == "merge":
            _hold_private_merge(prop, existing_vis)
        return None

    def move_problem(self) -> str | None:
        """Fill in a move proposal and return what's wrong with it, if anything.

        A note in the other computer's inbox isn't rejected: the proposal turns into a flag.
        """
        prop, vault = self.prop, self.context.vault
        target = prop["target"]
        dest = clean_path(self.item.get("move_to"), folder=True)
        prop["move_to"] = dest
        if not (vault / target).is_file():
            return f"no such note: {target}"
        if not target.startswith(_MOVE_FROM) or target.startswith(_NO_MOVE):
            return f"can't move {target}"
        if not dest or not dest.startswith(_MOVE_TO) or dest.startswith(_NO_MOVE):
            return f"bad move_to {self.item.get('move_to')!r}"
        if (vault / dest / PurePosixPath(target).name).exists():
            return f"already exists: {dest}{PurePosixPath(target).name}"
        if dest == str(PurePosixPath(target).parent) + "/":
            return "already there"
        own_inbox = f"0 Inbox/{self.context.inbox}/"
        if target.startswith("0 Inbox/") and not target.startswith(own_inbox):
            owner = target.split("/")[1]
            prop["action"] = "flag"
            prop["reason"] = (f"in the {owner} inbox; "
                              f"move it from the {MACHINE_NAMES.get(owner, owner)}")
            prop["text"] = (f"This note belongs in {dest}. "
                            f"It sits in the {owner} inbox, and only "
                            f"the {MACHINE_NAMES.get(owner, owner)} writes there, "
                            f"so move it from there or by hand.")
            del prop["move_to"]
        return None


def validate(raw: dict, batch: Batch, context: ProposalContext,
             words: quotes.OwnWords | None = None) -> tuple[list[dict], list[str]]:
    """Check the model's proposals and return the ones that pass, plus a line per rejected one.

    Each proposal that passes is a dict ready for the sidecar and the digest. `context.inbox` is
    this computer's inbox folder name (settings.inbox_name). There's one writer per inbox folder,
    so a move out of another computer's inbox becomes a flag. With `words`, a proposal from an
    agent's note also cites the chat its quote came from (quotes.add_provenance).
    """
    context = dataclasses.replace(context, vault=Path(context.vault))
    by_key = {piece.key: piece for piece in batch.pieces}
    existing_vis = {note["rel"]: note["visibility"] for note in context.existing}
    accepted: list[dict] = []
    rejected: list[str] = []
    for item in raw.get("proposals") or []:
        # 1. Build the fields every proposal has, whatever its action.
        prop, pieces = _start_proposal(item, by_key)
        # 2. Trace a quote from an agent's note to its chat first, since the checks use visibility.
        if words is not None and pieces:
            _trace_quote(prop, item, words)
        # 3. Run the checks for its action, where the first problem found rejects it.
        why = _Candidate(item, prop, pieces, context).problem(existing_vis)
        # 4. Keep the proposal, or say why it was rejected.
        if why:
            rejected.append(f"{item.get('action')} {item.get('target')!r}: {why}")
        else:
            accepted.append(prop)
    return accepted, rejected


def dedupe(proposals: list[dict], taken: set[tuple[str, str]] | None = None) -> list[dict]:
    """Drop repeats of (action, target), including ones still waiting in an earlier digest."""
    seen = set(taken or ())
    kept = []
    for proposal in proposals:
        key = (proposal["action"], proposal["target"])
        if key not in seen:
            seen.add(key)
            kept.append(proposal)
    return kept


# --- the wording pass -----------------------------------------------------------------------

def prose_hits(proposal: dict, words: quotes.OwnWords | None = None) -> list[str]:
    """Return the writing rules the proposal's own words break.

    Quotes of the user's own words from its sources don't count (dream/quotes.py). With `words`, the
    quotes are checked again first.
    """
    if words is not None:
        quotes.verify(proposal, words)
    text = "\n".join(str(proposal.get(key, "")) for key in ("reason", "description", "text"))
    return digest.check_text(quotes.strip_quoted(text, proposal.get("quoted")))


REWORD_INTRO = ("Rewrite these so they follow the writing rules. Keep the meaning and the facts. "
                "When a broken rule sits in a name or phrase the user used (a team name, say), "
                "put those words in double quotes exactly as written instead of changing them. "
                "Return every item with its id.\n\n")


def _reword_prompt(bad: list[dict]) -> str:
    """Return the prompt that asks for the proposals whose words break the rules to be rewritten."""
    lines = [REWORD_INTRO, WRITING_RULES, "\n"]
    for position, proposal in enumerate(bad):
        item = {"id": str(position), "reason": proposal.get("reason", ""),
                "description": proposal.get("description", ""),
                "text": proposal.get("text", ""), "broken rules": prose_hits(proposal)}
        lines.append(json.dumps(item, ensure_ascii=False) + "\n")
    return "".join(lines)


def _take_reworded(proposal: dict, answer: dict, words: quotes.OwnWords | None,
                   existing_vis: dict[str, str] | None) -> None:
    """Copy the model's new words into a proposal, and trace any quote they add to its chat."""
    proposal["reason"] = _one_line(answer.get("reason", "")) or proposal["reason"]
    if "description" in proposal:
        proposal["description"] = (_one_line(answer.get("description", ""))
                                   or proposal["description"])
    if "text" in proposal:
        proposal["text"] = tidy(answer.get("text", "")) or proposal["text"]
    if words is None:
        return
    added = quotes.add_provenance(proposal, words, visibility_of)
    if added:
        proposal.setdefault("traced", []).extend(added)
        _hold_private_merge(proposal, existing_vis or {})


def reword(proposals: list[dict], calls: ModelCalls, words: quotes.OwnWords | None = None,
           existing_vis: dict[str, str] | None = None) -> tuple[list[dict], list[dict], float]:
    """Rewrite, in one call, the proposals whose words break the writing rules.

    It returns the proposals that pass, the ones that still fail and the cost. Paths never change
    here. With `words`, a quote the new words add is traced like one from the first pass
    (quotes.add_provenance): the chats it came from join the sources, and a merge whose sources turn
    more private than its note (`existing_vis`, note path to visibility) becomes a flag.
    """
    bad = [proposal for proposal in proposals if prose_hits(proposal, words)]
    if not bad:
        return proposals, [], 0.0
    cost = 0.0
    try:
        output, cost, _ = calls.ask(_reword_prompt(bad), REWORD_SCHEMA)
        fixed = {str(answer.get("id")): answer for answer in output.get("items") or []}
    except ProposeError:
        fixed = {}
    still = []
    for position, proposal in enumerate(bad):
        answer = fixed.get(str(position))
        if answer:
            _take_reworded(proposal, answer, words, existing_vis)
        hits = prose_hits(proposal, words)
        if hits:
            proposal["held"] = hits
            still.append(proposal)
    good = [proposal for proposal in proposals if not proposal.get("held")]
    return good, still, cost


def propose(batches: list[Batch], context: ProposalContext, calls: ModelCalls, taken=None,
            log=print) -> dict:
    """Run every batch until one fails or the cap runs out, then reword what breaks the rules.

    `calls.stop` is checked before every call and raises guards.Refused to end the night, and then
    nothing is written. A batch the cap has no room for isn't an error: it and the rest wait for
    another night ("capped"). It returns a dict with "proposals", "held", "read" (the pieces whose
    call worked), "rejected", "cost", "models", "error" and "capped". "cost" is what went on the
    ledger tonight, failed calls included.
    """
    result = {"proposals": [], "held": [], "read": [], "rejected": [], "cost": 0.0, "models": set(),
              "error": None, "capped": None}
    words = quotes.OwnWords(context.vault)
    spent_before = calls.budget.spent()
    for number, batch in enumerate(batches, 1):
        prompt = build_prompt(batch, context)
        try:
            raw, cost, models = calls.ask(prompt, SCHEMA, reserve=REWORD_RESERVE_USD)
        except CapReached as error:
            result["capped"] = f"call {number} of {len(batches)} not started: {error}"
            log(f"propose: {result['capped']}")
            break
        except ProposeError as error:
            result["error"] = f"call {number} of {len(batches)}: {error}"
            log(f"propose: {result['error']}")
            break
        result["models"].update(models)
        props, rejected = validate(raw, batch, context, words)
        result["proposals"] += props
        result["rejected"] += rejected
        result["read"] += batch.pieces
        log(f"propose: call {number} of {len(batches)} read {len(batch.pieces)} pieces "
            f"({batch.chars} chars), {len(props)} proposals, {len(rejected)} rejected, ${cost:.4f}")
    result["proposals"] = dedupe(result["proposals"], taken)
    good, held, _ = reword(result["proposals"], calls, words,
                           {note["rel"]: note["visibility"] for note in context.existing})
    traced = [proposal for proposal in good + held if proposal.get("traced")]
    log(f"propose: {len(traced)} proposals from agent notes "
        f"also cite the chat their quote came from")
    log(f"propose: {sum(1 for proposal in good if proposal.get('quoted'))} proposals "
        f"quote the user in words the check leaves out")
    result["proposals"], result["held"] = good, held
    result["cost"] = calls.budget.spent() - spent_before
    result["models"] = sorted(result["models"])
    return result
