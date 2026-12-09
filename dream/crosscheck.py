"""Compare the profile's kept claims with the two ChatGPT memory exports (the sixth profile check).

    python -m dream.crosscheck --vault <copy> --out <folder> --cap-usd <dollars> \\
        [--record <run record>] [--dry-run]

The claims come from a dream.reflect run record: the newest one in the vault's profile state, or
the one --record names. Only the kept ones count, and of those the facts, the observations and the
interpretations, since an open question or a contradiction states nothing to compare. A claim that
quotes a chat reflect would leave out now (marked excluded or a draft, naming an excluded topic,
moved, renamed or unreadable) is left out too, since the record can be older than that change.
The exports are the notes in `3 Resources/imports/`, read one sentence at a time under the heading
it sits under, with excluded topics taken out and keys scrubbed before anything is split or sent.

A model reads the claims in batches of BATCH_CLAIMS against every export sentence, and names the
pairs that say the same thing, say it in part, or say the opposite. The script checks every id it
names and works out the rest: what both sides have, where they disagree, what only the profile has
and what only the exports have. The report goes to `--out` as `cross-check.md`, and the pairs go to
BONSAI_STATE. It exits with 0 when the report is written or the dry run is done, 1 when either
side is empty or a model call failed, and 2 when a guard refused.
"""
from __future__ import annotations

import argparse
import functools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import dream.filter
from common import notes
from common.scrub import scrub_text
from dream import guards, harness, propose, reflect

CROSSCHECK_DIR = "crosscheck"
REPORT_NAME = "cross-check.md"
BATCH_CLAIMS = 60
MATCH_CALL_USD = 0.50
COMPARED_KINDS = ("said", "told", "did", "interpretation")
SAME, CLOSE, DISAGREES = "same", "close", "disagrees"
RELATIONS = (SAME, CLOSE, DISAGREES)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
LIST_MARKER = re.compile(r"^(?:[-*+]\s+(?:\[.\]\s+)?|\d+[.)]\s+)")

MATCH_INSTRUCTIONS = """\
You compare two lists about the user. Use they/them for the user. The claims (P1, P2...) were
drawn from the user's own words in their AI chats. The memory items (M1, M2...) are what ChatGPT
saved about them.

For each claim, name the memory items that say the same thing about the user (same), say part of it
or say it more loosely (close), or say the opposite (disagrees). A claim can match several items,
and an item several claims. Leave a claim out when no item is about the same thing. Never pair two
things only because they share a topic word. Return the pairs only.
"""

MATCH_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["pairs"],
    "properties": {"pairs": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["claim", "memory", "how"],
        "properties": {"claim": {"type": "string"}, "memory": {"type": "string"},
                       "how": {"type": "string", "enum": list(RELATIONS)}}}}},
}


@dataclass(frozen=True)
class MemoryItem:
    """Hold one sentence of a memory export, with the note and the heading it came from."""

    key: str
    note: str
    heading: str
    text: str


@dataclass(frozen=True)
class Match:
    """Hold one pair the model named and the script checked: a claim, a memory item and how."""

    claim_key: str
    memory_key: str
    how: str


@dataclass
class Comparison:
    """Hold both sides of the cross-check, keyed the way the prompts show them, and the pairs."""

    claims: dict[str, dict]
    items: dict[str, MemoryItem]
    record_path: Path
    matches: list[Match] = field(default_factory=list)
    cost: float = 0.0


# --- the two sides ------------------------------------------------------------------------------

def newest_record(session: harness.Harness) -> Path:
    """Return the newest dream.reflect run record for this vault, or raise Refused without one."""
    records = sorted((session.profile_state / "reflect").glob("run *.json"))
    if not records:
        raise guards.Refused("no dream.reflect run record for this vault yet; run dream.reflect "
                             "first, or pass --record")
    return records[-1]


def read_claims(record_path: Path, topics: list[str],
                kept_paths: set[str] | None = None) -> dict[str, dict]:
    """Return the kept facts, observations and interpretations in a run record, keyed P1, P2...

    A claim that names an excluded topic, in its words or its quotes, is left out, and with
    `kept_paths` so is a claim quoting a chat outside it. The record can be older than a topic
    the user added or a chat marked excluded since, and the exclusion rules hold for every model
    call. A claim with no quotes names no chat, so only the topic rule applies to it.
    """
    record = guards.load_json(Path(record_path), {})
    if not isinstance(record.get("claims"), list):
        raise guards.Refused(f"{record_path} isn't a dream.reflect run record")
    kept = [claim for claim in record["claims"]
            if claim.get("status") in reflect.KEEP and claim.get("kind") in COMPARED_KINDS
            and not names_excluded_topic(claim, topics)
            and (kept_paths is None or quotes_only_kept_chats(claim, kept_paths))]
    return {f"P{number}": claim for number, claim in enumerate(kept, 1)}


def quotes_only_kept_chats(claim: dict, kept_paths: set[str]) -> bool:
    """Say whether every chat a claim quotes is one reflect would still read."""
    return all(quote.get("rel") in kept_paths for quote in claim.get("quotes") or [])


def names_excluded_topic(claim: dict, topics: list[str]) -> bool:
    """Say whether a claim's words or any of its quotes name an excluded topic."""
    quotes = [str(quote.get("quote", "")) for quote in claim.get("quotes") or []]
    words = "\n".join([str(claim.get("text", "")), *quotes])
    return dream.filter.excluded_topic(words, topics) is not None


def split_sentences(paragraph: str) -> list[str]:
    """Return a paragraph's sentences, each with its own spacing tidied."""
    return [" ".join(piece.split()) for piece in SENTENCE_END.split(paragraph) if piece.strip()]


def note_items(note: str, body: str) -> list[tuple[str, str, str]]:
    """Return the note's sentences, each with the note's name and the heading above it.

    A paragraph is a run of lines between blank lines, and a list item counts as a paragraph of its
    own, so both export shapes split the same way: plain paragraphs, or headings over paragraphs.
    """
    heading = ""
    found = []
    for block in re.split(r"\n\s*\n", body):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        headings = [line for line in lines if line.startswith("#")]
        if headings:
            heading = headings[-1].lstrip("#").strip()
        prose = [line for line in lines if not line.startswith("#")]
        if any(LIST_MARKER.match(line) for line in prose):
            paragraphs = [LIST_MARKER.sub("", line) for line in prose]
        else:
            paragraphs = [" ".join(prose)]
        found += [(note, heading, sentence) for paragraph in paragraphs
                  for sentence in split_sentences(paragraph)]
    return found


def read_exports(vault: Path, topics: list[str]) -> dict[str, MemoryItem]:
    """Return every sentence of the memory exports, keyed M1, M2..., excluded topics taken out.

    A note whose name holds an excluded topic is skipped, and dream.filter.redact_topics takes the
    topics out of the rest before any splitting, as reflect does for the fact-checker's copy.
    """
    folder = Path(vault) / reflect.IMPORTS_DIR
    found: list[tuple[str, str, str]] = []
    for path in sorted(folder.glob("*.md")) if folder.is_dir() else []:
        if dream.filter.excluded_topic(path.stem, topics):
            continue
        _, body = notes.read_note(path)
        found += note_items(path.stem, scrub_text(dream.filter.redact_topics(body, topics)))
    return {f"M{number}": MemoryItem(f"M{number}", *item) for number, item in enumerate(found, 1)}


# --- the matching calls -------------------------------------------------------------------------

def match_prompt(claims: dict[str, dict], items: dict[str, MemoryItem]) -> str:
    """Return the prompt for one batch of claims against every memory item."""
    parts = [MATCH_INSTRUCTIONS, "\n# Claims from the user's chats\n\n"]
    parts += [f"- {key} [{claim.get('kind')}] {claim.get('text')}\n"
              for key, claim in claims.items()]
    parts.append("\n# Memory items ChatGPT saved\n\n")
    parts += [f"- {key}: {item.text}\n" for key, item in items.items()]
    return "".join(parts)


def batches(claims: dict[str, dict]) -> list[dict[str, dict]]:
    """Split the claims into batches of BATCH_CLAIMS, keeping their keys."""
    keys = list(claims)
    return [{key: claims[key] for key in keys[start:start + BATCH_CLAIMS]}
            for start in range(0, len(keys), BATCH_CLAIMS)]


def check_matches(raw: dict, batch: dict[str, dict], items: dict[str, MemoryItem]) -> list[Match]:
    """Return the pairs whose ids are real and whose kind of match is known, each pair once."""
    found: dict[tuple[str, str], Match] = {}
    for pair in raw.get("pairs") or []:
        match = Match(str(pair.get("claim", "")).strip(), str(pair.get("memory", "")).strip(),
                      pair.get("how"))
        if match.claim_key in batch and match.memory_key in items and match.how in RELATIONS:
            found.setdefault((match.claim_key, match.memory_key), match)
    return list(found.values())


def match_all(session: harness.Harness, comparison: Comparison) -> list[Match]:
    """Match every batch of claims against the exports, one cached call per batch.

    It returns the checked pairs, which it also adds to the comparison with the calls' cost.
    """
    folder = session.cache_folder(CROSSCHECK_DIR, comparison.record_path.stem)
    for number, batch in enumerate(batches(comparison.claims), 1):
        call = reflect.ModelCall(f"batch {number}", match_prompt(batch, comparison.items),
                                 MATCH_SCHEMA, MATCH_CALL_USD, reflect.CHECK_MODEL)
        raw, cost = session.ask(folder, call)
        comparison.matches += check_matches(raw, batch, comparison.items)
        comparison.cost += cost
    return comparison.matches


# --- run ----------------------------------------------------------------------------------------

def run(request: harness.Request, record_path: Path | None = None) -> int:
    """Cross-check a run record's kept claims with the memory exports and write the report.

    It returns 0 when the report is written or the dry run is done, 1 when the record has no claim
    left to compare or the exports have no sentence (before any call), or when a model call failed,
    and 2 when a guard refused.
    """
    work = functools.partial(cross_check, record_path=record_path)
    return harness.run_guarded(request, "crosscheck", work)


def cross_check(session: harness.Harness, record_path: Path | None) -> int:
    """Do the work of `run` inside the harness's guards and lock."""
    # 1. Read both sides: the record's kept claims, minus those from chats reflect would leave out
    #    now, and the exports' sentences.
    record_path = Path(record_path) if record_path else newest_record(session)
    topics = dream.filter.exclude_topics(session.state)
    kept_chats, _ = dream.filter.kept_chats(session.vault, topics, session.log)
    kept_paths = {chat.note_path for chat in kept_chats}
    claims = read_claims(record_path, topics, kept_paths)
    left_out = len(read_claims(record_path, topics)) - len(claims)
    if left_out:
        session.log(f"crosscheck: left out {left_out} claims quoting a chat that reflect no "
                    f"longer reads (marked excluded or a draft, naming an excluded topic, moved, "
                    f"renamed or unreadable)")
    comparison = Comparison(claims, read_exports(session.vault, topics), record_path)
    session.log(f"crosscheck: {len(comparison.claims)} kept claims from {record_path.name}, "
                f"{len(comparison.items)} sentences in the exports")
    if not comparison.claims or not comparison.items:
        session.log("crosscheck: one side is empty, so there's nothing to compare")
        return 1
    # 2. Match the claims to the sentences batch by batch, and stop a dry run at its first new call.
    try:
        matching = functools.partial(match_all, session, comparison)
        # A dry run that needs a new call gets None, and a model that found no pair gives [].
        matches = harness.run_step(session, "crosscheck", matching)
    except propose.ProposeError as error:
        session.log(f"crosscheck: stopped, so nothing was written: {error}")
        return 1
    if session.dry_run:
        ceiling = len(batches(comparison.claims)) * MATCH_CALL_USD
        progress = "is in the cache" if matches is not None else "needs new calls"
        session.log(f"crosscheck: dry run: the matching {progress}; its calls are held to "
                    f"${ceiling:.2f} by their own caps")
        return 0
    # 3. Save the pairs, then write the report.
    guards.save_json(session.cache_folder(CROSSCHECK_DIR, record_path.stem) / "pairs.json",
                     {"record": str(record_path), "cost": round(comparison.cost, 6),
                      "pairs": [vars(match) for match in comparison.matches]})
    write_report(session, comparison)
    return 0


# --- the report ---------------------------------------------------------------------------------

def claim_text(claim: dict) -> str:
    """Return one claim as the report writes it: its kind, its words and its first date."""
    quotes = claim.get("quotes") or []
    dates = sorted(quote["date"] for quote in quotes if quote.get("date"))
    when = f" ({dates[0]})" if dates else ""
    return f"[{claim.get('kind')}] {claim.get('text')}{when}"


def item_text(item: MemoryItem) -> str:
    """Return one export sentence as a quote line, with the note and heading it came from."""
    place = f"{item.note}, {item.heading}" if item.heading else item.note
    return f'    > "{item.text}" ({place})\n'


def paired_lines(comparison: Comparison, relations: tuple[str, ...]) -> list[str]:
    """Return a line per claim with pairs of these kinds, and the export sentences under it."""
    lines = []
    for key, claim in comparison.claims.items():
        found = [match for match in comparison.matches
                 if match.claim_key == key and match.how in relations]
        if found:
            lines.append(f"- {claim_text(claim)}\n")
            lines += [item_text(comparison.items[match.memory_key]) for match in found]
    return lines or ["None.\n"]


def profile_only(comparison: Comparison) -> list[str]:
    """Return a line per claim that no export sentence says the same as, or opposes."""
    paired = {match.claim_key for match in comparison.matches}
    lines = [f"- {claim_text(claim)}\n" for key, claim in comparison.claims.items()
             if key not in paired]
    return lines or ["None.\n"]


def exports_only(comparison: Comparison) -> list[str]:
    """Return every export sentence no claim was paired with, as a list under each note's name."""
    paired = {match.memory_key for match in comparison.matches}
    lines = []
    for note in dict.fromkeys(item.note for item in comparison.items.values()):
        alone = [item for item in comparison.items.values()
                 if item.note == note and item.key not in paired]
        if alone:
            lines.append(f"\n### {note} ({len(alone)})\n\n")
            lines += [f'- "{item.text}"{heading_note(item)}\n' for item in alone]
    return lines or ["\nNone.\n"]


def heading_note(item: MemoryItem) -> str:
    """Return " (under <heading>)" for a sentence that sits under a heading, or nothing."""
    return f" (under {item.heading})" if item.heading else ""


def render_report(comparison: Comparison, day: str) -> tuple[dict, str]:
    """Write the cross-check: what both sides have, where they disagree, and what each has alone."""
    claims = list(comparison.claims.values())
    meta = {"title": f"Profile cross-check {day}", "date": day, "type": "report",
            "source": "agent", "visibility": reflect.combine_visibility(
                [claim.get("visibility") for claim in claims] + ["private"]),
            "tags": ["profile", "spike", "cross-check"]}
    body = [f"# Profile cross-check, {day}\n\n",
            f"The {len(claims)} kept claims in `{comparison.record_path.name}` set against the "
            f"{len(comparison.items)} sentences of your ChatGPT memory exports in "
            f"`{reflect.IMPORTS_DIR}/`. A model named the pairs, and the script checked every id "
            f"and worked out the rest. Nobody has read the pairs by hand yet.\n",
            "\n## In both\n\n", *paired_lines(comparison, (SAME, CLOSE)),
            "\n## Where they disagree\n\n", *paired_lines(comparison, (DISAGREES,)),
            "\n## Only in the profile\n\n", *profile_only(comparison),
            "\n## Only in the memory exports\n", *exports_only(comparison),
            f"\n## Cost\n\nThe matching calls: ${comparison.cost:.4f}.\n"]
    return meta, "".join(body)


def write_report(session: harness.Harness, comparison: Comparison) -> None:
    """Write the report to --out as a new note, and log any writing-rule hits in it."""
    meta, body = render_report(comparison, session.day)
    hits = reflect.check_written(body)
    if hits:
        session.log(f"crosscheck: writing-rule hits in the report: {hits}")
    reflect.write_new(Path(session.out_folder), {REPORT_NAME: (meta, body)})
    session.log(f"crosscheck: wrote {Path(session.out_folder) / REPORT_NAME}; "
                f"${session.budget.spent():.4f} of ${session.budget.cap:.2f} spent on profile "
                f"work on {session.day}")


# --- the command line ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Run the cross-check from the command line."""
    harness.use_utf8_output()
    parser = argparse.ArgumentParser(prog="python -m dream.crosscheck",
                                     description=__doc__.split("\n\n")[0])
    harness.add_paid_arguments(parser)
    parser.add_argument("--record", help="a dream.reflect run record (default: the newest one)")
    args = parser.parse_args(argv)
    settings = harness.load_settings()
    if settings is None:
        return 1
    record_path = Path(args.record) if args.record else None
    return run(harness.make_request(args, settings), record_path)


if __name__ == "__main__":
    sys.exit(main())
