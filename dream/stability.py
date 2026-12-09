"""Build one month's profile claims twice and report what changed between the runs.

    python -m dream.stability --vault <copy> --month <YYYY-MM> --out <folder> \\
        --cap-usd <dollars> [--dry-run]

Both runs read the same chats with the same prompt: the month on its own, with nothing carried in
from earlier months, the way `python -m dream.reflect --from M --to M` reads it. Each run keeps its
answers in a cache folder of its own, so the second run is a second real call and never the first
run's answer read back. A rerun on the same day reads both runs from the cache, and a run on another
day calls again.

The report pairs each claim of the first run with the claim of the second that says the same thing
(the same words, or the same quote from the same chat). It lists what was kept in both with the
same words, kept in both but reworded, kept in one run only (with what the other run did with it),
and how many were dropped in both. Two kept claims that share most of their words and no quote
get a list of their own and never count as kept in both, since "prefers dark mode" and "prefers
light mode" share most of their words. The report goes to `--out` as `stability <month>.md`, and
the pairs go to BONSAI_STATE. It exits with 0 when the report is written or the dry run is done, 1
when the month has no chats or a model call failed, and 2 when a guard refused.
"""
from __future__ import annotations

import argparse
import functools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dream import guards, harness, propose, reflect

STABILITY_DIR = "stability"
RUNS = ("run 1", "run 2")
OVERLAP_FLOOR = 0.5
SURE_STRENGTH = 2.0
SAME = "Kept in both, same words"
REWORDED = "Kept in both, reworded"
MAYBE = "Kept in each, most words shared but no quote"
FIRST_ONLY = "Kept in run 1 only"
SECOND_ONLY = "Kept in run 2 only"
DROPPED_BOTH = "Dropped in both"
GROUPS = (SAME, REWORDED, MAYBE, FIRST_ONLY, SECOND_ONLY, DROPPED_BOTH)
WORD = re.compile(r"\w+")


@dataclass
class Pair:
    """Hold one claim from each run that say the same thing, or a claim with no partner.

    A pair is sure when its claims use the same words or share a quote. One paired on shared words
    alone is not, since two claims can share most of their words and still say opposite things.
    """

    first: reflect.Claim | None
    second: reflect.Claim | None
    sure: bool = True

    def group(self) -> str:
        """Return the report heading this pair goes under."""
        kept_first, kept_second = is_kept(self.first), is_kept(self.second)
        if kept_first and kept_second and not self.sure:
            return MAYBE
        if kept_first and kept_second:
            return SAME if same_words(self.first, self.second) else REWORDED
        if kept_first:
            return FIRST_ONLY
        return SECOND_ONLY if kept_second else DROPPED_BOTH


@dataclass
class Check:
    """Hold one stability check: the month, its chats, both runs and the pairs between them."""

    month: str
    chats_read: int
    runs: list[harness.Claims]
    pairs: list[Pair] = field(default_factory=list)

    def grouped(self) -> dict[str, list[Pair]]:
        """Return the pairs under the report's headings, in the report's order."""
        groups: dict[str, list[Pair]] = {heading: [] for heading in GROUPS}
        for pair in self.pairs:
            groups[pair.group()].append(pair)
        return groups


def is_kept(claim: reflect.Claim | None) -> bool:
    """Say whether a run kept this claim: it passed the script and the fact-checker."""
    return claim is not None and claim.status in reflect.KEEP


def same_words(first: reflect.Claim, second: reflect.Claim) -> bool:
    """Say whether two claims are the same kind of claim, in the same words."""
    return first.kind == second.kind and reflect.norm(first.text) == reflect.norm(second.text)


# --- run ----------------------------------------------------------------------------------------

def run(request: harness.Request, month: str, max_chats: int = reflect.MAX_CHATS) -> int:
    """Build the month's claims twice and write the report of what changed.

    It returns 0 when the report is written or the dry run is done, 1 when a model call failed or
    the month has no chats to read, and 2 when a guard refused.
    """
    work = functools.partial(check_month, month=month, max_chats=max_chats)
    return harness.run_guarded(request, "stability", work)


def check_month(session: harness.Harness, month: str, max_chats: int) -> int:
    """Do the work of `run` inside the harness's guards and lock."""
    # 1. Read the month's chats once, so both runs get the very same prompt.
    inputs = harness.load_inputs(session, max_chats, [month])
    chats = harness.select_month(session, inputs, month)
    if not chats:
        session.log(f"stability: {month} has no chats about the user (run dream.filter first)")
        return 1
    prompt = reflect.extract_prompt(month, chats, [], inputs.context, inputs.rejected_shown)
    # 2. Build the claims twice, each run with a cache folder of its own.
    folder = session.cache_folder(STABILITY_DIR, f"{month} {session.day}")
    runs = []
    try:
        for name in RUNS:
            batch = harness.Batch(month, chats, prompt, folder / name)
            build = functools.partial(harness.build_claims, session, inputs, batch)
            runs.append(harness.run_step(session, f"stability {name}", build))
    except propose.ProposeError as error:
        session.log(f"stability: stopped, so nothing was written: {error}")
        return 1
    # 3. A dry run stops here, after saying what a full run is held to.
    if session.dry_run:
        ceiling = len(RUNS) * harness.MONTH_CEILING_USD
        session.log(f"stability: dry run: the two runs' calls are held to ${ceiling:.2f} by their "
                    f"own caps, and to the ${session.budget.remaining():.2f} --cap-usd leaves")
        return 0
    # 4. Pair the two runs' claims, save the pairs and write the report.
    check = Check(month, len(chats), runs)
    check.pairs = pair_claims(runs[0].everything(), runs[1].everything())
    guards.save_json(folder / "pairs.json", pairs_record(check))
    write_report(session, check)
    return 0


# --- pairing ------------------------------------------------------------------------------------

def word_set(text: str) -> set[str]:
    """Return the words of a text, normalized the way the quote check normalizes."""
    return set(WORD.findall(reflect.norm(text)))


def word_overlap(first: str, second: str) -> float:
    """Return how many words two texts share, over how many they have between them."""
    first_words, second_words = word_set(first), word_set(second)
    if not first_words or not second_words:
        return 0.0
    return len(first_words & second_words) / len(first_words | second_words)


def shares_quote(first: reflect.Claim, second: reflect.Claim) -> bool:
    """Say whether two claims quote the same chat with one quote inside the other."""
    return any(one["rel"] == two["rel"] and quote_inside(one["quote"], two["quote"])
               for one in first.quotes for two in second.quotes)


def quote_inside(first: str, second: str) -> bool:
    """Say whether one quote, normalized, sits inside the other."""
    first, second = reflect.norm(first), reflect.norm(second)
    return bool(first and second) and (first in second or second in first)


def match_strength(first: reflect.Claim, second: reflect.Claim) -> float:
    """Score how surely two claims say the same thing, from 0 for not at all up to 3.

    The same kind and words score 3, a shared quote scores 2 plus the word overlap, and the overlap
    alone counts once it reaches OVERLAP_FLOOR.
    """
    if same_words(first, second):
        return 3.0
    overlap = word_overlap(first.text, second.text)
    if shares_quote(first, second):
        return 2.0 + overlap
    return overlap if overlap >= OVERLAP_FLOOR else 0.0


def pair_claims(first: list[reflect.Claim], second: list[reflect.Claim]) -> list[Pair]:
    """Pair each claim of the first run with the second run's claim that says the same thing.

    The strongest matches pair first and each claim pairs once at most, so a claim the second run
    split in two pairs with the closer one and the other stands alone.
    """
    scored = []
    for first_position, first_claim in enumerate(first):
        for second_position, second_claim in enumerate(second):
            strength = match_strength(first_claim, second_claim)
            if strength > 0:
                scored.append((-strength, first_position, second_position))
    paired_first: set[int] = set()
    paired_second: set[int] = set()
    pairs = []
    for negative_strength, first_position, second_position in sorted(scored):
        if first_position in paired_first or second_position in paired_second:
            continue
        paired_first.add(first_position)
        paired_second.add(second_position)
        pairs.append(Pair(first[first_position], second[second_position],
                          -negative_strength >= SURE_STRENGTH))
    pairs += [Pair(claim, None) for position, claim in enumerate(first)
              if position not in paired_first]
    pairs += [Pair(None, claim) for position, claim in enumerate(second)
              if position not in paired_second]
    return pairs


def pairs_record(check: Check) -> dict:
    """Return the pairs as they're saved in BONSAI_STATE, each claim with its verdict and drops."""
    def as_dict(claim: reflect.Claim | None) -> dict | None:
        """Return a claim as its run record entry, or None for no claim."""
        return claim.to_dict() if claim else None
    return {"month": check.month, "chats_read": check.chats_read,
            "costs": [round(made.cost, 6) for made in check.runs],
            "pairs": [{"group": pair.group(), "sure": pair.sure, "first": as_dict(pair.first),
                       "second": as_dict(pair.second)} for pair in check.pairs]}


# --- the report ---------------------------------------------------------------------------------

def claim_line(claim: reflect.Claim) -> str:
    """Return one claim as the report writes it: its label, then its words."""
    return f"[{reflect.claim_label(claim)}] {claim.text}"


def fate(pair: Pair, partner: reflect.Claim | None) -> str:
    """Say what the other run did with a claim, for the "kept in one run only" lists."""
    if partner is None:
        return "had nothing like it"
    reason = partner.dropped or "no reason recorded"
    if not pair.sure:
        return f"dropped a claim with most of the same words ({reason})"
    return f"dropped it ({reason})"


def describe_kept(made: harness.Claims) -> str:
    """Return the report's words for how many claims a run kept, and how many are facts."""
    facts = sum(1 for claim in made.kept if claim.is_fact)
    return f"{len(made.kept)} (facts: {facts})"


def summary_lines(check: Check, groups: dict[str, list[Pair]]) -> list[str]:
    """Return the report's counts, with how much of what either run kept both runs kept.

    The pairs that share only words count toward what either run kept and never toward both, so a
    pair of opposite claims lowers the share instead of raising it.
    """
    both = len(groups[SAME]) + len(groups[REWORDED])
    either = both + len(groups[MAYBE]) + len(groups[FIRST_ONLY]) + len(groups[SECOND_ONLY])
    share = f"{100 * both / either:.0f}%" if either else "no claims kept"
    lines = [f"- Kept in run 1: {describe_kept(check.runs[0])}. Kept in run 2: "
             f"{describe_kept(check.runs[1])}.\n"]
    lines += [f"- {heading}: {len(groups[heading])}.\n" for heading in GROUPS]
    lines.append(f"- Kept in both runs: {both} of the {either} claims kept in either ({share}).\n")
    return lines


def group_lines(heading: str, pairs: list[Pair]) -> list[str]:
    """Return one section of the report: a heading and a line or two for each pair under it."""
    if heading == DROPPED_BOTH:
        return []
    lines = [f"\n## {heading}\n\n"]
    if not pairs:
        lines.append("None.\n")
    for pair in pairs:
        if heading == SAME:
            lines.append(f"- {claim_line(pair.first)}\n")
        elif heading in (REWORDED, MAYBE):
            lines.append(f"- Run 1: {claim_line(pair.first)}\n  Run 2: {claim_line(pair.second)}\n")
        elif heading == FIRST_ONLY:
            lines.append(f"- {claim_line(pair.first)} Run 2 {fate(pair, pair.second)}.\n")
        else:
            lines.append(f"- {claim_line(pair.second)} Run 1 {fate(pair, pair.first)}.\n")
    return lines


def render_report(check: Check, day: str) -> tuple[dict, str]:
    """Write the report of what changed between the two runs of one month."""
    groups = check.grouped()
    claims = [claim for made in check.runs for claim in made.everything()]
    meta = {"title": f"Stability check {check.month}", "date": day, "type": "report",
            "source": "agent", "visibility": reflect.visibility(claims) if claims else "private",
            "tags": ["profile", "spike", "stability"]}
    body = [f"# Stability check, {check.month}\n\n",
            f"The profile claims for {check.month} were built twice on {day}, from the same "
            f"{check.chats_read} chats with the same prompt, and each run made its own calls. "
            f"Two claims count as the same claim when they use the same words or quote the same "
            f"words from the same chat. Two kept claims that share most of their words but no "
            f"quote are listed under \"{MAYBE}\" for you to read, since they can still say "
            f"opposite things, and they never count as kept in both.\n\n## Counts\n\n"]
    body += summary_lines(check, groups)
    for heading in GROUPS:
        body += group_lines(heading, groups[heading])
    costs = ", ".join(f"{name} ${made.cost:.4f}" for name, made in zip(RUNS, check.runs))
    body.append(f"\n## Cost\n\nThe calls behind each run: {costs}.\n")
    return meta, "".join(body)


def write_report(session: harness.Harness, check: Check) -> None:
    """Write the report to --out as a new note, and log any writing-rule hits in it."""
    meta, body = render_report(check, session.day)
    hits = reflect.check_written(body)
    if hits:
        session.log(f"stability: writing-rule hits in the report: {hits}")
    name = f"stability {check.month}.md"
    reflect.write_new(Path(session.out_folder), {name: (meta, body)})
    session.log(f"stability: wrote {Path(session.out_folder) / name}; "
                f"${session.budget.spent():.4f} of ${session.budget.cap:.2f} spent on profile "
                f"work on {session.day}")


# --- the command line ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Run the stability check from the command line."""
    harness.use_utf8_output()
    parser = argparse.ArgumentParser(prog="python -m dream.stability",
                                     description=__doc__.split("\n\n")[0])
    harness.add_paid_arguments(parser)
    parser.add_argument("--month", required=True, help="the month to build twice, YYYY-MM")
    parser.add_argument("--max-chats", type=int, default=reflect.MAX_CHATS,
                        help="chats read for the month")
    args = parser.parse_args(argv)
    if not reflect.real_month(args.month):
        parser.error("--month is a month, as YYYY-MM with a month from 01 to 12")
    settings = harness.load_settings()
    if settings is None:
        return 1
    return run(harness.make_request(args, settings), args.month, args.max_chats)


if __name__ == "__main__":
    sys.exit(main())
