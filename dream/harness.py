"""Share what the three profile checks need: a guarded paid run, and claims built two ways.

The checks (dream.blind_ab, dream.stability and dream.crosscheck) build claims with dream.reflect's
own functions, so a claim in a check is a claim the profile spike would keep from the same prompt.
Each check runs inside a Harness: the STOP files, the profile lock, a cap on the day's "<day>
profile" spend line (shared with dream.filter and dream.reflect), and a dry run whose model runner
never starts a call.

The two ways to build claims from the same chats, which the blind A/B compares:

- replay: one extract call per month in date order, each month seeing only the facts kept from the
  months before it, the way dream.reflect walks them;
- one-shot: one extract call over every chat and turn replay reads, with nothing carried between
  months, then the same quote check, reword pass and fact-checker.

Every check keeps its model answers in cache folders of its own under the vault's profile state,
never in reflect's, because a cache slot holds one answer per name and a check writing there would
replace an answer the spike paid for.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import functools
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import dream.filter
from common import config
from dream import guards, propose, reflect

Built = TypeVar("Built")

HARNESS_DIR = "harness"
ONE_SHOT_LABEL = "one-shot"
ONE_SHOT_CALL_USD = 2.00
ONE_SHOT_MAX_CHARS = 400_000
# The reword call's cap lives in reflect, and the ceilings below add it in.
MONTH_CEILING_USD = (reflect.EXTRACT_CALL_USD + reflect.REWORD_CALL_USD
                     + reflect.CHECK_CALL_USD)
ONE_SHOT_CEILING_USD = (ONE_SHOT_CALL_USD + reflect.REWORD_CALL_USD
                        + reflect.CHECK_CALL_USD)
ONE_MONTH_PHRASE = "You read one month of the user's AI chats"
REPO_ROOT = Path(__file__).resolve().parents[1]
REFUSED_EXIT = 2


class HarnessError(RuntimeError):
    """Stop a check because reflect changed under it in a way the check can't follow."""


class WouldSpend(propose.NotStarted):
    """Stop a dry run at its first call that isn't in the cache, which costs `estimate_usd`."""

    def __init__(self, estimate_usd: float):
        """Keep the call's estimated cost for the dry run's report."""
        super().__init__(f"a dry run never starts a call (this one needs ${estimate_usd:.2f})")
        self.estimate_usd = estimate_usd


class DryRunner:
    """Stand in for claude during a dry run, and refuse every call before it starts.

    WouldSpend is a NotStarted, so propose.call puts nothing on the ledger for it, and answers
    already in the cache still come back, since a cache hit never reaches the runner.
    """

    def __call__(self, args: list[str], stdin_text: str, cwd: Path) -> dict:
        """Raise WouldSpend with the call's estimated cost, and never run claude."""
        raise WouldSpend(propose.estimate_usd(stdin_text))


@dataclass
class Request:
    """Hold what a person asked one paid check for, before any guard has looked at it."""

    settings: config.Config
    vault: Path | None
    cap_usd: float | None
    out_folder: Path | None
    dry_run: bool = False
    runner: propose.Runner | None = None
    now: datetime.datetime | None = None
    log: Callable[[str], None] | None = None

    def choose_log(self) -> Callable[[str], None]:
        """Return the log to write to: the one passed in, or dream/night.log in BONSAI_STATE."""
        return self.log or functools.partial(guards.log, Path(self.settings.state))


@dataclass
class Harness:
    """Carry one paid check's vault, budget and model runner through every step it takes."""

    settings: config.Config
    vault: Path
    budget: guards.Budget
    runner: propose.Runner | DryRunner | None
    log: Callable[[str], None]
    day: str
    dry_run: bool = False
    out_folder: Path | None = None

    @property
    def state(self) -> Path:
        """Return BONSAI_STATE, where the lock, the spend ledger and the log live."""
        return Path(self.settings.state)

    @property
    def profile_state(self) -> Path:
        """Return the vault's profile state, where dream.filter keeps the scores."""
        return dream.filter.profile_state(self.state, self.vault, self.settings.vault)

    @property
    def work_folder(self) -> Path:
        """Return the folder claude runs in, the same one dream.reflect uses."""
        return self.state / dream.filter.PROFILE_DIR / "work"

    def check_stops(self) -> None:
        """Raise Refused when a STOP file is there, for the vault being read or the real one."""
        dream.filter.check_stops(self.state, self.vault, self.settings.vault)

    def cache_folder(self, *parts: str) -> Path:
        """Return a cache folder of the checks' own under the vault's profile state."""
        return self.profile_state.joinpath(HARNESS_DIR, *parts)

    def model_access(self) -> dream.filter.ModelAccess:
        """Return the budget, runner and log that every model call in this check goes through."""
        return dream.filter.ModelAccess(self.budget, self.work_folder, self.runner,
                                        self.check_stops, self.log)

    def ask(self, folder: Path, call: reflect.ModelCall) -> tuple[dict, float]:
        """Make one model call through reflect's cache, and return its answer and its cost."""
        answer, cost, _ = reflect.cached_call(folder, call, self.model_access())
        return answer, cost


@contextlib.contextmanager
def open_harness(request: Request) -> Iterator[Harness]:
    """Check the guards every paid check shares, take the profile lock and yield the Harness.

    It raises Refused when there's no vault, no cap, no --out outside a dry run, an --out under
    2 Areas/Profile/ or 3 Resources/imports/, a STOP file, or another profile run holding the lock.
    """
    now = request.now or datetime.datetime.now()
    state = Path(request.settings.state)
    state.mkdir(parents=True, exist_ok=True)
    vault = Path(request.vault) if request.vault else Path(request.settings.vault)
    if not vault.is_dir():
        raise guards.Refused(f"no vault at {vault}")
    if request.cap_usd is None:
        raise guards.Refused("pass --cap-usd: a paid check has no default cap")
    if request.out_folder is None and not request.dry_run:
        raise guards.Refused("pass --out: the folder the check's notes go in")
    if request.out_folder is not None:
        refuse_read_folder(Path(request.out_folder), [vault, Path(request.settings.vault)])
    dream.filter.check_stops(state, vault, request.settings.vault)
    budget = guards.Budget(state, dream.filter.spend_key(now.date().isoformat()), request.cap_usd)
    runner = DryRunner() if request.dry_run else request.runner
    harness = Harness(request.settings, vault, budget, runner, request.choose_log(),
                      now.date().isoformat(), request.dry_run, request.out_folder)
    with dream.filter.profile_lock(state, now):
        yield harness


def refuse_read_folder(folder: Path, vaults: list[Path]) -> None:
    """Raise Refused when `folder` sits under 2 Areas/Profile/ or 3 Resources/imports/ of a vault.

    Nothing reaches the profile without the user's tick, so a check's notes never go there. Every
    note in the imports folder is read back as a ChatGPT memory export, by the next cross-check and
    by reflect's fact-checker, so a report written there would come back as its own evidence.
    """
    for vault in vaults:
        for read_folder in (reflect.PROFILE_REL, reflect.IMPORTS_DIR):
            if folder.resolve().is_relative_to((vault / read_folder).resolve()):
                raise guards.Refused(f"a check never writes under {read_folder}/: {folder}")


def run_guarded(request: Request, name: str, work: Callable[[Harness], int]) -> int:
    """Run one check's work inside open_harness, and turn a refusal into exit code 2."""
    try:
        with open_harness(request) as harness:
            return work(harness)
    except guards.Refused as error:
        request.choose_log()(f"{name}: refused: {error}")
        return REFUSED_EXIT


def find_cause(error: BaseException, kind: type) -> BaseException | None:
    """Return the first error of `kind` in the chain of causes, starting from `error` itself.

    reflect.reword_claims raises a fresh ProposeError from the one it caught, so a dry run's
    WouldSpend can sit one link down the chain.
    """
    while error is not None:
        if isinstance(error, kind):
            return error
        error = error.__cause__
    return None


def describe_stop(error: propose.ProposeError) -> str:
    """Say in a sentence why a dry run stopped where it did."""
    would_spend = find_cause(error, WouldSpend)
    if would_spend is not None:
        return f"its first call that isn't in the cache needs about ${would_spend.estimate_usd:.2f}"
    return f"it can't go further: {error}"


def run_step(harness: Harness, name: str, build: Callable[[], Built]) -> Built | None:
    """Run one paid step and return what it built, or in a dry run log where it would spend.

    A dry run gets None back for a step that needs a new call. In a real run a failed call raises
    on, so the check stops before it writes anything.
    """
    try:
        return build()
    except propose.ProposeError as error:
        if not harness.dry_run:
            raise
        harness.log(f"{name}: dry run: {describe_stop(error)}")
        return None


# --- what every extract and fact-check call reads ----------------------------------------------

@dataclass
class Inputs:
    """Hold what the profile calls read besides the chats, loaded once per check."""

    scores: dict
    fresh_paths: set[str]
    topics: list[str]
    context: str
    rejected: list[str]
    rejected_shown: list[str]
    imports: str
    max_chats: int = reflect.MAX_CHATS
    stale_count: int = 0

    @property
    def rules(self) -> reflect.ClaimRules:
        """Return the rejected list and the excluded topics that decide which claims are dropped."""
        return reflect.ClaimRules(self.rejected, self.topics)


def load_inputs(harness: Harness, max_chats: int = reflect.MAX_CHATS,
                months: list[str] | None = None) -> Inputs:
    """Load the scores, the exclusions and the notes the prompts quote, the way reflect._Spike does.

    A chat that changed, or that an older filter scored, is left out until the filter scores it
    again, which is reflect's rule too. With `months`, the log counts the chats written by someone
    else in those months only.
    """
    scores = dream.filter.load_scores(harness.profile_state)
    topics = dream.filter.exclude_topics(harness.state)
    kept_chats, _ = dream.filter.kept_chats(harness.vault, topics, harness.log)
    kept_paths = {chat.note_path for chat in kept_chats}
    changed = dream.filter.to_score(kept_chats, scores)
    stale_paths = {chat.note_path for chat in changed if chat.note_path in scores}
    other_authors = dream.filter.skipped_other_authors(kept_chats, scores, months,
                                                       kept_paths - stale_paths)
    if other_authors:
        harness.log(f"skipped {len(other_authors)} chats written by someone else")
    return Inputs(dream.filter.add_overrides(scores, kept_chats), kept_paths - stale_paths,
                  topics, reflect.profile_context(harness.vault, topics),
                  reflect.rejected_lines(harness.vault),
                  reflect.rejected_lines(harness.vault, topics),
                  reflect.imports_text(harness.vault, topics), max_chats, len(stale_paths))


def select_month(harness: Harness, inputs: Inputs, month: str) -> list[reflect.ChatDoc]:
    """Return the chats replay reads for one month, keyed C1, C2..., with that month's turns."""
    return reflect.select_chats(harness.vault, inputs.scores, inputs.fresh_paths, month,
                                inputs.max_chats)


# --- building claims ----------------------------------------------------------------------------

@dataclass
class Claims:
    """Hold what one arm made: the claims kept, the ones the checker saw, the ones dropped."""

    kept: list[reflect.Claim] = field(default_factory=list)
    checked: list[reflect.Claim] = field(default_factory=list)
    dropped: list[reflect.Claim] = field(default_factory=list)
    cost: float = 0.0
    chats_read: int = 0

    def add(self, other: Claims) -> None:
        """Add another call's claims and cost to these."""
        self.kept += other.kept
        self.checked += other.checked
        self.dropped += other.dropped
        self.cost += other.cost
        self.chats_read += other.chats_read

    def everything(self) -> list[reflect.Claim]:
        """Return every claim the extractor gave, checked or dropped, in the order they came."""
        return sorted(self.checked + self.dropped, key=claim_number)


def claim_number(claim: reflect.Claim) -> tuple[str, int]:
    """Return a claim's label and number from its id, so "2025-07#02" sorts before "2025-07#10"."""
    label, _, number = claim.claim_id.rpartition("#")
    return label, int(number) if number.isdigit() else 0


@dataclass
class Batch:
    """Describe one extract call: its label, its chats, its prompt and where its answers go."""

    label: str
    chats: list[reflect.ChatDoc]
    prompt: str
    cache_folder: Path
    extract_usd: float = reflect.EXTRACT_CALL_USD


def build_claims(harness: Harness, inputs: Inputs, batch: Batch) -> Claims:
    """Run one extract call through reflect's script checks, reword pass and fact-checker.

    Every step is reflect's own function, called the way reflect._Spike calls it, so the claims kept
    here are the ones the spike keeps from the same prompt.
    """
    # 1. Extract, from the cache when this exact prompt was paid for before.
    extract = reflect.ModelCall(f"{batch.label} extract", batch.prompt, reflect.EXTRACT_SCHEMA,
                                batch.extract_usd, reflect.EXTRACT_MODEL)
    raw, cost = harness.ask(batch.cache_folder, extract)
    made = Claims(cost=cost, chats_read=len(batch.chats))
    # 2. Run the script's quote check and claim rules, then one reword call for the writing bans.
    passed, dropped, _ = reflect.check_claims(raw, batch.label, batch.chats, inputs.rules)
    passed, held, ruled, reword_cost = reflect.reword_claims(
        passed, batch.label, batch.cache_folder, harness.model_access(), inputs.rules)
    made.cost += reword_cost
    made.dropped = dropped + held + ruled
    # 3. Ask the cold fact-checker about whatever is left.
    if passed:
        prompt, by_check_id = reflect.check_prompt(passed, batch.chats, inputs.context,
                                                   inputs.rejected_shown, inputs.imports)
        check = reflect.ModelCall(f"{batch.label} check", prompt, reflect.CHECK_SCHEMA,
                                  reflect.CHECK_CALL_USD, reflect.CHECK_MODEL)
        verdicts, check_cost = harness.ask(batch.cache_folder, check)
        reflect.apply_verdicts(verdicts, by_check_id, {chat.key: chat for chat in batch.chats})
        made.cost += check_cost
    made.checked = passed
    made.kept = [claim for claim in passed if claim.status in reflect.KEEP]
    return made


def replay(harness: Harness, inputs: Inputs, months: list[str], folder: Path) -> Claims:
    """Build claims month by month in date order, the way dream.reflect replays them.

    Each month's prompt lists the facts kept from the months before it, and never their
    interpretations, so for the same answers the prompts match reflect's word for word.
    """
    made = Claims()
    noted: list[str] = []
    for month in months:
        chats = select_month(harness, inputs, month)
        if not chats:
            continue
        prompt = reflect.extract_prompt(month, chats, noted, inputs.context, inputs.rejected_shown)
        month_claims = build_claims(harness, inputs, Batch(month, chats, prompt, folder))
        made.add(month_claims)
        noted += [f"{claim.text} ({claim.date})" for claim in month_claims.kept if claim.is_fact]
    return made


def plan_one_shot(harness: Harness, inputs: Inputs, months: list[str],
                  folder: Path) -> Batch | None:
    """Return the one-shot's extract call for these months, or None when they have no chats.

    The one-shot reads every chat and turn replay reads for these months, in the one call that
    build_claims then makes. Planning it makes no model call, so the blind A/B plans it before
    replay spends anything. It raises Refused when the prompt would pass ONE_SHOT_MAX_CHARS, since
    the one-shot is meant for the spike's few months and a bigger prompt doesn't fit one call.
    """
    chats = join_months([select_month(harness, inputs, month) for month in months])
    if not chats:
        return None
    prompt = one_shot_prompt(months, chats, inputs)
    if len(prompt) > ONE_SHOT_MAX_CHARS:
        raise guards.Refused(f"the one-shot prompt is {len(prompt):,} characters, past the "
                             f"{ONE_SHOT_MAX_CHARS:,} one call takes; pick fewer months")
    return Batch(ONE_SHOT_LABEL, chats, prompt, folder, ONE_SHOT_CALL_USD)


def join_months(months_of_chats: list[list[reflect.ChatDoc]]) -> list[reflect.ChatDoc]:
    """Put each month's chats into one list keyed C1, C2..., in month order.

    A chat picked up again in a later month stays one block per month, the way replay shows it.
    Merged into one block, its turns would pass reflect's MAX_CHAT_CHARS sooner and be cut, so the
    one-shot would read less of that chat than replay does.
    """
    joined = [dataclasses.replace(chat, turns=list(chat.turns))
              for chats in months_of_chats for chat in chats]
    for position, chat in enumerate(joined, 1):
        chat.key = f"C{position}"
    return joined


def one_shot_prompt(months: list[str], chats: list[reflect.ChatDoc], inputs: Inputs) -> str:
    """Return reflect's extract prompt for every chat at once, worded for the whole span.

    It's reflect.extract_prompt with "today" at the last month's end and no facts carried over, and
    two phrases changed so the model knows it reads several months. It raises HarnessError when
    reflect no longer has either phrase, so a reworded reflect fails here instead of sending a
    prompt that says one month.
    """
    span = months[0] if len(months) == 1 else f"{months[0]} to {months[-1]}"
    prompt = reflect.extract_prompt(months[-1], chats, [], inputs.context, inputs.rejected_shown)
    changes = ((ONE_MONTH_PHRASE, f"You read the user's AI chats from {span}"),
               (f"# Chats from {months[-1]}\n", f"# Chats from {span}\n"))
    for old, new in changes:
        if old not in prompt:
            raise HarnessError(f"reflect's extract prompt has no {old.strip()!r} any more")
        prompt = prompt.replace(old, new, 1)
    return prompt


# --- the command line ---------------------------------------------------------------------------

def add_paid_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags every paid check takes: --vault, --out, a required --cap-usd and --dry-run."""
    parser.add_argument("--vault", help="read this vault instead of BONSAI_VAULT (a copy)")
    parser.add_argument("--out", help="the folder the check's notes go in (new files only)")
    parser.add_argument("--cap-usd", type=float, required=True,
                        help="dollar cap for all profile work on this day, the same line "
                             "dream.filter and dream.reflect spend on (required)")
    parser.add_argument("--dry-run", action="store_true",
                        help="spend nothing: use what's in the cache, stop at the first new call, "
                             "and write no notes")


def make_request(args: argparse.Namespace, settings: config.Config) -> Request:
    """Turn the paid flags into a Request."""
    vault = Path(args.vault) if args.vault else None
    out_folder = Path(args.out) if args.out else None
    return Request(settings, vault, args.cap_usd, out_folder, args.dry_run)


def parse_months(parser: argparse.ArgumentParser, first: str, last: str) -> list[str]:
    """Return every month from `first` to `last`, or stop the parser if they aren't real months."""
    if not (reflect.real_month(first) and reflect.real_month(last)):
        parser.error("--from and --to are months, as YYYY-MM with a month from 01 to 12")
    if first > last:
        parser.error(f"--from {first} comes after --to {last}")
    return dream.filter.months_between(first, last)


def load_settings() -> config.Config | None:
    """Load the settings from .env, or print why they can't load and return None."""
    try:
        return config.load()
    except config.ConfigError as error:
        print(error, file=sys.stderr)
        return None


def use_utf8_output() -> None:
    """Make stdout and stderr write UTF-8, so a chat title in another script never stops a run."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
