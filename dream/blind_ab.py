"""Run the blind A/B: replay against one-shot, judged by the user on questions they held back.

    python -m dream.blind_ab run --vault <copy> --from <YYYY-MM> --to <YYYY-MM> \\
        --questions <file> --out <folder> --cap-usd <dollars> [--dry-run]
    python -m dream.blind_ab score --sheet "<folder>/blind ab sheet.md"

`run` builds both arms' claims from the same chats (dream.harness says what each arm is), and only
then opens the questions file, so no question can steer either profile. One model call per arm
answers every question from that arm's kept claims alone, with the same prompt and model for both.
The two answers to each question go on a sheet as A and B, in an order a random draw picks for each
question, and the key that says which is which stays in BONSAI_STATE, never next to the sheet.

The questions file is the user's own: one question per line, in a text file outside this repo and
outside the vault, since the night job and the profile run read the vault and a file in the repo
can be committed. Blank lines and lines starting with # are skipped, and a leading "- ", "* " or
"1." is taken off. A question that names an excluded topic is left out.

The user ticks one box under each question, and `score` reads the ticks, unblinds them with the key
and writes `blind ab result.md` next to the sheet: how often each arm won, the ties, and a sign test
on the picks that chose a side. `score` calls no model, so it takes no cap.

A dry run stops before the questions file is opened: it logs which arms the cache already answers
and where each other arm would first spend. `run` exits with 0 when the sheet is written or the dry
run is done, 1 when the months have no chats, neither arm kept a claim or a model call failed, and
2 when a guard refused.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import math
import random
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

import dream.filter
from common import config, notes
from dream import guards, harness, propose, reflect

REPLAY = "replay"
ONE_SHOT = harness.ONE_SHOT_LABEL
ARMS = (REPLAY, ONE_SHOT)
ANSWER_CALL_USD = 0.50
SHEET_NAME = "blind ab sheet.md"
RESULT_NAME = "blind ab result.md"
KEYS_DIR = "blind-ab"
SHEET_ID_FIELD = "ab_sheet"
NO_ANSWER = "(No answer came back for this question.)"
UNMARKED = "unmarked"
MORE_THAN_ONE = "more than one box"
PICK_BOXES = (("A", "A is better"), ("B", "B is better"), ("same", "Both as good"),
              ("neither", "Neither answers it"))
PICK_BY_LABEL = {label: pick for pick, label in PICK_BOXES}
OUTCOMES = (REPLAY, ONE_SHOT, "same", "neither", UNMARKED)
OUTCOME_NAMES = {REPLAY: "Replay won", ONE_SHOT: "One-shot won", "same": "Both as good",
                 "neither": "Neither answered it", UNMARKED: "Not marked"}
KIND_ORDER = ("said", "told", "did", "interpretation", "contradiction", "unknown")
QUESTION_MARKER = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")
QUESTION_HEADING = re.compile(r"^## (Q\d+)\. ", re.M)
TICKED_BOX = re.compile(r"^\s*- \[([xX ])\]\s+(.+?)\s*$", re.M)
NOTE_LINE = re.compile(r"^Note:[ \t]*(.*)$", re.M)
LINK = re.compile(r"\[\[([^\]\n|]*)(?:\|[^\]\n]*)?\]\]")

ANSWER_INSTRUCTIONS = """\
You answer questions about the user from a list of what is known about them. Use they/them for
the user.

Use only the list below. Each line in it was drawn from the user's own words in their AI chats,
with the quotes it rests on. If the list doesn't answer a question, answer "The notes don't say."
and nothing else. Never guess, and never add anything the list doesn't say.

Answer each question in one to three plain sentences, about the user, in the third person. Don't
name chats, links or the list itself. Return one answer for every question id (Q1, Q2...).

{rules}"""

ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answers"],
    "properties": {"answers": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "answer"],
        "properties": {"id": {"type": "string"}, "answer": {"type": "string"}}}}},
}


@dataclass
class Comparison:
    """Hold what the A/B compares: the months both arms read and the user's questions file."""

    months: list[str]
    questions_path: Path
    max_chats: int = reflect.MAX_CHATS
    seed: int | None = None


@dataclass(frozen=True)
class Question:
    """Hold one held-back question and its id on the sheet (Q1, Q2 and on)."""

    question_id: str
    text: str


@dataclass
class Sheet:
    """Hold one blind sheet: its id, the questions, both answers to each and which arm is A."""

    sheet_id: str
    day: str
    comparison: Comparison
    questions: list[Question]
    answers: dict[str, dict[str, str]]
    replay_first: dict[str, bool]
    visibility: str
    kept: dict[str, int]
    costs: dict[str, float]

    def slots(self, question_id: str) -> dict[str, str]:
        """Return which arm wrote answer A and which wrote answer B for one question."""
        if self.replay_first[question_id]:
            return {"A": REPLAY, "B": ONE_SHOT}
        return {"A": ONE_SHOT, "B": REPLAY}

    def key_record(self) -> dict:
        """Return the key as it's saved in BONSAI_STATE, with the questions and both answers."""
        questions = [{"id": question.question_id, "text": question.text}
                     for question in self.questions]
        slots = {question.question_id: self.slots(question.question_id)
                 for question in self.questions}
        return {"sheet": self.sheet_id, "made": self.day, "months": self.comparison.months,
                "questions_file": str(self.comparison.questions_path), "questions": questions,
                "slots": slots,
                "answers": self.answers, "visibility": self.visibility, "kept": self.kept,
                "costs": self.costs}


# --- run ----------------------------------------------------------------------------------------

def run(request: harness.Request, comparison: Comparison) -> int:
    """Build both arms, answer the questions from each and write the blind sheet.

    It returns 0 when the sheet is written or the dry run is done, 1 when the months have no chats
    about the user, neither arm kept a claim or a model call failed (each with nothing written),
    and 2 when a guard refused.
    """
    return harness.run_guarded(request, "blind_ab",
                               functools.partial(make_sheet, comparison=comparison))


def make_sheet(session: harness.Harness, comparison: Comparison) -> int:
    """Do the work of `run` inside the harness's guards and lock."""
    # 1. Check the questions file is there and outside the repo and the vault, without opening it.
    check_questions_place(session, comparison.questions_path)
    # 2. Plan the one-shot before any call, so a prompt too big for one call is refused before
    #    replay spends anything, and months with no chats stop here.
    inputs = harness.load_inputs(session, comparison.max_chats, comparison.months)
    one_shot_batch = plan_one_shot_arm(session, inputs, comparison.months)
    if one_shot_batch is None:
        session.log("blind_ab: no chats about the user in these months (run dream.filter first)")
        return 1
    try:
        # 3. Build both arms from the same chats, before any question is read.
        arms = build_arms(session, inputs, comparison.months, one_shot_batch)
        # 4. A dry run stops here, so the questions file is never opened.
        if session.dry_run:
            report_dry_run(session, arms, comparison)
            return 0
        # 5. Stop when neither arm kept a claim, since both answers would come from an empty list.
        if not any(arms[arm].kept for arm in ARMS):
            session.log("blind_ab: neither arm kept a claim, so the questions file stays unopened")
            return 1
        # 6. Open the questions now that both profiles are fixed, and answer them from each.
        questions = read_questions(comparison.questions_path, inputs.topics, session.log)
        answers = {arm: answer_questions(session, arm, arms[arm], questions) for arm in ARMS}
    except propose.ProposeError as error:
        session.log(f"blind_ab: stopped, so nothing was written: {error}")
        return 1
    # 7. Draw the order for each question, save the key in BONSAI_STATE, then write the sheet.
    sheet = draw_sheet(session, comparison, questions, arms, answers)
    write_sheet(session, sheet)
    return 0


def plan_one_shot_arm(session: harness.Harness, inputs: harness.Inputs,
                      months: list[str]) -> harness.Batch | None:
    """Return the one-shot's extract call, cached under the span it reads, or None with no chats."""
    folder = session.cache_folder(ONE_SHOT, f"{months[0]} to {months[-1]}")
    return harness.plan_one_shot(session, inputs, months, folder)


def build_arms(session: harness.Harness, inputs: harness.Inputs, months: list[str],
               one_shot_batch: harness.Batch) -> dict[str, harness.Claims | None]:
    """Build the replay and one-shot claims, each in a cache folder of its own.

    Replay's folder is named for the first month only. Each month's prompt depends on the months
    before it and never on the ones after, so a shorter run from the same start reads the months it
    already paid for. In a dry run an arm that would spend comes back as None, after a log line
    saying where it stops.
    """
    builders = {
        REPLAY: functools.partial(harness.replay, session, inputs, months,
                                  session.cache_folder(REPLAY, f"from {months[0]}")),
        ONE_SHOT: functools.partial(harness.build_claims, session, inputs, one_shot_batch),
    }
    return {arm: harness.run_step(session, arm, build) for arm, build in builders.items()}


def report_dry_run(session: harness.Harness, arms: dict, comparison: Comparison) -> None:
    """Log what a full run would do, and leave the questions file unopened."""
    for arm in ARMS:
        if arms[arm] is not None:
            session.log(f"blind_ab: dry run: {arm} is in the cache, with "
                        f"{len(arms[arm].kept)} claims kept")
    size = comparison.questions_path.stat().st_size
    ceiling = (len(comparison.months) * harness.MONTH_CEILING_USD + harness.ONE_SHOT_CEILING_USD
               + len(ARMS) * ANSWER_CALL_USD)
    session.log(f"blind_ab: dry run: the questions file ({size:,} bytes) stays unopened; a full "
                f"run's calls are held to ${ceiling:.2f} by their own caps, and to the "
                f"${session.budget.remaining():.2f} that --cap-usd leaves on {session.day}")


def check_questions_place(session: harness.Harness, path: Path) -> None:
    """Raise Refused unless the questions file exists outside this repo and outside the vault.

    It only looks at where the file is, and never opens it.
    """
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise guards.Refused(f"no questions file at {path}")
    for place in (harness.REPO_ROOT, session.vault, Path(session.settings.vault)):
        if resolved.is_relative_to(Path(place).resolve()):
            raise guards.Refused(f"the questions file is inside {place}; keep it outside the "
                                 f"repo and the vault, where nothing reads it before the test")


def read_questions(path: Path, topics: list[str], log) -> list[Question]:
    """Read the held-back questions, one per line, leaving out any that names an excluded topic.

    It raises Refused when the file holds no question at all.
    """
    _, body = notes.parse(Path(path).read_text(encoding="utf-8"))
    lines = [question_text(line) for line in body.splitlines()]
    lines = [line for line in lines if line]
    kept = [line for line in lines if not dream.filter.excluded_topic(line, topics)]
    if len(kept) < len(lines):
        log(f"blind_ab: left out {len(lines) - len(kept)} questions that name an excluded topic")
    if not kept:
        raise guards.Refused(f"no questions in {path}")
    return [Question(f"Q{number}", text) for number, text in enumerate(kept, 1)]


def question_text(line: str) -> str:
    """Return a line's question with any list marker taken off, or "" for a blank or # line."""
    line = line.strip()
    if not line or line.startswith("#"):
        return ""
    return " ".join(QUESTION_MARKER.sub("", line).split())


# --- answers ------------------------------------------------------------------------------------

def plain_links(text: str) -> str:
    """Return `text` with every [[link]] turned into the plain name inside it."""
    return LINK.sub(lambda match: match.group(1), str(text or ""))


def profile_order(claim: reflect.Claim) -> tuple:
    """Return one claim's sort key: its kind, then its date, then its words.

    Both arms' lists are sorted by it, so the order of a list says nothing about which arm made it.
    """
    kind = KIND_ORDER.index(claim.kind) if claim.kind in KIND_ORDER else len(KIND_ORDER)
    return kind, claim.date, reflect.norm(claim.text)


def merge_repeats(claims: list[reflect.Claim]) -> list[reflect.Claim]:
    """Return the claims with each repeat folded into the first claim of its kind and words.

    Reflect's extract prompt tells each later month to repeat a fact already noted in the same
    words, so replay keeps that fact once a month, while the one-shot's quote check folds repeats
    inside its one call. Folding both arms the same way keeps the two answer prompts alike.
    """
    merged: dict[tuple[str, str], reflect.Claim] = {}
    for claim in claims:
        same_claim = (claim.kind, reflect.norm(claim.text))
        if same_claim not in merged:
            merged[same_claim] = dataclasses.replace(claim, quotes=list(claim.quotes))
            continue
        first = merged[same_claim]
        first.quotes += [quote for quote in claim.quotes if quote not in first.quotes]
    return list(merged.values())


def render_profile(claims: list[reflect.Claim]) -> str:
    """Write kept claims as the list an answer is written from, the same way for both arms.

    Claim ids are left out, since an id names its month or the one-shot and so would say which arm
    made the list.
    """
    lines = []
    for claim in sorted(merge_repeats(claims), key=profile_order):
        lines.append(f"- [{reflect.claim_label(claim)}] {plain_links(claim.text)} ({claim.date})\n")
        lines += [f'  > "{quote["quote"]}" ({quote["date"]})\n' for quote in claim.quotes]
    return "".join(lines) or "(nothing)\n"


def answer_prompt(claims: list[reflect.Claim], questions: list[Question]) -> str:
    """Return the prompt that answers every question from one arm's kept claims alone."""
    parts = [ANSWER_INSTRUCTIONS.format(rules=propose.WRITING_RULES),
             "\n# What is known about the user\n\n", render_profile(claims), "\n# Questions\n\n"]
    parts += [f"- {question.question_id}: {question.text}\n" for question in questions]
    return "".join(parts)


def answer_questions(session: harness.Harness, arm: str, claims: harness.Claims,
                     questions: list[Question]) -> dict[str, str]:
    """Answer every question from one arm's kept claims in one call, tidied the same for both arms.

    The answers' cost is added to the arm's, so the key records what each arm cost in all.
    """
    call = reflect.ModelCall(f"{arm} answers", answer_prompt(claims.kept, questions),
                             ANSWER_SCHEMA, ANSWER_CALL_USD, reflect.CHECK_MODEL)
    raw, cost = session.ask(session.cache_folder(KEYS_DIR), call)
    claims.cost += cost
    given = {str(item.get("id", "")).strip(): item.get("answer", "")
             for item in raw.get("answers") or []}
    return {question.question_id: clean_answer(given.get(question.question_id, ""))
            for question in questions}


def clean_answer(text: str) -> str:
    """Return an answer on one line, with links made plain and dashes made spaced hyphens."""
    text = propose.tidy(" ".join(plain_links(text).split()))
    return text or NO_ANSWER


# --- the sheet and its key ----------------------------------------------------------------------

def draw_sheet(session: harness.Harness, comparison: Comparison, questions: list[Question],
               arms: dict[str, harness.Claims], answers: dict[str, dict[str, str]]) -> Sheet:
    """Draw, for each question on its own, whether replay's answer is A or B.

    A fresh random seed makes each sheet's order its own, and tests pass a fixed one.
    """
    seed = comparison.seed if comparison.seed is not None else secrets.randbits(64)
    draw = random.Random(seed)
    replay_first = {question.question_id: draw.random() < 0.5 for question in questions}
    visibility = reflect.visibility(arms[REPLAY].kept + arms[ONE_SHOT].kept)
    sheet_id = f"{session.day}-{secrets.token_hex(4)}"
    kept = {arm: len(arms[arm].kept) for arm in ARMS}
    costs = {arm: round(arms[arm].cost, 6) for arm in ARMS}
    return Sheet(sheet_id, session.day, comparison, questions, answers, replay_first, visibility,
                 kept, costs)


def key_path(state: Path, sheet_id: str) -> Path:
    """Return where a sheet's key is kept: BONSAI_STATE/profile/blind-ab/<sheet id>.json."""
    return Path(state) / dream.filter.PROFILE_DIR / KEYS_DIR / f"{sheet_id}.json"


def write_sheet(session: harness.Harness, sheet: Sheet) -> None:
    """Save the key in BONSAI_STATE, then write the sheet, so a sheet on disk always has its key."""
    guards.save_json(key_path(session.state, sheet.sheet_id), sheet.key_record())
    meta, body = render_sheet(sheet)
    hits = reflect.check_written(body)
    if hits:
        session.log(f"blind_ab: writing-rule hits on the sheet: {hits}")
    out_folder = Path(session.out_folder)
    reflect.write_new(out_folder, {SHEET_NAME: (meta, body)})
    session.log(f"blind_ab: wrote {out_folder / SHEET_NAME}; ${session.budget.spent():.4f} of "
                f"${session.budget.cap:.2f} spent on profile work on {session.day}")


def render_sheet(sheet: Sheet) -> tuple[dict, str]:
    """Write the sheet the user marks, with nothing on it that says which arm wrote which answer."""
    span = ", ".join(sheet.comparison.months)
    meta = {"title": f"Blind A/B {sheet.day}", "date": sheet.day, "type": "review",
            "source": "agent", "visibility": sheet.visibility, SHEET_ID_FIELD: sheet.sheet_id,
            "tags": ["profile", "spike", "ab"]}
    body = [f"# Blind A/B, {sheet.day}\n\n",
            f"Two answers to each of your held-back questions, each written from a list of what "
            f"your chats in {span} say about you. Both lists came from the same chats. Which list "
            f"wrote answer A is drawn at random for each question, and the key is in BONSAI_STATE, "
            f"so nothing on this sheet says which is which.\n\n",
            "Tick one box under each question and add a note if you like. Then run "
            "`python -m dream.blind_ab score --sheet` with this note's path.\n"]
    for question in sheet.questions:
        slots = sheet.slots(question.question_id)
        body.append(f"\n## {question.question_id}. {question.text}\n\n")
        body += [f"**{slot}:** {sheet.answers[slots[slot]][question.question_id]}\n\n"
                 for slot in "AB"]
        body += [f"- [ ] {label}\n" for _, label in PICK_BOXES]
        body.append("\nNote:\n")
    return meta, "".join(body)


# --- score --------------------------------------------------------------------------------------

def score(settings: config.Config, sheet_path: Path, log=None,
          now: datetime.datetime | None = None) -> int:
    """Read the user's ticks on a sheet, unblind them with its key and write the result next to it.

    It returns 0 when the result is written, and 2 when the sheet or its key is missing or a result
    note is already there.
    """
    say = log or functools.partial(guards.log, Path(settings.state))
    try:
        return write_result(settings, Path(sheet_path), say, now or datetime.datetime.now())
    except guards.Refused as error:
        say(f"blind_ab: refused: {error}")
        return harness.REFUSED_EXIT


def write_result(settings: config.Config, sheet_path: Path, say, now: datetime.datetime) -> int:
    """Do the work of `score`: find the key, read the ticks, save the picks and write the tally."""
    # 1. Find the sheet's key in BONSAI_STATE by the id in the sheet's frontmatter.
    if not sheet_path.is_file():
        raise guards.Refused(f"no sheet at {sheet_path}")
    meta, body = notes.read_note(sheet_path)
    path = key_path(settings.state, str(meta.get(SHEET_ID_FIELD) or ""))
    key = guards.load_json(path, {})
    if not meta.get(SHEET_ID_FIELD) or not key.get("slots"):
        raise guards.Refused(f"no key for this sheet in BONSAI_STATE ({path.name})")
    # 2. Read one tick per question, and turn each A or B back into the arm behind it.
    picks = read_picks(body)
    key["picks"] = {question: picks.get(question, "") for question in key["slots"]}
    key["outcomes"] = {question: unblind(key["picks"][question], slots)
                       for question, slots in key["slots"].items()}
    key["notes"] = read_notes(body)
    key["scored"] = now.isoformat(timespec="seconds")
    # 3. Write the tally next to the sheet as a new note, then save the picks with the key.
    result_meta, result_body = render_result(key, now.date().isoformat())
    reflect.write_new(sheet_path.parent, {RESULT_NAME: (result_meta, result_body)})
    guards.save_json(path, key)
    say(f"blind_ab: wrote {sheet_path.parent / RESULT_NAME}")
    return 0


def split_questions(body: str) -> list[tuple[str, str]]:
    """Return each question's id and the text of its section on the sheet."""
    pieces = QUESTION_HEADING.split(body)
    return list(zip(pieces[1::2], pieces[2::2]))


def read_picks(body: str) -> dict[str, str]:
    """Return each question's pick from its ticked box: A, B, same, neither, or why it has none."""
    return {question: pick_of(section) for question, section in split_questions(body)}


def pick_of(section: str) -> str:
    """Return the one box ticked in a question's section, or why there isn't exactly one."""
    ticked = [PICK_BY_LABEL[label] for box, label in TICKED_BOX.findall(section)
              if box in "xX" and label in PICK_BY_LABEL]
    if len(ticked) == 1:
        return ticked[0]
    return MORE_THAN_ONE if ticked else ""


def read_notes(body: str) -> dict[str, str]:
    """Return the note the user wrote under each question, for the questions that have one."""
    found = {}
    for question, section in split_questions(body):
        match = NOTE_LINE.search(section)
        if match and match.group(1).strip():
            found[question] = match.group(1).strip()
    return found


def unblind(pick: str, slots: dict[str, str]) -> str:
    """Turn a pick of A or B into its arm, keep a tie or a "neither", and mark the rest unmarked."""
    if pick in slots:
        return slots[pick]
    return pick if pick in ("same", "neither") else UNMARKED


def sign_test(wins: int, losses: int) -> float:
    """Return the two-sided p-value of an exact sign test over the picks that chose a side."""
    total = wins + losses
    if not total:
        return 1.0
    tail = sum(math.comb(total, count) for count in range(min(wins, losses) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def render_result(key: dict, today: str) -> tuple[dict, str]:
    """Write the unblinded tally: each arm's wins, the ties, a sign test and every pick."""
    counts = {outcome: list(key["outcomes"].values()).count(outcome) for outcome in OUTCOMES}
    p_value = sign_test(counts[REPLAY], counts[ONE_SHOT])
    texts = {question["id"]: question["text"] for question in key["questions"]}
    meta = {"title": f"Blind A/B result {key['made']}", "date": today, "type": "report",
            "source": "agent", "visibility": key.get("visibility") or "private",
            "tags": ["profile", "spike", "ab"]}
    body = [f"# Blind A/B result, {key['made']}\n\n",
            f"Scored {today} from [[{Path(SHEET_NAME).stem}]]. The key turned each A and B back "
            f"into the list behind it. Replay built its list one month at a time in date order, "
            f"each month seeing the facts kept before it. One-shot built its list from the same "
            f"chats in one call. Months: {', '.join(key['months'])}.\n\n"]
    body += [f"- {OUTCOME_NAMES[outcome]}: {counts[outcome]}\n" for outcome in OUTCOMES]
    body.append(f"\nSign test on the {counts[REPLAY] + counts[ONE_SHOT]} picks that chose a side: "
                f"p = {p_value:.3f}, two-sided.\n\n## By question\n\n")
    for question, outcome in key["outcomes"].items():
        note = key.get("notes", {}).get(question)
        noted = f" Your note: {note}" if note else ""
        body.append(f"- {question}. {texts.get(question, '')} **{OUTCOME_NAMES[outcome]}.**"
                    f"{noted}\n")
    return meta, "".join(body)


# --- the command line ---------------------------------------------------------------------------

def make_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Return the command line's parser and its `run` subcommand's parser."""
    parser = argparse.ArgumentParser(prog="python -m dream.blind_ab",
                                     description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="build both arms and write the blind sheet")
    harness.add_paid_arguments(run_parser)
    run_parser.add_argument("--from", dest="first", required=True, help="first month, YYYY-MM")
    run_parser.add_argument("--to", dest="last", required=True, help="last month, YYYY-MM")
    run_parser.add_argument("--questions", required=True,
                            help="the held-back questions, one per line, outside the repo and "
                                 "the vault")
    run_parser.add_argument("--max-chats", type=int, default=reflect.MAX_CHATS,
                            help="chats read per month")
    score_parser = commands.add_parser("score", help="unblind the ticks on a sheet")
    score_parser.add_argument("--sheet", required=True, help="the sheet with your ticks")
    return parser, run_parser


def main(argv: list[str] | None = None) -> int:
    """Run `run` or `score` from the command line."""
    harness.use_utf8_output()
    parser, run_parser = make_parser()
    args = parser.parse_args(argv)
    months = []
    if args.command == "run":
        months = harness.parse_months(run_parser, args.first, args.last)
    settings = harness.load_settings()
    if settings is None:
        return 1
    if args.command == "score":
        return score(settings, Path(args.sheet))
    comparison = Comparison(months, Path(args.questions), args.max_chats)
    return run(harness.make_request(args, settings), comparison)


if __name__ == "__main__":
    sys.exit(main())
