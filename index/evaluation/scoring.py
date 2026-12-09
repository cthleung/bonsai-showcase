"""Score a marked sheet against run.json: the two scores for each setup, and the decisions.

For each setup the scores count the questions with a relevant result in its top 5, and the
relevant notes in its top 10 that grep missed, with how many questions had one. "Grep missed" is
counted two ways. The headline is the strict one, where grep's words matched the note nowhere,
since that's the problem hybrid search is for: the user doesn't remember the wording. The second
counts the notes that weren't in grep's top 10, the depth every setup is judged at.

The decision rules are: hybrid search earns its place if it finds chats grep
missed on 3 or more questions, 4B beats 0.6B only if it wins on more than one or two questions,
and a reranker stays only if it pushes relevant hits into the top 5, so each reranker's gains are
shown against plain hybrid. A 4B win counts only beyond the questions 0.6B wins, so 4B has to come
out ahead on 3 or more, so 0.6B is used everywhere if it finds the same chats.
"""
from __future__ import annotations

from dataclasses import dataclass

from index.evaluation.record import RecordedQuestion, RunRecord
from index.evaluation.setups import (DEPTH, GREP, LARGE_EMBEDDER, SMALL_EMBEDDER, Setup)
from index.evaluation.sheet import Marks, SheetError

SCORES_NAME = "scores.md"
TOP = 5                 # a question counts as answered when a relevant result is in the top 5
HYBRID_BAR = 3          # hybrid earns its place by finding chats grep missed on this many questions
LARGE_MODEL_BAR = 3     # 4B beats 0.6B when it wins on this many more questions than 0.6B does


@dataclass(frozen=True)
class MarkedQuestion:
    """Hold one question that's marked done, with the notes the user ticked as relevant."""

    recorded: RecordedQuestion
    relevant: frozenset[str]

    def find_relevant(self, setup_name: str, depth: int) -> set[str]:
        """Return the relevant notes in a setup's top `depth`."""
        return set(self.recorded.ranked.get(setup_name, [])[:depth]) & self.relevant

    def find_never_grepped(self, setup_name: str) -> set[str]:
        """Return the relevant notes in a setup's top 10 that grep's words matched nowhere."""
        return self.find_relevant(setup_name, DEPTH) - self.recorded.grep_matches

    def find_past_grep_top(self, setup_name: str) -> set[str]:
        """Return the relevant notes in a setup's top 10 that weren't in grep's top 10."""
        grep_top = set(self.recorded.ranked.get(GREP, [])[:DEPTH])
        return self.find_relevant(setup_name, DEPTH) - grep_top


@dataclass(frozen=True)
class SetupScore:
    """Hold one setup's scores over the marked questions."""

    setup: Setup
    answered: int
    never_grepped: int
    questions_never_grepped: int
    past_grep_top: int
    questions_past_grep_top: int
    mean_milliseconds: int


@dataclass(frozen=True)
class Scores:
    """Hold everything the report shows: the marked questions, the ones waiting, every setup."""

    run_record: RunRecord
    marked: list[MarkedQuestion]
    waiting: list[int]
    setups: list[SetupScore]


def check_marks(run_record: RunRecord, marks: Marks) -> None:
    """Raise SheetError unless the sheet has exactly the entries run.json gave it, on its notes.

    Two runs over the same questions and index give the same ids in another order, so a marked
    sheet copied from one run to the other passes on its ids alone and every tick lands on
    another note. Each entry's path line has to match as well.
    """
    expected = list_sheet_entries(run_record)
    missing = sorted(expected.keys() - marks.entries.keys())
    unknown = sorted(marks.entries.keys() - expected.keys())
    moved = list_moved_entries(expected, marks)
    if missing or unknown or moved:
        raise SheetError(f"the sheet doesn't match run.json: missing {missing or 'none'}, "
                         f"not in this run {unknown or 'none'}, showing another note "
                         f"{moved or 'none'}")


def list_sheet_entries(run_record: RunRecord) -> dict[str, str]:
    """Return every entry id run.json put on the sheet, with the note it shows."""
    return {entry_id: path for question in run_record.questions
            for entry_id, path in question.entries.items()}


def list_moved_entries(expected: dict[str, str], marks: Marks) -> list[str]:
    """Return the ids on the sheet whose path line names another note than run.json's."""
    return sorted(entry_id for entry_id, mark in marks.entries.items()
                  if entry_id in expected and mark.path != expected[entry_id])


def mark_questions(run_record: RunRecord, marks: Marks) -> tuple[list[MarkedQuestion], list[int]]:
    """Return the questions marked done with their relevant notes, and the numbers still waiting."""
    marked, waiting = [], []
    for question in run_record.questions:
        if question.number not in marks.done:
            waiting.append(question.number)
            continue
        relevant = frozenset(path for entry_id, path in question.entries.items()
                             if marks.entries[entry_id].ticked)
        marked.append(MarkedQuestion(question, relevant))
    return marked, waiting


def score_setup(setup: Setup, marked: list[MarkedQuestion]) -> SetupScore:
    """Work out one setup's scores over the marked questions."""
    answered = sum(1 for question in marked if question.find_relevant(setup.name, TOP))
    never_grepped = [question.find_never_grepped(setup.name) for question in marked]
    past_grep_top = [question.find_past_grep_top(setup.name) for question in marked]
    times = [question.recorded.milliseconds.get(setup.name, 0) for question in marked]
    mean_milliseconds = round(sum(times) / len(times)) if times else 0
    return SetupScore(setup, answered, sum(map(len, never_grepped)), count_nonempty(never_grepped),
                      sum(map(len, past_grep_top)), count_nonempty(past_grep_top),
                      mean_milliseconds)


def count_nonempty(found: list[set[str]]) -> int:
    """Count the questions where a setup found at least one of something."""
    return sum(1 for notes in found if notes)


def score_run(run_record: RunRecord, marks: Marks) -> Scores:
    """Check the sheet against run.json and score every setup on the questions marked done."""
    check_marks(run_record, marks)
    marked, waiting = mark_questions(run_record, marks)
    setup_scores = [score_setup(setup, marked) for setup in run_record.setups]
    return Scores(run_record, marked, waiting, setup_scores)


def count_wins(marked: list[MarkedQuestion], first: str, second: str) -> tuple[int, int]:
    """Count the questions where each setup has more relevant results in its top 5."""
    first_wins = second_wins = 0
    for question in marked:
        first_count = len(question.find_relevant(first, TOP))
        second_count = len(question.find_relevant(second, TOP))
        first_wins += int(first_count > second_count)
        second_wins += int(second_count > first_count)
    return first_wins, second_wins


def judge_hybrid(scores: Scores) -> list[str]:
    """Return one decision line per hybrid setup: does it find chats grep missed often enough."""
    lines = []
    for score in scores.setups:
        if score.setup.mode != "hybrid":
            continue
        earns = score.questions_never_grepped >= HYBRID_BAR
        verdict = "earns its place" if earns else "doesn't earn its place"
        lines.append(f"- **{score.setup.name}** found chats grep never matched on "
                     f"{score.questions_never_grepped} of {len(scores.marked)} questions: it "
                     f"{verdict} ({HYBRID_BAR} or more needed).")
    return lines


def judge_vector_models(scores: Scores) -> list[str]:
    """Return the decision line for the 4B embedding model against the 0.6B one."""
    vector_setups = {setup.embedder: setup.name for setup in scores.run_record.setups
                     if setup.mode == "vector"}
    if LARGE_EMBEDDER not in vector_setups or SMALL_EMBEDDER not in vector_setups:
        return ["- **4B against 0.6B:** both vector setups have to run for this one."]
    large, small = vector_setups[LARGE_EMBEDDER], vector_setups[SMALL_EMBEDDER]
    large_wins, small_wins = count_wins(scores.marked, large, small)
    lead = large_wins - small_wins
    verdict = "beats" if lead >= LARGE_MODEL_BAR else "doesn't beat"
    return [f"- **4B against 0.6B:** {large} had more relevant results in its top 5 on "
            f"{large_wins} questions and {small} on {small_wins}, a lead of {lead}, so 4B "
            f"{verdict} 0.6B (a lead of {LARGE_MODEL_BAR} or more needed)."]


def judge_rerankers(scores: Scores) -> list[str]:
    """Return one line per reranker: the questions where it lifts or drops the top 5."""
    plain = {setup.embedder: setup.name for setup in scores.run_record.setups
             if setup.mode == "hybrid" and not setup.reranker}
    lines = []
    for setup in scores.run_record.setups:
        if setup.mode != "hybrid" or not setup.reranker:
            continue
        if setup.embedder not in plain:
            lines.append(f"- **{setup.name}:** plain hybrid search didn't run, so nothing to "
                         "compare it with.")
            continue
        gains, losses = count_wins(scores.marked, setup.name, plain[setup.embedder])
        lines.append(f"- **{setup.name}** against {plain[setup.embedder]}: more relevant results "
                     f"in the top 5 on {gains} questions, fewer on {losses}.")
    return lines


def render_scores(scores: Scores) -> str:
    """Return the scores report's text: setups, decisions, what didn't run and each question."""
    total = len(scores.run_record.questions)
    made = scores.run_record.made
    lines = ["# Search eval scores", "",
             f"Run made {made}. Marked {len(scores.marked)} of {total} questions."]
    if scores.waiting:
        verb = "isn't" if len(scores.waiting) == 1 else "aren't"
        waiting = name_questions(scores.waiting)
        lines += ["", f"{waiting} {verb} marked done yet, so nothing here is final."]
    lines += ["", "## Setups", ""] + render_setup_table(scores.setups)
    lines += ["", "## Decisions", ""]
    lines += judge_hybrid(scores) + judge_vector_models(scores) + judge_rerankers(scores)
    if scores.run_record.not_run:
        lines += ["", "## Setups that didn't run", ""]
        lines += [f"- **{name}:** {reason}" for name, reason in scores.run_record.not_run.items()]
    lines += ["", "## Questions", ""] + render_question_table(scores)
    return "\n".join(lines) + "\n"


def render_setup_table(setup_scores: list[SetupScore]) -> list[str]:
    """Return the table of every setup's scores, with a line saying what each column counts."""
    lines = ["| Setup | Top 5 | Grep never matched | On questions | Not in grep's top 10 "
             "| On questions | Mean ms |",
             "|---|---|---|---|---|---|---|"]
    for score in setup_scores:
        lines.append(f"| {score.setup.name} | {score.answered} | {score.never_grepped} "
                     f"| {score.questions_never_grepped} | {score.past_grep_top} "
                     f"| {score.questions_past_grep_top} | {score.mean_milliseconds} |")
    lines += ["", "Top 5 is the number of questions with a relevant result in the setup's top 5. "
              "Grep never matched counts the relevant notes in its top 10 that grep's words "
              "matched nowhere, the headline meaning of a chat grep missed, and the next column "
              "says on how many questions it found one. The two columns after count the same "
              "against grep's top 10. Mean ms includes embedding the question, and grep's time "
              "leaves out reading the notes, which it does once for every question."]
    return lines


def render_question_table(scores: Scores) -> list[str]:
    """Return a table of each marked question: its relevant notes and each setup's finds."""
    names = [setup.name for setup in scores.run_record.setups]
    lines = ["| Question | Relevant | " + " | ".join(names) + " |",
             "|---|---|" + "---|" * len(names)]
    for question in scores.marked:
        cells = [describe_finds(question, name) for name in names]
        lines.append(f"| {question.recorded.number} | {len(question.relevant)} | "
                     + " | ".join(cells) + " |")
    lines += ["", "Each cell is the relevant results in the setup's top 5, then in its top 10."]
    without_grep_line = [question.number for question in scores.run_record.questions
                         if not question.grep_words_given]
    if without_grep_line:
        lines.append(f"{name_questions(without_grep_line)} had no grep line, so grep used its "
                     "own words.")
    return lines


def name_questions(numbers: list[int]) -> str:
    """Return "Question 3" or "Questions 2, 3 and 4" for a list of question numbers."""
    if len(numbers) == 1:
        return f"Question {numbers[0]}"
    listed = ", ".join(str(number) for number in numbers[:-1])
    return f"Questions {listed} and {numbers[-1]}"


def describe_finds(question: MarkedQuestion, setup_name: str) -> str:
    """Return a table cell with a setup's relevant results in its top 5, then in its top 10."""
    top_five = len(question.find_relevant(setup_name, TOP))
    top_ten = len(question.find_relevant(setup_name, DEPTH))
    return f"{top_five} / {top_ten}"
