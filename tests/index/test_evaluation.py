"""Tests for the 8.6 search eval harness (index/evaluation/), on made-up questions.

Every index here is a temp one built from the made-up vault in conftest.py with a fake embedder,
and the models are fakes handed to the runner, so nothing starts llama.cpp, touches the GPU or
downloads a model. The only real server code reached is the check that a missing llama-server
stops a setup, which starts nothing.
"""
from __future__ import annotations

import json
import random
import re
from contextlib import contextmanager
from dataclasses import replace

import pytest

from common.notes import render
from index import build, search, store
from index.evaluation import scoring
from index.evaluation.__main__ import (list_check_lines, parse_model_overrides, run_command,
                                       score_command, RunOptions)
from index.evaluation.grep import NoteText, grep_notes, read_notes
from index.evaluation.live import EVAL_EMBED_PORT, LiveModels, list_model_files
from index.evaluation.questions import Question, QuestionsError, parse_questions
from index.evaluation.record import RECORD_NAME, RecordedQuestion, RunRecord
from index.evaluation.runner import QuestionRun, make_query_vectors, run_eval
from index.evaluation.setups import (BGE_RERANKER, LARGE_EMBEDDER, LARGE_RERANKER, SETUPS,
                                     SMALL_EMBEDDER, SMALL_RERANKER, Answer, Setup, SetupFailed,
                                     SetupModels, answer_with_index)
from index.evaluation.sheet import (SHEET_NAME, EntryMark, Marks, SheetError, pool_question,
                                    read_marks)
from index.evaluation.snapshot import IndexBehind
from index.models import ModelError
from tests.index.conftest import (CHAT2_REL, CHAT_REL, MEMORY_REL, PROFILE_REL, FakeEmbedder,
                                  FakeReranker, chat_body, chat_meta, write, write_chat)

QUESTIONS_TEXT = """---
title: made-up eval questions
---
# Made-up questions

Anything that isn't a numbered line is left alone.

1. how did I set up raid on the nas
   grep: RAID, synology
2. where do I get soup dumplings
   grep: 小籠包
3. how do I say thank you in Japanese
4. when should the tomatoes get watered
   grep: sprinkler
"""

ENTRY_LINE = re.compile(r"^- \[ \] \*\*(\d+)\.(\d+)\*\*")
NEW_CHAT_REL = "3 Resources/chats/chatgpt/2026/2026-11-20 new raid talk (zz99yy88).md"
EMPTY_CHAT_REL = "3 Resources/chats/chatgpt/2026/2026-11-21 synology raid (ee11ff22).md"


class FakeModels:
    """Hand the runner temp indexes and fake models by key, and count how many are open at once."""

    def __init__(self, indexes, embedders, rerankers):
        """Keep the index path and the fake model for each key."""
        self.indexes = indexes
        self.embedders = embedders
        self.rerankers = rerankers
        self.open_now = 0
        self.most_open = 0
        self.opened: list[str] = []

    def open_index(self, embedder_key):
        """Open a temp index, or refuse the way live.py does when there isn't one."""
        if embedder_key not in self.indexes:
            raise SetupFailed(f"no index for {embedder_key}")
        return store.connect(self.indexes[embedder_key])

    @contextmanager
    def open_embedder(self, embedder_key):
        """Hand over a fake embedding model while the block runs."""
        with self.open_model(embedder_key, self.embedders) as embedder:
            yield embedder

    @contextmanager
    def open_reranker(self, reranker_key):
        """Hand over a fake reranker while the block runs."""
        with self.open_model(reranker_key, self.rerankers) as reranker:
            yield reranker

    @contextmanager
    def open_model(self, key, models_by_key):
        """Hand over one fake model, refusing a key it doesn't have, and count it as open."""
        if key not in models_by_key:
            raise SetupFailed(f"no {key} model")
        self.opened.append(key)
        self.open_now += 1
        self.most_open = max(self.most_open, self.open_now)
        try:
            yield models_by_key[key]
        finally:
            self.open_now -= 1


class WrongScoreCount:
    """Stand in for a reranker that answers with the wrong number of scores."""

    def rerank(self, query, docs):
        """Return no scores at all, which search.run() treats as a failed rerank."""
        return []


class BrokenReranker:
    """Stand in for a reranker whose server fails on every call."""

    def rerank(self, query, docs):
        """Fail the way the llama-server client does."""
        raise ModelError("http://127.0.0.1:8094: connection refused")


def make_small_settings(index_settings, tmp_path):
    """Return the settings of the small embedding model's own index, beside the configured one."""
    return replace(index_settings, state=tmp_path / "small-state",
                   embed_model=tmp_path / "small-embed.gguf")


@pytest.fixture
def indexes(index_settings, tmp_path):
    """Build the configured index and a second one for the small embedding model."""
    build.build(index_settings, FakeEmbedder())
    small_settings = make_small_settings(index_settings, tmp_path)
    build.build(small_settings, FakeEmbedder())
    return {LARGE_EMBEDDER: index_settings.db_path, SMALL_EMBEDDER: small_settings.db_path}


def make_fake_models(indexes, leave_out=()):
    """Return fake models for every key the setups use, minus the ones named in leave_out."""
    embedders = {LARGE_EMBEDDER: FakeEmbedder(), SMALL_EMBEDDER: FakeEmbedder()}
    rerankers = {LARGE_RERANKER: FakeReranker(), SMALL_RERANKER: FakeReranker(),
                 BGE_RERANKER: FakeReranker()}
    for key in leave_out:
        embedders.pop(key, None)
        rerankers.pop(key, None)
    return FakeModels(indexes, embedders, rerankers)


def write_new_chat(vault):
    """Write a chat full of grep words, the kind capture adds after the night's build."""
    turns = [("2026-11-20", "raid raid raid on the synology again",
              "RAID 5 on a synology needs three drives.")]
    meta = chat_meta("new raid talk", "chatgpt", "zz99yy88xx", "2026-11-20")
    return write(vault, NEW_CHAT_REL, render(meta, chat_body("new raid talk", "ChatGPT", turns)))


def write_questions(tmp_path):
    """Write the made-up questions file and return its path."""
    path = tmp_path / "index eval questions.md"
    path.write_text(QUESTIONS_TEXT, encoding="utf-8")
    return path


def mark_sheet(out_dir, relevant_paths, done=None):
    """Tick the entries whose note is in relevant_paths[question], then tick the done boxes.

    It reads the entry ids from run.json, the way only a test may, since the user never opens it.
    """
    run_record = json.loads((out_dir / RECORD_NAME).read_text(encoding="utf-8"))
    ticked = set()
    for question in run_record["questions"]:
        for entry in question["entries"]:
            if entry["path"] in relevant_paths.get(question["number"], ()):
                ticked.add(entry["id"])
    done = set(relevant_paths) if done is None else set(done)
    sheet_path = out_dir / SHEET_NAME
    lines = []
    for line in sheet_path.read_text(encoding="utf-8").splitlines():
        entry_match = ENTRY_LINE.match(line)
        if entry_match and f"{entry_match.group(1)}.{entry_match.group(2)}" in ticked:
            line = line.replace("- [ ]", "- [x]", 1)
        done_match = re.match(r"^- \[ \] \*\*Question (\d+) done\*\*", line)
        if done_match and int(done_match.group(1)) in done:
            line = line.replace("- [ ]", "- [X]", 1)
        lines.append(line)
    sheet_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- the questions file -----------------------------------------------------------------------

def test_questions_file_gives_numbers_grep_words_and_falls_back_to_the_question():
    """Check that the questions file gives numbers and grep words, and falls back to the text."""
    question_list = parse_questions(QUESTIONS_TEXT)
    assert [question.number for question in question_list] == [1, 2, 3, 4]
    assert question_list[0].grep_words == ("RAID", "synology") and question_list[0].grep_words_given
    assert question_list[1].grep_words == ("小籠包",)
    assert question_list[2].grep_words == ("say", "thank", "japanese")
    assert not question_list[2].grep_words_given


def test_questions_file_refuses_a_repeat_an_orphan_grep_line_and_no_questions():
    """Check that the questions file refuses a repeat, an orphan grep line and no questions."""
    with pytest.raises(QuestionsError, match="question 1 is on line 1 and again on line 2"):
        parse_questions("1. one\n1. one again\n")
    with pytest.raises(QuestionsError, match="no question above it"):
        parse_questions("grep: nas\n1. one\n")
    with pytest.raises(QuestionsError, match="no questions found"):
        parse_questions("# just a heading\n\n  1. indented, so not a question\n")


# --- grep ---------------------------------------------------------------------------------------

def test_grep_matches_any_word_ignoring_case_and_puts_the_most_words_first():
    """Check that grep matches any word ignoring case and puts the most words first."""
    note_texts = [NoteText("a.md", "nas only, nas again", "2025-01-01"),
                  NoteText("b.md", "raid and nas", "2024-01-01"),
                  NoteText("c.md", "nothing here", "2026-01-01"),
                  NoteText("d.md", "nas once", "2026-01-01")]
    matches = grep_notes(note_texts, ("NAS", "raid"))
    assert [match.path for match in matches] == ["b.md", "a.md", "d.md"]
    assert grep_notes(note_texts, ("",)) == []


def test_grep_only_reads_the_notes_the_index_covers(index_settings, indexes):
    """Check that grep only reads the notes the index covers."""
    database = store.connect(indexes[LARGE_EMBEDDER])
    try:
        paths = {note.path for note in read_notes(index_settings.vault, database)}
    finally:
        database.close()
    assert paths == {CHAT_REL, CHAT2_REL, MEMORY_REL, PROFILE_REL}


def test_grep_leaves_out_a_note_the_index_holds_no_chunks_for(index_settings, indexes):
    """Check that grep leaves out a note the index holds no chunks for."""
    empty_chat = chat_meta("synology raid", "chatgpt", "ee11ff22gg", "2026-11-21")
    write(index_settings.vault, EMPTY_CHAT_REL, render(empty_chat, ""))
    build.build(index_settings, FakeEmbedder())
    database = store.connect(indexes[LARGE_EMBEDDER])
    try:
        assert store.note_rows(database)[EMPTY_CHAT_REL]["chunks"] == 0
        paths = {note.path for note in read_notes(index_settings.vault, database)}
    finally:
        database.close()
    assert EMPTY_CHAT_REL not in paths and CHAT_REL in paths


# --- running the setups ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", ["captured", "extended", "deleted"])
def test_a_vault_the_index_is_behind_on_stops_the_run_before_any_model(index_settings, indexes,
                                                                       change):
    """Check that a vault the index is behind on stops the run before any model."""
    if change == "captured":
        new_chat = write_new_chat(index_settings.vault)
        changed_path = new_chat.relative_to(index_settings.vault).as_posix()
    elif change == "extended":
        extended_chat = write_chat(index_settings.vault, extra_turn=True)
        changed_path = extended_chat.relative_to(index_settings.vault).as_posix()
    else:
        (index_settings.vault / PROFILE_REL).unlink()
        changed_path = PROFILE_REL
    fake_models = make_fake_models(indexes)
    with pytest.raises(IndexBehind, match=r"doesn't match the vault on 1 note \(") as raised:
        run_eval(parse_questions(QUESTIONS_TEXT), list(SETUPS), index_settings.vault, fake_models,
                 log=lambda line: None)
    assert changed_path in str(raised.value)
    assert "python -m index build" in str(raised.value)
    assert fake_models.opened == []


def test_an_embedding_models_own_index_with_other_notes_is_left_out(index_settings, indexes,
                                                                    tmp_path):
    """Check that an embedding model's own index with other notes is left out."""
    new_chat = write_new_chat(index_settings.vault)
    build.build(make_small_settings(index_settings, tmp_path), FakeEmbedder())
    new_chat.unlink()
    evaluated = run_eval(parse_questions(QUESTIONS_TEXT), list(SETUPS), index_settings.vault,
                         make_fake_models(indexes), log=lambda line: None)
    assert list(evaluated.not_run) == ["vector-0.6b"]
    reason = evaluated.not_run["vector-0.6b"]
    assert "doesn't hold the same notes as the configured one on 1 note" in reason
    assert NEW_CHAT_REL in reason


def test_every_setup_answers_every_question_with_one_model_open_at_a_time(index_settings, indexes,
                                                                          tmp_path):
    """Check that every setup answers every question with one model open at a time."""
    fake_models = make_fake_models(indexes)
    question_list = parse_questions(QUESTIONS_TEXT)
    evaluated = run_eval(question_list, list(SETUPS), index_settings.vault, fake_models,
                         log=lambda line: None)
    assert evaluated.not_run == {}
    for question_run in evaluated.questions:
        assert set(question_run.answers) == {setup.name for setup in SETUPS}
    assert fake_models.most_open == 1
    assert fake_models.opened == [SMALL_EMBEDDER, LARGE_EMBEDDER, SMALL_RERANKER, LARGE_RERANKER,
                                  BGE_RERANKER]
    first, second, third, fourth = evaluated.questions
    assert first.answers["grep"].hits[0].path == CHAT_REL
    assert second.grep_matches == [CHAT2_REL]
    assert third.grep_matches == [CHAT2_REL]
    assert fourth.grep_matches == []
    assert MEMORY_REL in [hit.path for hit in fourth.answers["hybrid-4b"].hits]


def test_a_missing_model_takes_out_only_the_setups_that_need_it(index_settings, indexes):
    """Check that a missing model takes out only the setups that need it."""
    fake_models = make_fake_models(indexes, leave_out=(SMALL_EMBEDDER, BGE_RERANKER))
    question_list = parse_questions(QUESTIONS_TEXT)
    evaluated = run_eval(question_list, list(SETUPS), index_settings.vault, fake_models,
                         log=lambda line: None)
    assert set(evaluated.not_run) == {"vector-0.6b", "hybrid-4b-rerank-bge"}
    assert "no qwen3-embedding-0.6b model" in evaluated.not_run["vector-0.6b"]
    ran = {setup.name for setup in evaluated.list_ran()}
    assert ran == {setup.name for setup in SETUPS} - set(evaluated.not_run)
    assert all("vector-0.6b" not in run.answers for run in evaluated.questions)


def test_a_fallback_is_never_recorded_as_the_setup_that_asked(indexes):
    """Check that a fallback is never recorded as the setup that asked."""
    database = store.connect(indexes[LARGE_EMBEDDER])
    question = Question(1, "synology nas raid", ("nas",), True)
    hybrid = Setup("hybrid-4b", "hybrid", LARGE_EMBEDDER)
    reranked = Setup("hybrid-4b-rerank-4b", "hybrid", LARGE_EMBEDDER, LARGE_RERANKER)
    try:
        with pytest.raises(SetupFailed, match="came back as bm25"):
            answer_with_index(hybrid, question, SetupModels(database))
        vectors = make_query_vectors(FakeEmbedder(), [question])
        with pytest.raises(SetupFailed, match="with rrf scores"):
            answer_with_index(reranked, question, SetupModels(database, vectors, WrongScoreCount()))
        answer = answer_with_index(reranked, question, SetupModels(database, vectors,
                                                                   FakeReranker()))
        assert answer.hits[0].path == CHAT_REL
    finally:
        database.close()


def test_a_reranker_that_fails_mid_run_is_left_out_with_its_reason(index_settings, indexes):
    """Check that a reranker that fails mid-run is left out with its reason."""
    fake_models = make_fake_models(indexes)
    fake_models.rerankers[SMALL_RERANKER] = BrokenReranker()
    question_list = parse_questions(QUESTIONS_TEXT)
    evaluated = run_eval(question_list, list(SETUPS), index_settings.vault, fake_models,
                         log=lambda line: None)
    assert list(evaluated.not_run) == ["hybrid-4b-rerank-0.6b"]
    assert "connection refused" in evaluated.not_run["hybrid-4b-rerank-0.6b"]


# --- the sheet and run.json -----------------------------------------------------------------------

def run_into(tmp_path, index_settings, indexes, seed=7, out_name="run"):
    """Run the eval on the made-up questions and return the folder it wrote."""
    options = RunOptions(write_questions(tmp_path), tmp_path / out_name, [], seed)
    return run_command(options, index_settings, make_fake_models(indexes))


def test_the_sheet_hides_the_setups_and_lists_each_note_once(index_settings, indexes, tmp_path):
    """Check that the sheet hides the setups and lists each note once."""
    out_dir = run_into(tmp_path, index_settings, indexes)
    sheet_text = (out_dir / SHEET_NAME).read_text(encoding="utf-8")
    questions_part = sheet_text.split("## Question 1", 1)[1].lower()
    for word in ("bm25", "vector", "hybrid", "rerank", "grep", "rrf", "cosine", "qwen", "bge"):
        assert word not in questions_part
    run_record = json.loads((out_dir / RECORD_NAME).read_text(encoding="utf-8"))
    for question in run_record["questions"]:
        paths = [entry["path"] for entry in question["entries"]]
        assert len(paths) == len(set(paths))
        found = {hit["path"] for answer in question["answers"].values() for hit in answer["hits"]}
        assert set(paths) == found
        for entry in question["entries"]:
            assert sheet_text.count(f"**{entry['id']}**") == 1
    assert "## Question 2" in sheet_text and "小籠包" in sheet_text


def test_the_shuffle_follows_the_seed(index_settings, indexes, tmp_path):
    """Check that the shuffle follows the seed."""
    first = run_into(tmp_path, index_settings, indexes, seed=7, out_name="first")
    again = run_into(tmp_path, index_settings, indexes, seed=7, out_name="again")
    other = run_into(tmp_path, index_settings, indexes, seed=8, out_name="other")

    def entry_order(out_dir):
        """Return each question's entry paths in the order the sheet shows them."""
        run_record = json.loads((out_dir / RECORD_NAME).read_text(encoding="utf-8"))
        return [[entry["path"] for entry in question["entries"]]
                for question in run_record["questions"]]

    assert entry_order(first) == entry_order(again)
    seeds = {json.loads((folder / RECORD_NAME).read_text(encoding="utf-8"))["seed"]
             for folder in (first, other)}
    assert seeds == {7, 8}


def test_grep_runs_even_when_the_setups_asked_for_leave_it_out(index_settings, indexes, tmp_path,
                                                               capsys):
    """Check that grep still runs when the setups asked for leave it out."""
    options = RunOptions(write_questions(tmp_path), tmp_path / "bm25 only", ["bm25"], 7)
    fake_models = make_fake_models(indexes)
    out_dir = run_command(options, index_settings, fake_models)
    run_record = json.loads((out_dir / RECORD_NAME).read_text(encoding="utf-8"))
    assert [setup["name"] for setup in run_record["setups"]] == ["grep", "bm25"]
    assert fake_models.opened == []
    assert "no grep line for question 3" in capsys.readouterr().out


def test_a_run_never_writes_over_a_sheet(index_settings, indexes, tmp_path):
    """Check that a run never writes over a sheet."""
    out_dir = run_into(tmp_path, index_settings, indexes)
    with pytest.raises(FileExistsError, match="already exists"):
        run_into(tmp_path, index_settings, indexes)
    assert (out_dir / SHEET_NAME).is_file()


# --- scoring --------------------------------------------------------------------------------------

def test_a_marked_sheet_scores_end_to_end(index_settings, indexes, tmp_path):
    """Check that a marked sheet scores from end to end."""
    out_dir = run_into(tmp_path, index_settings, indexes)
    mark_sheet(out_dir, {1: {CHAT_REL}, 2: {CHAT2_REL}, 3: {CHAT2_REL}, 4: {MEMORY_REL}})
    report = score_command(out_dir)
    assert (out_dir / scoring.SCORES_NAME).read_text(encoding="utf-8") == report
    assert "Marked 4 of 4 questions." in report
    assert "| grep | 3 | 0 | 0 |" in report
    assert ("**hybrid-4b** found chats grep never matched on 1 of 4 questions: it doesn't earn"
            in report)
    assert "Question 3 had no grep line, so grep used its own words." in report


def test_scoring_waits_on_questions_not_marked_done(index_settings, indexes, tmp_path):
    """Check that scoring waits on the questions that aren't marked done."""
    out_dir = run_into(tmp_path, index_settings, indexes)
    mark_sheet(out_dir, {1: {CHAT_REL}}, done={1})
    report = score_command(out_dir)
    assert "Marked 1 of 4 questions." in report
    assert "Questions 2, 3 and 4 aren't marked done yet" in report


def test_scoring_refuses_a_sheet_from_another_run(index_settings, indexes, tmp_path):
    """Check that scoring refuses a sheet from another run."""
    out_dir = run_into(tmp_path, index_settings, indexes)
    sheet_path = out_dir / SHEET_NAME
    sheet_text = sheet_path.read_text(encoding="utf-8")
    first_entry = re.search(r"\*\*(1\.\d+)\*\*", sheet_text).group(1)
    sheet_path.write_text(sheet_text.replace(f"**{first_entry}**", "**9.99**"), encoding="utf-8")
    with pytest.raises(SheetError, match="doesn't match run.json"):
        score_command(out_dir)
    with pytest.raises(SheetError, match="twice"):
        read_marks("- [ ] **1.01** a\n- [x] **1.01** a again\n")


def read_entries(out_dir):
    """Return every entry id in a run's run.json with the note it shows."""
    run_record = json.loads((out_dir / RECORD_NAME).read_text(encoding="utf-8"))
    return {entry["id"]: entry["path"] for question in run_record["questions"]
            for entry in question["entries"]}


def test_scoring_refuses_a_marked_sheet_copied_onto_a_rerun(index_settings, indexes, tmp_path):
    """Check that scoring refuses a marked sheet copied onto a rerun."""
    first = run_into(tmp_path, index_settings, indexes, seed=7, out_name="first")
    rerun = run_into(tmp_path, index_settings, indexes, seed=8, out_name="rerun")
    first_entries, rerun_entries = read_entries(first), read_entries(rerun)
    assert first_entries.keys() == rerun_entries.keys()
    assert first_entries != rerun_entries
    mark_sheet(first, {1: {CHAT_REL}})
    copied = (first / SHEET_NAME).read_text(encoding="utf-8")
    (rerun / SHEET_NAME).write_text(copied, encoding="utf-8")
    with pytest.raises(SheetError, match=r"showing another note \['"):
        score_command(rerun)
    marks = read_marks("- [ ] **1.01** a\n- [x] **1.02** b\n    - 2026-01-01, chatgpt, `b.md`\n")
    assert marks.entries["1.01"] == EntryMark(False, "")
    assert marks.entries["1.02"] == EntryMark(True, "b.md")


def make_record(question_list, setup_list):
    """Build a RunRecord by hand, one entry id per note, for exact scoring checks."""
    recorded = []
    for number, (ranked, grep_matches) in enumerate(question_list, 1):
        note_paths = sorted({path for paths in ranked.values() for path in paths})
        entries = {f"{number}.{position:02d}": path for position, path in enumerate(note_paths, 1)}
        recorded.append(RecordedQuestion(number, f"question {number}", ("word",), True, ranked,
                                         {name: 10 for name in ranked}, frozenset(grep_matches),
                                         entries))
    return RunRecord("2026-01-01T00:00", setup_list, {}, recorded)


def tick(run_record, relevant):
    """Return Marks with every question done and the notes in `relevant` ticked."""
    entries = {entry_id: EntryMark(path in relevant, path) for question in run_record.questions
               for entry_id, path in question.entries.items()}
    return Marks(entries, frozenset(question.number for question in run_record.questions))


def test_the_scores_count_top_five_and_both_meanings_of_grep_missed():
    """Check that the scores count top five and both meanings of grep missed."""
    setup_list = [Setup("grep", "grep"), Setup("hybrid-4b", "hybrid", LARGE_EMBEDDER),
                  Setup("hybrid-4b-rerank-4b", "hybrid", LARGE_EMBEDDER, LARGE_RERANKER),
                  Setup("vector-0.6b", "vector", SMALL_EMBEDDER),
                  Setup("vector-4b", "vector", LARGE_EMBEDDER)]
    filler = [f"filler {position}.md" for position in range(12)]
    question_list = []
    for number in range(1, 5):
        good = f"good {number}.md"
        grep_list = filler[:10] + [good] if number == 4 else filler[:10]
        ranked = {"grep": grep_list[:10], "hybrid-4b": filler[:6] + [good],
                  "hybrid-4b-rerank-4b": [good] + filler[:5],
                  "vector-0.6b": filler[:5] + [good], "vector-4b": [good]}
        question_list.append((ranked, set(grep_list)))
    run_record = make_record(question_list, setup_list)
    good_notes = {f"good {number}.md" for number in range(1, 5)}
    scores = scoring.score_run(run_record, tick(run_record, good_notes))
    by_name = {score.setup.name: score for score in scores.setups}
    assert by_name["grep"].answered == 0
    assert by_name["hybrid-4b"].answered == 0
    assert by_name["hybrid-4b-rerank-4b"].answered == 4
    assert by_name["hybrid-4b"].never_grepped == 3
    assert by_name["hybrid-4b"].questions_never_grepped == 3
    assert by_name["hybrid-4b"].past_grep_top == 4
    report = scoring.render_scores(scores)
    assert "**hybrid-4b** found chats grep never matched on 3 of 4 questions: it earns" in report
    assert "4B beats 0.6B" in report
    assert ("against hybrid-4b: more relevant results in the top 5 on 4 questions, fewer on 0"
            in report)


def make_head_to_head(large_wins, small_wins):
    """Score a made-up run where vector-4b wins `large_wins` questions and vector-0.6b the rest."""
    setup_list = [Setup("grep", "grep"), Setup("vector-0.6b", "vector", SMALL_EMBEDDER),
                  Setup("vector-4b", "vector", LARGE_EMBEDDER)]
    question_list = []
    for number in range(large_wins + small_wins):
        winner, loser = ("vector-4b", "vector-0.6b")
        if number >= large_wins:
            winner, loser = loser, winner
        ranked = {"grep": [], winner: [f"good {number}.md"], loser: [f"junk {number}.md"]}
        question_list.append((ranked, set()))
    run_record = make_record(question_list, setup_list)
    relevant = {f"good {number}.md" for number in range(large_wins + small_wins)}
    return scoring.score_run(run_record, tick(run_record, relevant))


@pytest.mark.parametrize("large_wins, small_wins, verdict", [
    (3, 9, "doesn't beat"), (3, 0, "beats"), (5, 3, "doesn't beat"), (2, 0, "doesn't beat"),
])
def test_4b_beats_0_6b_only_when_it_wins_3_more_questions(large_wins, small_wins, verdict):
    """Check that 4B beats 0.6B only when it wins 3 more questions."""
    line = scoring.judge_vector_models(make_head_to_head(large_wins, small_wins))[0]
    lead = large_wins - small_wins
    assert (f"vector-4b had more relevant results in its top 5 on {large_wins} questions and "
            f"vector-0.6b on {small_wins}, a lead of {lead}, so 4B {verdict} 0.6B") in line


def make_turn_hit(turn):
    """Return a hit on the home server chat pointing at one turn."""
    return search.Hit(CHAT_REL, "home server plans", "2025-03-02", turn, "chatgpt",
                      f"snippet of turn {turn}", 1.0)


def test_the_sheet_shows_every_turn_the_setups_found_in_a_note():
    """Check that the sheet shows every turn the setups found in a note."""
    question = Question(1, "how did I set up raid", ("raid",), True)
    answers = {name: Answer([make_turn_hit(turn)], 1)
               for name, turn in (("bm25", 1), ("grep", 2), ("hybrid-4b", 3), ("vector-4b", 40))}
    entries = pool_question(QuestionRun(question, answers), random.Random(1))
    assert len(entries) == 1
    assert [turn_snippet.turn for turn_snippet in entries[0].turns] == [1, 2, 3, 40]


# --- the live models, without starting any -------------------------------------------------------

def test_live_models_reuse_the_configured_ones_and_give_the_rest_their_own_folder(index_settings):
    """Check that live models reuse the configured ones and give the rest their own folder."""
    model_files = list_model_files(index_settings, {})
    live_models = LiveModels(index_settings, model_files, log=lambda line: None)
    assert live_models.make_model_settings(LARGE_EMBEDDER) == index_settings
    small = live_models.make_model_settings(SMALL_EMBEDDER)
    assert small.embed_port == EVAL_EMBED_PORT
    assert small.db_path == (index_settings.index_dir / "eval-models" / SMALL_EMBEDDER / "index"
                             / "index.sqlite")
    assert small.embed_model == (index_settings.state / "models" / "gguf"
                                 / "Qwen3-Embedding-0.6B-Q8_0.gguf")
    with pytest.raises(SetupFailed, match="no qwen3-embedding-0.6b model"):
        with live_models.open_embedder(SMALL_EMBEDDER):
            pass
    with pytest.raises(ValueError, match="KEY=PATH"):
        parse_model_overrides(["not-a-model=x.gguf"])
    assert parse_model_overrides([f"{BGE_RERANKER}=b.gguf"])[BGE_RERANKER].name == "b.gguf"


def test_live_models_stop_a_setup_when_llama_server_is_missing(index_settings):
    """Check that live models stop a setup when llama-server is missing."""
    index_settings.embed_model.write_bytes(b"not really a model")
    live_models = LiveModels(index_settings, list_model_files(index_settings, {}),
                             log=lambda line: None, wait=1.0)
    with pytest.raises(SetupFailed, match="didn't start"):
        with live_models.open_embedder(LARGE_EMBEDDER):
            pass


def test_live_models_refuse_an_index_built_with_another_model(index_settings, indexes):
    """Check that live models refuse an index built with another model."""
    other = replace(index_settings, embed_model=index_settings.state / "other.gguf")
    live_models = LiveModels(other, list_model_files(other, {}), log=lambda line: None)
    with pytest.raises(SetupFailed, match="was built with fake-embed.gguf@1024"):
        live_models.open_index(LARGE_EMBEDDER)


def test_check_says_which_models_and_indexes_are_missing(index_settings, indexes):
    """Check that the check says which models and indexes are missing."""
    live_models = LiveModels(index_settings, list_model_files(index_settings, {}),
                             log=lambda line: None)
    lines = {line.split(":", 1)[0]: line for line in list_check_lines(live_models)}
    assert lines["grep"] == "grep: no model"
    assert "(missing)" in lines["vector-4b"] and "index at" in lines["vector-4b"]
    assert "(here)" in lines["vector-4b"]
    assert "the run builds it" in lines["vector-0.6b"]
