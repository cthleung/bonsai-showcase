"""Answer every question with every setup, keeping one model on the GPU at a time.

The order: grep and BM25 first, since they need no model. Then each embedding model embeds every
question once and stops. The vector setups and plain hybrid search run on those saved vectors,
and last, each reranker starts, reranks every question for its setups and stops. A setup that
fails anywhere is taken out of the run with its reason, so every setup left answered every
question the same way and the scores compare like with like.

Every setup also searches the same notes (snapshot.py): the run stops before any model starts when
the configured index is behind the vault, and an embedding model whose own index ends up holding
other notes than the configured one is left out with every setup that uses it.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from index.evaluation.grep import answer_with_grep, read_notes
from index.evaluation.questions import Question
from index.evaluation.setups import (GREP, LARGE_EMBEDDER, Answer, ModelSource, QueryVectors, Setup,
                                     SetupFailed, SetupModels, answer_with_index)
from index.evaluation.snapshot import (IndexBehind, check_chunking, describe_notes,
                                       list_differences, list_note_hashes)
from index.models import Embedder, ModelError, Reranker


@dataclass(frozen=True)
class RunInfo:
    """Hold the facts about one run that go at the top of run.json and the marking sheet."""

    made: str
    questions_file: str
    seed: int
    model_files: dict[str, str] = field(default_factory=dict)


@dataclass
class QuestionRun:
    """Collect everything the setups found for one question, and every note grep matched."""

    question: Question
    answers: dict[str, Answer] = field(default_factory=dict)
    grep_matches: list[str] = field(default_factory=list)


@dataclass
class EvalRun:
    """Collect one whole run: each question's answers, and the setups that couldn't run."""

    questions: list[QuestionRun]
    setups: list[Setup]
    not_run: dict[str, str] = field(default_factory=dict)

    def list_ran(self) -> list[Setup]:
        """Return the setups still in the run, in the order they were asked for."""
        return [setup for setup in self.setups if setup.name not in self.not_run]

    def drop(self, setup: Setup, reason: str) -> None:
        """Take a setup out of the run with its answers, keeping the first reason it failed."""
        self.not_run.setdefault(setup.name, reason)
        for question_run in self.questions:
            question_run.answers.pop(setup.name, None)

    def drop_users_of(self, model_key: str, reason: str) -> None:
        """Take every setup that needs this model out of the run."""
        for setup in self.list_ran():
            if model_key in setup.list_models():
                self.drop(setup, reason)


def make_query_vectors(embedder: Embedder, asked: list[Question]) -> QueryVectors:
    """Embed every question with one model, timing each, so the model can stop afterwards."""
    saved = QueryVectors()
    for question in asked:
        started = time.perf_counter()
        saved.vectors[question.text] = embedder.embed_query(question.text)
        saved.made_in_ms[question.text] = int((time.perf_counter() - started) * 1000)
    return saved


def list_once(keys: list[str]) -> list[str]:
    """Return the keys in their first order with repeats and empty ones left out."""
    return [key for position, key in enumerate(keys) if key and key not in keys[:position]]


class Runner:
    """Run one eval: every question through every setup, with what `model_source` hands over."""

    def __init__(self, evaluation: EvalRun, model_source: ModelSource, log=print):
        """Keep the run to fill in, the models to open and where progress lines go."""
        self.evaluation = evaluation
        self.model_source = model_source
        self.log = log
        self.indexes: dict[str, sqlite3.Connection] = {}
        self.vectors: dict[str, QueryVectors] = {}

    def run(self, vault: Path) -> EvalRun:
        """Answer every question with every setup and return the filled-in run."""
        # 1. Open the configured index, which BM25, grep and the 4B setups all use, and check
        # this code's chunker made it.
        self.indexes[LARGE_EMBEDDER] = self.model_source.open_index(LARGE_EMBEDDER)
        try:
            check_chunking(self.indexes[LARGE_EMBEDDER], "the configured index")
            # 2. Grep and BM25 run first, since they need nothing on the GPU, and grep's read of
            # the vault stops the run when the index is behind it.
            self.run_keyword_setups(vault)
            # 3. Each embedding model embeds every question once, then stops.
            self.embed_questions()
            # 4. The vector setups and plain hybrid search run on the saved vectors.
            for setup in self.list_waiting(reranked=False):
                embedder_key = setup.embedder
                setup_models = SetupModels(self.indexes[embedder_key], self.vectors[embedder_key])
                self.answer_every_question(setup, setup_models)
            # 5. Each reranker starts, reranks every question for its setups, and stops.
            self.run_reranked_setups()
        finally:
            for database in self.indexes.values():
                database.close()
        return self.evaluation

    def run_keyword_setups(self, vault: Path) -> None:
        """Run grep, which every score compares against, and BM25 if it was asked for."""
        keyword_index = self.indexes[LARGE_EMBEDDER]
        notes = read_notes(vault, keyword_index)
        for question_run in self.evaluation.questions:
            grep_answer = answer_with_grep(question_run.question, notes, keyword_index)
            question_run.answers[GREP] = grep_answer.answer
            question_run.grep_matches = grep_answer.matched_paths
        self.log(f"eval: grep answered {len(self.evaluation.questions)} questions")
        for setup in self.evaluation.list_ran():
            if setup.mode == "bm25":
                self.answer_every_question(setup, SetupModels(keyword_index))

    def embed_questions(self) -> None:
        """Embed every question with each embedding model the setups need, one at a time.

        A model that won't start, fails on a question, or has an index holding other notes than
        the configured one takes every setup needing it out.
        """
        wanted = list_once([setup.embedder for setup in self.evaluation.list_ran()])
        asked = [question_run.question for question_run in self.evaluation.questions]
        for embedder_key in wanted:
            try:
                with self.model_source.open_embedder(embedder_key) as embedder:
                    self.vectors[embedder_key] = make_query_vectors(embedder, asked)
                if embedder_key not in self.indexes:
                    self.indexes[embedder_key] = self.model_source.open_index(embedder_key)
                    self.check_same_notes(embedder_key)
                self.log(f"eval: {embedder_key} embedded {len(asked)} questions")
            except (SetupFailed, ModelError) as error:
                self.vectors.pop(embedder_key, None)
                self.evaluation.drop_users_of(embedder_key, f"{embedder_key}: {error}")

    def check_same_notes(self, embedder_key: str) -> None:
        """Raise IndexBehind unless a model's own index holds the configured index's notes.

        live.py brings that index up to date from the vault after grep has read it, so a chat
        captured in between would otherwise be one only this model's setups could find.
        """
        own_index = self.indexes[embedder_key]
        check_chunking(own_index, f"the {embedder_key} index")
        expected = list_note_hashes(self.indexes[LARGE_EMBEDDER])
        differences = list_differences(expected, list_note_hashes(own_index))
        if differences:
            raise IndexBehind(f"the {embedder_key} index doesn't hold the same notes as the "
                              f"configured one on {describe_notes(differences)}, since the vault "
                              "changed during the run: run the eval again")

    def list_waiting(self, reranked: bool) -> list[Setup]:
        """Return the vector and hybrid setups still to run, with or without a reranker."""
        return [setup for setup in self.evaluation.list_ran()
                if setup.mode in ("vector", "hybrid") and bool(setup.reranker) == reranked]

    def run_reranked_setups(self) -> None:
        """Start each reranker once, run every setup that uses it, and stop it."""
        waiting = self.list_waiting(reranked=True)
        for reranker_key in list_once([setup.reranker for setup in waiting]):
            users = [setup for setup in waiting if setup.reranker == reranker_key]
            try:
                with self.model_source.open_reranker(reranker_key) as reranker:
                    self.run_with_reranker(users, reranker)
            except (SetupFailed, ModelError) as error:
                self.evaluation.drop_users_of(reranker_key, f"{reranker_key}: {error}")

    def run_with_reranker(self, users: list[Setup], reranker: Reranker) -> None:
        """Answer every question with each of these setups, all of them using this reranker."""
        for setup in users:
            setup_models = SetupModels(self.indexes[setup.embedder], self.vectors[setup.embedder],
                                       reranker)
            self.answer_every_question(setup, setup_models)

    def answer_every_question(self, setup: Setup, setup_models: SetupModels) -> None:
        """Answer every question with one setup, or record why it couldn't and keep none of it."""
        try:
            answers = [answer_with_index(setup, question_run.question, setup_models)
                       for question_run in self.evaluation.questions]
        except SetupFailed as error:
            self.evaluation.drop(setup, str(error))
            self.log(f"eval: {setup.name} left out: {error}")
            return
        for question_run, answer in zip(self.evaluation.questions, answers):
            question_run.answers[setup.name] = answer
        self.log(f"eval: {setup.name} answered {len(answers)} questions")


def run_eval(asked: list[Question], chosen: list[Setup], vault: Path, model_source: ModelSource,
             log=print) -> EvalRun:
    """Answer every question with every setup, grep always among them, and return the run."""
    if all(setup.mode != GREP for setup in chosen):
        raise ValueError("the grep setup is missing, and every score compares against it")
    evaluation = EvalRun([QuestionRun(question) for question in asked], list(chosen))
    return Runner(evaluation, model_source, log).run(vault)
