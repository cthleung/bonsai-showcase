"""Name the setups the eval compares, and run the index ones through index/search.py.

Every setup but grep goes through search.run(), the same code `python -m index search` runs, with
its models passed in, so the eval measures the search Bonsai really has. The query vectors are
made before any setup runs (runner.py), one embedding model at a time, so the vector setups need
nothing on the GPU and only a reranker is up while the reranked setups run.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Protocol

from index import search
from index.evaluation.questions import Question
from index.models import Embedder, ModelError, Reranker

GREP = "grep"
LARGE_EMBEDDER = "qwen3-embedding-4b"
SMALL_EMBEDDER = "qwen3-embedding-0.6b"
LARGE_RERANKER = "qwen3-reranker-4b"
SMALL_RERANKER = "qwen3-reranker-0.6b"
BGE_RERANKER = "bge-reranker-v2-m3"
DEPTH = 10          # every setup's top 10 goes into the pool

# The score kind search.run() reports when it ran the mode it was asked for. BM25 reports "rrf"
# when a CJK question adds the trigram list, so either counts for it.
SCORE_KINDS = {"bm25": ("bm25", "rrf"), "vector": ("cosine",)}


class SetupFailed(RuntimeError):
    """Say why a setup couldn't run, so the run record and the scores can name the reason."""


@dataclass(frozen=True)
class Setup:
    """Name one way of answering a question: its search mode and the models it uses.

    The name is stored in run.json and shown in the scores, and never on the marking sheet.
    """

    name: str
    mode: str
    embedder: str = ""
    reranker: str = ""

    def list_models(self) -> list[str]:
        """Return the keys of the models this setup uses, its embedding model first."""
        return [key for key in (self.embedder, self.reranker) if key]


SETUPS = (
    Setup("grep", GREP),
    Setup("bm25", "bm25"),
    Setup("vector-0.6b", "vector", SMALL_EMBEDDER),
    Setup("vector-4b", "vector", LARGE_EMBEDDER),
    Setup("hybrid-4b", "hybrid", LARGE_EMBEDDER),
    Setup("hybrid-4b-rerank-0.6b", "hybrid", LARGE_EMBEDDER, SMALL_RERANKER),
    Setup("hybrid-4b-rerank-4b", "hybrid", LARGE_EMBEDDER, LARGE_RERANKER),
    Setup("hybrid-4b-rerank-bge", "hybrid", LARGE_EMBEDDER, BGE_RERANKER),
)


def list_model_keys(setups: Sequence[Setup]) -> set[str]:
    """Return the key of every model these setups use between them."""
    return {key for setup in setups for key in setup.list_models()}


@dataclass(frozen=True)
class Answer:
    """Hold one setup's answer to one question: its top hits and how long it took."""

    hits: list[search.Hit]
    milliseconds: int


@dataclass
class QueryVectors:
    """Hand search.run() the query vectors one embedding model made earlier.

    It stands in for the live model, so a setup that only needs the vectors runs with nothing on
    the GPU. `made_in_ms` keeps how long each question took to embed, which counts toward the
    setup's query time.
    """

    vectors: dict[str, list[float]] = field(default_factory=dict)
    made_in_ms: dict[str, int] = field(default_factory=dict)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Refuse, since the eval only ever embeds questions, and it does that up front."""
        raise ModelError("the eval's saved query vectors can't embed new text")

    def embed_query(self, query: str) -> list[float]:
        """Return the saved vector for a question."""
        return self.vectors[query]


@dataclass(frozen=True)
class SetupModels:
    """Carry what an index setup searches with: its index, query vectors and reranker."""

    database: sqlite3.Connection
    embedder: QueryVectors | None = None
    reranker: Reranker | None = None


class ModelSource(Protocol):
    """Open the indexes and the models the setups need: live.py on the PC, fakes in the tests."""

    def open_index(self, embedder_key: str) -> sqlite3.Connection:
        """Open the index whose vectors came from this embedding model."""

    def open_embedder(self, embedder_key: str) -> AbstractContextManager[Embedder]:
        """Start an embedding model and hand it over until the block ends."""

    def open_reranker(self, reranker_key: str) -> AbstractContextManager[Reranker]:
        """Start a reranker and hand it over until the block ends."""


def list_score_kinds(setup: Setup) -> tuple[str, ...]:
    """Return the score kinds search.run() reports when it ran this setup as asked."""
    if setup.mode == "hybrid":
        return ("rerank",) if setup.reranker else ("rrf",)
    return SCORE_KINDS[setup.mode]


def answer_with_index(setup: Setup, question: Question, setup_models: SetupModels) -> Answer:
    """Run one question through search.run() the way this setup asks, and check that it did.

    search.run() falls back without failing: hybrid turns into keywords when the vectors are
    missing, and a reranker that errors leaves the RRF order. A fallback saved under the setup's
    name would score the wrong search, so any answer that isn't the asked-for mode raises
    SetupFailed instead.
    """
    try:
        result = search.run(setup_models.database, question.text, setup.mode, DEPTH,
                            setup_models.embedder, setup_models.reranker)
    except ModelError as error:
        raise SetupFailed(f"question {question.number}: {error}") from None
    if result.mode != setup.mode or result.score_kind not in list_score_kinds(setup):
        notes = "; ".join(result.notes) or "no note"
        raise SetupFailed(f"question {question.number} came back as {result.mode} with "
                          f"{result.score_kind} scores ({notes})")
    embed_ms = 0
    if setup_models.embedder is not None and setup.mode != "bm25":
        embed_ms = setup_models.embedder.made_in_ms.get(question.text, 0)
    return Answer(result.hits, result.ms + embed_ms)


def find_setups(names: list[str]) -> list[Setup]:
    """Return the setups with these names, in the order SETUPS lists them.

    It raises ValueError on a name no setup has, so a typo on the command line stops the run.
    """
    known = {setup.name for setup in SETUPS}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"no setup called {', '.join(unknown)}; the setups are "
                         f"{', '.join(sorted(known))}")
    return [setup for setup in SETUPS if setup.name in names]
