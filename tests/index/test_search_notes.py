"""Pin what search.search() and search.run() say in a result's notes, and what they start.

These were written before the readability pass split both functions, so the split can't change
the notes' wording or order, or what reaches the server start. The notes go into
`python -m index search --json` and queries.jsonl.
"""
from __future__ import annotations

import dataclasses

import pytest

from index import build, search, server, store
from index.models import ModelError
from tests.index.conftest import FakeEmbedder, FakeReranker


class FakeServers:
    """Stand in for server.Servers, with `up` set by the test."""

    up_by_role: dict[str, bool] = {}

    def __init__(self, index_settings, roles, **options):
        """Say each role is up or down, as the test set it."""
        self.up = {role: FakeServers.up_by_role.get(role, True) for role in roles}

    def __enter__(self):
        """Hand the fake over."""
        return self

    def __exit__(self, *exc):
        """Release nothing."""


@pytest.fixture
def built(index_settings):
    """Build the made-up vault's index with the fake embedder."""
    build.build(index_settings, FakeEmbedder())
    return index_settings


@pytest.fixture
def fakes(monkeypatch):
    """Swap the real servers and model clients for fakes, and return the knobs."""
    knobs = {"works": (True, 0.9, 0.1), "check_error": None}
    FakeServers.up_by_role = {}

    def fake_reranker_works(reranker):
        """Return the check's answer the test set, or raise its error."""
        if knobs["check_error"] is not None:
            raise knobs["check_error"]
        return knobs["works"]

    monkeypatch.setattr(search, "Servers", FakeServers)
    monkeypatch.setattr(search, "LlamaEmbedder", lambda url: FakeEmbedder())
    monkeypatch.setattr(search, "LlamaReranker", lambda url: FakeReranker())
    monkeypatch.setattr(search, "reranker_works", fake_reranker_works)
    return knobs


def with_reranker(index_settings):
    """Return the settings with a reranker model configured."""
    return dataclasses.replace(index_settings, rerank_model=index_settings.state / "rerank.gguf")


def quiet(message):
    """Drop a log line."""


def test_a_working_reranker_leaves_no_notes(built, fakes):
    """Check that a reranker that works adds no notes to the result."""
    result = search.search(with_reranker(built), "synology nas", log=quiet)
    assert (result.mode, result.score_kind, result.notes) == ("hybrid", "rerank", [])


def test_reranking_switched_off_says_so_once(built, fakes):
    """Check that switching reranking off says so once."""
    result = search.search(with_reranker(built), "synology nas", rerank=False, log=quiet)
    assert (result.score_kind, result.notes) == ("rrf", ["reranking off"])


def test_no_reranker_model_says_so_once(built, fakes):
    """Check that having no reranker model says so once."""
    result = search.search(built, "synology nas", log=quiet)
    assert (result.score_kind, result.notes) == ("rrf", ["no reranker model configured"])


def test_a_reranker_server_that_is_down_says_so(built, fakes):
    """Check that a reranker server that is down says so."""
    FakeServers.up_by_role = {"rerank": False}
    result = search.search(with_reranker(built), "synology nas", log=quiet)
    assert result.notes == ["reranker server not available: RRF order"]


def test_a_reranker_failing_the_check_gives_both_scores(built, fakes):
    """Check that a reranker failing the check gives both scores."""
    fakes["works"] = (False, 0.123456, 0.5)
    result = search.search(with_reranker(built), "synology nas", log=quiet)
    assert result.notes == ["reranker failed the relevant-or-junk check (0.123 vs 0.5): RRF order"]


@pytest.mark.parametrize("error", [ModelError("odd reply"), KeyError("results"),
                                   TypeError("no"), ValueError("nan")])
def test_a_reranker_check_that_raises_says_why(built, fakes, error):
    """Check that a reranker check that raises says why."""
    fakes["check_error"] = error
    result = search.search(with_reranker(built), "synology nas", log=quiet)
    assert result.notes == [f"reranker check failed ({error}): RRF order"]


def test_an_embedding_server_that_is_down_falls_back_after_the_reranker_note(built, fakes):
    """Check that an embedding server that is down falls back after the reranker note."""
    FakeServers.up_by_role = {"embed": False}
    result = search.search(built, "synology nas", log=quiet)
    assert result.mode == "bm25"
    assert result.notes == ["no reranker model configured",
                            "embedding server not available: keyword search only"]


def test_bm25_starts_no_server_and_adds_no_notes(built, fakes):
    """Check that bm25 starts no server and adds no notes."""
    result = search.search(with_reranker(built), "synology nas", mode="bm25", log=quiet)
    assert (result.mode, result.notes) == ("bm25", [])


def test_run_without_a_reranker_says_rrf_order(built):
    """Check that a run with no reranker says the order is RRF."""
    database = store.connect(built.db_path)
    try:
        result = search.run(database, "synology nas", "hybrid", 10, FakeEmbedder(), None)
    finally:
        database.close()
    assert (result.score_kind, result.notes) == ("rrf", ["no reranker: RRF order"])


def test_run_without_an_embedder_falls_back_and_says_both(built):
    """Check that a run with no embedder falls back to bm25 and says why."""
    database = store.connect(built.db_path)
    try:
        result = search.run(database, "synology nas", "hybrid", 10, None, FakeReranker())
    finally:
        database.close()
    assert result.mode == "bm25"
    assert result.notes == ["embedding server not available: keyword search only"]


def test_run_vector_mode_without_an_embedder_raises(built):
    """Check that vector mode with no embedder raises."""
    database = store.connect(built.db_path)
    try:
        with pytest.raises(ModelError, match="needs the embedding server"):
            search.run(database, "synology nas", "vector", 10, None, None)
    finally:
        database.close()


def test_a_reranker_with_too_few_scores_keeps_rrf_order(built):
    """Check that a reranker with too few scores keeps RRF order."""
    class ShortReranker:
        """Return one score whatever it gets."""

        def rerank(self, query, docs):
            """Return one score."""
            return [1.0]

    database = store.connect(built.db_path)
    try:
        result = search.run(database, "synology nas", "hybrid", 10, FakeEmbedder(),
                            ShortReranker())
    finally:
        database.close()
    assert result.score_kind == "rrf"
    assert result.notes[0].startswith("reranker failed (") and "scores for" in result.notes[0]


# --- what reaches server.start ----------------------------------------------------------------

@dataclasses.dataclass
class StartCall:
    """Hold one server.start call the fake saw: the role and the options it came with."""

    role: str
    wait: float
    log: object
    user: list | None
    keep: bool
    tie: bool


@pytest.fixture
def starts(monkeypatch):
    """Record every server.start and server.release call, and say every server came up."""
    calls = {"start": [], "release": []}

    def fake_start(index_settings, role, wait=120.0, log=print, user=None, keep=True, tie=False):
        """Record the start and say it's up."""
        calls["start"].append(StartCall(role=role, wait=wait, log=log, user=user, keep=keep,
                                        tie=tie))
        return True

    def fake_release(index_settings, role, user):
        """Record the release."""
        calls["release"].append((role, user))
        return False

    monkeypatch.setattr(server, "start", fake_start)
    monkeypatch.setattr(server, "release", fake_release)
    monkeypatch.setattr(search, "LlamaEmbedder", lambda url: FakeEmbedder())
    monkeypatch.setattr(search, "LlamaReranker", lambda url: FakeReranker())
    monkeypatch.setattr(search, "reranker_works", lambda reranker: (True, 0.9, 0.1))
    monkeypatch.setattr(build, "LlamaEmbedder", lambda url: FakeEmbedder())
    return calls


def test_search_hands_its_options_to_every_start(built, starts):
    """Check that search hands its options to every server start."""
    this_process = server.procs.identify_this_process()
    search.search(with_reranker(built), "synology nas", keep_server=True, log=quiet, wait=7.5,
                  tie=True)
    embed = StartCall(role="embed", wait=7.5, log=quiet, user=this_process, keep=True, tie=True)
    assert starts["start"] == [embed, dataclasses.replace(embed, role="rerank")]
    assert starts["release"] == [("embed", this_process), ("rerank", this_process)]


def test_search_starts_with_its_defaults(built, starts):
    """Check that search starts its servers with the default options."""
    search.search(built, "synology nas", log=quiet)
    assert starts["start"] == [StartCall(role="embed", wait=120.0, log=quiet,
                                         user=server.procs.identify_this_process(), keep=False,
                                         tie=False)]


def test_build_without_an_embedder_starts_the_embed_server_with_its_defaults(index_settings,
                                                                             starts):
    """Check that a build with no embedder starts the embed server with the default options."""
    build.build(index_settings, keep_server=True, log=quiet)
    assert starts["start"] == [StartCall(role="embed", wait=120.0, log=quiet,
                                         user=server.procs.identify_this_process(), keep=True,
                                         tie=False)]
    assert starts["release"] == [("embed", server.procs.identify_this_process())]


def test_build_says_so_when_the_embed_server_does_not_start(index_settings, monkeypatch):
    """Check that build says so when the embed server does not start."""
    monkeypatch.setattr(server, "start", lambda *args, **options: False)
    with pytest.raises(build.BuildError, match="the embedding server didn't start"):
        build.build(index_settings, log=quiet)


def test_the_eval_starts_a_server_with_keep_and_tie_off(index_settings, starts):
    """Check that the eval starts a server with keep and tie turned off."""
    from index.evaluation.live import LiveModels
    live_models = LiveModels(index_settings, {}, log=quiet, wait=3.0)
    with live_models.start_server(index_settings, "embed") as url:
        assert url == index_settings.embed_url
    assert starts["start"] == [StartCall(role="embed", wait=3.0, log=quiet,
                                         user=server.procs.identify_this_process(), keep=False,
                                         tie=False)]
    assert starts["release"] == [("embed", server.procs.identify_this_process())]
