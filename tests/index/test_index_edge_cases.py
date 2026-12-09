"""Index edge cases: exclusions, model changes, failures that fall back, and CJK search."""
import dataclasses

import pytest

from common.notes import render
from index import build, chunking, search, store
from index.models import LlamaReranker, ModelError
from tests.index.conftest import CHAT2_REL, CHAT_REL, FakeEmbedder, write, write_chat

PROFILE_NOTE = {"name": "x", "description": "a profile line", "type": "user", "source": "agent",
                "date": "2026-11-19", "visibility": "private"}
NOTE_REL = "2 Areas/Profile/reflection.md"


def _indexed(index_settings) -> set[str]:
    """Return the paths of the notes in the index."""
    database = store.connect(index_settings.db_path)
    try:
        return {row["path"] for row in database.execute("SELECT path FROM notes")}
    finally:
        database.close()


class RaisingEmbedder(FakeEmbedder):
    """Stand in for an embedding model whose server has died."""

    def embed(self, texts):
        """Fail the way a dead embedding server does."""
        raise ModelError("the embedding server went away")

    def embed_query(self, query):
        """Fail the way a dead embedding server does."""
        raise ModelError("the embedding server went away")


# --- frontmatter exclusions apply without a file change, and before any server work -------------

def test_a_new_rule_removes_an_unchanged_note(index_settings, monkeypatch):
    """Check that a new rule removes an unchanged note."""
    write(index_settings.vault, NOTE_REL,
          render({**PROFILE_NOTE, "type": "diary"}, "a profile line\n"))
    # An index built before the rule existed.
    monkeypatch.setattr(chunking, "EXCLUDED_TYPES", ())
    build.build(index_settings, FakeEmbedder())
    assert NOTE_REL in _indexed(index_settings)
    monkeypatch.undo()          # the rule arrives; the file never changed
    report = build.build(index_settings, FakeEmbedder())
    assert NOTE_REL not in _indexed(index_settings) and report.deleted == 1
    again = build.build(index_settings, FakeEmbedder())
    assert again.indexed == 0 and again.deleted == 0 and NOTE_REL not in _indexed(index_settings)


def test_exclusion_is_committed_even_when_embedding_fails(index_settings):
    """Check that exclusion is committed even when embedding fails."""
    build.build(index_settings, FakeEmbedder())
    write_chat(index_settings.vault, excluded="junk")                         # newly excluded
    write(index_settings.vault, NOTE_REL, render(PROFILE_NOTE, "a new note that needs embedding\n"))
    with pytest.raises(ModelError):
        build.build(index_settings, RaisingEmbedder())
    assert CHAT_REL not in _indexed(index_settings)


def test_exclusion_is_committed_even_when_the_server_wont_start(index_settings):
    """Check that exclusion is committed even when the server won't start."""
    build.build(index_settings, FakeEmbedder())
    write_chat(index_settings.vault, excluded="junk")
    write(index_settings.vault, NOTE_REL, render(PROFILE_NOTE, "a new note that needs embedding\n"))
    with pytest.raises(build.BuildError, match="didn't start"):
        # The settings point at no llama-server.
        build.build(index_settings, None, log=lambda message: None)
    assert CHAT_REL not in _indexed(index_settings)


def test_exclusion_is_committed_even_when_the_model_changed(index_settings):
    """Check that exclusion is committed even when the model changed."""
    build.build(index_settings, FakeEmbedder())
    write_chat(index_settings.vault, excluded="junk")
    other = dataclasses.replace(index_settings, embed_model=index_settings.state / "other.gguf")
    with pytest.raises(build.BuildError):
        build.build(other, FakeEmbedder())
    assert CHAT_REL not in _indexed(index_settings)


def test_a_chunker_change_rechunks_everything_and_reuses_vectors(index_settings, monkeypatch):
    """Check that a chunker change rechunks everything and reuses vectors."""
    build.build(index_settings, FakeEmbedder())
    monkeypatch.setattr(chunking, "CHUNKER_VERSION", "test-2")
    embedder = FakeEmbedder()
    report = build.build(index_settings, embedder)
    assert report.indexed == report.scanned and embedder.embedded == 0 and report.chunks_reused == 6


def test_type_as_a_list_counts_as_diary():
    """Check that a list in `type` counts as diary."""
    assert chunking.excluded_meta({"type": ["diary"]})
    assert chunking.excluded_meta({"type": ["note", "Diary"]})
    assert not chunking.excluded_meta({"type": ["user"]})
    assert not chunking.excluded_meta({"type": None})


# --- search refuses vectors from another model --------------------------------------------------

def test_search_refuses_vectors_from_another_model_but_bm25_works(index_settings):
    """Check that search refuses vectors from another model but bm25 works."""
    build.build(index_settings, FakeEmbedder())
    other = dataclasses.replace(index_settings, embed_model=index_settings.state / "other.gguf")
    for mode in ("vector", "hybrid"):
        with pytest.raises(ModelError, match="built with"):
            search.search(other, "synology nas", mode=mode, log=lambda message: None)
    assert search.search(other, "synology nas", mode="bm25").hits[0].path == CHAT_REL


# --- model failures fall back and are logged ----------------------------------------------------

@pytest.fixture
def database(index_settings):
    """Build the index and give the test an open connection to it."""
    build.build(index_settings, FakeEmbedder())
    connection = store.connect(index_settings.db_path)
    yield connection
    connection.close()


def test_embed_failure_in_hybrid_falls_back_to_bm25(database):
    """Check that embed failure in hybrid falls back to bm25."""
    result = search.run(database, "synology nas", mode="hybrid", embedder=RaisingEmbedder())
    assert result.mode == "bm25" and result.hits[0].path == CHAT_REL
    assert any("embedding the query failed" in note for note in result.notes)


def test_embed_failure_in_vector_mode_is_an_error(database):
    """Check that embed failure in vector mode is an error."""
    with pytest.raises(ModelError):
        search.run(database, "synology nas", mode="vector", embedder=RaisingEmbedder())


class OddReranker:
    """Stand in for a reranker that returns, or raises, whatever reply it was given."""

    def __init__(self, reply):
        """Keep the reply the reranker will return or raise."""
        self.reply = reply

    def rerank(self, query, docs):
        """Raise the reply when it is an exception, and return it otherwise."""
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize("reply", [ModelError("down"), KeyError("results"), ["x", "y"], [0.5]])
def test_rerank_failure_keeps_rrf_order(database, reply):
    """Check that rerank failure keeps RRF order."""
    plain = search.run(database, "synology nas", mode="hybrid", embedder=FakeEmbedder())
    result = search.run(database, "synology nas", mode="hybrid", embedder=FakeEmbedder(),
                        reranker=OddReranker(reply))
    assert result.score_kind == "rrf"
    assert [hit.path for hit in result.hits] == [hit.path for hit in plain.hits]
    assert any("reranker failed" in note for note in result.notes)


def test_malformed_rerank_replies_raise_model_error(monkeypatch):
    """Check that malformed rerank replies raise ModelError."""
    reranker = LlamaReranker("http://127.0.0.1:1")
    for reply in ({}, {"results": [{"index": 5, "relevance_score": 1}]},
                  {"results": [{"index": 0}]},
                  {"results": [{"index": 0, "relevance_score": 0.5}]}):
        monkeypatch.setattr("index.models._post",
                            lambda url, payload, timeout, canned=reply: canned)
        with pytest.raises(ModelError):
            reranker.rerank("q", ["a", "b"])


def test_reranker_check_errors_are_caught_in_search(index_settings, monkeypatch):
    """Check that reranker check errors are caught in search."""
    build.build(index_settings, FakeEmbedder())
    monkeypatch.setattr(search, "reranker_works",
                        lambda reranker: (_ for _ in ()).throw(ModelError("odd reply")))
    monkeypatch.setattr(search, "Servers", _FakeServers)
    monkeypatch.setattr(search, "LlamaEmbedder", lambda url: FakeEmbedder())
    with_reranker = dataclasses.replace(index_settings,
                                        rerank_model=index_settings.state / "r.gguf")
    result = search.search(with_reranker, "synology nas", mode="hybrid")
    assert result.score_kind == "rrf"
    assert any("reranker check failed" in note for note in result.notes)


class _FakeServers:
    """Stand in for server.Servers, reporting every role as up."""

    def __init__(self, index_settings, roles, **options):
        """Report every role as up."""
        self.up = {role: True for role in roles}

    def __enter__(self):
        """Hand the stand-in over."""
        return self

    def __exit__(self, *exc):
        """Leave without doing anything."""
        pass


def test_fts_errors_are_logged_not_swallowed(database, monkeypatch):
    """Check that FTS errors are logged not swallowed."""
    problems = []
    assert search.bm25_list(database, "chunks_fts", '"unterminated', notes=problems) == []
    assert problems and "chunks_fts query failed" in problems[0]


def test_cjk_search_still_works_after_the_changes(database):
    """Check that CJK search still works after the changes."""
    assert [hit.path for hit in search.run(database, "餃子", mode="bm25").hits] == [CHAT2_REL]


# --- localhost traffic never goes through a proxy -----------------------------------------------

def test_the_local_opener_ignores_proxy_settings(monkeypatch):
    """Check that the local opener ignores proxy settings."""
    import urllib.request
    from index import localhttp
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    # build_opener drops the default ProxyHandler (the one that reads HTTP_PROXY and the system
    # proxy) because an empty one was given, and the empty one adds no proxy method.
    assert not any(isinstance(handler, urllib.request.ProxyHandler)
                   for handler in localhttp.OPENER.handlers)
    default = urllib.request.build_opener()
    assert any(isinstance(handler, urllib.request.ProxyHandler) for handler in default.handlers)
