"""Search tests: every search mode on the made-up vault, the query log and the model helpers."""

import json
import math

import pytest

from index import build, search, server, store
from index.models import ModelError, cut, query_text, reranker_works, trim_tokens
from tests.index.conftest import CHAT2_REL, CHAT_REL, MEMORY_REL, FakeReranker


@pytest.fixture
def database(index_settings, fake_embedder):
    """Build the index and give the test an open connection to it."""
    build.build(index_settings, fake_embedder)
    connection = store.connect(index_settings.db_path)
    yield connection
    connection.close()


def _paths(result):
    """Return the note paths of a result's hits, in order."""
    return [hit.path for hit in result.hits]


def test_bm25_finds_the_nas_chat_and_folds_turns_to_one_hit(database):
    """Check that bm25 finds the nas chat and folds turns to one hit."""
    result = search.run(database, "synology nas", mode="bm25")
    assert _paths(result) == [CHAT_REL]
    assert result.hits[0].turn == 1 and result.score_kind == "bm25"
    assert "synology" in result.hits[0].snippet.lower()


def test_odd_punctuation_never_breaks_the_fts_query(database):
    """Check that odd punctuation never breaks the FTS query."""
    for query in ['C++ AND "raid', "what's NOT (nas)*", "-", "OR OR", "nas: raid; near/2"]:
        search.run(database, query, mode="bm25")


def test_short_cjk_word_is_found_by_substring_and_long_one_by_trigram(database):
    """Check that a short CJK word is found by substring and a long one by trigram."""
    assert _paths(search.run(database, "餃子", mode="bm25")) == [CHAT2_REL]
    assert _paths(search.run(database, "小籠包", mode="bm25")) == [CHAT2_REL]
    assert search.cjk_terms(["小籠包", "餃子", "nas"]) == (["小籠包"], ["餃子"])


def test_romanized_words_match_by_keyword(database):
    """Check that romanized words match by keyword."""
    assert _paths(search.run(database, "arigatou domo", mode="bm25"))[0] == CHAT2_REL


def test_vector_mode_uses_the_embedder(database, fake_embedder):
    """Check that vector mode uses the embedder."""
    result = search.run(database, "watering the tomatoes in the garden", mode="vector",
                        embedder=fake_embedder)
    assert result.hits[0].path == MEMORY_REL and result.score_kind == "cosine"


def test_vector_mode_without_an_embedder_is_an_error(database):
    """Check that vector mode without an embedder is an error."""
    with pytest.raises(ModelError):
        search.run(database, "nas", mode="vector")


def test_hybrid_without_embedder_falls_back_to_keywords_and_says_so(database):
    """Check that hybrid with no embedder falls back to keywords and says so."""
    result = search.run(database, "synology nas", mode="hybrid")
    assert result.mode == "bm25" and any("keyword search only" in note for note in result.notes)


def test_hybrid_without_reranker_keeps_rrf_order(database, fake_embedder):
    """Check that hybrid with no reranker keeps RRF order."""
    result = search.run(database, "backing up photos from the nas", mode="hybrid",
                        embedder=fake_embedder)
    assert result.score_kind == "rrf" and result.hits[0].path == CHAT_REL
    assert result.hits[0].turn == 2
    assert len(set(_paths(result))) == len(result.hits)
    assert any("RRF" in note for note in result.notes)


def test_reranker_sets_the_final_order(database, fake_embedder):
    """Check that the reranker sets the final order."""
    normal = search.run(database, "nas raid synology", mode="hybrid", embedder=fake_embedder,
                        reranker=FakeReranker())
    flipped = search.run(database, "nas raid synology", mode="hybrid", embedder=fake_embedder,
                         reranker=FakeReranker(reverse=True))
    assert normal.score_kind == "rerank" and normal.hits[0].path == CHAT_REL
    assert flipped.hits[-1].path == CHAT_REL


def test_one_long_chat_cannot_crowd_out_other_notes(index_settings):
    """Check that one long chat cannot crowd out other notes."""
    from common.notes import render
    from tests.index.conftest import FakeEmbedder, chat_body, chat_meta, write
    turns = [("2025-05-05", f"nas question {number}", f"nas raid synology answer {number}")
             for number in range(120)]
    write(index_settings.vault, "3 Resources/chats/chatgpt/2025/big nas.md",
          render(chat_meta("big nas", "chatgpt", "big1", "2025-05-05"),
                 chat_body("big nas", "ChatGPT", turns)))
    embedder = FakeEmbedder()
    build.build(index_settings, embedder)
    database = store.connect(index_settings.db_path)
    try:
        for mode in ("bm25", "vector", "hybrid"):
            result = search.run(database, "nas raid synology", mode=mode, embedder=embedder,
                                reranker=FakeReranker())
            assert CHAT_REL in _paths(result), mode
    finally:
        database.close()


def test_reranker_check_catches_a_broken_gguf():
    """Check that reranker check catches a broken GGUF."""
    assert reranker_works(FakeReranker())[0]
    assert not reranker_works(FakeReranker(broken=True))[0]


def test_reranker_check_passes_bge_scores_that_are_raw_logits():
    """Check that scores of 5.4 for the relevant text and -11.0 for the junk pass the check."""
    class BgeLogits:
        """Return the two raw scores bge gave on the probe."""

        def rerank(self, query, docs):
            """Return the relevant logit, then the junk one."""
            return [5.4, -11.0]

    works, good, junk = reranker_works(BgeLogits())
    assert works and (good, junk) == (5.4, -11.0)


def test_search_logs_every_query(index_settings, database):
    """Check that search logs every query."""
    search.search(index_settings, "synology nas", mode="bm25")
    search.search(index_settings, "nothing matches zzqx", mode="bm25", limit=3)
    log_text = index_settings.query_log.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in log_text.splitlines()]
    assert [line["query"] for line in lines] == ["synology nas", "nothing matches zzqx"]
    assert lines[0]["mode"] == "bm25" and lines[0]["top"][0]["path"] == CHAT_REL
    assert lines[1]["top"] == [] and "ms" in lines[1] and "ts" in lines[1]


def test_search_without_an_index_says_to_build(index_settings):
    """Check that search without an index says to build."""
    with pytest.raises(FileNotFoundError, match="index build"):
        search.search(index_settings, "x", mode="bm25")


def test_hybrid_search_with_no_server_falls_back_and_logs_it(index_settings, database):
    """Check that hybrid search with no server falls back and logs it."""
    # The llama-server path doesn't exist.
    result = search.search(index_settings, "synology nas", mode="hybrid")
    assert result.mode == "bm25" and result.hits[0].path == CHAT_REL
    line = json.loads(index_settings.query_log.read_text(encoding="utf-8").splitlines()[-1])
    assert line["mode"] == "hybrid" and line["mode_used"] == "bm25"


def test_cut_keeps_the_first_1024_and_renormalizes():
    """Check that cut keeps the first 1024 and renormalizes."""
    vector = [3.0, 4.0] + [0.0] * 1022 + [100.0] * 1536
    kept = cut(vector)
    assert len(kept) == 1024 and math.isclose(kept[0], 0.6)
    assert math.isclose(sum(value * value for value in kept), 1.0)
    with pytest.raises(ModelError):
        cut([1.0] * 512)


def test_query_gets_the_instruction_and_trim_respects_cjk():
    """Check that a query gets the instruction, and that trim_tokens respects CJK."""
    assert query_text("nas").startswith("Instruct: ") and query_text("nas").endswith("\nQuery: nas")
    assert 590 <= len(trim_tokens("信" * 5000, 600)) <= 600
    assert trim_tokens("short", 600) == "short"


def test_servers_bind_to_localhost_only(index_settings):
    """Check that servers bind to localhost only."""
    for role in ("embed", "rerank"):
        cmd = server.command(index_settings, role)
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--embedding" in server.command(index_settings, "embed")
    assert "--reranking" in server.command(index_settings, "rerank")
