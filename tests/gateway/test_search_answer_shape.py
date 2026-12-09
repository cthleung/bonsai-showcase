"""Pin what searching.run() gives back, before the readability pass splits it into steps.

Every test here passed on the code before the split, so a split that changes a message, an order,
an argument or a key shows up as a failure.
"""
import json
import threading

import pytest

from gateway import searching
from index import search
from index.models import ModelError
from tests.gateway.conftest import CHAT_REL, SearchCall


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


@pytest.fixture
def searches(replace_index_search) -> list[SearchCall]:
    """Record every index search, run keyword ones for real and answer model ones with no hits."""

    def answer_empty(call):
        """Answer a model search with no hits and a note."""
        return search.Result(call.query, call.mode, [], "rrf", notes=["from the index"])

    return replace_index_search(answer_empty)


def test_bad_requests_raise_their_messages_in_order(index_settings):
    """The query is checked first, then the mode, then k, and only then whether there's an index."""
    with pytest.raises(ValueError) as empty:
        searching.run(index_settings, "  ", mode="grep", log=quiet)
    assert str(empty.value) == "the query is empty"
    with pytest.raises(ValueError) as nothing:
        searching.run(index_settings, None, log=quiet)
    assert str(nothing.value) == "the query is empty"
    with pytest.raises(ValueError) as bad_mode:
        searching.run(index_settings, "nas", k="many", mode="grep", log=quiet)
    assert str(bad_mode.value) == "mode must be one of hybrid, vector, bm25"
    with pytest.raises(ValueError, match="invalid literal"):
        searching.run(index_settings, "nas", k="many", log=quiet)
    with pytest.raises(FileNotFoundError) as no_index:
        searching.run(index_settings, "nas", log=quiet)
    assert str(no_index.value) == (
        "there's no search index on this computer yet: run `python -m index build`")


def test_the_search_asks_for_k_plus_extra_hits_within_the_limits(built, searches):
    """k is kept between 1 and MAX_K, and the index is asked for EXTRA more than that."""
    searching.run(built, "synology nas", k=0, mode="bm25", log=quiet)
    searching.run(built, "synology nas", k=10_000, mode="bm25", log=quiet)
    searching.run(built, "synology nas", k="3", mode="bm25", log=quiet)
    asked = [call.limit for call in searches]
    assert asked == [1 + searching.EXTRA, searching.MAX_K + searching.EXTRA, 3 + searching.EXTRA]
    assert searches[0].options == {"log": quiet, "log_queries": False}


def test_a_model_search_gets_its_arguments_and_frees_the_lock(built, searches):
    """Hand the model search the stripped query, the mode, the hit count and the wait."""
    answer = searching.run(built, "  synology nas ", k=3, mode="hybrid", wait=2.5, log=quiet)
    assert searches == [SearchCall("synology nas", "hybrid", 3 + searching.EXTRA,
                                   {"log": quiet, "wait": 2.5, "tie": True, "log_queries": False})]
    assert answer["query"] == "synology nas"
    assert answer["mode_asked"] == "hybrid" and answer["mode_used"] == "hybrid"
    assert answer["score_kind"] == "rrf" and answer["notes"] == ["from the index"]
    assert not searching._busy.locked()


def test_the_answer_keeps_its_keys_and_hit_fields_in_order(built):
    """The client reads this dict as JSON, so its keys and their order stay as they are."""
    answer = searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert list(answer) == ["query", "mode_asked", "mode_used", "score_kind", "notes", "hits"]
    assert list(answer["hits"][0]) == ["path", "title", "date", "turn", "source", "snippet",
                                       "score"]
    assert answer["hits"][0]["path"] == CHAT_REL


def test_the_query_log_gets_the_mode_asked_and_the_mode_that_ran(built, searches):
    """A model search logs the mode the client asked for next to the one that ran, and its notes."""
    searching.run(built, "synology nas", k=1, mode="vector", log=quiet)
    logged = json.loads(built.query_log.read_text(encoding="utf-8").splitlines()[-1])
    assert logged["mode"] == "vector" and logged["mode_used"] == "vector"
    assert logged["top"] == [] and logged["notes"] == ["from the index"]


@pytest.mark.parametrize("error", [RuntimeError("boom"), FileNotFoundError("gone")])
def test_a_worker_error_that_isnt_a_model_failure_reaches_the_caller(built, replace_index_search,
                                                                     error):
    """Only model, server and OS errors fall back, and a missing file is never one of them."""

    def fail(call):
        """Fail every model search with the error under test."""
        raise error

    replace_index_search(fail)
    with pytest.raises(type(error)) as raised:
        searching.run(built, "synology nas", mode="hybrid", log=quiet)
    assert raised.value is error
    assert not searching._busy.locked()


def test_a_model_failure_note_comes_before_the_index_notes(built, replace_index_search):
    """The gateway's own note goes first, then whatever the keyword search said."""

    def fail(call):
        """Fail every model search with a model error."""
        raise ModelError("no model")

    def add_a_note(result):
        """Add a note to a keyword search's result."""
        result.notes.append("from the keyword search")

    replace_index_search(fail, add_a_note)
    answer = searching.run(built, "synology nas", mode="hybrid", log=quiet)
    assert answer["notes"] == ["the search models couldn't be used (no model): keyword search only",
                               "from the keyword search"]
    assert answer["mode_used"] == "bm25"


def test_a_busy_model_search_sends_the_next_one_to_keywords(built, searches):
    """While another model search holds the lock, a search runs by keyword and says why."""
    assert searching._busy.acquire(blocking=False)
    try:
        answer = searching.run(built, "synology nas", mode="hybrid", log=quiet)
    finally:
        searching._busy.release()
    assert answer["notes"] == ["an earlier search is still waiting on the models: "
                               "keyword search only"]
    assert [call.mode for call in searches] == ["bm25"]


def test_the_time_limit_note_says_how_many_seconds_it_waited(built, monkeypatch,
                                                             replace_index_search):
    """The note rounds `wait + SEARCH_WAIT` to whole seconds."""
    release = threading.Event()

    def hold(call):
        """Hold every model search until the test lets it go, then answer it with no hits."""
        release.wait(30)
        return search.Result(call.query, call.mode, [], "rrf")

    replace_index_search(hold)
    monkeypatch.setattr(searching, "SEARCH_WAIT", 0.0)
    try:
        answer = searching.run(built, "synology nas", mode="hybrid", wait=1.0, log=quiet)
    finally:
        release.set()
    assert answer["notes"][0] == ("the search models didn't answer within 1s: "
                                  "keyword search only")
    assert searching._busy.acquire(timeout=10)
    searching._busy.release()
