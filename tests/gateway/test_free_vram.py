"""The gateway reads free VRAM before a cold start and falls back to BM25 when it won't fit.

A hybrid search while another program fills the GPU would cold-start both llama servers (about
10 GB) on a card that's already at about 15 GB. No real GPU or server: the reading, the servers'
state and the model search are all fakes.
"""
import dataclasses
import subprocess
import time

import pytest

from gateway import searching
from index import procs, search, server, vram
from tests.gateway.conftest import CHAT_REL
from tests.index.test_release_dead import write_servers_file

CARD_MIB = 16376
# A 4B Q8_0 model file and its measured server, from index/vram.py.
SERVER_4B_MIB = 4081 + vram.SERVER_OVERHEAD_MIB


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


@pytest.fixture
def model_searches(monkeypatch, replace_index_search) -> list[str]:
    """Record every model search and answer it with nothing, so no llama-server ever starts."""
    modes = []

    def answer_empty(call):
        """Record a model search's mode and answer it with no hits."""
        modes.append(call.mode)
        return search.Result(call.query, call.mode, [], "rrf")

    replace_index_search(answer_empty)
    monkeypatch.setattr(server, "ready", lambda index_settings, role: False)
    monkeypatch.setattr(vram, "estimate_server_mib", lambda model: SERVER_4B_MIB)
    return modes


@pytest.fixture
def with_reranker(built):
    """Return the built index's settings with a reranker configured, as on a real machine."""
    return dataclasses.replace(built, rerank_model=built.state / "fake-rerank.gguf")


def _read_as(monkeypatch, used: int) -> None:
    """Make the GPU reading say this many MiB are in use on a 16 GB card."""
    monkeypatch.setattr(vram, "gpu_memory", lambda **options: (used, CARD_MIB))


def test_a_full_gpu_gives_a_keyword_search_with_a_note(with_reranker, model_searches, monkeypatch):
    """Check a nearly full GPU gets a keyword search and a note with the numbers."""
    _read_as(monkeypatch, 15_000)       # another program on the GPU
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == []
    assert answer["mode_used"] == "bm25" and [hit["path"] for hit in answer["hits"]] == [CHAT_REL]
    need = 2 * SERVER_4B_MIB + searching.VRAM_HEADROOM_MIB
    assert answer["notes"] == [f"the GPU has {CARD_MIB - 15_000} MiB free and starting the search "
                               f"models needs about {need}: keyword search only"]


def test_the_desktop_alone_leaves_room_for_both_servers(with_reranker, model_searches, monkeypatch):
    """Check a GPU that holds only the desktop has room, so the model search goes ahead."""
    _read_as(monkeypatch, 3899)         # the desktop alone, 2026-11-19
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"] and answer["notes"] == []


def test_the_line_sits_at_what_both_servers_need_plus_the_headroom(with_reranker, model_searches,
                                                                    monkeypatch):
    """Check a search goes ahead with exactly what both servers need, and not with 1 MiB less."""
    need = 2 * SERVER_4B_MIB + searching.VRAM_HEADROOM_MIB
    _read_as(monkeypatch, CARD_MIB - need)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    _read_as(monkeypatch, CARD_MIB - need + 1)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"]


def test_a_server_already_up_needs_no_more_vram(with_reranker, model_searches, monkeypatch):
    """Check a server that's already up isn't counted, so only the other one needs room."""
    monkeypatch.setattr(server, "ready", lambda index_settings, role: role == "embed")
    _read_as(monkeypatch, CARD_MIB - SERVER_4B_MIB - searching.VRAM_HEADROOM_MIB)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"]


def test_both_servers_up_on_a_full_gpu_goes_ahead(with_reranker, model_searches, monkeypatch):
    """Check a search goes ahead on a full GPU when both servers are already up."""
    monkeypatch.setattr(server, "ready", lambda index_settings, role: True)
    _read_as(monkeypatch, 15_000)
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"] and answer["notes"] == []


def test_a_gpu_with_room_never_asks_the_servers(with_reranker, model_searches, monkeypatch):
    """A refused connection takes about 2 seconds on Windows, so a GPU with room skips the ask."""
    monkeypatch.setattr(server, "ready", lambda index_settings, role: pytest.fail("no need to ask"))
    _read_as(monkeypatch, 3899)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"]


def test_a_search_with_no_servers_to_start_reads_no_gpu(built, model_searches, monkeypatch):
    """Check a keyword search never reads the GPU."""
    monkeypatch.setattr(vram, "gpu_memory", lambda **options: pytest.fail("nothing to start"))
    searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert model_searches == []


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_without_a_reranker_only_the_embedder_counts(built, model_searches, monkeypatch, mode):
    """Check that with no reranker only the embedding server's memory counts."""
    _read_as(monkeypatch, CARD_MIB - SERVER_4B_MIB - searching.VRAM_HEADROOM_MIB)
    searching.run(built, "synology nas", mode=mode, log=quiet)
    assert model_searches == [mode]


@pytest.mark.parametrize("failure", [OSError("nvidia-smi exited 6"), ValueError("a bad line"),
                                     subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_a_reading_that_fails_goes_ahead_like_the_night(with_reranker, model_searches, monkeypatch,
                                                        failure):
    """Check a GPU reading that fails lets the search go ahead."""
    def fail(**options):
        """Fail the way nvidia-smi can."""
        raise failure
    monkeypatch.setattr(vram, "gpu_memory", fail)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"]


def test_no_nvidia_smi_goes_ahead(with_reranker, model_searches):
    """Check a computer with no nvidia-smi lets the search go ahead."""
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"]


def test_the_reading_gets_a_short_time_limit(with_reranker, model_searches, monkeypatch):
    """Check the GPU reading gets the gateway's short time limit."""
    limits = []
    monkeypatch.setattr(vram, "gpu_memory", lambda **options: limits.append(options) or None)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert limits == [{"timeout": searching.GPU_CHECK_WAIT}]


def test_a_vram_fallback_frees_the_next_search(with_reranker, model_searches, monkeypatch):
    """Check a fallback caused by a full GPU doesn't hold back the next search."""
    _read_as(monkeypatch, 15_000)
    searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    _read_as(monkeypatch, 3899)
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"] and answer["notes"] == []


def test_a_server_another_run_is_starting_needs_no_more_vram(with_reranker, model_searches,
                                                              monkeypatch):
    """The search joins that start, and the reading already holds some of its memory."""
    write_servers_file(with_reranker, {"embed": {
        "pid": 10, "token": "e", "auto_stop": True, "users": [], "starting": True,
        "starter": procs.identify_this_process(), "until": time.time() + 60}})
    _read_as(monkeypatch, CARD_MIB - SERVER_4B_MIB - searching.VRAM_HEADROOM_MIB)
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == ["hybrid"] and answer["notes"] == []


def test_a_start_whose_starter_died_counts_as_cold(with_reranker, model_searches, monkeypatch):
    """Check a start whose starter has died counts as a cold start, so the search falls back."""
    write_servers_file(with_reranker, {"embed": {
        "pid": 10, "token": "e", "auto_stop": True, "users": [], "starting": True,
        "starter": [999_999, "gone"], "until": time.time() + 60}})
    _read_as(monkeypatch, CARD_MIB - SERVER_4B_MIB - searching.VRAM_HEADROOM_MIB)
    answer = searching.run(with_reranker, "synology nas", mode="hybrid", log=quiet)
    assert model_searches == [] and answer["mode_used"] == "bm25"
