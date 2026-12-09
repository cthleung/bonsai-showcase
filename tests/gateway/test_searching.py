"""gateway/searching.py: the BM25 fallback, the time limit, and hits checked against the rules."""
import dataclasses
import threading
import time
from pathlib import Path

import pytest

from gateway import searching
from index import search, server
from index.models import ModelError
from index.server import ServerError
from tests.gateway.conftest import CHAT_REL, SECRET
from tests.index.conftest import write_chat

FAKE_SERVER = Path(__file__).resolve().parents[1] / "index" / "fake_llama_server.py"


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


def test_bm25_needs_no_models(built):
    """Check a keyword search needs no models and returns the hit's fields."""
    answer = searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert answer["mode_used"] == "bm25" and [hit["path"] for hit in answer["hits"]] == [CHAT_REL]
    hit = answer["hits"][0]
    assert set(hit) == {"path", "title", "date", "turn", "source", "snippet", "score"}
    assert (hit["turn"] == 1 and hit["title"] == "home server plans"
            and "synology" in hit["snippet"].lower())


# With a short wait, a fallback that blocked the worker would show up as a "didn't answer" note.
FALLBACK_WAIT = 5.0


@dataclasses.dataclass
class ServerWaits:
    """Stand in for the time module in index/server.py, and hold every wait the code asked for.

    `now` is the fake clock. `sleeps` lists the length of every sleep the code asked for, and
    `probe_timeouts` lists the timeout of every connection it made to a server's port. A name the
    fake doesn't define, like `monotonic`, comes from the real time module.
    """

    now: float = 1_000_000.0
    sleeps: list[float] = dataclasses.field(default_factory=list)
    probe_timeouts: list[float] = dataclasses.field(default_factory=list)

    def __getattr__(self, name: str):
        """Return the real time module's attribute of this name."""
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(time, name)

    def time(self) -> float:
        """Return the fake time, which only moves when something sleeps."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Record a sleep and move the fake time on, without waiting."""
        self.sleeps.append(seconds)
        self.now += seconds

    def time_out(self, url, timeout: float):
        """Record a connection to a server's port, and fail it the way a closed port does.

        server.healthy() treats a timeout and a refusal the same way, so this stands in for both.
        """
        self.probe_timeouts.append(timeout)
        raise TimeoutError("timed out")


@pytest.fixture
def server_waits(monkeypatch) -> ServerWaits:
    """Run the llama-server code on fake time, with every port closed, and record its waits.

    The probe gives a closed port 2 seconds, and gateway/searching.py counts about 2 seconds for
    a refused connection on Windows, so the old 5-second limit had little room on a busy computer.
    Nothing here sleeps or connects for real.
    """
    waits = ServerWaits()
    monkeypatch.setattr(time, "sleep", waits.sleep)
    monkeypatch.setattr(server, "time", waits)
    monkeypatch.setattr(server, "urlopen", waits.time_out)
    # With no extra seconds, the search gets only `wait`, and a blocked worker gives a note.
    monkeypatch.setattr(searching, "SEARCH_WAIT", 0.0)
    return waits


def check_fallback_without_waiting(built, server_waits) -> None:
    """Search hybrid with no llama-server, and check it falls back to BM25 and waits for nothing.

    Sleeps that add up to under a second are fine, so a retry on a file Windows has open passes
    and a poll doesn't. The one probe of the port has to time out before `wait` does.
    """
    answer = searching.run(built, "synology nas", mode="hybrid", wait=FALLBACK_WAIT, log=quiet)
    assert answer["mode_asked"] == "hybrid" and answer["mode_used"] == "bm25"
    assert any("keyword search only" in note for note in answer["notes"])
    assert not any("didn't answer within" in note for note in answer["notes"])
    assert [hit["path"] for hit in answer["hits"]] == [CHAT_REL]
    assert sum(server_waits.sleeps) < 1.0
    assert len(server_waits.probe_timeouts) == 1
    assert max(server_waits.probe_timeouts) < FALLBACK_WAIT


def test_hybrid_without_a_llama_server_falls_back_to_bm25_and_says_so(built, server_waits):
    """Check a hybrid search with no llama-server falls back to BM25 and says so, never waiting."""
    check_fallback_without_waiting(built, server_waits)


def test_a_retry_on_a_lock_file_windows_has_open_doesnt_count_as_waiting(
        built, server_waits, monkeypatch):
    """Check the fallback test still passes when servers.lock is "in use" once during a delete.

    common/pidlock.py answers that Windows error with a 0.05-second sleep and a second try.
    """
    real_unlink = Path.unlink
    failures = []

    def refuse_the_lock_once(path, *args, **options):
        """Delete the file, except the first delete of servers.lock, which says it's in use."""
        if path.name == "servers.lock" and not failures:
            failures.append(path)
            raise PermissionError("the file is in use")
        return real_unlink(path, *args, **options)

    monkeypatch.setattr(Path, "unlink", refuse_the_lock_once)
    check_fallback_without_waiting(built, server_waits)
    assert len(failures) == 1 and server_waits.sleeps[0] == 0.05


def test_a_server_that_never_gets_healthy_is_given_up_on(built, monkeypatch):
    """Check a server that never gets healthy is stopped after `wait`, and the answer is BM25.

    The fake llama-server answers /health with 503 forever.
    """
    index_settings = dataclasses.replace(built, llama_server=FAKE_SERVER)
    index_settings.embed_model.write_bytes(b"fake")
    monkeypatch.setenv("FAKE_LLAMA_MODE", "hang")
    started = time.time()
    answer = searching.run(index_settings, "synology nas", mode="hybrid", wait=1.5, log=quiet)
    assert time.time() - started < 1.5 + searching.SEARCH_WAIT
    assert (answer["mode_used"] == "bm25"
            and any("keyword search only" in note for note in answer["notes"]))
    assert [hit["path"] for hit in answer["hits"]] == [CHAT_REL]


def test_a_search_that_hangs_is_cut_off_at_the_time_limit(built, monkeypatch,
                                                          replace_index_search):
    """Check a model search that hangs is cut off at the time limit, and the next doesn't queue."""
    release = threading.Event()

    def hold(call):
        """Hold every model search until the test lets it go, then answer it with no hits."""
        release.wait(30)
        return search.Result(call.query, call.mode, [], "rrf")

    replace_index_search(hold)
    monkeypatch.setattr(searching, "SEARCH_WAIT", 0.0)
    try:
        started = time.time()
        answer = searching.run(built, "synology nas", mode="hybrid", wait=0.5, log=quiet)
        assert time.time() - started < 5
        assert (answer["mode_used"] == "bm25"
                and any("didn't answer within" in note for note in answer["notes"]))
        # the first search is still stuck: the next one doesn't queue behind it
        started = time.time()
        next_answer = searching.run(built, "synology nas", mode="hybrid", wait=0.5, log=quiet)
        assert time.time() - started < 2
        assert any("still waiting on the models" in note for note in next_answer["notes"])
    finally:
        release.set()
    deadline = time.time() + 10
    while searching._busy.locked() and time.time() < deadline:
        time.sleep(0.05)
    assert not searching._busy.locked()


@pytest.mark.parametrize("error", [ModelError("the index was built with other.gguf@1024"),
                                   ServerError("another run holds servers.lock"),
                                   ConnectionRefusedError("refused")])
def test_model_failures_fall_back_to_bm25(built, replace_index_search, error):
    """Check a model, server or connection failure falls back to BM25, and the note says why."""

    def fail(call):
        """Fail every model search with the error under test."""
        raise error

    replace_index_search(fail)
    answer = searching.run(built, "synology nas", mode="vector", log=quiet)
    assert answer["mode_used"] == "bm25" and any(str(error) in note for note in answer["notes"])


def test_hits_for_notes_excluded_since_the_build_are_dropped(built):
    """The index is stale: the chat was moved out after the build. The hit never comes back."""
    write_chat(built.vault, excluded="person")
    answer = searching.run(built, "synology nas", mode="bm25", log=quiet)
    # The hit is dropped without a word, so a client can't tell whether the note exists.
    assert answer["hits"] == [] and answer["notes"] == []


def test_hits_for_notes_moved_into_an_excluded_folder_are_dropped(built):
    """Check a hit for a note moved into an excluded folder after the build is dropped."""
    source = built.vault / CHAT_REL
    destination = built.vault / "0 Inbox" / "win" / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.replace(destination)
    answer = searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert answer["hits"] == []


def test_the_off_limits_notes_never_reach_the_index_or_the_results(built):
    """Check a word only the off-limits notes hold finds nothing in any mode."""
    for mode in ("bm25", "hybrid"):
        assert searching.run(built, SECRET, mode=mode, log=quiet)["hits"] == []


def test_k_is_clamped_and_bad_arguments_are_errors(built):
    """Check k is clamped, and an empty query or an unknown mode raises."""
    assert len(searching.run(built, "nas", k=0, mode="bm25", log=quiet)["hits"]) <= 1
    searching.run(built, "nas", k=10_000, mode="bm25", log=quiet)
    with pytest.raises(ValueError):
        searching.run(built, "  ", log=quiet)
    with pytest.raises(ValueError):
        searching.run(built, "nas", mode="grep", log=quiet)


def test_no_index_is_a_clear_error(index_settings):
    """Check a search before any build raises an error that says how to build the index."""
    with pytest.raises(FileNotFoundError, match="index build"):
        searching.run(index_settings, "nas", log=quiet)


def test_searches_are_logged_like_the_cli(built):
    """Check a search is written to the query log the way the CLI writes it."""
    searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert "synology nas" in built.query_log.read_text(encoding="utf-8")
