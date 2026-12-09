"""Pin what `python -m index` prints and returns for each command.

Written before the readability pass split main() into one function per command, so the split
can't change the output, the exit codes or which errors are caught. The settings are the made-up
ones from conftest, and no server or model runs.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

import index.__main__
from index import build, search, server
from index.build import BuildError, Report
from index.models import ModelError
from index.search import Hit, Result
from tests.index.conftest import FakeEmbedder


@pytest.fixture
def settings_holder(index_settings, monkeypatch) -> dict:
    """Point `python -m index` at the test settings and return the dict a test can swap them in.

    The command reads its settings through `settings.load` each time it runs, so a test that puts
    other settings under the "settings" key changes what the next command line sees.
    """
    holder = {"settings": index_settings}
    monkeypatch.setattr(index.__main__.settings, "load", lambda: holder["settings"])
    return holder


@pytest.fixture
def run_command(settings_holder, capsys):
    """Run `python -m index` with the test settings, and return (exit code, stdout, stderr)."""
    def run(*argv, other_settings=None):
        """Run one command line and capture what it printed."""
        if other_settings is not None:
            settings_holder["settings"] = other_settings
        code = index.__main__.main(list(argv))
        printed = capsys.readouterr()
        return code, printed.out, printed.err

    return run


def sample_result() -> Result:
    """Return a result with two hits, one of them a chat turn, and a note."""
    hits = [Hit("3 Resources/chats/a.md", "a chat", "2025-03-02", 2, "chatgpt", "the nas", 0.5, 1),
            Hit("1 Projects/b/memory/b.md", "b note", "2026-10-01", None, "memory", "raid", 0.25,
                2)]
    return Result("synology nas", "hybrid", hits, "rerank", ["a note"], 12)


def test_build_prints_the_report(run_command, monkeypatch):
    """Check that `build` prints the report."""
    seen = {}

    def fake_build(index_settings, rebuild=False, keep_server=False):
        """Record the flags and return a report."""
        seen.update(rebuild=rebuild, keep_server=keep_server)
        return Report(scanned=3, indexed=2, unchanged=1, seconds=1.25, totals={"notes": 2})

    monkeypatch.setattr(build, "build", fake_build)
    code, stdout, stderr = run_command("build", "--rebuild", "--keep-server")
    assert (code, stderr) == (0, "")
    assert seen == {"rebuild": True, "keep_server": True}
    assert stdout == ("notes scanned 3: 2 indexed, 1 unchanged, 0 skipped, 0 removed\n"
                      "chunks embedded 0, reused 0, shortened to fit 0\n"
                      "index now: {'notes': 2}\n"
                      "time 1.2s\n")


def test_a_build_error_goes_to_stderr(run_command, monkeypatch):
    """Check that a build error goes to stderr."""
    def failing(index_settings, rebuild=False, keep_server=False):
        """Fail the way a build with another model's vectors fails."""
        raise BuildError("the index was built with x")

    monkeypatch.setattr(build, "build", failing)
    assert run_command("build") == (1, "", "index: the index was built with x\n")


def test_search_prints_hits_for_a_person(run_command, monkeypatch):
    """Check that search prints hits for a person."""
    seen = {}

    def fake_search(index_settings, query, mode, limit, rerank=True, keep_server=False,
                    log=print):
        """Record what was asked and return the sample result."""
        seen.update(query=query, mode=mode, limit=limit, rerank=rerank, keep_server=keep_server)
        return sample_result()

    monkeypatch.setattr(search, "search", fake_search)
    code, stdout, stderr = run_command("search", "synology nas", "--k", "3", "--mode", "vector",
                                       "--no-rerank", "--keep-server")
    assert (code, stderr) == (0, "")
    assert seen == {"query": "synology nas", "mode": "vector", "limit": 3, "rerank": False,
                    "keep_server": True}
    assert stdout == ('"synology nas"  mode hybrid, score rerank, 12 ms\n'
                      "  note: a note\n"
                      " 1. 0.5      2025-03-02  a chat turn 2\n"
                      "    3 Resources/chats/a.md\n"
                      "    the nas\n"
                      " 2. 0.25     2026-10-01  b note\n"
                      "    1 Projects/b/memory/b.md\n"
                      "    raid\n")


def test_search_with_no_hits_says_so(run_command, monkeypatch):
    """Check that search with no hits says so."""
    empty = Result("q", "bm25", [], "bm25", [], 3)
    monkeypatch.setattr(search, "search", lambda *args, **options: empty)
    code, stdout, _ = run_command("search", "q")
    assert code == 0
    assert stdout == '"q"  mode bm25, score bm25, 3 ms\n  no results\n'


def test_search_json_prints_the_result_as_json(run_command, monkeypatch):
    """Check that `search --json` prints the result as JSON."""
    monkeypatch.setattr(search, "search", lambda *args, **options: sample_result())
    code, stdout, _ = run_command("search", "synology nas", "--json")
    assert code == 0
    assert stdout == search.as_json(sample_result())
    assert json.loads(stdout)["ms"] == 12


def test_search_json_keeps_server_messages_off_stdout(run_command, monkeypatch):
    """Send a server message to stderr under --json, so stdout stays one JSON document."""
    def noisy_search(*args, log, **options):
        """Say something the way index/server.py does while a search starts its servers."""
        log("index: llama-embed.log was past 10485760 bytes, so it moved to llama-embed.1.log")
        return sample_result()

    monkeypatch.setattr(search, "search", noisy_search)
    code, stdout, stderr = run_command("search", "synology nas", "--json")
    assert code == 0
    assert json.loads(stdout)["ms"] == 12
    assert "llama-embed.1.log" in stderr


@pytest.mark.parametrize("error", [FileNotFoundError("no index at x"), ModelError("down")])
def test_search_errors_go_to_stderr(run_command, monkeypatch, error):
    """Check that search errors go to stderr."""
    def failing(*args, **options):
        """Raise the error the test picked."""
        raise error

    monkeypatch.setattr(search, "search", failing)
    assert run_command("search", "q") == (1, "", f"index: {error}\n")


def test_serve_status_prints_each_role(run_command, monkeypatch):
    """Check that `serve --status` prints each role."""
    monkeypatch.setattr(server, "status", lambda index_settings: {"embed": {"up": False}})
    assert run_command("serve", "--status") == (0, '{\n  "embed": {\n    "up": false\n  }\n}\n',
                                                "")


def test_serve_stop_says_what_it_stopped(run_command, monkeypatch):
    """Check that `serve --stop` says what it stopped."""
    monkeypatch.setattr(server, "stop", lambda index_settings, role: role == "embed")
    assert run_command("serve", "--stop") == (
        0, "rerank: not ours or not running\nembed: stopped\n", "")


@pytest.mark.parametrize("embed_up, rerank_up, code", [(True, True, 0), (True, False, 1),
                                                       (False, True, 1)])
def test_serve_starts_both_servers(run_command, index_settings, monkeypatch, embed_up, rerank_up,
                                   code):
    """Check that `serve` starts the embed and rerank servers, and exits 1 if one fails."""
    servers_up = {"embed": embed_up, "rerank": rerank_up}
    monkeypatch.setattr(server, "start", lambda index_settings, role: servers_up[role])
    with_reranker = dataclasses.replace(index_settings,
                                        rerank_model=index_settings.state / "r.gguf")
    result = run_command("serve", other_settings=with_reranker)
    embed_state = "up" if embed_up else "failed"
    rerank_state = "up" if rerank_up else "failed"
    assert result == (code, f"embed: {embed_state} on {index_settings.embed_url}\n"
                            f"rerank: {rerank_state} on {index_settings.rerank_url}\n", "")


def test_serve_without_a_reranker_starts_only_the_embedder(run_command, index_settings,
                                                           monkeypatch):
    """Check that `serve` with no reranker model starts only the embed server."""
    started = []
    monkeypatch.setattr(server, "start",
                        lambda index_settings, role: started.append(role) or True)
    assert run_command("serve") == (0, f"embed: up on {index_settings.embed_url}\n", "")
    assert started == ["embed"]


def test_status_without_an_index_says_so(run_command, index_settings):
    """Check that `status` with no index says so."""
    assert run_command("status") == (1, f"no index at {index_settings.db_path}\n", "")


def test_status_prints_the_counts(run_command, index_settings):
    """Check that `status` prints the index's counts."""
    build.build(index_settings, FakeEmbedder())
    code, stdout, stderr = run_command("status")
    assert (code, stderr) == (0, "")
    printed = json.loads(stdout)
    assert printed["path"] == str(index_settings.db_path)
    assert printed["embed_model"] == index_settings.embed_model_id
    assert printed["notes"] > 0 and printed["last_build"]
    assert list(printed)[-3:] == ["embed_model", "last_build", "path"]
