"""Check the size limit on the llama-server logs that index/server.py starts servers with.

The helper is tested on plain files in a temp folder, and the start path with the stand-in server
(fake_llama_server.py), so no real llama-server or GPU is needed.
"""
import dataclasses
import socket
from pathlib import Path

import pytest

from index import server

FAKE = Path(__file__).with_name("fake_llama_server.py")
RUNNING_OUTPUT = b"running server output\n" * 20


def _find_free_port() -> int:
    """Return a port nothing on this computer listens on right now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def fake_settings(index_settings):
    """Return index settings that start the stand-in embed server, and stop it after the test."""
    index_settings.embed_model.write_bytes(b"x")
    started_settings = dataclasses.replace(index_settings, llama_server=FAKE,
                                           embed_port=_find_free_port())
    yield started_settings
    server.stop(started_settings, "embed")


def test_a_log_past_the_limit_is_rolled_over_to_one_old_copy(tmp_path):
    """Move a log that's past the limit to llama-embed.1.log, so the server starts a fresh file."""
    log_path = tmp_path / "llama-embed.log"
    log_path.write_bytes(b"x" * 200)
    lines = []
    server.roll_over_log(log_path, limit=100, log=lines.append)
    assert not log_path.exists()
    assert (tmp_path / "llama-embed.1.log").read_bytes() == b"x" * 200
    assert len(lines) == 1 and "llama-embed.1.log" in lines[0]


def test_a_log_under_the_limit_is_left_alone(tmp_path):
    """Leave a small log where it is, so the next server appends to it."""
    log_path = tmp_path / "llama-embed.log"
    log_path.write_bytes(b"x" * 50)
    lines = []
    server.roll_over_log(log_path, limit=100, log=lines.append)
    assert lines == []
    assert log_path.read_bytes() == b"x" * 50
    assert not (tmp_path / "llama-embed.1.log").exists()


def test_a_missing_log_is_left_alone(tmp_path):
    """Do nothing on the first start, when there's no log yet."""
    lines = []
    server.roll_over_log(tmp_path / "llama-embed.log", limit=100, log=lines.append)
    assert lines == []
    assert list(tmp_path.iterdir()) == []


def test_only_one_old_copy_is_kept(tmp_path):
    """Replace an older llama-embed.1.log, so the two files together stay near twice the limit."""
    log_path = tmp_path / "llama-embed.log"
    old_copy = tmp_path / "llama-embed.1.log"
    old_copy.write_bytes(b"older")
    log_path.write_bytes(b"newer" * 50)
    server.roll_over_log(log_path, limit=100, log=lambda line: None)
    assert old_copy.read_bytes() == b"newer" * 50
    assert sorted(path.name for path in tmp_path.iterdir()) == ["llama-embed.1.log"]


def test_a_refused_roll_over_keeps_the_log_and_says_so(tmp_path, monkeypatch):
    """Keep appending when Windows refuses the move because another process has the file open."""
    log_path = tmp_path / "llama-embed.log"
    log_path.write_bytes(b"x" * 200)

    def refuse(source, destination):
        """Fail the way Windows does when the file is open in another process."""
        raise PermissionError(32, "The process cannot access the file", str(source))

    monkeypatch.setattr(server.os, "replace", refuse)
    lines = []
    server.roll_over_log(log_path, limit=100, log=lines.append)
    assert log_path.read_bytes() == b"x" * 200
    assert len(lines) == 1 and "couldn't" in lines[0] and "PermissionError" in lines[0]


def test_a_start_rolls_over_a_log_past_the_limit(fake_settings, monkeypatch):
    """Roll the old log over when a start launches a new server, and say so in the run's log."""
    monkeypatch.setattr(server, "LOG_LIMIT_BYTES", 100)
    fake_settings.index_dir.mkdir(parents=True, exist_ok=True)
    log_path = fake_settings.index_dir / "llama-embed.log"
    log_path.write_bytes(b"old server output\n" * 20)
    lines = []
    assert server.start(fake_settings, "embed", log=lines.append)
    rolled = fake_settings.index_dir / "llama-embed.1.log"
    assert rolled.read_bytes() == b"old server output\n" * 20
    assert log_path.stat().st_size < 100
    assert any("llama-embed.1.log" in line for line in lines)


def test_a_running_server_keeps_its_log(fake_settings, monkeypatch):
    """Never roll the log of a server that's already up, when a second run joins it.

    The roll helper is watched directly, because on Windows the open log makes a wrongly
    attempted move fail quietly and the file would look untouched anyway.
    """
    lines = []
    assert server.start(fake_settings, "embed", log=lines.append)
    rolls = []
    monkeypatch.setattr(server, "roll_over_log", lambda *arguments: rolls.append(arguments))
    monkeypatch.setattr(server, "LOG_LIMIT_BYTES", 100)
    log_path = fake_settings.index_dir / "llama-embed.log"
    with open(log_path, "ab") as handle:
        handle.write(RUNNING_OUTPUT)
    assert server.start(fake_settings, "embed", log=lines.append)
    assert rolls == []
    assert log_path.stat().st_size >= len(RUNNING_OUTPUT)
    assert not (fake_settings.index_dir / "llama-embed.1.log").exists()
