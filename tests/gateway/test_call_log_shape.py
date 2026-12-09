"""Pin the call log lines gateway/server.py writes, before the readability pass bundles
their parameters.

Every test here passed on the code before the change, so a change to a key, its order or the
stderr message shows up as a failure.
"""
import json

import pytest

pytest.importorskip("mcp", reason="the gateway needs the mcp package (requirements.txt)")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from gateway import access  # noqa: E402
from gateway import server  # noqa: E402


@pytest.fixture
def call_log(index_settings, tmp_path, monkeypatch):
    """Point the gateway at a settings file for the made-up vault, and return its call log path."""
    env_file = tmp_path / "gateway.env"
    env_file.write_text(
        f"BONSAI_VAULT={index_settings.vault}\nBONSAI_STATE={index_settings.state}\n",
        encoding="utf-8")
    monkeypatch.setattr(server, "ENV_FILE", env_file)
    return index_settings.state / "gateway" / "calls.jsonl"


def read_last_call(call_log) -> dict:
    """Return the newest call log line as a dict."""
    return json.loads(call_log.read_text(encoding="utf-8").splitlines()[-1])


def test_a_call_log_line_keeps_its_keys_in_order(call_log):
    """The log line holds ts, tool, args, results and ms, and error only when there is one."""
    result = server._run_tool("recent", {"days": 2}, lambda index_settings: {"notes": []},
                              lambda answer: 0)
    assert result == {"notes": []}
    line = read_last_call(call_log)
    assert list(line) == ["ts", "tool", "args", "results", "ms"]
    assert line["tool"] == "recent" and line["args"] == {"days": 2} and line["results"] == 0
    assert isinstance(line["ms"], int)


def test_a_failed_call_logs_its_error_last(call_log):
    """An expected failure reaches the client as a ToolError and the log keeps its message."""
    def bad_days(index_settings):
        """Fail the way a bad argument does."""
        raise ValueError("days must be a finite number")

    with pytest.raises(ToolError, match="days must be a finite number"):
        server._run_tool("recent", {"days": float("nan")}, bad_days, len)
    line = read_last_call(call_log)
    assert list(line) == ["ts", "tool", "args", "results", "ms", "error"]
    assert line["args"] == {"days": "nan"} and line["results"] == 0
    assert line["error"] == "days must be a finite number"


def test_an_empty_error_leaves_the_error_key_out(call_log):
    """A ToolError with no message counts as no error in the log line."""
    def empty_failure(index_settings):
        """Fail with a ToolError that says nothing."""
        raise ToolError("")

    with pytest.raises(ToolError):
        server._run_tool("search", {"query": "x"}, empty_failure, len)
    assert list(read_last_call(call_log)) == ["ts", "tool", "args", "results", "ms"]


def test_a_refused_read_logs_the_real_reason(call_log):
    """read_note's refusal tells the client one fixed message and the log the reason."""
    def refuse(index_settings):
        """Refuse the way an off-limits note is refused."""
        raise access.Refused("off limits as asked")

    with pytest.raises(ToolError) as refusal:
        server._run_tool("read_note", {"path": "x"}, refuse, len, refuse_all=True)
    assert str(refusal.value) == access.REFUSED
    assert read_last_call(call_log)["error"] == "refused: off limits as asked"


def test_a_call_log_that_cant_be_written_is_said_on_stderr(index_settings, tmp_path, monkeypatch,
                                                            capsys):
    """A state folder that's really a file can't hold the log, and the call still succeeds."""
    blocked_state = tmp_path / "state is a file"
    blocked_state.write_text("", encoding="utf-8")
    env_file = tmp_path / "gateway.env"
    env_file.write_text(f"BONSAI_VAULT={index_settings.vault}\nBONSAI_STATE={blocked_state}\n",
                        encoding="utf-8")
    monkeypatch.setattr(server, "ENV_FILE", env_file)
    result = server._run_tool("recent", {}, lambda index_settings: 1, lambda answer: 1)
    assert result == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("gateway: couldn't write the call log: ")
