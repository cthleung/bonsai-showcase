"""The gateway stops the servers a killed run left behind as it starts.

The end-to-end case, a real gateway process and a stand-in llama-server, is in test_stdio.py.
These cover the start-up thread's own edges with fakes.
"""
import pytest

pytest.importorskip("mcp", reason="the gateway needs the mcp package (requirements.txt)")

from gateway import searching  # noqa: E402
from gateway import server as gateway_server  # noqa: E402
from index import server  # noqa: E402
from index.server import ServerError  # noqa: E402
from tests.index.test_release_dead import write_servers_file  # noqa: E402


def test_the_roles_stopped_are_said_on_stderr(index_settings, monkeypatch, capsys):
    """Check the roles the sweep stopped are said on stderr, and nothing goes to stdout."""
    monkeypatch.setattr(server, "stop_abandoned", lambda index_settings: ["embed"])
    assert searching.stop_abandoned_servers(index_settings) == ["embed"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stopped the embed server a killed run left behind" in captured.err


def test_a_lock_that_stays_held_is_said_and_never_raised(index_settings, monkeypatch, capsys):
    """Check a servers lock that stays held is said on stderr and never raised."""
    def held(index_settings):
        """Fail the way a lock another run holds does."""
        raise ServerError("another run holds servers.lock")
    monkeypatch.setattr(server, "stop_abandoned", held)
    assert searching.stop_abandoned_servers(index_settings) == []
    captured = capsys.readouterr()
    assert captured.out == "" and "another run holds servers.lock" in captured.err


def test_the_start_up_thread_reads_the_gateways_own_settings_file(index_settings, tmp_path,
                                                                  monkeypatch):
    """Check the start-up thread reads the gateway's own settings file."""
    env_file = tmp_path / "gateway.env"
    env_file.write_text(
        f"BONSAI_VAULT={index_settings.vault}\nBONSAI_STATE={index_settings.state}\n",
        encoding="utf-8")
    swept = []
    monkeypatch.setattr(gateway_server, "ENV_FILE", env_file)
    monkeypatch.setattr(searching, "stop_abandoned_servers",
                        lambda index_settings: swept.append(index_settings.state))
    gateway_server._stop_abandoned_servers()
    assert swept == [index_settings.state]


def test_a_computer_that_isnt_set_up_has_nothing_to_sweep(tmp_path, monkeypatch):
    """Check a computer with no settings file has nothing to sweep."""
    monkeypatch.setattr(gateway_server, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(searching, "stop_abandoned_servers",
                        lambda index_settings: pytest.fail("there are no settings to sweep with"))
    gateway_server._stop_abandoned_servers()


@pytest.mark.parametrize("bad_entry", [["not", "a", "dict"], {"pid": [10], "auto_stop": True}])
def test_a_malformed_servers_file_is_said_and_never_raised(index_settings, bad_entry, capsys):
    """An entry that isn't a dict raises AttributeError, and a pid that's a list TypeError."""
    write_servers_file(index_settings, {"embed": bad_entry})
    assert searching.stop_abandoned_servers(index_settings) == []
    captured = capsys.readouterr()
    assert captured.out == "" and "couldn't check for servers" in captured.err
