"""The command line: the run lock, the local-only commands and the hourly run."""
import pytest

from capture import __main__ as cli


def test_run_lock_is_exclusive(settings):
    """The run lock is exclusive."""
    with cli.run_lock(settings) as first:
        with cli.run_lock(settings) as second:
            assert first and not second
    with cli.run_lock(settings) as again:
        assert again


@pytest.mark.parametrize("command", ["chatgpt", "claude", "login", "daily"])
def test_there_is_no_command_for_a_source_that_needs_a_login(command, capsys):
    """Every source reads files here, so no command for a login or a browser exists."""
    with pytest.raises(SystemExit) as raised:
        cli.main([command])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_locked_run_skips_with_one_log_line(settings, capsys):
    """A command that can't take the run lock exits 2 and says so in the log."""
    with cli.run_lock(settings):
        assert cli.main(["hourly"]) == 2
    assert "capture hourly: skipped, another capture run holds the lock" in (
        settings.state / "capture.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("command", [["codex", "--dry-run"],
                                     ["claude-code-transcripts", "--dry-run"], ["status"]])
def test_a_left_out_visibility_entry_is_printed_on_every_command(settings, monkeypatch, capsys,
                                                                 command):
    """Check a bad visibility entry is printed whichever source runs, and a dry run logs nothing."""
    monkeypatch.setenv("BONSAI_REPO_VISIBILITY", "novel=fiction")
    cli.main(command)
    assert "settings: BONSAI_REPO_VISIBILITY: left out 'novel=fiction'" in capsys.readouterr().out
    assert not (settings.state / "capture.log").exists()


def test_a_left_out_visibility_entry_is_logged_on_a_run_that_writes(settings, monkeypatch):
    """Check a real run logs a bad visibility entry even when no SpecStory folder is set."""
    monkeypatch.setenv("BONSAI_REPO_VISIBILITY", "novel=fiction")
    monkeypatch.delenv("BONSAI_SPECSTORY_DIRS", raising=False)
    cli.main(["codex"])
    log_text = (settings.state / "capture.log").read_text(encoding="utf-8")
    assert log_text.count("settings: BONSAI_REPO_VISIBILITY: left out 'novel=fiction'") == 1


def test_the_scheduler_only_runs_the_hourly_command():
    """Only `hourly` counts as a scheduled run, so a status or a dry run never writes run events."""
    assert cli.is_scheduled(["hourly"])
    assert not cli.is_scheduled(["status"])
    assert not cli.is_scheduled(["codex", "--dry-run"])
    assert not cli.is_scheduled([])
