"""Check `python -m ingest status` and `run` from the command line, and the child's quick exit."""
from __future__ import annotations

import importlib
import os
import subprocess
import time

import pytest

from common import config, pidlock
from capture import ingest_child
from ingest import registry, runner
from ingest.runner import SourceResult
from ingest.settings import IngestSettings, load
from tests.ingest.conftest import PACKAGE, make_rows, write_made_up_input
from tests.ingest.fake_sources.raises_error import PRIVATE_TEXT

ingest_main = importlib.import_module("ingest.__main__")

# How far over its total a time budget may read, in seconds: enough for float rounding, and far
# too little to hide a wrong total
ROUNDING_SLACK = 0.001


@pytest.fixture
def command_line(make_settings, monkeypatch):
    """Run `python -m ingest` in this process against tmp_path, with the made-up sources listed.

    It returns a function that takes the switches to turn on and the arguments, and gives back the
    exit code. The settings come from the test's own file, never from the repo's .env.
    """
    monkeypatch.setattr(registry, "SOURCES_PACKAGE", PACKAGE)

    def run(switches: tuple[str, ...], *arguments: str) -> int:
        """Build the settings with the switches on, then run main with the arguments."""
        built = make_settings(switches)
        monkeypatch.setattr(ingest_main, "load", lambda: built)
        return ingest_main.main(list(arguments))
    return run


def test_status_lists_every_source_with_its_switch_and_item_count(command_line, capsys):
    """Check the status lines for a source that's on and ones that are off."""
    assert command_line(("made_up",), "status") == 0
    lines = capsys.readouterr().out.splitlines()
    made_up = next(line for line in lines if line.startswith("made_up"))
    assert "BONSAI_INGEST_MADE_UP" in made_up and " on " in made_up and "0 items" in made_up
    assert any(line.startswith("exits") and " off " in line for line in lines)


def test_status_starts_nothing_and_makes_no_store(command_line, ingest_settings, capsys):
    """Check that status imports no source and leaves no store file."""
    command_line((), "status")
    assert not ingest_settings.db_path.exists()
    assert "step" not in capsys.readouterr().err


def test_run_with_every_switch_off_says_so_and_exits_0(command_line, ingest_settings, capsys):
    """Check the message and the exit code, and that no folder was made."""
    assert command_line((), "run") == 0
    assert "no source is switched on" in capsys.readouterr().out
    assert not ingest_settings.state.exists()


def test_run_pulls_the_sources_that_are_on(command_line, make_settings, capsys):
    """Check that run prints the counts for a source that's on and exits 0."""
    write_made_up_input(make_settings(), make_rows(3))
    assert command_line(("made_up",), "run") == 0
    assert "made_up: items: 3 added, 0 updated" in capsys.readouterr().out


def test_run_with_a_name_runs_that_source_and_a_failure_exits_1_without_its_message(
        command_line, capsys):
    """Check the exit code for a failing source, and that its message is never printed."""
    assert command_line((), "run", "raises_error") == 1
    printed = capsys.readouterr().out
    assert "raises_error: stopped (ValueError)" in printed and PRIVATE_TEXT not in printed


def test_run_with_a_name_no_source_has_exits_1(command_line, capsys):
    """Check the message and the exit code for a name that matches no source."""
    assert command_line((), "run", "games") == 1
    assert "no source called games" in capsys.readouterr().out


def test_a_dry_run_prints_the_counts_and_writes_nothing(command_line, make_settings, capsys):
    """Check a dry run's output and that it left no store behind."""
    built = make_settings()
    write_made_up_input(built, make_rows(5))
    assert command_line((), "run", "--dry-run", "made_up") == 0
    assert "made_up: items: 5 added" in capsys.readouterr().out
    assert not built.db_path.exists()


def test_run_exits_3_when_another_run_holds_the_lock(command_line, make_settings, capsys):
    """Check the exit code and the message when the lock is held."""
    built = make_settings()
    with pidlock.pid_lock(built.lock_path):
        assert command_line(("made_up",), "run") == 3
    assert "holds the lock" in capsys.readouterr().out


def test_settings_that_do_not_load_say_why_and_exit_1(tmp_path, make_settings, monkeypatch, capsys):
    """Check that a missing BONSAI_VAULT ends the command with the config's own message."""
    make_settings()
    (tmp_path / "test.env").write_text("BONSAI_MACHINE=win\n", encoding="utf-8")

    def refuse() -> IngestSettings:
        """Load from an env file that has no vault or state."""
        return load(tmp_path / "test.env")
    monkeypatch.setattr(ingest_main, "load", refuse)
    assert ingest_main.main(["run"]) == 1
    assert "missing BONSAI_VAULT" in capsys.readouterr().out


# Runs the module and arguments the hourly job's command names (make_child_command), with
# the repo's .env swapped for a file in tmp_path, so a real .env with a switch on can't start a
# real source from a test. The arguments after the env file are `-m ingest run --seconds N`.
CHILD_SCRIPT = (
    "import runpy, sys\n"
    "from pathlib import Path\n"
    "from common import config\n"
    "config.ENV_FILE = Path(sys.argv[1])\n"
    "assert sys.argv[2] == '-m'\n"
    "module, sys.argv = sys.argv[3], sys.argv[3:]\n"
    "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
)


def test_the_child_with_every_switch_off_does_nothing_and_is_quick(tmp_path, make_settings):
    """Run the hourly job's own command line with nothing switched on.

    It has to exit 0 in a moment, make no folder and leave no trace. The time limit here is wide
    on purpose, since a runner's first start can be slow.
    """
    built = make_settings()
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith("BONSAI_")}
    environment["BONSAI_STORE"] = str(tmp_path / "store")
    hourly = ingest_child.make_child_command(100)
    command = [hourly[0], "-c", CHILD_SCRIPT, str(tmp_path / "test.env"), *hourly[1:]]
    started = time.monotonic()
    finished = subprocess.run(command, cwd=config.REPO, env=environment, capture_output=True,
                              text=True, timeout=60)
    elapsed = time.monotonic() - started
    assert finished.returncode == 0 and "no source is switched on" in finished.stdout
    assert not built.state.exists() and not (tmp_path / "store").exists() and elapsed < 10.0


def test_the_seconds_option_is_what_the_run_shares_among_its_sources(
        command_line, make_settings, monkeypatch):
    """Check that `--seconds N` replaces the runner's own 18 minutes as the total."""
    seen = []

    def watch(entry, context, *_):
        """Record the time a source has when it starts, and end it at once."""
        seen.append(context.seconds_left())
        return SourceResult(entry.name)
    monkeypatch.setattr(runner, "run_one", watch)
    assert command_line((), "run", "--dry-run", "--seconds", "90", "made_up") == 0
    # the time left is a deadline minus the clock, and when the clock hasn't moved that sum can
    # round to a hair over the total (1080.0000000000073 on Windows)
    assert 89.0 < seen[0] <= 90.0 + ROUNDING_SLACK
    command_line((), "run", "--dry-run", "made_up")
    assert 17 * 60 < seen[1] <= 18 * 60 + ROUNDING_SLACK


@pytest.mark.parametrize("seconds", ["0", "-5", "soon", "1.5", ""])
def test_a_bad_seconds_option_is_a_usage_error_with_argparses_own_exit_code(
        command_line, capsys, seconds):
    """Check that a seconds value that isn't a whole number above 0 ends with exit code 2."""
    with pytest.raises(SystemExit) as stopped:
        command_line((), "run", "--seconds", seconds)
    assert stopped.value.code == 2
    assert "seconds" in capsys.readouterr().err


def test_a_held_lock_has_an_exit_code_that_is_not_argparses(command_line):
    """Check that the lock's exit code differs from the usage error's 2."""
    assert ingest_main.LOCK_HELD_EXIT not in (0, 1, 2)
