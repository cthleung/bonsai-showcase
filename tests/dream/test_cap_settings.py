"""Check the dream's caps and look-back come from config.load, so a value in .env reaches them.

The night task runs `python -m night` with no wrapper and the dream runs in that process, so a
cap read from os.environ never saw .env. Every value here is made up.
"""
from __future__ import annotations

import dataclasses
import datetime

import pytest

from common import config
from dream import guards, night
from tests.dream.test_night import answer
from tests.dream.test_propose_days import dream_log

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
JUNK = ("five", "$5", "inf", "-inf", "nan", "-1", "1e400")


def load_from(tmp_path, lines: str) -> config.Config:
    """Write a made-up .env with the given setting lines and load it."""
    env_file = tmp_path / "made-up.env"
    env_file.write_text(f"BONSAI_VAULT={tmp_path / 'vault'}\nBONSAI_STATE={tmp_path / 'state'}\n"
                        f"BONSAI_MACHINE=win\n{lines}", encoding="utf-8")
    return config.load(env_file)


# --- from .env to pick_cap ------------------------------------------------------------------

def test_a_cap_in_the_env_file_reaches_pick_cap(tmp_path):
    """Check a cap written in the .env file reaches pick_cap for both kinds of run."""
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=5\nBONSAI_REHEARSAL_CAP_USD=0.75\n")
    lines = []
    assert night.pick_cap(None, True, settings, lines.append) == pytest.approx(5.0)
    assert night.pick_cap(None, False, settings, lines.append) == pytest.approx(0.75)
    assert lines == []


def test_the_process_environment_still_wins_over_the_env_file(tmp_path, monkeypatch):
    """Check a cap in the process environment wins over the .env file."""
    monkeypatch.setenv("BONSAI_DREAM_CAP_USD", "2.50")
    monkeypatch.setenv("BONSAI_REHEARSAL_CAP_USD", "0.20")
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=5\nBONSAI_REHEARSAL_CAP_USD=0.75\n")
    assert night.pick_cap(None, True, settings, print) == pytest.approx(2.50)
    assert night.pick_cap(None, False, settings, print) == pytest.approx(0.20)


def test_the_flag_still_beats_both_caps(tmp_path):
    """Check the --cap-usd flag beats both caps from the settings."""
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=5\nBONSAI_REHEARSAL_CAP_USD=0.75\n")
    assert night.pick_cap(0.30, True, settings, print) == pytest.approx(0.30)
    assert night.pick_cap(0.30, False, settings, print) == pytest.approx(0.30)


def test_a_rehearsal_with_only_the_dream_cap_set_takes_the_dream_cap(tmp_path):
    """Check a rehearsal with no rehearsal cap takes the dream cap."""
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=5\n")
    assert night.pick_cap(None, False, settings, print) == pytest.approx(5.0)


def test_no_cap_set_anywhere_is_the_default(tmp_path):
    """Check pick_cap gives the default cap when no cap is set anywhere."""
    settings = load_from(tmp_path, "")
    assert night.pick_cap(None, True, settings, print) == pytest.approx(guards.DEFAULT_CAP_USD)
    assert night.pick_cap(None, False, settings, print) == pytest.approx(guards.DEFAULT_CAP_USD)


def test_a_zero_cap_stays_zero_and_never_falls_through(tmp_path):
    """Check a cap of 0 stays 0 and doesn't fall through to the next cap."""
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=5\nBONSAI_REHEARSAL_CAP_USD=0\n")
    assert night.pick_cap(None, False, settings, print) == 0.0
    settings = load_from(tmp_path, "BONSAI_DREAM_CAP_USD=0\n")
    assert night.pick_cap(None, True, settings, print) == 0.0
    assert night.pick_cap(None, False, settings, print) == 0.0


# --- values that aren't amounts -------------------------------------------------------------

@pytest.mark.parametrize("junk", JUNK)
def test_load_never_raises_on_a_junk_cap(tmp_path, junk):
    """Check config.load keeps a junk cap or look-back as text and never raises."""
    settings = load_from(tmp_path, f"BONSAI_DREAM_CAP_USD={junk}\nBONSAI_DREAM_FIRST_DAYS={junk}\n")
    assert settings.dream_cap_usd == junk


@pytest.mark.parametrize("junk", JUNK)
def test_a_junk_dream_cap_falls_back_to_the_default_with_a_warning(tmp_path, junk):
    """Check a junk dream cap falls back to the default and logs a warning."""
    settings = load_from(tmp_path, f"BONSAI_DREAM_CAP_USD={junk}\n")
    lines = []
    assert night.pick_cap(None, True, settings,
                          lines.append) == pytest.approx(guards.DEFAULT_CAP_USD)
    assert lines == [f"night: warning, BONSAI_DREAM_CAP_USD is {junk!r}, not a dollar amount "
                     f"like 0.50; using $1.00"]


@pytest.mark.parametrize("junk", JUNK)
def test_a_junk_rehearsal_cap_falls_back_to_the_dream_cap(tmp_path, junk):
    """Check a junk rehearsal cap falls back to the dream cap and logs a warning."""
    settings = load_from(tmp_path, f"BONSAI_DREAM_CAP_USD=0.60\nBONSAI_REHEARSAL_CAP_USD={junk}\n")
    lines = []
    assert night.pick_cap(None, False, settings, lines.append) == pytest.approx(0.60)
    assert len(lines) == 1 and "BONSAI_REHEARSAL_CAP_USD" in lines[0] and "using $0.60" in lines[0]


def test_a_night_with_junk_settings_runs_and_logs_the_warnings(settings, fake):
    """Check a night with junk caps still runs and logs a warning for each one."""
    junk_settings = dataclasses.replace(settings, dream_cap_usd="five", rehearsal_cap_usd="lots",
                                        dream_first_days="a week")
    runner = fake(answer())
    assert night.run(junk_settings, on_copy=True, runner=runner, now=NOW) == 0
    assert runner.calls
    log = dream_log(settings)
    assert "night: warning, BONSAI_DREAM_CAP_USD is 'five'" in log
    assert "night: warning, BONSAI_REHEARSAL_CAP_USD is 'lots'" in log
    assert "night: warning, BONSAI_DREAM_FIRST_DAYS is 'a week'" in log
    assert "capped at $1.00" in log


# --- the first run's look-back -------------------------------------------

def test_first_days_comes_from_the_env_file(tmp_path):
    """Check the first run's look-back comes from the .env file and falls back to 3."""
    lines = []
    assert night.pick_first_days(load_from(tmp_path, "BONSAI_DREAM_FIRST_DAYS=10\n"),
                                 lines.append) == 10
    assert night.pick_first_days(load_from(tmp_path, "BONSAI_DREAM_FIRST_DAYS=0\n"),
                                 lines.append) == 0
    assert night.pick_first_days(load_from(tmp_path, ""), lines.append) == 3
    longest = load_from(tmp_path, f"BONSAI_DREAM_FIRST_DAYS={config.MAX_DAYS}\n")
    assert night.pick_first_days(longest, lines.append) == config.MAX_DAYS
    assert lines == []


def test_a_huge_first_days_never_crashes_the_night(settings, fake):
    """Check a huge look-back doesn't crash the night and is logged."""
    runner = fake(answer())
    first_days_settings = dataclasses.replace(settings, dream_first_days="1000000")
    assert night.run(first_days_settings, on_copy=True, runner=runner, now=NOW) == 0
    assert "BONSAI_DREAM_FIRST_DAYS is '1000000'" in dream_log(settings)


@pytest.mark.parametrize("junk", ("ten", "-1", "2.5", "٣", "3651", "1000000", "9" * 30))
def test_a_junk_first_days_falls_back_to_three_with_a_warning(tmp_path, junk):
    """Check a junk look-back falls back to 3 days and logs a warning."""
    lines = []
    settings = load_from(tmp_path, f"BONSAI_DREAM_FIRST_DAYS={junk}\n")
    assert night.pick_first_days(settings, lines.append) == 3
    assert len(lines) == 1 and lines[0].endswith("; using 3")
