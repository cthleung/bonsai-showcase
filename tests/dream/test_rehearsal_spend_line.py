"""Check a copy rehearsal spends from its own line of spend.json, never the real night run's.

A rehearsal that spent from the real run's line could use up the day's cap and leave the real run
unable to make a call. The ledger keys are written out in full here, never built with the helper,
so a change to the real run's stored key fails these tests.
"""
from __future__ import annotations

import dataclasses
import datetime
import shutil

import pytest

from dream import guards, night
from tests.dream.test_night import answer
from tests.dream.test_propose_days import dream_log

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
REAL_LINE = "2026-11-18"
REHEARSAL_LINE = "2026-11-18 rehearsal"


def read_ledger(state) -> dict:
    """Return spend.json as a dict, or an empty one when nothing has been spent."""
    return guards.load_json(guards.dream_root(state) / "spend.json", {})


def test_a_rehearsal_then_a_real_run_on_one_day_each_spend_their_own_line(settings, fake):
    """Check a rehearsal and a real run on one day each spend from their own ledger line."""
    rehearsal = fake(answer(), cost=0.48)
    assert night.run(settings, on_copy=True, runner=rehearsal, now=NOW, cap_usd=0.50) == 0
    assert rehearsal.calls
    assert read_ledger(settings.state) == {REHEARSAL_LINE: pytest.approx(0.48)}

    # On one shared line just $0.02 would be left, under Budget.MIN_CALL_USD, so no call starts.
    real = fake(answer(), cost=0.29)
    assert night.run(settings, runner=real, now=NOW, cap_usd=0.50) == 0
    assert real.calls
    assert read_ledger(settings.state) == {REHEARSAL_LINE: pytest.approx(0.48),
                                           REAL_LINE: pytest.approx(0.29)}


def test_a_rehearsal_gets_its_full_cap_when_the_real_line_is_spent(settings, fake):
    """Check a rehearsal still gets its full cap when the real line is already spent."""
    guards.Budget(settings.state, REAL_LINE, 1.0).add(1.0)
    rehearsal = fake(answer())
    assert night.run(settings, on_copy=True, runner=rehearsal, now=NOW) == 0
    assert rehearsal.calls
    ledger = read_ledger(settings.state)
    assert ledger[REAL_LINE] == pytest.approx(1.0)
    assert ledger[REHEARSAL_LINE] > 0


def test_a_real_run_gets_its_full_cap_when_the_rehearsal_line_is_spent(settings, fake):
    """Check a real run still gets its full cap when the rehearsal line is already spent."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    guards.Budget(settings.state, REHEARSAL_LINE, 1.0).add(1.0)
    real = fake(answer())
    assert night.run(settings, runner=real, now=NOW) == 0
    assert real.calls
    ledger = read_ledger(settings.state)
    assert ledger[REHEARSAL_LINE] == pytest.approx(1.0)
    assert ledger[REAL_LINE] > 0


def test_a_rehearsal_stops_at_its_own_cap(settings, fake):
    """Check a rehearsal stops at its own cap and calls no model."""
    guards.Budget(settings.state, REHEARSAL_LINE, 1.0).add(1.0)
    rehearsal = fake(answer())
    assert night.run(settings, on_copy=True, runner=rehearsal, now=NOW) == 1
    assert rehearsal.calls == []
    assert read_ledger(settings.state) == {REHEARSAL_LINE: pytest.approx(1.0)}


def test_the_real_run_still_spends_from_the_bare_date(settings, fake):
    """Check the real run spends from the bare date line and says so in the log."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    assert set(read_ledger(settings.state)) == {"2026-11-18"}
    assert 'spent from the "2026-11-18" line' in dream_log(settings)


def test_a_rehearsal_spends_from_the_rehearsal_line_and_says_so(settings, fake):
    """Check a rehearsal spends from the rehearsal line and says so in the log."""
    assert night.run(settings, on_copy=True, runner=fake(answer()), now=NOW) == 0
    assert set(read_ledger(settings.state)) == {"2026-11-18 rehearsal"}
    log = dream_log(settings)
    assert 'spending from the "2026-11-18 rehearsal" line of the ledger, capped at $1.00' in log
    assert 'spent from the "2026-11-18 rehearsal" line' in log


def test_any_vault_but_the_real_one_counts_as_a_rehearsal(settings, fake, tmp_path):
    """Check a run on any vault but the real one counts as a rehearsal."""
    other = tmp_path / "another vault"
    shutil.copytree(settings.vault, other)
    guards.Budget(settings.state, REAL_LINE, 1.0).add(1.0)
    runner = fake(answer())
    assert night.run(settings, vault=other, runner=runner, now=NOW) == 0
    assert runner.calls
    assert set(read_ledger(settings.state)) == {REAL_LINE, REHEARSAL_LINE}
    assert read_ledger(settings.state)[REAL_LINE] == pytest.approx(1.0)


def test_the_rehearsal_cap_setting_caps_only_rehearsals(settings, fake):
    """Check the rehearsal cap setting limits rehearsals and leaves the real run alone."""
    capped_settings = dataclasses.replace(
        settings, rehearsal_cap_usd="0.04"
    )  # under Budget.MIN_CALL_USD
    rehearsal = fake(answer())
    assert night.run(capped_settings, on_copy=True, runner=rehearsal, now=NOW) == 1
    assert rehearsal.calls == []

    guards.mark_rehearsed(settings.state, settings.vault, "x")
    real = fake(answer())
    assert night.run(capped_settings, runner=real, now=NOW) == 0
    assert real.calls


def test_the_rehearsal_cap_setting_lifts_a_rehearsal_past_a_small_dream_cap(settings, fake):
    """Check the rehearsal cap setting lets a rehearsal run past a small dream cap."""
    capped_settings = dataclasses.replace(settings, dream_cap_usd="0.04", rehearsal_cap_usd="1.00")
    rehearsal = fake(answer())
    assert night.run(capped_settings, on_copy=True, runner=rehearsal, now=NOW) == 0
    assert rehearsal.calls


def test_pick_cap_takes_the_flag_then_the_setting_then_the_dream_cap(settings):
    """Check pick_cap prefers the flag, then the rehearsal cap, then the dream cap."""
    lines = []
    assert night.pick_cap(None, False, settings, lines.append) == pytest.approx(
        guards.DEFAULT_CAP_USD
    )
    assert night.pick_cap(None, True, settings, lines.append) == pytest.approx(
        guards.DEFAULT_CAP_USD
    )
    capped_settings = dataclasses.replace(settings, dream_cap_usd="0.50")
    assert night.pick_cap(None, False, capped_settings,
                          lines.append) == pytest.approx(0.50)   # the dream cap
    capped_settings = dataclasses.replace(capped_settings, rehearsal_cap_usd="0.30")
    assert night.pick_cap(None, False, capped_settings, lines.append) == pytest.approx(0.30)
    assert night.pick_cap(None, True, capped_settings, lines.append) == pytest.approx(0.50)
    assert night.pick_cap(2.00, False, capped_settings, lines.append) == pytest.approx(2.00)
    assert night.pick_cap(2.00, True, capped_settings, lines.append) == pytest.approx(2.00)
    capped_settings = dataclasses.replace(capped_settings,
                                          rehearsal_cap_usd="")   # an empty setting is no setting
    assert night.pick_cap(None, False, capped_settings, lines.append) == pytest.approx(0.50)
    assert lines == []
