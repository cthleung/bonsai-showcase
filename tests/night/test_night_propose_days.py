"""The night run's warning for a bad BONSAI_DREAM_PROPOSE_DAYS. Fakes and temp folders only."""
from __future__ import annotations

import dataclasses

from tests.night.test_night import (  # noqa: F401  (settings is a fixture)
    copy_with_steps, log_text, make_night, settings)

WARNING = "night: warning, BONSAI_DREAM_PROPOSE_DAYS is 'funday'"


def test_a_bad_value_warns_in_the_night_log_and_dream_still_runs(settings):  # noqa: F811
    """Check a bad BONSAI_DREAM_PROPOSE_DAYS warns in the night log, and the dream still runs."""
    calls = []
    dream_settings = copy_with_steps(settings, dream_on=True)
    funny = dataclasses.replace(dream_settings, dream_propose_days="funday")
    assert make_night(funny, calls).run() == 0
    assert WARNING in log_text(settings)
    assert calls == ["index", "dream"]


def test_a_good_value_or_dream_off_logs_no_warning(settings):  # noqa: F811
    """Check a good value, or the dream being off, logs no warning."""
    good = dataclasses.replace(copy_with_steps(settings, dream_on=True), dream_propose_days="sun")
    assert make_night(good, []).run() == 0
    off = dataclasses.replace(copy_with_steps(settings), dream_propose_days="funday")
    assert make_night(off, []).run() == 0
    assert "BONSAI_DREAM_PROPOSE_DAYS" not in log_text(settings)
