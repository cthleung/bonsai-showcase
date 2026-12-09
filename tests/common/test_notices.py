"""The alert rule: which problems reach the user, once each until cleared."""

import copy
import datetime

from common import notices
from common.notices import Problem

NOW = datetime.datetime(2026, 11, 24, 3, 30)
STOPPED = Problem("capture.source-stopped.codex", "Bonsai capture: the codex source stopped.")
QUIET = Problem("capture.quiet", "Bonsai capture: no chat note in 24 hours.")
SKIPPED = Problem("night.skipped.dream", "night: dream skipped, its flag is off")


def hours(count: float) -> datetime.timedelta:
    """Return a span of hours."""
    return datetime.timedelta(hours=count)


def test_a_problem_is_told_once_then_stays_quiet():
    """Check a problem is told once, then stays quiet while it lasts."""
    first = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    assert first.tell == [STOPPED] and first.cleared == []
    second = notices.decide([STOPPED], first.records, NOW + hours(1), checked=("capture",))
    assert second.tell == [] and second.waiting == []
    assert second.records[STOPPED.key].told == NOW


def test_a_problem_that_goes_away_clears_and_says_so():
    """Check a problem that goes away is cleared, and the record shows when."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    gone = notices.decide([], told.records, NOW + hours(2), checked=("capture",))
    assert gone.cleared == [STOPPED.key] and gone.tell == []
    record = gone.records[STOPPED.key]
    assert record.is_open is False and record.cleared == NOW + hours(2)


def test_a_check_only_clears_the_keys_it_looked_at():
    """Check a check only clears the problems whose keys it looked at."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    night_check = notices.decide([], told.records, NOW + hours(1), checked=("night",))
    assert night_check.cleared == [] and night_check.records[STOPPED.key].is_open
    narrow = notices.decide([], told.records, NOW + hours(1), checked=("capture.source-stopped",))
    assert narrow.cleared == [STOPPED.key]
    lookalike = notices.decide([], told.records, NOW + hours(1), checked=("capture.source",))
    assert lookalike.cleared == []


def test_a_problem_back_within_a_day_waits_then_tells():
    """Check a problem that comes back within a day of clearing waits, then is told."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    cleared = notices.decide([], told.records, NOW + hours(1), checked=("capture",))
    back = notices.decide([STOPPED], cleared.records, NOW + hours(2), checked=("capture",))
    assert back.tell == [] and back.waiting == [STOPPED]
    still = notices.decide([STOPPED], back.records, NOW + hours(24), checked=("capture",))
    assert still.tell == [] and still.waiting == [STOPPED]
    after = notices.decide([STOPPED], still.records, NOW + hours(25), checked=("capture",))
    assert after.tell == [STOPPED]


def test_a_problem_back_after_a_day_tells_at_once():
    """Check a problem that comes back more than a day after clearing is told at once."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    cleared = notices.decide([], told.records, NOW + hours(1), checked=("capture",))
    back = notices.decide([STOPPED], cleared.records, NOW + hours(26), checked=("capture",))
    assert back.tell == [STOPPED]


def test_a_waiting_problem_that_goes_away_clears_without_a_word():
    """Check a waiting problem that goes away is closed without any message."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    cleared = notices.decide([], told.records, NOW + hours(1), checked=("capture",))
    back = notices.decide([STOPPED], cleared.records, NOW + hours(2), checked=("capture",))
    gone = notices.decide([], back.records, NOW + hours(3), checked=("capture",))
    assert gone.cleared == [] and gone.records[STOPPED.key].is_open is False


def test_log_only_problems_never_reach_the_user():
    """Check log-only problems are never told and leave no record."""
    decision = notices.decide([SKIPPED, Problem("nodot", "x")], {}, NOW, checked=("night",))
    assert decision.tell == [] and decision.records == {}
    assert [problem.key for problem in decision.log_only] == [SKIPPED.key, "nodot"]


def test_two_keys_are_independent():
    """Check two problems are told and cleared independently."""
    first = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    both = notices.decide([STOPPED, QUIET], first.records, NOW + hours(1), checked=("capture",))
    assert both.tell == [QUIET]
    one_left = notices.decide([QUIET], both.records, NOW + hours(2), checked=("capture",))
    assert one_left.cleared == [STOPPED.key] and one_left.tell == []


def test_the_records_passed_in_stay_unchanged():
    """Check decide never changes the records it was given."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    before = copy.deepcopy(told.records)
    notices.decide([QUIET], told.records, NOW + hours(1), checked=("capture",))
    assert told.records == before


def test_a_closed_key_is_forgotten_once_its_wait_is_over():
    """Check a closed problem is dropped from the records once its wait is over."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    cleared = notices.decide([], told.records, NOW + hours(1), checked=("capture",))
    later = notices.decide([], cleared.records, NOW + hours(26), checked=("capture",))
    assert later.records == {}


def test_records_survive_a_round_trip_and_broken_entries_drop():
    """Check records survive being written and read back, and broken entries are dropped."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    saved = notices.write_records(told.records)
    assert saved == {STOPPED.key: {"open": True, "since": "2026-11-24T03:30:00",
                                 "told": "2026-11-24T03:30:00", "cleared": None}}
    assert notices.read_records(saved) == told.records
    broken = {**saved, "a": "not a dict", "b": {"since": "not a time"}, "c": {}}
    assert notices.read_records(broken) == told.records
    assert notices.read_records(["not", "a", "dict"]) == {}


def test_every_kind_on_the_tell_list_reaches_user():
    """Check every kind on the tell list reaches the user, and a lock-held notice doesn't."""
    for kind in notices.TOLD_KINDS:
        assert notices.reaches_user(f"night.{kind}.detail")
    assert not notices.reaches_user("capture.lock-held")


def test_a_problem_that_flaps_is_told_again_a_day_after_its_last_told_spell():
    """Check a problem that flaps is told again a day after the last time it was told."""
    told = notices.decide([STOPPED], {}, NOW, checked=("capture",))
    cleared = notices.decide([], told.records, NOW + hours(1), checked=("capture",))
    back = notices.decide([STOPPED], cleared.records, NOW + hours(2), checked=("capture",))
    gone = notices.decide([], back.records, NOW + hours(12), checked=("capture",))
    again = notices.decide([STOPPED], gone.records, NOW + hours(20), checked=("capture",))
    assert again.tell == [] and again.waiting == [STOPPED]
    later = notices.decide([STOPPED], again.records, NOW + hours(26), checked=("capture",))
    assert later.tell == [STOPPED]

def test_a_night_failure_the_night_after_a_recovery_is_told():
    """Check a night failure the night after a recovery is told, because its wait is shorter."""
    # With a 24-hour wait for every key, night 3 would wait and the next good night would close
    # it, so the user would never hear about the second failure.
    failed = Problem("night.step-failed.dream", "Bonsai night: the dream step failed.")
    checked = ("night.step-failed",)
    night_1 = datetime.datetime(2026, 11, 26, 3, 45)
    first = notices.decide([failed], {}, night_1, checked)
    recovered = notices.decide([], first.records, night_1 + hours(23) + datetime.timedelta(
        minutes=59), checked)
    assert recovered.cleared == [failed.key]
    night_3 = datetime.datetime(2026, 11, 28, 3, 40)
    again = notices.decide([failed], recovered.records, night_3, checked)
    assert again.tell == [failed]


def test_an_hourly_job_still_waits_a_full_day():
    """Check the hourly capture waits a full day, and the daily jobs get their own wait."""
    assert notices.find_wait("capture.crashed") == notices.WAIT_AFTER_CLEAR
    assert notices.find_wait("night.refused.dream") == notices.DAILY_WAIT_AFTER_CLEAR
