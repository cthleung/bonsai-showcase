"""Check the Spend section of python -m night.status, which shows what the jobs spent.

Every test writes a made-up spend.json into a temp state folder and passes the clock in, except
the two that run print_job_report (the ASCII console one and "capture status still prints the
report"). Those read the real clock, so they only check text that holds on any date.
"""

import datetime
import io
import json
import random
import re
import string
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

import capture.__main__
from common import scrub
from dream import guards
from night import status

NOW = datetime.datetime(2026, 12, 6, 10, 0)
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """Replace the wait before the ledger's second read, and return the waits it was asked for."""
    asked = []
    monkeypatch.setattr(status, "wait_a_moment", asked.append)
    return asked


def write_ledger(state, text: str):
    """Write `text` as the spend ledger under the state folder and return the ledger's path."""
    path = state / "dream" / "spend.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_amounts(state, amounts: dict) -> None:
    """Write a ledger holding these keys and dollar amounts."""
    write_ledger(state, json.dumps(amounts))


def list_state(state) -> list[str]:
    """Return every file and folder under the state folder, as paths inside it, sorted."""
    return sorted(str(found.relative_to(state)) for found in state.rglob("*"))


def test_each_day_shows_its_total_and_its_parts_by_job(tmp_path):
    """Check each day with spend gets a line with its total and each job's part in order."""
    write_amounts(tmp_path, {
        "2026-12-05 daily update": 0.03, "2026-12-05": 0.42,
        "2026-12-05 rehearsal": 0.29, "2026-12-05 profile": 0.1,
        "2026-12-06 daily update": 0.02,
        "2026-12-03": 0.0,
        "2026-11-29": 0.5,
    })
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[:3] == [
        "Spend on model calls since 2026-11-30:",
        "  2026-12-05: $0.84 (dream $0.42, rehearsal $0.29, profile $0.10, daily update $0.03)",
        "  2026-12-06: $0.02 (daily update $0.02)",
    ]
    assert not any("2026-12-03" in line or "2026-11-29:" in line for line in lines)


def test_one_day_covers_only_today(tmp_path):
    """Check --days 1 covers today alone, so yesterday's spend gets no day line."""
    write_amounts(tmp_path, {"2026-12-05": 0.42, "2026-12-06": 0.1})
    lines = status.list_spend_lines(tmp_path, NOW, 1)
    assert lines[:2] == ["Spend on model calls since 2026-12-06:",
                         "  2026-12-06: $0.10 (dream $0.10)"]


def test_the_month_totals_come_from_the_whole_ledger_across_a_month_boundary(tmp_path):
    """Check this month's and last month's totals count days outside the --days window."""
    write_amounts(tmp_path, {"2026-12-01": 0.5, "2026-12-02 rehearsal": 0.25,
                             "2026-11-05": 1.0, "2026-11-30 profile": 0.75,
                             "2026-10-31": 9.0})
    lines = status.list_spend_lines(tmp_path, datetime.datetime(2026, 12, 2, 8, 0), 1)
    assert "  2026-12-01: $0.50 (dream $0.50)" not in lines
    assert "  this month (2026-12) so far: $0.75" in lines
    assert "  last month (2026-11): $1.75" in lines


def test_the_month_totals_work_across_a_year_boundary(tmp_path):
    """Check that in January, last month is December of the year before."""
    write_amounts(tmp_path, {"2026-12-15": 2.0, "2026-12-31 profile": 0.5,
                             "2027-01-02": 0.25, "2026-01-10": 7.0})
    lines = status.list_spend_lines(tmp_path, datetime.datetime(2027, 1, 3, 9, 0), 7)
    assert "  this month (2027-01) so far: $0.25" in lines
    assert "  last month (2026-12): $2.50" in lines
    assert "  2026-12-31: $0.50 (profile $0.50)" in lines


def test_a_leap_day_counts_as_a_day_and_february_totals_include_it(tmp_path):
    """Check 2028-02-29 has its own day line and counts in February, and 2027-02-29 isn't a date."""
    write_amounts(tmp_path, {"2028-02-29": 0.5, "2028-02-28 profile": 0.25, "2028-03-01": 1.0,
                             "2027-02-29": 0.1})
    lines = status.list_spend_lines(tmp_path, datetime.datetime(2028, 3, 1, 9, 0), 2)
    assert lines[:3] == ["Spend on model calls since 2028-02-29:",
                         "  2028-02-29: $0.50 (dream $0.50)",
                         "  2028-03-01: $1.00 (dream $1.00)"]
    assert "  this month (2028-03) so far: $1.00" in lines
    assert "  last month (2028-02): $0.75" in lines
    assert "  other lines: $0.10 (1 line)" in lines


def test_the_largest_days_value_reaches_back_to_its_first_day(tmp_path, capsys):
    """Check --days at MAX_DAYS prints the report, starting from the day MAX_DAYS back."""
    first_day = NOW.date() - datetime.timedelta(days=status.MAX_DAYS - 1)
    day_before = first_day - datetime.timedelta(days=1)
    write_amounts(tmp_path, {f"{first_day:%Y-%m-%d}": 0.5, f"{day_before:%Y-%m-%d}": 0.25})
    arguments = ["--state", str(tmp_path), "--days", str(status.MAX_DAYS)]
    assert status.main(arguments, clock=lambda: NOW) == 0
    report = capsys.readouterr().out
    assert f"Spend on model calls since {first_day:%Y-%m-%d}:" in report
    assert f"  {first_day:%Y-%m-%d}: $0.50 (dream $0.50)" in report
    assert f"  {day_before:%Y-%m-%d}:" not in report


PRINTED_AMOUNT = re.compile(r"under \$0\.01|\$(\d+)\.(\d{2})")


def read_printed_cents(line: str) -> tuple[int, list[int]]:
    """Return a line's printed total and printed parts in cents, counting "under $0.01" as zero."""
    cents = [int(found.group(1)) * 100 + int(found.group(2)) if found.group(1) else 0
             for found in PRINTED_AMOUNT.finditer(line)]
    return cents[0], cents[1:]


def test_a_job_the_code_doesnt_know_is_counted_in_and_n_more_and_never_named(tmp_path):
    """Check "weekly check" and every other unknown key is counted, however plain it looks."""
    write_amounts(tmp_path, {"2026-12-05 weekly check": 0.3, "2026-12-05": 0.1,
                             "rehearsal 2026-12-05": 0.2, "2026-02-30 rehearsal": 0.4,
                             "2026-12-05x": 0.01, "notes": 0.05, "2026-12-05 ": 0.02})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert "  2026-12-05: $0.40 (dream $0.10, and 1 more $0.30)" in lines
    assert lines[-1] == "  other lines: $0.68 (5 lines)"
    assert "  this month (2026-12) so far: $0.40" in lines


def test_every_real_job_name_still_shows(tmp_path):
    """Check dream, rehearsal, profile and daily update all show on a day line."""
    write_amounts(tmp_path, {"2026-12-05": 0.1, "2026-12-05 rehearsal": 0.2,
                             "2026-12-05 profile": 0.3, "2026-12-05 daily update": 0.5})
    assert status.list_spend_lines(tmp_path, NOW, 7)[1] == (
        "  2026-12-05: $1.10 (dream $0.10, rehearsal $0.20, profile $0.30, daily update $0.50)")


def test_every_spend_key_the_code_defines_shows_under_its_own_job_name(tmp_path):
    """Check each ledger key the jobs write is one of the known jobs, so none is counted away.

    The constants are imported here, so night/status.py itself never loads the daily update.
    """
    import dream.filter
    import dream.night
    import night.daily_update
    day = "2026-12-05"
    keys = [dream.night.pick_spend_line(day, True),
            dream.night.REHEARSAL_SPEND_KEY.format(day=day),
            dream.filter.SPEND_KEY.format(day=day),
            night.daily_update.SPEND_KEY.format(day=day)]
    write_amounts(tmp_path, {key: 0.1 * number for number, key in enumerate(keys, start=1)})
    line = status.list_spend_lines(tmp_path, NOW, 7)[1]
    assert line == ("  2026-12-05: $1.00 (dream $0.10, rehearsal $0.20, profile $0.30, "
                    "daily update $0.40)")
    assert "more" not in line


def test_an_unknown_name_is_never_shown_but_its_amount_still_counts(tmp_path):
    """Check names with odd characters, capitals or 21 letters add into "and N more", unprinted."""
    write_amounts(tmp_path, {"2026-12-05 x $0.50, y": 0.5, "2026-12-05 café": 0.25,
                             "2026-12-05 UPPER": 0.1, "2026-12-05 " + "a" * 21: 0.05,
                             "2026-12-05 tvly-" + "b" * 16: 0.02})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1] == "  2026-12-05: $0.92 (and 5 more $0.92)"
    assert "  this month (2026-12) so far: $0.92" in lines


def test_a_day_line_shows_the_known_jobs_then_one_part_for_every_other_name(tmp_path):
    """Check the unknown names, plain or not, share one closing part."""
    amounts = {f"2026-12-05 job {letter}": 0.01 * (number + 1)
               for number, letter in enumerate("abcdefg")}
    amounts.update({"2026-12-05": 0.5, "2026-12-05 profile": 0.25, "2026-12-05 1 bad": 0.02,
                    "2026-12-05 Bad": 0.03})
    write_amounts(tmp_path, amounts)
    assert status.list_spend_lines(tmp_path, NOW, 7)[1] == (
        "  2026-12-05: $1.08 (dream $0.50, profile $0.25, and 9 more $0.33)")


def test_the_line_for_undated_keys_counts_them_and_names_none(tmp_path):
    """Check "other lines" gives the total and the number of keys, one line or several."""
    write_amounts(tmp_path, {"notes": 0.3, "other stuff": 0.2, "2026-02-30 x": 0.1, "Notes": 0.05})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == "  other lines: $0.65 (4 lines)"
    write_amounts(tmp_path, {"notes": 0.3})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == "  other lines: $0.30 (1 line)"
    write_amounts(tmp_path, {"notes": 0.004, "other": 0.0})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == "  other lines: under $0.01 (1 line)"


def test_a_days_parts_add_up_to_its_total_as_printed(tmp_path):
    """Check parts that would round to a different total share the sum's cents out."""
    write_amounts(tmp_path, {"2026-12-05": 0.426, "2026-12-05 rehearsal": 0.176,
                             "2026-12-05 profile": 0.376, "2026-12-05 daily update": 0.536})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    total, parts = read_printed_cents(lines[1])
    assert total == 151 and sum(parts) == 151
    assert lines[1] == ("  2026-12-05: $1.51 (dream $0.42, rehearsal $0.17, profile $0.38, "
                        "daily update $0.54)")
    assert "  this month (2026-12) so far: $1.51" in lines


def test_the_cents_go_to_the_largest_remainders_and_ties_to_the_earlier_part(tmp_path):
    """Check each part keeps its whole cents and the leftover cent goes to the largest remainder."""
    write_amounts(tmp_path, {"2026-12-05": 0.426, "2026-12-05 rehearsal": 0.171,
                             "2026-12-05 profile": 0.1})
    assert status.list_spend_lines(tmp_path, NOW, 7)[1] == (
        "  2026-12-05: $0.70 (dream $0.43, rehearsal $0.17, profile $0.10)")
    assert status.share_cents([0.004, 0.004]) == [1, 0]
    assert status.share_cents([0.0049] * 5) == [1, 1, 0, 0, 0]


def test_sharing_cents_among_no_amounts_or_zero_amounts_works():
    """Check an empty list and all-zero amounts give zero cents instead of raising."""
    assert status.share_cents([]) == []
    assert status.share_cents([0.0, 0.0, 0]) == [0, 0, 0]
    assert status.share_cents([Decimal("0.004")] * 3) == [1, 0, 0]


def test_a_day_of_less_than_a_cent_prints_as_under_a_cent(tmp_path):
    """Check a total or a part with no cents says "under $0.01", never "$0.00"."""
    write_amounts(tmp_path, {"2026-12-04": 0.004, "2026-12-05": 0.004, "2026-12-05 rehearsal": 0.3,
                             "2026-12-06 profile": 0.004, "2026-12-06 daily update": 0.004})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1:4] == ["  2026-12-04: under $0.01 (dream under $0.01)",
                          "  2026-12-05: $0.30 (dream under $0.01, rehearsal $0.30)",
                          "  2026-12-06: $0.01 (profile $0.01, daily update under $0.01)"]


def test_a_month_of_less_than_a_cent_prints_under_a_cent_and_a_real_zero_stays_zero(tmp_path):
    """Check a month line says "under $0.01" when spend rounds to nothing, and $0.00 for none."""
    write_amounts(tmp_path, {"2026-12-05": 0.004, "2026-11-05": 0.0})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1] == "  2026-12-05: under $0.01 (dream under $0.01)"
    assert "  this month (2026-12) so far: under $0.01" in lines
    assert "  last month (2026-11): $0.00" in lines


def test_a_month_of_nightly_updates_prints_under_a_cent_a_day_and_the_months_total(tmp_path):
    """Check 31 nights of 0.004 each print "under $0.01" while the month line still says $0.12."""
    write_amounts(tmp_path, {f"2026-12-{day:02d} daily update": 0.004 for day in range(1, 32)})
    lines = status.list_spend_lines(tmp_path, datetime.datetime(2026, 12, 31, 9, 0), 31)
    day_lines = lines[1:32]
    assert len(day_lines) == 31
    assert all(line.endswith(": under $0.01 (daily update under $0.01)") for line in day_lines)
    assert "  this month (2026-12) so far: $0.12" in lines


def test_a_year_below_1000_prints_with_its_zeros(tmp_path):
    """Check dates in the report come from isoformat, so year 999 keeps its leading zero."""
    write_amounts(tmp_path, {"0999-12-05": 0.5, "0999-12-04 bad": None})
    lines = status.list_spend_lines(tmp_path, datetime.datetime(999, 12, 6, 10, 0), 7)
    assert lines[:2] == ["Spend on model calls since 0999-11-30:",
                         "  0999-12-05: $0.50 (dream $0.50)"]
    assert "  this month (0999-12) so far: $0.50" in lines
    assert lines[-1] == "  skipped 1 line with no usable amount."


@pytest.mark.parametrize("amount", [0.125, 1.115, 0.285, 0.005, 0.015, 0.145, 2.675, 100.0])
def test_a_lone_amount_prints_the_way_format_dollars_does(tmp_path, amount):
    """Check one part's cents agree with the month lines' rounding, even on awkward values."""
    write_amounts(tmp_path, {"2026-12-05": amount})
    shown = status.format_dollars(amount)
    assert status.list_spend_lines(tmp_path, NOW, 7)[1] == f"  2026-12-05: {shown} (dream {shown})"


def make_random_parts(rng: random.Random) -> dict[str, float]:
    """Return a made-up day's dollars by job, with known and unknown names and some tiny amounts."""
    names = [*status.SPEND_JOBS, "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta",
             "job 1", "Job", "x" * 25]
    jobs = rng.sample(names, rng.randint(1, 12))
    scale = rng.choice([0.02, 0.5, 30])
    return {job: round(rng.random() * scale, rng.choice([3, 4])) for job in jobs}


def exact_cents(amounts) -> int:
    """Return the sum of the amounts, rounded once to whole cents."""
    exact_sum = sum((Decimal(amount) for amount in amounts), Decimal(0))
    return int((exact_sum * 100).quantize(Decimal(1)))


def test_over_many_ledgers_the_printed_parts_add_up_to_the_sum_rounded_once():
    """Check made-up ledgers, from a fixed seed, never print parts that miss their total."""
    rng = random.Random(20261206)
    for _ in range(1000):
        parts = make_random_parts(rng)
        if not any(parts.values()):
            continue
        line = status.make_spend_line("2026-12-05", parts)
        total, printed_parts = read_printed_cents(line)
        assert sum(printed_parts) == total, line
        assert total == exact_cents(parts.values()), line
        assert "$0.00" not in line, line
        other_line = status.make_other_line(parts)
        assert read_printed_cents(other_line)[0] == exact_cents(parts.values()), other_line


def test_a_line_with_hundreds_of_unknown_names_stays_short_and_adds_up():
    """Check the known jobs show, and the other 312 names make one "and N more" part."""
    rng = random.Random(7)
    letters = "abcdefghijklmnopqrstuvwxyz"
    parts = {f"job {first}{second}": round(rng.random(), 3) + 0.001
             for first in letters for second in letters[:12]}
    parts.update({"dream": 0.5, "rehearsal": 0.25})
    line = status.make_spend_line("label", parts)
    total, printed_parts = read_printed_cents(line)
    assert len(line) < 200
    assert sum(printed_parts) == total == exact_cents(parts.values())
    assert "job" not in line
    assert line.startswith("  label: $") and "(dream $0.50, rehearsal $0.25, and 312 more $" in line


def test_a_missing_ledger_means_no_spend_and_creates_nothing(tmp_path, waits):
    """Check a missing ledger reads as no spend, leaves no dream folder and waits for nothing."""
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines == ["Spend on model calls since 2026-11-30:",
                     "  nothing spent on these days",
                     "  this month (2026-12) so far: $0.00",
                     "  last month (2026-11): $0.00"]
    assert not (tmp_path / "dream").exists()
    assert waits == []


def test_a_window_with_no_spend_says_so_once(tmp_path):
    """Check a window with no spend gets one line, while the month totals still show."""
    write_amounts(tmp_path, {"2026-11-02": 1.5})
    lines = status.list_spend_lines(tmp_path, NOW, 3)
    assert lines.count("  nothing spent on these days") == 1
    assert "  last month (2026-11): $1.50" in lines


def test_a_broken_ledger_gives_one_line_and_the_rest_of_the_report_still_prints(tmp_path):
    """Check a ledger that isn't JSON gives one plain line and the report around it still prints."""
    write_ledger(tmp_path, '{"2026-12-05": 0.42')
    report = status.make_state_report(tmp_path, NOW)
    assert "  spend.json couldn't be read (JSONDecodeError), so no spend is shown." in report
    assert "Bonsai jobs at 2026-12-06 10:00" in report and "Open notices:" in report
    assert "this month" not in report


@pytest.mark.parametrize("value", ['"0.42"', "true", "false", "null", "[0.42]", "{}", "NaN",
                                   "Infinity", "-Infinity", "1e400", "9" * 400, "-0.01", "-1",
                                   "1000000.01", "1e9"])
def test_a_value_that_isnt_a_usable_amount_is_skipped_and_named(tmp_path, value):
    """Check one bad value is skipped and named, while the lines around it still show."""
    write_ledger(tmp_path, '{"2026-12-05": 0.1, "2026-12-06": ' + value + ', "2026-12-04": 0.2}')
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1:3] == ["  2026-12-04: $0.20 (dream $0.20)", "  2026-12-05: $0.10 (dream $0.10)"]
    assert not any(line.startswith("  2026-12-06:") for line in lines)
    assert "  this month (2026-12) so far: $0.30" in lines
    assert lines[-1] == "  skipped 1 line with no usable amount: 2026-12-06."


@pytest.mark.parametrize("value", ["0", "0.0", "1000000", "1000000.0"])
def test_the_ends_of_the_usable_range_are_counted(tmp_path, value):
    """Check zero and one million dollars are usable amounts, so nothing is skipped."""
    write_ledger(tmp_path, '{"2026-12-05": ' + value + "}")
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert not any("skipped" in line for line in lines)


def test_five_skipped_lines_are_all_named_and_more_end_with_a_count(tmp_path):
    """Check at most five skipped keys are named, then "and N more"."""
    write_amounts(tmp_path, {f"2026-12-0{number} profile": "x" for number in range(1, 6)})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == (
        "  skipped 5 lines with no usable amount: 2026-12-01 profile, 2026-12-02 profile, "
        "2026-12-03 profile, 2026-12-04 profile, 2026-12-05 profile.")
    write_amounts(tmp_path, {f"2026-12-0{number} profile": None for number in range(1, 8)})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == (
        "  skipped 7 lines with no usable amount: 2026-12-01 profile, 2026-12-02 profile, "
        "2026-12-03 profile, 2026-12-04 profile, 2026-12-05 profile, and 2 more.")


def test_a_skipped_key_is_named_only_as_a_real_date_or_a_date_and_a_known_job(tmp_path):
    """Check every other skipped key is counted in "and N more" and never printed."""
    write_amounts(tmp_path, {"2026-12-06 bad": None, "2026-12-08 profile\t": None,
                             "2026-12-07": None, "notes": "x", "2026-12-05 Bad": -1,
                             "2026-02-30": 1e9, "2026-12-05 x\x1b": None})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == (
        "  skipped 7 lines with no usable amount: 2026-12-08 profile, 2026-12-07, and 5 more.")


def test_a_skipped_line_with_nothing_printable_only_counts(tmp_path):
    """Check a skipped line whose keys can't be printed says how many, with no names."""
    write_amounts(tmp_path, {"notes": None, "Notes": -1})
    assert status.list_spend_lines(tmp_path, NOW, 7)[-1] == (
        "  skipped 2 lines with no usable amount.")


def test_the_skipped_line_comes_last_after_the_other_lines(tmp_path):
    """Check the skipped line ends the section, after the line for keys with no date."""
    write_amounts(tmp_path, {"notes": 0.05, "2026-12-05": -1})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[-2:] == ["  other lines: $0.05 (1 line)",
                          "  skipped 1 line with no usable amount: 2026-12-05."]


@pytest.mark.parametrize("text", ["[0.42]", '"0.42"', "", "\udcff"])
def test_a_ledger_that_isnt_a_map_gives_one_line(tmp_path, text):
    """Check an empty ledger, one that isn't a map, or one that isn't UTF-8 gives one line."""
    path = write_ledger(tmp_path, "")
    path.write_bytes(text.encode("utf-8", errors="surrogateescape"))
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert len(lines) == 2 and "couldn't be read" in lines[1]


def test_a_ledger_that_is_a_folder_gives_one_line(tmp_path, waits):
    """Check a spend.json that can't be opened as a file gives one line instead of raising.

    Windows raises PermissionError for a folder, so there the one retry waits 0.2 seconds first.
    """
    (tmp_path / "dream" / "spend.json").mkdir(parents=True)
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert len(lines) == 2 and "couldn't be read" in lines[1]
    assert waits in ([], [0.2])


@pytest.mark.parametrize("error", [OSError("the disk went away"),
                                   json.JSONDecodeError("broken", "{", 1),
                                   UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte")])
def test_a_read_that_fails_for_another_reason_is_read_once_and_never_waits(
        tmp_path, monkeypatch, waits, error):
    """Check an OSError that isn't PermissionError, or a ledger that isn't JSON, gets no retry."""
    reads = []

    def fail_every_read(path, default):
        """Count the read and raise the error."""
        reads.append(path)
        raise error

    monkeypatch.setattr(guards, "load_json", fail_every_read)
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    kind = type(error).__name__
    assert lines[1] == f"  spend.json couldn't be read ({kind}), so no spend is shown."
    assert len(reads) == 1
    assert waits == []


def test_a_ledger_that_isnt_json_is_read_once_and_never_waits(tmp_path, monkeypatch, waits):
    """Check a real ledger with broken JSON gets one read and no wait."""
    write_ledger(tmp_path, '{"2026-12-05": 0.42')
    real_load_json = guards.load_json
    reads = []

    def count_the_read(path, default):
        """Count the read and read the file as usual."""
        reads.append(path)
        return real_load_json(path, default)

    monkeypatch.setattr(guards, "load_json", count_the_read)
    status.list_spend_lines(tmp_path, NOW, 7)
    assert len(reads) == 1
    assert waits == []


def test_a_ledger_that_starts_with_a_byte_order_mark_isnt_read(tmp_path):
    """Check a ledger that starts with a UTF-8 BOM gives the usual one line, as it does today.

    The ledger is read as plain UTF-8, so json.loads meets the BOM character and raises
    JSONDecodeError. The writer in dream/guards.py can't read such a file either, so the
    report doesn't try to.
    """
    write_ledger(tmp_path, "").write_bytes(b"\xef\xbb\xbf" + b'{"2026-12-05": 0.42}')
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1] == "  spend.json couldn't be read (JSONDecodeError), so no spend is shown."
    assert len(lines) == 2


def test_a_refused_read_is_tried_once_more_after_a_short_wait(tmp_path, monkeypatch, waits):
    """Check a first read refused with PermissionError, as os.replace can cause, is retried."""
    write_amounts(tmp_path, {"2026-12-05": 0.42})
    real_load_json = guards.load_json
    reads = []

    def refuse_the_first_read(path, default):
        """Raise PermissionError on the first read and read the file as usual after that."""
        reads.append(path)
        if len(reads) == 1:
            raise PermissionError("the writer holds the file")
        return real_load_json(path, default)

    monkeypatch.setattr(guards, "load_json", refuse_the_first_read)
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert "  2026-12-05: $0.42 (dream $0.42)" in lines
    assert len(reads) == 2
    assert waits == [0.2]


def test_a_second_refused_read_gives_the_usual_line(tmp_path, monkeypatch, waits):
    """Check two PermissionErrors in a row give the one "couldn't be read" line, after one wait."""
    write_amounts(tmp_path, {"2026-12-05": 0.42})
    reads = []

    def always_refuse(path, default):
        """Raise PermissionError on every read."""
        reads.append(path)
        raise PermissionError("the writer holds the file")

    monkeypatch.setattr(guards, "load_json", always_refuse)
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1] == "  spend.json couldn't be read (PermissionError), so no spend is shown."
    assert len(lines) == 2 and len(reads) == 2
    assert waits == [0.2]


def test_the_report_only_reads_the_ledger(tmp_path, monkeypatch):
    """Check the report leaves the state folder as it was and never takes the ledger lock."""
    path = write_ledger(tmp_path, '{"2026-12-05":   0.42}')
    before = path.read_bytes()
    state_before = list_state(tmp_path)

    def refuse_the_lock(*_):
        """Fail the test when anything takes the ledger lock."""
        raise AssertionError("the status report took the ledger lock")

    monkeypatch.setattr(guards, "_ledger_lock", refuse_the_lock)
    status.make_state_report(tmp_path, NOW)
    assert path.read_bytes() == before
    assert list_state(tmp_path) == state_before
    dream_folder = sorted(file_or_folder.name for file_or_folder in path.parent.iterdir())
    assert dream_folder == ["spend.json"]


LETTERS_AND_DIGITS = string.ascii_letters + string.digits
SECRET_ALPHABET = LETTERS_AND_DIGITS + "_-"
# Every character the fixed text of the Spend section uses, and nothing else.
ALLOWED_CHARACTERS = set(LETTERS_AND_DIGITS + " $.,:()-")
# Keys that are plain lowercase words, which a ledger word filter would let through.
PLAIN_PHRASES = ["2026-12-06 correct horse bat", "abcdefghij", "2026-12-05 abcd",
                 "2026-12-05 efgh", "2026-12-05 ijkl", "correct horse battery", "weekly check",
                 "2026-12-05 weekly check", "2026-12-05 abcdefghij"]
# The words the code itself can print: its fixed text and the four known jobs.
FIXED_TEXT = ["Spend on model calls since", "this month so far", "last month",
              "nothing spent on these days", "other lines", "line", "under", "and more",
              "skipped with no usable amount", *status.SPEND_JOBS]
ALLOWED_WORDS = set(re.findall(r"[A-Za-z]+", " ".join(FIXED_TEXT)))
BASE64_CLASSES = ["MNO", "DTjz", "AEIMQUYcgk", "wxyz012345"]


def random_text(rng: random.Random, alphabet: str, count: int) -> str:
    """Return count random characters from the alphabet."""
    return "".join(rng.choice(alphabet) for _ in range(count))


def make_secret_samples(rng: random.Random) -> list[str]:
    """Return one made-up secret for each shape in common/scrub.py's SHAPES."""
    bot_user = "".join(rng.choice(letters) for _ in range(5) for letters in BASE64_CLASSES)
    hexes = "0123456789abcdef"
    return [
        "ak-" + random_text(rng, LETTERS_AND_DIGITS, 22),
        "as-" + random_text(rng, LETTERS_AND_DIGITS, 22),
        "hf_" + random_text(rng, LETTERS_AND_DIGITS, 22),
        "sk-ant-" + random_text(rng, SECRET_ALPHABET, 22),
        "sk-tinyfish-" + random_text(rng, SECRET_ALPHABET, 18),
        "tf_" + random_text(rng, SECRET_ALPHABET, 18),
        "sk-" + random_text(rng, LETTERS_AND_DIGITS, 22),
        "tvly-" + random_text(rng, SECRET_ALPHABET, 18),
        "https://discord.com/api/webhooks/123456789/" + random_text(rng, SECRET_ALPHABET, 20),
        bot_user + "." + random_text(rng, SECRET_ALPHABET, 6) + "."
        + random_text(rng, SECRET_ALPHABET, 30),
        "ghp_" + random_text(rng, LETTERS_AND_DIGITS, 32),
        "github_pat_" + random_text(rng, LETTERS_AND_DIGITS + "_", 42),
        "eyJ" + random_text(rng, SECRET_ALPHABET, 12) + "." + random_text(rng, SECRET_ALPHABET, 2)
        + "." + random_text(rng, SECRET_ALPHABET, 10) + "." + random_text(rng, SECRET_ALPHABET, 12)
        + "." + random_text(rng, SECRET_ALPHABET, 10),
        "eyJ" + random_text(rng, SECRET_ALPHABET, 12) + ".eyJ"
        + random_text(rng, SECRET_ALPHABET, 12)
        + "." + random_text(rng, SECRET_ALPHABET, 12),
        "AKIA" + random_text(rng, string.ascii_uppercase + string.digits, 16),
        "AIza" + random_text(rng, SECRET_ALPHABET, 35),
        "exa_api_key=" + "-".join(random_text(rng, hexes, size) for size in (8, 4, 4, 4, 12)),
    ]


def make_noise(rng: random.Random) -> str:
    """Return a few made-up characters: any code point to 0x2FFFF, ANSI codes and surrogates."""
    pieces = []
    for _ in range(rng.randint(0, 4)):
        kind = rng.random()
        if kind < 0.15:
            pieces.append("\x1b[31m")
        elif kind < 0.25:
            pieces.append(chr(rng.randint(0xD800, 0xDFFF)))
        elif kind < 0.4:
            pieces.append(chr(rng.choice([0x1F600, 0x200B, 0xE9, 0x20AC, 0x0A, 0x0D, 0x09])))
        else:
            pieces.append(chr(rng.randint(0, 0x2FFFF)))
    return "".join(pieces)


def make_hostile_key(rng: random.Random, secrets: list[str]) -> str:
    """Return a made-up ledger key: noise, or a secret with noise before, after and inside."""
    if rng.random() < 0.3:
        key = make_noise(rng) + random_text(rng, string.ascii_lowercase + " -", rng.randint(0, 25))
    else:
        secret = rng.choice(secrets)
        place = rng.randint(0, len(secret))
        key = make_noise(rng) + secret[:place] + make_noise(rng) + secret[place:] + make_noise(rng)
    lead = rng.choice(["", "", "2026-12-05 ", "2026-12-05", "2026-12-04 "])
    return lead + key


def make_hostile_ledger(rng: random.Random, secrets: list[str]) -> dict:
    """Return a made-up ledger of hostile keys and plain phrases, with amounts, some of them bad."""
    ledger = {}
    for _ in range(rng.randint(1, 12)):
        key = make_hostile_key(rng, secrets) if rng.random() < 0.7 else rng.choice(PLAIN_PHRASES)
        ledger[key] = rng.choice([round(rng.random() * 5, 3), round(rng.random() * 5, 3), 0.004,
                                  None, "x", -1, 1e9, True])
    return ledger


def test_no_word_from_the_ledger_ever_reaches_the_report(tmp_path, monkeypatch):
    """Check hostile keys, from a fixed seed, leave only the code's own words in the section."""
    rng = random.Random(20261207)
    secrets = make_secret_samples(rng)
    for sample in secrets:
        assert any(pattern.search(sample) for _, pattern in scrub.SHAPES), sample
    for _ in range(3000):
        ledger = make_hostile_ledger(rng, secrets)
        monkeypatch.setattr(status, "load_ledger", lambda state, ledger=ledger: ledger)
        lines = status.list_spend_lines(tmp_path, NOW, 7)
        section = "\n".join(lines)
        assert set("".join(lines)) <= ALLOWED_CHARACTERS, lines
        assert set(re.findall(r"[A-Za-z]+", section)) <= ALLOWED_WORDS, lines
        assert scrub.scrub_text(section) == section
        only_secret_characters = re.sub(r"[^A-Za-z0-9_-]", "", section)
        for shape_name, pattern in scrub.SHAPES:
            assert not pattern.search(section), (shape_name, lines)
            assert not pattern.search(only_secret_characters), (shape_name, lines)
        secrets = make_secret_samples(rng)


def test_a_phrase_spelled_across_several_names_never_shows(tmp_path):
    """Check plain lowercase words, alone or split over several keys, are counted, not printed."""
    write_amounts(tmp_path, {"2026-12-06 correct horse bat": 0.1, "2026-12-06 correct": 0.1,
                             "2026-12-06 horse": 0.1, "2026-12-06 bat": 0.1,
                             "abcdefghij": 0.05, "correct horse battery": 0.05})
    lines = status.list_spend_lines(tmp_path, NOW, 7)
    assert lines[1] == "  2026-12-06: $0.40 (and 4 more $0.40)"
    assert lines[-1] == "  other lines: $0.10 (2 lines)"
    assert not any(word in "".join(lines) for word in ("correct", "horse", "bat", "abcdefghij"))


def test_capture_status_prints_hostile_keys_on_an_ascii_console(tmp_path, monkeypatch):
    """Check print_job_report prints a surrogate, an emoji and an accent to ASCII stdout."""
    write_amounts(tmp_path, {"café \U0001f600 \ud800": 0.5, "\x1b[31mred": 0.25,
                             "2026-12-05 €" + "sk-ant-api03-" + "xQ" * 20: 0.1})
    raw_bytes = io.BytesIO()
    console = io.TextIOWrapper(raw_bytes, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", console)
    capture.__main__.print_job_report(tmp_path)
    console.flush()
    printed = raw_bytes.getvalue().decode("ascii")
    assert "job report unavailable" not in printed
    assert "Spend on model calls since " in printed
    assert "  other lines: $0.75 (2 lines)" in printed
    assert "xQxQ" not in printed


def test_the_command_prints_the_spend_between_the_jobs_and_the_notices(tmp_path, capsys):
    """Check python -m night.status prints the Spend section after the jobs and before notices."""
    write_amounts(tmp_path, {"2026-12-05": 0.42})
    assert status.main(["--state", str(tmp_path)], clock=lambda: NOW) == 0
    report = capsys.readouterr().out
    missed = report.index("Missed windows since")
    spend = report.index("Spend on model calls since 2026-11-30:")
    assert missed < spend < report.index("Open notices:")
    assert "  2026-12-05: $0.42 (dream $0.42)" in report


def test_capture_status_still_prints_the_report_with_its_spend(tmp_path, capsys):
    """Check the job report that capture status prints includes the Spend section.

    print_job_report reads the real clock, so this checks only text that holds on any date.
    """
    capture.__main__.print_job_report(tmp_path)
    printed = capsys.readouterr().out
    assert "Bonsai jobs at " in printed and "Open notices:" in printed
    assert "Spend on model calls since " in printed
    assert "  nothing spent on these days" in printed


def test_night_status_doesnt_import_the_daily_update():
    """Check importing night.status leaves night.daily_update, and its many modules, unloaded."""
    code = "import sys, night.status; print('night.daily_update' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                          text=True, check=True)
    assert done.stdout.strip() == "False"
