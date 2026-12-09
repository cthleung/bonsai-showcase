"""Check a visit's key: the account, the profile, the visit time and Chrome's own visit id."""
from __future__ import annotations

import re
import shutil
import sqlite3
from contextlib import closing

from ingest.pointers import fingerprint
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time, write_history
from tests.ingest.chrome_history.load_scene import Options, visit_key

MOMENT = chrome_time("2026-12-01 10:00:00")
LINK_A = "https://a.example.test/page"
LINK_B = "https://b.example.test/page"
LINK_C = "https://c.example.test/page"
KEY_SHAPE = re.compile(r"[a-z0-9-]+/[^/]+/[0-9]+/[0-9]+")


def read_pairs(loading) -> list[tuple[str, str]]:
    """Return every stored visit as its key and its link, in key order."""
    return [(row["item_key"], row["opener"]) for row in loading.read_items()]


def read_ids(path) -> list[tuple[int, int]]:
    """Return the id and time of every visit in a History file, by id."""
    with closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as database:
        return database.execute("SELECT id, visit_time FROM visits ORDER BY id").fetchall()


def test_the_copy_job_keeps_every_visit_id_as_chrome_wrote_it(scene):
    """Check ids with gaps and big numbers come out of the real copy step unchanged."""
    visits = [MadeVisit(MOMENT + number, f"https://e.test/{number}", visit_id=found)
              for number, found in enumerate((5, 9, 10, 1_000, 123_456_789))]
    write_history(scene.history, visits)
    before = read_ids(scene.history)
    assert scene.copy() == "copied"
    assert read_ids(scene.plan.final_path) == before == [
        (5, MOMENT), (9, MOMENT + 1), (10, MOMENT + 2), (1_000, MOMENT + 3),
        (123_456_789, MOMENT + 4)]


def test_a_key_is_the_account_the_profile_the_time_and_the_visit_id(loading):
    """Check nothing but two integers follows the profile, and a link or title is nowhere in it."""
    loading.add_copy("2026-12-01", [
        MadeVisit(MOMENT, "https://x.example.test/reset?token=" + "Q" * 24, "A title"),
        MadeVisit(MOMENT, "https://y.example.test/verify?code=482913", "Another", visit_id=7)])
    loading.load()
    keys = [key for key, _ in read_pairs(loading)]
    assert keys == [visit_key(MOMENT, 1), visit_key(MOMENT, 7)]
    assert all(KEY_SHAPE.fullmatch(key) for key in keys)


def test_a_redacted_code_cannot_be_worked_out_from_the_stored_keys(loading):
    """Check a search over every six-digit code finds none of them in a key or its parts."""
    loading.add_copy("2026-12-01", [
        MadeVisit(MOMENT, "https://bank.example.test/verify?code=482913"),
        MadeVisit(MOMENT, "https://bank.example.test/home")])
    loading.load()
    parts = {part for key, _ in read_pairs(loading) for part in key.split("/")}
    found = [number for number in range(1_000_000)
             if fingerprint(f"https://bank.example.test/verify?code={number:06d}") in parts]
    assert found == []


def test_one_id_with_two_times_is_two_visits(loading):
    """Check a reused id always comes with another time, so the pair stays unique."""
    loading.add_copy("2026-12-01", [MadeVisit(MOMENT, LINK_A, visit_id=3)])
    loading.load()
    loading.add_copy("2026-12-02", [MadeVisit(MOMENT + 5_000_000, LINK_B, visit_id=3)])
    result = loading.load()
    assert result.report.items_added == 1 and loading.count_rows("items") == 2


def test_a_pair_that_shares_a_time_turns_up_whole_and_then_alone_and_is_stored_once(loading):
    """Check visit one alone, then with visit two, then two alone, then one alone, is two items."""
    one = MadeVisit(MOMENT, LINK_A, visit_id=1)
    two = MadeVisit(MOMENT, LINK_B, visit_id=2)
    loading.add_copy("2026-12-01", [one])
    loading.load()
    loading.add_copy("2026-12-02", [one, two])
    loading.load()
    loading.add_copy("2026-12-03", [two])
    loading.add_copy("2026-12-04", [one])
    loading.load()
    assert read_pairs(loading) == [(visit_key(MOMENT, 1), LINK_A), (visit_key(MOMENT, 2), LINK_B)]


def test_a_visit_that_turns_up_alone_in_a_later_copy_with_an_old_time_is_stored(loading):
    """Check a visit with the time of a stored one is added, when no copy holds both."""
    loading.add_copy("2026-12-01", [MadeVisit(MOMENT, LINK_A, visit_id=1)])
    loading.load()
    loading.add_copy("2026-12-05", [MadeVisit(MOMENT, LINK_B, guid="other-device", visit_id=2)])
    loading.load()
    assert read_pairs(loading) == [(visit_key(MOMENT, 1), LINK_A), (visit_key(MOMENT, 2), LINK_B)]


def test_the_same_late_visit_with_both_copies_waiting_in_one_run_is_stored(loading):
    """Check the same two copies as the test above, read in a single run, give the same items."""
    loading.add_copy("2026-12-01", [MadeVisit(MOMENT, LINK_A, visit_id=1)])
    loading.add_copy("2026-12-05", [MadeVisit(MOMENT, LINK_B, visit_id=2)])
    loading.load()
    assert read_pairs(loading) == [(visit_key(MOMENT, 1), LINK_A), (visit_key(MOMENT, 2), LINK_B)]


def test_two_links_with_one_scrubbed_form_and_one_time_are_two_visits(loading):
    """Check two reset links that differ only in a token the scrub replaces are two visits."""
    token_a = "https://x.example.test/reset?token=AAAAAAAAAAAAAAAAAAAA"
    token_b = "https://x.example.test/reset?token=BBBBBBBBBBBBBBBBBBBB"
    loading.add_copy("2026-12-01", [MadeVisit(MOMENT, token_a, visit_id=1)])
    loading.load()
    loading.add_copy("2026-12-02", [MadeVisit(MOMENT, token_a, visit_id=1),
                                    MadeVisit(MOMENT, token_b, visit_id=2)])
    loading.load()
    assert [key for key, _ in read_pairs(loading)] == [visit_key(MOMENT, 1), visit_key(MOMENT, 2)]


def test_three_visits_that_share_a_time_are_stored_once_each_however_they_come_back(loading):
    """Check three visits together, then the third alone, then the first two, stay three items."""
    trio = [MadeVisit(MOMENT, link, visit_id=number)
            for number, link in enumerate((LINK_A, LINK_B, LINK_C), start=1)]
    loading.add_copy("2026-12-01", trio)
    loading.load()
    loading.add_copy("2026-12-02", [trio[2]])
    loading.add_copy("2026-12-03", trio[:2])
    result = loading.load()
    assert result.report.items_added == 0 and loading.count_rows("items") == 3


def test_a_renamed_profile_folder_stores_every_visit_again_under_its_new_name(loading):
    """Check a new folder name is a new key prefix, so every old visit is stored under it again."""
    visits = [MadeVisit(MOMENT, LINK_A, visit_id=1), MadeVisit(MOMENT + 1, LINK_B, visit_id=2)]
    loading.add_copy("2026-12-01", visits, profile="Default")
    loading.load()
    newer = [*visits, MadeVisit(MOMENT + 2, LINK_C, visit_id=3)]
    loading.add_copy("2026-12-02", newer, profile="Profile 1")
    loading.load()
    assert [key.split("/")[1] for key, _ in read_pairs(loading)] == [
        "Default", "Default", "Profile 1", "Profile 1", "Profile 1"]


def test_a_dry_run_and_a_real_run_agree_on_a_pair_that_shares_a_time(loading):
    """Check one visit, then it again with a twin, gives a dry run and a real run the same lines."""
    loading.add_copy("2026-12-01", [MadeVisit(MOMENT, LINK_A, visit_id=1)])
    loading.add_copy("2026-12-02", [MadeVisit(MOMENT, LINK_A, visit_id=1),
                                    MadeVisit(MOMENT, LINK_B, visit_id=2)])
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    assert (dry.report.items_added, real.report.items_added) == (2, 2)
    assert [line.replace("would be ", "") for line in dry.lines] == real.lines


def test_the_same_bytes_under_two_day_names_are_read_once(loading):
    """Check a copy that was duplicated under another day's name is never read twice."""
    visits = [MadeVisit(MOMENT, LINK_A), MadeVisit(MOMENT + 1, LINK_B)]
    path = loading.add_copy("2026-12-01", visits)
    shutil.copyfile(path, path.with_name("2026-12-02.sqlite"))
    result = loading.load()
    assert result.report.items_added == 2 and loading.count_rows("imports") == 1
