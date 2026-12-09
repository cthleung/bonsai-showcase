"""Check odd things in the snapshots folder and in a copy that the other load tests don't reach."""
from __future__ import annotations

from ingest.catalog import Catalog
from tests.ingest.chrome_history.conftest import make_link
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time, write_history
from tests.ingest.chrome_history.load_scene import SOURCE, Options, visit_key
from tests.ingest.chrome_history.test_load_hostile import change_copy
from tests.ingest.chrome_history.test_load_snapshots import make_days

TIME = chrome_time("2026-12-01 03:30:00")


def test_a_scheme_in_capitals_is_named_like_the_same_scheme_in_lower_case(loading):
    """Check `FILE:` and `Chrome:` are counted as the file and chrome links they are."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME, "FILE:///x"),
                                    MadeVisit(TIME + 1, "Chrome://settings/")])
    result = loading.load()
    assert result.lines[2] == "skipped by reason: chrome link 1, file link 1"


def test_a_search_term_with_a_link_that_has_a_kept_value_is_counted(loading):
    """Check key_shaped_left covers the search term as well as the link and the title."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME, term="see https://example.test/?code=java")])
    assert loading.load().report.key_shaped_left == 1


def test_two_rows_with_one_time_and_one_link_are_two_visits_and_each_keeps_its_length(loading):
    """Check a repeated row is a visit of its own, so its length is stored on the first load."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME), MadeVisit(TIME, duration=9_000_000)])
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    assert (dry.report.items_added, dry.report.items_updated) == (2, 0)
    assert (real.report.items_added, real.report.items_updated) == (2, 0)
    assert "visit_seconds" not in loading.read_extra(visit_key(TIME, 1))
    assert loading.read_extra(visit_key(TIME, 2))["visit_seconds"] == 9


def test_a_visit_added_in_this_run_is_not_looked_up_again_by_a_later_copy(loading, monkeypatch):
    """Check a second copy with one new visit adds one lookup, and none for the 10 it shares."""
    calls = []
    real_look_up = Catalog.look_up
    monkeypatch.setattr(Catalog, "look_up", lambda self, source, key: (
        calls.append(key), real_look_up(self, source, key))[1])
    loading.add_copy("2026-12-01", [MadeVisit(TIME + number, f"https://e.test/{number}",
                                              duration=2_000_000) for number in range(10)])
    loading.add_copy("2026-12-02", [MadeVisit(TIME + number, f"https://e.test/{number}",
                                              duration=2_000_000) for number in range(11)])
    loading.load()
    assert len(calls) == 11


def test_a_dot_folder_a_link_and_a_stray_sqlite_file_are_never_read(loading, tmp_path):
    """Check hidden folders, a link to a folder elsewhere and a file with no date are left alone."""
    loading.add_copy("2026-12-01", make_days(0, 1))
    loading.add_copy("2026-12-01", make_days(10, 12), account=".hidden-account")
    loading.add_copy("2026-12-01", make_days(20, 22), profile=".hidden-profile")
    stray = write_history(loading.settings.snapshots_dir(SOURCE) / "test-pc" / "Default"
                          / "old copy.sqlite", make_days(30, 32))
    elsewhere = tmp_path / "elsewhere"
    write_history(elsewhere / "Default" / "2026-12-01.sqlite", make_days(40, 42))
    make_link(loading.settings.snapshots_dir(SOURCE) / "linked-account", elsewhere)
    result = loading.load()
    assert stray.exists() and result.report.items_added == 2


def test_a_dated_file_that_is_a_link_to_a_file_elsewhere_is_never_read(loading, tmp_path):
    """Check a link standing where a dated copy should be isn't followed out of the folder."""
    path = loading.add_copy("2026-12-01", make_days(0, 1))
    elsewhere = write_history(tmp_path / "elsewhere" / "2026-12-02.sqlite", make_days(40, 42))
    make_link(path.with_name("2026-12-02.sqlite"), elsewhere, is_folder=False)
    result = loading.load()
    assert result.report.items_added == 2
    assert "1 copies waiting" in result.lines[0]


def test_a_copy_that_passes_the_table_check_but_fails_quick_check_is_not_read(loading):
    """Check a damaged page in the middle of a copy makes it a damaged copy, with nothing read."""
    path = loading.add_copy("2026-12-01", [MadeVisit(TIME + number, f"https://e.test/{number}",
                                                     "T" * 40) for number in range(3_000)])
    size = path.stat().st_size
    with path.open("r+b") as handle:
        handle.seek(size // 2 // 4096 * 4096)
        handle.write(bytes(range(256)) * 16)
    result = loading.load()
    assert result.report.items_added == 0
    assert "1 that couldn't be read" in result.lines[0]


def test_an_optional_table_with_the_wrong_columns_is_left_out_and_the_rest_is_read(loading):
    """Check a context_annotations table with no foreground column doesn't stop the copy."""
    path = loading.add_copy("2026-12-01", [MadeVisit(TIME, duration=5_000_000, term="cats")])
    change_copy(path, "DROP TABLE context_annotations",
                "CREATE TABLE context_annotations (visit_id INTEGER PRIMARY KEY)",
                "DROP TABLE keyword_search_terms",
                "CREATE TABLE keyword_search_terms (url_id INTEGER, other TEXT)",
                "DROP TABLE visit_source", "CREATE TABLE visit_source (id INTEGER, other INTEGER)")
    result = loading.load()
    extra = loading.read_extra(visit_key(TIME))
    assert result.report.items_added == 1
    assert extra["visit_seconds"] == 5 and "search_term" not in extra
