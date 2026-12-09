"""Check how the Takeout reader lists exports: grouped parts, and what it leaves out by kind."""
from __future__ import annotations

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import AN_HOUR, list_folder, set_age, write_export, write_zip

A_FILE = {"Takeout/Chrome/History.json": "[1]"}
THREE_PARTS = [{"Takeout/a.json": "[1]"}, {"Takeout/b.json": "[2]"}, {"Takeout/c.json": "[3]"}]
TWO_PARTS = THREE_PARTS[:2]


def test_a_single_zip_is_one_export_of_one_part(tmp_path):
    """Check that one Google-named zip lists as an export whose only part is that zip."""
    path = write_zip(tmp_path / "takeout-20261205T101500Z-001.zip", A_FILE)
    listing = list_folder(tmp_path)
    assert listing.exports == (takeout.Export("takeout-20261205T101500Z", (path,)),)
    assert listing.skipped == ()


@pytest.mark.parametrize("name", ["takeout-20261205T101500Z", "takeout-20261205T101500Z-1"])
def test_numbered_parts_become_one_export_in_part_order(tmp_path, name):
    """Check the grouping for the old name and for the form with a batch number in it."""
    paths = write_export(tmp_path, name, THREE_PARTS)
    listing = list_folder(tmp_path)
    assert [(export.name, export.parts) for export in listing.exports] == [(name, tuple(paths))]


def test_two_batches_are_two_exports_and_a_renamed_zip_is_one_of_one_part(tmp_path):
    """Check that the batch number keeps exports apart, and a renamed zip still reads."""
    first = write_export(tmp_path, "takeout-20261205T101500Z-1", TWO_PARTS)
    second = write_export(tmp_path, "takeout-20261205T101500Z-2", TWO_PARTS)
    renamed = write_zip(tmp_path / "my own backup.ZIP", A_FILE)
    found = {export.name: export.parts for export in list_folder(tmp_path).exports}
    assert found == {"takeout-20261205T101500Z-1": tuple(first),
                     "takeout-20261205T101500Z-2": tuple(second), "my own backup": (renamed,)}


def test_a_folder_that_is_not_there_or_has_other_files_lists_nothing(tmp_path):
    """Check that no folder and a folder of non-zips both mean no exports and nothing skipped."""
    assert list_folder(tmp_path / "nowhere") == takeout.Listing((), ())
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    assert list_folder(tmp_path) == takeout.Listing((), ())


@pytest.mark.parametrize("neighbour", ["takeout-X-001.zip.crdownload", "takeout-X-001.zip.part",
                                       "takeout-X-003.zip.part", "takeout-X-002.crdownload"])
def test_a_marker_that_changed_a_moment_ago_leaves_the_export_out(tmp_path, neighbour):
    """Check a marker beside a part, one for a part not here yet, and one with no `.zip`."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    marker = tmp_path / neighbour
    marker.write_bytes(b"partial")
    set_age(marker, 30.0)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)


def test_a_zip_that_changed_a_moment_ago_leaves_the_export_out(tmp_path):
    """Check a fresh change to a part, with no marker beside it."""
    parts = write_export(tmp_path, "takeout-X", TWO_PARTS)
    set_age(parts[1], 30.0)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)


@pytest.mark.parametrize("neighbour", ["takeout-X-001.zip.crdownload", "takeout-X-002.zip.part",
                                       "takeout-X-003.zip.crdownload", "takeout-X-002.crdownload"])
def test_a_quiet_marker_for_one_of_the_exports_own_parts_is_a_stale_download_and_holds_it(
        tmp_path, neighbour):
    """Check that a marker quiet for the settle time is named stale, and the export stays out."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    write_export(tmp_path, "takeout-Y", TWO_PARTS)
    marker = tmp_path / neighbour
    marker.write_bytes(b"partial")
    set_age(marker, takeout.SETTLE_SECONDS)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-Y"]
    assert listing.skipped == (takeout.Skipped(takeout.STALE_DOWNLOAD, "takeout-X"),)


def test_a_marker_that_changed_a_moment_ago_beats_a_quiet_one_in_the_same_export(tmp_path):
    """Check that in progress wins over stale when one export has both kinds of marker."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    quiet = tmp_path / "takeout-X-001.zip.part"
    busy = tmp_path / "takeout-X-002.zip.part"
    for marker, age in ((quiet, AN_HOUR), (busy, takeout.SETTLE_SECONDS - 1)):
        marker.write_bytes(b"partial")
        set_age(marker, age)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)


def test_a_quiet_marker_beside_a_zip_that_is_still_changing_is_in_progress(tmp_path):
    """Check that a zip changed a moment ago makes the export in progress, marker or no marker."""
    parts = write_export(tmp_path, "takeout-X", TWO_PARTS)
    set_age(parts[1], 30.0)
    marker = tmp_path / "takeout-X-003.zip.part"
    marker.write_bytes(b"partial")
    set_age(marker, AN_HOUR)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)


@pytest.mark.parametrize("ages", [(30.0, AN_HOUR), (AN_HOUR, 30.0)])
def test_one_recent_marker_among_quiet_ones_for_a_part_makes_it_in_progress(tmp_path, ages):
    """Check that two markers for one part count as recent when either of them is."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    for name, age in zip(("takeout-X-003.zip.crdownload", "takeout-X-003.zip.part"), ages):
        marker = tmp_path / name
        marker.write_bytes(b"partial")
        set_age(marker, age)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)


def test_an_unrelated_download_still_changing_holds_every_export_back(tmp_path):
    """Check that a movie still being written into the folder holds the exports, then lets go."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    movie = tmp_path / "movie.mkv.part"
    movie.write_bytes(b"partial")
    set_age(movie, 5.0)
    assert list_folder(tmp_path).exports == ()
    set_age(movie, takeout.SETTLE_SECONDS)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-X"]
    assert listing.skipped == (takeout.Skipped(takeout.STALE_DOWNLOAD, "movie.mkv"),)


@pytest.mark.parametrize(("age", "listed"), [(takeout.SETTLE_SECONDS - 1, False),
                                             (takeout.SETTLE_SECONDS, True)])
def test_a_zip_counts_as_settled_once_two_minutes_have_passed(tmp_path, age, listed):
    """Check the edge of the two-minute rule, using the clock the caller gives."""
    write_zip(tmp_path / "a.zip", A_FILE, age=age)
    assert bool(list_folder(tmp_path).exports) is listed


def test_an_old_marker_with_no_zip_name_is_reported_and_leaves_other_exports_alone(tmp_path):
    """Check that a cancelled `Unconfirmed` download is named as stale and holds nothing back."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    marker = tmp_path / "Unconfirmed 123.crdownload"
    marker.write_bytes(b"partial")
    set_age(marker, AN_HOUR)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-X"]
    assert listing.skipped == (takeout.Skipped(takeout.STALE_DOWNLOAD, "Unconfirmed 123"),)


def test_a_fresh_marker_with_no_zip_name_holds_back_every_export(tmp_path):
    """Check that a download still changing, tied to no export, leaves every export out."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    write_zip(tmp_path / "my backup.zip", A_FILE)
    marker = tmp_path / "Unconfirmed 123.crdownload"
    marker.write_bytes(b"partial")
    set_age(marker, takeout.SETTLE_SECONDS - 1)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.IN_PROGRESS, "my backup"),
                               takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),
                               takeout.Skipped(takeout.IN_PROGRESS, "Unconfirmed 123"))


@pytest.mark.parametrize(("age", "held"), [(takeout.SETTLE_SECONDS - 1, True),
                                           (takeout.SETTLE_SECONDS, False)])
def test_a_marker_with_no_zip_holds_exports_back_only_while_it_keeps_changing(
        tmp_path, age, held):
    """Check the edge: the same two-minute rule that settles a zip settles a marker."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    marker = tmp_path / "takeout-Z-001.zip.crdownload"
    marker.write_bytes(b"partial")
    set_age(marker, age)
    assert (list_folder(tmp_path).exports == ()) is held


@pytest.mark.parametrize("content", [b"this is not a zip", b"PK\x03\x04 cut off after its header"])
def test_a_zip_that_cannot_be_opened_is_reported_as_damaged(tmp_path, content):
    """Check a file that isn't a zip and a zip cut short, each reported once by kind."""
    parts = write_export(tmp_path, "takeout-X", TWO_PARTS)
    parts[1].write_bytes(content)
    set_age(parts[1], AN_HOUR)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)


def test_a_gap_in_the_part_numbers_is_reported_and_the_whole_export_is_left_out(tmp_path):
    """Check that parts 1 and 3 without 2 make no export, while a complete one beside it does."""
    write_zip(tmp_path / "takeout-X-001.zip", A_FILE)
    write_zip(tmp_path / "takeout-X-003.zip", A_FILE)
    write_export(tmp_path, "takeout-Y", TWO_PARTS)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-Y"]
    assert listing.skipped == (takeout.Skipped(takeout.PART_GAP, "takeout-X"),)


def test_a_tgz_export_is_reported_as_not_a_zip(tmp_path):
    """Check that a .tgz and a .tar.gz are named by kind, since only zips are read."""
    (tmp_path / "takeout-X.tgz").write_bytes(b"x")
    (tmp_path / "takeout-Y.tar.gz").write_bytes(b"x")
    kinds = [(skip.kind, skip.name) for skip in list_folder(tmp_path).skipped]
    assert kinds == [(takeout.NOT_A_ZIP, "takeout-X.tgz"), (takeout.NOT_A_ZIP, "takeout-Y.tar.gz")]


def test_listing_the_same_folder_twice_gives_the_same_answer(tmp_path):
    """Check that the order of exports and of skipped entries is stable."""
    write_export(tmp_path, "takeout-B", TWO_PARTS)
    write_export(tmp_path, "takeout-A", THREE_PARTS)
    (tmp_path / "takeout-C.tgz").write_bytes(b"x")
    assert list_folder(tmp_path) == list_folder(tmp_path)
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-A", "takeout-B"]
