"""Check how part names group: browser copies, Google's own names only, and Mac and clock edges."""
from __future__ import annotations

import shutil

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    AN_HOUR, STILL_NOW, list_folder, refuse_to_list, set_age, write_export, write_zip)

A_FILE = {"Takeout/a.json": "[1]"}


COPY_ENDINGS = [" (1)", " (2)", " - Copy", " - Copy (2)", "(1)", "(12)", "-2", "-12"]


@pytest.mark.parametrize("copy", COPY_ENDINGS)
def test_a_repeat_download_of_a_part_fills_the_gap_its_original_left(tmp_path, copy):
    """Check Chrome's ` (1)`, Firefox's `(1)`, Safari's `-2` and Windows's ` - Copy` names group."""
    first = write_zip(tmp_path / "takeout-T-001.zip", A_FILE)
    second = write_zip(tmp_path / f"takeout-T-002{copy}.zip", A_FILE)
    third = write_zip(tmp_path / "takeout-T-003.zip", A_FILE)
    listing = list_folder(tmp_path)
    assert listing.exports == (takeout.Export("takeout-T", (first, second, third)),)
    assert listing.skipped == ()


@pytest.mark.parametrize("copy", COPY_ENDINGS)
def test_a_repeat_download_beside_its_original_is_a_duplicate_part(tmp_path, copy):
    """Check that every copy name gives two files for one part number, which nothing can settle."""
    write_export(tmp_path, "takeout-T", [A_FILE, A_FILE])
    write_zip(tmp_path / f"takeout-T-002{copy}.zip", A_FILE)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.DUPLICATE_PART, "takeout-T"),)


@pytest.mark.parametrize("name", ["takeout-T-1-001.zip", "takeout-T-1-001-2.zip",
                                  "takeout-T-1-001(1).zip", "takeout-T-1-001 (1).zip"])
def test_a_batch_number_stays_in_the_export_name_and_a_copy_of_its_part_still_groups(
        tmp_path, name):
    """Check that Google's `-1-001` form is part 1 of `takeout-T-1`, not a copy suffix."""
    path = write_zip(tmp_path / name, A_FILE)
    assert list_folder(tmp_path).exports == (takeout.Export("takeout-T-1", (path,)),)


@pytest.mark.parametrize("name", ["takeout-T-1000.zip", "takeout-001.zip", "takeout-T-002-.zip",
                                  "takeout-T-002-x.zip", "takeout-T-002-123x.zip",
                                  "takeout-T-001-1234.zip"])
def test_a_name_with_another_ending_than_a_copy_mark_is_not_a_numbered_part(tmp_path, name):
    """Check that a name without a part number before its ending is an export of one part."""
    path = write_zip(tmp_path / name, A_FILE)
    assert list_folder(tmp_path).exports == (takeout.Export(name[:-4], (path,)),)


def test_the_takeout_prefix_and_the_zip_ending_match_in_any_case(tmp_path):
    """Check that `TAKEOUT-T-001.ZIP` and `TAKEOUT-T-002 (1).Zip` are two parts of one export."""
    first = write_zip(tmp_path / "TAKEOUT-T-001.ZIP", A_FILE)
    second = write_zip(tmp_path / "TAKEOUT-T-002 (1).Zip", A_FILE)
    assert list_folder(tmp_path).exports == (takeout.Export("TAKEOUT-T", (first, second)),)


@pytest.mark.parametrize(("spellings", "shown"), [
    (["takeout-T", "Takeout-T", "TAKEOUT-T"], "takeout-T"),
    (["TAKEOUT-T", "takeout-T", "Takeout-T"], "TAKEOUT-T"),
])
def test_parts_whose_names_differ_only_in_case_are_one_export_named_as_part_one_spells_it(
        tmp_path, spellings, shown):
    """Check that a part's case can't split an export in two, and the name follows part 1."""
    paths = [write_zip(tmp_path / f"{spelling}-00{number}.zip", A_FILE)
             for number, spelling in enumerate(spellings, start=1)]
    listing = list_folder(tmp_path)
    assert listing.exports == (takeout.Export(shown, tuple(paths)),)
    assert listing.skipped == ()


def test_two_files_for_part_one_in_different_cases_give_one_name_on_every_system(tmp_path):
    """Check the name of a duplicate part 1 export doesn't depend on how the system sorts."""
    write_zip(tmp_path / "takeout-T-001.zip", A_FILE)
    write_zip(tmp_path / "TAKEOUT-T-001 (1).zip", A_FILE)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.DUPLICATE_PART, "TAKEOUT-T"),)


@pytest.mark.parametrize("ages", [(30.0, AN_HOUR), (AN_HOUR, 30.0)])
def test_markers_for_one_missing_zip_in_two_cases_give_one_name_and_one_verdict(tmp_path, ages):
    """Check a stale marker and a fresh one for the same part, in either order, name it once."""
    write_zip(tmp_path / "takeout-S-001.zip", A_FILE)
    for name, age in zip(("takeout-Z-001.zip.crdownload", "TAKEOUT-Z-001.zip.part"), ages):
        marker = tmp_path / name
        marker.write_bytes(b"partial")
        set_age(marker, age)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-S"),
                               takeout.Skipped(takeout.IN_PROGRESS, "TAKEOUT-Z"))


def test_a_marker_in_another_case_holds_back_the_export_it_stands_for(tmp_path):
    """Check that the case of a marker's name doesn't matter either."""
    write_zip(tmp_path / "takeout-T-001.zip", A_FILE)
    marker = tmp_path / "TAKEOUT-T-002.zip.crdownload"
    marker.write_bytes(b"partial")
    set_age(marker, 30.0)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-T"),)


@pytest.mark.parametrize("names", [
    ["takeout-T-001.zip", "takeout-T-002.zip", "takeout-T-002 (1).zip"],
    ["takeout-T-001.zip", "takeout-T-001 - Copy.zip"],
    ["takeout-T-001.zip", "takeout-T-002 (1).zip", "takeout-T-002 (2).zip"],
])
def test_two_files_for_one_part_number_are_refused_and_other_exports_still_list(tmp_path, names):
    """Check that nothing says which of two files for one part is whole, so the export waits."""
    for name in names:
        write_zip(tmp_path / name, A_FILE)
    write_zip(tmp_path / "takeout-U-001.zip", A_FILE)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-U"]
    assert listing.skipped == (takeout.Skipped(takeout.DUPLICATE_PART, "takeout-T"),)


@pytest.mark.parametrize("name", ["photos-from-trip-100.zip", "my-takeout-001.zip",
                                  "backup-002.zip", "takeout-001.zip", "takeout-T-1000.zip"])
def test_a_zip_without_googles_part_name_is_an_export_of_one_part(tmp_path, name):
    """Check that a name that only looks numbered is not a gap that waits for parts forever."""
    path = write_zip(tmp_path / name, A_FILE)
    listing = list_folder(tmp_path)
    assert listing.exports == (takeout.Export(name[:-4], (path,)),)
    assert listing.skipped == ()


@pytest.mark.parametrize("name", [
    "takeout-T-002 (1).zip.crdownload", "takeout-T-002(1).zip.part",
    "takeout-T-002-2.zip.crdownload", "takeout-T-002 - Copy.crdownload"])
def test_a_marker_for_a_repeat_download_holds_back_its_export(tmp_path, name):
    """Check that a marker named for a copy of part 2 belongs to the export of its first part."""
    write_zip(tmp_path / "takeout-T-001.zip", A_FILE)
    marker = tmp_path / name
    marker.write_bytes(b"partial")
    set_age(marker, 30.0)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-T"),)
    set_age(marker, AN_HOUR)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.STALE_DOWNLOAD, "takeout-T"),)


def test_a_safari_download_folder_counts_as_a_download_in_progress(tmp_path):
    """Check that the `.download` folder Safari makes beside the zips holds back its export."""
    write_export(tmp_path, "takeout-X", [A_FILE])
    folder = tmp_path / "takeout-X-002.zip.download"
    folder.mkdir()
    set_age(folder, 30.0)
    listing = list_folder(tmp_path)
    assert listing.exports == ()
    assert listing.skipped == (takeout.Skipped(takeout.IN_PROGRESS, "takeout-X"),)
    set_age(folder, AN_HOUR)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.STALE_DOWNLOAD, "takeout-X"),)


def test_a_folder_that_only_looks_like_a_zip_is_not_an_export(tmp_path):
    """Check that a folder named like a zip is never opened as one."""
    (tmp_path / "takeout-X-001.zip").mkdir()
    assert list_folder(tmp_path) == takeout.Listing((), ())


def test_the_files_the_mac_writes_beside_a_zip_are_ignored(tmp_path):
    """Check that `._` files, even ones named like a part or a download, change nothing."""
    parts = write_export(tmp_path, "takeout-X", [A_FILE, A_FILE])
    (tmp_path / "._takeout-X-001.zip").write_bytes(b"\x00\x05\x16\x07appledouble")
    (tmp_path / "._takeout-X-003.zip.crdownload").write_bytes(b"x")
    expected = takeout.Listing((takeout.Export("takeout-X", tuple(parts)),), ())
    assert list_folder(tmp_path) == expected


@pytest.mark.parametrize(("ahead", "listed"), [(takeout.SETTLE_SECONDS, False),
                                               (takeout.SETTLE_SECONDS + 1, True)])
def test_a_modified_time_far_in_the_future_counts_as_settled(tmp_path, ahead, listed):
    """Check that a wrong clock can't hold an export back, and the edge sits at the settle time."""
    write_zip(tmp_path / "a.zip", A_FILE, age=-ahead)
    assert bool(list_folder(tmp_path).exports) is listed


def test_a_marker_stamped_in_the_future_is_old_news_too(tmp_path):
    """Check the future-time rule for a marker with no zip, which would block every export."""
    write_export(tmp_path, "takeout-X", [A_FILE])
    marker = tmp_path / "Unconfirmed 1.crdownload"
    marker.write_bytes(b"x")
    set_age(marker, -(takeout.SETTLE_SECONDS + 1))
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-X"]


@pytest.mark.parametrize(("seconds", "listed"), [(119, False), (120, True)])
def test_a_zip_is_settled_two_minutes_after_it_last_changed(tmp_path, seconds, listed):
    """Check the two-minute rule in plain seconds, not through the module's own constant."""
    write_zip(tmp_path / "a.zip", A_FILE, age=seconds)
    assert bool(list_folder(tmp_path).exports) is listed


def test_a_path_the_system_cannot_describe_is_left_out_and_the_rest_still_list(
        tmp_path, monkeypatch):
    """Check that a file whose type can't be read is skipped without making an export of it."""
    write_export(tmp_path, "takeout-X", [A_FILE])
    (tmp_path / "locked.zip").write_bytes(b"x")
    real = type(tmp_path).is_file

    def is_file(self):
        """Fail for one name, the way a file the account can't look at does."""
        if self.name == "locked.zip":
            raise PermissionError(13, "Access is denied", str(self))
        return real(self)

    monkeypatch.setattr(type(tmp_path), "is_file", is_file)
    listing = list_folder(tmp_path)
    assert [export.name for export in listing.exports] == ["takeout-X"]
    assert listing.skipped == ()


def test_a_file_that_cannot_be_looked_at_counts_as_unsettled(tmp_path):
    """Check that a failed stat holds an export back instead of reading it while it copies."""
    assert takeout.is_unsettled(tmp_path / "gone.zip", STILL_NOW) is True


def test_a_folder_that_vanishes_while_it_is_listed_gives_no_exports(tmp_path):
    """Check that the folder going away between two calls is an empty listing, not an OSError."""
    folder = tmp_path / "Riley-private-folder"
    folder.mkdir()

    def clock() -> float:
        """Remove the folder just before the listing reads it."""
        shutil.rmtree(folder)
        return STILL_NOW

    assert takeout.list_exports(folder, clock) == takeout.Listing((), ())


def test_a_path_that_is_a_file_lists_nothing(tmp_path):
    """Check that a file where the folder should be gives no exports and no error."""
    (tmp_path / "imports").write_bytes(b"not a folder")
    assert list_folder(tmp_path / "imports") == takeout.Listing((), ())


def test_a_folder_the_system_refuses_is_reported_by_kind_with_no_path(tmp_path, monkeypatch):
    """Check that a locked folder says so in fixed words and never in the system's own."""
    monkeypatch.setattr(type(tmp_path), "iterdir", refuse_to_list)
    expected = takeout.Listing((), (takeout.Skipped(takeout.FOLDER_UNREADABLE),))
    assert list_folder(tmp_path) == expected
