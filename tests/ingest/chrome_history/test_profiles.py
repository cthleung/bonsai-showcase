"""Check where the job looks for Chrome, and which profile names it accepts."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import ingest.sources.chrome_history as chrome_history
from ingest.sources.chrome_history.profiles import (find_profile_folder, find_user_data_dir,
                                                    is_plain_name, list_history_folders,
                                                    make_account_name)
from ingest.spec import PullReport
from tests.ingest.chrome_history.conftest import make_link
from tests.ingest.conftest import make_context

PACKAGE_FOLDER = Path(chrome_history.__file__).parent


def test_windows_keeps_chrome_under_local_app_data():
    """Check the Windows folder, built from the environment given and nothing else."""
    found = find_user_data_dir({"LOCALAPPDATA": "C:/made-up/Local"}, "win32")
    assert found == Path("C:/made-up/Local/Google/Chrome/User Data")


def test_the_mac_keeps_chrome_under_application_support():
    """Check the Mac folder, built from the home folder given."""
    found = find_user_data_dir({"HOME": "/made-up/home"}, "darwin")
    assert found == Path("/made-up/home/Library/Application Support/Google/Chrome")


@pytest.mark.parametrize("environ, platform", [({"LOCALAPPDATA": "C:/x", "HOME": "/x"}, "linux"),
                                               ({}, "win32"), ({"LOCALAPPDATA": ""}, "win32"),
                                               ({}, "darwin"), ({"HOME": ""}, "darwin")])
def test_another_platform_or_a_missing_variable_gives_no_folder(environ, platform):
    """Check that nothing is guessed when the platform or the variable isn't there."""
    assert find_user_data_dir(environ, platform) is None


def test_the_account_is_the_host_name_in_lower_case_with_hyphens_for_the_rest():
    """Check the account name for a host name with capitals, spaces and a non-ASCII letter."""
    assert make_account_name("Riley-PC") == "riley-pc"
    assert make_account_name("My Mac") == "my-mac"
    assert make_account_name("Zoë_1") == "zo--1"


@pytest.mark.parametrize("host_name", ["Name.local", "Name", "name.home.arpa", "NAME.Lan.example"])
def test_a_host_name_counts_only_up_to_its_first_dot(host_name):
    """Check a Mac that is Name.local on one network and Name on another is one account."""
    assert make_account_name(host_name) == "name"


def test_the_folder_pull_would_use_is_under_tmp_path(tmp_path, monkeypatch, ingest_settings):
    """Check the guard: the real pull is handed a user data folder inside this test's tmp_path."""
    handed = []

    def stand_in(context, surroundings):
        """Keep the folder the pull was handed, and report a copy with nothing in it."""
        handed.append(surroundings.user_data_dir)
        return PullReport()
    monkeypatch.setattr(chrome_history, "run_pull", stand_in)
    chrome_history.pull(make_context(ingest_settings, None, "chrome_history"))
    assert handed[0] is not None
    assert handed[0].resolve().is_relative_to(tmp_path.resolve())
    assert handed[0] == find_user_data_dir(os.environ, sys.platform)


def test_only_pull_asks_where_chrome_keeps_its_folder():
    """Check no other module of the package calls find_user_data_dir, so a test can't miss one."""
    callers = [path.name for path in PACKAGE_FOLDER.glob("*.py")
               if "find_user_data_dir(" in path.read_text(encoding="utf-8")]
    assert sorted(callers) == ["__init__.py", "profiles.py"]
    assert (PACKAGE_FOLDER / "__init__.py").read_text(encoding="utf-8").count(
        "find_user_data_dir(") == 1


NOT_PLAIN_NAMES = ["..", ".", "", "../Default", "Default/..", "a/b", r"a\b", "C:Default",
                   r"C:\Default", "Default:stream", "/Default", "\0", "Default\0"]


@pytest.mark.parametrize("handle", NOT_PLAIN_NAMES)
def test_a_handle_that_is_not_a_plain_folder_name_names_no_profile(make_profile, user_data_dir,
                                                                   handle):
    """Check the handles that could climb out of the user data folder are all refused."""
    make_profile("Default")
    assert find_profile_folder(user_data_dir, handle) is None


@pytest.mark.parametrize("handle", NOT_PLAIN_NAMES)
def test_the_plain_name_check_alone_refuses_them_too(handle):
    """Check the name test by itself, because a listing would refuse most of these anyway."""
    assert not is_plain_name(handle)


@pytest.mark.parametrize("handle", ["Default", "Profile 1", "Guest Profile"])
def test_the_plain_name_check_accepts_a_folder_name(handle):
    """Check an ordinary profile folder name passes the name test."""
    assert is_plain_name(handle)


@pytest.mark.parametrize("handle", ["me@example.test", "Work (Riley)", "No Such Profile",
                                    "\ud800"])
def test_a_name_with_no_folder_behind_it_names_no_profile(make_profile, user_data_dir, handle):
    """Check an email address, a display name and an odd name are refused when no folder has it."""
    make_profile("Default")
    assert find_profile_folder(user_data_dir, handle) is None


def test_a_name_that_is_a_file_and_not_a_folder_is_refused(user_data_dir):
    """Check that a file called Default in the user data folder isn't a profile."""
    (user_data_dir / "Default").write_bytes(b"not a folder")
    assert find_profile_folder(user_data_dir, "Default") is None


@pytest.mark.parametrize("handle", ["default", "DEFAULT", "dEfAuLt"])
def test_a_name_that_differs_from_the_folder_only_by_case_is_refused(make_profile, user_data_dir,
                                                                      handle):
    """Check a capital letter in the wrong place doesn't find the folder, whatever the disk does."""
    make_profile("Default")
    assert find_profile_folder(user_data_dir, handle) is None


def test_the_listing_decides_the_name_even_where_resolving_keeps_the_case_it_is_given(
        make_profile, user_data_dir, monkeypatch):
    """Check the letter-for-letter match, with a resolve that keeps the case it is given."""
    make_profile("Default")
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: Path(os.path.abspath(self)))
    assert find_profile_folder(user_data_dir, "default") is None
    assert find_profile_folder(user_data_dir, "Default") == user_data_dir / "Default"


def test_a_profile_folder_that_is_a_link_to_a_folder_outside_is_refused(tmp_path, user_data_dir):
    """Check that a link to a folder of the same name somewhere else isn't followed."""
    (tmp_path / "elsewhere" / "Linked").mkdir(parents=True)
    make_link(user_data_dir / "Linked", tmp_path / "elsewhere" / "Linked")
    assert find_profile_folder(user_data_dir, "Linked") is None


def test_a_link_to_a_sibling_profile_under_another_name_is_refused(make_profile, user_data_dir):
    """Check that the name given has to be the name of the folder it leads to."""
    make_profile("Default")
    make_link(user_data_dir / "Alias", user_data_dir / "Default")
    assert find_profile_folder(user_data_dir, "Alias") is None


@pytest.mark.parametrize("name", ["History", "History-journal", "History-wal", "History-shm"])
def test_a_history_file_that_is_a_link_to_a_file_outside_its_profile_is_refused(
        make_profile, user_data_dir, name):
    """Check that History and each side file have to be in the profile folder itself."""
    make_profile("Default")
    make_profile("Profile 1")
    (user_data_dir / "Default" / name).unlink(missing_ok=True)
    make_link(user_data_dir / "Default" / name, user_data_dir / "Profile 1" / "History",
              is_folder=False)
    assert find_profile_folder(user_data_dir, "Default") is None
    assert find_profile_folder(user_data_dir, "Profile 1") is not None


def test_a_plain_name_directly_inside_the_folder_is_accepted(make_profile, user_data_dir):
    """Check the folder comes back for a name that is there."""
    make_profile("Profile 1")
    expected = (user_data_dir / "Profile 1").resolve()
    assert find_profile_folder(user_data_dir, "Profile 1") == expected


def test_only_folders_with_a_history_file_are_listed(make_profile, user_data_dir):
    """Check the list holds profile folders, not other folders or files in the user data folder."""
    make_profile("Default")
    make_profile("Profile 1")
    (user_data_dir / "ShaderCache").mkdir()
    (user_data_dir / "Local State").write_text("{}", encoding="utf-8")
    assert list_history_folders(user_data_dir) == ["Default", "Profile 1"]
