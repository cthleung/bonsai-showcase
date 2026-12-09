"""Build made-up Chrome profiles in tmp_path, and keep every test away from the real Chrome folder.

Everything here lives in the test's own folder. The one autouse fixture points the variables the
job reads (LOCALAPPDATA and HOME, plus USERPROFILE for anything that asks the home folder) at
folders under tmp_path, so even a test that forgets to pass a folder can't reach the real one. A
second autouse fixture fails any test whose job looks at, lists or copies a path outside tmp_path.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from ingest.sources.chrome_history import job, profiles, snapshot
from ingest.sources.chrome_history.job import Surroundings, run_pull
from ingest.sources.chrome_history.profiles import make_account_name
from ingest.sources.chrome_history.snapshot import CopyPlan
from tests.ingest.chrome_history.load_scene import LoadScene
from tests.ingest.conftest import make_context, write_accounts

SOURCE = "chrome_history"
HOST_NAME = "Test-PC"
TODAY = date(2026, 12, 8)
MADE_UP_URL = "https://example.test/private-page?token=made-up-secret"
MADE_UP_TITLE = "A made-up private page title"
# A modified time long before any test runs, so a job that touches the original's time shows.
LONG_AGO_NS = 1_700_000_000 * 10**9


class SleepRecorder:
    """Stand in for time.sleep, and keep how long it was asked to wait so no test waits."""

    def __init__(self) -> None:
        """Start with no waits."""
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        """Keep one wait."""
        self.calls.append(seconds)


@dataclass(frozen=True)
class Scene:
    """Hold one made-up profile folder and the plan that copies it."""

    plan: CopyPlan
    sleeps: SleepRecorder

    @property
    def history(self) -> Path:
        """Return the made-up History file."""
        return self.plan.source_dir / "History"

    def copy(self) -> str:
        """Copy the profile for the plan's day and return how it went."""
        return snapshot.copy_profile(self.plan, self.sleeps)


class Stray(NamedTuple):
    """Name a function and the path outside tmp_path that it was given."""

    function: str
    path: str


def find_strays(function: str, arguments: tuple, root: Path) -> list[Stray]:
    """Return a Stray for each path in the arguments that sits outside the root folder."""
    return [Stray(function, str(argument)) for argument in arguments
            if isinstance(argument, Path) and not argument.resolve().is_relative_to(root)]


@pytest.fixture(autouse=True)
def keep_every_path_inside_tmp_path(tmp_path, monkeypatch):
    """Fail a test whose job lists, looks at or copies a path outside tmp_path.

    The names `job` imports are wrapped as well as the ones in `profiles` and `snapshot`, because
    `job` holds its own reference to them. A stray stops the call before the real function runs,
    so nothing outside tmp_path is ever read or copied. It is also kept and checked after the
    test, so it fails the test even when the job or the runner swallowed that error.
    """
    strays: list[Stray] = []
    root = tmp_path.resolve()

    def watch(module, name: str) -> None:
        """Replace one function of a module by one that refuses every path outside tmp_path."""
        real = getattr(module, name)

        def watched(*arguments, **options):
            """Note the strays among the arguments and stop, or do what the real function does."""
            found = find_strays(name, arguments, root)
            strays.extend(found)
            assert not found, f"{name} was given a path outside tmp_path"
            return real(*arguments, **options)
        monkeypatch.setattr(module, name, watched)
    for module, name in [(snapshot, "copy_bytes"), (snapshot, "note_files"),
                         (profiles, "list_history_folders"), (job, "list_history_folders"),
                         (profiles, "find_profile_folder"), (job, "find_profile_folder")]:
        watch(module, name)
    yield
    assert strays == []


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch) -> Path:
    """Point every variable the job reads at folders under tmp_path, for every test here."""
    home = tmp_path / "fake-home"
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def make_history(path: Path, rows: int = 3) -> None:
    """Write a made-up History database with urls and visits tables, and `rows` rows in urls.

    A database already at the path is replaced. The file's modified time is set long ago.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    made_up = [(f"{MADE_UP_URL}&row={number}", MADE_UP_TITLE) for number in range(rows)]
    with closing(sqlite3.connect(str(path))) as database, database:
        database.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT)")
        database.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER, at INT)")
        database.executemany("INSERT INTO urls (url, title) VALUES (?, ?)", made_up)
    os.utime(path, ns=(LONG_AGO_NS, LONG_AGO_NS))


def count_rows(path: Path) -> int:
    """Return how many rows the urls table of a database file holds."""
    with closing(sqlite3.connect(str(path))) as database:
        return database.execute("SELECT count(*) FROM urls").fetchone()[0]


class TreeEntry(NamedTuple):
    """Hold what a test compares to see that a file wasn't opened for writing or touched."""

    fingerprint: str
    size: int
    modified: int
    read_only: bool


def read_tree(folder: Path) -> dict[str, TreeEntry]:
    """Return every file and folder under a folder by relative path, with what a change would move.

    A file's entry holds a fingerprint of its bytes, its size, its modified time and whether it is
    read-only. A folder's entry is the same for every folder.
    """
    found = {}
    for entry in sorted(folder.rglob("*")):
        if not entry.is_file():
            found[entry.relative_to(folder).as_posix()] = TreeEntry("dir", 0, 0, False)
            continue
        stat_result = entry.stat()
        fingerprint = hashlib.sha256(entry.read_bytes()).hexdigest()
        found[entry.relative_to(folder).as_posix()] = TreeEntry(
            fingerprint, stat_result.st_size, stat_result.st_mtime_ns,
            not stat_result.st_mode & stat.S_IWUSR)
    return found


def spy_on_connections(monkeypatch) -> list[Path]:
    """Record the file every sqlite3.connect opens from now on, and still open it."""
    opened: list[Path] = []
    real_connect = sqlite3.connect

    def connect(target, *arguments, **options):
        """Keep the path, undoing the file: form, and open the database."""
        text = str(target)
        opened.append(Path(url2pathname(urlparse(text).path)) if text.startswith("file:")
                      else Path(text))
        return real_connect(target, *arguments, **options)
    monkeypatch.setattr(sqlite3, "connect", connect)
    return opened


def change_original_during_copy(monkeypatch, history: Path, times: int) -> list[int]:
    """Make the original's modified time move right after History is copied, for `times` copies."""
    real_copy = snapshot.copy_bytes
    changes: list[int] = []

    def copy_then_touch(source: Path, destination: Path) -> None:
        """Copy as usual, then move the original's modified time on."""
        real_copy(source, destination)
        if source == history and len(changes) < times:
            changes.append(1)
            found = history.stat()
            os.utime(history, ns=(found.st_atime_ns, found.st_mtime_ns + 2_000_000_000))
    monkeypatch.setattr(snapshot, "copy_bytes", copy_then_touch)
    return changes


def make_link(link: Path, target: Path, is_folder: bool = True) -> None:
    """Make a symbolic link, or skip the test when this account isn't allowed to make them."""
    try:
        link.symlink_to(target, target_is_directory=is_folder)
    except OSError:
        pytest.skip("this account can't make symbolic links")


@pytest.fixture
def user_data_dir(tmp_path) -> Path:
    """Return a made-up Chrome user data folder."""
    folder = tmp_path / "User Data"
    folder.mkdir()
    return folder


@pytest.fixture
def make_profile(user_data_dir):
    """Return a function that builds a made-up profile folder with a History file."""
    def build(name: str = "Default", rows: int = 3) -> Path:
        """Build the profile folder and return it."""
        make_history(user_data_dir / name / "History", rows)
        return user_data_dir / name
    return build


@pytest.fixture
def scene(tmp_path, make_profile) -> Scene:
    """Return one made-up Default profile and the plan to copy it into tmp_path."""
    target = tmp_path / "snapshots" / SOURCE / make_account_name(HOST_NAME) / "Default"
    return Scene(CopyPlan(make_profile("Default"), target, TODAY.isoformat()), SleepRecorder())


@pytest.fixture
def make_job_settings(make_settings):
    """Return a function that builds settings with an account for this made-up computer."""
    def build(handles=("Default",), host_name: str = HOST_NAME, switches=()):
        """Write accounts.json first, since settings read it when they're built."""
        bare = make_settings()
        write_accounts(bare, {make_account_name(host_name):
                               {"handles": {SOURCE: list(handles)}}})
        return make_settings(switches)
    return build


@pytest.fixture
def sleeps() -> SleepRecorder:
    """Return a recorder to pass in as the sleep."""
    return SleepRecorder()


@pytest.fixture
def loading(make_settings, store) -> LoadScene:
    """Return a made-up snapshots folder over the test's store, with both switches on."""
    return LoadScene(make_settings((SOURCE, "chrome_history_load")), store)


@pytest.fixture
def run_job(store, user_data_dir, sleeps):
    """Return a function that runs the job's pull once, and gives back its report and log lines."""
    def run(settings, dry_run: bool = False, folder=None):
        """Run the pull for the made-up computer on the made-up user data folder."""
        surroundings = Surroundings(folder or user_data_dir, HOST_NAME, TODAY, sleeps)
        context = make_context(settings, store, SOURCE, dry_run)
        return run_pull(context, surroundings), context.log.lines
    return run
