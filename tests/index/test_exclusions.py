"""Check the never-indexed list (index/chunking.py EXCLUDED_PATHS and EXCLUDED_TYPES).

Each entry is skipped, and a note already in the index that now matches one is removed on the
next build.
"""
import pytest

from common.notes import render
from index import build, chunking, store
from tests.index.conftest import FakeEmbedder, write

PROFILE_NOTE = {"name": "x", "description": "a profile line", "type": "user", "source": "agent",
                "date": "2026-11-19", "visibility": "private"}

# One made-up note for every entry on the list.
EXCLUDED_NOTES = {
    "0 Inbox/": "0 Inbox/digest 2026-11-19.md",
    "4 Archive/": "4 Archive/chats-excluded/junk/old.md",
    "2 Areas/Profile/diary/": "2 Areas/Profile/diary/2026-11-19.md",
    "2 Areas/Profile/Long view.md": "2 Areas/Profile/Long view.md",
    "2 Areas/Profile/rejected.md": "2 Areas/Profile/rejected.md",
}


def _indexed(index_settings) -> set[str]:
    """Return the paths of the notes in the index."""
    database = store.connect(index_settings.db_path)
    try:
        return {row["path"] for row in database.execute("SELECT path FROM notes")}
    finally:
        database.close()


def test_every_excluded_path_has_a_test_note():
    """Check that every excluded path has a test note."""
    assert set(EXCLUDED_NOTES) == set(chunking.EXCLUDED_PATHS)


@pytest.mark.parametrize("note_path", list(EXCLUDED_NOTES.values()))
def test_each_excluded_path_is_skipped_even_if_a_glob_reaches_it(vault, monkeypatch, note_path):
    """Check that each excluded path is skipped even if a glob reaches it."""
    monkeypatch.setattr(chunking, "MEMORY_GLOBS",
                        chunking.MEMORY_GLOBS + ("0 Inbox/**/*.md", "4 Archive/**/*.md"))
    write(vault, note_path, render(PROFILE_NOTE, "a sentence about the profile\n"))
    note_paths = {path.relative_to(vault).as_posix() for path, _ in chunking.note_files(vault)}
    assert note_path not in note_paths
    # The rest of the profile folder still counts.
    assert "2 Areas/Profile/hometown.md" in note_paths


def test_matching_ignores_case():
    """Check that path matching ignores case."""
    assert chunking.excluded_path("2 areas/profile/LONG VIEW.md")
    assert chunking.excluded_path("2 Areas/Profile/Diary/2026-01-01.md")
    assert not chunking.excluded_path("2 Areas/Profile/long view notes.md")


@pytest.mark.parametrize("note_path", [
    note_path for key, note_path in EXCLUDED_NOTES.items() if key.startswith("2 Areas/")])
def test_an_indexed_note_that_now_matches_is_removed(index_settings, monkeypatch, note_path):
    """Check that an indexed note that now matches is removed."""
    write(index_settings.vault, note_path, render(PROFILE_NOTE, "a sentence about the profile\n"))
    monkeypatch.setattr(chunking, "EXCLUDED_PATHS", ())     # an index built before the list existed
    build.build(index_settings, FakeEmbedder())
    assert note_path in _indexed(index_settings)
    monkeypatch.undo()
    report = build.build(index_settings, FakeEmbedder())
    assert note_path not in _indexed(index_settings) and report.deleted == 1


def test_type_diary_is_skipped_and_removed_once_set(index_settings):
    """Check that a note typed diary is skipped, and removed from the index once the type is set."""
    note_path = "2 Areas/Profile/a reflection.md"
    write(index_settings.vault, note_path, render(PROFILE_NOTE, "a sentence about the profile\n"))
    build.build(index_settings, FakeEmbedder())
    assert note_path in _indexed(index_settings)
    write(index_settings.vault, note_path,
          render({**PROFILE_NOTE, "type": "Diary"}, "a sentence about the profile\n"))
    report = build.build(index_settings, FakeEmbedder())
    assert note_path not in _indexed(index_settings) and report.skipped == 1
    note_chunks = chunking.note_chunks(index_settings.vault, index_settings.vault / note_path,
                                       "memory")
    assert note_chunks is None
