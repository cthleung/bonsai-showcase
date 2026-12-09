"""The index never follows a link out of the vault or into an off-limits folder (index/chunking.py).

note_files() drops a note whose real path, once every junction and symlink is resolved, leaves the
vault or sits on EXCLUDED_PATHS. Folder links are junctions on Windows and symlinks elsewhere.
A made-up vault in a temp folder.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from index import chunking
from tests.common.test_pidlock_two_spellings import link_folder
from tests.index.conftest import MEMORY_REL, PROFILE_REL, write

NOTE = "---\nname: x\ntype: user\n---\na sentence\n"


def link_file(target: Path, link: Path) -> None:
    """Make `link` a symlink to the file `target`, or skip the test where that isn't allowed."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
    except OSError as error:
        pytest.skip(f"this account can't make file symlinks ({type(error).__name__})")


def indexed_paths(vault: Path) -> set[str]:
    """Return the vault-relative path of every note note_files() finds."""
    return {note_file.relative_to(vault).as_posix() for note_file, _ in chunking.note_files(vault)}


def test_a_folder_link_into_the_inbox_is_not_indexed(vault):
    """Check an inbox linked in as a project is not indexed, though the glob walks that folder.

    The glob walks `1 Projects/<anything>/memory/`.
    """
    write(vault, "0 Inbox/memory/unreviewed.md", NOTE)
    link_folder(vault / "0 Inbox", vault / "1 Projects" / "Linked")
    found = indexed_paths(vault)
    assert "1 Projects/Linked/memory/unreviewed.md" not in found
    assert MEMORY_REL in found and PROFILE_REL in found


def test_a_junction_under_areas_into_the_inbox_is_not_indexed(vault):
    """Check a junction under `2 Areas/` into `0 Inbox/` is not indexed."""
    write(vault, "0 Inbox/win/unreviewed.md", NOTE)
    link_folder(vault / "0 Inbox", vault / "2 Areas" / "inbox link")
    found = indexed_paths(vault)
    assert not [path for path in found if path.startswith("2 Areas/inbox link/")]
    assert PROFILE_REL in found


def test_a_folder_link_out_of_the_vault_is_not_indexed(vault, tmp_path):
    """Check that a folder link out of the vault is not indexed."""
    outside = tmp_path / "outside the vault"
    write(outside, "memory/someone elses note.md", NOTE)
    link_folder(outside, vault / "1 Projects" / "Elsewhere")
    found = indexed_paths(vault)
    assert "1 Projects/Elsewhere/memory/someone elses note.md" not in found
    assert MEMORY_REL in found


def test_a_file_link_into_the_archive_is_not_indexed(vault):
    """Check that a file link into the archive is not indexed."""
    target = write(vault, "4 Archive/chats-excluded/junk/old.md", NOTE)
    link_file(target, vault / "2 Areas" / "Health" / "looks harmless.md")
    found = indexed_paths(vault)
    assert "2 Areas/Health/looks harmless.md" not in found
    assert PROFILE_REL in found


def test_a_folder_link_into_a_dot_folder_is_not_indexed(vault):
    """Check that a folder link into a dot folder is not indexed."""
    write(vault, ".trash/memory/deleted.md", NOTE)
    link_folder(vault / ".trash", vault / "1 Projects" / "Recovered")
    assert "1 Projects/Recovered/memory/deleted.md" not in indexed_paths(vault)


def test_a_link_to_a_note_agents_may_read_still_counts(vault):
    """Check that a link to a note agents may read still counts."""
    write(vault, "2 Areas/Health/memory/sleep.md", NOTE)
    link_folder(vault / "2 Areas" / "Health", vault / "1 Projects" / "Health")
    found = indexed_paths(vault)
    assert "1 Projects/Health/memory/sleep.md" in found
    assert "2 Areas/Health/memory/sleep.md" in found


def test_a_vault_reached_through_a_link_keeps_every_note(vault, tmp_path):
    """Check a vault reached through a link, like a mapped drive or a junction, keeps every note."""
    linked_vault = tmp_path / "another name for the vault"
    link_folder(vault, linked_vault)
    assert indexed_paths(linked_vault) == indexed_paths(vault)
    assert MEMORY_REL in indexed_paths(linked_vault)


def test_a_link_to_nothing_is_dropped_quietly(vault, tmp_path):
    """Check that a link to nothing is dropped quietly."""
    gone = tmp_path / "gone"
    gone.mkdir()
    link_folder(gone, vault / "1 Projects" / "Gone")
    gone.rmdir()
    assert MEMORY_REL in indexed_paths(vault)


def test_a_vault_that_isnt_there_has_no_notes(tmp_path):
    """Check that a vault that isn't there has no notes."""
    assert chunking.note_files(tmp_path / "no vault here") == []


def test_real_note_path_says_why_it_refuses(vault, tmp_path):
    """Check that real_note_path says why it refuses a note."""
    vault_root = vault.resolve(strict=True)
    real, note_path = chunking.real_note_path(vault_root, vault / PROFILE_REL)
    assert real == (vault / PROFILE_REL).resolve() and note_path == PROFILE_REL
    write(vault, "0 Inbox/memory/unreviewed.md", NOTE)
    link_folder(vault / "0 Inbox", vault / "1 Projects" / "Linked")
    outside = tmp_path / "outside the vault"
    write(outside, "memory/note.md", NOTE)
    link_folder(outside, vault / "1 Projects" / "Elsewhere")
    cases = {
        "1 Projects/Linked/memory/unreviewed.md": "off limits once resolved",
        "1 Projects/Elsewhere/memory/note.md": "leads outside the vault",
        "1 Projects/Garden/memory/no such note.md": "no such file",
    }
    for note, reason in cases.items():
        with pytest.raises(chunking.PathRefused, match=reason):
            chunking.real_note_path(vault_root, vault / note)
