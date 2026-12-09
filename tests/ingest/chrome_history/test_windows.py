"""Check how History is opened on Windows: Chrome can still rename and delete it during the copy."""
from __future__ import annotations

import os
import shutil
import sys

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.children import rename_and_delete_in_another_process

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the sharing modes are Windows's")

BYTES_READ_BEFORE_THE_PAUSE = 512


def pause_partway_through_the_first_file(monkeypatch, while_paused) -> None:
    """Run `while_paused` once, after the first 512 bytes of History and before the rest."""
    real_copy = shutil.copyfileobj
    paused = []

    def copy_in_two_parts(reader, writer, *arguments) -> None:
        """Copy a first part, run the pause the first time, then copy the rest."""
        writer.write(reader.read(BYTES_READ_BEFORE_THE_PAUSE))
        if not paused:
            paused.append(True)
            while_paused()
        real_copy(reader, writer, *arguments)
    monkeypatch.setattr(snapshot.shutil, "copyfileobj", copy_in_two_parts)


def test_chrome_can_rename_and_delete_the_original_while_it_is_being_copied(scene, monkeypatch):
    """Check another process renames and deletes History mid-copy, and the delete is a change."""
    said = []
    pause_partway_through_the_first_file(
        monkeypatch, lambda: said.extend(rename_and_delete_in_another_process(scene.history)))
    assert scene.copy() == snapshot.CHANGED
    assert said == ["rename worked", "rename back worked", "delete worked"]
    assert not scene.plan.final_path.exists()
    assert not scene.plan.temp_dir.exists()


def test_a_failure_before_the_descriptor_exists_closes_the_handle(scene, monkeypatch):
    """Check that the raw handle is closed when turning it into a descriptor fails."""
    opened, closed = [], []
    real_create, real_close = snapshot._winapi.CreateFile, snapshot._winapi.CloseHandle

    def create_and_keep(*arguments):
        """Open as usual and keep the handle."""
        opened.append(real_create(*arguments))
        return opened[-1]

    def close_and_keep(handle) -> None:
        """Keep the handle that was closed, and close it."""
        closed.append(handle)
        real_close(handle)

    def fail(handle, flags) -> int:
        """Fail the way open_osfhandle would."""
        raise OSError("made-up failure")
    monkeypatch.setattr(snapshot._winapi, "CreateFile", create_and_keep)
    monkeypatch.setattr(snapshot._winapi, "CloseHandle", close_and_keep)
    monkeypatch.setattr(snapshot.msvcrt, "open_osfhandle", fail)
    assert scene.copy() == snapshot.UNREADABLE
    assert closed == opened and len(opened) == 1


def test_a_failure_after_the_descriptor_exists_closes_the_descriptor_and_not_the_handle(
        scene, monkeypatch):
    """Check the descriptor is closed once, and the handle is left to it."""
    descriptors, closed_handles = [], []
    real_open, real_close = snapshot.msvcrt.open_osfhandle, snapshot._winapi.CloseHandle

    def open_and_keep(handle, flags) -> int:
        """Open as usual and keep the descriptor."""
        descriptors.append(real_open(handle, flags))
        return descriptors[-1]

    def close_and_keep(handle) -> None:
        """Keep the handle that was closed, and close it."""
        closed_handles.append(handle)
        real_close(handle)

    def fail(descriptor, mode) -> None:
        """Fail the way os.fdopen would."""
        raise OSError("made-up failure")
    monkeypatch.setattr(snapshot.msvcrt, "open_osfhandle", open_and_keep)
    monkeypatch.setattr(snapshot._winapi, "CloseHandle", close_and_keep)
    monkeypatch.setattr(snapshot.os, "fdopen", fail)
    assert scene.copy() == snapshot.UNREADABLE
    assert closed_handles == []
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
