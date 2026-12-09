"""Check the copy against a writer that holds Chrome's exclusive lock in another process."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.children import ask_holder_to_commit, start_holder, stop_holder
from tests.ingest.chrome_history.conftest import count_rows, read_tree


@pytest.fixture
def holder(scene):
    """Return a process that holds the made-up History's exclusive lock with a write open."""
    child = start_holder(scene.history)
    yield child
    stop_holder(child)


def test_the_holder_really_blocks_sqlite_from_reading_the_original(scene, holder):
    """Check the premise: another SQLite connection to the locked file gets 'database is locked'."""
    with closing(sqlite3.connect(str(scene.history), timeout=0)) as other:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.execute("SELECT count(*) FROM urls").fetchone()


def test_the_copy_succeeds_while_another_process_holds_the_lock_and_a_write_open(scene, holder):
    """Check a byte copy gets through the lock, passes its check and holds committed rows only."""
    before = read_tree(scene.plan.source_dir)
    assert scene.copy() == snapshot.COPIED
    assert holder.poll() is None
    assert count_rows(scene.plan.final_path) == 3
    assert read_tree(scene.plan.source_dir) == before


def test_a_commit_by_the_live_writer_moves_the_modified_time_and_leaves_the_size(scene, holder):
    """Check that a commit changes the file's modified time, which is what the change check reads.

    The size stays the same, because a commit overwrites pages that are already there.
    """
    before = scene.history.stat()
    ask_holder_to_commit(holder)
    after = scene.history.stat()
    assert after.st_size == before.st_size
    assert after.st_mtime_ns != before.st_mtime_ns
