"""Build tests: what the index holds after a build and what a second build leaves alone."""

import dataclasses
import os
import shutil

import pytest

from index import build, store
from tests.index.conftest import CHAT_REL, FakeEmbedder, write_chat


def _counts(index_settings):
    """Return the row counts of the index at the settings' path."""
    database = store.connect(index_settings.db_path)
    try:
        return store.counts(database)
    finally:
        database.close()


def test_build_indexes_chats_and_memory_with_a_vector_per_chunk(index_settings, fake_embedder):
    """Check that build indexes chats and memory with a vector per chunk."""
    report = build.build(index_settings, fake_embedder)
    counts = _counts(index_settings)
    assert counts["notes"] == 4 and counts["notes_chat"] == 2 and counts["notes_memory"] == 2
    assert counts["chunks"] == 6 == counts["vectors"] == report.chunks_embedded
    assert index_settings.db_path.is_file() and not (index_settings.vault / "index.sqlite").exists()


def test_second_build_embeds_nothing(index_settings, fake_embedder):
    """Check that a second build embeds nothing."""
    build.build(index_settings, fake_embedder)
    again = FakeEmbedder()
    report = build.build(index_settings, again)
    assert again.embedded == 0 and report.unchanged == 4 and report.indexed == 0


def test_new_turn_embeds_only_that_turn(index_settings, fake_embedder):
    """Check that a new turn embeds only that turn."""
    build.build(index_settings, fake_embedder)
    write_chat(index_settings.vault, extra_turn=True)
    again = FakeEmbedder()
    report = build.build(index_settings, again)
    assert report.indexed == 1 and again.embedded == 1 and report.chunks_reused == 2
    assert "which ups" in again.calls[0][0]
    counts = _counts(index_settings)
    assert counts["chunks"] == counts["vectors"] == 7


def test_mtime_change_alone_reads_but_does_not_embed(index_settings, fake_embedder):
    """Check that a changed mtime alone makes a build read the note but not embed it."""
    build.build(index_settings, fake_embedder)
    path = index_settings.vault / CHAT_REL
    stats = path.stat()
    os.utime(path, (stats.st_atime, stats.st_mtime + 100))
    again = FakeEmbedder()
    report = build.build(index_settings, again)
    assert again.embedded == 0 and report.touched == 1


def test_deleted_and_archived_notes_leave_the_index(index_settings, fake_embedder):
    """Check that deleted and archived notes leave the index."""
    build.build(index_settings, fake_embedder)
    source = index_settings.vault / CHAT_REL
    dest = index_settings.vault / "4 Archive/chats-excluded/junk" / source.name
    shutil.move(source, dest)
    (index_settings.vault / "2 Areas/Profile/hometown.md").unlink()
    report = build.build(index_settings, FakeEmbedder())
    assert report.deleted == 2
    counts = _counts(index_settings)
    assert counts["notes"] == 2 and counts["chunks"] == counts["vectors"] == 3
    database = store.connect(index_settings.db_path)
    assert database.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 3
    assert database.execute("SELECT count(*) FROM chunks_tri").fetchone()[0] == 3
    database.close()


def test_chat_marked_excluded_in_place_leaves_the_index(index_settings, fake_embedder):
    """Check that a chat marked excluded in place leaves the index."""
    build.build(index_settings, fake_embedder)
    write_chat(index_settings.vault, excluded="junk")
    report = build.build(index_settings, FakeEmbedder())
    assert report.skipped == 1
    assert _counts(index_settings)["notes_chat"] == 1


def test_a_different_model_refuses_until_rebuild(index_settings, fake_embedder):
    """Check that a different model refuses until rebuild."""
    build.build(index_settings, fake_embedder)
    other = dataclasses.replace(index_settings,
                                embed_model=index_settings.state / "other-model.gguf")
    write_chat(other.vault, extra_turn=True)
    with pytest.raises(build.BuildError, match="--rebuild"):
        build.build(other, FakeEmbedder())
    report = build.build(other, FakeEmbedder(), rebuild=True)
    assert report.chunks_embedded == 7
    database = store.connect(other.db_path)
    assert store.get_meta(database, "embed_model") == "other-model.gguf@1024"
    database.close()


def test_build_never_writes_to_the_vault(index_settings, fake_embedder):
    """Check that build never writes to the vault."""
    before = {path: path.stat().st_mtime
              for path in index_settings.vault.rglob("*") if path.is_file()}
    build.build(index_settings, fake_embedder)
    after = {path: path.stat().st_mtime
             for path in index_settings.vault.rglob("*") if path.is_file()}
    assert before == after
