"""Pin how a build batches its embeds, when it flushes, and what its progress line says.

Written for the readability pass that turned build._index and its flush closure into a class.
It passes on the code from before that change and after it.
"""
from __future__ import annotations

from index import build, store
from tests.index.conftest import FakeEmbedder


class Clock:
    """Stand in for time.time, moving 31 seconds on at every read, so every flush logs."""

    def __init__(self):
        """Start the clock at zero."""
        self.now = 0.0

    def time(self) -> float:
        """Return the time, and move it on."""
        self.now += 31.0
        return self.now


def test_a_small_batch_size_flushes_often_and_logs_each_flush(index_settings, monkeypatch):
    """Check that a small batch size flushes often and logs each flush."""
    monkeypatch.setattr(build, "BATCH", 1)
    clock = Clock()
    monkeypatch.setattr(build.time, "time", clock.time)
    embedder = FakeEmbedder()
    lines = []
    report = build.build(index_settings, embedder, log=lines.append)
    assert [len(call) for call in embedder.calls] == [1] * 6
    assert (report.indexed, report.chunks_embedded, report.chunks_reused) == (4, 6, 0)
    assert len(lines) == 1
    assert lines[0].startswith("index: 3/4 notes, 4 chunks embedded, ")
    assert lines[0].endswith("s")
    database = store.connect(index_settings.db_path)
    try:
        assert store.counts(database)["vectors"] == 6
    finally:
        database.close()


def test_the_default_batch_embeds_everything_in_one_call(index_settings):
    """Check that the default batch embeds everything in one call."""
    embedder = FakeEmbedder()
    lines = []
    report = build.build(index_settings, embedder, log=lines.append)
    assert [len(call) for call in embedder.calls] == [6]
    assert report.chunks_embedded == 6 and lines == []
