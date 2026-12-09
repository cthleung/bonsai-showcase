"""`python -m index build`: bring the index in step with the vault.

1. List the notes the index covers (index/chunking.py), with `4 Archive/` left out.
2. A note whose mtime and size match its row is skipped without being read. A changed mtime with
   the same sha256 only updates the row. Anything else is re-chunked.
3. Rows for notes that are gone or now excluded (deleted, moved to an excluded folder, or with
   frontmatter that keeps them out) are deleted and committed before any server starts. When the
   exclusion rules or the chunker changed since the last build, every note is re-checked.
4. Re-chunked notes reuse the vector of any chunk whose text didn't change, and only the rest go
   to the embedding server, in batches. The database commits after every batch, so a stopped
   build loses at most one batch.

The vectors record which model made them (`meta.embed_model`). A build with a different model
refuses to run until `--rebuild` starts the index from scratch, so two models' vectors never mix.
The vault is only read.
"""
from __future__ import annotations

import datetime
import hashlib
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from index import chunking, store
from index.models import Embedder, LlamaEmbedder
from index.server import Servers, StartOptions
from index.settings import Settings

BATCH = 32          # Chunks per embedding request.


class BuildError(RuntimeError):
    """Say why a build stopped: another model's vectors, or no embedding server."""


@dataclass
class Report:
    """Count what one build did, for the summary it prints."""

    scanned: int = 0
    unchanged: int = 0
    touched: int = 0
    indexed: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    shortened: int = 0
    seconds: float = 0.0
    totals: dict = field(default_factory=dict)

    def lines(self) -> list[str]:
        """Return the summary `python -m index build` prints, one line per item."""
        return [
            f"notes scanned {self.scanned}: {self.indexed} indexed, "
            f"{self.unchanged + self.touched} unchanged, "
            f"{self.skipped} skipped, {self.deleted} removed",
            f"chunks embedded {self.chunks_embedded}, reused {self.chunks_reused}, "
            f"shortened to fit {self.shortened}",
            f"index now: {self.totals}",
            f"time {self.seconds:.1f}s",
        ]


def _sha(data: bytes) -> str:
    """Return the sha256 of a note file's bytes."""
    return hashlib.sha256(data).hexdigest()


@dataclass
class PlannedNote:
    """Hold one note plan() found to re-chunk, with the file facts its row in the index gets."""

    path: Path
    kind: str
    text: str
    mtime: float
    size: int
    sha256: str


def _row_matches_file(row, stat: os.stat_result) -> bool:
    """Say whether a note's row in the index has the mtime and size its file has now."""
    return row is not None and row["mtime"] == stat.st_mtime and row["size"] == stat.st_size


def plan(index_settings: Settings, database) -> tuple[list[PlannedNote], Report]:
    """Apply every exclusion, then return the notes to re-chunk and the report so far.

    The exclusions are applied and committed here, before any server work: rows for notes that
    are gone or now on EXCLUDED_PATHS (not in the scan), and for notes whose frontmatter now keeps
    them out (`excluded:`, a `type` on EXCLUDED_TYPES, or frontmatter that won't parse). So a
    build that later fails to start the embedding server, or fails mid-embed, has already removed
    them.

    When the rules changed since the last build, every note is re-read for this, even one whose
    file didn't change. When the chunker changed, every note is re-chunked.
    """
    report = Report()
    rows = store.note_rows(database)
    recheck = bool(rows) and store.get_meta(database, "rules") != chunking.rules_id()
    rechunk = bool(rows) and store.get_meta(database, "chunker") != chunking.CHUNKER_VERSION
    seen: set[str] = set()
    todo = []
    for path, kind in chunking.note_files(index_settings.vault):
        report.scanned += 1
        note_path = path.relative_to(index_settings.vault).as_posix()
        seen.add(note_path)
        stat = path.stat()
        row = rows.get(note_path)
        same_mtime_and_size = _row_matches_file(row, stat)
        if same_mtime_and_size and not recheck and not rechunk:
            report.unchanged += 1
            continue
        data = path.read_bytes()
        text = chunking.decode(data)
        if chunking.skip_reason(text):
            if row is not None:
                store.delete_note(database, note_path)
                report.deleted += 1
            report.skipped += 1
            continue
        sha = _sha(data)
        if row is not None and row["sha256"] == sha and not rechunk:
            if same_mtime_and_size:
                report.unchanged += 1
            else:
                store.touch_note(database, note_path, stat.st_mtime, stat.st_size)
                report.touched += 1
            continue
        todo.append(PlannedNote(path, kind, text, stat.st_mtime, stat.st_size, sha))
    for note_path in rows:
        if note_path not in seen:
            store.delete_note(database, note_path)
            report.deleted += 1
    store.set_meta(database, "rules", chunking.rules_id())
    database.commit()
    return todo, report


@dataclass
class _PendingNote:
    """Hold one chunked note waiting to be written: its notes-table row, chunks and vectors.

    A chunk whose vector is None still needs one from the embedder.
    """

    row: dict
    chunks: list[chunking.Chunk]
    vectors: list[bytes | None]


class _Indexer:
    """Chunk the planned notes, embed the chunks that need a vector and write them to the index.

    Notes wait until BATCH * 4 chunks need a vector, then go in together, so a stopped build loses
    at most what was waiting.
    """

    def __init__(self, vault: Path, database, embedder: Embedder, report: Report):
        """Remember the vault, the index, the embedder and the report, with nothing waiting yet."""
        self.vault, self.database, self.embedder, self.report = vault, database, embedder, report
        self.indexed_at = datetime.datetime.now().isoformat(timespec="seconds")
        self.pending: list[_PendingNote] = []
        self.waiting = 0

    def index_all(self, todo: list[PlannedNote], log) -> None:
        """Index every planned note, and log progress after a flush at most every 30 seconds."""
        started = last_log = time.time()
        for number, planned in enumerate(todo, 1):
            self.add(planned)
            if self.waiting < BATCH * 4:
                continue
            self.flush()
            if time.time() - last_log > 30:
                last_log = time.time()
                log(f"index: {number}/{len(todo)} notes, {self.report.chunks_embedded} chunks "
                    f"embedded, {last_log - started:.0f}s")
        self.flush()

    def add(self, planned: PlannedNote) -> None:
        """Chunk one note and queue it, reusing the vectors of the chunks that didn't change."""
        note_path = planned.path.relative_to(self.vault).as_posix()
        chunked_note = chunking.note_chunks(self.vault, planned.path, planned.kind, planned.text)
        if chunked_note is None:             # plan() already skips these; kept as a backstop
            store.delete_note(self.database, note_path)
            self.database.commit()
            self.report.skipped += 1
            return
        old = store.old_vectors(self.database, note_path)
        vectors = [old.get(chunk.text_hash) for chunk in chunked_note.chunks]
        self.report.chunks_reused += sum(vector is not None for vector in vectors)
        row = {"path": note_path, "kind": chunked_note.kind, "title": chunked_note.title,
               "date": chunked_note.date, "source": chunked_note.source,
               "visibility": chunked_note.visibility, "mtime": planned.mtime,
               "size": planned.size, "sha256": planned.sha256, "indexed_at": self.indexed_at}
        self.pending.append(_PendingNote(row, chunked_note.chunks, vectors))
        self.waiting += sum(vector is None for vector in vectors)
        self.report.indexed += 1

    def flush(self) -> None:
        """Embed every waiting chunk with no vector yet, then write the waiting notes and commit."""
        need = [(note_position, chunk_position)
                for note_position, pending_note in enumerate(self.pending)
                for chunk_position, vector in enumerate(pending_note.vectors) if vector is None]
        for start in range(0, len(need), BATCH):
            part = need[start:start + BATCH]
            batch_vectors = self.embedder.embed(
                [self.pending[note_position].chunks[chunk_position].text
                 for note_position, chunk_position in part])
            self.report.shortened += getattr(self.embedder, "shortened", 0)
            for (note_position, chunk_position), vector in zip(part, batch_vectors):
                self.pending[note_position].vectors[chunk_position] = store.pack(vector)
            self.report.chunks_embedded += len(part)
        for pending_note in self.pending:
            store.write_note(self.database, pending_note.row, pending_note.chunks,
                             pending_note.vectors)
        self.database.commit()
        self.pending, self.waiting = [], 0


@contextmanager
def _open_embedder(index_settings: Settings, embedder: Embedder | None, keep_server: bool,
                   log) -> Iterator[Embedder]:
    """Hand over the build's embedder, starting the embedding server when none was passed in.

    A server this starts is released once the build is done with it, and BuildError says it
    didn't start.
    """
    if embedder is not None:
        yield embedder
        return
    start_options = StartOptions(keep=keep_server, log=log)
    with Servers(index_settings, ["embed"], options=start_options) as servers:
        if not servers.up["embed"]:
            raise BuildError("the embedding server didn't start "
                             "(see BONSAI_STATE/index/llama-embed.log)")
        yield LlamaEmbedder(index_settings.embed_url)


def build(index_settings: Settings, embedder: Embedder | None = None, rebuild: bool = False,
          keep_server: bool = False, log=print) -> Report:
    """Bring the index in step with the vault and return what the build did.

    `rebuild` deletes the index first. Without an `embedder` it starts the embedding server for
    the build, and `keep_server` leaves it running afterwards. It raises BuildError when the index
    holds another model's vectors or the embedding server doesn't start.
    """
    started = time.time()
    if rebuild and index_settings.db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(index_settings.db_path) + suffix).unlink(missing_ok=True)
    database = store.connect(index_settings.db_path)
    try:
        # The exclusions are applied and committed first, whatever happens next.
        todo, report = plan(index_settings, database)
        have = store.get_meta(database, "embed_model")
        if have and have != index_settings.embed_model_id:
            raise BuildError(f"the index was built with {have}, "
                             f"not {index_settings.embed_model_id}; "
                             "run `python -m index build --rebuild` to start it again")
        if todo:
            store.set_meta(database, "embed_model", index_settings.embed_model_id)
            database.commit()
            with _open_embedder(index_settings, embedder, keep_server, log) as build_embedder:
                indexer = _Indexer(index_settings.vault, database, build_embedder, report)
                indexer.index_all(todo, log)
        # Recorded only once every note is chunked this way.
        store.set_meta(database, "chunker", chunking.CHUNKER_VERSION)
        report.totals = store.counts(database)
        report.seconds = time.time() - started
        store.set_meta(database, "last_build",
                       datetime.datetime.now().isoformat(timespec="seconds"))
        database.commit()
        return report
    finally:
        database.close()
