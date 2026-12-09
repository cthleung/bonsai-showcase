"""The index file: one SQLite database with FTS5, a trigram FTS5 table and sqlite-vec vectors.

Tables:
    meta        key/value: the embedding model and dims the vectors came from
    notes       one row per indexed note: path, mtime, size, sha256, title, date, kind, source
    chunks      one row per chunk: path, turn, part, date, source, title, visibility, text, hash
    chunks_fts  FTS5 over chunks.text (unicode61 with diacritics removed): BM25 for most text
    chunks_tri  FTS5 over chunks.text with the trigram tokenizer: Chinese, Korean and partial words
    chunks_vec  sqlite-vec vec0, float[1024] with cosine distance, keyed by chunk id

The FTS tables are ordinary FTS5 tables holding their own copy of the text, keyed by the chunk id
as rowid and kept in step by hand (inserted and deleted with the chunk). Vectors for a chunk whose
text didn't change are reused when a note is re-indexed, so a chat that gains one turn only embeds
that turn.
"""
from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from index.chunking import Chunk
from index.settings import EMBED_DIMS

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS notes (
    path TEXT PRIMARY KEY, kind TEXT, title TEXT, date TEXT, source TEXT, visibility TEXT,
    mtime REAL, size INTEGER, sha256 TEXT, chunks INTEGER, indexed_at TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, path TEXT, kind TEXT, source TEXT, title TEXT, date TEXT,
    turn INTEGER, part INTEGER, visibility TEXT, text TEXT, text_hash TEXT);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks(text_hash);
CREATE INDEX IF NOT EXISTS chunks_date ON chunks(date);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_tri USING fts5(text, tokenize='trigram');
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY, embedding float[{EMBED_DIMS}] distance_metric=cosine);
"""


def pack(vec: list[float]) -> bytes:
    """Pack a vector into the float32 bytes sqlite-vec stores."""
    return struct.pack(f"{len(vec)}f", *vec)


def connect(path: Path) -> sqlite3.Connection:
    """Open the index file with sqlite-vec loaded and every table in place, making it if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.row_factory = sqlite3.Row
    database.enable_load_extension(True)
    sqlite_vec.load(database)
    database.enable_load_extension(False)
    database.execute("PRAGMA journal_mode=WAL")
    database.executescript(SCHEMA)
    return database


def get_meta(database: sqlite3.Connection, key: str) -> str | None:
    """Return one value from the meta table, or None when it isn't set."""
    row = database.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(database: sqlite3.Connection, key: str, value: str) -> None:
    """Set one value in the meta table, replacing any value it had."""
    database.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
               "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
               (key, value))


def note_rows(database: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    """Return every row of the notes table, by the note's path."""
    return {row["path"]: row for row in database.execute("SELECT * FROM notes")}


def old_vectors(database: sqlite3.Connection, path: str) -> dict[str, bytes]:
    """Return each of a note's current chunks' packed vectors, by the chunk's text hash.

    A re-indexed note looks its chunks up here, so a chunk whose text didn't change keeps its
    vector.
    """
    rows = database.execute(
        "SELECT c.text_hash AS h, v.embedding AS e "
        "FROM chunks c JOIN chunks_vec v ON v.chunk_id = c.id "
        "WHERE c.path = ?", (path,))
    return {row["h"]: row["e"] for row in rows}


def delete_note(database: sqlite3.Connection, path: str) -> None:
    """Delete a note and its chunks from every table, the FTS and vector tables included."""
    chunk_ids = [row["id"]
                 for row in database.execute("SELECT id FROM chunks WHERE path=?", (path,))]
    for chunk_id in chunk_ids:
        database.execute("DELETE FROM chunks_fts WHERE rowid=?", (chunk_id,))
        database.execute("DELETE FROM chunks_tri WHERE rowid=?", (chunk_id,))
        database.execute("DELETE FROM chunks_vec WHERE chunk_id=?", (chunk_id,))
    database.execute("DELETE FROM chunks WHERE path=?", (path,))
    database.execute("DELETE FROM notes WHERE path=?", (path,))


def write_note(database: sqlite3.Connection, note: dict, chunks: list[Chunk],
               vectors: list[bytes]) -> None:
    """Replace one note's rows, where `vectors[i]` is the packed vector for `chunks[i]`."""
    assert len(chunks) == len(vectors)
    delete_note(database, note["path"])
    database.execute(
        "INSERT INTO notes(path, kind, title, date, source, visibility, mtime, size, sha256, "
        "chunks, indexed_at) "
        "VALUES(:path, :kind, :title, :date, :source, :visibility, :mtime, :size, :sha256, "
        ":chunks, :indexed_at)",
        {**note, "chunks": len(chunks)})
    for chunk, vector in zip(chunks, vectors):
        cursor = database.execute(
            "INSERT INTO chunks(path, kind, source, title, date, turn, part, visibility, text, "
            "text_hash) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (chunk.path, chunk.kind, chunk.source, chunk.title, chunk.date, chunk.turn,
             chunk.part, chunk.visibility, chunk.text, chunk.text_hash))
        chunk_id = cursor.lastrowid
        database.execute("INSERT INTO chunks_fts(rowid, text) VALUES(?, ?)", (chunk_id, chunk.text))
        database.execute("INSERT INTO chunks_tri(rowid, text) VALUES(?, ?)", (chunk_id, chunk.text))
        database.execute("INSERT INTO chunks_vec(chunk_id, embedding) VALUES(?, ?)",
                         (chunk_id, vector))



def touch_note(database: sqlite3.Connection, path: str, mtime: float, size: int) -> None:
    """Update a note's mtime and size when its file changed but its contents didn't."""
    database.execute("UPDATE notes SET mtime=?, size=? WHERE path=?", (mtime, size, path))


def counts(database: sqlite3.Connection) -> dict[str, int]:
    """Count the notes, chunks and vectors in the index, plus the notes of each kind."""
    totals = {"notes": database.execute("SELECT count(*) FROM notes").fetchone()[0],
              "chunks": database.execute("SELECT count(*) FROM chunks").fetchone()[0],
              "vectors": database.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]}
    for row in database.execute("SELECT kind, count(*) AS n FROM notes GROUP BY kind"):
        totals[f"notes_{row['kind']}"] = row["n"]
    return totals
