"""`python -m index search "query" [--k 10] [--mode hybrid|vector|bm25]`.

- **bm25:** SQLite FTS5 over the chunk text. The question is cut into words, each one quoted and
  joined with OR, so punctuation, `C++` or a stray AND can't break the query. When the question has
  Chinese, Japanese or Korean in it, the trigram table is searched too, and any CJK word under 3
  characters (which neither table can match) is found with a plain substring scan instead.
- **vector:** the question gets the Qwen3 query instruction, is embedded, and sqlite-vec returns
  the nearest chunks by cosine distance.
- **hybrid (default):** the top 50 of each list are fused with reciprocal rank fusion (k=60), the
  windows of one turn are folded together, and the top 30 (at most 2 from one note) go to the
  reranker, which sets the final order.

Each list keeps at most 3 chunks from one note before it's cut to 50, because a chat with 100
turns on one topic would otherwise fill a list and leave 3 notes after folding. Without a reranker
(none configured, or it fails the relevant-or-junk check) the RRF order stands, and the output says
so.

Results are folded to one per note (its best chunk, with the turn number), so one long chat can't
fill the list. Every search is logged to BONSAI_STATE/index/queries.jsonl.
"""
from __future__ import annotations

import datetime
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field

from index import store
from index.chunking import CJK_RX, has_cjk
from index.models import (Embedder, LlamaEmbedder, LlamaReranker, ModelError, Reranker,
                          reranker_works)
from index.server import Servers, StartOptions
from index.settings import Settings

MODES = ("hybrid", "vector", "bm25")
LIST_DEPTH = 50        # Each list goes this deep into the fusion.
FETCH_DEPTH = 300      # Each list reads this many chunks before the per-note cap.
# At most this many chunks of one note go in a list, so one long chat can't fill it.
PER_NOTE = 3
RRF_K = 60
RERANK_TOP = 30
RERANK_PER_NOTE = 2
STOPWORDS = set("""a an and are as at be but by can did do does for from had has have how i i'd
i'm i've if in is it it's me my of on or so that the their them then there these they this to was
we were what when where which who why will with would you your about any did ever""".split())


@dataclass
class Hit:
    """Hold one search result: a note, its best turn, a snippet and the score."""

    path: str
    title: str
    date: str
    turn: int | None
    source: str
    snippet: str
    score: float
    chunk_id: int = 0


@dataclass
class Result:
    """Hold a search's hits, with the mode that really ran and how the hits were scored."""

    query: str
    mode: str
    hits: list[Hit]
    score_kind: str                     # rerank | rrf | bm25 | cosine
    notes: list[str] = field(default_factory=list)   # Fallbacks and anything else worth saying.
    ms: int = 0


# --- the query ------------------------------------------------------------------------------

def terms(query: str) -> list[str]:
    """Return the question's words in lower case, in order, without stopwords or repeats."""
    words = re.findall(r"[\w][\w'+#.-]*", query.lower())
    kept = []
    for word in words:
        word = word.strip("'.-")
        if word and word not in STOPWORDS and word not in kept:
            kept.append(word)
    return kept


def _quote(term: str) -> str:
    """Quote a word for FTS5, so punctuation or a stray AND in it can't break the query."""
    return '"' + term.replace('"', '""') + '"'


def fts_query(query_terms: list[str]) -> str:
    """Join the words into one FTS5 query that matches any of them."""
    return " OR ".join(_quote(term) for term in query_terms)


def cjk_terms(query_terms: list[str]) -> tuple[list[str], list[str]]:
    """Split the words' CJK runs by length, for the two ways a CJK word is searched.

    It returns the runs of 3 or more characters, for the trigram table, then the shorter ones,
    for the substring scan.
    """
    runs = []
    for term in query_terms:
        runs += re.findall(f"{CJK_RX.pattern}+", term)
    return ([cjk_run for cjk_run in runs if len(cjk_run) >= 3],
            [cjk_run for cjk_run in runs if len(cjk_run) < 3])


# --- the lists ------------------------------------------------------------------------------

def cap_per_note(database: sqlite3.Connection, ranked: list[tuple[int, float]],
                 per_note: int = PER_NOTE, depth: int = LIST_DEPTH) -> list[tuple[int, float]]:
    """Keep at most `per_note` chunks from any one note, then the top `depth`."""
    if not ranked:
        return ranked
    placeholders = ",".join("?" * len(ranked))
    note_paths = {row[0]: row[1] for row in database.execute(
        f"SELECT id, path FROM chunks WHERE id IN ({placeholders})",
        [chunk_id for chunk_id, _ in ranked])}
    seen: dict[str, int] = {}
    capped = []
    for chunk_id, score in ranked:
        note_path = note_paths.get(chunk_id)
        if note_path is None or seen.get(note_path, 0) >= per_note:
            continue
        seen[note_path] = seen.get(note_path, 0) + 1
        capped.append((chunk_id, score))
        if len(capped) >= depth:
            break
    return capped


def bm25_list(database: sqlite3.Connection, table: str, match_query: str, depth: int = FETCH_DEPTH,
              notes: list[str] | None = None) -> list[tuple[int, float]]:
    """Return an FTS5 table's best matches for a query, as (chunk id, score), best first.

    A query FTS5 refuses gives an empty list, and the error goes into `notes`, so the output and
    queries.jsonl show it instead of it vanishing.
    """
    if not match_query:
        return []
    try:
        rows = database.execute(f"SELECT rowid, bm25({table}) AS s FROM {table} "
                                f"WHERE {table} MATCH ? ORDER BY s LIMIT ?",
                                (match_query, depth)).fetchall()
    except sqlite3.OperationalError as error:
        if notes is not None:
            notes.append(f"{table} query failed ({error}): that keyword list is empty")
        return []
    return [(row[0], -row[1]) for row in rows]


def substring_list(database: sqlite3.Connection, term: str,
                   depth: int = FETCH_DEPTH) -> list[tuple[int, float]]:
    """Return the chunks that hold a term as plain text, the most copies first, then the newest.

    It finds the CJK words under 3 characters, which neither FTS5 table can match.
    """
    rows = database.execute(
        "SELECT id, (length(text) - length(replace(text, ?, ''))) / ? AS n FROM chunks "
        "WHERE instr(text, ?) > 0 ORDER BY n DESC, date DESC LIMIT ?",
        (term, len(term), term, depth)).fetchall()
    return [(row[0], float(row[1])) for row in rows]


def keyword_lists(database: sqlite3.Connection, query: str,
                  notes: list[str] | None = None) -> list[list[tuple[int, float]]]:
    """Return the keyword lists for a question, each capped per note, leaving out empty ones.

    BM25 always runs. A question with CJK in it adds the trigram table and a substring scan for
    each short CJK word.
    """
    query_terms = terms(query)
    lists = [bm25_list(database, "chunks_fts", fts_query(query_terms), notes=notes)]
    if has_cjk(query):
        long_runs, short_runs = cjk_terms(query_terms)
        lists.append(bm25_list(database, "chunks_tri", fts_query(long_runs), notes=notes))
        for term in short_runs:
            lists.append(substring_list(database, term))
    return [cap_per_note(database, ranked_list) for ranked_list in lists if ranked_list]


def vector_list(database: sqlite3.Connection, query_vector: list[float],
                depth: int = FETCH_DEPTH) -> list[tuple[int, float]]:
    """Return the chunks nearest a query vector, capped per note, as (chunk id, similarity)."""
    rows = database.execute("SELECT chunk_id, distance FROM chunks_vec "
                            "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                            (store.pack(query_vector), depth)).fetchall()
    return cap_per_note(database, [(row[0], 1.0 - row[1]) for row in rows])


def rrf(lists: list[list[tuple[int, float]]], rank_offset: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists with reciprocal rank fusion, and return (chunk id, score), best first."""
    scores: dict[int, float] = {}
    for ranked_list in lists:
        for rank, (chunk_id, _) in enumerate(ranked_list, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank_offset + rank)
    return sorted(scores.items(), key=lambda chunk_and_score: -chunk_and_score[1])


# --- folding and snippets -------------------------------------------------------------------

def _rows(database: sqlite3.Connection, chunk_ids: list[int]) -> dict[int, sqlite3.Row]:
    """Return the chunks table's rows for these chunk ids, by id."""
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" * len(chunk_ids))
    return {row["id"]: row
            for row in database.execute(f"SELECT * FROM chunks WHERE id IN ({placeholders})",
                                        chunk_ids)}


def fold(ranked: list[tuple[int, float]], rows: dict[int, sqlite3.Row],
         key) -> list[tuple[int, float]]:
    """Keep the first (best) chunk for each key, in order."""
    seen, kept = set(), []
    for chunk_id, score in ranked:
        row = rows.get(chunk_id)
        if row is None:
            continue
        fold_key = key(row)
        if fold_key in seen:
            continue
        seen.add(fold_key)
        kept.append((chunk_id, score))
    return kept


def snippet(text: str, query_terms: list[str], width: int = 260) -> str:
    """Return about `width` characters of a chunk, from a little before the earliest query word.

    It starts at whichever of the query's words turns up first in the text.

    The chunk's first line, the `[source | date | title]` prefix, is left out, and "..." marks
    text cut off at either end.
    """
    body = text.split("\n", 1)[1] if "\n" in text else text
    flat = " ".join(body.split())
    low = flat.lower()
    found_at = (low.find(term) for term in query_terms)
    pos = min((found for found in found_at if found >= 0), default=-1)
    if pos < 0:
        return flat[:width] + ("..." if len(flat) > width else "")
    start = max(0, pos - 80)
    excerpt = flat[start:start + width]
    return ("..." if start else "") + excerpt + ("..." if start + width < len(flat) else "")


# --- search ---------------------------------------------------------------------------------

def run(database: sqlite3.Connection, query: str, mode: str = "hybrid", limit: int = 10,
        embedder: Embedder | None = None, reranker: Reranker | None = None) -> Result:
    """Run the search itself, with the models passed in (None means not available).

    A missing or failing model makes the search fall back (hybrid to keywords, a reranked list to
    RRF order), and the result's notes say so. A vector search with no working embedder raises
    ModelError instead.
    """
    started = time.time()
    notes: list[str] = []
    query_terms = terms(query)
    # 1. Fall back to keywords when a mode that needs vectors has no embedder.
    mode_used = _pick_mode(mode, embedder, notes)
    # 2. Make the vector and keyword lists, falling back to keywords if the query won't embed.
    vector_ranked, keyword_ranked, mode_used = _make_lists(database, query, mode_used, embedder,
                                                           notes)
    # 3. Rank by cosine alone, by one BM25 list alone, or by every list fused with RRF.
    ranked, kind = _rank(mode_used, vector_ranked, keyword_ranked)
    # 4. Fold the windows of one turn together.
    rows = _rows(database, [chunk_id for chunk_id, _ in ranked])
    ranked = fold(ranked, rows, lambda row: (row["path"], row["turn"]))
    # 5. Rerank the top of a hybrid list, keeping the RRF order when the reranker fails.
    if mode_used == "hybrid" and reranker is None:
        notes.append("no reranker: RRF order")
    elif mode_used == "hybrid":
        top = cap_per_note(database, ranked, RERANK_PER_NOTE, RERANK_TOP)
        reranked = _rerank(query, top, rows, reranker, notes)
        if reranked is not None:
            ranked, kind = reranked, "rerank"
    # 6. Fold to one hit per note and keep the top `limit`.
    ranked = fold(ranked, rows, lambda row: row["path"])[:limit]
    hits = _make_hits(ranked, rows, query_terms)
    return Result(query, mode_used, hits, kind, notes, int((time.time() - started) * 1000))


def _pick_mode(mode: str, embedder: Embedder | None, notes: list[str]) -> str:
    """Return the mode a search can run, which is keywords when vectors are needed and missing.

    A vector search with no embedder raises ModelError instead, and a hybrid one says so in
    `notes`.
    """
    if mode not in ("vector", "hybrid") or embedder is not None:
        return mode
    if mode == "vector":
        raise ModelError("vector search needs the embedding server, and it isn't available")
    notes.append("embedding server not available: keyword search only")
    return "bm25"


def _make_lists(database: sqlite3.Connection, query: str, mode: str, embedder: Embedder | None,
                notes: list[str]) -> tuple[list[tuple[int, float]],
                                           list[list[tuple[int, float]]], str]:
    """Return the vector list, the keyword lists and the mode that really ran.

    A hybrid search whose query won't embed goes on with keywords alone, and says so in `notes`.
    A vector search that won't embed raises.
    """
    vector_ranked: list[tuple[int, float]] = []
    if mode in ("vector", "hybrid"):
        try:
            vector_ranked = vector_list(database, embedder.embed_query(query))
        except ModelError as error:
            if mode == "vector":
                raise
            notes.append(f"embedding the query failed ({error}): keyword search only")
            mode = "bm25"
    keyword_ranked = keyword_lists(database, query, notes) if mode in ("bm25", "hybrid") else []
    return vector_ranked, keyword_ranked, mode


def _rank(mode: str, vector_ranked: list[tuple[int, float]],
          keyword_ranked: list[list[tuple[int, float]]]) -> tuple[list[tuple[int, float]], str]:
    """Return the chunks in this mode's order, with the kind of score they carry."""
    if mode == "vector":
        return vector_ranked, "cosine"
    if mode == "bm25" and len(keyword_ranked) == 1:
        return keyword_ranked[0], "bm25"
    if mode == "bm25":
        return rrf(keyword_ranked), "rrf"
    return rrf(keyword_ranked + [vector_ranked]), "rrf"


def _rerank(query: str, top: list[tuple[int, float]], rows: dict[int, sqlite3.Row],
            reranker: Reranker, notes: list[str]) -> list[tuple[int, float]] | None:
    """Return the top chunks in the reranker's order, best first, or None when it fails.

    A failure goes into `notes`, and the caller keeps the RRF order.
    """
    try:
        scores = [float(score) for score in
                  reranker.rerank(query, [rows[chunk_id]["text"] for chunk_id, _ in top])]
        if len(scores) != len(top):
            raise ModelError(f"{len(scores)} scores for {len(top)} documents")
        return sorted(zip([chunk_id for chunk_id, _ in top], scores),
                      key=lambda chunk_and_score: -chunk_and_score[1])
    except (ModelError, KeyError, TypeError, ValueError) as error:
        notes.append(f"reranker failed ({error}): RRF order")
        return None


def _make_hits(ranked: list[tuple[int, float]], rows: dict[int, sqlite3.Row],
               query_terms: list[str]) -> list[Hit]:
    """Return a Hit for each ranked chunk, with a snippet from around the query's words."""
    hits = []
    for chunk_id, score in ranked:
        row = rows[chunk_id]
        hits.append(Hit(row["path"], row["title"], row["date"], row["turn"], row["source"],
                        snippet(row["text"], query_terms), round(float(score), 4), chunk_id))
    return hits


def log_query(index_settings: Settings, result: Result, asked_mode: str) -> None:
    """Add one line about a search to queries.jsonl, with the modes asked for and used."""
    index_settings.index_dir.mkdir(parents=True, exist_ok=True)
    line = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), "query": result.query,
            "mode": asked_mode, "mode_used": result.mode, "score": result.score_kind,
            "notes": result.notes, "ms": result.ms,
            "top": [{"path": hit.path, "turn": hit.turn, "score": hit.score}
                    for hit in result.hits]}
    with open(index_settings.query_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def list_server_roles(index_settings: Settings, mode: str, rerank: bool = True) -> list[str]:
    """List the llama servers a search in this mode starts, so a caller can check them first.

    The gateway checks free VRAM for these before a cold start (gateway/searching.py).
    """
    roles = []
    if mode in ("vector", "hybrid"):
        roles.append("embed")
    if mode == "hybrid" and rerank and index_settings.rerank_model is not None:
        roles.append("rerank")
    return roles


def search(s: Settings, query: str, mode: str = "hybrid", limit: int = 10, rerank: bool = True,
           keep_server: bool = False, log=print, wait: float = 120.0, tie: bool = False,
           log_queries: bool = True) -> Result:
    """Open the index, start the servers this mode needs, search, and log the query.

    The servers stop afterwards unless they were already running or keep_server is set. `wait` is
    how long each server gets to come up before it's stopped and the search goes on without it,
    and `tie` ties a server this search starts to this process (index/server.py start()).
    `log_queries=False` leaves the logging to a caller that filters the hits first (the gateway),
    so the log holds only what was handed on.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not s.db_path.exists():
        raise FileNotFoundError(f"no index at {s.db_path}: run `python -m index build` first")
    database = store.connect(s.db_path)
    if mode in ("vector", "hybrid"):
        have = store.get_meta(database, "embed_model")
        if have and have != s.embed_model_id:
            database.close()
            raise ModelError(f"the index was built with {have}, but the configured model is "
                             f"{s.embed_model_id}; vectors from two models can't be compared. "
                             "Use --mode bm25, or run `python -m index build --rebuild`")
    roles = list_server_roles(s, mode, rerank)
    start_options = StartOptions(keep=keep_server, log=log, wait=wait, tie=tie)
    try:
        with Servers(s, roles, options=start_options) as servers:
            embedder = LlamaEmbedder(s.embed_url) if servers.up.get("embed") else None
            if "rerank" in roles:
                reranker, extra = _find_working_reranker(s.rerank_url, servers.up.get("rerank"))
            else:
                reranker, extra = None, _say_why_no_reranker(mode, rerank)
            result = run(database, query, mode, limit, embedder, reranker)
            result.notes = _merge_notes(extra, result.notes)
        if log_queries:
            log_query(s, result, mode)
        return result
    finally:
        database.close()


def _find_working_reranker(url: str, is_up: bool | None) -> tuple[Reranker | None, list[str]]:
    """Return the reranker server at `url` when it's up and passes the relevant-or-junk check.

    Otherwise it returns None, with a note that says why and that the RRF order stands.
    """
    if not is_up:
        return None, ["reranker server not available: RRF order"]
    llama_reranker = LlamaReranker(url)
    try:
        works, good, junk = reranker_works(llama_reranker)
        if works:
            return llama_reranker, []
        return None, [f"reranker failed the relevant-or-junk check ({good:.3g} vs {junk:.3g}): "
                      "RRF order"]
    except (ModelError, KeyError, TypeError, ValueError) as error:
        return None, [f"reranker check failed ({error}): RRF order"]


def _say_why_no_reranker(mode: str, rerank: bool) -> list[str]:
    """Return the note a hybrid search gives when it started no reranker, or no note."""
    if mode != "hybrid":
        return []
    return ["reranking off" if not rerank else "no reranker model configured"]


def _merge_notes(reranker_notes: list[str], run_notes: list[str]) -> list[str]:
    """Put search()'s reranker notes first, dropping run()'s "no reranker" note when they're there.

    The reranker notes already say why there was no reranker, so run()'s note would repeat it.
    """
    return reranker_notes + [note for note in run_notes
                             if not (reranker_notes and note.startswith("no reranker"))]


def as_json(result: Result) -> str:
    """Return a search result as JSON, the way `python -m index search --json` prints it."""
    return json.dumps(asdict(result), ensure_ascii=False, indent=2)
