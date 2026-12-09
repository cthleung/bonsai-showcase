"""The search tool: the index's hybrid search with a time limit, falling back to BM25.

- **bm25** runs straight away: it's SQLite only and needs no model.
- **hybrid** and **vector** run `index.search.search()` in a worker thread. Each llama-server gets
  `wait` seconds to come up (index/server.py stops one that misses it), and the whole search gets
  `wait + SEARCH_WAIT` seconds. When that runs out, or the models can't be used at all (no
  llama-server, the index built with another model, a lock another run is holding), the answer is
  a BM25 search and `notes` says why. A worker still running when the limit hits finishes in the
  background, and the next search goes straight to BM25 until it's done, so calls never pile up.
  Before a cold start the worker reads the GPU's free VRAM, and when the servers it would start
  don't fit, the answer is a BM25 search with a note saying so.
  A server the gateway starts is tied to the gateway's process (index/procs.py tie_to_me, one
  Windows job object per server), so it dies with the gateway however the gateway ends, unless the
  gateway has let go of it while another run still uses it (index/server.py release() unties it).
- Every hit goes through gateway/access.py first, so a note excluded, moved or deleted since the
  last index build never comes back. A hit whose file changed since the build (its sha256
  differs from the index row's), or whose chunk id a build has since given to another chunk, gets
  its title, date and snippet from the file as it is now, from the same turn; when that turn is
  gone the hit is dropped. Dropped hits are never counted or mentioned, so the answer can't tell
  anyone what an off-limits note holds.

Each search is logged to BONSAI_STATE/index/queries.jsonl like the CLI's, but only with the hits
the client gets.
"""
from __future__ import annotations

import dataclasses
import hashlib
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from gateway import access
from index import chunking, procs, search, server, vram
from index.models import ModelError
from index.server import ServerError
from index.settings import Settings

# Each llama-server gets this many seconds to start (a cold start took about 2 on 2026-11-19).
DEFAULT_WAIT = 20.0
# The search and the rerank get this many seconds on top of a server's start, so a model search
# waits `wait + SEARCH_WAIT` in all before it falls back to keywords.
SEARCH_WAIT = 15.0
MAX_K = 50
# Search asks for this many hits beyond k, so the ones the access check drops still leave k.
EXTRA = 10
# How long nvidia-smi gets to answer before the search goes ahead without a VRAM reading.
GPU_CHECK_WAIT = 5.0
# Free VRAM a cold start leaves over what the servers need, for the desktop growing while they
# load. Each server's own CUDA context is already in index/vram.py's measured need, so this stays
# small: the desktop alone left 12,477 MiB free on 2026-11-19, and the embedding and bge servers
# together need 5,937.
VRAM_HEADROOM_MIB = 500
# The fields of a hit the client sees, in the order the search tool's docstring lists them.
HIT_FIELDS = ("path", "title", "date", "turn", "source", "snippet", "score")


@dataclasses.dataclass(frozen=True)
class ChunkRow:
    """Hold one chunk's row as the index has it now, for the check against a hit."""

    sha256: str
    path: str
    turn: int | None
    part: int
    text: str


@dataclasses.dataclass
class ModelOutcome:
    """Hold what the model search's worker thread hands back: a result, an error or a VRAM note.

    The worker fills in one field, and _search_with_models() reads it only once the worker has
    finished, never after a time-out.
    """

    result: search.Result | None = None
    error: BaseException | None = None
    vram_note: str | None = None


@dataclasses.dataclass(frozen=True)
class SearchRequest:
    """Hold one checked search as run() hands it from step to step.

    `hit_count` is how many hits the client gets, and `hits_asked` how many the index is asked for,
    so the ones the access check drops still leave enough.
    """

    index_settings: Settings
    query: str
    mode: str
    hit_count: int
    hits_asked: int
    wait: float
    log: Callable[[str], None]


# A model search holds this while it runs, and one that timed out keeps it until it's done.
_busy = threading.Lock()


def _print_to_stderr(message: str) -> None:
    """Print a message on stderr, since stdout carries nothing but the MCP protocol."""
    print(message, file=sys.stderr, flush=True)


def _search_keywords(request: SearchRequest) -> search.Result:
    """Run a keyword search, which needs SQLite and no model.

    The query log is left to run(), so it holds only the hits the client gets.
    """
    return search.search(request.index_settings, request.query, "bm25", request.hits_asked,
                         log=request.log, log_queries=False)


def _read_chunk_rows(index_settings: Settings, chunk_ids: list[int]) -> dict[int, ChunkRow]:
    """Return each chunk id's row as it is now, from the index opened read-only.

    The path and text come along so _recheck_hit() can tell when a build has given the id to
    another chunk since the search read it.
    """
    if not chunk_ids:
        return {}
    database = sqlite3.connect(f"{index_settings.db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" * len(chunk_ids))
        return {row[0]: ChunkRow(*row[1:]) for row in database.execute(
            f"SELECT c.id, n.sha256, c.path, c.turn, c.part, c.text FROM chunks c "
            f"JOIN notes n ON n.path = c.path WHERE c.id IN ({placeholders})", chunk_ids)}
    finally:
        database.close()


def _recheck_hit(index_settings: Settings, hit: search.Hit, row: ChunkRow | None,
                 query_terms: list[str]) -> search.Hit | None:
    """Return the hit as the client may see it, or None when it has to be dropped.

    Only notes access.load() serves pass, and a hit that doesn't match its row is re-read from the
    file. Chunk ids are reused, so a build between the search and this check can give the hit's id
    to another chunk, whose row then carries the new note's sha256 while the hit still holds the
    old text.
    """
    try:
        note_path, text, _ = access.load(index_settings.vault, hit.path)
    except access.Refused:
        return None
    if row is None:
        return None
    # load() decodes strictly, so the same text means the same bytes the index hashed.
    same_note = hashlib.sha256(text.encode("utf-8")).hexdigest() == row.sha256
    same_chunk = row.path == hit.path and row.turn == hit.turn
    if same_note and same_chunk and search.snippet(row.text, query_terms) == hit.snippet:
        return hit
    # A row that now belongs to another chunk says nothing about which part the hit came from.
    part = row.part if same_chunk else None
    kind = "chat" if _is_under(note_path, chunking.CHATS_DIR) else "memory"
    path = Path(index_settings.vault) / note_path
    chunked_note = chunking.note_chunks(Path(index_settings.vault), path, kind, text)
    if chunked_note is None:
        return None
    same_turn = [candidate for candidate in chunked_note.chunks if candidate.turn == hit.turn]
    chunk = next((candidate for candidate in same_turn if candidate.part == part),
                 same_turn[0] if same_turn else None)
    if chunk is None:
        return None
    return dataclasses.replace(hit, path=note_path, title=chunked_note.title, date=chunk.date,
                               snippet=search.snippet(chunk.text, query_terms))


def _say_vram_short(index_settings: Settings, mode: str) -> str | None:
    """Return a note for the client when the GPU can't fit the servers this search would start.

    A hybrid search while another program fills the GPU would otherwise cold-start both servers
    (about 6 GB) on a card that's already nearly full. A computer with no nvidia-smi, or a reading
    that fails, goes ahead with None, the same as the index build's check.
    """
    roles = search.list_server_roles(index_settings, mode)
    try:
        reading = vram.gpu_memory(timeout=GPU_CHECK_WAIT)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    if reading is None:
        return None
    used, total = reading
    free = total - used
    if free >= _count_vram_needed(index_settings, roles):
        return None
    # Only now ask which servers are up already, since a refused connection on Windows takes
    # about 2 seconds a server, and every search the GPU has room for would pay it.
    cold_roles = [role for role in roles if not _is_warm(index_settings, role)]
    need = _count_vram_needed(index_settings, cold_roles)
    if not cold_roles or free >= need:
        return None
    return (f"the GPU has {free} MiB free and starting the search models needs about {need}: "
            "keyword search only")


def _is_warm(index_settings: Settings, role: str) -> bool:
    """Say whether the role's server is up, or another run is starting it already.

    A search joins a start under way instead of starting a second server, and the GPU reading
    already holds some of that server's memory, so counting it as cold would count it twice.
    """
    return server.is_starting(index_settings, role) or server.ready(index_settings, role)


def _count_vram_needed(index_settings: Settings, roles: list[str]) -> int:
    """Count the MiB of free VRAM starting these servers needs, headroom included."""
    return server.count_vram_needed(index_settings, roles) + VRAM_HEADROOM_MIB


def _is_under(note_path: str, folder) -> bool:
    """Say whether a vault-relative path sits inside a folder, ignoring case."""
    return note_path.lower().startswith(Path(folder).as_posix().lower() + "/")


def run(index_settings: Settings, query: str,
        k: int = 10,  # style: keep short-name - the search tool's k, which tests pass by keyword
        mode: str = "hybrid", wait: float = DEFAULT_WAIT, log=_print_to_stderr) -> dict:
    """Search the index for a client and return only the hits it may see.

    The model modes run on a worker thread with a time limit and fall back to BM25, so a slow or
    missing llama-server never stalls the client. It raises ValueError for an empty query or an
    unknown mode, and FileNotFoundError when this computer has no index yet.
    """
    # 1. Check the query, the mode and the hit count, and make sure there's an index to search.
    query = str(query or "").strip()
    if not query:
        raise ValueError("the query is empty")
    if mode not in search.MODES:
        raise ValueError(f"mode must be one of {', '.join(search.MODES)}")
    k = max(1, min(int(k), MAX_K))  # style: keep short-name - the search tool's k
    if not index_settings.db_path.exists():
        raise FileNotFoundError(
            "there's no search index on this computer yet: run `python -m index build`")
    request = SearchRequest(index_settings, query, mode, k, k + EXTRA, wait, log)

    # 2. Search the way the mode asks, by keyword when the models can't answer, with notes on why.
    result, notes = _search_with_fallback(request)

    # 3. Pass every hit through the access rules, and log only the hits the client gets.
    shown = _show_allowed_hits(request, result, notes)
    search.log_query(index_settings, shown, mode)
    return _make_answer(request, shown)


def _search_with_fallback(request: SearchRequest) -> tuple[search.Result, list[str]]:
    """Search the way the request's mode asks, and return the result with the gateway's notes.

    A keyword search stands in whenever the models can't be used or don't answer in time, so a
    slow or missing llama-server never keeps the client waiting, and the notes say why.
    """
    if request.mode == "bm25":
        return _search_keywords(request), []
    if not _busy.acquire(blocking=False):
        notes = ["an earlier search is still waiting on the models: keyword search only"]
        return _search_keywords(request), notes
    return _search_with_models(request)


def _search_with_models(request: SearchRequest) -> tuple[search.Result, list[str]]:
    """Run the model search on a worker thread, and return its result with the gateway's notes.

    The caller holds the lock, and the worker releases it. A time-out, a VRAM note or a model,
    server or OS error gives a keyword search and a note on why, and any other error, or a missing
    file, reaches the caller as it was raised.
    """
    outcome = ModelOutcome()
    worker = threading.Thread(target=_run_model_search, args=(request, outcome),
                              name="bonsai-search", daemon=True)
    worker.start()
    worker.join(request.wait + SEARCH_WAIT)
    if worker.is_alive():
        note = (f"the search models didn't answer within "
                f"{request.wait + SEARCH_WAIT:.0f}s: keyword search only")
    elif outcome.vram_note is not None:
        note = outcome.vram_note
    elif outcome.error is not None:
        model_error = outcome.error
        if not isinstance(model_error, (ModelError, ServerError, OSError)) \
                or isinstance(model_error, FileNotFoundError):
            raise model_error
        note = f"the search models couldn't be used ({model_error}): keyword search only"
    else:
        return outcome.result, []
    return _search_keywords(request), [note]


def _run_model_search(request: SearchRequest, outcome: ModelOutcome) -> None:
    """Run the model search and hand its result, its error or a VRAM note back in `outcome`.

    It runs on the worker thread and releases the lock itself, so a search that timed out keeps it
    until it really ends.
    """
    try:
        vram_note = _say_vram_short(request.index_settings, request.mode)
        if vram_note:
            outcome.vram_note = vram_note
            return
        outcome.result = search.search(request.index_settings, request.query, request.mode,
                                       request.hits_asked, log=request.log, wait=request.wait,
                                       tie=True, log_queries=False)
    # Every error goes back to _search_with_models(), which decides which ones reach the client.
    except BaseException as error:
        outcome.error = error
    finally:
        _busy.release()


def _show_allowed_hits(request: SearchRequest, result: search.Result,
                       notes: list[str]) -> search.Result:
    """Return the result with at most `hit_count` hits the client may see, and the notes.

    The index's own notes come after the gateway's, so a fallback is the first thing a client reads.
    """
    rows = _read_chunk_rows(request.index_settings, [hit.chunk_id for hit in result.hits])
    query_terms = search.terms(request.query)
    rechecked = (_recheck_hit(request.index_settings, raw_hit, rows.get(raw_hit.chunk_id),
                              query_terms)
                 for raw_hit in result.hits)
    hits = [hit for hit in rechecked if hit is not None][:request.hit_count]
    return dataclasses.replace(result, hits=hits, notes=notes + list(result.notes))


def _make_answer(request: SearchRequest, shown: search.Result) -> dict:
    """Return the answer the client gets, as the dict the search tool sends back as JSON."""
    return {
        "query": request.query,
        "mode_asked": request.mode,
        "mode_used": shown.mode,
        "score_kind": shown.score_kind,
        "notes": shown.notes,
        "hits": [_describe_hit(hit) for hit in shown.hits],
    }


def _describe_hit(hit: search.Hit) -> dict:
    """Return the fields of one hit the client sees, in the order the search tool lists them."""
    return {field: getattr(hit, field) for field in HIT_FIELDS}


def stop_abandoned_servers(index_settings: Settings) -> list[str]:
    """Stop the llama servers a killed run left behind, and say on stderr which ones stopped.

    A gateway killed on the Mac leaves its servers holding VRAM, since only Windows has a job
    object to take them along (index/server.py stop_abandoned). A failure is said on stderr and
    never stops the gateway, and the roles stopped come back for the tests. A servers.json entry
    that isn't a dict, or holds a pid that isn't a number, raises AttributeError or TypeError.
    """
    try:
        stopped = server.stop_abandoned(index_settings)
    except (ServerError, OSError, ValueError, TypeError, AttributeError,
            subprocess.SubprocessError) as error:
        _print_to_stderr(f"gateway: couldn't check for servers a killed run left behind "
                         f"({type(error).__name__}: {error})")
        return []
    for role in stopped:
        _print_to_stderr(f"gateway: stopped the {role} server a killed run left behind")
    return stopped


def shutdown(index_settings: Settings | None) -> None:
    """Release this process's hold on the llama servers as the gateway exits.

    A server with auto_stop on (never one from `python -m index serve` or `--keep-server`) stops
    when this process was its last user, even mid-start. One another run still uses (an index
    build, say) gets untied so this exit doesn't take it along. When a release fails, that
    server's job object is the only cleanup left.
    """
    if index_settings is None:
        return
    this_process = procs.identify_this_process()
    for role in server.ROLES:
        try:
            server.release(index_settings, role, this_process)
        except Exception as error:   # noqa: BLE001  exiting anyway; say why and carry on
            _print_to_stderr(f"gateway: couldn't release the {role} server "
                             f"({type(error).__name__}: {error})")
