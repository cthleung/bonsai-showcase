"""Build, search and serve the index of kept chats and memory notes.

python -m index <command>

    build [--rebuild] [--keep-server]
        Chunk the kept chats and memory notes and embed what changed since the last build.
        --rebuild deletes the index first (needed after changing the embedding model).
        --keep-server leaves the embedding server running afterwards.
    search "query" [--k 10] [--mode hybrid|vector|bm25] [--no-rerank] [--keep-server] [--json]
        Hybrid by default: BM25 plus vectors fused with RRF, then reranked. bm25 needs no server.
    serve [--stop | --status]
        Start both llama-server processes and leave them running (or stop the ones this package
        started, or show what's up). Searches are quicker with them already up.
    status
        Index counts, the model the vectors came from, and the last build time.

The index is BONSAI_STATE/index/index.sqlite. The vault is only read.
"""
from __future__ import annotations

import argparse
import json
import sys

from index import server, settings, store


def _print_result(result) -> None:
    """Print a search result for a person: the query, any notes, then one block per hit."""
    print(f'"{result.query}"  mode {result.mode}, score {result.score_kind}, {result.ms} ms')
    for note in result.notes:
        print(f"  note: {note}")
    if not result.hits:
        print("  no results")
    for number, hit in enumerate(result.hits, 1):
        turn = f" turn {hit.turn}" if hit.turn is not None else ""
        print(f"{number:>2}. {hit.score:<8} {hit.date}  {hit.title}{turn}")
        print(f"    {hit.path}")
        print(f"    {hit.snippet}")


def _make_parser() -> argparse.ArgumentParser:
    """Return the parser for the four commands and their flags."""
    parser = argparse.ArgumentParser(prog="python -m index", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)
    build_command = commands.add_parser("build")
    build_command.add_argument("--rebuild", action="store_true")
    build_command.add_argument("--keep-server", action="store_true")
    search_command = commands.add_parser("search")
    search_command.add_argument("query")
    search_command.add_argument("--k", type=int, default=10)
    search_command.add_argument("--mode", choices=("hybrid", "vector", "bm25"), default="hybrid")
    search_command.add_argument("--no-rerank", action="store_true")
    search_command.add_argument("--keep-server", action="store_true")
    search_command.add_argument("--json", action="store_true")
    serve_command = commands.add_parser("serve")
    serve_command.add_argument("--stop", action="store_true")
    serve_command.add_argument("--status", action="store_true")
    commands.add_parser("status")
    return parser


def _run_build(args: argparse.Namespace, index_settings: settings.Settings) -> int:
    """Bring the index in step with the vault and print what the build did."""
    from index.build import BuildError, build
    try:
        report = build(index_settings, rebuild=args.rebuild, keep_server=args.keep_server)
    except BuildError as error:
        print(f"index: {error}", file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    return 0


def _say_on_stderr(message: str) -> None:
    """Print a message on stderr."""
    print(message, file=sys.stderr)


def _run_search(args: argparse.Namespace, index_settings: settings.Settings) -> int:
    """Search the index and print the hits, for a person or as JSON.

    Under --json the server messages go to stderr, so stdout stays one JSON document.
    """
    from index.models import ModelError
    from index.search import as_json, search
    log = _say_on_stderr if args.json else print
    try:
        result = search(index_settings, args.query, args.mode, args.k,
                        rerank=not args.no_rerank, keep_server=args.keep_server, log=log)
    except (FileNotFoundError, ModelError) as error:
        print(f"index: {error}", file=sys.stderr)
        return 1
    print(as_json(result) if args.json else "", end="")
    if not args.json:
        _print_result(result)
    return 0


def _run_serve(args: argparse.Namespace, index_settings: settings.Settings) -> int:
    """Start both servers and leave them running, or stop them, or show their status."""
    if args.status:
        print(json.dumps(server.status(index_settings), indent=2))
        return 0
    if args.stop:
        for role in ("rerank", "embed"):
            outcome = ("stopped" if server.stop(index_settings, role)
                       else "not ours or not running")
            print(f"{role}: {outcome}")
        return 0
    ok = server.start(index_settings, "embed")
    embed_state = "up" if ok else "failed"
    print(f"embed: {embed_state} on {index_settings.embed_url}")
    if index_settings.rerank_model is not None:
        rerank_ok = server.start(index_settings, "rerank")
        rerank_state = "up" if rerank_ok else "failed"
        print(f"rerank: {rerank_state} on {index_settings.rerank_url}")
        ok = ok and rerank_ok
    return 0 if ok else 1


def _run_status(index_settings: settings.Settings) -> int:
    """Print the index's counts, the model its vectors came from and the last build time."""
    if not index_settings.db_path.exists():
        print(f"no index at {index_settings.db_path}")
        return 1
    database = store.connect(index_settings.db_path)
    print(json.dumps({**store.counts(database),
                      "embed_model": store.get_meta(database, "embed_model"),
                      "last_build": store.get_meta(database, "last_build"),
                      "path": str(index_settings.db_path)}, indent=2))
    database.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one index command, and return 0 when it worked and 1 when it failed."""
    args = _make_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    index_settings = settings.load()
    if args.cmd == "build":
        return _run_build(args, index_settings)
    if args.cmd == "search":
        return _run_search(args, index_settings)
    if args.cmd == "serve":
        return _run_serve(args, index_settings)
    if args.cmd == "status":
        return _run_status(index_settings)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
