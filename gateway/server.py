"""The MCP server: three read-only tools over stdio, for your own trusted agents.

    python -m gateway [--env-file PATH]

    search(query, k=10, mode="hybrid")   the index's hybrid search (gateway/searching.py)
    read_note(path, start=0)             one vault note's text (gateway/access.py)
    recent(days=2, limit=20)             chats and memory notes changed lately, newest first

**Settings come from one file only:** the `.env` next to this code, or `--env-file`. Environment
variables are ignored on purpose, because Claude Code starts the server with the environment of
whatever project it's in, and that must never repoint the vault, the state folder or the
llama-server (index/settings.py `environ=False`). The file is read on every call, so a change needs
no restart. BONSAI_GATEWAY_WAIT in it sets how long each llama-server gets to start (seconds,
default 20).

Every call is logged as one strict JSON line in BONSAI_STATE/gateway/calls.jsonl: the tool, its
arguments, how many results, the time in ms, and the error (for a refusal, the real reason, which
the client never sees). Nothing but the protocol goes to stdout; messages go to stderr.

The tools run on worker threads that are given up on when the client goes away, so the server
exits as soon as stdin closes, releasing its llama servers on the way out. As it starts, it stops
any server a killed run left behind with nobody using it (gateway/searching.py
stop_abandoned_servers), which matters on the Mac, where nothing else cleans up after a kill.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from common import config
from common.config import ConfigError
from gateway import access, searching
import index.settings

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)

INSTRUCTIONS = """Bonsai is the user's personal store: captured AI chats (ChatGPT, Claude Code, \
Copilot, Codex) and memory and profile notes, in an Obsidian vault. Use `search` for \
"what have I said about X" questions, `read_note` to open a hit, and `recent` for what changed \
in the last few days. Everything is read-only. Some folders are off limits and are refused \
on purpose."""

# main() sets this from --env-file.
ENV_FILE: Path = config.ENV_FILE
# Each call keeps its settings here, so main() can release the llama servers on the way out.
_last_settings = None


@dataclass(frozen=True)
class ToolCall:
    """Hold what the call log needs about one tool call: the tool, its arguments and its start."""

    tool: str
    args: dict
    started: float


def _print_to_stderr(message: str) -> None:
    """Print a message on stderr, since stdout carries nothing but the MCP protocol."""
    print(message, file=sys.stderr, flush=True)


def _load_settings():
    """Load the settings from the settings file alone, and keep them for the exit.

    Environment variables are ignored, so the project Claude Code starts the server in can never
    repoint the vault. A broken setup reaches the client as a ToolError.
    """
    global _last_settings
    try:
        index_settings = index.settings.load(ENV_FILE, environ=False)
    except (ConfigError, ValueError) as error:
        raise ToolError(f"bonsai isn't set up on this computer: {error}") from None
    _last_settings = index_settings
    return index_settings


def _read_server_wait() -> float:
    """Return the seconds each llama-server gets to start, from BONSAI_GATEWAY_WAIT.

    It's read on every call, so a change needs no restart. A missing or broken value gives the
    default, and the rest is kept between 0.5 and 600 seconds.
    """
    raw = config.read_env_file(ENV_FILE).get("BONSAI_GATEWAY_WAIT", "").strip()
    try:
        seconds = float(raw) if raw else searching.DEFAULT_WAIT
    except ValueError:
        return searching.DEFAULT_WAIT
    return min(max(0.5, seconds), 600.0) if math.isfinite(seconds) else searching.DEFAULT_WAIT


def _require_finite(name: str, value: float) -> float:
    """Return the value as a float, or raise ValueError when it's NaN or infinite."""
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _make_json_safe(value):
    """Return the arguments as strict JSON can hold them, so every call log line stays strict JSON.

    A NaN or infinity becomes its name as a string, and anything else JSON can't hold becomes its
    repr.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(key): _make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _log_call(index_settings, call: ToolCall, results: int | None, error: str | None) -> None:
    """Add one line about a call to BONSAI_STATE/gateway/calls.jsonl.

    A log that can't be written is said on stderr and never fails the call.
    """
    milliseconds = int((time.time() - call.started) * 1000)
    entry = {"ts": datetime.now().isoformat(timespec="seconds"), "tool": call.tool,
             "args": _make_json_safe(call.args), "results": results, "ms": milliseconds}
    if error:
        entry["error"] = error
    try:
        folder = index_settings.state / "gateway"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "calls.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError) as write_error:
        _print_to_stderr(f"gateway: couldn't write the call log: {write_error}")


def _run_tool(tool: str, args: dict, tool_body, count_results, refuse_all: bool = False) -> Any:
    """Run one tool with its settings, log it, and turn expected failures into tool errors.

    With `refuse_all` (read_note), every failure, whatever it was, reaches the client as the one
    fixed refusal, and the real reason goes to the call log or stderr.
    """
    if refuse_all:
        try:
            return _run_tool(tool, args, tool_body, count_results)
        except ToolError as error:
            if str(error) != access.REFUSED:
                _print_to_stderr(f"gateway: {tool} refused after: {error}")
            raise ToolError(access.REFUSED) from None
    call = ToolCall(tool, args, time.time())
    index_settings = None

    def log_result(results, failure=None):
        """Log the call when the settings have loaded, since they say where the log goes."""
        if index_settings is not None:
            _log_call(index_settings, call, results, failure)

    try:
        index_settings = _load_settings()
        result = tool_body(index_settings)
        log_result(count_results(result))
        return result
    except access.Refused as error:
        log_result(0, f"refused: {error.reason}")
        raise ToolError(str(error)) from None
    except (ValueError, FileNotFoundError) as error:
        log_result(0, str(error))
        raise ToolError(str(error)) from None
    except ToolError as error:
        log_result(0, str(error))
        raise
    except Exception as error:
        log_result(0, f"{type(error).__name__}: {error}")
        _print_to_stderr(f"gateway: {tool} failed: {type(error).__name__}: {error}")
        raise ToolError(f"{tool} failed ({type(error).__name__})") from None


async def _run_off_thread(blocking_call):
    """Run a blocking tool on a worker thread that's abandoned if the client goes away.

    A search waiting on the models then never keeps the server alive after stdin closes.
    """
    return await anyio.to_thread.run_sync(blocking_call, abandon_on_cancel=True)


def build() -> MCPServer:
    """Build the MCP server with its three read-only tools.

    The tools' parameters and docstrings are the schema clients see, so they never change.
    """
    app = MCPServer("bonsai", instructions=INSTRUCTIONS, log_level="WARNING")

    @app.tool(annotations=READ_ONLY, structured_output=False)
    async def search(query: str, k: int = 10,  # style: keep short-name - renaming it breaks clients
                     mode: str = "hybrid") -> dict:
        # style: keep missing-blank-line-after-summary - tool schema (the user, 2026-11-25)
        # style: keep new-line-after-last-paragraph - tool schema (the user, 2026-11-25)
        """Search the user's captured chats and memory notes. `mode` is hybrid (keywords plus
        meaning, reranked: the default), vector, or bm25 (keywords only, instant). When the local
        models aren't available in time, the search falls back to keywords and `notes` says so.
        Each hit has path, title, date, turn (the chat turn, or null for a memory note), source,
        snippet and score. Open a hit with read_note(path)."""
        args = {"query": query, "k": k, "mode": mode}
        wait = _read_server_wait()
        return await _run_off_thread(functools.partial(
            _run_tool, "search", args, lambda index_settings: searching.run(
                index_settings, query, k, mode, wait=wait, log=_print_to_stderr),
            lambda result: len(result["hits"])))

    @app.tool(annotations=READ_ONLY, structured_output=False)
    async def read_note(path: str, start: int = 0) -> dict:
        # style: keep missing-blank-line-after-summary - tool schema (the user, 2026-11-25)
        # style: keep new-line-after-last-paragraph - tool schema (the user, 2026-11-25)
        # style: keep non-imperative-mood - tool schema (the user, 2026-11-25)
        """The text of one vault note, frontmatter included, by its vault-relative path (as search
        and recent give it). Long notes come in pieces of about 8,000 tokens: when `more` is true,
        call again with start set to `end`. Off-limits folders and notes are refused."""
        args = {"path": path, "start": start}
        return await _run_off_thread(functools.partial(
            _run_tool, "read_note", args,
            lambda index_settings: access.read_note(index_settings.vault, path, start),
            lambda result: 1, refuse_all=True))

    @app.tool(annotations=READ_ONLY, structured_output=False)
    async def recent(days: float = 2, limit: int = 20) -> dict:
        # style: keep missing-blank-line-after-summary - tool schema (the user, 2026-11-25)
        # style: keep new-line-after-last-paragraph - tool schema (the user, 2026-11-25)
        """Chats and memory notes changed in the last `days` days (up to 365), newest first, at most
        `limit` (up to 100). Each has path, title, kind (chat or memory), source, date and modified
        (the file's local change time)."""
        args = {"days": days, "limit": limit}

        def list_recent(index_settings):
            """Keep the days and the limit in range, and list the recent notes as plain dicts."""
            days_in_range = min(max(_require_finite("days", days), 0.0), 365.0)
            limit_in_range = max(1, min(int(limit), 100))
            recent_notes = access.recent(index_settings.vault, days_in_range, limit_in_range)
            return {"days": days_in_range, "notes": [asdict(note) for note in recent_notes]}
        return await _run_off_thread(functools.partial(
            _run_tool, "recent", args, list_recent, lambda result: len(result["notes"])))

    return app


def _stop_abandoned_servers() -> None:
    """Stop the llama servers a killed gateway or run left behind, before a search needs the GPU.

    It runs on its own thread as the gateway starts, because the servers lock can keep it waiting
    for up to two minutes and the client's handshake can't wait that long. A computer that isn't
    set up has nothing to stop.
    """
    try:
        index_settings = index.settings.load(ENV_FILE, environ=False)
    except (ConfigError, ValueError):
        return
    searching.stop_abandoned_servers(index_settings)


def main(argv: list[str] | None = None) -> int:
    """Read the command line and serve the tools over stdio until the client goes away.

    It returns 2 when --env-file isn't absolute. Otherwise it ends the process with os._exit, with
    1 when the server stopped on an error, so a search thread stuck on the models can't keep it
    alive.
    """
    global ENV_FILE
    parser = argparse.ArgumentParser(prog="python -m gateway",
                                     description="Bonsai's read-only MCP server (stdio).")
    parser.add_argument("--env-file", type=Path, default=config.ENV_FILE,
                        help="the settings file, an absolute path (default: the .env next to this "
                             "code); environment variables are ignored, and so are paths with ~ "
                             "or relative ones in it")
    args = parser.parse_args(argv)
    # A relative path would be read from the folder of whatever project started the server.
    if not args.env_file.is_absolute():
        _print_to_stderr(f"gateway: --env-file must be an absolute path (got {args.env_file})")
        return 2
    ENV_FILE = args.env_file.resolve()
    threading.Thread(target=_stop_abandoned_servers, name="bonsai-sweep", daemon=True).start()
    exit_code = 0
    try:
        build().run("stdio")
    except BaseException as error:   # noqa: BLE001  said on stderr; the exit code carries it
        if not isinstance(error, KeyboardInterrupt):
            _print_to_stderr(f"gateway: stopped: {type(error).__name__}: {error}")
            exit_code = 1
    finally:
        searching.shutdown(_last_settings)
        sys.stderr.flush()
        # os._exit never waits on a search thread still stuck on the models.
        os._exit(exit_code)
    return exit_code
