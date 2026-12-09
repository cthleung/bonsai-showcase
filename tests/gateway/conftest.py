"""Share the gateway tests' fixtures: the index tests' made-up vault plus a note for each exclusion.

Each extra note is one the gateway must keep away from agents. Nothing here reads the real vault
or the repo's .env.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from common.notes import render
from index import search
from index.settings import Settings
from tests.index.conftest import (  # noqa: F401
    CHAT_REL, MEMORY_REL, PROFILE_REL, FakeEmbedder, chat_body, chat_meta, free_port, write,
    write_chat)

PROFILE_META = {"name": "x", "description": "a profile line", "type": "user", "source": "agent",
                "date": "2026-11-19", "visibility": "private"}
# Only the off-limits notes hold this word, so a search that finds it found a leak.
SECRET = "zebrafish"

# One note under every entry of chunking.EXCLUDED_PATHS (test_access checks this covers the list).
EXCLUDED_PATH_NOTES = {
    "0 Inbox/": "0 Inbox/win/digest 2026-11-19.md",
    "4 Archive/": "4 Archive/chats-excluded/a friend/2025-01-01 their chat (11112222).md",
    "2 Areas/Profile/diary/": "2 Areas/Profile/diary/2026-11-19.md",
    "2 Areas/Profile/Long view.md": "2 Areas/Profile/Long view.md",
    "2 Areas/Profile/rejected.md": "2 Areas/Profile/rejected.md",
}
HIDDEN_NOTES = [".obsidian-win/workspace.md", ".trash/old chat.md", "2 Areas/.hidden note.md"]
DIARY_TYPE_REL = "2 Areas/AI workflow/feelings.md"           # type: diary outside the diary folder
EXCLUDED_META_REL = "3 Resources/chats/chatgpt/2025/2025-05-05 for a friend (33334444).md"
BROKEN_REL = "2 Areas/People/broken frontmatter.md"
RESEARCH_REL = "3 Resources/reference/database options.md"  # not indexed, but agents may read it

OFF_LIMITS = (list(EXCLUDED_PATH_NOTES.values()) + HIDDEN_NOTES
              + [DIARY_TYPE_REL, EXCLUDED_META_REL, BROKEN_REL])


def make_vault(root: Path) -> Path:
    """Fill a folder with the made-up vault, with a note for every exclusion rule, and return it."""
    write_chat(root)
    memory_meta = {"name": "water-in-the-morning", "description": "garden watering time",
                   "type": "project", "source": "author", "date": "2026-10-01",
                   "visibility": "private"}
    write(root, MEMORY_REL, render(memory_meta, "Water the tomatoes before 08:00.\n"))
    write(root, PROFILE_REL, render(PROFILE_META, "Grew up near the lake, moved for university.\n"))
    write(root, RESEARCH_REL, "# Options\n\nSQLite beats a server for this.\n")
    for note_path in EXCLUDED_PATH_NOTES.values():
        if note_path.startswith("4 Archive/"):
            meta = chat_meta("their chat", "chatgpt", "11112222", "2025-01-01", excluded="person")
            body = chat_body("their chat", "ChatGPT", [("2025-01-01", f"{SECRET} plans", "ok")])
            write(root, note_path, render(meta, body))
        else:
            write(root, note_path, render(PROFILE_META, f"a {SECRET} line nobody should read\n"))
    for note_path in HIDDEN_NOTES:
        write(root, note_path, f"{SECRET} in a dot folder\n")
    write(root, DIARY_TYPE_REL,
          render({**PROFILE_META, "type": "diary"}, f"{SECRET} diary entry\n"))
    friend_meta = chat_meta("for a friend", "chatgpt", "33334444", "2025-05-05", excluded="person")
    friend_body = chat_body("for a friend", "ChatGPT", [("2025-05-05", f"{SECRET} question", "x")])
    write(root, EXCLUDED_META_REL, render(friend_meta, friend_body))
    write(root, BROKEN_REL, f"---\nname: [unclosed\n---\n{SECRET} behind broken frontmatter\n")
    return root


@pytest.fixture(autouse=True)
def no_gpu_reading(monkeypatch):
    """Read no real GPU: every gateway test runs as on a computer without nvidia-smi.

    The search checks free VRAM before it starts the llama servers, and a test that wants a
    reading fakes its own on top of this one.
    """
    from index import vram
    monkeypatch.setattr(vram, "gpu_memory", lambda **options: None)


@pytest.fixture
def vault(tmp_path) -> Path:
    """Return a folder that holds the made-up vault."""
    return make_vault(tmp_path / "vault")


@pytest.fixture
def index_settings(vault, tmp_path) -> Settings:
    """Return index settings that point at the made-up vault and a fresh state folder."""
    state = tmp_path / "state"
    state.mkdir()
    return Settings(vault=vault, state=state, llama_server=state / "no-llama-server.exe",
                    embed_model=state / "fake-embed.gguf", rerank_model=None,
                    embed_port=free_port(), rerank_port=free_port())


@pytest.fixture
def built(index_settings):
    """Return the index settings once the vault is indexed with the fake embedder."""
    from index import build
    build.build(index_settings, FakeEmbedder(), log=lambda *args: None)
    return index_settings


@dataclass(frozen=True)
class SearchCall:
    """Hold what one call to the index's search asked for."""

    query: str
    mode: str
    limit: int
    options: dict


@pytest.fixture
def replace_index_search(monkeypatch):
    """Return a function that swaps index.search.search for a stand-in the test steers.

    The stand-in runs a keyword search for real and hands every model search to the test's callback,
    so no llama-server ever starts.
    """
    def replace_and_record_calls(
            answer_model_search: Callable[[SearchCall], search.Result],
            change_keyword_result: Callable[[search.Result], None] | None = None,
    ) -> list[SearchCall]:
        """Install the stand-in and return the list that gets every call to it, in order.

        The callback gets the model search's call and returns its result, raises an error or waits.
        The second callback gets each keyword result before it's returned, to change it.
        """
        calls = []
        real_search = search.search

        def stand_in_search(index_settings, query, mode="hybrid", limit=10, **options):
            """Record the call, then search by keyword for real or let the test answer it."""
            call = SearchCall(query, mode, limit, options)
            calls.append(call)
            if mode != "bm25":
                return answer_model_search(call)
            result = real_search(index_settings, query, mode, limit, **options)
            if change_keyword_result:
                change_keyword_result(result)
            return result

        monkeypatch.setattr(search, "search", stand_in_search)
        return calls

    return replace_and_record_calls
