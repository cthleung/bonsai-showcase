"""The name an agent session's chunks give whoever answered.

The SpecStory source (`claude-code`) holds Claude Code, Copilot, Copilot CLI and Codex CLI sessions,
so its chunks are named by the note's `agent:` key. Codex is named by its source.
The notes here are rendered by capture/sessionnote.py, the way capture writes them.
"""
from __future__ import annotations

import pytest

from capture import claude_code, sessionnote
from capture.chatnote import AGENT_NAMES, SOURCE_NAMES, Turn
from common.notes import render
from index import build, chunking, search, store
from tests.index.conftest import FakeEmbedder, write

DAY = "2026-11-19"
PROMPT = "where do the walnut sessions go"
ANSWER = "Into the vault, one walnut note each."
NOTE_PATH = "3 Resources/chats/claude-code/bonsai/2026-11-19 walnut (sess0001).md"

# The notes the search and build tests index: (folder under the chats folder, source, agent, name).
INDEXED_SESSIONS = (
    ("claude-code/bonsai", "claude-code", "claude-code", "Claude Code"),
    ("claude-code/bonsai", "claude-code", "copilot", "Copilot"),
    ("codex/2026", "codex", "codex", "Codex"),
)


def make_session(source: str, agent: str, agent_name: str) -> sessionnote.Session:
    """Build a one-turn session with the fields capture fills in, its answer heading included."""
    return sessionnote.Session(
        source=source, chat_id=f"{agent}-0001", title=f"walnut {agent}", created=DAY, updated=DAY,
        turns=[Turn(prompt=PROMPT, answer=ANSWER, date=DAY)], agent=agent, agent_name=agent_name,
        folder="bonsai", raw=["session.md"], visibility="private", host=None, capture="specstory",
        intro="A local agent session, captured automatically.")


def render_note(session: sessionnote.Session) -> tuple[dict, str]:
    """Return the frontmatter and the body capture would write for a session."""
    return sessionnote.build_meta(session, DAY), sessionnote.render_body(session)


def get_first_chunk(meta: dict, body: str) -> chunking.Chunk:
    """Chunk a chat note and return its first chunk."""
    return chunking.chat_chunks(NOTE_PATH, meta, body)[0]


def write_indexed_sessions(vault) -> dict[str, str]:
    """Write the INDEXED_SESSIONS notes into the vault and return each note's path with its name."""
    names = {}
    for folder, source, agent, name in INDEXED_SESSIONS:
        meta, body = render_note(make_session(source, agent, name))
        note_path = f"3 Resources/chats/{folder}/{DAY} walnut {agent} ({agent[:8]}).md"
        write(vault, note_path, render(meta, body))
        names[note_path] = name
    return names


def name_like_version_1(source: str, meta: dict) -> str:
    """Name a chunk the way chunker version 1 did, with no name for claude-code or codex."""
    if source in ("claude-code", "codex"):
        return source
    return SOURCE_NAMES.get(source, source)


@pytest.mark.parametrize(("agent", "name"), [
    ("claude-code", "Claude Code"),
    ("copilot", "Copilot"),
    ("copilot-cli", "Copilot CLI"),
    ("codex-cli", "Codex"),
])
def test_a_specstory_session_is_named_by_its_agent(agent, name):
    """Check a SpecStory session's chunk opens with its agent's name, from `agent:`."""
    chunk = get_first_chunk(*render_note(make_session("claude-code", agent, name)))
    assert chunk.text.startswith(f"[{name} | {DAY} | walnut {agent}]\nYou: {PROMPT}")
    assert chunk.text.endswith(f"\n\n{name}: {ANSWER}")
    assert chunk.source == "claude-code"      # the stored source stays the folder's key


@pytest.mark.parametrize("agent", ["copilot", "copilot-cli", "codex-cli"])
def test_a_session_of_another_agent_never_says_claude_code(agent):
    """Check a Copilot or Codex CLI session's chunk never says Claude Code."""
    chunk = get_first_chunk(*render_note(make_session("claude-code", agent, AGENT_NAMES[agent])))
    assert "Claude Code" not in chunk.text and "claude-code" not in chunk.text


@pytest.mark.parametrize(("source", "name"), [("codex", "Codex")])
def test_codex_sessions_are_named_by_their_source(source, name):
    """Check Codex chunks open with their source's name."""
    chunk = get_first_chunk(*render_note(make_session(source, source, "Codex")))
    assert chunk.text.startswith(f"[{name} | {DAY} | walnut {source}]\nYou: {PROMPT}")
    assert chunk.text.endswith(f"\n\n{name}: {ANSWER}")


def test_an_agent_with_no_name_keeps_its_raw_key():
    """Check an agent missing from AGENT_NAMES is named by its raw key, never Claude Code."""
    chunk = get_first_chunk(*render_note(make_session("claude-code", "cursor", "Cursor")))
    assert chunk.text.startswith(f"[cursor | {DAY} | ")
    assert chunk.text.endswith(f"\n\ncursor: {ANSWER}")


def test_a_session_note_without_an_agent_key_keeps_the_raw_source():
    """Check a SpecStory note with no `agent:` key keeps the raw source, as before."""
    meta, body = render_note(make_session("claude-code", "copilot", "Copilot"))
    del meta["agent"]
    assert get_first_chunk(meta, body).text.startswith(f"[claude-code | {DAY} | ")


def test_an_agent_key_that_is_a_list_is_named_as_written_instead_of_failing():
    """Check an `agent:` list is named as written, since a list can't be looked up in a dict."""
    assert chunking.pick_answer_name("claude-code", {"agent": ["copilot"]}) == "['copilot']"


def test_an_agent_key_on_a_source_named_by_source_is_left_alone():
    """Check an `agent:` key on any other source leaves the source's name in place."""
    assert chunking.pick_answer_name("chatgpt", {"agent": "copilot"}) == "ChatGPT"
    assert chunking.pick_answer_name("codex", {"agent": "codex-cli"}) == "Codex"


def test_every_specstory_agent_is_named_with_its_notes_answer_heading():
    """Check AGENT_NAMES matches the answer heading capture gives each SpecStory agent."""
    assert AGENT_NAMES == dict(claude_code.KINDS.values())


def test_a_search_hit_shows_the_agent_s_name(index_settings):
    """Check that a bm25 hit's snippet and its stored chunk show the agent's name."""
    names = write_indexed_sessions(index_settings.vault)
    build.build(index_settings, FakeEmbedder())
    database = store.connect(index_settings.db_path)
    try:
        result = search.run(database, "walnut", mode="bm25")
        rows = database.execute("SELECT path, text FROM chunks").fetchall()
        stored = {row["path"]: row["text"] for row in rows}
    finally:
        database.close()
    assert {hit.path for hit in result.hits} == set(names)
    for hit in result.hits:
        name = names[hit.path]
        assert f"{name}: {ANSWER}" in hit.snippet
        assert stored[hit.path].startswith(f"[{name} | {DAY} | ")
        if name != "Claude Code":
            assert "Claude Code" not in hit.snippet and "Claude Code" not in stored[hit.path]


def test_the_version_bump_re_embeds_only_the_agent_session_chunks(index_settings, monkeypatch):
    """Check the move from chunker 1 to 2 re-embeds the agent chunks and reuses the rest."""
    names = write_indexed_sessions(index_settings.vault)
    with monkeypatch.context() as version_1:
        version_1.setattr(chunking, "CHUNKER_VERSION", "1")
        version_1.setattr(chunking, "pick_answer_name", name_like_version_1)
        build.build(index_settings, FakeEmbedder())
    embedder = FakeEmbedder()
    report = build.build(index_settings, embedder)
    database = store.connect(index_settings.db_path)
    try:
        [chunk_count] = database.execute("SELECT COUNT(*) FROM chunks").fetchone()
        chunker = store.get_meta(database, "chunker")
    finally:
        database.close()
    assert report.indexed == report.scanned and chunker == "2"
    assert embedder.embedded == len(names)
    assert report.chunks_reused == chunk_count - len(names)
