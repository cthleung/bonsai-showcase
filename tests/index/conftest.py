"""Fixtures for the index tests: a made-up vault, hand-built Settings and fake models.

Nothing here needs a GPU, a llama-server or real vault content. The Settings are built by hand, so
the tests never read the repo's .env or the real BONSAI_STATE.
"""
from __future__ import annotations

import hashlib
import math
import re
import socket
from pathlib import Path

import pytest

from common.notes import render
from index.settings import Settings

CHAT_REL = "3 Resources/chats/chatgpt/2025/2025-03-02 home server plans (ab12cd34).md"
CHAT2_REL = "3 Resources/chats/google-ai-mode/2026/2026-10-10 dumplings (ZZyyXXww).md"
LOAD_BOUND = 180.0   # Seconds a start-up, a reply or a shutdown gets on a loaded computer.
MEMORY_REL = "1 Projects/Garden/memory/water-in-the-morning.md"
PROFILE_REL = "2 Areas/Profile/hometown.md"


def free_port() -> int:
    """Return a port nothing is listening on right now."""
    with socket.socket() as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return probe_socket.getsockname()[1]


def chat_meta(title: str, source: str, chat_id: str, created: str, **extra) -> dict:
    """Return the frontmatter of a made-up chat note, with `extra` keys layered on top."""
    meta = {"title": title, "source": source, "chat_id": chat_id, "url": "https://example.invalid/x",
            "created": created, "updated": created, "captured": created, "model": "unknown",
            "message_count": 2, "capture": "http-api", "raw": "x.json", "visibility": "private",
            "tags": ["chat"]}
    meta.update(extra)
    return meta


def chat_body(title: str, who: str, turns: list[tuple[str, str, str]]) -> str:
    """Return a made-up chat's body, with a You heading and an answer heading for every turn."""
    text = f"# {title}\n\n{who} chat, captured automatically.\n\n"
    for number, (date, prompt, answer) in enumerate(turns, 1):
        text += f"## {number}. You ({date})\n\n{prompt}\n\n### {who}\n\n{answer}\n\n"
    return text


def write(vault: Path, note_path: str, text: str) -> Path:
    """Write a note into the vault at note_path, make its folders, and return the file."""
    path = vault / note_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_chat(vault: Path, note_path: str = CHAT_REL, extra_turn: bool = False,
               **meta_extra) -> Path:
    """Write the home server chat into the vault, with a third turn when extra_turn is set."""
    turns = [
        ("2025-03-02", "how should I set up raid on my synology nas",
         "Use SHR with two drives. Open Storage Manager and create a pool.\n\n#### Sources\n\n"
         "- [Synology](https://example.invalid/syno)"),
        ("2025-03-03", "what about backing up photos from the nas to the cloud",
         "Hyper Backup can send photos to a cloud bucket every night."),
    ]
    if extra_turn:
        turns.append(("2025-03-05", "and which ups should I buy",
                      "Any UPS with USB signalling works."))
    meta = chat_meta("home server plans", "chatgpt", "ab12cd34ef", "2025-03-02", **meta_extra)
    return write(vault, note_path, render(meta, chat_body("home server plans", "ChatGPT", turns)))


@pytest.fixture
def vault(tmp_path) -> Path:
    """Build a made-up vault with two chats, two notes and a few notes the index must skip."""
    vault_root = tmp_path / "vault"
    write_chat(vault_root)
    write(vault_root, CHAT2_REL, render(
        chat_meta("dumplings", "google-ai-mode", "ZZyyXXwwvv", "2026-10-10"),
        chat_body("dumplings", "AI Mode", [
            ("2026-10-10", "where to get 小籠包 and 餃子 in Sapporo",
             "Try a few spots in Susukino for soup dumplings."),
            ("2026-10-11", "how do I say thank you in Japanese, arigatou or domo",
             "Use arigatou with friends, domo for a quick thanks."),
        ])))
    write(vault_root, MEMORY_REL, render(
        {"name": "water-in-the-morning", "description": "garden watering time", "type": "project",
         "source": "author", "date": "2026-10-01", "visibility": "private"},
        "Water the tomatoes before 08:00.\n"))
    write(vault_root, PROFILE_REL, render(
        {"name": "hometown", "description": "where they grew up", "type": "user",
         "source": "author", "date": "2026-11-01", "visibility": "private"},
        "Grew up near the lake, moved for university.\n"))
    write(vault_root, "4 Archive/chats-excluded/junk/2025-01-01 junk (11112222).md",
          render(chat_meta("junk", "chatgpt", "11112222", "2025-01-01", excluded="junk"),
                 chat_body("junk", "ChatGPT", [("2025-01-01", "synology nas raid junk", "junk")])))
    write(vault_root, "0 Inbox/win/inbox note.md", "synology nas raid in the inbox, not indexed\n")
    return vault_root


@pytest.fixture
def index_settings(vault, tmp_path) -> Settings:
    """Return hand-built Settings for the made-up vault, on ports no real server uses."""
    state = tmp_path / "state"
    state.mkdir()
    return Settings(vault=vault, state=state, llama_server=state / "none.exe",
                    embed_model=state / "fake-embed.gguf", rerank_model=None,
                    embed_port=59991, rerank_port=59992)   # ports nothing real listens on


DIMS = 2560
WORD = re.compile(r"[\w]+")


def _vec(text: str) -> list[float]:
    """Return a bag of words hashed into 2560 dims, so texts that share words have nearby vectors.

    Only the first 1024 dims get values, so the Matryoshka cut keeps the signal.
    """
    vector = [0.0] * DIMS
    for word in WORD.findall(text.lower()):
        digest = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vector[digest % 1024] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class FakeEmbedder:
    """Stand in for the embedding model, embedding texts as hashed bags of words."""

    def __init__(self):
        """Start with no embed calls recorded."""
        self.calls: list[list[str]] = []

    def embed(self, texts):
        """Record the texts and return one cut vector for each of them."""
        from index.models import cut
        self.calls.append(list(texts))
        return [cut(_vec(text)) for text in texts]

    def embed_query(self, query):
        """Return the cut vector for one query."""
        from index.models import cut
        return cut(_vec(query))

    @property
    def embedded(self) -> int:
        """Return how many texts have been embedded so far."""
        return sum(len(texts) for texts in self.calls)


class FakeReranker:
    """Score each doc by how many of the query's words it holds.

    `reverse` flips the scores, to prove the order comes from the reranker.
    """

    def __init__(self, reverse: bool = False, broken: bool = False):
        """Set whether the scores run backwards and whether every rerank fails."""
        self.reverse, self.broken = reverse, broken

    def rerank(self, query, docs):
        """Return one score per doc: the share of the query's words the doc holds."""
        if self.broken:
            return [0.0 for _ in docs]
        query_words = set(WORD.findall(query.lower()))
        scores = []
        for doc in docs:
            score = len(query_words & set(WORD.findall(doc.lower()))) / (len(query_words) or 1)
            scores.append(-score if self.reverse else score)
        return scores


@pytest.fixture
def fake_embedder():
    """Return a fresh FakeEmbedder."""
    return FakeEmbedder()
