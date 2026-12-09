"""Fixtures for the dream tests: a made-up vault, a state folder and a fake claude.

Nothing here is real vault content.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from common import config
from common.notes import render


CHAT_REL = "3 Resources/chats/google-ai-mode/2026/2026-11-10 ramen in sapporo (AbCdEfGh).md"
INBOX_REL = "0 Inbox/win/garden idea.md"
MEMORY_REL = "1 Projects/Garden/memory/water-in-the-morning.md"


def chat_body(turns: int, size: int = 40) -> str:
    """Return a made-up chat note body with this many turns, padded to this size."""
    text = "# ramen in sapporo\n\nGoogle AI Mode conversation.\n\n"
    for number in range(1, turns + 1):
        text += (
            f"## {number}. You (2026-11-10)\n\nquestion {number} {'q' * size}\n\n"
            f"### AI Mode\n\nanswer {number} {'a' * size}\n\n"
        )
    return text


def chat_meta(updated="2026-11-17", visibility="private") -> dict:
    """Return the metadata of the made-up chat, updated and captured on this day.

    The default day, 2026-11-17, is inside the night job's first-run window for the tests' usual
    night (2026-11-18, three days back).
    """
    return {"title": "ramen in sapporo", "source": "google-ai-mode", "chat_id": "AbCdEfGh1234567",
            "url": "https://example.invalid/x", "created": "2026-11-10", "updated": updated,
            "captured": updated, "model": "unknown", "capture": "chatgpt-export",
            "raw": "x.json", "visibility": visibility, "tags": ["chat"]}


def chat_note(title, turns, updated="2026-11-17", captured=None, created=None, **extra):
    """Return a chat note whose turns are (the user's words, the answer) pairs."""
    meta = chat_meta(updated=updated)
    meta.update(title=title, captured=captured or updated, created=created or updated,
                message_count=len(turns))   # like capture: the number of turns written
    meta.update(extra)
    body = f"# {title}\n\n"
    for number, (you, answer) in enumerate(turns, 1):
        body += f"## {number}. You ({updated})\n\n{you}\n\n### AI Mode\n\n{answer}\n\n"
    return render(meta, body)


def chat_rel(name):
    """Return the vault path of a chat note with this file name."""
    return f"3 Resources/chats/google-ai-mode/2026/{name}.md"


def write(vault_root: Path, note_path: str, text: str) -> Path:
    """Write a note at this vault path, make its folder first, and return the path."""
    path = vault_root / note_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def vault_root(tmp_path) -> Path:
    """Make a vault with one chat, one inbox note and one memory note, all made up."""
    root = tmp_path / "vault"
    for folder in ("0 Inbox/win", "0 Inbox/mac", "1 Projects/Garden/memory", "2 Areas/Profile",
                   "3 Resources", "4 Archive", "Tasks"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    write(root, CHAT_REL, render(chat_meta(), chat_body(3)))
    write(root, INBOX_REL, "Plant tomatoes along the south fence on 2026-11-12.\n")
    write(root, MEMORY_REL,
          render({"name": "water-in-the-morning", "description": "garden watering time",
                                    "type": "project", "source": "author", "date": "2026-10-01",
                                    "visibility": "private"}, "Water the garden before 08:00.\n"))
    return root


@pytest.fixture
def state(tmp_path) -> Path:
    """Make an empty state folder."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    return state_dir


@pytest.fixture
def settings(vault_root, state) -> config.Config:
    """Return the config that points at the made-up vault and state folder."""
    return config.Config(vault=vault_root, state=state, machine="win")


class FakeClaude:
    """Stands in for `claude -p`: returns queued answers, records argv and stdin."""

    def __init__(self, *answers, cost: float = 0.01):
        """Queue the answers to give and the cost to report for each call."""
        self.answers = list(answers)
        self.cost = cost
        self.calls: list[tuple[list[str], str, Path]] = []

    def __call__(self, args, stdin_text, cwd):
        """Record the call and return the next queued answer as claude's result."""
        self.calls.append((args, stdin_text, cwd))
        ans = self.answers.pop(0) if self.answers else {"proposals": []}
        if isinstance(ans, dict) and ans.get("type") == "result":
            return ans
        return {"type": "result", "subtype": "success", "is_error": False,
                "total_cost_usd": self.cost,
                "modelUsage": {"claude-sonnet-5-5": {}}, "structured_output": ans}


@pytest.fixture
def fake():
    """Return the FakeClaude class, so a test can make one with its own answers."""
    return FakeClaude


@pytest.fixture(scope="session")
def made_up_repo(tmp_path_factory) -> Path:
    """Make a git repo with a dream/ folder and one commit, standing in for this checkout.

    That way the rehearsal gate (guards.rehearsal_problem) never depends on what's uncommitted here.
    """
    import subprocess
    repo = tmp_path_factory.mktemp("repo")
    (repo / "dream").mkdir()
    (repo / "dream" / "night.py").write_text("x = 1\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "one"]):
        subprocess.run(git + args, check=True, capture_output=True)
    return repo


@pytest.fixture(autouse=True)
def no_cap_settings(monkeypatch):
    """Take the night's caps out of the environment, so a machine's caps never decide a test.

    BONSAI_REHEARSAL_CAP_USD set to a small value made the older copy-run tests fail. The caps reach
    the dream only through config.load, which the env-file tests call.
    """
    for key in ("BONSAI_DREAM_CAP_USD", "BONSAI_REHEARSAL_CAP_USD",
                "BONSAI_DREAM_FIRST_DAYS"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def rehearsal_repo(made_up_repo, monkeypatch):
    """Point the rehearsal gate at the made-up repo."""
    from dream import guards
    monkeypatch.setattr(guards, "REPO", made_up_repo, raising=False)
