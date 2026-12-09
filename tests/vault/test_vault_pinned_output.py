"""Pin the exact output of Index.md.

The expected text was taken from the code as it was before `vault.index.build` was split into
smaller functions, so a split that changes one character of what reaches the vault fails here.
"""
import pytest

from common import notes
from vault import index, make_folders


@pytest.fixture
def vault_root(tmp_path, monkeypatch):
    """Return an empty vault folder with a space in its name, like the real one."""
    root = tmp_path / "My Vault"
    root.mkdir()
    monkeypatch.setenv("BONSAI_VAULT", str(root))
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path / "state"))
    return root


def write(vault_root, note_path, meta, body="x\n"):
    """Write one made-up note at its path inside the vault."""
    notes.write_note(vault_root / note_path, meta, body)


def fill_vault(vault_root):
    """Fill the vault with one note of every kind Index.md lists, counts or leaves out."""
    make_folders.make(vault_root)
    write(vault_root, "North Star.md", {"title": "North Star"})
    write(vault_root, "loose root note.md", {"description": "A note at the root"})
    write(vault_root, "0 Inbox/win/inbox note.md", {"title": "Inbox | piped"})
    write(vault_root, "1 Projects/Garden/Garden.md",
          {"title": "Garden", "tags": ["project"], "status": "active"})
    write(vault_root, "1 Projects/Garden/memory/soil.md",
          {"name": "soil", "description": "Dig in compost, ask me at grower@soil.example first"})
    write(vault_root, "2 Areas/Cooking/tea.md", {"description": "word " * 40})
    write(vault_root, "Tasks/water plants.md", {"tags": ["task"], "status": "open"})
    write(vault_root, "Zebra folder/odd.md", {"title": "Odd one"})
    write(vault_root, "3 Resources/articles/notes.md", {"title": "notes"})
    write(vault_root, "3 Resources/chats/loose chat.md", {"title": "loose"})
    for number in range(2):
        write(vault_root, f"3 Resources/chats/claude/2026/chat {number}.md", {"title": "c"})
    write(vault_root, "3 Resources/chats/chatgpt/2026/sorted out.md", {"excluded": "creative"})
    write(vault_root, "3 Resources/chats/chatgpt/2026/kept.md", {"title": "kept"})
    write(vault_root, f"{notes.EXCLUDED_DIR.as_posix()}/gone.md", {"title": "gone"})
    write(vault_root, "4 Archive/old.md", {})
    (vault_root / ".obsidian-win").mkdir()
    (vault_root / ".obsidian-win" / "hidden.md").write_text("x\n", encoding="utf-8")
    (vault_root / "broken.md").write_text("---\n: : :\n---\nbody\n", encoding="utf-8")


# Two things below are pinned as the code does them today. A root note other than North Star.md
# sorts with the top folders ORDER doesn't name, so it gets a second "## Root" section, and a
# file sitting straight in `3 Resources/chats/` is counted as a chat source named after the file.
EXPECTED_INDEX = """\
# Index

One line per note in this vault, rebuilt by `python -m vault.index`. Chats, templates and the archive are counted, not listed. The vault holds memory: images and other working files stay in their own folders and repos, and a note names them by path.

## Root

- [[North Star]]

## 0 Inbox

- [[0 Inbox/win/inbox note|Inbox - piped]]

## 1 Projects

- [[1 Projects/Garden/Garden]] - project, active
- [[1 Projects/Garden/memory/soil]] - Dig in compost, ask me at `grower@soil.example` first

## 2 Areas

- [[2 Areas/Cooking/tea]] - word word word word word word word word word word word word word word word word word word word word word word ...

## 3 Resources

- [[3 Resources/articles/notes]]

## Tasks

- [[Tasks/water plants]] - task, open

## Zebra folder

- [[Zebra folder/odd|Odd one]]

## Root

- [[broken]]
- [[loose root note]] - A note at the root

## Counts

- Chats from chatgpt: 1 in `3 Resources/chats/chatgpt/`
- Chats from claude: 2 in `3 Resources/chats/claude/`
- Chats from loose chat.md: 1 in `3 Resources/chats/loose chat.md/`
- Archived notes: 1 in `4 Archive/`
"""


def test_index_text_is_pinned(vault_root):
    """Check Index.md comes out as exactly the text pinned here."""
    fill_vault(vault_root)
    assert index.build(vault_root) == EXPECTED_INDEX


EXPECTED_SMALL_INDEX = """\
# Index

One line per note in this vault, rebuilt by `python -m vault.index`. Chats, templates and the archive are counted, not listed. The vault holds memory: images and other working files stay in their own folders and repos, and a note names them by path.

## Root

- [[North Star]]
"""


def test_index_without_counts_is_pinned(vault_root):
    """Check an Index.md for a vault with only a North Star note comes out as pinned."""
    write(vault_root, "North Star.md", {"title": "North Star"})
    assert index.build(vault_root) == EXPECTED_SMALL_INDEX
