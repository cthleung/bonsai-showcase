"""Test vault/: folders and templates, and Index.md.

Everything runs on temp folders with made-up notes. Nothing reads a real vault.
"""

import pytest

from common import notes
from vault import index, make_folders
from vault.templates import FOLDERS, TEMPLATES, TEMPLATES_DIR

BANNED = ["\u2014", "\u2013", " half", "weight", "gravity", "structural", "load-bearing",
          "scaffold", "framework", "architecture"]


@pytest.fixture
def vault_root(tmp_path, monkeypatch):
    """Return an empty temp vault with a space in its name, and point the settings at it."""
    root = tmp_path / "My Vault"   # a space, like the real one
    root.mkdir()
    monkeypatch.setenv("BONSAI_VAULT", str(root))
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path / "state"))
    return root


# --- make_folders ---------------------------------------------------------------------------

def test_make_folders_creates_everything(vault_root):
    """Check make_folders creates every folder and every template."""
    made = make_folders.make(vault_root)
    for folder in FOLDERS:
        assert (vault_root / folder).is_dir()
    for name in TEMPLATES:
        assert (vault_root / TEMPLATES_DIR / name).is_file()
    assert len(made) == len(FOLDERS) + len(TEMPLATES)


def test_make_folders_never_overwrites_and_reruns_clean(vault_root):
    """Check make_folders never overwrites a template, and a second run makes nothing."""
    (vault_root / TEMPLATES_DIR).mkdir()
    mine = vault_root / TEMPLATES_DIR / "Task.md"
    mine.write_text("my own task template\n", encoding="utf-8")
    make_folders.make(vault_root)
    assert mine.read_text(encoding="utf-8") == "my own task template\n"
    assert make_folders.make(vault_root) == []


def test_make_folders_dry_run_writes_nothing(vault_root):
    """Check a dry run reports what it would make and writes nothing."""
    made = make_folders.make(vault_root, dry_run=True)
    assert made and list(vault_root.iterdir()) == []


def test_templates_match_the_note_formats():
    """Check the templates have the frontmatter and sections the note formats give them."""
    for name, text in TEMPLATES.items():
        meta, body = notes.parse(text)
        assert meta, name
        assert meta.get("visibility", "private") == "private"
    task_meta, task_body = notes.parse(TEMPLATES["Task.md"])
    assert set(task_meta) >= {"title", "status", "priority", "projects", "tags"}
    assert task_meta["tags"] == ["task"]
    assert (task_body.index("## Story") < task_body.index("## Steps")
            < task_body.index("## Comments"))
    assert "- [ ]" in task_body
    mem_meta, _ = notes.parse(TEMPLATES["Memory.md"])
    assert list(mem_meta) == ["name", "description", "type", "source", "date", "visibility"]


def test_templates_follow_writing_rules():
    """Check no template holds a word the writing rules ban."""
    for text in TEMPLATES.values():
        for word in BANNED:
            assert word not in text.lower()


# --- index ----------------------------------------------------------------------------------

def test_index_lists_notes_and_counts_chats(vault_root):
    """Check Index.md lists notes, counts chats and archives, and keeps every @ in a code span."""
    make_folders.make(vault_root)
    notes.write_note(vault_root / "North Star.md", {"title": "North Star"}, "# North Star\n")
    notes.write_note(vault_root / "1 Projects" / "Garden" / "Garden.md",
                     {"title": "Garden", "description": "Garden project", "status": "active"},
                     "# Garden\n")
    notes.write_note(vault_root / "2 Areas" / "Cooking" / "tea-rule.md",
                     {"name": "tea-rule", "description": "Tea first, mail me at a@b.example"},
                     "x\n")
    for number in range(3):
        chat_path = vault_root / "3 Resources" / "chats" / "chatgpt" / "2026" / f"c{number}.md"
        notes.write_note(chat_path, {"title": "c"}, "x\n")
    notes.write_note(vault_root / "4 Archive" / "old.md", {}, "x\n")
    (vault_root / ".obsidian-win").mkdir()
    (vault_root / ".obsidian-win" / "x.md").write_text("x\n", encoding="utf-8")

    changed, _ = index.write(vault_root)
    assert changed
    text = (vault_root / "Index.md").read_text(encoding="utf-8")
    assert "- [[North Star]]" in text
    assert "- [[1 Projects/Garden/Garden]] - Garden project" in text
    assert "- [[2 Areas/Cooking/tea-rule]] - Tea first, mail me at `a@b.example`" in text
    assert "Chats from chatgpt: 3" in text and "Archived notes: 1" in text
    assert "Templates/" not in text and ".obsidian" not in text and "c0" not in text
    assert text.index("North Star") < text.index("1 Projects") < text.index("2 Areas")
    # every @ sits in a code span, so Claude Code won't read it as an import
    for line in text.splitlines():
        stripped = "".join(line.split("`")[0::2])
        assert "@" not in stripped
    assert index.write(vault_root)[0] is False   # unchanged on a second run
    assert "Index" not in [line for line in text.splitlines() if line.startswith("- [[Index")]


def test_index_survives_bad_frontmatter(vault_root):
    """Check a note with broken frontmatter is still listed in the index."""
    (vault_root / "broken.md").write_text("---\n: : :\n---\nbody\n", encoding="utf-8")
    assert "- [[broken]]" in index.build(vault_root)
