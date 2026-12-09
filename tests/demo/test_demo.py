"""Run demo/run_demo.py end to end in its own process, with no network and no claude CLI.

The demo copies the sample vault, runs the night job with a stand-in claude, and prints the digest.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "demo" / "run_demo.py"
SAMPLE = REPO / "demo" / "sample-vault"


def tree_hash(root: Path) -> str:
    """Return one hash over every file's path and bytes under root."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def make_demo_env(tmp_path: Path) -> dict[str, str]:
    """Return the demo's environment: no Bonsai settings, its own temp folder, no claude on PATH.

    PATH keeps the folder that holds `ps`, because the run lock asks `ps` for a process's start
    time on macOS and Linux. Without it the demo failed on macOS CI on 2026-12-09 with
    "FileNotFoundError: [Errno 2] No such file or directory: 'ps'".
    """
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("BONSAI_", "CLAUDE_CLI"))}
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_path)
    folders = [str(tmp_path / "no-claude-here")]
    ps_path = shutil.which("ps") if os.name != "nt" else None
    if ps_path:
        folders.append(str(Path(ps_path).parent))
    env["PATH"] = os.pathsep.join(folders)
    return env


def run_demo(tmp_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run the demo script in tmp_path with env and return what it printed."""
    return subprocess.run([sys.executable, str(DEMO)], cwd=tmp_path, env=env, capture_output=True,
                          encoding="utf-8", timeout=120)


def test_the_demo_runs_the_night_job_and_prints_the_digest(tmp_path):
    before = tree_hash(SAMPLE)
    out = run_demo(tmp_path, make_demo_env(tmp_path))
    assert out.returncode == 0, out.stdout + out.stderr
    text = out.stdout
    assert "rehearsal on a copy of the vault: done" in text
    assert "The digest is at " in text and "digest 2026-11-18.md" in text
    assert "# Digest 2026-11-18" in text
    assert "- [ ] add | 1 Projects/Garden/memory/check-lower-leaves-on-saturdays.md |" in text
    assert "- [ ] flag | 1 Projects/Garden/memory/water-in-the-morning.md |" in text
    boxes = [line for line in text.splitlines() if line.startswith("- [ ] ")]
    # The trivia chat gives nothing, so it never becomes a box.
    assert len(boxes) == 5 and not any("capital of peru" in box for box in boxes)
    # The sample vault is never written, and the demo's temp folder is gone afterwards.
    assert tree_hash(SAMPLE) == before
    assert not [path for path in tmp_path.iterdir() if path.name.startswith("bonsai-demo-")]
    assert not (REPO / "demo" / "state").exists()


def test_the_demo_proposes_even_when_the_env_names_other_weekdays(tmp_path):
    env = make_demo_env(tmp_path)
    env["BONSAI_DREAM_PROPOSE_DAYS"] = "sun"      # the demo's night is a Wednesday
    out = run_demo(tmp_path, env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "# Digest 2026-11-18" in out.stdout and "no new proposals today" not in out.stdout


def test_the_sample_vault_is_in_the_note_formats():
    from common.notes import read_note
    chats = sorted((SAMPLE / "3 Resources" / "chats").rglob("*.md"))
    assert 3 <= len(chats) <= 5
    for path in chats:
        meta, body = read_note(path)
        assert {"title", "source", "chat_id", "created", "updated", "captured", "message_count",
                "capture", "raw", "visibility", "tags"} <= set(meta)
        assert path.name.endswith(f" ({meta['chat_id'][:8]}).md")
        assert meta["visibility"] == "private"
        assert body.startswith(f"# {meta['title']}\n") and "## 1. You (" in body
    for path in (SAMPLE / "1 Projects").rglob("memory/*.md"):
        meta, _ = read_note(path)
        assert list(meta) == ["name", "description", "type", "source", "date", "visibility"]
