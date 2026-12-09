"""Check gateway isolation and edge cases.

They cover end-to-end frontmatter refusals, settings that can't be read from the calling project's
environment or folder, and a stale snippet that an edit with the same size and mtime used to keep.
Every gateway process here reads a temp --env-file, never the real .env.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from common.config import ConfigError
from gateway import access, searching
from index import build, settings
from tests.gateway.conftest import make_vault
from tests.index.conftest import FakeEmbedder
from tests.index.test_server_edge_cases import EXCLUDED, REFUSED

REPO = Path(__file__).resolve().parents[2]


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


@pytest.mark.parametrize("name", list(REFUSED) + list(EXCLUDED))
def test_ambiguous_and_excluded_frontmatter_is_refused_everywhere(vault, index_settings, name):
    """Check each ambiguous or excluded frontmatter case is refused and can't break a build."""
    note_path = f"2 Areas/t/{name}.md"
    (vault / "2 Areas" / "t").mkdir(parents=True, exist_ok=True)
    (vault / note_path).write_text((REFUSED | EXCLUDED)[name].replace("body", "quokka body"),
                                   encoding="utf-8")
    with pytest.raises(access.Refused) as refusal:
        access.read_note(vault, note_path)
    assert str(refusal.value) == access.REFUSED
    assert note_path not in {recent_note.path for recent_note in access.recent(vault, days=1,
                                                                               limit=100)}
    build.build(index_settings, FakeEmbedder(), log=quiet)                # never crashes the build
    assert searching.run(index_settings, "quokka", mode="bm25", log=quiet)["hits"] == []


def test_any_failure_in_read_note_is_the_fixed_refusal(vault, monkeypatch):
    """Check any error inside read_note, even a RecursionError, becomes the fixed refusal."""
    from index import chunking

    def boom(text):
        """Fail the way a deeply nested note does."""
        raise RecursionError("deep")
    monkeypatch.setattr(chunking, "skip_reason", boom)
    with pytest.raises(access.Refused) as refusal:
        access.read_note(vault, "2 Areas/Profile/hometown.md")
    assert str(refusal.value) == access.REFUSED and "RecursionError" in refusal.value.reason


def test_an_edit_that_keeps_size_and_mtime_still_gets_a_fresh_snippet(vault, index_settings):
    """Check an edit that keeps the file's size and mtime still gets a fresh snippet."""
    target = vault / "2 Areas" / "Profile" / "stale.md"
    frontmatter = b"---\nname: stale\ndescription: d\ntype: user\n---\n"
    target.write_bytes(frontmatter + b"wombatword OLDSECRET text\n")
    build.build(index_settings, FakeEmbedder(), log=quiet)
    before = target.stat()
    target.write_bytes(frontmatter + b"wombatword NEWWORDS0 text\n")
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (target.stat().st_size == before.st_size
            and target.stat().st_mtime_ns == before.st_mtime_ns)
    hits = [hit for hit in searching.run(index_settings, "wombatword", 5, "bm25",
                                         log=quiet)["hits"] if "stale" in hit["path"]]
    assert hits and "OLDSECRET" not in hits[0]["snippet"] and "NEWWORDS0" in hits[0]["snippet"]


# --- settings that only the env file decides ----------------------------------------------------

@pytest.mark.parametrize("line", ["BONSAI_VAULT=~/vault", "BONSAI_VAULT=vault",
                                  "BONSAI_STATE=~/state",
                                  "BONSAI_LLAMA_SERVER=llama/llama-server.exe",
                                  "BONSAI_EMBED_MODEL=~/m.gguf"])
def test_tilde_and_relative_paths_are_refused_when_the_environment_is_ignored(tmp_path, line):
    """Check ~ and relative paths in the env file are refused when the environment is ignored.

    The CLI's own loading still expands and resolves them.
    """
    key = line.split("=")[0]
    lines = {"BONSAI_VAULT": str(tmp_path / "v"), "BONSAI_STATE": str(tmp_path / "s")}
    lines[key] = line.split("=", 1)[1]
    env = tmp_path / "x.env"
    env.write_text("".join(f"{name}={value}\n" for name, value in lines.items()), encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        settings.load(env, environ=False)
    settings.load(env)          # the CLI's own loading still expands and resolves them


needs_mcp = pytest.mark.skipif(importlib.util.find_spec("mcp") is None,
                               reason="the gateway needs the mcp package (requirements.txt)")


def _run_gateway(env_file: Path, cwd: Path, env: dict, calls: list[dict]) -> list[dict]:
    """Send the calls, wait for every answer, then close stdin.

    Closing it first would cancel the calls still running, because the gateway leaves as soon as its
    client does.
    """
    messages = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
                 "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": {"name": "t", "version": "0"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    messages += [{"jsonrpc": "2.0", "id": 10 + number, "method": "tools/call",
                  "params": call} for number, call in enumerate(calls)]
    process = subprocess.Popen([sys.executable, "-I", str(REPO / "gateway" / "__main__.py"),
                                "--env-file", str(env_file)],
                               cwd=str(cwd), env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        process.stdin.write("".join(json.dumps(message) + "\n" for message in messages).encode())
        process.stdin.flush()
        replies = []
        while len(replies) < 1 + len(calls):
            line = process.stdout.readline()
            if not line:
                break
            replies.append(json.loads(line))
        process.stdin.close()
        process.wait(30)
        return replies
    finally:
        if process.poll() is None:
            process.kill()


@needs_mcp
def test_the_calling_projects_home_folder_and_imports_change_nothing(tmp_path):
    """Check a calling project's home folder, packages and imports change nothing.

    The project sets USERPROFILE and HOME to a decoy home, puts packages
    named like Bonsai's in its folder and on PYTHONPATH, and writes an env file with ~ paths.
    """
    real = make_vault(tmp_path / "real" / "vault")
    (real / "3 Resources" / "realonly.md").write_text("---\ntitle: r\n---\nREALVAULT marker\n",
                                                      encoding="utf-8")
    decoy_home = tmp_path / "decoyhome"
    decoy = make_vault(decoy_home / "vault")
    (decoy / "3 Resources" / "decoyonly.md").write_text("---\ntitle: d\n---\nDECOYVAULT marker\n",
                                                        encoding="utf-8")
    (decoy_home / "state").mkdir()
    project = tmp_path / "project"
    project.mkdir()
    marker = tmp_path / "IMPORTED_FROM_PROJECT"
    for package in ("common", "index", "gateway", "mcp", "anyio", "pydantic"):
        (project / package).mkdir()
        (project / package / "__init__.py").write_text(
            f"open({str(marker)!r}, 'a').write('{package}')\n", encoding="utf-8")
    for module_name in ("yaml", "json", "argparse", "sqlite_vec"):
        (project / f"{module_name}.py").write_text(
            f"open({str(marker)!r}, 'a').write('{module_name}')\n", encoding="utf-8")
    env = dict(os.environ)
    env.update(BONSAI_VAULT=str(decoy), BONSAI_STATE=str(decoy_home / "state"),
               PYTHONPATH=str(project), USERPROFILE=str(decoy_home), HOME=str(decoy_home))
    reads = [{"name": "read_note", "arguments": {"path": "3 Resources/realonly.md"}},
             {"name": "read_note", "arguments": {"path": "3 Resources/decoyonly.md"}}]

    absolute = tmp_path / "absolute.env"
    real_state = tmp_path / "real" / "state"
    absolute.write_text(
        f"BONSAI_VAULT={real}\nBONSAI_STATE={real_state}\nBONSAI_RERANK_MODEL=none\n",
        encoding="utf-8")
    replies = {reply["id"]: reply for reply in _run_gateway(absolute, project, env, reads)}
    assert "REALVAULT" in replies[10]["result"]["content"][0]["text"]
    assert replies[11]["result"]["isError"] is True

    tilde = tmp_path / "tilde.env"
    tilde.write_text("BONSAI_VAULT=~/vault\nBONSAI_STATE=~/state\nBONSAI_RERANK_MODEL=none\n",
                     encoding="utf-8")
    replies = {reply["id"]: reply for reply in _run_gateway(tilde, project, env, reads)}
    for request_id in (10, 11):
        assert replies[request_id]["result"]["isError"] is True
        assert replies[request_id]["result"]["content"][0]["text"].endswith(access.REFUSED)
    assert not marker.exists()
    assert list((decoy_home / "state").iterdir()) == []


@needs_mcp
def test_a_relative_env_file_is_refused(tmp_path):
    """Check a relative --env-file path stops the gateway with exit code 2."""
    (tmp_path / "x.env").write_text("BONSAI_VAULT=C:/nowhere\n", encoding="utf-8")
    completed = subprocess.run([sys.executable, "-I", str(REPO / "gateway" / "__main__.py"),
                                "--env-file", "x.env"],
                               cwd=str(tmp_path), input=b"", capture_output=True, timeout=30)
    assert completed.returncode == 2 and b"absolute" in completed.stderr
