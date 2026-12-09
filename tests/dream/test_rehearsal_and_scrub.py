"""Check the rehearsal follows the code, every prompt is scrubbed, and the filter's model.

That covers the rehearsal gate, every prompt being scrubbed in propose.call and reflect's
cached_call, the filter's model, and unknown visibility values counting as private. Every key and
repo here is made up.
"""
import datetime
import json
import subprocess

import pytest

from dream import guards, night, propose, reflect
import dream.filter

DAY = "2026-11-19"
NOW = datetime.datetime(2026, 11, 19, 3, 0)

FAKE_KEY = "sk-ant-" + "madeupmadeupmadeup1234567890"


def test_reflect_scrubs_keys_before_the_model_and_the_cache(tmp_path):
    """Check reflect scrubs a key out of the prompt before the model and the cache see it."""
    seen = []

    def runner(args, stdin_text, cwd):
        """Record the prompt and answer with an empty result."""
        seen.append(stdin_text)
        return {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.01,
                "modelUsage": {"m": {}}, "structured_output": {"items": []}}

    access = dream.filter.ModelAccess(guards.Budget(tmp_path / "state", DAY, 1.0), tmp_path, runner,
                                      None, lambda message: None)
    first = reflect.ModelCall("x", f"my key is {FAKE_KEY} ok", {"type": "object"}, 0.5, "m")
    answer, _, cached = reflect.cached_call(tmp_path / "cache", first, access)
    assert FAKE_KEY not in seen[0] and "[REDACTED:ANTHROPIC_KEY]" in seen[0]
    # the same prompt with the key already scrubbed is the same call, so it comes from the cache
    second = reflect.ModelCall("x", "my key is [REDACTED:ANTHROPIC_KEY] ok", {"type": "object"},
                               0.5, "m")
    _, _, cached = reflect.cached_call(tmp_path / "cache", second, access)
    assert cached and len(seen) == 1


# --- 6. the filter's model ------------------------------------------------------------------------

def test_the_filter_runs_on_the_current_haiku():
    """Check the filter runs on the current Haiku model."""
    assert dream.filter.FILTER_MODEL == "claude-haiku-5-5"


# --- the rehearsal follows the code  ---------------------------------------------------

def git(repo, *args):
    """Run git in the repo and return its output."""
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                           "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Make a git repo with a dream folder and one commit, and point the rehearsal gate at it."""
    repo_path = tmp_path / "repo"
    (repo_path / "dream").mkdir(parents=True)
    (repo_path / "dream" / "night.py").write_text("x = 1\n", encoding="utf-8")
    (repo_path / "README.md").write_text("made up\n", encoding="utf-8")
    git(repo_path, "init", "-q")
    git(repo_path, "add", "-A")
    git(repo_path, "commit", "-q", "-m", "one")
    monkeypatch.setattr(guards, "REPO", repo_path)
    return repo_path


def commit(repo, note_path, text, message="change"):
    """Write a file in the repo and commit it with this message."""
    path = repo / note_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


def test_a_rehearsal_stores_its_commit_and_passes_while_dream_is_unchanged(tmp_path, repo):
    """Check a rehearsal stores its commit and the gate stays open while dream is unchanged."""
    state = tmp_path / "state"
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    rehearsal_record = json.loads(
        (guards.dream_root(state) / "rehearsed.json").read_text(encoding="utf-8")
    )
    assert rehearsal_record["commit"] == git(repo, "rev-parse", "HEAD")
    assert rehearsal_record["dirty"] == []
    assert guards.rehearsal_problem(state) is None
    commit(repo, "README.md", "a change outside dream\n")
    assert guards.rehearsal_problem(state) is None


def test_a_change_under_dream_since_the_rehearsal_closes_the_gate(tmp_path, repo):
    """Check a change under dream/ since the rehearsal closes the gate."""
    state = tmp_path / "state"
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    commit(repo, "dream/night.py", "x = 2\n")
    why = guards.rehearsal_problem(state)
    assert why and "dream/" in why and "--on-copy" in why


def test_the_same_dream_files_by_another_history_still_pass(tmp_path, repo):
    """Check the same dream files reached by another history still pass."""
    state = tmp_path / "state"
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    commit(repo, "dream/night.py", "x = 2\n")
    commit(repo, "dream/night.py", "x = 1\n", message="back")
    assert guards.rehearsal_problem(state) is None


def test_a_change_under_common_since_the_rehearsal_closes_the_gate(tmp_path, repo):
    """Close the gate on a common/ change, since dream/ imports common/."""
    state = tmp_path / "state"
    commit(repo, "common/notes.py", "x = 1\n", message="add common")
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    commit(repo, "common/notes.py", "x = 2\n")
    reason = guards.rehearsal_problem(state)
    assert reason and "common/ changed" in reason and "--on-copy" in reason


def test_uncommitted_common_changes_close_the_gate_and_name_the_folder(tmp_path, repo):
    """Name common/ in the refusal when the uncommitted change is there."""
    state = tmp_path / "state"
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    (repo / "common").mkdir()
    (repo / "common" / "new.py").write_text("y = 1\n", encoding="utf-8")
    reason = guards.rehearsal_problem(state)
    assert "common/ has uncommitted changes" in reason


def test_uncommitted_dream_changes_close_the_gate(tmp_path, repo):
    """Check an uncommitted change under dream/ closes the gate."""
    state = tmp_path / "state"
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    (repo / "dream" / "new.py").write_text("y = 1\n", encoding="utf-8")
    assert "uncommitted" in guards.rehearsal_problem(state)


def test_a_rehearsal_on_uncommitted_code_never_opens_the_gate(tmp_path, repo):
    """Check a rehearsal on uncommitted code never opens the gate, even once it's undone."""
    state = tmp_path / "state"
    (repo / "dream" / "night.py").write_text("x = 3\n", encoding="utf-8")
    guards.mark_rehearsed(state, tmp_path / "copy", "t")
    git(repo, "checkout", "--", "dream/night.py")
    assert "uncommitted" in guards.rehearsal_problem(state)


def test_an_old_rehearsal_file_without_a_commit_is_refused(tmp_path, repo):
    """Check an old rehearsal file with no commit is refused."""
    state = tmp_path / "state"
    guards.save_json(guards.dream_root(state) / "rehearsed.json",
                     {"ok": True, "copy": "c", "when": "t"})
    assert "commit" in guards.rehearsal_problem(state)


def test_a_commit_this_checkout_doesnt_know_is_refused(tmp_path, repo):
    """Check a rehearsal commit this checkout doesn't know is refused."""
    state = tmp_path / "state"
    guards.save_json(guards.dream_root(state) / "rehearsed.json",
                     {"ok": True, "copy": "c", "when": "t", "commit": "0" * 40, "dirty": []})
    assert "--on-copy" in guards.rehearsal_problem(state)


def test_the_real_night_run_stops_with_a_log_line_when_dream_changed(settings, fake, repo):
    """Check the real night stops with a log line when dream changed after the rehearsal."""
    claude = fake()
    assert night.run(settings, on_copy=True, runner=claude, now=NOW) == 0
    rehearsal_record = json.loads(
        (guards.dream_root(settings.state) / "rehearsed.json").read_text(encoding="utf-8")
    )
    assert rehearsal_record["commit"] == git(repo, "rev-parse", "HEAD")
    commit(repo, "dream/night.py", "x = 2\n")
    calls = len(claude.calls)
    assert night.run(settings, runner=claude, now=NOW) == 2
    assert len(claude.calls) == calls
    log = (guards.dream_root(settings.state) / "night.log").read_text(encoding="utf-8")
    assert "refused" in log.splitlines()[-1] and "dream/ changed" in log.splitlines()[-1]
    assert not (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists()


def test_propose_call_scrubs_every_prompt(tmp_path):
    """Check propose.call scrubs a key out of every prompt."""
    seen = []

    def runner(args, stdin_text, cwd):
        """Record the prompt and answer with an empty result."""
        seen.append(stdin_text)
        return {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.01,
                "modelUsage": {"m": {}}, "structured_output": {}}

    propose.call(f"night prompt with {FAKE_KEY} in a source", {"type": "object"},
                 guards.Budget(tmp_path / "state", DAY, 1.0), tmp_path, runner)
    assert FAKE_KEY not in seen[0] and "[REDACTED:ANTHROPIC_KEY]" in seen[0]


def test_an_unknown_visibility_counts_as_private():
    """Check an unknown visibility counts as private when claims are combined."""
    assert reflect.combine_visibility(["creative", "creative"]) == "creative"
    assert reflect.combine_visibility(["public", "career"]) == "private"
    assert reflect.combine_visibility(["publik"]) == "private"
    assert reflect.combine_visibility([]) == "private"
