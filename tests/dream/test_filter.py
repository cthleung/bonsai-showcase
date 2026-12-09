"""Check dream/filter.py against made-up chat notes and a fake model.

No test makes a real claude call or reads a real vault.
"""
import datetime
import re

import pytest

from capture.chatnote import Chat, Turn, write_chat
from common.notes import render
import dream.filter
from dream import guards, propose
from tests.dream.conftest import write

DAY = "2026-11-19"
NOW = datetime.datetime(2026, 11, 19, 10, 0)

# title -> (score, whose, reason)
SCORES = {
    "lora rank sweep": (8, "user", "their own training project"),
    "my editor setup": (6, "user", "how they like their tools"),
    "capital of peru": (1, "user", "a trivia lookup"),
    "riley bike chain": (0, "other", "riley's chat on the shared laptop"),
}


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Make any test that reaches the real claude CLI fail."""
    def refuse(*args, **kwargs):
        """Stop the test that tried to run the real claude CLI."""
        pytest.fail("a test tried to run the real claude CLI")
    monkeypatch.setattr(propose, "subprocess_runner", refuse)


class Model:
    """Stand in for claude, scoring the made-up chats by title and recording each call."""

    def __init__(self, scores=None, cost=0.01):
        """Set the scores the fake gives, its cost per call and its call record."""
        self.scores = SCORES if scores is None else scores
        self.cost, self.calls = cost, []

    def __call__(self, args, stdin_text, cwd):
        """Record the call and return a scored answer for every chat title it knows."""
        self.calls.append((args, stdin_text))
        items = []
        for key, title in re.findall(r"^## (C\d+)\n\ntitle: (.*)$", stdin_text, re.M):
            if title in self.scores:
                score, whose, reason = self.scores[title]
                items.append({"key": key, "score": score, "whose": whose,
                              "written_by_other": whose == "other", "reason": reason})
        return {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "total_cost_usd": self.cost,
            "modelUsage": {dream.filter.FILTER_MODEL: {}},
            "structured_output": {"chats": items},
        }


def chat(settings, conversation_id, title, prompts, created="2025-07-10"):
    """Write a made-up chat note and return its path."""
    turns = [Turn(prompt, f"the answer to {prompt}", created) for prompt in prompts]
    path, _ = write_chat(settings,
                         Chat("chatgpt", conversation_id, title, "https://x.invalid", created,
                              created, turns, "chatgpt-export"),
                         {}, today=created)
    return path


@pytest.fixture
def chats(settings):
    """Write four made-up chats of different kinds and return the settings."""
    chat(settings, "c-lora", "lora rank sweep",
         ["I always start my sweeps at rank 8 because it trains fast"])
    chat(settings, "c-edit", "my editor setup", ["I use vim keys everywhere, set that up for me"],
         created="2025-08-02")
    chat(
        settings, "c-peru", "capital of peru", ["what is the capital of peru"], created="2025-08-03"
    )
    chat(settings, "c-bike", "riley bike chain", ["riley here, my chain slips on every hill"],
         created="2025-09-01")
    return settings


def test_scores_go_to_a_sidecar_not_the_notes(chats, settings):
    """Check scores go to a sidecar file and leave the chat notes untouched."""
    before = {path: path.read_text(encoding="utf-8")
              for path in (settings.vault / "3 Resources/chats").rglob("*.md")}
    model = Model()
    assert (
        dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
        == 0
    )
    after = {path: path.read_text(encoding="utf-8")
             for path in (settings.vault / "3 Resources/chats").rglob("*.md")}
    assert before == after
    scores = dream.filter.load_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    )
    by_title = {re.sub(r"^\d{4}-\d{2}-\d{2} | \(.*\)\.md$", "", note_path.split("/")[-1]): entry
                for note_path, entry in scores.items()}
    assert by_title["lora rank sweep"]["score"] == 8
    assert by_title["riley bike chain"]["whose"] == "other"
    assert all(entry["month"] for entry in scores.values())


def test_the_call_uses_the_cheap_model_and_its_own_ledger_line(chats, settings):
    """Check the call uses the cheap model and spends from its own ledger line."""
    model = Model(cost=0.02)
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
    args = model.calls[0][0]
    assert args[args.index("--model") + 1] == dream.filter.FILTER_MODEL
    assert args[args.index("--tools") + 1] == ""
    assert float(args[args.index("--max-budget-usd") + 1]) <= dream.filter.MAX_CALL_USD
    spend = guards.load_json(guards.dream_root(settings.state) / "spend.json", {})
    assert spend == {f"{DAY} profile": 0.02}


def test_only_users_turns_reach_the_model(chats, settings):
    """Check only the user's turns reach the model, never the AI's answers."""
    model = Model()
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
    prompt = model.calls[0][1]
    assert "I always start my sweeps" in prompt
    assert "the answer to" not in prompt


def test_a_rerun_scores_only_what_changed(chats, settings):
    """Check a rerun scores only the chats that changed."""
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=Model(), now=NOW))
    model = Model()
    assert (
        dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
        == 0
    )
    asked = "".join(call[1] for call in model.calls)
    assert "lora rank sweep" not in asked and "my editor setup" not in asked
    # the fixture chat the fake never answers waits for the next run
    assert "ramen in sapporo" in asked


def test_excluded_and_archived_chats_are_never_scored(chats, settings):
    """Check excluded and archived chats and excluded topics never reach the model."""
    path = chat(settings, "c-x", "secret health thing", ["about my made up dentist appointment"],
                created="2025-08-05")
    meta_text = path.read_text(encoding="utf-8").replace("tags: [chat]",
                                                         "excluded: junk\ntags: [chat]")
    path.write_text(meta_text, encoding="utf-8")
    write(settings.vault, "4 Archive/chats-excluded/riley/2025-08-01 x (abc).md", "made up\n")
    (settings.state / dream.filter.EXCLUDE_FILE).write_text(
        "# topics\nvim keys\n", encoding="utf-8"
    )
    model = Model()
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
    prompt = "".join(call[1] for call in model.calls)
    assert "dentist appointment" not in prompt
    assert "vim keys" not in prompt          # the excluded topic never reaches the model
    assert "lora rank sweep" in prompt


def test_people_notes_go_in_the_prompt(chats, settings):
    """Check the People notes go into the prompt."""
    riley_note = render({"name": "riley", "source": "author"},
                        "A made-up friend who borrows the laptop.\n")
    write(settings.vault, "2 Areas/People/Riley.md", riley_note)
    model = Model()
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
    assert "A made-up friend who borrows the laptop." in model.calls[0][1]


def test_bad_answers_are_dropped(chats, settings):
    """Check an unknown key, a repeated key and an out-of-range score are dropped."""
    class Bad(Model):
        def __call__(self, args, stdin_text, cwd):
            """Answer like Model, plus an unknown key, a repeated key and an out-of-range score."""
            result = super().__call__(args, stdin_text, cwd)
            result["structured_output"]["chats"] += [{"key": "C99", "score": 5, "whose": "user",
                                                      "written_by_other": False, "reason": "x"},
                                                     {"key": "C1", "score": 3, "whose": "user",
                                                      "written_by_other": False,
                                                      "reason": "repeat"}]
            result["structured_output"]["chats"][0]["score"] = 11
            return result
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=Bad(), now=NOW))
    scores = dream.filter.load_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    )
    assert all(0 <= entry["score"] <= 10 for entry in scores.values())
    assert len(scores) == 3      # the out-of-range one waits for the next run


def test_no_cap_means_no_call(chats, settings):
    """Check a run with no cap exits with 2 and asks the model nothing."""
    model = Model()
    assert dream.filter.run(settings, dream.filter.ScoreRequest(runner=model, now=NOW)) == 2
    assert model.calls == []


def test_stop_file_in_the_real_vault_stops_a_copy_run(chats, settings, tmp_path):
    """Check a STOP file in the real vault stops a run on a copy."""
    copy = tmp_path / "copy"
    import shutil
    shutil.copytree(settings.vault, copy)
    write(settings.vault, "0 Inbox/STOP dream.md", "stop\n")
    model = Model()
    assert (
        dream.filter.run(
            settings, dream.filter.ScoreRequest(vault=copy, cap_usd=1.0, runner=model, now=NOW)
        )
        == 2
    )
    assert model.calls == []


def test_a_held_dream_lock_doesnt_block_the_filter(chats, settings):
    """Check a held dream lock doesn't block the filter."""
    with guards.Lock(settings.state, NOW):
        assert (
            dream.filter.run(
                settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=Model(), now=NOW)
            )
            == 0
        )


def test_pick_months_takes_the_best_run_and_ties_go_recent():
    """Check pick_months takes the best run of months, and the later run wins a tie."""
    counts = {"2025-01": {"about": 5}, "2025-02": {"about": 5}, "2025-03": {"about": 0},
              "2025-06": {"about": 4}, "2025-07": {"about": 3}, "2025-08": {"about": 3}}
    assert dream.filter.pick_months(counts) == ["2025-06", "2025-07",
                                                "2025-08"]   # 10 each, the later run wins
    counts["2025-02"]["about"] = 6
    assert dream.filter.pick_months(counts) == ["2025-01", "2025-02", "2025-03"]
    assert dream.filter.pick_months({"2025-12": {"about": 1},
                                     "2026-01": {"about": 1}}) == ["2025-12", "2026-01"]
    assert dream.filter.months_between("2025-11", "2026-02") == [
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
    ]


def test_about_user_needs_user_and_the_score():
    """Check a chat counts as about the user only when it's theirs and its score is high enough."""
    assert dream.filter.about_user({"whose": "user", "score": dream.filter.PROFILE_MIN})
    assert not dream.filter.about_user(
        {"whose": "user", "score": dream.filter.PROFILE_MIN - 1}
    )
    assert not dream.filter.about_user({"whose": "other", "score": 10})


def test_each_run_is_recorded_with_its_cost(chats, settings):
    """Check each run is recorded with its cost and its number of scored chats."""
    dream.filter.run(
        settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=Model(cost=0.03), now=NOW)
    )
    runs = guards.load_json(dream.filter.profile_state(settings.state, settings.vault,
                                                       settings.vault) / dream.filter.FILTER_RUNS,
                            [])
    assert len(runs) == 1 and runs[0]["cost"] == 0.03 and runs[0]["scored"] == 4
