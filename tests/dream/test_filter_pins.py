"""Pin what dream.filter sends to the model, saves and logs, so a refactor can't change any of it.

The prompts here are saved in full (tests/dream/golden/filter_run.json). The scores sidecar, the
run record and the night log lines are pinned with their key order. Nothing here is real vault
content: every chat and note is made up.
"""
import json

import pytest

from common.notes import render
import dream.filter
from dream import guards
from tests.dream.conftest import write
from tests.dream.golden_support import check_golden, normalize_all, read_files
from tests.dream.test_filter import Model, NOW, chat, chats, no_real_claude  # noqa: F401


class FailsSecondCall(Model):
    """Answer the first call, then stop with an error result on every call after it."""

    def __call__(self, args, stdin_text, cwd):
        """Answer like Model for the first call and return claude's error result for the rest."""
        if self.calls:
            self.calls.append((args, stdin_text))
            return {"type": "result", "subtype": "error_max_turns", "is_error": True,
                    "total_cost_usd": 0.02, "modelUsage": {dream.filter.FILTER_MODEL: {}}}
        return super().__call__(args, stdin_text, cwd)


def record_run(settings, tmp_path, monkeypatch, capsys, model, **options) -> dict:
    """Run the filter once and return its exit code, logs, prompts and saved files."""
    logged: list[str] = []
    monkeypatch.setattr(guards, "log", lambda state, message, echo=True: logged.append(message))
    capsys.readouterr()
    code = dream.filter.run(
        settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW, **options)
    )
    pstate = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    saved = read_files(pstate, tmp_path)
    spend = json.loads(
        (guards.dream_root(settings.state) / "spend.json").read_text(encoding="utf-8")
    )
    return normalize_all({
        "exit": code, "stdout": capsys.readouterr().out, "log": logged,
        "calls": [{"args": args, "prompt": prompt} for args, prompt in model.calls],
        "profile_files": {name: (json.loads(text) if name.endswith(".json") else text)
                          for name, text in saved.items() if not name.endswith("lock")},
        "spend": spend}, tmp_path)


@pytest.fixture
def with_people(chats):
    """Add a People note, so the prompt carries the notes' context, and an excluded topic."""
    write(chats.vault, "2 Areas/People/Riley.md",
          render({"name": "riley", "source": "author"},
                 "A made-up friend who borrows the laptop.\n"))
    write(chats.vault, "2 Areas/Profile/Tools.md",
          render({"name": "tools", "source": "author"},
                 "# Tools\n\n- Uses vim keys\n- Dislikes pineapple pizza\n"))
    (chats.state / dream.filter.EXCLUDE_FILE).write_text("pineapple\n", encoding="utf-8")
    return chats


def test_a_run_in_three_batches_sends_saves_and_logs_these_exact_things(
        with_people, tmp_path, monkeypatch, capsys):
    """Check a run in three batches sends, saves and logs exactly what the golden file holds."""
    actual = {"three batches": record_run(with_people, tmp_path, monkeypatch, capsys, Model(),
                                          batch_size=2)}
    check_golden("filter_run_batches", actual)


def test_a_failed_second_call_saves_the_first_and_records_the_error(
        with_people, tmp_path, monkeypatch, capsys):
    """Check a failed second call keeps the first call's scores and records the error."""
    actual = record_run(with_people, tmp_path, monkeypatch, capsys, FailsSecondCall(), batch_size=2)
    assert actual["exit"] == 1
    check_golden("filter_run_failed", actual)


def test_the_limit_and_the_table_only_run_are_pinned(with_people, tmp_path, monkeypatch, capsys):
    """Check the --limit run and the table-only run match their golden file."""
    limited = record_run(with_people, tmp_path, monkeypatch, capsys, Model(), limit=2, batch_size=1)
    only_table = record_run(with_people, tmp_path, monkeypatch, capsys, Model(), only_table=True)
    check_golden("filter_run_limit", {"limit 2": limited, "table only": only_table})


def test_a_rerun_with_nothing_new_prints_the_table_and_asks_nothing(
        with_people, tmp_path, monkeypatch, capsys):
    """Check a rerun with nothing new prints the table and asks the model nothing."""
    record_run(with_people, tmp_path, monkeypatch, capsys, Model())
    again = record_run(with_people, tmp_path, monkeypatch, capsys, Model())
    check_golden("filter_run_nothing_new", again)


def test_redact_topics_drops_whole_sections_and_nested_bullets_exactly():
    """Check redact_topics drops a topic's sections, bullets and paragraphs, and keeps the rest."""
    text = (
        "# Top\n\n"
        "- keep one\n"
        "- the secret topic lives here\n"
        "\n"
        "  - deeper item with a blank line above\n"
        "\n"
        "    - deepest item\n"
        "- keep two\n"
        "  - keep two child\n"
        "\n"
        "a paragraph about the secret\ntopic over two lines\n\n"
        "## Mid\n\n"
        "text about the Secret Topic\n\n"
        "### Under mid\n\n"
        "- kept under the sub heading\n\n"
        "#### Deeper still\n\n"
        "- kept under the deeper heading\n\n"
        "## Next\n\n"
        "- kept after the dropped section\n"
        "1. numbered secret topic\n"
        "   continuation line of the numbered item\n"
        "2) next numbered stays\n\n"
        "```\nsecret topic inside a fence\n```\n\n"
        "~~~\n# heading in a tilde fence\n~~~\n\n"
        "- last item\n"
    )
    assert dream.filter.redact_topics(text, ["secret topic"]) == (
        "# Top\n\n- keep one\n- keep two\n  - keep two child\n\n"
        "## Mid\n\n### Under mid\n\n- kept under the sub heading\n\n"
        "#### Deeper still\n\n- kept under the deeper heading\n\n"
        "## Next\n\n- kept after the dropped section\n2) next numbered stays\n\n"
        "~~~\n# heading in a tilde fence\n~~~\n\n- last item\n")
