"""Pin what the two command lines hand to run, so a change to run's signature can't drop a flag.

Each test calls main() with a made-up config and a fake claude, and checks the exit code, what it
printed, how many model calls it made and which files it wrote. Every chat is made up.
"""
import pytest

import dream.filter
from dream import reflect
from tests.dream.test_filter import Model as FilterModel
from tests.dream.test_filter import chats  # noqa: F401
from tests.dream.test_reflect import JULY, Model, months  # noqa: F401


@pytest.fixture
def filter_cli(chats, settings, monkeypatch):
    """Return a function that runs `python -m dream.filter` with the made-up config."""
    monkeypatch.setattr(dream.filter.config, "load", lambda *args, **kwargs: settings)
    model = FilterModel()
    monkeypatch.setattr(dream.filter.propose, "subprocess_runner", model)

    def run_main(*argv: str) -> int:
        """Run the filter's main with these arguments."""
        return dream.filter.main(list(argv))

    run_main.model = model
    return run_main


def test_the_filter_command_passes_its_cap_limit_and_batch_to_run(filter_cli, capsys):
    """Check the filter command hands its cap, limit and batch flags to run."""
    assert filter_cli("--cap-usd", "1", "--limit", "3", "--batch", "2") == 0
    assert len(filter_cli.model.calls) == 2
    assert capsys.readouterr().out.endswith(
        "month    scored  about the user\n2025-07       1       1\n2025-08       2       1\n")


def test_the_filter_command_with_no_cap_is_refused_and_asks_nothing(filter_cli):
    """Check the filter command with no cap exits with 2 and asks the model nothing."""
    assert filter_cli() == 2
    assert filter_cli.model.calls == []


def test_the_filter_table_flag_asks_nothing_and_needs_no_cap(filter_cli, capsys):
    """Check the filter's --table flag asks the model nothing and needs no cap."""
    assert filter_cli("--table") == 0
    assert filter_cli.model.calls == []
    assert capsys.readouterr().out == "month    scored  about the user\n"


def test_the_filter_vault_flag_reads_that_vault_instead(filter_cli, settings, tmp_path, capsys):
    """Check --vault reads that vault instead, and a missing one exits with 2."""
    empty = tmp_path / "empty vault"
    empty.mkdir()
    assert filter_cli("--vault", str(empty), "--table") == 0
    assert capsys.readouterr().out == "month    scored  about the user\n"
    assert filter_cli("--vault", str(tmp_path / "missing"), "--table") == 2


@pytest.fixture
def reflect_cli(months, settings, monkeypatch):
    """Return a function that runs `python -m dream.reflect` with the made-up config."""
    monkeypatch.setattr(reflect.config, "load", lambda *args, **kwargs: settings)
    model = Model({"2025-07": JULY})
    monkeypatch.setattr(reflect.propose, "subprocess_runner", model)

    def run_main(*argv: str) -> int:
        """Run reflect's main with these arguments."""
        return reflect.main(list(argv))

    run_main.model = model
    return run_main


def test_the_reflect_command_writes_the_notes_to_the_out_folder(reflect_cli, tmp_path):
    """Check the reflect command writes its notes to the --out folder."""
    out_folder = tmp_path / "notes"
    code = reflect_cli(
        "--from", "2025-07", "--to", "2025-07", "--cap-usd", "3", "--out", str(out_folder)
    )
    assert code == 0
    assert sorted(path.name for path in out_folder.iterdir()) == [
        "README.md", "spike claims to label.md", "spike diary 2025-07.md",
        "spike facts digest.md", "spike gist.md"]


def test_the_reflect_command_without_a_cap_or_an_out_is_refused(reflect_cli, tmp_path):
    """Check the reflect command exits with 2 without a cap or without an --out folder."""
    assert reflect_cli("--from", "2025-07", "--to", "2025-07", "--out", str(tmp_path / "a")) == 2
    assert reflect_cli("--from", "2025-07", "--to", "2025-07", "--cap-usd", "3") == 2
    assert reflect_cli.model.calls == []


def test_the_reflect_dry_run_flag_prints_the_notes_and_writes_nothing(
        reflect_cli, tmp_path, capsys):
    """Check reflect's --dry-run prints the notes and writes nothing."""
    code = reflect_cli("--from", "2025-07", "--to", "2025-07", "--cap-usd", "3", "--dry-run")
    assert code == 0
    printed = capsys.readouterr().out
    assert "===== spike diary 2025-07.md" in printed and "===== README.md" in printed
    assert list(tmp_path.rglob("spike*")) == []


def test_the_reflect_max_chats_flag_limits_the_chats_read(reflect_cli, tmp_path):
    """Check --max-chats limits how many chats go into the claims prompt."""
    reflect_cli("--from", "2025-07", "--to", "2025-07", "--cap-usd", "3", "--max-chats", "1",
                "--out", str(tmp_path / "one"))
    prompt = reflect_cli.model.prompts("claims")[0]
    assert "C1" in prompt and "C2" not in prompt.split("# Chats from")[1]


def test_the_reflect_pick_flag_takes_the_filters_busiest_months(reflect_cli, tmp_path):
    """Check --pick takes the filter's busiest months."""
    assert reflect_cli("--pick", "1", "--cap-usd", "3", "--out", str(tmp_path / "picked")) == 0
    assert (tmp_path / "picked" / "spike diary 2025-07.md").exists() or (
        tmp_path / "picked" / "spike diary 2025-08.md").exists()
