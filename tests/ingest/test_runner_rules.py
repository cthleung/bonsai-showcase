"""Check that the runner applies the visibility rules before any source, through the real runner."""
from __future__ import annotations

import importlib
import json
import time
from types import SimpleNamespace

import pytest

from common import events
from ingest import apply_rules, handles, registry, runner, visibility
from ingest.catalog import Catalog
from ingest.runner import run_sources
from ingest.settings import load
from ingest.units import write_units
from tests.ingest.conftest import (
    PACKAGE, make_item, make_rows, write_accounts, write_made_up_input)
from tests.ingest.test_units_helpers import SOURCE, make_unit

ingest_main = importlib.import_module("ingest.__main__")
PUBLIC = "public source made_up"
SECRET = "SENTINEL-PATTERN-ZQX"
# A line the rules file can't read: `bogus` isn't something a rule looks at.
UNREADABLE = f"public bogus {SECRET}"
TWO_SOURCES = ("made_up", "package_source")


def write_rules(ingest_settings, text: str) -> None:
    """Write the user's rules file, in the store's folder."""
    ingest_settings.store_dir.mkdir(parents=True, exist_ok=True)
    (ingest_settings.store_dir / visibility.FILE_NAME).write_text(text, encoding="utf-8")


def add_user_handle(ingest_settings, tmp_path):
    """Write accounts.json with one address of the user's and return the settings read again."""
    write_accounts(ingest_settings, {"personal": {"handles": {SOURCE: ["me@example.test"]}}})
    return load(tmp_path / "test.env")


def store_items(ingest_settings, count: int, tagged: str = "private") -> None:
    """Store `count` made-up items for the made-up source, tagged as given, without a run."""
    opened = Catalog.open(ingest_settings.db_path)
    try:
        opened.write_batch(SOURCE, [make_item(f"row-{number}", visibility=tagged)
                                    for number in range(1, count + 1)])
    finally:
        opened.close()


def store_units(ingest_settings, count: int) -> None:
    """Store `count` private items for the made-up source and a unit for each pair of them."""
    store_items(ingest_settings, count * 2)
    opened = Catalog.open(ingest_settings.db_path)
    try:
        write_units(opened, SOURCE, [
            make_unit(f"row-{pair * 2 - 1}", f"row-{pair * 2}", key=f"thread-{pair}/2026-01-01")
            for pair in range(1, count + 1)])
    finally:
        opened.close()


def read_unit_visibilities(ingest_settings) -> list[str]:
    """Return the stored visibility of every unit, in id order, from a read-only open."""
    opened = Catalog.open(ingest_settings.db_path, read_only=True)
    try:
        return [row["visibility"] for row in opened.connection.execute(
            "SELECT visibility FROM units ORDER BY id")]
    finally:
        opened.close()


def read_visibilities(ingest_settings) -> list[str]:
    """Return the stored visibility of every item, in id order, from a read-only open."""
    opened = Catalog.open(ingest_settings.db_path, read_only=True)
    try:
        found = opened.connection.execute("SELECT visibility FROM items ORDER BY id")
        return [row["visibility"] for row in found]
    finally:
        opened.close()


def read_rules_events(ingest_settings) -> list[events.Event]:
    """Return the events the rules step wrote, oldest first."""
    return [event for event in events.read_events(ingest_settings.state)
            if event.job == "ingest" and event.data.get("step") == apply_rules.STEP_NAME]


def read_state_text(ingest_settings) -> str:
    """Return every log and event file under the state folder as text, to look for a leak.

    The store's own folder is left out, because the user's rules file lives there.
    """
    return "".join(path.read_bytes().decode("utf-8", errors="replace")
                   for path in ingest_settings.state.rglob("*")
                   if path.is_file() and ingest_settings.store_dir not in path.parents)


def read_store_bytes(ingest_settings) -> dict[str, bytes]:
    """Return every file in the store's folder by name, with its bytes.

    SQLite makes a `-shm` index and an empty `-wal` beside a WAL store for any reader, a read-only
    one too. The `-shm` holds no data and is left out, and so is the `-wal`, which a test checks
    is empty with `read_wal_size`.
    """
    return {path.name: path.read_bytes() for path in ingest_settings.store_dir.iterdir()
            if path.is_file() and not path.name.endswith(("-shm", "-wal"))}


def read_wal_size(ingest_settings) -> int:
    """Return how many bytes the store's write-ahead log holds, 0 when there is none."""
    wal = ingest_settings.store_dir / "store.sqlite-wal"
    return wal.stat().st_size if wal.exists() else 0


def test_the_rules_are_read_from_the_file_once_per_run_with_two_sources_on(
        make_settings, monkeypatch):
    """Check one read of visibility.txt for a run with two sources, a re-tag and a picker."""
    switched = make_settings(TWO_SOURCES)
    write_made_up_input(switched, make_rows(2))
    write_rules(switched, PUBLIC)
    store_items(switched, 2)
    reads = []
    real_read = visibility.read_rules_text
    monkeypatch.setattr(visibility, "read_rules_text",
                        lambda path: reads.append(path) or real_read(path))
    outcome = run_sources(switched, package=PACKAGE)
    assert [result.failed_kind for result in outcome.results] == ["", ""]
    assert len(reads) == 1


def test_the_order_is_handles_then_the_re_tag_then_the_picker_then_each_source(
        make_settings, monkeypatch):
    """Check the order, and that both sources hold the picker built from the re-tag's rules."""
    switched = make_settings(TWO_SOURCES)
    write_made_up_input(switched, make_rows(1))
    order, rules_seen, objects = [], {}, {}

    def watch(module, name: str, label: str, keep_rules: bool = False):
        """Wrap a function so its call, the rules it got and what it returned are kept."""
        real = getattr(module, name)

        def wrapped(*arguments, **keywords):
            """Note the call, then do what the real function does."""
            order.append(label)
            if keep_rules:
                rules_seen[label] = arguments[1]
            objects[label] = real(*arguments, **keywords)
            return objects[label]
        monkeypatch.setattr(module, name, wrapped)
    real_handles = handles.write_user_handles

    def noting_handles(store, *rest):
        """Note whether the unit follower was already set when the handles are written."""
        objects["follower at handles"] = store.tag_follower
        return real_handles(store, *rest)
    monkeypatch.setattr(handles, "write_user_handles", noting_handles)
    watch(handles, "write_user_handles", "handles")
    watch(visibility, "retag_items", "retag", True)
    watch(visibility, "make_visibility_picker", "picker", True)
    real_run = runner.run_one

    def noting_run(entry, context, *rest):
        """Note the pull and the picker the source's catalog holds, then run it."""
        order.append(f"pull {entry.name}")
        objects[f"held by {entry.name}"] = context.catalog.visibility_picker
        return real_run(entry, context, *rest)
    monkeypatch.setattr(runner, "run_one", noting_run)
    run_sources(switched, package=PACKAGE)
    assert order == ["handles", "retag", "picker", "pull made_up", "pull package_source"]
    assert rules_seen["retag"] is rules_seen["picker"]
    assert objects["held by made_up"] is objects["picker"] is objects["held by package_source"]
    assert isinstance(objects["follower at handles"], apply_rules.UnitsFollowItems)


def test_a_real_runs_store_gets_the_unit_follower_and_a_dry_runs_store_gets_none(
        make_settings, monkeypatch):
    """Check what each source's catalog holds as its tag follower."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(1))
    held = []
    real_run = runner.run_one

    def noting_run(entry, context, *rest):
        """Note the follower the source's catalog holds, then run it."""
        held.append(context.catalog.tag_follower)
        return real_run(entry, context, *rest)
    monkeypatch.setattr(runner, "run_one", noting_run)
    run_sources(switched, dry_run=True, package=PACKAGE)
    run_sources(switched, package=PACKAGE)
    assert held[0] is None and isinstance(held[1], apply_rules.UnitsFollowItems)


def test_the_rules_event_comes_first_and_holds_counts_only(make_settings, tmp_path):
    """Check the one event of the step: its place before the sources, its keys and its values."""
    switched = make_settings(TWO_SOURCES)
    write_made_up_input(switched, make_rows(1))
    write_rules(switched, PUBLIC)
    switched = add_user_handle(switched, tmp_path)
    store_items(switched, 3)
    run_sources(switched, package=PACKAGE)
    logged = [event for event in events.read_events(switched.state) if event.job == "ingest"]
    assert logged[0].data["step"] == apply_rules.STEP_NAME
    assert [event.name for event in logged] == ["step.done"] * 3
    assert logged[0].data == {
        "step": "rules", "handles_written": 1, "items_looked_at": 3,
        "items_changed": 3, "units_changed": 0, "retag_finished": True}


def test_a_private_item_and_its_unit_follow_a_rule_change_to_public_in_one_run(make_settings):
    """Check the item, its unit and the saved fingerprint after one run under a new rule."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(1, first=101))
    store_units(switched, 1)
    write_rules(switched, PUBLIC)
    result = run_sources(switched, package=PACKAGE).results[0]
    assert result.report.items_added == 1
    assert read_unit_visibilities(switched) == ["public"]
    opened = Catalog.open(switched.db_path, read_only=True)
    assert visibility.read_rules_version(opened) == visibility.parse_rules(PUBLIC).fingerprint
    opened.close()
    assert read_visibilities(switched) == ["public"] * 3
    assert read_rules_events(switched)[0].data["units_changed"] == 1


class StepClock:
    """Stand in for `time` inside the re-tag: real time, plus ten seconds for each batch tagged."""

    def __init__(self) -> None:
        """Start with no batches done."""
        self.offset = 0.0

    def monotonic(self) -> float:
        """Return the time with the batches' seconds added."""
        return time.monotonic() + self.offset


def slow_down_batches(monkeypatch, seconds: float = 10.0) -> None:
    """Make each re-tag batch take `seconds` on the re-tag's clock, and two items fill a batch."""
    clock = StepClock()
    real_batch = visibility.tag_batch

    def slow_batch(*arguments):
        """Tag the batch, then move the clock on."""
        clock.offset += seconds
        return real_batch(*arguments)
    monkeypatch.setattr(visibility, "BATCH_SIZE", 2)
    monkeypatch.setattr(visibility, "tag_batch", slow_batch)
    monkeypatch.setattr(visibility, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(apply_rules, "time", SimpleNamespace(monotonic=clock.monotonic))


def test_a_re_tag_bigger_than_its_share_finishes_over_two_runs_and_the_sources_run_both_times(
        make_settings, monkeypatch):
    """Check six items, two to a batch, with a share that fits two batches in each run."""
    switched = make_settings(TWO_SOURCES)
    write_made_up_input(switched, make_rows(1, first=101))
    store_items(switched, 6)
    write_rules(switched, PUBLIC)
    slow_down_batches(monkeypatch)
    fingerprint = visibility.parse_rules(PUBLIC).fingerprint
    first = run_sources(switched, budget_seconds=40.0, package=PACKAGE)
    assert [result.failed_kind for result in first.results] == ["", ""]
    assert read_visibilities(switched)[:6] == ["public"] * 4 + ["private"] * 2
    assert read_rules_events(switched)[0].data["retag_finished"] is False
    opened = Catalog.open(switched.db_path, read_only=True)
    assert visibility.read_rules_version(opened) != fingerprint
    opened.close()
    second = run_sources(switched, budget_seconds=40.0, package=PACKAGE)
    assert [result.failed_kind for result in second.results] == ["", ""]
    assert read_visibilities(switched)[:6] == ["public"] * 6
    assert read_rules_events(switched)[1].data["retag_finished"] is True
    opened = Catalog.open(switched.db_path, read_only=True)
    assert visibility.read_rules_version(opened) == fingerprint
    opened.close()


def test_a_crash_partway_through_the_re_tag_keeps_every_finished_batch_with_its_units(
        make_settings, monkeypatch):
    """Check two batches done and a third that fails: their items and units stay in step."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(1, first=101))
    store_units(switched, 3)
    write_rules(switched, PUBLIC)
    slow_down_batches(monkeypatch)
    real_batch, calls = visibility.tag_batch, []

    def failing_third(*arguments):
        """Tag the first two batches as usual and fail on the third."""
        calls.append(arguments)
        if len(calls) == 3:
            raise RuntimeError(SECRET)
        return real_batch(*arguments)
    monkeypatch.setattr(visibility, "tag_batch", failing_third)
    outcome = run_sources(switched, package=PACKAGE)
    assert (outcome.rules_error, outcome.results) == ("RuntimeError", ())
    assert read_visibilities(switched) == ["public"] * 4 + ["private"] * 2
    assert read_unit_visibilities(switched) == ["public", "public", "private"]


@pytest.mark.parametrize("budget, share",[(400.0, 100.0), (60.0, 20.0), (8.0, 8.0), (0.0, 0.0)])
def test_the_re_tag_gets_a_quarter_of_the_budget_one_batch_at_least_and_never_more_than_all(
        budget, share):
    """Check the share for a long budget, a short one, one under a batch's time, and none."""
    assert apply_rules.retag_seconds(budget) == share


def run_under(ingest_settings, rules_text: str, rows: int = 2):
    """Write the rules and `rows` made-up rows, run the made-up source and return the outcome."""
    write_made_up_input(ingest_settings, make_rows(rows))
    write_rules(ingest_settings, rules_text)
    return run_sources(ingest_settings, package=PACKAGE)


def clear_handles(ingest_settings) -> None:
    """Empty the handles table, so a later run that writes a handle shows in the table."""
    opened = Catalog.open(ingest_settings.db_path)
    opened.connection.execute("DELETE FROM handles")
    opened.close()


def read_everything(ingest_settings) -> dict[str, list]:
    """Return every row of the tables a run could change, so two moments can be compared."""
    opened = Catalog.open(ingest_settings.db_path, read_only=True)
    try:
        return {table: [tuple(row) for row in opened.connection.execute(
            f"SELECT * FROM {table} ORDER BY 1, 2")]
            for table in ("items", "item_people", "units", "unit_items", "handles", "cursors",
                          "meta")}
    finally:
        opened.close()


def test_an_unreadable_rules_file_stops_the_run_by_kind_and_line_and_changes_nothing(
        make_settings, tmp_path):
    """Check the outcome, the one event, the untouched store and that no text leaks."""
    switched = add_user_handle(make_settings(TWO_SOURCES), tmp_path)
    run_under(switched, PUBLIC)
    clear_handles(switched)
    before = read_everything(switched)
    write_rules(switched, f"# a comment\n{UNREADABLE}\n")
    outcome = run_sources(switched, package=PACKAGE)
    assert (outcome.rules_error, outcome.results) == ("ConfigError, line 2", ())
    assert read_everything(switched) == before
    logged = read_rules_events(switched)[-1]
    assert (logged.name, logged.level) == ("step.failed", "warn")
    assert logged.data == {"step": "rules", "error": "ConfigError, line 2"}
    assert SECRET not in read_state_text(switched) and not switched.lock_path.exists()


def test_a_rules_file_that_cannot_be_opened_as_text_stops_the_run_with_a_kind_only(make_settings):
    """Check a file with bytes that aren't UTF-8: no line number to give, so none is made up."""
    switched = make_settings(("made_up",))
    switched.store_dir.mkdir(parents=True)
    (switched.store_dir / visibility.FILE_NAME).write_bytes(b"public source made_up \xff\xfe")
    outcome = run_sources(switched, package=PACKAGE)
    assert (outcome.rules_error, outcome.results) == ("ConfigError", ())
    assert read_rules_events(switched)[-1].data["error"] == "ConfigError"


def test_the_next_run_that_can_read_the_file_carries_on_as_if_the_bad_run_never_happened(
        make_settings):
    """Check one history entry for each item, which is all a good run alone would have made."""
    switched = make_settings(("made_up",))
    store_items(switched, 2)
    write_made_up_input(switched, make_rows(2, first=101))
    write_rules(switched, UNREADABLE)
    run_sources(switched, package=PACKAGE)
    run_sources(switched, package=PACKAGE)
    write_rules(switched, PUBLIC)
    run_sources(switched, package=PACKAGE)
    assert read_visibilities(switched)[:2] == ["public"] * 2
    assert read_rules_events(switched)[-1].data["items_changed"] == 2
    opened = Catalog.open(switched.db_path, read_only=True)
    entries = [json.loads(row["extra"]).get("before", []) for row in opened.connection.execute(
        "SELECT extra FROM items WHERE item_key IN ('row-1', 'row-2') ORDER BY id")]
    opened.close()
    assert [len(history) for history in entries] == [1, 1]


def test_a_dry_run_with_an_unreadable_file_prints_the_kind_and_line_and_counts_nothing(
        make_settings, monkeypatch, capsys):
    """Check the printed line, the exit code and that no source line or count comes out."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(3))
    write_rules(switched, f"# one\n# two\n{UNREADABLE}\n")
    monkeypatch.setattr(registry, "SOURCES_PACKAGE", PACKAGE)
    monkeypatch.setattr(ingest_main, "load", lambda: switched)
    assert ingest_main.main(["run", "--dry-run"]) == 1
    printed = capsys.readouterr().out
    assert "visibility rules step stopped the run (ConfigError, line 3)" in printed
    assert SECRET not in printed and "made_up:" not in printed and "note:" not in printed
    assert not switched.db_path.exists()


def test_a_dry_run_that_counts_says_a_real_run_re_tags_first(
        make_settings, monkeypatch, capsys):
    """Check the one sentence printed under a dry run's counts."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(2))
    monkeypatch.setattr(registry, "SOURCES_PACKAGE", PACKAGE)
    monkeypatch.setattr(ingest_main, "load", lambda: switched)
    assert ingest_main.main(["run", "--dry-run"]) == 0
    assert ingest_main.DRY_RUN_NOTE in capsys.readouterr().out
    assert ingest_main.main(["run"]) == 0
    assert ingest_main.DRY_RUN_NOTE not in capsys.readouterr().out


def read_unit_widths(ingest_settings) -> list[tuple[str, str]]:
    """Return each unit's visibility beside the one its items agree on, in unit id order."""
    opened = Catalog.open(ingest_settings.db_path, read_only=True)
    try:
        answers = []
        for unit in opened.connection.execute("SELECT id, visibility FROM units ORDER BY id"):
            found = opened.connection.execute(
                "SELECT items.visibility FROM unit_items JOIN items "
                "ON items.id = unit_items.item_id WHERE unit_items.unit_id = ?", (unit["id"],))
            answers.append((unit["visibility"], visibility.combine_visibilities(
                row["visibility"] for row in found)))
        return answers
    finally:
        opened.close()


def test_a_source_that_rewrites_items_before_the_walk_reaches_them_leaves_no_unit_wider(
        make_settings, monkeypatch):
    """Check a source that rewrites items before the walk reaches them leaves no wider unit behind.

    The rules go private and the walk stops after one batch. The source then rewrites the two
    items the walk hasn't reached, and a later run finishes it.
    """
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(1, first=101))
    store_units(switched, 3)
    write_rules(switched, PUBLIC)
    run_sources(switched, package=PACKAGE)
    assert read_unit_widths(switched) == [("public", "public")] * 3
    write_rules(switched, "private source made_up")
    write_made_up_input(switched, make_rows(2, first=5))
    slow_down_batches(monkeypatch, 20.0)
    run_sources(switched, budget_seconds=40.0, package=PACKAGE)
    assert [unit == items for unit, items in read_unit_widths(switched)] == [True] * 3
    assert read_unit_widths(switched)[2] == ("private", "private")
    monkeypatch.undo()
    write_made_up_input(switched, make_rows(1, first=101))
    run_sources(switched, budget_seconds=600.0, package=PACKAGE)
    assert read_unit_widths(switched) == [("private", "private")] * 3
    assert read_rules_events(switched)[-1].data["retag_finished"] is True


def test_a_picker_from_one_reading_is_never_kept_across_a_re_tag_of_another(
        make_settings, monkeypatch):
    """Check the case the reviews named, with a file that reads two ways.

    The first read gives public rules and any later one gives private rules, so a run that read
    twice would store its new item private while the re-tag made the others public.
    """
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(1, first=101))
    store_items(switched, 2)
    texts = iter([PUBLIC, "private source made_up"])
    monkeypatch.setattr(visibility, "read_rules_text", lambda path: next(texts))
    write_rules(switched, "private source made_up")
    outcome = run_sources(switched, package=PACKAGE)
    assert outcome.results[0].report.items_added == 1
    assert read_visibilities(switched) == ["public"] * 3
    opened = Catalog.open(switched.db_path, read_only=True)
    assert visibility.read_rules_version(opened) == visibility.parse_rules(PUBLIC).fingerprint
    opened.close()


@pytest.mark.parametrize("failing", ["write_user_handles", "retag_items"])
def test_a_failure_in_the_handles_or_the_re_tag_stops_the_run_before_any_pull(
        make_settings, monkeypatch, failing):
    """Check the kind in the outcome and the event, that no source is pulled, and the lock."""
    switched = make_settings(TWO_SOURCES)
    module = handles if failing == "write_user_handles" else visibility

    def broken(*arguments, **keywords):
        """Fail with a message that holds a private word."""
        raise ValueError(SECRET)
    monkeypatch.setattr(module, failing, broken)
    monkeypatch.setattr(runner, "run_one", lambda *arguments: pytest.fail("a source was pulled"))
    outcome = run_sources(switched, package=PACKAGE)
    assert outcome.rules_error == "ValueError" and outcome.results == ()
    logged = [event for event in events.read_events(switched.state) if event.job == "ingest"]
    assert [(event.name, event.level, event.data) for event in logged] == [
        ("step.failed", "warn", {"step": "rules", "error": "ValueError"})]
    assert SECRET not in read_state_text(switched)
    assert not switched.lock_path.exists()


class NotAnException(BaseException):
    """Stand in for an error that `except Exception` would let through, as sys.exit does."""


def test_an_error_that_is_not_an_exception_still_stops_the_run_by_kind(make_settings, monkeypatch):
    """Check that the step catches what a source's `sys.exit` would raise, like a pull does."""
    switched = make_settings(("made_up",))

    def odd(*arguments, **keywords):
        """Raise a BaseException that holds a private word."""
        raise NotAnException(SECRET)
    monkeypatch.setattr(visibility, "retag_items", odd)
    outcome = run_sources(switched, package=PACKAGE)
    assert (outcome.rules_error, outcome.results) == ("NotAnException", ())
    assert SECRET not in read_state_text(switched)


def test_ctrl_c_in_the_rules_step_is_not_swallowed(make_settings, monkeypatch):
    """Check that KeyboardInterrupt in the re-tag stops the run and lets the lock go."""
    switched = make_settings(("made_up",))

    def interrupted(*arguments, **keywords):
        """Behave as Ctrl+C does."""
        raise KeyboardInterrupt
    monkeypatch.setattr(visibility, "retag_items", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_sources(switched, package=PACKAGE)
    assert not switched.lock_path.exists()


def test_the_command_line_prints_the_kind_and_exits_1_when_the_rules_step_fails(
        make_settings, monkeypatch, capsys):
    """Check the printed line and the exit code, with nothing from the error's message in it."""
    switched = make_settings(("made_up",))
    monkeypatch.setattr(registry, "SOURCES_PACKAGE", PACKAGE)
    monkeypatch.setattr(ingest_main, "load", lambda: switched)

    def broken(*arguments, **keywords):
        """Fail with a private word in the message."""
        raise ValueError(SECRET)
    monkeypatch.setattr(handles, "write_user_handles", broken)
    assert ingest_main.main(["run"]) == 1
    printed = capsys.readouterr().out
    assert "visibility rules step stopped the run (ValueError)" in printed and SECRET not in printed


def test_a_dry_run_on_a_store_that_does_not_exist_yet_counts_and_makes_nothing(make_settings):
    """Check the count, and that no store, lock or log appears."""
    switched = make_settings(("made_up",))
    write_made_up_input(switched, make_rows(3))
    write_rules(switched, PUBLIC)
    outcome = run_sources(switched, dry_run=True, package=PACKAGE)
    assert outcome.results[0].report.items_added == 3 and outcome.rules_error == ""
    assert not switched.db_path.exists() and not switched.lock_path.exists()
    assert not switched.state.joinpath("logs").exists()


def test_a_dry_run_writes_no_byte_and_counts_as_the_real_run_after_it_does(
        make_settings, tmp_path):
    """Check the store folder's bytes, the handles table, and the same counts from both runs."""
    switched = add_user_handle(make_settings(("made_up",)), tmp_path)
    run_under(switched, PUBLIC)
    clear_handles(switched)
    write_made_up_input(switched, make_rows(3))
    before = read_store_bytes(switched)
    planned = run_sources(switched, dry_run=True, package=PACKAGE).results[0].report
    assert read_store_bytes(switched) == before and read_wal_size(switched) == 0
    done = run_sources(switched, package=PACKAGE).results[0].report
    assert (planned.items_added, planned.items_updated) == (done.items_added, done.items_updated)
    assert (done.items_added, done.items_updated) == (1, 0)


def test_a_dry_run_leaves_the_re_tag_and_the_handles_alone_but_counts_by_the_new_rules(
        make_settings, tmp_path):
    """Check that a rule change isn't applied on a dry run, and no handle is written."""
    switched = add_user_handle(make_settings(("made_up",)), tmp_path)
    run_under(switched, "# no rules yet\n")
    clear_handles(switched)
    write_rules(switched, PUBLIC)
    planned = run_sources(switched, dry_run=True, package=PACKAGE)
    assert planned.rules_error == "" and planned.results[0].report.items_updated == 2
    assert read_visibilities(switched) == ["private"] * 2
    opened = Catalog.open(switched.db_path, read_only=True)
    try:
        assert opened.connection.execute("SELECT COUNT(*) FROM handles").fetchone()[0] == 0
        assert visibility.read_rules_version(opened) != visibility.parse_rules(PUBLIC).fingerprint
    finally:
        opened.close()
    assert not read_rules_events(switched)[1:]
