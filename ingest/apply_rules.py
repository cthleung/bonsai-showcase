"""Apply the user's visibility rules at the start of a run, before any source writes.

    follower = install_unit_follower(store)                              # a real run, store open
    step = apply_rules(store, ingest_settings, budget_seconds)          # a real run
    step = load_rules_for_dry_run(store, ingest_settings)               # a dry run

In this order, on one store the runner has just opened:

1. Load `visibility.txt` once. The picker and the re-tag are both built from that one object, so
   a re-tag can never finish under one reading of the file while the sources write under another.
   A file that can't be read stops the run here, before anything is written: the step raises the
   ConfigError, and the runner logs its kind and the line's number and never the line's text.
2. Write the user's handles from `accounts.json`.
3. Re-tag the stored items inside a share of the run's time. The share is a quarter of the run's
   budget and never less than one batch needs (RETAG_SHARE and ONE_BATCH_SECONDS). A re-tag that
   runs out of time carries on next run, from its cursor, and the sources still run after it.
4. Set the catalog's visibility picker, which stays set for every source of the run.

Units follow their items through the catalog, not through this step. The runner sets
`catalog.tag_follower` to a UnitsFollowItems as soon as a real run's store is open, and the catalog
calls it inside the write's own transaction whenever a write changes an item's visibility or
`excluded`, whoever wrote it, so the re-tag, a source's own write and any later step all leave
every unit as wide as its items, with a write's items and units committing together. No
transaction is open around the whole re-tag, so a re-tag that stops at its deadline, or a crash,
keeps every finished batch with its units in step.

A dry run opens the store read-only. It loads the rules and sets the picker, which builds with no
mark on a read-only store, and skips the handles and the re-tag, because each writes. The counts a
source plans then come from the same answers a real run would store, with one difference: a real
run re-tags the stored items first, so an item a dry run counts as updated may already be right
by the time a real run's source writes it.

Nothing here logs a handle, a rule's pattern, a key or text. The counts, the kind of an error and
the number of a bad line in the rules file are all that leave this module.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from common import config, events
from ingest import handles, units, visibility
from ingest.catalog import Catalog
from ingest.settings import IngestSettings

# The share of a run's budget the re-tag may use before the sources start.
RETAG_SHARE = 0.25
# What one batch of the re-tag needs, so a short run still gets through at least one.
ONE_BATCH_SECONDS = 20.0
STEP_NAME = "rules"
# How a rules file's ConfigError names a bad line, which is all of it that's safe to log.
LINE_PATTERN = re.compile(rf"{re.escape(visibility.FILE_NAME)} line ([0-9]+) ")


@dataclass(frozen=True)
class RulesStep:
    """Count what the rules step did, with no handle, pattern, key or text in it.

    `retag_finished` says every stored item is now tagged under the rules.
    """

    handles_written: int = 0
    items_looked_at: int = 0
    items_changed: int = 0
    units_changed: int = 0
    retag_finished: bool = False


@dataclass
class UnitsFollowItems:
    """Work the tags of the units out again for items whose tags a write changed.

    The catalog calls it inside the write's own transaction, so the units of a write change with
    its items or not at all. It counts the units it changed, for the step's event.
    """

    store: Catalog
    units_changed: int = 0

    def __call__(self, item_ids: list[int]) -> None:
        """Work out the tags again for the units that hold these items."""
        self.units_changed += units.retag_units(self.store, item_ids)


def install_unit_follower(store: Catalog) -> UnitsFollowItems:
    """Make the catalog call a UnitsFollowItems for every write that changes an item's tags."""
    follower = UnitsFollowItems(store)
    store.tag_follower = follower
    return follower


def retag_seconds(budget_seconds: float) -> float:
    """Return how many seconds the re-tag may use out of a run's budget.

    That's a quarter of the budget, or one batch's worth when a quarter is less, and never more
    than the budget itself, so a run with no time left re-tags nothing.
    """
    return min(budget_seconds, max(RETAG_SHARE * budget_seconds, ONE_BATCH_SECONDS))


def describe_error(error: BaseException) -> str:
    """Return the error's kind, with the line's number when it's a bad line in the rules file.

    Nothing else from the error's message is kept, because a message can quote private text.
    """
    kind = type(error).__name__
    found = LINE_PATTERN.search(str(error)) if isinstance(error, config.ConfigError) else None
    return f"{kind}, line {found.group(1)}" if found else kind


def write_handles_and_retag(store: Catalog, ingest_settings: IngestSettings,
                            rules: visibility.Rules, deadline: float) -> RulesStep:
    """Write the user's handles, then re-tag the stored items under the rules.

    The units of the items it changes follow through the catalog's tag follower, if one is set.
    """
    follower = store.tag_follower
    moved_before = follower.units_changed if isinstance(follower, UnitsFollowItems) else 0
    written = handles.write_user_handles(store, ingest_settings)
    result = visibility.retag_items(store, rules, deadline, visibility.BATCH_SIZE)
    moved = follower.units_changed - moved_before if isinstance(follower, UnitsFollowItems) else 0
    return RulesStep(handles_written=written, items_looked_at=result.looked_at,
                     items_changed=result.changed, units_changed=moved,
                     retag_finished=result.finished)


def apply_rules(store: Catalog, ingest_settings: IngestSettings,
                budget_seconds: float) -> RulesStep:
    """Load the rules once, write the handles, re-tag, and set the picker for the sources.

    The re-tag stops at the end of its share of `budget_seconds`. Any error, a rules file that
    can't be read included, reaches the caller before the handles are written or anything else
    changes, and the caller stops the run before a source writes.
    """
    rules = visibility.load_rules(ingest_settings)
    deadline = time.monotonic() + retag_seconds(budget_seconds)
    step = write_handles_and_retag(store, ingest_settings, rules, deadline)
    store.visibility_picker = visibility.make_visibility_picker(store, rules)
    return step


def load_rules_for_dry_run(store: Catalog, ingest_settings: IngestSettings) -> RulesStep:
    """Load the rules once and set the picker, and do nothing else, for a dry run.

    The store is read-only, so there are no handles to write and nothing to re-tag, and the picker
    builds with no mark. A rules file that can't be read raises, as it does for a real run.
    """
    rules = visibility.load_rules(ingest_settings)
    store.visibility_picker = visibility.make_visibility_picker(store, rules)
    return RulesStep()


def make_summary(step: RulesStep) -> str:
    """Return the counts of a step as one short line."""
    done = "finished" if step.retag_finished else "not finished"
    return (f"{step.handles_written} handles written, {step.items_looked_at} items looked at, "
            f"{step.items_changed} changed, {step.units_changed} units changed, re-tag {done}")


def write_step_event(event_log: events.RunLog, step: RulesStep) -> None:
    """Write the one event of the rules step, which holds counts only."""
    data = {"step": STEP_NAME, "handles_written": step.handles_written,
            "items_looked_at": step.items_looked_at, "items_changed": step.items_changed,
            "units_changed": step.units_changed, "retag_finished": step.retag_finished}
    event_log.write("step.done", f"ingest {STEP_NAME}: {make_summary(step)}", data=data)
