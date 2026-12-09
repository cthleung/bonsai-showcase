"""Run one pull of the Chrome history copy job: pick the profiles, copy each, log how each went.

The job writes no items and reads no visit, so it returns a report of zeros and says what happened
through the log, one line per profile by its folder name. A line never holds a URL, a title, a
profile's display name or an error's message. A dry run writes nothing and makes no folder.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

from ingest.sources.chrome_history import snapshot
from ingest.sources.chrome_history.profiles import (HISTORY_NAME, find_profile_folder,
                                                    list_history_folders, make_account_name)
from ingest.sources.chrome_history.snapshot import CopyPlan
from ingest.spec import PullReport, SourceContext

REFUSED_LINE = ("a profile name that isn't a folder directly inside Chrome's user data folder, or "
                "whose files lead somewhere else, was left out")


@dataclass(frozen=True)
class NamedProfile:
    """Pair a profile name from accounts.json with its copy plan, or None when it was refused."""

    handle: str
    plan: CopyPlan | None


@dataclass(frozen=True)
class Surroundings:
    """Hold what a pull takes from the computer it runs on, so a test can hand in made-up ones."""

    user_data_dir: Path | None
    host_name: str
    today: date
    sleep: Callable[[float], None]


def plan_profiles(context: SourceContext, surroundings: Surroundings, account: str,
                  handles: tuple[str, ...]) -> list[NamedProfile]:
    """Return a plan for each named profile, and None for a name that isn't a profile folder."""
    named = []
    for handle in handles:
        profile = find_profile_folder(surroundings.user_data_dir, handle)
        plan = None
        if profile is not None:
            target_dir = context.settings.snapshots_dir(context.source) / account / handle
            plan = CopyPlan(profile, target_dir.absolute(), surroundings.today.isoformat())
        named.append(NamedProfile(handle, plan))
    return named


def describe_profile(plan: CopyPlan) -> str:
    """Return the dry run's line for one profile: whether today's copy exists and its size."""
    try:
        noted = snapshot.note_files(plan.source_dir)
    except (OSError, ValueError):
        return f"{plan.source_dir.name}: {snapshot.UNREADABLE}"
    if HISTORY_NAME not in noted:
        return f"{plan.source_dir.name}: {snapshot.NOT_FOUND}"
    today_state = "exists" if plan.final_path.exists() else "doesn't exist yet"
    size = sum(note.size for note in noted.values())
    return f"{plan.source_dir.name}: today's copy {today_state}, a copy would take {size} bytes"


def log_dry_run(context: SourceContext, user_data_dir: Path, named: list[NamedProfile]) -> None:
    """Log what a pull would do, as folder names and byte counts and nothing from the data."""
    found = list_history_folders(user_data_dir)
    context.log(f"profile folders with a History file: {', '.join(found) or 'none'}")
    for profile in named:
        context.log(REFUSED_LINE if profile.plan is None else describe_profile(profile.plan))
    stored_bytes = snapshot.measure_folder(context.settings.snapshots_dir(context.source))
    context.log(f"the snapshots folder holds {stored_bytes} bytes")


def copy_named_profiles(context: SourceContext, named: list[NamedProfile],
                        sleep: Callable[[float], None]) -> PullReport:
    """Copy each named profile in turn, stopping between profiles when the time is spent."""
    for profile in named:
        if context.out_of_time():
            return PullReport(out_of_time=True)
        if profile.plan is None:
            context.log(REFUSED_LINE)
        else:
            context.log(f"{profile.handle}: {snapshot.copy_profile(profile.plan, sleep)}")
    return PullReport()


def run_pull(context: SourceContext, surroundings: Surroundings) -> PullReport:
    """Copy today's History file for each profile this computer's account names, or say why not."""
    account = make_account_name(surroundings.host_name)
    context.log(f"looking for the account {account} in accounts.json")
    handles = context.settings.handles_of(account, context.source)
    if not handles:
        context.log(f"nothing copied: the account lists no {context.source} profile names")
        return PullReport()
    user_data_dir = surroundings.user_data_dir
    if user_data_dir is None or not user_data_dir.is_dir():
        context.log("nothing copied: Chrome's user data folder isn't on this computer")
        return PullReport()
    named = plan_profiles(context, surroundings, account, handles)
    if context.dry_run:
        log_dry_run(context, user_data_dir, named)
        return PullReport()
    return copy_named_profiles(context, named, surroundings.sleep)
