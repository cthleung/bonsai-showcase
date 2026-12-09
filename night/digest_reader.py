"""Read a day's digest and its sidecar, so the daily update can list the proposals still waiting.

The dream writes each digest note with a sidecar, a JSON file of the proposals behind its boxes
(dream/digest.py). The daily update only reads them, and it never ticks or changes a box.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dream import guards
from dream.digest import digest_rel, sidecar_path


@dataclass
class Digest:
    """Hold one day's digest note and its sidecar, the file of proposals the dream wrote with it."""

    day: str
    path: Path
    proposals: list[dict]
    held: list[dict]


def is_waiting(proposal: dict) -> bool:
    """Say whether a proposal still has a box a tick can count: not applied, undone or failed."""
    done = proposal.get("applied") or proposal.get("undone") or proposal.get("failed")
    return bool(proposal.get("line")) and not done


def load_digest(vault: Path, dream_state: Path, day: str) -> Digest | None:
    """Return one day's digest with its sidecar, or None when either is missing or unreadable."""
    path = Path(vault) / digest_rel(day)
    try:
        sidecar = guards.load_json(sidecar_path(dream_state, day), None)
    except (OSError, ValueError):
        return None
    if not isinstance(sidecar, dict) or not path.is_file():
        return None
    return Digest(day, path, list(sidecar.get("proposals") or []), list(sidecar.get("held") or []))
