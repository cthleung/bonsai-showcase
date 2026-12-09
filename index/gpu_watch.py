"""Say whether someone else wants the GPU, so a running job can step aside between batches.

Two rules say someone else wants it. The night run's free-memory rule (MIN_FREE_MB in night/run.py)
counts the VRAM Bonsai's own servers hold as free, and a floor on the raw free memory catches a
full card that the estimate of Bonsai's share would hide. Bonsai's share comes from servers.json
and the servers' model files, because on a Windows WDDM driver nvidia-smi gives every process's
memory as N/A (checked 2026-12-08). A third rule, such as "any process that isn't Bonsai's", is
added to RULES, and callers keep calling check_gpu() the same way.
"""
from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from index import procs, server, vram

# A check runs between batches, so a stuck nvidia-smi gets this many seconds, not the 20 that
# vram.gpu_memory allows by default. A reading takes well under a second.
CHECK_WAIT = 5.0
# Under this much raw free memory while Bonsai's servers are up, something else has taken the rest
# of the card, whatever the servers' share is worked out as. This is the floor when Bonsai's
# servers and an ordinary desktop leave the card well above it (see pick_floor_mib). The default
# pair (about 6 GB) leaves about 6 GB free on this 16 GB card.
RAW_FREE_FLOOR_MIB = 1024
# The floor when the servers leave no such room, as with two 4B servers (about 10.4 GB), which
# leave under 2 GB free on a quiet desktop. A video call 800 MiB over the desktop must not trip it,
# so it only means that the card is full: nvidia-smi keeps 331 MiB reserved, so a card a game has
# filled reads that low. About 1300 MiB over the desktop also reads under it, and then someone
# else wants the GPU on purpose, because the card really is full.
SATURATED_FREE_MIB = 512
# What the desktop is allowed to hold in the floor's check. It read 3.9 GB on 2026-11-19 and
# 4.2 GB on 2026-12-08, so 4.5 GB covers a busier desktop.
DESKTOP_ALLOWANCE_MIB = 4500
# How far above the ordinary floor the card has to stay, with Bonsai's servers and the desktop on
# it, for the ordinary floor to apply. The default pair leaves about 5.9 GB over the floor and the
# 4B pair about 0.5 GB, so 2 GB keeps the first in and the second out.
FLOOR_MARGIN_MIB = 2048


class Answer(Enum):
    """Name the three answers a check gives, so a caller can't fold "unknown" into a yes or a no."""

    SOMEONE_ELSE_WANTS = "someone else wants the GPU"
    NOBODY_ELSE_WANTS = "nobody else wants the GPU"
    UNKNOWN = "the GPU couldn't be read"


@dataclass(frozen=True)
class GpuCheck:
    """Hold a check's answer and one plain line saying why, for the job's log."""

    answer: Answer
    reason: str


@dataclass(frozen=True)
class GpuState:
    """Hold what one reading of the GPU shows, in MiB, with Bonsai's own servers' share."""

    used_mib: int
    total_mib: int
    bonsai_mib: int

    @property
    def free_mib(self) -> int:
        """Return the VRAM nvidia-smi says is free, with Bonsai's servers still counted as used."""
        return self.total_mib - self.used_mib

    @property
    def available_mib(self) -> int:
        """Return the VRAM that would be free if Bonsai's own servers weren't holding any."""
        return min(self.total_mib, self.free_mib + self.bonsai_mib)


def is_still_starting(entry: dict) -> bool:
    """Say whether an entry's server is still starting, so it holds almost no VRAM yet.

    The mark counts only until the start's wait runs out, as in index/server.py, so a mark that
    was never cleared doesn't hide a server that is up.
    """
    return bool(entry.get("starting")) and (
        time.time() < float(entry.get("until") or 0) + server.START_GRACE)


def count_server_mib(entry: dict) -> int:
    """Count the MiB of VRAM one servers.json entry's server holds, or 0 when there is none to add.

    A server that has died or is still starting holds none, and one whose model file can't be read
    is counted as none because vram.estimate_server_mib would guess the biggest need, which is safe
    for deciding whether a server fits and wrong for adding VRAM back.
    """
    if not procs.alive(int(entry.get("pid") or 0), entry.get("token")) or is_still_starting(entry):
        return 0
    model = entry.get("model")
    try:
        Path(model).stat()
    except (OSError, TypeError, ValueError):
        return 0
    return vram.estimate_server_mib(Path(model))


def count_bonsai_mib(servers_file: Path) -> int:
    """Count the MiB of VRAM Bonsai's own running servers hold, from servers.json.

    Each entry counts through count_server_mib. A missing file means no server is up, and a file
    that is there but can't be read as servers.json raises OSError, ValueError or TypeError.
    """
    try:
        recorded = json.loads(servers_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0
    if not isinstance(recorded, dict):
        raise ValueError("servers.json isn't a table of servers")
    entries = list(recorded.values())
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("a servers.json entry isn't a table")
    return sum(count_server_mib(entry) for entry in entries)


def pick_floor_mib(state: GpuState) -> int:
    """Return the free memory under which someone else wants the GPU, for these servers.

    It is the ordinary floor when the servers and an ordinary desktop (DESKTOP_ALLOWANCE_MIB)
    leave the card well above it, and the saturation level when they don't.
    """
    room_mib = state.total_mib - state.bonsai_mib - DESKTOP_ALLOWANCE_MIB
    if room_mib >= RAW_FREE_FLOOR_MIB + FLOOR_MARGIN_MIB:
        return RAW_FREE_FLOOR_MIB
    return SATURATED_FREE_MIB


def explain_low_floor(state: GpuState, need_mib: int) -> str | None:
    """Return why someone else wants the GPU when its free memory is under the floor, else None.

    It applies only while Bonsai's own servers hold VRAM, and it ignores `need_mib`.
    """
    floor_mib = pick_floor_mib(state)
    if state.bonsai_mib <= 0 or state.free_mib >= floor_mib:
        return None
    if floor_mib == SATURATED_FREE_MIB:
        return (f"the card is full, with only {state.free_mib} MiB of {state.total_mib} free "
                f"while Bonsai's own servers are up, under {floor_mib} MiB")
    return (f"only {state.free_mib} MiB of {state.total_mib} is free while Bonsai's own "
            f"servers are up, under the {floor_mib} MiB they leave free by themselves")


def explain_short_memory(state: GpuState, need_mib: int) -> str | None:
    """Return why someone else wants the GPU when free VRAM plus Bonsai's share is short, else None.

    The servers' share is added back because those servers are Bonsai's, never someone else's.
    """
    if state.available_mib < need_mib:
        return describe_available(state, need_mib)
    return None


def describe_available(state: GpuState, need_mib: int) -> str:
    """Return the free memory with Bonsai's share added back, next to what the job needs."""
    return (f"{state.available_mib} MiB of {state.total_mib} is free with Bonsai's own servers' "
            f"{state.bonsai_mib} MiB counted as free, and the job needs {need_mib}")


# Each rule says why someone else wants the GPU, or None. A new rule is added to this list, and
# callers keep calling check_gpu() the same way.
RULES = (explain_low_floor, explain_short_memory)


def judge_state(state: GpuState, need_mib: int) -> GpuCheck:
    """Answer that someone else wants the GPU when any rule says so, and that nobody does if not."""
    for rule in RULES:
        why = rule(state, need_mib)
        if why:
            return GpuCheck(Answer.SOMEONE_ELSE_WANTS, f"someone else wants the GPU: {why}")
    return GpuCheck(Answer.NOBODY_ELSE_WANTS,
                    f"nobody else wants the GPU: {describe_available(state, need_mib)}")


def make_unknown_check(why: str) -> GpuCheck:
    """Return a check with the "unknown" answer and the reason the reading couldn't be taken."""
    return GpuCheck(Answer.UNKNOWN, f"can't tell whether someone else wants the GPU, because {why}")


def describe_error(error: Exception) -> str:
    """Return the error's kind and message as text on a single line, for a log."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"


def check_gpu(servers_file: Path, need_mib: int,
              read_gpu: Callable = vram.gpu_memory) -> GpuCheck:
    """Say whether someone else wants the GPU, given the MiB it needs free, as MIN_FREE_MB does.

    Call it between batches: a job steps aside on SOMEONE_ELSE_WANTS and goes on with
    NOBODY_ELSE_WANTS. A job also goes on with UNKNOWN (no nvidia-smi, a timeout or a servers.json
    it can't read), as the night's index build does on an unreadable GPU, and asks again after
    the next batch. The check never raises, and each answer has a one-line reason for the log.
    """
    try:
        reading = read_gpu(timeout=CHECK_WAIT)
    except subprocess.TimeoutExpired:
        return make_unknown_check(f"nvidia-smi didn't answer in {CHECK_WAIT:.0f} seconds")
    except (OSError, ValueError, IndexError, OverflowError) as error:
        return make_unknown_check(f"nvidia-smi couldn't be read ({describe_error(error)})")
    if reading is None:
        return make_unknown_check("there's no nvidia-smi on this computer")
    try:
        bonsai_mib = count_bonsai_mib(servers_file)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as error:
        return make_unknown_check(f"servers.json couldn't be read ({describe_error(error)})")
    used_mib, total_mib = reading
    return judge_state(GpuState(used_mib, total_mib, bonsai_mib), need_mib)
