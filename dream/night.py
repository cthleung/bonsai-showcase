"""Run the night job: apply ticked boxes, read what's new, propose and write a digest.

    python -m dream.night --on-copy --cap-usd 0.50   copy the vault into BONSAI_STATE and run there
    python -m dream.night                             the real vault (only after a clean copy run)
    python -m dream.night --dry-run                   call the model, write nothing to the vault,
                                                      move no watermark; prints the digest instead

Guards, in order: only the PC (BONSAI_MACHINE=win) runs it; the real vault is refused until a run
on a copy has finished cleanly on the code it would run (rehearsed.json stores the commit; a change
under dream/ since then, committed or not, means a new copy run: guards.rehearsal_problem), except
on a dry run, which writes nothing to the vault; a STOP
file (BONSAI_STATE/dream/STOP, or "0 Inbox/STOP dream.md" in the vault) stops it; a lock file
stops a second copy; a dollar cap per night (--cap-usd, else BONSAI_DREAM_CAP_USD, else $1.00)
stops the claude calls, and no call starts that won't fit what's left of it. A rehearsal (any vault
but the real one) spends from its own line of the ledger, "<date> rehearsal", with its own cap
(--cap-usd, else BONSAI_REHEARSAL_CAP_USD, else the dream cap), so it never uses the real run's
money.

It reads only new material: the inbox, plus chats captured and updated since the last finished run
(the first run looks back BONSAI_DREAM_FIRST_DAYS days, 3 by default). Older chats that capture
writes later, such as the ChatGPT backfill, are left for the profile spike (dream/collect.py).

BONSAI_DREAM_PROPOSE_DAYS ("sun", "mon,thu") names the weekdays it proposes on, by the date the run
starts. On any other day a run on the real vault applies the ticks and stops there: no chats read,
no model called, no digest, and the watermark stays, so the next propose day reads everything since
the last one, up to the cap per night. Unset, or a value that isn't weekdays, means every night.
A run on a copy always proposes, since only a full copy run opens the rehearsal gate.

It exits with 0 when the night finished, 1 when it failed and 2 when a guard refused.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import os
import shutil
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from common import config
from dream import apply, collect, digest, guards, propose

# A stored name: the rehearsal's key in spend.json, next to "{day} profile".
REHEARSAL_SPEND_KEY = "{day} rehearsal"

COPY_IGNORE = shutil.ignore_patterns(".obsidian*", ".trash", "*.tmp", "desktop.ini", ".DS_Store",
                                     "Icon?", "~$*")


def make_copy(source: Path, state: Path, real_vault: Path) -> Path:
    """Make a fresh copy of the vault at BONSAI_STATE/dream/vault-copy.

    The old copy and its state get thrown out first, so every copy run is a full rehearsal.
    """
    dest = guards.dream_root(state) / "vault-copy"
    if dest.exists():
        remove_tree(dest)
    copy_state = guards.vault_state_dir(state, dest, real_vault)
    if copy_state.exists() and copy_state != guards.dream_root(state):
        remove_tree(copy_state)
    shutil.copytree(source, dest, ignore=COPY_IGNORE)
    return dest


def _clear_read_only(func, path, _exc):
    """Give the owner full rights on `path` and on the folder it's in, then try the delete again.

    Windows refuses to delete a read-only file, and macOS and Linux refuse to delete anything in a
    read-only folder, whatever the file's own mark. The current bits are kept, because a bare
    S_IWRITE would take away a folder's read and execute bits. A symlink is never changed, since
    chmod would change what it points to.
    """
    for target in (os.path.dirname(path), path):
        if target and not os.path.islink(target):
            try:
                os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | stat.S_IRWXU)
            except OSError:
                pass
    func(path)


def remove_tree(path: Path) -> None:
    """Delete a folder like shutil.rmtree does, read-only files and folders included.

    A sync client can mark vault folders read-only on Windows and copytree copies that mark, so a
    second copy run fails with "Access is denied". On the Mac the same run fails with "Permission
    denied", because there the folder's own mark is what blocks the delete.
    """
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_read_only)
    else:
        shutil.rmtree(path, onerror=_clear_read_only)


def _read_list(pieces: list[collect.Piece]) -> list[dict]:
    """Return one entry per note that got read, with its link and the turns it covered.

    A long chat is read in several pieces, so its pieces merge back into one entry.
    """
    notes: dict[str, dict] = {}
    for piece in pieces:
        entry = notes.setdefault(piece.note_path, {
            "link": piece.link, "turns": list(piece.turns) if piece.turns else None})
        if piece.turns and entry["turns"]:
            entry["turns"] = [min(entry["turns"][0], piece.turns[0]),
                              max(entry["turns"][1], piece.turns[1])]
    return list(notes.values())


def pick_spend_line(day: str, real: bool) -> str:
    """Return the spend ledger key a night run spends from: the date itself for the real vault.

    A rehearsal gets "<date> rehearsal" instead. A rehearsal that spent from the shared line could
    use up the day's cap and leave the real run unable to make a call.
    """
    if real:
        return day
    return REHEARSAL_SPEND_KEY.format(day=day)


def pick_cap(cap_usd: float | None, real: bool, settings: config.Config, say) -> float:
    """Return the dollar cap for a run's spend line.

    `--cap-usd` comes first. Without it the real run takes BONSAI_DREAM_CAP_USD, and a rehearsal
    takes BONSAI_REHEARSAL_CAP_USD, which falls back to the dream cap. Both fall back to $1.00, and
    a value that isn't an amount counts as unset, with a warning line. The settings come from
    config.load, because nothing copies .env into os.environ: the night task calls the dream with
    no wrapper, so caps read from os.environ ignored .env.
    """
    if cap_usd is not None:
        return float(cap_usd)
    dream_cap = guards.read_cap("BONSAI_DREAM_CAP_USD", settings.dream_cap_usd,
                                guards.DEFAULT_CAP_USD, say, job="night")
    if real:
        return dream_cap
    return guards.read_cap("BONSAI_REHEARSAL_CAP_USD", settings.rehearsal_cap_usd, dream_cap, say,
                           job="night")


def pick_first_days(settings: config.Config, say) -> int:
    """Return how many days back a first run looks: BONSAI_DREAM_FIRST_DAYS, else 3.

    A value that isn't a whole number from 0 to config.MAX_DAYS gets a warning line and the default.
    """
    days, problem = config.parse_days("BONSAI_DREAM_FIRST_DAYS", settings.dream_first_days)
    if problem:
        say(f"night: warning, {problem}; using {collect.FIRST_DAYS}")
    if days is None:
        return collect.FIRST_DAYS
    return days


def _plural(count: int, word: str) -> str:
    """Return "1 chat" or "3 chats", depending on the count."""
    suffix = "" if count == 1 else "s"
    return f"{count} {word}{suffix}"


def next_propose_day(today: datetime.date, days: frozenset[int]) -> datetime.date:
    """Return the first day after today that falls on one of the propose weekdays."""
    day = today + datetime.timedelta(days=1)
    while day.weekday() not in days:
        day += datetime.timedelta(days=1)
    return day


def is_propose_night(settings: config.Config, real: bool, now: datetime.datetime, say,
                     applied: bool) -> bool:
    """Return whether tonight reads new chats and proposes, or stops once the ticks are applied.

    BONSAI_DREAM_PROPOSE_DAYS names the weekdays the dream proposes on, so the user ticks one digest
    a week instead of one a night. Every night proposes
    when it's unset or can't be read. A run on a copy always proposes, because only a full copy run
    opens the rehearsal gate the real vault waits on. `applied` is False for a dry run or
    --no-apply, so the log line never claims ticks that weren't applied.
    """
    days, problem = config.parse_propose_days(settings.dream_propose_days)
    if problem:
        say(f"night: warning, {problem}")
    if not real or days is None or now.weekday() in days:
        return True
    next_day = next_propose_day(now.date(), days)
    day_name = config.WEEKDAY_NAMES[next_day.weekday()].capitalize()
    ticks = "applied ticks"
    if not applied:
        ticks = "applied no ticks (a dry run or --no-apply)"
    say(f"dream: {ticks}; no new proposals today, next on {day_name} {next_day.isoformat()}")
    return False


def note_rehearsal(say) -> dict:
    """Say which commit a copy run rehearses, and return that code state for rehearsed.json.

    A rehearsal vouches for the code it ran, so it notes that code first. When git
    can't tell, the commit is None, so the rehearsal opens no gate.
    """
    try:
        code = guards.code_state()
    except guards.GitError as error:
        code = {"commit": None, "dirty": [], "git_error": str(error)}
    commit = (code["commit"] or "unknown")[:8]
    dirty_note = ""
    if code["dirty"]:
        dirty_note = " with uncommitted dream/ changes, so it opens no gate"
    say(f"night: rehearsing commit {commit}{dirty_note}")
    return code


def run(settings: config.Config, vault: Path | None = None, on_copy: bool = False,
        dry_run: bool = False, cap_usd: float | None = None, do_apply: bool = True, runner=None,
        now: datetime.datetime | None = None) -> int:
    """Check the guards, then hand the night over to NightRun.

    The real vault stays shut until a rehearsal on a copy has finished cleanly on the same code,
    except on a dry run, which writes nothing to the vault. It returns 0 when the night finished, 1
    when it failed and 2 when a guard refused.
    """
    now = now or datetime.datetime.now()
    state = settings.state
    state.mkdir(parents=True, exist_ok=True)
    say = functools.partial(guards.log, state)
    try:
        if settings.machine != "win":
            raise guards.Refused("only the PC runs the night job (BONSAI_MACHINE=win)")
        vault = Path(vault) if vault else settings.vault
        if not vault.is_dir():
            raise guards.Refused(f"no vault at {vault}")
        guards.check_stop(state, vault)
        with guards.Lock(state, now, max_age=guards.lock_max_age(settings)):
            if on_copy:
                vault = make_copy(vault, state, settings.vault)
                say(f"night: running on a copy at {vault}")
            real = guards.same_path(vault, settings.vault)
            problem = None if dry_run or not real else guards.rehearsal_problem(state)
            if problem:
                raise guards.Refused(problem)
            code = None if real else note_rehearsal(say)
            night = NightRun(settings, vault, real, now.date().isoformat(), now, dry_run, cap_usd,
                             do_apply, runner, say, code)
            return night.run()
    except guards.Refused as error:
        say(f"night: refused: {error}")
        return 2


@dataclass
class Reading:
    """Hold what a night found to read: the state it started from and the pieces and batches."""

    night_state: dict
    since: str
    history: list[str]
    pieces: list[collect.Piece]
    batches: list[collect.Batch]
    left: list[collect.Piece]


@dataclass
class Proposed:
    """Hold what the model calls gave back for one night, read out of the dict propose returns."""

    proposals: list[dict]
    held: list[dict]
    read: list[collect.Piece]
    rejected: list[str]
    cost: float
    models: set[str]
    error: str | None
    capped: str | None

    @classmethod
    def from_reply(cls, reply: dict) -> Proposed:
        """Build the record from the dict that `propose.propose` returns."""
        return cls(reply["proposals"], reply["held"], reply["read"], reply["rejected"],
                   reply["cost"], reply["models"], reply["error"], reply["capped"])


@dataclass
class NightRun:
    """Hold one night's settings and choices, and run its steps in order.

    `code` is what note_rehearsal returned, for a run on a copy.
    """

    settings: config.Config
    vault: Path
    real: bool
    day: str
    now: datetime.datetime
    dry_run: bool
    cap_usd: float | None
    do_apply: bool
    runner: propose.Runner | None
    say: Callable[[str], None]
    code: dict | None = None
    places: guards.VaultPlaces = field(init=False)

    def __post_init__(self) -> None:
        """Work out where this vault's state and snapshots are."""
        self.places = guards.VaultPlaces.locate(self.settings.state, self.vault,
                                                self.settings.vault)

    def run(self) -> int:
        """Apply the ticks, then read what's new, ask for proposals and write the digest.

        It returns 0 when the night finished, had nothing to read or fell on a day that doesn't
        propose, and 1 when the apply failed, no call worked or the digest couldn't be written. A
        call that failed after others worked returns 1 too, except on a dry run, which returns 0
        once it prints the digest.
        """
        state = self.settings.state
        dry_run_note = " (dry run)" if self.dry_run else ""
        self.say(f"night: the night run of {self.day} starts on {self.vault}{dry_run_note}")

        # 1. Apply whatever the user ticked in the digests, and stop if that fails.
        if not self.try_apply_ticks():
            return 1

        # 2. Stop after the apply on a day that doesn't propose.
        guards.check_stop(state, self.vault)
        if not is_propose_night(self.settings, self.real, self.now, self.say,
                                applied=self.do_apply and not self.dry_run):
            return 0

        # 3. Collect the inbox and the chats that are new since the watermark.
        reading = self.read_new()
        if reading is None:
            return 0

        # 4. Ask the model for proposals, spending from this run's own line of the ledger.
        result, budget = self.ask_model(reading)
        if not result.read:
            reason = result.error or result.capped
            self.say(f"night: no call worked, so no digest: {reason}")
            return 1

        # 5. Count what was read and what waits, for the digest's stats line.
        stats, waiting = self.count_stats(reading, result)

        # 6. Write the digest, unless a STOP file was made during the calls.
        written = self.write_digest(reading, result, stats)
        if written is None:
            return 1

        # 7. Mark what was read and move the watermark, unless this is a dry run.
        return self.finish_night(reading, result, budget, written, waiting)

    def try_apply_ticks(self) -> bool:
        """Apply the ticked boxes, and return False when the apply failed and the night stops."""
        if not self.do_apply:
            return True
        try:
            apply.apply_ticked(self.places, self.day, dry_run=self.dry_run, log=self.say,
                               inbox=self.settings.inbox_name)
        except Exception as error:   # Apply records its work in a finally, so the night only stops.
            self.say(f"night: apply failed, so the night stops here: "
                     f"{type(error).__name__}: {error}")
            return False
        return True

    def read_new(self) -> Reading | None:
        """Collect the inbox and the new chats, or move the watermark and return None if none."""
        state_file = self.places.vault_state_dir / "state.json"
        night_state = guards.load_json(state_file, {"watermark": None, "seen": {}})
        first_days = pick_first_days(self.settings, self.say)
        since = collect.since_date(night_state.get("watermark"), self.now.date(), first_days)
        history: list[str] = []
        pieces = collect.collect(self.vault, night_state["seen"], since=since, history=history)
        first_run_note = ""
        if not night_state.get("watermark"):
            first_run_note = f" (first run, {_plural(first_days, 'day')} back)"
        self.say(f"night: reading the inbox and chats new since {since}{first_run_note}; "
                 f"{_plural(len(history), 'older chat')} captured since then left for the "
                 f"profile spike")
        if not pieces:
            self.say("night: nothing new to read")
            if not self.dry_run:
                night_state["watermark"] = self.now.isoformat(timespec="seconds")
                guards.save_json(state_file, night_state)
            return None
        batches, left = collect.pack(pieces)
        self.say(f"night: {len(pieces)} pieces to read in {len(batches)} call(s), "
                 f"{len(left)} left for the next digest")
        return Reading(night_state, since, history, pieces, batches, left)

    def ask_model(self, reading: Reading) -> tuple[Proposed, guards.Budget]:
        """Ask the model about each batch and return what propose gave back, with the budget."""
        state = self.settings.state
        budget = guards.Budget(state, pick_spend_line(self.day, self.real),
                               pick_cap(self.cap_usd, self.real, self.settings, self.say))
        self.say(f'night: spending from the "{budget.day}" line of the ledger, '
                 f'capped at ${budget.cap:.2f}')
        existing = collect.existing_notes(self.vault)
        context = propose.ProposalContext(self.vault, existing, collect.homes(self.vault), self.day,
                                          self.settings.inbox_name)
        calls = propose.ModelCalls(budget, guards.dream_root(state) / "work", self.runner,
                                   lambda: guards.check_stop(state, self.vault))
        reply = propose.propose(reading.batches, context, calls,
                                taken=digest.pending_keys(self.places.vault_state_dir),
                                log=self.say)
        result = Proposed.from_reply(reply)
        for rejection in result.rejected:
            self.say(f"night: rejected {rejection}")
        return result, budget

    def count_stats(self, reading: Reading, result: Proposed) -> tuple[str, int]:
        """Return the digest's stats line and how many notes wait for the next digest."""
        read = result.read
        chats = len({piece.note_path for piece in read if piece.kind == "chat"})
        inbox = len({piece.note_path for piece in read if piece.kind == "inbox"})
        waiting = len({piece.note_path for piece in reading.left}) + len({
            piece.note_path for piece in reading.pieces
            if piece not in read and piece not in reading.left})
        stats = (f"Read {_plural(chats, 'chat')} and {_plural(inbox, 'inbox note')} on {self.day}: "
                 f"{_plural(len(result.proposals), 'proposal')}. Cost ${result.cost:.2f}.")
        if waiting:
            stats += (f" {_plural(waiting, 'note')} wait for the next digest "
                      f"(the nightly cap, or a call that stopped).")
        if reading.history:
            verb = "was" if len(reading.history) == 1 else "were"
            stats += (f" {_plural(len(reading.history), 'older chat')} captured since "
                      f"{reading.since} {verb} left for the profile spike.")
        return stats, waiting

    def write_digest(self, reading: Reading, result: Proposed,
                     stats: str) -> tuple[Path, str] | None:
        """Write the digest and return its path and text, or None when it breaks the rules."""
        guards.check_stop(self.settings.state, self.vault)
        try:
            run = digest.DigestRun(self.day, self.now.strftime("%H:%M"), result.proposals,
                                   result.held, _read_list(result.read), stats,
                                   mismatched=apply.mismatched(self.vault,
                                                               self.places.vault_state_dir))
            return digest.write(self.vault, self.places.vault_state_dir, run,
                                dry_run=self.dry_run)
        except ValueError as error:
            self.say(f"night: {error}")
            return None

    def finish_night(self, reading: Reading, result: Proposed, budget: guards.Budget,
                     written: tuple[Path, str], waiting: int) -> int:
        """Mark what was read, move the watermark and record a clean copy run, and return the code.

        A dry run prints the digest and writes nothing. A clean copy run also records the code it
        ran on, for the real vault's rehearsal gate.
        """
        path, text = written
        if self.dry_run:
            print(text)
            self.say(f"night: dry run done, nothing written; models {result.models}, "
                     f"${result.cost:.4f}")
            return 0
        collect.mark_seen(reading.night_state["seen"], result.read)
        self.move_watermark(reading, result, waiting)
        self.say(f"night: digest written to {path}; {len(result.proposals)} proposals, "
                 f"{len(result.held)} held, models {result.models}, ${result.cost:.4f}, "
                 f'${budget.spent():.4f} of ${budget.cap:.2f} spent from the "{budget.day}" line')
        if not self.real and not result.error:
            guards.mark_rehearsed(self.settings.state, self.vault,
                                  self.now.isoformat(timespec="seconds"), self.code)
        return 1 if result.error else 0

    def move_watermark(self, reading: Reading, result: Proposed, waiting: int) -> None:
        """Save the night's state, moving the watermark only when everything new was read."""
        night_state = reading.night_state
        if waiting or result.error:
            # The window stays where it is, so what wasn't read is still new material next night.
            self.say(f"night: the watermark stays at {reading.since}: "
                     f"{_plural(waiting, 'note')} not read yet")
            # A first run keeps its start date, so the window can't slide past unread notes.
            night_state["watermark"] = night_state.get("watermark") or reading.since
        else:
            night_state["watermark"] = self.now.isoformat(timespec="seconds")
        guards.save_json(self.places.vault_state_dir / "state.json", night_state)


def main(argv: list[str] | None = None) -> int:
    """Read the command line and run the night.

    It returns run's exit code, or 1 when the settings can't be loaded.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="python -m dream.night",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--vault", help="run on this vault instead of BONSAI_VAULT")
    parser.add_argument("--on-copy", action="store_true",
                    help="copy the vault into BONSAI_STATE and run on the copy")
    parser.add_argument("--dry-run", action="store_true",
                    help="write nothing to the vault, move no watermark")
    parser.add_argument("--cap-usd", type=float, help="dollar cap for tonight's claude calls")
    parser.add_argument("--no-apply", action="store_true", help="skip applying ticked boxes")
    args = parser.parse_args(argv)
    try:
        settings = config.load()
    except config.ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    return run(settings, Path(args.vault) if args.vault else None, args.on_copy, args.dry_run,
               args.cap_usd, not args.no_apply)


if __name__ == "__main__":
    sys.exit(main())
