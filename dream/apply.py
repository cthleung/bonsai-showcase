"""Apply the boxes the user ticked in the morning digests, after a snapshot.

    python -m dream.apply              apply every ticked box not applied yet
    python -m dream.apply --dry-run    say what would happen, change nothing
    python -m dream.apply --undo       put back what the last apply changed

The snapshot is a git repo kept outside the vault: git --git-dir=<BONSAI_STATE>/vault-history
--work-tree=<BONSAI_VAULT>. Each apply makes a "before" commit, changes the notes, then an "after"
commit, and records both, with the exact paths it changed, in <vault state>/applies.json. --undo
restores only those paths, and leaves alone (and names) any of them edited again since then.

A box counts as ticked only when its whole line matches the line the digest wrote for it (see
dream/digest.py). A ticked box whose line doesn't match is logged by its id (never its text), and
the next digest lists it at the top. An item that errors is marked failed in the sidecar and never
retried.

What a tick does:
    add, profile   write a new memory note (format in docs/note-format.md), source: author-approved
    merge          add the proposed lines to the end of the existing note
    move           move the note to the new folder (same file name)
    flag           nothing; it marks the contradiction as seen
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from common import config
from common.notes import read_note, write_note
from dream import guards
from dream.digest import DIGEST_DIR, sidecar_path, wikilink

EXCLUDES = [".obsidian*/", ".trash/", "*.tmp", ".*.tmp", "desktop.ini", ".DS_Store", "Icon?", "~$*"]


class ApplyError(RuntimeError):
    """Raised when a ticked change or a git command can't be done."""


# --- the snapshot repo ----------------------------------------------------------------------

class Snapshot:
    """Run git with its repo in BONSAI_STATE and the vault as its work tree."""

    def __init__(self, git_dir: Path, vault_root: Path):
        """Remember the snapshot repo's folder and the vault it tracks."""
        self.git_dir = Path(git_dir)
        self.vault = Path(vault_root)

    def run(self, *args: str) -> subprocess.CompletedProcess:
        """Run git on the snapshot repo and return the finished process, whatever its exit code."""
        cmd = ["git", f"--git-dir={self.git_dir}", f"--work-tree={self.vault}",
               "-c", "core.autocrlf=false", "-c", "core.quotepath=off", "-c", "safe.directory=*",
               "-c", "user.name=bonsai-dream", "-c", "user.email=dream@bonsai.invalid",
               "-c", "commit.gpgsign=false", "-c", "core.hooksPath=", *args]
        return subprocess.run(cmd, capture_output=True, cwd=str(self.vault))

    def git(self, *args: str, binary: bool = False):
        """Run git and return its output as text, or as bytes with `binary`.

        It raises ApplyError when git fails.
        """
        proc = self.run(*args)
        if proc.returncode != 0:
            raise ApplyError(f"git {args[0]} failed: "
                             f"{proc.stderr.decode('utf-8', 'replace').strip()}")
        return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")

    def ensure(self) -> None:
        """Create the snapshot repo when it isn't there, and write its exclude list every time."""
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            self.git("init", "-q")
        info = self.git_dir / "info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "exclude").write_text("\n".join(EXCLUDES) + "\n", encoding="utf-8")

    def commit(self, message: str) -> str:
        """Commit the vault as it is, even when nothing changed, and return the commit's hash."""
        self.ensure()
        self.git("add", "-A", ".")
        self.git("commit", "-q", "--allow-empty", "--no-verify", "-m", message)
        return self.git("rev-parse", "HEAD").strip()

    def changed(self, before: str, after: str) -> list[tuple[str, str]]:
        """Return (status letter, path) for each file changed between two commits.

        A rename shows as a delete and an add.
        """
        output = self.git("diff", "--name-status", "--no-renames", "-z", before, after)
        parts = [part for part in output.split("\0") if part]
        return [(parts[position], parts[position + 1]) for position in range(0, len(parts) - 1, 2)]

    def spelled(self, before: str, after: str, paths: list[str]) -> list[str]:
        """Return the paths the way git spells them.

        Windows and macOS find `Water.md` when the file is `water.md`, but git doesn't, so each path
        becomes the changed paths between the two commits that match it when letter case is
        ignored. A path with no match stays as it is.
        """
        changed = [path for _, path in self.changed(before, after)]
        spelled_paths = []
        for note_path in paths:
            spelled_paths += [changed_path for changed_path in changed
                              if changed_path.casefold() == note_path.casefold()] or [note_path]
        return list(dict.fromkeys(spelled_paths))

    def commit_after(self, before: str, message: str, paths: list[str], log,
                     source: str) -> tuple[str | None, list[str]]:
        """Take the after snapshot and return its commit with the paths spelled the way git does.

        Undo looks paths up in git, so they're recorded the way git spells them. A failure of either
        step logs a line that starts with `source` and goes on, with no commit or with the paths as
        they were, because the record of what changed must still be written.
        """
        after = None
        try:
            after = self.commit(message)
        except Exception as error:
            log(f"{source}: the after snapshot failed: {type(error).__name__}: {error}")
        if after:
            try:
                paths = self.spelled(before, after, paths)
            except Exception as error:
                log(f"{source}: paths kept as apply wrote them: {type(error).__name__}: {error}")
        return after, paths

    def blob(self, commit: str, path: str) -> bytes | None:
        """Return the file's bytes at that commit, or None when it wasn't there."""
        proc = self.run("cat-file", "blob", f"{commit}:{path}")
        return proc.stdout if proc.returncode == 0 else None


# --- reading the digests --------------------------------------------------------------------

_BOX_RX = re.compile(r"^- \[(.)\] ")
_TICKED_ID_RX = re.compile(r"^\s*[-*+] \[[xX]\] .*\^(p\d+)$")


def ticked_in(text: str, proposals: list[dict]) -> list[dict]:
    """Return the proposals ticked in this digest text.

    A tick counts only when exactly one line equals the proposal's stored `line` (the box line as
    written) except for the box character, and that box holds x or X. A proposal with no stored
    line never counts.
    """
    lines = [line.rstrip() for line in text.splitlines()]
    plain = [_BOX_RX.sub("- [ ] ", line, count=1) for line in lines]
    found = []
    for proposal in proposals:
        want = proposal.get("line")
        if not want:
            continue
        hits = [position for position, line in enumerate(plain) if line == want.rstrip()]
        if len(hits) == 1 and _BOX_RX.match(lines[hits[0]]).group(1) in ("x", "X"):
            found.append(proposal)
    return found


def mismatched_in(text: str, proposals: list[dict]) -> list[str]:
    """Return the ids of ticked boxes ending in their `^pNN` that ticked_in doesn't count.

    That happens when the line was indented, edited or had a link rewritten.
    """
    ids = {match.group(1)
           for match in (_TICKED_ID_RX.match(line.rstrip()) for line in text.splitlines())
           if match}
    counted = {proposal["id"] for proposal in ticked_in(text, proposals)}
    return [proposal["id"] for proposal in proposals
            if proposal["id"] in ids and proposal["id"] not in counted]


def ticked(vault_root: Path, vault_state_dir: Path, log=print,
           mismatched: list | None = None) -> list[tuple[str, dict]]:
    """Return (day, proposal) for every ticked box in the digests not yet applied, undone or failed.

    A ticked box whose line doesn't match is logged, and added to `mismatched` as (day, id).
    """
    found = []
    folder = Path(vault_root) / DIGEST_DIR
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("digest *.md")):
        day = path.stem[len("digest "):]
        try:
            side = guards.load_json(sidecar_path(vault_state_dir, day), None)
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as error:   # ValueError covers bad JSON and bad UTF-8.
            log(f"apply: can't read {path.name} or its sidecar, so it's skipped: {error}")
            continue
        if not side:
            continue
        waiting = [proposal for proposal in side.get("proposals", [])
                   if not proposal.get("applied") and not proposal.get("undone")
                   and not proposal.get("failed")]
        found += [(day, proposal) for proposal in ticked_in(text, waiting)]
        for pid in mismatched_in(text, waiting):
            log(f"apply: ticked but the line doesn't match: {pid} (digest {day}), "
                f"so it's not applied")
            if mismatched is not None:
                mismatched.append((day, pid))
    return found


def mismatched(vault_root: Path, vault_state_dir: Path) -> list[tuple[str, str]]:
    """Return (day, id) for each waiting ticked box whose line doesn't match, for the digest."""
    found: list[tuple[str, str]] = []
    ticked(vault_root, vault_state_dir, log=lambda message: None, mismatched=found)
    return found


# --- doing one proposal ---------------------------------------------------------------------

def _source_line(proposal: dict) -> str:
    """Return the "Source:" line for a note, with a wikilink to each source."""
    return "Source: " + ", ".join(wikilink(link) for link in proposal["links"])


def apply_one(vault_root: Path, proposal: dict, today: str,
              inbox: str = "win") -> tuple[str, list[str]]:
    """Make the change for one ticked proposal.

    It returns a short line saying what it did and the vault-relative paths it changed, so undo
    touches only those.
    """
    vault_root = Path(vault_root)
    target = vault_root / proposal["target"]
    action = proposal["action"]
    if action in ("add", "profile"):
        if target.exists():
            raise ApplyError(f"{proposal['target']} exists now")
        meta = {"name": proposal["name"], "description": proposal["description"],
                "type": proposal["type"], "source": "author-approved", "date": proposal["date"],
                "visibility": proposal["visibility"]}
        write_note(target, meta, f"{proposal['text'].strip()}\n\n{_source_line(proposal)}\n")
        return f"wrote {proposal['target']}", [proposal["target"]]
    if action == "merge":
        if not target.is_file():
            raise ApplyError(f"{proposal['target']} is gone")
        meta, body = read_note(target)
        body = (f"{body.rstrip()}\n\n{proposal['text'].strip()} ({today})\n"
                f"{_source_line(proposal)}\n")
        write_note(target, meta, body)
        return f"added to {proposal['target']}", [proposal["target"]]
    if action == "move":
        if (proposal["target"].startswith("0 Inbox/")
                and not proposal["target"].startswith(f"0 Inbox/{inbox}/")):
            raise ApplyError(f"{proposal['target']} is in another computer's inbox; "
                             f"only that computer moves it")
        if not target.is_file():
            raise ApplyError(f"{proposal['target']} is gone")
        dest_rel = f"{proposal['move_to'].rstrip('/')}/{PurePosixPath(proposal['target']).name}"
        dest = vault_root / dest_rel
        if dest.exists():
            raise ApplyError(f"{dest_rel} exists")
        dest.parent.mkdir(parents=True, exist_ok=True)
        target.replace(dest)
        return (f"moved {proposal['target']} to {proposal['move_to']}",
                [proposal["target"], dest_rel])
    if action == "flag":
        return f"seen: {proposal['target']}", []
    raise ApplyError(f"unknown action {action}")


def _mark(vault_state_dir: Path, day: str, pid: str, fields: dict) -> None:
    """Write `fields` onto one proposal in its digest's sidecar."""
    path = sidecar_path(vault_state_dir, day)
    data = guards.load_json(path, {})
    for proposal in data.get("proposals", []):
        if proposal["id"] == pid:
            proposal.update(fields)
    guards.save_json(path, data)


def _try_mark(vault_state_dir: Path, day: str, pid: str, fields: dict, log) -> None:
    """Mark a proposal like _mark, but log an error instead of raising it.

    A sidecar that can't be written then costs only that one mark, and apply_ticked and undo_last go
    on to their next item.
    """
    try:
        _mark(vault_state_dir, day, pid, fields)
    except Exception as error:
        log(f"apply: couldn't mark {day} {pid} in its sidecar: {type(error).__name__}: {error}")


def rebuild_index(vault_root: Path, log, source: str) -> list[str]:
    """Rebuild Index.md and return ["Index.md"] when it changed, so the snapshot covers it.

    It returns an empty list when the index didn't change or couldn't be rebuilt, because a stale
    index never undoes the work already applied. A failure logs one line that starts with `source`.
    """
    try:   # Index.md has one writer, vault.index.
        import vault.index
        changed = vault.index.write(vault_root)[0]
    except Exception as error:
        log(f"{source}: Index.md not rebuilt: {type(error).__name__}: {error}")
        return []
    return ["Index.md"] if changed else []


class SnapshotTrail:
    """Share the snapshot and record steps of an apply, so another kind of apply can reuse them.

    A subclass is a dataclass with `places`, `today`, `log` and a `report` dict that has "before",
    "after" and "paths" keys. Each kind of apply differs in its messages and in what the record
    holds, so each passes its own.
    """

    def snapshot_before(self, message: str, tag: str, what: str) -> Snapshot:
        """Take the snapshot before anything changes, log it under `tag`, and return the repo."""
        snap = Snapshot(self.places.git_dir, self.places.vault_root)
        self.report["before"] = snap.commit(message)
        self.log(f"{tag}: snapshot {self.report['before'][:10]} taken before {what}")
        return snap

    def snapshot_after(self, snap: Snapshot, message: str, tag: str) -> None:
        """Take the after snapshot, and store it and the paths spelled the way git does."""
        report = self.report
        report["after"], report["paths"] = snap.commit_after(
            report["before"], message, list(dict.fromkeys(report["paths"])), self.log, tag)

    def append_record(self, records_name: str, fields: dict, ids: list[list[str]]) -> None:
        """Add this run's record to the file, with `fields` between the snapshots and the ids."""
        records_file = Path(self.places.vault_state_dir) / records_name
        records = guards.load_json(records_file, [])
        records.append({"when": datetime.datetime.now().isoformat(timespec="seconds"),
                        "before": self.report["before"], "after": self.report["after"],
                        **fields, "ids": ids})
        guards.save_json(records_file, records)


@dataclass
class ApplyRun(SnapshotTrail):
    """Hold one apply's places, day, inbox and log, and the report its steps fill in."""

    places: guards.VaultPlaces
    today: str
    inbox: str
    log: Callable[[str], None]
    report: dict = field(default_factory=lambda: {
        "done": [], "failed": [], "paths": [], "before": None, "after": None})

    def preview(self, todo: list[tuple[str, dict]]) -> None:
        """Say what each ticked box would do, for a dry run, and list it as done in the report."""
        for day, proposal in todo:
            self.report["done"].append(f"would {proposal['action']} {proposal['target']} "
                                       f"({day} {proposal['id']})")
            self.log(f"apply (dry run): would {proposal['action']} {proposal['target']} "
                     f"({day} {proposal['id']})")

    def take_before_snapshot(self, count: int) -> Snapshot:
        """Take the before snapshot, so the whole apply can be undone, and return the repo."""
        return self.snapshot_before(f"before apply {self.today}", "apply", f"{count} change(s)")

    def apply_each(self, todo: list[tuple[str, dict]]) -> None:
        """Make each change and mark it applied or failed in its sidecar, one item at a time."""
        for day, proposal in todo:
            try:
                what, changed = apply_one(self.places.vault_root, proposal, self.today, self.inbox)
            except Exception as error:
                self.record_failure(day, proposal, error)
                continue
            self.report["paths"] += changed
            self.report["done"].append(what)
            self.log(f"apply: {day} {proposal['id']} {what}")
            _try_mark(self.places.vault_state_dir, day, proposal["id"],
                      {"applied": self.today, "paths": changed}, self.log)

    def record_failure(self, day: str, proposal: dict, error: Exception) -> None:
        """Log a proposal that failed and mark it failed in its sidecar, so later nights skip it."""
        message = f"{type(error).__name__}: {error}"
        self.report["failed"].append(f"{proposal['action']} {proposal['target']}: {message}")
        self.log(f"apply: failed {day} {proposal['id']} {proposal['action']} "
                 f"{proposal['target']}: {message}")
        _try_mark(self.places.vault_state_dir, day, proposal["id"],
                  {"failed": self.today, "error": message[:300]}, self.log)

    def finish(self, snap: Snapshot, todo: list[tuple[str, dict]]) -> None:
        """Take the after snapshot and write the record of what changed to applies.json."""
        report = self.report
        self.snapshot_after(snap, f"after apply {self.today}: {len(report['done'])} change(s)",
                            "apply")
        self.append_record("applies.json",
                           {"done": report["done"], "failed": report["failed"],
                            "paths": report["paths"]},
                           [[item_day, proposal["id"]] for item_day, proposal in todo])


def apply_ticked(places: guards.VaultPlaces, today: str, dry_run: bool = False, log=print,
                 inbox: str = "win") -> dict:
    """Apply every ticked box and return a report of what it did.

    The report's keys are "done", "failed", "paths", "before" and "after". An error in one item
    marks that item failed, so later nights skip it, and the apply moves on. The after commit and
    the applies.json record are written in a finally, so a crash part way still leaves a record of
    what changed. If the before snapshot fails, nothing is changed and ApplyError is raised.
    """
    # 1. Find the ticked boxes, and on a dry run only say what would happen.
    todo = ticked(places.vault_root, places.vault_state_dir, log)
    run = ApplyRun(places, today, inbox, log)
    if not todo:
        log("apply: no ticked boxes waiting")
        return run.report
    if dry_run:
        run.preview(todo)
        return run.report

    # 2. Take the before snapshot, so the whole apply can be undone.
    snap = run.take_before_snapshot(len(todo))
    try:
        # 3. Make each change, and mark it applied or failed in its sidecar.
        run.apply_each(todo)
        # 4. Rebuild Index.md inside the snapshot, so undo covers it too.
        if run.report["done"]:
            run.report["paths"] += rebuild_index(places.vault_root, log, "apply")
    finally:
        # 5. Take the after snapshot and record what changed, even after a crash.
        run.finish(snap, todo)
    log(f"apply: done, {len(run.report['done'])} applied, {len(run.report['failed'])} failed; "
        f"undo with: python -m dream.apply --undo (plus --vault <path> for a copy)")
    return run.report


# --- undo -----------------------------------------------------------------------------------

def _sha(data: bytes | None) -> str | None:
    """Return the file's sha256 with CRLF read as LF, or None for a file that isn't there."""
    return None if data is None else hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _write_back(path: Path, old: bytes | None) -> None:
    """Put a file back to its old bytes, or delete it when it wasn't there before the apply."""
    if old is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # A temp file and a rename mean a sync client never uploads a partial file.
    tmp = path.with_name(f".{path.name}.undo.tmp")
    tmp.write_bytes(old)
    tmp.replace(path)


def _put_back(snap: Snapshot, vault_root: Path, record: dict, log) -> tuple[list[str], list[str]]:
    """Put back each path the record names, and return the paths restored and the ones kept.

    A path that was edited again since the apply is kept as it is, and named in the log.
    """
    restored, kept = [], []
    for note_path in record["paths"]:
        path = Path(vault_root) / note_path
        now = path.read_bytes() if path.is_file() else None
        if _sha(now) != _sha(snap.blob(record["after"], note_path)):
            kept.append(note_path)
            log(f"undo: left alone, changed since the apply: {note_path}")
            continue
        _write_back(path, snap.blob(record["before"], note_path))
        restored.append(note_path)
        log(f"undo: put back {note_path}")
    return restored, kept


def _mark_undone(vault_state_dir: Path, record: dict, unmark, log) -> None:
    """Mark each proposal of an undone apply as undone, and keep going when one mark fails."""
    for day, pid in record.get("ids", []):
        if unmark:
            try:
                unmark(day, pid, record["undone"])
            except Exception as error:
                log(f"undo: couldn't mark {day} {pid} as undone: {type(error).__name__}: {error}")
        else:
            _try_mark(vault_state_dir, day, pid, {"applied": None, "undone": record["undone"]}, log)


def undo_last(places: guards.VaultPlaces, log=print, records_file: str = "applies.json",
              unmark=None) -> dict:
    """Put back the files the last apply changed, and nothing else.

    Only the paths it recorded come back (what apply_one touched, plus Index.md), and a file
    changed again since the apply is left alone. Another apply step can use this with its own
    `records_file` and `unmark(day, id, when)`, so the two undos never cross. It returns a dict
    with "restored", "kept" and "record".
    """
    # 1. Find the last apply not undone yet, and refuse one with no list of its paths.
    records = guards.load_json(Path(places.vault_state_dir) / records_file, [])
    live = [entry for entry in records if not entry.get("undone")]
    if not live:
        log("undo: nothing to undo")
        return {"restored": [], "kept": [], "record": None}
    record = live[-1]
    if "paths" not in record or not record.get("after"):
        raise ApplyError("the last apply has no list of changed paths or no after snapshot; "
                         f"undo it by hand from the snapshot {record.get('before')}")

    # 2. Snapshot the vault, then put back each recorded path that hasn't changed since.
    snap = Snapshot(places.git_dir, places.vault_root)
    snap.commit("before undo")
    restored, kept = _put_back(snap, places.vault_root, record, log)

    # 3. Record the undo, then mark its proposals as undone.
    snap.commit(f"undo apply {record['after'][:10]}")
    record["undone"] = datetime.datetime.now().isoformat(timespec="seconds")
    guards.save_json(Path(places.vault_state_dir) / records_file, records)
    _mark_undone(places.vault_state_dir, record, unmark, log)
    return {"restored": restored, "kept": kept, "record": record}


# --- command line ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Read the command line, then apply the ticked boxes or undo the last apply.

    It returns 0 when it finished, 1 when it failed and 2 when a guard refused. Settings that can't
    be loaded raise ConfigError instead, and the process still exits with 1.
    """
    parser = argparse.ArgumentParser(prog="python -m dream.apply",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--vault", help="apply to this vault instead of BONSAI_VAULT (a copy)")
    parser.add_argument("--dry-run", action="store_true",
                        help="say what would happen, change nothing")
    parser.add_argument("--undo", action="store_true", help="put back what the last apply changed")
    args = parser.parse_args(argv)
    settings = config.load()
    vault_root = Path(args.vault) if args.vault else settings.vault
    if not vault_root.is_dir():
        print(f"no vault at {vault_root}", file=sys.stderr)
        return 1
    places = guards.VaultPlaces.locate(settings.state, vault_root, settings.vault)

    say = functools.partial(guards.log, settings.state)
    try:
        guards.check_stop(settings.state, vault_root)
        with guards.Lock(settings.state):
            if args.undo:
                undo_last(places, log=say)
            else:
                apply_ticked(places, datetime.date.today().isoformat(), args.dry_run,
                             log=say, inbox=settings.inbox_name)
    except guards.Refused as error:
        say(f"refused: {error}")
        return 2
    except Exception as error:   # The record of what changed is already written (see apply_ticked).
        say(f"apply failed: {type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
