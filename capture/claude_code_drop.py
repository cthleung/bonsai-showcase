"""Copy this computer's Claude Code transcripts, scrubbed, into the synced drop folder for the PC.

    python -m capture.claude_code_drop [--dry-run]     # the Mac, hourly (claude-code-drop.plist)

The Mac runs no capture of its own: the PC writes every chat note (one writer per folder). So the
Mac's Claude Code sessions reach the PC through a synced folder outside the vault,
BONSAI_CLAUDE_TRANSCRIPT_DROP in the Mac's .env. A raw transcript can hold a key pasted into a
session, and the drop passes through a cloud sync service, so nothing leaves this computer
unscrubbed. A key with a known shape is caught anywhere. A key with no shape is caught only by
value, from the .env files of the repos in BONSAI_SECRET_REPOS (and the BONSAI_SPECSTORY_DIRS
repos), so the job refuses to run when a BONSAI_SECRET_REPOS entry isn't a folder on this computer,
when none of those repos is here, or when none of them holds a .env file. Its summary line says how
many values it scrubs by value.

For each session's main transcript in ~/.claude/projects that's new or changed since the last run,
this writes `<drop>/<this host>/<project folder>/<session id>.jsonl`:
- only the records the PC's reader uses (capture/claude_code_transcripts.py keep_record), so the
  api-request logs, file-history backups and the account ids in session-owner records stay here;
- only the fields of those records that it reads (slim_record), so tool output, tool inputs,
  command output, pasted images and the text of a compaction summary, a task notice or another
  session's message (the PC shows each as a marker) stay here too;
- each record parsed, every string in it scrubbed by value and by shape (common/scrub.py) and for
  loose credentials (capture/sessionnote.py redact_loose), then written again as one JSON line, so
  a scrub can never break the JSON;
- a line that doesn't parse (a live file's partial last line) left out;
- through a temp file and a rename, so the sync client never syncs a file that's written only in
part.

The file is read through the PC reader's own read_transcript, so the copy holds exactly the records
the PC would read from the original. Subagent transcripts, tool-results/ and workflows/ are never
copied, since the PC reads only the main file.

Nothing in the drop is ever deleted, not even a session whose note the user later moves out or
excludes on the PC, so its scrubbed transcript stays in the drop until the user removes the file by
hand.

The cursor is BONSAI_STATE/cursors/claude-code-drop-<host>.json (capture/sessionnote.py FileCursor),
so a file is scrubbed and copied again when it changes, or when its copy is missing from the drop.
A cursor file that can't be read stops the job with one line and is left as it is.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from capture import claude_code_transcripts, sessionnote
from capture.pull import CursorError, error_kind
from common import config, notes
from common.scrub import scrub_obj

CURSOR_NAME = "claude-code-drop"
SAVE_EVERY = 25
REFUSAL_REASON = "so keys with no known shape can't be scrubbed by value"


@dataclass
class DropReport:
    """Count what one drop run copied, so the run can print it in one line."""

    dry_run: bool = False
    counts: Counter = field(default_factory=Counter)   # files, copied, records, left out, redacted
    failed: list = field(default_factory=list)
    secret_count: int = 0       # the values the scrub knows by value, from every .env it read

    def summary(self) -> str:
        """Return the run's counts as one line."""
        opening = "Dry run, nothing written. " if self.dry_run else ""
        counts = self.counts
        return (f"{opening}{CURSOR_NAME}: {counts['files']} transcripts, {counts['copied']} new or "
                f"changed copied ({counts['records']} records kept, {counts['left out']} lines "
                f"left out), {self.secret_count} secrets scrubbed by value, "
                f"{counts['redacted']} loose key-shaped strings redacted, "
                f"{len(self.failed)} failed")


def scrub_record(record: dict, secrets: dict) -> tuple[dict, int]:
    """Return the record with every string and dict key scrubbed, and its loose credential count.

    The count adds up the loose credentials found in keys and the ones found in values.
    """
    loose_hits: list = []
    cleaned = sessionnote.clean_obj(scrub_obj(record, secrets), secrets, loose_hits)
    return cleaned, sum(loose_hits)


def make_scrubbed_copy(path: Path, secrets: dict, report: DropReport) -> str:
    """Return the scrubbed text of one transcript: the records the PC reads, one a line.

    Each line is written as ASCII, so a lone surrogate that got past the reader is an escape the PC
    can read, never a write that fails with "surrogates not allowed".
    """
    transcript = claude_code_transcripts.read_transcript(path)
    lines = []
    for record in transcript.records:
        cleaned, redacted = scrub_record(claude_code_transcripts.slim_record(record), secrets)
        report.counts["redacted"] += redacted
        lines.append(json.dumps(cleaned, ensure_ascii=True, separators=(",", ":")))
    report.counts["left out"] += transcript.bad_lines + transcript.other_lines
    report.counts["records"] += len(lines)
    return "".join(line + "\n" for line in lines)


def load_drop_secrets(settings) -> dict:
    """Return the secrets to scrub by value, refusing when a repo or every .env file is missing.

    It raises config.ConfigError when a BONSAI_SECRET_REPOS entry isn't a folder here, when no
    listed repo is here, and when none of them holds a .env file (git ignores .env, so a fresh
    clone has none). Each time the scrub would know only Bonsai's own .env, and a key with no known
    shape (an API key in another repo's .env) would reach the synced folder as it is. The
    BONSAI_SPECSTORY_DIRS repos may be missing, since the Mac's setting is often the PC's default.
    """
    # 1. Every repo in BONSAI_SECRET_REPOS has to be here, since the user listed it for its keys.
    named_repos = getattr(settings, "secret_repos", ()) or ()
    missing = "; ".join(str(repo) for repo in named_repos if not Path(repo).is_dir())
    if missing:
        raise config.ConfigError(f"BONSAI_SECRET_REPOS names a folder that isn't on this computer "
                                 f"({missing}), {REFUSAL_REASON}")
    # 2. At least one repo has to be here, the SpecStory ones included.
    repos = [repo for repo in claude_code_transcripts.list_secret_repos(settings) if repo.is_dir()]
    if not repos:
        raise config.ConfigError("none of the repos in BONSAI_SECRET_REPOS or "
                                 f"BONSAI_SPECSTORY_DIRS is on this computer, {REFUSAL_REASON}")
    # 3. At least one of them has to hold a .env file to read keys from.
    files = sessionnote.list_env_files(repos)
    if not any(path.name == ".env" for path in files):
        names = "; ".join(str(repo) for repo in repos)
        raise config.ConfigError(f"there's no .env file in {names}, {REFUSAL_REASON}")
    return sessionnote.load_secrets_with_bonsais(files)


def find_drop_target(drop: Path, host: str, projects: Path, path: Path) -> Path:
    """Return where a transcript goes in the drop: under this host, by project folder and name."""
    return drop / host / path.relative_to(projects)


def copy_transcripts(settings, dry_run: bool = False, host: str | None = None) -> DropReport:
    """Copy every new or changed main transcript into the drop folder, and return the counts.

    It refuses a drop folder inside the vault (claude_code_transcripts.drop_dir gives None), one
    that isn't set, and a computer whose repos give no secrets to scrub by value (load_drop_secrets
    says which), by raising config.ConfigError.
    """
    # 1. Find the drop folder, the cursor and the secrets to scrub by value.
    drop = claude_code_transcripts.drop_dir(settings)
    if drop is None:
        raise config.ConfigError("BONSAI_CLAUDE_TRANSCRIPT_DROP is unset or inside the vault")
    report = DropReport(dry_run=dry_run)
    cursor = sessionnote.FileCursor(settings, CURSOR_NAME, host=host)
    projects = claude_code_transcripts.projects_dir(settings)
    secrets = load_drop_secrets(settings)
    report.secret_count = len(secrets)
    # 2. Scrub and copy each transcript that changed or whose copy is gone; one that fails, for any
    # reason, is counted and waits for the next run, and the files after it are still copied.
    for path in claude_code_transcripts.session_files(projects):
        report.counts["files"] += 1
        key = sessionnote.posix(path)
        target = find_drop_target(drop, cursor.host, projects, path)
        try:
            stamp = sessionnote.FileCursor.stamp(path)
            if not cursor.changed(key, stamp) and target.exists():
                continue
            text = make_scrubbed_copy(path, secrets, report)
            if not dry_run:
                notes.write_text_atomic(target, text)
        except claude_code_transcripts.ONE_SESSION_ERRORS as error:
            report.failed.append(f"{path.name} ({error_kind(error)})")
            continue
        report.counts["copied"] += 1
        cursor.mark({key: stamp}, path.stem.lower(), None)
        if not dry_run and report.counts["copied"] % SAVE_EVERY == 0:
            cursor.save()
    # 3. Save the cursor.
    if not dry_run:
        cursor.save()
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the drop job once, from the command line or launchd.

    It returns 0 when it finished, 1 when a file failed or the cursor file can't be read, and 2 when
    it refused to run.
    """
    parser = argparse.ArgumentParser(prog="python -m capture.claude_code_drop",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="scrub everything and print the counts; write nothing")
    arguments = parser.parse_args(argv)
    try:
        report = copy_transcripts(config.load(), dry_run=arguments.dry_run)
    except config.ConfigError as error:
        print(f"{CURSOR_NAME}: {error}")
        return 2
    except CursorError as error:
        print(f"{CURSOR_NAME}: stopped ({error})")
        return 1
    print(report.summary())
    for failure in report.failed[:20]:
        print(f"  couldn't copy {failure}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
