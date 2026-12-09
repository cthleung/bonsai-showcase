"""Capture local agent sessions and the ChatGPT export into the vault, on a schedule or one source.

python -m capture <command>

    hourly                     the local agent sessions (claude-code-transcripts when on,
                               claude-code, codex), then the ingest runner (for a scheduler)
    claude-code-transcripts [--dry-run]
                               Claude Code sessions from Claude Code's own transcripts, every
                               repo, plus the Mac's from the synced drop folder; part of `hourly`
                               once BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS=1 (off by default)
    claude-code [--dry-run]    SpecStory sessions (Claude Code, Copilot, Codex CLI) from
                               BONSAI_SPECSTORY_DIRS
    codex [--dry-run]          local Codex threads from $CODEX_HOME/sessions. Both read files on
                               this computer only; --dry-run reads everything and reports the
                               counts, and writes no note, cursor or log line
    chatgpt-import PATH [--dry-run]
                               the official ChatGPT export (the ZIP, or the folder it unzipped
                               to): every chat into the vault. --dry-run reports the counts and
                               writes nothing
    status                     the cursors, each source's newest note, every job's last run and
                               the end of the capture log

Every source reads files on this computer: no login, no browser, no network.

Exit codes: 0 ok, 1 a source stopped on an error (logged), 2 skipped (nothing to read on this
computer, or another capture run holds the lock).
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

from common import config, job_events

# The command the scheduler runs. Only this one writes run events, so a status or a dry run never
# counts as a capture run, which is how common/runs.py tells the PC was on.
SCHEDULED_COMMANDS = ("hourly",)


def is_scheduled(argv: list[str]) -> bool:
    """Say whether a command line is one of the commands the scheduler runs."""
    return bool(argv) and argv[0] in SCHEDULED_COMMANDS


# A package missing after a requirements.txt change stops capture right here, so these imports sit
# inside watch_imports and that crash still reaches the event log.
with job_events.watch_imports("capture", __name__ == "__main__" and is_scheduled(sys.argv[1:])):
    from capture import ingest_child, status

LOCK_STALE = 3 * 3600      # only for a lock file from before 2026-11-20, which holds a bare pid


@contextlib.contextmanager
def run_lock(settings, log=None):
    """Hold the capture lock for a with block, yielding whether it was taken.

    One capture run goes at a time, and the night run's dream step takes the same lock. A lock is
    taken over when the process holding it is gone, or when it has held it longer than
    BONSAI_LOCK_MAX_HOURS (12); then that process is stopped first, with a loud line in the log.
    Leaving removes the file only when it's still ours (common/pidlock.py). `log` defaults to the
    capture log.
    """
    from common import pidlock
    hours = getattr(settings, "lock_max_hours", config.DEFAULT_LOCK_MAX_HOURS)
    say = log or (lambda line: status.log(settings, line))
    with pidlock.pid_lock(Path(settings.state) / "capture.lock", legacy_stale=LOCK_STALE,
                          max_age=hours * 3600, log=say) as got:
        yield got


SKIPPED = object()     # a job returns this when it had nothing to do on this computer (exit code 2)


def guarded(settings, source: str, job) -> int:
    """Run one source's job and return the exit code: 0 when it finished, 1 when it stopped.

    An error stops the source with one log line, and nothing retries. A job that returns SKIPPED
    had nothing to do on this computer, and that counts as skipped with exit code 2.
    """
    from capture.pull import CursorError, error_kind
    try:
        return 2 if job() is SKIPPED else 0
    # Our own errors carry fixed text with no page or file text, so the log gets the message.
    except CursorError as error:
        status.log(settings, f"{source}: stopped ({type(error).__name__}: {error})")
        return 1
    # Anything else, like yaml.YAMLError or OSError, can quote a note, so it logs the kind only.
    except Exception as error:   # noqa: BLE001
        status.log(settings, f"{source}: stopped ({error_kind(error)})")
        return 1


def show_status(settings) -> None:
    """Print the `status` command's report: cursors, newest notes, job runs and the log.

    The log is read with replacement, because a write that got cut off can leave a byte that
    isn't UTF-8, and a strict read stopped the command right where the tail prints. Every line
    goes through print_safely, because cursors, events and the log can hold control characters.
    """
    for line in list_cursor_lines(settings):
        print_safely(line)
    for source, stamp in sorted(status.newest_notes(settings.vault).items()):
        stamp_text = time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))
        print_safely(f"newest note {source}: {stamp_text}")
    print_job_report(settings.state)
    for line in list_log_tail(settings):
        print_safely(line)


def print_safely(line: str) -> None:
    """Print one line with its control characters shown as escapes, so it can't forge another."""
    print(status.escape_controls(line))


def list_log_tail(settings, count: int = 15) -> list[str]:
    """Return the last lines of the capture log, or none when there's no log yet.

    The log is split on newlines alone, so a stray carriage return stays in its line and gets
    shown as an escape instead of quietly turning into a line break. Only a carriage return
    right before a newline counts as a line ending, because a log edited on Windows can have them.
    """
    log = Path(settings.state) / status.LOG_NAME
    if not log.exists():
        return []
    log_text = log.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    return log_text.removesuffix("\n").split("\n")[-count:]


def print_job_report(state: Path) -> None:
    """Print python -m night.status's report on every job, before the end of capture's log.

    A report that breaks prints one line naming the error's kind, so `capture status` still
    prints the cursors and the log tail it's run for.
    """
    try:
        import night.status
        report = night.status.make_state_report(state)
    except Exception as error:   # noqa: BLE001  (the report is extra, the log tail is the point)
        report = f"job report unavailable ({type(error).__name__})"
    for line in report.split("\n"):
        print_safely(line)
    print()


CAPTURE_END_LEVELS = {0: "info", 1: "warn", 2: "info"}


def run_command(argv: list[str]) -> int:
    """Run one command line, with the run's start and end in the event log when it's scheduled.

    A scheduled run also tells the user, once each, about any job's crashed, unfinished or missed
    run. Exit code 1 (a source stopped) ends as a warning.
    """
    started = time.monotonic()
    if not is_scheduled(argv):
        return main(argv)
    run_log = job_events.make_run_log("capture")
    run_log.start("schedule", f"capture {argv[0]}: starts")
    code = job_events.guard(run_log, lambda: main(argv),
                            after_crash=lambda: job_events.check_after_run(run_log))
    job_events.check_after_run(run_log)
    run_log.end(code, f"capture {argv[0]}: done, exit code {code}",
                level=CAPTURE_END_LEVELS.get(code, "error"))
    ingest_child.start_after_hourly(run_log, argv[0], started)
    return code


def list_cursor_lines(settings) -> list[str]:
    """Return one `status` line for each cursor file.

    A file that can't be read gets a line saying so, and the files after it still get theirs.
    """
    folder = Path(settings.state) / "cursors"
    return [describe_cursor(path) for path in sorted(folder.glob("*.json"))]


def describe_cursor(path: Path) -> str:
    """Return the `status` line for one cursor file: how many chats it holds and its last run.

    Every cursor saves its chats as a JSON object, so anything else gets the same plain line as a
    file that can't be read, since that source stops when it runs.
    """
    from capture.pull import CursorError, cursor_problem, read_cursor_file
    try:
        data = read_cursor_file(path, path.stem)
    except CursorError as error:
        return f"cursor {path.stem}: {error}"
    entries = data.get("chats") or data.get("threads") or data.get("sessions") or {}
    if not isinstance(entries, dict):
        problem = cursor_problem(path, path.stem, "has chats of the wrong type")
        return f"cursor {path.stem}: {problem}"
    return f"cursor {path.stem}: {len(entries)} chats, last run {data.get('last_run', 'never')}"


def chatgpt_import(settings, path: Path, dry_run: bool) -> int:
    """Import the official ChatGPT export from a file here, and return the exit code.

    A real run takes the run lock, since it writes the chatgpt cursor, and logs one
    line. A dry run does neither, and writes nothing.
    """
    from capture import chatgpt_export
    from capture.pull import CursorError, error_kind

    def run() -> int:
        """Run the import, print its report and return the exit code."""
        try:
            report = chatgpt_export.import_export(settings, path, dry_run=dry_run)
        except chatgpt_export.ExportError as error:
            print(error)
            return 1
        except CursorError as error:      # fixed text that names the file, so a real run logs it
            if not dry_run:
                status.log(settings, f"chatgpt-export: stopped (CursorError: {error})")
            print(error)
            return 1
        for line in report.lines():
            print(line)
        if not dry_run:
            status.log(settings, f"chatgpt-export: {report.total} chats in the export, "
                                 f"{report.summary()}")
        return 0

    if dry_run:
        return run()
    with run_lock(settings) as got:
        if not got:
            print("another capture run holds the lock; try again when it's done")
            return 2
        try:
            return run()
        except Exception as error:   # noqa: BLE001  (its text can quote a note or the export)
            status.log(settings, f"chatgpt-export: stopped ({error_kind(error)})")
            print(f"stopped ({error_kind(error)})")
            return 1


TRANSCRIPTS = "claude-code-transcripts"    # capture/claude_code_transcripts.py, off by default
TRANSCRIPTS_OFF = (f"{TRANSCRIPTS}: off (BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS=0); "
                   "`--dry-run` shows what it would write")
LOCAL_SOURCES = {   # sources that read files on this computer: no login, no browser, no network
    TRANSCRIPTS: "Claude Code's own transcripts, and the Mac's in BONSAI_CLAUDE_TRANSCRIPT_DROP",
    "claude-code": "SpecStory history in BONSAI_SPECSTORY_DIRS",
    "codex": "Codex's session transcripts",
}


def local_sources() -> dict:
    """Return each local source with two functions: one that says it has input, one that runs it.

    Both take the settings, and the run function also takes dry_run. The sources are imported here,
    so a command that doesn't run them never loads them.
    """
    from capture import claude_code, claude_code_transcripts, codex
    return {
        TRANSCRIPTS: (claude_code_transcripts.has_input, claude_code_transcripts.run),
        "claude-code": (lambda settings: bool(claude_code.inputs(settings)), claude_code.run),
        "codex": (lambda settings: codex.sessions_dir(settings).is_dir(), codex.run),
    }


def switched_off(settings, source: str) -> bool:
    """Tell whether a local source is off in the settings, which only the transcripts can be.

    A dry run ignores this, so the user can see what the source would write before turning it on.
    """
    return source == TRANSCRIPTS and not settings.capture_claude_code_transcripts


def print_report(report, show: bool) -> None:
    """Print a run's report lines when the command asked for them."""
    if show:
        for line in report.lines():
            print(line)


def local_dry_run(settings, source: str) -> int:
    """Read everything a local source would read and print the counts, and write nothing.

    It writes no note, no cursor and no log line, and takes no lock. It returns 0 when it finished,
    1 when it stopped on an error and 2 when this computer has no input folder for the source.
    """
    from capture.pull import CursorError, error_kind
    has_input, run = local_sources()[source]
    try:
        if not has_input(settings):
            print(f"{source}: no input folder on this computer ({LOCAL_SOURCES[source]})")
            return 2
        report = run(settings, dry_run=True)
    except CursorError as error:      # fixed text that names the file, so it's printed whole
        print(f"{source}: stopped ({error})")
        return 1
    except Exception as error:   # noqa: BLE001  (its text can quote a session, so kind only)
        print(f"{source}: stopped ({error_kind(error)})")
        return 1
    print_report(report, True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser, with one subcommand for each capture command.

    Its description is the first paragraph of this module's docstring, which `--help` prints.
    """
    parser = argparse.ArgumentParser(prog="python -m capture", description=__doc__.split("\n\n")[0])
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    for name in ("hourly", "status"):
        subparsers.add_parser(name)
    import_parser = subparsers.add_parser("chatgpt-import",
                                          help="import the official ChatGPT export ZIP or folder")
    import_parser.add_argument("path", type=Path)
    import_parser.add_argument("--dry-run", action="store_true",
                               help="report the counts and write nothing")
    for name, what in LOCAL_SOURCES.items():
        local_parser = subparsers.add_parser(name,
                                             help=f"capture local agent sessions now ({what})")
        local_parser.add_argument("--dry-run", action="store_true",
                                  help="read everything and report the counts; write no note, "
                                       "cursor or log line")
    return parser


def run_without_lock(settings, args) -> int | None:
    """Run a command that needs no lock and return its exit code, or None for any other command.

    The commands that need no lock are status, the export import and the dry runs.
    """
    if args.cmd == "status":
        show_status(settings)
        return 0
    if args.cmd == "chatgpt-import":
        return chatgpt_import(settings, args.path, args.dry_run)
    if args.cmd in LOCAL_SOURCES and args.dry_run:
        return local_dry_run(settings, args.cmd)
    return None


def make_local_job(settings, command: str, source: str, has_input, run):
    """Return the job for one local source, which returns SKIPPED when it's off or has no input.

    The job runs inside guarded, so a check that fails (a locked folder, say) stops only this
    source. A job the command names itself prints why it skipped, and prints its report.
    """
    def local_job():
        """Run one local source, or return SKIPPED if it's off or has no input here."""
        if switched_off(settings, source):
            if command == source:
                print(TRANSCRIPTS_OFF)
            return SKIPPED
        # Nothing to read on this computer counts as skipped.
        if not has_input(settings):
            if command == source:
                print(f"{source}: no input folder on this computer ({LOCAL_SOURCES[source]})")
            return SKIPPED
        print_report(run(settings), command != "hourly")
    return local_job


def list_local_jobs(settings, command: str) -> list[tuple[str, callable]]:
    """Return a (source, job) pair for each local source the command runs."""
    return [(source, make_local_job(settings, command, source, has_input, run))
            for source, (has_input, run) in local_sources().items()
            if command in ("hourly", source)]


def run_jobs(settings, args) -> int:
    """Run the command's local jobs and return the exit code.

    A command whose sources were all skipped exits 2, and otherwise the highest code of the ones
    that ran.
    """
    codes = [guarded(settings, source, job) for source, job in list_local_jobs(settings, args.cmd)]
    # 2 is "skipped", which counts only when nothing ran.
    ran = [code for code in codes if code != 2]
    return max(ran) if ran else 2


def switch_output_to_utf8() -> None:
    """Switch stdout and stderr to UTF-8, putting a replacement in for what it can't encode.

    Chat titles, export paths, events and log lines can hold any character, and Windows gives a
    redirected stdout cp1252 without PYTHONUTF8, where one emoji stops a command with
    UnicodeEncodeError. night.status does the same.
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")


def report_setting_warnings(settings, logged: bool) -> None:
    """Print each settings entry that config left out, and log it on a run that writes.

    A bad BONSAI_REPO_VISIBILITY or BONSAI_SPECSTORY_DIRS entry is left out, so its repo's sessions
    are captured as private. Until 2026-12-09 only the SpecStory run said so, and that run is
    skipped on a computer with no SpecStory folder left.
    """
    for warning in settings.visibility_warnings:
        print_safely(f"settings: {warning}")
        if logged:
            status.log(settings, f"settings: {warning}")


def main(argv: list[str] | None = None) -> int:
    """Run one capture command and return its exit code (see the module docstring for both)."""
    # 1. Print in UTF-8, then read the command line and the settings.
    switch_output_to_utf8()
    args = build_parser().parse_args(argv)
    settings = config.load().require()
    # 2. Say which settings entries were left out, and log them unless nothing gets written.
    report_setting_warnings(settings, args.cmd != "status" and not getattr(args, "dry_run", False))
    # 3. Run the commands that need no lock: status, the import and the dry runs.
    code = run_without_lock(settings, args)
    if code is not None:
        return code
    # 4. Take the run lock, and stop if another capture run holds it.
    with run_lock(settings) as got:
        if not got:
            status.log(settings, f"capture {args.cmd}: skipped, another capture run holds the lock")
            return 2
        # 5. Run the local jobs.
        return run_jobs(settings, args)


if __name__ == "__main__":
    sys.exit(run_command(sys.argv[1:]))
