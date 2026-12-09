"""Tell the user about a problem once, in their inbox and on Discord, and remember what was told.

    from common import notify
    notify.check_notices(settings, run_log, notices.Findings(problems, checked))

The alert rule is common/notices.py, which is pure. This module does the rest: it reads and writes
BONSAI_STATE/notices.json under its own lock, writes one inbox note for each problem it tells, and
posts the same text to Discord when DISCORD_WEBHOOK_URL is set. The record stays in BONSAI_STATE
and never in the vault, because the vault is memory.

Every inbox note it writes has `type: notice`, so the dream skips it (dream/collect.skip_note)
instead of paying to read it. Discord is a third party, so a notice only ever gets
the problem's fixed text, never a log line or an error's message. The one exception is the daily
update (night/daily_update.py), which posts a model-written summary through the same webhook.

Nothing here raises into the job. The lock, the record, the note and the post each fail on their
own. A problem that reached neither the inbox nor Discord goes back to untold, so the next check
that still finds it tells it. A problem the next check no longer finds, like a one-off warning, is
closed without being told.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Callable

from common import config, notices
from common.events import WRITE_ERRORS, RunLog
from common.scrub import scrub_text

NOTICES_FILE = "notices.json"
LOCK_FILE = "notices.lock"
INBOX_FOLDER = "0 Inbox"
NOTICE_TYPE = "notice"
# How long a check waits for another job's check to finish, in seconds. One Discord post can take
# up to 15 seconds, so this covers a few.
LOCK_WAIT = 60
LOCK_POLL = 2
# Writing a note can also fail on an import (yaml missing after a requirements.txt change), and
# that must not stop the Discord post beside it.
NOTE_ERRORS = (*WRITE_ERRORS, ImportError)
# Discord cuts a message at 2000 characters, and this flag (1 << 2) turns off link previews.
MESSAGE_LIMIT = 2000
SUPPRESS_EMBEDS = 4


def webhook_url() -> str | None:
    """Return the Discord webhook from the environment or the .env file, or None when it's unset."""
    return (os.environ.get("DISCORD_WEBHOOK_URL")
            or config.read_env_file(config.ENV_FILE).get("DISCORD_WEBHOOK_URL"))


def post_discord(url: str, text: str, opener=None) -> bool:
    """Post one message to a Discord webhook and say whether Discord took it.

    The text is scrubbed of keys again here, whatever the caller did, and the post asks Discord
    not to unfurl links and not to ping anyone. A failure prints the error's class only, because a
    request error can carry the webhook URL, which is a secret. The scrub runs inside the `try`
    block too, because a notice already marked as told is lost when an error escapes from here.
    """
    try:
        body = json.dumps({"username": "bonsai", "content": scrub_text(text)[:MESSAGE_LIMIT],
                           "allowed_mentions": {"parse": []},
                           "flags": SUPPRESS_EMBEDS}).encode("utf-8")
        http_request = urllib.request.Request(url, data=body, method="POST",
                                              headers={"Content-Type": "application/json",
                                                       "User-Agent": "bonsai-capture"})
        with (opener or urllib.request.urlopen)(http_request, timeout=15) as reply:
            return getattr(reply, "status", 200) in (200, 204)
    except Exception as error:   # noqa: BLE001
        print(f"discord post failed: {type(error).__name__}", flush=True)
        return False


def send_to_discord(text: str) -> bool:
    """Post a notice's text when a webhook is set, and say whether Discord took it."""
    try:
        url = webhook_url()
    except WRITE_ERRORS:
        return False
    if not url:
        return False
    return post_discord(url, text)


def job_of(key: str) -> str:
    """Return the job a notice key belongs to: "night" for "night.step-failed.index"."""
    return key.split(".")[0]


def write_inbox_note(settings, file_name: str, meta: dict, body: str) -> Path:
    """Write a notice note in this computer's own inbox folder, unless one is already there.

    Every notice note gets `type: notice`, so the dream skips it (dream/collect.skip_note).
    Every notice the jobs tell comes through here. It returns the note's path, and an error writing
    it reaches the caller.
    """
    from common import notes     # It needs yaml, so it loads only when a note is written.
    path = Path(settings.vault) / INBOX_FOLDER / settings.inbox_name / file_name
    if not path.exists():
        notes.write_note(path, {**meta, "type": NOTICE_TYPE}, body)
    return path


def write_inbox_notice(settings, problem: notices.Problem, day: str) -> Path | None:
    """Write the inbox note for a problem, and return its path, or None when it couldn't be written.

    A note already there for the same key and day is left as it is and counts as written. With no
    settings, after a job that crashed before its settings loaded, there's no inbox to write to.
    """
    if settings is None:
        return None
    meta = {"title": f"bonsai notice - {problem.key}", "source": job_of(problem.key),
            "date": day, "visibility": "private", "tags": ["notice"]}
    body = (f"{problem.text}\n\nBonsai tells you about this once, and says nothing more until it "
            "clears. `python -m night.status` shows the latest runs.\n")
    try:
        return write_inbox_note(settings, f"bonsai notice - {problem.key} {day}.md", meta, body)
    except NOTE_ERRORS:
        return None


def tell(settings, problem: notices.Problem, day: str) -> bool:
    """Tell the user about one problem in the inbox and on Discord, saying whether either worked."""
    in_inbox = write_inbox_notice(settings, problem, day) is not None
    on_discord = send_to_discord(problem.text)
    return in_inbox or on_discord


def read_notices(state: Path) -> dict[str, notices.NoticeRecord]:
    """Return the records in BONSAI_STATE/notices.json, or none when it's missing or unreadable.

    A record that can't be read means a notice may be told a second time, which beats a check
    that stops.
    """
    try:
        saved = json.loads((Path(state) / NOTICES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return notices.read_records(saved)


def save_notices(state: Path, records: dict[str, notices.NoticeRecord]) -> bool:
    """Save the records to BONSAI_STATE/notices.json in one swap, and say whether it worked."""
    path = Path(state) / NOTICES_FILE
    temporary = path.with_name(path.name + ".new")
    try:
        temporary.write_text(json.dumps(notices.write_records(records), indent=1),
                             encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        return False
    return True


def tell_new_problems(settings, run_log: RunLog, decision: notices.Decision) -> list[str]:
    """Tell each problem the rule picked, and write a notice or notice.cleared event for each.

    A problem that reached neither the inbox nor Discord goes back to untold, so the next check
    that still finds it tries again. It returns the keys of the problems that reached nobody.
    """
    day = f"{run_log.clock():%Y-%m-%d}"
    untold = []
    for problem in decision.tell:
        if not tell(settings, problem, day):
            decision.records[problem.key] = replace(decision.records[problem.key], told=None)
            untold.append(problem.key)
            run_log.write("notice", f"{run_log.job}: couldn't tell the user about {problem.key} "
                          "yet, trying next run", "warn", {"key": problem.key})
            continue
        run_log.write("notice", f"{run_log.job}: told the user about {problem.key}", "warn",
                      {"key": problem.key})
    for key in decision.cleared:
        run_log.write("notice.cleared", f"{run_log.job}: {key} cleared", data={"key": key})
    return untold


@contextlib.contextmanager
def holding_notices_lock(state: Path, sleep: Callable[[float], None] = time.sleep):
    """Take the notices lock for a with block, waiting up to LOCK_WAIT seconds for it.

    It yields True once the lock is held, and False when another job held it the whole time. A
    check that gave up straight away would lose the findings only its own run sees, whenever a
    capture's check overlapped it.
    """
    from common import pidlock     # It imports index.procs, so it loads only when a check runs.
    deadline = time.monotonic() + LOCK_WAIT
    while True:
        with pidlock.pid_lock(Path(state) / LOCK_FILE) as got:
            if got or time.monotonic() >= deadline:
                yield got
                return
        sleep(LOCK_POLL)


def check_notices(settings, run_log: RunLog, findings: notices.Findings,
                  sleep: Callable[[float], None] = time.sleep) -> notices.Decision | None:
    """Decide which problems to tell, save the record, then tell them.

    It returns the decision, or None when it told nothing: another job held the notices lock
    past LOCK_WAIT, or notices.json couldn't be saved. The record is saved before anything is
    posted, because a record that never saved would make every hourly check post the same
    problems again. The lock never times out a holder, since stopping a job that's posting to
    Discord would cost more than one late notice.
    """
    state = Path(run_log.state)
    with holding_notices_lock(state, sleep) as got:
        if not got:
            run_log.write("step.skipped", f"{run_log.job}: another job held the notices lock "
                          f"for {LOCK_WAIT} seconds, so the next run checks",
                          data={"step": "notices"})
            return None
        decision = notices.decide(list(findings.problems), read_notices(state), run_log.clock(),
                                  findings.checked)
        if not save_notices(state, decision.records):
            run_log.write("step.failed", f"{run_log.job}: couldn't save {NOTICES_FILE}, so "
                          "nothing is told until it saves", "warn", {"step": "notices"})
            return None
        untold = tell_new_problems(settings, run_log, decision)
        if untold and not save_notices(state, decision.records):
            run_log.write("step.failed", f"{run_log.job}: couldn't save {NOTICES_FILE} after "
                          "a notice reached nobody, so it isn't tried again", "warn",
                          {"step": "notices"})
        return decision
