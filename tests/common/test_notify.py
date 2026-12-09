"""Telling the user once, in the inbox and on Discord, with the record in BONSAI_STATE.

Temp folders, a fake clock and a fake webhook only.
"""
import contextlib
import datetime
import json

from common import events, notices, notify, pidlock
from tests.common.test_events import FakeClock
from tests.common.test_job_events import fake_webhook, make_settings

START = datetime.datetime(2026, 11, 25, 3, 30)
FAILED = notices.Problem("night.step-failed.dream", "Bonsai night: the dream step failed.")
CHECKED = ("night.step-failed",)
# The conftest fixture swaps notify.post_discord out for every test, so keep the real one here.
REAL_POST_DISCORD = notify.post_discord


def check(settings, clock, *problems):
    """Run one notice check as the night, with the problems given and the dream step checked."""
    run_log = events.RunLog(settings.state, "night", clock=clock)
    return notify.check_notices(settings, run_log, notices.Findings(problems, CHECKED))


def test_a_notice_note_gets_type_notice_and_is_written_once(tmp_path, monkeypatch):
    """Check a notice note gets type: notice and is written once, never overwritten."""
    settings = make_settings(tmp_path, monkeypatch)
    meta = {"title": "a notice", "source": "night", "date": "2026-11-25",
            "visibility": "private", "tags": ["notice"]}
    path = notify.write_inbox_note(settings, "a notice 2026-11-25.md", meta, "first\n")
    assert path.parent == settings.vault / "0 Inbox" / "win"
    notify.write_inbox_note(settings, "a notice 2026-11-25.md", meta, "second\n")
    text = path.read_text(encoding="utf-8")
    assert "type: notice" in text and "first" in text and "second" not in text


def test_a_problem_is_told_once_while_it_stays(tmp_path, monkeypatch):
    """Check a problem is posted once while it stays, and its record lives in the state folder."""
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    clock = FakeClock(START)
    assert check(settings, clock, FAILED).tell == [FAILED]
    clock.advance(days=1)
    assert check(settings, clock, FAILED).tell == []
    assert sent == [FAILED.text]
    assert not list(settings.vault.rglob(notify.NOTICES_FILE))
    assert (settings.state / notify.NOTICES_FILE).exists()


def test_a_problem_that_comes_back_within_a_day_of_clearing_waits(tmp_path, monkeypatch):
    """Check a problem that comes back within a day of clearing waits before it is told."""
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    clock = FakeClock(START)
    check(settings, clock, FAILED)
    clock.advance(hours=1)
    assert check(settings, clock).cleared == [FAILED.key]
    clock.advance(hours=1)
    assert check(settings, clock, FAILED).waiting == [FAILED]
    clock.advance(days=1)
    assert check(settings, clock, FAILED).tell == [FAILED]
    assert len(sent) == 2


def test_a_problem_that_reached_nobody_is_tried_again(tmp_path, monkeypatch):
    """Check a problem that reached neither the inbox nor Discord is tried again next time."""
    settings = make_settings(tmp_path, monkeypatch)
    clock = FakeClock(START)
    run_log = events.RunLog(settings.state, "night", clock=clock)
    # No settings and no webhook: neither the inbox nor Discord can hear about it.
    notify.check_notices(None, run_log, notices.Findings((FAILED,), CHECKED))
    saved = json.loads((settings.state / notify.NOTICES_FILE).read_text(encoding="utf-8"))
    assert saved[FAILED.key]["told"] is None
    sent = fake_webhook(monkeypatch)
    clock.advance(hours=1)
    assert check(settings, clock, FAILED).tell == [FAILED]
    assert sent == [FAILED.text]


def test_a_held_notices_lock_skips_the_check(tmp_path, monkeypatch):
    """Check a check skips itself when another job holds the notices lock, and logs that."""
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    monkeypatch.setattr(notify, "LOCK_WAIT", 0)
    settings.state.mkdir(parents=True, exist_ok=True)
    with pidlock.pid_lock(settings.state / notify.LOCK_FILE) as got:
        assert got
        assert check(settings, FakeClock(START), FAILED) is None
    assert sent == []
    assert "step.skipped" in [event.name for event in events.read_events(settings.state)]


def test_a_check_waits_for_the_notices_lock_and_tells_a_one_off(tmp_path, monkeypatch):
    """Check a check waits for a busy notices lock, then tells a one-off problem."""
    # A one-off warning is only seen by the run that found it, so a check that gave up on a busy
    # lock straight away would lose it for good.
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    settings.state.mkdir(parents=True, exist_ok=True)
    one_off = notices.Problem("capture.source-stopped.codex", "Bonsai capture: codex stopped.")
    other_check = contextlib.ExitStack()
    assert other_check.enter_context(pidlock.pid_lock(settings.state / notify.LOCK_FILE))
    waits = []

    def let_go(seconds):
        """Stand in for the sleep: the other job's check finishes during the first wait."""
        waits.append(seconds)
        other_check.close()
    run_log = events.RunLog(settings.state, "capture", clock=FakeClock(START))
    findings = notices.Findings((one_off,), ("capture.source-stopped",))
    decision = notify.check_notices(settings, run_log, findings, sleep=let_go)
    assert decision.tell == [one_off] and sent == [one_off.text]
    assert waits == [notify.LOCK_POLL]


def test_a_record_that_cant_be_saved_tells_nothing(tmp_path, monkeypatch):
    """Check nothing is told when the record can't be saved, so problems don't repeat hourly."""
    # Posting before the save, a notices.json that never saved would re-post every open problem
    # on every hourly check.
    settings = make_settings(tmp_path, monkeypatch)
    sent = fake_webhook(monkeypatch)
    monkeypatch.setattr(notify, "save_notices", lambda state, records: False)
    clock = FakeClock(START)
    assert check(settings, clock, FAILED) is None
    clock.advance(hours=1)
    assert check(settings, clock, FAILED) is None
    assert sent == []
    assert not list(settings.vault.rglob("bonsai notice*"))
    failed = [event for event in events.read_events(settings.state) if event.name == "step.failed"]
    assert len(failed) == 2 and "nothing is told until it saves" in failed[0].text


def test_a_failed_post_never_prints_the_webhook_url(capsys):
    """Check a Discord failure prints the error's class and never the webhook URL."""
    url = "https://discord.com/api/webhooks/1/" + "s" * 20

    def opener(request, timeout):
        """Raise an OSError that names the webhook URL."""
        raise OSError(f"could not reach {request.full_url}")
    assert REAL_POST_DISCORD(url, "hi", opener=opener) is False
    printed = capsys.readouterr().out
    assert "OSError" in printed and url not in printed


def test_a_scrub_that_fails_is_a_failed_post_and_sends_nothing(monkeypatch, capsys):
    """Check an error from the key scrub makes the post return False, so it never escapes."""
    def refuse(*args, **options):
        """Fail the way an unreadable .env file does."""
        raise PermissionError("made-up refusal")
    sent = []
    monkeypatch.setattr(notify, "scrub_text", refuse)
    assert REAL_POST_DISCORD("https://discord.test/hook", "hi",
                             opener=lambda request, timeout: sent.append(request)) is False
    assert sent == [] and "PermissionError" in capsys.readouterr().out


def test_a_post_is_one_scrubbed_post_with_no_pings_and_no_link_previews():
    """Check one POST goes out, text is cut at 2000 characters, keys are scrubbed, and no pings."""
    seen = {}

    class Reply:
        """A reply that Discord would send for a taken post."""

        status = 204

        def __enter__(self):
            """Return the reply itself, like a real response does."""
            return self

        def __exit__(self, *details):
            """Close nothing."""

    def opener(request, timeout):
        """Record the method and body of the request, and answer with a 204."""
        seen["method"], seen["body"] = request.get_method(), json.loads(request.data)
        return Reply()
    fake_key = "sk-ant-" + "y" * 30
    assert REAL_POST_DISCORD("https://discord.test/hook", f"{fake_key} " + "x" * 3000,
                            opener=opener)
    body = seen["body"]
    assert seen["method"] == "POST" and len(body["content"]) == notify.MESSAGE_LIMIT
    assert fake_key not in body["content"]
    assert body["allowed_mentions"] == {"parse": []}
    assert body["flags"] == notify.SUPPRESS_EMBEDS
