"""Hold the guards every test runs under, so no test reaches the real Discord or vault.

The daily update's model call, the Discord webhook, the state folder and settings the scheduled
jobs find on their own, and the secrets `common.scrub` loads from the real `.env` are all replaced
here.
"""
import json
import os
from pathlib import Path

import pytest

from index import procs

REAL_LOADER_MARKER = "real_secrets_loader"


def pytest_configure(config):
    """Register the marker for the one test that checks the real secrets loader."""
    config.addinivalue_line(
        "markers", f"{REAL_LOADER_MARKER}: run with the real .env secrets loader, not the guard")


@pytest.fixture(autouse=True)
def no_real_update(monkeypatch):
    """Turn the night's daily update off, and fail any test that reaches its real model call.

    The update is off by default, but a .env with BONSAI_NIGHT_UPDATE=1 turns it on and `claude -p`
    writes its day summary, so a night test that forgot about it could spend money. A test that
    wants the update turns BONSAI_NIGHT_UPDATE back on and passes a fake runner
    (tests/night/test_daily_update.py). The cap is pinned too, so no test reads the .env for it.
    """
    def refuse_model(*call):
        """Stop the test that tried to run the real claude CLI."""
        pytest.fail("a test tried to run the real claude CLI in night.daily_update")
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "0")
    monkeypatch.setenv("BONSAI_UPDATE_CAP_USD", "0.15")
    from night import daily_update
    monkeypatch.setattr(daily_update, "run_claude", refuse_model)


@pytest.fixture(autouse=True)
def no_real_webhook(monkeypatch):
    """Make every test see no Discord webhook, and fail any test that posts to a real one.

    The night, the update and capture tell the user through common/notify.py when a run fails, and
    `webhook_url` reads DISCORD_WEBHOOK_URL from the environment and from .env. A test that wants
    a post sets a fake webhook and a fake poster itself.
    """
    from common import notify

    def refuse(url, text, opener=None):
        """Stop the test that tried to post to the real webhook."""
        pytest.fail("a test tried to post to the real Discord webhook")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(notify, "webhook_url", lambda: None)
    monkeypatch.setattr(notify, "post_discord", refuse)


@pytest.fixture(autouse=True)
def no_real_job_state(monkeypatch, tmp_path):
    """Keep the scheduled jobs' own state folder and settings inside the test's temp folder.

    The jobs find BONSAI_STATE and load the settings themselves (common/job_events.py), from the
    environment and from the repo's .env, so a test that sets neither would log to the repo and
    could write a notice into the real vault. BONSAI_STATE and BONSAI_VAULT are cleared first, so
    a shell that exports them can't point a test at the real folders. A test that sets either one
    itself still gets its own folders, and the repo's .env is never read.
    """
    from common import config, job_events
    monkeypatch.delenv("BONSAI_STATE", raising=False)
    monkeypatch.delenv("BONSAI_VAULT", raising=False)

    def find_test_state() -> Path:
        """Return the test's BONSAI_STATE, or a folder inside its temp folder."""
        return Path(os.environ.get("BONSAI_STATE") or tmp_path / "job-state")

    def read_test_config():
        """Load the settings from the test's environment alone, never from the repo's .env."""
        return config.load(env_file=tmp_path / "no.env").require()
    monkeypatch.setattr(job_events, "find_state", find_test_state)
    monkeypatch.setattr(job_events, "read_config", read_test_config)


GUARD_SECRETS = (("made-up-secret-value-for-every-test-9f3a", "MADE_UP_TEST_SECRET"),)


@pytest.fixture(autouse=True)
def no_real_secrets(request, monkeypatch):
    """Give every test one made-up secret in place of the repo's real `.env` values.

    `common.scrub` loads its secrets from the real `.env` files when a call leaves `secrets` out,
    and the ingest scrub calls it for every link and text, so a test that forgot to pass its own
    would read them. A test that checks the loader itself is marked `real_secrets_loader`, which
    pytest_configure registers above, and a test can still set its own with
    `monkeypatch.setattr(common.scrub, "_default_secrets", ...)`. The list of files is emptied
    too, because `load_secrets` walks it on its own, without going through `_default_secrets`,
    which is how `capture.sessionnote.load_secrets_with_bonsais` reached the real `.env`.
    """
    if request.node.get_closest_marker(REAL_LOADER_MARKER):
        return
    from common import scrub
    monkeypatch.setattr(scrub, "_default_secrets", lambda: GUARD_SECRETS)
    monkeypatch.setattr(scrub, "SECRET_FILES", [])


@pytest.fixture(autouse=True, scope="session")
def stand_in_servers_follow_pytest():
    """Tell every stand-in llama-server this pytest is its owner, so it exits when pytest dies.

    A pytest that died on 2026-12-02 left 20 stand-ins holding the embed port, and four tests in
    tests/gateway/test_stdio.py failed on every run after that. The variable passes on
    through the gateway's own child processes, which copy the environment.
    """
    owner = procs.identify_this_process()
    # A start token that can't be read would make every stand-in exit at once, so it isn't set.
    if owner[1] is not None:
        os.environ["FAKE_LLAMA_OWNER"] = json.dumps(owner)
    yield
    os.environ.pop("FAKE_LLAMA_OWNER", None)
