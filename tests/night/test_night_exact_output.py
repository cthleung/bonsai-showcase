"""Pin the exact text the night writes, and the options it takes, from before its code was split.

The other night tests check pieces of a line. These check whole lines and the options a night
is built with, so a split that reorders a line or drops an option fails here. Fakes and temp
folders only.
"""
from __future__ import annotations

import re
import sys
import time
from datetime import datetime

import pytest

import night.run
from common.scrub import scrub_text
from index.vram import gpu_memory
from tests.night.test_night import Clock, make_night, settings  # noqa: F401  (a fixture)

STAMP = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d"
FAKE_TOKEN = "ghp_" + "A" * 36


def check_log_writer(write, path, capsys):
    """Write two lines through a log writer, and check the file's bytes and what it printed."""
    write(f"  first line, with {FAKE_TOKEN} in it \n")
    write("second line")
    wanted = [scrub_text(f"first line, with {FAKE_TOKEN} in it"), "second line"]
    data = path.read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    lines = data.decode("utf-8").split("\n")[:-1]
    assert [line[20:] for line in lines] == wanted
    assert all(re.fullmatch(STAMP + " .*", line) for line in lines)
    assert "[REDACTED:GITHUB_TOKEN]" in lines[0]
    assert capsys.readouterr().out.splitlines() == lines


def test_the_night_log_line_is_stamped_stripped_and_scrubbed(tmp_path, capsys):
    """Check the night's log line gets a time stamp, loses outer spaces and has keys scrubbed."""
    check_log_writer(lambda line: night.run.log(tmp_path / "state", line),
                     tmp_path / "state" / "night-run.log", capsys)


def test_an_error_class_that_wont_import_is_left_out(monkeypatch):
    """Check an error class that won't import is left out of the errors the night catches."""
    from common import config
    from night.daily_update import UpdateError
    assert night.run.our_errors()[0] is config.ConfigError and len(night.run.our_errors()) == 3
    monkeypatch.setitem(sys.modules, "index.build", None)
    assert night.run.our_errors() == (config.ConfigError, UpdateError)


def test_load_goes_on_when_the_vault_index_wont_import(settings, monkeypatch):
    """Check Night.load goes on when vault.index and index.build won't import."""
    monkeypatch.setitem(sys.modules, "vault.index", None)
    monkeypatch.setitem(sys.modules, "index.build", None)
    make_night(settings, [], clock=Clock()).load()


# Each option a night takes, with the value it gets when nobody passes one, as Night.__init__'s
# keywords had them before they were moved into NightOptions.
DEFAULTS = {
    "settings": None, "build": None, "servers": None, "gpu": gpu_memory, "dream": None,
    "capture_lock": None, "last_build": night.run.index_last_build, "any_time": False,
    "lock_wait": night.run.LOCK_WAIT, "poll": night.run.LOCK_POLL, "gpu_poll": night.run.GPU_POLL,
    "sleep": time.sleep, "now": datetime.now,
    "newest_notes": night.run.newest_chat_notes, "find_strays": night.run.vault_strays,
    "report_new_strays": night.run.report_strays, "update_outside": None,
}


def build_through_run(night_settings, monkeypatch, **options) -> night.run.Night:
    """Build a Night through run(), as night/__main__.py does, and return it unrun."""
    built = []

    def keep_night(self) -> int:
        """Keep the Night run() built instead of running it."""
        built.append(self)
        return 0

    monkeypatch.setattr(night.run.Night, "run", keep_night)
    assert night.run.run(night_settings, **options) == 0
    return built[0]


def test_a_night_given_no_options_gets_these_defaults(settings, monkeypatch):
    """Check a night given no options gets these defaults."""
    built = build_through_run(settings, monkeypatch)
    assert {name: getattr(built, name) for name in DEFAULTS} == DEFAULTS


def test_every_option_given_to_run_reaches_the_night(settings, monkeypatch):
    """Check every option given to run reaches the night."""
    given = {name: object() for name in DEFAULTS}
    built = build_through_run(settings, monkeypatch, **given)
    assert all(getattr(built, name) is value for name, value in given.items())


def test_a_misspelled_option_is_refused(settings, monkeypatch):
    """Check a misspelled option raises a TypeError that names it."""
    with pytest.raises(TypeError, match="any_tme"):
        build_through_run(settings, monkeypatch, any_tme=True)
