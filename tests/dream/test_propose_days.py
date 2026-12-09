"""Check BONSAI_DREAM_PROPOSE_DAYS: the dream proposes on chosen weekdays and applies ticks nightly.

The setting exists so the user ticks one digest a week instead of one a night. Every
note here is made up.
"""
import dataclasses
import datetime

import pytest

from common import config
from dream import guards, night
from tests.dream.conftest import chat_note, chat_rel, write
from tests.dream.test_night import answer

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
TOMATOES = "1 Projects/Garden/memory/tomatoes-by-the-fence.md"


def short_name(day: datetime.date) -> str:
    """Return the three-letter weekday name of a day, like "wed"."""
    return config.WEEKDAY_NAMES[day.weekday()][:3]


def with_days(settings: config.Config, value: str) -> config.Config:
    """Return the settings with BONSAI_DREAM_PROPOSE_DAYS set to value."""
    return dataclasses.replace(settings, dream_propose_days=value)


def read_state(settings: config.Config) -> dict:
    """Return the dream's state.json for the real vault, or an empty dict before the first run."""
    return guards.load_json(guards.dream_root(settings.state) / "state.json", {})


def dream_log(settings: config.Config) -> str:
    """Return the text of dream/night.log."""
    return (guards.dream_root(settings.state) / "night.log").read_text(encoding="utf-8")


def digest_path(settings: config.Config, day: datetime.datetime):
    """Return where the digest for a day goes in the real vault."""
    return settings.vault / "0 Inbox" / f"digest {day.date().isoformat()}.md"


# --- reading the setting --------------------------------------------------------------------

@pytest.mark.parametrize("value, days", [
    ("sun", {6}), ("SUN", {6}), ("Mon,Thu", {0, 3}), ("mon, thu", {0, 3}),
    ("monday thursday", {0, 3}),
    ("Sunday", {6}), ("sun,sun", {6}),
])
def test_weekday_names_are_read_in_any_case(value, days):
    """Check weekday names are read in any case, short or long, and repeats count once."""
    assert config.parse_propose_days(value) == (frozenset(days), None)


@pytest.mark.parametrize("value", ["", "   ", ",", " , "])
def test_empty_means_every_night_with_no_warning(value):
    """Check an empty or blank setting means every night, with no warning."""
    assert config.parse_propose_days(value) == (None, None)


@pytest.mark.parametrize("value", ["funday", "sun,funday", "weekly", "7", "su"])
def test_a_bad_value_means_every_night_with_a_problem(value):
    """Check a value that isn't a weekday means every night and comes back with a problem."""
    days, problem = config.parse_propose_days(value)
    assert days is None
    assert "isn't a weekday" in problem and "proposing every night" in problem


def test_the_setting_is_read_from_the_env_file_and_the_environment(tmp_path, monkeypatch):
    """Check the setting comes from the .env file, and the process environment wins."""
    monkeypatch.delenv("BONSAI_DREAM_PROPOSE_DAYS", raising=False)
    env = tmp_path / ".env"
    env.write_text("BONSAI_VAULT=x\nBONSAI_STATE=y\n", encoding="utf-8")
    assert config.load(env).dream_propose_days == ""
    env.write_text("BONSAI_VAULT=x\nBONSAI_STATE=y\nBONSAI_DREAM_PROPOSE_DAYS= Mon,Thu \n",
                   encoding="utf-8")
    assert config.load(env).dream_propose_days == "Mon,Thu"
    monkeypatch.setenv("BONSAI_DREAM_PROPOSE_DAYS", "sun")
    assert config.load(env).dream_propose_days == "sun"


def test_the_next_propose_day_wraps_around_the_week():
    """Check the next propose day wraps around the end of the week."""
    saturday, sunday = datetime.date(2026, 11, 21), datetime.date(2026, 11, 22)
    assert (saturday.weekday(), sunday.weekday()) == (5, 6)
    assert night.next_propose_day(saturday, frozenset({0})) == datetime.date(2026, 11, 23)
    assert night.next_propose_day(sunday, frozenset({6})) == datetime.date(2026, 11, 29)
    assert night.next_propose_day(saturday, frozenset({6, 0})) == sunday


# --- the night -----------------------------------------------------------------------------

def test_a_night_off_applies_ticks_calls_no_model_and_keeps_the_watermark(settings, fake):
    """Check a night off applies ticks, calls no model and keeps the watermark."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    # 1. A propose night writes a digest, and the user ticks its box.
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    first = digest_path(settings, NOW)
    first.write_text(first.read_text(encoding="utf-8").replace("- [ ] add", "- [x] add"),
                     encoding="utf-8")
    before = read_state(settings)
    assert before["watermark"] == "2026-11-18T03:00:00"
    # 2. A new chat comes in, then a night that isn't a propose day.
    write(settings.vault, chat_rel("new one (Gg000001)"),
          chat_note("new one", [("a fresh question", "a fresh answer")], updated="2026-11-18"))
    off_night = NOW + datetime.timedelta(days=1)
    propose_night = NOW + datetime.timedelta(days=3)
    weekly = with_days(settings, short_name(propose_night.date()))
    claude = fake(answer())
    assert night.run(weekly, runner=claude, now=off_night) == 0
    assert claude.calls == [], "a night off never calls the model"
    assert (settings.vault / TOMATOES).exists(), "a night off still applies the ticks"
    assert read_state(settings) == before, "a night off keeps the watermark and what was seen"
    assert not digest_path(settings, off_night).exists()
    day_name = config.WEEKDAY_NAMES[propose_night.weekday()].capitalize()
    assert (f"dream: applied ticks; no new proposals today, next on {day_name} "
            f"{propose_night.date().isoformat()}") in dream_log(settings)
    # 3. The propose day reads every chat since the last propose night.
    claude = fake({"proposals": []})
    assert night.run(weekly, runner=claude, now=propose_night) == 0
    assert len(claude.calls) == 1 and "a fresh question" in claude.calls[0][1]
    assert digest_path(settings, propose_night).exists()
    assert read_state(settings)["watermark"] == propose_night.isoformat(timespec="seconds")


def test_a_night_off_with_nothing_ticked_still_stops_before_reading(settings, fake):
    """Check a night off with nothing ticked stops before reading and pins no window."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    settings_off_tonight = with_days(
        settings, short_name((NOW + datetime.timedelta(days=2)).date())
    )
    claude = fake(answer())
    assert night.run(settings_off_tonight, runner=claude, now=NOW) == 0
    assert claude.calls == []
    assert not (guards.dream_root(settings.state) / "state.json").exists(), (
        "no first-run window pinned"
    )
    assert not digest_path(settings, NOW).exists()
    assert "apply: no ticked boxes waiting" in dream_log(settings)


def test_a_dry_run_on_a_night_off_calls_no_model(settings, fake, capsys):
    """Check a dry run on a night off calls no model."""
    settings_off_tonight = with_days(
        settings, short_name((NOW + datetime.timedelta(days=2)).date())
    )
    claude = fake(answer())
    assert night.run(settings_off_tonight, dry_run=True, runner=claude, now=NOW) == 0
    assert claude.calls == []
    assert "- [ ] add" not in capsys.readouterr().out


def test_a_propose_day_proposes(settings, fake):
    """Check a night that is a propose day calls the model and writes a digest."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    other = short_name((NOW + datetime.timedelta(days=2)).date())
    claude = fake(answer())
    assert night.run(with_days(settings, f"{other},{short_name(NOW.date())}"), runner=claude,
                     now=NOW) == 0
    assert len(claude.calls) == 1
    assert "^p01" in digest_path(settings, NOW).read_text(encoding="utf-8")
    assert read_state(settings)["watermark"] == "2026-11-18T03:00:00"


def test_a_copy_run_on_a_night_off_still_proposes_and_opens_the_gate(settings, fake):
    """Check a copy run still proposes on a night off, so it can open the rehearsal gate."""
    settings_off_tonight = with_days(
        settings, short_name((NOW + datetime.timedelta(days=2)).date())
    )
    claude = fake(answer())
    assert night.run(settings_off_tonight, on_copy=True, runner=claude, now=NOW) == 0
    assert len(claude.calls) == 1
    assert guards.rehearsed(settings.state)


@pytest.mark.parametrize("ahead", range(7))
def test_unset_proposes_every_day_of_the_week(settings, fake, ahead):
    """Check an unset setting proposes on every day of the week."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    when = NOW + datetime.timedelta(days=ahead)
    claude = fake(answer())
    assert settings.dream_propose_days == ""
    assert night.run(settings, runner=claude, now=when) == 0
    assert len(claude.calls) == 1
    assert digest_path(settings, when).exists()
    assert "no new proposals today" not in dream_log(settings)


@pytest.mark.parametrize("value", ["funday", "sun,funday"])
def test_a_bad_value_warns_and_proposes_every_day(settings, fake, value):
    """Check a bad value logs a warning and still proposes every day."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    for ahead in range(7):
        when = NOW + datetime.timedelta(days=ahead)
        write(settings.vault, f"0 Inbox/win/idea {ahead}.md", f"Idea number {ahead}.\n")
        claude = fake({"proposals": []})
        assert night.run(with_days(settings, value), runner=claude, now=when) == 0
        assert len(claude.calls) == 1, f"{when:%A} proposes"
    text = dream_log(settings)
    assert f"night: warning, BONSAI_DREAM_PROPOSE_DAYS is {value!r}" in text
    assert "no new proposals today" not in text


def test_a_night_off_with_no_apply_says_no_ticks_were_applied(settings, fake):
    """Check a night off with --no-apply says that no ticks were applied."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    settings_off_tonight = with_days(
        settings, short_name((NOW + datetime.timedelta(days=2)).date())
    )
    claude = fake(answer())
    assert night.run(settings_off_tonight, do_apply=False, runner=claude, now=NOW) == 0
    assert claude.calls == []
    text = dream_log(settings)
    assert "dream: applied no ticks (a dry run or --no-apply); no new proposals today" in text
    assert "dream: applied ticks" not in text
