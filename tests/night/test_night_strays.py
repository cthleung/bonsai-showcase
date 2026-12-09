"""The night run's line about files in the vault that aren't notes."""

from tests.night.test_night import Clock, make_night, settings  # noqa: F401  (a fixture)


def night_log(config) -> str:
    """Return what the night wrote to its log."""
    path = config.state / "night-run.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_strays_are_named_and_new_ones_go_to_the_inbox(settings):
    """Check the log names the files that aren't notes, and the new ones go to the inbox."""
    reported = []

    def report(night_settings, found):
        """Record the files and say only the first one is new."""
        reported.append(found)
        return found[:1]

    found = [f"0 Inbox/photo{number}.jpg" for number in range(12)]
    night = make_night(settings, [], clock=Clock(), find_strays=lambda vault: found,
                 report_new_strays=report)
    assert night.run() == 0
    text = night_log(settings)
    assert "vault: warning, 12 files that aren't notes: 0 Inbox/photo0.jpg" in text
    assert "and 2 more" in text and "0 Inbox/photo10.jpg" not in text
    assert "vault: 1 of them are new, listed in the inbox" in text
    assert reported == [found]


def test_a_vault_with_only_notes_says_nothing(settings):
    """Check a vault with only notes adds no line to the log."""
    make_night(settings, [], clock=Clock(), find_strays=lambda vault: []).run()
    assert "vault:" not in night_log(settings)


def test_a_failing_check_never_fails_the_night(settings):
    """Check a check that raises is logged and the night still ends with exit code 0."""
    def broken(vault):
        """Raise the PermissionError a synced folder gives when it says no."""
        raise PermissionError("the synced folder says no")

    assert make_night(settings, [], clock=Clock(), find_strays=broken).run() == 0
    said = "vault: couldn't look for files that aren't notes (PermissionError)"
    assert said in night_log(settings)
