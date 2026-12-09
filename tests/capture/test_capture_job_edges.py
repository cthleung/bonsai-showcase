"""Pin two edges of the capture jobs no other test reached: a missing input and a failing job."""
from capture import __main__ as cli

SECRET_BODY = "a-distinctive-payload-text-0451"


def log_text(settings) -> str:
    """Return the text of the capture log."""
    log_file = settings.state / "capture.log"
    return log_file.read_text(encoding="utf-8") if log_file.exists() else ""


def test_a_local_source_named_on_its_own_says_it_has_no_input_folder(
    settings, tmp_path, monkeypatch, capsys
):
    """A local source named on its own says it has no input folder."""
    monkeypatch.setenv("BONSAI_CODEX_SESSIONS", str(tmp_path / "no-such-folder"))
    assert cli.main(["codex"]) == 2
    printed = capsys.readouterr().out
    assert "codex: no input folder on this computer (Codex's session transcripts)" in printed


def test_the_guard_catches_a_yaml_error_and_logs_its_kind_only(settings):
    """The guard catches a YAML error and never logs the text that error quotes."""
    import yaml

    def job():
        """Die with a YAML error."""
        raise yaml.YAMLError(f"mapping values are not allowed here: {SECRET_BODY}")
    assert cli.guarded(settings, "codex", job) == 1
    text = log_text(settings)
    assert "codex: stopped (YAMLError)" in text and SECRET_BODY not in text


def test_the_guard_catches_anything_else_and_logs_its_kind_only(settings):
    """The guard catches any other error and never logs the text that error quotes."""
    def job():
        """Die with an ordinary error."""
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, SECRET_BODY)
    assert cli.guarded(settings, "codex", job) == 1
    text = log_text(settings)
    assert "stopped (UnicodeDecodeError)" in text and SECRET_BODY not in text


def test_a_skipped_job_counts_as_skipped_and_logs_nothing(settings):
    """A job that returns SKIPPED exits 2 and writes no log line."""
    assert cli.guarded(settings, "codex", lambda: cli.SKIPPED) == 2
    assert log_text(settings) == ""


def test_a_job_that_finishes_exits_zero(settings):
    """A job that returns nothing exits 0."""
    assert cli.guarded(settings, "codex", lambda: None) == 0


def test_the_hourly_run_is_skipped_when_no_source_has_input(settings, capsys):
    """The hourly run exits 2 and prints nothing when no local source has an input folder."""
    assert cli.main(["hourly"]) == 2
    assert capsys.readouterr().out == ""
