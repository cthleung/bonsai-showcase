"""Check an unreadable cursor file: `capture status` says so in one line and a run stops its source.

The files are made up in a temp state folder. Every case checks that the damaged file is left as it
was, so a source never starts over from an empty cursor and captures everything again.
"""
import pytest

from capture import __main__ as cli
from capture import claude_code_drop, claude_code_transcripts, pull, sessionnote
from capture.pull import Cursor, CursorError, read_cursor_file
from tests.capture.test_claude_code_transcripts import (  # the fixtures are used by name
    BASIC, projects, secret_repo, write_transcript)
from tests.capture.test_codex import (  # the sessions fixture is used by name
    TID, basic, codex_notes, sessions)
from tests.capture.test_capture_job_edges import log_text

BROKEN = {"not JSON": "{not json", "a list": "[1, 2]", "empty": ""}
GOOD_CURSOR = '{"chats": {"a": 1, "b": 2}, "last_run": "2026-11-20T10:00:00"}'
ROLLOUT = f"rollout-2026-11-10T10-00-00-{TID}.jsonl"
NOT_AN_OBJECT = "isn't a JSON object"


def cursor_folder(settings):
    """Return the state folder's cursor folder, made if it isn't there yet."""
    folder = settings.state / "cursors"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def codex_cursor_path(settings):
    """Return the path of this computer's codex cursor file."""
    return cursor_folder(settings) / f"codex-{sessionnote.host_name()}.json"


@pytest.mark.parametrize("text", BROKEN.values(), ids=BROKEN.keys())
def test_the_reader_refuses_a_broken_file_and_names_it(tmp_path, text):
    """Refuse a file that isn't a JSON object, name it, and leave it as it was."""
    path = tmp_path / "chatgpt.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CursorError) as raised:
        read_cursor_file(path, "chatgpt")
    message = str(raised.value)
    assert f"cursors/chatgpt.json {NOT_AN_OBJECT}" in message
    assert "chatgpt capture stops" in message
    if text:
        assert text not in message          # the file's own text never reaches the log
    assert path.read_text(encoding="utf-8") == text


def test_the_reader_gives_an_empty_cursor_for_a_file_not_there_yet(tmp_path):
    """Start a source with no cursor file yet from an empty cursor, as before."""
    assert read_cursor_file(tmp_path / "chatgpt.json", "chatgpt") == {}


def test_the_reader_names_a_file_it_cant_open(tmp_path):
    """Name a cursor file that can't be opened at all, with the error's kind only."""
    (tmp_path / "claude.json").mkdir()      # a folder where the file should be is an OSError
    with pytest.raises(CursorError) as raised:
        read_cursor_file(tmp_path / "claude.json", "claude")
    assert "cursors/claude.json can't be read (" in str(raised.value)


def test_status_reports_each_broken_cursor_and_carries_on(settings, capsys):
    """Give every broken cursor its own line, and still print the good ones and the log."""
    folder = cursor_folder(settings)
    (folder / "chatgpt.json").write_text("{not json", encoding="utf-8")
    (folder / "claude-code-transcripts-macbook.json").write_text("[1, 2]", encoding="utf-8")
    (folder / "claude-code-drop-macbook.json").write_text("", encoding="utf-8")
    (folder / "claude-code-testhost.json").mkdir()
    (folder / "codex-testhost.json").write_text(GOOD_CURSOR, encoding="utf-8")
    last_line = "2026-11-20 10:00:00 codex: the last line"
    (settings.state / "capture.log").write_text(last_line + "\n", encoding="utf-8")

    assert cli.main(["status"]) == 0
    lines = capsys.readouterr().out.splitlines()

    def line_for(start: str) -> str:
        """Return the one printed line that starts with `start`."""
        [found] = [line for line in lines if line.startswith(start)]
        return found
    assert f"cursors/chatgpt.json {NOT_AN_OBJECT}" in line_for("cursor chatgpt:")
    transcripts_line = line_for("cursor claude-code-transcripts-macbook:")
    assert f"cursors/claude-code-transcripts-macbook.json {NOT_AN_OBJECT}" in transcripts_line
    drop_line = line_for("cursor claude-code-drop-macbook:")
    assert f"cursors/claude-code-drop-macbook.json {NOT_AN_OBJECT}" in drop_line
    folder_line = line_for("cursor claude-code-testhost:")
    assert "cursors/claude-code-testhost.json can't be read" in folder_line
    good_line = "cursor codex-testhost: 2 chats, last run 2026-11-20T10:00:00"
    assert line_for("cursor codex-testhost:") == good_line
    assert lines[-1] == last_line
    assert (folder / "chatgpt.json").read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize("chats", ["3", "[1, 2]"], ids=["a number", "a list"])
def test_status_names_a_cursor_whose_chats_have_the_wrong_type(settings, capsys, chats):
    """Say a cursor's chats have the wrong type, since its source stops on them when it runs."""
    (cursor_folder(settings) / "chatgpt.json").write_text(f'{{"chats": {chats}}}', encoding="utf-8")
    assert cli.main(["status"]) == 0
    expected = "cursor chatgpt: the cursor file cursors/chatgpt.json has chats of the wrong type"
    assert expected in capsys.readouterr().out


def test_the_reader_accepts_a_byte_order_mark(tmp_path):
    """Read a cursor saved with a byte order mark, as Windows PowerShell 5 writes one."""
    path = tmp_path / "chatgpt.json"
    path.write_text("\ufeff" + GOOD_CURSOR, encoding="utf-8")
    assert read_cursor_file(path, "chatgpt")["chats"] == {"a": 1, "b": 2}


def test_the_reader_refuses_json_nested_too_deep(tmp_path, monkeypatch):
    """Refuse a file nested so deep that the JSON parser runs out of stack, with the usual line."""
    path = tmp_path / "chatgpt.json"
    path.write_text("[[[]]]", encoding="utf-8")

    def overflow(text):
        """Fail the way json.loads does on a file nested hundreds of thousands deep."""
        raise RecursionError("maximum recursion depth exceeded")
    monkeypatch.setattr(pull.json, "loads", overflow)
    with pytest.raises(CursorError, match=NOT_AN_OBJECT):
        read_cursor_file(path, "chatgpt")


def test_hourly_stops_codex_on_a_broken_cursor_and_runs_the_rest(settings, sessions, projects):
    """Stop codex with a log line naming its cursor file, and still capture the transcripts."""
    basic().write(sessions, ROLLOUT)
    write_transcript(projects, BASIC)
    cursor_file = codex_cursor_path(settings)
    cursor_file.write_text("[1, 2]", encoding="utf-8")

    assert cli.main(["hourly"]) == 1
    expected = f"codex: stopped (CursorError: the cursor file cursors/{cursor_file.name} "
    assert expected + NOT_AN_OBJECT in log_text(settings)
    assert cursor_file.read_text(encoding="utf-8") == "[1, 2]"
    assert codex_notes(settings) == []
    assert len(list((settings.vault / "3 Resources/chats/claude-code").rglob("*.md"))) == 1


def test_a_local_source_stops_on_a_broken_cursor_instead_of_starting_over(settings, sessions):
    """Stop codex on a broken cursor, where it used to read every session again."""
    basic().write(sessions, ROLLOUT)
    cursor_file = codex_cursor_path(settings)
    cursor_file.write_text("{not json", encoding="utf-8")

    assert cli.main(["codex"]) == 1
    expected = f"codex: stopped (CursorError: the cursor file cursors/{cursor_file.name}"
    assert expected in log_text(settings)
    assert codex_notes(settings) == []
    assert cursor_file.read_text(encoding="utf-8") == "{not json"


def test_a_local_dry_run_says_which_cursor_is_broken(settings, sessions, capsys):
    """Print one line naming the broken cursor in a dry run, and log nothing."""
    cursor_file = codex_cursor_path(settings)
    cursor_file.write_text("[1, 2]", encoding="utf-8")

    assert cli.main(["codex", "--dry-run"]) == 1
    printed = capsys.readouterr().out.strip()
    assert printed.count("\n") == 0 and f"cursors/{cursor_file.name} {NOT_AN_OBJECT}" in printed
    assert log_text(settings) == ""


def make_empty_export(tmp_path):
    """Return a made-up ChatGPT export folder that holds no chats."""
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations.json").write_text("[]", encoding="utf-8")
    return export


def test_the_export_import_dry_run_says_which_cursor_is_broken(settings, tmp_path, capsys):
    """Print the broken ChatGPT cursor's line in an export dry run, with no traceback."""
    (cursor_folder(settings) / "chatgpt.json").write_text("{not json", encoding="utf-8")
    export = make_empty_export(tmp_path)
    assert cli.main(["chatgpt-import", str(export), "--dry-run"]) == 1
    assert f"cursors/chatgpt.json {NOT_AN_OBJECT}" in capsys.readouterr().out
    assert log_text(settings) == ""


def test_the_export_import_logs_which_cursor_is_broken(settings, tmp_path, capsys):
    """Print and log the broken ChatGPT cursor's line in a real import, and leave the file alone."""
    cursor_file = cursor_folder(settings) / "chatgpt.json"
    cursor_file.write_text("{not json", encoding="utf-8")
    export = make_empty_export(tmp_path)
    assert cli.main(["chatgpt-import", str(export)]) == 1
    assert f"cursors/chatgpt.json {NOT_AN_OBJECT}" in capsys.readouterr().out
    expected = "chatgpt-export: stopped (CursorError: the cursor file cursors/chatgpt.json"
    assert expected in log_text(settings)
    assert cursor_file.read_text(encoding="utf-8") == "{not json"


def test_the_other_cursors_refuse_a_broken_file_too(settings):
    """Make the ChatGPT cursor and the local sources' cursors all refuse a broken file."""
    folder = cursor_folder(settings)
    for name in ("chatgpt.json", "codex-testhost.json"):
        (folder / name).write_text("[1, 2]", encoding="utf-8")
    for make_cursor in (lambda: Cursor(settings, "chatgpt"),
                        lambda: sessionnote.FileCursor(settings, "codex", host="testhost")):
        with pytest.raises(CursorError):
            make_cursor()


def test_specstory_claims_skip_a_broken_transcripts_cursor(settings):
    """Read the claims from the cursors that are fine, so SpecStory doesn't stop on a broken one."""
    folder = cursor_folder(settings)
    prefix = claude_code_transcripts.CURSOR_NAME
    (folder / f"{prefix}-macbook.json").write_text("{not json", encoding="utf-8")
    (folder / f"{prefix}-testpc.json").write_text(
        '{"sessions": {"ABC": "3 Resources/chats/x.md"}}', encoding="utf-8")
    claimed = claude_code_transcripts.list_claimed_sessions(settings)
    assert claimed == {"abc": "3 Resources/chats/x.md"}


def test_the_transcripts_source_stops_on_a_broken_cursor(settings, projects):
    """Stop Claude Code's own transcripts on a broken cursor, with its line in the log."""
    write_transcript(projects, BASIC)
    cursor_file = (
        cursor_folder(settings) / f"claude-code-transcripts-{sessionnote.host_name()}.json"
    )
    cursor_file.write_text("[1, 2]", encoding="utf-8")

    assert cli.main(["claude-code-transcripts"]) == 1
    expected = f"stopped (CursorError: the cursor file cursors/{cursor_file.name} {NOT_AN_OBJECT}"
    assert expected in log_text(settings)
    assert not (settings.vault / "3 Resources/chats/claude-code").exists()
    assert cursor_file.read_text(encoding="utf-8") == "[1, 2]"


def test_the_drop_job_stops_on_a_broken_cursor(
    settings, projects, secret_repo, tmp_path, monkeypatch, capsys
):
    """Stop the Mac's drop job with one line naming its cursor, and copy nothing."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    write_transcript(projects, BASIC)
    name = f"{claude_code_drop.CURSOR_NAME}-{sessionnote.host_name()}.json"
    cursor_file = cursor_folder(settings) / name
    cursor_file.write_text("{not json", encoding="utf-8")

    assert claude_code_drop.main([]) == 1
    printed = capsys.readouterr().out.strip()
    assert len(printed.splitlines()) == 1 and f"cursors/{name} {NOT_AN_OBJECT}" in printed
    assert not drop.exists()
    assert cursor_file.read_text(encoding="utf-8") == "{not json"
