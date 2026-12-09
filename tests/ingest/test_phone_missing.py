"""Check what a computer without the phonenumbers package does, which is to stop nothing else.

The package is blocked by putting None in sys.modules, so these tests give the same answers with
the package installed or not, and none of them imports it. Every number is made up.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from common import config, events
from ingest import forms, handles, units, visibility
from ingest.handles import KIND_PHONE
from ingest.runner import run_sources
from ingest.settings import Account, load
from ingest.spec import ItemError
from tests.ingest.conftest import (NAMES_WITH_A_PLUS, PACKAGE, make_rows, read_events_named,
                                   write_accounts, write_made_up_input)

REPO = Path(__file__).resolve().parents[2]
LEFT_OUT_EVENT = "ingest.phones-left-out"
NUMBER = "+44 20 7946 0123"
FILE_WITH_PHONES = {"my-phone": {"handles": {
    "messages": [NUMBER, "＋82 10-0000-0000"], "mail": ["me@example.test"]}}}
# Runs `python -m ingest ...` with the package blocked, the way the hourly job would on a computer
# that hasn't installed it.
BLOCKED_RUN = (
    "import runpy, sys\n"
    "sys.modules['phonenumbers'] = None\n"
    "sys.argv = ['ingest'] + sys.argv[1:]\n"
    "runpy.run_module('ingest', run_name='__main__')\n"
)


@pytest.fixture
def without_package(monkeypatch):
    """Make the phonenumbers package impossible to import, for the length of one test."""
    monkeypatch.setitem(sys.modules, "phonenumbers", None)


def test_the_package_is_imported_inside_the_function_so_the_module_needs_none():
    """Check ingest imports with the package blocked, in a fresh interpreter that has no cache."""
    code = ("import sys\nsys.modules['phonenumbers'] = None\n"
            "import ingest.handles, ingest.settings, ingest.forms, ingest.visibility\n"
            "assert ingest.handles.make_stored_handle('Me@Example.TEST', 'email')\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr


def test_a_phone_handle_without_the_package_says_what_to_install(without_package):
    """Check the error names the package and both install commands, and holds no number."""
    with pytest.raises(ItemError) as raised:
        handles.make_stored_handle(NUMBER, KIND_PHONE)
    message = str(raised.value)
    assert "phonenumbers" in message and "pip install -r" in message
    assert "(the gateway's venv)" in message and "(the Python the scheduled jobs run on)" in message
    assert sys.executable in message and "requirements.txt" in message
    assert "7946" not in message and "0123" not in message
    assert handles.make_stored_handle("Me@Example.TEST", "email") == "me@example.test"


def test_a_phone_number_in_accounts_is_left_out_and_the_load_goes_on(
        without_package, tmp_path, ingest_settings):
    """Check the number is no handle and no name, the email stays, and the count is kept."""
    write_accounts(ingest_settings, FILE_WITH_PHONES)
    loaded = load(tmp_path / "test.env")
    assert loaded.handles_of("my-phone", "messages") == ()
    assert loaded.handles_of("my-phone", "mail") == ("me@example.test",)
    assert loaded.accounts[0].phones_left_out == 2


def test_the_line_for_left_out_numbers_has_a_count_and_the_commands_and_nothing_private(
        without_package, tmp_path, ingest_settings):
    """Check the one line says how many, how to fix it, and names no number, account or source."""
    write_accounts(ingest_settings, FILE_WITH_PHONES)
    line = load(tmp_path / "test.env").make_left_out_line()
    assert line.startswith("ingest: WARNING, 2 phone numbers in accounts.json left out")
    assert "phonenumbers" in line and "pip install -r" in line and sys.executable in line
    assert all(word not in line for word in ("7946", "10-0000", "my-phone", "messages", "mail"))


def test_a_number_written_inside_brackets_or_after_a_word_is_left_out_too(
        without_package, tmp_path, ingest_settings):
    """Check a value with a `+` and then only a number of 7 digits or more is left out."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": [
        "(+44) 20 7946 0123", "Mobile +44 20 7946 0123", "name+1@example.test", "Profile 1"]}}})
    loaded = load(tmp_path / "test.env")
    assert loaded.handles_of("my-phone", "messages") == ("name+1@example.test", "Profile 1")
    assert loaded.phones_left_out == 2


def test_one_number_left_out_is_said_in_the_singular(without_package, tmp_path, ingest_settings):
    """Check the count's noun agrees with it."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": [NUMBER]}}})
    assert "1 phone number in" in load(tmp_path / "test.env").make_left_out_line()


def test_a_file_with_no_phone_number_says_nothing(without_package, tmp_path, ingest_settings):
    """Check a computer without the package stays quiet when nothing needs it."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"mail": ["me@example.test"]}}})
    loaded = load(tmp_path / "test.env")
    assert loaded.make_left_out_line() == "" and loaded.accounts[0].phones_left_out == 0


def test_with_the_package_nothing_is_left_out(tmp_path, ingest_settings):
    """Check that with the package installed, both numbers are stored and nothing is left out."""
    pytest.importorskip("phonenumbers")
    write_accounts(ingest_settings, FILE_WITH_PHONES)
    loaded = load(tmp_path / "test.env")
    assert loaded.handles_of("my-phone", "messages") == ("+442079460123", "+821000000000")
    assert loaded.make_left_out_line() == ""


def test_a_number_left_out_is_not_written_to_the_table(
        without_package, store, tmp_path, ingest_settings):
    """Check only the email gets a row, so no number is stored as a name that never matches."""
    write_accounts(ingest_settings, FILE_WITH_PHONES)
    assert handles.write_user_handles(store, load(tmp_path / "test.env")) == 1


def test_a_handle_rule_with_a_phone_number_and_no_package_is_a_bad_line(without_package):
    """Check a ConfigError that names the line and never the number, where it was an ItemError."""
    text = "# a comment\npublic handle me@example.test\npublic handle +44 20 7946 0123\n"
    with pytest.raises(config.ConfigError) as raised:
        visibility.parse_rules(text)
    message = str(raised.value)
    assert message.startswith("visibility.txt line 3 ") and "phonenumbers" in message
    assert "7946" not in message and "0123" not in message
    assert not isinstance(raised.value, ValueError)


def test_a_handle_rule_with_an_address_needs_no_package(without_package):
    """Check only a phone number needs the package, so an address rule reads without it."""
    text = "public handle me@example.test\npublic handle name+1@example.test\n"
    rules = visibility.parse_rules(text)
    assert [rule.pattern for rule in rules.rules] == ["me@example.test", "name+1@example.test"]


@pytest.fixture(params=[False, True], ids=["with the package", "without the package"])
def either_way(request, monkeypatch):
    """Run a test once with the package as it is here and once with it blocked."""
    if request.param:
        monkeypatch.setitem(sys.modules, "phonenumbers", None)
    return request.param


def test_names_with_a_plus_inside_stay_names_in_accounts_with_or_without_the_package(
        either_way, tmp_path, ingest_settings):
    """Check `c++17`, `Profile+1` and the rest are kept as written and none is left out."""
    write_accounts(ingest_settings, {"pc": {"handles": {"made_up": list(NAMES_WITH_A_PLUS)}}})
    loaded = load(tmp_path / "test.env")
    assert loaded.handles_of("pc", "made_up") == NAMES_WITH_A_PLUS
    assert loaded.phones_left_out == 0 and loaded.make_left_out_line() == ""


@pytest.mark.parametrize("name", NAMES_WITH_A_PLUS)
def test_names_with_a_plus_inside_stay_names_in_a_handle_rule_with_or_without_the_package(
        either_way, name):
    """Check a `handle` rule on such a name reads, and never stops the run."""
    rules = visibility.parse_rules(f"public handle {name}\n")
    assert [rule.pattern for rule in rules.rules] == [name]


def test_a_row_that_only_starts_like_a_phone_number_is_released_while_numbers_are_left_out(
        without_package, store, tmp_path, ingest_settings):
    """Check only a `+` and digits row is kept, so a `+` alone or with other characters isn't."""
    kept, odd = "+442079460000", ["+", "+44123x", "+44-12", "+x44", "+44 12"]
    with store.transaction():
        for handle in [kept, *odd]:
            store.connection.execute(
                "INSERT INTO handles (source, handle, who, label, set_by) "
                "VALUES ('messages', ?, 'user', '', 'user')", (handle,))
    write_accounts(ingest_settings, FILE_WITH_PHONES)
    handles.write_user_handles(store, load(tmp_path / "test.env"))
    rows = read_who(store)
    assert rows[kept] == ("user", "user")
    assert all(rows[handle] == ("", "script") for handle in odd)


def read_who(store) -> dict[str, tuple[str, str]]:
    """Return each handle in the table with who it is and who set it."""
    found = store.connection.execute("SELECT handle, who, set_by FROM handles").fetchall()
    return {row["handle"]: (row["who"], row["set_by"]) for row in found}


def test_phone_rows_stay_theirs_while_the_package_is_missing_and_a_removed_number_is_released_after(
        store, tmp_path, ingest_settings, monkeypatch):
    """Check the three runs: with the package, without it, with it again, and a number removed."""
    pytest.importorskip("phonenumbers")
    mine = ("user", "user")

    def write_run(accounts: dict, blocked: bool) -> int:
        """Write the file, load it with the package blocked or not, and write the user's handles."""
        write_accounts(ingest_settings, accounts)
        with monkeypatch.context() as patch:
            if blocked:
                patch.setitem(sys.modules, "phonenumbers", None)
            return handles.write_user_handles(store, load(tmp_path / "test.env"))

    both = {"my-phone": {"handles": {"messages": [NUMBER, "+82 10-0000-0000"],
                                     "mail": ["me@example.test"]}}}
    assert write_run(both, blocked=False) == 3
    assert read_who(store) == {"+442079460123": mine, "+821000000000": mine,
                               "me@example.test": mine}
    assert write_run(both, blocked=True) == 0
    assert read_who(store) == {"+442079460123": mine, "+821000000000": mine,
                               "me@example.test": mine}
    assert write_run(both, blocked=False) == 0
    only_one = {"my-phone": {"handles": {"messages": [NUMBER]}}}
    assert write_run(only_one, blocked=True) == 1
    assert read_who(store) == {"+442079460123": mine, "+821000000000": mine,
                               "me@example.test": ("", "script")}
    assert write_run(only_one, blocked=False) == 1
    assert read_who(store) == {"+442079460123": mine, "+821000000000": ("", "script"),
                               "me@example.test": ("", "script")}


def test_a_name_author_listed_in_accounts_is_me(store, tmp_path, ingest_settings):
    """Check a profile name or a username in the file still matches the author as written."""
    write_accounts(ingest_settings, {"pc": {"handles": {"made_up": ["Profile 1"]}}})
    names = units.AuthorNames(store, load(tmp_path / "test.env"), "made_up")
    listed = SimpleNamespace(item=SimpleNamespace(author="Profile 1"))
    other = SimpleNamespace(item=SimpleNamespace(author="Profile 2"))
    assert names.read_name(listed) == "me" and names.read_name(other) == '"Profile 2"'


def test_a_phone_author_without_the_package_stays_as_written_and_is_never_me(
        without_package, store, tmp_path, ingest_settings):
    """Check units carries on, and shows the number as a quoted stranger, never as the user."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": [NUMBER]}}})
    names = units.AuthorNames(store, load(tmp_path / "test.env"), "messages")
    author = SimpleNamespace(item=SimpleNamespace(author=NUMBER))
    assert names.read_name(author) == f'"{NUMBER}"'


@pytest.fixture
def on_with_phones(make_settings):
    """Return settings with the made-up source on and two numbers counted as left out."""
    on_settings = make_settings(("made_up",))
    write_made_up_input(on_settings, make_rows(2))
    return dataclasses.replace(on_settings, accounts=(Account("my-phone", {}, 2),))


def test_a_real_run_says_it_once_as_a_log_line_and_an_event(on_with_phones):
    """Check one warn event that has the count and the line, the way the runner logs a source."""
    run_sources(on_with_phones, package=PACKAGE)
    noted = read_events_named(on_with_phones, LEFT_OUT_EVENT)
    assert len(noted) == 1
    assert (noted[0].level, noted[0].data) == ("warn", {"count": 2})
    assert noted[0].text == on_with_phones.make_left_out_line()


def test_a_dry_run_prints_the_line_and_writes_nothing(on_with_phones, capsys):
    """Check the dry run says the same, with no event and no log."""
    run_sources(on_with_phones, dry_run=True, package=PACKAGE)
    assert on_with_phones.make_left_out_line() in capsys.readouterr().out
    assert not on_with_phones.state.joinpath("logs").exists()
    assert events.read_events(on_with_phones.state) == []


def test_a_run_with_nothing_left_out_writes_no_such_event(make_settings):
    """Check the event only comes when there is a count."""
    quiet = make_settings(("made_up",))
    write_made_up_input(quiet, make_rows(1))
    run_sources(quiet, package=PACKAGE)
    assert read_events_named(quiet, LEFT_OUT_EVENT) == []


@pytest.mark.parametrize("args", [["run"], ["run", "--dry-run"], ["status"]])
def test_every_command_exits_zero_with_a_number_in_the_file_and_no_package(args, tmp_path):
    """Check run, dry run and status go on as on main when accounts.json has a `+` number."""
    vault, state = tmp_path / "vault", tmp_path / "state"
    (state / "store").mkdir(parents=True)
    vault.mkdir()
    (state / "store" / "accounts.json").write_text(json.dumps(FILE_WITH_PHONES), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("BONSAI_")}
    env.update(BONSAI_VAULT=str(vault), BONSAI_STATE=str(state),
               BONSAI_STORE=str(state / "store"), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-c", BLOCKED_RUN, *args], cwd=REPO, env=env,
                          capture_output=True, text=True, check=False, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
