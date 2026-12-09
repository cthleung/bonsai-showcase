"""Check that a source whose packages aren't installed is held back, and the others still run."""
from __future__ import annotations

import sys

import pytest

from common import events
from ingest import runner
from ingest.runner import WRONG_NEEDS, run_sources
from tests.ingest.conftest import PACKAGE, make_rows, read_events_named, write_made_up_input
from tests.ingest.fake_sources.needs_bare_string import STRING_PACKAGE
from tests.ingest.fake_sources.needs_dotted import BOOM_PACKAGE
from tests.ingest.fake_sources.needs_dotted_missing import ABSENT_PACKAGE
from tests.ingest.fake_sources.needs_package import MISSING_PACKAGE


def missing_words(package: str) -> str:
    """Return the words a skip gives for a package that isn't installed."""
    return f"needs the package {package}, which isn't installed here"


@pytest.fixture
def boom_package(tmp_path, monkeypatch):
    """Put a package on the path whose import raises, and forget it when the test ends."""
    folder = tmp_path / "packages" / BOOM_PACKAGE
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "packages"))
    monkeypatch.delitem(sys.modules, BOOM_PACKAGE, raising=False)
    yield
    sys.modules.pop(BOOM_PACKAGE, None)


class RaisingFinder:
    """Raise the error it was given for one package name, and pass every other name on."""

    def __init__(self, name: str, error: Exception):
        """Keep the name to raise for and the error to raise."""
        self.name = name
        self.error = error

    def find_spec(self, name, path=None, target=None):
        """Raise for the one name, and find nothing else."""
        if name == self.name:
            raise self.error
        return None


@pytest.fixture
def raising_finder(monkeypatch):
    """Return a function that makes the lookup of one package name raise an error."""
    def make(name: str, error: Exception) -> None:
        """Put a finder that raises `error` for `name` in front of the others."""
        monkeypatch.setattr(sys, "meta_path", [RaisingFinder(name, error), *sys.meta_path])
    return make


def test_an_error_the_lookup_raises_ends_that_source_alone_and_the_others_run(
        ingest_settings, raising_finder):
    """Check the check of `needs` is inside the try, so a surprise there is one source's failure."""
    raising_finder(BOOM_PACKAGE, RuntimeError("boom"))
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, ("needs_dotted", "made_up"), package=PACKAGE)
    first, second = outcome.results
    assert first.failed_kind == "RuntimeError" and not first.skipped_reason
    assert second.report.items_added == 2


@pytest.mark.parametrize("error", [ImportError("odd"), ValueError("odd")])
def test_an_import_or_value_error_from_the_lookup_counts_as_missing(raising_finder, error):
    """Check the two errors a lookup can give for a name it can't read are read as missing."""
    raising_finder("zzmadeup_odd", error)
    assert runner.find_needs_problem(("zzmadeup_odd",)) == missing_words("zzmadeup_odd")


def test_a_source_that_needs_a_missing_package_is_skipped_and_the_others_run(ingest_settings):
    """Check the source is skipped with the package's name, and the made-up one is pulled."""
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, ("needs_package", "made_up"), package=PACKAGE)
    first, second = outcome.results
    assert first.skipped_reason == missing_words(MISSING_PACKAGE)
    assert not first.failed_kind and second.report.items_added == 2
    assert outcome.failures == []


def test_the_skip_is_one_event_that_names_the_package(ingest_settings):
    """Check there is one skip event, with the package's name and the source's name in it."""
    run_sources(ingest_settings, ("needs_package",), package=PACKAGE)
    logged = read_events_named(ingest_settings, "step.skipped")
    assert len(logged) == 1
    assert MISSING_PACKAGE in logged[0].text and "needs_package" in logged[0].text


def test_a_source_whose_package_is_installed_runs(ingest_settings):
    """Check a package that is there doesn't hold a source back."""
    outcome = run_sources(ingest_settings, ("needs_installed",), package=PACKAGE)
    assert outcome.results[0].report.items_added == 1 and not outcome.results[0].skipped_reason


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_dotted_name_whose_parent_raises_when_imported_never_imports_it(
        ingest_settings, boom_package, dry_run):
    """Check the parent is looked up and not loaded, so the source runs and so do the others."""
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, ("needs_dotted", "made_up"), dry_run, package=PACKAGE)
    first, second = outcome.results
    assert first.report.items_added == 1 and not first.skipped_reason and not first.failed_kind
    assert second.report.items_added == 2 and outcome.failures == []
    assert BOOM_PACKAGE not in sys.modules


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(("source", "package"), [
    ("needs_dotted_missing", ABSENT_PACKAGE), ("needs_bare_string", STRING_PACKAGE)])
def test_a_missing_parent_or_a_bare_string_is_skipped_by_the_package_and_the_others_run(
        ingest_settings, dry_run, source, package):
    """Check a dotted name is skipped by its parent, and one string is one name, not letters."""
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, (source, "made_up"), dry_run, package=PACKAGE)
    first, second = outcome.results
    assert first.skipped_reason == missing_words(package) and not first.failed_kind
    assert second.report.items_added == 2


@pytest.mark.parametrize("dry_run", [False, True])
def test_an_empty_name_is_a_source_that_is_wrong_and_the_others_run(ingest_settings, dry_run):
    """Check a fixed skip that says the `needs` is wrong, never a blank package name."""
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, ("needs_empty_name", "made_up"), dry_run,
                          package=PACKAGE)
    first, second = outcome.results
    assert first.skipped_reason == WRONG_NEEDS and "the package" not in first.skipped_reason
    assert second.report.items_added == 2


def test_a_line_break_or_a_very_long_name_is_cleaned_before_a_skip_line_shows_it():
    """Check the name from `needs` shows with no control character and 100 characters at most."""
    name = "zzmadeup\nfake log line\x1b[0m\N{LINE SEPARATOR}" + "x" * 300
    shown = runner.find_needs_problem((name,))
    assert shown.startswith("needs the package zzmadeup fake log line ")
    assert shown.isprintable() and len(shown) == 100 + len(missing_words(""))
    assert runner.show_name("a" * 150) == "a" * 100


@pytest.mark.parametrize("needs", [(), ("json",), ["json", "os.path"], "json", ("json.tool",)])
def test_needs_that_are_installed_have_no_problem(needs):
    """Check a tuple, a list, one string and a dotted name of installed packages all pass."""
    assert runner.find_needs_problem(needs) == ""


@pytest.mark.parametrize("needs", [("",), (".sub",), ("json", ""), (5,), (None,), ("json", 5),
                                   5, None, "", " ", [""], ({"json"},)])
def test_needs_that_are_not_package_names_are_wrong_in_fixed_words(needs):
    """Check an empty or non-string name, or `needs` that isn't a list, gives the fixed words."""
    assert runner.find_needs_problem(needs) == WRONG_NEEDS


def test_a_package_that_is_looked_up_is_not_imported(monkeypatch):
    """Check the lookup runs no package's code (`this` prints a poem when imported)."""
    monkeypatch.delitem(sys.modules, "this", raising=False)
    assert runner.find_needs_problem(("this", "zzmadeup_other")) == missing_words("zzmadeup_other")
    assert "this" not in sys.modules


@pytest.mark.parametrize("name", ["a b", "zzmadeup.sub", "zzmadeup.sub.deeper"])
def test_the_package_named_is_the_part_before_the_first_dot(name):
    """Check a dotted or spaced name is reported by its top-level part."""
    assert runner.find_needs_problem(("json", name)) == missing_words(name.split(".")[0])


def test_a_package_blocked_in_sys_modules_counts_as_missing(monkeypatch):
    """Check a package set to None in sys.modules, the way these tests block one, is missing."""
    monkeypatch.setitem(sys.modules, "zzmadeup_blocked", None)
    assert runner.find_needs_problem(("zzmadeup_blocked",)) == missing_words("zzmadeup_blocked")


def test_a_dry_run_says_the_same_thing(ingest_settings, capsys):
    """Check the dry run's printed line, and that it writes no event."""
    from ingest.__main__ import print_outcome
    outcome = run_sources(ingest_settings, ("needs_package",), True, package=PACKAGE)
    print_outcome(outcome)
    assert f"needs_package: skipped, {missing_words(MISSING_PACKAGE)}" in capsys.readouterr().out
    assert events.read_events(ingest_settings.state) == []
