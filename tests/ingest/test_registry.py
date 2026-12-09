"""Check how the registry lists sources without importing them, and loads one when asked."""
from __future__ import annotations

import sys

import pytest

from ingest import registry
from ingest.registry import NoSpecError
from tests.ingest.conftest import PACKAGE


def test_the_registry_lists_modules_and_subpackages_without_importing_them(unimported):
    """Check the listing, the names that are left out, and that no source module was imported."""
    entries = registry.list_sources(PACKAGE)
    assert [entry.name for entry in entries] == [
        "broken_import", "exits", "interrupts", "made_up", "needs_bare_string", "needs_dotted",
        "needs_dotted_missing", "needs_empty_name", "needs_installed", "needs_package", "no_spec",
        "package_source", "raises_error"]
    assert not [name for name in sys.modules if name.startswith(PACKAGE + ".")]


def test_each_switch_is_worked_out_from_the_module_name(unimported):
    """Check the switch name for a plain module and for a subpackage."""
    switches = {entry.name: entry.switch for entry in registry.list_sources(PACKAGE)}
    assert switches["made_up"] == "BONSAI_INGEST_MADE_UP"
    assert switches["package_source"] == "BONSAI_INGEST_PACKAGE_SOURCE"


def test_the_real_sources_folder_holds_no_made_up_source():
    """Check that the made-up sources live only in the tests, never under ingest/sources/."""
    real_names = {entry.name for entry in registry.list_sources()}
    made_up_names = {entry.name for entry in registry.list_sources(PACKAGE)}
    assert real_names.isdisjoint(made_up_names)


def test_a_package_that_does_not_exist_lists_nothing():
    """Check that a missing package gives an empty list instead of an error."""
    assert registry.list_sources("tests.ingest.no_such_folder") == []


def test_a_source_loads_its_spec(unimported):
    """Check that load_spec returns the SPEC of a module and of a subpackage."""
    by_name = {entry.name: entry for entry in registry.list_sources(PACKAGE)}
    assert registry.load_spec(by_name["made_up"]).needs == ()
    assert registry.load_spec(by_name["package_source"]).needs == ()


def test_a_module_without_a_spec_is_refused(unimported):
    """Fail with NoSpecError for a module that exports no SPEC."""
    by_name = {entry.name: entry for entry in registry.list_sources(PACKAGE)}
    with pytest.raises(NoSpecError):
        registry.load_spec(by_name["no_spec"])


def test_a_module_that_cannot_be_imported_raises_its_own_error(unimported):
    """Check that load_spec lets an ImportError out, for the runner to log."""
    by_name = {entry.name: entry for entry in registry.list_sources(PACKAGE)}
    with pytest.raises(ImportError):
        registry.load_spec(by_name["broken_import"])


@pytest.fixture
def messy_package(tmp_path, monkeypatch):
    """Build a made-up sources folder with good and bad names, and return its package name."""
    folder = tmp_path / "messy_sources"
    folder.mkdir()
    (folder / "__init__.py").write_text('"""A made-up folder."""\n', encoding="utf-8")
    for name in ("good", "Capital", "with-dash", "9lives", "_hidden", "both", "café"):
        (folder / f"{name}.py").write_text('"""A made-up module."""\n', encoding="utf-8")
    (folder / "both").mkdir()
    (folder / "both" / "__init__.py").write_text('"""A made-up package."""\n', encoding="utf-8")
    (folder / "no_init").mkdir()
    (folder / "no_init" / "inner.py").write_text('"""A made-up module."""\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return "messy_sources"


def test_only_names_of_lower_case_letters_digits_and_underscores_are_sources(messy_package):
    """Check the name filter, and that a module and a package with one name count once."""
    names = [entry.name for entry in registry.list_sources(messy_package)]
    assert names == ["both", "good"]


def test_the_registry_reports_a_folder_with_no_init_and_a_shared_name(messy_package):
    """Check the lines for a folder Python can't import and a module and package with one name."""
    problems = registry.find_problems(messy_package)
    assert any(line.startswith("no_init: a folder with no __init__.py") for line in problems)
    assert any(line.startswith("both: a module and a package share") for line in problems)
    assert not any("good" in line for line in problems)


def test_reporting_problems_imports_nothing(messy_package):
    """Check that looking for problems leaves the sources unimported."""
    registry.find_problems(messy_package)
    assert not [name for name in sys.modules if name.startswith(messy_package + ".")]
