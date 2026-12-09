"""Find the sources under ingest/sources/ without importing them, and load one when it's wanted.

A source's name is its module's name, in lower-case letters, digits and underscores from a letter,
and its switch is worked out from that name (BONSAI_INGEST_GAMES for games), so a source never
repeats either one. Listing reads only the folder, because a source that needs a package the PC
doesn't have yet must not be able to stop the ones next to it.
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from dataclasses import dataclass
from pathlib import Path

from ingest.settings import make_switch_name
from ingest.spec import SourceSpec, is_source_name

SOURCES_PACKAGE = "ingest.sources"


class NoSpecError(Exception):
    """Say a source module exports no SPEC of the right kind."""


@dataclass(frozen=True)
class SourceEntry:
    """Name one source: its module name, its full module path and the switch that turns it on."""

    name: str
    module: str
    switch: str


def find_folders(package: str) -> list[str]:
    """Return the folders a package's modules sit in, without importing the package itself."""
    found_spec = importlib.util.find_spec(package)
    return list(found_spec.submodule_search_locations or []) if found_spec else []


def list_sources(package: str | None = None) -> list[SourceEntry]:
    """Return every source module or subpackage in a package, by name, without importing any.

    Only a name of lower-case letters, digits and underscores, from a letter, is a source, and a
    module and a package with one name count once. The package is a parameter so tests can list a
    made-up one, and it's looked up when called, so a test can also repoint the default.
    """
    package = package or SOURCES_PACKAGE
    names = {info.name for info in pkgutil.iter_modules(find_folders(package))}
    return [SourceEntry(name, f"{package}.{name}", make_switch_name(name))
            for name in sorted(names) if is_source_name(name)]


def describe_problem(folder: Path, entry: Path) -> str:
    """Return what's wrong with one entry of the sources folder, or an empty string when nothing."""
    if entry.is_dir() and not entry.name.startswith(("_", ".")):
        if not (entry / "__init__.py").exists():
            return f"{entry.name}: a folder with no __init__.py, so it's left out"
    elif entry.suffix == ".py" and (folder / entry.stem).is_dir():
        return f"{entry.stem}: a module and a package share this name"
    return ""


def find_problems(package: str | None = None) -> list[str]:
    """Return a line for each thing in the sources folder that the registry has to leave out.

    That's a folder with no __init__.py, which Python can't import as a package, and a module and
    a package with the same name. It reads the folder and imports nothing.
    """
    folders = map(Path, find_folders(package or SOURCES_PACKAGE))
    found = [describe_problem(folder, entry) for folder in folders
             for entry in sorted(folder.iterdir())]
    return [line for line in found if line]


def load_spec(entry: SourceEntry) -> SourceSpec:
    """Import a source's module and return its SPEC, raising NoSpecError when it has none."""
    module = importlib.import_module(entry.module)
    source_spec = getattr(module, "SPEC", None)
    if not isinstance(source_spec, SourceSpec):
        raise NoSpecError(entry.name)
    return source_spec
