"""Compare a run's prompts, files and logs with a saved copy, for the dream's pinning tests.

The saved copies sit in tests/dream/golden/. A prompt that changes by one character gets a new
cache key and pays for every cached model call again, so these tests spell the whole text out
instead of hashing it, and a failure on another system shows a readable diff.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

GOLDEN_FOLDER = Path(__file__).parent / "golden"
_PATH_TAIL = re.compile(r"<tmp>[^\s`'\",;)\]]*")
_CACHE_WHEN = re.compile(r"on \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def normalize(text: str, tmp_path: Path) -> str:
    """Replace the temporary folder in a text with <tmp>, with forward slashes after it."""
    for spelling in (str(tmp_path), tmp_path.as_posix()):
        text = text.replace(spelling, "<tmp>")
    text = _PATH_TAIL.sub(lambda match: match.group(0).replace("\\", "/"), text)
    return _CACHE_WHEN.sub("on <when>", text)


def normalize_all(value, tmp_path: Path):
    """Return a copy of a JSON-like value with every string run through normalize."""
    if isinstance(value, str):
        return normalize(value, tmp_path)
    if isinstance(value, list):
        return [normalize_all(item, tmp_path) for item in value]
    if isinstance(value, dict):
        return {normalize(str(key), tmp_path): normalize_all(item, tmp_path)
                for key, item in value.items()}
    return value


def read_files(folder: Path, tmp_path: Path) -> dict[str, str]:
    """Return every file under a folder as {relative path: normalized text}, in path order."""
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = normalize(
                path.read_text(encoding="utf-8"), tmp_path)
    return files


def check_golden(name: str, actual: dict) -> None:
    """Fail unless `actual` equals tests/dream/golden/<name>.json, key order included.

    A missing file is written and the test fails, so a lost file never passes silently.
    """
    path = GOLDEN_FOLDER / f"{name}.json"
    text = json.dumps(actual, indent=1, ensure_ascii=False) + "\n"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        raise AssertionError(f"{path.name} didn't exist, so it was written; run the test again")
    saved = json.loads(path.read_text(encoding="utf-8"))
    now = json.loads(text)
    assert now == saved
    assert json.dumps(now) == json.dumps(saved), "same values, but a stored key moved"
