"""One lock file reached through two spellings of its folder is still one lock (common/pidlock.py).

The second spelling is a junction on Windows and a symlink elsewhere, plus a Windows 8.3 short
name where the drive makes them. Temp folders only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from common import pidlock
from index import procs


def link_folder(target: Path, link: Path) -> None:
    """Make `link` a second name for the folder `target`, without needing admin rights."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def short_name(path: Path) -> Path | None:
    """Return the Windows 8.3 spelling of a path, or None when the drive doesn't make one."""
    import ctypes
    buffer = ctypes.create_unicode_buffer(1024)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer)):
        return None
    short = Path(buffer.value)
    return None if str(short).lower() == str(path).lower() else short


def test_a_second_spelling_of_a_held_lock_is_refused(tmp_path):
    """Check a second spelling of a held lock's folder is refused."""
    real = tmp_path / "state"
    real.mkdir()
    link = tmp_path / "another name for state"
    link_folder(real, link)
    lines = []
    with pidlock.pid_lock(real / "x.lock") as first:
        with pidlock.pid_lock(link / "x.lock", log=lines.append) as second:
            assert first and not second
        pid, token = procs.identify_this_process()
        assert pidlock.read(real / "x.lock") == {"pid": pid, "token": token}
    assert not any("taking it back" in line for line in lines)
    assert not (real / "x.lock").exists()


def test_the_second_spelling_takes_the_lock_once_the_first_lets_go(tmp_path):
    """Check the second spelling takes the lock once the first lets go."""
    real = tmp_path / "state"
    real.mkdir()
    link = tmp_path / "another name for state"
    link_folder(real, link)
    with pidlock.pid_lock(real / "x.lock") as first:
        assert first
    with pidlock.pid_lock(link / "x.lock") as second:
        assert second
        with pidlock.pid_lock(real / "x.lock") as third:
            assert not third


@pytest.mark.skipif(sys.platform != "win32", reason="8.3 short names are a Windows thing")
def test_a_short_name_of_a_held_lock_is_refused(tmp_path):
    """Check the 8.3 short name of a held lock's folder is refused."""
    real = tmp_path / "a long folder name for the state"
    real.mkdir()
    short = short_name(real)
    if short is None:
        pytest.skip("this drive makes no 8.3 short names")
    with pidlock.pid_lock(real / "x.lock") as first:
        with pidlock.pid_lock(short / "x.lock") as second:
            assert first and not second
    assert not (real / "x.lock").exists()
