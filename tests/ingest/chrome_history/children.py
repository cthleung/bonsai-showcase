"""Start the other processes the tests need: a writer that holds the lock, and a crash."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Takes the exclusive lock the way Chrome does (a first write whose lock is never given back), then
# keeps a second, uncommitted write open until stdin ends.
HOLDER = (
    "import sqlite3, sys\n"
    "connection = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "connection.execute('PRAGMA locking_mode=EXCLUSIVE')\n"
    "connection.execute('UPDATE urls SET title = title WHERE id = 1')\n"
    "connection.execute('BEGIN IMMEDIATE')\n"
    "connection.execute(\"INSERT INTO urls (url, title) VALUES ('uncommitted', 'uncommitted')\")\n"
    "print('ready', flush=True)\n"
    "for line in sys.stdin:\n"
    "    if line.strip() == 'commit':\n"
    "        connection.execute(\"UPDATE urls SET title = 'changed' WHERE id = 1\")\n"
    "        connection.execute('COMMIT')\n"
    "        print('committed', flush=True)\n"
)

# Starts a write that is big enough to spill into the database file, then dies without committing.
CRASH = (
    "import os, sqlite3, sys\n"
    "connection = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "connection.execute('PRAGMA cache_size=5')\n"
    "connection.execute('BEGIN')\n"
    "connection.execute('UPDATE urls SET title = title || hex(randomblob(2000))')\n"
    "os._exit(0)\n"
)


# Renames the file given, renames it back and then deletes it, and says how each step went, which
# is what Chrome may do to History while it is being copied.
RENAME_AND_DELETE = (
    "import os, sys\n"
    "path = sys.argv[1]\n"
    "steps = [('rename', lambda: os.rename(path, path + '.moved')),\n"
    "         ('rename back', lambda: os.rename(path + '.moved', path)),\n"
    "         ('delete', lambda: os.remove(path))]\n"
    "for name, step in steps:\n"
    "    try:\n"
    "        step()\n"
    "        print(name, 'worked')\n"
    "    except OSError as error:\n"
    "        print(name, 'failed', getattr(error, 'winerror', error.errno))\n"
)


def start_holder(database: Path) -> subprocess.Popen:
    """Start a process that holds the made-up database's exclusive lock, and wait until it does."""
    child = subprocess.Popen([sys.executable, "-c", HOLDER, str(database)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "ready"
    return child


def ask_holder_to_commit(child: subprocess.Popen) -> None:
    """Tell the holder to change a row and commit, and wait until it has."""
    child.stdin.write("commit\n")
    child.stdin.flush()
    assert child.stdout.readline().strip() == "committed"


def stop_holder(child: subprocess.Popen) -> None:
    """End the holder by closing its stdin, so Windows can clean up the folder it was using."""
    child.stdin.close()
    child.stdout.close()
    child.wait(timeout=30)


def crash_during_write(database: Path) -> None:
    """Run a write that dies before it commits, which leaves a hot journal beside the database."""
    done = subprocess.run([sys.executable, "-c", CRASH, str(database)], timeout=60, check=False)
    assert done.returncode == 0


def rename_and_delete_in_another_process(path: Path) -> list[str]:
    """Rename a file, rename it back and delete it from a second process, and say what it said."""
    done = subprocess.run([sys.executable, "-c", RENAME_AND_DELETE, str(path)],
                          capture_output=True, text=True, timeout=60, check=False)
    return done.stdout.strip().splitlines()
