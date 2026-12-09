"""Work out where Chrome keeps its profiles and which of them are the user's, opening none of them.

Chrome's user data folder is `%LOCALAPPDATA%\\Google\\Chrome\\User Data` on Windows and
`~/Library/Application Support/Google/Chrome` on the Mac. Each profile is a folder inside it
(`Default`, `Profile 1`) with a `History` file. Only `find_user_data_dir` knows where the folder
is, and only `pull` calls it, so every other function takes the folder as a parameter and a test
can point it anywhere.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

WINDOWS = "win32"
MAC = "darwin"
HISTORY_NAME = "History"
# The files Chrome keeps beside History: a rollback journal, a write-ahead log and its shared file.
SIDE_SUFFIXES = ("-journal", "-wal", "-shm")
# Anything that isn't one of these becomes a hyphen in an account's name.
NOT_ACCOUNT_CHARACTER = "[^a-z0-9-]"
# A handle holding one of these could climb out of the user data folder, name a drive or end a path
# early (the null character).
NOT_FOLDER_CHARACTERS = "/\\:\0"


def find_user_data_dir(environ: Mapping[str, str], platform: str) -> Path | None:
    """Return Chrome's user data folder for a platform, or None when it can't be worked out.

    The environment and the platform name come in as arguments, so a test can give it made-up
    ones. A platform other than Windows and the Mac, and an environment without the variable
    that names the folder's parent, both give None.
    """
    if platform == WINDOWS:
        local_app_data = environ.get("LOCALAPPDATA", "")
        return Path(local_app_data, "Google", "Chrome", "User Data") if local_app_data else None
    if platform == MAC:
        home = environ.get("HOME", "")
        return Path(home, "Library", "Application Support", "Google", "Chrome") if home else None
    return None


def make_account_name(host_name: str) -> str:
    """Return the account name for this computer: its host name up to the first dot, in lower case.

    Every character that isn't a letter or digit from a to z, or a hyphen, becomes a hyphen, so
    the name is always one `accounts.json` accepts. A Mac that is `Name.local` on one network
    and `Name` on another keeps one account because the dot and what follows it are dropped.
    """
    return re.sub(NOT_ACCOUNT_CHARACTER, "-", host_name.split(".")[0].lower())


def is_plain_name(handle: str) -> bool:
    """Say whether a handle is a bare folder name, with no separator, drive or `..` in it."""
    if handle in ("", ".", ".."):
        return False
    return not any(character in handle for character in NOT_FOLDER_CHARACTERS)


def find_profile_folder(user_data_dir: Path, handle: str) -> Path | None:
    """Return the profile folder a handle names, or None when it isn't a real direct child.

    The handle has to be a bare name that a listing of the user data folder returns, letter for
    letter, because a disk that ignores capitals would let `default` through for `Default`. The
    folder it resolves to has to carry that name, sit directly inside the user data folder and
    hold History and its side files itself. A link that leads elsewhere, or a name that Windows
    quietly turns into another folder, is refused.
    """
    if not is_plain_name(handle) or handle not in list_entry_names(user_data_dir):
        return None
    resolved = (user_data_dir / handle).resolve()
    if resolved.name != handle or resolved.parent != user_data_dir.resolve():
        return None
    names = make_history_file_names()
    if not resolved.is_dir() or any(leads_elsewhere(resolved, name) for name in names):
        return None
    return resolved


def list_entry_names(user_data_dir: Path) -> list[str]:
    """Return the name of everything inside the user data folder, as the disk spells each one."""
    return [entry.name for entry in user_data_dir.iterdir()]


def make_history_file_names() -> list[str]:
    """Return the names of History and of the side files Chrome can keep beside it."""
    return [HISTORY_NAME] + [HISTORY_NAME + suffix for suffix in SIDE_SUFFIXES]


def leads_elsewhere(profile: Path, name: str) -> bool:
    """Say whether a file in a profile folder is a link that ends up outside that folder."""
    return (profile / name).resolve().parent != profile


def list_history_folders(user_data_dir: Path) -> list[str]:
    """Return the names of the folders inside the user data folder that hold a History file."""
    return sorted(entry.name for entry in user_data_dir.iterdir()
                  if (entry / HISTORY_NAME).is_file())
