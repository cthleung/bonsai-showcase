"""Read where the store lives, which sources are switched on and which accounts are the user's.

Everything sits under the store folder, BONSAI_STORE (default BONSAI_STATE/store):

    store.sqlite              the store (ingest/catalog.py)
    ingest.lock               the runner's own lock
    accounts.json             the user's accounts, devices and file roots
    imports/<source>/         where the user drops an export zip
    snapshots/<source>/       dated copies of an original that would otherwise disappear

Each source has a switch, BONSAI_INGEST_<NAME> (BONSAI_INGEST_GAMES for ingest/sources/games.py),
and it's off unless the environment or the repo .env says 1. Account names, addresses and ids stay
out of .env, because the key scrub redacts any long .env value everywhere it appears, so they go
in accounts.json, which names each account and the handles that are the user's, source by
source:

    {"personal": {"handles": {"mail": ["me@example.test"]}}, "my-phone": {"handles": {}}}

The first handle in a source's list is the one written as `author` when the source marks an item as
the user's without naming them. A handle gets its stored form when the file is read: an address is
lower case with its domain in IDNA form, a number starting with `+` is read by the `phonenumbers`
package and stored in E.164 (`+` and digits), and every other value (a profile folder's name, a
username) stays as written. A phone number in the file is written with a `+`: a value that starts
with a plus sign of either width or with `tel:` is read as a number or refused, and never becomes a
name, and a number with no `+` has no calling code to be read with, so it is refused. A run of
digits alone is a name, even with `00` in front, since some services use a number as an account id.
A value that can't be stored is an error that names the account and the source and never the value.
A computer without the package leaves the phone numbers out of the handles and carries on, and the
run says how many were left out and how to install it (IngestSettings.make_left_out_line). An
account's name is lower-case letters, digits and hyphens, and a key the file doesn't know is an
error that names it. A file that isn't there gives no accounts and sets `has_accounts_file` to
False, which an empty file doesn't. Nothing is added to common/config.py, so a new setting never
closes the dream's rehearsal gate.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from common import config
from ingest.forms import (PHONE_PACKAGE, clean_handle_text, has_phone_package, is_phone_value,
                          make_install_commands)
from ingest.spec import is_source_name

SWITCH_PREFIX = "BONSAI_INGEST_"
STORE_KEY = "BONSAI_STORE"
SWITCH_ON = "1"
STORE_FOLDER = "store"
DATABASE_NAME = "store.sqlite"
LOCK_NAME = "ingest.lock"
ACCOUNTS_NAME = "accounts.json"
BAD_ACCOUNTS = (f"{ACCOUNTS_NAME} must map each account name to an object whose `handles` maps "
                "a source's name to a list of handles")
ACCOUNT_NAME = re.compile(r"[a-z0-9-]+")


@dataclass(frozen=True)
class Account:
    """Name one of the user's accounts, devices or file roots and the handles on it."""

    name: str
    handles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    phones_left_out: int = 0


@dataclass(frozen=True)
class IngestSettings:
    """Hold the store's folder, the switches that are on and the user's accounts, from load().

    `has_accounts_file` says whether accounts.json was there. A file that's missing says nothing
    about whose handles are whose, while an empty file says that none of them are the user's.
    """

    vault: Path
    state: Path
    store_dir: Path
    switches_on: frozenset[str] = frozenset()
    accounts: tuple[Account, ...] = ()
    has_accounts_file: bool = True

    @property
    def db_path(self) -> Path:
        """Return the path of the store's SQLite file."""
        return self.store_dir / DATABASE_NAME

    @property
    def lock_path(self) -> Path:
        """Return the path of the runner's lock file."""
        return self.store_dir / LOCK_NAME

    def imports_dir(self, source: str) -> Path:
        """Return the folder where the user drops a source's export zip."""
        return self.store_dir / "imports" / source

    def snapshots_dir(self, source: str) -> Path:
        """Return the folder that keeps a source's dated copies of an original."""
        return self.store_dir / "snapshots" / source

    @property
    def phones_left_out(self) -> int:
        """Return how many phone numbers in accounts.json were left out for want of the package."""
        return sum(account.phones_left_out for account in self.accounts)

    def make_left_out_line(self) -> str:
        """Return the one line that says phone numbers were left out, or '' when none were.

        The line has the count and the install commands and none of the numbers, the accounts or
        the sources, and it says what to run by hand because nothing installs packages after a
        pull.
        """
        count = self.phones_left_out
        if not count:
            return ""
        noun = "phone number" if count == 1 else "phone numbers"
        return (f"ingest: WARNING, {count} {noun} in {ACCOUNTS_NAME} left out, because the "
                f"{PHONE_PACKAGE} package isn't installed here. Nothing installs packages after "
                f"a pull, so run both of these by hand: {make_install_commands()}")

    def is_on(self, source: str) -> bool:
        """Say whether the source's switch is on."""
        return make_switch_name(source) in self.switches_on

    def handles_of(self, account_name: str, source: str) -> tuple[str, ...]:
        """Return the user's handles on one account for one source, the first being the author.

        An account or a source the file doesn't have gives none.
        """
        found = [account for account in self.accounts if account.name == account_name]
        return found[0].handles.get(source, ()) if found else ()


def make_switch_name(source: str) -> str:
    """Return the setting that switches a source on, such as BONSAI_INGEST_GAMES for games."""
    return SWITCH_PREFIX + source.upper()


def read_switches(values: dict[str, str]) -> frozenset[str]:
    """Return the names of the switches that say 1, out of every setting given."""
    return frozenset(key for key, value in values.items()
                     if key.startswith(SWITCH_PREFIX) and value.strip() == SWITCH_ON)


def make_handles(account: str, entry: object) -> dict[str, tuple[str, ...]]:
    """Return one account's handles by source name, or raise ConfigError when the shape is wrong.

    A key other than `handles` is an error that names it, so a typo can't leave an account bare.
    """
    if not isinstance(entry, dict):
        raise config.ConfigError(BAD_ACCOUNTS)
    unknown = sorted(set(entry) - {"handles"})
    if unknown:
        raise config.ConfigError(f"{ACCOUNTS_NAME} has a key it doesn't know: {unknown[0]}")
    by_source = entry.get("handles", {})
    if not isinstance(by_source, dict):
        raise config.ConfigError(BAD_ACCOUNTS)
    return {source: read_handle_list(account, source, handles)
            for source, handles in by_source.items()}


def read_handle_list(account: str, source: str, handles: object) -> tuple[str, ...]:
    """Return a source's handle list with each value in the form a source stores it.

    An address is lower-cased with its domain in IDNA form, and a `+` phone number goes through the
    same function a source's numbers do, so the user's own mail and numbers match what a source
    stores. Every other value, such as a profile folder's name or a username, stays as written. A
    value that can't be stored raises a ConfigError that names the account and the source and never
    the value. A phone number is left out when the phonenumbers package isn't installed, so a
    missing package stops nothing that doesn't need it (see count_left_out_phones).
    """
    if not is_source_name(source) or not isinstance(handles, list):
        raise config.ConfigError(BAD_ACCOUNTS)
    if not all(isinstance(each, str) and each.strip() for each in handles):
        raise config.ConfigError(BAD_ACCOUNTS)
    package_missing = not has_phone_package()
    cleaned = [clean_handle_text(each) for each in handles
               if not (package_missing and is_phone_value(each))]
    if not all(cleaned):
        raise config.ConfigError(
            f"{ACCOUNTS_NAME}: a handle of the account {account}, source {source}, isn't an "
            f"address, a possible number starting with + and its calling code, or a plain name")
    return tuple(cleaned)


def make_account(name: str, entry: object) -> Account:
    """Return the Account that one entry of accounts.json describes, or raise ConfigError."""
    if not ACCOUNT_NAME.fullmatch(name):
        raise config.ConfigError(f"{ACCOUNTS_NAME}: an account's name is lower-case letters, "
                                 f"digits and hyphens")
    handles = make_handles(name, entry)
    return Account(name, handles, count_left_out_phones(entry))


def count_left_out_phones(entry: dict) -> int:
    """Return how many of an account's handles are phone numbers left out for want of the package.

    Without the phonenumbers package a number can't be given its stored form, and storing it as
    written would make it a name that never matches, so it is left out of the account's handles
    while the load goes on and the run says once how many were left out and how to install it.
    The entry has already passed make_handles, so its shape is known.
    """
    if has_phone_package():
        return 0
    return sum(is_phone_value(each) for handles in entry.get("handles", {}).values()
               for each in handles)


def read_accounts(path: Path) -> tuple[Account, ...]:
    """Return the accounts in accounts.json, none when the file isn't there.

    A file that can't be read says so in fixed words, since its text holds addresses.
    """
    if not path.exists():
        return ()
    try:
        accounts_by_name = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise config.ConfigError(f"{ACCOUNTS_NAME} can't be read as JSON") from error
    if not isinstance(accounts_by_name, dict):
        raise config.ConfigError(BAD_ACCOUNTS)
    return tuple(make_account(name, entry) for name, entry in accounts_by_name.items())


def load(env_file: Path | None = None, environ: bool = True) -> IngestSettings:
    """Load the ingest settings from env_file, the repo .env when none is given.

    Real environment variables win over the file unless `environ=False`.
    """
    base = config.load(env_file, environ=environ)
    values = config.read_env_file(env_file or config.ENV_FILE)
    if environ:
        values.update({key: text for key, text in os.environ.items() if key.startswith("BONSAI_")})
    raw_store = values.get(STORE_KEY, "").strip()
    store_dir = Path(raw_store).expanduser() if raw_store else base.state / STORE_FOLDER
    accounts_path = store_dir / ACCOUNTS_NAME
    # The file is looked for once before the read and counted as there only when it's still there
    # after a read that found nothing, so a file a sync tool swaps partway never reads as "empty".
    was_there = accounts_path.exists()
    accounts = read_accounts(accounts_path)
    return IngestSettings(
        vault=base.vault,
        state=base.state,
        store_dir=store_dir,
        switches_on=read_switches(values),
        accounts=accounts,
        has_accounts_file=was_there and (bool(accounts) or accounts_path.exists()),
    )
