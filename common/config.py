"""Bonsai settings, read from the repo's .env (see .env.example).

    from common import config
    settings = config.load()     # Config(vault=Path, state=Path, machine="win", ...)
    settings.vault / "0 Inbox" / settings.inbox_name

Real environment variables win over .env, so tests and one-off runs can point Bonsai at a temp
vault with BONSAI_VAULT=... without touching .env. Nothing here runs at import time, and load()
doesn't check the folders exist: callers that need them call settings.require().
"""
from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"
MACHINES = ("win", "mac")
VISIBILITIES = ("private", "creative", "career", "public")
# The visibility a repo's agent sessions get when BONSAI_SPECSTORY_DIRS doesn't say, by the repo
# folder's name in lowercase. It's the empty default, so every repo is private, and
# BONSAI_REPO_VISIBILITY replaces it (Config.repo_visibility, read through repo_visibilities).
REPO_VISIBILITY: dict[str, str] = {}
DEFAULT_GPU_UNTIL = "06:30"
DEFAULT_LATEST_START = "06:00"
DEFAULT_LOCK_MAX_HOURS = 12.0
# The longest look-back parse_days accepts, ten years. A day count near 740000 makes the date math
# in dream/collect.py raise OverflowError, and nothing in the vault is older than this anyway.
MAX_DAYS = 3650
# The weekdays in date.weekday() order, for BONSAI_DREAM_PROPOSE_DAYS (parse_propose_days).
WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


# Every setting a real environment variable can override, so a one-off run can point Bonsai
# somewhere else without touching .env.
ENVIRONMENT_KEYS = (
    "BONSAI_VAULT", "BONSAI_STATE", "BONSAI_MACHINE", "BONSAI_SPECSTORY_DIRS",
    "BONSAI_SPECSTORY_AGENTS", "BONSAI_REPO_VISIBILITY", "BONSAI_CODEX_SESSIONS",
    "BONSAI_NIGHT_DREAM", "BONSAI_NIGHT_GPU_UNTIL", "BONSAI_NIGHT_LATEST_START",
    "BONSAI_LOCK_MAX_HOURS", "BONSAI_CLAUDE_PROJECTS", "BONSAI_CLAUDE_TRANSCRIPT_DROP",
    "BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "BONSAI_SECRET_REPOS", "BONSAI_DREAM_PROPOSE_DAYS",
    "BONSAI_DREAM_CAP_USD", "BONSAI_REHEARSAL_CAP_USD", "BONSAI_DREAM_FIRST_DAYS",
)


class ConfigError(RuntimeError):
    """Say that a setting is missing or has a value Bonsai can't use."""


@dataclass(frozen=True)
class Config:
    """Hold every Bonsai setting, as load() reads them from .env and the environment."""

    vault: Path
    state: Path
    machine: str
    # SpecStory history folders for capture/claude_code.py: ((folder, visibility or None), ...).
    specstory_dirs: tuple = ()
    # Which agents' SpecStory sessions to capture (claude-code, copilot, copilot-cli, codex-cli).
    # An empty tuple means all of them.
    specstory_agents: tuple = ()
    # The entries of BONSAI_SPECSTORY_DIRS and BONSAI_REPO_VISIBILITY that were left out, for
    # capture/__main__.py to print and log.
    visibility_warnings: tuple = ()
    # Codex's session transcripts. None means $CODEX_HOME/sessions or ~/.codex/sessions.
    codex_sessions: Path | None = None
    # ((repo folder name in lowercase, visibility), ...) from BONSAI_REPO_VISIBILITY. An empty tuple
    # means REPO_VISIBILITY.
    repo_visibility: tuple = ()
    # Claude Code's own transcripts (capture/claude_code_transcripts.py). The projects folder: None
    # means $CLAUDE_CONFIG_DIR/projects or ~/.claude/projects. The drop folder is where the Mac's
    # scrubbed transcripts arrive through a synced folder, outside the vault; None means there's
    # none. The source is off until the user turns it on, since a real run writes notes into the
    # vault.
    claude_projects: Path | None = None
    claude_transcript_drop: Path | None = None
    capture_claude_code_transcripts: bool = False
    # More repos whose .env files and .claude/settings.local.json are scrubbed by value from Claude
    # Code transcripts, beside the BONSAI_SPECSTORY_DIRS repos. The Mac's drop job needs these,
    # since the Mac runs no SpecStory capture and a key with no known shape is caught only by value.
    secret_repos: tuple = ()
    # The night run (night/run.py): dream runs only when this is on.
    night_dream: bool = False
    # These two are kept as written in .env and checked by the night only (night/run.py), so a
    # typo there never stops capture. The index waits for a free GPU until night_gpu_until
    # ("HH:MM"), and a night that starts at or after night_latest_start skips dream.
    night_gpu_until: str = DEFAULT_GPU_UNTIL
    night_latest_start: str = DEFAULT_LATEST_START
    # A lock whose holder is still alive but older than this is a hung run: the next taker stops
    # the holder and takes over (common/pidlock.py). A value that isn't a number falls back to the
    # default.
    lock_max_hours: float = DEFAULT_LOCK_MAX_HOURS
    # The weekdays the dream writes a digest on, as written in .env ("sun", "mon,thu"). Empty means
    # every night. Read by parse_propose_days in the dream and the night, so a typo stops nothing.
    dream_propose_days: str = ""
    # The dollar caps and the first run's look-back, as written in .env. The dream reads them with
    # parse_dollars and parse_days, so a typo falls back with a warning line in the night log and
    # never stops capture, which reads the same .env.
    dream_cap_usd: str = ""
    rehearsal_cap_usd: str = ""
    dream_first_days: str = ""

    @property
    def inbox_name(self) -> str:
        """Return this computer's inbox folder under `0 Inbox/`, since each one has one writer."""
        return self.machine

    @property
    def repo_visibilities(self) -> dict[str, str]:
        """Return the visibility for each repo folder name in lowercase, for agent sessions."""
        return dict(self.repo_visibility) if self.repo_visibility else dict(REPO_VISIBILITY)

    def require(self) -> "Config":
        """Raise ConfigError unless the vault folder exists, and create the state folder."""
        if not self.vault.is_dir():
            raise ConfigError(f"BONSAI_VAULT is not a folder: {self.vault}")
        self.state.mkdir(parents=True, exist_ok=True)
        return self


def read_env_file(path: Path) -> dict[str, str]:
    """Read a .env file's KEY=VALUE lines into a dict, skipping # comments and blank lines.

    Quotes around a value and an `export ` in front of a key are dropped, and nothing is expanded.
    A missing file gives an empty dict.
    """
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _hours(value: str) -> float:
    """Read BONSAI_LOCK_MAX_HOURS, giving the default for anything that isn't a positive number.

    That way a typo never stops every command.
    """
    try:
        hours = float(value.strip())
    except ValueError:
        return DEFAULT_LOCK_MAX_HOURS
    return hours if hours > 0 else DEFAULT_LOCK_MAX_HOURS


def _truthy(value: str) -> bool:
    """Return True for 1, true, yes or on, in any case."""
    return value.strip().lower() in {"1", "true", "yes", "on"}


def absolute_only(key: str, raw: str) -> Path:
    """Return a path from the settings file, refusing one that starts with `~` or is relative.

    This is for when the environment doesn't count, as in the gateway. There `~` would be read from
    the calling project's USERPROFILE or HOME, and a relative path from its working folder.
    """
    raw = raw.strip()
    path = Path(raw)
    if raw.startswith("~") or not path.is_absolute():
        raise ConfigError(f"{key} must be an absolute path with no ~ in it (got {raw!r})")
    return path


def optional_path(values: dict[str, str], key: str) -> Path | None:
    """Return the folder a setting names, with `~` expanded, or None when it's unset."""
    raw = values.get(key, "").strip()
    return Path(raw).expanduser() if raw else None


def path_list(values: dict[str, str], key: str) -> tuple:
    """Return the folders a setting names, split on `;` like BONSAI_SPECSTORY_DIRS, `~` expanded."""
    return tuple(Path(part.strip()).expanduser()
                 for part in values.get(key, "").split(";") if part.strip())


def _folder(values: dict[str, str], key: str, environ: bool) -> Path:
    """Return the folder a required setting names, held to absolute_only when environ is False."""
    return Path(values[key]).expanduser() if environ else absolute_only(key, values[key])


def _read_values(env_file: Path | None, environ: bool) -> dict[str, str]:
    """Read .env, then let real environment variables win unless environ is False."""
    values = read_env_file(env_file or ENV_FILE)
    if environ:
        for key in ENVIRONMENT_KEYS:
            if os.environ.get(key):
                values[key] = os.environ[key]
    return values


def _pick_machine(values: dict[str, str]) -> str:
    """Return the machine name, win or mac, guessing from the platform when it's unset."""
    machine = (values.get("BONSAI_MACHINE", "").strip().lower()
               or ("mac" if sys.platform == "darwin" else "win"))
    if machine not in MACHINES:
        raise ConfigError(f"BONSAI_MACHINE must be one of {MACHINES}, got {machine!r}")
    return machine


def _capture_fields(values: dict[str, str]) -> dict:
    """Return the Config fields that the capture sources read, each with its default.

    BONSAI_SPECSTORY_DIRS has no default folder, so capture reads no SpecStory history until .env
    names one.
    """
    dirs, dir_warnings = parse_specstory_dirs(values.get("BONSAI_SPECSTORY_DIRS", "").strip())
    repos, repo_warnings = parse_repo_visibility(values.get("BONSAI_REPO_VISIBILITY", "").strip())
    return dict(
        specstory_dirs=dirs,
        visibility_warnings=dir_warnings + repo_warnings,
        specstory_agents=tuple(agent.strip().lower()
                               for agent in values.get("BONSAI_SPECSTORY_AGENTS", "").split(",")
                               if agent.strip()),
        codex_sessions=(Path(values["BONSAI_CODEX_SESSIONS"]).expanduser()
                        if values.get("BONSAI_CODEX_SESSIONS") else None),
        repo_visibility=repos,
        claude_projects=optional_path(values, "BONSAI_CLAUDE_PROJECTS"),
        claude_transcript_drop=optional_path(values, "BONSAI_CLAUDE_TRANSCRIPT_DROP"),
        capture_claude_code_transcripts=_truthy(
            values.get("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")),
        secret_repos=path_list(values, "BONSAI_SECRET_REPOS"),
    )


def _night_fields(values: dict[str, str]) -> dict:
    """Return the Config fields the night run reads, each one's default filled in."""
    return dict(
        night_dream=_truthy(values.get("BONSAI_NIGHT_DREAM", "0")),
        night_gpu_until=values.get("BONSAI_NIGHT_GPU_UNTIL", "").strip() or DEFAULT_GPU_UNTIL,
        night_latest_start=(values.get("BONSAI_NIGHT_LATEST_START", "").strip()
                            or DEFAULT_LATEST_START),
        lock_max_hours=_hours(values.get("BONSAI_LOCK_MAX_HOURS", "")),
    )


def _dream_fields(values: dict[str, str]) -> dict:
    """Return the Config fields the dream reads, kept as written in .env."""
    return dict(
        dream_propose_days=values.get("BONSAI_DREAM_PROPOSE_DAYS", "").strip(),
        dream_cap_usd=values.get("BONSAI_DREAM_CAP_USD", "").strip(),
        rehearsal_cap_usd=values.get("BONSAI_REHEARSAL_CAP_USD", "").strip(),
        dream_first_days=values.get("BONSAI_DREAM_FIRST_DAYS", "").strip(),
    )


def load(env_file: Path | None = None, environ: bool = True) -> Config:
    """Load the settings from env_file, the repo's .env by default.

    Real environment variables win over the file unless environ is False. The gateway passes
    False, so a project's environment can't repoint it. It raises ConfigError when BONSAI_VAULT or
    BONSAI_STATE is unset, or when a setting has a value no command could use.
    """
    # 1. Read .env, then let real environment variables win unless the caller turned them off.
    values = _read_values(env_file, environ)
    # 2. Stop on a missing folder setting or a value no command could use.
    missing = [name for name in ("BONSAI_VAULT", "BONSAI_STATE") if not values.get(name)]
    if missing:
        raise ConfigError(f"missing {', '.join(missing)}: copy .env.example to .env and fill it in")
    machine = _pick_machine(values)
    # 3. Build the settings, giving every unset one its default.
    return Config(
        vault=_folder(values, "BONSAI_VAULT", environ),
        state=_folder(values, "BONSAI_STATE", environ),
        machine=machine,
        **_capture_fields(values),
        **_night_fields(values),
        **_dream_fields(values),
    )


def parse_propose_days(value: str) -> tuple[frozenset[int] | None, str | None]:
    """Read BONSAI_DREAM_PROPOSE_DAYS into the weekdays the dream proposes on.

    The days come back as date.weekday() numbers, with None for every night, and the second item
    is a problem to log when a word wasn't a weekday. A short name or a full one counts, in any
    case, split on commas or spaces. A bad value means every night, so a typo never stops the
    digest.
    """
    words = [word for word in re.split(r"[\s,]+", value.strip().lower()) if word]
    if not words:
        return None, None
    days = set()
    for word in words:
        matches = [number for number, name in enumerate(WEEKDAY_NAMES) if word in (name, name[:3])]
        if not matches:
            return None, (f"BONSAI_DREAM_PROPOSE_DAYS is {value!r}, and {word!r} isn't a weekday "
                          f"like sun or mon,thu; proposing every night")
        days.update(matches)
    return frozenset(days), None


def parse_dollars(key: str, value: str) -> tuple[float | None, str | None]:
    """Read a dollar cap like BONSAI_DREAM_CAP_USD, as written in .env.

    The amount comes back with None when it's unset, and the second item is a problem to log when
    the value isn't a dollar amount. Infinity, NaN and negative amounts count as problems too: an
    infinite cap stops nothing, and a NaN or negative one stops every call with no line saying why.
    The caller picks the fallback, so a typo never stops the night.
    """
    if not value.strip():
        return None, None
    try:
        amount = float(value.strip())
    except ValueError:
        amount = None
    if amount is None or not math.isfinite(amount) or amount < 0:
        return None, f"{key} is {value!r}, not a dollar amount like 0.50"
    return amount, None


def parse_days(key: str, value: str) -> tuple[int | None, str | None]:
    """Read a count of days like BONSAI_DREAM_FIRST_DAYS, as written in .env.

    The count comes back with None when it's unset, and the second item is a problem to log when
    the value isn't a whole number from 0 to MAX_DAYS. Until 2026-11-25 the dream read it with
    int(), so a typo raised ValueError and the night's dream step failed.
    """
    text = value.strip()
    if not text:
        return None, None
    if not (text.isascii() and text.isdigit()) or int(text) > MAX_DAYS:
        return None, f"{key} is {value!r}, not a whole number of days from 0 to {MAX_DAYS}"
    return int(text), None


def parse_specstory_dirs(value: str) -> tuple[tuple, tuple]:
    """Split BONSAI_SPECSTORY_DIRS into (folder, visibility) pairs and warnings for bad entries.

    `~/novel/.specstory/history=creative;~/work/.specstory/history` gives
    `((Path, "creative"), (Path, None))` and no warnings. Entries are split on `;`, since a Windows
    path has a `:` in it. The `=<visibility>` part is optional, and without it
    capture/claude_code.py takes the repo's visibility from the repo visibility map, or private. An
    entry with an unknown visibility is left out with a warning instead of stopping every command.
    """
    entries, warnings = [], []
    for part in value.split(";"):
        part = part.strip()
        if not part:
            continue
        visibility = None
        if "=" in part:
            part, visibility = (piece.strip() for piece in part.rsplit("=", 1))
            visibility = visibility.lower()
            if visibility not in VISIBILITIES:
                warnings.append(f"BONSAI_SPECSTORY_DIRS: left out {part}: visibility must be "
                                f"one of {', '.join(VISIBILITIES)}, got {visibility!r}")
                continue
        entries.append((Path(part).expanduser(), visibility))
    return tuple(entries), tuple(warnings)


def parse_repo_visibility(value: str) -> tuple[tuple, tuple]:
    """Split BONSAI_REPO_VISIBILITY into (repo name, visibility) pairs and warnings for bad entries.

    `novel=creative;work=career` gives `(("novel", "creative"), ("work", "career"))` and no
    warnings. Repo names are folder names, matched in lowercase. An entry that isn't written as
    `<repo>=<visibility>` with a known visibility is left out with a warning.
    """
    entries, warnings = [], []
    for part in value.split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, visibility = (piece.strip() for piece in part.partition("="))
        visibility = visibility.lower()
        if not name or visibility not in VISIBILITIES:
            allowed = ", ".join(VISIBILITIES)
            warnings.append(f"BONSAI_REPO_VISIBILITY: left out {part!r}: write it as "
                            f"<repo>=<visibility>, with visibility one of {allowed}")
            continue
        entries.append((name.lower(), visibility))
    return tuple(entries), tuple(warnings)
