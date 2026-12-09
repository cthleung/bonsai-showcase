"""Redact keys and tokens from text before it reaches the vault or a log.

    from common.scrub import scrub_text
    clean = scrub_text(text)                 # redacts known shapes + the secret values in .env
    clean, hits = scrub(text, load_secrets())  # hits = {"OPENAI_KEY": 2, ...}, never the values

Two ways a key gets caught:
  1. By value: every secret-looking value in .env (16+ characters, no spaces, not a path or URL
     of ours) is replaced wherever it turns up.
  2. By shape: Anthropic, OpenAI, Tavily, Hugging Face, TinyFish, Modal, Discord webhooks and bot
     tokens, Exa, GitHub tokens, JWTs and JWEs, AWS access keys and Google API keys.

Each hit becomes [REDACTED:NAME]. common.notes.write_note calls this on every note by default.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from common.config import ENV_FILE, REPO, read_env_file

SECRET_FILES = [ENV_FILE, REPO / ".claude" / "settings.local.json"]
# Config values that are long and space-free but not secrets.
SKIP_NAMES = {"BONSAI_VAULT", "BONSAI_STATE", "BONSAI_MACHINE",
              "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS", "CLAUDE_CLI",
              "BONSAI_SPECSTORY_DIRS", "BONSAI_CODEX_SESSIONS",
              "BONSAI_CLAUDE_PROJECTS", "BONSAI_CLAUDE_TRANSCRIPT_DROP", "BONSAI_SECRET_REPOS"}

# A Discord user id (17 to 20 digits) in base64 with the padding dropped. Every three digits become
# four characters from these sets, and a tail of one or two digits becomes two or three.
DIGITS_BASE64 = r"[MNO][DTjz][AEIMQUYcgk][w-z0-5]"
DISCORD_USER_ID_BASE64 = (rf"(?<![A-Za-z0-9_-])(?:{DIGITS_BASE64}){{5,6}}"
                          r"(?:[MNO][DTjz][AEIMQUYcgk]|[MNO][AQgw])?")

SHAPES = [
    ("MODAL_TOKEN_ID", re.compile(r"\bak-[A-Za-z0-9]{20,}\b")),
    ("MODAL_TOKEN_SECRET", re.compile(r"\bas-[A-Za-z0-9]{20,}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("TINYFISH_API_KEY", re.compile(r"\b(?:sk-tinyfish-|tf_)[A-Za-z0-9_-]{16,}")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?!ant-|tinyfish-)[A-Za-z0-9_-]{20,}")),
    ("TAVILY_API_KEY", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}")),
    ("DISCORD_WEBHOOK_URL", re.compile(r"https://(?:ptb\.|canary\.)?discord(?:app)?\.com"
                                       r"/api/webhooks/\d+/[A-Za-z0-9_-]+")),
    # A Discord bot token: the bot's user id in base64, a timestamp and an HMAC, joined by dots. The
    # first part has to be digits in base64, so a dotted code name with a six-letter middle, like
    # "NotificationServiceProvider.events.NotificationReceivedEventHandler", isn't taken for one.
    ("DISCORD_BOT_TOKEN", re.compile(DISCORD_USER_ID_BASE64 + r"\.[A-Za-z0-9_-]{6}"
                                     r"\.[A-Za-z0-9_-]{27,40}(?![A-Za-z0-9_-])")),
    # Agent sessions (capture/claude_code.py, capture/codex.py) quote command output and config,
    # so these shapes turn up there: GitHub tokens, JWTs (bearer and id tokens), and AWS and
    # Google API keys.
    ("GITHUB_TOKEN", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    # A JWE is an encrypted token in five parts, the key part often empty. ChatGPT's session
    # cookie is one.
    ("JWE", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]{8,}"
                       r"\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{8,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("EXA_API_KEY", re.compile(r"(?i)(exa[_ -]?api[_ -]?key\W{0,5})"
                               r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")),
]


def _looks_secret(name: str, value: object) -> bool:
    """Return True when a value looks like a key: a string of 16 or more characters.

    A value with a space, a slash or a backslash in it is config, never a key, and so is any
    name in SKIP_NAMES.
    """
    if name in SKIP_NAMES or not isinstance(value, str):
        return False
    # Paths (D:/..., C:\...) and URLs are config, not keys. Webhook URLs are caught by shape.
    if len(value) < 16 or " " in value or "/" in value or "\\" in value:
        return False
    return True


def load_secrets(files: list[Path] | None = None) -> dict[str, str]:
    """Return {value: NAME} for every secret-looking value in .env and .claude/settings.local.json.

    Pass files to read other files instead.
    """
    found: dict[str, str] = {}
    for path in files if files is not None else SECRET_FILES:
        if not path.exists():
            continue
        if path.suffix == ".json":
            try:
                items = json.loads(path.read_text(encoding="utf-8-sig")).get("env", {}).items()
            except (ValueError, AttributeError):
                items = []
        else:
            items = read_env_file(path).items()
        for name, value in items:
            if _looks_secret(name, value):
                found[value] = name
    return found


@lru_cache(maxsize=1)
def _default_secrets() -> tuple[tuple[str, str], ...]:
    """Return the repo's secrets as (value, NAME) pairs, loaded once per process."""
    return tuple(load_secrets().items())


def scrub(text: str, secrets: dict[str, str] | None = None) -> tuple[str, dict[str, int]]:
    """Redact every secret value and every key shape in text.

    It returns the clean text and {NAME: count}, never the values. With secrets None it loads them
    from the repo's config files, once per process.
    """
    if secrets is None:
        secrets = dict(_default_secrets())
    hits: dict[str, int] = {}
    for value, name in sorted(secrets.items(), key=lambda pair: -len(pair[0])):
        if value in text:
            hits[name] = hits.get(name, 0) + text.count(value)
            text = text.replace(value, f"[REDACTED:{name}]")
    for name, pattern in SHAPES:
        def redact(match: re.Match, name: str = name) -> str:
            """Count one hit and return the redaction, keeping any label the shape captured."""
            hits[name] = hits.get(name, 0) + 1
            return ((match.group(1) if match.lastindex and match.lastindex >= 2 else "")
                    + f"[REDACTED:{name}]")
        text = pattern.sub(redact, text)
    return text, hits


def scrub_text(text: str, secrets: dict[str, str] | None = None) -> str:
    """Return text with every key redacted, like scrub() without the counts."""
    return scrub(text, secrets)[0]


def scrub_obj(obj, secrets: dict[str, str] | None = None):
    """Scrub every string, dict keys included, inside JSON-like data made of dicts and lists.

    JSON dumps (raw chats, agent transcripts, dream state) and note frontmatter go through this.
    Keys get scrubbed too, because a secret used as a JSON key used to pass straight through to
    the dump.
    """
    return _scrub_value(obj, secrets, {})


def _scrub_value(obj, secrets: dict[str, str] | None, scrubbed_keys: dict[str, str]):
    """Scrub obj the way scrub_obj does, reusing what each key scrubbed to earlier in the call.

    Raw chat dumps repeat the same few key names thousands of times, so each distinct key goes
    through scrub_text once per call and every later copy reuses the answer.
    """
    if isinstance(obj, str):
        return scrub_text(obj, secrets)
    if isinstance(obj, dict):
        return _scrub_dict(obj, secrets, scrubbed_keys)
    if isinstance(obj, list):
        return [_scrub_value(item, secrets, scrubbed_keys) for item in obj]
    return obj


def _scrub_dict(obj: dict, secrets: dict[str, str] | None, scrubbed_keys: dict[str, str]) -> dict:
    """Scrub a dict's string keys and its values, keeping every entry when two keys scrub the same.

    A key the scrub leaves alone keeps its name, since frontmatter keys are stored names. A key the
    scrub changed gets " (2)", " (3)" and so on when its new name is already taken, in the dict's
    order, so no value is dropped and scrubbing the result again changes nothing.
    """
    # 1. Scrub every key first, then give each one its final name.
    new_names = number_cleaned_keys({key: _scrub_key(key, secrets, scrubbed_keys) for key in obj})
    # 2. Scrub the values under the final names.
    cleaned = {}
    for key, value in obj.items():
        cleaned[new_names[key]] = _scrub_value(value, secrets, scrubbed_keys)
    return cleaned


def number_cleaned_keys(cleaned_names: dict) -> dict:
    """Return {old key: final key}, numbering a changed key whose new name is already taken.

    The argument maps each old key to what cleaning made of it. A key that cleaning left alone
    keeps its name, so the keys cleaning changed claim their names after it, in the dict's order.
    capture/sessionnote.py's clean_obj uses this too, so every scrub names keys the same way.
    """
    taken = {name for key, name in cleaned_names.items() if name == key}
    last_numbers: dict[str, int] = {}
    final_names = {}
    for key, name in cleaned_names.items():
        if name != key:
            name = _number_if_taken(name, taken, last_numbers)
            taken.add(name)
        final_names[key] = name
    return final_names


def _scrub_key(key, secrets: dict[str, str] | None, scrubbed_keys: dict[str, str]):
    """Return a string key scrubbed like any other text, and any other key as it is."""
    if not isinstance(key, str):
        return key
    if key not in scrubbed_keys:
        scrubbed_keys[key] = scrub_text(key, secrets)
    return scrubbed_keys[key]


def _number_if_taken(name: str, taken: set, last_numbers: dict[str, int]) -> str:
    """Return name, or name with " (2)", " (3)" and so on added when that name is already taken.

    The last number handed out for each name is remembered, so a dict where thousands of keys
    scrub to the same name doesn't count up from 2 again for every one of them.
    """
    if name not in taken:
        return name
    number = last_numbers.get(name, 1)
    candidate = name
    while candidate in taken:
        number += 1
        candidate = f"{name} ({number})"
    last_numbers[name] = number
    return candidate
