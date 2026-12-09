"""Test common/: config, scrub and notes.

All values are made up. Fake keys are built at run time so no key-shaped string sits in git.
"""
import os
from pathlib import Path

import pytest

from common import config, notes, scrub

FAKE = "x9Q2" * 8   # 32 characters, key-like


# --- config ---------------------------------------------------------------------------------

def write_env(tmp_path, text):
    """Write an .env file with this text, and return its path."""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_reads_env_file(tmp_path, monkeypatch):
    """Check config.load reads every setting from the .env file, and normalizes the machine name."""
    for name in ("BONSAI_VAULT", "BONSAI_STATE", "BONSAI_MACHINE"):
        monkeypatch.delenv(name, raising=False)
    env = write_env(tmp_path, '# comment\nBONSAI_VAULT="D:/Synced Files/Some One/My Vault"\n'
                              "BONSAI_STATE=/home/someone/bonsai-state\nBONSAI_MACHINE=WIN\n")
    settings = config.load(env)
    assert settings.vault == Path("D:/Synced Files/Some One/My Vault")
    assert settings.state == Path("/home/someone/bonsai-state")
    assert settings.machine == "win" and settings.inbox_name == "win"


def test_config_environment_wins(tmp_path, monkeypatch):
    """Check a setting in the environment wins over the same one in the .env file."""
    env = write_env(tmp_path, "BONSAI_VAULT=/a\nBONSAI_STATE=/b\nBONSAI_MACHINE=win\n")
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path / "vault"))
    monkeypatch.setenv("BONSAI_MACHINE", "mac")
    settings = config.load(env)
    assert settings.vault == tmp_path / "vault" and settings.machine == "mac"


def test_config_errors(tmp_path, monkeypatch):
    """Check a missing folder and an unknown machine both raise a ConfigError."""
    for name in ("BONSAI_VAULT", "BONSAI_STATE", "BONSAI_MACHINE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(config.ConfigError):
        config.load(write_env(tmp_path, "BONSAI_STATE=/b\n"))
    with pytest.raises(config.ConfigError):
        config.load(write_env(tmp_path, "BONSAI_VAULT=/a\nBONSAI_STATE=/b\nBONSAI_MACHINE=linux\n"))


def test_config_require(tmp_path, monkeypatch):
    """Check require() fails for a missing vault and makes the state folder."""
    monkeypatch.setenv("BONSAI_VAULT", str(tmp_path / "nope"))
    monkeypatch.setenv("BONSAI_STATE", str(tmp_path / "state"))
    with pytest.raises(config.ConfigError):
        config.load(tmp_path / "missing.env").require()
    (tmp_path / "nope").mkdir()
    config.load(tmp_path / "missing.env").require()
    assert (tmp_path / "state").is_dir()


# --- scrub ----------------------------------------------------------------------------------

@pytest.mark.parametrize("key,name", [
    ("sk-" + "ant-api03-" + FAKE, "ANTHROPIC_KEY"),
    ("sk-" + "proj-" + FAKE, "OPENAI_KEY"),
    ("sk-" + FAKE, "OPENAI_KEY"),
    ("tvly-" + FAKE, "TAVILY_API_KEY"),
    ("hf_" + FAKE, "HF_TOKEN"),
    ("sk-" + "tinyfish-" + FAKE, "TINYFISH_API_KEY"),
    ("tf_" + FAKE, "TINYFISH_API_KEY"),
    ("https://discord.com/api/" + "webhooks/123456789/" + FAKE, "DISCORD_WEBHOOK_URL"),
    ("ghp_" + "A1b2C3d4E5" * 4, "GITHUB_TOKEN"),
    ("github_pat_" + "A1b2C3d4E5_" * 5, "GITHUB_TOKEN"),
    ("eyJ" + "hbGciOiJIUzI1" + ".eyJ" + "zdWIiOiIxMjM0" + "." + "dozjgNryP4J3jVm", "JWT"),
    ("eyJ" + "hbGciOiJkaXIiLCJlbmMi" + ".." + "a1B2c3D4e5F6" + "." + "x" * 40 + "."
     + "T4g5H6j7K8l9", "JWE"),
    ("AKIA" + "IOSFODNN7EXAMPLE", "AWS_ACCESS_KEY"),
    ("AIza" + "Sy" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6q", "GOOGLE_API_KEY"),
])
def test_scrub_shapes(key, name):
    """Check each key shape is replaced by its [REDACTED:NAME] marker, and only the key goes."""
    text, hits = scrub.scrub(f"my key is {key} ok", secrets={})
    assert key not in text
    assert text == f"my key is [REDACTED:{name}] ok"
    assert hits == {name: 1}


def test_scrub_exa_keeps_label():
    """Check an Exa key is scrubbed while its EXA_API_KEY label stays."""
    uuid = "0f1e2d3c-4b5a-6978-8a9b-0c1d2e3f4a5b"
    text, hits = scrub.scrub(f"EXA_API_KEY={uuid}", secrets={})
    assert text == "EXA_API_KEY=[REDACTED:EXA_API_KEY]" and hits == {"EXA_API_KEY": 1}


def test_scrub_leaves_ordinary_text():
    """Check ordinary text that resembles a key prefix comes back unchanged."""
    text = "the sk-rope is fine, task-runner, hf_x, see https://example.com/a-b-c"
    assert scrub.scrub(text, secrets={}) == (text, {})


def test_load_secrets_by_value_skips_paths(tmp_path):
    """Check secrets load by value from env files, and short or path-like values are skipped."""
    env = tmp_path / ".env"
    env.write_text("BONSAI_VAULT=D:/Synced Files/Some One/My Vault\n"
                   "BONSAI_STATE=~/bonsai-state\n"
                   "BONSAI_MACHINE=win\nPLAIN_LONG_PATH=C:/a/really/long/path/without/spaces\n"
                   f"WEIRD_TOKEN={FAKE}\nSHORT=abc\n", encoding="utf-8")
    settings = tmp_path / "settings.local.json"
    settings.write_text('{"env": {"CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1", '
                        '"OTHER_SECRET": "' + FAKE[::-1] + '"}}', encoding="utf-8")
    secrets = scrub.load_secrets([env, settings])
    assert secrets == {FAKE: "WEIRD_TOKEN", FAKE[::-1]: "OTHER_SECRET"}
    text, hits = scrub.scrub(f"raw: ~/bonsai-state/raw/a.json token {FAKE}", secrets)
    assert text == "raw: ~/bonsai-state/raw/a.json token [REDACTED:WEIRD_TOKEN]"
    assert hits == {"WEIRD_TOKEN": 1}


def test_scrub_obj_nested():
    """Check scrub_obj hides a key inside nested lists and dicts, and leaves other values alone."""
    key = "tvly-" + FAKE
    scrubbed = scrub.scrub_obj({"a": [key, 3, {"b": key}], "n": None}, secrets={})
    assert scrubbed == {"a": ["[REDACTED:TAVILY_API_KEY]", 3, {"b": "[REDACTED:TAVILY_API_KEY]"}],
                        "n": None}


# --- notes ----------------------------------------------------------------------------------

CHAT_META = {
    "title": "best ramen in sapporo",
    "source": "chatgpt",
    "chat_id": "AbCdEfGh1234567",
    "url": "https://example.invalid/c/AbCdEfGh1234567",
    "created": "2026-11-10",
    "updated": "2026-11-12",
    "captured": "2026-11-12",
    "model": "unknown",
    "project": "[[Food]]",
    "message_count": 6,
    "capture": "chatgpt-export",
    "raw": "~/bonsai-state/raw/chatgpt/AbCdEfGh1234567.json",
    "visibility": "private",
    "tags": ["chat"],
}


def test_note_round_trip(tmp_path):
    """Check a note written with write_note reads back with the same metadata, order and body."""
    path = tmp_path / "n.md"
    body = "## 1. You (2026-11-10)\n\nwhere to eat\n\n### ChatGPT\n\nTry somewhere.\n"
    assert notes.write_note(path, CHAT_META, body) is True
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\ntitle: best ramen in sapporo\n")
    assert "project: '[[Food]]'" in text or 'project: "[[Food]]"' in text
    assert "tags: [chat]\n" in text
    assert "created: 2026-11-10\n" in text
    meta, back = notes.read_note(path)
    assert meta == CHAT_META and list(meta) == list(CHAT_META)
    assert isinstance(meta["created"], str)
    assert back == body


def test_note_dates_and_hand_written_frontmatter(tmp_path):
    """Check hand-written frontmatter (BOM, CRLF, a plain date) reads back as strings."""
    import datetime
    path = tmp_path / "n.md"
    path.write_bytes(('\ufeff---\r\nname: a\r\ndate: 2026-10-07\r\n'
                      'project: "[[Food]]"\r\n---\r\nbody\r\n').encode("utf-8"))
    meta, body = notes.read_note(path)
    assert meta == {"name": "a", "date": "2026-10-07", "project": "[[Food]]"} and body == "body\n"
    notes.write_note(path, {"date": datetime.date(2026, 11, 17)}, "x")
    assert notes.read_note(path) == ({"date": "2026-11-17"}, "x\n")


def test_scalar_only_frontmatter_is_block_style():
    """Check frontmatter with only scalars renders one key per line, and lists render inline."""
    text = notes.render({"name": "a", "type": "feedback", "visibility": "private"}, "x")
    assert text == "---\nname: a\ntype: feedback\nvisibility: private\n---\nx\n"
    text = notes.render({"projects": ["[[Bonsai]]"], "nested": [{"a": 1}],
                         "tags": ["task", "x"]}, "")
    assert "projects: ['[[Bonsai]]']\n" in text and "tags: [task, x]\n" in text
    assert "nested:\n- a: 1\n" in text
    assert notes.parse(text)[0] == {"projects": ["[[Bonsai]]"], "nested": [{"a": 1}],
                                    "tags": ["task", "x"]}


def test_note_without_frontmatter(tmp_path):
    """Check a note with no frontmatter parses to empty metadata and is written with one newline."""
    assert notes.parse("# just a note\n") == ({}, "# just a note\n")
    path = tmp_path / "plain.md"
    notes.write_note(path, {}, "# hi")
    assert path.read_text(encoding="utf-8") == "# hi\n"


def test_write_note_scrubs_and_skips_unchanged(tmp_path):
    """Check write_note scrubs keys, and leaves the file alone when nothing changed."""
    path = tmp_path / "sub" / "n.md"
    key = "sk-" + "ant-" + FAKE
    assert notes.write_note(path, {"title": f"key {key}"}, f"pasted {key}\n")
    text = path.read_text(encoding="utf-8")
    assert key not in text and text.count("[REDACTED:ANTHROPIC_KEY]") == 2
    mtime = path.stat().st_mtime_ns
    assert notes.write_note(path, {"title": f"key {key}"}, f"pasted {key}\n") is False
    assert path.stat().st_mtime_ns == mtime
    assert not list(path.parent.glob(".*.tmp"))


def test_write_text_atomic_retries_locked_file(tmp_path, monkeypatch):
    """Check a write to a locked file retries, then gives up with the error."""
    path = tmp_path / "n.md"
    calls = {"n": 0}
    real = os.replace

    def flaky(source, destination):
        """Fail the first two replaces the way a sync client's lock does, then really replace."""
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked by the sync client")
        real(source, destination)

    monkeypatch.setattr(notes.os, "replace", flaky)
    notes.write_text_atomic(path, "hello", delay=0)
    assert path.read_text(encoding="utf-8") == "hello" and calls["n"] == 3

    monkeypatch.setattr(notes.os, "replace", lambda source,
                        destination: (_ for _ in ()).throw(PermissionError("stuck")))
    with pytest.raises(PermissionError):
        notes.write_text_atomic(tmp_path / "m.md", "x", retries=2, delay=0)
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("raw,want", [
    ("best ramen in sapporo", "best ramen in sapporo"),
    ('what is "C:\\x"? a/b | c*', "what is C x a b c"),
    ("#tag ^block [[link]]", "tag block link"),
    ("ends with dots...   ", "ends with dots"),
    ("CON", "_CON"),
    ("nul", "_nul"),
    ("aux.notes", "_aux.notes"),
    ("com1 ", "_com1"),
    ("lpt9.", "_lpt9"),
    ("console", "console"),
    ("tab\there\x7fdel", "tab here del"),
    ("???", "untitled"),
])
def test_safe_filename(raw, want):
    """Check safe_filename drops characters Windows refuses, reserved names and trailing dots."""
    assert notes.safe_filename(raw) == want


@pytest.mark.parametrize("part,ok", [
    ("Bonsai", True), ("AI workflow", True), ("note-1.md", True),
    ("", False), (".", False), ("..", False), ("con", False), ("NUL.md", False), ("com1", False),
    ("trailing.", False), ("trailing ", False), (" leading", False),
    ("a|b", False), ("a\nb", False), ("a\x00b", False), ("a:b", False), ("[[x]]", False),
    ("a#b", False),
    ("a\x85b", False), ("a b", False), ("a b", False), ("a\x1cb", False),
])
def test_is_safe_part(part, ok):
    """Check is_safe_part accepts plain folder and file names and refuses unsafe ones."""
    # One check for file and folder names that dream and capture can share.
    assert notes.is_safe_part(part) is ok


def test_safe_filename_caps_length_on_a_word():
    """Check safe_filename cuts a long name at a word boundary within the length cap."""
    name = notes.safe_filename("word " * 50, max_len=23)
    assert name == "word word word word" and len(name) <= 23


def test_chat_note_path_and_find(tmp_path):
    """Check a chat note's path comes from its source, date, title and id, and can be found."""
    # Round brackets, so `[[<stem>]]` doesn't end at the first `]]`.
    path = notes.chat_note_path(tmp_path, "chatgpt", "2026-11-10", "best ramen: sapporo?",
                                "AbCdEfGh1234567")
    chat_folder = tmp_path / "3 Resources" / "chats" / "chatgpt" / "2026"
    assert path == chat_folder / "2026-11-10 best ramen sapporo (AbCdEfGh).md"
    assert "]" not in path.name and "[" not in path.name
    assert notes.find_chat_note(tmp_path, "chatgpt", "AbCdEfGh1234567") is None
    notes.write_note(path, CHAT_META, "body")
    # a different chat sharing the first 8 characters isn't a match
    other = path.with_name("2026-11-11 other (AbCdEfGh).md")
    notes.write_note(other, {**CHAT_META, "chat_id": "AbCdEfGhZZZ"}, "body")
    assert notes.find_chat_note(tmp_path, "chatgpt", "AbCdEfGh1234567") == path
    assert notes.find_chat_note(tmp_path, "claude-code", "AbCdEfGh1234567") is None


def test_find_chat_note_still_finds_an_old_bracket_name(tmp_path):
    """Check find_chat_note still finds a note named with square brackets, so there's no copy."""
    # A note captured before the rename must not get a second copy under the new name.
    old = tmp_path / "3 Resources/chats/chatgpt/2026/2026-11-10 best ramen [AbCdEfGh].md"
    notes.write_note(old, CHAT_META, "body")
    assert notes.find_chat_note(tmp_path, "chatgpt", "AbCdEfGh1234567") == old


@pytest.mark.parametrize("chat_id,want", [
    ("AbCdEfGh1234567", "AbCdEfGh"),
    ("Ab/Cd\\Ef:Gh*12", "AbCdEfGh"),           # path and Windows-illegal characters dropped
    ("../../evil..x", "evilx"),                # can't climb out of the folder
    ("a b\nc]]d)e", "abcde"),                  # spaces, newlines and link brackets dropped
    ("ok_id-9", "ok_id-9"),
    ("!!!", "noid"),
])
def test_chat_id_is_cleaned_in_file_names(chat_id, want):
    """Check a chat id is cleaned down to safe characters before it goes into a file name."""
    # The chat_id goes into the name only as [A-Za-z0-9_-].
    assert notes.chat_id8(chat_id) == want
    name = notes.chat_note_name("2026-11-10", "t", chat_id)
    assert name == f"2026-11-10 t ({want}).md"
    assert notes.is_safe_part(name)


@pytest.mark.parametrize("source,created", [
    ("../evil", "2026-11-10"), ("Some Source", "2026-11-10"), ("con\n", "2026-11-10"),
    ("chatgpt", "2026/11/10"), ("chatgpt", "../../x"),
])
def test_chat_note_path_rejects_bad_folder_parts(tmp_path, source, created):
    """Check a source or date that isn't a safe folder name raises a ValueError."""
    with pytest.raises(ValueError):
        notes.chat_note_path(tmp_path, source, created, "t", "AbCdEfGh")


def test_config_has_no_specstory_folder_and_every_repo_is_private_by_default(tmp_path,
                                                                           monkeypatch):
    """Check nothing is captured from SpecStory until .env names a folder, and repos are private."""
    for name in ("BONSAI_SPECSTORY_DIRS", "BONSAI_REPO_VISIBILITY"):
        monkeypatch.delenv(name, raising=False)
    settings = config.load(write_env(tmp_path, "BONSAI_VAULT=/a\nBONSAI_STATE=/b\n"))
    assert settings.specstory_dirs == () and settings.visibility_warnings == ()
    assert settings.repo_visibilities == {}


def test_config_repo_visibility_reads_each_repo_and_warns_about_a_bad_entry(tmp_path, monkeypatch):
    """Check BONSAI_REPO_VISIBILITY gives lowercase repo names, and a bad entry is left out."""
    monkeypatch.delenv("BONSAI_REPO_VISIBILITY", raising=False)
    repos = "Novel=Creative; work = career ;bad;x=everyone"
    env = write_env(tmp_path, f"BONSAI_VAULT=/a\nBONSAI_STATE=/b\nBONSAI_REPO_VISIBILITY={repos}\n")
    settings = config.load(env)
    assert settings.repo_visibilities == {"novel": "creative", "work": "career"}
    assert len(settings.visibility_warnings) == 2
    assert all("BONSAI_REPO_VISIBILITY" in warning for warning in settings.visibility_warnings)
    assert "left out 'bad'" in settings.visibility_warnings[0]


def test_config_environment_wins_for_the_repo_visibility(tmp_path, monkeypatch):
    """Check BONSAI_REPO_VISIBILITY in the environment wins over the same one in the file."""
    env = write_env(tmp_path, "BONSAI_VAULT=/a\nBONSAI_STATE=/b\nBONSAI_REPO_VISIBILITY=a=career\n")
    monkeypatch.setenv("BONSAI_REPO_VISIBILITY", "b=public")
    assert config.load(env).repo_visibilities == {"b": "public"}


def test_a_key_in_a_chat_title_never_reaches_the_file_name():
    """write_note scrubs the body and frontmatter; the file name is built from the title too."""
    key = "sk-ant-api03-" + "A" * 40
    name = notes.chat_note_name("2025-07-03", f"garden {key}", "c-k12345")
    assert key not in name and "sk-ant" not in name
    assert name.startswith("2025-07-03 garden ") and name.endswith(" (c-k12345).md")
