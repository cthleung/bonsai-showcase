"""Pin what config.load returns for every setting, and the order its errors come in.

These tests were written before load() was split into steps, to prove the split changes nothing.
All values are made up.
"""
from pathlib import Path

import pytest

from common import config

EVERY_KEY = (
    "BONSAI_VAULT", "BONSAI_STATE", "BONSAI_MACHINE", "BONSAI_SPECSTORY_DIRS",
    "BONSAI_SPECSTORY_AGENTS", "BONSAI_REPO_VISIBILITY", "BONSAI_CODEX_SESSIONS",
    "BONSAI_NIGHT_DREAM", "BONSAI_NIGHT_GPU_UNTIL", "BONSAI_NIGHT_LATEST_START",
    "BONSAI_LOCK_MAX_HOURS", "BONSAI_CLAUDE_PROJECTS", "BONSAI_CLAUDE_TRANSCRIPT_DROP",
    "BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "BONSAI_SECRET_REPOS", "BONSAI_DREAM_PROPOSE_DAYS",
    "BONSAI_DREAM_CAP_USD", "BONSAI_REHEARSAL_CAP_USD", "BONSAI_DREAM_FIRST_DAYS",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Remove every setting from the environment, so only the .env file under test counts."""
    for key in EVERY_KEY:
        monkeypatch.delenv(key, raising=False)


def write_env(tmp_path, text):
    """Write an .env file with this text, and return its path."""
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    return env_file


FULL_ENV = """
BONSAI_VAULT=/v
BONSAI_STATE=/s
BONSAI_MACHINE= Mac
BONSAI_SPECSTORY_DIRS=/one/history=creative;/two/history;/three/history=bogus
BONSAI_SPECSTORY_AGENTS=Claude-Code, Codex-CLI,,
BONSAI_REPO_VISIBILITY=Novel=creative;work=career;oops
BONSAI_CODEX_SESSIONS=/codex/sessions
BONSAI_NIGHT_DREAM=on
BONSAI_NIGHT_GPU_UNTIL= 07:15
BONSAI_NIGHT_LATEST_START=05:45
BONSAI_LOCK_MAX_HOURS=3.5
BONSAI_CLAUDE_PROJECTS=/claude/projects
BONSAI_CLAUDE_TRANSCRIPT_DROP=/claude/drop
BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS=1
BONSAI_SECRET_REPOS=/repo/a; /repo/b;;
BONSAI_DREAM_PROPOSE_DAYS= sun, thu
BONSAI_DREAM_CAP_USD= 2.50
BONSAI_REHEARSAL_CAP_USD=1.00
BONSAI_DREAM_FIRST_DAYS=30
"""


def test_every_setting_in_the_env_file_comes_back_in_its_field(tmp_path):
    """Check every setting in a full .env file comes back in its own field, cleaned up."""
    settings = config.load(write_env(tmp_path, FULL_ENV))
    assert settings == config.Config(
        vault=Path("/v"), state=Path("/s"), machine="mac",
        specstory_dirs=((Path("/one/history"), "creative"), (Path("/two/history"), None)),
        specstory_agents=("claude-code", "codex-cli"),
        visibility_warnings=("BONSAI_SPECSTORY_DIRS: left out /three/history: visibility must be "
                            "one of private, creative, career, public, got 'bogus'",
                            "BONSAI_REPO_VISIBILITY: left out 'oops': write it as "
                            "<repo>=<visibility>, with visibility one of private, creative, "
                            "career, public"),
        codex_sessions=Path("/codex/sessions"),
        repo_visibility=(("novel", "creative"), ("work", "career")),
        claude_projects=Path("/claude/projects"), claude_transcript_drop=Path("/claude/drop"),
        capture_claude_code_transcripts=True,
        secret_repos=(Path("/repo/a"), Path("/repo/b")),
        night_dream=True, night_gpu_until="07:15",
        night_latest_start="05:45", lock_max_hours=3.5, dream_propose_days="sun, thu",
        dream_cap_usd="2.50", rehearsal_cap_usd="1.00", dream_first_days="30")


def test_an_empty_env_file_with_two_folders_gives_every_default(tmp_path):
    """Check a file with only the two folders gives every other setting its default."""
    settings = config.load(write_env(tmp_path, "BONSAI_VAULT=/v\nBONSAI_STATE=/s\n"))
    assert settings == config.Config(
        vault=Path("/v"), state=Path("/s"), machine=settings.machine,
        specstory_dirs=(), specstory_agents=(), visibility_warnings=(), codex_sessions=None,
        repo_visibility=(), claude_projects=None, claude_transcript_drop=None,
        capture_claude_code_transcripts=False, secret_repos=(), night_dream=False,
        night_gpu_until="06:30", night_latest_start="06:00", lock_max_hours=12.0,
        dream_propose_days="", dream_cap_usd="", rehearsal_cap_usd="", dream_first_days="")


def test_every_setting_in_the_environment_wins_over_the_env_file(tmp_path, monkeypatch):
    """Check every setting in the environment wins over the same one in the .env file."""
    file_values = {key: "ignored" for key in EVERY_KEY}
    file_values.update(BONSAI_VAULT="/file-v", BONSAI_STATE="/file-s")
    lines = "".join(f"{key}={value}\n" for key, value in file_values.items())
    env_file = write_env(tmp_path, lines)
    for line in FULL_ENV.strip().splitlines():
        key, value = line.split("=", 1)
        monkeypatch.setenv(key, value)
    from_environment = config.load(env_file)
    for key in EVERY_KEY:
        monkeypatch.delenv(key)
    assert from_environment == config.load(write_env(tmp_path, FULL_ENV))


def test_a_blank_environment_variable_leaves_the_file_value(tmp_path, monkeypatch):
    """Check a blank environment variable doesn't override the value in the .env file."""
    monkeypatch.setenv("BONSAI_VAULT", "")
    settings = config.load(write_env(tmp_path, "BONSAI_VAULT=/from-file\nBONSAI_STATE=/s\n"))
    assert settings.vault == Path("/from-file")


def test_without_the_environment_only_the_file_counts_and_folders_must_be_absolute(
        tmp_path, monkeypatch):
    """Check with the environment ignored only the file counts, and its folders must be absolute."""
    monkeypatch.setenv("BONSAI_VAULT", "/from-environment")
    monkeypatch.setenv("BONSAI_NIGHT_DREAM", "1")
    vault, state = tmp_path / "vault", tmp_path / "state"
    folders = f"BONSAI_VAULT={vault}\nBONSAI_STATE={state}\n"
    settings = config.load(write_env(tmp_path, folders), environ=False)
    assert settings.vault == vault and settings.state == state
    assert settings.night_dream is False
    for bad in ("~/vault", "relative/vault"):
        with pytest.raises(config.ConfigError, match="BONSAI_VAULT must be an absolute path"):
            config.load(write_env(tmp_path, f"BONSAI_VAULT={bad}\nBONSAI_STATE={state}\n"),
                        environ=False)


def test_a_missing_folder_setting_is_named_before_any_other_problem(tmp_path):
    """Check a missing folder setting is the first error reported, whatever else is wrong."""
    env_file = write_env(tmp_path, "BONSAI_MACHINE=linux\n")
    with pytest.raises(config.ConfigError) as error:
        config.load(env_file)
    assert str(error.value) == ("missing BONSAI_VAULT, BONSAI_STATE: copy .env.example to .env "
                                "and fill it in")
    with pytest.raises(config.ConfigError) as error:
        config.load(write_env(tmp_path, "BONSAI_VAULT=/v\n"))
    assert str(error.value) == ("missing BONSAI_STATE: copy .env.example to .env and fill it in")


def test_an_unknown_machine_is_an_error(tmp_path):
    """Check a machine that isn't win or mac raises a ConfigError naming the choices."""
    with pytest.raises(config.ConfigError) as error:
        config.load(write_env(tmp_path, "BONSAI_VAULT=/v\nBONSAI_STATE=/s\nBONSAI_MACHINE=linux\n"))
    assert str(error.value) == "BONSAI_MACHINE must be one of ('win', 'mac'), got 'linux'"


def test_a_blank_machine_falls_back_to_its_default(tmp_path):
    """Check a blank machine falls back to the one for this platform."""
    settings = config.load(write_env(
        tmp_path, "BONSAI_VAULT=/v\nBONSAI_STATE=/s\nBONSAI_MACHINE=  \n"))
    assert settings.machine in config.MACHINES


def test_a_bad_folder_is_named_before_a_home_folder_that_can_not_be_found(tmp_path, monkeypatch):
    """Check a relative vault is reported before a missing home folder can raise."""
    real_expanduser = Path.expanduser

    def expanduser_without_a_home(path):
        """Raise the way expanduser does on a computer with no home folder."""
        if str(path).startswith("~"):
            raise RuntimeError("Could not determine home directory.")
        return real_expanduser(path)

    monkeypatch.setattr(Path, "expanduser", expanduser_without_a_home)
    env_file = write_env(tmp_path, "BONSAI_VAULT=relative/vault\nBONSAI_STATE=/s\n"
                                   "BONSAI_SPECSTORY_DIRS=/history\n")
    with pytest.raises(config.ConfigError, match="BONSAI_VAULT must be an absolute path"):
        config.load(env_file, environ=False)
