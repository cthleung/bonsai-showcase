"""Check index.gpu_watch, which says if someone else wants the GPU, on typed-in nvidia-smi text.

The reader in index/vram.py runs for real, over a fake nvidia-smi that answers with text typed in
here. No GPU, no model and no server is started. A running Bonsai server is the test process
itself, written into servers.json with its real start token.
"""
import functools
import json
import subprocess
import time
import types

import pytest

from index import gpu_watch, procs, vram
from index.gpu_watch import Answer

# On a Windows desktop the desktop alone holds about 4 GB of a 16 GB card, and a 3 MiB model file
# stands in for a server whose need is that plus vram.SERVER_OVERHEAD_MIB.
DESKTOP_MIB = 4000
TOTAL_MIB = 16000
MODEL_MIB = 3
SERVER_MIB = MODEL_MIB + vram.SERVER_OVERHEAD_MIB
NEED_MIB = 11000
NIGHT_NEED_MIB = 6500    # What the night's rule wants free: MIN_FREE_MB in night/run.py.
BIG_SERVER_MIB = 5181    # A 4B model's server, as vram.estimate_server_mib works it out.
# The WDDM driver names every process on the GPU and gives each one's memory as [N/A].
WDDM_LISTING = ("14572, [N/A], C:\\Windows\\explorer.exe\n"
                "30404, [N/A], C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe\n")


def build_gpu_reader(stdout="", returncode=0, calls=None, which=lambda _: "nvidia-smi", error=None):
    """Return vram.gpu_memory with a fake nvidia-smi under it, which keeps each call in `calls`."""
    def fake_run(command, **options):
        """Answer like nvidia-smi: the typed-in text, or the error the test asked for."""
        if calls is not None:
            calls.append((command, options))
        if error:
            raise error
        if any("compute-apps" in part for part in command):
            return types.SimpleNamespace(returncode=0, stdout=WDDM_LISTING)
        return types.SimpleNamespace(returncode=returncode, stdout=stdout)
    return functools.partial(vram.gpu_memory, run=fake_run, which=which)


def build_memory_reply(used_mib):
    """Return what nvidia-smi prints for the memory query on a 16 GB card."""
    return f"{used_mib}, {TOTAL_MIB}\n"


@pytest.fixture
def servers_file(tmp_path):
    """Return the path of a servers.json that doesn't exist yet."""
    return tmp_path / "servers.json"


def record_server(servers_file, pid_and_token, role="embed", **entry_changes):
    """Add a server to servers.json, running as the given process, on a 3 MiB model of its own.

    A change such as `starting=True` or `model="gone.gguf"` replaces that key in the entry.
    """
    model = servers_file.parent / f"{role}.gguf"
    model.write_bytes(b"x" * (MODEL_MIB * vram.MIB))
    pid, token = pid_and_token
    entry = {"pid": pid, "token": token, "port": 59991, "model": str(model), "auto_stop": True}
    recorded = json.loads(servers_file.read_text(encoding="utf-8")) if servers_file.exists() else {}
    recorded[role] = {**entry, **entry_changes}
    servers_file.write_text(json.dumps(recorded), encoding="utf-8")


def test_a_gpu_with_only_bonsais_servers_on_it_has_nobody_else_wanting_it(servers_file):
    """Check that a GPU holding only Bonsai's servers and the desktop has nobody else wanting it."""
    record_server(servers_file, procs.identify_this_process())
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + SERVER_MIB))
    # Raw free memory is 10897 MiB, under the 11000 the job needs, and the server's share lifts it.
    assert TOTAL_MIB - DESKTOP_MIB - SERVER_MIB < NEED_MIB
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.NOBODY_ELSE_WANTS
    assert f"{TOTAL_MIB - DESKTOP_MIB} MiB of {TOTAL_MIB} is free" in result.reason


def test_another_program_holding_memory_makes_someone_else_want_the_gpu(servers_file):
    """Check that another program holding memory beside Bonsai's server wants the GPU."""
    record_server(servers_file, procs.identify_this_process())
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + SERVER_MIB + 9000))
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert f"{TOTAL_MIB - DESKTOP_MIB - 9000} MiB of {TOTAL_MIB} is free" in result.reason
    assert f"{SERVER_MIB} MiB counted as free" in result.reason


def test_a_busy_gpu_with_no_bonsai_server_up_wants_nothing_added_back(servers_file):
    """Check that with no servers.json nothing is added back to the free memory."""
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + 1100))
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert "Bonsai's own servers' 0 MiB" in result.reason


def test_a_server_that_has_died_is_not_counted_as_bonsais_share(servers_file):
    """Check that an entry whose process is gone, or reused by another one, adds nothing back."""
    pid, token = procs.identify_this_process()
    record_server(servers_file, (pid, token + "1"))
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + SERVER_MIB))
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert "Bonsai's own servers' 0 MiB" in result.reason


def test_two_live_servers_are_both_added_back(servers_file):
    """Check that the embedding and reranking servers listed together both count as Bonsai's."""
    record_server(servers_file, procs.identify_this_process(), role="embed")
    record_server(servers_file, procs.identify_this_process(), role="rerank")
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + 2 * SERVER_MIB))
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.NOBODY_ELSE_WANTS
    assert f"{2 * SERVER_MIB} MiB counted as free" in result.reason


def test_a_server_whose_model_file_is_gone_adds_nothing_back(servers_file):
    """Check that a listed server with no model file adds back 0, not the biggest guess."""
    record_server(servers_file, procs.identify_this_process(),
                  model=str(servers_file.parent / "gone.gguf"))
    # Free memory is 7000 MiB. The biggest guess (5200) would lift it past the 11000 needed.
    assert 7000 + vram.UNKNOWN_SERVER_MIB > NEED_MIB
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, build_gpu_reader(build_memory_reply(9000)))
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert "Bonsai's own servers' 0 MiB" in result.reason


def test_a_server_that_is_still_starting_adds_nothing_back(servers_file):
    """Check that a server marked as starting holds no VRAM yet, so nothing is added back."""
    record_server(servers_file, procs.identify_this_process(), starting=True,
                  until=time.time() + 60)
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, build_gpu_reader(build_memory_reply(9000)))
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert "Bonsai's own servers' 0 MiB" in result.reason


def test_a_starting_mark_that_ran_out_is_ignored(servers_file):
    """Check that a starting mark left behind past its wait doesn't hide a server that is up."""
    record_server(servers_file, procs.identify_this_process(), starting=True,
                  until=time.time() - 3600)
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + SERVER_MIB))
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.NOBODY_ELSE_WANTS
    assert f"{SERVER_MIB} MiB counted as free" in result.reason


def test_a_full_card_with_bonsais_servers_up_is_someone_elses(servers_file):
    """Check that under the free floor with Bonsai's servers up, someone else wants the GPU."""
    record_server(servers_file, procs.identify_this_process())
    # A card that reads full: nvidia-smi keeps 331 MiB reserved. A small need would pass the
    # add-back rule (500 + 1103 is over 1000), so only the floor can answer here.
    used_mib = TOTAL_MIB - 331
    result = gpu_watch.check_gpu(servers_file, 1000, build_gpu_reader(build_memory_reply(used_mib)))
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert f"only 331 MiB of {TOTAL_MIB} is free" in result.reason


def record_two_big_servers(servers_file, monkeypatch):
    """List the embedding and reranking servers, both a 4B model of 5181 MiB, as running."""
    monkeypatch.setattr(vram, "estimate_server_mib", lambda model: BIG_SERVER_MIB)
    record_server(servers_file, procs.identify_this_process(), role="embed")
    record_server(servers_file, procs.identify_this_process(), role="rerank")


@pytest.mark.parametrize("over_desktop_mib, answer", [
    (0, Answer.NOBODY_ELSE_WANTS),       # A quiet desktop: about 1600 MiB free.
    (800, Answer.NOBODY_ELSE_WANTS),     # A video call: about 800 MiB free.
    (1300, Answer.SOMEONE_ELSE_WANTS),   # Under 512 MiB free, so the card really is full.
])
def test_two_big_servers_step_aside_only_once_the_card_is_full(
        servers_file, monkeypatch, over_desktop_mib, answer):
    """Check that with two 4B servers up, other programs trip the check only on a full card."""
    record_two_big_servers(servers_file, monkeypatch)
    # The servers really hold 10400 MiB, a little over their estimate.
    used_mib = DESKTOP_MIB + 10400 + over_desktop_mib
    gpu_reader = build_gpu_reader(build_memory_reply(used_mib))
    assert gpu_watch.check_gpu(servers_file, NIGHT_NEED_MIB, gpu_reader).answer is answer


def test_two_big_servers_and_a_game_that_fills_the_card_make_someone_else_want_it(
        servers_file, monkeypatch):
    """Check that a game that fills the card makes someone else want the GPU, and says so."""
    record_two_big_servers(servers_file, monkeypatch)
    used_mib = TOTAL_MIB - 331        # nvidia-smi keeps 331 MiB reserved, so this card is full.
    gpu_reader = build_gpu_reader(build_memory_reply(used_mib))
    result = gpu_watch.check_gpu(servers_file, NIGHT_NEED_MIB, gpu_reader)
    assert result.answer is Answer.SOMEONE_ELSE_WANTS
    assert "the card is full" in result.reason


def test_the_floor_only_applies_while_bonsais_servers_are_up(servers_file):
    """Check that the same full card with no server up is judged by the job's need alone."""
    result = gpu_watch.check_gpu(servers_file, 300, build_gpu_reader(build_memory_reply(15500)))
    assert result.answer is Answer.NOBODY_ELSE_WANTS


def test_the_wddm_listing_with_no_process_memory_is_never_asked_for(servers_file):
    """Check that on a WDDM driver the answer comes from the one memory reading."""
    record_server(servers_file, procs.identify_this_process())
    calls = []
    gpu_reader = build_gpu_reader(build_memory_reply(DESKTOP_MIB + SERVER_MIB), calls=calls)
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.NOBODY_ELSE_WANTS
    assert [command[1:] for command, _ in calls] == [vram.NVIDIA_SMI_QUERY]


def test_the_reading_gets_the_short_time_limit(servers_file):
    """Check that nvidia-smi gets the check's own short time limit."""
    calls = []
    gpu_reader = build_gpu_reader(build_memory_reply(5000), calls=calls)
    gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert calls[0][1]["timeout"] == gpu_watch.CHECK_WAIT < 20


@pytest.mark.parametrize("gpu_reader, why", [
    (build_gpu_reader(which=lambda _: None), "there's no nvidia-smi on this computer"),
    (build_gpu_reader(error=subprocess.TimeoutExpired("nvidia-smi", 5)),
     "didn't answer in 5 seconds"),
    (build_gpu_reader(stdout="", returncode=9), "nvidia-smi exited 9"),
    (build_gpu_reader(stdout="", returncode=0), "IndexError"),
    (build_gpu_reader(stdout="No devices were found\n"), "ValueError"),
    (build_gpu_reader(error=OSError("The handle is invalid")), "The handle is invalid"),
    (build_gpu_reader(stdout="inf, 16376\n"), "OverflowError"),
])
def test_a_reading_that_cant_be_taken_gives_unknown(servers_file, gpu_reader, why):
    """Check that a missing nvidia-smi, a timeout or a bad reply gives the unknown answer."""
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, gpu_reader)
    assert result.answer is Answer.UNKNOWN
    assert why in result.reason
    assert result.reason.startswith("can't tell whether someone else wants the GPU")


@pytest.mark.parametrize("text", [
    "{not json", "[1, 2]", '{"embed": 3}', '{"embed": {"pid": "x"}}',
    '{"embed": {"pid": [1], "token": "1"}}',     # a pid that is a list
    '{"embed": {"pid": 1e999, "token": "1"}}',   # a pid that reads as infinity
    "[" * 100000,                                 # nested deeper than the JSON reader allows
])
def test_a_servers_file_that_cant_be_read_gives_unknown(servers_file, text):
    """Check that a servers.json that can't be read gives unknown instead of guessing a share."""
    servers_file.write_text(text, encoding="utf-8")
    result = gpu_watch.check_gpu(servers_file, NEED_MIB, build_gpu_reader(build_memory_reply(5000)))
    assert result.answer is Answer.UNKNOWN
    assert "servers.json couldn't be read" in result.reason


def test_every_reason_is_one_line_for_the_log(servers_file):
    """Check that each answer's reason is a single line."""
    gpu_readers = [build_gpu_reader(build_memory_reply(5000)),
                   build_gpu_reader(build_memory_reply(15000)),
                   build_gpu_reader(stdout="garbled\nlines\n"),
                   build_gpu_reader(error=OSError("The handle\nis invalid"))]
    checks = [gpu_watch.check_gpu(servers_file, NEED_MIB, reader) for reader in gpu_readers]
    assert {check.answer for check in checks} == set(Answer)
    assert all("\n" not in check.reason for check in checks)
