"""The reranker is bge-reranker-v2-m3 unless BONSAI_RERANK_MODEL says otherwise.

Written for the 2026-12-03 switch from Qwen3-Reranker-4B. bge starts through the same llama-server
flags and the same /v1/rerank call as the 4B, so these tests pin what does change: the default
file, the override, the VRAM the gateway asks for, and the eval keeping its 4B setup on the 4B file.
No server or GPU runs, and the model files are small stand-ins.
"""
from __future__ import annotations

from pathlib import Path

from index import server, settings, vram
from index.evaluation.live import LiveModels, list_model_files
from index.evaluation.setups import BGE_RERANKER, LARGE_RERANKER, SMALL_RERANKER

BGE_FILE_NAME = "bge-reranker-v2-m3-Q8_0.gguf"
QWEN_4B_FILE_NAME = "Qwen3-Reranker-4B.Q8_0.gguf"


def write_env_file(tmp_path: Path, extra_lines: str = "") -> Path:
    """Write a made-up env file with a vault and a state folder, and return its path."""
    env_file = tmp_path / "test.env"
    env_file.write_text(f"BONSAI_VAULT={tmp_path / 'vault'}\nBONSAI_STATE={tmp_path / 'state'}\n"
                        f"{extra_lines}", encoding="utf-8")
    return env_file


def test_the_default_reranker_is_bge(tmp_path, monkeypatch):
    """Check that a settings file with no reranker line runs the bge model."""
    monkeypatch.delenv("BONSAI_RERANK_MODEL", raising=False)
    loaded = settings.load(write_env_file(tmp_path))
    assert loaded.rerank_model == tmp_path / "state" / "models" / "gguf" / BGE_FILE_NAME


def test_the_reranker_setting_still_points_at_the_4b_model(tmp_path, monkeypatch):
    """Check that BONSAI_RERANK_MODEL can point the search back at the Qwen3 4B reranker."""
    monkeypatch.delenv("BONSAI_RERANK_MODEL", raising=False)
    four_b = tmp_path / "models" / QWEN_4B_FILE_NAME
    loaded = settings.load(write_env_file(tmp_path, f"BONSAI_RERANK_MODEL={four_b}\n"))
    assert loaded.rerank_model == four_b


def test_the_reranker_setting_none_switches_reranking_off(tmp_path, monkeypatch):
    """Check that BONSAI_RERANK_MODEL=none still turns reranking off."""
    monkeypatch.delenv("BONSAI_RERANK_MODEL", raising=False)
    loaded = settings.load(write_env_file(tmp_path, "BONSAI_RERANK_MODEL=none\n"))
    assert loaded.rerank_model is None


def test_a_bge_server_asks_for_its_file_plus_the_small_encoder_overhead(tmp_path):
    """Check that a bge model file gets the encoder overhead, not the 4B server's."""
    bge_file = tmp_path / BGE_FILE_NAME
    bge_file.write_bytes(b"x" * (2 * vram.MIB))
    assert vram.estimate_server_mib(bge_file) == 2 + vram.ENCODER_OVERHEAD_MIB
    assert vram.ENCODER_OVERHEAD_MIB < vram.SERVER_OVERHEAD_MIB


def test_an_upper_case_bge_file_name_gets_the_encoder_overhead(tmp_path):
    """Check that the file name match ignores case."""
    bge_file = tmp_path / "BGE-Reranker-v2-m3-Q8_0.gguf"
    bge_file.write_bytes(b"x" * (2 * vram.MIB))
    assert vram.estimate_server_mib(bge_file) == 2 + vram.ENCODER_OVERHEAD_MIB


def test_a_bge_decoder_reranker_keeps_the_full_server_overhead(tmp_path):
    """Check that bge-reranker-v2-gemma, a decoder with a KV cache, gets the full overhead."""
    gemma_file = tmp_path / "bge-reranker-v2-gemma-Q8_0.gguf"
    gemma_file.write_bytes(b"x" * (2 * vram.MIB))
    assert vram.estimate_server_mib(gemma_file) == 2 + vram.SERVER_OVERHEAD_MIB


def test_a_qwen_reranker_file_keeps_the_4b_servers_overhead(tmp_path):
    """Check that the 4B reranker, reached through BONSAI_RERANK_MODEL, keeps its 1100 MiB extra."""
    qwen_file = tmp_path / QWEN_4B_FILE_NAME
    qwen_file.write_bytes(b"x" * (2 * vram.MIB))
    assert vram.estimate_server_mib(qwen_file) == 2 + vram.SERVER_OVERHEAD_MIB


def test_the_gateways_vram_check_counts_the_default_reranker_by_its_file(index_settings, tmp_path):
    """Check that the VRAM count for the rerank role comes from the configured model's file."""
    bge_file = tmp_path / BGE_FILE_NAME
    bge_file.write_bytes(b"x" * (3 * vram.MIB))
    with_bge = settings.Settings(vault=index_settings.vault, state=index_settings.state,
                                 llama_server=index_settings.llama_server,
                                 embed_model=index_settings.embed_model, rerank_model=bge_file)
    assert server.count_vram_needed(with_bge, ["rerank"]) == 3 + vram.ENCODER_OVERHEAD_MIB


def test_the_eval_keeps_its_4b_setup_on_the_4b_file_with_bge_configured(index_settings):
    """Check that the eval's 4B reranker setup runs the 4B file while bge is the configured one."""
    bge_file = index_settings.state / "models" / "gguf" / BGE_FILE_NAME
    configured = settings.Settings(vault=index_settings.vault, state=index_settings.state,
                                   llama_server=index_settings.llama_server,
                                   embed_model=index_settings.embed_model, rerank_model=bge_file)
    model_files = list_model_files(configured, {})
    assert model_files[LARGE_RERANKER].name == QWEN_4B_FILE_NAME
    assert model_files[BGE_RERANKER] == bge_file
    live_models = LiveModels(configured, model_files, log=lambda line: None)
    assert live_models.is_configured(BGE_RERANKER)
    assert not live_models.is_configured(LARGE_RERANKER)
    assert live_models.make_model_settings(LARGE_RERANKER).rerank_port != configured.rerank_port
    assert not live_models.is_configured(SMALL_RERANKER)


def test_the_eval_finds_the_4b_file_when_reranking_is_switched_off(index_settings):
    """Check that the eval's 4B setup has its file even with no reranker configured."""
    model_files = list_model_files(index_settings, {})
    assert model_files[LARGE_RERANKER].name == QWEN_4B_FILE_NAME
