"""index/vram.py: the nvidia-smi reading the night and the gateway share, and a server's VRAM need.

No real GPU: nvidia-smi is a fake throughout.
"""
import types

from index import vram


def test_the_reading_passes_its_time_limit_to_nvidia_smi():
    """Check that the reading passes its time limit to nvidia-smi."""
    calls = []

    def fake_run(command, **options):
        """Answer like nvidia-smi on a real machine, and keep what was asked."""
        calls.append(options)
        return types.SimpleNamespace(returncode=0, stdout="3899, 16376\n")
    assert vram.gpu_memory(run=fake_run, which=lambda _: "nvidia-smi", timeout=5) == (3899, 16376)
    assert calls[0]["timeout"] == 5


def test_the_night_reads_the_gpu_through_the_index():
    """Check that the night reads the GPU through the index."""
    import night.run
    assert night.run.gpu_memory is vram.gpu_memory


def test_a_servers_need_is_its_model_file_plus_the_overhead(tmp_path):
    """Check that a server's need is its model file plus the overhead."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x" * (3 * vram.MIB))
    assert vram.estimate_server_mib(model) == 3 + vram.SERVER_OVERHEAD_MIB


def test_a_model_file_that_cant_be_read_gets_the_measured_need(tmp_path):
    """Check that a model file that can't be read gets the measured need."""
    assert vram.estimate_server_mib(tmp_path / "missing.gguf") == vram.UNKNOWN_SERVER_MIB
    assert vram.estimate_server_mib(None) == vram.UNKNOWN_SERVER_MIB
