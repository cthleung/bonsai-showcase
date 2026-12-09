"""How much VRAM the GPU has free, and how much a llama-server needs before it starts.

The night run (night/run.py) and the gateway (gateway/searching.py) both check the GPU before they
start a server, because another program on the GPU can fill a 16 GB card to about 15 GB, and
a server that can't fit fails slowly instead of saying so. nvidia-smi is the only reader: a
computer without it (the Mac) reads as None, and the callers then go ahead without a check.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

NVIDIA_SMI_QUERY = ["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
MIB = 1024 * 1024
# A 4B Q8_0 model file is 4,081 MiB, and its server measured about 5.2 GB of VRAM with the flags in
# index/server.py (2026-11-19). The rest of that is the context, the batch buffers and the CUDA
# context, so a server needs its model file's size plus this much.
SERVER_OVERHEAD_MIB = 1100
# The 150 MiB was measured on bge-reranker-v2-m3: its server held about 700 MiB of VRAM with a
# 606 MiB model file, under a full batch of 30 candidates of 600 tokens each (2026-12-03).
ENCODER_OVERHEAD_MIB = 150
# The file names ENCODER_OVERHEAD_MIB applies to, matched by the start of the name with case
# ignored. They are exact model names, because BAAI's other bge rerankers (bge-reranker-v2-gemma,
# bge-reranker-v2-minicpm-layerwise) are decoders that need a KV cache.
ENCODER_FILE_PREFIXES = ("bge-reranker-v2-m3", "bge-m3")
# The need for a server whose model file can't be read: the measured 4B server.
UNKNOWN_SERVER_MIB = 5200


def gpu_memory(run=subprocess.run, which=shutil.which,
               timeout: float = 20.0) -> tuple[int, int] | None:
    """Return the MiB used and the MiB in total on the first GPU, or None with no nvidia-smi.

    It raises OSError (or ValueError on output it can't read, or subprocess.TimeoutExpired) when
    nvidia-smi is there but doesn't answer, so each caller decides what an unknown reading means.
    """
    executable = which("nvidia-smi")
    if not executable:
        return None
    options = {}
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    reply = run([executable, *NVIDIA_SMI_QUERY], capture_output=True, text=True, timeout=timeout,
                **options)
    if reply.returncode != 0:
        raise OSError(f"nvidia-smi exited {reply.returncode}")
    first_gpu = reply.stdout.strip().splitlines()[0]
    used, total = (int(float(value)) for value in first_gpu.split(","))
    return used, total


def estimate_server_mib(model: Path | None) -> int:
    """Return the MiB of VRAM a llama-server running this model file takes once it's up.

    The model file's size is the part that changes with the model, so a smaller reranker asks for
    less. A bge-reranker-v2-m3 or bge-m3 file adds the smaller overhead measured on the first. Any
    other file adds the 4B server's overhead, and a file that can't be read gets its whole need.
    """
    try:
        file_mib = Path(model).stat().st_size // MIB
    except (OSError, TypeError):
        return UNKNOWN_SERVER_MIB
    is_encoder = Path(model).name.lower().startswith(ENCODER_FILE_PREFIXES)
    return file_mib + (ENCODER_OVERHEAD_MIB if is_encoder else SERVER_OVERHEAD_MIB)
