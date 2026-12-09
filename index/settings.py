"""Where the index, the models and llama-server live, and which ports they use.

Everything sits under BONSAI_STATE (~/bonsai-state, say):

    index/index.sqlite        the index (chunks, FTS5, trigram FTS5, sqlite-vec vectors)
    index/queries.jsonl       one line per search
    index/servers.json        the llama-server processes this package started
    models/llama.cpp/         llama-server.exe and its DLLs (the pinned release build)
    models/gguf/              the GGUF model files

Any of these can be pointed elsewhere with an environment variable or a line in the repo .env:
BONSAI_LLAMA_SERVER, BONSAI_EMBED_MODEL, BONSAI_RERANK_MODEL (a path, or `none` to switch reranking
off), BONSAI_EMBED_PORT, BONSAI_RERANK_PORT.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from common import config

# The index stores the first 1024 of Qwen3-Embedding-4B's 2560 dims (the Matryoshka cut).
EMBED_DIMS = 1024
DEFAULT_EMBED_PORT = 8091
DEFAULT_RERANK_PORT = 8092
DEFAULT_EMBED_MODEL = "gguf/Qwen3-Embedding-4B-Q8_0.gguf"
# The reranker is bge-reranker-v2-m3 since an eval on 2026-12-03.
# BONSAI_RERANK_MODEL points it at another file, such as
# /path/to/models/gguf/Qwen3-Reranker-4B.Q8_0.gguf. The value has to be an absolute path:
# load() doesn't put a set value under models/, and the gateway refuses a relative one.
DEFAULT_RERANK_MODEL = "gguf/bge-reranker-v2-m3-Q8_0.gguf"
DEFAULT_LLAMA_SERVER = "llama.cpp/llama-server.exe"

# The query instruction the embedding model expects on a search query.
# Only queries get it. Documents go in plain.
QUERY_INSTRUCT = ("Given a short, loosely worded question from a person about their own past "
                  "conversations, retrieve the chat turns and notes where they talked about it")


@dataclass(frozen=True)
class Settings:
    """Hold the index's paths, model files and ports, from load()."""

    vault: Path
    state: Path
    llama_server: Path
    embed_model: Path
    rerank_model: Path | None          # None switches reranking off.
    embed_port: int = DEFAULT_EMBED_PORT
    rerank_port: int = DEFAULT_RERANK_PORT

    @property
    def index_dir(self) -> Path:
        """Return the folder that holds the index, its logs and servers.json."""
        return self.state / "index"

    @property
    def db_path(self) -> Path:
        """Return the path of the index's SQLite file."""
        return self.index_dir / "index.sqlite"

    @property
    def query_log(self) -> Path:
        """Return the path of queries.jsonl, which gets one line per search."""
        return self.index_dir / "queries.jsonl"

    @property
    def servers_file(self) -> Path:
        """Return the path of servers.json, the record of the servers this package started."""
        return self.index_dir / "servers.json"

    @property
    def embed_url(self) -> str:
        """Return the embedding server's address on this computer."""
        return f"http://127.0.0.1:{self.embed_port}"

    @property
    def rerank_url(self) -> str:
        """Return the reranking server's address on this computer."""
        return f"http://127.0.0.1:{self.rerank_port}"

    @property
    def embed_model_id(self) -> str:
        """Return the name the index records for its embedding model and dims.

        The index keeps it with the vectors, so vectors from two models never mix.
        """
        return f"{self.embed_model.name}@{EMBED_DIMS}"


def _value(values: dict[str, str], key: str, environ: bool = True) -> str:
    """Return one setting, from the environment first unless environ is off, then the .env file."""
    return ((os.environ.get(key) if environ else None) or values.get(key) or "").strip()


def load(env_file: Path | None = None, environ: bool = True) -> Settings:
    """Load the index settings from env_file, the repo .env when none is given.

    Real environment variables win over the file unless `environ=False`. The gateway
    (gateway/server.py) passes that, so only its env file counts.
    """
    settings = config.load(env_file, environ=environ)
    values = config.read_env_file(env_file or config.ENV_FILE)

    def val(key: str) -> str:
        """Return one setting, read the way load() was asked to read them."""
        return _value(values, key, environ)

    models = settings.state / "models"

    def path(key: str, default: str) -> Path:
        """Return the path a setting names, or the default under BONSAI_STATE/models.

        When only the file counts, the path has to be absolute (common/config.py absolute_only).
        """
        raw = val(key)
        if not raw:
            return models / default
        return Path(raw).expanduser() if environ else config.absolute_only(key, raw)

    rerank_raw = val("BONSAI_RERANK_MODEL")
    rerank = (None if rerank_raw.lower() == "none"
              else path("BONSAI_RERANK_MODEL", DEFAULT_RERANK_MODEL))
    return Settings(
        vault=settings.vault,
        state=settings.state,
        llama_server=path("BONSAI_LLAMA_SERVER", DEFAULT_LLAMA_SERVER),
        embed_model=path("BONSAI_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        rerank_model=rerank,
        embed_port=int(val("BONSAI_EMBED_PORT") or DEFAULT_EMBED_PORT),
        rerank_port=int(val("BONSAI_RERANK_PORT") or DEFAULT_RERANK_PORT),
    )
