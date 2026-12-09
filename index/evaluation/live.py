"""Start the real models for the eval through index/server.py, one at a time, on the PC's GPU.

The configured embedding model and reranker (the ones `python -m index search` uses) run with the
normal settings, so a server `python -m index serve` already started gets reused and is never
stopped. Every other model runs on its own port, with its own bookkeeping folder under
BONSAI_STATE/index/eval-models/<model>, so it never joins or stops the normal servers. An
embedding model other than the configured one also gets its own index in that folder, built or
brought up to date by index/build.py before its questions are embedded, because vectors from two
models can't share one index. That build reads the vault after grep has, so runner.py checks the
new index holds the configured index's notes before any of its setups run.

The tests reach the settings each model gets and the refusals that need no running server (no
model file, no llama-server, an index built by another model). Only the PC runs a real
server, the 0.6B index build and the reranker check, and the runner's tests hand it fake models
with the same three methods instead.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from index import build, store
from index.evaluation.setups import (BGE_RERANKER, LARGE_EMBEDDER, LARGE_RERANKER, SMALL_EMBEDDER,
                                     SMALL_RERANKER, SetupFailed)
from index.models import LlamaEmbedder, LlamaReranker, ModelError, reranker_works
from index.server import Servers, ServerError, StartOptions
from index.settings import Settings

EVAL_EMBED_PORT = 8093
EVAL_RERANK_PORT = 8094
EVAL_MODELS_FOLDER = "eval-models"

# Where each model is looked for under BONSAI_STATE/models unless --model names another file. The
# 0.6B reranker is ggml-org's build, the one that's known to work; most others are broken. The
# 4B reranker has its own entry because it's no longer the configured default (the bge reranker is),
# and BONSAI_RERANK_MODEL can still point the normal servers at it.
MODEL_FILES = {
    SMALL_EMBEDDER: "gguf/Qwen3-Embedding-0.6B-Q8_0.gguf",
    SMALL_RERANKER: "gguf/qwen3-reranker-0.6b-q8_0.gguf",
    LARGE_RERANKER: "gguf/Qwen3-Reranker-4B.Q8_0.gguf",
    BGE_RERANKER: "gguf/bge-reranker-v2-m3-Q8_0.gguf",
}


def list_model_files(index_settings: Settings, overrides: dict[str, Path]) -> dict[str, Path]:
    """Return the model file for every model key, with the embedder and --model applied."""
    models_folder = index_settings.state / "models"
    files = {key: models_folder / relative for key, relative in MODEL_FILES.items()}
    files[LARGE_EMBEDDER] = index_settings.embed_model
    files.update(overrides)
    return files


class LiveModels:
    """Open the indexes and start the models the eval's setups need, one model at a time."""

    def __init__(self, index_settings: Settings, model_files: dict[str, Path], log=print,
                 wait: float = 120.0):
        """Keep the settings, the model file for each key and how long a server gets to start."""
        self.index_settings = index_settings
        self.model_files = model_files
        self.log = log
        self.wait = wait

    def is_configured(self, key: str) -> bool:
        """Say whether a model is the one the normal settings already run."""
        model_file = self.model_files[key]
        return model_file in (self.index_settings.embed_model, self.index_settings.rerank_model)

    def make_model_settings(self, key: str) -> Settings:
        """Return the settings a model's server runs with, and where its own index lives."""
        if self.is_configured(key):
            return self.index_settings
        model_file = self.model_files[key]
        own_state = self.index_settings.index_dir / EVAL_MODELS_FOLDER / key
        return replace(self.index_settings, state=own_state, embed_model=model_file,
                       rerank_model=model_file, embed_port=EVAL_EMBED_PORT,
                       rerank_port=EVAL_RERANK_PORT)

    def check_model_file(self, key: str) -> None:
        """Raise SetupFailed when a model's file isn't on this computer, before a server starts."""
        model_file = self.model_files[key]
        if not model_file.is_file():
            raise SetupFailed(f"no {key} model at {model_file}")

    def open_index(self, embedder_key: str) -> sqlite3.Connection:
        """Open the index whose vectors came from this embedding model, and check they did."""
        model_settings = self.make_model_settings(embedder_key)
        if not model_settings.db_path.exists():
            raise SetupFailed(f"no index at {model_settings.db_path}")
        database = store.connect(model_settings.db_path)
        built_with = store.get_meta(database, "embed_model")
        if built_with and built_with != model_settings.embed_model_id:
            database.close()
            raise SetupFailed(f"the index at {model_settings.db_path} was built with {built_with}, "
                              f"not {model_settings.embed_model_id}")
        return database

    @contextmanager
    def open_embedder(self, embedder_key: str) -> Iterator[LlamaEmbedder]:
        """Start an embedding model, update its own index if it has one, and hand it over."""
        self.check_model_file(embedder_key)
        model_settings = self.make_model_settings(embedder_key)
        with self.start_server(model_settings, "embed") as embed_url:
            embedder = LlamaEmbedder(embed_url)
            if not self.is_configured(embedder_key):
                self.log(f"eval: bringing the {embedder_key} index up to date")
                try:
                    build.build(model_settings, embedder, log=self.log)
                except (build.BuildError, ModelError) as error:
                    reason = f"building the {embedder_key} index failed ({error})"
                    raise SetupFailed(reason) from None
            yield embedder

    @contextmanager
    def open_reranker(self, reranker_key: str) -> Iterator[LlamaReranker]:
        """Start a reranker, check it isn't a broken build, and hand it over."""
        self.check_model_file(reranker_key)
        with self.start_server(self.make_model_settings(reranker_key), "rerank") as rerank_url:
            reranker = LlamaReranker(rerank_url)
            try:
                works, relevant_score, junk_score = reranker_works(reranker)
            except ModelError as error:
                raise SetupFailed(f"the {reranker_key} check failed ({error})") from None
            if not works:
                raise SetupFailed(f"{reranker_key} scored a relevant document {relevant_score:.3g} "
                                  f"and a junk one {junk_score:.3g}, the sign of a broken GGUF")
            yield reranker

    @contextmanager
    def start_server(self, model_settings: Settings, role: str) -> Iterator[str]:
        """Start one llama-server role, hand over its address, and stop it after if this started it.

        A server `python -m index serve` started is used and left running.
        """
        try:
            start_options = StartOptions(keep=False, log=self.log, wait=self.wait)
            with Servers(model_settings, [role], options=start_options) as servers:
                if not servers.up.get(role):
                    log_file = model_settings.index_dir / f"llama-{role}.log"
                    raise SetupFailed(f"the {role} server didn't start (see {log_file})")
                if role == "embed":
                    yield model_settings.embed_url
                else:
                    yield model_settings.rerank_url
        except ServerError as error:
            raise SetupFailed(f"the {role} server: {error}") from None
