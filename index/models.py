"""Clients for the two llama-server endpoints, plus the Matryoshka cut.

    emb = LlamaEmbedder("http://127.0.0.1:8091")
    vecs = emb.embed(["chunk text", ...])          # each cut to 1024 dims and re-normalized
    qvec = emb.embed_query("NAS setup")             # gets the query instruction first
    rr = LlamaReranker("http://127.0.0.1:8092")
    scores = rr.rerank("NAS setup", ["doc 1", "doc 2"])   # one relevance score per doc, in order

Anything with the same methods works in their place (the tests use small fakes).
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from typing import Protocol

from index.chunking import est_tokens
from index.localhttp import urlopen
from index.settings import EMBED_DIMS, QUERY_INSTRUCT

RERANK_DOC_TOKENS = 600      # About this many tokens of each candidate go to the reranker.


class Embedder(Protocol):
    """Describe what the index needs from an embedding model, so the tests can pass a fake."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in order."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Return the vector for a search question."""
        ...


class Reranker(Protocol):
    """Describe what a search needs from a reranker, so the tests can pass a fake."""

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Return one relevance score per document, in order."""
        ...


class ModelError(RuntimeError):
    """Say why a model can't be used for this search or build.

    Its server is missing or failing, its reply makes no sense, or the index holds another model's
    vectors.
    """


def cut(vec: list[float], dims: int = EMBED_DIMS) -> list[float]:
    """Keep the first `dims` values and scale them back to length 1.

    Qwen3-Embedding is trained for this cut.
    """
    head = vec[:dims]
    if len(head) < dims:
        raise ModelError(f"embedding has {len(vec)} dims, the index needs {dims}")
    norm = math.sqrt(sum(value * value for value in head)) or 1.0
    return [value / norm for value in head]


def trim_tokens(text: str, tokens: int) -> str:
    """Return the start of `text`, about `tokens` long by the chunker's estimate.

    The estimate counts a CJK character as one token.
    """
    if est_tokens(text) <= tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if est_tokens(text[:mid]) <= tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def query_text(query: str) -> str:
    """Put the query instruction in front of a search question, the way Qwen3 expects it."""
    return f"Instruct: {QUERY_INSTRUCT}\nQuery: {query}"


def _post(url: str, payload: dict, timeout: float) -> dict:
    """Send a JSON request to a model server and return its JSON reply.

    An HTTP, network or JSON failure comes back as a ModelError, so the search can fall back
    without a model.
    """
    http_request = urllib.request.Request(url, json.dumps(payload).encode("utf-8"),
                                          {"Content-Type": "application/json"})
    try:
        with urlopen(http_request, timeout=timeout) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as failure:
        detail = failure.read().decode("utf-8", "replace")[:300]
        raise ModelError(f"{url}: HTTP {failure.code}: {detail}") from None
    except (urllib.error.URLError, OSError) as failure:
        raise ModelError(f"{url}: {failure}") from None
    except ValueError as failure:
        raise ModelError(f"{url}: reply isn't JSON ({failure})") from None
    if not isinstance(data, dict):
        raise ModelError(f"{url}: reply isn't a JSON object")
    return data


class LlamaEmbedder:
    """Embed text with the llama-server embedding endpoint."""

    def __init__(self, url: str, dims: int = EMBED_DIMS, timeout: float = 300.0):
        """Point the client at a server, with the dims to cut each vector to."""
        self.url, self.dims, self.timeout = url.rstrip("/"), dims, timeout
        self.shortened = 0       # How many cuts the last embed() call made to fit the server.

    def _raw(self, texts: list[str]) -> list[list[float]]:
        """Return the server's full-length vectors for the texts, in the order they were sent."""
        data = _post(f"{self.url}/v1/embeddings", {"input": texts}, self.timeout)
        try:
            rows = sorted(data["data"], key=lambda entry: int(entry["index"]))
            vecs = [[float(value) for value in row["embedding"]] for row in rows]
        except (KeyError, TypeError, ValueError) as reply_error:
            raise ModelError(f"{self.url}: odd embeddings reply ({reply_error!r})") from None
        if len(vecs) != len(texts):
            raise ModelError(f"{self.url}: {len(vecs)} embeddings for {len(texts)} inputs")
        return vecs

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one cut vector per text, shortening a text when the server refuses it.

        Any HTTP 4xx reply counts as a refusal, whatever its reason, and a text under 200
        characters is never shortened. The `shortened` count says how many times an input had its
        end cut off, and one input can be cut more than once.
        """
        self.shortened = 0
        try:
            return [cut(vector, self.dims) for vector in self._raw(texts)]
        except ModelError as model_error:
            if "HTTP 4" not in str(model_error):
                raise
        # The batch was refused (usually one input over the slot size, "exceeds the available
        # context size"), so embed one at a time, cutting the end off any input that still fails.
        return [self._embed_shortened(text) for text in texts]

    def _embed_shortened(self, text: str) -> list[float]:
        """Return one text's cut vector, cutting the text's end off each time the server refuses it.

        It gives up once a refused text is under 200 characters, and counts each cut in
        `shortened`.
        """
        while True:
            try:
                return cut(self._raw([text])[0], self.dims)
            except ModelError as model_error:
                if "HTTP 4" not in str(model_error) or len(text) < 200:
                    raise
            text = text[: int(len(text) * 0.7)]
            self.shortened += 1

    def embed_query(self, query: str) -> list[float]:
        """Return the vector for a search question, with the query instruction in front."""
        return self.embed([query_text(query)])[0]


class LlamaReranker:
    """Score documents against a question with the llama-server rerank endpoint."""

    def __init__(self, url: str, timeout: float = 120.0):
        """Point the client at a server."""
        self.url, self.timeout = url.rstrip("/"), timeout

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Return one relevance score per document, in the order the documents came.

        Each document is cut to RERANK_DOC_TOKENS first, and a reply that leaves one out, or
        scores one NaN, is a ModelError.
        """
        if not docs:
            return []
        payload = {"query": query,
                   "documents": [trim_tokens(doc, RERANK_DOC_TOKENS) for doc in docs],
                   "top_n": len(docs)}
        data = _post(f"{self.url}/v1/rerank", payload, self.timeout)
        scores: list[float | None] = [None] * len(docs)
        try:
            for result in data["results"]:
                position = int(result["index"])
                if not 0 <= position < len(docs):
                    raise ValueError(f"index {position} out of range")
                scores[position] = float(result["relevance_score"])
        except (KeyError, TypeError, ValueError) as reply_error:
            raise ModelError(f"{self.url}: odd rerank reply ({reply_error!r})") from None
        if any(score is None or score != score for score in scores):        # A missing doc, or NaN.
            raise ModelError(f"{self.url}: rerank reply doesn't score every document")
        return [float(score) for score in scores]


def reranker_works(reranker: Reranker) -> tuple[bool, float, float]:
    """Check that the reranker scores a relevant document well above a junk one.

    It's the broken-GGUF check from the research note. It returns whether the reranker works,
    then the relevant score and the junk score. bge's scores are raw logits that can be negative,
    so the 0.05 floor relies on the relevant probe scoring above it (bge gave 5.4 against -11.0).
    """
    good, junk = reranker.rerank("how do I set up RAID on my NAS",
                                 ["To set up RAID on a Synology NAS, open Storage Manager, "
                                  "create a storage pool and pick SHR or RAID 5 for the drives.",
                                  "A simple recipe for banana bread with walnuts and brown sugar."])
    return good > junk + 0.1 and good > 0.05, good, junk
