"""Pin how LlamaEmbedder.embed() shortens a text the server refuses.

Written before the readability pass took the one-at-a-time loop out into its own method, so the
split can't change which texts get cut, how often, or which errors go up.
"""
from __future__ import annotations

import pytest

from index import models
from index.models import LlamaEmbedder, ModelError

LIMIT = 400          # The fake server refuses any input longer than this.


@pytest.fixture
def server_calls(monkeypatch):
    """Stand in for the embedding server, refusing long inputs with HTTP 400, and log the calls."""
    calls = []

    def fake_post(url, payload, timeout):
        """Refuse a batch with any long input, or return one vector per input."""
        texts = payload["input"]
        calls.append([len(text) for text in texts])
        if any(len(text) > LIMIT for text in texts):
            raise ModelError(f"{url}: HTTP 400: input exceeds the available context size")
        return {"data": [{"index": position, "embedding": [float(len(text))] * 2048}
                         for position, text in enumerate(texts)]}

    monkeypatch.setattr(models, "_post", fake_post)
    return calls


def test_a_batch_that_fits_goes_in_one_call(server_calls):
    """Check that a batch that fits goes in one call."""
    embedder = LlamaEmbedder("http://127.0.0.1:1", dims=4)
    vectors = embedder.embed(["a" * 10, "b" * 20])
    assert len(vectors) == 2 and embedder.shortened == 0
    assert server_calls == [[10, 20]]


def test_a_refused_batch_goes_one_at_a_time_and_cuts_the_long_text(server_calls):
    """Check that a refused batch goes one at a time and cuts the long text."""
    embedder = LlamaEmbedder("http://127.0.0.1:1", dims=4)
    vectors = embedder.embed(["a" * 10, "b" * 1000, "c" * 30])
    assert len(vectors) == 3
    # 1000 -> 700 -> 489 -> 342: three cuts before it fits.
    assert embedder.shortened == 3
    assert server_calls == [[10, 1000, 30], [10], [1000], [700], [489], [342], [30]]


def test_the_count_starts_again_on_every_call(server_calls):
    """Check that the count starts again on every call."""
    embedder = LlamaEmbedder("http://127.0.0.1:1", dims=4)
    embedder.embed(["b" * 1000])
    embedder.embed(["a" * 10])
    assert embedder.shortened == 0


def test_a_short_text_that_is_refused_raises(monkeypatch):
    """Check that a short text that is refused raises."""
    def refuse(url, payload, timeout):
        """Refuse everything with HTTP 400."""
        raise ModelError(f"{url}: HTTP 400: no")

    monkeypatch.setattr(models, "_post", refuse)
    embedder = LlamaEmbedder("http://127.0.0.1:1", dims=4)
    with pytest.raises(ModelError, match="HTTP 400"):
        embedder.embed(["a" * 1000])
    # 1000 -> 700 -> 489 -> 342 -> 239 -> 167, and 167 is under 200, so it gives up.
    assert embedder.shortened == 5


def test_an_error_that_is_not_a_refusal_raises_at_once(monkeypatch):
    """Check that an error that is not a refusal raises at once."""
    calls = []

    def fail(url, payload, timeout):
        """Fail the way a server that's down fails."""
        calls.append(payload["input"])
        raise ModelError(f"{url}: connection refused")

    monkeypatch.setattr(models, "_post", fail)
    with pytest.raises(ModelError, match="connection refused"):
        LlamaEmbedder("http://127.0.0.1:1", dims=4).embed(["a", "b"])
    assert calls == [["a", "b"]]


def test_a_refusal_in_the_one_at_a_time_pass_that_is_not_http_4_raises(monkeypatch):
    """Check that a refusal in the one at a time pass that is not HTTP 4xx raises."""
    def fail_second(url, payload, timeout):
        """Refuse the batch, then fail the first single input for another reason."""
        if len(payload["input"]) > 1:
            raise ModelError(f"{url}: HTTP 413: too big")
        raise ModelError(f"{url}: HTTP 500: crashed")

    monkeypatch.setattr(models, "_post", fail_second)
    with pytest.raises(ModelError, match="HTTP 500"):
        LlamaEmbedder("http://127.0.0.1:1", dims=4).embed(["a" * 1000, "b"])
