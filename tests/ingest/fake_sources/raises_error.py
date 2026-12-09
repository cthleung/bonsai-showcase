"""Raise an error whose message quotes private text, as a made-up source."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec

PRIVATE_TEXT = "the private words of a made-up mail"


def pull(context: SourceContext) -> PullReport:
    """Raise a ValueError that quotes private text, the way a parser's error can."""
    raise ValueError(PRIVATE_TEXT)


SPEC = SourceSpec(needs=(), pull=pull)
