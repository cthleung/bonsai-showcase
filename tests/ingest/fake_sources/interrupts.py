"""Raise KeyboardInterrupt in the middle of the pull, as a made-up source, the way Ctrl+C does."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec


def pull(context: SourceContext) -> PullReport:
    """Stop the way Ctrl+C stops a run."""
    raise KeyboardInterrupt


SPEC = SourceSpec(needs=(), pull=pull)
