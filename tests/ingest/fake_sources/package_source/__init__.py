"""Pull nothing, as a made-up source that is a subpackage."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec


def pull(context: SourceContext) -> PullReport:
    """Report that nothing was found."""
    return PullReport()


SPEC = SourceSpec(needs=(), pull=pull)
