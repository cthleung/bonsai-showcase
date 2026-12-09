"""Need a package that is always there (the standard library's json), as a made-up source."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec


def pull(context: SourceContext) -> PullReport:
    """Report one item added, without writing anything."""
    return PullReport(items_added=1)


SPEC = SourceSpec(needs=("json",), pull=pull)
