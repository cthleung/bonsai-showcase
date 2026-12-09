"""Need a dotted name whose parent package raises when imported, as a made-up source.

The test puts a package called `zzmadeup_boom` on the path whose import raises. A lookup that
imported the parent would stop the run, and one that only looks it up lets this source be pulled.
"""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec

BOOM_PACKAGE = "zzmadeup_boom"


def pull(context: SourceContext) -> PullReport:
    """Report one item added, without writing anything."""
    return PullReport(items_added=1)


SPEC = SourceSpec(needs=(f"{BOOM_PACKAGE}.sub",), pull=pull)
