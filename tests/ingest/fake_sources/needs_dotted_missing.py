"""Need a dotted name whose parent package isn't installed, as a made-up source."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec

ABSENT_PACKAGE = "zzmadeup_absent"


def pull(context: SourceContext) -> PullReport:
    """Raise, because the runner should have held this source back before it got here."""
    raise AssertionError("a source with a missing package was pulled")


SPEC = SourceSpec(needs=(f"{ABSENT_PACKAGE}.sub",), pull=pull)
