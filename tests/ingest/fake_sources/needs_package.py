"""Need a package that doesn't exist, as a made-up source that must never be pulled."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec

MISSING_PACKAGE = "zzmadeup_no_such_package"


def pull(context: SourceContext) -> PullReport:
    """Raise, because the runner should have held this source back before it got here."""
    raise AssertionError("a source with a missing package was pulled")


SPEC = SourceSpec(needs=(MISSING_PACKAGE,), pull=pull)
