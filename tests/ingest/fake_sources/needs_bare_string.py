"""Give `needs` as one string and not a tuple, naming a package that isn't installed."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec

STRING_PACKAGE = "zzmadeup_string"


def pull(context: SourceContext) -> PullReport:
    """Raise, because the runner should have held this source back before it got here."""
    raise AssertionError("a source with a missing package was pulled")


SPEC = SourceSpec(needs=STRING_PACKAGE, pull=pull)  # type: ignore[arg-type]
