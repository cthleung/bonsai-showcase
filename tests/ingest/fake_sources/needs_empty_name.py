"""Give `needs` an empty name, which is a source that is wrong."""
from __future__ import annotations

from ingest.spec import PullReport, SourceContext, SourceSpec


def pull(context: SourceContext) -> PullReport:
    """Raise, because the runner should have held this source back before it got here."""
    raise AssertionError("a source with a wrong needs was pulled")


SPEC = SourceSpec(needs=("",), pull=pull)
