"""Call sys.exit in the middle of the pull, as a made-up source."""
from __future__ import annotations

import sys

from ingest.spec import PullReport, SourceContext, SourceSpec


def pull(context: SourceContext) -> PullReport:
    """Stop the whole process the way a careless parser can."""
    sys.exit(3)


SPEC = SourceSpec(needs=(), pull=pull)
