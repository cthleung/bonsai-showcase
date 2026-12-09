"""Read made-up.json beside the store and keep each entry as a note item, as a made-up source."""
from __future__ import annotations

import json

from ingest.spec import Item, PullReport, SourceContext, SourceSpec

INPUT_NAME = "made-up.json"
CURSOR = "last_id"


def read_items(context: SourceContext) -> list[Item]:
    """Return one Item for each entry in the made-up input file."""
    rows = json.loads((context.settings.store_dir / INPUT_NAME).read_text(encoding="utf-8"))
    return [Item(item_key=row["id"], kind="note", occurred=row["when"], day=row["when"][:10],
                 text=row["text"], author="made-up-person")
            for row in rows]


def pull(context: SourceContext) -> PullReport:
    """Write the entries and the last id as the cursor, or only count them on a dry run."""
    items = read_items(context)
    if context.dry_run:
        planned = context.catalog.plan_batch(context.source, items)
        return PullReport(items_added=planned.added, items_updated=planned.updated)
    result = context.catalog.write_batch(context.source, items, {CURSOR: items[-1].item_key})
    return PullReport(items_added=result.added, items_updated=result.updated)


SPEC = SourceSpec(needs=(), pull=pull)
