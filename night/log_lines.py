"""Write the one-line text logs the night run and the update keep in BONSAI_STATE."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from common.scrub import scrub_text


def write_line(state, log_name: str, line: str) -> None:
    """Add one stamped, scrubbed line to a log in BONSAI_STATE, and print it for a run by hand."""
    text = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {scrub_text(line.strip())}"
    path = Path(state) / log_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(text, flush=True)
