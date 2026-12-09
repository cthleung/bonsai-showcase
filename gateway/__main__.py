"""Run the MCP server over stdio (see gateway/server.py), from the repo folder or from anywhere.

    python -m gateway [--env-file PATH]                          from the repo folder
    python -I /path/to/bonsai/gateway/__main__.py [--env-file PATH]  from anywhere

The second is the registered form. It runs isolated (`-I`: no PYTHON* environment variables, no
current folder or user site-packages on the import path), so nothing in the calling project's
environment can change what runs. This file then puts the repo folder on the import path itself.
"""
import sys
from pathlib import Path

# Run as a script, this file can't import gateway yet, so it puts the repo folder on the path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
