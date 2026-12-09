"""Create the vault's missing PARA folders and note templates, never overwriting a file.

That makes it safe to re-run.

    python -m vault.make_folders            # the vault from .env
    python -m vault.make_folders --dry-run  # say what it would make
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import config
from common.notes import write_text_atomic
from common.scrub import scrub_text
from vault.templates import FOLDERS, TEMPLATES, TEMPLATES_DIR


def make(vault_root: Path, dry_run: bool = False) -> list[str]:
    """Make the missing folders and templates, and return the vault path of each one.

    On a dry run it makes nothing and returns what it would make.
    """
    vault_root = Path(vault_root)
    if not vault_root.is_dir():
        raise SystemExit(f"vault folder not found: {vault_root}")
    made: list[str] = []
    for folder in FOLDERS:
        path = vault_root / folder
        if not path.is_dir():
            made.append(folder + "/")
            if not dry_run:
                path.mkdir(parents=True, exist_ok=True)
    for name, text in TEMPLATES.items():
        path = vault_root / TEMPLATES_DIR / name
        if path.exists():
            continue
        made.append(f"{TEMPLATES_DIR}/{name}")
        if not dry_run:
            write_text_atomic(path, scrub_text(text))
    return made


def main(argv: list[str] | None = None) -> int:
    """Make the folders and templates in the vault from .env, and print what it made."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = config.load()
    made = make(settings.vault, args.dry_run)
    verb = "would make" if args.dry_run else "made"
    for made_path in made:
        print(f"{verb}: {made_path}")
    if not made:
        print("nothing to do")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
