"""Delete local AgentOps data (uploaded PDFs, vector index, database). Stop the backend first.

    python scripts/reset_storage.py          # asks for confirmation
    python scripts/reset_storage.py --yes
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

STORAGE = Path(__file__).resolve().parents[1] / "storage"


def main() -> None:
    if "--yes" not in sys.argv:
        answer = input(f"Delete everything in {STORAGE} (uploads, index, database)? [y/N] ")
        if answer.strip().lower() != "y":
            print("Cancelled.")
            return
    for item in STORAGE.iterdir():
        if item.name == ".gitkeep":
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()
    print(f"Storage reset: {STORAGE}")


if __name__ == "__main__":
    main()
