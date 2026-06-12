"""
reset_enroll.py
Remove face database, enrollment crops, and old session/action logs.
Run before a fresh enrollment:

    python -m src.reset_enroll
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent

DB_NPZ = ROOT / "data/db/face_db.npz"
DB_JSON = ROOT / "data/db/face_db.json"
ENROLL_DIR = ROOT / "data/enroll"
SESSIONS_DIR = ROOT / "logs/sessions"
ACTIONS_DIR = ROOT / "logs/actions"


def _rm_path(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def reset_enrollment_data() -> None:
    removed: list[str] = []

    for path in (DB_NPZ, DB_JSON):
        if _rm_path(path):
            removed.append(str(path.relative_to(ROOT)))

    if ENROLL_DIR.exists():
        for child in ENROLL_DIR.iterdir():
            if _rm_path(child):
                removed.append(str(child.relative_to(ROOT)))

    for pattern in ("*_history_*.txt",):
        for path in ROOT.glob(pattern):
            if _rm_path(path):
                removed.append(str(path.relative_to(ROOT)))

    for log_dir in (SESSIONS_DIR, ACTIONS_DIR):
        if log_dir.exists():
            for child in log_dir.iterdir():
                if _rm_path(child):
                    removed.append(str(child.relative_to(ROOT)))

    if removed:
        print("Removed:")
        for item in removed:
            print(f"  - {item}")
    else:
        print("Nothing to remove — already clean.")

    ENROLL_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/db").mkdir(parents=True, exist_ok=True)
    print("\nReady for fresh enrollment: python -m src.enroll")


def main() -> None:
    reset_enrollment_data()


if __name__ == "__main__":
    main()
