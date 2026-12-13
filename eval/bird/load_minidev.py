"""Check a BIRD mini-dev download and print what it contains.

    python eval/bird/load_minidev.py [data/bird]

Download instructions: src/sql_analyst/evaluation/bird.py. To evaluate:
    python eval/run_eval.py --suite bird --limit 100
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from sql_analyst.config import PROJECT_ROOT
from sql_analyst.evaluation.bird import load_minidev, minidev_paths

DEFAULT_ROOT = PROJECT_ROOT / "data" / "bird"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else DEFAULT_ROOT
    try:
        items = load_minidev(root)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    _, db_dir = minidev_paths(root)
    dbs = Counter(i.db_id for i in items)
    missing = [db for db in dbs if not (db_dir / db / f"{db}.sqlite").exists()]
    print(f"{len(items)} questions over {len(dbs)} databases")
    print("difficulty:", dict(Counter(i.difficulty for i in items)))
    for db, n in sorted(dbs.items()):
        print(f"  {db:<28} {n:>4}" + ("   MISSING .sqlite" if db in missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
