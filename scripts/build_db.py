"""Build data/olist.db from the Olist CSVs in data/raw/.

Usage:
    python scripts/build_db.py --download      # fetch the CSVs from Kaggle first (45 MB)
    python scripts/build_db.py [--raw-dir data/raw] [--db data/olist.db]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

from sql_analyst.config import get_settings
from sql_analyst.db.build import TABLES, BuildError, build_database
from sql_analyst.db.download import download_csvs


def _print_date_profile(db_path: Path) -> None:
    """Print what's needed to pick the glossary's reference date."""
    conn = sqlite3.connect(db_path)
    try:
        lo, hi = conn.execute(
            "SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp) FROM orders"
        ).fetchone()
        print(f"\nOrder purchase dates: {lo}  ->  {hi}")
        print("Orders per month (last 8 months in the data) -- watch for a sparse tail:")
        rows = conn.execute(
            """
            SELECT strftime('%Y-%m', order_purchase_timestamp) AS month,
                   COUNT(*) AS orders,
                   SUM(order_status = 'delivered') AS delivered
            FROM orders
            GROUP BY month
            ORDER BY month DESC
            LIMIT 8
            """
        ).fetchall()
        for month, orders, delivered in reversed(rows):
            print(f"  {month}  orders={orders:>6,}  delivered={delivered:>6,}")
    finally:
        conn.close()


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=settings.raw_dir)
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--download", action="store_true", help="fetch the CSVs first")
    args = parser.parse_args()

    print(f"Building {args.db} from {args.raw_dir} ...")
    started = time.perf_counter()
    try:
        if args.download:
            download_csvs(args.raw_dir)
        report = build_database(args.raw_dir, args.db)
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Expected files:", *[f"  {t.csv_file}" for t in TABLES], sep="\n", file=sys.stderr)
        return 1

    print(f"Done in {time.perf_counter() - started:.1f}s\n")
    for table, count in report.row_counts.items():
        print(f"  {table:<36} {count:>10,}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    _print_date_profile(args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
