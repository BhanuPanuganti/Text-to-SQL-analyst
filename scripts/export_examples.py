"""Export reviewed DEV benchmark items as the agent's few-shot examples.

    python scripts/export_examples.py            # eval/olist/dev.jsonl -> retrieval/examples.jsonl

Only the dev split is ever exported: test items must stay unseen by the agent.
An ambiguous item's question carries its clarification, so the SQL matches it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sql_analyst.config import PROJECT_ROOT
from sql_analyst.evaluation.items import load_items

DEV = PROJECT_ROOT / "eval" / "olist" / "dev.jsonl"
OUT = PROJECT_ROOT / "src" / "sql_analyst" / "retrieval" / "examples.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev", type=Path, default=DEV)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if "test" in args.dev.name:
        print("Refusing to export a test split as examples.", file=sys.stderr)
        return 1
    items = load_items(args.dev, reviewed_only=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            question = item.question
            if item.ambiguous:
                question += f" (meaning: {item.expected_clarification})"
            f.write(json.dumps({"id": item.id, "question": question, "sql": item.gold_sql}) + "\n")
    print(f"Exported {len(items)} reviewed dev items to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
