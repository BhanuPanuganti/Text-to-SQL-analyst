"""BIRD mini-dev (SQLite): generalization beyond Olist, always reported separately.

Download (manually, ~1 GB unzipped) from https://github.com/bird-bench/mini_dev and
unzip so that this exists:

    data/bird/MINIDEV/mini_dev_sqlite.json
    data/bird/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite

How the agent runs on BIRD: no Olist glossary, no Olist examples (they would leak
domain knowledge the other way and mean nothing here), the whole schema of each
database, BIRD's "evidence" hint given with the question (BIRD's standard setting),
repair and empty-result checks on, narration off.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path

from sql_analyst.agent.state import AgentDeps
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.schema import introspect
from sql_analyst.evaluation.items import EvalItem
from sql_analyst.evaluation.metrics import EvalRecord
from sql_analyst.evaluation.runner import run
from sql_analyst.llm.client import LLMClient
from sql_analyst.observability import Tracer
from sql_analyst.semantic.glossary import Glossary

DIFFICULTY = {"simple": "easy", "moderate": "medium", "challenging": "hard"}


def minidev_paths(root: Path) -> tuple[Path, Path]:
    base = root / "MINIDEV" if (root / "MINIDEV").exists() else root
    return base / "mini_dev_sqlite.json", base / "dev_databases"


def load_minidev(root: Path) -> list[EvalItem]:
    questions, _ = minidev_paths(root)
    if not questions.exists():
        raise FileNotFoundError(
            f"{questions} not found. Download BIRD mini-dev (see "
            "src/sql_analyst/evaluation/bird.py) and unzip it into data/bird/."
        )
    raw = json.loads(questions.read_text(encoding="utf-8"))
    items = []
    for d in raw:
        evidence = (d.get("evidence") or "").strip()
        items.append(
            EvalItem(
                id=f"bird-{d['question_id']}",
                question=d["question"].strip(),
                gold_sql=d["SQL"].strip().rstrip(";"),
                difficulty=DIFFICULTY.get(d.get("difficulty", ""), "medium"),
                tags=[d["db_id"]],
                reviewed=True,  # BIRD's gold SQL is used as published (it has known noise)
                db_id=d["db_id"],
                evidence=evidence or None,
            )
        )
    return items


def sample(items: list[EvalItem], n: int | None) -> list[EvalItem]:
    """A fixed pseudo-random subset (same every run), so runs are comparable."""
    if not n or n >= len(items):
        return items
    ranked = sorted(items, key=lambda i: hashlib.sha1(i.id.encode()).hexdigest())
    return ranked[:n]


def with_evidence(item: EvalItem) -> EvalItem:
    """BIRD's standard setting: the hint is given together with the question."""
    if not item.evidence:
        return item
    return item.model_copy(update={"question": f"{item.question}\nHint: {item.evidence}"})


def bird_deps(db_path: Path, llm: LLMClient, tracer: Tracer) -> AgentDeps:
    conn = connect_readonly(db_path)
    try:
        schema = introspect(conn)
    finally:
        conn.close()
    return AgentDeps(
        db_path=db_path,
        schema=schema,
        glossary=Glossary(reference_date=date.today(), terms=(), ambiguities=()),
        llm=llm,
        tracer=tracer,
        examples=None,
        use_glossary=False,
        max_repairs=3,
        check_empty=True,
        narrate=False,
    )


def run_bird_items(
    items: list[EvalItem],
    llm: LLMClient,
    root: Path,
    records_path: Path,
    *,
    tracer: Tracer | None = None,
    delay_s: float = 0.0,
    progress: Callable[[int, int, EvalRecord], None] | None = None,
) -> list[EvalRecord]:
    """Run items database by database (one schema per database), into one records file."""
    _, db_dir = minidev_paths(root)
    by_db: dict[str, list[EvalItem]] = defaultdict(list)
    for item in items:
        by_db[item.db_id or ""].append(with_evidence(item))
    records: list[EvalRecord] = []
    for db_id, db_items in sorted(by_db.items()):
        db_path = db_dir / db_id / f"{db_id}.sqlite"
        deps = bird_deps(db_path, llm, tracer or Tracer())
        print(f"\n-- {db_id}: {len(db_items)} items")
        records += run(db_items, deps, records_path, delay_s=delay_s, progress=progress)
    return records
