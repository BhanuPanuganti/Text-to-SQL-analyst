"""Benchmark candidates: the LLM drafts, these checks filter, a human reviews.

The generation plan covers the question types the benchmark needs (time series,
categories, geography, sellers, delivery, payments, reviews, hard analytics), plus
ambiguous questions (clarification) and questions whose correct answer is empty.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import sqlglot

from sql_analyst.agent.nodes import looks_empty
from sql_analyst.db.executor import QueryError, execute_query
from sql_analyst.evaluation.items import EvalItem
from sql_analyst.semantic.glossary import Glossary
from sql_analyst.sql.guard import guard_sql
from sql_analyst.sql.probes import check_empty_result


@dataclass(frozen=True)
class Batch:
    topic: str
    count: int
    guidance: str = ""
    kind: str = "normal"  # normal | ambiguous | empty


PLAN: tuple[Batch, ...] = (
    Batch("orders and revenue over time: months, quarters, years, growth, peaks", 25),
    Batch("product categories and products: revenue, units, prices, rankings", 20),
    Batch("customers and geography: states, cities, repeat customers", 20),
    Batch("sellers: revenue, volume, geography, number of categories sold", 20),
    Batch("delivery and logistics: delivery time, late deliveries, freight", 20),
    Batch("payments: payment types, installments, payment values", 15),
    Batch("reviews: scores, comments, relation to delivery delays", 15),
    Batch(
        "hard analytics: window functions, CTEs, running totals, ranks within groups, "
        "month-over-month change, cohorts",
        20,
        "Every question in this batch is hard.",
    ),
    Batch(
        "ambiguous questions",
        20,
        "Each question must be ambiguous in exactly one of the ways listed under "
        "'Known ambiguities', phrased the way a business user would. Set ambiguous=true "
        "and expected_clarification to one option label; the SQL answers that option.",
        kind="ambiguous",
    ),
    Batch(
        "questions whose correct answer is empty",
        15,
        "Each question combines filter values that all exist in the data but never "
        "occur together (e.g. a status, a state and a year), so the correct result has "
        "no rows. Use only values listed in the schema or definitions. Set "
        "empty_expected=true.",
        kind="empty",
    ),
)

_JSON_BLOCK = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def parse_candidates(text: str) -> list[dict[str, Any]]:
    """JSON objects from the LLM reply: a JSON array, or JSON lines, in a code block."""
    blocks = _JSON_BLOCK.findall(text) or [text]
    out: list[dict[str, Any]] = []
    for block in blocks:
        block = block.strip()
        if block.startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                out.extend(d for d in json.loads(block) if isinstance(d, dict))
            continue
        for line in block.splitlines():
            line = line.strip().rstrip(",")
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def normalize(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def _nondeterministic_limit(sql: str) -> bool:
    """A top-level LIMIT without ORDER BY returns arbitrary rows."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return False
    return tree.args.get("limit") is not None and tree.args.get("order") is None


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    row_count: int = 0


def check_candidate(conn, schema, draft: dict[str, Any], *, timeout_s: float = 30.0) -> Verdict:
    """Automatic checks before a human ever sees the candidate."""
    sql = str(draft.get("sql") or "").strip().rstrip(";")
    if not sql or not draft.get("question"):
        return Verdict(False, "missing question or SQL")
    guard = guard_sql(sql, schema, max_rows=1001)
    if not guard.ok:
        return Verdict(False, "guard: " + "; ".join(guard.errors)[:300])
    if _nondeterministic_limit(sql):
        return Verdict(False, "LIMIT without ORDER BY")
    try:
        result = execute_query(conn, sql, timeout_s=timeout_s, max_rows=1001)
    except QueryError as exc:
        return Verdict(False, f"error: {exc}"[:300])
    n = len(result.rows)
    if n > 1000:
        return Verdict(False, "more than 1000 rows", n)
    if draft.get("empty_expected"):
        if not looks_empty(result.rows):
            return Verdict(False, f"expected empty, got {n} rows", n)
        findings = check_empty_result(conn, sql, schema)
        if findings:
            return Verdict(False, "empty because of a bad filter value: " + findings[0].message())
        return Verdict(True, "empty, all filter values exist", n)
    if looks_empty(result.rows):
        return Verdict(False, "empty result", n)
    if draft.get("ambiguous") and not draft.get("expected_clarification"):
        return Verdict(False, "ambiguous without expected_clarification")
    return Verdict(True, f"{n} rows", n)


def to_item(draft: dict[str, Any], item_id: str, verdict: Verdict) -> EvalItem:
    difficulty = draft.get("difficulty") if draft.get("difficulty") in (
        "easy", "medium", "hard") else "medium"  # fmt: skip
    return EvalItem(
        id=item_id,
        question=str(draft["question"]).strip(),
        gold_sql=str(draft["sql"]).strip().rstrip(";"),
        difficulty=difficulty,
        tags=[str(t) for t in draft.get("tags") or []][:6],
        ambiguous=bool(draft.get("ambiguous")),
        expected_clarification=draft.get("expected_clarification") or None,
        empty_expected=bool(draft.get("empty_expected")),
        reviewed=False,
        notes=f"auto-check: {verdict.reason}"
        + (f"; draft note: {draft['notes']}" if draft.get("notes") else ""),
    )


def assign_split(item_id: str, dev_share: int = 3) -> str:
    """Deterministic, reviewer-independent split: 1 in ``dev_share`` goes to dev."""
    return "dev" if int(hashlib.sha1(item_id.encode()).hexdigest(), 16) % dev_share == 0 else (
        "test"
    )  # fmt: skip


def ambiguity_hint(glossary: Glossary, item: EvalItem) -> str | None:
    """Warn the reviewer when the item's ambiguous flag disagrees with the glossary."""
    detected = glossary.find_ambiguity(item.question)
    if item.ambiguous and detected is None:
        return "marked ambiguous, but the glossary would not ask (tests clarification recall)"
    if not item.ambiguous and detected is not None:
        return f"not marked ambiguous, but the glossary would ask about '{detected.name}'"
    return None


def describe_ambiguities(glossary: Glossary) -> str:
    lines = []
    for a in glossary.ambiguities:
        labels = " | ".join(o.label for o in a.options)
        lines.append(f"- {a.name}: triggered by {', '.join(a.triggers)}; options: {labels}")
    return "\n".join(lines)
