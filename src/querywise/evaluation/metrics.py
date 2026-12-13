"""Per-item eval records and the summary metrics of a run."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

FailureCategory = Literal[
    "missed_clarification",  # ambiguous, but answered without asking
    "llm_unavailable",
    "guard_rejected",  # final SQL never passed the guard
    "sql_error",  # final SQL failed at execution (incl. timeout)
    "wrong_empty",  # returned no rows, gold has rows
    "unexpected_rows",  # gold is empty, prediction is not
    "wrong_row_count",
    "wrong_columns",  # a gold column has no matching predicted column
    "wrong_values",
    "clarification_loop",  # still asking after several answers
    "crash",  # the agent raised; a bug
]


class EvalRecord(BaseModel):
    """What happened on one benchmark item."""

    id: str
    question: str
    difficulty: str
    tags: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    empty_expected: bool = False
    db_id: str | None = None

    status: str  # ok | empty | error | needs_clarification | crash
    asked_clarification: bool = False
    pred_sql: str | None = None
    gold_sql: str = ""
    pred_row_count: int = 0
    gold_row_count: int = 0
    exact: bool = False
    relaxed: bool = False
    bird_ex: bool | None = None  # BIRD's official metric: set equality, no tolerance
    reason: str = ""
    failure: FailureCategory | None = None
    error: str | None = None

    repair_count: int = 0
    failed_attempts: int = 0
    number_check: str | None = None
    llm_errors: list[str] = Field(default_factory=list)  # provider errors, recovered or not
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    trace_id: str | None = None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in 0..100); None for no values."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def summarize(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """All headline metrics of one run. ``relaxed`` is the primary accuracy."""
    n = len(records)
    correct = [r for r in records if r.relaxed]

    by_difficulty: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        groups[r.difficulty].append(r)
    for diff in ("easy", "medium", "hard", *sorted(set(groups) - {"easy", "medium", "hard"})):
        rs = groups.get(diff, [])
        if rs:
            by_difficulty[diff] = {
                "n": len(rs),
                "ex_relaxed": _rate(sum(r.relaxed for r in rs), len(rs)),
                "ex_exact": _rate(sum(r.exact for r in rs), len(rs)),
            }

    needed_repair = [r for r in records if r.failed_attempts > 0]
    repaired = [r for r in needed_repair if r.status in ("ok", "empty")]

    asked = [r for r in records if r.asked_clarification]
    ambiguous = [r for r in records if r.ambiguous]
    tp = sum(r.ambiguous for r in asked)

    narrated = [
        r for r in records if r.number_check in ("passed", "passed_after_retry", "fallback")
    ]
    passed = [r for r in narrated if r.number_check in ("passed", "passed_after_retry")]

    latencies = [r.latency_ms for r in records if r.status != "crash"]
    cost = sum(r.cost_usd for r in records)

    return {
        "n": n,
        "ex_relaxed": _rate(len(correct), n),
        "ex_exact": _rate(sum(r.exact for r in records), n),
        "ex_bird_official": (
            _rate(sum(bool(r.bird_ex) for r in records), n)
            if any(r.bird_ex is not None for r in records)
            else None
        ),
        "by_difficulty": by_difficulty,
        "repair": {
            "needed": len(needed_repair),
            "success_rate": _rate(len(repaired), len(needed_repair)),  # ended with a result
            "correct_rate": _rate(sum(r.relaxed for r in needed_repair), len(needed_repair)),
            "avg_rounds": (
                sum(r.repair_count for r in needed_repair) / len(needed_repair)
                if needed_repair
                else None
            ),
        },
        "clarification": {
            "asked": len(asked),
            "ambiguous": len(ambiguous),
            "precision": _rate(tp, len(asked)),
            "recall": _rate(tp, len(ambiguous)),
        },
        "number_check": {
            "narrated": len(narrated),
            "llm_unavailable": sum(r.number_check == "llm_unavailable" for r in records),
            "pass_rate": _rate(len(passed), len(narrated)),
            "first_try_rate": _rate(
                sum(r.number_check == "passed" for r in narrated), len(narrated)
            ),
        },
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "cost_usd": {
            "total": cost,
            "per_query": cost / n if n else None,
            "per_correct": cost / len(correct) if correct else None,
        },
        "tokens": {
            "input": sum(r.input_tokens for r in records),
            "output": sum(r.output_tokens for r in records),
        },
        "failures": dict(Counter(r.failure for r in records if r.failure).most_common()),
    }
