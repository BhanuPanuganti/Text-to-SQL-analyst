"""Run benchmark items through the agent and score them.

One record per item is appended to ``records.jsonl`` as soon as it finishes, so a run
that is interrupted (or rate-limited) can be resumed without redoing finished items.
"""

from __future__ import annotations

import dataclasses
import json
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sql_analyst.agent.graph import AgentResponse, answer_clarification, ask, build_graph
from sql_analyst.agent.state import AgentDeps
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.executor import QueryError, execute_query
from sql_analyst.evaluation.compare import compare_results
from sql_analyst.evaluation.items import EvalItem
from sql_analyst.evaluation.metrics import EvalRecord, FailureCategory

GOLD_MAX_ROWS = 100_000
GOLD_TIMEOUT_S = 60.0
MAX_CLARIFICATIONS = 3

# The ablation ladder: each step adds one component to the previous one.
ABLATIONS: dict[str, dict[str, Any]] = {
    "baseline": {"use_glossary": False, "use_examples": False, "max_repairs": 0,
                 "check_empty": False},
    "+glossary": {"use_glossary": True, "use_examples": False, "max_repairs": 0,
                  "check_empty": False},
    "+examples": {"use_glossary": True, "use_examples": True, "max_repairs": 0,
                  "check_empty": False},
    "+repair": {"use_glossary": True, "use_examples": True, "max_repairs": 3,
                "check_empty": False},
    "full": {"use_glossary": True, "use_examples": True, "max_repairs": 3, "check_empty": True},
}  # fmt: skip


def configure(deps: AgentDeps, config: str, *, narrate: bool = True) -> AgentDeps:
    """``deps`` with the switches of one ablation step applied.

    ``+examples`` is meaningless without examples and refuses to run; later steps use
    them when loaded (the report says whether they were).
    """
    switches = dict(ABLATIONS[config])
    use_examples = switches.pop("use_examples")
    if config == "+examples" and deps.examples is None:
        raise ValueError(
            f"config {config!r} needs retrieved examples, but none are loaded "
            "(export reviewed dev items and install the [embeddings] extra)"
        )
    return dataclasses.replace(
        deps, **switches, examples=deps.examples if use_examples else None, narrate=narrate
    )


def check_no_leakage(items: Sequence[EvalItem], deps: AgentDeps, split: str) -> None:
    """Test items must never be retrievable as examples."""
    if split != "test" or deps.examples is None:
        return
    leaked = sorted(deps.examples.ids & {i.id for i in items})
    if leaked:
        raise ValueError(f"test items are in the example index: {leaked[:10]}")


@dataclass(frozen=True)
class GoldResult:
    columns: list[str]
    rows: list[tuple]
    error: str | None = None


def run_gold(db_path: Path, sql: str) -> GoldResult:
    conn = connect_readonly(db_path)
    try:
        result = execute_query(conn, sql, timeout_s=GOLD_TIMEOUT_S, max_rows=GOLD_MAX_ROWS)
    except QueryError as exc:
        return GoldResult([], [], f"gold SQL failed: {exc}")
    finally:
        conn.close()
    if result.truncated:
        return GoldResult([], [], f"gold result has more than {GOLD_MAX_ROWS} rows")
    return GoldResult(result.columns, result.rows)


def _ask_with_clarifications(graph, item: EvalItem) -> tuple[AgentResponse, bool, float]:
    """Ask, answering clarifying questions as the benchmark item says."""
    resp = ask(graph, item.question)
    elapsed = resp.elapsed_ms
    asked = False
    for _ in range(MAX_CLARIFICATIONS):
        if resp.status != "needs_clarification":
            break
        asked = True
        # A non-ambiguous item has no expected answer: take the first option, as a
        # user who didn't care would.
        options = (resp.clarification or {}).get("options") or ["1"]
        reply = item.expected_clarification or options[0]
        resp = answer_clarification(graph, resp.thread_id, reply)
        elapsed += resp.elapsed_ms
    return resp, asked, elapsed


_LLM_OUTAGE = ("LLM providers failed", "returned an empty response", "ran out of scripted")


def _failure(
    item: EvalItem, resp: AgentResponse, asked: bool, correct: bool, reason: str
) -> FailureCategory | None:
    if correct:
        return None
    if resp.status == "needs_clarification":
        return "clarification_loop"
    error = resp.error or ""
    if resp.status == "error" and any(m in error for m in _LLM_OUTAGE):
        return "llm_unavailable"  # first: an unanswered item must be retried on --resume
    if item.ambiguous and not asked:
        return "missed_clarification"
    if resp.status == "error":
        last = resp.attempts[-1]["stage"] if resp.attempts else ""
        return "guard_rejected" if last in ("guard", "generate") else "sql_error"
    if reason.startswith("row count"):
        if not resp.rows:
            return "wrong_empty"
        if item.empty_expected:
            return "unexpected_rows"
        return "wrong_row_count"
    if "columns vs gold" in reason:
        return "wrong_columns"
    return "wrong_values"


def evaluate_item(graph, item: EvalItem, gold: GoldResult) -> EvalRecord:
    base = {
        "id": item.id,
        "question": item.question,
        "difficulty": item.difficulty,
        "tags": item.tags,
        "ambiguous": item.ambiguous,
        "empty_expected": item.empty_expected,
        "db_id": item.db_id,
        "gold_sql": item.gold_sql,
        "gold_row_count": len(gold.rows),
    }
    start = time.perf_counter()
    try:
        resp, asked, elapsed = _ask_with_clarifications(graph, item)
    except Exception as exc:  # a bug in the agent: record it, keep the run going
        return EvalRecord(
            **base,
            status="crash",
            failure="crash",
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}",
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    executed = resp.status in ("ok", "empty")
    if executed:
        cmp = compare_results(resp.rows, gold.rows, len(resp.columns), len(gold.columns))
    else:
        cmp = None
    correct = bool(cmp and cmp.relaxed)
    bird_ex = (
        executed and set(map(tuple, resp.rows)) == set(map(tuple, gold.rows))
        if item.db_id
        else None
    )
    reason = cmp.reason if cmp else (resp.error or resp.status)
    calls = resp.llm_calls
    check = resp.number_check or {}
    return EvalRecord(
        **base,
        status=resp.status,
        asked_clarification=asked,
        pred_sql=resp.sql,
        pred_row_count=len(resp.rows),
        exact=bool(cmp and cmp.exact),
        bird_ex=bird_ex,
        relaxed=correct,
        reason=reason[:500],
        failure=_failure(item, resp, asked, correct, reason),
        error=resp.error,
        repair_count=resp.repair_count,
        failed_attempts=len(resp.attempts),
        number_check=check.get("outcome"),
        llm_errors=[
            *(e for c in calls for e in c.get("fallback_errors") or []),
            *([check["error"]] if check.get("error") else []),
        ],
        llm_calls=len(calls),
        input_tokens=sum(c.get("input_tokens") or 0 for c in calls),
        output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
        cost_usd=resp.cost_usd,
        latency_ms=elapsed,
        trace_id=resp.trace_id,
    )


def load_records(path: Path) -> list[EvalRecord]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [EvalRecord.model_validate_json(line) for line in f if line.strip()]


RETRY_FAILURES = {"llm_unavailable", "crash"}  # redone on --resume


def run(
    items: Iterable[EvalItem],
    deps: AgentDeps,
    records_path: Path,
    *,
    gold_db: Callable[[EvalItem], Path] | None = None,
    delay_s: float = 0.0,
    progress: Callable[[int, int, EvalRecord], None] | None = None,
) -> list[EvalRecord]:
    """Evaluate ``items``, appending to ``records_path``; finished items are skipped.

    ``gold_db`` picks the database for an item's gold SQL (BIRD has many); by default
    the agent's own database.
    """
    items = list(items)
    previous = [r for r in load_records(records_path) if r.failure not in RETRY_FAILURES]
    done = {r.id for r in previous}
    if len(previous) != len(load_records(records_path)):
        # Rewrite without the records we are about to redo.
        _write_records(records_path, previous)
    graph = build_graph(deps)
    records = list(previous)
    todo = [i for i in items if i.id not in done]
    for n, item in enumerate(todo, 1):
        gold = run_gold(gold_db(item) if gold_db else deps.db_path, item.gold_sql)
        if gold.error:
            record = EvalRecord(
                id=item.id, question=item.question, difficulty=item.difficulty,
                status="invalid", reason=gold.error, gold_sql=item.gold_sql,
            )  # fmt: skip
        else:
            record = evaluate_item(graph, item, gold)
        records.append(record)
        with records_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(record.model_dump_json() + "\n")
        if progress:
            progress(n, len(todo), record)
        if delay_s and n < len(todo):
            time.sleep(delay_s)
    deps.tracer.flush()
    wanted = {i.id for i in items}
    return [r for r in records if r.id in wanted]


def _write_records(path: Path, records: Sequence[EvalRecord]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def scored(records: Sequence[EvalRecord]) -> list[EvalRecord]:
    """Records that count toward metrics (items with a broken gold query don't)."""
    return [r for r in records if r.status != "invalid"]


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
