"""Graph nodes. Each one is a thin adapter: read state, call a pure function, return
the keys it changes. The real logic lives in db/, sql/ and semantic/.

Every node has the signature ``(state, deps) -> dict``; ``graph.py`` binds ``deps``.
"""

from __future__ import annotations

from langgraph.types import interrupt

from querywise.agent.prompts import load_prompt
from querywise.agent.state import AgentDeps, AgentState, Attempt, LLMCall
from querywise.db.connection import connect_readonly
from querywise.db.executor import QueryError, execute_query
from querywise.llm.client import LLMError, LLMResponse
from querywise.semantic.linking import EXCLUDED_FROM_FALLBACK, link_schema
from querywise.sql.extract import extract_sql
from querywise.sql.guard import guard_sql
from querywise.sql.probes import check_empty_result

# Errors that mean the model needed a table/column it wasn't shown.
_SCHEMA_ERROR_MARKERS = (
    "Unknown table",
    "does not exist in the referenced tables",
    "qualified with the wrong table",
    "no such table",
    "no such column",
)


def _llm_call(step: str, resp: LLMResponse) -> LLMCall:
    return LLMCall(
        step=step,
        provider=resp.provider,
        model=resp.model,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        latency_ms=resp.latency_ms,
        fallback_errors=list(resp.fallback_errors),
    )


def _failure(stage, failed_sql: str | None, error: str, **extra) -> dict:
    """State update for a repairable failure: record it in the attempt history."""
    attempt = Attempt(stage=stage, sql=failed_sql, error=error)
    return {"status": "error", "error": error, "attempts": [attempt], **extra}


# ------------------------------------------------------------------------ understanding


def link_schema_node(state: AgentState, deps: AgentDeps) -> dict:
    linked = link_schema(state["question"], deps.schema, deps.glossary)
    return {
        "linked_tables": list(linked.tables),
        "glossary_terms": [t.name for t in linked.terms],
    }


def clarify_node(state: AgentState, deps: AgentDeps) -> dict:
    """Ask the user when the question is ambiguous; otherwise pass straight through.

    ``interrupt()`` pauses the graph and saves its state (checkpointer); the caller gets
    the payload. Resuming with ``Command(resume=answer)`` re-runs this node from the top,
    and this time ``interrupt()`` returns the answer.
    """
    ambiguity = deps.glossary.find_ambiguity(
        state["question"], skip=state.get("resolved_ambiguities", [])
    )
    if ambiguity is None:
        return {"clarified": False}
    answer = interrupt(ambiguity.payload())
    clarification = ambiguity.resolve(str(answer))
    return {
        "question": f"{state['question']}\nClarification: {clarification}",
        "resolved_ambiguities": [ambiguity.name],
        "clarified": True,
    }


# ---------------------------------------------------------------------------- SQL drafts


def _definitions(state: AgentState, deps: AgentDeps) -> str:
    terms = [deps.glossary.get(name) for name in state.get("glossary_terms", [])]
    return deps.glossary.render(terms) or "(none matched)"


def _schema_tables(state: AgentState, deps: AgentDeps) -> list[str]:
    if not state.get("schema_widened"):
        return state["linked_tables"]
    linked = set(state["linked_tables"])
    return [t for t in deps.schema.table_names if t not in EXCLUDED_FROM_FALLBACK or t in linked]


def build_generate_prompt(state: AgentState, deps: AgentDeps) -> tuple[str, str]:
    """(system, user) prompts for SQL generation. Public so tests can inspect it."""
    user = load_prompt("generate_sql_user").format(
        schema=deps.schema.render(_schema_tables(state, deps)),
        definitions=_definitions(state, deps),
        reference_date=deps.glossary.reference_date.isoformat(),
        question=state["question"],
    )
    return load_prompt("generate_sql_system"), user


def build_repair_prompt(state: AgentState, deps: AgentDeps) -> tuple[str, str]:
    attempts = "\n\n".join(
        f"### Attempt {i} (failed at: {a['stage']})\n"
        + (f"```sql\n{a['sql']}\n```\n" if a["sql"] else "(no SQL was produced)\n")
        + f"Problem: {a['error']}"
        for i, a in enumerate(state.get("attempts", []), start=1)
    )
    user = load_prompt("repair_sql_user").format(
        schema=deps.schema.render(_schema_tables(state, deps)),
        definitions=_definitions(state, deps),
        reference_date=deps.glossary.reference_date.isoformat(),
        question=state["question"],
        attempts=attempts,
    )
    system = load_prompt("generate_sql_system") + load_prompt("repair_sql_system")
    return system, user


def _draft(step: str, system: str, user: str, deps: AgentDeps) -> dict:
    try:
        resp = deps.llm.complete(system, user, temperature=0.0, max_tokens=4096)
    except LLMError as exc:
        return {"raw_sql": None, "fatal": True, "status": "error", "error": str(exc)}
    sql = extract_sql(resp.text)
    update: dict = {"raw_sql": sql, "llm_calls": [_llm_call(step, resp)]}
    if sql is None:
        update |= _failure("generate", None, "The reply contained no SQL code block.")
    return update


def generate_sql_node(state: AgentState, deps: AgentDeps) -> dict:
    return _draft("generate_sql", *build_generate_prompt(state, deps), deps)


def repair_node(state: AgentState, deps: AgentDeps) -> dict:
    last_error = state.get("error") or ""
    widen = state.get("schema_widened") or any(m in last_error for m in _SCHEMA_ERROR_MARKERS)
    state = {**state, "schema_widened": widen}
    update = _draft("repair", *build_repair_prompt(state, deps), deps)
    if update.get("fatal"):  # keep the real problem visible, not just the LLM outage
        update["error"] = f"{update['error']} (while repairing: {last_error})"
    return {"repair_count": state.get("repair_count", 0) + 1, "schema_widened": widen, **update}


# ----------------------------------------------------------------------- check and run


def guard_node(state: AgentState, deps: AgentDeps) -> dict:
    raw = state.get("raw_sql") or ""
    result = guard_sql(raw, deps.schema.to_sqlglot(), max_rows=deps.max_rows)
    if result.ok:
        return {"sql": result.sql, "limit_enforced": result.limit_enforced, "error": None}
    return _failure("guard", raw, "The SQL was rejected: " + " ".join(result.errors), sql=None)


def execute_node(state: AgentState, deps: AgentDeps) -> dict:
    # A fresh read-only connection per query: cheap for SQLite, and safe if nodes run
    # on different threads (sqlite3 connections must stay on the thread that made them).
    conn = connect_readonly(deps.db_path)
    try:
        result = execute_query(
            conn, state["sql"], timeout_s=deps.query_timeout_s, max_rows=deps.max_rows
        )
    except QueryError as exc:
        return _failure("execute", state["sql"], f"The query failed: {exc}")
    finally:
        conn.close()
    return {
        "columns": result.columns,
        "rows": result.rows,
        # The guard's LIMIT stops SQLite at max_rows, so the executor can't see an
        # extra row; a full page under a guard-imposed limit may have been cut off.
        "truncated": result.truncated
        or (state.get("limit_enforced", False) and len(result.rows) >= deps.max_rows),
        "status": "ok" if result.rows else "empty",
        "error": None,
    }


def looks_empty(rows: list[tuple]) -> bool:
    """No rows, or the single row an aggregate returns over nothing: SUM/AVG -> NULL,
    COUNT -> 0. A bad filter value hides behind both."""
    if not rows:
        return True
    return len(rows) == 1 and all(v is None or v == 0 for v in rows[0])


def check_result_node(state: AgentState, deps: AgentDeps) -> dict:
    """Empty-looking result: genuine (all filter values exist) or a bad filter (repair)?"""
    if state.get("status") == "error" or not looks_empty(state.get("rows", [])):
        return {}
    conn = connect_readonly(deps.db_path)
    try:
        findings = check_empty_result(conn, state["sql"], deps.schema.to_sqlglot())
    finally:
        conn.close()
    if not findings:
        return {"empty_verified": True}
    what = "no rows" if not state.get("rows") else "only empty/zero values"
    error = f"The query returned {what}. " + " ".join(f.message() for f in findings)
    return _failure("empty_check", state["sql"], error)


def respond_node(state: AgentState, deps: AgentDeps) -> dict:
    """Plain summary. LLM narration of computed insights comes in M3."""
    status = state.get("status", "error")
    if status == "error":
        tried = state.get("repair_count", 0)
        after = f" after {tried} repair attempt{'s' if tried != 1 else ''}" if tried else ""
        return {"answer": f"Sorry, I couldn't answer that{after}. {state.get('error', '')}"}
    if status == "empty":
        return {
            "answer": "No matching records. The query ran and every filter value exists in "
            "the data, so this looks like a genuine empty result."
        }
    n = len(state.get("rows", []))
    more = f" (showing the first {n}; there may be more)" if state.get("truncated") else ""
    return {"answer": f"Found {n} row{'s' if n != 1 else ''}{more}."}
