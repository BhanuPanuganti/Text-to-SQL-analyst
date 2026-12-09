"""Graph nodes. Each one is a thin adapter: read state, call a pure function, return
the keys it changes. The real logic lives in db/, sql/ and semantic/.

Every node has the signature ``(state, deps) -> dict``; ``graph.py`` binds ``deps``.
"""

from __future__ import annotations

from querywise.agent.prompts import load_prompt
from querywise.agent.state import AgentDeps, AgentState, LLMCall
from querywise.db.connection import connect_readonly
from querywise.db.executor import QueryError, execute_query
from querywise.llm.client import LLMError, LLMResponse
from querywise.semantic.linking import link_schema
from querywise.sql.extract import extract_sql
from querywise.sql.guard import guard_sql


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


def link_schema_node(state: AgentState, deps: AgentDeps) -> dict:
    linked = link_schema(state["question"], deps.schema, deps.glossary)
    return {
        "linked_tables": list(linked.tables),
        "glossary_terms": [t.name for t in linked.terms],
    }


def build_generate_prompt(state: AgentState, deps: AgentDeps) -> tuple[str, str]:
    """(system, user) prompts for SQL generation. Public so tests can inspect it."""
    terms = [deps.glossary.get(name) for name in state.get("glossary_terms", [])]
    definitions = deps.glossary.render(terms) or "(none matched)"
    user = load_prompt("generate_sql_user").format(
        schema=deps.schema.render(state["linked_tables"]),
        definitions=definitions,
        reference_date=deps.glossary.reference_date.isoformat(),
        question=state["question"],
    )
    return load_prompt("generate_sql_system"), user


def generate_sql_node(state: AgentState, deps: AgentDeps) -> dict:
    system, user = build_generate_prompt(state, deps)
    try:
        resp = deps.llm.complete(system, user, temperature=0.0, max_tokens=4096)
    except LLMError as exc:
        return {"raw_sql": None, "status": "error", "error": str(exc)}

    sql = extract_sql(resp.text)
    update: dict = {"raw_sql": sql, "llm_calls": [_llm_call("generate_sql", resp)]}
    if sql is None:
        update |= {"status": "error", "error": "The model's reply contained no SQL."}
    return update


def guard_node(state: AgentState, deps: AgentDeps) -> dict:
    result = guard_sql(state["raw_sql"] or "", deps.schema.to_sqlglot(), max_rows=deps.max_rows)
    if result.ok:
        return {"sql": result.sql, "guard_errors": [], "limit_enforced": result.limit_enforced}
    return {
        "sql": None,
        "guard_errors": list(result.errors),
        "status": "error",
        "error": "The generated SQL was rejected: " + " ".join(result.errors),
    }


def execute_node(state: AgentState, deps: AgentDeps) -> dict:
    # A fresh read-only connection per query: cheap for SQLite, and safe if nodes run
    # on different threads (sqlite3 connections must stay on the thread that made them).
    conn = connect_readonly(deps.db_path)
    try:
        result = execute_query(
            conn, state["sql"], timeout_s=deps.query_timeout_s, max_rows=deps.max_rows
        )
    except QueryError as exc:
        return {"status": "error", "error": f"The query failed: {exc}"}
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


def respond_node(state: AgentState, deps: AgentDeps) -> dict:
    """Plain summary for M1. LLM narration of computed insights comes in M3."""
    status = state.get("status", "error")
    if status == "error":
        return {"answer": f"Sorry, I couldn't answer that. {state.get('error', '')}".strip()}
    if status == "empty":
        return {"answer": "The query ran successfully but returned no matching records."}
    n = len(state.get("rows", []))
    more = f" (showing the first {n}; there may be more)" if state.get("truncated") else ""
    return {"answer": f"Found {n} row{'s' if n != 1 else ''}{more}."}
