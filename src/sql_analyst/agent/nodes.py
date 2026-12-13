"""Graph nodes. Each one is a thin adapter: read state, call a pure function, return
the keys it changes. The real logic lives in db/, sql/, semantic/ and analysis/.

Every node has the signature ``(state, deps) -> dict``; ``graph.py`` binds ``deps``.
"""

from __future__ import annotations

import pandas as pd
import sqlglot
from langgraph.types import interrupt

from sql_analyst.agent.prompts import load_prompt
from sql_analyst.agent.state import TURN_RESET, AgentDeps, AgentState, Attempt, LLMCall, Turn
from sql_analyst.analysis.charts import choose_chart, render_chart
from sql_analyst.analysis.insights import compute_insights
from sql_analyst.analysis.number_check import check_numbers
from sql_analyst.db.executor import QueryError, execute_query
from sql_analyst.llm.client import LLMError, LLMResponse
from sql_analyst.semantic.followup import looks_like_followup
from sql_analyst.semantic.linking import EXCLUDED_FROM_FALLBACK, link_schema, names_a_topic
from sql_analyst.sql.extract import extract_sql
from sql_analyst.sql.guard import guard_sql
from sql_analyst.sql.probes import check_empty_result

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
        cost_usd=resp.cost_usd,
    )


def _failure(stage, failed_sql: str | None, error: str, **extra) -> dict:
    """State update for a repairable failure: record it in the attempt history."""
    attempt = Attempt(stage=stage, sql=failed_sql, error=error)
    return {"status": "error", "error": error, "attempts": [attempt], **extra}


# ------------------------------------------------------------------------ understanding


def start_turn_node(state: AgentState, deps: AgentDeps) -> dict:
    """Clear the previous turn's per-turn values (the conversation history stays)."""
    return dict(TURN_RESET)


def _render_history(turns: list[Turn]) -> str:
    blocks = []
    for i, turn in enumerate(turns, 1):
        preview = "\n".join(" | ".join(map(str, row)) for row in turn["preview"])
        blocks.append(
            f"### Turn {i}\nQuestion: {turn['question']}\nSQL: {turn['sql'] or '(none)'}\n"
            f"Result columns: {', '.join(turn['columns']) or '(none)'}\n"
            f"First rows:\n{preview or '(none)'}"
        )
    return "\n\n".join(blocks)


def resolve_followup_node(state: AgentState, deps: AgentDeps) -> dict:
    """Rewrite a follow-up ("what about 2017?") into a standalone question."""
    history = state.get("history", [])[-deps.history_turns :]
    message = state["question"]
    if not history or not looks_like_followup(message):
        return {}
    user = load_prompt("followup_user").format(history=_render_history(history), message=message)
    try:
        resp = deps.llm.complete(load_prompt("followup_system"), user, max_tokens=1024)
    except LLMError:
        return {}  # not fatal: carry on with the message as typed
    rewritten = " ".join(resp.text.strip().strip('"').split())
    update: dict = {"llm_calls": [_llm_call("resolve_followup", resp)]}
    if not rewritten or rewritten == message:
        return update
    # The LLM is told to keep earlier clarifications but sometimes drops one. Don't ask the
    # user the same thing twice: carry over whatever the new question leaves open.
    question, interpreted, kept = rewritten, rewritten, {}
    for ambiguity in deps.glossary.ambiguities if deps.use_glossary else ():
        choice = history[-1]["clarifications"].get(ambiguity.name)
        if choice and ambiguity.applies_to(rewritten):
            kept[ambiguity.name] = choice
            question += f"\nClarification: {choice}"
            interpreted += f" ({ambiguity.label_of(choice)})"
    return update | {
        "question": question,
        "interpreted_question": interpreted,
        "resolved_ambiguities": list(kept),
        "clarifications": kept,
    }


def link_schema_node(state: AgentState, deps: AgentDeps) -> dict:
    if not deps.use_glossary:  # ablation baseline: the whole schema, no definitions
        return {"linked_tables": list(deps.schema.table_names), "glossary_terms": []}
    linked = link_schema(state["question"], deps.schema, deps.glossary)
    return {
        "linked_tables": list(linked.tables),
        "glossary_terms": [t.name for t in linked.terms],
    }


def _needs_a_topic(state: AgentState, deps: AgentDeps) -> bool:
    """An opening message like "what about 2017?": a follow-up with nothing to follow.

    Guessing here makes the LLM invent a report. Longer questions are left alone, because
    they may name a subject in words the glossary doesn't know.
    """
    topic, question = deps.glossary.no_topic, state["question"]
    return (
        topic is not None
        and topic.name not in state.get("resolved_ambiguities", [])
        and not state.get("history")
        and looks_like_followup(question)
        and not names_a_topic(question, deps.schema, deps.glossary)
    )


def clarify_node(state: AgentState, deps: AgentDeps) -> dict:
    """Ask the user when the question is ambiguous; otherwise pass straight through.

    ``interrupt()`` pauses the graph and saves its state (checkpointer); the caller gets
    the payload. Resuming with ``Command(resume=answer)`` re-runs this node from the top,
    and this time ``interrupt()`` returns the answer.
    """
    if not deps.use_glossary:
        return {"clarified": False}
    resolved = state.get("resolved_ambiguities", [])
    ambiguity = deps.glossary.find_ambiguity(state["question"], skip=resolved)
    if ambiguity is None and _needs_a_topic(state, deps):
        ambiguity = deps.glossary.no_topic
    if ambiguity is None:
        return {"clarified": False}
    answer = interrupt(ambiguity.payload())
    clarification = ambiguity.resolve(str(answer))
    return {
        "question": f"{state['question']}\nClarification: {clarification}",
        "resolved_ambiguities": [ambiguity.name],
        "clarifications": state.get("clarifications", {}) | {ambiguity.name: clarification},
        "clarified": True,
    }


def retrieve_examples_node(state: AgentState, deps: AgentDeps) -> dict:
    """Most similar verified dev-set questions, shown to the SQL writer as examples."""
    if deps.examples is None:
        return {"examples": []}
    hits = deps.examples.search(
        state["question"], k=deps.k_examples, original=state.get("original_question")
    )
    return {
        "examples": [
            {"id": h.example.id, "question": h.example.question, "sql": h.example.sql,
             "score": round(h.score, 3)}
            for h in hits
        ]
    }  # fmt: skip


# ---------------------------------------------------------------------------- SQL drafts


def _examples_block(state: AgentState) -> str:
    examples = state.get("examples") or []
    if not examples:
        return ""
    body = "\n\n".join(f"Q: {e['question']}\n```sql\n{e['sql']}\n```" for e in examples)
    return (
        "\n## Similar questions with verified SQL\n"
        "Reuse their patterns where they fit; the question below may differ.\n\n"
        f"{body}\n"
    )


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
        examples=_examples_block(state),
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
        examples=_examples_block(state),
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
    conn = deps.connect(deps.db_path)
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
    if not deps.check_empty:  # ablation: accept empty results unchecked
        return {}
    conn = deps.connect(deps.db_path)
    try:
        findings = check_empty_result(conn, state["sql"], deps.schema.to_sqlglot())
    finally:
        conn.close()
    if not findings:
        return {"empty_verified": True}
    what = "no rows" if not state.get("rows") else "only empty/zero values"
    error = f"The query returned {what}. " + " ".join(f.message() for f in findings)
    return _failure("empty_check", state["sql"], error)


# -------------------------------------------------------------- insights and narration


def _has_own_limit(sql: str | None, limit_enforced: bool) -> bool:
    """True when the query's own LIMIT (not the guard's row cap) cut the result."""
    if not sql or limit_enforced:
        return False
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return False
    return tree.args.get("limit") is not None


def analyze_node(state: AgentState, deps: AgentDeps) -> dict:
    """pandas computes every fact; the LLM only words them later."""
    df = pd.DataFrame(state.get("rows", []), columns=state.get("columns", []))
    insights = compute_insights(
        df,
        truncated=state.get("truncated", False),
        limited=_has_own_limit(state.get("sql"), state.get("limit_enforced", False)),
    )
    return {
        "facts": [
            {"kind": f.kind, "text": f.text, "numbers": [float(n) for n in f.numbers]}
            for f in insights.facts
        ],
        "caveats": list(insights.caveats),
        "allowed_numbers": [float(n) for n in insights.allowed_numbers()],
    }


def _facts_text(state: AgentState) -> str:
    lines = [f"- {f['text']}" for f in state.get("facts", [])]
    lines += [f"- Caveat: {c}" for c in state.get("caveats", [])]
    return "\n".join(lines)


def fallback_narrative(state: AgentState) -> str:
    """Grounded by construction: the facts themselves, lightly joined."""
    facts = [f["text"] for f in state.get("facts", [])][:4]
    text = "Here is what the data shows: " + "; ".join(facts) + "."
    if state.get("caveats"):
        text += " Note: " + state["caveats"][0] + "."
    return text


def narrate_node(state: AgentState, deps: AgentDeps) -> dict:
    attempt = state.get("narrate_attempts", 0) + 1
    user = load_prompt("narrate_user").format(question=state["question"], facts=_facts_text(state))
    check = state.get("number_check") or {}
    if attempt > 1 and check.get("unsupported"):
        user += load_prompt("narrate_retry").format(unsupported=", ".join(check["unsupported"]))
    try:
        resp = deps.llm.complete(load_prompt("narrate_system"), user, temperature=0.2)
    except LLMError as exc:
        return {"narrative": None, "narrate_attempts": attempt, "narrate_error": str(exc)}
    return {
        "narrative": resp.text.strip(),
        "narrate_error": None,
        "narrate_attempts": attempt,
        "llm_calls": [_llm_call("narrate", resp)],
    }


def verify_numbers_node(state: AgentState, deps: AgentDeps) -> dict:
    """Every number in the prose must be backed by a fact; else retry once, then fall
    back to the facts themselves."""
    narrative = state.get("narrative")
    attempts = state.get("narrate_attempts", 1)
    if not narrative:  # LLM unavailable: use the grounded template
        # After a failed first check this is still a failed check; otherwise nothing was checked.
        previous = state.get("number_check") or {"unsupported": [], "checked": 0}
        outcome = "fallback" if previous["unsupported"] else "llm_unavailable"
        return {
            "narrative": fallback_narrative(state),
            "number_check": {**previous, "outcome": outcome, "error": state.get("narrate_error")},
        }
    texts = [f["text"] for f in state.get("facts", [])] + state.get("caveats", [])
    question = f"{state.get('original_question', '')} {state.get('question', '')}"
    result = check_numbers(narrative, state.get("allowed_numbers", []), texts, question)
    if result.passed:
        outcome = "passed" if attempts == 1 else "passed_after_retry"
        return {"number_check": {"outcome": outcome, "unsupported": [], "checked": result.checked}}
    check = {
        "outcome": "failed",
        "unsupported": list(result.unsupported),
        "checked": result.checked,
    }
    if attempts < 2:
        return {"number_check": check}  # router sends it back to narrate once
    return {
        "narrative": fallback_narrative(state),
        "number_check": {**check, "outcome": "fallback"},
    }


def choose_chart_node(state: AgentState, deps: AgentDeps) -> dict:
    df = pd.DataFrame(state.get("rows", []), columns=state.get("columns", []))
    spec = choose_chart(df)
    figure = render_chart(df, spec)
    return {"chart": spec.to_dict(), "chart_json": figure.to_json() if figure else None}


def respond_node(state: AgentState, deps: AgentDeps) -> dict:
    """Final answer, and record the turn so follow-up questions can refer back to it."""
    status = state.get("status", "error")
    if status == "error":
        tried = state.get("repair_count", 0)
        after = f" after {tried} repair attempt{'s' if tried != 1 else ''}" if tried else ""
        answer = f"Sorry, I couldn't answer that{after}. {state.get('error', '')}"
    elif status == "empty":
        answer = (
            "No matching records. The query ran and every filter value exists in "
            "the data, so this looks like a genuine empty result."
        )
    else:
        answer = state.get("narrative") or fallback_narrative(state)
    turn = Turn(
        question=state.get("question", ""),
        sql=state.get("sql"),
        columns=list(state.get("columns", [])),
        preview=[list(r) for r in state.get("rows", [])[:5]],
        answer=answer,
        clarifications=state.get("clarifications", {}),
    )
    return {"answer": answer, "history": [turn]}
