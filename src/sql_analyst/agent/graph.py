"""Wire the nodes into a LangGraph state machine.

    start_turn -> resolve_followup -> link_schema -> clarify --(ambiguous: pause,
                                                       |        ask, resume)--> link_schema
            generate_sql -> guard -> execute -> check_result -> analyze
                  |           |         |            |            |
                  +-----------+---------+------------+--> repair (<= max_repairs) -> guard
                                                              |
              narrate -> verify_numbers --(bad number, once)--> narrate
                               |
                         choose_chart -> respond

A checkpointer stores the state of every run under a ``thread_id``. That lets the graph
pause for a clarification and resume later, and lets follow-up questions in the same
thread see the previous turns (``history``).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from sql_analyst.agent import nodes
from sql_analyst.agent.state import AgentDeps, AgentState, Attempt, LLMCall
from sql_analyst.config import Settings
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.schema import introspect
from sql_analyst.llm.client import LLMClient, build_client
from sql_analyst.llm.cost import load_prices
from sql_analyst.llm.metered import MeteredClient
from sql_analyst.observability import Tracer, brief, build_tracer
from sql_analyst.retrieval.index import build_example_index
from sql_analyst.semantic.glossary import load_glossary

# ------------------------------------------------------------------------------ routing


def _route_after_clarify(state: AgentState) -> str:
    return "link_schema" if state.get("clarified") else "retrieve_examples"


def _route_failure(state: AgentState, deps: AgentDeps) -> str:
    return "repair" if state.get("repair_count", 0) < deps.max_repairs else "respond"


def _route_after_draft(state: AgentState, deps: AgentDeps) -> str:
    if state.get("fatal"):
        return "respond"
    return "guard" if state.get("raw_sql") else _route_failure(state, deps)


def _route_after_guard(state: AgentState, deps: AgentDeps) -> str:
    return "execute" if state.get("sql") else _route_failure(state, deps)


def _route_after_execute(state: AgentState, deps: AgentDeps) -> str:
    return _route_failure(state, deps) if state.get("status") == "error" else "check_result"


def _route_after_check(state: AgentState, deps: AgentDeps) -> str:
    return _route_failure(state, deps) if state.get("status") == "error" else "analyze"


def _route_after_analyze(state: AgentState, deps: AgentDeps) -> str:
    if state.get("status") == "ok" and deps.narrate:
        return "narrate"
    return "choose_chart"


def _route_after_verify(state: AgentState) -> str:
    check = state.get("number_check") or {}
    return "narrate" if check.get("outcome") == "failed" else "choose_chart"


def build_graph(deps: AgentDeps, checkpointer=None):
    """Compile the graph. ``deps`` is bound into every node with ``functools.partial``.

    The default in-memory checkpointer lives as long as the compiled graph, which is
    enough for the CLI and tests; the API (M5) can pass a persistent one.
    """
    g = StateGraph(AgentState)
    for name, fn in [
        ("start_turn", nodes.start_turn_node),
        ("resolve_followup", nodes.resolve_followup_node),
        ("link_schema", nodes.link_schema_node),
        ("clarify", nodes.clarify_node),
        ("retrieve_examples", nodes.retrieve_examples_node),
        ("generate_sql", nodes.generate_sql_node),
        ("repair", nodes.repair_node),
        ("guard", nodes.guard_node),
        ("execute", nodes.execute_node),
        ("check_result", nodes.check_result_node),
        ("analyze", nodes.analyze_node),
        ("narrate", nodes.narrate_node),
        ("verify_numbers", nodes.verify_numbers_node),
        ("choose_chart", nodes.choose_chart_node),
        ("respond", nodes.respond_node),
    ]:
        g.add_node(name, partial(_traced_node, name=name, fn=fn, deps=deps))

    g.add_edge(START, "start_turn")
    g.add_edge("start_turn", "resolve_followup")
    g.add_edge("resolve_followup", "link_schema")
    g.add_edge("link_schema", "clarify")
    g.add_conditional_edges("clarify", _route_after_clarify, ["link_schema", "retrieve_examples"])
    g.add_edge("retrieve_examples", "generate_sql")
    draft_targets = ["guard", "repair", "respond"]
    g.add_conditional_edges("generate_sql", partial(_route_after_draft, deps=deps), draft_targets)
    g.add_conditional_edges("repair", partial(_route_after_draft, deps=deps), draft_targets)
    g.add_conditional_edges(
        "guard", partial(_route_after_guard, deps=deps), ["execute", "repair", "respond"]
    )
    g.add_conditional_edges(
        "execute",
        partial(_route_after_execute, deps=deps),
        ["check_result", "repair", "respond"],
    )
    g.add_conditional_edges(
        "check_result", partial(_route_after_check, deps=deps), ["analyze", "repair", "respond"]
    )
    g.add_conditional_edges(
        "analyze", partial(_route_after_analyze, deps=deps), ["narrate", "choose_chart"]
    )
    g.add_edge("narrate", "verify_numbers")
    g.add_conditional_edges("verify_numbers", _route_after_verify, ["narrate", "choose_chart"])
    g.add_edge("choose_chart", "respond")
    g.add_edge("respond", END)
    compiled = g.compile(checkpointer=checkpointer or InMemorySaver())
    compiled.agent_tracer = deps.tracer  # read by ask() to open the root trace
    return compiled


def _traced_node(state: AgentState, *, name: str, fn, deps: AgentDeps) -> dict:
    """Run a node inside its own span. A no-op without Langfuse."""
    with deps.tracer.observe(name) as span:
        update = fn(state, deps)
        span.update(output=brief(update))
        return update


def create_deps(
    settings: Settings, llm: LLMClient | None = None, tracer: Tracer | None = None
) -> AgentDeps:
    """Build shared dependencies: introspect the DB once, load the glossary, pick the LLM.

    The LLM is wrapped so every call carries its cost and, with Langfuse keys set, is
    traced.
    """
    conn = connect_readonly(settings.db_path)
    try:
        schema = introspect(conn)
    finally:
        conn.close()
    glossary = load_glossary(settings.glossary_path)
    unknown = glossary.unknown_tables(schema.table_names)
    if unknown:
        raise ValueError(f"Glossary refers to tables that don't exist: {unknown}")
    if tracer is None:
        tracer = build_tracer(
            settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_base_url
        )
    return AgentDeps(
        db_path=settings.db_path,
        schema=schema,
        glossary=glossary,
        llm=MeteredClient(llm or build_client(settings), load_prices(), tracer),
        max_rows=settings.max_rows,
        query_timeout_s=settings.query_timeout_s,
        tracer=tracer,
        examples=build_example_index(settings.examples_path) if settings.examples_path else None,
    )


# ----------------------------------------------------------------------------- running

ResponseStatus = Literal["ok", "empty", "error", "needs_clarification"]


@dataclass(frozen=True)
class AgentResponse:
    question: str
    answer: str
    status: ResponseStatus
    sql: str | None
    thread_id: str
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    # Set when status == "needs_clarification": {"ambiguity", "question", "options"}
    clarification: dict[str, Any] | None = None
    clarified_question: str | None = None  # question + clarifications, if any
    interpreted_question: str | None = None  # a follow-up rewritten as a standalone question
    facts: list[dict[str, Any]] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    number_check: dict[str, Any] | None = None  # {"outcome", "unsupported", "checked"}
    chart: dict[str, Any] | None = None  # ChartSpec: kind, x, y, series, title, note
    chart_json: str | None = None  # Plotly figure JSON (None for kpi/table/none)
    linked_tables: list[str] = field(default_factory=list)
    glossary_terms: list[str] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    repair_count: int = 0
    llm_calls: list[LLMCall] = field(default_factory=list)
    elapsed_ms: float = 0.0
    trace_id: str | None = None  # Langfuse trace, when tracing is on

    @property
    def cost_usd(self) -> float:
        return sum(c.get("cost_usd") or 0.0 for c in self.llm_calls)


def _to_response(
    state: dict, thread_id: str, start: float, trace_id: str | None = None
) -> AgentResponse:
    interrupts = state.get("__interrupt__")
    clarification = interrupts[0].value if interrupts else None
    question = state.get("original_question", state.get("question", ""))
    asked = state.get("question", question)
    return AgentResponse(
        question=question,
        answer=clarification["question"] if clarification else state.get("answer", ""),
        status="needs_clarification" if clarification else state.get("status", "error"),
        # Show the executed SQL; fall back to the last draft so users can see it.
        sql=None if clarification else (state.get("sql") or state.get("raw_sql")),
        thread_id=thread_id,
        columns=state.get("columns", []),
        rows=state.get("rows", []),
        truncated=state.get("truncated", False),
        error=state.get("error"),
        clarification=clarification,
        clarified_question=asked if asked != question else None,
        interpreted_question=state.get("interpreted_question"),
        facts=state.get("facts", []),
        caveats=state.get("caveats", []),
        number_check=state.get("number_check"),
        chart=state.get("chart"),
        chart_json=state.get("chart_json"),
        linked_tables=state.get("linked_tables", []),
        glossary_terms=state.get("glossary_terms", []),
        attempts=state.get("attempts", []),
        repair_count=state.get("repair_count", 0),
        llm_calls=state.get("llm_calls", []),
        elapsed_ms=(time.perf_counter() - start) * 1000,
        trace_id=trace_id,
    )


def _run_traced(graph, payload, config: dict, name: str, label: str) -> tuple[dict, str | None]:
    """Invoke the graph inside a root trace; returns (state, trace_id)."""
    tracer: Tracer = getattr(graph, "agent_tracer", None) or Tracer()
    thread_id = config["configurable"]["thread_id"]
    with tracer.session(thread_id), tracer.observe(name, as_type="agent", input=label) as root:
        state = graph.invoke(payload, config)
        trace_id = tracer.trace_id()
        interrupts = state.get("__interrupt__")
        root.update(
            output={
                "status": "needs_clarification" if interrupts else state.get("status"),
                "answer": state.get("answer"),
                "sql": state.get("sql"),
            }
        )
    return state, trace_id


def ask(graph, question: str, thread_id: str | None = None) -> AgentResponse:
    """Run one question.

    Pass the ``thread_id`` of an earlier response to continue that conversation:
    follow-ups ("what about 2017?") are then rewritten using the previous turns.
    May come back with ``status == "needs_clarification"``; then call
    ``answer_clarification`` with the same ``thread_id``.
    """
    thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    start = time.perf_counter()
    state, trace_id = _run_traced(
        graph, {"original_question": question, "question": question}, config, "ask", question
    )
    return _to_response(state, thread_id, start, trace_id)


def answer_clarification(graph, thread_id: str, answer: str) -> AgentResponse:
    """Resume a paused run with the user's reply (option number, label or free text)."""
    config = {"configurable": {"thread_id": thread_id}}
    start = time.perf_counter()
    state, trace_id = _run_traced(graph, Command(resume=answer), config, "clarify", answer)
    return _to_response(state, thread_id, start, trace_id)
