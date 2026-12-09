"""Wire the nodes into a LangGraph state machine.

M1 flow (repair, clarification, insights and follow-ups are added in M2-M3):

    link_schema -> generate_sql -> guard -> execute -> respond
                        |            |
                        +-- error ---+--------------> respond
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from querywise.agent import nodes
from querywise.agent.state import AgentDeps, AgentState, LLMCall, Status
from querywise.config import Settings
from querywise.db.connection import connect_readonly
from querywise.db.schema import introspect
from querywise.llm.client import LLMClient, build_client
from querywise.semantic.glossary import load_glossary


def _route_after_generate(state: AgentState) -> str:
    return "respond" if state.get("status") == "error" else "guard"


def _route_after_guard(state: AgentState) -> str:
    return "execute" if state.get("sql") else "respond"


def build_graph(deps: AgentDeps):
    """Compile the graph. ``deps`` is bound into every node with ``functools.partial``."""
    graph = StateGraph(AgentState)
    graph.add_node("link_schema", partial(nodes.link_schema_node, deps=deps))
    graph.add_node("generate_sql", partial(nodes.generate_sql_node, deps=deps))
    graph.add_node("guard", partial(nodes.guard_node, deps=deps))
    graph.add_node("execute", partial(nodes.execute_node, deps=deps))
    graph.add_node("respond", partial(nodes.respond_node, deps=deps))

    graph.add_edge(START, "link_schema")
    graph.add_edge("link_schema", "generate_sql")
    graph.add_conditional_edges("generate_sql", _route_after_generate, ["guard", "respond"])
    graph.add_conditional_edges("guard", _route_after_guard, ["execute", "respond"])
    graph.add_edge("execute", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def create_deps(settings: Settings, llm: LLMClient | None = None) -> AgentDeps:
    """Build shared dependencies: introspect the DB once, load the glossary, pick the LLM."""
    conn = connect_readonly(settings.db_path)
    try:
        schema = introspect(conn)
    finally:
        conn.close()
    glossary = load_glossary(settings.glossary_path)
    unknown = glossary.unknown_tables(schema.table_names)
    if unknown:
        raise ValueError(f"Glossary refers to tables that don't exist: {unknown}")
    return AgentDeps(
        db_path=settings.db_path,
        schema=schema,
        glossary=glossary,
        llm=llm or build_client(settings),
        max_rows=settings.max_rows,
        query_timeout_s=settings.query_timeout_s,
    )


@dataclass(frozen=True)
class AgentResponse:
    question: str
    answer: str
    status: Status
    sql: str | None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    linked_tables: list[str] = field(default_factory=list)
    glossary_terms: list[str] = field(default_factory=list)
    llm_calls: list[LLMCall] = field(default_factory=list)
    elapsed_ms: float = 0.0


def ask(graph, question: str) -> AgentResponse:
    """Run one question through the graph."""
    start = time.perf_counter()
    state: AgentState = graph.invoke({"question": question, "llm_calls": []})
    return AgentResponse(
        question=question,
        answer=state.get("answer", ""),
        status=state.get("status", "error"),
        # Show the executed SQL; fall back to the rejected draft so users can see it.
        sql=state.get("sql") or state.get("raw_sql"),
        columns=state.get("columns", []),
        rows=state.get("rows", []),
        truncated=state.get("truncated", False),
        error=state.get("error"),
        linked_tables=state.get("linked_tables", []),
        glossary_terms=state.get("glossary_terms", []),
        llm_calls=state.get("llm_calls", []),
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )
