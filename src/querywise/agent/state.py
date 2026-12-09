"""Graph state and the dependencies the nodes share."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from querywise.db.schema import DatabaseSchema
from querywise.llm.client import LLMClient
from querywise.semantic.glossary import Glossary

Status = Literal["ok", "empty", "error"]


class LLMCall(TypedDict):
    step: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    fallback_errors: list[str]  # providers that failed before this one answered


class AgentState(TypedDict, total=False):
    """Everything a run accumulates. Each node returns only the keys it changes."""

    question: str
    # link_schema
    linked_tables: list[str]
    glossary_terms: list[str]
    # generate_sql
    raw_sql: str | None  # as extracted from the LLM reply
    # guard
    sql: str | None  # guarded, LIMIT-ed SQL that is executed
    guard_errors: list[str]
    limit_enforced: bool
    # execute
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool
    # outcome
    status: Status
    error: str | None
    answer: str
    # bookkeeping; ``operator.add`` tells LangGraph to append instead of overwrite
    llm_calls: Annotated[list[LLMCall], operator.add]


@dataclass(frozen=True)
class AgentDeps:
    """Long-lived things built once at startup and shared by every run."""

    db_path: Path
    schema: DatabaseSchema
    glossary: Glossary
    llm: LLMClient
    max_rows: int = 1000
    query_timeout_s: float = 10.0
