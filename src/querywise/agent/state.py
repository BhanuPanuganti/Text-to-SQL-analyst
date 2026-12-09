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
FailureStage = Literal["generate", "guard", "execute", "empty_check"]


class LLMCall(TypedDict):
    step: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    fallback_errors: list[str]  # providers that failed before this one answered


class Attempt(TypedDict):
    """One failed try; the history is shown to the repair step."""

    stage: FailureStage
    sql: str | None
    error: str


class AgentState(TypedDict, total=False):
    """Everything a run accumulates. Each node returns only the keys it changes.

    Keys annotated with ``operator.add`` are appended to instead of overwritten.
    """

    original_question: str  # exactly what the user typed
    question: str  # the question plus any clarifications; what the LLM sees
    # clarification
    resolved_ambiguities: Annotated[list[str], operator.add]
    clarified: bool  # True right after a clarification -> link the schema again
    # link_schema
    linked_tables: list[str]
    glossary_terms: list[str]
    schema_widened: bool  # repair switched to the full schema
    # generate_sql / repair
    raw_sql: str | None  # as extracted from the LLM reply
    fatal: bool  # unrecoverable (LLM outage): skip repair
    # guard
    sql: str | None  # guarded, LIMIT-ed SQL that is executed
    limit_enforced: bool
    # execute / check_result
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool
    empty_verified: bool  # empty result whose filter values all exist
    # repair loop
    attempts: Annotated[list[Attempt], operator.add]
    repair_count: int
    # outcome
    status: Status
    error: str | None
    answer: str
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
    max_repairs: int = 3
