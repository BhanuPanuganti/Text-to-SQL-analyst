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
NumberCheckOutcome = Literal["passed", "passed_after_retry", "fallback", "skipped"]


def extend_or_reset(left: list | None, right: list | None) -> list:
    """List reducer: append, or clear when a node returns ``None``.

    State persists across turns of a conversation (checkpointer), so per-turn lists
    must be cleared at the start of each turn; plain ``operator.add`` can't do that.
    """
    if right is None:
        return []
    return [*(left or []), *right]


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


class Turn(TypedDict):
    """A finished question, kept so follow-ups can refer back to it."""

    question: str  # resolved, standalone form
    sql: str | None
    columns: list[str]
    preview: list[list[Any]]  # first rows
    answer: str


class FactDict(TypedDict):
    kind: str
    text: str
    numbers: list[float]


class AgentState(TypedDict, total=False):
    """Everything a run accumulates. Each node returns only the keys it changes."""

    # conversation (persists across turns)
    history: Annotated[list[Turn], operator.add]

    # this turn ------------------------------------------------------------------------
    original_question: str  # exactly what the user typed
    question: str  # standalone form + clarifications: what the LLM sees
    interpreted_question: str | None  # follow-up rewritten as a standalone question
    # clarification
    resolved_ambiguities: Annotated[list[str], extend_or_reset]
    clarified: bool
    # link_schema
    linked_tables: list[str]
    glossary_terms: list[str]
    schema_widened: bool
    # generate_sql / repair
    raw_sql: str | None
    fatal: bool  # unrecoverable (LLM outage): skip repair
    # guard
    sql: str | None
    limit_enforced: bool
    # execute / check_result
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool
    empty_verified: bool
    # repair loop
    attempts: Annotated[list[Attempt], extend_or_reset]
    repair_count: int
    # analyze / narrate / verify / chart
    facts: list[FactDict]
    caveats: list[str]
    allowed_numbers: list[float]
    narrative: str | None
    narrate_attempts: int
    number_check: dict[str, Any] | None  # {"outcome", "unsupported", "checked"}
    chart: dict[str, Any] | None  # ChartSpec as a dict
    chart_json: str | None  # Plotly figure JSON, if the chart has a figure
    # outcome
    status: Status
    error: str | None
    answer: str
    llm_calls: Annotated[list[LLMCall], extend_or_reset]


# Per-turn keys and their "fresh turn" values, applied by the start_turn node.
TURN_RESET: dict[str, Any] = {
    "interpreted_question": None,
    "resolved_ambiguities": None,
    "clarified": False,
    "linked_tables": [],
    "glossary_terms": [],
    "schema_widened": False,
    "raw_sql": None,
    "fatal": False,
    "sql": None,
    "limit_enforced": False,
    "columns": [],
    "rows": [],
    "truncated": False,
    "empty_verified": False,
    "attempts": None,
    "repair_count": 0,
    "facts": [],
    "caveats": [],
    "allowed_numbers": [],
    "narrative": None,
    "narrate_attempts": 0,
    "number_check": None,
    "chart": None,
    "chart_json": None,
    "status": "error",
    "error": None,
    "answer": "",
    "llm_calls": None,
}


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
    history_turns: int = 3  # previous turns shown to the follow-up rewriter
