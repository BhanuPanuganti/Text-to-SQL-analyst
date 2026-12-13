"""Request and response bodies. FastAPI validates against these and documents them."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

MAX_QUESTION_CHARS = 500

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    question: Text
    thread_id: str | None = Field(
        default=None, description="From an earlier response, to ask a follow-up."
    )


class ClarifyRequest(BaseModel):
    thread_id: str
    answer: Text = Field(description="An option's number or label, or free text.")


class Clarification(BaseModel):
    question: str
    options: list[str]


class FailedAttempt(BaseModel):
    stage: str
    sql: str | None
    error: str


class LLMUsage(BaseModel):
    step: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float


class AskResponse(BaseModel):
    status: Literal["ok", "empty", "error", "needs_clarification"]
    thread_id: str
    question: str
    answer: str
    clarification: Clarification | None = None  # set when status is needs_clarification
    interpreted_question: str | None = None  # a follow-up, rewritten to stand alone
    sql: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []
    truncated: bool = False
    caveats: list[str] = []
    chart: dict[str, Any] | None = None  # which chart was picked: kind, x, y, title, note
    figure: dict[str, Any] | None = None  # the Plotly figure, if that chart has one
    number_check: str | None = None
    tables: list[str] = []
    glossary_terms: list[str] = []
    failed_attempts: list[FailedAttempt] = []
    llm_calls: list[LLMUsage] = []
    cost_usd: float = 0.0  # at list price
    elapsed_ms: float = 0.0
    trace_id: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    tables: int
    examples: int  # verified questions available for retrieval; 0 means it is off
    tracing: bool
