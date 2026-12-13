"""FastAPI service: POST /ask, POST /clarify, GET /health.

    uvicorn sql_analyst.api.main:app --port 8000      # interactive docs at /docs

FastAPI turns typed Python functions into HTTP endpoints: request bodies are validated
against the models in ``schemas.py`` and bad ones get a 422 with the reason.

A question the agent couldn't answer is still HTTP 200 with ``status: "error"``; HTTP
errors mean the request itself was wrong or the server broke.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from sql_analyst.agent.graph import (
    AgentResponse,
    answer_clarification,
    ask,
    build_graph,
    create_deps,
)
from sql_analyst.agent.state import AgentDeps
from sql_analyst.api.conversations import Conversations, UnknownConversation
from sql_analyst.api.schemas import AskRequest, AskResponse, ClarifyRequest, HealthResponse
from sql_analyst.config import get_settings

log = logging.getLogger(__name__)


def _cell(value: object) -> object:
    return value.hex() if isinstance(value, bytes) else value


def to_body(resp: AgentResponse) -> AskResponse:
    return AskResponse(
        status=resp.status,
        thread_id=resp.thread_id,
        question=resp.question,
        answer=resp.answer,
        clarification=resp.clarification,
        interpreted_question=resp.interpreted_question,
        sql=resp.sql,
        columns=resp.columns,
        rows=[[_cell(v) for v in row] for row in resp.rows],
        truncated=resp.truncated,
        caveats=resp.caveats,
        chart=resp.chart,
        figure=json.loads(resp.chart_json) if resp.chart_json else None,
        number_check=(resp.number_check or {}).get("outcome"),
        tables=resp.linked_tables,
        glossary_terms=resp.glossary_terms,
        failed_attempts=resp.attempts,
        llm_calls=resp.llm_calls,
        cost_usd=resp.cost_usd,
        elapsed_ms=resp.elapsed_ms,
        trace_id=resp.trace_id,
    )


def create_app(
    make_deps: Callable[[], AgentDeps] | None = None, *, max_conversations: int = 200
) -> FastAPI:
    """Build the service. Tests pass ``make_deps`` to use a FakeLLM and a small database."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        deps = make_deps() if make_deps else create_deps(get_settings())
        if deps.examples is not None:
            deps.examples.search("warm up")  # load the embedding model before the first user
        graph = build_graph(deps)
        app.state.deps = deps
        app.state.graph = graph
        app.state.conversations = Conversations(
            forget=graph.checkpointer.delete_thread, limit=max_conversations
        )
        yield
        deps.tracer.flush()

    app = FastAPI(
        title="Text-to-SQL Analyst",
        description="Ask questions about the Olist e-commerce data in plain English.",
        lifespan=lifespan,
    )

    @app.exception_handler(UnknownConversation)
    def unknown_conversation(request: Request, exc: UnknownConversation) -> JSONResponse:
        return JSONResponse(
            {"detail": "This conversation has expired. Please start a new one."}, status_code=404
        )

    # Plain ``def`` endpoints: the agent blocks, so FastAPI runs each in a worker thread.
    @app.post("/ask")
    def ask_question(body: AskRequest, request: Request) -> AskResponse:
        """Ask a question, or a follow-up when ``thread_id`` is given."""
        state = request.app.state
        thread_id = body.thread_id or uuid.uuid4().hex
        if body.thread_id is None:
            state.conversations.start(thread_id)
        with state.conversations.use(thread_id):
            return to_body(ask(state.graph, body.question, thread_id))

    @app.post("/clarify")
    def clarify(body: ClarifyRequest, request: Request) -> AskResponse:
        """Answer the clarifying question that ``/ask`` came back with."""
        state = request.app.state
        with state.conversations.use(body.thread_id):
            snapshot = state.graph.get_state({"configurable": {"thread_id": body.thread_id}})
            if not snapshot.next:
                raise HTTPException(409, "This conversation isn't waiting for a clarification.")
            return to_body(answer_clarification(state.graph, body.thread_id, body.answer))

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        deps: AgentDeps = request.app.state.deps
        return HealthResponse(
            status="ok",
            tables=len(deps.schema.table_names),
            examples=len(deps.examples) if deps.examples else 0,
            tracing=deps.tracer.enabled,
        )

    return app


app = create_app()
