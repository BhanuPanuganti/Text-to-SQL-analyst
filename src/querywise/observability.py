"""Tracing with Langfuse, optional.

Langfuse records each question as a trace: a tree with one span per graph node and one
"generation" per LLM call (prompt, output, tokens, cost, latency). Without Langfuse keys
the agent uses ``Tracer``, which does nothing, so tests and CI need no account.

Keys come from the environment (``.env``):
    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL (default: EU cloud)
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_LANGFUSE_URL = "https://cloud.langfuse.com"
MAX_TEXT = 4000  # characters kept per traced string


class _NoopObservation:
    def update(self, **kwargs: Any) -> _NoopObservation:
        return self


_NOOP = _NoopObservation()


class Tracer:
    """Does nothing. The interface the agent uses; ``LangfuseTracer`` implements it."""

    enabled = False

    @contextmanager
    def observe(self, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        yield _NOOP

    @contextmanager
    def session(self, session_id: str, tags: list[str] | None = None) -> Iterator[None]:
        yield

    def trace_id(self) -> str | None:
        return None

    def flush(self) -> None:
        return None


class LangfuseTracer(Tracer):
    enabled = True

    def __init__(self, client: Any) -> None:
        self.client = client

    @contextmanager
    def observe(self, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        with self.client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
            yield obs

    @contextmanager
    def session(self, session_id: str, tags: list[str] | None = None) -> Iterator[None]:
        from langfuse import propagate_attributes

        with propagate_attributes(session_id=session_id, tags=tags):
            yield

    def trace_id(self) -> str | None:
        return self.client.get_current_trace_id()

    def flush(self) -> None:
        self.client.flush()


def build_tracer(
    public_key: str | None, secret_key: str | None, base_url: str | None = None
) -> Tracer:
    """A Langfuse tracer when both keys are set, else the no-op one."""
    if not (public_key and secret_key):
        return Tracer()
    try:
        from langfuse import Langfuse
    except ImportError:
        log.warning("Langfuse keys are set but the langfuse package is not installed")
        return Tracer()
    client = Langfuse(
        public_key=public_key, secret_key=secret_key, base_url=base_url or DEFAULT_LANGFUSE_URL
    )
    return LangfuseTracer(client)


def brief(value: Any) -> Any:
    """Shrink a state update for a trace: long lists become counts, long text is cut."""
    if isinstance(value, dict):
        return {k: brief(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 10:
            return f"<{len(value)} items>"
        return [brief(v) for v in value]
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + f"... <{len(value) - MAX_TEXT} more chars>"
    return value
