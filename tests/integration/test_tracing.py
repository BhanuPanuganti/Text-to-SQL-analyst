"""Cost metering and Langfuse trace structure, exported to memory (no network)."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from sql_analyst.agent.graph import ask, build_graph, create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.llm.client import FakeLLM, LLMError
from sql_analyst.llm.cost import Price, cost_usd, parse_prices
from sql_analyst.llm.metered import MeteredClient
from sql_analyst.observability import LangfuseTracer, Tracer, brief

pytestmark = pytest.mark.integration

SQL = "```sql\nSELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status\n```"


def test_cost_and_price_parsing(monkeypatch) -> None:
    prices = {"m": Price(0.15, 0.60)}
    assert cost_usd("m", 1_000_000, 500_000, prices) == pytest.approx(0.45)
    assert cost_usd("unknown", 10, 10, prices) is None
    assert parse_prices("a/b=0.33/0.71, c=1/2") == {"a/b": Price(0.33, 0.71), "c": Price(1, 2)}
    with pytest.raises(ValueError, match="model=input/output"):
        parse_prices("oops")


def test_metered_client_adds_cost() -> None:
    client = MeteredClient(FakeLLM(["hello world"]), {"fake": Price(1.0, 2.0)})
    resp = client.complete("sys", "one two three")
    assert resp.cost_usd == pytest.approx((4 * 1.0 + 2 * 2.0) / 1_000_000)
    assert client.name == "fake"


def test_brief_shrinks_large_values() -> None:
    out = brief({"rows": list(range(50)), "sql": "x" * 5000, "n": 3})
    assert out["rows"] == "<50 items>" and out["n"] == 3
    assert out["sql"].endswith("<1000 more chars>")


@pytest.fixture
def traced(mini_db_path: Path):
    from langfuse import Langfuse

    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid.uuid4().hex}",  # Langfuse caches one client per key
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",  # never contacted: spans go to the exporter
        span_exporter=exporter,
    )
    settings = Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
    )
    yield settings, LangfuseTracer(client), exporter, client
    client.shutdown()


def test_trace_tree(traced, monkeypatch) -> None:
    settings, tracer, exporter, client = traced
    monkeypatch.setenv("ANALYST_PRICES", "fake=1/2")
    fake = FakeLLM([SQL, "2 of 3 orders were delivered."])
    graph = build_graph(create_deps(settings, llm=fake, tracer=tracer))
    resp = ask(graph, "Orders by status")
    client.flush()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    root = spans["ask"]
    assert resp.trace_id == format(root.context.trace_id, "032x")
    assert all(s.context.trace_id == root.context.trace_id for s in spans.values())
    for node in ("start_turn", "generate_sql", "guard", "execute", "narrate", "respond"):
        assert spans[node].parent.span_id == root.context.span_id, node

    llm_spans = [s for s in exporter.get_finished_spans() if s.name == "llm"]
    parents = {s.parent.span_id for s in llm_spans}
    assert parents == {spans["generate_sql"].context.span_id, spans["narrate"].context.span_id}
    attrs = dict(llm_spans[0].attributes)
    assert attrs["langfuse.observation.type"] == "generation"
    assert "usage_details" in str(attrs) and "cost_details" in str(attrs)
    assert resp.cost_usd > 0 and all(c["cost_usd"] for c in resp.llm_calls)


def test_llm_error_is_marked_on_the_generation(traced) -> None:
    _, tracer, exporter, client = traced

    class Down:
        name = "down"

        def complete(self, *a, **k):
            raise LLMError("provider down")

    with pytest.raises(LLMError), tracer.observe("ask"):
        MeteredClient(Down(), {}, tracer).complete("s", "p")
    client.flush()
    (llm,) = [s for s in exporter.get_finished_spans() if s.name == "llm"]
    assert dict(llm.attributes).get("langfuse.observation.level") == "ERROR"


def test_noop_tracer_by_default(mini_db_path) -> None:
    from sql_analyst.observability import build_tracer

    assert type(build_tracer(None, None)) is Tracer
    assert type(build_tracer("pk", None)) is Tracer
