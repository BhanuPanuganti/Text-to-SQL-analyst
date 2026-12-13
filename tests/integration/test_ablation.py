"""Retrieved examples in the prompt, and the ablation switches, with FakeLLM."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from sql_analyst.agent.graph import ask, build_graph, create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.llm.client import FakeLLM

pytestmark = pytest.mark.integration

STATUS_SQL = "```sql\nSELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status\n```"


@pytest.fixture
def settings(mini_db_path: Path) -> Settings:
    return Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
        examples_path=None,
    )


def _graph(settings, fake, **overrides):
    deps = create_deps(settings, llm=fake)
    return build_graph(dataclasses.replace(deps, **overrides))


def _sql_prompts(fake: FakeLLM) -> list[str]:
    return [p for s, p in fake.calls if "single quotes" in s]


def test_retrieved_examples_reach_the_prompt(settings, fake_embedder) -> None:
    faiss = pytest.importorskip("faiss")  # noqa: F841
    from sql_analyst.retrieval.index import Example, ExampleIndex

    index = ExampleIndex(
        [Example("d7", "Number of orders by order status", "SELECT order_status FROM orders")],
        fake_embedder,
    )
    fake = FakeLLM([STATUS_SQL, "2 of 3 orders were delivered."])
    resp = ask(_graph(settings, fake, examples=index), "How many orders per order status?")
    assert resp.status == "ok"
    (prompt,) = _sql_prompts(fake)
    assert "## Similar questions with verified SQL" in prompt
    assert "Q: Number of orders by order status" in prompt


def test_no_examples_section_without_index(settings) -> None:
    fake = FakeLLM([STATUS_SQL, "2 of 3 orders were delivered."])
    ask(_graph(settings, fake), "Orders by status")
    assert "Similar questions" not in _sql_prompts(fake)[0]


def test_baseline_sends_whole_schema_and_never_clarifies(settings) -> None:
    sql = "```sql\nSELECT s.seller_state, COUNT(*) AS n FROM sellers s GROUP BY s.seller_state\n```"
    fake = FakeLLM([sql, "Sellers are in SP and RJ."])
    resp = ask(_graph(settings, fake, use_glossary=False), "Revenue by state")  # ambiguous
    assert resp.status == "ok"  # no clarification asked
    (prompt,) = _sql_prompts(fake)
    assert "TABLE geolocation" in prompt and "TABLE order_payments" in prompt
    assert "(none matched)" in prompt and "Revenue = SUM" not in prompt


def test_without_empty_check_a_bad_filter_is_accepted(settings) -> None:
    bad = "```sql\nSELECT order_id FROM orders WHERE order_status = 'Delivered'\n```"
    fake = FakeLLM([bad])
    resp = ask(_graph(settings, fake, check_empty=False), "Which orders were delivered?")
    assert resp.status == "empty" and resp.repair_count == 0 and len(fake.calls) == 1


def test_without_repair_a_guard_rejection_is_final(settings) -> None:
    fake = FakeLLM(["```sql\nSELECT revenue FROM orders\n```"])
    resp = ask(_graph(settings, fake, max_repairs=0), "Orders by status")
    assert resp.status == "error" and resp.repair_count == 0 and len(fake.calls) == 1
