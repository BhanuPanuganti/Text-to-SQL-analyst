"""The full M1 graph, end to end, with FakeLLM (deterministic, no API cost)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from querywise import cli
from querywise.agent.graph import ask, build_graph, create_deps
from querywise.config import PROJECT_ROOT, Settings
from querywise.llm.client import FakeLLM, LLMError

pytestmark = pytest.mark.integration


@pytest.fixture
def settings(mini_db_path: Path) -> Settings:
    return Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "querywise" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
    )


def _run(settings: Settings, llm, question: str):
    graph = build_graph(create_deps(settings, llm=llm))
    return ask(graph, question)


REVENUE_SQL = """```sql
SELECT t.product_category_name_english AS category, ROUND(SUM(oi.price), 2) AS revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p ON p.product_id = oi.product_id
LEFT JOIN product_category_name_translation t
       ON t.product_category_name = p.product_category_name
WHERE o.order_status = 'delivered'
GROUP BY category
ORDER BY revenue DESC
```"""


def test_happy_path_answers_with_sql_and_rows(settings) -> None:
    fake = FakeLLM([REVENUE_SQL])
    resp = _run(settings, fake, "Revenue by product category")

    assert resp.status == "ok", resp.error
    assert resp.columns == ["category", "revenue"]
    assert resp.rows == [("computers_accessories", 118.7), ("health_beauty", 59.98)]
    assert resp.sql.endswith("LIMIT 1000")  # guard added the limit
    assert resp.answer == "Found 2 rows."
    assert [c["step"] for c in resp.llm_calls] == ["generate_sql"]
    assert set(resp.linked_tables) >= {"orders", "order_items", "products"}


def test_prompt_contains_only_linked_schema_and_definitions(settings) -> None:
    fake = FakeLLM([REVENUE_SQL])
    _run(settings, fake, "Revenue by product category")
    system, prompt = fake.calls[0]
    assert "single quotes" in system
    assert "TABLE order_items" in prompt
    assert "TABLE geolocation" not in prompt and "TABLE sellers" not in prompt
    assert "Revenue = SUM(order_items.price)" in prompt  # glossary definition
    assert "Today is 2018-08-31" in prompt
    assert prompt.rstrip().endswith("Revenue by product category")


def test_empty_result_is_a_valid_answer(settings) -> None:
    fake = FakeLLM(["```sql\nSELECT order_id FROM orders WHERE order_status = 'shipped'\n```"])
    resp = _run(settings, fake, "Which orders are shipped?")
    assert resp.status == "empty"
    assert "no matching records" in resp.answer
    assert resp.columns == ["order_id"] and resp.rows == []


def test_guard_rejection_stops_before_execution(settings) -> None:
    fake = FakeLLM(["```sql\nSELECT revenue FROM orders\n```"])
    resp = _run(settings, fake, "Revenue?")
    assert resp.status == "error"
    assert "rejected" in resp.error and "revenue" in resp.error
    assert resp.sql == "SELECT revenue FROM orders"  # the rejected draft is shown
    assert resp.rows == []


def test_malicious_sql_from_llm_is_blocked_and_db_untouched(settings) -> None:
    # e.g. the model followed an injected instruction in a review text
    fake = FakeLLM(["```sql\nDROP TABLE orders\n```"])
    resp = _run(settings, fake, "Summarise the reviews")
    assert resp.status == "error" and "rejected" in resp.error
    conn = sqlite3.connect(settings.db_path)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3
    conn.close()


def test_runtime_sql_error_is_reported(settings) -> None:
    # Passes the guard (unknown functions are not blocked) but SQLite rejects it.
    fake = FakeLLM(["```sql\nSELECT no_such_function(order_id) AS x FROM orders\n```"])
    resp = _run(settings, fake, "Something odd")
    assert resp.status == "error"
    assert "no such function" in resp.error


def test_reply_without_sql(settings) -> None:
    resp = _run(settings, FakeLLM(["Sorry, I can't help with that."]), "Tell me a joke")
    assert resp.status == "error" and "no SQL" in resp.error
    assert resp.sql is None


def test_llm_outage_is_reported_not_raised(settings) -> None:
    class Down:
        name = "down"

        def complete(self, *a, **k):
            raise LLMError("All LLM providers failed")

    resp = _run(settings, Down(), "Revenue?")
    assert resp.status == "error" and "providers failed" in resp.error


def test_truncation_is_flagged(settings) -> None:
    deps = create_deps(settings, llm=FakeLLM(["```sql\nSELECT order_id FROM orders\n```"]))
    graph = build_graph(type(deps)(**{**deps.__dict__, "max_rows": 2}))
    resp = ask(graph, "All orders")
    assert resp.truncated and len(resp.rows) == 2
    assert "there may be more" in resp.answer


def test_explicit_small_limit_is_not_flagged_as_truncated(settings) -> None:
    fake = FakeLLM(["```sql\nSELECT order_id FROM orders LIMIT 2\n```"])
    deps = create_deps(settings, llm=fake)
    graph = build_graph(type(deps)(**{**deps.__dict__, "max_rows": 2}))
    resp = ask(graph, "Any two orders")
    assert len(resp.rows) == 2 and not resp.truncated


def test_cli_renders_answer(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("querywise.agent.graph.build_client", lambda s: FakeLLM([REVENUE_SQL]))
    assert cli.main(["-v", "Revenue by product category"]) == 0
    out = capsys.readouterr().out
    assert "Found 2 rows." in out and "computers_accessories" in out
    assert "generate_sql via fake/fake" in out


def test_cli_setup_error_without_keys(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)  # no API keys
    assert cli.main(["anything"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_cli_shows_fallback_errors(settings, monkeypatch, capsys) -> None:
    from querywise.llm.client import FallbackClient

    class Down:
        name = "groq"

        def complete(self, *a, **k):
            raise TimeoutError("timed out after 30s")

    llm = FallbackClient([Down(), FakeLLM([REVENUE_SQL], name="gemini")])
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("querywise.agent.graph.build_client", lambda s: llm)
    assert cli.main(["-v", "Revenue by product category"]) == 0
    out = capsys.readouterr().out
    assert "via gemini/fake" in out
    assert "fell back after -> groq: TimeoutError: timed out after 30s" in out
