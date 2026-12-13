"""The full graph, end to end, with FakeLLM (deterministic, no API cost)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sql_analyst import cli
from sql_analyst.agent.graph import answer_clarification, ask, build_graph, create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.llm.client import FakeLLM, LLMError

pytestmark = pytest.mark.integration


@pytest.fixture
def settings(mini_db_path: Path) -> Settings:
    return Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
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
    narration = "Computers accessories led with R$118.70, about 66% of the total."
    fake = FakeLLM([REVENUE_SQL, narration])
    resp = _run(settings, fake, "Revenue by product category")

    assert resp.status == "ok", resp.error
    assert resp.columns == ["category", "revenue"]
    assert resp.rows == [("computers_accessories", 118.7), ("health_beauty", 59.98)]
    assert resp.sql.endswith("LIMIT 1000")  # guard added the limit
    assert resp.answer == narration
    assert resp.number_check["outcome"] == "passed"
    assert resp.chart["kind"] == "bar" and resp.chart_json
    assert [c["step"] for c in resp.llm_calls] == ["generate_sql", "narrate"]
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


def _sql(query: str) -> str:
    return f"```sql\n{query}\n```"


GOOD_SQL = _sql("SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status")


# ------------------------------------------------------------------------- empty results


def test_genuine_empty_result_is_accepted_without_repair(settings) -> None:
    # 'canceled' and 'RJ' both exist; there is just no canceled order from RJ.
    fake = FakeLLM(
        [
            _sql(
                "SELECT o.order_id FROM orders o JOIN customers c ON c.customer_id = o.customer_id"
                " WHERE o.order_status = 'canceled' AND c.customer_state = 'RJ'"
            )
        ]
    )
    resp = _run(settings, fake, "Canceled orders from customers in RJ")
    assert resp.status == "empty"
    assert "genuine empty result" in resp.answer
    assert resp.repair_count == 0 and len(fake.calls) == 1
    assert resp.columns == ["order_id"] and resp.rows == []


def test_empty_result_from_bad_filter_value_is_repaired(settings) -> None:
    fake = FakeLLM(
        [
            _sql("SELECT order_id FROM orders WHERE order_status = 'Delivered'"),
            _sql("SELECT order_id FROM orders WHERE order_status = 'delivered'"),
        ]
    )
    resp = _run(settings, fake, "Which orders were delivered?")
    assert resp.status == "ok" and len(resp.rows) == 2
    assert resp.repair_count == 1
    assert resp.attempts[0]["stage"] == "empty_check"
    _, repair_prompt = fake.calls[1]
    assert "letter case" in repair_prompt and "'delivered'" in repair_prompt
    assert "order_status = 'Delivered'" in repair_prompt  # the failed attempt is shown


# ------------------------------------------------------------------------------- repairs


def test_guard_rejection_is_repaired(settings) -> None:
    fake = FakeLLM([_sql("SELECT revenue FROM orders"), GOOD_SQL])
    resp = _run(settings, fake, "Orders by status")
    assert resp.status == "ok", resp.error
    assert [c["step"] for c in resp.llm_calls] == ["generate_sql", "repair"]
    assert resp.attempts[0]["stage"] == "guard"
    system, repair_prompt = fake.calls[1]
    assert "fixing a query that failed" in system
    assert "### Attempt 1 (failed at: guard)" in repair_prompt
    assert "SELECT revenue FROM orders" in repair_prompt
    assert "Column 'revenue' does not exist" in repair_prompt


def test_runtime_sql_error_is_repaired(settings) -> None:
    # Passes the guard (unknown functions are not blocked) but SQLite rejects it.
    fake = FakeLLM([_sql("SELECT no_such_function(order_id) AS x FROM orders"), GOOD_SQL])
    resp = _run(settings, fake, "Orders by status")
    assert resp.status == "ok"
    assert resp.attempts[0]["stage"] == "execute"
    assert "no such function" in resp.attempts[0]["error"]


def test_reply_without_sql_is_repaired(settings) -> None:
    fake = FakeLLM(["Sorry, I can't help with that.", GOOD_SQL])
    resp = _run(settings, fake, "Orders by status")
    assert resp.status == "ok"
    assert resp.attempts[0] == {
        "stage": "generate",
        "sql": None,
        "error": "The reply contained no SQL code block.",
    }
    assert "(no SQL was produced)" in fake.calls[1][1]


def test_repairs_stop_after_three_rounds(settings) -> None:
    bad = _sql("SELECT revenue FROM orders")
    fake = FakeLLM([bad] * 5)
    resp = _run(settings, fake, "Orders by status")
    assert resp.status == "error"
    assert resp.repair_count == 3
    assert len(fake.calls) == 4  # 1 generation + 3 repairs, then stop
    assert len(resp.attempts) == 4
    assert "after 3 repair attempts" in resp.answer
    assert "### Attempt 3" in fake.calls[3][1]  # the last repair saw the whole history


def test_malicious_sql_is_never_executed(settings) -> None:
    # e.g. the model followed an injected instruction in a review text, every time
    fake = FakeLLM([_sql("DROP TABLE orders")] * 4)
    resp = _run(settings, fake, "Summarise the reviews")
    assert resp.status == "error" and "rejected" in resp.error
    assert all(a["stage"] == "guard" for a in resp.attempts)
    conn = sqlite3.connect(settings.db_path)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3
    conn.close()


def test_repair_widens_schema_when_a_table_was_missing(settings) -> None:
    # Linked schema for this question is just 'orders'; the model reaches for price.
    fake = FakeLLM([_sql("SELECT o.price FROM orders o"), GOOD_SQL])
    resp = _run(settings, fake, "How many orders per month?")
    assert resp.linked_tables == ["orders"]
    assert "TABLE order_items" not in fake.calls[0][1]
    repair_prompt = fake.calls[1][1]
    assert "TABLE order_items" in repair_prompt and "TABLE sellers" in repair_prompt
    assert "TABLE geolocation" not in repair_prompt


def test_llm_outage_during_repair_keeps_the_real_problem(settings) -> None:
    fake = FakeLLM([_sql("SELECT revenue FROM orders")])  # nothing left for the repair
    resp = _run(settings, fake, "Orders by status")
    assert resp.status == "error"
    assert "ran out" in resp.error and "while repairing" in resp.error
    assert "revenue" in resp.error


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
    assert any("only the first 2 rows" in c for c in resp.caveats)
    assert "only the first 2 rows" in resp.answer  # template fallback names the caveat


def test_explicit_small_limit_is_not_flagged_as_truncated(settings) -> None:
    fake = FakeLLM(["```sql\nSELECT order_id FROM orders LIMIT 2\n```"])
    deps = create_deps(settings, llm=fake)
    graph = build_graph(type(deps)(**{**deps.__dict__, "max_rows": 2}))
    resp = ask(graph, "Any two orders")
    assert len(resp.rows) == 2 and not resp.truncated


def test_cli_renders_answer(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: FakeLLM([REVENUE_SQL]))
    assert cli.main(["-v", "Revenue by product category"]) == 0
    out = capsys.readouterr().out
    assert "Here is what the data shows" in out and "computers_accessories" in out
    assert "generate_sql via fake/fake" in out
    assert "numbers: llm_unavailable" in out and "chart  : bar" in out


def test_cli_setup_error_without_keys(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)  # no API keys
    assert cli.main(["anything"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_cli_shows_fallback_errors(settings, monkeypatch, capsys) -> None:
    from sql_analyst.llm.client import FallbackClient

    class Down:
        name = "groq"

        def complete(self, *a, **k):
            raise TimeoutError("timed out after 30s")

    llm = FallbackClient([Down(), FakeLLM([REVENUE_SQL], name="gemini")])
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: llm)
    assert cli.main(["-v", "Revenue by product category"]) == 0
    out = capsys.readouterr().out
    assert "via gemini/fake" in out
    assert "fell back after -> groq: TimeoutError: timed out after 30s" in out


# ------------------------------------------------------------------------- clarification

SELLER_STATE_SQL = _sql(
    "SELECT s.seller_state, ROUND(SUM(oi.price), 2) AS revenue FROM orders o "
    "JOIN order_items oi ON oi.order_id = o.order_id "
    "JOIN sellers s ON s.seller_id = oi.seller_id "
    "WHERE o.order_status = 'delivered' GROUP BY s.seller_state"
)


def test_ambiguous_question_pauses_before_any_llm_call(settings) -> None:
    fake = FakeLLM([SELLER_STATE_SQL])
    graph = build_graph(create_deps(settings, llm=fake))
    resp = ask(graph, "Revenue by state")
    assert resp.status == "needs_clarification"
    assert resp.clarification == {
        "ambiguity": "location_owner",
        "question": "Do you mean where the customers are, or where the sellers are?",
        "options": ["Customer location", "Seller location"],
    }
    assert resp.answer == resp.clarification["question"]
    assert resp.sql is None
    assert fake.calls == []  # nothing spent on a question we would have to guess


def test_clarification_by_option_number_resumes_the_run(settings) -> None:
    fake = FakeLLM([SELLER_STATE_SQL])
    graph = build_graph(create_deps(settings, llm=fake))
    first = ask(graph, "Revenue by state")
    resp = answer_clarification(graph, first.thread_id, "2")

    assert resp.status == "ok", resp.error
    assert resp.rows == [("SP", 178.68)]
    assert resp.question == "Revenue by state"  # what the user typed
    assert "Clarification: Use the seller's location" in resp.clarified_question
    assert "sellers" in resp.linked_tables  # schema re-linked after clarifying
    prompt = fake.calls[0][1]
    assert "TABLE sellers" in prompt
    assert "Clarification: Use the seller's location" in prompt


def test_clarification_by_label_or_free_text(settings) -> None:
    for reply, expected in [
        ("seller location", "Use the seller's location"),
        ("only sellers in the south", "Clarification: only sellers in the south"),
    ]:
        fake = FakeLLM([SELLER_STATE_SQL])
        graph = build_graph(create_deps(settings, llm=fake))
        first = ask(graph, "Revenue by state")
        resp = answer_clarification(graph, first.thread_id, reply)
        assert resp.status == "ok"
        assert expected in fake.calls[0][1]


def test_free_text_that_resolves_nothing_is_not_asked_again(settings) -> None:
    fake = FakeLLM([GOOD_SQL])
    graph = build_graph(create_deps(settings, llm=fake))
    first = ask(graph, "Revenue by state")
    resp = answer_clarification(graph, first.thread_id, "whatever you think")
    assert resp.status == "ok"  # not another needs_clarification


def test_two_ambiguities_are_asked_one_at_a_time(settings) -> None:
    fake = FakeLLM([GOOD_SQL])
    graph = build_graph(create_deps(settings, llm=fake))
    first = ask(graph, "Best states")  # whose state? ranked by what?
    assert first.clarification["ambiguity"] == "location_owner"
    second = answer_clarification(graph, first.thread_id, "1")
    assert second.clarification["ambiguity"] == "ranking_metric"
    final = answer_clarification(graph, first.thread_id, "revenue")
    assert final.status == "ok"
    prompt = fake.calls[0][1]
    assert "customer's location" in prompt and "Rank by revenue" in prompt


def test_threads_are_independent(settings) -> None:
    graph = build_graph(create_deps(settings, llm=FakeLLM([GOOD_SQL, GOOD_SQL])))
    a = ask(graph, "Revenue by state")
    b = ask(graph, "Orders by status")
    assert a.thread_id != b.thread_id
    assert b.status == "ok" and a.status == "needs_clarification"


def test_cli_asks_and_uses_the_answer(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(
        "sql_analyst.agent.graph.build_client", lambda s: FakeLLM([SELLER_STATE_SQL])
    )
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")
    assert cli.main(["-v", "Revenue by state"]) == 0
    out = capsys.readouterr().out
    assert "? Do you mean where the customers are" in out
    assert "  2. Seller location" in out
    assert "SP" in out and "178.68" in out
    assert "asked  : Revenue by state | Clarification: Use the seller's location" in out


def test_cli_blank_answer_skips_the_question(settings, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: FakeLLM([]))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert cli.main(["Revenue by state"]) == 0
    assert "question skipped" in capsys.readouterr().out


def test_cli_shows_repairs_in_verbose_mode(settings, monkeypatch, capsys) -> None:
    fake = FakeLLM([_sql("SELECT revenue FROM orders"), GOOD_SQL])
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: fake)
    assert cli.main(["-v", "Orders by status"]) == 0
    out = capsys.readouterr().out
    assert "failed : #1 at guard: The SQL was rejected" in out
    assert "[ok, 1 repair(s)" in out


# ------------------------------------------------- empty-looking aggregates (M2 real run)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [([], True), ([(None,)], True), ([(0,)], True), ([(None, 0)], True), ([(5,)], False),
     ([(None,), (None,)], False), ([("SP", 0)], False)],
)  # fmt: skip
def test_looks_empty(rows, expected) -> None:
    from sql_analyst.agent.nodes import looks_empty

    assert looks_empty(rows) is expected


def test_sum_over_bad_filter_value_is_repaired(settings) -> None:
    # Real-run bug: SUM() over zero rows returns one row with NULL, not an empty result.
    bad = _sql(
        "SELECT ROUND(SUM(oi.price), 2) AS revenue FROM order_items oi "
        "JOIN products p ON p.product_id = oi.product_id "
        "JOIN product_category_name_translation t "
        "ON t.product_category_name = p.product_category_name "
        "WHERE t.product_category_name_english = 'Beauty'"
    )
    good = bad.replace("'Beauty'", "'health_beauty'")
    fake = FakeLLM([bad, good])
    resp = _run(settings, fake, "Revenue from the Beauty category")
    assert resp.status == "ok" and resp.rows == [(59.98,)]  # 2 items x 29.99
    assert resp.attempts[0]["stage"] == "empty_check"
    assert "only empty/zero values" in resp.attempts[0]["error"]
    assert "'health_beauty'" in fake.calls[1][1]  # suggestion reached the repair prompt


def test_zero_count_with_valid_filters_is_a_real_answer(settings) -> None:
    fake = FakeLLM(
        [
            _sql(
                "SELECT COUNT(*) AS n FROM orders WHERE order_status = 'canceled' "
                "AND order_purchase_timestamp < '2017-01-01'"
            )
        ]
    )
    resp = _run(settings, fake, "Canceled orders before 2017")
    assert resp.status == "ok" and resp.rows == [(0,)]
    assert resp.repair_count == 0


def test_clarified_location_links_only_the_chosen_entity(settings) -> None:
    graph = build_graph(create_deps(settings, llm=FakeLLM([SELLER_STATE_SQL])))
    first = ask(graph, "Revenue by state")
    resp = answer_clarification(graph, first.thread_id, "2")
    assert "sellers" in resp.linked_tables
    assert "customers" not in resp.linked_tables  # real run: this caused a slow join
