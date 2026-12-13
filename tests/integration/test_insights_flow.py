"""M3 end to end with FakeLLM: insights, narration, number check, charts, follow-ups."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from sql_analyst import cli
from sql_analyst.agent.graph import answer_clarification, ask, build_graph, create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.llm.client import FakeLLM

pytestmark = pytest.mark.integration

STATUS_SQL = "```sql\nSELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status\n```"
DELIVERED_SQL = (
    "```sql\nSELECT COUNT(*) AS delivered_orders FROM orders WHERE order_status = 'delivered'\n```"
)


@pytest.fixture
def settings(mini_db_path: Path) -> Settings:
    return Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
    )


def scripted(**queues: list[str]) -> Callable[[str, str], str]:
    """Answer by step (sql / narrate / followup), so tests don't depend on call order."""

    def respond(system: str, prompt: str) -> str:
        if system.startswith("You turn a follow-up"):
            step = "followup"
        elif system.startswith("You are a data analyst explaining"):
            step = "narrate"
        else:
            step = "sql"
        queue = queues.get(step)
        assert queue, f"unexpected {step} call"
        return queue.pop(0)

    return respond


def _graph(settings: Settings, fake: FakeLLM):
    return build_graph(create_deps(settings, llm=fake))


def _prompts(fake: FakeLLM, prefix: str) -> list[str]:
    return [p for s, p in fake.calls if s.startswith(prefix)]


# --------------------------------------------------------------------- narration checks


def test_facts_reach_the_narrator(settings) -> None:
    fake = FakeLLM(scripted(sql=[STATUS_SQL], narrate=["Most orders, 2 of 3, were delivered."]))
    resp = ask(_graph(settings, fake), "Orders by status")
    assert resp.status == "ok" and resp.number_check["outcome"] == "passed"
    (prompt,) = _prompts(fake, "You are a data analyst")
    assert "delivered 2" in prompt and "Orders by status" in prompt
    assert {f["kind"] for f in resp.facts} >= {"groups", "top"}


def test_invented_number_triggers_one_retry_with_feedback(settings) -> None:
    fake = FakeLLM(
        scripted(
            sql=[STATUS_SQL],
            narrate=["Delivered orders grew 45% this year.", "2 of 3 orders were delivered."],
        )
    )
    resp = ask(_graph(settings, fake), "Orders by status")
    assert resp.number_check["outcome"] == "passed_after_retry"
    assert resp.answer == "2 of 3 orders were delivered."
    first, retry = _prompts(fake, "You are a data analyst")
    assert "rejected" not in first and "rejected" in retry and "45%" in retry


def test_second_bad_narration_falls_back_to_the_facts(settings) -> None:
    fake = FakeLLM(scripted(sql=[STATUS_SQL], narrate=["Up 45%.", "Up 46%."]))
    resp = ask(_graph(settings, fake), "Orders by status")
    assert resp.number_check["outcome"] == "fallback"
    assert resp.number_check["unsupported"] == ["46%"]
    assert resp.answer.startswith("Here is what the data shows")
    assert "45" not in resp.answer and "46" not in resp.answer


def test_llm_outage_at_narration_still_answers(settings) -> None:
    fake = FakeLLM([STATUS_SQL])  # nothing left for narrate
    resp = ask(_graph(settings, fake), "Orders by status")
    assert resp.status == "ok" and resp.number_check["outcome"] == "llm_unavailable"
    assert resp.number_check["error"]  # the reason is kept
    assert "delivered" in resp.answer


def test_outage_after_a_failed_check_still_counts_as_failed(settings) -> None:
    fake = FakeLLM([STATUS_SQL, "Up 45%."])  # nothing left for the retry
    resp = ask(_graph(settings, fake), "Orders by status")
    assert resp.number_check["outcome"] == "fallback"
    assert resp.number_check["unsupported"] == ["45%"] and resp.number_check["error"]
    assert "45" not in resp.answer


def test_empty_and_error_results_skip_narration(settings) -> None:
    sql = "```sql\nSELECT order_id FROM orders WHERE order_status = 'canceled' AND 1 = 0\n```"
    fake = FakeLLM(scripted(sql=[sql]))  # a narrate call would fail the scripted() assert
    resp = ask(_graph(settings, fake), "Impossible orders")
    assert resp.status == "empty" and resp.chart["kind"] == "none"


# --------------------------------------------------------------------------------- charts


def test_single_number_is_a_kpi_without_figure(settings) -> None:
    fake = FakeLLM(scripted(sql=[DELIVERED_SQL], narrate=["2 orders were delivered."]))
    resp = ask(_graph(settings, fake), "How many orders were delivered?")
    assert resp.chart["kind"] == "kpi" and resp.chart_json is None


def test_cli_saves_chart_html(settings, monkeypatch, capsys, tmp_path) -> None:
    out_file = tmp_path / "chart.html"
    fake = FakeLLM(scripted(sql=[STATUS_SQL], narrate=["2 of 3 orders were delivered."]))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: fake)
    assert cli.main(["--chart", str(out_file), "Orders by status"]) == 0
    assert f"chart saved to {out_file}" in capsys.readouterr().out
    html = out_file.read_text(encoding="utf-8")
    assert "plotly" in html.lower() and "N by order status" in html


# ----------------------------------------------------------------------------- follow-ups


@pytest.mark.parametrize(
    ("rewritten", "carried"),
    [
        ("Revenue by state in 2017", True),  # the LLM dropped the earlier choice
        ("Revenue by customer state in 2017", False),  # the new question says which
    ],
)
def test_followup_keeps_the_users_earlier_choice(settings, rewritten, carried) -> None:
    fake = FakeLLM(
        scripted(sql=[STATUS_SQL] * 3, narrate=["Done."] * 3, followup=[rewritten, rewritten])
    )
    graph = _graph(settings, fake)
    first = ask(graph, "Revenue by state")
    assert first.status == "needs_clarification"
    answer_clarification(graph, first.thread_id, "Seller location")
    for message in ("what about 2017?", "and again?"):  # it also survives a second follow-up
        resp = ask(graph, message, first.thread_id)
        assert resp.status == "ok"  # not asked again
        assert ("seller's location" in (resp.clarified_question or "")) == carried
        assert resp.interpreted_question == rewritten + (" (seller location)" if carried else "")


def test_followup_is_rewritten_with_history(settings) -> None:
    fake = FakeLLM(
        scripted(
            sql=[STATUS_SQL, DELIVERED_SQL],
            narrate=["2 of 3 orders were delivered.", "2 orders were delivered."],
            followup=["How many orders were delivered?"],
        )
    )
    graph = _graph(settings, fake)
    first = ask(graph, "Orders by status")
    assert first.interpreted_question is None  # no history yet: no rewrite call
    assert not _prompts(fake, "You turn a follow-up")

    second = ask(graph, "only delivered ones?", thread_id=first.thread_id)
    assert second.interpreted_question == "How many orders were delivered?"
    assert second.question == "only delivered ones?"
    (rewrite_prompt,) = _prompts(fake, "You turn a follow-up")
    assert "Orders by status" in rewrite_prompt and "GROUP BY order_status" in rewrite_prompt
    # the SQL step sees the rewritten question, not the fragment
    assert _prompts(fake, "")[-2].rstrip().endswith("How many orders were delivered?")
    assert second.rows == [(2,)]


def test_turn_state_is_reset_between_turns(settings) -> None:
    fake = FakeLLM(
        scripted(
            sql=["```sql\nSELECT revenue FROM orders\n```", STATUS_SQL, DELIVERED_SQL],
            narrate=["2 of 3 orders were delivered.", "2 orders were delivered."],
        )
    )
    graph = _graph(settings, fake)
    first = ask(graph, "Orders by status")
    assert first.repair_count == 1 and len(first.attempts) == 1
    second = ask(graph, "How many orders were delivered in total?", thread_id=first.thread_id)
    assert second.repair_count == 0 and second.attempts == []
    assert [c["step"] for c in second.llm_calls] == ["generate_sql", "narrate"]
    assert second.interpreted_question is None  # standalone question: no rewrite


def test_new_thread_has_no_history(settings) -> None:
    fake = FakeLLM(scripted(sql=[STATUS_SQL, STATUS_SQL], narrate=["2 of 3 delivered."] * 2))
    graph = _graph(settings, fake)
    ask(graph, "Orders by status")
    ask(graph, "and by status?")  # short, but a fresh thread: nothing to refer back to
    assert not _prompts(fake, "You turn a follow-up")


def test_chart_json_is_valid_plotly(settings) -> None:
    fake = FakeLLM(scripted(sql=[STATUS_SQL], narrate=["2 of 3 orders were delivered."]))
    resp = ask(_graph(settings, fake), "Orders by status")
    figure = json.loads(resp.chart_json)
    assert figure["data"][0]["type"] == "bar"


def test_cli_interactive_mode_keeps_one_conversation(settings, monkeypatch, capsys) -> None:
    fake = FakeLLM(
        scripted(
            sql=[STATUS_SQL, DELIVERED_SQL, STATUS_SQL],
            narrate=["2 of 3 orders were delivered.", "2 orders were delivered.", "3 orders."],
            followup=["How many orders were delivered?"],
        )
    )
    replies = iter(["Orders by status", "only delivered ones?", "/new", "by status?", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(replies))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sql_analyst.agent.graph.build_client", lambda s: fake)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "(understood as: How many orders were delivered?)" in out
    assert "New conversation." in out
    assert len(_prompts(fake, "You turn a follow-up")) == 1  # none after /new


@pytest.mark.parametrize(
    ("sql", "enforced", "expected"),
    [
        ("SELECT a FROM t ORDER BY a DESC LIMIT 5", False, True),
        ("SELECT a FROM t LIMIT 1000", True, False),  # the guard's row cap, not top-N
        ("SELECT a FROM (SELECT a FROM t LIMIT 5) AS s", False, False),  # inner limit only
        (None, False, False),
    ],
)
def test_has_own_limit(sql, enforced, expected) -> None:
    from sql_analyst.agent.nodes import _has_own_limit

    assert _has_own_limit(sql, enforced) is expected


def test_opening_message_without_a_topic_asks_instead_of_guessing(settings) -> None:
    fake = FakeLLM(scripted(sql=[STATUS_SQL], narrate=["Done."]))
    graph = _graph(settings, fake)
    first = ask(graph, "what about 2017?")
    assert first.status == "needs_clarification" and fake.calls == []
    assert first.clarification["question"] == "What would you like to know about?"
    done = answer_clarification(graph, first.thread_id, "Number of orders")
    assert done.status == "ok"
    (prompt,) = _prompts(fake, "You are a senior data analyst")
    assert "what about 2017?" in prompt and "Show the number of orders" in prompt


def test_a_free_text_topic_is_accepted_without_asking_again(settings) -> None:
    graph = _graph(settings, FakeLLM(scripted(sql=[STATUS_SQL], narrate=["Done."])))
    first = ask(graph, "what about 2017?")
    assert answer_clarification(graph, first.thread_id, "everything").status == "ok"
