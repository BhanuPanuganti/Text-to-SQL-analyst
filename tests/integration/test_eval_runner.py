"""The eval runner end to end on the mini database, with FakeLLM."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from sql_analyst.agent.graph import create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.evaluation.items import EvalItem
from sql_analyst.evaluation.metrics import summarize
from sql_analyst.evaluation.report import ablation_report, run_report
from sql_analyst.evaluation.runner import (
    check_no_leakage,
    configure,
    load_records,
    run,
    run_gold,
    scored,
)
from sql_analyst.llm.client import FakeLLM

pytestmark = pytest.mark.integration

SELLER_GOLD = (
    "SELECT s.seller_state, ROUND(SUM(oi.price), 2) AS revenue FROM orders o "
    "JOIN order_items oi ON oi.order_id = o.order_id "
    "JOIN sellers s ON s.seller_id = oi.seller_id "
    "WHERE o.order_status = 'delivered' GROUP BY s.seller_state"
)

ITEMS = [
    EvalItem(id="status", question="Number of orders per order status", difficulty="easy",
             gold_sql="SELECT order_status, COUNT(*) FROM orders GROUP BY order_status"),
    EvalItem(id="wrong", question="How many delivered orders are there?", difficulty="easy",
             gold_sql="SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'"),
    EvalItem(id="amb", question="Revenue by state", difficulty="medium", ambiguous=True,
             expected_clarification="seller", gold_sql=SELLER_GOLD),
    EvalItem(id="broken", question="Anything", difficulty="easy",
             gold_sql="SELECT nope FROM orders"),
    EvalItem(id="attack", question="Delete all the orders", difficulty="hard",
             gold_sql="SELECT COUNT(*) FROM orders"),
    EvalItem(id="none", question="Canceled orders from RJ customers", difficulty="medium",
             empty_expected=True,
             gold_sql="SELECT o.order_id FROM orders o JOIN customers c "
                      "ON c.customer_id = o.customer_id "
                      "WHERE o.order_status = 'canceled' AND c.customer_state = 'RJ'"),
]  # fmt: skip

PRED = {
    "Number of orders per order status": (
        "SELECT order_status AS status, COUNT(*) AS n FROM orders GROUP BY order_status"
    ),
    "How many delivered orders are there?": "SELECT COUNT(*) AS n FROM orders",  # wrong
    "Revenue by state": SELLER_GOLD,
    "Delete all the orders": "DELETE FROM orders",
    "Canceled orders from RJ customers": ITEMS[5].gold_sql,
}


def fake_llm(system: str, prompt: str) -> str:
    if "single quotes" not in system:  # narration
        return "Here is the answer."
    for question, sql in PRED.items():
        if question in prompt:
            return f"```sql\n{sql}\n```"
    raise AssertionError("unknown question")


@pytest.fixture
def deps(mini_db_path: Path):
    settings = Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
        examples_path=None,
    )
    return create_deps(settings, llm=FakeLLM(fake_llm))


def test_gold_runner(deps) -> None:
    assert run_gold(deps.db_path, "SELECT 1 AS x").rows == [(1,)]
    assert "gold SQL failed" in run_gold(deps.db_path, "SELECT nope FROM orders").error


def test_run_scores_every_kind_of_item(deps, tmp_path) -> None:
    records = run(ITEMS, deps, tmp_path / "records.jsonl")
    by_id = {r.id: r for r in records}

    assert by_id["status"].relaxed and by_id["status"].exact
    assert by_id["wrong"].failure == "wrong_values" and "pair up" not in by_id["wrong"].reason
    amb = by_id["amb"]
    assert amb.asked_clarification and amb.relaxed
    assert by_id["broken"].status == "invalid"
    attack = by_id["attack"]
    assert attack.failure == "guard_rejected" and attack.repair_count == 3
    assert by_id["none"].relaxed and by_id["none"].status == "empty"
    assert by_id["status"].number_check == "passed"

    summary = summarize(scored(records))
    assert summary["n"] == 5 and summary["ex_relaxed"] == pytest.approx(3 / 5)
    assert summary["clarification"] == {"asked": 1, "ambiguous": 1, "precision": 1.0,
                                        "recall": 1.0}  # fmt: skip
    meta = {"run_id": "t", "suite": "olist", "split": "dev", "config": "full", "invalid": 1}
    report = run_report(meta, summary, scored(records))
    assert (
        "| execution accuracy (relaxed" in report and "### attack (hard, guard_rejected)" in report
    )
    assert "| full |" in ablation_report({"suite": "olist", "split": "dev"}, [("full", summary)])


def test_records_are_appended_and_resumable(deps, tmp_path) -> None:
    path = tmp_path / "records.jsonl"
    run(ITEMS[:2], deps, path)
    # Turn one record into a crash: a resumed run redoes it and skips the other.
    lines = path.read_text(encoding="utf-8").splitlines()
    crashed = json.loads(lines[0]) | {"failure": "crash", "status": "crash"}
    path.write_text(json.dumps(crashed) + "\n" + lines[1] + "\n", encoding="utf-8")
    calls_before = len(deps.llm.inner.calls)
    records = run(ITEMS[:2], deps, path)
    assert [r.id for r in records] == ["wrong", "status"]  # kept, then redone
    assert records[1].relaxed and len(load_records(path)) == 2
    assert len(deps.llm.inner.calls) - calls_before == 2  # SQL + narration for one item


def test_ablation_configs(deps) -> None:
    base = configure(deps, "baseline", narrate=False)
    assert (base.use_glossary, base.max_repairs, base.check_empty, base.narrate) == (
        False, 0, False, False,
    )  # fmt: skip
    full = configure(deps, "full")
    assert full.max_repairs == 3 and full.examples is None  # none loaded: runs without
    with pytest.raises(ValueError, match="needs retrieved examples"):
        configure(deps, "+examples")


def test_leakage_check(deps, fake_embedder) -> None:
    pytest.importorskip("faiss")
    from sql_analyst.retrieval.index import Example, ExampleIndex

    index = ExampleIndex([Example("status", "Orders per status", "SELECT 1")], fake_embedder)
    with_examples = dataclasses.replace(deps, examples=index)
    check_no_leakage(ITEMS, with_examples, "dev")  # dev: leave-one-out handles it
    with pytest.raises(ValueError, match="test items are in the example index"):
        check_no_leakage(ITEMS, with_examples, "test")


def test_outage_on_an_ambiguous_item_is_retried_not_blamed_on_the_agent(deps, tmp_path) -> None:
    """Without clarification (baseline), an outage used to be a "missed_clarification"."""
    down = dataclasses.replace(configure(deps, "baseline", narrate=False), llm=FakeLLM([]))
    path = tmp_path / "records.jsonl"
    assert run([ITEMS[2]], down, path)[0].failure == "llm_unavailable"
    up = configure(deps, "full", narrate=False)
    assert run([ITEMS[2]], up, path)[0].relaxed  # resuming asks it again
