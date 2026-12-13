"""Candidate parsing and the automatic checks, on the mini database."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from sql_analyst.config import PROJECT_ROOT
from sql_analyst.db.schema import introspect
from sql_analyst.evaluation.candidates import (
    PLAN,
    Verdict,
    ambiguity_hint,
    assign_split,
    check_candidate,
    parse_candidates,
    to_item,
)
from sql_analyst.evaluation.items import EvalItem
from sql_analyst.semantic.glossary import load_glossary

pytestmark = pytest.mark.integration


@pytest.fixture
def schema(ro_conn):
    return introspect(ro_conn).to_sqlglot()


def test_parse_json_lines_and_arrays() -> None:
    text = (
        "Here you go:\n```json\n"
        '{"question": "a?", "sql": "SELECT 1"},\n'
        "not json\n"
        '{"question": "b?", "sql": "SELECT 2"}\n'
        "```\n```json\n"
        '[{"question": "c?", "sql": "SELECT 3"}]\n```'
    )
    assert [d["question"] for d in parse_candidates(text)] == ["a?", "b?", "c?"]
    assert parse_candidates("no code at all") == []


@pytest.mark.parametrize(
    ("draft", "ok", "reason"),
    [
        ({"question": "q", "sql": "SELECT COUNT(*) AS n FROM orders"}, True, "1 rows"),
        ({"question": "q", "sql": "DELETE FROM orders"}, False, "guard"),
        ({"question": "q", "sql": "SELECT nope FROM orders"}, False, "guard"),
        ({"question": "q", "sql": "SELECT order_id FROM orders LIMIT 1"}, False,
         "LIMIT without ORDER BY"),
        ({"question": "q", "sql": "SELECT order_id FROM orders WHERE 1 = 0"}, False,
         "empty result"),
        ({"question": "q", "sql": "SELECT SUM(price) FROM order_items WHERE 1 = 0"}, False,
         "empty result"),
        ({"question": "q", "empty_expected": True,
          "sql": "SELECT o.order_id FROM orders o JOIN customers c ON c.customer_id = "
                 "o.customer_id WHERE o.order_status = 'canceled' AND c.customer_state = 'RJ'"},
         True, "empty, all filter values exist"),
        ({"question": "q", "empty_expected": True,
          "sql": "SELECT order_id FROM orders WHERE order_status = 'Delivered'"}, False,
         "empty because of a bad filter value"),
        ({"question": "q", "empty_expected": True,
          "sql": "SELECT order_id FROM orders"}, False, "expected empty, got 3 rows"),
        ({"question": "q", "ambiguous": True, "sql": "SELECT COUNT(*) FROM sellers"}, False,
         "ambiguous without expected_clarification"),
        ({"question": "", "sql": "SELECT 1"}, False, "missing question or SQL"),
    ],
)  # fmt: skip
def test_check_candidate(ro_conn, schema, draft, ok, reason) -> None:
    verdict = check_candidate(ro_conn, schema, draft)
    assert verdict.ok is ok
    assert verdict.reason.startswith(reason)


def test_to_item_defaults() -> None:
    item = to_item(
        {"question": " Orders? ", "sql": "SELECT 1;", "difficulty": "trivial", "tags": ["a"]},
        "c007",
        Verdict(True, "1 rows", 1),
    )
    assert (item.id, item.question, item.gold_sql, item.difficulty) == (
        "c007", "Orders?", "SELECT 1", "medium",
    )  # fmt: skip
    assert not item.reviewed and item.notes == "auto-check: 1 rows"


def test_split_is_deterministic_and_about_one_third_dev() -> None:
    splits = [assign_split(f"c{i:03d}") for i in range(1, 301)]
    assert splits == [assign_split(f"c{i:03d}") for i in range(1, 301)]
    assert 80 <= Counter(splits)["dev"] <= 120


def test_ambiguity_hint() -> None:
    glossary = load_glossary(PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml")

    def item(question: str, ambiguous: bool) -> EvalItem:
        answer = "Seller location" if ambiguous else None
        return EvalItem(id="x", question=question, gold_sql="SELECT 1", difficulty="easy",
                        ambiguous=ambiguous, expected_clarification=answer)  # fmt: skip

    assert ambiguity_hint(glossary, item("Revenue by state", True)) is None
    assert "would ask" in ambiguity_hint(glossary, item("Revenue by state", False))
    assert "would not ask" in ambiguity_hint(glossary, item("Total revenue in 2018", True))


def test_plan_size() -> None:
    assert 170 <= sum(b.count for b in PLAN) <= 220
    assert {b.kind for b in PLAN} == {"normal", "ambiguous", "empty"}


def test_scripts_import(monkeypatch) -> None:
    for name in ("generate_candidates", "review_candidates", "export_examples"):
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert callable(module.main)
