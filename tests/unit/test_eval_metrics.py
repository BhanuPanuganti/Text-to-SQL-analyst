"""Result comparison and eval metrics."""

from __future__ import annotations

import pytest

from sql_analyst.evaluation.compare import compare_results, rows_equal, values_equal
from sql_analyst.evaluation.items import EvalItem, load_items, save_items
from sql_analyst.evaluation.metrics import EvalRecord, percentile, summarize


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        (1, 1.0, True),
        (755724.5, 755724.50, True),
        (0.123456, 0.12, True),  # ROUND(x, 2) on one side
        (0.123456, 0.13, False),
        (25.3, 0.253, False),  # percent vs fraction is a real difference
        (100000.0, 100000.004, True),  # relative tolerance
        ("SP", "SP", True),
        ("SP", "sp", False),
        (None, None, True),
        (None, 0, False),
        ("2018", 2018, True),  # STRFTIME text vs CAST integer
        ("05", 5, True),
        ("05", "5", False),  # two strings compare exactly
        ("SP", 0, False),
    ],
)
def test_values_equal(a, b, equal) -> None:
    assert values_equal(a, b) is equal


def test_rows_ignore_order_but_count_duplicates() -> None:
    assert rows_equal([("a", 1), ("b", 2)], [("b", 2), ("a", 1)])
    assert not rows_equal([("a", 1), ("a", 1)], [("a", 1), ("b", 2)])
    assert not rows_equal([("a", 1)], [("a", 1), ("a", 1)])


def test_rounding_boundary_falls_back_to_pairwise_matching() -> None:
    # sorted by 2-decimal keys these misalign (0.125 -> 0.12, 0.1251 -> 0.13)
    assert rows_equal([(0.125,), (0.13,)], [(0.13,), (0.1251,)])


def test_same_columns_any_order_is_exact() -> None:
    gold = [("health_beauty", 755724.5), ("watches_gifts", 687855.2)]
    pred = [(687855.2, "watches_gifts"), (755724.5, "health_beauty")]
    c = compare_results(pred, gold, 2, 2)
    assert c.exact and c.relaxed


def test_extra_columns_are_relaxed_only() -> None:
    gold = [("SP", 4.1), ("RJ", 3.9)]
    pred = [("SP", 4.1, 120), ("RJ", 3.9, 80)]
    c = compare_results(pred, gold, 3, 2)
    assert c.relaxed and not c.exact and c.reason == "extra columns"


def test_columns_must_pair_up_in_the_same_rows() -> None:
    gold = [("SP", 1), ("RJ", 2)]
    pred = [("SP", 2), ("RJ", 1)]  # each column matches on its own, rows don't
    c = compare_results(pred, gold, 2, 2)
    assert not c.relaxed and "pair up" in c.reason


@pytest.mark.parametrize(
    ("pred", "gold", "n_pred", "reason"),
    [
        ([("a",)], [("a",), ("b",)], 1, "row count 1 vs gold 2"),
        ([("a",)], [("a", 1)], 1, "1 columns vs gold 2"),
        (
            [("a", 9)],
            [("a", 1)],
            2,
            "values differ: no predicted column matches gold column(s) [1]",
        ),
    ],
)
def test_mismatch_reasons(pred, gold, n_pred, reason) -> None:
    c = compare_results(pred, gold, n_pred, len(gold[0]))
    assert not c.relaxed and c.reason == reason


def test_both_empty_is_correct() -> None:
    assert compare_results([], [], 1, 1).exact
    assert compare_results([], [], 2, 1).relaxed


def test_items_round_trip(tmp_path) -> None:
    items = [
        EvalItem(
            id="q1", question="Orders?", gold_sql="SELECT 1", difficulty="easy", reviewed=True
        ),
        EvalItem(
            id="q2",
            question="By state?",
            gold_sql="SELECT 2",
            difficulty="medium",
            ambiguous=True,
            expected_clarification="seller",
        ),
    ]
    path = tmp_path / "dev.jsonl"
    save_items(items, path)
    assert load_items(path) == items
    assert [i.id for i in load_items(path, reviewed_only=True)] == ["q1"]


def test_ambiguous_item_needs_expected_answer() -> None:
    with pytest.raises(ValueError, match="expected_clarification"):
        EvalItem(id="x", question="q", gold_sql="s", difficulty="easy", ambiguous=True)


def test_duplicate_ids_rejected(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    item = EvalItem(id="q1", question="q", gold_sql="s", difficulty="easy")
    save_items([item, item], path)
    with pytest.raises(ValueError, match="duplicate"):
        load_items(path)


def test_percentile() -> None:
    assert percentile([], 50) is None
    assert percentile([10.0], 95) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5


def _rec(**kw) -> EvalRecord:
    base = {"id": "x", "question": "q", "difficulty": "easy", "status": "ok"}
    return EvalRecord(**{**base, **kw})


def test_summarize() -> None:
    records = [
        _rec(
            id="1", relaxed=True, exact=True, latency_ms=100, cost_usd=0.002, number_check="passed"
        ),
        _rec(
            id="2",
            difficulty="hard",
            relaxed=True,
            failed_attempts=1,
            repair_count=1,
            latency_ms=300,
            cost_usd=0.004,
            number_check="passed_after_retry",
        ),
        _rec(
            id="3",
            difficulty="hard",
            status="error",
            failed_attempts=3,
            repair_count=3,
            failure="guard_rejected",
            latency_ms=900,
            cost_usd=0.006,
        ),
        _rec(
            id="4",
            ambiguous=True,
            asked_clarification=True,
            relaxed=True,
            exact=True,
            latency_ms=200,
            number_check="fallback",
        ),
        _rec(
            id="5",
            asked_clarification=True,
            latency_ms=200,
            failure="wrong_values",
            number_check="llm_unavailable",
        ),
    ]
    s = summarize(records)
    assert s["n"] == 5 and s["ex_relaxed"] == 0.6 and s["ex_exact"] == 0.4
    assert s["by_difficulty"]["hard"] == {"n": 2, "ex_relaxed": 0.5, "ex_exact": 0.0}
    assert s["repair"] == {"needed": 2, "success_rate": 0.5, "correct_rate": 0.5, "avg_rounds": 2.0}
    assert s["clarification"] == {"asked": 2, "ambiguous": 1, "precision": 0.5, "recall": 1.0}
    assert s["number_check"]["pass_rate"] == pytest.approx(2 / 3)  # an outage isn't a failed check
    assert s["number_check"]["llm_unavailable"] == 1
    assert s["latency_ms"]["p50"] == 200
    assert s["cost_usd"]["per_correct"] == pytest.approx(0.012 / 3)
    assert s["failures"] == {"guard_rejected": 1, "wrong_values": 1}


def test_describe_review_says_who_checked_the_gold() -> None:
    from sql_analyst.evaluation.items import describe_review

    def item(n: int, by: str | None) -> EvalItem:
        return EvalItem(
            id=f"q{n}", question="Q?", gold_sql="SELECT 1", difficulty="easy", reviewed_by=by
        )

    items = [item(1, "human"), item(2, "llm"), item(3, "llm"), item(4, None)]
    assert describe_review(items) == "1 by a person, 2 by an LLM, 1 reviewer not recorded"
