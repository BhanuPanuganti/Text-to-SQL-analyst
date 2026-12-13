"""Insights: column profiling and the facts computed for each result shape."""

from __future__ import annotations

import pandas as pd
import pytest

from sql_analyst.analysis.insights import compute_insights, fmt, fmt_pct, profile


def _kinds(ins) -> list[str]:
    return [f.kind for f in ins.facts]


def _text(ins) -> str:
    return ins.render()


# ----------------------------------------------------------------------------- formatting


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1234, "1,234"), (1234.5, "1,234.50"), (0.125, "0.12"), (293015.62, "293,015.62"),
     (None, "n/a"), (float("nan"), "n/a"), (3.0, "3")],
)  # fmt: skip
def test_fmt(value, expected) -> None:
    assert fmt(value) == expected


def test_fmt_pct() -> None:
    assert fmt_pct(12.345) == "12.3%"


# ------------------------------------------------------------------------------ profiling


def test_profile_category_and_measure() -> None:
    df = pd.DataFrame({"category": ["a", "b"], "total_revenue": [10.0, 5.0]})
    p = profile(df)
    assert (p.category_col, p.time_col, p.measures, p.count_col) == (
        "category", None, ("total_revenue",), None)  # fmt: skip


def test_profile_time_by_value_pattern() -> None:
    df = pd.DataFrame({"m": ["2017-01", "2017-02"], "orders": [1, 2]})
    assert profile(df).time_col == "m"


def test_profile_quarter_labels_are_time() -> None:
    df = pd.DataFrame({"q": ["2018-Q1", "2018-Q2"], "revenue": [1.0, 2.0]})
    assert profile(df).time_col == "q"


def test_profile_average_with_count_column() -> None:
    df = pd.DataFrame({"state": ["SP", "AC"], "n_reviews": [100, 1], "avg_score": [4.1, 1.0]})
    p = profile(df)
    assert p.primary == "avg_score" and p.count_col == "n_reviews"


def test_profile_count_is_a_measure_without_averages() -> None:
    df = pd.DataFrame({"month": ["2017-01", "2017-02"], "order_count": [800, 1780]})
    p = profile(df)
    assert p.measures == ("order_count",) and p.count_col is None


def test_profile_small_unique_integer_column_is_a_category() -> None:
    df = pd.DataFrame({"review_score": [1, 2, 3, 4, 5], "n": [10, 5, 8, 20, 60]})
    p = profile(df)
    assert p.category_col == "review_score" and p.measures == ("n",)


def test_profile_ignores_id_like_numbers() -> None:
    df = pd.DataFrame({"zip_code_prefix": [1046, 22041], "customers": [5, 3], "c": ["x", "y"]})
    assert profile(df).measures == ("customers",)


# ----------------------------------------------------------------------------- the facts


def test_empty_result() -> None:
    ins = compute_insights(pd.DataFrame({"a": []}))
    assert _kinds(ins) == ["empty"] and ins.row_count == 0


def test_single_value() -> None:
    ins = compute_insights(pd.DataFrame({"total_revenue": [755724.5]}))
    assert "total_revenue: 755,724.50" in _text(ins)
    assert 755724.5 in ins.allowed_numbers()


def test_single_row_null_aggregate() -> None:
    ins = compute_insights(pd.DataFrame({"total_revenue": [None]}))
    assert "no value" in _text(ins)


def test_category_additive_measure_gets_total_and_shares() -> None:
    df = pd.DataFrame(
        {"category": ["watches", "health", "bed", "sports", "house"],
         "revenue": [293015.62, 292338.55, 213501.76, 169919.45, 163100.47]}
    )  # fmt: skip
    ins = compute_insights(df)
    text = _text(ins)
    assert "highest revenue: watches 293,015.62; health 292,338.55; bed 213,501.76" in text
    assert "lowest revenue: house 163,100.47" in text
    total = sum(df["revenue"])
    assert f"total revenue across all category values: {fmt(total)}" in text
    assert "watches accounts for 25.9% of the total" in text
    assert "the top 3 account for 70.6% of the total" in text


def test_category_average_gets_spread_not_shares_and_flags_small_samples() -> None:
    # The M1 real-run case: AC's 1.00 average rested on a single order.
    df = pd.DataFrame(
        {"seller_state": ["SP", "MG", "AC", "AM"], "n_orders": [70399, 8000, 1, 3],
         "avg_review_score": [4.06, 4.11, 1.0, 2.33]}
    )  # fmt: skip
    ins = compute_insights(df)
    text = _text(ins)
    assert "share" not in text and "total" not in text
    assert "ranges from 1 to 4.11" in text
    assert "weighted by n_orders" in text
    assert "2 seller_state values rest on fewer than 30 records" in text
    assert "AC (n=1)" in text and "AM (n=3)" in text
    assert 1.0 in ins.allowed_numbers() and 30.0 in ins.allowed_numbers()


def test_time_series_facts() -> None:
    df = pd.DataFrame(
        {
            "month": ["2017-01", "2017-02", "2017-03", "2017-04"],
            "order_count": [800, 1780, 2682, 2404],
        }
    )
    ins = compute_insights(df)
    text = _text(ins)
    assert "order_count went from 800 in 2017-01 to 2,404 in 2017-04" in text
    assert "change from first to last period: 1,604 (200.5%)" in text
    assert "highest order_count: 2,682 in 2017-03" in text
    assert "overall trend: upward" in text
    assert "biggest rise: 980 into 2017-02" in text
    assert "biggest drop: -278 into 2017-04" in text
    assert 278.0 in ins.allowed_numbers()  # magnitude allowed ("fell by 278")


def test_time_series_sorts_and_flags_incomplete_last_period() -> None:
    df = pd.DataFrame({"month": ["2018-09", "2018-07", "2018-08"], "orders": [16, 6292, 6512]})
    ins = compute_insights(df)
    assert "from 6,292 in 2018-07 to 16 in 2018-09" in _text(ins)
    assert any("may be incomplete" in c for c in ins.caveats)


def test_time_and_category_long_format() -> None:
    df = pd.DataFrame(
        {"month": ["2017-01", "2017-01", "2017-02", "2017-02"], "cat": ["a", "b", "a", "b"],
         "revenue": [10.0, 30.0, 20.0, 40.0]}
    )  # fmt: skip
    text = _text(compute_insights(df))
    assert "revenue went from 40 in 2017-01 to 60 in 2017-02" in text  # summed per month
    assert "highest revenue: b 70; a 30" in text  # summed per category


def test_outliers_detected() -> None:
    df = pd.DataFrame(
        {"state": list("ABCDEFGHIJ"), "revenue": [10, 11, 12, 10, 11, 12, 11, 10, 12, 500]}
    )
    text = _text(compute_insights(df))
    assert "unusually high revenue: J (500)" in text


def test_missing_category_label_is_reported() -> None:
    df = pd.DataFrame({"category": ["a", None, "b"], "revenue": [5.0, 3.0, 2.0]})
    ins = compute_insights(df)
    assert "1 row(s) have no category value" in ins.caveats
    assert "(missing) 3" in _text(ins)


def test_truncated_caveat() -> None:
    df = pd.DataFrame({"c": ["a", "b"], "revenue": [1.0, 2.0]})
    assert any("only the first 2 rows" in c for c in compute_insights(df, truncated=True).caveats)


def test_numeric_strings_from_sqlite_are_coerced() -> None:
    df = pd.DataFrame({"c": ["a", "b"], "revenue": ["1.5", "2.5"]})
    assert "highest revenue: b 2.50; a 1.50" in _text(compute_insights(df))


def test_generic_fallback() -> None:
    df = pd.DataFrame({"price": [1.0, 2.0, 3.0], "freight": [0.5, 0.5, 1.0]})
    text = _text(compute_insights(df))
    assert "3 rows" in text and "price: min 1, max 3, mean 2" in text


def test_small_group_count_lists_every_value() -> None:
    df = pd.DataFrame({"category": list("abcde"), "revenue": [50.0, 40, 30, 20, 10]})
    text = _text(compute_insights(df))
    assert "all category values, highest first: a 50; b 40; c 30; d 20; e 10" in text


def test_top_n_result_words_totals_as_partial() -> None:
    df = pd.DataFrame({"category": list("abcde"), "revenue": [50.0, 40, 30, 20, 10]})
    ins = compute_insights(df, limited=True)
    text = _text(ins)
    assert "total revenue across the 5 category values shown: 150" in text
    assert "a accounts for 33.3% of the total of the rows shown" in text
    assert "across all" not in text
    assert any("top-N limit" in c for c in ins.caveats)
