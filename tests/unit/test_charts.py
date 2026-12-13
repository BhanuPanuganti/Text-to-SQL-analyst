"""Chart rules and rendering."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from sql_analyst.analysis.charts import MAX_BARS, SERIES, choose_chart, render_chart

TIME = pd.DataFrame({"month": ["2017-02", "2017-01", "2017-03"], "order_count": [1780, 800, 2682]})
CATEGORY = pd.DataFrame({"category": ["a", "b", "c"], "revenue": [5.0, 30.0, 10.0]})


@pytest.mark.parametrize(
    ("df", "kind"),
    [
        (pd.DataFrame({"x": []}), "none"),
        (pd.DataFrame({"total_revenue": [755724.5]}), "kpi"),
        (TIME, "line"),
        (CATEGORY, "bar"),
        (pd.DataFrame({"review_score": [1, 2, 3, 4, 5], "n": [5, 3, 8, 20, 60]}), "bar"),
        (pd.DataFrame({"price": [1.0, 2.0], "freight": [0.5, 0.7]}), "scatter"),
        (pd.DataFrame({"seller_id": ["a", "b"], "city": ["x", "y"]}), "table"),
        (pd.DataFrame({"c": [f"c{i}" for i in range(100)], "v": range(100)}), "table"),
    ],
)
def test_choose_chart_kind(df: pd.DataFrame, kind: str) -> None:
    assert choose_chart(df).kind == kind


def test_kpi_and_table_have_no_figure() -> None:
    df = pd.DataFrame({"total_revenue": [1.0]})
    assert render_chart(df, choose_chart(df)) is None


def test_line_is_sorted_by_time_single_series_without_legend() -> None:
    spec = choose_chart(TIME)
    assert (spec.x, spec.y, spec.title) == ("month", "order_count", "Order count by month")
    fig = render_chart(TIME, spec)
    assert isinstance(fig, go.Figure)
    assert list(fig.data[0].x) == ["2017-01", "2017-02", "2017-03"]
    assert list(fig.data[0].y) == [800, 1780, 2682]
    assert fig.data[0].line.width == 2 and fig.data[0].marker.size == 8
    assert fig.layout.showlegend is False  # one series: the title names it


def test_multi_line_per_category_uses_fixed_palette_order() -> None:
    df = pd.DataFrame(
        {
            "month": ["2017-01", "2017-02"] * 2,
            "state": ["SP", "SP", "RJ", "RJ"],
            "revenue": [1.0, 2, 3, 4],
        }
    )
    spec = choose_chart(df)
    assert spec.series == "state"
    fig = render_chart(df, spec)
    assert [t.line.color for t in fig.data] == SERIES[:2]
    assert fig.layout.showlegend is True


def test_bar_is_horizontal_ranked_largest_on_top() -> None:
    fig = render_chart(CATEGORY, choose_chart(CATEGORY))
    bar = fig.data[0]
    assert bar.orientation == "h"
    assert list(bar.y) == ["a", "c", "b"]  # plotly draws bottom-up: b (largest) on top
    assert bar.marker.color == SERIES[0]  # one hue for a ranking


def test_bar_keeps_natural_order_for_integer_categories() -> None:
    df = pd.DataFrame({"review_score": [1, 2, 3, 4, 5], "n": [5, 3, 8, 20, 60]})
    bar = render_chart(df, choose_chart(df)).data[0]
    assert bar.orientation in (None, "v") and list(bar.x) == ["1", "2", "3", "4", "5"]


def test_bar_caps_categories_with_a_note() -> None:
    df = pd.DataFrame({"c": [f"c{i}" for i in range(40)], "v": range(40)})
    spec = choose_chart(df)
    assert spec.note == f"showing the top {MAX_BARS} of 40"
    assert len(render_chart(df, spec).data[0].y) == MAX_BARS


def test_missing_category_label_is_shown_not_dropped() -> None:
    df = pd.DataFrame({"category": ["a", None], "revenue": [1.0, 2.0]})
    assert "(missing)" in list(render_chart(df, choose_chart(df)).data[0].y)


def test_axes_make_room_for_long_labels() -> None:
    fig = render_chart(CATEGORY, choose_chart(CATEGORY))
    assert fig.layout.xaxis.automargin and fig.layout.yaxis.automargin


def test_single_y_axis_only() -> None:
    df = pd.DataFrame({"c": ["a", "b"], "revenue": [1.0, 2.0], "orders": [10, 20]})
    fig = render_chart(df, choose_chart(df))
    assert len(fig.data) == 1 and "yaxis2" not in fig.layout.to_plotly_json()


def test_figure_serializes_to_json() -> None:
    fig = render_chart(TIME, choose_chart(TIME))
    assert '"type":"scatter"' in fig.to_json().replace(" ", "")
