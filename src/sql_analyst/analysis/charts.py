"""Pick a chart with simple rules, then draw it with Plotly.

Plotly builds interactive charts (hover tooltips, zoom) as a JSON spec that renders in
a browser, in Streamlit (``st.plotly_chart``) or as a standalone HTML file.

Rules (the data's job picks the form; see the dataviz notes in docs/decisions/0005):
* nothing to show                    -> none
* one row of numbers                 -> kpi (stat tile: a number, not a one-bar chart)
* time column + measure              -> line (one line per category if <= 8 categories)
* category + measure                 -> ranked horizontal bars, largest first, one hue
                                        (natural order, e.g. review score 1..5, is kept)
* two measures, no category          -> scatter
* anything else / too many classes   -> table

One axis only: just the primary measure is plotted, never a second y-scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd
import plotly.graph_objects as go

from sql_analyst.analysis.insights import Profile, is_average, profile

ChartKind = Literal["none", "kpi", "line", "bar", "scatter", "table"]

MAX_BARS = 25
MAX_LINES = 8

# Validated categorical palette (light mode), fixed order: color follows the entity.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


@dataclass(frozen=True)
class ChartSpec:
    kind: ChartKind
    x: str | None = None
    y: str | None = None
    series: str | None = None  # column that splits lines
    title: str = ""
    note: str = ""  # e.g. "showing top 25 of 71"

    def to_dict(self) -> dict:
        return asdict(self)


def _title(measure: str, by: str | None) -> str:
    nice = measure.replace("_", " ")
    return f"{nice[:1].upper()}{nice[1:]}" + (f" by {by.replace('_', ' ')}" if by else "")


def choose_chart(df: pd.DataFrame, prof: Profile | None = None) -> ChartSpec:
    if df.empty:
        return ChartSpec("none")
    prof = prof or profile(df)
    m = prof.primary
    if len(df) == 1:
        return (
            ChartSpec("kpi", y=m, title=_title(m, None) if m else "") if m else ChartSpec("table")
        )
    if m and prof.time_col:
        cat = prof.category_col
        if cat and 1 < df[cat].nunique() <= MAX_LINES:
            return ChartSpec(
                "line", x=prof.time_col, y=m, series=cat, title=_title(m, prof.time_col)
            )
        return ChartSpec("line", x=prof.time_col, y=m, title=_title(m, prof.time_col))
    if m and prof.category_col:
        n = df[prof.category_col].nunique(dropna=False)
        if n > 3 * MAX_BARS:
            return ChartSpec("table", note=f"{n} categories: too many for a chart")
        note = f"showing the top {MAX_BARS} of {n}" if n > MAX_BARS else ""
        return ChartSpec(
            "bar", x=prof.category_col, y=m, title=_title(m, prof.category_col), note=note
        )
    if len(prof.measures) >= 2:
        x, y = prof.measures[:2]
        return ChartSpec("scatter", x=x, y=y, title=f"{_title(y, None)} vs {x.replace('_', ' ')}")
    return ChartSpec("table")


def _layout(fig: go.Figure, spec: ChartSpec, x_title: str, y_title: str) -> go.Figure:
    title = spec.title + (f"<br><sup>{spec.note}</sup>" if spec.note else "")
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 16, "color": TEXT}},
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "size": 12, "color": TEXT},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin={"l": 10, "r": 20, "t": 60, "b": 10},
        hoverlabel={"bgcolor": SURFACE, "font": {"color": TEXT}},
        legend={"orientation": "h", "y": -0.15, "font": {"color": TEXT_SECONDARY}},
        showlegend=bool(spec.series),
    )
    axis = {
        "automargin": True,  # make room for long labels; not every renderer does by default
        "gridcolor": GRID,
        "zeroline": False,
        "linecolor": GRID,
        "tickfont": {"color": TEXT_SECONDARY},
        "title": {"font": {"color": TEXT_SECONDARY}},
    }
    fig.update_xaxes(axis, title_text=x_title.replace("_", " "))
    fig.update_yaxes(axis, title_text=y_title.replace("_", " "))
    return fig


def _natural_order(series: pd.Series) -> bool:
    """Integers like review_score 1..5 keep their order instead of being ranked."""
    return pd.api.types.is_integer_dtype(series)


def render_chart(df: pd.DataFrame, spec: ChartSpec) -> go.Figure | None:
    """Plotly figure for ``spec``; None for kpi/table/none (shown as numbers or a table)."""
    if spec.kind in ("none", "kpi", "table"):
        return None
    hover_num = ",.2f" if not pd.api.types.is_integer_dtype(df[spec.y]) else ",d"

    if spec.kind == "line":
        fig = go.Figure()
        groups = df.groupby(spec.series, dropna=False) if spec.series else [(None, df)]
        agg = "mean" if is_average(spec.y) else "sum"
        # choose_chart caps series at MAX_LINES == len(SERIES): hues are never cycled.
        for i, (name, part) in enumerate(groups):
            line = part.groupby(spec.x)[spec.y].agg(agg).sort_index()
            hover = f"%{{x}}<br>{spec.y}: %{{y:{hover_num}}}<extra>{name or ''}</extra>"
            fig.add_trace(
                go.Scatter(
                    x=line.index.astype(str),
                    y=line.values,
                    mode="lines+markers",
                    name=str(name) if name is not None else spec.y,
                    line={"width": 2, "color": SERIES[i]},
                    marker={"size": 8, "line": {"width": 2, "color": SURFACE}},
                    hovertemplate=hover,
                )
            )
        return _layout(fig, spec, spec.x, spec.y)

    if spec.kind == "bar":
        data = df[[spec.x, spec.y]].dropna(subset=[spec.y]).copy()
        data[spec.x] = data[spec.x].map(lambda v: "(missing)" if pd.isna(v) else str(v))
        if _natural_order(df[spec.x]):
            fig = go.Figure(
                go.Bar(
                    x=data[spec.x],
                    y=data[spec.y],
                    marker={"color": SERIES[0], "cornerradius": 4},
                    hovertemplate=f"%{{x}}<br>{spec.y}: %{{y:{hover_num}}}<extra></extra>",
                )
            )
            fig.update_layout(bargap=0.15)
            return _layout(fig, spec, spec.x, spec.y)
        data = data.sort_values(spec.y, ascending=False).head(MAX_BARS)
        data = data.iloc[::-1]  # largest at the top of a horizontal bar chart
        fig = go.Figure(
            go.Bar(
                x=data[spec.y],
                y=data[spec.x],
                orientation="h",
                marker={"color": SERIES[0], "cornerradius": 4},
                hovertemplate=f"%{{y}}<br>{spec.y}: %{{x:{hover_num}}}<extra></extra>",
            )
        )
        fig.update_layout(bargap=0.15, height=max(320, 26 * len(data) + 120))
        return _layout(fig, spec, spec.y, "")

    # scatter
    fig = go.Figure(
        go.Scatter(
            x=df[spec.x],
            y=df[spec.y],
            mode="markers",
            marker={"size": 8, "color": SERIES[0], "line": {"width": 2, "color": SURFACE}},
            hovertemplate=f"{spec.x}: %{{x}}<br>{spec.y}: %{{y}}<extra></extra>",
        )
    )
    return _layout(fig, spec, spec.x, spec.y)
