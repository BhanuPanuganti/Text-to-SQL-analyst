"""Compute facts from a query result with pandas.

The LLM never does arithmetic: this module computes every number (totals, shares,
trends, top/bottom, outliers, sample sizes) and the narrator only puts them into words.
Each ``Fact`` carries its numbers, which ``number_check`` uses as the allowed set.

Shapes handled:
* single row            -> each value
* time + measure        -> first/last, change, peak/low, trend, biggest move
* category + measure    -> top/bottom, total and shares (additive measures only),
                           spread and low-sample groups (averages), outliers
* anything else         -> per-measure min/max/mean
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LOW_SAMPLE = 30  # groups with fewer rows behind an average get a caveat
MAX_LISTED = 3
LIST_ALL = 10  # up to this many groups, every one is listed so none goes unmentioned

# Column-name tokens (split on "_") that mark a non-additive measure: summing or taking
# shares of these is meaningless.
_AVERAGE_TOKENS = {
    "avg",
    "average",
    "mean",
    "median",
    "rate",
    "pct",
    "percent",
    "percentage",
    "share",
    "ratio",
    "score",
    "rating",
}
_COUNT_TOKENS = {"n", "count", "cnt", "num", "number"}
_TIME_TOKENS = {"month", "year", "date", "day", "week", "quarter", "period", "ym", "time"}
_ID_TOKENS = {"id", "zip", "prefix", "code"}
_TIME_VALUE = re.compile(r"^\d{4}(-(\d{2}|Q[1-4]|W\d{2}))?(-\d{2})?( \d{2}:\d{2}(:\d{2})?)?$")


# ----------------------------------------------------------------------------- formatting


def fmt(value: float | int | None, decimals: int | None = None) -> str:
    """Canonical number format used in every fact: 1,234 / 1,234.57 / n/a."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if decimals is None:
        decimals = 0 if float(value).is_integer() else 2
    return f"{value:,.{decimals}f}"


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


# ------------------------------------------------------------------------------ profiling


def _tokens(name: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", name.lower())) - {""}


@dataclass(frozen=True)
class Profile:
    time_col: str | None
    category_col: str | None
    measures: tuple[str, ...]
    count_col: str | None  # sample size behind averages, if returned

    @property
    def primary(self) -> str | None:
        return self.measures[0] if self.measures else None


def is_average(column: str) -> bool:
    return bool(_tokens(column) & _AVERAGE_TOKENS)


def _is_time(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    values = series.dropna()
    if values.empty:
        return False
    if pd.api.types.is_integer_dtype(values) and _tokens(series.name) & {"year"}:
        return values.between(1900, 2100).all()
    return values.map(lambda v: isinstance(v, str) and bool(_TIME_VALUE.match(v))).all()


def profile(df: pd.DataFrame) -> Profile:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    time_col = next((c for c in df.columns if _is_time(df[c])), None)
    category_col = next(
        (c for c in df.columns if c != time_col and c not in numeric),
        None,
    )
    if category_col is None and len(numeric) >= 2:
        # e.g. "review_score | n": a small set of unique integers is a category, not a measure
        for col in numeric:
            values = df[col].dropna()
            if (
                col != time_col
                and pd.api.types.is_integer_dtype(values)
                and values.is_unique
                and len(values) <= 20
                and not _tokens(col) & _COUNT_TOKENS
            ):
                category_col = col
                break
    measures = [
        c for c in numeric if c not in (time_col, category_col) and not _tokens(c) & _ID_TOKENS
    ]
    has_average = any(is_average(c) for c in measures)
    count_col = None
    if has_average:
        count_col = next((c for c in measures if _tokens(c) & _COUNT_TOKENS), None)
        if count_col:
            measures.remove(count_col)
            # averages first: they're the point of the question
            measures.sort(key=lambda c: not is_average(c))
    return Profile(time_col, category_col, tuple(measures), count_col)


# ----------------------------------------------------------------------------- the facts


@dataclass(frozen=True)
class Fact:
    kind: str
    text: str
    numbers: tuple[float, ...] = ()


@dataclass(frozen=True)
class Insights:
    facts: tuple[Fact, ...]
    caveats: tuple[str, ...] = ()
    profile: Profile | None = None
    row_count: int = 0
    extra_numbers: tuple[float, ...] = field(default=())  # e.g. sample sizes in caveats

    def allowed_numbers(self) -> list[float]:
        nums = [n for f in self.facts for n in f.numbers]
        return [*nums, *self.extra_numbers, float(self.row_count)]

    def render(self) -> str:
        lines = [f"- {f.text}" for f in self.facts]
        lines += [f"- Caveat: {c}" for c in self.caveats]
        return "\n".join(lines)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric-looking object columns (SQLite can return mixed types)."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            converted = pd.to_numeric(out[col], errors="coerce")
            if converted.notna().sum() == out[col].notna().sum() and out[col].notna().any():
                out[col] = converted
    return out


def _label(value) -> str:
    return (
        "(missing)"
        if value is None or (isinstance(value, float) and np.isnan(value))
        else str(value)
    )


def _single_row(df: pd.DataFrame, prof: Profile) -> list[Fact]:
    row = df.iloc[0]
    facts = []
    for col in df.columns:
        value = row[col]
        if pd.isna(value):  # e.g. SUM() over no rows; the column then isn't even numeric
            facts.append(Fact("value", f"{col}: no value (nothing matched)"))
        elif col in prof.measures or col == prof.count_col:
            facts.append(Fact("value", f"{col}: {fmt(value)}", (float(value),)))
        else:
            facts.append(Fact("label", f"{col}: {_label(value)}"))
    return facts


def _time_facts(df: pd.DataFrame, prof: Profile) -> tuple[list[Fact], list[str]]:
    m, t = prof.primary, prof.time_col
    agg = "mean" if is_average(m) else "sum"
    series = df.groupby(t, dropna=True)[m].agg(agg).sort_index()
    series = series.dropna()
    facts: list[Fact] = []
    caveats: list[str] = []
    if len(series) < 2:
        return facts, caveats
    first_p, last_p = series.index[0], series.index[-1]
    first, last = float(series.iloc[0]), float(series.iloc[-1])
    facts.append(
        Fact(
            "range",
            f"{m} covers {len(series)} periods, {first_p} to {last_p}",
            (float(len(series)),),
        )
    )
    facts.append(
        Fact(
            "first_last",
            f"{m} went from {fmt(first)} in {first_p} to {fmt(last)} in {last_p}",
            (first, last),
        )
    )
    if first != 0:
        pct = (last - first) / abs(first) * 100
        facts.append(
            Fact(
                "change",
                f"change from first to last period: {fmt(last - first)} ({fmt_pct(pct)})",
                (last - first, pct, abs(last - first), abs(pct)),
            )
        )
    peak_p, low_p = series.idxmax(), series.idxmin()
    facts.append(
        Fact("peak", f"highest {m}: {fmt(series.max())} in {peak_p}", (float(series.max()),))
    )
    facts.append(Fact("low", f"lowest {m}: {fmt(series.min())} in {low_p}", (float(series.min()),)))
    if len(series) >= 3:
        slope = np.polyfit(np.arange(len(series)), series.to_numpy(dtype=float), 1)[0]
        scale = series.abs().mean() or 1
        direction = (
            "upward" if slope / scale > 0.02 else "downward" if slope / scale < -0.02 else "flat"
        )
        facts.append(Fact("trend", f"overall trend: {direction}"))
        diffs = series.diff().dropna()
        up_p = diffs.idxmax()
        facts.append(
            Fact(
                "biggest_rise",
                f"biggest rise: {fmt(diffs.max())} into {up_p}",
                (float(diffs.max()),),
            )
        )
        if diffs.min() < 0:
            facts.append(
                Fact(
                    "biggest_drop",
                    f"biggest drop: {fmt(diffs.min())} into {diffs.idxmin()}",
                    (float(diffs.min()), float(abs(diffs.min()))),
                )
            )
        median = float(series.median())
        if agg == "sum" and median > 0 and last < 0.5 * median:
            caveats.append(
                f"the last period ({last_p}) is far below the typical level; it may be incomplete"
            )
    return facts, caveats


def _category_facts(
    df: pd.DataFrame, prof: Profile, limited: bool = False
) -> tuple[list[Fact], list[str], list[float]]:
    """``limited``: the SQL kept only some rows (top N), so totals are of those rows."""
    m, cat = prof.primary, prof.category_col
    data = df[[cat, m] + ([prof.count_col] if prof.count_col else [])].dropna(subset=[m])
    data = data.sort_values(m, ascending=False)
    facts: list[Fact] = []
    caveats: list[str] = []
    extra: list[float] = []
    if data.empty:
        return facts, caveats, extra
    n = len(data)
    facts.append(Fact("groups", f"{n} {cat} values", (float(n),)))
    top = data.head(MAX_LISTED)
    listed = "; ".join(f"{_label(r[cat])} {fmt(r[m])}" for _, r in top.iterrows())
    facts.append(Fact("top", f"highest {m}: {listed}", tuple(float(v) for v in top[m])))
    if MAX_LISTED < n <= LIST_ALL:
        listed = "; ".join(f"{_label(r[cat])} {fmt(r[m])}" for _, r in data.iterrows())
        facts.append(
            Fact("all", f"all {cat} values, highest first: {listed}", tuple(map(float, data[m])))
        )
    if n > MAX_LISTED:
        bottom = data.iloc[-1]
        facts.append(
            Fact(
                "bottom", f"lowest {m}: {_label(bottom[cat])} {fmt(bottom[m])}", (float(bottom[m]),)
            )
        )

    values = data[m].astype(float)
    if not is_average(m) and (values >= 0).all() and values.sum() > 0:
        total = float(values.sum())
        scope = f"the {n} {cat} values shown" if limited else f"all {cat} values"
        facts.append(Fact("total", f"total {m} across {scope}: {fmt(total)}", (total,)))
        of_total = "of the total of the rows shown" if limited else "of the total"
        shares = values / total * 100
        top1 = float(shares.iloc[0])
        facts.append(
            Fact(
                "top_share",
                f"{_label(data.iloc[0][cat])} accounts for {fmt_pct(top1)} {of_total}",
                (top1, round(top1, 1)),
            )
        )
        if n > MAX_LISTED:
            top3 = float(shares.head(MAX_LISTED).sum())
            facts.append(
                Fact(
                    "top3_share",
                    f"the top {MAX_LISTED} account for {fmt_pct(top3)} {of_total}",
                    (top3, float(MAX_LISTED)),
                )
            )
    else:
        spread = float(values.max() - values.min())
        facts.append(
            Fact(
                "spread",
                f"{m} ranges from {fmt(values.min())} to {fmt(values.max())} "
                f"(spread {fmt(spread)})",
                (float(values.min()), float(values.max()), spread),
            )
        )
        if prof.count_col:
            counts = data[prof.count_col].astype(float)
            weighted = float((values * counts).sum() / counts.sum()) if counts.sum() else None
            if weighted is not None:
                facts.append(
                    Fact(
                        "weighted_mean",
                        f"overall {m} weighted by {prof.count_col}: {fmt(weighted)}",
                        (weighted,),
                    )
                )
            small = data[counts < LOW_SAMPLE]
            if not small.empty:
                names = ", ".join(
                    f"{_label(r[cat])} (n={fmt(r[prof.count_col])})"
                    for _, r in small.head(5).iterrows()
                )
                more = f" and {len(small) - 5} more" if len(small) > 5 else ""
                caveats.append(
                    f"{len(small)} {cat} values rest on fewer than {LOW_SAMPLE} records, "
                    f"so their {m} is unreliable: {names}{more}"
                )
                extra += [float(len(small)), float(LOW_SAMPLE), *map(float, small[prof.count_col])]

    if n >= 8:
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            high = data[values > q3 + 1.5 * iqr]
            low = data[values < q1 - 1.5 * iqr]
            for label, rows in (("unusually high", high), ("unusually low", low)):
                if not rows.empty:
                    names = ", ".join(
                        f"{_label(r[cat])} ({fmt(r[m])})"
                        for _, r in rows.head(MAX_LISTED).iterrows()
                    )
                    facts.append(
                        Fact(
                            "outliers",
                            f"{label} {m}: {names}",
                            tuple(float(v) for v in rows.head(MAX_LISTED)[m]),
                        )
                    )
    missing = df[cat].isna().sum()
    if missing:
        caveats.append(f"{int(missing)} row(s) have no {cat} value")
        extra.append(float(missing))
    return facts, caveats, extra


def _generic_facts(df: pd.DataFrame, prof: Profile) -> list[Fact]:
    facts = [Fact("rows", f"{len(df)} rows", (float(len(df)),))]
    for m in prof.measures[:3]:
        s = df[m].dropna().astype(float)
        if not s.empty:
            facts.append(
                Fact(
                    "summary",
                    f"{m}: min {fmt(s.min())}, max {fmt(s.max())}, mean {fmt(s.mean())}",
                    (float(s.min()), float(s.max()), float(s.mean())),
                )
            )
    return facts


def compute_insights(df: pd.DataFrame, truncated: bool = False, limited: bool = False) -> Insights:
    """Facts and caveats for a query result.

    ``truncated``: the row cap cut the result. ``limited``: the SQL itself kept only
    the first N rows (e.g. "top 5"), so totals and shares cover those rows only.
    """
    if df.empty:
        return Insights(facts=(Fact("empty", "the query returned no rows"),), row_count=0)
    df = _clean(df)
    prof = profile(df)
    caveats: list[str] = []
    extra: list[float] = []

    if len(df) == 1:
        facts = _single_row(df, prof)
    elif prof.primary and prof.time_col:
        facts, caveats = _time_facts(df, prof)
        if prof.category_col and df[prof.category_col].nunique() > 1:
            cat_facts, cat_caveats, extra = _category_facts(
                df.groupby(prof.category_col, as_index=False, dropna=False)[
                    list(prof.measures)
                ].agg("mean" if is_average(prof.primary) else "sum"),
                Profile(None, prof.category_col, prof.measures, None),
                limited,
            )
            facts += cat_facts
            caveats += cat_caveats
    elif prof.primary and prof.category_col:
        facts, caveats, extra = _category_facts(df, prof, limited)
    else:
        facts = _generic_facts(df, prof)

    if limited and not truncated and len(df) > 1:
        caveats.append(
            f"the query keeps only {len(df):,} rows (a top-N limit), so any total or share "
            "covers those rows, not everything"
        )
    if truncated:
        caveats.append(
            f"only the first {len(df):,} rows were returned; totals cover those rows only"
        )
    return Insights(
        facts=tuple(facts),
        caveats=tuple(caveats),
        profile=prof,
        row_count=len(df),
        extra_numbers=tuple(extra),
    )
