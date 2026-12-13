"""Execution accuracy: does the predicted result equal the gold result?

Rows are compared as multisets (row order ignored, duplicates counted), so
``ORDER BY`` differences don't matter but ``LIMIT`` and ``DISTINCT`` do.

Two verdicts:
* ``exact``: same columns up to order, same rows.
* ``relaxed``: every gold column appears in the prediction; extra columns are allowed
  (e.g. the agent adds ``n_orders`` next to an average, as its prompt asks it to).

A numeric-looking string equals the same number (``STRFTIME('%Y')`` gives ``'2018'``,
a ``CAST`` gives ``2018``); two strings must match exactly. Numbers match within a
relative 1e-4, or within half a cent when either side looks
rounded to 2 decimals (``ROUND(x, 2)`` in one query and not the other).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice, product
from typing import Any

Row = Sequence[Any]
MAX_COMBINATIONS = 2000  # column mappings tried for the relaxed check


@dataclass(frozen=True)
class Comparison:
    exact: bool
    relaxed: bool
    reason: str = ""  # why it failed, for failure analysis


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _as_number(v: Any, other: Any) -> float | None:
    """A number, or a numeric string compared against a number."""
    x = _num(v)
    if x is None and isinstance(v, str) and _num(other) is not None:
        try:
            return float(v)
        except ValueError:
            return None
    return x


def values_equal(a: Any, b: Any) -> bool:
    x, y = _as_number(a, b), _as_number(b, a)
    if x is not None and y is not None:
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        if math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-9):
            return True
        rounded = round(x, 2) == x or round(y, 2) == y
        return rounded and abs(x - y) <= 0.005 + 1e-9
    if a is None or b is None:
        return a is None and b is None
    return str(a) == str(b)


def _key(v: Any) -> tuple:
    x = _num(v)
    if x is None and isinstance(v, str):
        try:
            x = float(v)  # sort '2018' next to 2018 so they align
        except ValueError:
            x = None
    if x is not None:
        return (1, round(x, 2), "")
    if v is None:
        return (0, 0.0, "")
    return (2, 0.0, str(v))


def rows_equal(pred: Sequence[Row], gold: Sequence[Row]) -> bool:
    """Multiset equality with numeric tolerance."""
    if len(pred) != len(gold):
        return False
    p = sorted(pred, key=lambda r: tuple(_key(v) for v in r))
    g = sorted(gold, key=lambda r: tuple(_key(v) for v in r))
    if all(len(a) == len(b) and all(map(values_equal, a, b)) for a, b in zip(p, g, strict=True)):
        return True
    if len(p) > 500:  # sorted alignment failed; too big for pairwise matching
        return False
    unmatched = list(g)  # rounding at a boundary can break sorted alignment: match greedily
    for row in p:
        for i, cand in enumerate(unmatched):
            if len(row) == len(cand) and all(map(values_equal, row, cand)):
                del unmatched[i]
                break
        else:
            return False
    return True


def _project(rows: Sequence[Row], cols: Sequence[int]) -> list[tuple]:
    return [tuple(r[c] for c in cols) for r in rows]


def _column_matches(pred: Sequence[Row], gold: Sequence[Row], n_pred: int, g: int) -> list[int]:
    """Prediction columns whose values could be gold column ``g`` (same multiset)."""
    gold_col = [(r[g],) for r in gold]
    return [p for p in range(n_pred) if rows_equal([(r[p],) for r in pred], gold_col)]


def compare_results(
    pred_rows: Sequence[Row], gold_rows: Sequence[Row], n_pred_cols: int, n_gold_cols: int
) -> Comparison:
    if len(pred_rows) != len(gold_rows):
        return Comparison(False, False, f"row count {len(pred_rows)} vs gold {len(gold_rows)}")
    if not gold_rows:
        same = n_pred_cols == n_gold_cols
        return Comparison(same, True, "" if same else "both empty, different columns")
    if n_pred_cols < n_gold_cols:
        return Comparison(False, False, f"{n_pred_cols} columns vs gold {n_gold_cols}")

    candidates = [_column_matches(pred_rows, gold_rows, n_pred_cols, g) for g in range(n_gold_cols)]
    if not all(candidates):
        missing = [g for g, c in enumerate(candidates) if not c]
        return Comparison(
            False, False, f"values differ: no predicted column matches gold column(s) {missing}"
        )

    mappings = (
        m for m in product(*candidates) if len(set(m)) == len(m)
    )  # each gold column -> a distinct prediction column
    for mapping in islice(mappings, MAX_COMBINATIONS):
        if rows_equal(_project(pred_rows, mapping), gold_rows):
            exact = n_pred_cols == n_gold_cols
            return Comparison(exact, True, "" if exact else "extra columns")
    return Comparison(False, False, "values differ: columns match but rows pair up differently")
