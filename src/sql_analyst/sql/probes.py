"""Decide whether an empty result is real or caused by a bad filter value.

An empty result can be the correct answer ("orders from Antarctica: none"). But it is
often a symptom of a filter on a value that doesn't exist: ``order_status = 'Delivered'``
(wrong case) or ``customer_city = 'são paulo'`` (Olist stores 'sao paulo').

For every string literal compared to a column in a WHERE clause (``=``, ``IN``, ``LIKE``):
1. Follow the column back to its real table (through aliases, CTEs and subqueries).
2. Probe the value: ``SELECT 1 FROM t WHERE col = ? LIMIT 1``.
3. Not found -> probe case-insensitively. Found that way -> ``case_mismatch``,
   otherwise ``not_found``; both come with suggestions of real values.

No findings -> the filters are valid and the empty result is accepted as the answer.
Values are always bound as parameters, never pasted into SQL.
"""

from __future__ import annotations

import difflib
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, traverse_scope

DIALECT = "sqlite"
# Above this many distinct values, fuzzy suggestions are skipped (too slow, too noisy).
MAX_DISTINCT_FOR_SUGGESTIONS = 10_000

Operator = Literal["=", "IN", "LIKE"]


@dataclass(frozen=True)
class FilterLiteral:
    table: str
    column: str
    op: Operator
    value: str


@dataclass(frozen=True)
class ProbeFinding:
    filter: FilterLiteral
    kind: Literal["case_mismatch", "not_found"]
    suggestions: tuple[str, ...] = ()

    def message(self) -> str:
        f = self.filter
        where = f"{f.table}.{f.column}"
        if self.kind == "case_mismatch":
            return (
                f"Filter {where} {f.op} '{f.value}' matches nothing because of letter case; "
                f"the stored value is {', '.join(repr(s) for s in self.suggestions)}."
            )
        hint = (
            f" Closest existing values: {', '.join(repr(s) for s in self.suggestions)}."
            if self.suggestions
            else ""
        )
        return f"Filter {where} {f.op} '{f.value}' matches no rows: that value doesn't exist.{hint}"


# ---------------------------------------------------------------------------- extraction


def _resolve(scope: Scope, alias: str, column: str, depth: int = 0) -> tuple[str, str] | None:
    """Follow ``alias.column`` to ``(real_table, real_column)``; None if not traceable
    (computed column, aggregate, too deep)."""
    if depth > 5:
        return None
    source = scope.sources.get(alias)
    if isinstance(source, exp.Table):
        return source.name, column
    if isinstance(source, Scope):
        select = source.expression
        if not isinstance(select, exp.Select):  # e.g. a UNION inside a CTE
            return None
        for projection in select.expressions:
            if projection.alias_or_name == column:
                inner = projection.this if isinstance(projection, exp.Alias) else projection
                if isinstance(inner, exp.Column) and inner.table:
                    return _resolve(source, inner.table, inner.name, depth + 1)
                return None
    return None


def _string_literal(node: exp.Expression) -> str | None:
    return node.this if isinstance(node, exp.Literal) and node.is_string else None


def extract_filter_literals(
    sql: str, schema: Mapping[str, Mapping[str, str]]
) -> list[FilterLiteral]:
    """String literals compared with real table columns in any WHERE clause."""
    try:
        tree = sqlglot.parse_one(sql, read=DIALECT)
        tree = qualify(tree, schema=dict(schema), dialect=DIALECT, validate_qualify_columns=False)
    except sqlglot.errors.SqlglotError:
        return []

    found: list[FilterLiteral] = []
    for scope in traverse_scope(tree):
        where = scope.expression.args.get("where")
        if where is None:
            continue
        for node in where.find_all(exp.EQ, exp.In, exp.Like):
            if node.parent_select is not scope.expression:
                continue  # belongs to a nested subquery: handled in its own scope
            pairs: list[tuple[exp.Expression, str, Operator]] = []
            if isinstance(node, exp.EQ):
                left, right = node.this.unnest(), node.expression.unnest()
                for col, lit in ((left, right), (right, left)):
                    value = _string_literal(lit)
                    if isinstance(col, exp.Column) and value is not None:
                        pairs.append((col, value, "="))
            elif isinstance(node, exp.In):
                col = node.this.unnest()
                for lit in node.expressions:
                    value = _string_literal(lit.unnest())
                    if isinstance(col, exp.Column) and value is not None:
                        pairs.append((col, value, "IN"))
            else:  # LIKE
                col = node.this.unnest()
                value = _string_literal(node.expression.unnest())
                if isinstance(col, exp.Column) and value is not None:
                    pairs.append((col, value, "LIKE"))

            for col, value, op in pairs:
                resolved = _resolve(scope, col.table, col.name)
                if resolved and resolved[0] in schema:
                    item = FilterLiteral(resolved[0], resolved[1], op, value)
                    if item not in found:
                        found.append(item)
    return found


# ------------------------------------------------------------------------------- probing


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _exists(conn: sqlite3.Connection, table: str, column: str, cond: str, value: str) -> bool:
    sql = f"SELECT 1 FROM {_q(table)} WHERE {_q(column)} {cond} LIMIT 1"
    return conn.execute(sql, (value,)).fetchone() is not None


def _close_values(conn: sqlite3.Connection, table: str, column: str, value: str) -> list[str]:
    count = conn.execute(f"SELECT COUNT(DISTINCT {_q(column)}) FROM {_q(table)}").fetchone()[0]
    if count > MAX_DISTINCT_FOR_SUGGESTIONS:
        return []
    values = [
        r[0]
        for r in conn.execute(
            f"SELECT DISTINCT {_q(column)} FROM {_q(table)} WHERE {_q(column)} IS NOT NULL"
        )
        if isinstance(r[0], str)
    ]
    target = value.strip("%").lower()
    lowered = {v.lower(): v for v in values}
    close = difflib.get_close_matches(target, list(lowered), n=5, cutoff=0.6)
    if not close:  # substring fallback: 'beauty' -> 'health_beauty'
        close = [v for v in lowered if target and target in v][:5]
    if not close and count <= 30:  # tiny vocabulary: just list it
        close = sorted(lowered)[:30]
    return [lowered[c] for c in close]


def probe_filters(conn: sqlite3.Connection, filters: list[FilterLiteral]) -> list[ProbeFinding]:
    findings = []
    for f in filters:
        if f.op == "LIKE":
            if not _exists(conn, f.table, f.column, "LIKE ?", f.value):
                findings.append(
                    ProbeFinding(
                        f, "not_found", tuple(_close_values(conn, f.table, f.column, f.value))
                    )
                )
            continue
        if _exists(conn, f.table, f.column, "= ?", f.value):
            continue
        if _exists(conn, f.table, f.column, "= ? COLLATE NOCASE", f.value):
            actual = conn.execute(
                f"SELECT DISTINCT {_q(f.column)} FROM {_q(f.table)} "
                f"WHERE {_q(f.column)} = ? COLLATE NOCASE LIMIT 3",
                (f.value,),
            ).fetchall()
            findings.append(ProbeFinding(f, "case_mismatch", tuple(r[0] for r in actual)))
        else:
            findings.append(
                ProbeFinding(f, "not_found", tuple(_close_values(conn, f.table, f.column, f.value)))
            )
    return findings


def check_empty_result(
    conn: sqlite3.Connection, sql: str, schema: Mapping[str, Mapping[str, str]]
) -> list[ProbeFinding]:
    """Findings that explain an empty result; [] means the empty result is genuine."""
    return probe_filters(conn, extract_filter_literals(sql, schema))
