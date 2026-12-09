"""Validate LLM-written SQL before it touches the database.

Works on the parsed syntax tree (AST), never on raw text, so tricks like comments,
odd casing, CTE-wrapped writes or a second statement after ``;`` don't get through.

Checks, in order (the first three stop early, since later checks need a sane tree):
1. Parses as exactly one SQLite statement.
2. The top level is a SELECT or a set operation (UNION/INTERSECT/EXCEPT); CTEs allowed.
3. No write/DDL/admin node anywhere in the tree (INSERT, DROP, ATTACH, PRAGMA, ...).
4. No blocked functions (``load_extension``, ``readfile``, ...).
5. Every table exists (CTE names count); no table-valued functions or schema prefixes.
6. Every column resolves, via SQLGlot's ``qualify`` (handles aliases, CTEs, joins,
   subqueries and correlated references).
7. The outermost query gets ``LIMIT <max_rows>`` if it has none (or a larger one).

Fails closed: any unexpected exception while validating means "reject".

The returned SQL is regenerated from the validated tree, so what runs is exactly what
was checked. Error messages are written for the repair step: specific, with hints.
"""

from __future__ import annotations

import difflib
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError, SqlglotError
from sqlglot.optimizer.qualify import qualify

DIALECT = "sqlite"
DEFAULT_MAX_ROWS = 1000

Schema = Mapping[str, Mapping[str, str]]

# SQLGlot logs a warning when it falls back to a generic Command node; we reject those
# anyway, so the warning is just noise.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

# Node types that must not appear anywhere in the tree. Looked up by name so the list
# survives SQLGlot renaming or adding classes between versions.
_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "AlterTable",
    "TruncateTable", "Attach", "Detach", "Pragma", "Command", "Transaction", "Commit",
    "Rollback", "Into", "Copy", "LoadData", "Analyze", "Use", "Set", "Grant", "Revoke",
    "Describe", "Show", "Cache", "Uncache", "Refresh", "Kill",
)  # fmt: skip
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if hasattr(exp, n)
)

BLOCKED_FUNCTIONS = frozenset(
    {
        "load_extension",  # loads native code
        "readfile",  # sqlite3 CLI / fileio extension: reads arbitrary files
        "writefile",  # ... writes arbitrary files
        "edit",  # CLI: opens an editor
        "fts3_tokenizer",  # historically exploitable
        "zipfile",
        "sqlar_compress",
        "sqlar_uncompress",
        "randomblob",  # randomblob(1e9) allocates a gigabyte; no analytic use
        "zeroblob",  # same
    }
)

_ALLOWED_TOP_LEVEL = (exp.Select, exp.SetOperation)
# printf/format can build a gigabyte string in one call ('%.*c', 1e9), which the
# executor's timeout can't interrupt. Allow literal formats with small widths only.
_FORMAT_FUNCTIONS = frozenset({"printf", "format"})
_WIDE_FORMAT = re.compile(r"%[-+ 0#,!]*(?:\*|\d{4,}|\d*\.(?:\*|\d{4,}))")
_UNRESOLVED_COLUMN = re.compile(r"Column '([^']+)' could not be resolved(?! for table)")
_UNKNOWN_COLUMN = re.compile(r"Unknown column: (\S+)")
_UNKNOWN_QUALIFIER = re.compile(r"Column '([^']+)' could not be resolved for table: '([^']+)'")


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    sql: str  # safe, LIMIT-ed SQL if ok; the input SQL otherwise
    errors: tuple[str, ...] = field(default_factory=tuple)
    # True when the guard added or lowered the outer LIMIT: a result with exactly
    # ``max_rows`` rows may then have been cut off.
    limit_enforced: bool = False


def guard_sql(sql: str, schema: Schema, max_rows: int = DEFAULT_MAX_ROWS) -> GuardResult:
    """Validate ``sql`` against ``schema``. Never raises; problems go into ``errors``."""

    def reject(*errors: str) -> GuardResult:
        return GuardResult(ok=False, sql=sql, errors=tuple(errors))

    if not sql or not sql.strip():
        return reject("Empty query.")

    schema_lc = _normalize_schema(schema)
    try:
        # 1. exactly one statement ------------------------------------------------------
        try:
            statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
        except ParseError as exc:
            return reject(f"SQL syntax error: {_first_line(exc)}")
        if len(statements) != 1:
            return reject(
                f"Expected exactly one SQL statement, found {len(statements)}. "
                "Return a single SELECT query."
            )
        tree = statements[0]

        # 2. top level is a query ---------------------------------------------------------
        if not isinstance(tree, _ALLOWED_TOP_LEVEL):
            return reject(
                f"Only read-only SELECT queries are allowed (got {tree.key.upper()}). "
                "CTEs (WITH ...) and UNION/INTERSECT/EXCEPT are fine."
            )

        if any(not select.expressions for select in tree.find_all(exp.Select)):
            return reject("Incomplete query: a SELECT has no output columns.")

        # 3. no write/DDL anywhere --------------------------------------------------------
        forbidden = sorted({node.key.upper() for node in tree.find_all(*FORBIDDEN_NODES)})
        if forbidden:
            return reject(f"Forbidden operation(s) inside the query: {', '.join(forbidden)}.")

        errors: list[str] = []

        # 4. blocked functions ------------------------------------------------------------
        for name in sorted({_function_name(f) for f in tree.find_all(exp.Func)}):
            if name in BLOCKED_FUNCTIONS:
                errors.append(f"Function '{name}' is not allowed.")

        errors.extend(_check_format_strings(tree))

        # 5. tables -----------------------------------------------------------------------
        errors.extend(_check_tables(tree, schema_lc))
        if errors:
            return reject(*errors)

        # 6. columns ----------------------------------------------------------------------
        column_error = _check_columns(tree, schema_lc)
        if column_error:
            return reject(column_error)

        # 7. row limit --------------------------------------------------------------------
        limited, enforced = _enforce_limit(tree, max_rows)
        return GuardResult(
            ok=True, sql=limited.sql(dialect=DIALECT), errors=(), limit_enforced=enforced
        )

    except Exception as exc:  # fail closed: anything unexpected is a rejection
        return reject(f"Query could not be validated ({type(exc).__name__}: {_first_line(exc)}).")


# ----------------------------------------------------------------------------- helpers


def _normalize_schema(schema: Schema) -> dict[str, dict[str, str]]:
    # SQLite identifiers are case-insensitive; SQLGlot's sqlite dialect lowercases too.
    return {t.lower(): {c.lower(): ty for c, ty in cols.items()} for t, cols in schema.items()}


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _function_name(func: exp.Func) -> str:
    if isinstance(func, exp.Anonymous):
        return func.name.lower()
    return func.sql_name().lower()


def _check_format_strings(tree: exp.Expression) -> list[str]:
    errors = []
    for func in tree.find_all(exp.Func):
        name = _function_name(func)
        if name not in _FORMAT_FUNCTIONS:
            continue
        this = func.args.get("this")
        fmt = this if isinstance(this, exp.Expression) else (func.expressions or [None])[0]
        if not (isinstance(fmt, exp.Literal) and fmt.is_string):
            errors.append(f"{name}() needs a literal format string.")
        elif _WIDE_FORMAT.search(fmt.this):
            errors.append(f"{name}() widths must be literal and under 1000 (no '*').")
    return errors


def _check_tables(tree: exp.Expression, schema: dict[str, dict[str, str]]) -> list[str]:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    errors: list[str] = []
    unknown: list[str] = []
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            errors.append(
                f"Table-valued function '{table.this.sql(dialect=DIALECT)}' is not allowed; "
                "select from the database tables."
            )
            continue
        if table.args.get("db") or table.args.get("catalog"):
            errors.append(
                f"Don't prefix tables with a schema/database name: use '{table.name}' "
                f"instead of '{table.sql(dialect=DIALECT)}'."
            )
            continue
        name = table.name.lower()
        if name not in schema and name not in cte_names and name not in unknown:
            unknown.append(name)
    for name in unknown:
        close = difflib.get_close_matches(name, list(schema), n=2)
        hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        errors.append(
            f"Unknown table '{name}'.{hint} Available tables: {', '.join(sorted(schema))}."
        )
    return errors


def _check_columns(tree: exp.Expression, schema: dict[str, dict[str, str]]) -> str | None:
    try:
        qualify(
            tree.copy(),
            schema=schema,
            dialect=DIALECT,
            validate_qualify_columns=True,
        )
    except OptimizeError as exc:
        return _explain_column_error(_first_line(exc), tree, schema)
    except SqlglotError as exc:
        return f"Query could not be validated: {_first_line(exc)}"
    return None


def _explain_column_error(
    message: str, tree: exp.Expression, schema: dict[str, dict[str, str]]
) -> str:
    """Turn SQLGlot's terse message into something the repair step can act on."""
    referenced = sorted({t.name.lower() for t in tree.find_all(exp.Table)} & set(schema))
    available = "; ".join(f"{t}({', '.join(schema[t])})" for t in referenced)

    detail = message
    alias_match = _UNKNOWN_QUALIFIER.search(message)
    match = _UNRESOLVED_COLUMN.search(message) or _UNKNOWN_COLUMN.search(message)
    if alias_match:
        detail = (
            f"Column '{alias_match.group(1)}' is qualified with '{alias_match.group(2)}', "
            "which is not a table or alias defined in that part of the query."
        )
    elif match:
        col = match.group(1).lower()
        owners = [t for t in referenced if col in schema[t]]
        if len(owners) > 1 and match.re is _UNRESOLVED_COLUMN:
            detail = (
                f"Column '{col}' is ambiguous: it exists in {', '.join(owners)}. "
                "Prefix it with the table name or alias."
            )
        elif owners:
            # e.g. o.price where o is orders but price lives in order_items
            detail = (
                f"Column '{col}' is qualified with the wrong table: it belongs to "
                f"{', '.join(owners)}. Use that table's alias."
            )
        else:
            all_cols = sorted({c for t in referenced for c in schema[t]})
            close = difflib.get_close_matches(col, all_cols, n=3)
            if close:
                hint = f" Did you mean {', '.join(repr(c) for c in close)}?"
            else:
                hint = " If it is meant as a text value, use single quotes ('x', not \"x\")."
            detail = f"Column '{col}' does not exist in the referenced tables.{hint}"
    return f"{detail} Available columns: {available}." if available else detail


def _enforce_limit(tree: exp.Query, max_rows: int) -> tuple[exp.Query, bool]:
    """Add ``LIMIT max_rows`` to the outermost query, or lower a larger literal limit.

    Returns the new tree and whether the limit was added/lowered. A non-literal LIMIT
    expression is left alone; the executor's row cap still applies.
    """
    tree = tree.copy()
    limit = tree.args.get("limit")
    if limit is None:
        return tree.limit(max_rows, dialect=DIALECT, copy=False), True

    value = limit.expression
    unbounded = isinstance(value, exp.Var) and value.name.upper() == "ALL"  # SQLite LIMIT -1
    too_big = (
        isinstance(value, exp.Literal) and value.is_int and not 0 <= int(value.name) <= max_rows
    )
    if unbounded or too_big or isinstance(value, exp.Neg):
        limit.set("expression", exp.Literal.number(max_rows))
        return tree, True
    return tree, False
