"""Run a (guarded) SELECT with a wall-clock timeout and a row cap."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

# How many SQLite VM instructions run between timeout checks. Small enough to react
# within milliseconds, large enough that the check itself costs nothing measurable.
_PROGRESS_INTERVAL = 10_000


class QueryError(Exception):
    """SQLite rejected or failed the query. The message is fed to the repair step."""


class QueryTimeoutError(QueryError):
    """The query ran longer than the allowed time and was interrupted."""


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool  # True if there were more rows than ``max_rows``
    elapsed_ms: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


def execute_query(
    conn: sqlite3.Connection,
    sql: str,
    params: tuple[Any, ...] = (),
    *,
    timeout_s: float = 10.0,
    max_rows: int = 1000,
) -> QueryResult:
    """Execute ``sql`` and fetch at most ``max_rows`` rows.

    The timeout covers both executing and fetching, because SQLite computes rows lazily
    while they are fetched. It is enforced with ``set_progress_handler``: SQLite calls
    our function every N instructions and aborts the statement when it returns non-zero.
    """
    deadline = time.monotonic() + timeout_s
    timed_out = False

    def _check_deadline() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1  # non-zero = interrupt
        return 0

    start = time.perf_counter()
    conn.set_progress_handler(_check_deadline, _PROGRESS_INTERVAL)
    try:
        cursor = conn.execute(sql, params)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [d[0] for d in cursor.description or ()]
        cursor.close()
    except sqlite3.Error as exc:
        if timed_out:
            raise QueryTimeoutError(
                f"Query exceeded the {timeout_s:g}s time limit and was stopped. "
                "Simplify it (fewer joins, filter earlier, aggregate before joining)."
            ) from exc
        raise QueryError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        conn.set_progress_handler(None, 0)

    truncated = len(rows) > max_rows
    return QueryResult(
        columns=columns,
        rows=rows[:max_rows],
        truncated=truncated,
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )
