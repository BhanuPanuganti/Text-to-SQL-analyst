"""Read the live database schema (tables, columns, keys) via SQLite's PRAGMAs.

The result feeds three consumers:
* the SQL guard (``to_sqlglot()``: which tables/columns exist),
* schema linking and prompts (``render()``: compact text for the LLM),
* join hints (declared foreign keys).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    type: str
    primary_key: bool
    not_null: bool


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class TableInfo:
    name: str
    columns: tuple[ColumnInfo, ...]
    foreign_keys: tuple[ForeignKey, ...]
    row_count: int | None = None

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass(frozen=True)
class DatabaseSchema:
    tables: dict[str, TableInfo]

    @property
    def table_names(self) -> list[str]:
        return list(self.tables)

    def to_sqlglot(self) -> dict[str, dict[str, str]]:
        """``{table: {column: type}}``, the shape SQLGlot's optimizer expects."""
        return {t.name: {c.name: c.type or "TEXT" for c in t.columns} for t in self.tables.values()}

    def render(self, tables: Iterable[str] | None = None) -> str:
        """Compact, LLM-friendly description of (a subset of) the schema."""
        names = list(tables) if tables is not None else self.table_names
        blocks = []
        for name in names:
            table = self.tables[name]
            header = f"TABLE {table.name}"
            if table.row_count is not None:
                header += f"  -- {table.row_count:,} rows"
            lines = [header]
            for col in table.columns:
                flags = " PK" if col.primary_key else ""
                lines.append(f"  {col.name} {col.type}{flags}")
            for fk in table.foreign_keys:
                lines.append(f"  FK {fk.column} -> {fk.ref_table}.{fk.ref_column}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def introspect(conn: sqlite3.Connection, with_row_counts: bool = True) -> DatabaseSchema:
    """Read every user table (SQLite's internal ``sqlite_*`` tables are skipped)."""
    names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY name"
        )
    ]
    tables: dict[str, TableInfo] = {}
    for name in names:
        q = _quote_ident(name)
        # table_info rows: (cid, name, type, notnull, default, pk)
        columns = tuple(
            ColumnInfo(name=r[1], type=r[2].upper(), primary_key=r[5] > 0, not_null=bool(r[3]))
            for r in conn.execute(f"PRAGMA table_info({q})")
        )
        # foreign_key_list rows: (id, seq, table, from, to, on_update, on_delete, match)
        fks = tuple(
            ForeignKey(column=r[3], ref_table=r[2], ref_column=r[4])
            for r in conn.execute(f"PRAGMA foreign_key_list({q})")
        )
        count = conn.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0] if with_row_counts else None
        tables[name] = TableInfo(name=name, columns=columns, foreign_keys=fks, row_count=count)
    return DatabaseSchema(tables=tables)
