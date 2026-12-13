"""Build ``olist.db`` from the Kaggle Olist CSVs.

The table layout lives in ``TABLES`` (one source of truth): the DDL, the CSV-to-column
mapping, type conversion, indexes and the expected row counts are all derived from it.

Design choices (see docs/decisions/0001-database-build.md):
* Timestamps are stored as ISO-8601 text ``YYYY-MM-DD HH:MM:SS`` with declared type
  ``TIMESTAMP`` so SQLite's ``date()``/``strftime()`` work and the type is self-describing.
* Zip-code prefixes are TEXT so leading zeros survive ("01046", not 1046).
* Two misspelled source columns (``*_lenght``) are renamed to ``*_length``.
* Foreign keys are declared (they document joins for schema linking) but not enforced,
  because the source data is not perfectly consistent.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

ColumnType = Literal["TEXT", "INTEGER", "REAL", "TIMESTAMP"]
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: ColumnType
    source: str | None = None  # CSV header, when it differs from ``name``
    not_null: bool = False

    @property
    def csv_name(self) -> str:
        return self.source or self.name


@dataclass(frozen=True)
class ForeignKeySpec:
    column: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class TableSpec:
    name: str
    csv_file: str
    columns: tuple[ColumnSpec, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKeySpec, ...] = ()
    indexes: tuple[tuple[str, ...], ...] = ()
    expected_rows: int | None = None  # row count of the public Kaggle release

    def ddl(self) -> str:
        parts = []
        for col in self.columns:
            line = f"    {col.name} {col.type}"
            if col.not_null:
                line += " NOT NULL"
            parts.append(line)
        if self.primary_key:
            parts.append(f"    PRIMARY KEY ({', '.join(self.primary_key)})")
        for fk in self.foreign_keys:
            parts.append(
                f"    FOREIGN KEY ({fk.column}) REFERENCES {fk.ref_table} ({fk.ref_column})"
            )
        body = ",\n".join(parts)
        return f"CREATE TABLE {self.name} (\n{body}\n)"

    def index_ddl(self) -> list[str]:
        return [
            f"CREATE INDEX idx_{self.name}_{'_'.join(cols)} ON {self.name} ({', '.join(cols)})"
            for cols in self.indexes
        ]


def _c(name: str, type_: ColumnType, source: str | None = None, not_null: bool = False):
    return ColumnSpec(name, type_, source, not_null)


def _fk(column: str, ref_table: str, ref_column: str | None = None) -> ForeignKeySpec:
    return ForeignKeySpec(column, ref_table, ref_column or column)


# Ordered so referenced tables are created first (purely cosmetic: FKs are not enforced).
TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="product_category_name_translation",
        csv_file="product_category_name_translation.csv",
        columns=(
            _c("product_category_name", "TEXT", not_null=True),
            _c("product_category_name_english", "TEXT"),
        ),
        primary_key=("product_category_name",),
        expected_rows=71,
    ),
    TableSpec(
        name="customers",
        csv_file="olist_customers_dataset.csv",
        columns=(
            _c("customer_id", "TEXT", not_null=True),
            _c("customer_unique_id", "TEXT", not_null=True),
            _c("customer_zip_code_prefix", "TEXT"),
            _c("customer_city", "TEXT"),
            _c("customer_state", "TEXT"),
        ),
        primary_key=("customer_id",),
        indexes=(("customer_unique_id",), ("customer_state",)),
        expected_rows=99_441,
    ),
    TableSpec(
        name="sellers",
        csv_file="olist_sellers_dataset.csv",
        columns=(
            _c("seller_id", "TEXT", not_null=True),
            _c("seller_zip_code_prefix", "TEXT"),
            _c("seller_city", "TEXT"),
            _c("seller_state", "TEXT"),
        ),
        primary_key=("seller_id",),
        indexes=(("seller_state",),),
        expected_rows=3_095,
    ),
    TableSpec(
        name="products",
        csv_file="olist_products_dataset.csv",
        columns=(
            _c("product_id", "TEXT", not_null=True),
            _c("product_category_name", "TEXT"),
            _c("product_name_length", "INTEGER", source="product_name_lenght"),
            _c("product_description_length", "INTEGER", source="product_description_lenght"),
            _c("product_photos_qty", "INTEGER"),
            _c("product_weight_g", "INTEGER"),
            _c("product_length_cm", "INTEGER"),
            _c("product_height_cm", "INTEGER"),
            _c("product_width_cm", "INTEGER"),
        ),
        primary_key=("product_id",),
        foreign_keys=(_fk("product_category_name", "product_category_name_translation"),),
        indexes=(("product_category_name",),),
        expected_rows=32_951,
    ),
    TableSpec(
        name="orders",
        csv_file="olist_orders_dataset.csv",
        columns=(
            _c("order_id", "TEXT", not_null=True),
            _c("customer_id", "TEXT", not_null=True),
            _c("order_status", "TEXT"),
            _c("order_purchase_timestamp", "TIMESTAMP"),
            _c("order_approved_at", "TIMESTAMP"),
            _c("order_delivered_carrier_date", "TIMESTAMP"),
            _c("order_delivered_customer_date", "TIMESTAMP"),
            _c("order_estimated_delivery_date", "TIMESTAMP"),
        ),
        primary_key=("order_id",),
        foreign_keys=(_fk("customer_id", "customers"),),
        indexes=(("customer_id",), ("order_purchase_timestamp",), ("order_status",)),
        expected_rows=99_441,
    ),
    TableSpec(
        name="order_items",
        csv_file="olist_order_items_dataset.csv",
        columns=(
            _c("order_id", "TEXT", not_null=True),
            _c("order_item_id", "INTEGER", not_null=True),
            _c("product_id", "TEXT"),
            _c("seller_id", "TEXT"),
            _c("shipping_limit_date", "TIMESTAMP"),
            _c("price", "REAL"),
            _c("freight_value", "REAL"),
        ),
        primary_key=("order_id", "order_item_id"),
        foreign_keys=(
            _fk("order_id", "orders"),
            _fk("product_id", "products"),
            _fk("seller_id", "sellers"),
        ),
        indexes=(("product_id",), ("seller_id",)),
        expected_rows=112_650,
    ),
    TableSpec(
        name="order_payments",
        csv_file="olist_order_payments_dataset.csv",
        columns=(
            _c("order_id", "TEXT", not_null=True),
            _c("payment_sequential", "INTEGER", not_null=True),
            _c("payment_type", "TEXT"),
            _c("payment_installments", "INTEGER"),
            _c("payment_value", "REAL"),
        ),
        primary_key=("order_id", "payment_sequential"),
        foreign_keys=(_fk("order_id", "orders"),),
        indexes=(("payment_type",),),
        expected_rows=103_886,
    ),
    TableSpec(
        # review_id is NOT unique in the source data, so there is no primary key.
        name="order_reviews",
        csv_file="olist_order_reviews_dataset.csv",
        columns=(
            _c("review_id", "TEXT", not_null=True),
            _c("order_id", "TEXT", not_null=True),
            _c("review_score", "INTEGER"),
            _c("review_comment_title", "TEXT"),
            _c("review_comment_message", "TEXT"),
            _c("review_creation_date", "TIMESTAMP"),
            _c("review_answer_timestamp", "TIMESTAMP"),
        ),
        foreign_keys=(_fk("order_id", "orders"),),
        indexes=(("order_id",), ("review_id",)),
        expected_rows=99_224,
    ),
    TableSpec(
        # Many rows per zip prefix (one per lat/lng sample), so no key; joins are many-to-many.
        name="geolocation",
        csv_file="olist_geolocation_dataset.csv",
        columns=(
            _c("geolocation_zip_code_prefix", "TEXT"),
            _c("geolocation_lat", "REAL"),
            _c("geolocation_lng", "REAL"),
            _c("geolocation_city", "TEXT"),
            _c("geolocation_state", "TEXT"),
        ),
        indexes=(("geolocation_zip_code_prefix",),),
        expected_rows=1_000_163,
    ),
)


def spec_schema(tables: tuple[TableSpec, ...] = TABLES) -> dict[str, dict[str, str]]:
    """The schema in SQLGlot's ``{table: {column: type}}`` form, straight from the spec."""
    return {t.name: {c.name: c.type for c in t.columns} for t in tables}


# --------------------------------------------------------------------------- conversion


class BuildError(RuntimeError):
    """The CSVs are missing or don't match the expected layout."""


def _to_integer(series: pd.Series, where: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="raise")
    non_null = numeric.dropna()
    if not (non_null == non_null.round()).all():
        raise BuildError(f"{where}: expected whole numbers, found fractional values")
    return numeric.astype("Int64")


def _to_timestamp(series: pd.Series, where: str) -> pd.Series:
    try:
        parsed = pd.to_datetime(series, errors="raise", format="ISO8601")
    except (ValueError, TypeError) as exc:
        raise BuildError(f"{where}: unparseable timestamp ({exc})") from exc
    return parsed.dt.strftime(TIMESTAMP_FORMAT).astype("object").where(parsed.notna(), None)


_CONVERTERS: dict[str, Callable[[pd.Series, str], pd.Series]] = {
    "INTEGER": _to_integer,
    "REAL": lambda s, where: pd.to_numeric(s, errors="raise").astype("float64"),
    "TIMESTAMP": _to_timestamp,
    "TEXT": lambda s, where: s,
}


def load_table_frame(spec: TableSpec, raw_dir: Path) -> pd.DataFrame:
    """Read one CSV and return a frame with the spec's column names and types."""
    path = raw_dir / spec.csv_file
    if not path.exists():
        raise BuildError(f"Missing CSV: {path}")
    # Read everything as text first so nothing (e.g. zip-code leading zeros) is lost,
    # then convert column by column. utf-8-sig strips the BOM some of the files carry.
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    raw = raw.mask(raw == "")  # empty cell -> NULL

    missing = [c.csv_name for c in spec.columns if c.csv_name not in raw.columns]
    if missing:
        raise BuildError(f"{spec.csv_file}: missing columns {missing}; found {list(raw.columns)}")

    out = pd.DataFrame(index=raw.index)
    for col in spec.columns:
        out[col.name] = _CONVERTERS[col.type](raw[col.csv_name], f"{spec.name}.{col.name}")
    return out


# ----------------------------------------------------------------------------- build


@dataclass
class BuildReport:
    db_path: Path
    row_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def build_database(
    raw_dir: Path,
    db_path: Path,
    tables: tuple[TableSpec, ...] = TABLES,
    check_expected_rows: bool = True,
) -> BuildReport:
    """Create ``db_path`` from the CSVs in ``raw_dir``.

    Builds into a temporary file and swaps it in at the end, so a failed build never
    leaves a half-written database behind.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    report = BuildReport(db_path=db_path)
    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        for spec in tables:
            frame = load_table_frame(spec, raw_dir)
            conn.execute(spec.ddl())
            frame.to_sql(spec.name, conn, if_exists="append", index=False, chunksize=50_000)
            for stmt in spec.index_ddl():
                conn.execute(stmt)
            conn.commit()

            count = conn.execute(f"SELECT COUNT(*) FROM {spec.name}").fetchone()[0]
            report.row_counts[spec.name] = count
            expected = spec.expected_rows
            if check_expected_rows and expected is not None and count != expected:
                report.warnings.append(f"{spec.name}: {count:,} rows, expected {expected:,}")
        conn.execute("ANALYZE")  # gives the query planner statistics
        conn.commit()
        conn.execute("VACUUM")
    except Exception:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_path, db_path)
    return report
