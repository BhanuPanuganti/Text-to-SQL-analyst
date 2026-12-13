"""Database layer: build, read-only connection, executor, schema introspection."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sql_analyst.db.build import TABLES, BuildError, build_database, spec_schema
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.executor import QueryError, QueryTimeoutError, execute_query
from sql_analyst.db.schema import introspect

from ..conftest import write_mini_csvs

# ------------------------------------------------------------------------------- build


def test_build_creates_all_tables_with_rows(mini_db_path: Path) -> None:
    conn = sqlite3.connect(mini_db_path)
    counts = {t.name: conn.execute(f"SELECT COUNT(*) FROM {t.name}").fetchone()[0] for t in TABLES}
    conn.close()
    assert counts["orders"] == 3
    assert counts["order_items"] == 3
    assert all(n > 0 for n in counts.values())


def test_build_preserves_zip_leading_zeros(ro_conn) -> None:
    zips = {r[0] for r in ro_conn.execute("SELECT customer_zip_code_prefix FROM customers")}
    assert "01046" in zips


def test_build_renames_misspelled_columns(ro_conn) -> None:
    cols = [r[1] for r in ro_conn.execute("PRAGMA table_info(products)")]
    assert "product_name_length" in cols
    assert "product_name_lenght" not in cols


def test_build_types_and_nulls(ro_conn) -> None:
    price, item_id = ro_conn.execute(
        "SELECT price, order_item_id FROM order_items WHERE order_id = 'o1'"
    ).fetchone()
    assert isinstance(price, float) and price == pytest.approx(29.99)
    assert isinstance(item_id, int)
    weight, category = ro_conn.execute(
        "SELECT product_weight_g, product_category_name FROM products WHERE product_id = 'p3'"
    ).fetchone()
    assert weight is None and category is None  # empty CSV cell -> NULL, not ''


def test_build_timestamps_are_iso_text_usable_by_sqlite(ro_conn) -> None:
    ts, month, approved = ro_conn.execute(
        "SELECT order_purchase_timestamp, strftime('%Y-%m', order_purchase_timestamp), "
        "order_approved_at FROM orders WHERE order_id = 'o3'"
    ).fetchone()
    assert ts == "2018-08-08 08:38:49"
    assert month == "2018-08"
    assert approved is None


def test_build_keeps_multiline_review_text(ro_conn) -> None:
    (msg,) = ro_conn.execute(
        "SELECT review_comment_message FROM order_reviews WHERE review_id = 'r1'"
    ).fetchone()
    assert "\n" in msg


def test_build_strips_bom_from_header(ro_conn) -> None:
    cols = [r[1] for r in ro_conn.execute("PRAGMA table_info(product_category_name_translation)")]
    assert cols[0] == "product_category_name"


def test_build_creates_indexes(ro_conn) -> None:
    indexes = {r[0] for r in ro_conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_orders_order_purchase_timestamp" in indexes
    assert "idx_order_items_product_id" in indexes


def test_build_missing_csv_fails_and_leaves_no_file(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_mini_csvs(raw)
    (raw / "olist_orders_dataset.csv").unlink()
    db = tmp_path / "olist.db"
    with pytest.raises(BuildError, match="Missing CSV"):
        build_database(raw, db, check_expected_rows=False)
    assert not db.exists()
    assert not db.with_name("olist.db.tmp").exists()


def test_build_reports_row_count_mismatch(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_mini_csvs(raw)
    report = build_database(raw, tmp_path / "olist.db", check_expected_rows=True)
    assert any("orders" in w and "expected 99,441" in w for w in report.warnings)


# ------------------------------------------------------------------ read-only connection


@pytest.mark.parametrize(
    "stmt",
    [
        "INSERT INTO orders (order_id, customer_id) VALUES ('x', 'y')",
        "UPDATE orders SET order_status = 'hacked'",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE evil (a)",
        "CREATE TEMP TABLE evil (a)",
    ],
)
def test_readonly_connection_blocks_writes_without_the_guard(ro_conn, stmt: str) -> None:
    """Second line of defense: even raw SQL that skips the guard cannot write."""
    with pytest.raises(sqlite3.OperationalError):
        ro_conn.execute(stmt)
    assert ro_conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3


def test_connect_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"build_db\.py"):
        connect_readonly(tmp_path / "nope.db")


# ------------------------------------------------------------------------------ executor


def test_execute_returns_columns_and_rows(ro_conn) -> None:
    result = execute_query(ro_conn, "SELECT order_id, order_status FROM orders ORDER BY order_id")
    assert result.columns == ["order_id", "order_status"]
    assert result.rows[0] == ("o1", "delivered")
    assert not result.truncated
    df = result.to_dataframe()
    assert list(df.columns) == ["order_id", "order_status"] and len(df) == 3


def test_execute_with_params(ro_conn) -> None:
    result = execute_query(ro_conn, "SELECT 1 FROM orders WHERE order_status = ?", ("canceled",))
    assert len(result.rows) == 1


def test_execute_caps_rows_and_flags_truncation(ro_conn) -> None:
    result = execute_query(ro_conn, "SELECT order_id FROM orders", max_rows=2)
    assert len(result.rows) == 2
    assert result.truncated


def test_execute_empty_result_is_not_an_error(ro_conn) -> None:
    result = execute_query(ro_conn, "SELECT order_id FROM orders WHERE order_status = 'nope'")
    assert result.rows == [] and result.columns == ["order_id"]


def test_execute_sqlite_error_becomes_query_error(ro_conn) -> None:
    with pytest.raises(QueryError, match="no such column"):
        execute_query(ro_conn, "SELECT nope FROM orders")


def test_execute_times_out_runaway_query(ro_conn) -> None:
    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT MAX(x) FROM n"
    with pytest.raises(QueryTimeoutError, match="time limit"):
        execute_query(ro_conn, endless, timeout_s=0.2)
    # The connection is still usable afterwards, and the handler is cleared.
    assert execute_query(ro_conn, "SELECT 1").rows == [(1,)]


# -------------------------------------------------------------------------------- schema


def test_introspect_matches_build_spec(ro_conn) -> None:
    schema = introspect(ro_conn)
    assert schema.to_sqlglot() == spec_schema()


def test_introspect_skips_internal_tables(ro_conn) -> None:
    # ANALYZE during the build creates sqlite_stat1; it must not reach the LLM or guard.
    assert not any(name.startswith("sqlite_") for name in introspect(ro_conn).table_names)


def test_introspect_keys_and_counts(ro_conn) -> None:
    schema = introspect(ro_conn)
    items = schema.tables["order_items"]
    assert [c.name for c in items.columns if c.primary_key] == ["order_id", "order_item_id"]
    assert {(fk.column, fk.ref_table) for fk in items.foreign_keys} == {
        ("order_id", "orders"),
        ("product_id", "products"),
        ("seller_id", "sellers"),
    }
    assert items.row_count == 3


def test_render_subset_for_prompt(ro_conn) -> None:
    text = introspect(ro_conn).render(["orders"])
    assert text.startswith("TABLE orders  -- 3 rows")
    assert "order_purchase_timestamp TIMESTAMP" in text
    assert "FK customer_id -> customers.customer_id" in text
    assert "order_items" not in text
