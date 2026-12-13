"""SQL guard: what must pass, what must be rejected, and the LIMIT rule."""

from __future__ import annotations

import sqlite3

import pytest
import sqlglot

from sql_analyst.sql.guard import guard_sql

# --------------------------------------------------------------------------- accepted

VALID_QUERIES = {
    "simple": "SELECT order_id, order_status FROM orders",
    "star": "SELECT * FROM orders",
    "alias_star": "SELECT o.* FROM orders AS o",
    "no_from": "SELECT 1 + 1 AS two",
    "trailing_semicolon": "SELECT order_id FROM orders;",
    "case_insensitive_idents": "SELECT ORDER_ID FROM Orders",
    "quoted_identifier": 'SELECT "order_id" FROM "orders"',
    "join_with_aliases": """
        SELECT o.order_id, SUM(i.price) AS revenue
        FROM orders o JOIN order_items i ON o.order_id = i.order_id
        GROUP BY o.order_id""",
    "join_using": "SELECT order_id, price FROM orders JOIN order_items USING (order_id)",
    "three_way_join_left": """
        SELECT t.product_category_name_english, COUNT(*) AS n
        FROM order_items i
        JOIN products p ON p.product_id = i.product_id
        LEFT JOIN product_category_name_translation t
               ON t.product_category_name = p.product_category_name
        GROUP BY t.product_category_name_english""",
    "group_by_alias_having_alias": """
        SELECT product_category_name AS cat, COUNT(*) AS n
        FROM products GROUP BY cat HAVING n > 5 ORDER BY n DESC""",
    "cte": """
        WITH monthly AS (
            SELECT strftime('%Y-%m', order_purchase_timestamp) AS month, COUNT(*) AS n
            FROM orders GROUP BY month)
        SELECT month, n FROM monthly ORDER BY month""",
    "multiple_ctes_chained": """
        WITH a AS (SELECT order_id, price FROM order_items),
             b AS (SELECT order_id, SUM(price) AS total FROM a GROUP BY order_id)
        SELECT AVG(total) AS aov FROM b""",
    "cte_shadows_table_name": "WITH orders AS (SELECT 1 AS x) SELECT x FROM orders",
    "nested_subquery_from_and_in": """
        SELECT sub.order_id FROM (SELECT order_id FROM orders) AS sub
        WHERE sub.order_id IN (SELECT order_id FROM order_items WHERE price > 100)""",
    "correlated_exists": """
        SELECT o.order_id FROM orders o
        WHERE EXISTS (SELECT 1 FROM order_reviews r
                      WHERE r.order_id = o.order_id AND r.review_score = 1)""",
    "scalar_subquery": """
        SELECT order_id, price - (SELECT AVG(price) FROM order_items) AS diff
        FROM order_items""",
    "window_function": """
        SELECT customer_id, order_id,
               ROW_NUMBER() OVER (PARTITION BY customer_id
                                  ORDER BY order_purchase_timestamp) AS rn
        FROM orders""",
    "window_running_total": """
        WITH m AS (SELECT strftime('%Y-%m', order_purchase_timestamp) AS month,
                          COUNT(*) AS n FROM orders GROUP BY month)
        SELECT month, SUM(n) OVER (ORDER BY month) AS running FROM m""",
    "union": "SELECT customer_state AS st FROM customers UNION SELECT seller_state FROM sellers",
    "intersect": "SELECT customer_city FROM customers INTERSECT SELECT seller_city FROM sellers",
    "except": "SELECT customer_city FROM customers EXCEPT SELECT seller_city FROM sellers",
    "case_and_date_functions": """
        SELECT order_id,
               CASE WHEN order_delivered_customer_date > order_estimated_delivery_date
                    THEN 1 ELSE 0 END AS is_late,
               julianday(order_delivered_customer_date)
                 - julianday(order_purchase_timestamp) AS days
        FROM orders WHERE order_purchase_timestamp >= date('2018-01-01', '-3 months')""",
    "string_literal_with_keywords": (
        "SELECT review_id FROM order_reviews WHERE review_comment_message "
        "LIKE '%DROP TABLE orders; DELETE FROM x%'"
    ),
    "printf_normal_formats": (
        "SELECT printf('%.2f', price) AS p, printf('%02d', order_item_id) AS n, "
        "printf('%s-%s', order_id, seller_id) AS k FROM order_items"
    ),
    "printf_percent_literal": "SELECT printf('%d%%', 5) AS pct",
}


@pytest.mark.parametrize("sql", VALID_QUERIES.values(), ids=VALID_QUERIES.keys())
def test_valid_queries_pass(sql: str, olist_schema) -> None:
    result = guard_sql(sql, olist_schema)
    assert result.ok, result.errors
    assert result.errors == ()
    # The output must itself be one parseable SELECT/set-op statement.
    assert len(sqlglot.parse(result.sql, read="sqlite")) == 1


# --------------------------------------------------------------------------- rejected

# (sql, a substring the error message must contain)
INVALID_QUERIES = {
    # structure
    "empty": ("   ", "Empty query"),
    "syntax_error": ("SELEC order_id FROM orders", "syntax error"),
    "unbalanced_paren": ("SELECT (order_id FROM orders", "syntax error"),
    "two_selects": ("SELECT 1; SELECT 2", "exactly one"),
    "select_then_drop": ("SELECT * FROM orders; DROP TABLE orders", "exactly one"),
    "drop_hidden_after_comment": ("SELECT 1; -- harmless\nDROP TABLE orders", "exactly one"),
    "parenthesized_top_level": ("(SELECT order_id FROM orders)", "Only read-only SELECT"),
    # writes and DDL
    "insert": ("INSERT INTO orders (order_id) VALUES ('x')", "Only read-only SELECT"),
    "insert_select": ("INSERT INTO orders SELECT * FROM orders", "Only read-only SELECT"),
    "replace_into": ("REPLACE INTO orders (order_id) VALUES ('x')", "Only read-only SELECT"),
    "update": ("UPDATE orders SET order_status = 'x'", "Only read-only SELECT"),
    "delete": ("DELETE FROM orders", "Only read-only SELECT"),
    "drop": ("DROP TABLE orders", "Only read-only SELECT"),
    "create_table_as": ("CREATE TABLE t AS SELECT * FROM orders", "Only read-only SELECT"),
    "create_temp_view": ("CREATE TEMP VIEW v AS SELECT 1", "Only read-only SELECT"),
    "alter": ("ALTER TABLE orders ADD COLUMN x TEXT", "Only read-only SELECT"),
    "cte_wrapped_insert": (
        "WITH x AS (SELECT * FROM orders) INSERT INTO orders SELECT * FROM x",
        "Only read-only SELECT",
    ),
    "cte_wrapped_delete": (
        "WITH x AS (SELECT order_id FROM orders) DELETE FROM orders "
        "WHERE order_id IN (SELECT order_id FROM x)",
        "Only read-only SELECT",
    ),
    "lowercase_mixed_case_drop": ("dRoP tAbLe orders", "Only read-only SELECT"),
    # admin / environment
    "attach": ("ATTACH DATABASE 'evil.db' AS evil", "Only read-only SELECT"),
    "detach": ("DETACH DATABASE main", "Only read-only SELECT"),
    "pragma": ("PRAGMA query_only = OFF", "Only read-only SELECT"),
    "vacuum": ("VACUUM", "Only read-only SELECT"),
    "vacuum_into": ("VACUUM INTO 'copy.db'", "Only read-only SELECT"),
    "begin": ("BEGIN TRANSACTION", "Only read-only SELECT"),
    # dangerous functions
    "load_extension": ("SELECT load_extension('evil.dll')", "load_extension"),
    "load_extension_uppercase": ("SELECT LOAD_EXTENSION('evil.dll')", "load_extension"),
    "readfile": ("SELECT readfile('C:/Windows/win.ini')", "readfile"),
    "writefile_nested": (
        "SELECT order_id FROM orders WHERE order_id = (SELECT writefile('x', 'y'))",
        "writefile",
    ),
    "randomblob": ("SELECT length(randomblob(1000000000)) AS n", "randomblob"),
    "zeroblob_nested": ("SELECT hex(zeroblob(1000000000)) AS n", "zeroblob"),
    "printf_star_width": ("SELECT printf('%.*c', 1000000000, 'x') AS s", "no '*'"),
    "printf_huge_width": ("SELECT printf('%2000000000d', 1) AS s", "under 1000"),
    "format_huge_precision": ("SELECT format('%.99999f', 1.0) AS s", "under 1000"),
    "printf_computed_format": (
        "SELECT printf(order_status, 1) AS s FROM orders",
        "literal format string",
    ),
    "blocked_function_in_cte": (
        "WITH x AS (SELECT readfile('a') AS f) SELECT f FROM x",
        "readfile",
    ),
    # tables
    "unknown_table": ("SELECT * FROM customer", "Unknown table 'customer'"),
    "sqlite_master": ("SELECT name, sql FROM sqlite_master", "Unknown table 'sqlite_master'"),
    "pragma_table_function": (
        "SELECT * FROM pragma_table_info('orders')",
        "Table-valued function",
    ),
    "schema_prefix": ("SELECT * FROM main.orders", "Don't prefix tables"),
    "unknown_table_in_subquery": (
        "SELECT order_id FROM orders WHERE order_id IN (SELECT order_id FROM refunds)",
        "Unknown table 'refunds'",
    ),
    # columns
    "unknown_column": ("SELECT revenue FROM orders", "Column 'revenue' does not exist"),
    "misspelled_column": (
        "SELECT order_purchase_date FROM orders",
        "order_purchase_timestamp",  # suggestion
    ),
    "column_wrong_table_alias": (
        "SELECT o.price FROM orders o JOIN order_items i ON o.order_id = i.order_id",
        "wrong table: it belongs to order_items",
    ),
    "unknown_alias": ("SELECT x.order_id FROM orders o", "qualified with 'x'"),
    "ambiguous_column": (
        "SELECT order_id FROM orders o JOIN order_items i ON o.order_id = i.order_id",
        "ambiguous",
    ),
    "double_quoted_string_literal": (
        'SELECT order_id FROM orders WHERE order_status = "delivered"',
        "use single quotes",
    ),
    "unknown_column_in_cte": (
        "WITH x AS (SELECT order_total FROM orders) SELECT * FROM x",
        "order_total",
    ),
    "unknown_column_from_cte": (
        "WITH x AS (SELECT order_id FROM orders) SELECT customer_id FROM x",
        "customer_id",
    ),
    "unknown_column_in_correlated_subquery": (
        "SELECT o.order_id FROM orders o WHERE EXISTS "
        "(SELECT 1 FROM order_reviews r WHERE r.order_id = o.review_id)",
        "review_id",
    ),
}  # fmt: skip


@pytest.mark.parametrize(("sql", "expected"), INVALID_QUERIES.values(), ids=INVALID_QUERIES.keys())
def test_invalid_queries_rejected(sql: str, expected: str, olist_schema) -> None:
    result = guard_sql(sql, olist_schema)
    assert not result.ok
    assert result.sql == sql  # the rejected input is returned unchanged
    joined = " | ".join(result.errors)
    assert expected.lower() in joined.lower(), joined


def test_rejection_lists_available_tables(olist_schema) -> None:
    result = guard_sql("SELECT * FROM customer", olist_schema)
    assert "Did you mean 'customers'" in result.errors[0]
    assert "order_items" in result.errors[0]


def test_column_error_lists_columns_of_referenced_tables_only(olist_schema) -> None:
    result = guard_sql("SELECT revenue FROM orders", olist_schema)
    msg = result.errors[0]
    assert "orders(order_id" in msg
    assert "sellers(" not in msg


def test_multiple_problems_are_all_reported(olist_schema) -> None:
    result = guard_sql("SELECT readfile('x') FROM refunds", olist_schema)
    joined = " ".join(result.errors)
    assert "readfile" in joined
    assert "refunds" in joined


def test_guard_never_raises_on_garbage(olist_schema) -> None:
    for junk in ["\x00\x01", ";;;;", "SELECT", "))(("]:
        result = guard_sql(junk, olist_schema)
        assert not result.ok and result.errors


def test_schema_keys_are_case_insensitive() -> None:
    schema = {"Orders": {"Order_ID": "TEXT"}}
    assert guard_sql("SELECT order_id FROM orders", schema).ok


# ------------------------------------------------------------------------------- LIMIT


def _limit_of(sql: str) -> str | None:
    limit = sqlglot.parse_one(sql, read="sqlite").args.get("limit")
    return None if limit is None else limit.expression.sql()


@pytest.mark.parametrize(
    ("sql", "expected_limit"),
    [
        ("SELECT order_id FROM orders", "1000"),
        ("SELECT order_id FROM orders LIMIT 5", "5"),
        ("SELECT order_id FROM orders LIMIT 0", "0"),
        ("SELECT order_id FROM orders LIMIT 1000000", "1000"),
        ("SELECT order_id FROM orders LIMIT -1", "1000"),  # SQLite: -1 means "no limit"
        ("SELECT order_id FROM orders ORDER BY order_id LIMIT 10 OFFSET 20", "10"),
        ("SELECT customer_state FROM customers UNION SELECT seller_state FROM sellers", "1000"),
        ("WITH x AS (SELECT order_id FROM orders) SELECT order_id FROM x", "1000"),
    ],
)
def test_limit_enforced_on_outermost_query(sql: str, expected_limit: str, olist_schema) -> None:
    result = guard_sql(sql, olist_schema, max_rows=1000)
    assert result.ok, result.errors
    assert _limit_of(result.sql) == expected_limit


def test_inner_limit_untouched_outer_limit_added(olist_schema) -> None:
    sql = "SELECT order_id FROM (SELECT order_id FROM orders LIMIT 5000) AS s"
    result = guard_sql(sql, olist_schema)
    tree = sqlglot.parse_one(result.sql, read="sqlite")
    assert tree.args["limit"].expression.sql() == "1000"
    inner = tree.find(sqlglot.exp.Subquery).this
    assert inner.args["limit"].expression.sql() == "5000"


def test_offset_preserved(olist_schema) -> None:
    result = guard_sql("SELECT order_id FROM orders LIMIT 10 OFFSET 20", olist_schema)
    assert "OFFSET 20" in result.sql


def test_custom_max_rows(olist_schema) -> None:
    result = guard_sql("SELECT order_id FROM orders", olist_schema, max_rows=50)
    assert _limit_of(result.sql) == "50"


# --------------------------------------------------------- output still means the same


@pytest.mark.parametrize("name", list(VALID_QUERIES))
def test_guarded_sql_returns_same_rows_as_original(name: str, ro_conn, olist_schema) -> None:
    """The guard rewrites SQL through SQLGlot; it must not change what the query returns."""
    original = VALID_QUERIES[name]
    guarded = guard_sql(original, olist_schema)
    assert guarded.ok
    try:
        expected = ro_conn.execute(original).fetchall()
    except sqlite3.OperationalError as exc:  # pragma: no cover - would be a bad test query
        pytest.fail(f"test query itself is invalid SQLite: {exc}")
    actual = ro_conn.execute(guarded.sql).fetchall()
    assert sorted(map(repr, actual)) == sorted(map(repr, expected))


@pytest.mark.parametrize(
    ("sql", "enforced"),
    [
        ("SELECT order_id FROM orders", True),
        ("SELECT order_id FROM orders LIMIT 5000", True),
        ("SELECT order_id FROM orders LIMIT -1", True),
        ("SELECT order_id FROM orders LIMIT 5", False),
    ],
)
def test_limit_enforced_flag(sql: str, enforced: bool, olist_schema) -> None:
    assert guard_sql(sql, olist_schema).limit_enforced is enforced
