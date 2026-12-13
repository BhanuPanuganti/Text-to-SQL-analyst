"""Empty-result probes: extracting filter literals and checking they exist."""

from __future__ import annotations

import pytest

from sql_analyst.sql.probes import FilterLiteral, check_empty_result, extract_filter_literals


def _lits(sql: str, schema) -> set[tuple[str, str, str, str]]:
    return {(f.table, f.column, f.op, f.value) for f in extract_filter_literals(sql, schema)}


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT order_id FROM orders WHERE order_status = 'delivered'",
            {("orders", "order_status", "=", "delivered")},
        ),
        (  # alias + literal on the left
            "SELECT o.order_id FROM orders o WHERE 'SP' = (o.order_status)",
            {("orders", "order_status", "=", "SP")},
        ),
        (
            "SELECT c.customer_id FROM customers c WHERE c.customer_state IN ('SP', 'RJ')",
            {
                ("customers", "customer_state", "IN", "SP"),
                ("customers", "customer_state", "IN", "RJ"),
            },
        ),
        (
            "SELECT seller_id FROM sellers WHERE seller_city LIKE '%paulo%'",
            {("sellers", "seller_city", "LIKE", "%paulo%")},
        ),
        (  # through a CTE column back to the base table
            "WITH x AS (SELECT o.order_status AS st, o.order_id FROM orders o) "
            "SELECT order_id FROM x WHERE st = 'shipped'",
            {("orders", "order_status", "=", "shipped")},
        ),
        (  # inside a subquery, with a join
            "SELECT o.order_id FROM orders o WHERE o.order_id IN ("
            "SELECT i.order_id FROM order_items i JOIN sellers s ON s.seller_id = i.seller_id "
            "WHERE s.seller_state = 'MG')",
            {("sellers", "seller_state", "=", "MG")},
        ),
        # Not probed: numbers, dates ranges, function-wrapped columns, computed columns.
        ("SELECT order_id FROM order_items WHERE price = 10", set()),
        ("SELECT order_id FROM orders WHERE order_purchase_timestamp >= '2018-01-01'", set()),
        ("SELECT order_id FROM orders WHERE LOWER(order_status) = 'delivered'", set()),
        (
            "WITH x AS (SELECT UPPER(order_status) AS st FROM orders) SELECT st FROM x "
            "WHERE st = 'X'",
            set(),
        ),
    ],
)
def test_extract_filter_literals(sql: str, expected, olist_schema) -> None:
    assert _lits(sql, olist_schema) == expected


def test_extract_on_garbage_returns_nothing(olist_schema) -> None:
    assert extract_filter_literals("SELEC nonsense", olist_schema) == []


def test_valid_filters_mean_empty_result_is_genuine(ro_conn, olist_schema) -> None:
    # 'canceled' and 'SP' both exist; the combination just has no rows.
    sql = (
        "SELECT o.order_id FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.order_status = 'canceled' AND c.customer_state = 'RJ'"
    )
    assert ro_conn.execute(sql).fetchall() == []
    assert check_empty_result(ro_conn, sql, olist_schema) == []


def test_case_mismatch_suggests_stored_value(ro_conn, olist_schema) -> None:
    sql = "SELECT order_id FROM orders WHERE order_status = 'Delivered'"
    [finding] = check_empty_result(ro_conn, sql, olist_schema)
    assert finding.kind == "case_mismatch"
    assert finding.suggestions == ("delivered",)
    assert "letter case" in finding.message() and "'delivered'" in finding.message()


def test_missing_value_suggests_close_matches(ro_conn, olist_schema) -> None:
    # accent: Olist stores 'sao paulo'
    sql = "SELECT customer_id FROM customers WHERE customer_city = 'são paulo'"
    [finding] = check_empty_result(ro_conn, sql, olist_schema)
    assert finding.kind == "not_found"
    assert "sao paulo" in finding.suggestions
    assert "doesn't exist" in finding.message()


def test_missing_value_substring_suggestion(ro_conn, olist_schema) -> None:
    sql = (
        "SELECT product_category_name FROM product_category_name_translation "
        "WHERE product_category_name_english = 'beauty'"
    )
    [finding] = check_empty_result(ro_conn, sql, olist_schema)
    assert finding.suggestions == ("health_beauty",)


def test_like_with_no_match_is_flagged(ro_conn, olist_schema) -> None:
    sql = "SELECT seller_id FROM sellers WHERE seller_city LIKE '%curitiba%'"
    [finding] = check_empty_result(ro_conn, sql, olist_schema)
    assert finding.filter == FilterLiteral("sellers", "seller_city", "LIKE", "%curitiba%")
    assert finding.kind == "not_found"


def test_like_with_match_is_fine(ro_conn, olist_schema) -> None:
    sql = "SELECT seller_id FROM sellers WHERE seller_city LIKE '%paulo%'"
    assert check_empty_result(ro_conn, sql, olist_schema) == []


def test_in_list_flags_only_missing_values(ro_conn, olist_schema) -> None:
    sql = "SELECT customer_id FROM customers WHERE customer_state IN ('SP', 'XX')"
    findings = check_empty_result(ro_conn, sql, olist_schema)
    assert [f.filter.value for f in findings] == ["XX"]


def test_probe_values_are_parameters_not_sql(ro_conn, olist_schema) -> None:
    # A quote-laden value must be probed safely (bound parameter), not break the query.
    sql = "SELECT order_id FROM orders WHERE order_status = 'x'' OR ''1''=''1'"
    [finding] = check_empty_result(ro_conn, sql, olist_schema)
    assert finding.filter.value == "x' OR '1'='1"
    assert finding.kind == "not_found"
