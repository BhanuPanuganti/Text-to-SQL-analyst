"""Extracting SQL from LLM replies."""

from __future__ import annotations

import pytest

from sql_analyst.sql.extract import extract_sql


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("```SQL\nSELECT 1;\n```", "SELECT 1;"),
        ("Here you go:\n```sql\nSELECT a\nFROM t\n```\nThis counts rows.", "SELECT a\nFROM t"),
        ("```\nSELECT 2\n```", "SELECT 2"),
        ("  SELECT 3 FROM t  ", "SELECT 3 FROM t"),
        ("with x as (select 1) select * from x", "with x as (select 1) select * from x"),
        ("```sql\nSELECT draft\n```\nBetter:\n```sql\nSELECT final\n```", "SELECT final"),
    ],
)
def test_extract_sql(reply: str, expected: str) -> None:
    assert extract_sql(reply) == expected


@pytest.mark.parametrize("reply", ["I can't answer that.", "", "```sql\n   \n```"])
def test_extract_sql_none(reply: str) -> None:
    assert extract_sql(reply) is None


def test_extract_does_not_filter_dangerous_sql() -> None:
    # Extraction is not a safety layer; the guard is. It must pass writes through as-is.
    assert extract_sql("```sql\nDROP TABLE orders\n```") == "DROP TABLE orders"
