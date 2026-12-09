"""Glossary loading/matching and schema linking."""

from __future__ import annotations

from datetime import date

import pytest

from querywise.config import get_settings
from querywise.db.build import spec_schema
from querywise.db.schema import introspect
from querywise.semantic.glossary import Glossary, load_glossary
from querywise.semantic.linking import link_schema


@pytest.fixture(scope="module")
def glossary() -> Glossary:
    return load_glossary(get_settings().glossary_path)


@pytest.fixture
def schema(ro_conn):
    return introspect(ro_conn)


# ----------------------------------------------------------------------------- glossary


def test_glossary_loads_with_reference_date(glossary: Glossary) -> None:
    assert isinstance(glossary.reference_date, date)
    assert 2016 <= glossary.reference_date.year <= 2018


def test_glossary_tables_all_exist(glossary: Glossary) -> None:
    assert glossary.unknown_tables(spec_schema()) == {}


def test_glossary_term_names_unique(glossary: Glossary) -> None:
    names = [t.name for t in glossary.terms]
    assert len(names) == len(set(names))


def _matched(glossary: Glossary, question: str) -> set[str]:
    return {t.name for t in glossary.match(question)}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was total revenue in 2017?", {"revenue"}),
        ("Total SALES by month", {"revenue", "time period"}),
        ("What is the average order value?", {"average order value", "order count"}),
        ("AOV by state", {"average order value", "location"}),
        ("How many sellers are there?", {"seller"}),
        ("Share of late deliveries", {"late delivery"}),
        ("Which payment types are most common?", {"payment"}),
        ("Average delivery   time in days", {"delivery time"}),  # flexible spacing
    ],
)
def test_glossary_matches(glossary: Glossary, question: str, expected: set[str]) -> None:
    assert expected <= _matched(glossary, question)


@pytest.mark.parametrize(
    ("question", "not_expected"),
    [
        ("Print the statement", "location"),  # 'state' must not match 'statement'
        ("Latest numbers", "late delivery"),  # 'late' must not match 'latest'
        ("at least 3 items", "time period"),  # 'last' must not match 'least'
    ],
)
def test_glossary_whole_word_only(glossary: Glossary, question: str, not_expected: str) -> None:
    assert not_expected not in _matched(glossary, question)


# ------------------------------------------------------------------------------ linking


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Top 5 product categories by revenue last quarter",
            {"orders", "order_items", "products", "product_category_name_translation"},
        ),
        ("How many customers are there per state?", {"customers"}),
        # reviews -> orders -> order_items -> sellers: the bridges must be added
        ("Average review score by seller", {"order_reviews", "orders", "order_items", "sellers"}),
        # customers -> orders -> order_payments
        ("Payment types used by customers", {"customers", "orders", "order_payments"}),
        ("Rows in order_items", {"order_items"}),
    ],
)
def test_link_schema_tables(glossary, schema, question: str, expected: set[str]) -> None:
    linked = link_schema(question, schema, glossary)
    assert set(linked.tables) == expected, linked.reasons
    assert not linked.fallback


def test_link_schema_fallback_sends_all_but_geolocation(glossary, schema) -> None:
    linked = link_schema("hello there", schema, glossary)
    assert linked.fallback
    assert "geolocation" not in linked.tables
    assert len(linked.tables) == len(schema.table_names) - 1


def test_link_schema_geolocation_only_when_asked(glossary, schema) -> None:
    assert "geolocation" not in link_schema("Revenue by state", schema, glossary).tables
    assert "geolocation" in link_schema("Map of customer coordinates", schema, glossary).tables


def test_link_schema_explains_every_table(glossary, schema) -> None:
    linked = link_schema("Average review score by seller", schema, glossary)
    assert set(linked.reasons) == set(linked.tables)
    assert "joins" in linked.reasons["orders"]


def test_link_schema_is_deterministic(glossary, schema) -> None:
    q = "Revenue by seller and category per month"
    assert link_schema(q, schema, glossary) == link_schema(q, schema, glossary)
