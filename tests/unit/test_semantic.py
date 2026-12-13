"""Glossary loading/matching and schema linking."""

from __future__ import annotations

from datetime import date

import pytest

from sql_analyst.config import get_settings
from sql_analyst.db.build import spec_schema
from sql_analyst.db.schema import introspect
from sql_analyst.semantic.glossary import Glossary, load_glossary
from sql_analyst.semantic.linking import link_schema, names_a_topic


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


# ------------------------------------------------------------------------ ambiguities


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # location: whose state?
        ("Revenue by state", "location_owner"),
        ("Top 10 cities", "location_owner"),  # 'cities' must match 'city'
        ("How many customers per state?", None),
        ("Average review score by seller state", None),
        # sales: money or units?
        ("Top categories by sales", "sales_measure"),
        ("Total sales value per month", None),
        ("How many items were sold in 2017?", None),
        # ranking: by what?
        ("Who are the best sellers?", "ranking_metric"),
        ("Worst performing categories", "ranking_metric"),
        ("Best sellers by revenue", None),
        ("Top 5 product categories by revenue last quarter", None),
        ("Top 10 states by customers", None),
        # nothing ambiguous
        ("How many orders per month in 2017?", None),
        ("Average delivery time in days", None),
    ],
)
def test_find_ambiguity(glossary: Glossary, question: str, expected: str | None) -> None:
    found = glossary.find_ambiguity(question)
    assert (found.name if found else None) == expected


def test_find_ambiguity_skips_resolved(glossary: Glossary) -> None:
    assert glossary.find_ambiguity("Revenue by state", skip=["location_owner"]) is None


def test_chosen_option_resolves_the_ambiguity(glossary: Glossary) -> None:
    """Appending any option's clarification must stop the same question being asked."""
    for amb in glossary.ambiguities:
        trigger = amb.triggers[0]
        for option in amb.options:
            clarified = f"{trigger} breakdown\nClarification: {option.clarification}"
            assert not amb.applies_to(clarified), (amb.name, option.label)


def test_plural_y_forms_match(glossary: Glossary) -> None:
    assert "product category" in {t.name for t in glossary.match("revenue by categories")}


def test_averages_by_item_level_groups_get_the_once_per_order_rule() -> None:
    from sql_analyst.config import get_settings

    glossary = load_glossary(get_settings().glossary_path)

    def terms(question: str) -> set[str]:
        return {t.name for t in glossary.match(question)}

    assert "one row per order" in terms("What is the average delivery time by seller state?")
    assert "one row per order" in terms("Worst categories? Rank by average review score")
    assert "one row per order" not in terms("How many orders were placed in 2017?")


def test_combining_rule_needs_two_of_its_tables(glossary: Glossary) -> None:
    assert glossary.combining_rules(["orders", "order_payments"]) == []
    (rule,) = glossary.combining_rules(["orders", "order_payments", "order_reviews"])
    assert "one row per order_id" in rule.definition


def test_linking_adds_the_combining_rule(glossary, schema) -> None:
    def names(question: str) -> list[str]:
        return [t.name for t in link_schema(question, schema, glossary).terms]

    rule = "combining items, payments and reviews"
    assert rule in names("Total freight and average rating per month")
    assert rule in names("what happened?")  # fallback: every table is sent
    assert rule not in names("Average rating per month")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("what about 2017?", False),
        ("hello", False),
        ("only SP last month", False),
        ("2017 revenue", True),
        ("average product weight", True),  # not a glossary term, but a column
        ("how many sellers?", True),
    ],
)
def test_names_a_topic(glossary, schema, question: str, expected: bool) -> None:
    assert names_a_topic(question, schema, glossary) is expected


def test_fallback_sends_every_definition(glossary, schema) -> None:
    linked = link_schema("How did the business perform in 2017?", schema, glossary)
    assert linked.fallback and linked.terms == glossary.terms
