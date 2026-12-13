"""Example retrieval with a deterministic fake embedder (no model download)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("faiss")

from sql_analyst.evaluation.items import EvalItem, save_items
from sql_analyst.retrieval.index import (
    Example,
    ExampleIndex,
    build_example_index,
    load_examples,
    normalize_question,
)

EXAMPLES = [
    Example("d1", "Total revenue by product category in 2018", "SELECT 1"),
    Example("d2", "How many orders were delivered late?", "SELECT 2"),
    Example("d3", "Average review score by seller state", "SELECT 3"),
]


@pytest.fixture
def index(fake_embedder) -> ExampleIndex:
    return ExampleIndex(EXAMPLES, fake_embedder)


def test_most_similar_first(index) -> None:
    hits = index.search("Revenue by product category in 2017", k=2)
    assert hits[0].example.id == "d1"
    assert hits[0].score > (hits[1].score if len(hits) > 1 else 0)


def test_question_never_retrieves_itself(index) -> None:
    hits = index.search("total revenue by product category in 2018!", k=3, min_score=0.0)
    assert "d1" not in {h.example.id for h in hits}


def test_min_score_filters_unrelated(index) -> None:
    assert index.search("zebra quantum banana", min_score=0.3) == []


def test_empty_index(fake_embedder) -> None:
    assert ExampleIndex([], fake_embedder).search("anything") == []


def test_normalize_question() -> None:
    assert normalize_question("  Total REVENUE, 2018? ") == "total revenue 2018"


def test_build_index_from_file(tmp_path, fake_embedder) -> None:
    path = tmp_path / "examples.jsonl"
    path.write_text(
        "\n".join(json.dumps({"id": e.id, "question": e.question, "sql": e.sql}) for e in EXAMPLES),
        encoding="utf-8",
    )
    assert load_examples(path) == EXAMPLES
    built = build_example_index(path, fake_embedder)
    assert built is not None and len(built) == 3 and built.ids == {"d1", "d2", "d3"}
    assert build_example_index(tmp_path / "missing.jsonl", fake_embedder) is None


def test_export_only_reviewed_dev_items(tmp_path) -> None:
    import importlib.util

    from sql_analyst.config import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location(
        "export_examples", PROJECT_ROOT / "scripts" / "export_examples.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    dev = tmp_path / "dev.jsonl"
    save_items(
        [
            EvalItem(id="a", question="Orders?", gold_sql="SELECT 1", difficulty="easy",
                     reviewed=True),
            EvalItem(id="b", question="Unreviewed", gold_sql="SELECT 2", difficulty="easy"),
            EvalItem(id="c", question="Revenue by state", gold_sql="SELECT 3",
                     difficulty="medium", reviewed=True, ambiguous=True,
                     expected_clarification="seller"),
        ],
        dev,
    )  # fmt: skip
    out = tmp_path / "examples.jsonl"
    assert module.main(["--dev", str(dev), "--out", str(out)]) == 0
    exported = load_examples(out)
    assert [e.id for e in exported] == ["a", "c"]
    assert exported[1].question == "Revenue by state (meaning: seller)"
    assert module.main(["--dev", str(tmp_path / "test.jsonl"), "--out", str(out)]) == 1


@pytest.mark.parametrize("label", ["Revenue (money)", "Customer location"])
def test_clarified_question_never_retrieves_its_own_answer(fake_embedder, label) -> None:
    asked = "What were total sales in 2017?"
    own = Example("own", f"{asked} (meaning: {label})", "SELECT 4")
    index = ExampleIndex([*EXAMPLES, own], fake_embedder)
    clarified = f"{asked}\nMeasure sales as revenue, as defined in the glossary."
    hits = index.search(clarified, k=4, min_score=-1.0, original=asked)
    assert {h.example.id for h in hits} == {"d1", "d2", "d3"}
