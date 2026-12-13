"""Benchmark item format and JSONL loading/saving."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Difficulty = Literal["easy", "medium", "hard"]


class EvalItem(BaseModel):
    """One benchmark question with its gold SQL; ``reviewed_by`` says who checked it.

    ``expected_clarification`` is the reply to give when the agent asks a clarifying
    question (an option label such as "seller"); ``gold_sql`` answers the question
    under that interpretation.
    """

    id: str
    question: str
    gold_sql: str
    difficulty: Difficulty
    tags: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    expected_clarification: str | None = None
    empty_expected: bool = False
    reviewed: bool = False
    reviewed_by: Literal["human", "llm"] | None = None
    notes: str = ""
    db_id: str | None = None  # BIRD: which database; None means Olist
    evidence: str | None = None  # BIRD: the hint shipped with the question

    @model_validator(mode="after")
    def _ambiguous_needs_answer(self) -> EvalItem:
        if self.ambiguous and not self.expected_clarification:
            raise ValueError(f"{self.id}: ambiguous items need expected_clarification")
        return self


def describe_review(items: Iterable[EvalItem]) -> str:
    """Who checked the gold answers, e.g. "1 by a person, 106 by an LLM" (for reports)."""
    names = {"human": "by a person", "llm": "by an LLM", None: "reviewer not recorded"}
    counts = Counter(i.reviewed_by for i in items)
    return ", ".join(f"{counts[k]} {names[k]}" for k in names if counts[k])


def load_items(path: Path, *, reviewed_only: bool = False) -> list[EvalItem]:
    items = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = EvalItem.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            if item.reviewed or not reviewed_only:
                items.append(item)
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return items


def save_items(items: Iterable[EvalItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item.model_dump(exclude_none=True), ensure_ascii=False) + "\n")
