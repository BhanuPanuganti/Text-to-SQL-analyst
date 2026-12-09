"""Load the business glossary and find the terms a question uses."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from functools import cached_property
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class GlossaryTerm(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    synonyms: tuple[str, ...] = Field(min_length=1)
    tables: tuple[str, ...] = Field(min_length=1)
    definition: str

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        """Whole-word match on any synonym, plural 's'/'es' optional, flexible spacing."""
        alternatives = sorted(
            (r"\s+".join(map(re.escape, s.lower().split())) for s in self.synonyms),
            key=len,
            reverse=True,
        )
        return re.compile(rf"\b(?:{'|'.join(alternatives)})(?:e?s)?\b", re.IGNORECASE)


class Glossary(BaseModel):
    model_config = ConfigDict(frozen=True)

    reference_date: date
    terms: tuple[GlossaryTerm, ...]

    def match(self, question: str) -> list[GlossaryTerm]:
        """Terms whose synonyms appear in ``question``, in glossary order."""
        return [t for t in self.terms if t.pattern.search(question)]

    def get(self, name: str) -> GlossaryTerm:
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(name)

    def unknown_tables(self, known: Iterable[str]) -> dict[str, list[str]]:
        """``{term: [tables not in the schema]}``, to catch glossary typos early."""
        known_set = set(known)
        problems = {t.name: [x for x in t.tables if x not in known_set] for t in self.terms}
        return {name: bad for name, bad in problems.items() if bad}

    def render(self, terms: Iterable[GlossaryTerm]) -> str:
        """Definitions block for the prompt."""
        return "\n".join(f"- {t.name}: {t.definition}" for t in terms)


def load_glossary(path: Path) -> Glossary:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return Glossary.model_validate(data)
