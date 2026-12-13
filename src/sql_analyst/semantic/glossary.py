"""Load the business glossary and find the terms a question uses."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from functools import cached_property
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


def phrase_pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    """Whole-word match on any phrase; plural s/es/ies optional; flexible spacing."""
    forms: set[str] = set()
    for phrase in phrases:
        words = phrase.lower().split()
        forms.add(r"\s+".join(map(re.escape, words)))
        last = words[-1]
        if len(last) > 2 and last.endswith("y") and last[-2] not in "aeiou":
            # city -> cities, category -> categories
            plural = [*words[:-1], last[:-1] + "ies"]
            forms.add(r"\s+".join(map(re.escape, plural)))
    alternatives = sorted(forms, key=len, reverse=True)
    return re.compile(rf"\b(?:{'|'.join(alternatives)})(?:e?s)?\b", re.IGNORECASE)


class GlossaryTerm(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    synonyms: tuple[str, ...] = ()
    # A rule about combining tables: it applies when a question needs two or more of these,
    # whatever its words are.
    when_combining: tuple[str, ...] = ()
    topic: bool = True  # False: says when, where or how, but not what the question is about
    # May be empty for terms that only add a definition (e.g. 'location' applies to
    # customers or sellers; the entity's own term brings in the right table).
    tables: tuple[str, ...] = ()
    definition: str

    @model_validator(mode="after")
    def _can_apply(self) -> GlossaryTerm:
        if not self.synonyms and len(self.when_combining) < 2:
            raise ValueError(f"{self.name}: needs synonyms, or two tables in when_combining")
        return self

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        return phrase_pattern(self.synonyms)

    def mentioned_in(self, question: str) -> bool:
        return bool(self.synonyms and self.pattern.search(question))


class ClarificationOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str  # shown to the user
    clarification: str  # appended to the question when chosen


class Clarifier(BaseModel):
    """A question for the user, with suggested answers."""

    model_config = ConfigDict(frozen=True)

    name: str
    question: str
    options: tuple[ClarificationOption, ...] = Field(min_length=2)

    def resolve(self, answer: str) -> str:
        """Turn the user's reply into clarification text.

        Accepts an option number ("2"), an option label ("seller location", any case),
        or free text, which is passed through as typed.
        """
        reply = answer.strip()
        if reply.isdigit() and 1 <= int(reply) <= len(self.options):
            return self.options[int(reply) - 1].clarification
        for option in self.options:
            if reply.lower() == option.label.lower():
                return option.clarification
        return reply

    def label_of(self, clarification: str) -> str:
        """The short option name behind a clarification; free text is returned as it is."""
        labels = {o.clarification: o.label.lower() for o in self.options}
        return labels.get(clarification, clarification)

    def payload(self) -> dict:
        """What the user is shown (and what the API returns) when asking."""
        return {
            "ambiguity": self.name,
            "question": self.question,
            "options": [o.label for o in self.options],
        }


class Ambiguity(Clarifier):
    """A word that can mean different things; ask unless the question already says which.

    Fires when a ``trigger`` appears and none of ``resolved_by`` does.
    """

    triggers: tuple[str, ...] = Field(min_length=1)
    resolved_by: tuple[str, ...] = ()

    @cached_property
    def trigger_pattern(self) -> re.Pattern[str]:
        return phrase_pattern(self.triggers)

    @cached_property
    def resolver_pattern(self) -> re.Pattern[str] | None:
        return phrase_pattern(self.resolved_by) if self.resolved_by else None

    def applies_to(self, question: str) -> bool:
        if not self.trigger_pattern.search(question):
            return False
        return not (self.resolver_pattern and self.resolver_pattern.search(question))


class Glossary(BaseModel):
    model_config = ConfigDict(frozen=True)

    reference_date: date
    terms: tuple[GlossaryTerm, ...]
    ambiguities: tuple[Ambiguity, ...] = ()
    no_topic: Clarifier | None = None  # asked when an opening message names no subject

    def find_ambiguity(self, question: str, skip: Iterable[str] = ()) -> Ambiguity | None:
        """The first ambiguity in ``question`` not already resolved (names in ``skip``)."""
        skipped = set(skip)
        for amb in self.ambiguities:
            if amb.name not in skipped and amb.applies_to(question):
                return amb
        return None

    def match(self, question: str) -> list[GlossaryTerm]:
        """Terms whose synonyms appear in ``question``, in glossary order."""
        return [t for t in self.terms if t.mentioned_in(question)]

    def combining_rules(self, tables: Iterable[str]) -> list[GlossaryTerm]:
        """Rules that apply because a question needs several of their tables."""
        used = set(tables)
        return [t for t in self.terms if len(used.intersection(t.when_combining)) >= 2]

    def get(self, name: str) -> GlossaryTerm:
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(name)

    def unknown_tables(self, known: Iterable[str]) -> dict[str, list[str]]:
        """``{term: [tables not in the schema]}``, to catch glossary typos early."""
        known_set = set(known)
        problems = {
            t.name: [x for x in (*t.tables, *t.when_combining) if x not in known_set]
            for t in self.terms
        }
        return {name: bad for name, bad in problems.items() if bad}

    def render(self, terms: Iterable[GlossaryTerm]) -> str:
        """Definitions block for the prompt."""
        return "\n".join(f"- {t.name}: {t.definition}" for t in terms)


def load_glossary(path: Path) -> Glossary:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return Glossary.model_validate(data)
