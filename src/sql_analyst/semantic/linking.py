"""Schema linking: pick the tables a question needs, so the prompt stays small.

Deterministic and cheap (no LLM, no embeddings):
1. Seed tables from glossary terms in the question and from table names it mentions.
2. Connect the seeds through the foreign-key graph (adds bridge tables, e.g. a question
   about customers and categories also needs orders, order_items and products).
3. No seed at all -> send every table except geolocation (1M rows, rarely needed) and
   every definition; the whole Olist schema is small enough for that to be a safe fallback.

Its quality is measured later in the ablation (M4) and it can be swapped for an
embedding-based linker if the numbers say so.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

from sql_analyst.db.schema import DatabaseSchema
from sql_analyst.semantic.glossary import Glossary, GlossaryTerm

# Large, many-to-many, almost never needed: only included when asked for explicitly.
EXCLUDED_FROM_FALLBACK = frozenset({"geolocation"})


@dataclass(frozen=True)
class LinkedSchema:
    tables: tuple[str, ...]
    terms: tuple[GlossaryTerm, ...]
    reasons: dict[str, str]  # table -> why it was included
    fallback: bool = False  # True when nothing matched and all tables were sent


def _table_mentions(question: str, table_names: list[str]) -> list[str]:
    """Tables named in the question, e.g. 'order_items' or 'sellers'."""
    q = question.lower()
    found = []
    for name in table_names:
        singular = name[:-1] if name.endswith("s") else name
        variants = {name, singular, name.replace("_", " "), singular.replace("_", " ")}
        if any(re.search(rf"\b{re.escape(v)}s?\b", q) for v in variants):
            found.append(name)
    return found


def _fk_graph(schema: DatabaseSchema) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {name: set() for name in schema.table_names}
    for table in schema.tables.values():
        for fk in table.foreign_keys:
            if fk.ref_table in graph:
                graph[table.name].add(fk.ref_table)
                graph[fk.ref_table].add(table.name)
    return graph


def _shortest_path_to_set(graph: dict[str, set[str]], start: str, targets: set[str]) -> list[str]:
    """Shortest path from ``start`` to any node in ``targets`` (inclusive); [] if none."""
    queue: deque[list[str]] = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        if path[-1] in targets:
            return path
        for nxt in sorted(graph[path[-1]]):  # sorted -> deterministic
            if nxt not in seen:
                seen.add(nxt)
                queue.append([*path, nxt])
    return []


def link_schema(question: str, schema: DatabaseSchema, glossary: Glossary) -> LinkedSchema:
    terms = glossary.match(question)
    reasons: dict[str, str] = {}
    for term in terms:
        for table in term.tables:
            if table in schema.tables:
                reasons.setdefault(table, f"glossary term '{term.name}'")
    for table in _table_mentions(question, schema.table_names):
        reasons.setdefault(table, "named in the question")

    if not reasons:
        tables = tuple(t for t in schema.table_names if t not in EXCLUDED_FROM_FALLBACK)
        return LinkedSchema(
            tables=tables,
            # Every table, so every definition: without them the LLM invents its own.
            terms=tuple(glossary.terms),
            reasons=dict.fromkeys(tables, "no match: full schema"),
            fallback=True,
        )

    # Connect every seed to the growing set through the FK graph.
    graph = _fk_graph(schema)
    seeds = [t for t in schema.table_names if t in reasons]
    connected = {seeds[0]}
    for seed in seeds[1:]:
        path = _shortest_path_to_set(graph, seed, connected)
        for table in path:
            reasons.setdefault(table, f"joins {seed} to the other tables")
        connected.update(path or [seed])

    ordered = tuple(t for t in schema.table_names if t in reasons)
    terms = [*terms, *glossary.combining_rules(ordered)]
    return LinkedSchema(tables=ordered, terms=tuple(terms), reasons=reasons)


def names_a_topic(question: str, schema: DatabaseSchema, glossary: Glossary) -> bool:
    """Whether the question says what it is about, not only when or where.

    True for a business term ("revenue"), a table, or a word from a column name ("weight").
    """
    if any(term.topic for term in glossary.match(question)):
        return True
    if _table_mentions(question, schema.table_names):
        return True
    columns = {w for t in schema.tables.values() for c in t.columns for w in c.name.split("_")}
    words = re.findall(r"[a-z]+", question.lower())
    return any(len(w) > 3 and (w in columns or w.rstrip("s") in columns) for w in words)
