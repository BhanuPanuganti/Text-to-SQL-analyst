"""Check that every number in the narrative is backed by a computed fact.

A prose number passes if it is a correct *rounding* of an allowed number, judged by the
precision it is written with: "293,015.62", "293,016", "293k" and "0.29 million" all
match 293015.62; "300k" (off by 7k at 1k precision) and "293,015.00" do not.

Allowed numbers: the facts' numbers, numbers written in the fact texts (period labels,
"top 3"), numbers in the question (years, "top 5"), and ranks 1..10 ("the second").
Dates such as 2018-04-01 or 2018-Q2 are labels: checked as whole tokens, not as math.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

_MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "mn": 1e6, "mio": 1e6, "million": 1e6, "millions": 1e6,
    "bn": 1e9, "b": 1e9, "billion": 1e9,
}  # fmt: skip
_DATE = re.compile(r"\b\d{4}-(?:\d{2}(?:-\d{2})?|Q[1-4])\b")
_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-\u2212])?(?:R\$|\$)?\s?"  # U+2212 is the typographic minus sign
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suffix>\s?(?:%|percent\b|(?:thousand|millions?|billion|mn|mio|bn|k|m|b)\b))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProseNumber:
    text: str  # as written
    value: float  # with multiplier applied; percent stays in percent units
    tolerance: float  # half a unit of the written precision
    is_percent: bool


def extract_numbers(text: str) -> tuple[list[ProseNumber], list[str]]:
    """Numbers (as values) and date-like labels found in ``text``."""
    dates = _DATE.findall(text)
    stripped = _DATE.sub(" ", text)
    found: list[ProseNumber] = []
    for m in _NUMBER.finditer(stripped):
        raw = m.group("num")
        suffix = (m.group("suffix") or "").strip().lower()
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", ""))
        unit = 1.0
        is_percent = suffix in ("%", "percent")
        if not is_percent and suffix:
            unit = _MULTIPLIERS.get(suffix, 1.0)
        if m.group("sign"):
            value = -value
        tolerance = 0.5 * 10 ** (-decimals) * unit
        found.append(ProseNumber(m.group(0).strip(), value * unit, tolerance, is_percent))
    return found, dates


def _allowed_set(
    fact_numbers: Iterable[float], fact_texts: Iterable[str], question: str
) -> tuple[list[float], set[str]]:
    allowed = [float(n) for n in fact_numbers if n is not None and math.isfinite(float(n))]
    labels: set[str] = set()
    for text in [*fact_texts, question]:
        nums, dates = extract_numbers(text)
        allowed += [n.value for n in nums]
        labels.update(dates)
    allowed += [float(i) for i in range(1, 11)]  # ranks / list sizes
    return allowed, labels


@dataclass(frozen=True)
class NumberCheck:
    passed: bool
    unsupported: tuple[str, ...]  # numbers/labels in the prose with no backing fact
    checked: int  # how many numbers were checked


def check_numbers(
    prose: str,
    fact_numbers: Iterable[float],
    fact_texts: Iterable[str] = (),
    question: str = "",
) -> NumberCheck:
    allowed, labels = _allowed_set(fact_numbers, fact_texts, question)
    numbers, dates = extract_numbers(prose)
    unsupported: list[str] = [d for d in dates if d not in labels]
    for n in numbers:
        ok = any(
            abs(n.value - a) <= n.tolerance + 1e-9 or abs(-n.value - a) <= n.tolerance + 1e-9
            for a in allowed
        )
        if not ok:
            unsupported.append(n.text)
    return NumberCheck(
        passed=not unsupported, unsupported=tuple(unsupported), checked=len(numbers) + len(dates)
    )
