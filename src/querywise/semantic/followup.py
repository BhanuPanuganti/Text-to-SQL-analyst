"""Decide whether a message continues the previous question.

A cheap gate in front of the LLM rewriter: only messages that look like follow-ups
("what about 2017?", "only SP", "break it down by month") are rewritten, so standalone
questions cost nothing extra. Measured in M4; widen the patterns if recall is low.
"""

from __future__ import annotations

import re

_STARTS = re.compile(
    r"^\s*(and|but|also|plus|now|then|ok(ay)?|so|what about|how about|same|only|just|"
    r"instead|except|excluding|including|without|compare|versus|vs\.?|break (it|that|this)|"
    r"split|sort|order it|limit|show (me )?(it|that|this|those|these|them|the same)|"
    r"filter|drill|by (month|year|quarter|week|state|city|category|seller|customer))\b",
    re.IGNORECASE,
)
_REFERS_BACK = re.compile(
    r"\b(it|that|those|these|them|same|previous|above|earlier|instead|the last one|"
    r"that one|this one)\b",
    re.IGNORECASE,
)
SHORT = 5  # words: "2017 instead?", "in RJ" are follow-ups, not questions


def looks_like_followup(message: str) -> bool:
    words = message.split()
    return len(words) <= SHORT or bool(_STARTS.match(message)) or bool(_REFERS_BACK.search(message))
