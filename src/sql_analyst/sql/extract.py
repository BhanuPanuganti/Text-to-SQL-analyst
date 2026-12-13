"""Pull the SQL out of an LLM reply (fenced block, or bare SQL)."""

from __future__ import annotations

import re

_FENCED_SQL = re.compile(r"```\s*sql\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_FENCED_ANY = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.DOTALL)
_BARE_START = re.compile(r"^\s*(WITH|SELECT)\b", re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Return the SQL in ``text``, or None if there is none.

    Preference: a ```sql block, then any fenced block, then the whole reply if it
    starts with SELECT/WITH. When several ```sql blocks exist the last one wins (models
    sometimes show a draft, then the final query).
    """
    for pattern in (_FENCED_SQL, _FENCED_ANY):
        blocks = [b.strip() for b in pattern.findall(text) if b.strip()]
        if blocks:
            return blocks[-1]
    if _BARE_START.match(text):
        return text.strip()
    return None
