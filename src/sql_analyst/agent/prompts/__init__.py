"""Prompt templates, stored as Markdown files next to this module."""

from __future__ import annotations

from functools import cache
from importlib import resources


@cache
def load_prompt(name: str) -> str:
    """Read ``<name>.md`` from this package."""
    return resources.files(__name__).joinpath(f"{name}.md").read_text(encoding="utf-8")
