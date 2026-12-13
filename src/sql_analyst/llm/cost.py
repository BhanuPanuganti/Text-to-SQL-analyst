"""Token prices and per-call cost.

Prices are USD per 1M tokens, list prices for the paid tier. On a free tier the real
bill is $0; these numbers are what the same traffic would cost when paying, which is
what "cost per successful query" in the eval report means.

Checked 2026-12-09. Verify before quoting a number:
* Groq openai/gpt-oss-120b: most listings and Groq's docs (Oct 2026) say $0.15 in /
  $0.60 out. One report says Groq raised it to $0.33 / $0.71 on 2026-12-01; not
  confirmed on https://groq.com/pricing. Override with ANALYST_PRICES if it changed.
* Gemini 3.8 Flash: $0.75 in / $3.75 out (intro rate until 2026-12-31; $1.50 / $7.50
  from 2027-01-01). Thinking tokens bill as output. https://ai.google.dev/pricing

Override or add models without a code change:
    ANALYST_PRICES="openai/gpt-oss-120b=0.33/0.71,gemini-3.8-flash=1.50/7.50"
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float


DEFAULT_PRICES: dict[str, Price] = {
    "openai/gpt-oss-120b": Price(0.15, 0.60),
    "gemini-3.8-flash": Price(0.75, 3.75),
}


def parse_prices(spec: str) -> dict[str, Price]:
    """``"model=in/out,model2=in/out"`` -> prices."""
    prices = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        try:
            model, rates = part.rsplit("=", 1)
            inp, out = rates.split("/")
            prices[model.strip()] = Price(float(inp), float(out))
        except ValueError as exc:
            raise ValueError(f"bad price entry {part!r}; expected model=input/output") from exc
    return prices


def load_prices() -> dict[str, Price]:
    return {**DEFAULT_PRICES, **parse_prices(os.getenv("ANALYST_PRICES", ""))}


def cost_usd(
    model: str, input_tokens: int | None, output_tokens: int | None, prices: dict[str, Price]
) -> float | None:
    """Cost of one call, or None for an unpriced model (e.g. FakeLLM)."""
    price = prices.get(model)
    if price is None:
        return None
    return (
        (input_tokens or 0) * price.input_per_m + (output_tokens or 0) * price.output_per_m
    ) / 1_000_000
