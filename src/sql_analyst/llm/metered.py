"""Wrap any LLM client: add each call's cost and record it as a Langfuse generation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from sql_analyst.llm.client import LLMClient, LLMError, LLMResponse
from sql_analyst.llm.cost import Price, cost_usd
from sql_analyst.observability import Tracer, brief


@dataclass
class MeteredClient:
    inner: LLMClient
    prices: dict[str, Price]
    tracer: Tracer = field(default_factory=Tracer)

    @property
    def name(self) -> str:
        return self.inner.name

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": brief(system)},
            {"role": "user", "content": brief(prompt)},
        ]
        params = {"temperature": temperature, "max_tokens": max_tokens}
        with self.tracer.observe(
            "llm", as_type="generation", input=messages, model_parameters=params
        ) as gen:
            try:
                resp = self.inner.complete(
                    system, prompt, temperature=temperature, max_tokens=max_tokens
                )
            except LLMError as exc:
                gen.update(level="ERROR", status_message=str(exc)[:1000])
                raise
            cost = cost_usd(resp.model, resp.input_tokens, resp.output_tokens, self.prices)
            usage = {"input": resp.input_tokens, "output": resp.output_tokens}
            gen.update(
                output=brief(resp.text),
                model=resp.model,
                usage_details={k: v for k, v in usage.items() if v is not None},
                cost_details={"total": cost} if cost is not None else None,
                metadata={"provider": resp.provider, "fallback_errors": list(resp.fallback_errors)},
            )
            return replace(resp, cost_usd=cost)
