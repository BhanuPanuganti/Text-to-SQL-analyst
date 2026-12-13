"""One interface for every LLM: ``complete(system, prompt) -> LLMResponse``.

* ``GeminiClient`` / ``GroqClient`` wrap the official SDKs (imported lazily, so tests
  and the FakeLLM never need them).
* ``FallbackClient`` tries providers in order and moves on when one fails
  (rate limit, outage, bad key), recording which one answered.
* ``FakeLLM`` returns scripted answers: deterministic, free, for tests.

Token counts are recorded on every response; ``llm/metered.py`` turns them into cost.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from sql_analyst.config import Settings


class LLMError(RuntimeError):
    """No provider produced an answer."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    # Errors from providers that were tried before this one answered.
    fallback_errors: tuple[str, ...] = ()
    cost_usd: float | None = None  # set by MeteredClient from llm/cost.py; None if unpriced


def _sum_tokens(*counts: int | None) -> int | None:
    known = [c for c in counts if c is not None]
    return sum(known) if known else None


class LLMClient(Protocol):
    name: str

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- providers


class GeminiClient:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 30.0) -> None:
        from google import genai  # lazy: only needed when Gemini is used
        from google.genai import types

        # One attempt only: the SDK's own retries back off for minutes on rate limits,
        # which would stop FallbackClient from moving on to the next provider.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_s * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.model = model

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse:
        from google.genai import types

        start = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        usage = resp.usage_metadata
        text = resp.text or ""
        if not text.strip():
            raise LLMError(f"gemini ({self.model}) returned an empty response")
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", None),
            # Thinking tokens are billed as output but not counted in candidates_token_count.
            output_tokens=_sum_tokens(
                getattr(usage, "candidates_token_count", None),
                getattr(usage, "thoughts_token_count", None),
            ),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


class GroqClient:
    name = "groq"

    def __init__(self, api_key: str, model: str, timeout_s: float = 30.0) -> None:
        from groq import Groq  # lazy

        # max_retries=0 for the same reason as Gemini: failover beats waiting.
        self._client = Groq(api_key=api_key, timeout=timeout_s, max_retries=0)
        self.model = model

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""
        if not text.strip():
            raise LLMError(f"groq ({self.model}) returned an empty response")
        usage = resp.usage
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


# ---------------------------------------------------------------------------- fallback


_TRANSIENT = re.compile(
    r"429|503|rate.?limit|resource.?exhausted|unavailable|overloaded|high demand", re.IGNORECASE
)
_RETRY_IN = re.compile(
    r"(?:try again|retry) in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s|retryDelay\W+(\d+(?:\.\d+)?)s"
)
# "Request too large" (Groq 413) also says "rate_limit_exceeded", but waiting never helps.
_TOO_LARGE = re.compile(r"\b413\b|request too large|reduce your message size", re.IGNORECASE)
_ACCOUNT_ID = re.compile(r"\b(org|proj|project)[_-][A-Za-z0-9]{6,}")
DEFAULT_WAIT_S = 10.0
MAX_WAIT_S = 60.0  # longer waits (daily quotas) put the provider on cooldown instead
MAX_ERROR_CHARS = 300


def transient_wait(exc: BaseException) -> float | None:
    """Seconds the provider asks us to wait, for a rate limit or overload; else None."""
    text = f"{type(exc).__name__}: {exc}"
    if _TOO_LARGE.search(text) or not _TRANSIENT.search(text):
        return None
    m = _RETRY_IN.search(text)
    if not m:
        return DEFAULT_WAIT_S
    hours, minutes, secs, retry_delay = m.groups()
    if retry_delay:
        return float(retry_delay) + 0.5
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(secs) + 0.5


def brief_error(exc: BaseException) -> str:
    """One line, account ids removed, cut short: safe to print and to store in reports."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    text = _ACCOUNT_ID.sub(r"\1_<redacted>", text)
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 3] + "..."


class FallbackClient:
    """Try each client in order; return the first answer.

    Failover is immediate. When every provider still in play failed with a temporary
    error (rate limit, overload), it waits as long as they asked and tries them again,
    up to ``rate_limit_retries`` times. A provider that asks for more than
    ``MAX_WAIT_S`` (a daily quota) is skipped until then, across calls.
    """

    name = "fallback"

    def __init__(
        self,
        clients: Sequence[LLMClient],
        rate_limit_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not clients:
            raise ValueError("FallbackClient needs at least one client")
        self.clients = list(clients)
        self.rate_limit_retries = rate_limit_retries
        self._sleep = sleep
        self._clock = clock
        self._cooldown_until: dict[str, float] = {}

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse:
        errors: list[str] = []
        now = self._clock()
        active = []
        for client in self.clients:
            until = self._cooldown_until.get(client.name, 0.0)
            if until > now:
                errors.append(f"{client.name}: skipped, quota resets in {_hms(until - now)}")
            else:
                active.append(client)
        for round_no in range(self.rate_limit_retries + 1):
            waits: list[float] = []
            still_active = []
            for client in active:
                try:
                    resp = client.complete(
                        system, prompt, temperature=temperature, max_tokens=max_tokens
                    )
                except Exception as exc:  # any provider failure -> try the next one
                    errors.append(f"{client.name}: {brief_error(exc)}")
                    wait = transient_wait(exc)
                    if wait is None:
                        continue  # permanent for this request (bad key, too large)
                    if wait > MAX_WAIT_S:
                        self._cooldown_until[client.name] = self._clock() + wait
                        continue
                    waits.append(wait)
                    still_active.append(client)
                    continue
                if errors:
                    resp = LLMResponse(**{**resp.__dict__, "fallback_errors": tuple(errors)})
                return resp
            active = still_active
            if not active or round_no == self.rate_limit_retries:
                break
            wait = min(waits)
            errors.append(f"(rate-limited: waited {wait:.1f}s, then retried)")
            self._sleep(wait)
        raise LLMError("All LLM providers failed:\n  " + "\n  ".join(errors))


def _hms(seconds: float) -> str:
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


def build_client(settings: Settings) -> FallbackClient:
    """Clients for every provider in ``settings.llm_providers`` that has an API key."""
    factories: dict[str, Callable[[], LLMClient | None]] = {
        "gemini": lambda: (
            GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_timeout_s)
            if settings.gemini_api_key
            else None
        ),
        "groq": lambda: (
            GroqClient(settings.groq_api_key, settings.groq_model, settings.llm_timeout_s)
            if settings.groq_api_key
            else None
        ),
    }
    clients: list[LLMClient] = []
    for name in settings.llm_providers:
        if name not in factories:
            raise ValueError(f"Unknown LLM provider {name!r}; use gemini and/or groq")
        client = factories[name]()
        if client is not None:
            clients.append(client)
    if not clients:
        raise LLMError(
            "No LLM API key found. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env "
            "(see .env.example)."
        )
    return FallbackClient(clients, rate_limit_retries=settings.llm_rate_limit_retries)


# ------------------------------------------------------------------------------- fake


@dataclass
class FakeLLM:
    """Scripted LLM for tests.

    ``responses`` is either a list (returned in order, one per call) or a function
    ``(system, prompt) -> str``, which lets a test answer based on the prompt.
    Every call is recorded in ``calls`` so tests can inspect the prompts.
    """

    responses: list[str] | Callable[[str, str], str]
    name: str = "fake"
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(
        self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048
    ) -> LLMResponse:
        self.calls.append((system, prompt))
        if callable(self.responses):
            text = self.responses(system, prompt)
        else:
            if not self.responses:
                raise LLMError("FakeLLM ran out of scripted responses")
            text = self.responses.pop(0)
        return LLMResponse(
            text=text,
            provider=self.name,
            model="fake",
            input_tokens=len(system.split()) + len(prompt.split()),
            output_tokens=len(text.split()),
        )
