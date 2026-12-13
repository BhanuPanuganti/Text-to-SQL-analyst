"""LLM client: fallback behaviour, FakeLLM, client construction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from sql_analyst.config import Settings
from sql_analyst.llm.client import FakeLLM, FallbackClient, LLMError, build_client


class _Broken:
    def __init__(self, name: str, exc: Exception) -> None:
        self.name = name
        self.exc = exc
        self.calls = 0

    def complete(self, system, prompt, *, temperature=0.0, max_tokens=2048):
        self.calls += 1
        raise self.exc


def test_fallback_uses_first_working_client() -> None:
    broken = _Broken("gemini", RuntimeError("429 rate limited"))
    client = FallbackClient([broken, FakeLLM(["SELECT 1"], name="groq")])
    resp = client.complete("sys", "q")
    assert resp.text == "SELECT 1"
    assert resp.provider == "groq"
    assert broken.calls == 1
    assert "gemini: RuntimeError: 429 rate limited" in resp.fallback_errors[0]


def test_fallback_does_not_call_later_clients_when_first_works() -> None:
    later = _Broken("groq", RuntimeError("should not be called"))
    resp = FallbackClient([FakeLLM(["ok"]), later]).complete("s", "p")
    assert resp.text == "ok" and resp.fallback_errors == ()
    assert later.calls == 0


def test_fallback_all_fail_raises_with_every_error() -> None:
    client = FallbackClient(
        [_Broken("gemini", RuntimeError("down")), _Broken("groq", ValueError("bad key"))]
    )
    with pytest.raises(LLMError) as info:
        client.complete("s", "p")
    assert "gemini: RuntimeError: down" in str(info.value)
    assert "groq: ValueError: bad key" in str(info.value)


def test_fake_llm_scripted_list_and_call_log() -> None:
    fake = FakeLLM(["a", "b"])
    assert fake.complete("sys", "one").text == "a"
    assert fake.complete("sys", "two").text == "b"
    assert [p for _, p in fake.calls] == ["one", "two"]
    with pytest.raises(LLMError, match="ran out"):
        fake.complete("sys", "three")


def test_fake_llm_callable_answers_from_prompt() -> None:
    fake = FakeLLM(lambda system, prompt: prompt.upper())
    assert fake.complete("s", "hi").text == "HI"


@pytest.fixture
def base_settings() -> Settings:
    return Settings(
        db_path=Path("x.db"),
        raw_dir=Path("raw"),
        glossary_path=Path("g.yaml"),
        query_timeout_s=10,
        max_rows=1000,
    )


def test_build_client_without_keys_explains_what_to_do(base_settings) -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        build_client(base_settings)


def test_build_client_rejects_unknown_provider(base_settings) -> None:
    with pytest.raises(ValueError, match="openai"):
        build_client(replace(base_settings, llm_providers=("openai",)))


def test_build_client_skips_providers_without_keys(base_settings) -> None:
    pytest.importorskip("groq")
    settings = replace(base_settings, groq_api_key="test-key", llm_providers=("gemini", "groq"))
    client = build_client(settings)
    assert [c.name for c in client.clients] == ["groq"]


def test_default_provider_order_is_groq_first(base_settings) -> None:
    assert base_settings.llm_providers == ("groq", "gemini")
    assert base_settings.llm_timeout_s == 30.0


GROQ_429 = (
    "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per "
    "minute (TPM): Limit 8000, Used 6649, Requested 1895. Please try again in 4.08s."
)


@pytest.mark.parametrize(
    ("exc", "wait"),
    [
        (RuntimeError(GROQ_429), 4.58),
        (RuntimeError("429 ... Please try again in 1m2.5s."), 63.0),
        (RuntimeError("429 Quota exceeded per day. Please retry in 15h7m33.3s."), 54453.8),
        (RuntimeError("Error code: 413 - Request too large ... rate_limit_exceeded"), None),
        (RuntimeError("429 RESOURCE_EXHAUSTED {'retryDelay': '17s'}"), 17.5),
        (RuntimeError("503 UNAVAILABLE. This model is experiencing high demand."), 10.0),
        (ValueError("401 invalid api key"), None),
        (RuntimeError("connection reset"), None),
    ],
)
def test_transient_wait(exc, wait) -> None:
    from sql_analyst.llm.client import transient_wait

    assert transient_wait(exc) == (pytest.approx(wait) if wait is not None else None)


class _Flaky:
    """Fails with ``exc`` for the first ``fails`` calls, then answers."""

    def __init__(self, name: str, exc: Exception, fails: int) -> None:
        self.name, self.exc, self.fails, self.calls = name, exc, fails, 0

    def complete(self, system, prompt, *, temperature=0.0, max_tokens=2048):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.exc
        return FakeLLM(["SELECT 1"], name=self.name).complete(system, prompt)


def test_waits_and_retries_only_when_every_provider_is_busy() -> None:
    slept: list[float] = []
    groq = _Flaky("groq", RuntimeError(GROQ_429), fails=1)
    gemini = _Broken("gemini", RuntimeError("503 UNAVAILABLE high demand"))
    resp = FallbackClient([groq, gemini], sleep=slept.append).complete("s", "p")
    assert resp.text == "SELECT 1" and resp.provider == "groq"
    assert slept == [pytest.approx(4.58)]  # the shorter of 4.58s (groq) and 10s (gemini)
    assert any("waited 4.6s" in e for e in resp.fallback_errors)


def test_failover_beats_waiting() -> None:
    slept: list[float] = []
    groq = _Broken("groq", RuntimeError(GROQ_429))
    resp = FallbackClient([groq, FakeLLM(["ok"], name="gemini")], sleep=slept.append).complete(
        "s", "p"
    )
    assert resp.provider == "gemini" and slept == []


def test_permanent_error_drops_only_that_provider() -> None:
    slept: list[float] = []
    groq = _Flaky("groq", RuntimeError(GROQ_429), fails=1)
    gemini = _Broken("gemini", ValueError("401 invalid api key"))
    resp = FallbackClient([gemini, groq], sleep=slept.append).complete("s", "p")
    assert resp.provider == "groq" and slept == [pytest.approx(4.58)]
    assert gemini.calls == 1  # not retried


def test_request_too_large_fails_at_once() -> None:
    slept: list[float] = []
    groq = _Broken("groq", RuntimeError("Error code: 413 - Request too large; rate_limit_exceeded"))
    with pytest.raises(LLMError):
        FallbackClient([groq], sleep=slept.append).complete("s", "p")
    assert slept == [] and groq.calls == 1


def test_daily_quota_puts_provider_on_cooldown_across_calls() -> None:
    now = [0.0]
    gemini = _Broken("gemini", RuntimeError("429 RESOURCE_EXHAUSTED {'retryDelay': '54453s'}"))
    client = FallbackClient(
        [gemini, FakeLLM(["a", "b"], name="groq")], sleep=lambda s: None, clock=lambda: now[0]
    )
    assert client.complete("s", "p").provider == "groq"
    now[0] = 3600.0
    resp = client.complete("s", "p")
    assert resp.provider == "groq" and gemini.calls == 1  # skipped on the second call
    assert any("skipped, quota resets in 14h07m" in e for e in resp.fallback_errors)
    now[0] = 60_000.0
    with pytest.raises(LLMError):  # FakeLLM is out of answers; gemini is tried again
        client.complete("s", "p")
    assert gemini.calls == 2


def test_errors_are_short_and_redacted() -> None:
    from sql_analyst.llm.client import brief_error

    exc = RuntimeError("Rate limit in organization `org_01abcdefghijk` ... " + "x" * 1000)
    text = brief_error(exc)
    assert "org_<redacted>" in text and "01abcdefghijk" not in text
    assert len(text) <= 300


def test_gives_up_after_the_retry_budget() -> None:
    slept: list[float] = []
    groq = _Broken("groq", RuntimeError(GROQ_429))
    with pytest.raises(LLMError, match="waited"):
        FallbackClient([groq], rate_limit_retries=2, sleep=slept.append).complete("s", "p")
    assert len(slept) == 2 and groq.calls == 3
