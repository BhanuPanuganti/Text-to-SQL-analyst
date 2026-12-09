"""LLM client: fallback behaviour, FakeLLM, client construction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from querywise.config import Settings
from querywise.llm.client import FakeLLM, FallbackClient, LLMError, build_client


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
