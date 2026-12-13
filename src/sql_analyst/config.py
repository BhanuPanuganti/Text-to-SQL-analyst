"""Runtime settings, read from environment variables (and ``.env``) with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# src/sql_analyst/config.py -> repo root is two levels above the package directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@dataclass(frozen=True)
class Settings:
    db_path: Path
    raw_dir: Path
    glossary_path: Path
    query_timeout_s: float
    max_rows: int
    gemini_api_key: str | None = field(default=None, repr=False)
    groq_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    groq_model: str = DEFAULT_GROQ_MODEL
    # Provider order for the fallback client. Groq first: measured ~1s per SQL query vs
    # ~25s for Gemini's free tier (see docs/decisions/0003-llm-providers.md).
    llm_providers: tuple[str, ...] = ("groq", "gemini")
    # Per-call limit; a slow or rate-limited provider then fails over instead of hanging.
    llm_timeout_s: float = 30.0
    # Rounds of waiting when every provider is rate-limited or overloaded (llm/client.py).
    llm_rate_limit_retries: int = 3
    # Langfuse tracing: on when both keys are set (see observability.py).
    langfuse_public_key: str | None = field(default=None, repr=False)
    langfuse_secret_key: str | None = field(default=None, repr=False)
    langfuse_base_url: str | None = None
    # Few-shot examples (reviewed dev items); ANALYST_EXAMPLES=off disables retrieval.
    examples_path: Path | None = None


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    """Build settings from the environment. Values already set in the environment
    win over ``.env``, so CI secrets and shell overrides behave as expected."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    providers = os.getenv("ANALYST_LLM_PROVIDERS", "groq,gemini")
    return Settings(
        db_path=_path_from_env("ANALYST_DB_PATH", PROJECT_ROOT / "data" / "olist.db"),
        raw_dir=_path_from_env("ANALYST_RAW_DIR", PROJECT_ROOT / "data" / "raw"),
        glossary_path=_path_from_env(
            "ANALYST_GLOSSARY_PATH",
            PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        ),
        query_timeout_s=float(os.getenv("ANALYST_QUERY_TIMEOUT_S", "10")),
        max_rows=int(os.getenv("ANALYST_MAX_ROWS", "1000")),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        gemini_model=os.getenv("ANALYST_GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        groq_model=os.getenv("ANALYST_GROQ_MODEL", DEFAULT_GROQ_MODEL),
        llm_providers=tuple(p.strip().lower() for p in providers.split(",") if p.strip()),
        llm_timeout_s=float(os.getenv("ANALYST_LLM_TIMEOUT_S", "30")),
        llm_rate_limit_retries=int(os.getenv("ANALYST_LLM_RATE_RETRIES", "3")),
        examples_path=(
            None
            if os.getenv("ANALYST_EXAMPLES", "").lower() == "off"
            else _path_from_env(
                "ANALYST_EXAMPLES",
                PROJECT_ROOT / "src" / "sql_analyst" / "retrieval" / "examples.jsonl",
            )
        ),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY") or None,
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY") or None,
        langfuse_base_url=os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or None,
    )
