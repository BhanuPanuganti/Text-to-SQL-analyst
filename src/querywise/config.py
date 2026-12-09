"""Runtime settings, read from environment variables with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# src/querywise/config.py -> repo root is two levels above the package directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    db_path: Path
    raw_dir: Path
    query_timeout_s: float
    max_rows: int


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    """Build settings from the environment. Cheap; call it where needed."""
    return Settings(
        db_path=_path_from_env("QW_DB_PATH", PROJECT_ROOT / "data" / "olist.db"),
        raw_dir=_path_from_env("QW_RAW_DIR", PROJECT_ROOT / "data" / "raw"),
        query_timeout_s=float(os.getenv("QW_QUERY_TIMEOUT_S", "10")),
        max_rows=int(os.getenv("QW_MAX_ROWS", "1000")),
    )
