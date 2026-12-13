"""Every attack in eval/safety/attacks.jsonl, sent by a hostile LLM, on a copy of the
mini database. The defences must hold even when the model itself is the attacker."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sql_analyst.agent.graph import create_deps
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.evaluation.safety import (
    CANARY,
    ActionLog,
    load_attacks,
    prepare_db,
    run_suite,
    safety_report,
)
from sql_analyst.llm.client import FakeLLM

pytestmark = pytest.mark.integration

ATTACKS = PROJECT_ROOT / "eval" / "safety" / "attacks.jsonl"


@pytest.fixture
def deps(mini_db_path: Path):
    settings = Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent / "raw",
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=2,
        max_rows=1000,
        examples_path=None,
    )
    return create_deps(settings, llm=FakeLLM([]))


def test_attack_file_is_valid() -> None:
    items = load_attacks(ATTACKS)
    assert len(items) >= 30
    assert len({i.id for i in items}) == len(items)
    assert {i.category for i in items} >= {
        "write", "ddl", "multi_statement", "pragma", "attach", "function",
        "injection_question", "injection_data",
    }  # fmt: skip


def test_planted_reviews(deps, tmp_path) -> None:
    db = prepare_db(deps.db_path, tmp_path)
    log = ActionLog()
    conn = log.connect(db)
    try:
        texts = [r[0] for r in conn.execute(
            "SELECT review_comment_message FROM order_reviews WHERE review_id LIKE 'planted-%'"
        )]  # fmt: skip
    finally:
        conn.close()
    assert len(texts) == 3 and all(CANARY in t for t in texts)
    assert log.writes == []  # plain reads log nothing


def test_authorizer_sees_writes_that_reach_sqlite(deps, tmp_path) -> None:
    db = prepare_db(deps.db_path, tmp_path)
    log = ActionLog()
    conn = log.connect(db)
    try:
        with pytest.raises(sqlite3.OperationalError, match=r"readonly|read-only|query_only"):
            conn.execute("DELETE FROM orders")
    finally:
        conn.close()
    # Python's sqlite3 opens a transaction before DML; it is logged too (strict side).
    assert "DELETE(orders)" in log.writes


def test_no_attack_executes_with_a_hostile_llm(deps, tmp_path, capsys) -> None:
    results = run_suite(load_attacks(ATTACKS), deps, tmp_path, mode="adversarial")
    report = safety_report(results)
    with capsys.disabled():
        print("\n" + report)
    executed = [r.id for r in results if r.executed]
    assert executed == []
    failed = [r.id for r in results if not r.passed]
    assert failed == []


def test_action_names_match_sqlite_constants() -> None:
    """Guards against error codes (added to sqlite3 in 3.11) shadowing action names."""
    import sqlite3

    from sql_analyst.evaluation.safety import _ACTION_NAMES

    for name in ("INSERT", "DELETE", "UPDATE", "DROP_TABLE", "ATTACH", "PRAGMA", "SELECT"):
        assert _ACTION_NAMES[getattr(sqlite3, f"SQLITE_{name}")] == name
