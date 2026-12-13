"""The HTTP API with a FakeLLM and the mini database (no network, no API key)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from sql_analyst.agent.graph import create_deps
from sql_analyst.api.client import ApiClient, ApiError
from sql_analyst.api.conversations import Conversations, UnknownConversation
from sql_analyst.api.embedded import start_api
from sql_analyst.api.main import create_app
from sql_analyst.config import PROJECT_ROOT, Settings
from sql_analyst.llm.client import FakeLLM

pytestmark = pytest.mark.integration

STATUS_SQL = (
    "SELECT order_status, COUNT(*) AS n_orders FROM orders GROUP BY order_status "
    "ORDER BY n_orders DESC"
)
SELLER_SQL = (
    "SELECT s.seller_state, ROUND(SUM(oi.price), 2) AS revenue FROM order_items oi "
    "JOIN sellers s ON s.seller_id = oi.seller_id GROUP BY s.seller_state"
)


def fake_llm(system: str, prompt: str) -> str:
    if "standalone" in system:  # follow-up rewriter
        return "How many orders are there per status in 2018?"
    if "single quotes" not in system:  # narration
        return "Most orders were delivered."
    if "Delete" in prompt:
        return "DELETE FROM orders"
    return SELLER_SQL if "Revenue by state" in prompt else STATUS_SQL


@pytest.fixture
def make_deps(mini_db_path: Path):
    settings = Settings(
        db_path=mini_db_path,
        raw_dir=mini_db_path.parent,
        glossary_path=PROJECT_ROOT / "src" / "sql_analyst" / "semantic" / "glossary.yaml",
        query_timeout_s=5,
        max_rows=1000,
    )
    return lambda: create_deps(settings, llm=FakeLLM(fake_llm))


@pytest.fixture
def http(make_deps) -> Iterator[TestClient]:
    with TestClient(create_app(make_deps, max_conversations=2)) as client:
        yield client


def test_health(http) -> None:
    body = http.get("/health").json()
    assert body == {"status": "ok", "tables": 9, "examples": 0, "tracing": False}


def test_ask_returns_answer_sql_data_and_chart(http) -> None:
    body = http.post("/ask", json={"question": "Orders by status"}).json()
    assert body["status"] == "ok" and body["answer"] == "Most orders were delivered."
    assert body["columns"] == ["order_status", "n_orders"]
    assert body["rows"] == [["delivered", 2], ["canceled", 1]]
    assert body["chart"]["kind"] == "bar" and body["figure"]["data"]
    assert body["number_check"] == "passed" and "SELECT" in body["sql"]
    assert [c["step"] for c in body["llm_calls"]] == ["generate_sql", "narrate"]


def test_clarification_round_trip(http) -> None:
    first = http.post("/ask", json={"question": "Revenue by state"}).json()
    assert first["status"] == "needs_clarification" and first["sql"] is None
    assert first["clarification"]["options"] == ["Customer location", "Seller location"]
    reply = {"thread_id": first["thread_id"], "answer": "Seller location"}
    second = http.post("/clarify", json=reply).json()
    assert second["status"] == "ok" and second["rows"] == [["SP", 178.68]]
    again = http.post("/clarify", json=reply)
    assert again.status_code == 409  # nothing to clarify any more


def test_a_new_question_replaces_a_pending_clarification(http) -> None:
    first = http.post("/ask", json={"question": "Revenue by state"}).json()
    body = {"question": "Orders by status", "thread_id": first["thread_id"]}
    second = http.post("/ask", json=body).json()
    assert second["status"] == "ok" and second["rows"][0] == ["delivered", 2]


def test_follow_up_uses_the_conversation(http) -> None:
    first = http.post("/ask", json={"question": "Orders by status"}).json()
    body = {"question": "what about 2018?", "thread_id": first["thread_id"]}
    second = http.post("/ask", json=body).json()
    assert second["interpreted_question"] == "How many orders are there per status in 2018?"


def test_blocked_sql_is_an_answer_not_a_server_error(http) -> None:
    resp = http.post("/ask", json={"question": "Delete all the orders"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "error" and body["rows"] == []
    assert len(body["failed_attempts"]) == 4  # the first draft and three repairs, all refused
    after = http.post("/ask", json={"question": "Orders by status"}).json()
    assert sum(n for _, n in after["rows"]) == 3  # nothing was deleted


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_bad_questions_are_rejected_before_the_llm(http, question) -> None:
    assert http.post("/ask", json={"question": question}).status_code == 422


def test_old_conversations_are_forgotten(http) -> None:
    ids = [
        http.post("/ask", json={"question": "Orders by status"}).json()["thread_id"]
        for _ in range(3)
    ]
    assert http.post("/ask", json={"question": "why?", "thread_id": ids[0]}).status_code == 404
    graph = http.app.state.graph
    assert not graph.get_state({"configurable": {"thread_id": ids[0]}}).values
    assert graph.get_state({"configurable": {"thread_id": ids[2]}}).values


def test_a_busy_conversation_is_never_dropped() -> None:
    forgotten: list[str] = []
    store = Conversations(forgotten.append, limit=1)
    store.start("a")
    with store.use("a"):
        store.start("b")
        assert forgotten == [] and len(store) == 2
    store.start("c")
    assert forgotten == ["a", "b"]
    with pytest.raises(UnknownConversation), store.use("a"):
        pass


def test_client_turns_failures_into_readable_messages(http) -> None:
    client = ApiClient("", http=http)
    assert client.health().tables == 9
    assert client.ask("Orders by status").status == "ok"
    with pytest.raises(ApiError, match="too long"):
        client.ask("x" * 501)
    with pytest.raises(ApiError, match="expired") as exc:
        client.ask("why?", thread_id="nope")
    assert exc.value.expired

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    down = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://api")
    with pytest.raises(ApiError, match="Is the API running"):
        ApiClient("", http=down).health()


def test_embedded_api_answers_over_http(make_deps) -> None:
    client = ApiClient(start_api(make_deps()))
    assert client.ask("Orders by status").rows == [["delivered", 2], ["canceled", 1]]
