"""The web app, run headless with Streamlit's AppTest against a scripted API client."""

from __future__ import annotations

from typing import ClassVar

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sql_analyst.api import client as client_module
from sql_analyst.api import embedded
from sql_analyst.api.client import ApiError
from sql_analyst.api.schemas import AskResponse
from sql_analyst.config import PROJECT_ROOT

pytestmark = pytest.mark.integration

APP = PROJECT_ROOT / "app" / "streamlit_app.py"


def answer(**kw) -> AskResponse:
    base = {
        "status": "ok", "thread_id": "t1", "question": "q", "answer": "Revenue was $10 in *total*.",
        "sql": "SELECT 1", "columns": ["state", "revenue"], "rows": [["SP", 7.5], ["RJ", 2.5]],
        "chart": {"kind": "table"}, "number_check": "passed", "tables": ["orders"],
    }  # fmt: skip
    return AskResponse(**{**base, **kw})


ASK_BACK = answer(
    status="needs_clarification", answer="Customers or sellers?", sql=None, columns=[], rows=[],
    chart=None, clarification={"question": "Customers or sellers?", "options": ["Buyer", "Seller"]},
)  # fmt: skip


class FakeApi:
    """Returns scripted replies and records what the app asked."""

    replies: ClassVar[list] = []
    calls: ClassVar[list] = []

    def __init__(self, base_url: str) -> None:
        pass

    def _reply(self, *call):
        self.calls.append(call)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def ask(self, question, thread_id=None):
        return self._reply("ask", question, thread_id)

    def clarify(self, thread_id, text):
        return self._reply("clarify", thread_id, text)


@pytest.fixture
def api(monkeypatch):
    st.cache_resource.clear()
    FakeApi.replies, FakeApi.calls = [], []
    monkeypatch.setattr(client_module, "ApiClient", FakeApi)
    monkeypatch.setenv("ANALYST_API_URL", "http://api")  # don't start a real one
    yield FakeApi
    st.cache_resource.clear()


def start() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    return app


def button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


def test_start_page_offers_examples(api) -> None:
    app = start()
    assert app.header[0].value == "What would you like to know?"
    assert button(app, "Monthly revenue in 2017") and api.calls == []


def test_question_shows_answer_data_and_sql(api) -> None:
    api.replies = [answer(caveats=["Only 2 states"])]
    app = start().chat_input[0].set_value("Revenue by state?").run()
    assert not app.exception and api.calls == [("ask", "Revenue by state?", None)]
    text = " ".join(m.value for m in app.markdown)
    assert r"Revenue was \$10 in \*total\*." in text  # shown as typed, not as Markdown or LaTeX
    assert app.dataframe[0].value["revenue"].tolist() == [7.5, 2.5]
    assert app.code[0].value == "SELECT 1" and app.warning[0].value == "Only 2 states"


def test_clarification_button_then_follow_up(api) -> None:
    api.replies = [ASK_BACK, answer(), answer()]
    app = start().chat_input[0].set_value("Revenue by state").run()
    app = button(app, "Seller").click().run()
    assert api.calls[-1] == ("clarify", "t1", "Seller")
    assert "Buyer" not in [b.label for b in app.button]  # answered: the options are gone
    app.chat_input[0].set_value("what about 2017?").run()
    assert api.calls[-1] == ("ask", "what about 2017?", "t1")


def test_example_button_and_new_conversation(api) -> None:
    api.replies = [answer(), answer()]
    app = button(start(), "Monthly revenue in 2017").click().run()
    assert api.calls == [("ask", "Monthly revenue in 2017", None)]
    app = button(app, "New conversation").click().run()
    assert app.header[0].value == "What would you like to know?"
    app.chat_input[0].set_value("Orders?").run()
    assert api.calls[-1] == ("ask", "Orders?", None)  # no link to the old conversation


def test_single_number_is_shown_as_a_number(api) -> None:
    kpi = {"kind": "kpi", "y": "n", "title": "Orders"}
    api.replies = [answer(columns=["n"], rows=[[99441]], chart=kpi)]
    app = start().chat_input[0].set_value("How many orders?").run()
    assert app.metric[0].label == "Orders" and app.metric[0].value == "99,441"


def test_errors_are_readable_and_expired_conversations_restart(api) -> None:
    api.replies = [answer(), ApiError("This conversation has expired.", expired=True), answer()]
    app = start().chat_input[0].set_value("one").run()
    app = app.chat_input[0].set_value("two").run()
    assert "expired" in app.error[0].value
    app = app.chat_input[0].set_value("three").run()
    assert not app.exception and api.calls[-1] == ("ask", "three", None)


def test_failed_question_shows_the_reason_and_last_sql(api) -> None:
    api.replies = [answer(status="error", answer="Sorry, I couldn't answer that.", rows=[])]
    app = start().chat_input[0].set_value("Delete everything").run()
    assert "Sorry" in app.error[0].value and app.code[0].value == "SELECT 1"


def test_example_after_other_questions_is_not_a_follow_up(api) -> None:
    api.replies = [answer(), ASK_BACK, answer()]
    app = start().chat_input[0].set_value("one").run()
    app = button(app, "Who are our best sellers?").click().run()
    assert api.calls[-1] == ("ask", "Who are our best sellers?", None)
    app = button(app, "Monthly revenue in 2017").click().run()  # ignores the pending question
    assert api.calls[-1] == ("ask", "Monthly revenue in 2017", None)


def test_startup_failure_hides_the_cause(monkeypatch) -> None:
    def broken():
        raise ValueError("secret detail")

    st.cache_resource.clear()
    monkeypatch.delenv("ANALYST_API_URL", raising=False)
    monkeypatch.setattr(embedded, "prepare", broken)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and "couldn't start" in app.error[0].value
    assert "secret detail" not in app.error[0].value and not app.chat_input
