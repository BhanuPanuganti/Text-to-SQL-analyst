"""The web app: a chat with the analyst. It only talks to the API, never to the database.

    streamlit run app/streamlit_app.py

It starts the API itself, unless ``ANALYST_API_URL`` points to one that is already running.

Streamlit re-runs this whole file on every click, so anything that must survive a click
(the conversation) lives in ``st.session_state``.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Streamlit Community Cloud installs requirements.txt but not this project itself.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sql_analyst.api.client import ApiClient, ApiError
from sql_analyst.api.schemas import MAX_QUESTION_CHARS, AskResponse

log = logging.getLogger("sql_analyst.app")
REPO_URL = "https://github.com/BhanuPanuganti/Text-to-SQL-analyst"
DATA_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
EXAMPLES = [
    "Top 5 product categories by revenue in 2018",
    "Monthly revenue in 2017",
    "What percentage of delivered orders arrived late?",
    "Average review score by delivery time: up to 7 days, 8-14, 15-30, over 30",
    "Who are our best sellers?",
]
NUMBER_CHECK = {
    "passed": "Every number in the explanation was found in the query result.",
    "passed_after_retry": "The first explanation had a number that wasn't in the data, so it was "
    "rewritten. Every number now matches.",
    "fallback": "The written explanation didn't pass the number check, so the computed facts are "
    "shown instead.",
    "llm_unavailable": "The language model was unavailable for the explanation, so the computed "
    "facts are shown instead.",
}


def plain(text: str) -> str:
    """Escape Markdown: answers are text, and data in them must not become links or images."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>$~:])", r"\\\1", text)


def load_secrets() -> None:
    """Hosts keep keys in Streamlit's secrets; the rest of the code reads the environment."""
    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:
        return  # running locally, where .env is used
    for name, value in secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(name, value)


# One client for all visitors, and with it one API and one copy of the database.
@st.cache_resource(show_spinner="Getting the data ready. The first start takes about a minute...")
def get_client() -> ApiClient:
    load_secrets()
    url = os.getenv("ANALYST_API_URL")
    if not url:
        from sql_analyst.api.embedded import prepare, start_api

        url = start_api(prepare())
    return ApiClient(url)


def new_conversation() -> None:
    st.session_state.turns = []  # [(what the user typed, AskResponse | error text)]
    st.session_state.thread_id = None


def queue(text: str) -> None:
    """Button clicks go through the same path as typed questions."""
    st.session_state.queued = text


def queue_example(text: str) -> None:
    """Examples are complete questions, so they never count as a follow-up."""
    st.session_state.thread_id = None
    queue(text)


def waiting() -> AskResponse | None:
    """The last response, if the analyst is waiting for a clarification."""
    last = st.session_state.turns[-1][1] if st.session_state.turns else None
    if not isinstance(last, AskResponse) or last.status != "needs_clarification":
        return None
    return last if last.thread_id == st.session_state.thread_id else None


def scroll_to_last_question() -> None:
    """Show the new question at the top, so its answer reads from the start."""
    # The turn number makes each script different: Streamlit only runs a changed one.
    st.html(
        f"""<script>/* turn {len(st.session_state.turns)} */
        setTimeout(() => {{
            const messages = document.querySelectorAll('[data-testid="stChatMessage"]');
            const question = messages[messages.length - 2];
            if (!question) return;
            question.style.scrollMarginTop = "4rem";  // clear of the page header
            question.scrollIntoView({{block: "start"}});
        }}, 300);</script>""",
        unsafe_allow_javascript=True,
    )


def send(text: str) -> None:
    pending = waiting()
    client = get_client()
    try:
        if pending:
            resp = client.clarify(pending.thread_id, text)
        else:
            resp = client.ask(text, st.session_state.thread_id)
        st.session_state.thread_id = resp.thread_id
        st.session_state.turns.append((text, resp))
    except ApiError as exc:
        if exc.expired:
            st.session_state.thread_id = None
        st.session_state.turns.append((text, str(exc)))


def show_result(resp: AskResponse, key: int) -> None:
    df = pd.DataFrame(resp.rows, columns=resp.columns)
    if resp.figure:
        st.plotly_chart(go.Figure(resp.figure), theme=None, width="stretch", key=f"chart{key}")
    elif resp.chart and resp.chart["kind"] == "kpi":
        column = resp.chart["y"]
        st.metric(resp.chart["title"], f"{df[column].iloc[0]:,}")

    data, sql, details = st.tabs(["Data", "SQL", "How it was answered"])
    with data:
        if df.empty:
            st.write("No rows.")
        else:
            st.dataframe(df, width="stretch", hide_index=True)
            if resp.truncated:
                st.caption(f"Only the first {len(df):,} rows are shown.")
            st.download_button(
                "Download CSV",
                df.to_csv(index=False).encode("utf-8-sig"),  # the BOM makes Excel read accents
                file_name="result.csv",
                mime="text/csv",
                key=f"csv{key}",
            )
    with sql:
        st.code(resp.sql or "", language="sql", wrap_lines=True)
    with details:
        if resp.number_check in NUMBER_CHECK:
            st.write(NUMBER_CHECK[resp.number_check])
        st.write(f"Tables used: {plain(', '.join(resp.tables)) or 'none'}")
        if resp.glossary_terms:
            st.write(f"Business definitions used: {plain(', '.join(resp.glossary_terms))}")
        for n, attempt in enumerate(resp.failed_attempts, 1):
            st.write(f"Attempt {n} failed and was repaired: {plain(attempt.error[:300])}")
        tokens = sum((c.input_tokens or 0) + (c.output_tokens or 0) for c in resp.llm_calls)
        st.caption(
            f"{resp.elapsed_ms / 1000:.1f} s, {len(resp.llm_calls)} model calls, "
            f"{tokens:,} tokens, \\${resp.cost_usd:.5f} at list price"
        )


def show_answer(resp: AskResponse | str, key: int, is_last: bool) -> None:
    if isinstance(resp, str):
        st.error(plain(resp))
        return
    if resp.interpreted_question:
        st.caption(f"Understood as: {plain(resp.interpreted_question)}")
    if resp.status == "error":
        st.error(plain(resp.answer))
        st.write("I can only read the Olist data, not change it. Try asking in a different way.")
        if resp.sql:
            with st.expander("Last SQL tried"):
                st.code(resp.sql, language="sql", wrap_lines=True)
        return
    st.markdown(plain(resp.answer))
    if resp.clarification:
        if is_last:
            with st.container(horizontal=True):
                for option in resp.clarification.options:
                    st.button(option, key=f"opt{key}{option}", on_click=queue, args=(option,))
        return
    for caveat in resp.caveats:
        st.warning(plain(caveat[:1].upper() + caveat[1:]))
    show_result(resp, key)


def sidebar() -> None:
    with st.sidebar:
        st.title("Text-to-SQL Analyst")
        st.write(
            "Ask about 99,441 orders from Olist, a Brazilian online marketplace, 2016 to 2018."
        )
        st.button("New conversation", on_click=new_conversation, width="stretch")
        st.subheader("Try one of these")
        for example in EXAMPLES:
            st.button(
                example,
                key=f"ex{example}",
                on_click=queue_example,
                args=(example,),
                width="stretch",
            )
        st.divider()
        st.caption(
            "Answers are generated by AI and can be wrong. Check the SQL before relying on one. "
            "Don't enter personal information: questions are sent to an AI provider."
        )
        st.caption(
            f"[Code and test results]({REPO_URL}). Data: [Brazilian E-Commerce Public Dataset by "
            f"Olist]({DATA_URL}), CC BY-NC-SA 4.0."
        )


def main() -> None:
    st.set_page_config(page_title="Text-to-SQL Analyst", page_icon=":material/query_stats:")
    if "turns" not in st.session_state:
        new_conversation()
    sidebar()
    try:
        get_client()
    except Exception:
        log.exception("Startup failed")  # the cause is for the logs, not for visitors
        st.error("The analyst couldn't start. Please try again in a few minutes.")
        st.stop()

    hint = "Pick an option above, or type your answer" if waiting() else "Ask a question"
    # Placed at the bottom by hand: where Streamlit does it, the page also sticks to the end
    # of each answer, and the reader would have to scroll back up to its start.
    typed = st.bottom.container().chat_input(hint, max_chars=MAX_QUESTION_CHARS)
    text = typed or st.session_state.pop("queued", None)

    if not st.session_state.turns and not text:
        st.header("What would you like to know?")
        st.write(
            "Type a question in plain English. You get a short answer, a chart, the data and the "
            "SQL behind it. Then ask a follow-up, such as “what about 2017?”"
        )
    for i, (question, resp) in enumerate(st.session_state.turns):
        with st.chat_message("user"):
            st.markdown(plain(question))
        with st.chat_message("assistant"):
            show_answer(resp, i, is_last=i == len(st.session_state.turns) - 1 and not text)
    if text:
        with st.chat_message("user"):
            st.markdown(plain(text))
        with st.chat_message("assistant"), st.spinner("Working on it..."):
            send(text)
        st.rerun()
    if st.session_state.turns:
        scroll_to_last_question()


main()
