"""Run the API in a background thread of the web app.

Free hosts such as Streamlit Community Cloud run one program, not two. The app still talks
to the API over HTTP, so nothing else differs from running them separately.
"""

from __future__ import annotations

import threading
import time

import uvicorn

from sql_analyst.agent.graph import create_deps
from sql_analyst.agent.state import AgentDeps
from sql_analyst.api.main import create_app
from sql_analyst.config import get_settings
from sql_analyst.db.download import ensure_database


def prepare() -> AgentDeps:
    """Everything the agent needs, building the database first if there is none."""
    settings = get_settings()
    ensure_database(settings.db_path)
    return create_deps(settings)


def start_api(deps: AgentDeps, timeout_s: float = 120) -> str:
    """Serve the API on a free local port and return its URL once it is ready."""
    config = uvicorn.Config(create_app(lambda: deps), host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="analyst-api", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout_s
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            server.should_exit = True
            raise RuntimeError("The API didn't start.")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}"
