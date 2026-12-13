# Architecture

```mermaid
flowchart LR
    U([Browser]) --> W[Streamlit app<br/>app/streamlit_app.py]
    W -- HTTP --> A[FastAPI<br/>/ask, /clarify, /health]
    A --> G[LangGraph agent]
    G --> L[LLM client<br/>Groq, then Gemini]
    G --> D[(SQLite<br/>read-only)]
    G -. traces .-> F[Langfuse, optional]
```

The web app holds no logic about data: it sends text to the API and draws what comes back. The
command line (`sql-analyst`) uses the same agent without the API.

## The agent

```mermaid
flowchart TD
    Q([question]) --> R[resolve follow-up]
    R --> S[link schema and glossary]
    S --> C{ambiguous?}
    C -- yes --> ASK[/ask the user/] --> S
    C -- no --> E[retrieve similar examples]
    E --> SQL[generate SQL]
    SQL --> GU{guard}
    GU -- ok --> X{execute}
    GU -- rejected --> FIX[repair, at most 3 times]
    X -- error --> FIX
    FIX --> GU
    X -- rows --> CH{check result}
    CH -- wrong filter value --> FIX
    CH -- ok --> AN[compute facts with pandas]
    AN --> N[LLM words the facts]
    N --> V{every number in the facts?}
    V -- no, first time --> N
    V -- yes, or use the facts as they are --> P[choose chart]
    P --> OUT([answer, chart, SQL, data])
```

An empty result whose filters are valid skips the analysis and is answered "no matching records".

## Where things live

| Folder (`src/sql_analyst/`) | Job |
|---|---|
| `agent/` | the graph, its nodes and prompts; nodes stay thin |
| `sql/` | guard, SQL extraction, probes for filter values |
| `db/` | build the database, read-only connection, executor |
| `semantic/` | business glossary, schema linking, follow-up detection |
| `retrieval/` | verified examples and the FAISS index |
| `analysis/` | facts, number check, chart rules |
| `llm/` | providers with fallback, cost |
| `evaluation/` | benchmark runner, comparison, metrics |
| `api/` | HTTP service, conversation limit, HTTP client |
