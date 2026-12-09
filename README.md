# querywise

An AI data analyst for the Olist Brazilian e-commerce database (SQLite). Ask a business
question in plain English and get a short narrative, a chart, the SQL and the data.

> Status: **M2**: the agent repairs failed SQL, checks empty results and asks clarifying
> questions. Insights, charts, evaluation, API/UI and deployment come later.

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Download the Olist dataset from Kaggle ("Brazilian E-Commerce Public Dataset by Olist")
and put the 9 CSVs in `data/raw/`. Then build the database:

```powershell
python scripts/build_db.py
```

This writes `data/olist.db`, prints row counts (warning on any mismatch with the public
release) and a monthly order profile used to pick the glossary's reference date.

## Ask a question

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and/or `GROQ_API_KEY`. Then:

```powershell
querywise "Top 5 product categories by revenue"
querywise -v "Average review score by seller state"   # also shows tables, terms, tokens
querywise                                              # interactive mode
```

How it works:

```
link schema -> clarify? (ambiguous: ask, e.g. "customer or seller state?")
            -> generate SQL -> guard -> execute -> check result -> respond
                                 \________\__________\--> repair (max 3 rounds)
```

- **Link schema**: glossary terms and foreign keys pick the tables. Only those are sent
  to the LLM, with the matching business definitions.
- **Guard and execute**: see the safety model below.
- **Repair**: guard rejections, SQLite errors, timeouts and bad filter values go back to
  the LLM with the full attempt history.
- **Check result**: an empty result, or an aggregate that comes back empty or zero, is
  checked against the real filter values. A missing value such as `'Beauty'` instead
  of `'health_beauty'` is repaired. Otherwise "no matching records" is a valid answer.

Business definitions and clarification rules live in
[`src/querywise/semantic/glossary.yaml`](src/querywise/semantic/glossary.yaml).

## Tests and lint

```powershell
pytest
ruff check .
ruff format --check .
```

Tests use a small synthetic dataset with the real CSV layout, so they don't need the
Kaggle download.

## Safety model

LLM-written SQL passes two independent layers:

1. **SQL guard** (`src/querywise/sql/guard.py`) parses the query into a syntax tree with
   SQLGlot. It allows exactly one SELECT (CTEs and set operations are fine) and rejects
   write, DDL and admin nodes anywhere in the tree. It also blocks dangerous functions,
   checks every table and column against the schema and enforces a row limit.
2. **Read-only database connection** (`src/querywise/db/connection.py`): `mode=ro` plus
   `PRAGMA query_only=ON`, with a wall-clock timeout in the executor.

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).
