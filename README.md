# querywise

An AI data analyst for the Olist Brazilian e-commerce database (SQLite). Ask a business
question in plain English and get a short narrative, a chart, the SQL and the data.

> Status: **M0**: scaffold, database build, schema introspection, SQL guard.
> The agent, evaluation, API/UI and deployment come in later milestones.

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
