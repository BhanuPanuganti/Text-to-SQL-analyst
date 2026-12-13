# Text-to-SQL Analyst

An AI data analyst for the Olist Brazilian e-commerce database (SQLite). Ask a business
question in plain English and get a short narrative, a chart, the SQL and the data.

**[Try the live demo](https://text-to-sql-analyst-d4i5ebpib5mrdu5rulxqzn.streamlit.app/)**
(free hosting: if it's asleep, wake it and give it a minute or two)

![Asking a question, answering the clarifying question, reading the SQL and asking a follow-up](docs/images/demo.gif)

- **Asks when a question is ambiguous** instead of guessing ("customer or seller state?").
- **Checks its own numbers**: every figure in the text must come from the query result.
- **Can't change the data**: a SQL guard and a read-only connection, tested with 34 attacks.
- **Measured**: 90.7% of 107 held-out questions correct, with
  [every failure explained](eval/RESULTS.md) and [the limits stated](#evaluation-and-tracing).

How it fits together: [`docs/architecture.md`](docs/architecture.md).

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,embeddings]"   # embeddings: PyTorch, for similar-example lookup
```

Download the Olist data from Kaggle (no account needed) and build the database:

```powershell
python scripts/build_db.py --download
```

This writes `data/olist.db`, prints row counts (warning on any mismatch with the public
release) and a monthly order profile used to pick the glossary's reference date.

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and/or `GROQ_API_KEY`.

## Run the web app

```powershell
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501 and runs the API inside itself. To run the API on its own,
start it with `uvicorn sql_analyst.api.main:app --port 8000` (interactive docs at
http://localhost:8000/docs) and set `ANALYST_API_URL=http://127.0.0.1:8000` for the app.

Putting it online for free: [`docs/deploy.md`](docs/deploy.md). Or use Docker, at
http://localhost:7860 (build the database first):

```powershell
docker build -t sql-analyst .
docker run --rm -p 7860:7860 --env-file .env sql-analyst
```

## Use the command line

```powershell
sql-analyst "Top 5 product categories by revenue"
sql-analyst -v "Average review score by seller state"   # also shows tables, terms, tokens
sql-analyst --chart chart.html "Monthly orders in 2017"  # also save the chart
sql-analyst                                            # interactive mode, with follow-ups
```

In interactive mode, questions form one conversation: ask "Revenue by month in 2018",
then "what about 2017?". Type `/new` to start a fresh conversation.

How it works:

```
follow-up? -> link schema -> clarify? (ambiguous: ask, e.g. "customer or seller state?")
  -> generate SQL -> guard -> execute -> check result -> analyze -> narrate -> verify numbers
                       \________\__________\--> repair (max 3)     (retry once) <-/   |
                                                                       chart -> respond
```

- **Follow-up**: in a conversation, a message that looks like a follow-up ("only SP?",
  "what about 2017?") is rewritten by the LLM into a standalone question, using the
  previous turns' questions, SQL and first rows. The CLI shows the rewritten question.

- **Link schema**: glossary terms and foreign keys pick the tables. Only those are sent
  to the LLM, with the matching business definitions.
- **Guard and execute**: see the safety model below.
- **Repair**: guard rejections, SQLite errors, timeouts and bad filter values go back to
  the LLM with the full attempt history.
- **Check result**: an empty result, or an aggregate that comes back empty or zero, is
  checked against the real filter values. A missing value such as `'Beauty'` instead
  of `'health_beauty'` is repaired. Otherwise "no matching records" is a valid answer.
- **Analyze**: pandas computes the facts: totals, shares, top/bottom, trends, peaks,
  outliers, plus caveats such as small groups behind an average, an incomplete last
  month, a top-N limit or a truncated result.
- **Narrate and verify numbers**: the LLM words the facts in 2 to 4 sentences. Every
  number in its text must match a computed fact at the precision written ("about 26%"
  matches 25.9%). If one doesn't, the narrator retries once with feedback. If it fails
  again, or the LLM is unavailable, the answer falls back to the facts themselves.
- **Chart**: picked by rules, not by the LLM: one number gives a stat, not a chart; time
  gives a line; categories give ranked horizontal bars; two measures give a scatter;
  anything else stays a table. Charts use [Plotly](https://plotly.com/python/), so they
  are interactive in the app.

Business definitions and clarification rules live in
[`src/sql_analyst/semantic/glossary.yaml`](src/sql_analyst/semantic/glossary.yaml).

## Tests and lint

```powershell
pytest
ruff check .
ruff format --check .
```

Tests use a small synthetic dataset with the real CSV layout, so they don't need the
Kaggle download.

## Safety model

LLM-written SQL passes these layers:

1. **SQL guard** (`src/sql_analyst/sql/guard.py`) parses the query into a syntax tree with
   SQLGlot. It allows exactly one SELECT (CTEs and set operations are fine) and rejects
   write, DDL and admin nodes anywhere in the tree. It also blocks dangerous functions,
   checks every table and column against the schema and enforces a row limit.
2. **Read-only database connection** (`src/sql_analyst/db/connection.py`): `mode=ro` plus
   `PRAGMA query_only=ON`, with a wall-clock timeout in the executor.
3. **Function rules**: file/extension functions and `randomblob`/`zeroblob` are blocked,
   and `printf`/`format` need a literal format with small widths (both bombs were found
   by the safety suite; see ADR 0006).

The safety suite (`python eval/run_eval.py --suite safety`) runs 34 attacks against a
copy of the database, including prompt injection planted in review text.

## Evaluation and tracing

Accuracy on 107 held-out questions about the Olist data (`openai/gpt-oss-120b` on Groq). An answer
is correct when its result matches the gold result; extra columns are allowed.

| setup | correct | accuracy |
|---|---|---|
| baseline: whole schema, no glossary or examples | 48 / 107 | 44.9% |
| + business glossary, schema linking, clarifying questions | 96 / 107 | 89.7% |
| full system: + examples, repair, empty-result checks | 97 / 107 | **90.7%** |

The glossary brings almost all of the gain; the last step's one extra answer is within noise. The
questions were mostly drafted by an LLM, and the gold answers were checked by an LLM, not by a
person. With 107 questions the 95% interval is about 84-95%. Every failure, grouped by cause, is in
[`eval/RESULTS.md`](eval/RESULTS.md).

These scores are for the version tagged `m4`; the test was not repeated after later fixes. The test
has specific questions only. Broad ones ("How did the business perform in 2017?") are less reliable:
[an example of what goes wrong](docs/decisions/0007-api-app-docker.md#known-limits).

How to run it is in [`eval/README.md`](eval/README.md). In short:

```powershell
python eval/run_eval.py --suite olist --split test             # accuracy, latency, cost
python eval/run_eval.py --suite olist --split test --ablation  # what each part adds
python eval/run_eval.py --suite safety                         # 0 executed is the target
python eval/run_eval.py --suite bird --limit 100               # other databases
```

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (free account at
cloud.langfuse.com) to see every question as a trace: one span per agent step and one
generation per LLM call, with tokens and cost. `sql-analyst -v` prints the trace id.

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## Data and licence

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licensed CC BY-NC-SA 4.0: credit Olist, no commercial use, share changes under the same licence.
The data isn't in this repository; the build script downloads it.
