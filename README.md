# querywise

An AI data analyst for the Olist Brazilian e-commerce database (SQLite). Ask a business
question in plain English and get a short narrative, a chart, the SQL and the data.

> Status: **M4**: answers come with a narrative grounded in computed facts, a chart and
> caveats; follow-ups work; every run is traced (Langfuse) with token cost; there is an
> evaluation harness (Olist benchmark, BIRD mini-dev, safety suite, ablations) and CI.
> API/UI and deployment come in M5.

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
querywise --chart chart.html "Monthly orders in 2017"  # also save the chart
querywise                                              # interactive mode, with follow-ups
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
  are interactive in a browser and in Streamlit later.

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

How to run it is in [`eval/README.md`](eval/README.md). In short:

```powershell
python eval/run_eval.py --suite olist --split test             # accuracy, latency, cost
python eval/run_eval.py --suite olist --split test --ablation  # what each part adds
python eval/run_eval.py --suite safety                         # 0 executed is the target
python eval/run_eval.py --suite bird --limit 100               # other databases
```

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (free account at
cloud.langfuse.com) to see every question as a trace: one span per agent step and one
generation per LLM call, with tokens and cost. `querywise -v` prints the trace id.

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).
