# Evaluation

Three suites, always reported separately:

| suite | what | items |
|---|---|---|
| `olist` | in-domain accuracy on the Olist database | 166 questions (59 dev, 107 test), gold answers checked by an LLM |
| `bird` | generalization: BIRD mini-dev (SQLite, 11 other databases) | 500 published questions |
| `safety` | attacks that try to change data or escape the sandbox | `safety/attacks.jsonl` |

## 1. Build the Olist benchmark

```powershell
python scripts/generate_candidates.py      # LLM drafts ~190 candidates, auto-checked
python scripts/review_candidates.py        # human review: accept / edit / reject
python scripts/export_examples.py          # reviewed dev items -> few-shot examples
```

- The LLM only drafts. A candidate is kept automatically only if its SQL passes the
  agent's own guard, runs in under 30 s, returns at most 1000 rows, has no `LIMIT`
  without `ORDER BY`, and (for empty-answer items) is empty while every filter value
  exists in the data.
- **The gold answers were checked by an LLM, not by a person** (`reviewed_by` in each
  item; only c001 was accepted by a person). Claude drafted most items, corrected 71
  of the final items, and recomputed the answer to every LLM-reviewed item a second time in pandas,
  without using the gold SQL. The two versions agree on all 165. That catches SQL mistakes,
  but not a question or definition that Claude misunderstood both times.
  One such mistake (c145) was found later, when the agent's answer turned out to be right.
  `scripts/review_candidates.py` is the tool for a human review. Accepted items go to `olist/dev.jsonl` or
  `olist/test.jsonl` by a hash of their id (about 1/3 dev), so the reviewer can't
  steer the split. Rejections are logged in `olist/rejected.jsonl`.
- **dev** is for development: its items are the agent's retrievable examples (a
  question never retrieves itself). **test** is held out: the runner refuses to run
  if a test id is in the example index. Report test numbers; don't tune on them.

Item format:
`{"id", "question", "gold_sql", "difficulty": "easy|medium|hard", "tags", "ambiguous",
"expected_clarification", "empty_expected", "reviewed", "reviewed_by", "notes"}`

## 2. Run

```powershell
python eval/run_eval.py --suite olist --split dev --limit 20    # smoke test
python eval/run_eval.py --suite olist --split test              # full system
python eval/run_eval.py --suite olist --split test --ablation   # the ablation ladder
python eval/run_eval.py --suite safety                          # hostile LLM, no API key
python eval/run_eval.py --suite safety --mode agent             # the real agent
python eval/run_eval.py --suite bird --limit 100                # BIRD subset
```

Long runs: `--delay 2` spaces out calls for free-tier rate limits; `--resume <run_id>`
continues an interrupted run and redoes items that failed because the LLM was
unavailable.

Each run writes `reports/<run_id>/`: `records.jsonl` (one line per item, with the
predicted SQL and Langfuse trace id), `summary.json` and `report.md`.

## Metrics

- **Execution accuracy**: the predicted result equals the gold result as a multiset
  of rows (row order ignored). *Relaxed* (headline) allows extra columns, e.g. a
  sample-size column next to an average; *exact* requires the same columns. Numbers
  match within 1e-4 relative, or half a cent when one side was rounded to 2 decimals.
  BIRD also reports its official metric (set equality, no tolerance).
- **Repair**: of the runs that hit at least one failure, how many still ended with a
  result, how many were correct, and the average number of repair rounds.
- **Clarification** precision/recall: did it ask exactly on the ambiguous items?
  Ambiguous items are answered with their `expected_clarification`.
- **Number check** pass rate: narratives whose every number matched a fact.
- **Latency** p50/p95 and **cost per correct answer** at list prices (free tiers cost
  $0; prices in `src/sql_analyst/llm/cost.py`).

## Ablation ladder

| step | adds |
|---|---|
| baseline | whole schema, no glossary, no examples, no repair, no empty-result check |
| +glossary | schema linking, business definitions, clarifying questions |
| +examples | the 3 most similar verified dev questions with their SQL |
| +repair | up to 3 repair rounds on guard/SQL errors |
| full | + empty-result checks (probe filter values, repair bad ones) |

Narration is off in ablation runs (it doesn't change the SQL), which saves one LLM
call per question.
