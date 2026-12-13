"""Draft benchmark candidates with the LLM and keep the ones that pass automatic checks.

    python scripts/generate_candidates.py               # the full plan (~190 drafts)
    python scripts/generate_candidates.py --batches 1   # just the first batch (try it)

Writes eval/olist/candidates.jsonl (appending; ids continue from the last one) and
records finished drafts per batch in candidates.progress.json, so rerunning after a
rate limit or Ctrl+C continues where it stopped.
Nothing here is benchmark-ready: every candidate is reviewed by hand with
scripts/review_candidates.py before it enters dev or test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from sql_analyst.config import PROJECT_ROOT, get_settings
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.schema import introspect
from sql_analyst.evaluation.candidates import (
    PLAN,
    check_candidate,
    describe_ambiguities,
    normalize,
    parse_candidates,
    to_item,
)
from sql_analyst.evaluation.items import load_items, save_items
from sql_analyst.llm.client import LLMError, build_client
from sql_analyst.semantic.glossary import load_glossary

OUT = PROJECT_ROOT / "eval" / "olist" / "candidates.jsonl"
PROGRESS = OUT.with_suffix(".progress.json")
# Groq's free tier counts prompt (~2.3k tokens) + max_tokens against 8k tokens/minute,
# so a request must stay well under 8k or it is refused outright (413).
PER_CALL = 5
MAX_TOKENS = 4096
MAX_FAILURES_IN_A_ROW = 2

SYSTEM = """You write benchmark items for a text-to-SQL system over a SQLite copy of the
Olist Brazilian e-commerce dataset. Each item is a business question and the SQL that
answers it correctly.

Rules for the SQL:
- SQLite dialect. One SELECT (CTEs and window functions are fine). No semicolon.
- Follow the business definitions exactly (e.g. revenue, delivered order, late delivery).
- "Today" is the reference date given below; resolve "last quarter" etc. from it.
- Results must be deterministic: if you use LIMIT, ORDER BY enough columns to break ties.
- At most 1000 result rows. Return only the columns the question asks for, plus the
  grouping column(s). Round money to 2 decimals.
- Use English category names from product_category_name_translation where categories
  are shown.

Rules for the questions:
- Phrase them as a business user would, not in SQL terms; vary the wording.
- Each question must have one correct answer (except in the ambiguous batch).
- Difficulty: easy = one table or a simple join with one aggregate; medium = joins,
  grouping, date filters; hard = CTEs, window functions or several steps.

Reply with a ```json code block holding one JSON object per line:
{"question": ..., "sql": ..., "difficulty": "easy|medium|hard", "tags": [...],
 "ambiguous": false, "expected_clarification": null, "empty_expected": false,
 "notes": "why this SQL is right, in one sentence"}"""

USER = """## Schema
{schema}

## Business definitions
{definitions}

## Known ambiguities
{ambiguities}

## Reference date
Today is {reference_date}.

## Task
Write {count} items about: {topic}.
{guidance}
Mix difficulties (roughly a third each) unless told otherwise. Don't repeat these
existing questions:
{existing}"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, help="only the first N batches of the plan")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between LLM calls")
    args = parser.parse_args(argv)

    settings = get_settings()
    llm = build_client(settings)
    glossary = load_glossary(settings.glossary_path)
    conn = connect_readonly(settings.db_path)
    db_schema = introspect(conn)
    schema = db_schema.to_sqlglot()

    existing = load_items(OUT) if OUT.exists() else []
    seen = {normalize(i.question) for i in existing}
    next_id = 1 + max((int(i.id[1:]) for i in existing if i.id[1:].isdigit()), default=0)
    kept: list = []
    stats = {"drafted": 0, "kept": 0, "duplicate": 0}
    rejected: dict[str, int] = {}
    done: dict[str, int] = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}
    failures = 0

    plan = PLAN[: args.batches] if args.batches else PLAN
    for batch in plan:
        if done.get(batch.topic, 0) >= batch.count:
            print(f"[{batch.topic[:40]}] done earlier, skipping")
        while (remaining := batch.count - done.get(batch.topic, 0)) > 0:
            count = min(PER_CALL, remaining)
            recent = [i.question for i in (existing + kept)][-40:]
            user = USER.format(
                schema=db_schema.render(db_schema.table_names),
                definitions=glossary.render(glossary.terms),
                ambiguities=describe_ambiguities(glossary),
                reference_date=glossary.reference_date.isoformat(),
                count=count,
                topic=batch.topic,
                guidance=batch.guidance,
                existing="\n".join(f"- {q}" for q in recent) or "(none yet)",
            )
            print(f"[{batch.topic[:40]}] drafting {count}...", flush=True)
            try:
                resp = llm.complete(SYSTEM, user, temperature=0.7, max_tokens=MAX_TOKENS)
            except LLMError as exc:
                print(f"  LLM failed: {exc}", file=sys.stderr)
                failures += 1
                if failures >= MAX_FAILURES_IN_A_ROW:
                    print(
                        "\nStopping: the LLM providers keep failing (quota?). Progress "
                        "is saved; rerun the same command later to continue.",
                        file=sys.stderr,
                    )
                    break
                continue
            failures = 0
            done[batch.topic] = done.get(batch.topic, 0) + count
            for draft in parse_candidates(resp.text):
                stats["drafted"] += 1
                key = normalize(str(draft.get("question", "")))
                if key in seen:
                    stats["duplicate"] += 1
                    continue
                if batch.kind == "ambiguous":
                    draft["ambiguous"] = True
                if batch.kind == "empty":
                    draft["empty_expected"] = True
                verdict = check_candidate(conn, schema, draft)
                if not verdict.ok:
                    reason = verdict.reason.split(":")[0]
                    rejected[reason] = rejected.get(reason, 0) + 1
                    continue
                seen.add(key)
                kept.append(to_item(draft, f"c{next_id:03d}", verdict))
                next_id += 1
                stats["kept"] += 1
            save_items(existing + kept, OUT)  # save after every call: safe to interrupt
            PROGRESS.write_text(json.dumps(done, indent=1), encoding="utf-8")
            time.sleep(args.delay)
        if failures >= MAX_FAILURES_IN_A_ROW:
            break
    conn.close()

    print(f"\nDrafted {stats['drafted']}, kept {stats['kept']}, duplicates {stats['duplicate']}.")
    for reason, n in sorted(rejected.items(), key=lambda kv: -kv[1]):
        print(f"  rejected ({reason}): {n}")
    print(f"Candidates: {OUT}  ->  next: python scripts/review_candidates.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
