# 0004: Repair loop, empty-result checks and clarification

**Status:** accepted (M2)

## Repair loop
- Any repairable failure is recorded in the attempt history, then sent to a repair
  prompt: no SQL in the reply, guard rejection, SQLite error or timeout, or a suspicious
  empty result. The repair prompt shows every earlier attempt, its SQL and the exact
  error. There are at most **3 repair rounds per question**; an LLM outage is never
  retried.
- If an error says a table or column was missing, the repair prompt switches from the
  linked schema to the full schema (still without `geolocation` unless it was linked).

## Empty results
- "Looks empty" means no rows, **or a single row whose values are all NULL or 0**. The
  real run showed why: `SUM(price) WHERE category = 'Beauty'` returns `[(NULL,)]`, not
  zero rows.
- Every string literal compared with a column in a WHERE clause (`=`, `IN`, `LIKE`) is
  traced back to its real table through aliases, CTEs and subqueries, then probed with
  bound parameters. A value that is missing, or that only matches with different
  letter case, sends the query to repair with suggestions: case-insensitive matches,
  fuzzy matches (`difflib`) and substrings.
- If every value exists, the empty result is accepted as the answer.

## Clarification
- Ambiguities are **rules in `glossary.yaml`** (trigger words, the words that resolve
  them, a question and options), not an LLM call. That makes them free, deterministic
  and testable, and their precision and recall are measured in M4. If recall turns out
  low, an LLM detector can be added behind the same interface.
- One question is asked at a time, and the graph pauses with LangGraph `interrupt()`.
  The checkpointer keeps the state under a `thread_id`, and `Command(resume=answer)`
  continues it. An answer can be an option number, an option label or free text. The
  clarification is appended to the question, and schema linking runs again, so the
  chosen entity's tables are included.
- A resolved ambiguity is never asked again in the same run, even if a free-text answer
  didn't contain any resolving word.
- The `location` term adds a definition but no table. Customers or sellers come from
  the entity's own term or from the clarification. In the real run, always adding
  `customers` led to a query that timed out.
