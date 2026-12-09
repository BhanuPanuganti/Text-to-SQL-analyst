# 0005: Insights, narration, number check, charts and follow-ups

Status: accepted (M3)

## Context

An answer should explain the result, not just show rows. LLMs are good at wording and
bad at arithmetic: an LLM given raw rows will compute totals, shares and growth rates in
its head and sometimes get them wrong, with confidence.

## Decisions

1. **pandas computes, the LLM only words.** `analysis/insights.py` profiles the result
   (time column, category column, measures, count column) and emits facts: totals,
   shares (only for additive, non-negative measures), top/bottom, every group when there
   are at most 10, first/last, change, peak, low, trend, biggest moves, IQR outliers.
   Averages get a weighted mean and a low-sample caveat (n < 30). The narrator sees
   only these facts.
2. **Every number in the prose is checked** (`analysis/number_check.py`). A number
   matches a fact if it is equal to it at the precision written: "about 756k" matches
   755,724.50, but "25%" does not match 25.9%. Signs are ignored ("a drop of 1,871"),
   and dates, ranks 1–10 and numbers in the question are allowed. If any number fails,
   the narrator retries once with the bad numbers listed. If it fails again, the answer
   is a template built from the facts. A rejected narrative is never shown.
3. **Totals must say what they cover.** If the SQL has its own LIMIT (detected in the
   SQLGlot tree, not the guard's row cap), totals and shares are worded "of the rows
   shown" and a caveat is added. The first real run said "health & beauty is 25% of
   total revenue" about a top-5 list, which is wrong. Found by hand, now fixed.
4. **Charts are chosen by rules, not by the LLM.** It is deterministic, testable and
   free. Forms follow common dataviz practice: a single number is a stat, not a one-bar
   chart; rankings are horizontal bars, largest first, in one hue; integer categories
   (review score 1–5) keep their natural order; at most 8 lines, in a fixed palette
   order; never a second y-axis; more than 75 categories gives a table. Plotly figures
   are returned as JSON, so the CLI, Streamlit and the API can all render them.
5. **Follow-ups are rewritten into a standalone question.** The checkpointer keeps a
   `history` of finished turns (question, SQL, columns, first 5 rows) per `thread_id`.
   A cheap regex/length gate decides whether the message looks like a follow-up. Only
   then does the LLM rewrite it, using the last 3 turns. Everything after works on a
   standalone question, so linking, clarification, the cache key (later) and evaluation
   stay simple.
6. **Per-turn state is reset explicitly.** State persists across turns in a thread, so a
   `start_turn` node clears per-turn keys. The list keys use a reducer that clears on
   `None`, because `operator.add` can't be emptied.

## Consequences

- One extra LLM call per answer (narration), plus one per follow-up and occasionally a
  retry. All are cheap (300–600 input tokens).
- The number check can reject correct derived numbers the facts don't state (e.g. a
  ratio the narrator computes itself). That is by design: we accept the fallback.
- The follow-up gate may miss long follow-ups that don't use referring words. It
  will be measured in M4 evaluation.
