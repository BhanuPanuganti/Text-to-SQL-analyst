# Olist test results and failure analysis

Run on 2026-12-13.

Model: `openai/gpt-oss-120b` on Groq. Agent: commit `bbc349c`. 107 held-out test questions.
"Correct" means relaxed execution accuracy: the gold columns are all there with the right values,
and extra columns are allowed.

## Results

| setup | correct of 107 | accuracy | easy (22) | medium (56) | hard (29) | clear | ambiguous | empty result |
|---|---|---|---|---|---|---|---|---|
| baseline (whole schema, no glossary or examples) | 48 | 44.9% | 13 | 30 | 5 | 37/84 | 1/13 | 10/10 |
| + glossary (definitions, schema linking, clarifying questions) | 96 | 89.7% | 21 | 52 | 23 | 73/84 | 13/13 | 10/10 |
| full system (+ examples, repair, empty-result checks) | 97 | **90.7%** | 22 | 52 | 23 | 75/84 | 12/13 | 10/10 |

- **The glossary does most of the work** (48 to 96): it fixed 52 questions and broke
  4. Part of that gain is that the baseline cannot know our definitions: "revenue excludes freight" is a house rule, not a SQL skill.
- **Examples, repair and empty-result checks made no measurable difference (96 to 97).** They fixed
  7 questions and broke 6, which is what chance alone would give (McNemar p = 1.0).
- **Repair was used once** in the full run (c069). `+ examples` and `+ repair` were not run
  separately: without repair the full run would have had at most one fewer correct answer.

The full system asked for clarification on all 13 ambiguous questions and on no others. All 10
empty-result questions passed, but that is a weak check: a wrong query that returns nothing also passes.

With 107 questions, the 95% interval for the full system is roughly 84-95%.

## Why the full system failed (10)

| cause | questions | what happened |
|---|---|---|
| Window cut off too early | c003, c087, c131 | Filtered to the asked period before `LAG` or the moving average, so the first months had nothing to compare with |
| Delivered orders only | c062, c108 | Added `order_status = 'delivered'` where the glossary says to count every status |
| Dropped missing rows | c135 | Inner join between years lost sellers with no 2017 revenue, including the largest increase |
| Rounded too early | c141 | Rounded both averages before subtracting; off by 0.01 |
| Date counting (debatable) | c085 | Counted hours (11.18 days); gold counts whole dates (11.88) |
| Benchmark at fault | c014, c158 | c014: gold has -12.43 for a "decline percentage", the agent said 12.43. c158: the agent put both years in one row, gold has two rows |

Counting c014 and c158 as correct would give 99/107 (92.5%). The headline stays 90.7%: only the
misses were re-examined, so corrections can only push the score up.

## Why + glossary failed (11)

| cause | questions |
|---|---|
| Window cut off too early | c003, c087, c129 |
| Delivered orders only | c062, c090 |
| Bucketed by delivery date, not purchase date | c027 |
| Extra rows (top 10 for "which city"; 2016 included) | c063, c130 |
| Same-day repeat orders not counted | c132 |
| Date counting (debatable) | c085 |
| Invalid SQL (`or` used as a table alias); repair is off in this setup | c119 |

## Why the baseline failed (59)

Each question is listed once, under its main cause.

| cause | n | questions |
|---|---|---|
| Revenue definition: used payments or price + freight, often for every status | 17 | c003, c007, c011, c013, c014, c017, c018, c044, c049, c061, c069, c128, c130, c131, c133, c135, c138 |
| Customer identity: counted `customer_id`, which is new for every order | 8 | c032, c034, c035, c051, c052, c132, c136, c143 |
| Bucketed by delivery date, not purchase date | 8 | c004, c021, c023, c024, c041, c064, c080, c087 |
| Guessed instead of asking about an ambiguous question | 12 | c150, c151, c154, c155, c156, c158, c159, c161, c162, c164, c165, c166 |
| Averaged once per item instead of once per order | 5 | c029, c071, c092, c118, c125 |
| Late = timestamp comparison, so same-day deliveries count as late | 4 | c010, c078, c079, c091 |
| Output form: Portuguese or merged category names, quarter split in two columns | 3 | c002, c027, c141 |
| Window cut off too early | 1 | c129 |
| Date counting (debatable) | 1 | c085 |

Several of these are plausible but wrong numbers with no error shown. For example, the baseline says
0% of customers are repeat customers (the answer is 3.12%), because `customer_id` never repeats.

## What this suggests

1. **Cutting off earlier months is the largest remaining problem**, and it appears in every setup. A
   glossary rule ("compute the comparison first, then filter the period") is the obvious next step.
   It has to be developed and measured on new questions, not on this test set.
2. **"Delivered only" is applied too widely**, although a rule covers it.
3. Definitions beat examples here. This benchmark is full of business definitions, so that may not
   carry over to other databases.

## How far to trust this

- An LLM drafted most questions, and an LLM checked the gold answers (see `README.md`). The same LLM
  wrote most of the glossary. Real users' questions may score lower.
- Only misses were re-examined. A wrong answer that happens to match would not have been noticed.
- For 5 questions the written explanation failed the number check twice and was replaced by the
  facts template.

## How the runs were made

- Full run: `olist-test-20261213-091549`, in several parts on one day.
- Baseline: `olist-test-20261213-110615`. + glossary: `olist-test-20261213-111838`. Written
  explanations were off in both, which does not affect the SQL.
- All three used the same model, agent version and settings. The calls were made with API keys from
  more than one Groq account.
- `c014` and `c158` are left as they are in the benchmark, so the published score matches the files.

## Changes since this run

These scores are for the version tagged `m4`. Since then, questions that combine items, payments or
reviews get an extra rule (it applies to 4 of the 107 test questions), and broad questions get every
definition (none of the 107). The test was not repeated. The changes were developed on new questions,
not on the test set: on 6 that combine these tables, checked with pandas, 4 were right before and 5
after. That is too few to claim an improvement.
