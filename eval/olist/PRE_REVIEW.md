# Pre-review of the 181 candidates

> **Applied 2026-12-12**, with the project owner's approval: the order-status rule is in
> `glossary.yaml`, group A is in `rejected.jsonl`, and group B is corrected in
> `candidates.jsonl` (each note says what changed). The owner then asked
> Claude to review the remaining items too, so there was no full human review. That review settled
> groups C and E, corrected 43 items and rejected c096. This file is kept as a record; see
> `eval/README.md` for how the answers were checked.

Written by Claude to speed up the hand review. It is advice, not a review: nothing was
accepted, rejected or edited at that point. Claude also drafted c047-c181, so it can share blind spots
with them. c001-c046 came from the agent's own LLM providers.

| group | items | what to do |
|---|---|---|
| A. Suggest rejecting | 14 | `r` |
| B. Fix before accepting | 33 | correct, then `a` |
| C. Your judgement | 2 | decide |
| D. No problem found | 132 | quick check, then `a` (c001 is already accepted) |

Rejecting group A leaves 167: 39 easy / 85 medium / 43 hard, with all 20 ambiguous and
15 empty items kept.

## One decision first: order status

The glossary says revenue uses delivered orders, but says nothing about other counts. 32
items count **all** statuses and 7 count **delivered only** without saying so. The agent
can't know which is wanted, so it would be marked wrong at random.

Suggested rule for `glossary.yaml`: *"Counts of orders, customers, items, payments and
reviews include every order status unless the question says delivered."* The 32 items then
stand as they are, and the 7 others get the word "delivered" in the question (group B).

## A. Suggest rejecting

| id | why |
|---|---|
| c036 | Wrong and arbitrary. It ignores cities with no repeat customers in the first half; 27 cities tie at +1, so "top 5" has no single answer. |
| c038 | "For each city" but the SQL stops at 100 of 798 cities. |
| c037 | "Q3" holds only July and August in practice, so churn is close to 100% everywhere. |
| c033 | Says "each state" without customer or seller: the agent would rightly ask. c096 covers it. |
| c009, c020 | Contained in c003. |
| c019 | Contained in c013. |
| c039 | Same as c042, one month earlier. |
| c040 | Top 3 of the same list as c043 (top 5). |
| c134 | c001 plus a rank. |
| c137 | Late rate per customer state again (c096). |
| c050, c068, c073 | Same SQL, or nearly, as the ambiguous items c153, c152 and c148. Keep the ambiguous ones. |

Several of these pairs sit on both sides of the dev/test split. Dev items become the
agent's examples, so a near-copy in dev can hand it a test answer. One such pair remains
after these rejections: c096 (dev) and the ambiguous c151 (test).

## B. Fix before accepting

**The answer is wrong or contestable**

| id | problem | fix |
|---|---|---|
| c029 | Joins reviews to items, so an order with 3 items counts 3 times. Answers diapers_and_hygiene (3.47); counting each order once gives office_furniture (3.64). | Average per order first; say "delivered orders". |
| c003 | January 2018 growth is empty, but December 2017 exists: it should be +27.36%. | Compute over all months, then keep 2018. |
| c129 | Same issue: January 2017 is empty, though December 2016 has 1 order (change +799). | Ask for "February to December 2017". |
| c087 | Same: January 2017 change is empty. | Ask for the change from February on. |
| c139 | Compares December 2016 with October 2016 (no orders in November) and includes the cut-off months September and October 2018. | Limit to January 2017 - August 2018. |
| c175 | "What revenue did..." A normal SUM returns one row with NULL, not an empty result. | "Which sellers in AC had delivered orders in 2016?" |
| c177 | "Approved orders" can mean approved at some point (3,793 voucher orders) instead of status approved (0). | "Which orders with status approved..." |
| c138, c141 | Two categories with no English translation are merged with "no category" (28 vs 29 rows, 72 vs 74 rows). | Fall back to the Portuguese name. |
| c002, c008 | "Delivered in the quarter" reads as the delivery date, but the SQL uses the purchase date (c008: 19,646 vs 21,790). | "Delivered orders **placed** in..." |
| c046 | "Last quarter of 2018 (April-June 2018)" contradicts itself. | "the last quarter (April-June 2018)" |
| c122 | 7.5 days is in neither "0-7" nor "8-14". | "up to 7, over 7 to 14, over 14 to 30, over 30 days" |

**Delivered only, but the question doesn't say so:** c016, c023, c027, c028, c030, c041
(and c029). Add "delivered".

**Percent or fraction?** The gold is a percentage, but the question says "rate", "share" or
"proportion", so a correct 0.068 would be marked wrong against 6.8. Say "percentage" in:
c010, c015, c016, c026, c080, c087, c092, c096, c105, c109, c140, c145, c151.

**Gold returns columns nobody asked for.** The scorer needs every gold column in the
agent's answer, so a correct answer without them fails. Drop the extras in: c003, c010 (the
same rate twice), c015, c016, c026, c029, c044, c127, c129, c138, c139, c143.

## C. Your judgement

| id | question to settle |
|---|---|
| c034 | "Last 90 days" spans 91 calendar days because both ends count (SP: 8,610 vs 8,548). Keep it if you read the glossary as "reference date minus 90 days". |
| c123 | Averages all reviews; the glossary prefers averaging per order first. 547 orders have several reviews, and it changes some states slightly. |

## E. Found while applying the fixes (not changed)

The gold result contains group labels that the question doesn't name, so a correct answer
with other labels ("Late" or "1" instead of "late") fails. Use `q` and paste:

| id | new question |
|---|---|
| c035 | For each customer state, what percentage of revenue comes from repeat customers and what percentage from one-time customers? Label the groups 'repeat' and 'first_time'. |
| c076 | What is the average delivery time in days for orders from sellers in SP compared with sellers in other states? Label the groups 'SP' and 'other'. |
| c091 | What is the average delivery time in days for late orders versus on-time orders? Label the groups 'late' and 'on time'. |
| c116 | What is the average review score for late deliveries compared with on-time deliveries? Label the groups 'late' and 'on time'. |

## D. No problem found

Everything else. Still check that the question has one clear meaning and the SQL matches
it. Claude saw each result but can't confirm the business meaning for you.
