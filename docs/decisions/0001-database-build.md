# 0001: How the Olist CSVs become `olist.db`

**Status:** accepted (M0)

## Decisions

- **One table spec drives everything.** `db/build.py::TABLES` defines the columns, types,
  keys, indexes and expected row counts. The DDL, the type conversion and the guard's
  test schema are all derived from it, and a test checks that the built database's
  introspected schema equals the spec.
- **Timestamps** are stored as ISO-8601 text (`YYYY-MM-DD HH:MM:SS`) with the declared
  type `TIMESTAMP`. SQLite has no datetime type. ISO text sorts correctly and works with
  `date()`, `strftime()` and `julianday()`, and the declared type tells the LLM what the
  column holds. The `NUMERIC` affinity that `TIMESTAMP` implies never coerces these
  strings, because they aren't valid numbers.
- **Zip-code prefixes are TEXT**, so leading zeros survive (`01046`).
- **Renamed source typos**: `product_name_lenght` becomes `product_name_length`, and
  `product_description_lenght` becomes `product_description_length`. The original
  spelling would keep tripping up the LLM.
- **Empty CSV cells become NULL**, not `''`. The CSVs are read as text first, with
  pandas' default NA strings turned off, and then converted column by column. A value
  that doesn't parse fails the build instead of being dropped.
- **Foreign keys are declared but not enforced.** They document join paths for schema
  linking. The data is not fully consistent: some product categories have no
  translation, and `review_id` repeats. So `order_reviews` and `geolocation` have no
  primary key.
- **Indexes** are on join keys and common filters (purchase timestamp, status,
  category, state). The build runs `ANALYZE` so the query planner has statistics.
- **Atomic build**: the build writes to `olist.db.tmp` and swaps it in only on success.
