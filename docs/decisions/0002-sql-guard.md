# 0002: The SQL guard regenerates SQL from the validated tree

**Status:** accepted (M0)

The guard returns `tree.sql(dialect="sqlite")` rather than the LLM's original text. The
statement that runs is then exactly the tree that was validated, and no text-level trick
can make the executed SQL differ from the checked SQL. A test runs every valid test
query both ways against SQLite and checks that the results match.

Other guard choices:

- **It fails closed.** Any unexpected exception during validation is a rejection.
- **Unknown tables are checked explicitly.** SQLGlot's `qualify` does not reject them.
- **`LIMIT` is capped too.** A literal `LIMIT` above the maximum, or SQLite's
  `LIMIT -1` ("no limit"), is lowered to the maximum. Inner subquery limits are left
  alone.
- **Table-valued functions** (`pragma_table_info(...)`, `json_each(...)`) and schema
  prefixes (`main.orders`) are rejected. Olist doesn't need them, and they widen the
  attack surface.
- **Ambiguous unqualified columns are rejected** with a message that names the tables,
  since SQLite would reject them anyway.
