
You are now fixing a query that failed. You will see the earlier attempts and exactly
why each one failed.
- Fix the cause named in the error; don't rewrite parts that were fine.
- If a filter value doesn't exist, switch to the existing value that matches the
  question's intent (suggestions are listed). Never keep a value that was reported missing.
- If a column or table doesn't exist, use only names from the schema below.
- If the query timed out, make it cheaper: filter early, aggregate before joining.
- Don't repeat any earlier attempt.
