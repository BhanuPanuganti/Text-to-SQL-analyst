# 0003: LLM provider order, timeouts and retries

**Status:** accepted (M1)

## Context

On the first real run (2026-12-09), on the free tiers from a home connection:

| Provider / model | Time for "Reply with OK" | Time for a real SQL question |
|---|---|---|
| Groq `openai/gpt-oss-120b` | – | 1.2 s |
| Gemini `gemini-3.8-flash` | 24–27 s | hung (interrupted after minutes) |

Gemini's slowness is not reasoning: it used ~50 thinking tokens. The "hang" came from
having no request timeout plus the google-genai SDK's built-in retries, which back off
on rate-limit/server errors. Meanwhile our fallback never got a chance to run.

## Decision

- **Groq first, Gemini second** by default (`ANALYST_LLM_PROVIDERS=groq,gemini`).
- **30 s timeout per call** (`ANALYST_LLM_TIMEOUT_S`), and **SDK retries off**: a failing
  provider fails fast, and `FallbackClient` moves to the next one.
- Fallback errors are recorded on every response and shown by `sql-analyst -v`, so a
  silent failover is visible.

Re-measure in the M4 evaluation (latency p50/p95 per provider) before finalising.
