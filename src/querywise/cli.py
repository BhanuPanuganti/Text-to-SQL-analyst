"""Command-line interface.

querywise "Top 5 product categories by revenue last quarter"
querywise            # interactive: ask questions until an empty line / Ctrl+C
querywise -v "..."   # also show tables, glossary terms, repair attempts and LLM usage

If a question is ambiguous, the CLI shows the clarifying question with numbered options;
answer with a number, an option name, or your own words.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from querywise.agent.graph import AgentResponse, answer_clarification, ask, build_graph, create_deps
from querywise.config import get_settings
from querywise.llm.client import LLMError

PREVIEW_ROWS = 20


def render_clarification(resp: AgentResponse) -> str:
    assert resp.clarification is not None
    lines = [f"\n? {resp.clarification['question']}"]
    lines += [f"  {i}. {label}" for i, label in enumerate(resp.clarification["options"], 1)]
    return "\n".join(lines)


def render(resp: AgentResponse, verbose: bool = False) -> str:
    lines = [f"\n{resp.answer}"]
    if resp.sql:
        lines += ["", "SQL:", resp.sql]
    if resp.columns and resp.status != "error":
        df = pd.DataFrame(resp.rows, columns=resp.columns)
        lines += ["", df.head(PREVIEW_ROWS).to_string(index=False)]
        if len(df) > PREVIEW_ROWS:
            lines.append(f"... {len(df) - PREVIEW_ROWS} more rows")
    if verbose:
        lines.append("")
        if resp.clarified_question:
            lines.append("asked  : " + resp.clarified_question.replace("\n", " | "))
        lines += [
            f"tables : {', '.join(resp.linked_tables)}",
            f"terms  : {', '.join(resp.glossary_terms) or '-'}",
        ]
        for i, attempt in enumerate(resp.attempts, 1):
            lines.append(f"failed : #{i} at {attempt['stage']}: {attempt['error'][:300]}")
            if attempt["sql"]:
                lines.append(f"         sql: {' '.join(attempt['sql'].split())[:400]}")
        for call in resp.llm_calls:
            lines.append(
                f"llm    : {call['step']} via {call['provider']}/{call['model']} "
                f"in={call['input_tokens']} out={call['output_tokens']} "
                f"{call['latency_ms']:.0f}ms"
            )
            for err in call["fallback_errors"]:
                lines.append(f"  fell back after -> {err[:200]}")
    repairs = f", {resp.repair_count} repair(s)" if resp.repair_count else ""
    lines.append(f"[{resp.status}{repairs}, {resp.elapsed_ms:.0f} ms]")
    return "\n".join(lines)


def run_question(graph, question: str, verbose: bool) -> AgentResponse:
    """Ask, handling any clarifying questions interactively."""
    resp = ask(graph, question)
    while resp.status == "needs_clarification":
        print(render_clarification(resp))
        try:
            reply = input("  your answer> ").strip()
        except (EOFError, KeyboardInterrupt):
            reply = ""
        if not reply:
            print("No answer given; question skipped.")
            return resp
        resp = answer_clarification(graph, resp.thread_id, reply)
    print(render(resp, verbose))
    return resp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="querywise", description="Ask the Olist database.")
    parser.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    try:
        graph = build_graph(create_deps(get_settings()))
    except (FileNotFoundError, LLMError, ValueError) as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1

    if args.question:
        resp = run_question(graph, " ".join(args.question), args.verbose)
        return 2 if resp.status == "error" else 0

    print("Ask a question about the Olist data (empty line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        run_question(graph, question, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
