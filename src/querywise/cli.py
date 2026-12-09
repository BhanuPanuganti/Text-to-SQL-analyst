"""Command-line interface.

querywise "Top 5 product categories by revenue last quarter"
querywise            # interactive: ask questions until an empty line / Ctrl+C
querywise -v "..."   # also show linked tables, glossary terms and LLM usage
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from querywise.agent.graph import AgentResponse, ask, build_graph, create_deps
from querywise.config import get_settings
from querywise.llm.client import LLMError

PREVIEW_ROWS = 20


def render(resp: AgentResponse, verbose: bool = False) -> str:
    lines = [f"\n{resp.answer}"]
    if resp.sql:
        lines += ["", "SQL:", resp.sql]
    if resp.columns:
        df = pd.DataFrame(resp.rows, columns=resp.columns)
        lines += ["", df.head(PREVIEW_ROWS).to_string(index=False)]
        if len(df) > PREVIEW_ROWS:
            lines.append(f"... {len(df) - PREVIEW_ROWS} more rows")
    if verbose:
        lines += [
            "",
            f"tables : {', '.join(resp.linked_tables)}",
            f"terms  : {', '.join(resp.glossary_terms) or '-'}",
        ]
        for call in resp.llm_calls:
            lines.append(
                f"llm    : {call['step']} via {call['provider']}/{call['model']} "
                f"in={call['input_tokens']} out={call['output_tokens']} "
                f"{call['latency_ms']:.0f}ms"
            )
            for err in call["fallback_errors"]:
                lines.append(f"  fell back after -> {err[:200]}")
    lines.append(f"[{resp.status}, {resp.elapsed_ms:.0f} ms]")
    return "\n".join(lines)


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
        resp = ask(graph, " ".join(args.question))
        print(render(resp, args.verbose))
        return 0 if resp.status != "error" else 2

    print("Ask a question about the Olist data (empty line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        print(render(ask(graph, question), args.verbose))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
