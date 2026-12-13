"""Command-line interface.

sql-analyst "Top 5 product categories by revenue last quarter"
sql-analyst            # interactive: ask questions until an empty line / Ctrl+C
sql-analyst -v "..."   # also show tables, glossary terms, repair attempts and LLM usage
sql-analyst --chart out.html "..."   # also save the chart as an interactive HTML file

In interactive mode the questions form one conversation, so follow-ups work:
"revenue by month in 2018" then "what about 2017?". Type /new to start over.

If a question is ambiguous, the CLI shows the clarifying question with numbered options;
answer with a number, an option name, or your own words.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from sql_analyst.agent.graph import (
    AgentResponse,
    answer_clarification,
    ask,
    build_graph,
    create_deps,
)
from sql_analyst.config import get_settings
from sql_analyst.llm.client import LLMError

PREVIEW_ROWS = 20


def render_clarification(resp: AgentResponse) -> str:
    assert resp.clarification is not None
    lines = [f"\n? {resp.clarification['question']}"]
    lines += [f"  {i}. {label}" for i, label in enumerate(resp.clarification["options"], 1)]
    return "\n".join(lines)


def render(resp: AgentResponse, verbose: bool = False) -> str:
    lines = []
    if resp.interpreted_question:
        lines.append(f"\n(understood as: {resp.interpreted_question})")
    lines.append(f"\n{resp.answer}")
    for caveat in resp.caveats:
        lines.append(f"  ! {caveat}")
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
        if resp.chart:
            lines.append(f"chart  : {resp.chart['kind']} {resp.chart.get('title') or ''}".rstrip())
        if resp.number_check:
            check = resp.number_check
            bad = f" unsupported={check['unsupported']}" if check.get("unsupported") else ""
            lines.append(f"numbers: {check['outcome']} ({check['checked']} checked){bad}")
            if check.get("error"):
                lines.append(f"  narration failed -> {check['error'][:300]}")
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
        if resp.llm_calls:
            lines.append(f"cost   : ${resp.cost_usd:.6f} (list price; free tiers cost $0)")
        if resp.trace_id:
            lines.append(f"trace  : {resp.trace_id}")
    repairs = f", {resp.repair_count} repair(s)" if resp.repair_count else ""
    lines.append(f"[{resp.status}{repairs}, {resp.elapsed_ms:.0f} ms]")
    return "\n".join(lines)


def save_chart(resp: AgentResponse, path: Path) -> str:
    """Write the chart as a standalone HTML page (Plotly JS from its CDN)."""
    if not resp.chart_json:
        kind = resp.chart["kind"] if resp.chart else "none"
        return f"(no chart for this result: {kind})"
    import plotly.io as pio

    pio.from_json(resp.chart_json).write_html(path, include_plotlyjs="cdn")
    return f"chart saved to {path}"


def run_question(
    graph, question: str, verbose: bool, thread_id: str | None = None
) -> AgentResponse:
    """Ask, handling any clarifying questions interactively."""
    resp = ask(graph, question, thread_id=thread_id)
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
    parser = argparse.ArgumentParser(prog="sql-analyst", description="Ask the Olist database.")
    parser.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--chart", type=Path, metavar="FILE.html", help="save the chart here")
    args = parser.parse_args(argv)

    try:
        graph = build_graph(create_deps(get_settings()))
    except (FileNotFoundError, LLMError, ValueError) as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1

    try:
        return _run(graph, args)
    finally:
        graph.agent_tracer.flush()  # send any buffered Langfuse spans before exit


def _run(graph, args: argparse.Namespace) -> int:
    if args.question:
        resp = run_question(graph, " ".join(args.question), args.verbose)
        if args.chart:
            print(save_chart(resp, args.chart))
        return 2 if resp.status == "error" else 0

    print("Ask a question about the Olist data (empty line to quit, /new to start over).")
    thread_id: str | None = None
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        if question == "/new":
            thread_id = None
            print("New conversation.")
            continue
        resp = run_question(graph, question, args.verbose, thread_id)
        thread_id = resp.thread_id  # keep the conversation going for follow-ups
        if args.chart:
            print(save_chart(resp, args.chart))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
