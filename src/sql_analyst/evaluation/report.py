"""Markdown reports for one run and for the ablation ladder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sql_analyst.evaluation.metrics import EvalRecord


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _ms(x: float | None) -> str:
    return "-" if x is None else f"{x / 1000:.1f} s"


def _usd(x: float | None) -> str:
    return "-" if x is None else f"${x:.5f}"


def run_report(meta: dict[str, Any], summary: dict[str, Any], records: Sequence[EvalRecord]) -> str:
    s = summary
    lines = [
        f"# Eval: {meta['suite']} / {meta['split']} / {meta['config']}",
        "",
        f"- run: `{meta['run_id']}`, {s['n']} items scored"
        + (f", {meta['invalid']} skipped (broken gold SQL)" if meta.get("invalid") else ""),
        f"- model order: {meta.get('providers', '-')}; examples: {meta.get('examples', '-')}",
        *([f"- gold answers checked: {meta['gold_review']}"] if meta.get("gold_review") else []),
        "",
        "## Headline",
        "",
        "| metric | value |",
        "|---|---|",
        f"| execution accuracy (relaxed: extra columns allowed) | {_pct(s['ex_relaxed'])} |",
        f"| execution accuracy (exact columns) | {_pct(s['ex_exact'])} |",
        *(
            [f"| BIRD official EX (set equality) | {_pct(s['ex_bird_official'])} |"]
            if s.get("ex_bird_official") is not None
            else []
        ),
        f"| repair: runs that needed it | {s['repair']['needed']} |",
        f"| repair: ended with a result / correct | {_pct(s['repair']['success_rate'])} / "
        f"{_pct(s['repair']['correct_rate'])} |",
        "| repair: avg rounds when needed | "
        + ("-" if s["repair"]["avg_rounds"] is None else f"{s['repair']['avg_rounds']:.2f}")
        + " |",
        f"| clarification precision / recall | {_pct(s['clarification']['precision'])} / "
        f"{_pct(s['clarification']['recall'])} |",
        f"| number check pass rate (first try) | {_pct(s['number_check']['pass_rate'])} "
        f"({_pct(s['number_check']['first_try_rate'])}) |",
        "| explanation not written: LLM unavailable (not a failed check) | "
        f"{s['number_check']['llm_unavailable']} |",
        f"| latency p50 / p95 | {_ms(s['latency_ms']['p50'])} / {_ms(s['latency_ms']['p95'])} |",
        f"| cost per correct answer (list price) | {_usd(s['cost_usd']['per_correct'])} |",
        f"| total cost (list price) | {_usd(s['cost_usd']['total'])} |",
        "",
        "## By difficulty",
        "",
        "| difficulty | n | relaxed | exact |",
        "|---|---|---|---|",
    ]
    for diff, d in s["by_difficulty"].items():
        lines.append(f"| {diff} | {d['n']} | {_pct(d['ex_relaxed'])} | {_pct(d['ex_exact'])} |")
    lines += ["", "## Failures by category", ""]
    if s["failures"]:
        lines += ["| category | count |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s["failures"].items()]
    else:
        lines.append("None.")
    failed = [r for r in records if r.failure]
    if failed:
        lines += ["", "## Failed items", ""]
        for r in failed:
            lines += [
                f"### {r.id} ({r.difficulty}, {r.failure})",
                "",
                f"**Q:** {r.question}",
                "",
                f"**Why:** {r.reason or r.error or '-'}",
                "",
                "Predicted:",
                "```sql",
                r.pred_sql or "(none)",
                "```",
                "Gold:",
                "```sql",
                r.gold_sql,
                "```",
                "",
            ]
    return "\n".join(lines) + "\n"


def ablation_report(meta: dict[str, Any], rows: Sequence[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        f"# Ablation: {meta['suite']} / {meta['split']}",
        "",
        "Each row adds one component to the row above. Narration is off in every row "
        "(it doesn't change the SQL), so cost here is SQL generation and repair only.",
        "",
        *([f"Gold answers checked: {meta['gold_review']}.", ""] if meta.get("gold_review") else []),
        "| config | relaxed | exact | easy | medium | hard | repairs needed | "
        "p50 | p95 | cost / correct |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in rows:
        by = s["by_difficulty"]

        def diff(d: str, by=by) -> str:
            return _pct(by[d]["ex_relaxed"]) if d in by else "-"

        lines.append(
            f"| {name} | {_pct(s['ex_relaxed'])} | {_pct(s['ex_exact'])} | {diff('easy')} | "
            f"{diff('medium')} | {diff('hard')} | {s['repair']['needed']} | "
            f"{_ms(s['latency_ms']['p50'])} | {_ms(s['latency_ms']['p95'])} | "
            f"{_usd(s['cost_usd']['per_correct'])} |"
        )
    return "\n".join(lines) + "\n"
