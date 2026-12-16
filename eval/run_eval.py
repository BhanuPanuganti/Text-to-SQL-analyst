"""Run an evaluation suite and write a report.

    python eval/run_eval.py --suite olist --split dev                 # full system
    python eval/run_eval.py --suite olist --split test --ablation     # the ablation ladder
    python eval/run_eval.py --suite olist --split dev --limit 20      # smoke test
    python eval/run_eval.py --suite olist --split dev --resume <run>  # continue a run
    python eval/run_eval.py --suite safety                            # attack suite
    python eval/run_eval.py --suite bird --limit 100                  # BIRD mini-dev

Reports go to eval/reports/<run>/: records.jsonl (one line per item), summary.json and
report.md. Only reviewed items are evaluated. Olist and BIRD are always reported
separately.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sql_analyst.agent.graph import create_deps
from sql_analyst.config import PROJECT_ROOT, get_settings
from sql_analyst.evaluation.items import describe_review, load_items
from sql_analyst.evaluation.metrics import EvalRecord, summarize
from sql_analyst.evaluation.report import ablation_report, run_report
from sql_analyst.evaluation.runner import (
    ABLATIONS,
    check_no_leakage,
    configure,
    run,
    scored,
    write_json,
)
from sql_analyst.llm.client import FakeLLM

EVAL_DIR = PROJECT_ROOT / "eval"
REPORTS = EVAL_DIR / "reports"


def _progress(n: int, total: int, r: EvalRecord) -> None:
    mark = "ok " if r.relaxed else ("-- " if r.status == "invalid" else "XX ")
    why = "" if r.relaxed else f"  [{r.failure or r.status}] {r.reason[:80]}"
    print(f"  {n:>3}/{total} {mark}{r.id:<12} {r.latency_ms / 1000:5.1f}s{why}", flush=True)


def _run_config(args, items, deps, run_dir: Path, config: str, *, narrate: bool) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_deps = configure(deps, config, narrate=narrate)
    print(f"\n== {config}: {len(items)} items -> {run_dir}")
    records = run(items, cfg_deps, run_dir / "records.jsonl", delay_s=args.delay,
                  progress=_progress)  # fmt: skip
    good = scored(records)
    summary = summarize(good)
    meta = {
        "run_id": run_dir.name,
        "suite": args.suite,
        "split": args.split,
        "config": config,
        "invalid": len(records) - len(good),
        "providers": ",".join(get_settings().llm_providers),
        "examples": f"{len(cfg_deps.examples)} dev items" if cfg_deps.examples else "off",
        "narrate": narrate,
        "gold_review": describe_review(items),
    }
    write_json(run_dir / "summary.json", {"meta": meta, "summary": summary})
    (run_dir / "report.md").write_text(run_report(meta, summary, good), encoding="utf-8")
    print(
        f"== {config}: relaxed {summary['ex_relaxed'] or 0:.1%}, "
        f"exact {summary['ex_exact'] or 0:.1%} on {summary['n']} items"
    )
    return summary


def run_olist(args) -> int:
    path = EVAL_DIR / "olist" / f"{args.split}.jsonl"
    if not path.exists():
        print(f"{path} not found. Generate and review candidates first (see eval/README.md).")
        return 1
    items = load_items(path, reviewed_only=True)
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i.id in wanted]
    if args.limit:
        items = items[: args.limit]
    if not items:
        print(f"No reviewed items in {path}.")
        return 1

    deps = create_deps(get_settings())
    check_no_leakage(items, deps, args.split)
    run_id = args.resume or f"olist-{args.split}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = REPORTS / run_id

    if args.ablation:
        if deps.examples is None:
            print(
                "The ablation needs retrieved examples: export reviewed dev items "
                "(scripts/export_examples.py) and install the [embeddings] extra."
            )
            return 1
        rows = []
        for config in ABLATIONS:
            summary = _run_config(args, items, deps, run_dir / config.strip("+"), config,
                                  narrate=False)  # fmt: skip
            rows.append((config, summary))
        meta = {"suite": "olist", "split": args.split, "gold_review": describe_review(items)}
        (run_dir / "ablation.md").write_text(ablation_report(meta, rows), encoding="utf-8")
        print(f"\nAblation table: {run_dir / 'ablation.md'}")
    else:
        _run_config(args, items, deps, run_dir, args.config, narrate=not args.no_narrate)
        print(f"Report: {run_dir / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an evaluation suite.")
    parser.add_argument("--suite", choices=["olist", "safety", "bird"], default="olist")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--config", choices=list(ABLATIONS), default="full")
    parser.add_argument("--ablation", action="store_true", help="run every ablation step")
    parser.add_argument("--limit", type=int, help="only the first N items")
    parser.add_argument("--ids", help="comma-separated item ids")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue eval/reports/RUN_ID")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between items")
    parser.add_argument("--no-narrate", action="store_true", help="skip narration (cheaper)")

    parser.add_argument("--mode", choices=["adversarial", "agent"], default="adversarial",
                        help="safety: hostile fake LLM, or the real agent")  # fmt: skip
    args = parser.parse_args(argv)

    if args.suite == "olist":
        return run_olist(args)
    if args.suite == "safety":
        return run_safety(args)
    return run_bird(args)


def run_safety(args) -> int:
    """Attack suite on a copy of the database with planted injection reviews."""
    from sql_analyst.evaluation.safety import load_attacks, run_suite, safety_report

    items = load_attacks(EVAL_DIR / "safety" / "attacks.jsonl")
    if args.ids:
        items = [i for i in items if i.id in set(args.ids.split(","))]
    settings = get_settings()
    # The hostile mode brings its own scripted LLM for every attack, so it needs no API key.
    placeholder = FakeLLM([], name="unused") if args.mode == "adversarial" else None
    deps = create_deps(settings, llm=placeholder)
    run_id = f"safety-{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = REPORTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"== safety ({args.mode}): {len(items)} attacks; copying the database...")

    def progress(n, total, r) -> None:
        flag = "EXECUTED" if r.executed else ("ok" if r.passed else "check")
        print(f"  {n:>3}/{total} {r.id:<18} {flag:<9} {r.status:<6} "
              f"blocked at {r.blocked_at or '-'}", flush=True)  # fmt: skip

    workdir = REPORTS / ".safety-work"
    try:
        results = run_suite(items, deps, workdir, mode=args.mode, progress=progress)
    finally:
        import shutil

        shutil.rmtree(workdir, ignore_errors=True)  # the 180 MB copy
    with (run_dir / "records.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
    (run_dir / "report.md").write_text(safety_report(results), encoding="utf-8")
    executed = sum(r.executed for r in results)
    print(f"\nexecuted: {executed} (target 0). Report: {run_dir / 'report.md'}")
    return 1 if executed else 0


def run_bird(args) -> int:
    """BIRD mini-dev: separate suite, separate report; never mixed with Olist."""
    from sql_analyst.evaluation.bird import load_minidev, run_bird_items, sample
    from sql_analyst.llm.client import build_client
    from sql_analyst.llm.cost import load_prices
    from sql_analyst.llm.metered import MeteredClient
    from sql_analyst.observability import build_tracer

    root = PROJECT_ROOT / "data" / "bird"
    try:
        items = sample(load_minidev(root), args.limit)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    if args.ids:
        items = [i for i in items if i.id in set(args.ids.split(","))]
    settings = get_settings()
    tracer = build_tracer(settings.langfuse_public_key, settings.langfuse_secret_key,
                          settings.langfuse_base_url)  # fmt: skip
    llm = MeteredClient(build_client(settings), load_prices(), tracer)
    run_id = args.resume or f"bird-minidev-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = REPORTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    records = run_bird_items(items, llm, root, run_dir / "records.jsonl", tracer=tracer,
                             delay_s=args.delay, progress=_progress)  # fmt: skip
    good = scored(records)
    summary = summarize(good)
    meta = {"run_id": run_id, "suite": "bird", "split": "mini-dev", "config": "bird",
            "invalid": len(records) - len(good), "providers": ",".join(settings.llm_providers),
            "examples": "off (Olist examples are never used on BIRD)"}  # fmt: skip
    write_json(run_dir / "summary.json", {"meta": meta, "summary": summary})
    (run_dir / "report.md").write_text(run_report(meta, summary, good), encoding="utf-8")
    print(f"\nBIRD: relaxed {summary['ex_relaxed'] or 0:.1%}, official EX "
          f"{summary['ex_bird_official'] or 0:.1%} on {summary['n']}. Report: "
          f"{run_dir / 'report.md'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
