"""Compare baseline vs optimized runs and emit reports/comparison.{csv,md}.

    python -m gauntlet_tau_harness.compare_runs \
      --baseline gauntlet_tau_harness/data/runs/baseline \
      --optimized gauntlet_tau_harness/data/runs/optimized \
      --out gauntlet_tau_harness/reports

If a runs directory is empty it will run that mode first, so a single command
can produce a full comparison.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import read_json, load_config
from .tracing import failure_classifier
from .run_common import run_mode

METRIC_FIELDS = [
    "task_id",
    "success_before",
    "success_after",
    "tokens_before",
    "tokens_after",
    "token_reduction_percent",
    "tool_calls_before",
    "tool_calls_after",
    "invalid_tool_calls_before",
    "invalid_tool_calls_after",
    "repeated_calls_before",
    "repeated_calls_after",
    "failure_type_before",
    "improvement_summary",
]


def _latest_by_task(runs_root: Path) -> dict[str, Path]:
    latest: dict[str, Path] = {}
    for metrics_path in sorted(runs_root.rglob("metrics.json")):
        m = read_json(metrics_path)
        tid = str(m.get("task_id"))
        # rglob sorted => later (newer run_id) wins
        latest[tid] = metrics_path.parent
    return latest


def _failure_type(run_dir: Path) -> str:
    try:
        trace = read_json(run_dir / "trace.json")
        metrics = read_json(run_dir / "metrics.json")
        return failure_classifier.classify(metrics, trace.get("events", []))["primary"]
    except Exception:
        return "unknown"


def build_rows(baseline_root: Path, optimized_root: Path) -> list[dict]:
    base = _latest_by_task(baseline_root)
    opt = _latest_by_task(optimized_root)
    rows = []
    for tid in sorted(base.keys(), key=lambda x: (len(x), x)):
        if tid not in opt:
            continue
        bm = read_json(base[tid] / "metrics.json")
        om = read_json(opt[tid] / "metrics.json")
        tb, ta = bm["total_tokens"], om["total_tokens"]
        red = round(100.0 * (tb - ta) / tb, 2) if tb else 0.0
        sb, sa = bm["success"], om["success"]
        summary = _summary(sb, sa, red)
        rows.append(
            {
                "task_id": tid,
                "success_before": sb,
                "success_after": sa,
                "tokens_before": tb,
                "tokens_after": ta,
                "token_reduction_percent": red,
                "tool_calls_before": bm["tool_calls"],
                "tool_calls_after": om["tool_calls"],
                "invalid_tool_calls_before": bm["invalid_tool_calls"],
                "invalid_tool_calls_after": om["invalid_tool_calls"],
                "repeated_calls_before": bm["repeated_tool_calls"],
                "repeated_calls_after": om["repeated_tool_calls"],
                "failure_type_before": _failure_type(base[tid]),
                "improvement_summary": summary,
            }
        )
    return rows


def _summary(sb, sa, red) -> str:
    parts = []
    if sa and not sb:
        parts.append("fixed (fail->pass)")
    elif sb and not sa:
        parts.append("REGRESSION (pass->fail)")
    elif sa and sb:
        parts.append("still pass")
    else:
        parts.append("still fail")
    if red > 0:
        parts.append(f"-{red}% tokens")
    elif red < 0:
        parts.append(f"+{abs(red)}% tokens")
    return ", ".join(parts)


def write_reports(rows: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # CSV
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        w.writeheader()
        w.writerows(rows)
    # MD
    n = len(rows)
    sb = sum(1 for r in rows if r["success_before"])
    sa = sum(1 for r in rows if r["success_after"])
    avg_tb = round(sum(r["tokens_before"] for r in rows) / n) if n else 0
    avg_ta = round(sum(r["tokens_after"] for r in rows) / n) if n else 0
    avg_red = round(sum(r["token_reduction_percent"] for r in rows) / n, 1) if n else 0
    lines = [
        "# Baseline vs Optimized — Comparison",
        "",
        f"- Tasks: {n}",
        f"- Baseline success: {sb}/{n}",
        f"- Optimized success: {sa}/{n}",
        f"- Avg tokens: {avg_tb} -> {avg_ta}  ({avg_red}% reduction)",
        "",
        "| task | succ before | succ after | tokens before | tokens after | tok % | invalid b/a | repeated b/a | failure | summary |",
        "|------|-------------|------------|---------------|--------------|-------|-------------|--------------|---------|---------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['task_id']} | {r['success_before']} | {r['success_after']} | "
            f"{r['tokens_before']} | {r['tokens_after']} | {r['token_reduction_percent']} | "
            f"{r['invalid_tool_calls_before']}/{r['invalid_tool_calls_after']} | "
            f"{r['repeated_calls_before']}/{r['repeated_calls_after']} | "
            f"{r['failure_type_before']} | {r['improvement_summary']} |"
        )
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="gauntlet_tau_harness/data/runs/baseline")
    ap.add_argument("--optimized", default="gauntlet_tau_harness/data/runs/optimized")
    ap.add_argument("--out", default="gauntlet_tau_harness/reports")
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    args = ap.parse_args()

    base_root, opt_root = Path(args.baseline), Path(args.optimized)
    if not list(base_root.rglob("metrics.json")):
        run_mode("baseline", args.config, args.baseline)
    if not list(opt_root.rglob("metrics.json")):
        run_mode("optimized", args.config, args.optimized)

    rows = build_rows(base_root, opt_root)
    write_reports(rows, Path(args.out))
    print(f"[compare_runs] wrote comparison.csv and comparison.md to {args.out} ({len(rows)} tasks)")


if __name__ == "__main__":
    main()
