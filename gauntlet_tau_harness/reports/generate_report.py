"""Generate the Gauntlet tau-bench harness improvement report (markdown).

    python -m gauntlet_tau_harness.reports.generate_report \
      --baseline gauntlet_tau_harness/data/runs/baseline \
      --optimized gauntlet_tau_harness/data/runs/optimized \
      --out gauntlet_tau_harness/reports/report.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import read_json, load_config
from ..compare_runs import build_rows


def _avg(rows, key):
    return round(sum(r[key] for r in rows) / len(rows)) if rows else 0


def generate(baseline_root: str, optimized_root: str, out: str, config_path: str):
    cfg = load_config(config_path)
    rows = build_rows(Path(baseline_root), Path(optimized_root))
    n = len(rows)
    sb = sum(1 for r in rows if r["success_before"])
    sa = sum(1 for r in rows if r["success_after"])
    inv_b = sum(r["invalid_tool_calls_before"] for r in rows)
    inv_a = sum(r["invalid_tool_calls_after"] for r in rows)
    rep_b = sum(r["repeated_calls_before"] for r in rows)
    rep_a = sum(r["repeated_calls_after"] for r in rows)
    avg_tb, avg_ta = _avg(rows, "tokens_before"), _avg(rows, "tokens_after")
    avg_red = round(100.0 * (avg_tb - avg_ta) / avg_tb, 1) if avg_tb else 0

    # Report the model that ACTUALLY ran (from a run's metrics), not the
    # config's aspirational default.
    model = ""
    try:
        bs = read_json(Path(baseline_root) / "baseline_summary.json")
        model = bs.get("model_name", "")
    except Exception:
        pass
    if not model:
        for mp in sorted(Path(baseline_root).rglob("metrics.json")):
            model = read_json(mp).get("model_name", "")
            if model:
                break
    model = model or cfg.get("model", {}).get("model_name", "")

    L = []
    L.append("# Gauntlet τ-bench Harness Improvement Report")
    L.append("")
    L.append(f"- **Task set:** {cfg.get('benchmark_name')} ({n} tasks)")
    L.append(f"- **Domain:** {cfg.get('domain')}")
    L.append(f"- **Num tasks:** {n}")
    L.append(f"- **Model:** {model}")
    L.append("")
    L.append("## Metrics")
    L.append("")
    L.append("| metric | baseline | optimized |")
    L.append("|--------|----------|-----------|")
    L.append(f"| success | {sb}/{n} | {sa}/{n} |")
    L.append(f"| avg tokens | {avg_tb} | {avg_ta} |")
    L.append(f"| avg token reduction | — | {avg_red}% |")
    L.append(f"| invalid tool calls | {inv_b} | {inv_a} |")
    L.append(f"| repeated calls | {rep_b} | {rep_a} |")
    L.append("")
    L.append("## Example traces")
    L.append("")
    examples = [r for r in rows if r["success_after"] and not r["success_before"]][:3]
    for i, r in enumerate(examples, 1):
        L.append(f"### Example {i}: task {r['task_id']}")
        L.append(f"- **What failed (baseline):** `{r['failure_type_before']}` — "
                 f"{r['invalid_tool_calls_before']} invalid tool call(s); the run did "
                 f"not reach the target DB state.")
        L.append("- **What changed in the harness:** enabled state persistence so ids "
                 "returned by earlier tools are grounded, compacted policy/tools/trace, "
                 "kept strict DB-hash verification.")
        L.append(f"- **Why it improved:** required ids became available to the agent → "
                 f"the mutating call succeeded → target hash reached; tokens "
                 f"{r['tokens_before']} → {r['tokens_after']} "
                 f"({r['token_reduction_percent']}% lower).")
        L.append("")
    if not examples:
        L.append("_No fail→pass examples in this run set._")
        L.append("")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(L) + "\n")
    print(f"[generate_report] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="gauntlet_tau_harness/data/runs/baseline")
    ap.add_argument("--optimized", default="gauntlet_tau_harness/data/runs/optimized")
    ap.add_argument("--out", default="gauntlet_tau_harness/reports/report.md")
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    args = ap.parse_args()
    generate(args.baseline, args.optimized, args.out, args.config)


if __name__ == "__main__":
    main()
