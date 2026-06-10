"""Write the CLAUDE.md / AGENTS.md instruction files into a teacher workspace.

Importable (`instructions_text()`) and runnable as a CLI.
"""
from __future__ import annotations

import argparse
from pathlib import Path

INSTRUCTIONS = """# Gauntlet Repair Coder — Teacher Instructions

You are repairing a Gauntlet agent harness.

Read `trace_repair_bundle.json`.

## Goal
- Fix the root cause shown in the failed trace.
- Reduce token usage if possible.
- Add or update regression evals.
- Keep the patch minimal.
- Do not edit benchmark task data.
- Do not edit clone/customer data.
- Do not weaken verifier logic.
- Do not hardcode task-specific answers.
- Leave the repo runnable.

## Allowed repair targets
- prompt builder (`gauntlet_tau_harness/harness/prompt_builder.py`,
  `baseline_prompt_builder.py`, `optimized_prompt_builder.py`)
- context policy (`gauntlet_tau_harness/harness/context_policy.py`)
- tool schema renderer (`gauntlet_tau_harness/harness/tool_schema_renderer.py`)
- state memory (`gauntlet_tau_harness/harness/state_memory.py`)
- retry policy (`gauntlet_tau_harness/harness/retry_policy.py`)
- final verifier (`gauntlet_tau_harness/harness/final_verifier.py`)
- harness knobs (`gauntlet_tau_harness/harness/knobs.py`)
- eval/rubric files (`gauntlet_tau_harness/evals/`)
- config files (`gauntlet_tau_harness/config.yaml`)

The simplest correct repair is usually a change to the BASELINE knob set in
`gauntlet_tau_harness/harness/knobs.py` (e.g. enable `persist_state`, turn off
`include_full_trace`, enable `prevent_repeated_calls`, keep
`strict_final_verifier` on).

After editing, ensure `git diff` contains only the repair.

## How this patch is used
Your `git diff` is collected as a candidate and VERIFIED by re-running the same
tau2 task with the same model. It is accepted only if success improves or tokens
drop materially, with no safety flags. Only the diff is kept — not this chat.
"""


def instructions_text() -> str:
    return INSTRUCTIONS


def write_instructions(workspace: str | Path) -> None:
    ws = Path(workspace)
    (ws / "CLAUDE.md").write_text(INSTRUCTIONS)
    (ws / "AGENTS.md").write_text(INSTRUCTIONS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    write_instructions(args.workspace)
    print(f"[write_teacher_instructions] wrote CLAUDE.md + AGENTS.md to {args.workspace}")


if __name__ == "__main__":
    main()
