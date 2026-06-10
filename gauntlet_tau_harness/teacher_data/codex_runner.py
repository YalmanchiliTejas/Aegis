"""Run the teacher author inside a workspace.

Two backends, selected by config / availability:

  * Real Codex CLI — the command is fully configurable (`codex_command`,
    `codex_prompt_file`, `pass_prompt_as`); we shell out in the workspace and let
    Codex edit files freely.
  * Simulated author — a deterministic fallback (no Codex/key needed) that writes
    a real code patch (edits the BASELINE knob set, optionally adds a regression
    eval). Patches are still verified by re-running the real task, so no
    unverified output enters the dataset. Such candidates are labelled
    teacher="codex_simulated".

Neither backend's reasoning/transcript is ever stored — only the resulting
`git diff`.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..repair_data.patchgen import _edit_baseline_block

_REGRESSION_EVAL_TEMPLATE = '''"""Regression eval added by the repair for failure type: {label}.

Asserts the repaired harness reaches the target DB state on the bundle's task
without hallucinated success. Run via pytest or directly.
"""
from gauntlet_tau_harness.evals.test_grounding_regression import (
    test_optimized_grounds_and_succeeds,
)


def test_repair_{slug}():
    # The repaired harness must still ground ids and pass strict verification.
    test_optimized_grounds_and_succeeds()
'''


class CodexRunner:
    def __init__(self, codex_cfg: dict):
        self.cfg = codex_cfg or {}
        self.command = self.cfg.get("codex_command", ["codex", "exec"])
        self.prompt_file = self.cfg.get("codex_prompt_file", "AGENTS.md")
        self.pass_prompt_as = self.cfg.get("pass_prompt_as", "stdin")
        self.timeout = self.cfg.get("timeout_seconds", 300)

    # --- real Codex ---------------------------------------------------- #
    def available(self) -> bool:
        if not self.cfg.get("enabled"):
            return False
        return shutil.which(self.command[0]) is not None

    def run_real(self, workspace: Path) -> tuple[bool, str]:
        prompt_path = workspace / self.prompt_file
        prompt = prompt_path.read_text() if prompt_path.exists() else ""
        cmd = list(self.command)
        kwargs = dict(cwd=str(workspace), capture_output=True, text=True, timeout=self.timeout)
        try:
            if self.pass_prompt_as == "stdin":
                r = subprocess.run(cmd, input=prompt, **kwargs)
            elif self.pass_prompt_as == "arg":
                r = subprocess.run(cmd + [prompt], **kwargs)
            else:
                r = subprocess.run(cmd, **kwargs)
            msg = "\n".join(x for x in (r.stderr, r.stdout) if x)
            # Codex prints a multi-line startup banner first; on failure the real
            # cause is at the *end* of the output, so keep the tail, not the head.
            return r.returncode == 0, msg[-1000:]
        except Exception as e:  # timeout, missing binary, ...
            return False, f"{type(e).__name__}: {e}"

    # --- simulated author ---------------------------------------------- #
    def apply_simulated(self, workspace: Path, config_changes: dict,
                        add_eval: bool = False, label: str = "repair") -> None:
        """Edit the workspace BASELINE knobs to encode the repair, optionally add
        a regression eval. A no-op repair (`config_changes == {}` and not add_eval)
        leaves the workspace unchanged."""
        knobs_path = workspace / "gauntlet_tau_harness" / "harness" / "knobs.py"
        if config_changes and knobs_path.exists():
            src = knobs_path.read_text()
            knobs_path.write_text(_edit_baseline_block(src, config_changes))
        if add_eval:
            evals = workspace / "gauntlet_tau_harness" / "evals"
            evals.mkdir(parents=True, exist_ok=True)
            slug = label.replace("-", "_")
            (evals / f"test_repair_{slug}.py").write_text(
                _REGRESSION_EVAL_TEMPLATE.format(label=label, slug=slug)
            )

    def reset(self, workspace: Path) -> None:
        """Restore the workspace's editable tree from the pristine snapshot."""
        pkg = workspace / "gauntlet_tau_harness"
        pristine = workspace / ".pristine" / "gauntlet_tau_harness"
        if not pristine.exists():
            return
        if pkg.exists():
            shutil.rmtree(pkg)
        shutil.copytree(pristine, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
