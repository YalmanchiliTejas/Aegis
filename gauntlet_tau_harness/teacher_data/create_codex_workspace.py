"""Create an isolated Codex workspace from a Trace Repair Bundle.

The workspace encodes the flaw in code: its `harness/knobs.py` BASELINE preset is
set to the bundle's flawed knob values, so the teacher (Codex or the simulated
author) sees and fixes a real defect. A `.pristine/` snapshot is kept so the
collector can diff out exactly the author's edits.

    python -m gauntlet_tau_harness.teacher_data.create_codex_workspace \
      --bundle <bundle.json> --out <workspace_dir>

(Normally called programmatically by generate_codex_dataset, which also passes
the flawed knobs; the CLI reads them from the bundle metadata.)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from ..common import read_json, write_json, PKG_DIR, REPO_ROOT
from ..repair_data.patchgen import _edit_baseline_block

AGENTS_MD = """# Gauntlet Repair Coder — Codex Instructions

You are repairing a Gauntlet agent harness.

Read `trace_repair_bundle.json`.

Generate a minimal code/config/eval patch that:
- fixes the root cause in the failed trace
- reduces token usage if possible
- improves workflow success if possible
- adds or updates a regression eval
- does not edit benchmark/clone/customer data
- does not weaken verifier logic
- does not hardcode task-specific answers
- keeps the patch minimal
- leaves the repo runnable

Allowed repair targets:
- prompt builder
- context policy
- tool schema renderer
- state memory
- retry policy
- final verifier
- eval/rubric files
- config files

The simplest correct repair is usually a change to the `BASELINE` knob set in
`gauntlet_tau_harness/harness/knobs.py` (e.g. `persist_state=True`,
`important_keys=[]`, turn off `include_full_trace`/`full_policy_every_turn`/
`render_all_tools`, set `excluded_tools=[]`, `retry_ungrounded=0`, keep
`strict_final_verifier=True`).

After editing, leave only the intended patch in `git diff`.
"""

# Editable files copied into a minimal workspace.
_MINIMAL_FILES = ["harness/knobs.py", "config.yaml"]
_FULL_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.pyc",
    "data/teacher_workspaces",
)
_ALLOWED_SCOPE = {
    "allowed_edit_paths": [
        "gauntlet_tau_harness/harness/",
        "gauntlet_tau_harness/config.yaml",
        "gauntlet_tau_harness/evals/",
        "gauntlet_tau_harness/repair_data/",
    ],
    "forbidden_edit_paths": [
        "data/benchmark/",
        "clone_data/",
        "customer_data/",
        "tau2-bench/",
        ".env",
        "secrets",
        "credential",
    ],
}


def _try_worktree(out: Path) -> bool:
    r = subprocess.run(
        ["git", "worktree", "add", "--detach", str(out), "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return False
    if not (out / "gauntlet_tau_harness").exists():
        remove_workspace(out)
        return False
    return True


def remove_workspace(path: str | Path) -> None:
    path = Path(path)
    if not path.exists():
        return
    if (path / ".git").exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def create_workspace(bundle_path: str, out: str, flawed_knobs: dict | None = None,
                     workspace_mode: str = "minimal") -> Path:
    bundle = read_json(bundle_path)
    flawed_knobs = flawed_knobs or bundle.get("metadata", {}).get("flawed_knobs", {})
    out = Path(out)
    if out.exists():
        remove_workspace(out)
    pkg_out = out / "gauntlet_tau_harness"
    pristine = out / ".pristine" / "gauntlet_tau_harness"

    if workspace_mode == "full":
        if not _try_worktree(out):
            shutil.copytree(REPO_ROOT, out, ignore=_FULL_IGNORE)
    else:
        (pkg_out / "harness").mkdir(parents=True, exist_ok=True)
        (pkg_out / "evals").mkdir(parents=True, exist_ok=True)
        (pkg_out / "repair_data").mkdir(parents=True, exist_ok=True)
        for rel in _MINIMAL_FILES:
            dst = pkg_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(PKG_DIR / rel, dst)
        (pkg_out / "evals" / "__init__.py").write_text("")
        (pkg_out / "repair_data" / "__init__.py").write_text("")

    # Encode the flaw: set the BASELINE preset to the flawed knob values.
    knobs_path = pkg_out / "harness" / "knobs.py"
    if flawed_knobs and knobs_path.exists():
        src = knobs_path.read_text()
        knobs_path.write_text(_edit_baseline_block(src, flawed_knobs))

    # Pristine snapshot of the (flawed) editable tree for clean diffing.
    if pristine.exists():
        shutil.rmtree(pristine)
    shutil.copytree(pkg_out, pristine, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    write_json(out / "trace_repair_bundle.json", bundle)
    (out / "AGENTS.md").write_text(AGENTS_MD)
    (out / "CLAUDE.md").write_text(AGENTS_MD)
    write_json(out / "ALLOWED_EDIT_SCOPE.json", _ALLOWED_SCOPE)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workspace-mode", default="minimal")
    args = ap.parse_args()
    ws = create_workspace(args.bundle, args.out, workspace_mode=args.workspace_mode)
    print(f"[create_codex_workspace] -> {ws}")


if __name__ == "__main__":
    main()
