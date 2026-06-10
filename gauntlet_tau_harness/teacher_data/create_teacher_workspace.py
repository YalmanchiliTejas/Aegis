"""Create an isolated teacher workspace from a Trace Repair Bundle.

    python -m gauntlet_tau_harness.teacher_data.create_teacher_workspace \
      --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
      --repo-root . \
      --out gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>

Creates an isolated git worktree if possible (fallback: a copy of the harness
package), writes the bundle + CLAUDE.md/AGENTS.md into the workspace root, and
restricts editable files to harness/config/eval files. Customer/clone data is
never copied.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from ..common import read_json, write_json
from .write_teacher_instructions import write_instructions


def _try_git_worktree(repo_root: Path, out: Path) -> bool:
    try:
        if subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
        ).returncode != 0:
            return False
        branch = f"teacher/{out.name}"
        # Clean up any stale worktree/branch with this name.
        subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(out)],
                       capture_output=True)
        subprocess.run(["git", "-C", str(repo_root), "branch", "-D", branch], capture_output=True)
        r = subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "add", "-b", branch, str(out)],
            capture_output=True, text=True,
        )
        return r.returncode == 0
    except Exception:
        return False


def _copy_fallback(repo_root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pkg = repo_root / "gauntlet_tau_harness"
    dst = out / "gauntlet_tau_harness"
    if dst.exists():
        shutil.rmtree(dst)
    # Copy code only, not the data/ payload (no customer/clone data exposure).
    shutil.copytree(
        pkg, dst,
        ignore=shutil.ignore_patterns("data", "__pycache__", "*.pyc"),
    )


def create_workspace(bundle_path: str, repo_root: str, out: str) -> Path:
    bundle = read_json(bundle_path)
    repo_root = Path(repo_root).resolve()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    used_worktree = _try_git_worktree(repo_root, out)
    # A worktree only contains committed files; if the package isn't committed it
    # will be empty. Validate and fall back to a copy of the live code.
    if not used_worktree or not (out / "gauntlet_tau_harness" / "harness" / "knobs.py").exists():
        if used_worktree:
            subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(out)],
                           capture_output=True)
            used_worktree = False
        _copy_fallback(repo_root, out)

    # Bundle + instructions at workspace root.
    write_json(out / "trace_repair_bundle.json", bundle)
    write_instructions(out)

    # Record the editable scope for the teacher / tooling.
    write_json(
        out / "ALLOWED_EDIT_SCOPE.json",
        bundle.get("allowed_repair_scope", {}),
    )
    print(f"[create_teacher_workspace] {'git worktree' if used_worktree else 'copy'} -> {out}")
    print("  Next: cd into the workspace and run `claude`, then ask it to repair.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    create_workspace(args.bundle, args.repo_root, args.out)


if __name__ == "__main__":
    main()
