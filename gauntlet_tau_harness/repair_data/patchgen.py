"""Generate real, applicable unified diffs for a knob-level repair.

A repair's semantic effect is captured by `config_changes` (verified in-process),
but the SFT/DPO target should also carry a concrete code patch. We produce that
patch by editing the `BASELINE` preset in harness/knobs.py to the repaired knob
values, then diffing — yielding a git-applicable unified diff.
"""
from __future__ import annotations

import difflib
import re

from ..common import PKG_DIR
from .schemas import CodePatch

_KNOBS_REL = "gauntlet_tau_harness/harness/knobs.py"


def _format_value(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    return repr(v)


def _edit_baseline_block(text: str, config_changes: dict) -> str:
    lines = text.splitlines(keepends=True)
    out = list(lines)
    # Find the BASELINE = Knobs( ... ) span.
    start = next((i for i, l in enumerate(out) if l.startswith("BASELINE = Knobs(")), None)
    if start is None:
        return text
    end = next((i for i in range(start, len(out)) if out[i].rstrip() == ")"), len(out) - 1)

    for key, val in config_changes.items():
        pat = re.compile(rf"^(\s*){re.escape(key)}=.*,\s*$")
        replaced = False
        for i in range(start, end + 1):
            if pat.match(out[i]):
                indent = pat.match(out[i]).group(1)
                out[i] = f"{indent}{key}={_format_value(val)},\n"
                replaced = True
                break
        if not replaced:
            out.insert(end, f"    {key}={_format_value(val)},\n")
            end += 1
    return "".join(out)


def make_knobs_patch(config_changes: dict, description: str = "") -> CodePatch:
    src = (PKG_DIR / "harness" / "knobs.py").read_text()
    new = _edit_baseline_block(src, config_changes)
    diff = "".join(
        difflib.unified_diff(
            src.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{_KNOBS_REL}",
            tofile=f"b/{_KNOBS_REL}",
        )
    )
    return CodePatch(
        path=_KNOBS_REL,
        unified_diff=diff,
        description=description or "Update default harness knobs to repair the flaw.",
    )
