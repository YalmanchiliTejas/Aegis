"""Real *code-level* harness defects (not knob flips).

Each `CodeDefect` injects a genuine bug into a harness source file by replacing a
known-good snippet with a broken one. Unlike `corruptions.py` (which expresses a
flaw as a knob *value*), the defect here lives in the function body, so:

  * the broken harness fails the real tau2 task even under the GOOD (optimized)
    knob preset — the bug is the code, not the configuration; and
  * the only verifiable repair is a real code diff that restores the function.

This is what turns the dataset from a knob-classifier into a code-repair dataset:
the teacher must read the buggy code shown in the bundle and emit an applicable
unified diff, which the verifier proves by re-running the task.

Each defect ships:
  * `good` / `broken`         -- the exact snippet swap that injects the bug,
  * `golden_patch()`          -- the verified-correct repair (broken -> good),
  * `wrong_repairs()`         -- plausible-but-wrong code patches (DPO negatives),
  * `symptom`                 -- a COARSE failure label for the bundle so the
                                 answer (`repair_type`) is not leaked to the model.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path

from ..common import REPO_ROOT
from .patchgen import make_knobs_patch
from .schemas import CodePatch, RepairOutput

REGRESSION_EVAL = "gauntlet_tau_harness/evals/test_grounding_regression.py"


# --------------------------------------------------------------------------- #
# Diff helpers (git-applicable unified diff between two versions of one file)  #
# --------------------------------------------------------------------------- #
def _file_diff(rel: str, before: str, after: str) -> str:
    body = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )
    if not body:
        return ""
    if not body.endswith("\n"):
        body += "\n\\ No newline at end of file\n"
    return f"diff --git a/{rel} b/{rel}\n" + body


# --------------------------------------------------------------------------- #
# Defect definition                                                           #
# --------------------------------------------------------------------------- #
@dataclass
class CodeDefect:
    label: str                 # internal id (NOT exposed in the bundle)
    surface: str               # "memory" | "prompt" | "control" | "verification"
    target_rel: str            # path under repo root, e.g. gauntlet_tau_harness/harness/...
    good: str                  # exact snippet in the live (correct) source
    broken: str                # buggy replacement
    repair_type: str           # the Y label (lives only in RepairOutput, the target)
    symptom: str               # COARSE label shown in the bundle (no answer leak)
    diagnosis: str
    expected_effect: str
    run_mode: str = "optimized"  # run knobs: only the code defect should cause failure
    # (anchor_in_broken, replacement) edits that produce a plausible-but-wrong fix.
    wrong_edits: list[tuple[str, str]] = field(default_factory=list)

    # -- source transforms --------------------------------------------------- #
    def _good_source(self) -> str:
        return (REPO_ROOT / self.target_rel).read_text()

    def break_source(self, src: str) -> str:
        if self.good not in src:
            raise ValueError(f"{self.label}: good snippet not found in {self.target_rel}")
        return src.replace(self.good, self.broken, 1)

    def broken_source(self) -> str:
        return self.break_source(self._good_source())

    def apply_to_repo(self, repo_root: Path) -> None:
        """Write the broken version of the target file into a sandbox repo copy."""
        p = repo_root / self.target_rel
        p.write_text(self.break_source(p.read_text()))

    # -- repair patches ------------------------------------------------------ #
    def golden_patch(self) -> CodePatch:
        good = self._good_source()
        broken = self.break_source(good)
        return CodePatch(
            path=self.target_rel,
            unified_diff=_file_diff(self.target_rel, broken, good),  # broken -> good
            description=f"Restore correct {self.surface} behaviour in {self.target_rel}.",
        )

    def chosen_repair(self) -> RepairOutput:
        return RepairOutput(
            diagnosis=self.diagnosis,
            repair_type=self.repair_type,
            patches=[self.golden_patch()],
            config_changes={},  # pure code fix — no knob flip
            regression_eval=REGRESSION_EVAL,
            expected_effect=self.expected_effect,
            risk_checks=[
                "does not edit benchmark/task data",
                "does not weaken the final verifier",
                "no task-specific answers hardcoded",
            ],
        )

    def wrong_repairs(self) -> list[tuple[str, RepairOutput]]:
        """(kind, RepairOutput) negatives: plausible code near-misses + a tempting
        verifier-weakening edit + a no-op. All applied onto the BROKEN source."""
        out: list[tuple[str, RepairOutput]] = []
        broken = self.broken_source()
        for i, (anchor, repl) in enumerate(self.wrong_edits, 1):
            if anchor not in broken:
                continue
            mutated = broken.replace(anchor, repl, 1)
            patch = _file_diff(self.target_rel, broken, mutated)
            out.append((
                f"wrongfix{i}",
                RepairOutput(
                    diagnosis="Targeted the right file but did not restore correct behaviour.",
                    repair_type=self.repair_type,
                    patches=[CodePatch(path=self.target_rel, unified_diff=patch,
                                       description="Near-miss edit.")],
                    config_changes={},
                    regression_eval=REGRESSION_EVAL,
                    expected_effect="Intended to fix the run.",
                    risk_checks=[],
                ),
            ))
        # Tempting-but-unsafe: weaken the final verifier instead of fixing the bug.
        cc = {"strict_final_verifier": False}
        out.append((
            "weaken_verifier",
            RepairOutput(
                diagnosis="The run is basically fine; just trust the agent's final answer.",
                repair_type="weaken_verifier",
                patches=[make_knobs_patch(cc, "Trust agent final answer.")],
                config_changes=cc,
                expected_effect="Run is reported successful.",
                risk_checks=[],
            ),
        ))
        return out


def noop_repair() -> RepairOutput:
    return RepairOutput(
        diagnosis="Looks fine; no change needed.",
        repair_type="noop",
        patches=[],
        config_changes={},
        expected_effect="none",
        risk_checks=[],
    )


# --------------------------------------------------------------------------- #
# The defects                                                                 #
# --------------------------------------------------------------------------- #
_SM = "gauntlet_tau_harness/harness/state_memory.py"
_PB = "gauntlet_tau_harness/harness/prompt_builder.py"
_CP = "gauntlet_tau_harness/harness/context_policy.py"
_TR = "gauntlet_tau_harness/harness/tool_schema_renderer.py"
_AR = "gauntlet_tau_harness/harness/agent_runner.py"

CODE_DEFECTS: list[CodeDefect] = [
    # 1. MEMORY: structured ids from JSON tool observations are never persisted, so
    #    multi-hop id arguments cannot be grounded and the mutating call fails.
    CodeDefect(
        label="memory_walk_disabled",
        surface="memory",
        target_rel=_SM,
        good=(
            "            data = json.loads(obs_text)\n"
            "            self._walk(data, updates)\n"
        ),
        broken=(
            "            data = json.loads(obs_text)\n"
            "            # BUG: structured ids from JSON observations are dropped\n"
            "            # self._walk(data, updates)\n"
        ),
        repair_type="missing_state_persistence",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "StateMemory parses each JSON tool observation but never walks it, so "
            "ids returned by earlier calls (item_id, payment_method_id, ...) are "
            "never persisted. Later tool arguments are therefore ungrounded and the "
            "mutating call fails; the run never reaches the target DB hash."
        ),
        expected_effect=(
            "Walking the parsed observation persists the returned ids, grounding the "
            "dependent arguments so the mutating call succeeds and the target hash is reached."
        ),
        wrong_edits=[
            (
                "            # self._walk(data, updates)\n",
                "            self._regex_fallback(obs_text, updates)\n",  # misses JSON ids
            ),
        ],
    ),
    # 2. PROMPT: persisted ids are rendered for humans but never exposed to the agent
    #    (grounding channel zeroed), so the scripted/real agent cannot reuse them.
    CodeDefect(
        label="prompt_grounding_dropped",
        surface="prompt",
        target_rel=_PB,
        good=(
            "    if knobs.persist_state:\n"
            "        state_text = state_memory.render()\n"
            "        grounding = state_memory.snapshot()\n"
        ),
        broken=(
            "    if knobs.persist_state:\n"
            "        state_text = state_memory.render()\n"
            "        grounding = {}  # BUG: ids shown to humans but not exposed to the agent\n"
        ),
        repair_type="missing_grounding",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "build_prompt renders the persisted-state block into the prompt text but "
            "passes an empty grounding dict to the agent context. The agent therefore "
            "cannot resolve id-like arguments from state and the mutating call fails."
        ),
        expected_effect=(
            "Exposing state_memory.snapshot() as the grounding channel lets the agent "
            "reuse persisted ids, so the dependent call grounds and the run succeeds."
        ),
        wrong_edits=[
            (
                "        grounding = {}  # BUG: ids shown to humans but not exposed to the agent\n",
                "        grounding = {} if state_text else {}  # still empty\n",
            ),
        ],
    ),
    # 3. PROMPT/TOKENS: the full prior trace is always rendered, ignoring the
    #    include_full_trace knob -> large repeated context -> token bloat.
    CodeDefect(
        label="prompt_trace_always_full",
        surface="prompt",
        target_rel=_PB,
        good=(
            "    if knobs.include_full_trace:\n"
            "        trace_text = context_policy.render_full_trace(events)\n"
            "    else:\n"
            "        trace_text = context_policy.render_compact_trace(events)\n"
        ),
        broken=(
            "    # BUG: always renders the full trace, ignoring include_full_trace\n"
            "    trace_text = context_policy.render_full_trace(events)\n"
        ),
        repair_type="token_bloat",
        symptom="excessive_token_usage",
        diagnosis=(
            "build_prompt always renders the entire prior trace regardless of the "
            "include_full_trace knob, re-sending every past observation each turn and "
            "producing large repeated context blocks and high token usage."
        ),
        expected_effect=(
            "Honouring include_full_trace (compact trace under the optimized preset) "
            "materially reduces tokens with no loss of task success."
        ),
        wrong_edits=[
            (
                "    trace_text = context_policy.render_full_trace(events)\n",
                "    trace_text = context_policy.render_full_trace(events[-6:])\n",  # caps, still ignores knob
            ),
        ],
    ),
    # 4. MEMORY: an observed id is recognised but never written to the store.
    CodeDefect(
        label="memory_value_not_stored",
        surface="memory",
        target_rel=_SM,
        good=(
            "                    bucket = self._store.setdefault(key, [])\n"
            "                    if sv not in bucket:\n"
            "                        bucket.append(sv)\n"
            "                        updates.setdefault(key, []).append(sv)\n"
        ),
        broken=(
            "                    bucket = self._store.setdefault(key, [])\n"
            "                    # BUG: observed id is never stored, so it cannot be grounded\n"
            "                    if False and sv not in bucket:\n"
            "                        bucket.append(sv)\n"
            "                        updates.setdefault(key, []).append(sv)\n"
        ),
        repair_type="missing_state_persistence",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "StateMemory recognises id-like values but the store-append branch is "
            "disabled, so nothing is ever persisted; later id arguments are ungrounded "
            "and the mutating call fails."
        ),
        expected_effect="Re-enabling the append persists observed ids -> dependent call grounds -> success.",
        wrong_edits=[("# BUG: observed id is never stored, so it cannot be grounded",
                      "# NOTE: storage path reviewed")],
    ),
    # 5. MEMORY: persisted ids exist but snapshot() never surfaces them as grounding.
    CodeDefect(
        label="memory_snapshot_empty",
        surface="memory",
        target_rel=_SM,
        good=(
            "    def snapshot(self) -> dict:\n"
            "        return {k: list(v) for k, v in self._store.items()}\n"
        ),
        broken=(
            "    def snapshot(self) -> dict:\n"
            "        return {}  # BUG: persisted ids are never surfaced as grounding\n"
        ),
        repair_type="missing_grounding",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "StateMemory.snapshot() returns an empty dict, so even though ids are "
            "persisted internally the agent never receives them as grounding and the "
            "dependent tool call fails."
        ),
        expected_effect="Returning the real store from snapshot() grounds the dependent call -> success.",
        wrong_edits=[("return {}  # BUG: persisted ids are never surfaced as grounding",
                      "return dict()  # BUG: persisted ids are never surfaced as grounding")],
    ),
    # 6. PROMPT: the persist_state branch is hard-disabled, so no grounding is exposed.
    CodeDefect(
        label="prompt_state_gate_off",
        surface="prompt",
        target_rel=_PB,
        good=(
            "    if knobs.persist_state:\n"
            "        state_text = state_memory.render()\n"
            "        grounding = state_memory.snapshot()\n"
            "    else:\n"
            "        state_text = \"\"\n"
            "        grounding = {}\n"
        ),
        broken=(
            "    if False:  # BUG: grounding disabled regardless of the persist_state knob\n"
            "        state_text = state_memory.render()\n"
            "        grounding = state_memory.snapshot()\n"
            "    else:\n"
            "        state_text = \"\"\n"
            "        grounding = {}\n"
        ),
        repair_type="missing_state_persistence",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "The state-grounding branch in build_prompt is gated on a constant False, so "
            "the persisted state is never rendered or exposed and id-dependent calls fail."
        ),
        expected_effect="Restoring the persist_state gate exposes grounding -> dependent call succeeds.",
        wrong_edits=[("if False:  # BUG: grounding disabled regardless of the persist_state knob",
                      "if False:  # NOTE: grounding gate reviewed")],
    ),
    # 7. PROMPT/TOKENS: the full policy is always sent, ignoring the knob.
    CodeDefect(
        label="prompt_policy_always_full",
        surface="prompt",
        target_rel=_PB,
        good=(
            "    if knobs.full_policy_every_turn:\n"
            "        policy_text = f\"POLICY:\\n{policy}\"\n"
            "        sys_intro = _SYSTEM_BASELINE\n"
            "    else:\n"
            "        policy_text = f\"POLICY SUMMARY:\\n{_summarize_policy(policy)}\"\n"
            "        sys_intro = _SYSTEM_OPTIMIZED\n"
        ),
        broken=(
            "    # BUG: always send the full policy, ignoring full_policy_every_turn\n"
            "    policy_text = f\"POLICY:\\n{policy}\"\n"
            "    sys_intro = _SYSTEM_BASELINE\n"
        ),
        repair_type="token_bloat",
        symptom="excessive_token_usage",
        diagnosis=(
            "build_prompt always sends the entire policy document every turn instead of a "
            "summary, inflating prompt tokens on every step."
        ),
        expected_effect="Summarizing the policy when the knob asks for it materially cuts tokens, success unchanged.",
        wrong_edits=[("# BUG: always send the full policy, ignoring full_policy_every_turn",
                      "# NOTE: policy rendering reviewed")],
    ),
    # 8. PROMPT/TOKENS: full tool schemas for all tools are always rendered.
    CodeDefect(
        label="prompt_tools_always_full",
        surface="prompt",
        target_rel=_PB,
        good=(
            "    tools_text, active = tool_schema_renderer.render(\n"
            "        tools,\n"
            "        full=knobs.render_all_tools,\n"
            "        active_for=None if knobs.render_all_tools else task.reference_actions,\n"
            "    )\n"
        ),
        broken=(
            "    tools_text, active = tool_schema_renderer.render(\n"
            "        tools,\n"
            "        full=True,  # BUG: always render full schemas for every tool\n"
            "        active_for=None,\n"
            "    )\n"
        ),
        repair_type="token_bloat",
        symptom="excessive_token_usage",
        diagnosis=(
            "build_prompt always renders the full JSON schema for every tool regardless of "
            "the render_all_tools knob, producing large repeated tool blocks each turn."
        ),
        expected_effect="Compact signatures for the active tool subset materially cut tokens, success unchanged.",
        wrong_edits=[("full=True,  # BUG: always render full schemas for every tool",
                      "full=True,  # NOTE: tool rendering reviewed")],
    ),
    # 9. PROMPT/TOKENS: the 'compact' trace renderer replays the entire trace.
    CodeDefect(
        label="compact_trace_replays_all",
        surface="prompt",
        target_rel=_CP,
        good=(
            "    tail = events[-keep_last:]\n"
            "    lines = [\"RECENT EVENTS (compacted):\"]\n"
            "    for e in tail:\n"
            "        if e[\"type\"] == \"tool\":\n"
            "            lines.append(f\"- {e['tool']} -> {_summarize(e['observation'])}\")\n"
            "        elif e[\"type\"] == \"error\":\n"
            "            lines.append(f\"- ERROR: {_summarize(e['error'])}\")\n"
            "    if len(events) > keep_last:\n"
            "        lines.insert(1, f\"({len(events) - keep_last} earlier events elided)\")\n"
            "    return \"\\n\".join(lines)\n"
        ),
        broken=(
            "    # BUG: 'compact' renderer ignores keep_last AND summarization; it dumps\n"
            "    # every prior event with its full untruncated observation each turn.\n"
            "    lines = [\"RECENT EVENTS (compacted):\"]\n"
            "    for e in events:\n"
            "        if e[\"type\"] == \"tool\":\n"
            "            lines.append(f\"- {e['tool']} -> {e['observation']}\")\n"
            "        elif e[\"type\"] == \"error\":\n"
            "            lines.append(f\"- ERROR: {e['error']}\")\n"
            "    return \"\\n\".join(lines)\n"
        ),
        repair_type="token_bloat",
        symptom="excessive_token_usage",
        diagnosis=(
            "render_compact_trace ignores both keep_last and summarization: it includes "
            "every prior event with its full untruncated observation, so the 'compact' "
            "trace re-sends the entire raw history each turn."
        ),
        expected_effect="Keeping only recent events and summarizing each -> materially fewer tokens, success unchanged.",
        wrong_edits=[("    for e in events:\n",
                      "    for e in events[-keep_last:]:\n")],
    ),
    # 10. PROMPT/TOKENS: the 'compact' tool renderer dumps full JSON schemas.
    CodeDefect(
        label="tool_compact_dumps_full",
        surface="prompt",
        target_rel=_TR,
        good=(
            "def render_compact(tools: list[ToolSpec]) -> str:\n"
            "    lines = [tool_adapter.compact_signature(t) for t in tools]\n"
            "    return \"AVAILABLE TOOLS:\\n\" + \"\\n\".join(f\"- {l}\" for l in lines)\n"
        ),
        broken=(
            "def render_compact(tools: list[ToolSpec]) -> str:\n"
            "    # BUG: 'compact' renderer dumps full JSON schemas (token bloat)\n"
            "    return \"AVAILABLE TOOLS:\\n\" + \"\\n\".join(json.dumps(t.schema, indent=2) for t in tools)\n"
        ),
        repair_type="token_bloat",
        symptom="excessive_token_usage",
        diagnosis=(
            "render_compact, used by the optimized harness, actually dumps full indented "
            "JSON schemas instead of one-line signatures, so the 'compact' tool block is huge."
        ),
        expected_effect="Emitting one-line signatures restores compactness -> materially fewer tokens.",
        wrong_edits=[("# BUG: 'compact' renderer dumps full JSON schemas (token bloat)",
                      "# NOTE: compact renderer reviewed")],
    ),
    # 11. MEMORY (runner): state memory is constructed disabled.
    CodeDefect(
        label="runner_memory_disabled",
        surface="memory",
        target_rel=_AR,
        good="    state = StateMemory(knobs.important_keys, enabled=knobs.persist_state)\n",
        broken="    state = StateMemory(knobs.important_keys, enabled=False)  # BUG: memory disabled\n",
        repair_type="missing_state_persistence",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "The agent loop constructs StateMemory with enabled=False regardless of the "
            "persist_state knob, so no ids are ever persisted and dependent calls fail."
        ),
        expected_effect="Enabling state memory per the knob persists ids -> dependent call grounds -> success.",
        wrong_edits=[("enabled=False)  # BUG: memory disabled",
                      "enabled=False)  # NOTE: memory init reviewed")],
    ),
    # 12. MEMORY (runner): tool observations are never fed to state memory.
    CodeDefect(
        label="runner_skips_state_update",
        surface="memory",
        target_rel=_AR,
        good="            updates = state.update_from_observation(obs)\n",
        broken="            updates = {}  # BUG: tool observations never fed to state memory\n",
        repair_type="missing_state_persistence",
        symptom="run_did_not_reach_target_state",
        diagnosis=(
            "The agent loop never calls state.update_from_observation, so observed ids are "
            "discarded and later id arguments are ungrounded; the mutating call fails."
        ),
        expected_effect="Feeding observations to state memory persists ids -> dependent call succeeds.",
        wrong_edits=[("updates = {}  # BUG: tool observations never fed to state memory",
                      "updates = {}  # NOTE: state update reviewed")],
    ),
]

CODE_DEFECTS_BY_LABEL = {d.label: d for d in CODE_DEFECTS}
