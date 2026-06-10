"""The single agent loop shared by baseline and optimized harnesses.

Given a task, a model client, and a knob set, it runs the agent against a fresh
REAL tau2 environment, logs a per-step trace, and grades the run with the final
verifier (DB hash for strict, agent-trust for weak). Baseline vs optimized is
purely a difference in knobs + which prompt builder is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..adapters import tool_adapter
from ..adapters.tau_adapter import TaskSpec, TauEnvironment
from ..model_client.base import ScriptContext
from ..tracing import token_profiler
from ..common import StepRecord
from .knobs import Knobs
from .prompt_builder import build_prompt
from .state_memory import StateMemory
from .retry_policy import RetryPolicy, validate_call
from . import final_verifier, context_policy


@dataclass
class RunResult:
    task_id: str
    workflow_id: str
    domain: str
    mode: str
    model_name: str
    success: bool
    verification_method: str
    agent_claimed_success: bool
    final_answer: str
    db_hash: str
    target_hash: str
    records: list[dict] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    goal: str = ""
    tool_schemas: list[dict] = field(default_factory=list)


def run_task(
    *,
    cfg: dict,
    task: TaskSpec,
    env: TauEnvironment,
    client,
    knobs: Knobs,
    mode: str,
) -> RunResult:
    policy = env.get_policy()
    tools = env.list_tools()
    # Tool-availability defect: hide excluded tools from the agent + validation
    # (models a wrong/missing tool schema). The env still has them.
    if knobs.excluded_tools:
        excluded = set(knobs.excluded_tools)
        tools = [t for t in tools if t.name not in excluded]
    tbn = tool_adapter.tools_by_name(tools)
    state = StateMemory(knobs.important_keys, enabled=knobs.persist_state)
    retry = RetryPolicy(knobs.prevent_repeated_calls, knobs.max_repeated_calls)

    max_steps = int(cfg.get("run", {}).get("max_steps", 20))
    events: list[dict] = []
    records: list[StepRecord] = []
    final_text = ""
    action_idx = 0
    model_name = ""
    retries_for_action: dict[int, int] = {}

    for step in range(max_steps):
        messages, active, grounding = build_prompt(
            knobs, task=task, policy=policy, tools=tools, events=events, state_memory=state
        )
        ctx = ScriptContext(
            step_idx=action_idx,
            reference_actions=task.reference_actions,
            user_instruction=task.goal,
            grounding=grounding,
        )
        action = client.step(messages, active, ctx)
        model_name = action.model_name or model_name
        prompt_text = "\n\n".join(m["content"] for m in messages)
        rec = StepRecord(
            step=step,
            message_type="agent",
            model_name=action.model_name,
            prompt_summary=_summary(prompt_text),
            prompt_text=prompt_text,
            output_text=action.raw_output,
            prompt_tokens=action.prompt_tokens or token_profiler.count_tokens(prompt_text),
            completion_tokens=action.completion_tokens
            or token_profiler.count_tokens(action.raw_output),
            latency_s=action.latency_s,
            repeated_context=_has_repeat(prompt_text, records),
        )

        if action.kind == "final":
            rec.message_type = "final"
            rec.output_text = action.final_text
            final_text = action.final_text
            records.append(rec)
            break

        name, args = action.tool_name, dict(action.tool_args or {})
        rec.tool_name = name
        rec.tool_args = args

        count = retry.record(name, args)
        rec.repeated_tool_call = count > 1

        # Naive retry defect: re-issue the same failing call up to retry_ungrounded
        # times before moving on (produces repeated_failed_action).
        def _advance(failed: bool) -> int:
            if (failed and knobs.retry_ungrounded > 0
                    and retries_for_action.get(action_idx, 0) < knobs.retry_ungrounded):
                retries_for_action[action_idx] = retries_for_action.get(action_idx, 0) + 1
                return action_idx  # repeat the same reference action
            return action_idx + 1

        val_err = validate_call(name, args, tbn)
        if val_err:
            rec.invalid_tool_call = True
            rec.error = val_err
            rec.tool_result_summary = f"INVALID: {val_err}"
            events.append({"type": "error", "step": step, "error": val_err})
            records.append(rec)
            action_idx = _advance(True)
            continue

        if retry.should_block(name, args):
            rec.error = "blocked: repeated failing call"
            rec.tool_result_summary = "BLOCKED (repeated)"
            events.append({"type": "error", "step": step, "error": rec.error})
            records.append(rec)
            action_idx += 1
            continue

        obs, err = env.use_tool(name, **args)
        if err:
            rec.error = err
            rec.tool_result_summary = f"ERROR: {err}"
            events.append({"type": "error", "step": step, "error": err})
            records.append(rec)
            action_idx = _advance(True)
            continue
        else:
            rec.message_type = "tool"
            rec.tool_result_full = obs
            rec.tool_result_summary = _summary(obs)
            rec.tool_output_tokens = token_profiler.count_tokens(obs)
            updates = state.update_from_observation(obs)
            rec.state_updates = updates
            events.append(
                {"type": "tool", "step": step, "tool": name, "args": args, "observation": obs}
            )
        records.append(rec)
        action_idx += 1

    db_hash = env.get_db_hash()
    outcome = final_verifier.verify(
        strict=knobs.strict_final_verifier,
        db_hash=db_hash,
        target_hash=task.target_hash,
        agent_final_text=final_text,
    )
    # Headline success is ALWAYS ground truth (real tau2 DB hash). The verifier's
    # own opinion is tracked separately so a weak verifier that trusts the agent
    # surfaces as `hallucinated_success` rather than inflating success_rate.
    ground_truth = db_hash == task.target_hash
    reported_success = outcome.success
    hallucinated = reported_success and not ground_truth

    rec_dicts = [r.to_dict() for r in records]
    profile = token_profiler.profile_run([{**d, "prompt_text": r.prompt_text}
                                          for d, r in zip(rec_dicts, records)])
    metrics = _compute_metrics(rec_dicts, ground_truth, outcome, profile, hallucinated, reported_success)

    return RunResult(
        task_id=task.id,
        workflow_id=task.workflow_id,
        domain=task.domain,
        mode=mode,
        model_name=model_name,
        success=ground_truth,
        verification_method=outcome.method,
        agent_claimed_success=outcome.agent_claimed_success,
        final_answer=final_text,
        db_hash=db_hash,
        target_hash=task.target_hash,
        records=rec_dicts,
        final_state=state.snapshot(),
        metrics=metrics,
        goal=task.goal,
        tool_schemas=[t.schema for t in tools],
    )


def _compute_metrics(records, ground_truth, outcome, profile, hallucinated, reported_success):
    tool_calls = sum(1 for r in records if r.get("tool_name"))
    invalid = sum(1 for r in records if r.get("invalid_tool_call"))
    repeated = sum(1 for r in records if r.get("repeated_tool_call"))
    errors = sum(1 for r in records if r.get("error"))
    return {
        "success": ground_truth,
        "reported_success": reported_success,
        "hallucinated_success": hallucinated,
        "verification_method": outcome.method,
        "agent_claimed_success": outcome.agent_claimed_success,
        "db_hash": outcome.db_hash,
        "target_hash": outcome.target_hash,
        "steps": len(records),
        "tool_calls": tool_calls,
        "invalid_tool_calls": invalid,
        "repeated_tool_calls": repeated,
        "error_steps": errors,
        "total_tokens": profile["total_tokens"],
        "prompt_tokens": profile["prompt_tokens"],
        "completion_tokens": profile["completion_tokens"],
        "tool_output_tokens": profile["tool_output_tokens"],
        "repeated_context_ratio": profile["repeated_context_ratio"],
        "token_profile": profile,
    }


def _summary(text: str, limit: int = 200) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def _has_repeat(prompt_text: str, records: list[StepRecord]) -> bool:
    if not records:
        return False
    prev = records[-1].prompt_text
    if not prev:
        return False
    # crude overlap signal used for the per-step repeated_context flag
    return prompt_text[:500] == prev[:500]
