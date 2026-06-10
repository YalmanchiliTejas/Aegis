"""Pydantic schemas for the repair-data pipeline.

These are the typed contracts that flow through the whole system:

    TraceRepairBundle  -- the X (prompt): a failed/inefficient run, answer-free.
    RepairOutput       -- the Y (target): a typed, minimal harness/config repair.
    CandidateRecord    -- a proposed repair (teacher / synthetic / student).
    VerificationResult -- the outcome of re-running the task with the repair.

Crucial invariant: a bundle must NOT contain the fix. Patches live only in
RepairOutput / CandidateRecord (the dataset's output/chosen/rejected), never in
the bundle, or the dataset would leak its own answer.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Bundle (the prompt)                                                          #
# --------------------------------------------------------------------------- #
class FailureReport(BaseModel):
    primary: str
    labels: list[str] = Field(default_factory=list)
    reasons: dict[str, str] = Field(default_factory=dict)
    success: bool = False


class TokenProfile(BaseModel):
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_output_tokens: int = 0
    repeated_context_ratio: float = 0.0
    repeated_tokens: int = 0
    largest_repeated_blocks: list[dict] = Field(default_factory=list)


class HarnessFile(BaseModel):
    path: str
    content: str


class TraceRepairBundle(BaseModel):
    workflow_id: str
    benchmark: str
    domain: str
    task_id: str
    workflow_goal: str
    tool_schemas: list[dict] = Field(default_factory=list)
    compact_trace: list[dict] = Field(default_factory=list)
    state_diff: dict = Field(default_factory=dict)
    failure_report: FailureReport
    token_profile: TokenProfile
    relevant_harness_files: list[HarnessFile] = Field(default_factory=list)
    allowed_repair_scope: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Repair (the target)                                                          #
# --------------------------------------------------------------------------- #
class CodePatch(BaseModel):
    path: str
    unified_diff: str
    description: str = ""


class RepairOutput(BaseModel):
    diagnosis: str
    repair_type: str
    patches: list[CodePatch] = Field(default_factory=list)
    config_changes: dict[str, Any] = Field(default_factory=dict)
    regression_eval: Optional[str] = None
    expected_effect: str = ""
    risk_checks: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Candidate + verification                                                     #
# --------------------------------------------------------------------------- #
SourceType = Literal[
    "teacher_verified_patch",
    "synthetic_baseline_optimized",
    "student_attempt",
    "noop_rejected",
]


class VerificationResult(BaseModel):
    accepted: bool = False
    success_before: bool = False
    success_after: bool = False
    tokens_before: int = 0
    tokens_after: int = 0
    token_reduction_percent: float = 0.0
    tool_calls_before: int = 0
    tool_calls_after: int = 0
    regression_passed: bool = True
    rejection_reason: Optional[str] = None
    risk_flags: list[str] = Field(default_factory=list)


class CandidateRecord(BaseModel):
    candidate_id: str
    workflow_id: str
    bundle_path: str
    source: SourceType
    teacher: Optional[str] = None
    patch_diff: str = ""
    changed_files: list[str] = Field(default_factory=list)
    repair_output: RepairOutput
    verification: Optional[VerificationResult] = None
