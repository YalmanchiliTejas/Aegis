"""Shared helpers: config loading, path resolution, JSON IO, ids."""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

# Repo root = parent of the gauntlet_tau_harness package directory.
PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
DATA_DIR = PKG_DIR / "data"


def load_env(*extra_paths: str | os.PathLike) -> None:
    """Load KEY=VALUE pairs from .env files into os.environ (without overriding
    vars already set in the shell). Searches the repo root, the package dir, the
    CWD, and any extra paths. Zero-dependency; `export ` prefixes and surrounding
    quotes are tolerated."""
    seen = set()
    candidates = [REPO_ROOT / ".env", PKG_DIR / ".env", Path.cwd() / ".env",
                  *(Path(p) for p in extra_paths)]
    for path in candidates:
        try:
            path = path.resolve()
        except Exception:
            continue
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def load_config(path: str | os.PathLike) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("_config_path", str(Path(path).resolve()))
    return cfg


def resolve_benchmark_root(cfg: dict) -> Path:
    """benchmark_root is relative to the package dir (config lives there)."""
    root = cfg.get("benchmark_root") or "../tau2-bench"
    p = Path(root)
    if not p.is_absolute():
        p = (PKG_DIR / p).resolve()
    return p


def new_run_id(prefix: str = "run") -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{ts}-{uuid.uuid4().hex[:6]}"


def write_json(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def write_jsonl(path: str | os.PathLike, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


def _json_default(o: Any):
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if hasattr(o, "__dict__"):
        return o.__dict__
    return str(o)


@dataclass
class StepRecord:
    """One agent step's worth of telemetry, consumed by the trace logger."""

    step: int
    message_type: str  # system | agent | tool | user | final
    model_name: str = ""
    prompt_summary: str = ""
    prompt_text: str = ""
    output_text: str = ""
    tool_name: Optional[str] = None
    tool_args: dict = field(default_factory=dict)
    tool_result_summary: str = ""
    tool_result_full: str = ""
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_output_tokens: int = 0
    repeated_context: bool = False
    invalid_tool_call: bool = False
    repeated_tool_call: bool = False
    state_updates: dict = field(default_factory=dict)
    latency_s: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "message_type": self.message_type,
            "model_name": self.model_name,
            "prompt_summary": self.prompt_summary,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result_summary": self.tool_result_summary,
            "error": self.error,
            "token_estimate": self.prompt_tokens + self.completion_tokens + self.tool_output_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tool_output_tokens": self.tool_output_tokens,
            "repeated_context": self.repeated_context,
            "invalid_tool_call": self.invalid_tool_call,
            "repeated_tool_call": self.repeated_tool_call,
            "state_updates": self.state_updates,
            "latency_s": round(self.latency_s, 4),
            "timestamp": self.timestamp,
        }
