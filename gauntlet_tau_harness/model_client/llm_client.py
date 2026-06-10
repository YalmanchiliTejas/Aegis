"""Model-client factory.

Picks a backend based on config and what's actually available:

  1. local_model.enabled        -> LocalTransformersClient
  2. provider == openai_compatible and an API key is set -> OpenAICompatibleClient
  3. otherwise (or provider == scripted) -> ScriptedClient (deterministic)

The ScriptedClient still runs the REAL tau2 environment and is graded by the
REAL DB-hash verifier, so the demo is fully runnable with no API key.
"""
from __future__ import annotations

import os

from .base import AgentAction, ScriptContext  # re-exported for convenience
from .scripted import ScriptedClient

__all__ = ["AgentAction", "ScriptContext", "build_client", "describe_client"]


def _has_api_key(cfg: dict) -> bool:
    env = cfg.get("model", {}).get("api_key_env", "OPENAI_API_KEY")
    return bool(os.environ.get(env))


def build_client(cfg: dict):
    model_cfg = cfg.get("model", {})
    provider = model_cfg.get("provider", "openai_compatible")

    if cfg.get("local_model", {}).get("enabled"):
        from .local_transformers import LocalTransformersClient

        return LocalTransformersClient(cfg)

    if provider == "scripted":
        return ScriptedClient(cfg)

    if provider in ("openai_compatible", "openai") and _has_api_key(cfg):
        from .openai_compatible import OpenAICompatibleClient

        try:
            return OpenAICompatibleClient(cfg)
        except Exception:
            return ScriptedClient(cfg)

    # No key / unknown provider -> deterministic scripted agent.
    return ScriptedClient(cfg)


def describe_client(client) -> str:
    return getattr(client, "model_name", client.__class__.__name__)
