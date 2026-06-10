"""Token counting + per-run token profiling.

Uses tiktoken when available, otherwise a ~4-chars-per-token heuristic. The
profiler aggregates per-run token stats and, importantly, the *repeated context
ratio* and *largest repeated blocks*, which is how token bloat shows up.
"""
from __future__ import annotations

import hashlib
from collections import Counter

_ENC = None
_TRIED = False


def _encoder():
    global _ENC, _TRIED
    if _TRIED:
        return _ENC
    _TRIED = True
    try:
        import tiktoken

        _ENC = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _ENC = None
    return _ENC


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def profile_run(records: list[dict]) -> dict:
    """Aggregate a token profile from a list of StepRecord dicts."""
    prompt = sum(r.get("prompt_tokens", 0) for r in records)
    completion = sum(r.get("completion_tokens", 0) for r in records)
    tool_out = sum(r.get("tool_output_tokens", 0) for r in records)
    total = prompt + completion + tool_out

    # Repeated context: how much of the prompt text is duplicated across steps.
    block_counts: Counter = Counter()
    block_tokens: dict[str, int] = {}
    for r in records:
        text = r.get("prompt_text", "") or r.get("prompt_summary", "")
        for block in _blocks(text):
            h = hashlib.md5(block.encode()).hexdigest()
            block_counts[h] += 1
            block_tokens.setdefault(h, count_tokens(block))

    repeated_tokens = sum(
        block_tokens[h] * (c - 1) for h, c in block_counts.items() if c > 1
    )
    largest = sorted(
        ((block_tokens[h], c) for h, c in block_counts.items() if c > 1),
        reverse=True,
    )[:3]
    repeated_ratio = round(repeated_tokens / prompt, 4) if prompt else 0.0

    return {
        "total_tokens": total,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tool_output_tokens": tool_out,
        "repeated_context_ratio": repeated_ratio,
        "repeated_tokens": repeated_tokens,
        "largest_repeated_blocks": [
            {"tokens": tk, "repeats": c} for tk, c in largest
        ],
    }


def _blocks(text: str) -> list[str]:
    # Split into paragraph-ish blocks to detect repeated policy/tool dumps.
    return [b.strip() for b in text.split("\n\n") if len(b.strip()) > 40]
