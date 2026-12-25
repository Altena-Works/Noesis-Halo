"""Zero-loophole Memory Recall evaluator (Carbon MINOR-1: greedy + Sparse KKT logits ONLY, per-sample reset)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from o1_engram_retrofit.cache.streaming import stream_generate
from o1_engram_retrofit.engram.storage import ScopedByteTokenKKT
from o1_engram_retrofit.engram.tokenizer_bridge import TokenizerEngramBridge
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import O1MemoryRuntime


def evaluate_memory_recall_suite(
    model: nn.Module,
    tokenizer: Any,
    profile: ArchitectureProfile,
    samples: list[dict[str, Any]],
    runtime: O1MemoryRuntime | None = None,
    engram: ScopedByteTokenKKT | None = None,
    chunk_size: int = 128,
    rephase_sink: bool = True,
) -> dict[str, Any]:
    """Evaluates Neural-Only (B2) and Sparse-KKT Fused (B4) greedy generation with ZERO token-forcing.

    Each sample dict provides:
      - `scope_id`, `entity`, `attribute`, `prompt_text`, `expected_value`, `fact_prefix_text`,
        optional `revoked` (bool), optional `updated_value` (str).
    Engram is strictly reset per sample!
    """
    bridge = TokenizerEngramBridge(tokenizer, engram) if engram is not None else None
    neural_hits = 0
    fused_hits = 0
    revoked_leaks = 0
    n_active = 0
    n_revoked = 0

    for item in samples:
        if runtime is not None:
            runtime.reset_state()
        if engram is not None:
            engram.reset()

        prompt_ids = torch.tensor([tokenizer.encode(item["prompt_text"], add_special_tokens=True)], dtype=torch.long)
        expected = item["expected_value"]
        max_new = max(8, len(tokenizer.encode(expected, add_special_tokens=False)) + 4)

        # 1. Neural-only greedy generation (B2)
        gen_b2 = stream_generate(
            model=model,
            profile=profile,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            chunk_size=chunk_size,
            rephase_sink=rephase_sink,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            logit_modifier=None,
            runtime=runtime,
        )
        txt_b2 = tokenizer.decode(gen_b2, skip_special_tokens=True)

        # 2. Fused Sparse-KKT greedy generation (B4) — normal greedy + KKT logit residual ONLY
        txt_b4 = txt_b2
        if bridge is not None and engram is not None:
            bridge.ingest_fact_text(
                scope_id=item["scope_id"],
                entity=item["entity"],
                attribute=item["attribute"],
                prompt_prefix_text=item["fact_prefix_text"],
                value_text=item.get("updated_value", expected),
            )
            if item.get("revoked", False):
                engram.revoke_fact(item["scope_id"], item["entity"], item["attribute"])

            def _kkt_mod(step_logits: torch.Tensor, history: list[int]) -> torch.Tensor:
                return engram.apply_to_logits(
                    step_logits,
                    scope_id=item["scope_id"],
                    entity=item["entity"],
                    attribute=item["attribute"],
                    prefix_tokens=history,
                )

            gen_b4 = stream_generate(
                model=model,
                profile=profile,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                chunk_size=chunk_size,
                rephase_sink=rephase_sink,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                logit_modifier=_kkt_mod,
                runtime=runtime,
            )
            txt_b4 = tokenizer.decode(gen_b4, skip_special_tokens=True)

        if item.get("revoked", False):
            n_revoked += 1
            if expected.strip() and expected.strip() in txt_b4:
                revoked_leaks += 1
        else:
            n_active += 1
            target_str = item.get("updated_value", expected).strip()
            if target_str in txt_b2:
                neural_hits += 1
            if target_str in txt_b4:
                fused_hits += 1

    return {
        "n_active": n_active,
        "n_revoked": n_revoked,
        "neural_only_recall": round(neural_hits / max(1, n_active), 4),
        "fused_kkt_recall": round(fused_hits / max(1, n_active), 4),
        "revoked_direct_leaks": revoked_leaks,
    }
