"""Safety guards: PPL explosion guard, frozen backbone verification, topology validation."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from o1_engram_retrofit.profile import ArchitectureProfile


@dataclass(frozen=True)
class ExplosionGuardConfig:
    max_rel_ppl_all: float = 0.15   # +15% 0-shot / post-train ceiling
    max_rel_ppl_late: float = 0.20  # +20% late-position ceiling
    max_consecutive_explosions: int = 2


@dataclass(frozen=True)
class GuardVerdict:
    passed: bool
    exploded: bool
    reason: str
    rel_ppl_all: float
    rel_ppl_late: float | None = None


def check_ppl_guard(
    candidate_ppl_all: float,
    full_ppl_all: float,
    candidate_ppl_late: float | None = None,
    full_ppl_late: float | None = None,
    cfg: ExplosionGuardConfig | None = None,
) -> GuardVerdict:
    cfg = cfg or ExplosionGuardConfig()
    vals = [candidate_ppl_all, full_ppl_all]
    if candidate_ppl_late is not None:
        vals.append(candidate_ppl_late)
    if full_ppl_late is not None:
        vals.append(full_ppl_late)
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        return GuardVerdict(
            passed=False,
            exploded=True,
            reason="NON_FINITE_PPL",
            rel_ppl_all=float("inf"),
            rel_ppl_late=float("inf") if candidate_ppl_late is not None else None,
        )

    rel_all = (candidate_ppl_all - full_ppl_all) / full_ppl_all
    rel_late = None
    if candidate_ppl_late is not None and full_ppl_late is not None:
        rel_late = (candidate_ppl_late - full_ppl_late) / full_ppl_late

    if rel_all > cfg.max_rel_ppl_all:
        return GuardVerdict(
            passed=False,
            exploded=True,
            reason=f"PPL_ALL_EXPLOSION ({rel_all * 100.0:+.2f}% > +{cfg.max_rel_ppl_all * 100.0:.1f}%)",
            rel_ppl_all=rel_all,
            rel_ppl_late=rel_late,
        )
    if rel_late is not None and rel_late > cfg.max_rel_ppl_late:
        return GuardVerdict(
            passed=False,
            exploded=True,
            reason=f"PPL_LATE_EXPLOSION ({rel_late * 100.0:+.2f}% > +{cfg.max_rel_ppl_late * 100.0:.1f}%)",
            rel_ppl_all=rel_all,
            rel_ppl_late=rel_late,
        )
    return GuardVerdict(
        passed=True,
        exploded=False,
        reason="OK",
        rel_ppl_all=rel_all,
        rel_ppl_late=rel_late,
    )


def validate_topology(profile: ArchitectureProfile) -> None:
    if not profile.supported:
        raise ValueError(
            f"Unsupported topology for {profile.model_id}: {list(profile.rejection_reasons)}"
        )
    if profile.num_layers == 0:
        raise ValueError(f"Zero decoder layers discovered for {profile.model_id}")
    if any(l.kind == "hybrid_unknown" for l in profile.layers):
        raise ValueError(f"Unclassified hybrid layer in {profile.model_id}")
    if profile.mask_contract == "unknown":
        raise ValueError(f"Unknown mask_contract for {profile.model_id}")


def snapshot_backbone_hashes(model: nn.Module) -> dict[str, str]:
    """Exact bit-level SHA-256 digest of every frozen backbone parameter."""
    hashes: dict[str, str] = {}
    for name, p in model.named_parameters():
        if p.is_meta:
            hashes[name] = f"meta:{tuple(p.shape)}:{p.dtype}"
            continue
        raw = p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def verify_backbone_unchanged(
    model: nn.Module,
    before_hashes: dict[str, str],
) -> dict[str, Any]:
    """Verifies 0-bit diff on every backbone parameter and 0 trainable backbone params."""
    changed: list[str] = []
    trainable: list[str] = []
    attention_changed: list[str] = []
    seen = set()

    for name, p in model.named_parameters():
        seen.add(name)
        if p.requires_grad:
            trainable.append(name)
        if name not in before_hashes:
            changed.append(f"ADDED:{name}")
            continue
        if p.is_meta:
            cur = f"meta:{tuple(p.shape)}:{p.dtype}"
        else:
            cur = hashlib.sha256(
                p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            ).hexdigest()
        if cur != before_hashes[name]:
            changed.append(name)
            if "attn" in name.lower():
                attention_changed.append(name)

    missing = [k for k in before_hashes if k not in seen]
    for m in missing:
        changed.append(f"REMOVED:{m}")

    return {
        "passed": len(changed) == 0 and len(trainable) == 0 and len(attention_changed) == 0,
        "num_params_checked": len(before_hashes),
        "changed_params": changed,
        "attention_changed_params": attention_changed,
        "trainable_backbone_params": trainable,
    }
