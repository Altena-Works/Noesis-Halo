"""Carbon CRITICAL-4 Chunked lm_head (M=256..512) + Exact Log-Domain Tail KL & Distillation Losses."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.discovery import apply_native_logit_postproc, resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile


@dataclass(frozen=True)
class LossWeights:
    kd: float = 1.0
    ce: float = 0.20
    hidden: float = 0.10
    nce: float = 0.05
    anchor: float = 1.0
    salience: float = 0.05
    angle_reg: float = 1e-3
    salience_target: float = 0.15


def log_domain_tail_kl(
    student_logits_fp32: torch.Tensor,   # [M, V]
    teacher_top_ids: torch.Tensor,       # [M, K] long
    teacher_log_p_top: torch.Tensor,     # [M, K] fp32
    teacher_log_p_tail: torch.Tensor,    # [M] fp32
) -> torch.Tensor:
    """Carbon CRITICAL-4: Exact log-domain Tail KL with zero cancellation, zero NaN, bounded [-1, 1] grad."""
    z_top = student_logits_fp32.gather(1, teacher_top_ids)  # [M, K]
    lse_top = torch.logsumexp(z_top, dim=-1)                # [M]
    z_tail_masked = student_logits_fp32.scatter(1, teacher_top_ids, float("-inf"))
    lse_tail = torch.logsumexp(z_tail_masked, dim=-1)       # [M]
    lse_all = torch.logaddexp(lse_top, lse_tail)            # [M]

    log_q_top = z_top - lse_all.unsqueeze(-1)
    log_q_tail = lse_tail - lse_all

    p_top = torch.exp(teacher_log_p_top)
    p_tail = torch.exp(teacher_log_p_tail)

    kl_top = (p_top * (teacher_log_p_top - log_q_top)).sum(dim=-1)
    kl_tail = torch.where(
        torch.isfinite(teacher_log_p_tail) & (p_tail > 0.0),
        p_tail * (teacher_log_p_tail - log_q_tail),
        torch.zeros_like(p_tail),
    )
    return (kl_top + kl_tail).clamp(min=0.0)


def compute_chunked_distillation_loss(
    model: nn.Module,
    profile: ArchitectureProfile,
    u_pred: torch.Tensor,               # [B, T, D] from NoesisSidecar
    u_bounded: torch.Tensor,            # [B, T, D] frozen bounded final hidden
    u_teacher: torch.Tensor,            # [B, T, D] frozen full teacher final hidden
    input_ids: torch.Tensor,            # [B, T]
    teacher_top_ids: torch.Tensor,      # [B, T-1, K]
    teacher_log_p_top: torch.Tensor,    # [B, T-1, K]
    teacher_log_p_tail: torch.Tensor,   # [B, T-1]
    g_sal: torch.Tensor,                # [B, T, h_slow]
    nce_loss: torch.Tensor,
    angle_reg: torch.Tensor,
    window_size: int,
    sink_size: int,
    weights: LossWeights | None = None,
    chunk_tokens: int = 256,
) -> dict[str, torch.Tensor]:
    """Computes chunked FinalNorm -> lm_head -> native postproc -> Log-Domain Tail KL + CE + auxiliary losses.

    Only computes logits over active evicted positions `t in [W + S, T - 2]` to maximize throughput and keep
    peak VRAM tiny even for Gemma-3 (V=262,144).
    """
    w = weights or LossWeights()
    B, T, D = u_pred.shape
    t_start = min(window_size + sink_size, T - 1)

    final_norm = resolve_module(model, profile.final_norm_path) if profile.final_norm_path else nn.Identity()
    lm_head = resolve_module(model, profile.lm_head_path) if profile.lm_head_path else model.get_output_embeddings()

    # Active evicted token positions for next-token prediction: t in [t_start, T - 2]
    n_active_t = max(0, (T - 1) - t_start)
    if n_active_t > 0:
        u_act = u_pred[:, t_start : T - 1, :].reshape(-1, D)
        tgt_act = input_ids[:, t_start + 1 : T].reshape(-1)
        top_ids_act = teacher_top_ids[:, t_start : T - 1, :].reshape(-1, teacher_top_ids.shape[-1])
        lp_top_act = teacher_log_p_top[:, t_start : T - 1, :].reshape(-1, teacher_log_p_top.shape[-1])
        lp_tail_act = teacher_log_p_tail[:, t_start : T - 1].reshape(-1)

        total_m = u_act.shape[0]
        kd_sum = u_pred.new_zeros((), dtype=torch.float32)
        ce_sum = u_pred.new_zeros((), dtype=torch.float32)

        for ms in range(0, total_m, chunk_tokens):
            me = min(total_m, ms + chunk_tokens)
            h_chunk = final_norm(u_act[ms:me])
            z_chunk = lm_head(h_chunk)
            z_chunk = apply_native_logit_postproc(z_chunk, profile).float()

            kd_c = log_domain_tail_kl(
                z_chunk,
                top_ids_act[ms:me],
                lp_top_act[ms:me],
                lp_tail_act[ms:me],
            )
            ce_c = F.cross_entropy(z_chunk, tgt_act[ms:me], reduction="sum")
            kd_sum = kd_sum + kd_c.sum()
            ce_sum = ce_sum + ce_c

        loss_kd = kd_sum / float(total_m)
        loss_ce = ce_sum / float(total_m)

        # Cosine hidden alignment over active evicted positions
        u_p_f = u_pred[:, t_start : T - 1, :].float()
        u_t_f = u_teacher[:, t_start : T - 1, :].float()
        loss_hidden = (1.0 - F.cosine_similarity(u_p_f, u_t_f, dim=-1)).mean()
    else:
        loss_kd = u_pred.new_zeros((), dtype=torch.float32)
        loss_ce = u_pred.new_zeros((), dtype=torch.float32)
        loss_hidden = u_pred.new_zeros((), dtype=torch.float32)

    # Short-context anchor over t < W + S (strictly 0.0 under Vector-Cayley hard mask!)
    if t_start > 0:
        diff_sc = (u_pred[:, :t_start, :].float() - u_bounded[:, :t_start, :].float()).pow(2).sum(dim=-1)
        denom_sc = u_bounded[:, :t_start, :].float().pow(2).sum(dim=-1) + 1e-6
        loss_anchor = (diff_sc / denom_sc).mean()
    else:
        loss_anchor = u_pred.new_zeros((), dtype=torch.float32)

    # Salience regularization over t > 0
    if g_sal.shape[1] > 1:
        loss_sal = (g_sal[:, 1:, :].float().mean() - w.salience_target).pow(2)
    else:
        loss_sal = u_pred.new_zeros((), dtype=torch.float32)

    loss_nce = nce_loss.float()
    loss_ang = angle_reg.float()

    total = (
        w.kd * loss_kd
        + w.ce * loss_ce
        + w.hidden * loss_hidden
        + w.nce * loss_nce
        + w.anchor * loss_anchor
        + w.salience * loss_sal
        + w.angle_reg * loss_ang
    )
    return {
        "total": total,
        "kd": loss_kd.detach(),
        "ce": loss_ce.detach(),
        "hidden": loss_hidden.detach(),
        "nce": loss_nce.detach(),
        "anchor": loss_anchor.detach(),
        "salience": loss_sal.detach(),
        "angle_reg": loss_ang.detach(),
    }
