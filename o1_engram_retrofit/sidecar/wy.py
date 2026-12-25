"""Pure FP32 Log-Space Chunked WY Gated Delta-Rule + Sequential FP32 Oracle (Carbon MAJOR-2).

Enforces log-space inter-chunk decay ratio `exp((g_end - g).clamp(max=0.0))` and exact
`masked_fill(~causal, -inf).exp()` to eliminate silent linear-gamma clamping corruption.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class WYPreparedState:
    """Reusable chunkwise WY state context enabling zero-recompute Dual-Read."""
    kc: torch.Tensor          # [B, H, Nc, Bc, dk] FP32
    gamma: torch.Tensor       # [B, H, Nc, Bc] FP32
    decay_causal: torch.Tensor  # [B, H, Nc, Bc, Bc] FP32
    S_chunks: torch.Tensor    # [B, H, Nc, dv, dk] FP32 (pre-chunk S_{c-1})
    U_chunks: torch.Tensor    # [B, H, Nc, Bc, dv] FP32
    orig_T: int
    chunk_size: int
    out_dtype: torch.dtype


def gated_delta_rule_prepare_state(
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[WYPreparedState, torch.Tensor]:
    """Pure FP32 log-space chunkwise WY state preparation.

    Args:
        k: [B, H, T, dk]
        v: [B, H, T, dv]
        alpha: [B, H, T] in (0, 1]
        beta: [B, H, T] in [0, 2]
        h0: optional initial state [B, H, dv, dk] FP32
        chunk_size: WY chunk length (default 32)

    Returns:
        (WYPreparedState, final_state [B, H, dv, dk] FP32)
    """
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    out_dtype = v.dtype
    pad = (-T) % chunk_size
    if pad > 0:
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    Tp = k.shape[2]
    Nc = Tp // chunk_size
    Bc = chunk_size

    kc = k.float().view(B, H, Nc, Bc, dk)
    vc = v.float().view(B, H, Nc, Bc, dv)
    ac = alpha.float().view(B, H, Nc, Bc).clamp(1e-4, 1.0)
    bc = beta.float().view(B, H, Nc, Bc)

    # Strict log-space cumulative decay (never linear gamma division!)
    g = torch.cumsum(torch.log(ac), dim=-1)  # [B, H, Nc, Bc]
    gamma = torch.exp(g)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, Nc, Bc, Bc], <= 0 on lower triangle

    mask_strict = torch.tril(torch.ones(Bc, Bc, device=k.device, dtype=torch.bool), diagonal=-1)
    mask_causal = torch.tril(torch.ones(Bc, Bc, device=k.device, dtype=torch.bool), diagonal=0)
    decay_strict = diff.masked_fill(~mask_strict, float("-inf")).exp()
    decay_causal = diff.masked_fill(~mask_causal, float("-inf")).exp()

    KK = torch.matmul(kc, kc.transpose(-2, -1))
    eye = torch.eye(Bc, device=k.device, dtype=torch.float32)
    M = eye + (bc.unsqueeze(-1) * decay_strict * KK)
    U_loc = torch.linalg.solve_triangular(M, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True)
    W_loc = torch.linalg.solve_triangular(M, (bc * gamma).unsqueeze(-1) * kc, upper=False, unitriangular=True)

    g_end = g[..., -1:]
    gamma_end = gamma[..., -1:]
    k_decay_to_end = torch.exp((g_end - g).clamp(max=0.0)).unsqueeze(-1) * kc

    S = torch.zeros(B, H, dv, dk, device=k.device, dtype=torch.float32) if h0 is None else h0.float().clone()
    S_list: list[torch.Tensor] = []
    U_list: list[torch.Tensor] = []

    for c in range(Nc):
        S_list.append(S)
        U_c = U_loc[:, :, c] - torch.matmul(W_loc[:, :, c], S.transpose(-2, -1))
        U_list.append(U_c)
        S = gamma_end[:, :, c].unsqueeze(-1) * S + torch.matmul(U_c.transpose(-2, -1), k_decay_to_end[:, :, c])

    state_ctx = WYPreparedState(
        kc=kc,
        gamma=gamma,
        decay_causal=decay_causal,
        S_chunks=torch.stack(S_list, dim=2),
        U_chunks=torch.stack(U_list, dim=2),
        orig_T=T,
        chunk_size=Bc,
        out_dtype=out_dtype,
    )
    return state_ctx, S


def gated_delta_rule_readout(
    q: torch.Tensor,
    state_ctx: WYPreparedState,
) -> torch.Tensor:
    """Reads `y_t = S_t q_t` from a prepared WY state context (supports 2-hop Dual-Read with 0 extra state)."""
    B, H, T, dk = q.shape
    Bc = state_ctx.chunk_size
    pad = (-T) % Bc
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
    Nc = q.shape[2] // Bc
    qc = q.float().view(B, H, Nc, Bc, dk)

    QK_dec = torch.matmul(qc, state_ctx.kc.transpose(-2, -1)) * state_ctx.decay_causal
    o_prev = torch.matmul(state_ctx.gamma.unsqueeze(-1) * qc, state_ctx.S_chunks.transpose(-2, -1))
    o_intra = torch.matmul(QK_dec, state_ctx.U_chunks)
    out = (o_prev + o_intra).reshape(B, H, Nc * Bc, -1)[:, :, : state_ctx.orig_T, :]
    return out.to(state_ctx.out_dtype)


def gated_delta_rule_wy_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor | None = None,
    chunk_size: int = 32,
    return_final_state: bool = False,
):
    """Exact pure-FP32 log-space chunkwise WY Gated Delta-Rule."""
    state_ctx, S_final = gated_delta_rule_prepare_state(k, v, alpha, beta, h0=h0, chunk_size=chunk_size)
    out = gated_delta_rule_readout(q, state_ctx)
    if return_final_state:
        return out, S_final
    return out


def gated_delta_rule_sequential_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential FP32 O(1)-state Oracle matching Noesis reference.py:
        S_bar = alpha_t * S_{t-1}
        d_t   = beta_t * (v_t - S_bar @ k_t)
        S_t   = S_bar + d_t @ k_t^T
        y_t   = S_t @ q_t
    """
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32) if h0 is None else h0.float().clone()
    outs: list[torch.Tensor] = []
    for t in range(T):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        at = alpha[:, :, t].float().clamp(1e-4, 1.0).unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].float().unsqueeze(-1)
        S = at * S
        sk = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
        u = bt * (vt - sk)
        S = S + torch.matmul(u.unsqueeze(-1), kt.unsqueeze(-2))
        outs.append(torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(outs, dim=2).to(v.dtype), S
