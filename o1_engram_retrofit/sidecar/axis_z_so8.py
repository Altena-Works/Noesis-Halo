"""Axis Z: Double-Householder SO(8) Non-Abelian Ordered State Memory (Carbon CRITICAL-2 & MAJOR-1).

Key invariants:
  - NO internal input residual skip (`u + ...`) — pure memory delta only!
  - Baseline h0 readout subtracted: `Delta Z_t = tanh(gamma) * (out_norm(ro_out(z(h_t))) - out_norm(ro_out(z(h_0))))`
    so `h_t == h_0 => Delta Z_t == 0` identically.
  - Zero-vector safe Householder reflections: `||a|| < 1e-12 => H(a) = I` (exact identity).
  - Eviction-aware delayed write: runs `to_u(in_norm(x_j))` on original causal stream, masks `j < S`
    to zero (identity rotation), then right-shifts by `W`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.native.kernels import so8_scan_fwd_native


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def _safe_householder(u: torch.Tensor) -> torch.Tensor:
    """Computes H(u) = I - 2 * u_hat u_hat^T in FP32 with exact identity when ||u|| < 1e-12."""
    uf = u.float()
    sq = (uf * uf).sum(dim=-1, keepdim=True)
    active = sq > 1e-24
    safe_sq = torch.where(active, sq, torch.ones_like(sq))
    u_hat = torch.where(active, uf * torch.rsqrt(safe_sq), torch.zeros_like(uf))
    eye = torch.eye(8, device=u.device, dtype=torch.float32)
    return eye - 2.0 * u_hat.unsqueeze(-1) * u_hat.unsqueeze(-2)


def double_householder_so8_scan(
    u1: torch.Tensor,
    u2: torch.Tensor,
    h_init: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Double-Householder SO(8) parallel prefix scan in FP32.

    Args:
        u1, u2: [B, T, G, 8]
        h_init: [B, G, 8] FP32 (initial state h_{t_0 - 1})

    Returns:
        (h_seq [B, T, G, 8] FP32, h_final [B, G, 8] FP32)
    """
    B, T, G, _ = u1.shape
    if T == 0:
        return h_init.new_empty((B, 0, G, 8)), h_init
    if not (u1.requires_grad or u2.requires_grad or h_init.requires_grad):
        native_res = so8_scan_fwd_native(u1, u2, h_init)
        if native_res is not None:
            return native_res
    H1 = _safe_householder(u1)  # [B, T, G, 8, 8]
    H2 = _safe_householder(u2)
    cur = torch.matmul(H2, H1)  # R_t = H(u2) H(u1) in SO(8)

    # Parallel associative matrix-product scan
    step = 1
    while step < T:
        cur = torch.cat([cur[:, :step], torch.matmul(cur[:, step:], cur[:, :-step])], dim=1)
        step <<= 1

    h_seq = torch.matmul(cur, h_init.float().unsqueeze(1).unsqueeze(-1)).squeeze(-1)  # [B, T, G, 8]
    return h_seq, h_seq[:, -1, :, :]


@dataclass
class SO8State:
    h: torch.Tensor | None = None  # [B, G, 8] FP32

    def clone(self) -> "SO8State":
        return SO8State(h=None if self.h is None else self.h.clone())

    def persistent_bytes(self) -> int:
        if self.h is None:
            return 0
        return self.h.numel() * self.h.element_size()


class AxisZSO8(nn.Module):
    """Pure-memory-delta Double-Householder SO(8) block matching Noesis v2 parameter layout."""

    def __init__(self, d: int = 384):
        super().__init__()
        if d % 8 != 0:
            raise ValueError(f"SO(8) dim must be divisible by 8, got {d}")
        self.d = d
        self.G = d // 8
        self.in_norm = RMSNorm(d)
        self.to_u = nn.Linear(d, self.G * 16, bias=False)
        self.h0 = nn.Parameter(torch.zeros(self.G, 8))
        with torch.no_grad():
            self.h0[:, 0] = 1.0
        self.ro_in = nn.Linear(d, d, bias=False)
        self.ro_out = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.gamma = nn.Parameter(torch.tensor(0.25))

    def _readout_raw(self, hf: torch.Tensor) -> torch.Tensor:
        r = self.ro_in(hf)
        z = 0.5 * (F.gelu(r) + F.gelu(-r))
        return self.out_norm(self.ro_out(z))

    def _readout_delta(self, h_seq_fp32: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Carbon CRITICAL-2: subtracts baseline h_0 readout so h_t == h_0 => Delta Z_t == 0 bit-exact."""
        B, T, G, _ = h_seq_fp32.shape
        hf = h_seq_fp32.reshape(B, T, self.d).to(out_dtype)
        h0_flat = self.h0.reshape(1, 1, self.d).to(out_dtype)
        ro_t = self._readout_raw(hf)
        ro_0 = self._readout_raw(h0_flat)
        delta = torch.tanh(self.gamma).to(out_dtype) * (ro_t - ro_0)
        # Eliminate 1-ULP cuBLAS GEMM batching mismatch when h_t is identically equal to h_0
        is_exact_h0 = (
            (h_seq_fp32 - self.h0.float().view(1, 1, G, 8)).abs().amax(dim=(-2, -1)) == 0.0
        ).unsqueeze(-1)  # [B, T, 1]
        return torch.where(is_exact_h0, torch.zeros_like(delta), delta)

    def forward_sequence(
        self,
        x: torch.Tensor,
        window_size: int = 0,
        sink_size: int = 0,
        eviction_aware: bool = True,
        x_write: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full-sequence forward (training / oracle)."""
        xw = x if x_write is None else x_write
        B, T, D = xw.shape
        uv = self.to_u(self.in_norm(xw)).view(B, T, self.G, 2, 8)
        u1 = uv[..., 0, :]
        u2 = uv[..., 1, :]

        if eviction_aware and (window_size > 0 or sink_size > 0):
            # Carbon MAJOR-1: mask j < S right before state write, then right-shift by W
            if sink_size > 0:
                s_cut = min(sink_size, T)
                u1 = u1.clone()
                u2 = u2.clone()
                u1[:, :s_cut] = 0.0
                u2[:, :s_cut] = 0.0
            if window_size > 0:
                if window_size >= T:
                    u1 = torch.zeros_like(u1)
                    u2 = torch.zeros_like(u2)
                else:
                    zpad = torch.zeros((B, window_size, self.G, 8), device=x.device, dtype=u1.dtype)
                    u1 = torch.cat([zpad, u1[:, : T - window_size]], dim=1)
                    u2 = torch.cat([zpad, u2[:, : T - window_size]], dim=1)

        h_init = self.h0.float().unsqueeze(0).expand(B, -1, -1)
        h_seq, _ = double_householder_so8_scan(u1, u2, h_init)
        return self._readout_delta(h_seq, x.dtype)

    def forward_chunk(
        self,
        chunk_len: int,
        batch_size: int,
        out_dtype: torch.dtype,
        device: torch.device,
        state: SO8State,
        evicted_x: torch.Tensor | None,
        evicted_j_start: int,
        evicted_offset_in_chunk: int,
        sink_size: int,
    ) -> torch.Tensor:
        """Exact O(1)-state streaming chunk update aligned with forward_sequence bit-for-bit."""
        if state.h is None:
            state.h = self.h0.float().unsqueeze(0).expand(batch_size, -1, -1).clone()

        u1 = torch.zeros((batch_size, chunk_len, self.G, 8), device=device, dtype=out_dtype)
        u2 = torch.zeros((batch_size, chunk_len, self.G, 8), device=device, dtype=out_dtype)

        if evicted_x is not None and evicted_x.shape[1] > 0:
            E = evicted_x.shape[1]
            uv = self.to_u(self.in_norm(evicted_x)).view(batch_size, E, self.G, 2, 8)
            eu1 = uv[..., 0, :]
            eu2 = uv[..., 1, :]
            # Mask any evicted token with logical index j < sink_size to exact identity rotation
            if evicted_j_start < sink_size:
                mask_n = min(E, sink_size - evicted_j_start)
                eu1 = eu1.clone()
                eu2 = eu2.clone()
                eu1[:, :mask_n] = 0.0
                eu2[:, :mask_n] = 0.0
            off = evicted_offset_in_chunk
            u1[:, off : off + E] = eu1
            u2[:, off : off + E] = eu2

        h_seq, h_final = double_householder_so8_scan(u1, u2, state.h)
        state.h = h_final.detach()
        return self._readout_delta(h_seq, out_dtype)
