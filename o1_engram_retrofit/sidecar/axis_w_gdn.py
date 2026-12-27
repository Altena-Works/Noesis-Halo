"""Axis W: Noesis 4D GatedDeltaRuleV2 + Dual-Read + WHT-64 + Tier-3 MLI (Carbon CRITICAL-2 & MAJOR-1).

Key invariants:
  - NO internal residual skip (`x + ...`) — pure memory delta only!
  - Output gate computed strictly on current query `h_t = norm1(x_t)`.
  - Causal stream (`k_conv`, `v_conv`, `_causal_ema`, `ab_proj`, `sal_proj`) runs on original
    unshifted stream `x_j`, then `j < S` is masked to `(alpha=1, beta=0)`, then right-shifted by `W`.
  - Supports both `eviction_aware=True` (default) and `eviction_aware=False` (`full_sidecar` ablation A5),
    plus `use_wht=False` (A7) and `dual_read=False` (A8).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.native.kernels import causal_ema_native
from o1_engram_retrofit.sidecar.axis_z_so8 import RMSNorm
from o1_engram_retrofit.sidecar.hierarchical_bank import HierarchicalMLIBank
from o1_engram_retrofit.sidecar.mli import Tier3LatentMLI
from o1_engram_retrofit.sidecar.wy import (
    gated_delta_rule_prepare_state,
    gated_delta_rule_readout,
)


def _hadamard_matrix(n: int) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def _causal_conv1d_stream(
    x: torch.Tensor,
    conv: nn.Conv1d,
    tail: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = x.shape
    pad_left = conv.kernel_size[0] - 1
    left = x.new_zeros((B, pad_left, D)) if tail is None else tail
    x_cat = torch.cat([left, x], dim=1)
    y = F.conv1d(x_cat.transpose(1, 2), conv.weight, conv.bias, stride=1, padding=0, groups=conv.groups).transpose(1, 2)
    return y, x_cat[:, -pad_left:, :].contiguous()


def _causal_ema_stream(
    x: torch.Tensor,
    lam: float = 0.75,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact BOS-safe causal EMA matching Noesis v2 bit-for-bit (0.0 causal leak)."""
    native_res = causal_ema_native(x, lam=lam, state=state)
    if native_res is not None:
        return native_res
    B, T, D = x.shape
    x_f = x.float()
    out = torch.empty_like(x_f)
    if state is None:
        st = x_f[:, 0]
        out[:, 0] = st
        t_start = 1
        first_prev = x_f[:, :1]
    else:
        st = state[:, 0].float()
        t_start = 0
        first_prev = state.float()

    one_m = 1.0 - lam
    C = 32
    idx = torch.arange(C, device=x.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    tril = (diff >= 0).float()
    W_mat = (one_m * (lam ** diff.clamp(min=0).float())) * tril
    pow_lam = (lam ** (idx + 1).float()).view(1, C, 1)

    t = t_start
    while t < T:
        te = min(T, t + C)
        clen = te - t
        blk = x_f[:, t:te, :]
        y_blk = torch.matmul(W_mat[:clen, :clen], blk) + pow_lam[:, :clen, :] * st.unsqueeze(1)
        out[:, t:te, :] = y_blk
        st = y_blk[:, -1, :]
        t = te

    ema_prev = first_prev if T == 1 else torch.cat([first_prev, out[:, :-1]], dim=1)
    return out.to(x.dtype), ema_prev.to(x.dtype), st.unsqueeze(1).to(x.dtype)


@dataclass
class GDNState:
    q_tail: torch.Tensor | None = None      # [B, 3, d]
    k_tail: torch.Tensor | None = None      # [B, 3, d]
    v_tail: torch.Tensor | None = None      # [B, 3, d]
    ema_state: torch.Tensor | None = None   # [B, 1, d]
    S: torch.Tensor | None = None           # [B, H, dh, dh] FP32
    mli_bank: HierarchicalMLIBank | None = None
    # Fixed pre-allocated 32-token segment staging buffer (exact 0 B dynamic size variance!)
    mli_seg_x: torch.Tensor | None = None
    mli_seg_sal: torch.Tensor | None = None
    mli_seg_fill: int = 0
    mli_prev_x: torch.Tensor | None = None  # [1, 1, d] (last token before current pending segment)
    mli_has_prev: bool = False
    mli_next_seg_id: int = 0

    def clone(self) -> "GDNState":
        return GDNState(
            q_tail=None if self.q_tail is None else self.q_tail.clone(),
            k_tail=None if self.k_tail is None else self.k_tail.clone(),
            v_tail=None if self.v_tail is None else self.v_tail.clone(),
            ema_state=None if self.ema_state is None else self.ema_state.clone(),
            S=None if self.S is None else self.S.clone(),
            mli_bank=None if self.mli_bank is None else self.mli_bank.clone(),
            mli_seg_x=None if self.mli_seg_x is None else self.mli_seg_x.clone(),
            mli_seg_sal=None if self.mli_seg_sal is None else self.mli_seg_sal.clone(),
            mli_seg_fill=self.mli_seg_fill,
            mli_prev_x=None if self.mli_prev_x is None else self.mli_prev_x.clone(),
            mli_has_prev=self.mli_has_prev,
            mli_next_seg_id=self.mli_next_seg_id,
        )

    def persistent_bytes(self) -> int:
        total = 0
        for t in (self.q_tail, self.k_tail, self.v_tail, self.ema_state, self.S, self.mli_seg_x, self.mli_seg_sal, self.mli_prev_x):
            if t is not None:
                total += t.numel() * t.element_size()
        if self.mli_bank is not None:
            total += self.mli_bank.persistent_bytes()
        return total


class AxisWGDN(nn.Module):
    """Pure-memory-delta Noesis 4D GatedDeltaRuleV2 + Dual-Read + WHT-64 + optional Tier-3 MLI."""

    def __init__(
        self,
        d: int = 384,
        n_heads: int = 6,
        chunk_size: int = 32,
        dual_read: bool = True,
        use_wht: bool = True,
        use_mli: bool = True,
        mli_seg_len: int = 32,
        mli_top_k: int = 4,
        mli_top_m: int = 4,
    ) -> None:
        super().__init__()
        self.d = d
        self.H = n_heads
        self.dh = d // n_heads
        self.chunk_size = chunk_size
        self.h_slow = max(1, n_heads // 3)
        self.h_fast = n_heads - self.h_slow
        self.dual_read = dual_read
        self.use_wht = bool(use_wht and ((self.dh & (self.dh - 1)) == 0))
        self.use_mli = use_mli
        r_gate = max(64, d // 4)

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.k_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.v_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.ab_proj = nn.Linear(d, 2 * n_heads, bias=True)

        with torch.no_grad():
            taus_fast = torch.logspace(math.log10(2.0), math.log10(128.0), self.h_fast) if self.h_fast > 0 else torch.empty(0)
            taus_slow = torch.logspace(math.log10(512.0), math.log10(16384.0), self.h_slow)
            taus = torch.cat([taus_fast, taus_slow])
            a_init = torch.exp(-1.0 / taus).clamp(1e-4, 1.0 - 1e-5)
            self.ab_proj.bias[:n_heads].copy_(torch.log(a_init / (1.0 - a_init)))
            self.ab_proj.bias[n_heads : n_heads + self.h_fast].fill_(0.0)
            self.ab_proj.bias[n_heads + self.h_fast :].fill_(math.log(0.075 / 0.925))

        self.sal_proj = nn.Linear(d, self.h_slow, bias=False)
        nn.init.normal_(self.sal_proj.weight, std=0.02)
        self.sal_theta = nn.Parameter(torch.full((self.h_slow,), 0.5))
        self.sal_kappa = nn.Parameter(torch.full((self.h_slow,), 4.0))

        self.out_gate_down = nn.Linear(d, r_gate, bias=False)
        self.out_gate_up = nn.Linear(r_gate, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

        if dual_read:
            self.o1_norm = RMSNorm(d)
            self.q2_down = nn.Linear(d, r_gate, bias=False)
            self.q2_up = nn.Linear(r_gate, d, bias=False)
            self.alpha_q2 = nn.Parameter(torch.zeros(d))
            self.gamma_hop2 = nn.Parameter(torch.full((d,), 0.25))
            self.gamma_tri = nn.Parameter(torch.zeros(d))
            self.o2_norm = RMSNorm(d)

        if self.use_wht:
            self.register_buffer("H_wht", _hadamard_matrix(self.dh), persistent=False)

        self.mli: Tier3LatentMLI | None = (
            Tier3LatentMLI(
                d=d, h_slow=self.h_slow, dh=self.dh,
                seg_len=mli_seg_len, top_k_peaks=mli_top_k, top_m=mli_top_m,
            )
            if use_mli
            else None
        )
        self.last_g_sal: torch.Tensor | None = None
        self.last_nce_loss: torch.Tensor | None = None

    def _wht(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_wht:
            return x
        return torch.matmul(x, self.H_wht.to(x.dtype))

    def _compute_kv_ab_sal(
        self,
        x_write: torch.Tensor,
        k_tail: torch.Tensor | None,
        v_tail: torch.Tensor | None,
        ema_state: torch.Tensor | None,
        is_bos: bool,
    ):
        """Computes causal (k, v, alpha, beta, g_sal) on unshifted write stream x_j."""
        B, E, D = x_write.shape
        hw = self.norm1(x_write)
        _, k_raw, v_raw = self.qkv(hw).chunk(3, dim=-1)
        k_c, new_k_tail = _causal_conv1d_stream(k_raw, self.k_conv, k_tail)
        v_c, new_v_tail = _causal_conv1d_stream(v_raw, self.v_conv, v_tail)
        k = F.silu(k_c)
        v = F.silu(v_c)

        _, ema_prev, new_ema_state = _causal_ema_stream(x_write, lam=0.75, state=ema_state)
        r_t = torch.log1p(
            (x_write.float() - ema_prev.float()).norm(dim=-1, keepdim=True)
            / (x_write.float().norm(dim=-1, keepdim=True) + 1e-6)
        )
        if is_bos:
            r_t = r_t.clone()
            r_t[:, 0, :] = 0.0
        g_sal = torch.sigmoid(
            self.sal_kappa.view(1, 1, -1).float() * (r_t - self.sal_theta.view(1, 1, -1).float())
            + self.sal_proj(hw).float()
        )

        ab = self.ab_proj(hw).view(B, E, 2, self.H)
        alpha = torch.sigmoid(ab[:, :, 0].transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(ab[:, :, 1].transpose(1, 2).float())
        beta_slow = beta[:, self.h_fast :, :] * g_sal.transpose(1, 2)
        beta = torch.cat([beta[:, : self.h_fast, :], beta_slow], dim=1)

        k_4d = F.normalize(k.view(B, E, self.H, self.dh).transpose(1, 2).float(), dim=-1)
        v_4d = v.view(B, E, self.H, self.dh).transpose(1, 2)
        return self._wht(k_4d), self._wht(v_4d), alpha, beta, g_sal, new_k_tail, new_v_tail, new_ema_state

    def _dual_read_and_gate(
        self,
        h_query: torch.Tensor,
        q_cur: torch.Tensor,
        q1_w: torch.Tensor,
        state_ctx,
        y_mli: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = h_query.shape
        y1_w = gated_delta_rule_readout(q1_w, state_ctx)
        y1 = self._wht(y1_w).transpose(1, 2).contiguous().view(B, T, D)

        if self.dual_read:
            o1_n = self.o1_norm(y1)
            dq2 = self.alpha_q2.view(1, 1, -1) * self.q2_up(F.silu(self.q2_down(o1_n)))
            q2_4d = F.normalize((q_cur + dq2).view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
            q2_w = self._wht(q2_4d)
            y2_w = gated_delta_rule_readout(q2_w, state_ctx)
            y2 = self._wht(y2_w).transpose(1, 2).contiguous().view(B, T, D)
            o2_n = self.o2_norm(y2)
            y = (
                y1
                + torch.tanh(self.gamma_hop2).view(1, 1, -1) * y2
                + torch.tanh(self.gamma_tri).view(1, 1, -1) * (o1_n * o2_n)
            )
        else:
            y = y1

        if y_mli is not None:
            d_fast = self.h_fast * self.dh
            y = torch.cat([y[:, :, :d_fast], y[:, :, d_fast:] + y_mli.to(y.dtype)], dim=-1)

        # Carbon CRITICAL-2: Output gate computed on current query h_t = norm1(x_t), NO `+ x` skip!
        gate = F.silu(self.out_gate_up(F.silu(self.out_gate_down(h_query))))
        return self.out_proj(y * gate)

    def forward_sequence(
        self,
        x: torch.Tensor,
        window_size: int = 0,
        sink_size: int = 0,
        eviction_aware: bool = True,
        token_ids: torch.Tensor | None = None,
        x_write: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-sequence forward (training / oracle). Returns (delta_w, g_sal, nce_loss)."""
        xw = x if x_write is None else x_write
        B, T, D = x.shape
        h_q = self.norm1(x)
        q_raw, _, _ = self.qkv(h_q).chunk(3, dim=-1)
        q_cur = F.silu(self.q_conv(q_raw.transpose(1, 2))[..., :T].transpose(1, 2))
        q1_4d = F.normalize(q_cur.view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
        q1_w = self._wht(q1_4d)

        # Carbon MAJOR-1: compute causal write stream on unshifted x_j, mask j < S, then right-shift by W
        k_w, v_w, alpha, beta, g_sal, _, _, _ = self._compute_kv_ab_sal(
            xw, k_tail=None, v_tail=None, ema_state=None, is_bos=True
        )
        self.last_g_sal = g_sal

        if eviction_aware and (window_size > 0 or sink_size > 0):
            if sink_size > 0:
                s_cut = min(sink_size, T)
                alpha = alpha.clone()
                beta = beta.clone()
                alpha[:, :, :s_cut] = 1.0
                beta[:, :, :s_cut] = 0.0
            if window_size > 0:
                if window_size >= T:
                    k_w = torch.zeros_like(k_w)
                    v_w = torch.zeros_like(v_w)
                    alpha = torch.ones_like(alpha)
                    beta = torch.zeros_like(beta)
                else:
                    rem = T - window_size
                    k_w = torch.cat([torch.zeros((B, self.H, window_size, self.dh), device=x.device, dtype=k_w.dtype), k_w[:, :, :rem]], dim=2)
                    v_w = torch.cat([torch.zeros((B, self.H, window_size, self.dh), device=x.device, dtype=v_w.dtype), v_w[:, :, :rem]], dim=2)
                    alpha = torch.cat([torch.ones((B, self.H, window_size), device=x.device, dtype=alpha.dtype), alpha[:, :, :rem]], dim=2)
                    beta = torch.cat([torch.zeros((B, self.H, window_size), device=x.device, dtype=beta.dtype), beta[:, :, :rem]], dim=2)

        state_ctx, _ = gated_delta_rule_prepare_state(k_w, v_w, alpha, beta, h0=None, chunk_size=self.chunk_size)

        nce_loss = x.new_zeros(())
        y_mli: torch.Tensor | None = None
        if self.mli is not None:
            y_mli, nce_loss = self.mli.forward_intra_sequence(
                x_side=x,
                g_sal=g_sal,
                q1_w_slow=q1_w[:, self.h_fast :, :, :],
                wht_fn=self._wht,
                window_size=window_size,
                sink_size=sink_size,
                eviction_aware=eviction_aware,
                token_ids=token_ids,
                x_write=xw,
            )
        self.last_nce_loss = nce_loss
        delta_w = self._dual_read_and_gate(h_q, q_cur, q1_w, state_ctx, y_mli)
        return delta_w, g_sal, nce_loss

    @torch.no_grad()
    def forward_chunk(
        self,
        x_query: torch.Tensor,
        t_start: int,
        state: GDNState,
        evicted_x: torch.Tensor | None,
        evicted_j_start: int,
        evicted_offset_in_chunk: int,
        window_size: int,
        sink_size: int,
        eviction_aware: bool = True,
    ) -> torch.Tensor:
        """Exact O(1)-state streaming chunk forward matching forward_sequence."""
        B, C, D = x_query.shape
        h_q = self.norm1(x_query)
        q_raw, _, _ = self.qkv(h_q).chunk(3, dim=-1)
        q_c, state.q_tail = _causal_conv1d_stream(q_raw, self.q_conv, state.q_tail)
        q_cur = F.silu(q_c)
        q1_4d = F.normalize(q_cur.view(B, C, self.H, self.dh).transpose(1, 2).float(), dim=-1)
        q1_w = self._wht(q1_4d)

        k_w = torch.zeros((B, self.H, C, self.dh), device=x_query.device, dtype=torch.float32)
        v_w = torch.zeros((B, self.H, C, self.dh), device=x_query.device, dtype=x_query.dtype)
        alpha = torch.ones((B, self.H, C), device=x_query.device, dtype=torch.float32)
        beta = torch.zeros((B, self.H, C), device=x_query.device, dtype=torch.float32)

        if evicted_x is not None and evicted_x.shape[1] > 0:
            E = evicted_x.shape[1]
            is_bos = (evicted_j_start == 0)
            ek, ev, ea, eb, eg_sal, state.k_tail, state.v_tail, state.ema_state = self._compute_kv_ab_sal(
                evicted_x, state.k_tail, state.v_tail, state.ema_state, is_bos=is_bos
            )
            if eviction_aware and evicted_j_start < sink_size:
                m_n = min(E, sink_size - evicted_j_start)
                ea = ea.clone()
                eb = eb.clone()
                ea[:, :, :m_n] = 1.0
                eb[:, :, :m_n] = 0.0
            off = evicted_offset_in_chunk
            k_w[:, :, off : off + E] = ek
            v_w[:, :, off : off + E] = ev
            alpha[:, :, off : off + E] = ea
            beta[:, :, off : off + E] = eb

            # Feed evicted tokens into chunk-invariant MLI segment accumulator -> HierarchicalMLIBank
            if self.mli is not None and B == 1:
                if state.mli_bank is None:
                    state.mli_bank = HierarchicalMLIBank(
                        max_slots=8192,
                        d_k=self.mli.d_k,
                        h_slow=self.h_slow,
                        dh=self.dh,
                        device=x_query.device,
                        seg_len=self.mli.seg_len,
                    )
                self._ingest_mli_stream(evicted_x, eg_sal, state, sink_size=sink_size, eviction_aware=eviction_aware)

        state_ctx, S_final = gated_delta_rule_prepare_state(
            k_w, v_w, alpha, beta, h0=state.S, chunk_size=self.chunk_size
        )
        state.S = S_final.detach()

        y_mli: torch.Tensor | None = None
        if self.mli is not None and B == 1 and state.mli_bank is not None:
            y_mli = self.mli.query_bank(
                x_query=x_query,
                q1_w_slow=q1_w[:, self.h_fast :, :, :],
                t_start=t_start,
                bank=state.mli_bank,
                wht_fn=self._wht,
                window_size=window_size,
                eviction_aware=eviction_aware,
            )

        return self._dual_read_and_gate(h_q, q_cur, q1_w, state_ctx, y_mli)

    @torch.no_grad()
    def _ingest_mli_stream(
        self,
        evicted_x: torch.Tensor,
        evicted_sal: torch.Tensor,
        state: GDNState,
        sink_size: int,
        eviction_aware: bool,
    ) -> None:
        assert self.mli is not None and state.mli_bank is not None
        Bs = self.mli.seg_len
        if state.mli_seg_x is None:
            state.mli_seg_x = torch.zeros((1, Bs, self.d), device=evicted_x.device, dtype=evicted_x.dtype)
            state.mli_seg_sal = torch.zeros((1, Bs, self.h_slow), device=evicted_sal.device, dtype=evicted_sal.dtype)
            state.mli_prev_x = torch.zeros((1, 1, self.d), device=evicted_x.device, dtype=evicted_x.dtype)
            state.mli_seg_fill = 0
            state.mli_has_prev = False

        assert state.mli_seg_sal is not None and state.mli_prev_x is not None
        if state.mli_seg_fill > 0:
            buf_x = torch.cat([state.mli_seg_x[:, : state.mli_seg_fill, :], evicted_x], dim=1)
            buf_s = torch.cat([state.mli_seg_sal[:, : state.mli_seg_fill, :], evicted_sal], dim=1)
        else:
            buf_x = evicted_x
            buf_s = evicted_sal

        cursor = 0
        total = buf_x.shape[1]
        while total - cursor >= Bs:
            seg_x = buf_x[:, cursor : cursor + Bs, :]
            seg_s = buf_s[:, cursor : cursor + Bs, :]
            prev_x = state.mli_prev_x if state.mli_has_prev else seg_x[:, :1, :]
            slots = self.mli.extract_segment_slots(
                seg_x=seg_x,
                seg_sal=seg_s,
                prev_x_before_seg=prev_x,
                seg_id=state.mli_next_seg_id,
                wht_fn=self._wht,
                sink_size=sink_size,
                eviction_aware=eviction_aware,
            )
            if slots is not None:
                state.mli_bank.append_slots(*slots)
            state.mli_prev_x.copy_(seg_x[:, -1:, :])
            state.mli_has_prev = True
            state.mli_next_seg_id += 1
            cursor += Bs

        rem = total - cursor
        if rem > 0:
            state.mli_seg_x[:, :rem, :].copy_(buf_x[:, cursor:, :])
            state.mli_seg_sal[:, :rem, :].copy_(buf_s[:, cursor:, :])
        state.mli_seg_fill = rem
