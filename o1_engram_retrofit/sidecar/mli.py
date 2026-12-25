"""Tier-3 Latent MLI Bridge (Noesis v2 Spec + Carbon MAJOR-5 Eviction Publication & Empty-Candidate Zero)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.sidecar.axis_z_so8 import RMSNorm
from o1_engram_retrofit.sidecar.hierarchical_bank import HierarchicalMLIBank


class Tier3LatentMLI(nn.Module):
    """Fixed-capacity Latent MLI Bridge on H_slow heads.

    Invariants:
      - `lambda_supp` is frozen (`requires_grad=False`) per Astra §13.1.
      - Peak selection strictly excludes `:max(1, S)` (Carbon MAJOR-5).
      - Eviction-aware publication: `(slot_seg + 1) * seg_len - 1 <= t - W`.
      - Empty valid candidates -> exact `0.0` output (never contaminates `max_sim`!).
    """

    def __init__(
        self,
        d: int = 384,
        h_slow: int = 2,
        dh: int = 64,
        seg_len: int = 32,
        top_k_peaks: int = 4,
        top_m: int = 4,
    ) -> None:
        super().__init__()
        self.d = d
        self.h_slow = h_slow
        self.dh = dh
        self.d_k = 128 if d <= 1024 else 256
        self.d_m = h_slow * dh
        self.seg_len = seg_len
        self.top_k_peaks = top_k_peaks
        self.top_m = top_m

        self.key_proj = nn.Linear(d, self.d_k, bias=False)
        self.q_proj = nn.Linear(d, self.d_k, bias=False)
        self.write_k = nn.Linear(d, self.d_m, bias=False)
        self.write_v = nn.Linear(d, self.d_m, bias=False)
        self.tau_proj = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.tau_proj.weight)
        self.tau_0 = nn.Parameter(torch.tensor(0.30))
        self.kappa_ret = nn.Parameter(torch.tensor(8.0))
        self.tau_sm = nn.Parameter(torch.tensor(0.12))
        self.lambda_rec = nn.Parameter(torch.tensor(-3.902))
        # Unused suppression parameter frozen strictly to match parameter budget
        self.lambda_supp = nn.Parameter(torch.tensor(0.50), requires_grad=False)
        self.gamma_mli = nn.Parameter(torch.full((self.d_m,), 0.25))
        self.q_norm = RMSNorm(d)

    def forward_intra_sequence(
        self,
        x_side: torch.Tensor,
        g_sal: torch.Tensor,
        q1_w_slow: torch.Tensor,
        wht_fn,
        window_size: int = 0,
        sink_size: int = 0,
        eviction_aware: bool = True,
        token_ids: torch.Tensor | None = None,
        x_write: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal intra-sequence MLI read + Cross-Window InfoNCE aux loss.

        Args:
            x_side: [B, T, d] query stream
            x_write: optional [B, T, d] write stream (defaults to x_side)
            g_sal: [B, T, h_slow] causal EMA salience on write stream
            q1_w_slow: [B, h_slow, T, dh] WHT-domain slow-head queries
            wht_fn: Walsh-Hadamard transform callable
        """
        xw = x_side if x_write is None else x_write
        B, T, D = x_side.shape
        Bs = self.seg_len
        n_seg = T // Bs
        if n_seg == 0:
            return x_side.new_zeros((B, T, self.d_m)), x_side.new_zeros(())

        # 1. Exclude :max(1, S) strictly from peak selection (Carbon MAJOR-5)
        excl = min(max(1, sink_size if eviction_aware else 1), n_seg * Bs)
        sal_score = g_sal[:, : n_seg * Bs].max(dim=-1).values.float().clone()  # [B, n_seg * Bs]
        sal_score[:, :excl] = -1e9
        sal_seg = sal_score.view(B, n_seg, Bs)
        k_pk = min(self.top_k_peaks, Bs - 1)
        top_sal, rel_idx = torch.topk(sal_seg, k=k_pk, dim=-1)  # [B, n_seg, k_pk]
        seg_base = (torch.arange(n_seg, device=x_side.device) * Bs).view(1, n_seg, 1)
        peak_idx = (seg_base + rel_idx).reshape(B, -1)  # [B, N_slots]
        slot_valid_peak = (top_sal.reshape(B, -1) > -1e8) & (peak_idx >= excl)
        peak_idx_safe = peak_idx.clamp(min=1)
        N_slots = min(peak_idx.shape[1], 8192)
        peak_idx = peak_idx[:, :N_slots]
        peak_idx_safe = peak_idx_safe[:, :N_slots]
        slot_valid_peak = slot_valid_peak[:, :N_slots]
        slot_seg = peak_idx // Bs  # [B, N_slots]

        # 2. Context keys at p-1, values at p (exact causal pairing on write stream)
        prev_idx = (peak_idx_safe - 1).unsqueeze(-1).expand(-1, -1, D)
        curr_idx = peak_idx_safe.unsqueeze(-1).expand(-1, -1, D)
        h_prev = xw.gather(1, prev_idx)
        h_curr = xw.gather(1, curr_idx)

        k_slot = F.normalize(self.key_proj(h_prev).float(), dim=-1)
        k_w = wht_fn(F.normalize(self.write_k(h_prev).float().view(B, N_slots, self.h_slow, self.dh), dim=-1))
        v_w = wht_fn(self.write_v(h_curr).float().view(B, N_slots, self.h_slow, self.dh))

        # 3. Causal & eviction publication mask (Carbon MAJOR-5)
        q_slot = F.normalize(self.q_proj(x_side).float(), dim=-1)  # [B, T, d_k]
        sim = torch.bmm(q_slot, k_slot.transpose(1, 2))            # [B, T, N_slots]
        t_pos = torch.arange(T, device=x_side.device).view(1, T, 1)
        if eviction_aware and window_size > 0:
            # Segment published ONLY when its last token (slot_seg+1)*Bs - 1 <= t - W
            seg_end = (slot_seg.unsqueeze(1) + 1) * Bs - 1
            causal_ok = (seg_end <= (t_pos - window_size)) & slot_valid_peak.unsqueeze(1)
        else:
            causal_ok = (slot_seg.unsqueeze(1) < (t_pos // Bs)) & slot_valid_peak.unsqueeze(1)

        has_any = causal_ok.any(dim=-1, keepdim=True)  # [B, T, 1]
        if not has_any.any():
            return x_side.new_zeros((B, T, self.d_m)), x_side.new_zeros(())

        age = (t_pos - peak_idx.unsqueeze(1)).clamp(min=0).float()
        a_s = sim - F.softplus(self.lambda_rec) * torch.log1p(age)
        a_s_masked = a_s.masked_fill(~causal_ok, -1e9)

        M = min(self.top_m, N_slots)
        top_a, top_i = torch.topk(a_s_masked, k=M, dim=-1)  # [B, T, M]
        top_valid = causal_ok.gather(2, top_i)               # [B, T, M]

        # Exact softmax only over VALID top-M candidates (zero -inf in differentiable ops -> zero 0*inf NaN!)
        tau_sm = self.tau_sm.float().clamp(0.05, 0.15)
        top_a_safe = torch.where(top_valid, top_a, torch.zeros_like(top_a))
        logits_sm = torch.where(top_valid, top_a_safe / tau_sm, torch.full_like(top_a, -1e9))
        sm_w = F.softmax(logits_sm, dim=-1) * top_valid.float()
        sm_w = sm_w / sm_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # Exact max_sim strictly over VALID candidates (never contaminated by invalid slots!)
        sim_top = sim.gather(2, top_i).masked_fill(~top_valid, -1e9)
        max_sim = torch.where(has_any, sim_top.max(dim=-1, keepdim=True).values, torch.zeros_like(has_any, dtype=torch.float32))
        tau_dyn = (self.tau_0.float() + self.tau_proj(self.q_norm(x_side)).float()).clamp(0.15, 0.70)
        g_rel = torch.sigmoid(self.kappa_ret.float() * (max_sim - tau_dyn)) * has_any.float()
        w_m = g_rel * sm_w  # [B, T, M], strictly 0.0 whenever ~has_any!

        # 4. WHT64-domain rank-1 readout -> inverse WHT64
        flat_i = top_i.reshape(B, T * M)
        k_m = k_w.gather(1, flat_i.view(B, T * M, 1, 1).expand(-1, -1, self.h_slow, self.dh)).view(B, T, M, self.h_slow, self.dh)
        v_m = v_w.gather(1, flat_i.view(B, T * M, 1, 1).expand(-1, -1, self.h_slow, self.dh)).view(B, T, M, self.h_slow, self.dh)
        q_w = q1_w_slow.transpose(1, 2).float()
        dots = (k_m * q_w.unsqueeze(2)).sum(dim=-1)
        y_w = (w_m.unsqueeze(-1).unsqueeze(-1) * dots.unsqueeze(-1) * v_m).sum(dim=2)
        y_canon = wht_fn(y_w).reshape(B, T, self.d_m)
        y_out = (self.gamma_mli.view(1, 1, -1).float() * y_canon) * has_any.float()

        # 5. Cross-window InfoNCE aux loss
        nce_loss = x_side.new_zeros(())
        if self.training and token_ids is not None:
            rare_ok = token_ids >= 512
            slot_toks = token_ids.gather(1, peak_idx_safe)
            same_id = (token_ids.unsqueeze(2) == slot_toks.unsqueeze(1)) & causal_ok & rare_ok.unsqueeze(2)
            has_pos = same_id.any(dim=-1)
            if has_pos.any():
                pk_masked = torch.where(same_id, peak_idx.unsqueeze(1), torch.full_like(peak_idx.unsqueeze(1), -1))
                pos_idx = pk_masked.argmax(dim=-1)
                logits_nce = sim / 0.07
                neg_mask = (~causal_ok) | (same_id & (F.one_hot(pos_idx, N_slots) == 0))
                logits_nce = logits_nce.masked_fill(neg_mask, -1e9)
                nce_loss = F.cross_entropy(logits_nce[has_pos], pos_idx[has_pos], reduction="sum") / float(B * T)

        return y_out.to(x_side.dtype), nce_loss

    @torch.no_grad()
    def extract_segment_slots(
        self,
        seg_x: torch.Tensor,          # [1, seg_len, d]
        seg_sal: torch.Tensor,        # [1, seg_len, h_slow]
        prev_x_before_seg: torch.Tensor,  # [1, 1, d] (x at seg_start - 1)
        seg_id: int,
        wht_fn,
        sink_size: int,
        eviction_aware: bool = True,
    ):
        """Extracts top_k_peaks slots from a single completed 32-token segment (B=1 streaming)."""
        Bs = self.seg_len
        seg_start = seg_id * Bs
        excl = max(1, sink_size if eviction_aware else 1)

        sal_score = seg_sal[0].max(dim=-1).values.float().clone()  # [Bs]
        for r in range(Bs):
            if seg_start + r < excl:
                sal_score[r] = -1e9

        k_pk = min(self.top_k_peaks, Bs - 1)
        top_sal, rel_idx = torch.topk(sal_score, k=k_pk, dim=-1)
        valid = top_sal > -1e8
        if not valid.any():
            return None
        rel_idx = rel_idx[valid]
        top_sal = top_sal[valid]
        pos_new = seg_start + rel_idx  # [K]
        seg_new = torch.full_like(pos_new, seg_id)

        # Build [x[seg_start-1], x[seg_start..seg_start+Bs-1]] so p-1 is always index rel_idx!
        x_ext = torch.cat([prev_x_before_seg[0], seg_x[0]], dim=0)  # [Bs + 1, d]
        h_prev = x_ext[rel_idx]      # x at pos_new - 1
        h_curr = x_ext[rel_idx + 1]  # x at pos_new

        k_new = F.normalize(self.key_proj(h_prev).float(), dim=-1)
        kw_new = wht_fn(F.normalize(self.write_k(h_prev).float().view(-1, self.h_slow, self.dh), dim=-1))
        vw_new = wht_fn(self.write_v(h_curr).float().view(-1, self.h_slow, self.dh))
        return k_new, kw_new, vw_new, pos_new, seg_new, top_sal

    @torch.no_grad()
    def query_bank(
        self,
        x_query: torch.Tensor,       # [1, C, d]
        q1_w_slow: torch.Tensor,     # [1, h_slow, C, dh]
        t_start: int,
        bank: HierarchicalMLIBank,
        wht_fn,
        window_size: int = 0,
        eviction_aware: bool = True,
    ) -> torch.Tensor:
        """Queries deduplicated HierarchicalMLIBank with exact eviction boundary & empty-candidate zero."""
        B, C, _ = x_query.shape
        assert B == 1, "Streaming HierarchicalMLIBank supports B=1"
        active_idx = bank.get_deduplicated_active_indices()
        if active_idx.numel() == 0:
            return x_query.new_zeros((1, C, self.d_m))

        k_slot = bank.k_slot[active_idx].float()      # [N, d_k]
        k_w = bank.k_w[active_idx].float()            # [N, h_slow, dh]
        v_w = bank.v_w[active_idx].float()            # [N, h_slow, dh]
        peak_pos = bank.peak_pos[active_idx]          # [N]
        slot_seg = bank.slot_seg[active_idx]          # [N]

        q_slot = F.normalize(self.q_proj(x_query[0]).float(), dim=-1)  # [C, d_k]
        sim = torch.matmul(q_slot, k_slot.T)                           # [C, N]
        t_pos = torch.arange(t_start, t_start + C, device=x_query.device).unsqueeze(1)  # [C, 1]

        if eviction_aware and window_size > 0:
            seg_end = (slot_seg.unsqueeze(0) + 1) * self.seg_len - 1
            causal_ok = seg_end <= (t_pos - window_size)
        else:
            causal_ok = slot_seg.unsqueeze(0) < (t_pos // self.seg_len)

        has_any = causal_ok.any(dim=-1, keepdim=True)  # [C, 1]
        if not has_any.any():
            return x_query.new_zeros((1, C, self.d_m))

        age = (t_pos - peak_pos.unsqueeze(0)).clamp(min=0).float()
        a_s = sim - F.softplus(self.lambda_rec) * torch.log1p(age)
        a_s_masked = a_s.masked_fill(~causal_ok, float("-inf"))

        M = min(self.top_m, active_idx.numel())
        top_a, top_i = torch.topk(a_s_masked, k=M, dim=-1)  # [C, M]
        top_valid = causal_ok.gather(1, top_i)

        tau_sm = self.tau_sm.float().clamp(0.05, 0.15)
        logits_sm = torch.where(top_valid, top_a / tau_sm, torch.full_like(top_a, -1e9))
        sm_w = F.softmax(logits_sm, dim=-1) * top_valid.float()
        sm_w = sm_w / sm_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        sim_top = sim.gather(1, top_i).masked_fill(~top_valid, -1e9)
        max_sim = torch.where(has_any, sim_top.max(dim=-1, keepdim=True).values, torch.zeros_like(has_any, dtype=torch.float32))
        tau_dyn = (self.tau_0.float() + self.tau_proj(self.q_norm(x_query[0])).float()).clamp(0.15, 0.70)
        g_rel = torch.sigmoid(self.kappa_ret.float() * (max_sim - tau_dyn)) * has_any.float()
        w_m = g_rel * sm_w  # [C, M]

        k_m = k_w[top_i]  # [C, M, h_slow, dh]
        v_m = v_w[top_i]  # [C, M, h_slow, dh]
        q_w = q1_w_slow[0].transpose(0, 1).float()  # [C, h_slow, dh]
        dots = (k_m * q_w.unsqueeze(1)).sum(dim=-1)  # [C, M, h_slow]
        y_w = (w_m.unsqueeze(-1).unsqueeze(-1) * dots.unsqueeze(-1) * v_m).sum(dim=1)  # [C, h_slow, dh]
        y_canon = wht_fn(y_w).reshape(1, C, self.d_m)
        y_out = (self.gamma_mli.view(1, 1, -1).float() * y_canon) * has_any.unsqueeze(0).float()
        return y_out.to(x_query.dtype)
