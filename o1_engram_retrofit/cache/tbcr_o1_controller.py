r"""Strict-O(1) Pyramid Cache Layer (`StrictO1PyramidLayer`) & TBCR Boundary Controller (`TBCRStrictO1Controller`).

Implements SPEC-O1-TOTAL-V2 §4.5, §6, §8 with ALL Carbon audit fixes:
  - CRITICAL-1: Eviction-boundary-only extraction before `_write_ring` + post-chunk `commit_evicted_after_chunk()`.
  - CRITICAL-2: Single shared GPU scratch mask `[1, Hq_max, C_max, kv_max]` across all layers, pre-determined
    pre-hook substitution (`m_cnt > 0 or l_cnt > 0`), NaN-safe `mask_rec.add_(log_m * valid)`.
  - CRITICAL-3: Calibrated absolute evidence score `S_raw in [0, 1]`, Gram-Schmidt residual bridges,
    Safe Soft-ID (`alpha_id = 0.18`), Dual Abstention Gate (Relevance Floor + Counterfactual Margin `Lambda_swap`),
    and 3-state `routing_mode in {"csr_stream", "tbcr_routed", "tbcr_abstained"}` (0% raw Quest fallthrough!).
  - CRITICAL-5: Unified permutation sorting `(kp, vp, log_m, slot_pos, blk_id)` + span-aware Contiguous-Run RoPE Rephasing.
  - CRITICAL-6: Logical `orig_page ± 1` neighbor expansion + Tier-D/R deduplication.
  - CRITICAL-7: Fixed `32 KiB` physical-slot bool mask, zero O(T) lists, `freeze_eviction_archive` for eval snapshots.
  - MAJOR-1/5/6: `+\log m` in Stage-1/2, low-freq far-field RoPE Quest UB, `float64` semantic running mean,
    and GPU-side `[-16:]` slice before `.cpu()` for `_prev_chunk_q`.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.cache.bounded_dict import (
    DICT_DIRECTIVE,
    STATE_REVOKED,
    STATE_SUPERSEDED,
    extract_code_artifacts,
    extract_content_stems,
    extract_decision_specs,
    extract_identifiers_with_spec,
    extract_query_coverage_terms,
    extract_titled_entity_pairs,
    has_anaphora_or_followup,
    hash_str_key,
    hash_tok_key,
    identifier_match_ratio_on_text,
    is_history_query,
    is_low_info_echo_or_pleasantry,
    is_temporal_query,
    light_stem,
    norm_identifier,
    normalize_declarative_deixis,
    strip_chat_control_tags,
)
from o1_engram_retrofit.cache.episode_gist import NeuralTopicGistEncoder
from o1_engram_retrofit.cache.masks import make_chunk_sink_window_mask
from o1_engram_retrofit.cache.positions import (
    _rotate_half,
    compute_chunk_position_ids,
    extract_full_attention_inv_freq,
    rephase_keys_fp32,
)
from o1_engram_retrofit.cache.pyramid_kv import (
    TIER_D,
    TIER_L,
    TIER_M,
    TIER_R,
    HostPyramidKV,
    StrictO1PyramidConfig,
)
from o1_engram_retrofit.cache.sink_window import SinkWindowCache, SinkWindowLayer
from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile

ROUTING_CSR: str = "csr_stream"
ROUTING_TBCR: str = "tbcr_routed"
ROUTING_ABSTAINED: str = "tbcr_abstained"


class StrictO1PyramidLayer(SinkWindowLayer):
    """Strict Total-O(1) Sink + Window + Fixed Recall Layer backed by shared `HostPyramidKV`."""

    def __init__(
        self,
        cfg: StrictO1PyramidConfig,
        *,
        pyramid: HostPyramidKV | None = None,
        layer_local_idx: int = 0,
        rephase_sink: bool = True,
        inv_freq: torch.Tensor | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        super().__init__(
            window_size=cfg.window_size,
            sink_size=cfg.effective_sink_size,
            rephase_sink=rephase_sink,
            inv_freq=inv_freq,
            rotary_dim=rotary_dim,
        )
        self.cfg = cfg
        self.pyramid: HostPyramidKV | None = pyramid
        self.layer_local_idx = int(layer_local_idx)
        self.recall_slots = int(cfg.recall_slots)
        self.page_size = int(cfg.page_size)
        self.candidate_mult = max(1, int(cfg.candidate_mult))
        self.strict_causal_chunk = bool(cfg.strict_causal_chunk)
        self.rephase_recall_beyond = cfg.rephase_recall_beyond

        # Fixed O(1) GPU recall buffers
        self.recall_k: torch.Tensor | None = None
        self.recall_v: torch.Tensor | None = None

        # Pre-allocated O(1) CPU eviction stage buffers (Carbon CRITICAL-1)
        self._evict_k_stage: torch.Tensor | None = None  # [Hkv, max_chunk_len, Dh] fp32 CPU
        self._evict_v_stage: torch.Tensor | None = None
        self._evict_count: int = 0
        self._evict_start_pos: int = 0

        # Pre-allocated O(1) CPU selection bool mask (Carbon CRITICAL-7: 32 KiB fixed!)
        self._chosen_slot_mask: torch.Tensor | None = None

        # Transient per-chunk state (0 B GPU retention!)
        self.pending_query: torch.Tensor | None = None
        self._prev_chunk_q: torch.Tensor | None = None  # [Hkv, G, <=16, Dh] fp32 CPU
        self._prev_chunk_lse_loc: torch.Tensor | None = None  # [Hkv, G, <=16] fp32 CPU (Carbon MAJOR-1)
        self.attn_scale: float | None = None
        self.attn_logit_softcapping: float | None = None
        self._active_mask_view: torch.Tensor | None = None
        self._active_mask_neg_inf: float = -65504.0
        self.routing_mode: str = ROUTING_CSR
        self.forced_block_ids: list[int] | None = None
        self.forced_k_slots_cap: int | None = None
        self.forced_max_frac: float = 1.0
        self.last_recalled_len: int = 0
        self.last_max_mult: int = 1
        self.bulk_ingest_mode: bool = False
        self.freeze_eviction_archive: bool = False
        # Turn-internal GPU recall cache (0 B extra GPU memory: reuses `self.recall_k/v` across C=1 decode steps!)
        self._routing_epoch: int = 0
        self._recall_cache_valid: bool = False
        self._recall_cache_epoch: int = -1
        self._recall_cache_len: int = 0
        self._recall_cache_log_m: torch.Tensor | None = None
        self._recall_cache_log_m_max: float = 0.0
        self._recall_cache_vspan: int = 0
        self._recall_cache_evicted_toks: int = -1
        # QA Boundary RecentRing Denoising state (shared 0-B reference to controller's fixed bool mask)
        self.recent_denoise_active: bool = False
        self.recent_denoise_base: int = 0
        self.recent_denoise_hist_end: int = 0
        self.recent_denoise_mask_ref: np.ndarray | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        B, Hkv, _, Dh = key_states.shape
        if self.recall_slots > 0:
            self.recall_k = torch.zeros((B, Hkv, self.recall_slots, Dh), dtype=self.dtype, device=self.device)
            self.recall_v = torch.zeros((B, Hkv, self.recall_slots, Dh), dtype=self.dtype, device=self.device)
        else:
            self.recall_k = None
            self.recall_v = None

        c_cap = max(int(self.cfg.max_chunk_len), 512)
        if self.recall_slots > 0:
            ek = torch.zeros((Hkv, c_cap, Dh), dtype=key_states.dtype)
            ev = torch.zeros((Hkv, c_cap, Dh), dtype=value_states.dtype)
            if key_states.is_cuda:
                try:
                    ek = ek.pin_memory()
                    ev = ev.pin_memory()
                except Exception:
                    pass
            self._evict_k_stage = ek
            self._evict_v_stage = ev
        else:
            self._evict_k_stage = None
            self._evict_v_stage = None
        self._evict_count = 0
        self._evict_start_pos = 0

        n_tot = self.cfg.n_tot
        self._chosen_slot_mask = torch.zeros((n_tot * self.page_size + self.page_size,), dtype=torch.bool)

    def persistent_bytes(self) -> int:
        total = super().persistent_bytes()
        for t in (self.recall_k, self.recall_v):
            if t is not None and t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def local_host_bytes(self) -> int:
        total = 0
        for t in (self._evict_k_stage, self._evict_v_stage, self._chosen_slot_mask):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        super().reset()
        if self.recall_k is not None:
            self.recall_k.zero_()
        if self.recall_v is not None:
            self.recall_v.zero_()
        self._evict_count = 0
        self._evict_start_pos = 0
        self.pending_query = None
        self._prev_chunk_q = None
        self._prev_chunk_lse_loc = None
        self._active_mask_view = None
        self.routing_mode = ROUTING_CSR
        self.forced_block_ids = None
        self.forced_k_slots_cap = None
        self.forced_max_frac = 1.0
        self.last_recalled_len = 0
        self.last_max_mult = 1
        self.bulk_ingest_mode = False
        self.freeze_eviction_archive = False
        self._routing_epoch += 1
        self._recall_cache_valid = False
        self._recall_cache_epoch = -1
        self._recall_cache_len = 0
        self._recall_cache_log_m = None
        self._recall_cache_log_m_max = 0.0
        self._recall_cache_vspan = 0
        self._recall_cache_evicted_toks = -1
        self.recent_denoise_active = False
        self.recent_denoise_base = 0
        self.recent_denoise_hist_end = 0

    def needs_log_mult_mask(self, t0: int) -> bool:
        """Carbon CRITICAL-2: pre-hook deterministic check BEFORE q_proj / update."""
        if not self.cfg.enable_log_mult_bias or self.bulk_ingest_mode or self.pyramid is None:
            return False
        if self.routing_mode == ROUTING_ABSTAINED:
            return False
        if self.pyramid.m_cnt == 0 and self.pyramid.l_cnt == 0:
            return False
        return self._planned_recall_len(t0) > 0

    def _eligible_slot_count(self, t0: int) -> int:
        if self.bulk_ingest_mode or self.recall_slots <= 0 or self.pyramid is None:
            return 0
        if self.routing_mode == ROUTING_ABSTAINED:
            return 0
        rec_start = max(self.sink_size, t0 - (self.window_size - 1))
        if rec_start <= self.sink_size:
            return 0
        return self.pyramid.total_available_slots()

    def _planned_recall_len(self, t0: int) -> int:
        if self.routing_mode == ROUTING_ABSTAINED:
            return 0
        elig = self._eligible_slot_count(t0)
        if elig <= 0:
            return 0
        cap = self.recall_slots
        if self.routing_mode == ROUTING_TBCR and self.forced_k_slots_cap is not None:
            cap = min(cap, max(self.page_size, int(self.forced_k_slots_cap)))
        return min(cap, elig)

    def _causal_staircase_layout(self, t0: int, chunk_len: int) -> tuple[int, int, int]:
        if self.routing_mode == ROUTING_ABSTAINED:
            return 0, 0, 0
        n_elig = self._eligible_slot_count(t0)
        if n_elig <= 0:
            return 0, 0, 0
        r_len = self._planned_recall_len(t0)
        if (
            not self.strict_causal_chunk
            or chunk_len <= 1
            or n_elig <= r_len
            or self.routing_mode == ROUTING_TBCR
            or bool(self.forced_block_ids)
            or (self.rephase_recall_beyond is not None and t0 > self.rephase_recall_beyond)
        ):
            return r_len, r_len, 0
        k_inc = max(4, min(64, r_len // (4 * chunk_len)))
        if k_inc * chunk_len >= r_len:
            k_inc = max(1, r_len // chunk_len)
        r_base = r_len - k_inc * chunk_len
        return r_len, r_base, k_inc

    def _rephase_far_slots_span_aware(
        self,
        t0: int,
        slot_pos_np: np.ndarray,   # [N] int64 logical positions
        blk_ids_np: np.ndarray,    # [N] int64 block ids (`n_tot` = stage_r tail)
        kp: torch.Tensor,          # [N, Dh] out_dtype CPU
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, int]:
        """Carbon CRITICAL-5: Span-aware Contiguous-Run FP32 RoPE Rephasing for coarse + raw slots.

        Returns `(rephased_kp, total_virt_span)` so Sink rephasing stays strictly before the virtual band.
        """
        if self.rephase_recall_beyond is None or self.inv_freq is None or kp.shape[0] == 0 or self.pyramid is None:
            return kp, 0
        dist = t0 - slot_pos_np
        far_mask = dist > int(self.rephase_recall_beyond)
        if not np.any(far_mask):
            return kp, 0
        # Never split a contiguous block/run across the far-rephase boundary (prevents mid-token/mid-decode RoPE jumps!)
        for i in range(1, len(far_mask)):
            if far_mask[i - 1] and not far_mask[i]:
                if int(slot_pos_np[i] - slot_pos_np[i - 1]) <= 32 or int(blk_ids_np[i]) == int(blk_ids_np[i - 1]):
                    far_mask[i] = True

        far_idx = np.nonzero(far_mask)[0]
        n_far = len(far_idx)
        far_pos = slot_pos_np[far_idx]
        far_blk = blk_ids_np[far_idx]
        bspan = self.pyramid.block_span
        n_tot = self.pyramid.n_tot

        # Determine contiguous runs using logical block span adjacency (handles Tier-M/L delta_pos > 1!)
        is_gap = [False] * n_far
        intra_sum = 0
        n_gaps = 0
        for i in range(1, n_far):
            b_prev = int(far_blk[i - 1])
            b_cur = int(far_blk[i])
            diff = max(1, int(far_pos[i] - far_pos[i - 1]))
            same_or_adj_blk = (b_cur == b_prev)
            if (not same_or_adj_blk) and (0 <= b_prev < n_tot) and (0 <= b_cur < n_tot):
                if int(bspan[b_cur, 0]) <= int(bspan[b_prev, 1]) + 1:
                    same_or_adj_blk = True
            if same_or_adj_blk or diff <= 1:
                intra_sum += min(diff, 4)
            else:
                is_gap[i] = True
                n_gaps += 1

        near_mask = ~far_mask
        if np.any(near_mask):
            upper_virt = int(slot_pos_np[near_mask].min()) - 1
            safe_budget = max(intra_sum + n_gaps * 8 + 16, min(2048, upper_virt - self.sink_size))
        else:
            upper_virt = max(self.sink_size + intra_sum + n_gaps * 8, t0 - self.window_size - 1)
            safe_budget = max(intra_sum + n_gaps * 8 + 16, min(2048, int(self.rephase_recall_beyond) // 2))

        if n_gaps > 0:
            sep_gap = max(8, min(64, (safe_budget - intra_sum) // n_gaps))
        else:
            sep_gap = 8

        rel_v = [0] * n_far
        cur_v = 0
        for i in range(1, n_far):
            diff = max(1, int(far_pos[i] - far_pos[i - 1]))
            if is_gap[i]:
                cur_v += min(sep_gap, diff)
            else:
                cur_v += min(diff, 4)
            rel_v[i] = cur_v

        shift_to_upper = upper_virt - cur_v
        virt_far = np.maximum(self.sink_size, np.array(rel_v, dtype=np.int64) + shift_to_upper)
        delta_vec = torch.from_numpy((virt_far - far_pos).astype(np.float32))

        Dh = kp.shape[-1]
        rdim = int(self.inv_freq.numel() * 2) if self.rotary_dim is None else min(int(self.rotary_dim), Dh)
        inv_f = self.inv_freq.detach().float().cpu()
        ang = delta_vec.unsqueeze(1) * inv_f.unsqueeze(0)
        emb = torch.cat([ang, ang], dim=-1)
        cos_f = torch.cos(emb)
        sin_f = torch.sin(emb)
        far_idx_t = torch.from_numpy(far_idx).long()
        kf = kp[far_idx_t].float()
        k_rot = kf[:, :rdim]
        k_sh = (k_rot * cos_f) + (_rotate_half(k_rot) * sin_f)
        if rdim < Dh:
            k_sh = torch.cat([k_sh, kf[:, rdim:]], dim=-1)
        kp = kp.clone()
        kp[far_idx_t] = k_sh.to(out_dtype)
        return kp, cur_v + 1

    def _attn_scale_val(self, dh: int) -> float:
        if self.attn_scale is not None and self.attn_scale > 0.0:
            return float(self.attn_scale)
        return 1.0 / math.sqrt(float(max(1, dh)))

    def _apply_softcap(self, scores: torch.Tensor) -> torch.Tensor:
        cap = self.attn_logit_softcapping
        if cap is not None and cap > 0.0:
            return torch.tanh(scores / float(cap)) * float(cap)
        return scores

    def _compute_local_lse(
        self,
        q_gpu: torch.Tensor,          # [1, Hq, C_q, Dh] on GPU
        current_k: torch.Tensor | None,  # [1, Hkv, C_q, Dh] on GPU
        t0: int,
    ) -> torch.Tensor:
        """Carbon MAJOR-1: Exact 0-bit zero-lookahead local denominator `lse_loc [Hkv, G, C_q]` FP32 CPU.

        Includes rephased `sink_k`, live `ring_k` (`< t0`), and strictly causal lower-triangular
        `current_k` (`j <= b_step`). Calibrates GQA head-mass voting so local-only heads cannot
        hijack long-range recall slots!
        """
        B, Hq, C_q, Dh = q_gpu.shape
        Hkv = int(self.recall_k.shape[1]) if self.recall_k is not None else int(current_k.shape[1] if current_k is not None else Hq)
        G = max(1, Hq // Hkv)
        scale = self._attn_scale_val(Dh)
        S = self.sink_size
        W = self.window_size

        parts: list[torch.Tensor] = []
        n_sink = min(t0, S)
        if n_sink > 0 and self.sink_k is not None:
            if (
                self.rephase_sink
                and t0 >= W + S
                and self.sink_k_fp32_origin is not None
                and self.inv_freq is not None
                and (self.rephase_recall_beyond is None or t0 > self.rephase_recall_beyond)
            ):
                band_span = max(self.recall_slots, 1024)
                delta_chunk = max(0, t0 - W - band_span - S)
                sk = rephase_keys_fp32(
                    self.sink_k_fp32_origin[:, :, :n_sink, :],
                    delta_pos=delta_chunk,
                    inv_freq=self.inv_freq,
                    rotary_dim=self.rotary_dim,
                    out_dtype=q_gpu.dtype,
                )
            else:
                sk = self.sink_k[:, :, :n_sink, :]
            parts.append(sk[0])  # [Hkv, n_sink, Dh]

        rec_start = max(S, t0 - (W - 1))
        rec_len = max(0, t0 - rec_start)
        if rec_len > 0 and self.ring_k is not None:
            rk, _ = self._read_ring_tail(rec_len)
            parts.append(rk[0])  # [Hkv, rec_len, Dh]

        q_r = q_gpu[0].reshape(Hkv, G, C_q, Dh).float()  # [Hkv, G, C_q, Dh]
        lse_out: torch.Tensor | None = None

        if parts:
            k_past = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)  # [Hkv, N_past, Dh]
            q_flat = q_r.reshape(Hkv, G * C_q, Dh)
            s_past = torch.bmm(q_flat, k_past.float().transpose(1, 2)) * scale  # [Hkv, G*C_q, N_past]
            s_past = self._apply_softcap(s_past)
            lse_out = torch.logsumexp(s_past, dim=-1).reshape(Hkv, G, C_q)

        if current_k is not None and int(current_k.shape[2]) == C_q:
            # Strictly causal lower-triangular in-chunk keys (`j <= b_step`, 0-bit zero-lookahead!)
            k_cur = current_k[0].float()  # [Hkv, C_q, Dh]
            q_flat = q_r.reshape(Hkv, G * C_q, Dh)
            s_cur = (torch.bmm(q_flat, k_cur.transpose(1, 2)) * scale).reshape(Hkv, G, C_q, C_q)
            s_cur = self._apply_softcap(s_cur)
            if C_q > 1:
                tri_mask = torch.triu(torch.ones((C_q, C_q), device=s_cur.device, dtype=torch.bool), diagonal=1)
                s_cur = s_cur.masked_fill(tri_mask.view(1, 1, C_q, C_q), float("-inf"))
            lse_cur = torch.logsumexp(s_cur, dim=-1)
            lse_out = lse_cur if lse_out is None else torch.logaddexp(lse_out, lse_cur)

        if lse_out is None:
            return torch.full((Hkv, G, C_q), -1e9, dtype=torch.float32)
        return lse_out.detach().cpu()

    def _compute_quest_ub(
        self,
        q_grp: torch.Tensor,      # [Hkv, M, Dh] fp32
        elig_blks: torch.Tensor,  # [Nb] long
        t0: int,
    ) -> torch.Tensor:
        r"""Carbon CRITICAL-1 Exact Zero-Cancellation Quest UB `[Hkv, M, Nb]` from `(k_zp, k_s)`.

        Exact identity for interval `[z - 127*s, z + 127*s]`:
          `max_x (q * x) == q * z + |q| * (127 * s)`.
        """
        assert self.pyramid is not None
        Dh = self.pyramid.dh
        scale = self._attn_scale_val(Dh)
        li = self.layer_local_idx
        kz = self.pyramid.k_zp[li, :, elig_blks, 0, :].float()          # [Hkv, Nb, Dh]
        krad = self.pyramid.k_s[li, :, elig_blks, 0, :].float() * 127.0 # [Hkv, Nb, Dh]
        q_abs = q_grp.abs()

        # Carbon MAJOR-5: For far-field RoPE models, avoid OOD high-frequency phase aliasing in Quest UB
        if (
            self.rephase_recall_beyond is not None
            and self.pyramid.inv_freq_cpu is not None
            and t0 > int(self.rephase_recall_beyond)
        ):
            rdim = int(self.pyramid.rotary_dim or (self.pyramid.inv_freq_cpu.numel() * 2))
            if rdim < Dh:
                # Partial RoPE (e.g. Qwen3.5): use non-rotary dimensions strictly!
                ub = (
                    torch.bmm(q_grp[:, :, rdim:], kz[:, :, rdim:].transpose(1, 2))
                    + torch.bmm(q_abs[:, :, rdim:], krad[:, :, rdim:].transpose(1, 2))
                ) * (1.0 / math.sqrt(float(Dh - rdim)))
            else:
                # Full RoPE: keep low-frequency dims (inv_freq * dist < pi/2 -> half-quarter tail)
                inv_f = self.pyramid.inv_freq_cpu
                low_mask = (inv_f * float(max(1, t0))) < (math.pi * 0.5)
                if int(low_mask.sum().item()) >= 4:
                    full_m = torch.cat([low_mask, low_mask], dim=0)
                    ub = (
                        torch.bmm(q_grp[:, :, full_m], kz[:, :, full_m].transpose(1, 2))
                        + torch.bmm(q_abs[:, :, full_m], krad[:, :, full_m].transpose(1, 2))
                    ) * (1.0 / math.sqrt(float(int(full_m.sum().item()))))
                else:
                    ub = (torch.bmm(q_grp, kz.transpose(1, 2)) + torch.bmm(q_abs, krad.transpose(1, 2))) * scale
        else:
            ub = (torch.bmm(q_grp, kz.transpose(1, 2)) + torch.bmm(q_abs, krad.transpose(1, 2))) * scale

        ub = self._apply_softcap(ub)

        # Carbon MAJOR-1: add +\log m_max per block so coarse prototypes aren't starved in Stage-1!
        if self.cfg.enable_log_mult_bias:
            lm_b = torch.from_numpy(self.pyramid.block_log_m_max[elig_blks.numpy()]).view(1, 1, -1)
            ub = ub + lm_b
        return ub

    def _recent_fill_slots(self, chosen_mask: torch.Tensor, need: int, elig_blks_np: np.ndarray) -> torch.Tensor:
        """O(K_slots) recent-evicted slot fill (Carbon CRITICAL-7: NEVER allocates range(n_elig_tok)!)."""
        assert self.pyramid is not None
        P = self.page_size
        base_tail = self.pyramid.n_tot * P
        out: list[int] = []

        # 1. Unsealed stage_r tail first (most recent evicted tokens)
        for ti in range(self.pyramid.stage_r_len - 1, -1, -1):
            fs = base_tail + ti
            if not bool(chosen_mask[fs]):
                out.append(fs)
                if len(out) >= need:
                    return torch.tensor(out, dtype=torch.long)

        # 2. Eligible blocks sorted by descending `block_span[:, 1]` (fixed <= N_tot = 2048!)
        if elig_blks_np.size > 0:
            order = np.argsort(-self.pyramid.block_span[elig_blks_np, 1], kind="mergesort")
            for idx in order:
                b = int(elig_blks_np[idx])
                s0 = b * P
                for s_off in range(P - 1, -1, -1):
                    fs = s0 + s_off
                    if not bool(chosen_mask[fs]):
                        out.append(fs)
                        if len(out) >= need:
                            return torch.tensor(out, dtype=torch.long)
        return torch.tensor(out, dtype=torch.long)

    def _select_and_load_recalled_slots(
        self,
        t0: int,
        out_dtype: torch.dtype,
        chunk_len: int = 1,
        current_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int, int]:
        """Returns `(recall_k, recall_v, log_m [Hkv, R_len], R_len, max_virt_span)`."""
        if (
            self.recall_k is None
            or self.recall_v is None
            or self.pyramid is None
            or self._chosen_slot_mask is None
            or self.routing_mode == ROUTING_ABSTAINED
        ):
            return None, None, None, 0, 0

        # Defensive lockstep guard (Carbon MAJOR-1): snapshot restore clears `_prev_chunk_q` directly
        if self._prev_chunk_q is None:
            self._prev_chunk_lse_loc = None

        pyr = self.pyramid
        # Fast-path: Turn-internal GPU recall cache hit during ROUTING_TBCR (0 CPU dequant / 0 RoPE / 0 H2D!)
        if (
            self.routing_mode == ROUTING_TBCR
            and self._recall_cache_valid
            and self._recall_cache_epoch == self._routing_epoch
            and self._recall_cache_evicted_toks == pyr.committed_evicted_tokens
            and self._recall_cache_len > 0
        ):
            rl = self._recall_cache_len
            return (
                self.recall_k[:, :, :rl, :],
                self.recall_v[:, :, :rl, :],
                self._recall_cache_log_m,
                rl,
                self._recall_cache_vspan,
            )

        P = self.page_size
        li = self.layer_local_idx
        Hkv = self.recall_k.shape[1]
        Dh = self.recall_k.shape[-1]
        scale = self._attn_scale_val(Dh)
        base_tail = pyr.n_tot * P

        elig_mask_np = pyr.active_block_mask(deduplicate_tier_d_against_r=True)
        elig_blks_np = np.nonzero(elig_mask_np)[0]
        n_elig_blks = int(elig_blks_np.size)
        n_tail = pyr.stage_r_len
        n_elig_slots = n_elig_blks * P + n_tail
        if n_elig_slots <= 0:
            return None, None, None, 0, 0

        R_len, r_base, k_inc = self._causal_staircase_layout(t0, chunk_len)
        if R_len <= 0:
            return None, None, None, 0, 0

        elig_blks_t = torch.from_numpy(elig_blks_np).long()
        p_offs = torch.arange(P, dtype=torch.long)
        tail_slots = torch.arange(base_tail, base_tail + n_tail, dtype=torch.long) if n_tail > 0 else None

        # Case 1: ALL eligible slots fit inside R_len -> 100% EXACT full archived slots!
        if n_elig_slots <= R_len and self.routing_mode != ROUTING_TBCR:
            if self.pending_query is not None and self.strict_causal_chunk:
                lse_full = self._compute_local_lse(self.pending_query, current_k, t0)[:, :, -16:]
                # Carbon MAJOR-6: slice [-16:] on GPU BEFORE .cpu()!
                q_sv = self.pending_query[0, :, -16:, :].detach().float().cpu()
                Hq_s, C_s, _ = q_sv.shape
                G_s = max(1, Hq_s // Hkv)
                q_hist_new = q_sv.reshape(Hkv, G_s, C_s, Dh)
                if self._prev_chunk_q is None or self._prev_chunk_lse_loc is None:
                    self._prev_chunk_q = q_hist_new.contiguous()
                    self._prev_chunk_lse_loc = lse_full.contiguous()
                else:
                    self._prev_chunk_q = torch.cat([self._prev_chunk_q, q_hist_new], dim=2)[:, :, -16:, :].contiguous()
                    self._prev_chunk_lse_loc = torch.cat([self._prev_chunk_lse_loc, lse_full], dim=2)[:, :, -16:].contiguous()

            all_slots = (elig_blks_t.unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1) if n_elig_blks > 0 else torch.empty((0,), dtype=torch.long)
            if tail_slots is not None:
                all_slots = torch.cat([all_slots, tail_slots], dim=0)

            buf_k = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            buf_v = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            log_m_all = torch.zeros((Hkv, R_len), dtype=torch.float32)
            max_vspan = 0
            for h in range(Hkv):
                kp, vp, lm, spos, b_ids = pyr.gather_layer_head_kv_with_meta(li, h, all_slots, out_dtype)
                perm = np.argsort(spos, kind="mergesort")
                pt = torch.from_numpy(perm).long()
                kp, vp, lm = kp[pt], vp[pt], lm[pt]
                spos, b_ids = spos[perm], b_ids[perm]
                kp, vs = self._rephase_far_slots_span_aware(t0, spos, b_ids, kp, out_dtype)
                max_vspan = max(max_vspan, vs)
                buf_k[0, h, : kp.shape[0]] = kp
                buf_v[0, h, : vp.shape[0]] = vp
                log_m_all[h, : lm.shape[0]] = lm
            self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
            self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
            return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], log_m_all, R_len, max_vspan

        # Case 2-CSR: Strictly Causal Zero-Lookahead Staircase Recall (chunk_len > 1, k_inc > 0)
        if k_inc > 0 and self.pending_query is not None and n_elig_blks > 0:
            lse_loc_cur = self._compute_local_lse(self.pending_query, current_k, t0)  # [Hkv, G, C_q]
            q = self.pending_query[0].detach().float().cpu()  # [Hq, C_q, Dh]
            Hq, C_q, _ = q.shape
            G = max(1, Hq // Hkv)
            q_4d = q.reshape(Hkv, G, C_q, Dh)

            if self._prev_chunk_q is not None and self._prev_chunk_lse_loc is not None:
                q_base_4d = self._prev_chunk_q
                lse_base_3d = self._prev_chunk_lse_loc
                self._prev_chunk_q = torch.cat([self._prev_chunk_q, q_4d[:, :, -16:, :]], dim=2)[:, :, -16:, :].contiguous()
                self._prev_chunk_lse_loc = torch.cat([self._prev_chunk_lse_loc, lse_loc_cur[:, :, -16:]], dim=2)[:, :, -16:].contiguous()
            else:
                q_base_4d = q_4d[:, :, :1, :]
                lse_base_3d = lse_loc_cur[:, :, :1]
                self._prev_chunk_q = q_4d[:, :, -16:, :].contiguous()
                self._prev_chunk_lse_loc = lse_loc_cur[:, :, -16:].contiguous()

            M_base = int(q_base_4d.shape[2])
            # Exponential recency decay across previous chunk queries (newest query = 1.0, older = 0.85^age)
            rec_w_base = torch.tensor([0.85 ** (M_base - 1 - i) for i in range(M_base)], dtype=torch.float32)  # [M_base]
            rec_w_grp = rec_w_base.unsqueeze(0).expand(G, M_base).reshape(G * M_base, 1)  # [G*M_base, 1]

            qb_grp = q_base_4d.reshape(Hkv, G * M_base, Dh)
            lse_b_grp = lse_base_3d.reshape(Hkv, G * M_base, 1)
            base_cand_b = min(n_elig_blks, max(64, self.candidate_mult * ((max(1, r_base) + P - 1) // P)))
            ub_b = self._compute_quest_ub(qb_grp, elig_blks_t, t0)
            rel_ub_b = ub_b - torch.maximum(ub_b.amax(dim=-1, keepdim=True), lse_b_grp) + torch.log(rec_w_grp.clamp(min=1e-6)).unsqueeze(0)
            top_b_base_loc = torch.topk(rel_ub_b.amax(dim=1), k=base_cand_b, dim=-1).indices  # [Hkv, base_cand_b]

            q_cur_grp = q_4d.reshape(Hkv, G * C_q, Dh)
            ub_c = self._compute_quest_ub(q_cur_grp, elig_blks_t, t0)
            ub_c = ub_c.reshape(Hkv, G, C_q, n_elig_blks)
            rel_ub_c = ub_c - torch.maximum(ub_c.amax(dim=-1, keepdim=True), lse_loc_cur.unsqueeze(-1))
            step_b_sc = rel_ub_c.amax(dim=1)  # [Hkv, C_q, Nb]
            step_cand_b = min(n_elig_blks, max(96, self.candidate_mult * ((k_inc + P - 1) // P) + 32))
            top_b_steps_loc = torch.topk(step_b_sc, k=step_cand_b, dim=-1).indices  # [Hkv, C_q, step_cand_b]

            buf_k = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            buf_v = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            log_m_all = torch.zeros((Hkv, R_len), dtype=torch.float32)
            chosen_mask = self._chosen_slot_mask

            for h in range(Hkv):
                chosen_mask.zero_()
                slot_parts: list[torch.Tensor] = []

                if r_base > 0:
                    blks_b = elig_blks_t[top_b_base_loc[h]]
                    ct_b = (blks_b.unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                    if tail_slots is not None:
                        ct_b = torch.cat([ct_b, tail_slots], dim=0)
                    if ct_b.numel() > r_base:
                        kc_b, lm_b = pyr.gather_layer_head_keys_fp32(li, h, ct_b)
                        scores_b = self._apply_softcap((qb_grp[h] @ kc_b.T) * scale)
                        if self.cfg.enable_log_mult_bias:
                            scores_b = scores_b + lm_b.unsqueeze(0)
                        # Carbon MAJOR-1: Exact Z_local-calibrated GQA head-mass voting!
                        lse_ev_b = torch.logsumexp(scores_b, dim=-1, keepdim=True)
                        lse_tot_b = torch.logaddexp(lse_b_grp[h], lse_ev_b)
                        w_b = torch.exp(scores_b - lse_tot_b) * rec_w_grp
                        sel_b = ct_b[torch.topk(w_b.sum(dim=0), k=r_base).indices]
                    else:
                        sel_b = ct_b[:r_base]
                    slot_parts.append(sel_b)
                    chosen_mask[sel_b] = True

                for b_step in range(C_q):
                    blks_s = elig_blks_t[top_b_steps_loc[h, b_step]]
                    ct_s = (blks_s.unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                    if tail_slots is not None:
                        ct_s = torch.cat([ct_s, tail_slots], dim=0)
                    ct_u = ct_s[~chosen_mask[ct_s]]
                    if ct_u.numel() < k_inc:
                        tmp_extra = self._recent_fill_slots(chosen_mask, k_inc - int(ct_u.numel()), elig_blks_np)
                        if tmp_extra.numel() > 0:
                            if ct_u.numel() > 0:
                                dup_set = set(ct_u.tolist())
                                tmp_extra = torch.tensor([x for x in tmp_extra.tolist() if x not in dup_set], dtype=torch.long)
                            ct_u = torch.cat([ct_u, tmp_extra], dim=0) if tmp_extra.numel() > 0 else ct_u
                    if ct_u.numel() > k_inc:
                        kc_s, lm_s = pyr.gather_layer_head_keys_fp32(li, h, ct_u)
                        q_step = q_4d[h, :, b_step, :]
                        scores_s = self._apply_softcap((q_step @ kc_s.T) * scale)
                        if self.cfg.enable_log_mult_bias:
                            scores_s = scores_s + lm_s.unsqueeze(0)
                        lse_ev_s = torch.logsumexp(scores_s, dim=-1, keepdim=True)
                        lse_tot_s = torch.logaddexp(lse_loc_cur[h, :, b_step : b_step + 1], lse_ev_s)
                        w_s = torch.exp(scores_s - lse_tot_s)
                        sel_s = ct_u[torch.topk(w_s.sum(dim=0), k=k_inc).indices]
                    else:
                        sel_s = ct_u[:k_inc]
                    slot_parts.append(sel_s)
                    chosen_mask[sel_s] = True

                # Carbon CRITICAL-5: preserve CSR bucket boundaries! Sort ONLY inside r_base and inside each bucket b!
                all_slots = torch.cat(slot_parts, dim=0)
                kp, vp, lm, spos, _ = pyr.gather_layer_head_kv_with_meta(li, h, all_slots, out_dtype)
                if r_base > 1:
                    perm0 = np.argsort(spos[:r_base], kind="mergesort")
                    p0t = torch.from_numpy(perm0).long()
                    kp[:r_base] = kp[:r_base][p0t]
                    vp[:r_base] = vp[:r_base][p0t]
                    lm[:r_base] = lm[:r_base][p0t]
                for b_step in range(C_q):
                    st_i = r_base + b_step * k_inc
                    en_i = st_i + k_inc
                    if en_i - st_i > 1:
                        pb = np.argsort(spos[st_i:en_i], kind="mergesort")
                        pbt = torch.from_numpy(pb).long()
                        kp[st_i:en_i] = kp[st_i:en_i][pbt]
                        vp[st_i:en_i] = vp[st_i:en_i][pbt]
                        lm[st_i:en_i] = lm[st_i:en_i][pbt]
                buf_k[0, h] = kp
                buf_v[0, h] = vp
                log_m_all[h] = lm

            self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
            self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
            return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], log_m_all, R_len, 0

        # Case 2-Standard / TBCR Routed: Exact 2-Stage GQA-Fair Softmax Selection or TBCR Forced Blocks
        forced_slots: list[int] = []
        forced_blk_set: set[int] = set()
        forced_single_pages: set[int] = set()
        if self.forced_block_ids:
            frac = max(0.25, min(1.0, float(self.forced_max_frac)))
            max_forced_blks = max(1, int((R_len * frac) // P)) if self.routing_mode == ROUTING_TBCR else max(1, (R_len * 3) // (4 * P))
            for bid in self.forced_block_ids:
                if (
                    0 <= bid < pyr.n_tot
                    and bool(pyr.block_valid[bid])
                    and int(pyr.block_state[bid]) != STATE_REVOKED
                    and bid not in forced_blk_set
                ):
                    op0_f = int(pyr.block_orig_page[bid])
                    op1_f = int(pyr.block_orig_page_end[bid])
                    if op0_f >= 0 and op0_f == op1_f:
                        if op0_f in forced_single_pages:
                            continue
                        forced_single_pages.add(op0_f)
                    forced_blk_set.add(bid)
                    s0 = bid * P
                    forced_slots.extend(range(s0, s0 + P))
                    if len(forced_blk_set) >= max_forced_blks:
                        break
        need_slots = max(0, R_len - len(forced_slots))

        # Tight peaked TBCR mode (need_slots == 0): zero distractor noise!
        if forced_slots and (self.routing_mode == ROUTING_TBCR and need_slots == 0):
            chosen_mask = self._chosen_slot_mask
            chosen_mask.zero_()
            ft = torch.tensor(forced_slots[:R_len], dtype=torch.long)
            chosen_mask[ft] = True
            all_slots = ft[:R_len]

            actual_r = int(all_slots.numel())
            buf_k = torch.zeros((1, Hkv, actual_r, Dh), dtype=out_dtype)
            buf_v = torch.zeros((1, Hkv, actual_r, Dh), dtype=out_dtype)
            log_m_all = torch.zeros((Hkv, actual_r), dtype=torch.float32)
            max_vspan = 0
            for h in range(Hkv):
                kp, vp, lm, spos, b_ids = pyr.gather_layer_head_kv_with_meta(li, h, all_slots, out_dtype)
                perm = np.argsort(spos, kind="mergesort")
                pt = torch.from_numpy(perm).long()
                kp, vp, lm = kp[pt], vp[pt], lm[pt]
                spos, b_ids = spos[perm], b_ids[perm]
                kp, vs = self._rephase_far_slots_span_aware(t0, spos, b_ids, kp, out_dtype)
                max_vspan = max(max_vspan, vs)
                buf_k[0, h] = kp
                buf_v[0, h] = vp
                log_m_all[h] = lm
            self.recall_k[:, :, :actual_r, :].copy_(buf_k, non_blocking=False)
            self.recall_v[:, :, :actual_r, :].copy_(buf_v, non_blocking=False)
            self._recall_cache_valid = True
            self._recall_cache_epoch = self._routing_epoch
            self._recall_cache_len = actual_r
            self._recall_cache_log_m = log_m_all
            self._recall_cache_log_m_max = float(log_m_all.max().item()) if log_m_all.numel() > 0 else 0.0
            self._recall_cache_vspan = max_vspan
            self._recall_cache_evicted_toks = pyr.committed_evicted_tokens
            return self.recall_k[:, :, :actual_r, :], self.recall_v[:, :, :actual_r, :], log_m_all, actual_r, max_vspan

        # Carbon Post-Audit BUG-1 fix: Exclude forced_blk_set AND their Tier-R/Tier-D single-page twins
        # from Quest complement & _recent_fill_slots so no 16-token block is ever recalled twice (+log 2 distortion)!
        if forced_blk_set or forced_single_pages:
            comp_elig_np = np.array(
                [
                    int(b)
                    for b in elig_blks_np.tolist()
                    if int(b) not in forced_blk_set
                    and not (
                        int(pyr.block_orig_page[b]) >= 0
                        and int(pyr.block_orig_page[b]) == int(pyr.block_orig_page_end[b])
                        and int(pyr.block_orig_page[b]) in forced_single_pages
                    )
                ],
                dtype=np.int64,
            )
        else:
            comp_elig_np = elig_blks_np
        n_comp_blks = int(comp_elig_np.size)
        comp_elig_t = torch.from_numpy(comp_elig_np).long() if n_comp_blks > 0 else torch.empty((0,), dtype=torch.long)

        # Standard 2-Stage GQA-Fair Z_local-Calibrated Softmax Selection over Fixed `N_tot` Pyramid Blocks
        buf_k = torch.zeros((1, Hkv, R_len, Dh), dtype=out_dtype)
        buf_v = torch.zeros((1, Hkv, R_len, Dh), dtype=out_dtype)
        log_m_all = torch.zeros((Hkv, R_len), dtype=torch.float32)
        max_vspan = 0
        chosen_mask = self._chosen_slot_mask

        if need_slots > 0 and self.pending_query is not None and n_comp_blks > 0:
            lse_loc_std = self._compute_local_lse(self.pending_query, current_k, t0)  # [Hkv, G, C_q]
            q = self.pending_query[0].detach().float().cpu()
            Hq, C_q, _ = q.shape
            G = max(1, Hq // Hkv)
            q_grp = q.reshape(Hkv, G * C_q, Dh)
            lse_std_grp = lse_loc_std.reshape(Hkv, G * C_q, 1)

            cand_b_target = min(n_comp_blks, max(64, self.candidate_mult * ((need_slots + P - 1) // P)))
            ub = self._compute_quest_ub(q_grp, comp_elig_t, t0)
            rel_ub = ub - torch.maximum(ub.amax(dim=-1, keepdim=True), lse_std_grp)
            top_b_loc = torch.topk(rel_ub.amax(dim=1), k=cand_b_target, dim=-1).indices  # [Hkv, cand_b_target]

            for h in range(Hkv):
                chosen_mask.zero_()
                ft = torch.tensor(forced_slots, dtype=torch.long) if forced_slots else torch.empty((0,), dtype=torch.long)
                if ft.numel() > 0:
                    chosen_mask[ft] = True

                cand_b = comp_elig_t[top_b_loc[h]]
                cand_slots = (cand_b.unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                if tail_slots is not None:
                    cand_slots = torch.cat([cand_slots, tail_slots], dim=0)
                if ft.numel() > 0:
                    cand_slots = cand_slots[~chosen_mask[cand_slots]]

                if cand_slots.numel() > need_slots:
                    kc, lm_c = pyr.gather_layer_head_keys_fp32(li, h, cand_slots)
                    s_tok = self._apply_softcap((q_grp[h] @ kc.T) * scale)
                    if self.cfg.enable_log_mult_bias:
                        s_tok = s_tok + lm_c.unsqueeze(0)
                    lse_ev_t = torch.logsumexp(s_tok, dim=-1, keepdim=True)
                    lse_tot_t = torch.logaddexp(lse_std_grp[h], lse_ev_t)
                    w_tok = torch.exp(s_tok - lse_tot_t)
                    sel_slots = cand_slots[torch.topk(w_tok.sum(dim=0), k=need_slots).indices]
                elif cand_slots.numel() >= need_slots:
                    sel_slots = cand_slots[:need_slots]
                else:
                    if cand_slots.numel() > 0:
                        chosen_mask[cand_slots] = True
                    extra = self._recent_fill_slots(chosen_mask, need_slots - int(cand_slots.numel()), comp_elig_np)
                    sel_slots = torch.cat([cand_slots, extra], dim=0) if extra.numel() > 0 else cand_slots

                all_slots = torch.cat([ft, sel_slots], dim=0)[:R_len]
                kp, vp, lm, spos, b_ids = pyr.gather_layer_head_kv_with_meta(li, h, all_slots, out_dtype)
                perm = np.argsort(spos, kind="mergesort")
                pt = torch.from_numpy(perm).long()
                kp, vp, lm = kp[pt], vp[pt], lm[pt]
                spos, b_ids = spos[perm], b_ids[perm]
                kp, vs = self._rephase_far_slots_span_aware(t0, spos, b_ids, kp, out_dtype)
                max_vspan = max(max_vspan, vs)
                buf_k[0, h, : kp.shape[0]] = kp
                buf_v[0, h, : vp.shape[0]] = vp
                log_m_all[h, : lm.shape[0]] = lm
        else:
            chosen_mask.zero_()
            ft = torch.tensor(forced_slots[:R_len], dtype=torch.long) if forced_slots else torch.empty((0,), dtype=torch.long)
            if ft.numel() > 0:
                chosen_mask[ft] = True
            rem = self._recent_fill_slots(chosen_mask, need_slots, comp_elig_np) if need_slots > 0 else torch.empty((0,), dtype=torch.long)
            all_slots = torch.cat([ft, rem], dim=0)[:R_len]
            for h in range(Hkv):
                kp, vp, lm, spos, b_ids = pyr.gather_layer_head_kv_with_meta(li, h, all_slots, out_dtype)
                perm = np.argsort(spos, kind="mergesort")
                pt = torch.from_numpy(perm).long()
                kp, vp, lm = kp[pt], vp[pt], lm[pt]
                spos, b_ids = spos[perm], b_ids[perm]
                kp, vs = self._rephase_far_slots_span_aware(t0, spos, b_ids, kp, out_dtype)
                max_vspan = max(max_vspan, vs)
                buf_k[0, h, : kp.shape[0]] = kp
                buf_v[0, h, : vp.shape[0]] = vp
                log_m_all[h, : lm.shape[0]] = lm

        self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
        self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
        if self.routing_mode == ROUTING_TBCR:
            self._recall_cache_valid = True
            self._recall_cache_epoch = self._routing_epoch
            self._recall_cache_len = R_len
            self._recall_cache_log_m = log_m_all
            self._recall_cache_log_m_max = float(log_m_all.max().item()) if log_m_all.numel() > 0 else 0.0
            self._recall_cache_vspan = max_vspan
            self._recall_cache_evicted_toks = pyr.committed_evicted_tokens
        return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], log_m_all, R_len, max_vspan

    def _stage_evicted_before_overwrite(
        self,
        t0: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        """Carbon CRITICAL-1: extracts ONLY tokens `[elig(t0), elig(t0+C))` evicted from `recent_ring`."""
        self._evict_count = 0
        if self.freeze_eviction_archive or self._evict_k_stage is None or self._evict_v_stage is None or key_states.shape[0] != 1:
            return
        C = int(key_states.shape[2])
        S = self.sink_size
        W = self.window_size
        e0 = max(S, t0 - (W - 1))
        e1 = max(S, (t0 + C) - (W - 1))
        n_ev = max(0, e1 - e0)
        if n_ev <= 0:
            return
        cap = int(self._evict_k_stage.shape[1])
        if n_ev > cap:
            # Clamp to last `cap` evicted tokens if caller passed giant chunk > cap
            e0 = e1 - cap
            n_ev = cap

        off = 0
        # 1. Evicted tokens currently resident in `ring_k / ring_v` (`e0 <= j < min(e1, t0)`)
        # Async DMA into pinned `_evict_k_stage/_evict_v_stage` (1 batch sync in `commit_evicted_after_chunk`!)
        n_from_ring = max(0, min(e1, t0) - e0)
        if n_from_ring > 0 and self.ring_k is not None and self.ring_v is not None:
            # Token `j` in ring is at `(ring_ptr - (t0 - j)) % W`
            start_slot = (self.ring_ptr - (t0 - e0)) % W
            if start_slot + n_from_ring <= W:
                rk = self.ring_k[0, :, start_slot : start_slot + n_from_ring, :]
                rv = self.ring_v[0, :, start_slot : start_slot + n_from_ring, :]
                self._evict_k_stage[:, :n_from_ring, :].copy_(rk.detach(), non_blocking=True)
                self._evict_v_stage[:, :n_from_ring, :].copy_(rv.detach(), non_blocking=True)
            else:
                first = W - start_slot
                rem = n_from_ring - first
                self._evict_k_stage[:, :first, :].copy_(self.ring_k[0, :, start_slot:, :].detach(), non_blocking=True)
                self._evict_v_stage[:, :first, :].copy_(self.ring_v[0, :, start_slot:, :].detach(), non_blocking=True)
                self._evict_k_stage[:, first:n_from_ring, :].copy_(self.ring_k[0, :, :rem, :].detach(), non_blocking=True)
                self._evict_v_stage[:, first:n_from_ring, :].copy_(self.ring_v[0, :, :rem, :].detach(), non_blocking=True)
            off = n_from_ring

        # 2. Evicted tokens coming directly from incoming chunk (`max(e0, t0) <= j < e1`)
        if off < n_ev:
            c_start = max(e0, t0) - t0
            take = n_ev - off
            self._evict_k_stage[:, off:n_ev, :].copy_(key_states[0, :, c_start : c_start + take, :].detach(), non_blocking=True)
            self._evict_v_stage[:, off:n_ev, :].copy_(value_states[0, :, c_start : c_start + take, :].detach(), non_blocking=True)

        self._evict_start_pos = e0
        self._evict_count = n_ev

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        t0 = self.cumulative_length
        C = int(key_states.shape[2])
        S = self.sink_size
        W = self.window_size

        # 1. Select recalled slots first so we know exact `r_len` and `max_vspan` for Sink rephasing
        rk_ev, rv_ev, log_m_ev, r_len, max_vspan = self._select_and_load_recalled_slots(
            t0, key_states.dtype, chunk_len=C, current_k=key_states
        )
        self.last_recalled_len = r_len
        self.pending_query = None

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []

        # 2. Sink tokens [0 .. min(t0, S)-1]
        n_sink = min(t0, S)
        if n_sink > 0:
            assert self.sink_k is not None and self.sink_v is not None
            if (
                self.rephase_sink
                and t0 >= W + S
                and self.sink_k_fp32_origin is not None
                and self.inv_freq is not None
                and (self.rephase_recall_beyond is None or t0 > self.rephase_recall_beyond)
            ):
                # Carbon CRITICAL-5: place Sink strictly BEFORE virtual recalled band!
                band_span = max(r_len, max_vspan + 64, 1024)
                delta_chunk = max(0, t0 - W - band_span - S)
                sk = rephase_keys_fp32(
                    self.sink_k_fp32_origin[:, :, :n_sink, :],
                    delta_pos=delta_chunk,
                    inv_freq=self.inv_freq,
                    rotary_dim=self.rotary_dim,
                    out_dtype=key_states.dtype,
                )
            else:
                sk = self.sink_k[:, :, :n_sink, :]
            parts_k.append(sk)
            parts_v.append(self.sink_v[:, :, :n_sink, :])

        # 3. Recalled slots + in-place `+\log m_r` injection into shared GPU scratch mask (Carbon CRITICAL-2!)
        if rk_ev is not None and rv_ev is not None and r_len > 0:
            parts_k.append(rk_ev)
            parts_v.append(rv_ev)
            lm_max_v = (
                self._recall_cache_log_m_max
                if (self.routing_mode == ROUTING_TBCR and self._recall_cache_valid and log_m_ev is self._recall_cache_log_m)
                else (float(log_m_ev.max().item()) if (log_m_ev is not None and log_m_ev.numel() > 0) else 0.0)
            )
            if (
                self._active_mask_view is not None
                and log_m_ev is not None
                and self.cfg.enable_log_mult_bias
                and lm_max_v > 0.0
            ):
                m_view = self._active_mask_view
                Hq = int(m_view.shape[1])
                Hkv = int(log_m_ev.shape[0])
                G = max(1, Hq // Hkv)
                lm_gpu = log_m_ev.to(device=m_view.device, dtype=m_view.dtype)
                if G > 1:
                    lm_gpu = lm_gpu.repeat_interleave(G, dim=0)  # [Hq, r_len]
                mask_rec = m_view[:, : lm_gpu.shape[0], :, n_sink : n_sink + r_len]
                # NaN-safe additive mask update: `0 * (-inf)` avoided by multiplying finite `lm_gpu` by `valid`!
                valid = (mask_rec > (self._active_mask_neg_inf * 0.5)).to(mask_rec.dtype)
                mask_rec.add_(lm_gpu.unsqueeze(0).unsqueeze(2) * valid)
                self.last_max_mult = int(round(math.exp(lm_max_v)))
            else:
                self.last_max_mult = 1
        self._active_mask_view = None

        # 4. Recent sliding window [max(S, t0-(W-1)) .. t0-1]
        rec_start = max(S, t0 - (W - 1))
        rec_len = max(0, t0 - rec_start)
        if rec_len > 0:
            rk, rv = self._read_ring_tail(rec_len)
            parts_k.append(rk)
            parts_v.append(rv)

        # 5. Incoming chunk
        parts_k.append(key_states)
        parts_v.append(value_states)
        out_k = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        out_v = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)

        # 6. Extract tokens evicted by THIS chunk BEFORE overwriting ring (Carbon CRITICAL-1!)
        self._stage_evicted_before_overwrite(t0, key_states, value_states)

        # 7. Commit incoming chunk into fixed O(1) GPU buffers
        if S > 0 and t0 < S:
            assert self.sink_k is not None and self.sink_v is not None and self.sink_k_fp32_origin is not None
            take = min(C, S - t0)
            self.sink_k[:, :, t0 : t0 + take, :].copy_(key_states[:, :, :take, :])
            self.sink_v[:, :, t0 : t0 + take, :].copy_(value_states[:, :, :take, :])
            self.sink_k_fp32_origin[:, :, t0 : t0 + take, :].copy_(key_states[:, :, :take, :].float())

        self._write_ring(key_states, value_states)
        self.cumulative_length = t0 + C
        return out_k, out_v

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        t0 = self.cumulative_length
        n_sink = min(t0, self.sink_size)
        r_len = self._planned_recall_len(t0)
        rec_start = max(self.sink_size, t0 - (self.window_size - 1))
        rec_len = max(0, t0 - rec_start)
        return n_sink + r_len + rec_len + query_length, 0


def _robust_z_scores(vals: np.ndarray) -> np.ndarray:
    """Median / MAD robust z-score (fallback to std if MAD == 0)."""
    if vals.size <= 1:
        return np.zeros_like(vals, dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad if mad > 1e-6 else float(np.std(vals))
    if scale < 1e-6:
        return np.zeros_like(vals, dtype=np.float32)
    return ((vals - med) / scale).astype(np.float32)


class TBCRStrictO1Controller:
    """Unified Strict-O(1) Controller: Read-Only Hooks + Shared Scratch Mask + Post-Chunk Commit + TBCR 6-Step Router."""

    def __init__(
        self,
        model: nn.Module | None,
        profile: ArchitectureProfile,
        cache: SinkWindowCache,
        pyramid: HostPyramidKV,
        cfg: StrictO1PyramidConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        attach_model_hooks: bool = True,
    ) -> None:
        self.model = model
        self.profile = profile
        self.cache = cache
        self.pyramid = pyramid
        self.cfg = cfg
        self.device = device
        self.dtype = dtype

        self._handles: list[Any] = []
        self._layer_pos_emb: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}
        self.full_layer_indices: list[int] = sorted(cache.full_attention_indices)
        self.full_layers: list[StrictO1PyramidLayer] = [
            cache.layers[idx] for idx in self.full_layer_indices
            if idx < len(cache.layers) and isinstance(cache.layers[idx], StrictO1PyramidLayer)
        ]

        # Single shared GPU scratch attention mask across ALL layers (Carbon CRITICAL-2: strict O(1)!)
        hq_max = max((lp.num_heads or 1 for lp in profile.layers if lp.kind == "full_attention"), default=32)
        self.hq_max = int(hq_max)
        self.c_max = int(cfg.max_chunk_len)
        self.kv_max = int(cfg.effective_sink_size + max(cfg.recall_slots, 768) + cfg.window_size + self.c_max + 32)
        self._shared_attn_mask = torch.zeros(
            (1, self.hq_max, self.c_max, self.kv_max),
            device=self.device,
            dtype=self.dtype,
        )

        # Fixed O(1) CPU semantic window ring for post-chunk eviction alignment (INT8 per-token -> half RAM!)
        self._sem_ring_len = int(cfg.window_size + max(cfg.max_chunk_len, 512) + 64)
        self._sem_win_ring_q = torch.zeros((self._sem_ring_len, pyramid.hidden_size), dtype=torch.int8)
        self._sem_win_ring_s = torch.ones((self._sem_ring_len, 1), dtype=torch.float16)
        self._sem_win_pos = np.full((self._sem_ring_len,), -1, dtype=np.int64)
        self._sem_run_sum = torch.zeros((pyramid.hidden_size,), dtype=torch.float64)  # float64!
        self._sem_seen_total: int = 0
        self._last_query_hidden: torch.Tensor | None = None  # [C, D] fp32 CPU
        self._last_query_q: torch.Tensor | None = None       # [Hq, C, Dh] fp32 CPU (last global layer)
        # Multi-layer retrieval-head probe (<=4 evenly-spaced mid-to-upper global layers; O(1) CPU, bulk-ingest skip!)
        n_fl = len(self.full_layer_indices)
        if n_fl <= 4:
            self._probe_layer_indices: list[int] = list(self.full_layer_indices)
        else:
            seen_pl: set[int] = set()
            self._probe_layer_indices = []
            for frac in (0.45, 0.62, 0.78, 1.0):
                li_p = self.full_layer_indices[min(n_fl - 1, int(round(frac * (n_fl - 1))))]
                if li_p not in seen_pl:
                    seen_pl.add(li_p)
                    self._probe_layer_indices.append(li_p)
        self._probe_layer_set: set[int] = set(self._probe_layer_indices)
        self._multi_layer_query_q: dict[int, torch.Tensor] = {}

        # Pre-allocated P-sized staging tensors for `commit_evicted_after_chunk()` (0 B dynamic growth, minimal RAM!)
        L_g = len(self.full_layers)
        p_cap = int(pyramid.P)
        self._commit_k_buf = torch.zeros((L_g, pyramid.hkv, p_cap, pyramid.dh), dtype=torch.float32)
        self._commit_v_buf = torch.zeros((L_g, pyramid.hkv, p_cap, pyramid.dh), dtype=torch.float32)
        self._commit_h_buf = torch.zeros((p_cap, pyramid.hidden_size), dtype=torch.float32)

        # Fixed O(1) per-turn conversational continuity & QA boundary RecentRing denoising mask (1 KB fixed!)
        self._turn_idx: int = 0
        self._turn_topic_ema = torch.zeros((pyramid.hidden_size,), dtype=torch.float32)
        self._turn_topic_active: bool = False
        self._prev_turn_blocks = np.full((8,), -1, dtype=np.int32)
        self._prev_turn_gens = np.zeros((8,), dtype=np.uint32)
        self._prev_turn_n: int = 0
        self._recent_denoise_mask = np.zeros((max(1, int(cfg.window_size)),), dtype=np.bool_)
        for lyr in self.full_layers:
            lyr.recent_denoise_mask_ref = self._recent_denoise_mask

        self.freeze_eviction_archive: bool = False
        self._capture_query_states: bool = True
        self.last_routing_diagnostics: dict[str, Any] = {}

        if attach_model_hooks and model is not None:
            self._attach_hooks()

    def reset(self) -> None:
        self._shared_attn_mask.zero_()
        self._sem_win_ring_q.zero_()
        self._sem_win_ring_s.fill_(1.0)
        self._sem_win_pos.fill(-1)
        self._sem_run_sum.zero_()
        self._sem_seen_total = 0
        self._last_query_hidden = None
        self._last_query_q = None
        self._multi_layer_query_q.clear()
        self._turn_idx = 0
        self._turn_topic_ema.zero_()
        self._turn_topic_active = False
        self._prev_turn_blocks.fill(-1)
        self._prev_turn_gens.fill(0)
        self._prev_turn_n = 0
        self._recent_denoise_mask.fill(False)
        self.freeze_eviction_archive = False
        self._capture_query_states = True
        self.last_routing_diagnostics = {}
        self.pyramid.reset()
        for lyr in self.full_layers:
            lyr.reset()

    def gpu_persistent_bytes(self) -> int:
        return int(self._shared_attn_mask.numel() * self._shared_attn_mask.element_size())

    def host_bytes(self) -> int:
        total = self.pyramid.host_bytes()
        for lyr in self.full_layers:
            total += lyr.local_host_bytes()
        for t in (
            self._sem_win_ring_q,
            self._sem_win_ring_s,
            self._sem_run_sum,
            self._commit_k_buf,
            self._commit_v_buf,
            self._commit_h_buf,
            self._turn_topic_ema,
        ):
            total += int(t.numel() * t.element_size())
        total += int(
            self._sem_win_pos.nbytes
            + self._prev_turn_blocks.nbytes
            + self._prev_turn_gens.nbytes
            + self._recent_denoise_mask.nbytes
        )
        return total

    def set_bulk_ingest_mode(self, enabled: bool) -> None:
        for lyr in self.full_layers:
            lyr.bulk_ingest_mode = bool(enabled)

    def set_freeze_eviction_archive(self, enabled: bool) -> None:
        self.freeze_eviction_archive = bool(enabled)
        for lyr in self.full_layers:
            lyr.freeze_eviction_archive = bool(enabled)

    def set_capture_query_states(self, enabled: bool) -> None:
        """Controls whether hooks sync query hidden/Q to CPU (disable during decode for 0-stall speed!)."""
        self._capture_query_states = bool(enabled)

    def invalidate_recall_cache(self) -> None:
        for lyr in self.full_layers:
            lyr._recall_cache_valid = False

    def set_routing_mode(
        self,
        mode: str,
        *,
        forced_block_ids: list[int] | None = None,
        k_slots_cap: int | None = None,
        forced_max_frac: float = 1.0,
        recent_denoise_active: bool | None = None,
        recent_denoise_base: int | None = None,
        recent_denoise_hist_end: int | None = None,
    ) -> None:
        for lyr in self.full_layers:
            lyr.routing_mode = mode
            lyr.forced_block_ids = forced_block_ids
            lyr.forced_k_slots_cap = k_slots_cap
            lyr.forced_max_frac = float(forced_max_frac)
            lyr._routing_epoch += 1
            lyr._recall_cache_valid = False
            if recent_denoise_active is not None:
                lyr.recent_denoise_active = bool(recent_denoise_active)
            if recent_denoise_base is not None:
                lyr.recent_denoise_base = int(recent_denoise_base)
            if recent_denoise_hist_end is not None:
                lyr.recent_denoise_hist_end = int(recent_denoise_hist_end)
            lyr.recent_denoise_mask_ref = self._recent_denoise_mask

    def clear_routing(self) -> None:
        self._recent_denoise_mask.fill(False)
        self.set_routing_mode(
            ROUTING_CSR,
            forced_block_ids=None,
            k_slots_cap=None,
            forced_max_frac=1.0,
            recent_denoise_active=False,
            recent_denoise_base=0,
            recent_denoise_hist_end=0,
        )

    def _compute_recent_denoise_mask(
        self,
        *,
        hist_end: int,
        abstained: bool,
        is_followup: bool,
        top_adj: float,
        top_archive_sem: float,
        q_ids: list[tuple[str, str, float]],
        q_code_arts: list[tuple[str, str, float]],
        q_cov_weights: dict[str, float],
        q_cov_tot_w: float,
        q_cen: torch.Tensor | None,
    ) -> tuple[bool, int, int, int]:
        """Computes O(1) QA Boundary RecentRing Denoising mask over `[rec_start_h, hist_end)`.

        Strictly preserves `T <= W` (never activates when `hist_end <= W + S`), preserves the
        entire current query (`p >= hist_end`), preserves System/Sink (`p < S`), and keeps any
        64-tok RecentRing window that matches query entities/code/coverage/semantics!
        Returns `(active, base_pos, hist_end, n_dropped_tokens)`.
        """
        self._recent_denoise_mask.fill(False)
        pyr = self.pyramid
        cfg = self.cfg
        W = int(cfg.window_size)
        S = int(cfg.effective_sink_size)
        if pyr.tokenizer is None or hist_end <= W + S:
            return False, 0, 0, 0
        rec_start_h = max(S, hist_end - (W - 1))
        rec_span = hist_end - rec_start_h
        if rec_span <= 0:
            return False, 0, 0, 0

        if abstained:
            # When Dual Abstention fires, silence past RecentRing distractors so the model does
            # not hallucinate from unrelated recent chatter while still seeing [System | Query]!
            lim = min(rec_span, self._recent_denoise_mask.shape[0])
            self._recent_denoise_mask[:lim] = True
            return True, rec_start_h, hist_end, lim

        # Safety guard: only denoise RecentRing on non-abstained queries when context is truly long
        # (>4x window, so RecentRing is mostly unrelated tail) and archive routing has strong confidence;
        # prevents accidentally masking live in-window answers on 2K-4K multi-session dialogues!
        if top_adj < 0.45 or hist_end <= 4 * W:
            return False, 0, 0, 0

        # Protect immediate tail for follow-up/anaphora queries
        protected_tail = 256 if is_followup else 0
        win_step = 64
        dropped = 0
        L_sem = self._sem_ring_len
        q_sem_thresh = max(0.28, float(top_archive_sem) - 0.10)
        q_all_ids = q_ids + q_code_arts

        for off in range(0, rec_span, win_step):
            w_lo = rec_start_h + off
            w_hi = min(hist_end, w_lo + win_step)
            if w_hi > hist_end - protected_tail:
                continue
            toks_w = pyr.ident_dict.get_token_span(w_lo, w_hi - w_lo)
            if not toks_w:
                continue
            try:
                w_txt = pyr.tokenizer.decode(toks_w, skip_special_tokens=True)
            except Exception:
                w_txt = ""
            keep = False
            if w_txt:
                if q_all_ids and identifier_match_ratio_on_text(q_all_ids, w_txt) > 0.0:
                    keep = True
                elif q_cov_weights and q_cov_tot_w > 0.0:
                    w_low = w_txt.lower()
                    hit_n = 0
                    hit_w = 0.0
                    for k_t, w_t in q_cov_weights.items():
                        t_chk = k_t[5:] if k_t.startswith("#num:") else k_t
                        if len(t_chk) >= 2 and t_chk in w_low:
                            hit_n += 1
                            hit_w += w_t
                    if hit_n >= 2 or (hit_w / q_cov_tot_w) >= 0.35:
                        keep = True
            if (not keep) and q_cen is not None and self._sem_seen_total > 0:
                # Mean causal-centered semantic similarity of this 64-tok RecentRing window
                acc_h = torch.zeros_like(q_cen)
                cnt_h = 0
                for p_s in range(w_lo, w_hi, 4):
                    sl = p_s % L_sem
                    if int(self._sem_win_pos[sl]) == p_s:
                        acc_h.add_(self._sem_win_ring_q[sl].float() * self._sem_win_ring_s[sl].float())
                        cnt_h += 1
                if cnt_h > 0:
                    nrm = float(acc_h.norm().item())
                    if nrm > 1e-6:
                        cos_w = float(torch.dot(acc_h / nrm, q_cen).item())
                        if cos_w >= q_sem_thresh:
                            keep = True
            if not keep:
                end_off = min(self._recent_denoise_mask.shape[0], off + (w_hi - w_lo))
                self._recent_denoise_mask[off:end_off] = True
                dropped += max(0, end_off - off)

        if dropped <= 0:
            return False, 0, 0, 0
        return True, rec_start_h, hist_end, dropped

    def reset_turn_state(self) -> None:
        """Clears per-turn continuity EMA (call when starting an independent session/conversation)."""
        self._turn_idx = 0
        self._turn_topic_ema.zero_()
        self._turn_topic_active = False
        self._prev_turn_blocks.fill(-1)
        self._prev_turn_gens.fill(0)
        self._prev_turn_n = 0

    def _update_turn_state(
        self,
        selected: list[int],
        q_cen: torch.Tensor | None,
        abstained: bool,
    ) -> None:
        """Updates fixed O(1) per-turn continuity EMA & recent-turn block ring."""
        self._turn_idx += 1
        if abstained:
            return
        if q_cen is not None:
            if not self._turn_topic_active:
                self._turn_topic_ema.copy_(q_cen)
                self._turn_topic_active = True
            else:
                cos_t = float(torch.dot(self._turn_topic_ema, q_cen).item())
                if cos_t < 0.10:
                    # Sharp topic shift -> immediately pivot turn EMA to the new topic
                    self._turn_topic_ema.copy_(q_cen)
                else:
                    blended = 0.45 * self._turn_topic_ema + 0.55 * q_cen
                    nrm = float(blended.norm().item())
                    if nrm > 1e-6:
                        self._turn_topic_ema.copy_(blended / nrm)
        self._prev_turn_blocks.fill(-1)
        self._prev_turn_gens.fill(0)
        n_keep = min(8, len(selected))
        for i in range(n_keep):
            b = int(selected[i])
            self._prev_turn_blocks[i] = b
            self._prev_turn_gens[i] = self.pyramid.block_gen[b]
        self._prev_turn_n = n_keep

    def bind_shared_mask_for_layer(
        self,
        lyr: StrictO1PyramidLayer,
        base_mask: torch.Tensor | None,
        chunk_len: int,
        hq: int,
    ) -> torch.Tensor | None:
        r"""Carbon CRITICAL-2: binds `_shared_attn_mask` view when `+\log m_r` injection may fire."""
        t0 = lyr.cumulative_length
        if (
            base_mask is None
            or not lyr.needs_log_mult_mask(t0)
            or chunk_len > self.c_max
            or hq > self.hq_max
        ):
            lyr._active_mask_view = None
            return base_mask
        kv_len = int(base_mask.shape[-1])
        if kv_len > self.kv_max:
            lyr._active_mask_view = None
            return base_mask
        view = self._shared_attn_mask[:, :hq, :chunk_len, :kv_len]
        view.copy_(base_mask.expand(1, hq, chunk_len, kv_len))
        lyr._active_mask_view = view
        lyr._active_mask_neg_inf = float(torch.finfo(view.dtype).min)
        return view

    def record_semantic_hidden(self, h_tensor: torch.Tensor) -> None:
        """Records causal-centered 70% hidden states into fixed CPU ring (`float64` running sum!)."""
        if h_tensor.shape[0] != 1:
            return
        # Zero-stall decode/K=0 fast exit: skip synchronous GPU->CPU copy when archive is frozen and probe is off!
        if self.freeze_eviction_archive and (not self._capture_query_states):
            return
        if self.cfg.recall_slots <= 0 and (not self._capture_query_states):
            return
        hc = h_tensor[0].detach().to(device="cpu", dtype=torch.float64)  # [C, D]
        C_h = int(hc.shape[0])
        if self._capture_query_states:
            self._last_query_hidden = hc.float()
        if self.freeze_eviction_archive or self.cfg.recall_slots <= 0:
            return

        csum = self._sem_run_sum.unsqueeze(0) + torch.cumsum(hc, dim=0)
        cnts = torch.arange(self._sem_seen_total + 1, self._sem_seen_total + C_h + 1, dtype=torch.float64).unsqueeze(1)
        centered = (hc - (csum / cnts)).float()
        c_sc = centered.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_q = torch.round(centered / c_sc).clamp(-127, 127).to(torch.int8)
        c_sf16 = c_sc.to(torch.float16)
        self._sem_run_sum.copy_(csum[-1])

        L_r = self._sem_ring_len
        base_pos = self._sem_seen_total
        for ci in range(C_h):
            p = base_pos + ci
            slot = p % L_r
            self._sem_win_ring_q[slot].copy_(c_q[ci])
            self._sem_win_ring_s[slot].copy_(c_sf16[ci])
            self._sem_win_pos[slot] = p
        self._sem_seen_total += C_h

    def push_tokens(self, abs_start: int, token_ids: list[int]) -> None:
        if self.freeze_eviction_archive:
            return
        self.pyramid.ident_dict.push_tokens(abs_start, token_ids)

    def commit_evicted_after_chunk(self) -> int:
        """Carbon CRITICAL-1: commits newly evicted tokens across all `L_g` layers + `h^(0.7)` + `tok_ring`."""
        if self.freeze_eviction_archive or not self.full_layers:
            return 0
        n_ev = self.full_layers[0]._evict_count
        if n_ev <= 0:
            return 0
        # Single batch synchronization for all layers' pinned async D2H eviction staging copies!
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        e0 = self.full_layers[0]._evict_start_pos

        L_r = self._sem_ring_len
        step = int(self._commit_k_buf.shape[2])
        for base in range(0, n_ev, step):
            take = min(step, n_ev - base)
            for li, lyr in enumerate(self.full_layers):
                assert lyr._evict_k_stage is not None and lyr._evict_v_stage is not None
                self._commit_k_buf[li, :, :take, :].copy_(lyr._evict_k_stage[:, base : base + take, :].float())
                self._commit_v_buf[li, :, :take, :].copy_(lyr._evict_v_stage[:, base : base + take, :].float())

            tok_list: list[int] = []
            for off in range(take):
                p = e0 + base + off
                s_slot = p % L_r
                if int(self._sem_win_pos[s_slot]) == p:
                    self._commit_h_buf[off].copy_(
                        self._sem_win_ring_q[s_slot].float() * self._sem_win_ring_s[s_slot].float()
                    )
                else:
                    self._commit_h_buf[off].zero_()
                tok_list.append(self.pyramid.ident_dict.get_token(p))

            self.pyramid.ingest_evicted_tokens(
                self._commit_k_buf[:, :, :take, :],
                self._commit_v_buf[:, :, :take, :],
                self._commit_h_buf[:take, :],
                tok_list,
                e0 + base,
            )

        for lyr in self.full_layers:
            lyr._evict_count = 0
        return n_ev

    def _attach_hooks(self) -> None:
        assert self.model is not None
        decoder_ml = resolve_module(self.model, self.profile.decoder_path)
        n_layers = len(decoder_ml)
        sem_layer_idx = min(n_layers - 1, max(0, int(round(0.70 * (n_layers - 1)))))
        last_full_idx = max(self.full_layer_indices) if self.full_layer_indices else -1

        if n_layers > 0:
            def _sem_hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                self.record_semantic_hidden(h)
            self._handles.append(decoder_ml[sem_layer_idx].register_forward_hook(_sem_hk))

        for lp in self.profile.layers:
            if lp.kind != "full_attention":
                continue
            blk = decoder_ml[lp.index]
            attn = getattr(blk, "self_attn", getattr(blk, "attn", None))
            if attn is None:
                continue
            li = lp.index
            hq = lp.num_heads or getattr(attn, "num_heads", None)
            dh = lp.head_dim or getattr(attn, "head_dim", None)
            if hq is None and hasattr(attn, "config"):
                hq = getattr(attn.config, "num_attention_heads", None)
            if dh is None and hasattr(attn, "config") and hq:
                dh = getattr(attn.config, "head_dim", getattr(attn.config, "hidden_size", 0) // hq)
            hq_i = int(hq or 1)
            dh_i = int(dh or 64)
            # Carbon MAJOR-1: Capture exact model `attn.scaling` and `attn_logit_softcapping` onto pyramid layer
            if li < len(self.cache.layers) and isinstance(self.cache.layers[li], StrictO1PyramidLayer):
                lyr_ref = self.cache.layers[li]
                sc_attr = getattr(attn, "scaling", None)
                if isinstance(sc_attr, (int, float)) and float(sc_attr) > 0.0:
                    lyr_ref.attn_scale = float(sc_attr)
                cap_attr = getattr(attn, "attn_logit_softcapping", None)
                if cap_attr is None and hasattr(attn, "config"):
                    cap_attr = getattr(attn.config, "attn_logit_softcapping", None)
                if isinstance(cap_attr, (int, float)) and float(cap_attr) > 0.0:
                    lyr_ref.attn_logit_softcapping = float(cap_attr)

            def _mk_pre(idx: int, _hq: int):
                def _pre(_mod, args, kwargs):
                    self._layer_pos_emb[idx] = kwargs.get("position_embeddings", None)
                    if idx >= len(self.cache.layers):
                        return None
                    lyr = self.cache.layers[idx]
                    if not isinstance(lyr, StrictO1PyramidLayer):
                        return None
                    # Determine chunk_len from hidden_states (args[0] or kwargs["hidden_states"])
                    hs = args[0] if len(args) > 0 else kwargs.get("hidden_states", None)
                    c_len = int(hs.shape[1]) if isinstance(hs, torch.Tensor) and hs.ndim >= 2 else 1
                    if "attention_mask" in kwargs:
                        am = kwargs["attention_mask"]
                        new_am = self.bind_shared_mask_for_layer(lyr, am, c_len, _hq)
                        if new_am is not am:
                            new_kw = dict(kwargs)
                            new_kw["attention_mask"] = new_am
                            return args, new_kw
                    elif len(args) >= 3 and isinstance(args[2], torch.Tensor):
                        am = args[2]
                        new_am = self.bind_shared_mask_for_layer(lyr, am, c_len, _hq)
                        if new_am is not am:
                            new_args = list(args)
                            new_args[2] = new_am
                            return tuple(new_args), kwargs
                    else:
                        lyr._active_mask_view = None
                    return None
                return _pre

            self._handles.append(attn.register_forward_pre_hook(_mk_pre(li, hq_i), with_kwargs=True))

            target_mod = getattr(attn, "q_norm", None)
            is_qnorm = target_mod is not None
            shared_qk_norm = getattr(attn, "qk_norm", None) if not is_qnorm else None
            qk_scale_factor = float(getattr(attn, "qk_scale_factor", 1.0))
            is_cattn = False
            if target_mod is None:
                target_mod = getattr(attn, "q_proj", None)
            if target_mod is None:
                target_mod = getattr(attn, "c_attn", None)
                is_cattn = target_mod is not None
            if target_mod is None:
                continue

            def _mk_q_hook(idx: int, _hq: int, _dh: int, _is_qn: bool, _is_ca: bool, _shared_qkn: Any, _qk_scale: float, _save_last_q: bool, _save_probe_q: bool):
                def _hk(_mod, _inp, out):
                    if idx >= len(self.cache.layers):
                        return
                    lyr = self.cache.layers[idx]
                    if not isinstance(lyr, StrictO1PyramidLayer):
                        return
                    # Fast zero-stall skip during decode when GPU recall cache is valid or abstained & probe is off!
                    cap_q = self._capture_query_states
                    if not cap_q:
                        if lyr.bulk_ingest_mode or lyr.recall_slots <= 0 or lyr.routing_mode == ROUTING_ABSTAINED:
                            return
                        if (
                            lyr.routing_mode == ROUTING_TBCR
                            and lyr._recall_cache_valid
                            and lyr._recall_cache_epoch == lyr._routing_epoch
                            and lyr.pyramid is not None
                            and lyr._recall_cache_evicted_toks == lyr.pyramid.committed_evicted_tokens
                        ):
                            return
                    need_for_router = cap_q and (_save_last_q or _save_probe_q) and (not lyr.bulk_ingest_mode)
                    if (lyr.bulk_ingest_mode or lyr.recall_slots <= 0) and not need_for_router:
                        return
                    elig = lyr._eligible_slot_count(lyr.cumulative_length)
                    if (
                        not need_for_router
                        and elig <= lyr.recall_slots
                        and not (lyr.strict_causal_chunk and lyr.cumulative_length + out.shape[1] >= lyr.window_size + lyr.sink_size)
                    ):
                        return
                    q = out.detach()
                    if _is_ca:
                        q = q[..., : _hq * _dh].reshape(q.shape[0], q.shape[1], _hq, _dh).transpose(1, 2)
                    elif _is_qn:
                        if q.ndim == 4:
                            if q.shape[2] == _hq and q.shape[3] == _dh:
                                q = q.transpose(1, 2)
                        elif q.ndim == 3:
                            q = q.reshape(q.shape[0], q.shape[1], _hq, _dh).transpose(1, 2)
                    else:
                        B, C, Fdim = q.shape
                        if Fdim == 2 * _hq * _dh:
                            q, _ = torch.chunk(q.reshape(B, C, _hq, 2 * _dh), 2, dim=-1)
                            q = q.transpose(1, 2)
                        else:
                            q = q.reshape(B, C, _hq, _dh).transpose(1, 2)
                        if _shared_qkn is not None:
                            q = _shared_qkn(q)
                        if _qk_scale != 1.0:
                            q = q * _qk_scale

                    pe = self._layer_pos_emb.get(idx, None)
                    if pe is not None:
                        cos, sin = pe
                        rdim = cos.shape[-1]
                        cos_u = cos.unsqueeze(1).to(q.dtype)
                        sin_u = sin.unsqueeze(1).to(q.dtype)
                        if rdim < q.shape[-1]:
                            q_rot = (q[..., :rdim] * cos_u) + (_rotate_half(q[..., :rdim]) * sin_u)
                            q = torch.cat([q_rot, q[..., rdim:]], dim=-1)
                        else:
                            q = (q * cos_u) + (_rotate_half(q) * sin_u)
                    lyr.pending_query = q
                    if q.shape[0] == 1 and cap_q and (not lyr.bulk_ingest_mode):
                        if _save_last_q or _save_probe_q:
                            q_cpu = q[0, :, -16:, :].detach().float().cpu()
                            if _save_last_q:
                                self._last_query_q = q_cpu
                            if _save_probe_q:
                                self._multi_layer_query_q[lyr.layer_local_idx] = q_cpu
                return _hk

            self._handles.append(
                target_mod.register_forward_hook(
                    _mk_q_hook(
                        li, hq_i, dh_i, is_qnorm, is_cattn, shared_qk_norm, qk_scale_factor,
                        li == last_full_idx, li in self._probe_layer_set,
                    )
                )
            )

    def _find_logical_neighbors(
        self,
        blk_id: int,
        radius: int,
        elig_mask: np.ndarray,
        *,
        allow_overlapping_coarse: bool = False,
    ) -> list[int]:
        """Carbon CRITICAL-6 + v2.4: finds logical `orig_page ± d` neighbors in O(N_tot) without coarse/fine overlap."""
        pyr = self.pyramid
        op0 = int(pyr.block_orig_page[blk_id])
        op1 = int(pyr.block_orig_page_end[blk_id])
        if op0 < 0:
            return []
        out: list[int] = []
        elig_ids = np.nonzero(elig_mask)[0]
        if elig_ids.size == 0:
            return out
        p0_arr = pyr.block_orig_page[elig_ids]
        p1_arr = pyr.block_orig_page_end[elig_ids]
        tiers = pyr.block_tier[elig_ids]

        # Prefer Tier-D > Tier-R > Tier-M > Tier-L for any target logical page
        tier_pref = {TIER_D: 0, TIER_R: 1, TIER_M: 2, TIER_L: 3}
        targets: list[int] = []
        for d in range(1, radius + 1):
            targets.append(op1 + d)
            if op0 - d >= 0:
                targets.append(op0 - d)
        for tgt_p in targets:
            hits = np.nonzero((p0_arr <= tgt_p) & (tgt_p <= p1_arr))[0]
            if hits.size > 0:
                cand_idxs = hits.tolist()
                if not allow_overlapping_coarse:
                    # Never return a multi-page coarse block whose span overlaps `[op0, op1]` of `blk_id`!
                    cand_idxs = [
                        i for i in cand_idxs
                        if not (int(p0_arr[i]) < int(p1_arr[i]) and int(p0_arr[i]) <= op1 and int(p1_arr[i]) >= op0)
                    ]
                if not cand_idxs:
                    continue
                best_h = min(cand_idxs, key=lambda i: tier_pref.get(int(tiers[i]), 9))
                cand_b = int(elig_ids[best_h])
                if cand_b != blk_id and cand_b not in out:
                    out.append(cand_b)
        return out

    def _decode_window_text(self, blk_id: int, elig_mask: np.ndarray) -> str:
        """Decodes `[prev, cur, next]` logical block window by joining contiguous token spans cleanly."""
        pyr = self.pyramid
        if pyr.tokenizer is None:
            return ""
        nbs = self._find_logical_neighbors(blk_id, 1, elig_mask)
        blks = sorted(set([blk_id] + nbs), key=lambda b: int(pyr.block_span[b, 0]))
        if not blks:
            return ""
        # Group logically contiguous raw pages so split identifiers ("Aurora" + "-Station-01") decode intact!
        runs: list[list[int]] = []
        prev_end = -999
        for b in blks:
            toks = [int(t) for t in pyr.slot_tok[b].tolist() if t >= 0]
            if not toks:
                continue
            op0 = int(pyr.block_orig_page[b])
            op1 = int(pyr.block_orig_page_end[b])
            if runs and op0 == prev_end + 1 and op0 == op1:
                runs[-1].extend(toks)
            else:
                runs.append(toks)
            prev_end = op1
        parts: list[str] = []
        for rtoks in runs:
            try:
                txt = pyr.tokenizer.decode(rtoks, skip_special_tokens=True)
            except Exception:
                txt = ""
            if txt:
                parts.append(txt)
        return " ".join(parts)

    def _window_start_speaker_name(
        self,
        blk_id: int,
        elig_mask: np.ndarray,
        elig_page_to_blk: dict[int, int],
    ) -> str:
        """Returns the exact active speaker at the START of `_decode_window_text(blk_id)`.

        Since `block_speaker_id[p]` stores the active speaker at the END of sealed page `p`,
        the speaker active at token 0 of the earliest page `op0` in the decoded window is
        exact `block_speaker_id[op0 - 1]` when available (falling back to `first_b` then `blk_id`).
        Prevents cross-page misattribution when `blk_id` switches speakers after `prev_b`.
        """
        pyr = self.pyramid
        nbs = self._find_logical_neighbors(blk_id, 1, elig_mask)
        blks = sorted(set([blk_id] + nbs), key=lambda b: int(pyr.block_span[b, 0]))
        if not blks:
            return pyr.ident_dict.get_speaker_name(int(pyr.block_speaker_id[blk_id]))
        first_b = blks[0]
        op0 = int(pyr.block_orig_page[first_b])
        op1 = int(pyr.block_orig_page_end[first_b])
        if op0 == op1 and op0 > 0:
            prev_of_first = elig_page_to_blk.get(op0 - 1, -1)
            if prev_of_first >= 0:
                psid = int(pyr.block_speaker_id[prev_of_first])
                if psid >= 0:
                    return pyr.ident_dict.get_speaker_name(psid)
        fsid = int(pyr.block_speaker_id[first_b])
        if fsid >= 0:
            return pyr.ident_dict.get_speaker_name(fsid)
        return pyr.ident_dict.get_speaker_name(int(pyr.block_speaker_id[blk_id]))

    def route_blocks_for_query(
        self,
        query_tokens: list[int],
        t0: int,
        *,
        query_text: str | None = None,
        query_hidden: torch.Tensor | None = None,
        query_q: torch.Tensor | None = None,
        query_multi_q: dict[int, torch.Tensor] | None = None,
        commit_turn_state: bool = False,
        use_cached_query_states: bool = True,
        history_end_pos: int | None = None,
    ) -> dict[str, Any]:
        """Adaptive Per-Turn TBCR + Compact Episode-Gist Strict-O(1) Controller (Zero Benchmaxing; Abstention Always-ON)."""
        pyr = self.pyramid
        cfg = self.cfg
        elig_mask = pyr.active_block_mask(deduplicate_tier_d_against_r=False)
        elig_ids = np.nonzero(elig_mask)[0]
        if elig_ids.size == 0:
            self.clear_routing()
            return {"mode": ROUTING_CSR, "abstained": False, "blocks": []}

        # Deduplicate overlapping Tier-D vs Tier-R/M/L only AFTER scoring so Tier-D always wins over stale/coarse!
        if query_text is None and pyr.tokenizer is not None and query_tokens:
            try:
                query_text = pyr.tokenizer.decode(query_tokens, skip_special_tokens=True)
            except Exception:
                query_text = ""
        q_txt_raw = query_text or ""
        q_txt = strip_chat_control_tags(q_txt_raw) if q_txt_raw else ""

        # Trim trailing chat-template turn-end/assistant tokens from `query_tokens` so Channel A token/bigram
        # lookup and Channel B `q_sem_h` pooling represent ONLY the question body (never `<|im_end|>assistant`)!
        q_content_end = len(query_tokens)
        if pyr.tokenizer is not None and query_tokens:
            for qi, tid in enumerate(query_tokens):
                try:
                    piece = pyr.tokenizer.decode([int(tid)], skip_special_tokens=False)
                except Exception:
                    piece = ""
                if piece and (
                    "<|im_end|>" in piece
                    or "<|eot_id|>" in piece
                    or "<|end_of_turn|>" in piece
                    or "<|endoftext|>" in piece
                    or "<|end|>" in piece
                    or "<|return|>" in piece
                    or (qi > 0 and ("<|im_start|>" in piece or "<|start_header_id|>" in piece or "<|start|>" in piece))
                ):
                    q_content_end = max(1, qi)
                    break
        q_content_toks = query_tokens[:q_content_end]
        q_ids = extract_identifiers_with_spec(q_txt, skip_dates=True) if q_txt else []
        q_dates = (
            [x for x in extract_identifiers_with_spec(q_txt, skip_dates=False) if 0.50 <= x[2] <= 0.60]
            if q_txt
            else []
        )
        q_code_arts, _ = extract_code_artifacts(q_txt) if q_txt else ([], False)
        q_dec_specs, _ = extract_decision_specs(q_txt) if q_txt else ([], False)
        q_speakers = pyr.ident_dict.find_speakers_in_text(q_txt) if q_txt else []
        n_named_speakers = pyr.ident_dict.count_named_speakers()
        is_single_spk_attr_q = (len(q_speakers) == 1) and (n_named_speakers >= 2)
        q_spk_id = q_speakers[0][0] if is_single_spk_attr_q else -1
        q_spk_raw = q_speakers[0][1] if is_single_spk_attr_q else ""
        q_spk_norm = q_speakers[0][2] if is_single_spk_attr_q else ""
        is_temp_q = is_temporal_query(q_txt) if q_txt else False

        q_id_norms = {cn for _, cn, _ in q_ids} | {cn for _, cn, _ in q_code_arts}
        q_stems = extract_content_stems(q_txt, q_id_norms) if q_txt else []
        q_titled = extract_titled_entity_pairs(q_txt) if q_txt else []
        q_code_ids = [item for item in q_ids if float(item[2]) >= 1.25] + [
            item for item in q_code_arts if float(item[2]) >= 1.45
        ]
        has_code_id = bool(q_code_ids)
        is_followup = (not has_code_id) and bool(q_txt) and has_anaphora_or_followup(q_txt)
        hist_q = is_history_query(q_txt) if q_txt else False
        eff_beta_sup = 0.0 if hist_q else float(cfg.beta_superseded)
        N_pages = max(1, pyr.sealed_pages_total)

        # Lookup Scope Registry (Code/File definitions) & Directive Registry (O(64) active constraints)
        q_scope_ids: set[int] = set()
        q_scope_hashes: set[int] = set()
        scope_def_blks: set[int] = set()
        for raw_c, cn_c, _sp_c in q_code_arts:
            sc_id, def_blks = pyr.ident_dict.lookup_scope(raw_c, pyr.block_gen, pyr.block_state)
            if sc_id >= 0:
                q_scope_ids.add(sc_id)
                q_scope_hashes.add(hash_str_key(cn_c, namespace=6))
                for db in def_blks:
                    if elig_mask[db]:
                        scope_def_blks.add(db)

        directive_cand_blks: set[int] = set()
        q_low = q_txt.lower()
        is_directive_q = bool(q_txt) and any(
            kw in q_low
            for kw in (
                "rule", "policy", "constraint", "forbidden", "prohibit", "allowed", "must", "never",
                "format", "preference", "prefer", "guideline", "requirement", "limit",
                "ルール", "ポリシー", "制約", "禁止", "厳守", "方針", "形式", "好み", "条件",
            )
        )
        if pyr.ident_dict.dir_cnt > 0:
            for d_blk, _d_prio, d_sh in pyr.ident_dict.active_directives(pyr.block_gen, pyr.block_state):
                if not elig_mask[d_blk]:
                    continue
                if is_directive_q or (d_sh != 0 and d_sh in q_scope_hashes):
                    directive_cand_blks.add(d_blk)
                    if len(directive_cand_blks) >= 6:
                        break

        # Pre-index eligible single-page blocks by orig_page for O(1) neighbor & episode header lookup
        tier_pref = {TIER_D: 0, TIER_R: 1, TIER_M: 2, TIER_L: 3}
        elig_page_to_blk: dict[int, int] = {}
        for b in elig_ids:
            op0 = int(pyr.block_orig_page[b])
            op1 = int(pyr.block_orig_page_end[b])
            if op0 == op1 and op0 >= 0:
                prev_b = elig_page_to_blk.get(op0, -1)
                if prev_b < 0 or tier_pref.get(int(pyr.block_tier[b]), 9) < tier_pref.get(int(pyr.block_tier[prev_b]), 9):
                    elig_page_to_blk[op0] = int(b)

        # --- Step 1 & 2a: Compute Fixed-O(1) Channels (Lexical Proper-Nouns + Content Stems, Episode Gist, Semantic Ctx, Quest UB) ---
        # Channel A: Bounded Dictionary Entity-Normalized BM25 (`L_ent`) + Content Stems (Multi-Term Union Co-Occurrence) + Bigram Boost
        lex_raw: dict[int, float] = {}
        blk_term_scores: dict[int, dict[int, float]] = {}
        rare_id_hit_blks: set[int] = set()
        q_ep_stem_pairs: list[tuple[int, float]] = []

        # 1) String identifier + code artifact + decision numeric-spec + temporal hits (entity-level normalized!)
        q_spk_high_df = (
            is_single_spk_attr_q
            and N_pages >= 16
            and pyr.ident_dict.lookup_df(hash_str_key(q_spk_norm, namespace=2)) > 0.15 * N_pages
        )
        for _raw, cn, sp in (q_ids + q_code_arts + q_dates):
            # In single-speaker attribution queries, exclude high-DF speaker names from lexical postings so
            # event terms (`q_ev`) lead instead of generic greeting turns (`block_speaker_id` handles speaker match)!
            is_q_spk_term = is_single_spk_attr_q and (cn == q_spk_norm)
            if is_q_spk_term and q_spk_high_df and (q_stems or len(q_ids) > 1 or q_code_arts or q_dec_specs):
                continue
            concept_h = hash_str_key(cn, namespace=2)
            sub_keys = [(concept_h, sp)]
            if "-" in cn:
                parts = [p for p in cn.split("-") if len(p) >= 3]
                for p in parts:
                    sub_keys.append((hash_str_key(p, namespace=2), sp * 0.75))
            ent_blk_scores: dict[int, float] = {}
            for kh, ksp in sub_keys:
                df, _dspec, posts = pyr.ident_dict.query_postings(kh, pyr.block_gen, pyr.block_state)
                if not posts:
                    continue
                if df > 0.35 * N_pages and N_pages >= 16:
                    continue
                idf = math.log(1.0 + (N_pages + 1.0) / (df + 0.5))
                if ksp >= 0.65 and not is_q_spk_term:
                    q_ep_stem_pairs.append((kh, float(ksp) * idf))
                w = (idf * idf) * ksp / (float(max(1, df)) ** 0.65)
                if is_q_spk_term:
                    w *= 0.35
                for pb, tf, _st in posts:
                    if elig_mask[pb]:
                        sc = w * (1.0 + 0.25 * math.log(max(1, tf)))
                        if sc > ent_blk_scores.get(pb, 0.0):
                            ent_blk_scores[pb] = sc
                        if idf >= 4.0 and ksp >= 1.0 and not is_q_spk_term:
                            rare_id_hit_blks.add(pb)
            for pb, sc in ent_blk_scores.items():
                tm = blk_term_scores.setdefault(pb, {})
                if sc > tm.get(concept_h, 0.0):
                    tm[concept_h] = sc

        # 1a) Decision / Numeric+Unit Spec hits (`namespace=4`, Table A structured)
        for _raw_d, cn_d, sp_d in q_dec_specs:
            nh = hash_str_key(cn_d, namespace=4)
            df, _dspec, posts = pyr.ident_dict.query_postings(nh, pyr.block_gen, pyr.block_state, structured=True)
            if not posts:
                continue
            idf = math.log(1.0 + (N_pages + 1.0) / (df + 0.5))
            w = (idf * idf) * sp_d / (float(max(1, df)) ** 0.60)
            for pb, tf, _st in posts:
                if elig_mask[pb]:
                    sc = w * (1.0 + 0.25 * math.log(max(1, tf)))
                    tm = blk_term_scores.setdefault(pb, {})
                    if sc > tm.get(nh, 0.0):
                        tm[nh] = sc

        # 1b) Lowercase/CJK Content-Stem BM25 (`namespace=3`, sorted by `(has_postings, idf)` so OOV words never starve!)
        stem_records: list[tuple[bool, float, int, int, list[tuple[int, int, int]]]] = []
        for cst in q_stems[:48]:
            csh = hash_str_key(cst, namespace=3)
            df, _dspec, posts = pyr.ident_dict.query_postings(csh, pyr.block_gen, pyr.block_state)
            if df > 0.35 * N_pages and N_pages >= 16:
                continue
            idf_est = math.log(1.0 + (N_pages + 1.0) / (max(0, df) + 0.5))
            stem_records.append((bool(posts), idf_est, csh, df, posts))
        stem_records.sort(key=lambda r: (r[0], r[1]), reverse=True)
        for has_p, idf_est, csh, df, posts in stem_records[:24]:
            q_ep_stem_pairs.append((csh, 0.80 * idf_est))
            if not has_p:
                continue
            w = (idf_est * idf_est) * 0.55 / (float(max(1, df)) ** 0.65)
            for pb, tf, _st in posts:
                if elig_mask[pb]:
                    sc = w * (1.0 + 0.20 * math.log(max(1, tf)))
                    tm = blk_term_scores.setdefault(pb, {})
                    if sc > tm.get(csh, 0.0):
                        tm[csh] = sc

        # True set-union multi-term co-occurrence across single block & adjacent logical 2-page span `[b, b+1]`
        for pb, tm in blk_term_scores.items():
            dh_1 = len(tm)
            sc_1 = sum(tm.values()) * (1.0 + 0.25 * min(4, max(0, dh_1 - 1)))
            if sc_1 > lex_raw.get(pb, 0.0):
                lex_raw[pb] = sc_1
            op0 = int(pyr.block_orig_page[pb])
            op1 = int(pyr.block_orig_page_end[pb])
            if op0 >= 0 and op0 == op1:
                nb = elig_page_to_blk.get(op0 + 1, -1)
                if nb >= 0 and nb != pb and nb in blk_term_scores:
                    union_t = dict(tm)
                    for ch, csc in blk_term_scores[nb].items():
                        if csc > union_t.get(ch, 0.0):
                            union_t[ch] = csc
                    dh_u = len(union_t)
                    sc_u = sum(union_t.values()) * (1.0 + 0.25 * min(4, max(0, dh_u - 1)))
                    if sc_u > lex_raw.get(pb, 0.0):
                        lex_raw[pb] = sc_u
                    if sc_u > lex_raw.get(nb, 0.0):
                        lex_raw[nb] = sc_u

        # 2) Rare token ID fallback & complement (averaged weight capped so BPE splits never dominate!)
        tok_blk_acc: dict[int, list[float]] = {}
        for tid in set(q_content_toks):
            th = hash_tok_key(int(tid))
            df, _dspec, posts = pyr.ident_dict.query_postings(th, pyr.block_gen, pyr.block_state)
            if not posts:
                continue
            if df > 0.30 * N_pages and N_pages >= 16:
                continue
            idf = math.log(1.0 + (N_pages + 1.0) / (df + 0.5))
            w = (idf * idf) * 0.45 / (float(max(1, df)) ** 0.70)
            for pb, _tf, _st in posts:
                if elig_mask[pb]:
                    tok_blk_acc.setdefault(pb, []).append(w)
                    if idf >= 5.0 and not q_ids:
                        rare_id_hit_blks.add(pb)
        for pb, ws in tok_blk_acc.items():
            ws.sort(reverse=True)
            lex_raw[pb] = lex_raw.get(pb, 0.0) + sum(ws[:4])

        # 3) Exact token bigram boost on candidate blocks (uses pre-allocated `slot_tok`, 0 B extra RAM!)
        if len(q_content_toks) >= 2 and lex_raw:
            q_bigrams = {(int(q_content_toks[i]), int(q_content_toks[i + 1])) for i in range(len(q_content_toks) - 1)}
            top_lex_cands = sorted(lex_raw.items(), key=lambda kv: -kv[1])[:24]
            for pb, _ in top_lex_cands:
                stoks = pyr.slot_tok[pb]
                bg_hits = 0
                for si in range(pyr.P - 1):
                    if (int(stoks[si]), int(stoks[si + 1])) in q_bigrams:
                        bg_hits += 1
                if bg_hits > 0:
                    lex_raw[pb] += min(6.0, 2.0 * float(bg_hits))

        lex_ranked = sorted(lex_raw.items(), key=lambda kv: (-kv[1], -int(pyr.block_span[kv[0], 1])))
        lex_rank_map = {b: r + 1 for r, (b, _) in enumerate(lex_ranked[:32])}

        # Channel B: Dense Causal-Centered Semantic Ctx (O(N_tot * D) fixed matvec + Per-Turn Continuity EMA!)
        qh = query_hidden if query_hidden is not None else (self._last_query_hidden if use_cached_query_states else None)
        q_cen: torch.Tensor | None = None
        q_cen_raw: torch.Tensor | None = None
        sem_cos_arr = np.zeros((pyr.n_tot,), dtype=np.float32)
        sem_z_arr = np.zeros((pyr.n_tot,), dtype=np.float32)
        sem_rank_map: dict[int, int] = {}
        gs_bridges: set[int] = set()
        turn_cont_blks: set[int] = set()
        used_turn_continuity = False

        if self._turn_topic_active and self._prev_turn_n > 0 and is_followup:
            for ti in range(self._prev_turn_n):
                pb = int(self._prev_turn_blocks[ti])
                if (
                    0 <= pb < pyr.n_tot
                    and elig_mask[pb]
                    and pyr.block_gen[pb] == self._prev_turn_gens[ti]
                    and int(pyr.block_state[pb]) != STATE_REVOKED
                    and (hist_q or int(pyr.block_state[pb]) != STATE_SUPERSEDED)
                ):
                    turn_cont_blks.add(pb)
                    for nb in self._find_logical_neighbors(pb, 1, elig_mask):
                        if int(pyr.block_state[nb]) != STATE_REVOKED:
                            turn_cont_blks.add(nb)

        if qh is not None and self._sem_seen_total > 0:
            mu = (self._sem_run_sum / float(max(1, self._sem_seen_total))).float()
            qhf = qh.float()
            if qhf.ndim == 2 and qhf.shape[0] >= 2 and qhf.shape[0] in (len(query_tokens), len(query_tokens) - 1):
                # Symmetric causal+IDF-weighted query pooling strictly over question-body tokens (excludes `<|im_end|>assistant`)!
                L_q = min(int(qhf.shape[0]), max(1, int(q_content_end)))
                qhf_body = qhf[:L_q]
                log_denom = max(1.0, math.log(N_pages + 2.0))
                w_list = [0.0] * L_q
                for qi in range(L_q):
                    tid = int(query_tokens[qi])
                    df_t = pyr.ident_dict.lookup_df(hash_tok_key(tid))
                    idf_n = min(1.0, math.log(1.0 + (N_pages + 1.0) / (df_t + 0.5)) / log_denom)
                    causal_pos_w = 0.55 + 0.45 * (float(qi) / float(max(1, L_q - 1)))
                    w_list[qi] = causal_pos_w * max(0.15, 0.15 + idf_n)
                w_q = torch.tensor(w_list, dtype=torch.float32)
                q_pool = (qhf_body * w_q.unsqueeze(-1)).sum(dim=0) / w_q.sum().clamp(min=1e-6)
            else:
                q_pool = qhf.mean(dim=0) if qhf.ndim == 2 else qhf
            q_cen_raw = F.normalize((q_pool - mu).unsqueeze(0), dim=-1)[0]  # [D] fp32
            q_cen = q_cen_raw
            if is_followup and self._turn_topic_active:
                cos_prev = float(torch.dot(q_cen_raw, self._turn_topic_ema).item())
                if cos_prev >= 0.15:
                    q_cen = F.normalize((0.82 * q_cen_raw + 0.18 * self._turn_topic_ema).unsqueeze(0), dim=-1)[0]
                    used_turn_continuity = True

            elig_t = torch.from_numpy(elig_ids).long()
            sem_mat = pyr.sem_ctx[elig_t].float()  # [Nb, D]
            sims = torch.mv(sem_mat, q_cen).numpy()
            sem_cos_arr[elig_ids] = sims
            sem_z_arr[elig_ids] = _robust_z_scores(sims)

            order_s = np.argsort(-sims, kind="mergesort")
            top_sem_blks = [int(elig_ids[i]) for i in order_s[:32]]
            sem_rank_map = {b: r + 1 for r, b in enumerate(top_sem_blks)}

            # Gram-Schmidt Orthogonal Residual Expansion (top-2 dense anchors -> up to 10 bridges!)
            if len(top_sem_blks) >= 2:
                a1 = pyr.sem_ctx[top_sem_blks[0]].float()
                a2 = pyr.sem_ctx[top_sem_blks[1]].float()
                u1 = F.normalize(a1.unsqueeze(0), dim=-1)[0]
                u2 = a2 - torch.dot(a2, u1) * u1
                u2_n = float(u2.norm().item())
                q_perp = q_cen - torch.dot(q_cen, u1) * u1
                if u2_n > 1e-5:
                    u2 = u2 / u2_n
                    q_perp = q_perp - torch.dot(q_perp, u2) * u2
                qp_n = float(q_perp.norm().item())
                if qp_n > 1e-5:
                    q_perp = q_perp / qp_n
                    sims_p = torch.mv(sem_mat, q_perp).numpy()
                    eff_c = np.maximum(sims, 0.85 * sims_p)
                    sem_cos_arr[elig_ids] = eff_c
                    top_p_ord = np.argsort(-sims_p, kind="mergesort")
                    seen_top = set(top_sem_blks[:16])
                    for idx in top_p_ord:
                        b = int(elig_ids[idx])
                        if b not in seen_top and float(sims_p[idx]) > 0.15:
                            gs_bridges.add(b)
                            if len(gs_bridges) >= 10:
                                break

        # Channel D: Compact Episode / Topic-Direction Gist Bank (O(N_ep) fixed scan, 0 B growth!)
        ep_blk_score = np.zeros((pyr.n_tot,), dtype=np.float32)
        ep_blk_parent = np.full((pyr.n_tot,), -1, dtype=np.int32)
        ep_rank_map: dict[int, int] = {}
        ep_seed_blks: list[int] = []
        top_ep_ids: list[int] = []
        if cfg.enable_episode_gist and pyr.episode_bank.ep_cnt > 0:
            q_date_hashes = [hash_str_key(cn_d, namespace=2) for _, cn_d, _ in q_dates]
            ep_tot, _ep_d, _ep_l = pyr.episode_bank.score_episodes_for_query(
                q_content_h=q_cen,
                q_stem_hashes=q_ep_stem_pairs,
                q_date_hashes=q_date_hashes,
            )
            valid_eps = np.nonzero(pyr.episode_bank.ep_valid)[0]
            if valid_eps.size > 0:
                ep_ord = valid_eps[np.argsort(-ep_tot[valid_eps], kind="mergesort")]
                top_ep_ids = [int(e) for e in ep_ord[:6] if float(ep_tot[e]) > 0.12]
                # Map live blocks to their best covering episode in O(top_k * Nb)
                p0_all = pyr.block_orig_page[elig_ids]
                p1_all = pyr.block_orig_page_end[elig_ids]
                for ep in ep_ord[:12]:
                    sc_e = float(ep_tot[ep])
                    if sc_e <= 0.05:
                        break
                    ep_p0 = int(pyr.episode_bank.ep_page_range[ep, 0])
                    ep_p1 = int(pyr.episode_bank.ep_page_range[ep, 1])
                    if ep_p0 < 0:
                        continue
                    ov = np.nonzero((p1_all >= ep_p0) & (p0_all <= ep_p1))[0]
                    for oi in ov:
                        b = int(elig_ids[oi])
                        if sc_e > float(ep_blk_score[b]):
                            ep_blk_score[b] = np.float32(sc_e)
                            ep_blk_parent[b] = np.int32(ep)
                # Rank blocks by episode score + collect top-episode representative seeds
                ep_scored_blks = [
                    (int(b), float(ep_blk_score[b]), float(sem_cos_arr[b]) + 0.05 * lex_raw.get(int(b), 0.0))
                    for b in elig_ids
                    if float(ep_blk_score[b]) > 0.10
                ]
                ep_scored_blks.sort(key=lambda x: (-x[1], -x[2]))
                ep_rank_map = {b: r + 1 for r, (b, _, _) in enumerate(ep_scored_blks[:32])}
                for ep in top_ep_ids[:3]:
                    ep_p0 = int(pyr.episode_bank.ep_page_range[ep, 0])
                    ep_p1 = int(pyr.episode_bank.ep_page_range[ep, 1])
                    ov = np.nonzero((p1_all >= ep_p0) & (p0_all <= ep_p1))[0]
                    if ov.size > 0:
                        # Pick best-matching interior block inside this winning episode
                        best_in_ep = max(
                            (int(elig_ids[oi]) for oi in ov),
                            key=lambda b: (lex_raw.get(b, 0.0) * 0.25 + float(sem_cos_arr[b])),
                        )
                        if best_in_ep not in ep_seed_blks:
                            ep_seed_blks.append(best_in_ep)

        # Channel C: Multi-Layer Retrieval-Head Quest Upper Bound (<=4 mid-to-upper global layers, fixed O(N_tot * Dh))
        quest_z_arr = np.zeros((pyr.n_tot,), dtype=np.float32)
        quest_rank_map: dict[int, int] = {}
        mq_src = query_multi_q if query_multi_q is not None else (self._multi_layer_query_q if use_cached_query_states else {})
        qq = query_q if query_q is not None else (self._last_query_q if use_cached_query_states else None)
        probe_pairs: list[tuple[StrictO1PyramidLayer, torch.Tensor]] = []
        if self.full_layers:
            if mq_src:
                lyr_by_local = {l.layer_local_idx: l for l in self.full_layers}
                for l_loc, q_ten in mq_src.items():
                    if l_loc in lyr_by_local and q_ten is not None:
                        probe_pairs.append((lyr_by_local[l_loc], q_ten))
            elif qq is not None:
                probe_pairs.append((self.full_layers[-1], qq))
        if probe_pairs:
            elig_t = torch.from_numpy(elig_ids).long()
            z_acc = np.zeros((elig_ids.size,), dtype=np.float32)
            for lyr_p, q_p in probe_pairs:
                Hq_l, C_l, Dh_l = q_p.shape
                Hkv_l = pyr.hkv
                G_l = max(1, Hq_l // Hkv_l)
                qg = q_p.reshape(Hkv_l, G_l * C_l, Dh_l)
                ub = lyr_p._compute_quest_ub(qg, elig_t, t0)
                rel_ub = ub - ub.amax(dim=-1, keepdim=True)
                q_sc = rel_ub.amax(dim=(0, 1)).numpy()  # [Nb]
                z_acc += _robust_z_scores(q_sc)
            z_mean = z_acc / float(len(probe_pairs))
            quest_z_arr[elig_ids] = z_mean
            order_q = np.argsort(-z_mean, kind="mergesort")
            quest_rank_map = {int(elig_ids[i]): r + 1 for r, i in enumerate(order_q[:32])}

        # Step 2a: Candidate Pool C (<= 40 blocks via Asymmetric RRF + Episode Gist + Gram-Schmidt + Turn Continuity)
        pool_rrf: dict[int, float] = {}
        cand_union = (
            set(lex_rank_map.keys())
            | set(sem_rank_map.keys())
            | set(ep_rank_map.keys())
            | set(quest_rank_map.keys())
            | set(ep_seed_blks)
            | turn_cont_blks
            | scope_def_blks
            | directive_cand_blks
        )
        # No-Harm Confidence-Gated EpisodeGist RRF weight: subordinate to sharp lexical/code hits,
        # active for zero-lexical/conversational paraphrase rescue!
        w_ep_rrf = 0.40 if (has_code_id or len(lex_ranked) >= 3) else 0.75
        for b in cand_union:
            r_s = sem_rank_map.get(b, 1000)
            r_l = lex_rank_map.get(b, 1000)
            r_e = ep_rank_map.get(b, 1000)
            r_q = quest_rank_map.get(b, 1000)
            pool_rrf[b] = (1.4 / (60.0 + r_s)) + (1.1 / (60.0 + r_l)) + (w_ep_rrf / (60.0 + r_e)) + (0.8 / (60.0 + r_q))
            if b in turn_cont_blks and used_turn_continuity:
                pool_rrf[b] += 0.008
            if b in scope_def_blks:
                pool_rrf[b] += 0.015
            if b in directive_cand_blks:
                pool_rrf[b] += 0.014
            if is_single_spk_attr_q and int(pyr.block_speaker_id[b]) == q_spk_id and b in lex_rank_map:
                pool_rrf[b] += 0.006

        top_pool = [b for b, _ in sorted(pool_rrf.items(), key=lambda kv: -kv[1])[:38]]
        for b, _ in lex_ranked[:10]:
            if b not in top_pool:
                top_pool.append(b)
        for b in scope_def_blks:
            if b not in top_pool:
                top_pool.append(b)
        for b in directive_cand_blks:
            if b not in top_pool:
                top_pool.append(b)
        for b in ep_seed_blks:
            if b not in top_pool:
                top_pool.append(b)
        for b in gs_bridges:
            if b not in top_pool and len(top_pool) < 52:
                top_pool.append(b)

        # Deduplicate overlapping orig_page across Tier-D vs Tier-R/M/L (prefer finer / Tier-D verbatim!)
        sup_or_rev_d_pages: set[int] = set()
        for dl in range(pyr.n_d):
            gb = pyr.d_off + dl
            if not bool(pyr.block_valid[gb]):
                continue
            dst = int(pyr.block_state[gb])
            if dst == STATE_REVOKED or ((not hist_q) and dst == STATE_SUPERSEDED):
                op_d = int(pyr.block_orig_page[gb])
                if op_d >= 0:
                    sup_or_rev_d_pages.add(op_d)

        dedup_pool: list[int] = []
        covered_pages: set[int] = set()
        for b in sorted(top_pool, key=lambda x: (tier_pref.get(int(pyr.block_tier[x]), 9), -pool_rrf.get(x, 0.0))):
            op0 = int(pyr.block_orig_page[b])
            op1 = int(pyr.block_orig_page_end[b])
            if op0 == op1:
                if op0 in covered_pages:
                    continue
            else:
                if any(op0 <= p <= op1 for p in covered_pages):
                    continue
                if sup_or_rev_d_pages and any(op0 <= p <= op1 for p in sup_or_rev_d_pages):
                    continue
            dedup_pool.append(b)
            if op0 == op1 and op0 >= 0:
                covered_pages.add(op0)

        # --- Step 2b & 3: RustXNG Direct Candidate Coverage + Proximity + Cross-Channel Consensus + Honest Soft-ID ---
        # Prepare query coverage terms (stems len>=3, CJK bigrams, short numeric literals, IDs, code artifacts) + IDF weights
        q_cov_words, q_cov_nums = extract_query_coverage_terms(q_txt) if q_txt else ([], [])
        for _rc, cn_c, _spc in q_code_arts:
            if cn_c not in q_cov_words:
                q_cov_words.append(cn_c)
        for _rd, cn_d, _spd in q_dec_specs:
            if cn_d not in q_cov_words:
                q_cov_words.append(cn_d)
        q_cov_weights: dict[str, float] = {}
        for wt_term in q_cov_words:
            h_trm = hash_str_key(wt_term, namespace=2 if wt_term in q_id_norms else 3)
            df_trm = pyr.ident_dict.lookup_df(h_trm)
            if df_trm > 0.40 * N_pages and N_pages >= 16:
                continue
            w_cov = math.log(1.0 + (N_pages + 1.0) / (df_trm + 0.5))
            if is_single_spk_attr_q and wt_term == q_spk_norm and q_spk_high_df:
                w_cov *= 0.15
            q_cov_weights[wt_term] = w_cov
        for nm_term in q_cov_nums:
            q_cov_weights[f"#num:{nm_term}"] = max(1.5, math.log(1.0 + (N_pages + 1.0) / 1.5))
        q_cov_tot_w = sum(q_cov_weights.values())
        q_cov_set_raw = set(q_cov_words) | set(q_cov_nums) | q_id_norms
        # Speaker-masked event coverage weights (excludes queried speaker's own name for attribution scoring!)
        q_ev_weights: dict[str, float] = (
            {k: v for k, v in q_cov_weights.items() if k != q_spk_norm}
            if is_single_spk_attr_q
            else {}
        )
        q_ev_tot_w = sum(q_ev_weights.values())

        # RustXNG Cross-Channel Episode Consensus (`results.rs` consensus_weight):
        # Count how many distinct channels {Lex, Dense, EpisodeGist, Quest} support each episode / block!
        ep_chan_sets: dict[int, set[int]] = {}
        for ch_idx, rmap in enumerate((lex_rank_map, sem_rank_map, ep_rank_map, quest_rank_map)):
            for b_c in rmap.keys():
                ep_id = int(ep_blk_parent[b_c])
                if ep_id >= 0:
                    ep_chan_sets.setdefault(ep_id, set()).add(ch_idx)

        # Exact Multi-Layer Retrieval-Head Attention Self-Reranking over tiny `dedup_pool` (<=48 blocks, ~1.5ms CPU!)
        attn_rerank_z: dict[int, float] = {}
        if probe_pairs and len(dedup_pool) >= 2:
            m_cand = len(dedup_pool)
            P_sz = pyr.P
            cand_blks_t = torch.tensor(dedup_pool, dtype=torch.long)
            p_offs_c = torch.arange(P_sz, dtype=torch.long)
            cand_slots_t = (cand_blks_t.unsqueeze(1) * P_sz + p_offs_c.unsqueeze(0)).reshape(-1)
            z_rr_acc = np.zeros((m_cand,), dtype=np.float32)
            for lyr_p, q_p in probe_pairs:
                Hq_l, C_l, Dh_l = q_p.shape
                Hkv_l = pyr.hkv
                G_l = max(1, Hq_l // Hkv_l)
                qg = q_p.reshape(Hkv_l, G_l * C_l, Dh_l)
                scale_p = float(lyr_p.attn_scale) if lyr_p.attn_scale is not None else (1.0 / math.sqrt(float(Dh_l)))
                blk_max_h = np.full((m_cand,), -1e9, dtype=np.float32)
                for h_i in range(Hkv_l):
                    kc_h, lm_h = pyr.gather_layer_head_keys_fp32(lyr_p.layer_local_idx, h_i, cand_slots_t)
                    sc_h = lyr_p._apply_softcap((qg[h_i] @ kc_h.T) * scale_p)
                    if cfg.enable_log_mult_bias:
                        sc_h = sc_h + lm_h.unsqueeze(0)
                    # Max across query tokens & GQA heads per slot -> top-2 mean over block's P slots (outlier-safe!)
                    slot_sc = sc_h.amax(dim=0).reshape(m_cand, P_sz)
                    k2 = min(2, P_sz)
                    b_sc = torch.topk(slot_sc, k=k2, dim=-1).values.mean(dim=-1).numpy()
                    blk_max_h = np.maximum(blk_max_h, b_sc)
                z_rr_acc += _robust_z_scores(blk_max_h)
            z_rr_mean = z_rr_acc / float(len(probe_pairs))
            for idx_c, b_c in enumerate(dedup_pool):
                attn_rerank_z[b_c] = float(z_rr_mean[idx_c])

        raw_scores: dict[int, float] = {}
        adj_scores: dict[int, float] = {}
        m_id_map: dict[int, float] = {}
        m_code_map: dict[int, float] = {}
        win_txt_cache: dict[int, str] = {}
        blk_cov_terms: dict[int, set[str]] = {}
        _q_tok_set = set(int(t) for t in q_content_toks if int(t) >= 0)
        q_non_spk_ids = [x for x in q_ids if not (is_single_spk_attr_q and q_spk_high_df and x[1] == q_spk_norm)]

        for b in dedup_pool:
            st = int(pyr.block_state[b])
            if st == STATE_REVOKED:
                continue
            l_val = lex_raw.get(b, 0.0)
            s_lex = l_val / (l_val + 12.0) if l_val > 0.0 else 0.0
            c_val = float(sem_cos_arr[b])
            z_s = float(sem_z_arr[b])
            s_sem = min(1.0, 0.5 * max(0.0, (c_val - 0.08) / 0.38) + 0.5 * max(0.0, (z_s - 1.5) / 3.5))
            z_q = float(quest_z_arr[b])
            s_quest = max(0.0, min(1.0, (z_q - 1.5) / 4.5))

            # Honest identifier match for EVERY block FIRST (Carbon CRITICAL-4: gates proximity & consensus!)
            wt = ""
            q_ids_for_match = q_ids + q_code_arts
            if pyr.tokenizer is not None:
                wt = self._decode_window_text(b, elig_mask)
                win_txt_cache[b] = wt
                m_id = identifier_match_ratio_on_text(q_ids_for_match, wt) if q_ids_for_match else 1.0
                m_code = identifier_match_ratio_on_text(q_code_ids, wt) if q_code_ids else m_id
                # Inherited Speaker ID credit: if block belongs to queried speaker `q_spk_id` (even when 16-tok
                # page uses first-person "I" instead of repeating the name!), credit `q_spk_norm` in m_id!
                if is_single_spk_attr_q and int(pyr.block_speaker_id[b]) == q_spk_id and q_ids_for_match and m_id < 0.99:
                    wt_with_spk = f"{q_spk_raw}: {wt}"
                    m_id = max(m_id, identifier_match_ratio_on_text(q_ids_for_match, wt_with_spk))
                # Inherited Scope ID credit for code blocks inside the queried file/module scope!
                if q_scope_ids and int(pyr.block_scope_id[b]) in q_scope_ids and q_code_arts and m_id < 0.99:
                    m_id = max(m_id, 0.75)
                # Coarse Tier-M/L blocks only retain 16/64..256 tokens in `slot_tok`; credit inherited dict postings!
                if int(pyr.block_tier[b]) in (TIER_M, TIER_L) and b in blk_term_scores:
                    tm_b = blk_term_scores[b]
                    if q_ids_for_match and m_id < 0.99:
                        tot_w_q = sum(max(0.25, float(sp)) for _, _, sp in q_ids_for_match)
                        hit_w_q = sum(
                            max(0.25, float(sp))
                            for _, cn, sp in q_ids_for_match
                            if hash_str_key(cn, namespace=2) in tm_b
                        )
                        m_id = max(m_id, float(hit_w_q) / max(1e-6, float(tot_w_q)))
                    if q_code_ids and m_code < 0.99:
                        tot_w_c = sum(max(0.25, float(sp)) for _, _, sp in q_code_ids)
                        hit_w_c = sum(
                            max(0.25, float(sp))
                            for _, cn, sp in q_code_ids
                            if hash_str_key(cn, namespace=2) in tm_b
                        )
                        m_code = max(m_code, float(hit_w_c) / max(1e-6, float(tot_w_c)))
            else:
                m_id = 1.0
                m_code = 1.0
            m_id_map[b] = m_id
            m_code_map[b] = m_code

            # RustXNG Direct Candidate-Pool Term Coverage + Tight-Span Proximity (0 B extra RAM; cures max_postings overflow!)
            s_cov = 0.0
            s_prox = 0.0
            matched_t: set[str] = set()
            if pyr.tokenizer is not None and wt and q_cov_weights and q_cov_tot_w > 0.0:
                wt_low = wt.lower()
                # Scan tokenized word positions for exact stem/id/numeric coverage & minimum-span proximity
                w_tokens = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", wt_low)
                term_pos: dict[str, list[int]] = {}
                for wi, w_tok in enumerate(w_tokens):
                    wn = norm_identifier(w_tok)
                    ws = light_stem(wn)
                    if wn in q_cov_weights:
                        matched_t.add(wn)
                        term_pos.setdefault(wn, []).append(wi)
                    if ws in q_cov_weights and ws != wn:
                        matched_t.add(ws)
                        term_pos.setdefault(ws, []).append(wi)
                    if "-" in wn:
                        for part in wn.split("-"):
                            if part in q_cov_weights:
                                matched_t.add(part)
                                term_pos.setdefault(part, []).append(wi)
                # Check CJK bigrams, code artifacts (paths/flags/snake_case), and numeric literals directly
                for key_t in q_cov_weights:
                    if key_t.startswith("#num:"):
                        num_s = key_t[5:]
                        if re.search(rf"\b{re.escape(num_s)}\b", wt_low):
                            matched_t.add(key_t)
                    elif key_t not in matched_t:
                        if any(ord(ch) > 127 for ch in key_t) or any(ch in key_t for ch in ("_", "/", ".", "::", "--")):
                            if key_t in wt_low:
                                matched_t.add(key_t)
                if matched_t:
                    s_cov = sum(q_cov_weights[t] for t in matched_t) / q_cov_tot_w
                    # Tight-span proximity: >=2 distinct query terms within <=16 word tokens
                    if len(term_pos) >= 2:
                        pos_pairs: list[tuple[int, str]] = []
                        for tk, plist in term_pos.items():
                            for pi in plist[:4]:
                                pos_pairs.append((pi, tk))
                        pos_pairs.sort()
                        best_span = 999
                        for ii in range(len(pos_pairs)):
                            for jj in range(ii + 1, len(pos_pairs)):
                                if pos_pairs[jj][1] != pos_pairs[ii][1]:
                                    sp_d = pos_pairs[jj][0] - pos_pairs[ii][0]
                                    if sp_d < best_span:
                                        best_span = sp_d
                                    break
                        if best_span <= 16:
                            s_prox = (1.0 - float(best_span) / 18.0) * min(1.0, float(len(term_pos) - 1) / 2.0)
            elif pyr.tokenizer is None and _q_tok_set:
                # Minor fallback when tokenizer=None: token-ID overlap over block slots
                btoks = set(int(t) for t in pyr.slot_tok[b].tolist() if int(t) >= 0)
                ov_toks = btoks & _q_tok_set
                if ov_toks:
                    s_cov = float(len(ov_toks)) / float(max(1, len(_q_tok_set)))
                    matched_t = {f"#tok:{t}" for t in ov_toks}
            blk_cov_terms[b] = matched_t

            # Carbon CRITICAL-4: Guard coverage/proximity/consensus by `m_id` when query has non-speaker identifiers!
            id_guard = m_id if q_non_spk_ids else 1.0
            s_lex_eff = max(s_lex, 0.72 * s_cov * (0.25 + 0.75 * id_guard))

            # Hierarchical Non-Destructive EpisodeGist (No-Harm Confidence-Gated) + Cross-Channel Consensus + Self-Rerank
            s_attn = max(0.0, min(1.0, (attn_rerank_z.get(b, 0.0) - 0.5) / 3.0))
            s_q_eff = max(s_quest, s_attn * (0.25 + 0.75 * id_guard))
            s_page = max(s_lex_eff, s_sem) + 0.22 * min(s_lex_eff, s_sem) + 0.14 * s_q_eff
            if s_lex_eff >= 0.12:
                # Multiplicative tie-breaker when direct lexical evidence exists (cannot displace sharp precision hits!)
                u_sc = s_page + 0.10 * float(ep_blk_score[b]) * s_page
            else:
                # Paraphrase rescue when direct lexical match is absent
                u_sc = s_page + 0.20 * float(ep_blk_score[b]) * (0.35 + 0.65 * s_page)
            if s_prox > 0.0:
                u_sc += 0.14 * s_prox * id_guard
            # Cross-channel consensus lift: fires ONLY for >=2 agreeing channels, scaled by s_page & id_guard!
            ep_agree = int((b in ep_rank_map) and (s_page >= 0.20))
            ch_cnt = (
                int(b in lex_rank_map)
                + int(b in sem_rank_map)
                + ep_agree
                + int(b in quest_rank_map)
            )
            ep_p = int(ep_blk_parent[b])
            if ep_p >= 0 and ep_p in ep_chan_sets and s_page >= 0.20:
                ch_cnt = max(ch_cnt, len(ep_chan_sets[ep_p]))
            if ch_cnt >= 2:
                u_sc += 0.08 * (float(ch_cnt - 1) / 3.0) * min(1.0, s_page / 0.25) * id_guard
            if b in turn_cont_blks and used_turn_continuity:
                u_sc += 0.06
            # 6+1 Typed Dictionary Structural Channel Bonuses (zero extra params, deterministic)
            if b in scope_def_blks:
                u_sc += 0.14
            elif q_scope_ids and int(pyr.block_scope_id[b]) in q_scope_ids and s_page >= 0.15:
                u_sc += 0.08
            if b in directive_cand_blks and (is_directive_q or s_cov >= 0.15):
                u_sc += 0.14 if is_directive_q else 0.08
            if is_single_spk_attr_q and q_ev_tot_w > 0.0:
                blk_spk = int(pyr.block_speaker_id[b])
                ev_hits_b = [t for t in matched_t if t in q_ev_weights]
                ev_cov_b = sum(q_ev_weights[t] for t in ev_hits_b) / q_ev_tot_w if ev_hits_b else 0.0
                if blk_spk == q_spk_id and ev_cov_b > 0.0:
                    u_sc += 0.12 * min(1.0, 0.40 + ev_cov_b)
                elif blk_spk >= 0 and blk_spk != q_spk_id and ev_cov_b > 0.0:
                    # Mild penalty when attributed to another speaker without mentioning `q_spk_norm`
                    if q_spk_norm not in wt.lower():
                        u_sc = max(0.0, u_sc - 0.08)
            # Carbon MAJOR-4: Single-block low-info question-echo / pleasantry penalty (protects Q+A co-located blocks!)
            if pyr.tokenizer is not None:
                b_txt_only = pyr.decode_block_text(b)
                if b_txt_only and is_low_info_echo_or_pleasantry(b_txt_only, q_cov_set_raw):
                    u_sc = max(0.0, u_sc - 0.12)
            s_raw = u_sc if u_sc <= 0.85 else (0.85 + 0.15 * (1.0 - math.exp(-(u_sc - 0.85) / 0.35)))
            raw_scores[b] = s_raw

        # Adaptive Soft-ID: strong 0.45 penalty for missing high-specificity code/compound IDs (`spec >= 1.25`),
        # 0.30 penalty for completely absent rare/titled entities (`m_id == 0` when exact rare match exists),
        # and gentle 0.10 for everyday conversational proper nouns!
        has_exact_code_match = has_code_id and any(m_code_map.get(b, 0.0) >= 0.99 for b in raw_scores)
        has_rare_named_entity = bool(q_titled) or any(
            float(sp) >= 1.0
            and math.log(1.0 + (N_pages + 1.0) / (max(0, pyr.ident_dict.lookup_df(hash_str_key(cn, namespace=2))) + 0.5)) >= 4.0
            for _, cn, sp in q_ids
        )
        has_exact_rare_ent_match = (not has_code_id) and has_rare_named_entity and any(
            m_id_map.get(b, 0.0) >= 0.99 for b in raw_scores
        )
        code_alpha_eff = 0.45 if has_exact_code_match else float(cfg.alpha_soft_id)
        for b, s_raw in raw_scores.items():
            st = int(pyr.block_state[b])
            if q_code_ids:
                mc_b = m_code_map.get(b, 1.0)
                mi_b = m_id_map.get(b, 1.0)
                pen_id = code_alpha_eff * (1.0 - mc_b) + 0.10 * max(0.0, mc_b - mi_b)
            elif has_exact_rare_ent_match and m_id_map.get(b, 1.0) <= 0.01:
                pen_id = 0.30
            else:
                pen_id = 0.10 * (1.0 - m_id_map.get(b, 1.0))
            pen_sup = eff_beta_sup if st == STATE_SUPERSEDED else 0.0
            adj_scores[b] = s_raw - pen_id - pen_sup

        if not adj_scores:
            self.set_routing_mode(ROUTING_ABSTAINED, forced_block_ids=[], k_slots_cap=0)
            if commit_turn_state:
                self._update_turn_state([], q_cen, abstained=True)
            return {"mode": ROUTING_ABSTAINED, "abstained": True, "reason": "no_candidates", "blocks": []}

        ranked = sorted(
            adj_scores.items(),
            key=lambda kv: (-kv[1], -lex_raw.get(kv[0], 0.0), -float(sem_cos_arr[kv[0]]), -int(pyr.block_span[kv[0], 1])),
        )
        top_b, top_adj = ranked[0]
        max_raw = max(raw_scores.values())
        max_ep_score = float(ep_blk_score[elig_ids].max()) if elig_ids.size > 0 else 0.0

        # --- Step 4: Always-ON Calibrated Dual Abstention Gate (Recent-Window Aware; 0 False Abst x 100% Wrong-Entity Block) ---
        abstained = False
        abstain_reason = ""

        # Gate 4a: Relevance Floor (with conversational episode-match guard for zero-lexical paraphrases)
        if (
            max_raw < float(cfg.tau_rel)
            and not rare_id_hit_blks
            and not used_turn_continuity
            and not ((not has_code_id) and max_ep_score >= 0.45 and max_raw >= 0.13)
        ):
            abstained = True
            abstain_reason = f"relevance_floor({max_raw:.3f}<{cfg.tau_rel})"

        # Gate 4b: Counterfactual Wrong-Entity Swap & Absent High-Specificity Code / Titled-Entity Conflict
        if (not abstained) and (q_ids or q_titled) and pyr.tokenizer is not None:
            top_m_id = m_id_map.get(top_b, 1.0)
            if top_m_id < 0.99 or q_titled:
                wt_top = win_txt_cache.get(top_b) or self._decode_window_text(top_b, elig_mask)
                q_norm_set = {cn for _, cn, _ in q_ids}
                # Check live GPU recent window strictly BEFORE this query so in-window entities are NEVER falsely abstained!
                hist_end = history_end_pos if history_end_pos is not None else t0
                recent_win_txt = pyr.ident_dict.decode_recent_window_text(
                    pyr.tokenizer, cfg.window_size, end_pos=hist_end
                )

                # Check (i) absent high-specificity code identifier (`spec >= 1.25`, len >= 4) absent from BOTH archive & recent window!
                missing_q = [x for x in q_ids if identifier_match_ratio_on_text([x], wt_top) == 0.0]
                has_evicted_code_id = any(
                    sp_m >= 1.25 and len(cn_m) >= 4 and not (recent_win_txt and identifier_match_ratio_on_text([item_m], recent_win_txt) > 0.0)
                    for item_m in q_ids
                    for _, cn_m, sp_m in [item_m]
                )
                has_absent_code = False
                for item_m in missing_q:
                    _, cn_m, sp_m = item_m
                    if sp_m < 1.25 or len(cn_m) < 4:
                        continue
                    if recent_win_txt and identifier_match_ratio_on_text([item_m], recent_win_txt) > 0.0:
                        continue
                    if len(pyr.ident_dict.query_postings(hash_str_key(cn_m, namespace=2), pyr.block_gen, pyr.block_state)[2]) == 0:
                        has_absent_code = True
                        break

                # Check (ii) titled entity sibling conflict (e.g., query asks "Project Borealis" while memory holds "Project Helios")
                wt_titled = extract_titled_entity_pairs(wt_top)
                has_titled_conflict = False
                for qh_n, qm_n in q_titled:
                    if recent_win_txt and qm_n in recent_win_txt.lower():
                        continue
                    qm_posts = pyr.ident_dict.query_postings(hash_str_key(qm_n, namespace=2), pyr.block_gen, pyr.block_state)[2]
                    if len(qm_posts) == 0 and any(wh == qh_n and wm != qm_n for wh, wm in wt_titled):
                        has_titled_conflict = True
                        break

                # Check (iii) absent natural-language proper-noun subject(s) absent from BOTH archive (ns=2 & ns=3) & recent window
                nl_proper_q = [
                    item_m
                    for item_m in q_ids
                    if float(item_m[2]) >= 0.95 and len(item_m[1]) >= 4 and item_m[1].isalpha()
                ]
                absent_nl_proper: list[tuple[str, str, float]] = []
                if (not used_turn_continuity) and nl_proper_q and top_m_id < 0.50:
                    for item_m in nl_proper_q:
                        _, cn_m, _ = item_m
                        if recent_win_txt and identifier_match_ratio_on_text([item_m], recent_win_txt) > 0.0:
                            continue
                        if len(pyr.ident_dict.query_postings(hash_str_key(cn_m, namespace=2), pyr.block_gen, pyr.block_state)[2]) > 0:
                            continue
                        st_m = light_stem(cn_m)
                        if len(st_m) >= 3 and len(pyr.ident_dict.query_postings(hash_str_key(st_m, namespace=3), pyr.block_gen, pyr.block_state)[2]) > 0:
                            continue
                        absent_nl_proper.append(item_m)
                all_nl_proper_absent = bool(nl_proper_q) and (len(absent_nl_proper) == len(nl_proper_q))
                has_absent_nl_multi = all_nl_proper_absent and (len(absent_nl_proper) >= 2)
                has_absent_nl_majority = (len(absent_nl_proper) >= 2) and (len(absent_nl_proper) * 2 >= len(nl_proper_q))
                has_absent_nl_single = all_nl_proper_absent and (len(absent_nl_proper) == 1)

                # Compute counterfactual swap margin `Lambda_swap` when code ID, titled-entity, or absent NL proper-noun subject is implicated
                if has_absent_code or has_titled_conflict or has_evicted_code_id or has_absent_nl_multi or has_absent_nl_majority or has_absent_nl_single:
                    alt_ids: list[tuple[str, str, float]] = []
                    seen_alt: set[str] = set()
                    for cb, _ in ranked[:3]:
                        wt_c = win_txt_cache.get(cb) or self._decode_window_text(cb, elig_mask)
                        for r_w, cn, sp in extract_identifiers_with_spec(wt_c, skip_dates=True):
                            if cn not in q_norm_set and cn not in seen_alt and sp >= 0.95:
                                seen_alt.add(cn)
                                alt_ids.append((r_w, cn, sp))

                    best_alt_score = -1.0
                    for r_w, cn, sp in alt_ids[:8]:
                        alt_m = identifier_match_ratio_on_text([(r_w, cn, sp)], wt_top)
                        if alt_m > top_m_id or has_titled_conflict:
                            kh_a = hash_str_key(cn, namespace=2)
                            df_a, _, posts_a = pyr.ident_dict.query_postings(kh_a, pyr.block_gen, pyr.block_state)
                            idf_a = math.log(1.0 + (N_pages + 1.0) / (max(1, df_a) + 0.5))
                            l_alt = (idf_a * idf_a) * sp / (float(max(1, df_a)) ** 0.65) if posts_a else 8.0
                            s_lex_alt = l_alt / (l_alt + 12.0)
                            s_sem_top = max(0.0, min(1.0, 0.5 * ((float(sem_cos_arr[top_b]) - 0.08) / 0.42) + 0.5 * ((float(sem_z_arr[top_b]) - 2.0) / 4.0)))
                            s_alt = min(1.0, max(s_lex_alt, s_sem_top) + 0.20 * min(s_lex_alt, s_sem_top))
                            if s_alt > best_alt_score:
                                best_alt_score = s_alt

                    lam_swap = top_adj - best_alt_score
                    if has_absent_code and top_m_id < 0.99:
                        abstained = True
                        abstain_reason = f"absent_code_entity(m_id={top_m_id:.2f}, alt={best_alt_score:.3f})"
                    elif has_titled_conflict and best_alt_score > float(cfg.tau_alt):
                        abstained = True
                        abstain_reason = f"titled_entity_conflict(lam={lam_swap:.3f}, alt={best_alt_score:.3f})"
                    elif has_absent_nl_multi and top_m_id == 0.0 and (max_raw < 0.85 or best_alt_score >= max_raw):
                        abstained = True
                        abstain_reason = f"absent_nl_entities(n={len(absent_nl_proper)}, alt={best_alt_score:.3f})"
                    elif has_absent_nl_majority and top_m_id < 0.50 and best_alt_score > float(cfg.tau_alt) and (max_raw < 0.75 or lam_swap < 0.0):
                        abstained = True
                        abstain_reason = f"nl_majority_absent_swap(n={len(absent_nl_proper)}/{len(nl_proper_q)}, alt={best_alt_score:.3f})"
                    elif has_absent_nl_single and best_alt_score > float(cfg.tau_alt) and lam_swap < float(cfg.tau_swap) and max_raw < 0.72 and top_m_id == 0.0:
                        abstained = True
                        abstain_reason = f"nl_counterfactual_swap(lam={lam_swap:.3f}, alt={best_alt_score:.3f})"
                    elif has_evicted_code_id and best_alt_score > float(cfg.tau_alt) and lam_swap < float(cfg.tau_swap) and top_m_id == 0.0:
                        abstained = True
                        abstain_reason = f"counterfactual_swap(lam={lam_swap:.3f}, alt={best_alt_score:.3f})"

        # Gate 4c: Speaker-Attribution Counterfactual Swap (phi_decl + Lambda_swap_canon) for Multi-Party Dialogue/PRs
        if (
            (not abstained)
            and is_single_spk_attr_q
            and (not hist_q)
            and (not used_turn_continuity)
            and q_ev_tot_w > 0.0
            and pyr.tokenizer is not None
        ):
            known_spk_norms = {
                norm_identifier(pyr.ident_dict.get_speaker_name(i))
                for i in range(pyr.ident_dict.spk_cnt)
                if pyr.ident_dict.get_speaker_name(i)
            }
            def _decl_event_cov(txt_in: str, def_spk: str, target_spk_n: str) -> tuple[float, int, float, int]:
                """Returns `(best_same_cov, best_same_nhits, best_other_cov, best_other_nhits)` over declarative turns."""
                clauses = normalize_declarative_deixis(txt_in, default_speaker=def_spk, known_speakers=known_spk_norms)
                # Aggregate hits per contiguous speaker turn (prevents unrelated turns across 1K tokens from pooling!)
                best_same = 0.0
                best_same_n = 0
                best_other = 0.0
                best_other_n = 0
                cur_turn_spk: str | None = None
                cur_same_hits: set[str] = set()
                cur_other_hits: set[str] = set()

                def _flush_turn() -> None:
                    nonlocal best_same, best_same_n, best_other, best_other_n
                    if cur_same_hits:
                        sc = sum(q_ev_weights[t] for t in cur_same_hits) / q_ev_tot_w
                        if sc > best_same or (sc == best_same and len(cur_same_hits) > best_same_n):
                            best_same = sc
                            best_same_n = len(cur_same_hits)
                    if cur_other_hits:
                        oc = sum(q_ev_weights[t] for t in cur_other_hits) / q_ev_tot_w
                        if oc > best_other or (oc == best_other and len(cur_other_hits) > best_other_n):
                            best_other = oc
                            best_other_n = len(cur_other_hits)

                for c_spk_n, c_txt in clauses:
                    if c_spk_n != cur_turn_spk:
                        _flush_turn()
                        cur_turn_spk = c_spk_n
                        cur_same_hits = set()
                        cur_other_hits = set()
                    c_low = c_txt.lower()
                    c_words = {norm_identifier(w) for w in re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", c_low)}
                    c_stems = {light_stem(w) for w in c_words}
                    c_toks = c_words | c_stems
                    matched_ev: set[str] = set()
                    for k_e in q_ev_weights:
                        if k_e.startswith("#num:"):
                            if re.search(rf"\b{re.escape(k_e[5:])}\b", c_low):
                                matched_ev.add(k_e)
                        elif k_e in c_toks or (len(k_e) >= 4 and k_e in c_low):
                            matched_ev.add(k_e)
                    if not matched_ev:
                        continue
                    # Strip leading/trailing vocative addresses (e.g., "Hey Alice, I..." or "Thanks, Alice!")
                    # so speaker B addressing speaker A by name never steals B's own event into A's attribution!
                    c_non_voc = c_low
                    if c_spk_n and c_spk_n != target_spk_n and target_spk_n:
                        t_esc = re.escape(target_spk_n)
                        c_non_voc = re.sub(
                            rf"^(?:(?:hey|hi|hello|oh|wow|well|thanks|thank\s+you|sorry|yeah|yes|no|sure|ok|okay|omg|aww|yo)\s*,?\s*)?{t_esc}\s*[,!]\s*",
                            "",
                            c_non_voc,
                        )
                        c_non_voc = re.sub(rf",\s*{t_esc}\s*[!.]?$", "", c_non_voc)
                    c_nv_words = {norm_identifier(w) for w in re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", c_non_voc)}
                    mentions_target = (target_spk_n in c_nv_words) or (len(target_spk_n) >= 4 and target_spk_n in c_non_voc)
                    # Second-person deixis guard: when speaker B says "you/your ..." without self-reference
                    # (remember 1st-person I/my was normalized to `c_spk_n`), B is describing the addressee, NOT B!
                    has_second_person = bool(re.search(r"\b(?:you|your|yours|yourself|you're|you've|you'll|you'd)\b", c_non_voc))
                    self_ref_other = bool(c_spk_n and (c_spk_n in c_nv_words))
                    if c_spk_n == target_spk_n or mentions_target:
                        cur_same_hits.update(matched_ev)
                    elif c_spk_n and c_spk_n != target_spk_n:
                        if has_second_person and (not self_ref_other):
                            if len(known_spk_norms) == 2 and target_spk_n in known_spk_norms:
                                cur_same_hits.update(matched_ev)
                        else:
                            cur_other_hits.update(matched_ev)
                _flush_turn()
                return best_same, best_same_n, best_other, best_other_n

            def _decode_boundary_safe_window(cand_b: int) -> tuple[str, str]:
                """Decodes `[prev, cur, next]` with newline-trimmed split-label lead-in so `Name | :` stays intact without leaking prior sentences."""
                nbs = self._find_logical_neighbors(cand_b, 1, elig_mask)
                blks = sorted(set([cand_b] + nbs), key=lambda b: int(pyr.block_span[b, 0]))
                if not blks:
                    return (
                        win_txt_cache.get(cand_b) or self._decode_window_text(cand_b, elig_mask),
                        self._window_start_speaker_name(cand_b, elig_mask, elig_page_to_blk),
                    )
                first_b = blks[0]
                op0_f = int(pyr.block_orig_page[first_b])
                op1_f = int(pyr.block_orig_page_end[first_b])
                if op0_f == op1_f and op0_f > 0:
                    prev_of_first = elig_page_to_blk.get(op0_f - 1, -1)
                    if prev_of_first >= 0:
                        lead_toks = [int(t) for t in pyr.slot_tok[prev_of_first].tolist() if int(t) >= 0][-6:]
                        lead_prefix = ""
                        if lead_toks:
                            try:
                                lead_txt = pyr.tokenizer.decode(lead_toks, skip_special_tokens=True)
                            except Exception:
                                lead_txt = ""
                            nl_pos = lead_txt.rfind("\n")
                            if nl_pos >= 0:
                                tail_after_nl = lead_txt[nl_pos + 1 :]
                                # Keep ONLY a short split speaker-label fragment (no sentence words leaked!)
                                if 0 < len(tail_after_nl) <= 24 and (":" not in tail_after_nl):
                                    lead_prefix = "\n" + tail_after_nl
                        runs: list[list[int]] = []
                        prev_end = -100
                        for b in blks:
                            toks = [int(t) for t in pyr.slot_tok[b].tolist() if int(t) >= 0]
                            if not toks:
                                continue
                            b0 = int(pyr.block_orig_page[b])
                            b1 = int(pyr.block_orig_page_end[b])
                            if runs and b0 == prev_end + 1 and b0 == b1:
                                runs[-1].extend(toks)
                            else:
                                runs.append(toks)
                            prev_end = b1
                        parts = []
                        for rt in runs:
                            try:
                                tx = pyr.tokenizer.decode(rt, skip_special_tokens=True)
                            except Exception:
                                tx = ""
                            if tx:
                                parts.append(tx)
                        joined = " ".join(parts)
                        if lead_prefix:
                            joined = lead_prefix + joined
                        psid = int(pyr.block_speaker_id[prev_of_first])
                        def_name = pyr.ident_dict.get_speaker_name(psid) if psid >= 0 else self._window_start_speaker_name(cand_b, elig_mask, elig_page_to_blk)
                        return joined, def_name
                return (
                    win_txt_cache.get(cand_b) or self._decode_window_text(cand_b, elig_mask),
                    self._window_start_speaker_name(cand_b, elig_mask, elig_page_to_blk),
                )

            best_same_ev = 0.0
            best_same_n = 0
            best_other_ev = 0.0
            best_other_n = 0
            top3_other_ev = 0.0
            top_b_same_ev = 0.0
            for rank_i, (cand_b, _) in enumerate(ranked[:12]):
                wt_c, def_s_c = _decode_boundary_safe_window(cand_b)
                sc_same, sc_sn, sc_other, sc_on = _decl_event_cov(wt_c, def_s_c, q_spk_norm)
                if sc_same > best_same_ev or (sc_same == best_same_ev and sc_sn > best_same_n):
                    best_same_ev = sc_same
                    best_same_n = sc_sn
                if sc_other > best_other_ev or (sc_other == best_other_ev and sc_on > best_other_n):
                    best_other_ev = sc_other
                    best_other_n = sc_on
                if rank_i < 3 and sc_other > top3_other_ev:
                    top3_other_ev = sc_other
                if cand_b == top_b:
                    top_b_same_ev = sc_same

            # Also check live RecentRing strictly before `hist_end` symmetrically for BOTH same & other speakers!
            hist_end_chk = history_end_pos if history_end_pos is not None else t0
            rec_win_s = pyr.ident_dict.decode_recent_window_text(pyr.tokenizer, cfg.window_size, end_pos=hist_end_chk)
            if rec_win_s:
                rec_same, rec_sn, rec_other, rec_on = _decl_event_cov(rec_win_s, "", q_spk_norm)
                if rec_same > best_same_ev or (rec_same == best_same_ev and rec_sn > best_same_n):
                    best_same_ev = rec_same
                    best_same_n = rec_sn
                if rec_other > best_other_ev or (rec_other == best_other_ev and rec_on > best_other_n):
                    best_other_ev = rec_other
                    best_other_n = rec_on
                if rec_other > top3_other_ev:
                    top3_other_ev = rec_other

            # Single-term accidental echo cap: when query has >=3 event terms and another speaker matches >=2 terms,
            # a single stray generic word (e.g. "named") in an unrelated turn cannot block counterfactual abstention!
            eff_same_ev = best_same_ev
            if len(q_ev_weights) >= 3 and best_other_n >= 2 and best_same_n <= 1:
                eff_same_ev = min(eff_same_ev, 0.30)

            if (
                best_other_ev >= 0.50
                and top3_other_ev >= 0.40
                and eff_same_ev < 0.30
                and top_b_same_ev < 0.28
                and (best_other_ev - eff_same_ev) >= 0.35
                and best_other_ev >= 2.0 * max(0.05, eff_same_ev)
            ):
                abstained = True
                abstain_reason = f"speaker_counterfactual_swap(spk={q_spk_norm}, same={eff_same_ev:.2f}, other={best_other_ev:.2f})"

        # Exclude high-DF speaker names from RecentRing keep-filter so unrelated tail turns saying "Alice:" do not
        # disable QA Boundary RecentRing Denoising (falls back to full q_ids if no non-speaker terms exist).
        q_denoise_ids = (
            [item for item in q_ids if not (is_single_spk_attr_q and q_spk_high_df and item[1] == q_spk_norm)]
            if (is_single_spk_attr_q and q_spk_high_df and (q_cov_weights or len(q_ids) > 1 or q_code_arts))
            else q_ids
        )

        hist_end_eff = history_end_pos if history_end_pos is not None else t0
        if abstained:
            dn_act, dn_base, dn_end, dn_drop = self._compute_recent_denoise_mask(
                hist_end=hist_end_eff,
                abstained=True,
                is_followup=is_followup,
                top_adj=top_adj,
                top_archive_sem=float(sem_cos_arr[top_b]),
                q_ids=q_denoise_ids,
                q_code_arts=q_code_arts,
                q_cov_weights=q_cov_weights,
                q_cov_tot_w=q_cov_tot_w,
                q_cen=q_cen,
            )
            self.set_routing_mode(
                ROUTING_ABSTAINED,
                forced_block_ids=[],
                k_slots_cap=0,
                forced_max_frac=1.0,
                recent_denoise_active=dn_act,
                recent_denoise_base=dn_base,
                recent_denoise_hist_end=dn_end,
            )
            if commit_turn_state:
                self._update_turn_state([], q_cen, abstained=True)
            diag = {
                "mode": ROUTING_ABSTAINED,
                "abstained": True,
                "reason": abstain_reason,
                "max_raw": round(max_raw, 4),
                "top_adj": round(top_adj, 4),
                "recent_denoised_toks": dn_drop,
                "turn_idx": self._turn_idx,
                "blocks": [],
            }
            self.last_routing_diagnostics = diag
            return diag

        # --- Step 5: Per-Turn Adaptive Recall Budget (Peaked vs Episode-Coherent Flat Hybrid) + Submodular MMR ---
        s5 = ranked[min(4, len(ranked) - 1)][1]
        delta5 = top_adj - s5
        # Distinct-event margin: ignore immediate continuation/coarse-duplicate blocks of `top_b` so a
        # multi-page single fact doesn't artificially collapse its own peak margin!
        top_op0 = int(pyr.block_orig_page[top_b])
        top_op1 = int(pyr.block_orig_page_end[top_b])
        distinct_others = [
            sc_i
            for b_i, sc_i in ranked[1:]
            if not (
                top_op0 >= 0
                and int(pyr.block_orig_page[b_i]) >= 0
                and int(pyr.block_orig_page[b_i]) <= top_op1 + 2
                and int(pyr.block_orig_page_end[b_i]) >= top_op0 - 2
            )
        ]
        s_dist_ref = distinct_others[min(3, len(distinct_others) - 1)] if distinct_others else 0.0
        delta5_distinct = top_adj - s_dist_ref
        # Tight Peaked regime ONLY for genuine high-specificity code lookups OR extreme non-temporal/non-multi-party exact-entity dominance!
        # Carbon MAJOR-5: Multi-entity, temporal, and multi-party speaker-attribution queries MUST use flat_hybrid!
        multi_ent_incomplete = (len(q_ids) >= 2) and (m_id_map.get(top_b, 1.0) < 0.99)
        is_peaked = (
            (not multi_ent_incomplete)
            and (not is_temp_q)
            and (top_adj >= float(cfg.tau_peak_conf))
            and (
                (has_code_id and delta5 >= float(cfg.tau_peak_delta5))
                or (
                    (not is_single_spk_attr_q)
                    and bool(q_ids)
                    and max(delta5, delta5_distinct if has_exact_rare_ent_match else delta5) >= 0.30
                    and top_adj >= 0.72
                    and m_id_map.get(top_b, 0.0) >= 0.99
                )
            )
        )
        k_blk_cap = int(cfg.k_blk_peaked if is_peaked else cfg.k_blk_flat)
        if is_peaked:
            eta_time = 0.0
        elif t0 <= 8192:
            eta_time = 0.12
        else:
            eta_time = min(float(cfg.eta_time_flat), 0.28)

        selected: list[int] = []
        selected_set: set[int] = set()
        selected_raw_pages: set[int] = set()
        selected_coarse_ranges: list[tuple[int, int]] = []
        covered_terms: set[str] = set()
        remaining = [b for b, _ in ranked[: min(40, len(ranked))]]
        min_keep = top_adj * (0.72 if is_peaked else 0.40)

        def _overlaps_selected(cand_b: int) -> bool:
            c0 = int(pyr.block_orig_page[cand_b])
            c1 = int(pyr.block_orig_page_end[cand_b])
            if c0 < 0:
                return False
            if c0 == c1:
                if c0 in selected_raw_pages:
                    return True
                return any(r0 <= c0 <= r1 for r0, r1 in selected_coarse_ranges)
            if any(c0 <= rp <= c1 for rp in selected_raw_pages):
                return True
            return any(c0 <= r1 and r0 <= c1 for r0, r1 in selected_coarse_ranges)

        def _record_selected(cand_b: int) -> None:
            selected.append(cand_b)
            selected_set.add(cand_b)
            c0 = int(pyr.block_orig_page[cand_b])
            c1 = int(pyr.block_orig_page_end[cand_b])
            if c0 >= 0:
                if c0 == c1:
                    selected_raw_pages.add(c0)
                else:
                    selected_coarse_ranges.append((c0, c1))

        top_is_active = (not hist_q) and (int(pyr.block_state[top_b]) != STATE_SUPERSEDED)
        peaked_require_exact_id = is_peaked and (
            has_exact_code_match or (bool(q_ids) and m_id_map.get(top_b, 0.0) >= 0.99)
        )
        seed_count = 0

        while remaining and len(selected) < k_blk_cap:
            best_b = -1
            best_gain = -1e9
            for b in remaining:
                if selected and top_is_active and int(pyr.block_state[b]) == STATE_SUPERSEDED:
                    continue
                if _overlaps_selected(b):
                    continue
                sc = adj_scores[b]
                # Carbon MAJOR-5: Submodular uncovered-term gain for multi-hop / multi-entity recall!
                uncov_frac = 0.0
                if (not is_peaked) and q_cov_tot_w > 0.0:
                    bt = blk_cov_terms.get(b)
                    if bt:
                        new_t = bt - covered_terms
                        if new_t:
                            uncov_frac = sum(q_cov_weights.get(t, 1.0) for t in new_t) / q_cov_tot_w
                if selected and sc < min_keep:
                    allow_uncov = (not is_peaked) and (uncov_frac >= 0.20) and (sc >= float(cfg.tau_rel))
                    allow_ep = (b in ep_seed_blks) and (sc >= min_keep * 0.85 or uncov_frac >= 0.15)
                    if is_peaked or ((not allow_uncov) and (b not in gs_bridges) and (not allow_ep)) or sc < float(cfg.tau_rel):
                        continue
                req_m = m_code_map.get(b, 1.0) if q_code_ids else m_id_map.get(b, 1.0)
                if selected and peaked_require_exact_id and req_m < 0.99:
                    continue
                sig_sc = 1.0 / (1.0 + math.exp(-4.0 * sc))
                if not selected:
                    gain = sig_sc
                else:
                    c_b = pyr.get_sem_iso(b)
                    max_sim = max(float(torch.dot(c_b, pyr.get_sem_iso(j)).item()) for j in selected)
                    t_pen = 0.0
                    if eta_time > 0.0:
                        pb = int(pyr.block_span[b, 0])
                        if any(abs(pb - int(pyr.block_span[j, 0])) <= 512 for j in selected):
                            t_pen = eta_time
                    gain = sig_sc + (0.28 * uncov_frac if not is_peaked else 0.0) - 0.35 * (max_sim + t_pen)
                if gain > best_gain:
                    best_gain = gain
                    best_b = b
            if best_b < 0:
                break
            remaining.remove(best_b)
            if best_b not in selected_set and not _overlaps_selected(best_b):
                _record_selected(best_b)
                covered_terms.update(blk_cov_terms.get(best_b, ()))
                seed_count += 1
                # Adaptive Episode Span Expansion: +/-1 page for top-6 primary seeds (and all peaked seeds);
                # beyond 6 seeds in flat_hybrid, pack more distinct sessions/multi-hop events (`rad=0` + midclause +1)!
                best_b_op0 = int(pyr.block_orig_page[best_b])
                best_b_op1 = int(pyr.block_orig_page_end[best_b])
                is_single_page_seed = (best_b_op0 >= 0 and best_b_op0 == best_b_op1)
                rad_eff = 1 if (is_single_page_seed and (is_peaked or seed_count <= 6)) else 0
                best_b_active_midclause = False
                best_b_code_set: set[str] = set()
                if (
                    pyr.tokenizer is not None
                    and is_single_page_seed
                    and int(pyr.block_state[best_b]) != STATE_SUPERSEDED
                    and int(pyr.block_state[best_b]) != STATE_REVOKED
                ):
                    b_txt_raw = pyr.decode_block_text(best_b)
                    if b_txt_raw and b_txt_raw.rstrip() and (b_txt_raw.rstrip()[-1] not in ".!?\n。！？"):
                        best_b_active_midclause = True
                        best_b_code_set = {cn for _, cn, sp in extract_identifiers_with_spec(b_txt_raw, skip_dates=True) if sp >= 1.40}
                expanded_nbs: list[int] = []
                if rad_eff > 0 or best_b_active_midclause:
                    nbs_cand = (
                        self._find_logical_neighbors(best_b, rad_eff, elig_mask, allow_overlapping_coarse=False)
                        if rad_eff > 0
                        else ([elig_page_to_blk[best_b_op1 + 1]] if (best_b_op1 + 1) in elig_page_to_blk else [])
                    )
                    # If an active single-page block ends mid-token/mid-clause (`not ends_clean`) and its immediate
                    # `op+1` verbatim page was evicted from Tier-D/R, allow fallback to its covering Tier-M/L block!
                    if (
                        best_b_active_midclause
                        and elig_page_to_blk.get(best_b_op1 + 1, -1) < 0
                    ):
                        for cand_fb in self._find_logical_neighbors(best_b, 1, elig_mask, allow_overlapping_coarse=True):
                            if cand_fb not in nbs_cand:
                                nbs_cand.append(cand_fb)
                    for nb in nbs_cand:
                        if nb not in selected_set and (not _overlaps_selected(nb) or (best_b_active_midclause and int(pyr.block_orig_page[nb]) <= best_b_op1 + 1 <= int(pyr.block_orig_page_end[nb]))) and len(selected) < k_blk_cap:
                            nb_st = int(pyr.block_state[nb])
                            if nb_st == STATE_REVOKED:
                                continue
                            allow_nb = not (top_is_active and nb_st == STATE_SUPERSEDED)
                            # If an ACTIVE seed ends mid-clause, allow its immediate `op+1` continuation block even if
                            # another co-located fact later on that same 16-tok page was superseded, PROVIDED `nb`
                            # genuinely continues `best_b`'s unfinished sentence (does not start after a newline) or
                            # carries a distinct high-specificity code (`spec >= 1.40`) not already in `best_b`.
                            if (
                                (not allow_nb)
                                and best_b_active_midclause
                                and int(pyr.block_orig_page[nb]) == best_b_op1 + 1
                                and int(pyr.block_orig_page_end[nb]) == best_b_op1 + 1
                                and pyr.tokenizer is not None
                            ):
                                nb_txt = pyr.decode_block_text(nb)
                                nb_codes = {cn for _, cn, sp in extract_identifiers_with_spec(nb_txt, skip_dates=True) if sp >= 1.40}
                                continues_unfinished_clause = bool(nb_txt) and (not nb_txt.startswith("\n")) and (not nb_txt.lstrip().startswith("[Session"))
                                if (nb_codes - best_b_code_set) or continues_unfinished_clause:
                                    allow_nb = True
                            if allow_nb:
                                _record_selected(nb)
                                expanded_nbs.append(nb)
                                if nb in remaining:
                                    remaining.remove(nb)
                    # Follow 2-hop Tier-D continuation chain (e.g. a 3-page split fact/code ending on op+2!)
                    for nb in expanded_nbs:
                        if len(selected) >= k_blk_cap:
                            break
                        nb_op0 = int(pyr.block_orig_page[nb])
                        nb_op1 = int(pyr.block_orig_page_end[nb])
                        if nb_op0 == best_b_op1 + 1 and nb_op0 == nb_op1:
                            nb2 = elig_page_to_blk.get(nb_op1 + 1, -1)
                            if (
                                nb2 >= 0
                                and nb2 not in selected_set
                                and not _overlaps_selected(nb2)
                                and int(pyr.block_tier[nb2]) == TIER_D
                                and bool(pyr.ident_dict.tier_d_is_cont[nb2 - pyr.d_off])
                            ):
                                nb2_st = int(pyr.block_state[nb2])
                                if nb2_st != STATE_REVOKED and not (top_is_active and nb2_st == STATE_SUPERSEDED):
                                    _record_selected(nb2)
                                    if nb2 in remaining:
                                        remaining.remove(nb2)
                # Attach enclosing Temporal/Structural Anchor header page (verbatim Tier-D via Anchor Registry!):
                # For temporal/ordering queries attach EVEN in peaked mode (and for ALL selected seeds);
                # otherwise attach for top-5 non-peaked conversational seeds!
                hdr_seed_limit = k_blk_cap if is_temp_q else 5
                if (is_temp_q or (not is_peaked)) and seed_count <= hdr_seed_limit and len(selected) < k_blk_cap:
                    hdr_b = -1
                    hdr_p = int(pyr.block_header_page[best_b])
                    anc_id_b = int(pyr.block_anchor_id[best_b])
                    if anc_id_b >= 0:
                        anc_b_reg, anc_op_reg = pyr.ident_dict.lookup_anchor_block(anc_id_b, pyr.block_gen, pyr.block_state)
                        if anc_op_reg >= 0 and hdr_p < 0:
                            hdr_p = anc_op_reg
                        if anc_b_reg >= 0 and elig_mask[anc_b_reg]:
                            hdr_b = anc_b_reg
                    if hdr_p < 0 and cfg.enable_episode_gist:
                        parent_ep = int(ep_blk_parent[best_b])
                        if 0 <= parent_ep < pyr.episode_bank.n_ep and bool(pyr.episode_bank.ep_valid[parent_ep]):
                            hdr_p = int(pyr.episode_bank.ep_header_page[parent_ep])
                    if hdr_b < 0 and hdr_p >= 0:
                        hdr_b = elig_page_to_blk.get(hdr_p, -1)
                        if hdr_b < 0:
                            # Fallback to finest covering coarse block (Tier-M/L) if header page was coarsened
                            best_h_tier = 99
                            for cand_h in elig_ids:
                                h0 = int(pyr.block_orig_page[cand_h])
                                h1 = int(pyr.block_orig_page_end[cand_h])
                                if h0 >= 0 and h0 <= hdr_p <= h1:
                                    ht = tier_pref.get(int(pyr.block_tier[cand_h]), 9)
                                    if ht < best_h_tier:
                                        best_h_tier = ht
                                        hdr_b = int(cand_h)
                    if (
                        hdr_b >= 0
                        and hdr_b not in selected_set
                        and not _overlaps_selected(hdr_b)
                        and int(pyr.block_state[hdr_b]) != STATE_REVOKED
                        and not (top_is_active and int(pyr.block_state[hdr_b]) == STATE_SUPERSEDED)
                    ):
                        _record_selected(hdr_b)
                        if hdr_b in remaining:
                            remaining.remove(hdr_b)
                        # If verbatim single-page header split a bracketed `[Session ... | date]` across page boundary, attach hdr_p+1
                        hdr_op0 = int(pyr.block_orig_page[hdr_b])
                        hdr_op1 = int(pyr.block_orig_page_end[hdr_b])
                        if (
                            len(selected) < k_blk_cap
                            and hdr_op0 >= 0
                            and hdr_op0 == hdr_op1
                            and pyr.tokenizer is not None
                        ):
                            h_txt = pyr.decode_block_text(hdr_b)
                            if "[" in h_txt and "]" not in h_txt[h_txt.rfind("[") :]:
                                hdr_b2 = elig_page_to_blk.get(hdr_op0 + 1, -1)
                                if (
                                    hdr_b2 >= 0
                                    and hdr_b2 not in selected_set
                                    and not _overlaps_selected(hdr_b2)
                                    and int(pyr.block_state[hdr_b2]) != STATE_REVOKED
                                    and not (top_is_active and int(pyr.block_state[hdr_b2]) == STATE_SUPERSEDED)
                                ):
                                    _record_selected(hdr_b2)
                                    if hdr_b2 in remaining:
                                        remaining.remove(hdr_b2)

        for b in selected:
            if int(pyr.block_hits[b]) < 0x7FFFFFFF:
                pyr.block_hits[b] = np.uint32(int(pyr.block_hits[b]) + 1)
            p_ep = int(ep_blk_parent[b])
            if 0 <= p_ep < pyr.episode_bank.n_ep and int(pyr.episode_bank.ep_hits[p_ep]) < 0x7FFFFFFF:
                pyr.episode_bank.ep_hits[p_ep] = np.uint32(int(pyr.episode_bank.ep_hits[p_ep]) + 1)

        if commit_turn_state:
            self._update_turn_state(selected, q_cen, abstained=False)

        if is_peaked:
            k_slots_cap = min(cfg.recall_slots, max(cfg.page_size, len(selected) * cfg.page_size))
            forced_max_frac = 1.0
        else:
            # Honor ALL globally coherent TBCR + 6+1 Typed-Dict + Temporal Anchor blocks (`forced_max_frac = 1.0`);
            # any remaining unused slots out of `recall_slots` still receive per-layer GQA-Fair Softmax complement!
            k_slots_cap = int(cfg.recall_slots)
            forced_max_frac = 1.0

        # QA Boundary RecentRing Denoising: mask irrelevant past RecentRing windows strictly before `hist_end`
        top_arch_sem = max((float(sem_cos_arr[b]) for b in selected[:4]), default=0.0)
        dn_act, dn_base, dn_end, dn_drop = self._compute_recent_denoise_mask(
            hist_end=hist_end_eff,
            abstained=False,
            is_followup=is_followup,
            top_adj=top_adj,
            top_archive_sem=top_arch_sem,
            q_ids=q_denoise_ids,
            q_code_arts=q_code_arts,
            q_cov_weights=q_cov_weights,
            q_cov_tot_w=q_cov_tot_w,
            q_cen=q_cen,
        )

        self.set_routing_mode(
            ROUTING_TBCR,
            forced_block_ids=selected,
            k_slots_cap=k_slots_cap,
            forced_max_frac=forced_max_frac,
            recent_denoise_active=dn_act,
            recent_denoise_base=dn_base,
            recent_denoise_hist_end=dn_end,
        )
        diag = {
            "mode": ROUTING_TBCR,
            "abstained": False,
            "regime": "peaked" if is_peaked else "flat_hybrid",
            "forced_max_frac": forced_max_frac,
            "recent_denoised_toks": dn_drop,
            "used_turn_continuity": used_turn_continuity,
            "turn_idx": self._turn_idx,
            "top_episodes": top_ep_ids[:3],
            "max_raw": round(max_raw, 4),
            "top_adj": round(top_adj, 4),
            "delta5": round(delta5, 4),
            "blocks": selected,
            "tiers": [int(pyr.block_tier[b]) for b in selected],
        }
        self.last_routing_diagnostics = diag
        return diag

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._layer_pos_emb.clear()


def build_strict_o1_pyramid_cache(
    model: nn.Module,
    profile: ArchitectureProfile,
    cfg: StrictO1PyramidConfig,
    *,
    tokenizer: Any | None = None,
    gist_encoder: NeuralTopicGistEncoder | None = None,
) -> tuple[SinkWindowCache, HostPyramidKV, TBCRStrictO1Controller]:
    """Builds a complete Strict Total-O(1) Pyramid Cache + HostPyramidKV + TBCRStrictO1Controller."""
    W = int(cfg.window_size)
    S = int(cfg.effective_sink_size)
    inv_freq, rotary_dim, _ = extract_full_attention_inv_freq(model, profile)
    full_layers_prof = [lp for lp in profile.layers if lp.kind == "full_attention"]
    if not full_layers_prof:
        raise ValueError(f"Model {profile.model_id} has zero full_attention layers.")
    hkv = int(full_layers_prof[0].num_kv_heads or full_layers_prof[0].num_heads or 1)
    dh = int(full_layers_prof[0].head_dim or 64)
    hidden_size = int(profile.hidden_size)

    cache = SinkWindowCache(
        config=model.config,
        profile=profile,
        window_size=W,
        sink_size=S,
        rephase_sink=(inv_freq is not None),
        inv_freq=inv_freq,
        rotary_dim=rotary_dim,
    )
    total_global = len(cache.full_attention_indices) * cache._num_loops
    pyramid = HostPyramidKV(
        cfg,
        num_global_layers=total_global,
        hkv=hkv,
        dh=dh,
        hidden_size=hidden_size,
        inv_freq=inv_freq,
        rotary_dim=rotary_dim,
        tokenizer=tokenizer,
        gist_encoder=gist_encoder,
    )

    local_idx = 0
    for loop_i in range(cache._num_loops):
        for idx in sorted(cache.full_attention_indices):
            slot = loop_i * profile.num_layers + idx
            if slot < len(cache.layers):
                cache.layers[slot] = StrictO1PyramidLayer(
                    cfg,
                    pyramid=pyramid,
                    layer_local_idx=local_idx,
                    rephase_sink=(inv_freq is not None),
                    inv_freq=inv_freq,
                    rotary_dim=rotary_dim,
                )
                local_idx += 1

    from o1_engram_retrofit.hybrid_ooc import model_compute_device
    device = model_compute_device(model)
    dtype = next(model.parameters()).dtype
    ctrl = TBCRStrictO1Controller(
        model,
        profile,
        cache,
        pyramid,
        cfg,
        device=device,
        dtype=dtype,
        attach_model_hooks=True,
    )
    return cache, pyramid, ctrl


def make_chunk_pyramid_mask(
    model_config: Any,
    profile: ArchitectureProfile,
    cache: SinkWindowCache,
    t0: int,
    chunk_len: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    position_ids: torch.Tensor,
) -> torch.Tensor | dict[str, torch.Tensor | None] | None:
    """Exact 4D additive causal mask matching `[Sink, Recalled, Recent, Chunk]` for `StrictO1PyramidLayer`."""
    if t0 == 0 and chunk_len <= cache.window_size:
        return None

    r_len = 0
    r_base = 0
    k_inc = 0
    has_active_recall = False
    recent_denoise_active = False
    denoise_base = 0
    denoise_hist_end = 0
    denoise_mask: np.ndarray | None = None
    for idx in sorted(cache.full_attention_indices):
        if idx < len(cache.layers) and isinstance(cache.layers[idx], StrictO1PyramidLayer):
            lyr = cache.layers[idx]
            has_active_recall = (
                lyr.recall_slots > 0
                and (not lyr.bulk_ingest_mode)
                and (lyr.routing_mode != ROUTING_ABSTAINED)
            )
            r_len, r_base, k_inc = lyr._causal_staircase_layout(t0, chunk_len)
            if (
                (not lyr.bulk_ingest_mode)
                and lyr.routing_mode in (ROUTING_TBCR, ROUTING_ABSTAINED)
                and lyr.recent_denoise_active
                and lyr.recent_denoise_mask_ref is not None
            ):
                recent_denoise_active = True
                denoise_base = int(lyr.recent_denoise_base)
                denoise_hist_end = int(lyr.recent_denoise_hist_end)
                denoise_mask = lyr.recent_denoise_mask_ref
            break

    if r_len > 0 or has_active_recall or recent_denoise_active:
        n_sink = min(t0, cache.sink_size)
        rec_start = max(cache.sink_size, t0 - (cache.window_size - 1))
        rec_len = max(0, t0 - rec_start)
        past_len = n_sink + r_len + rec_len
        kv_len = past_len + chunk_len
        neg_inf = torch.finfo(dtype).min
        full_mask = torch.zeros((1, 1, chunk_len, kv_len), device=device, dtype=dtype)
        if recent_denoise_active and denoise_mask is not None and rec_len > 0:
            m_len = int(denoise_mask.shape[0])
            lo_p = max(rec_start, denoise_base)
            hi_p = min(rec_start + rec_len, denoise_hist_end, denoise_base + m_len)
            if hi_p > lo_p:
                hit_offs = np.nonzero(denoise_mask[lo_p - denoise_base : hi_p - denoise_base])[0]
                if hit_offs.size > 0:
                    cols_np = hit_offs + (n_sink + r_len + (lo_p - rec_start))
                    full_mask[:, :, :, torch.from_numpy(cols_np).to(device=device, dtype=torch.long)] = neg_inf
        if k_inc > 0 and chunk_len > 1:
            step_upper = torch.triu(
                torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool), diagonal=1
            )
            bucket_mask = step_upper.repeat_interleave(k_inc, dim=1)
            inc_start = n_sink + r_base
            inc_end = inc_start + chunk_len * k_inc
            full_mask[:, :, :, inc_start:inc_end].masked_fill_(bucket_mask.unsqueeze(0).unsqueeze(0), neg_inf)
        if chunk_len > 1:
            tri_upper = torch.triu(
                torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool), diagonal=1
            )
            full_mask[:, :, :, past_len:].masked_fill_(tri_upper.unsqueeze(0).unsqueeze(0), neg_inf)
        if batch_size > 1:
            full_mask = full_mask.expand(batch_size, 1, chunk_len, kv_len).contiguous()
    else:
        full_mask = make_chunk_sink_window_mask(
            t0=t0,
            chunk_len=chunk_len,
            window_size=cache.window_size,
            sink_size=cache.sink_size,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    mc = profile.mask_contract
    if mc == "tensor_4d_legacy_binary":
        return None
    if mc == "tensor_4d":
        return full_mask
    if mc == "dict_full":
        return {"full_attention": full_mask}
    if mc == "dict_hybrid_linear":
        return {"full_attention": full_mask, "linear_attention": None}
    if mc in ("dict_hybrid_swa", "dict_hybrid_swa_conv"):
        from transformers.masking_utils import create_sliding_window_causal_mask

        text_cfg = model_config.get_text_config(decoder=True) if hasattr(model_config, "get_text_config") else model_config
        dummy_embeds = torch.empty((batch_size, chunk_len, 1), device=device, dtype=dtype)
        swa_idx = next((lp.index for lp in profile.layers if lp.kind == "sliding_attention"), None)
        swa_kw: dict[str, Any] = dict(
            config=text_cfg,
            inputs_embeds=dummy_embeds,
            attention_mask=None,
            past_key_values=cache,
            position_ids=position_ids,
        )
        if swa_idx is not None:
            try:
                swa_mask = create_sliding_window_causal_mask(**swa_kw, layer_idx=swa_idx)
            except TypeError:
                swa_mask = create_sliding_window_causal_mask(**swa_kw)
        else:
            swa_mask = create_sliding_window_causal_mask(**swa_kw)
        out_d: dict[str, torch.Tensor | None] = {"full_attention": full_mask, "sliding_attention": swa_mask}
        if mc == "dict_hybrid_swa_conv":
            out_d["conv"] = None
        return out_d
    return full_mask


_MODEL_LOGITS_TO_KEEP_SUPPORT: dict[type, bool] = {}


def _forward_with_optional_logits_to_keep(
    model: nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: Any,
    position_ids: torch.Tensor,
    past_key_values: Any,
    logits_to_keep_1: bool,
) -> Any:
    """Calls `model(...)` with `logits_to_keep=1` when supported (eliminates 255/256 wasted lm_head matmul!)."""
    m_cls = type(model)
    if logits_to_keep_1 and _MODEL_LOGITS_TO_KEEP_SUPPORT.get(m_cls, True):
        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            _MODEL_LOGITS_TO_KEEP_SUPPORT[m_cls] = True
            return out
        except TypeError:
            _MODEL_LOGITS_TO_KEEP_SUPPORT[m_cls] = False
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=True,
    )


@torch.inference_mode()
def pyramid_stream_forward(
    model: nn.Module,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,  # [1, T] CPU or GPU
    cache: SinkWindowCache,
    controller: TBCRStrictO1Controller,
    *,
    chunk_size: int = 32,
    return_all_logits: bool = False,
    bulk_ingest: bool = False,
    prefill_initial_window: bool = True,
    need_logits: bool = True,
) -> tuple[torch.Tensor, SinkWindowCache]:
    """Strict Total-O(1) chunked streaming forward with post-chunk eviction-boundary commit."""
    from o1_engram_retrofit.hybrid_ooc import model_compute_device
    device = model_compute_device(model)
    dtype = next(model.parameters()).dtype
    B, T = input_ids.shape
    assert B == 1

    prev_bulk = controller.full_layers[0].bulk_ingest_mode if controller.full_layers else False
    controller.set_bulk_ingest_mode(bulk_ingest)
    lm_head = getattr(model, "lm_head", None)
    has_skip_flag = (lm_head is not None) and hasattr(lm_head, "skip_logits")
    prev_skip = bool(getattr(lm_head, "skip_logits", False)) if has_skip_flag else False
    if has_skip_flag and (not return_all_logits) and (not need_logits):
        lm_head.skip_logits = True

    collected: list[torch.Tensor] = []
    last_logits: torch.Tensor | None = None
    pos = 0
    try:
        while pos < T:
            t0 = cache.get_seq_length()
            if pos == 0 and t0 == 0 and not bulk_ingest:
                if prefill_initial_window:
                    c_len = min(cache.window_size, T)
                else:
                    c_len = min(chunk_size, cache.window_size, T)
            else:
                c_eff = chunk_size if bulk_ingest else min(chunk_size, controller.c_max)
                c_len = min(c_eff, T - pos)

            chunk_cpu = input_ids[:, pos : pos + c_len]
            chunk_ids = chunk_cpu.to(device, non_blocking=True)
            # Push tokens into fixed O(1) ring BEFORE forward so post-chunk eviction commit sees exact IDs!
            controller.push_tokens(t0, chunk_cpu[0].tolist())

            pos_ids = compute_chunk_position_ids(
                t_start=t0, chunk_len=c_len, batch_size=1, device=device,
                position_mode=profile.position_mode, max_positions=profile.max_positions,
            )
            attn_mask = make_chunk_pyramid_mask(
                model.config, profile, cache, t0=t0, chunk_len=c_len,
                batch_size=1, device=device, dtype=dtype, position_ids=pos_ids,
            )
            out = _forward_with_optional_logits_to_keep(
                model,
                input_ids=chunk_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                logits_to_keep_1=(not return_all_logits),
            )
            logits = out.logits
            if need_logits or return_all_logits or (pos + c_len >= T):
                last_logits = logits[:, -1:, :].detach()
            if return_all_logits:
                collected.append(logits[0].detach().cpu())

            # Carbon CRITICAL-1: commit newly evicted tokens across ALL global layers + 70% hidden + token ring!
            controller.commit_evicted_after_chunk()
            pos += c_len
    finally:
        controller.set_bulk_ingest_mode(prev_bulk)
        if has_skip_flag:
            lm_head.skip_logits = prev_skip

    if return_all_logits:
        return torch.cat(collected, dim=0), cache
    assert last_logits is not None
    return last_logits, cache
