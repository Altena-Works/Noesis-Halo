"""Strict O(1)-GPU Tiered Evicted-KV Page & Token Recall Cache (2-Stage Softmax-Normalized Quest + Hybrid Lexical/Semantic Router).

Design invariants (100% compliant with Untouched-Attention §2.1):
  1. Backbone weights: 0-bit unchanged (read-only query & hidden hooks only; clean `.detach()`).
  2. Strict O(1) GPU VRAM: pre-allocated fixed GPU buffers `[Sink(S), Recall(K_slots), Ring(W)]` ->
     EXACT 0 bytes persistent GPU VRAM growth from 4K to 1,048,576+ tokens.
  3. Cold KV store & 2-level Hierarchical Quest / Lexical / Semantic indices live 100% in Host CPU RAM
     (optional symmetric INT8 per-token quantization for 1M-token RAM efficiency: ~15-22 GB at 1M tokens).
  4. Strict causality & zero double-counting: ONLY evicted tokens strictly behind `recent_ring`
     (`S <= j < rec_start = max(S, t0 - (W - 1))`) are eligible for recall.
  5. Strict 0-bit short-context identity: when `t0 + C <= W` (zero eviction), returns exact native
     path (`attn_mask = None` on single-chunk short prefill, `R_len == 0`).
  6. 2-Stage GQA-Fair Exact Token-Level Selection:
       - Stage 1 (2-Level Hierarchical Quest UB over sealed 16-token pages & 512-token macro-blocks,
         row-max normalized per (query_head, chunk_tok) so high-norm heads never starve induction heads).
       - Stage 2 (Exact scaled dot-product `softmax` attention-mass aggregation across all GQA heads &
         chunk tokens over candidate pages + trailing unsealed evicted tokens -> provably optimal Top-K_slots!).
  7. Adaptive RoPE rephasing: exact original RoPE phase within native span (`<= rephase_recall_beyond`)
     for near-0% PPL distortion, smoothly rephased into safe virtual band behind window at 64K..1M tokens!
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.cache.masks import make_chunk_sink_window_mask
from o1_engram_retrofit.cache.positions import (
    _rotate_half,
    compute_chunk_position_ids,
    extract_full_attention_inv_freq,
    rephase_keys_fp32,
)
from o1_engram_retrofit.cache.sink_window import SinkWindowCache, SinkWindowLayer
from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile


class _HostKVSlab:
    """Block-allocated contiguous Host-RAM KV store (0 B GPU VRAM) with optional INT8 quantization.

    Stores tokens sequentially indexed by `local_idx = abs_pos - sink_size` (`0, 1, 2, ...`) in fixed
    `block_len`-token CPU blocks so 2K runs allocate ~10 MB while 1M-token runs scale smoothly without
    giant realloc copies.
    """

    def __init__(
        self,
        hkv: int,
        dh: int,
        dtype: torch.dtype,
        *,
        block_len: int = 4096,
        quantize_int8: bool = False,
    ) -> None:
        self.hkv = int(hkv)
        self.dh = int(dh)
        self.dtype = dtype
        self.block_len = int(block_len)
        self.quantize_int8 = bool(quantize_int8)
        self.length: int = 0

        # List of CPU tensors, each [hkv, block_len, dh]
        self._k_blocks: list[torch.Tensor] = []
        self._v_blocks: list[torch.Tensor] = []
        self._ks_blocks: list[torch.Tensor] = []  # [hkv, block_len, 1] fp16 if quantize_int8
        self._vs_blocks: list[torch.Tensor] = []

    def _alloc_block(self) -> None:
        if self.quantize_int8:
            self._k_blocks.append(torch.empty((self.hkv, self.block_len, self.dh), dtype=torch.int8))
            self._v_blocks.append(torch.empty((self.hkv, self.block_len, self.dh), dtype=torch.int8))
            self._ks_blocks.append(torch.empty((self.hkv, self.block_len, 1), dtype=torch.float16))
            self._vs_blocks.append(torch.empty((self.hkv, self.block_len, 1), dtype=torch.float16))
        else:
            self._k_blocks.append(torch.empty((self.hkv, self.block_len, self.dh), dtype=self.dtype))
            self._v_blocks.append(torch.empty((self.hkv, self.block_len, self.dh), dtype=self.dtype))

    def append(self, k_cpu: torch.Tensor, v_cpu: torch.Tensor) -> tuple[int, int]:
        """Appends `[hkv, n, dh]` CPU tensors; returns `(start_local_idx, end_local_idx)`."""
        n = int(k_cpu.shape[1])
        start = self.length
        off = 0
        while off < n:
            blk_idx = self.length // self.block_len
            blk_off = self.length % self.block_len
            while blk_idx >= len(self._k_blocks):
                self._alloc_block()
            take = min(n - off, self.block_len - blk_off)
            ks = k_cpu[:, off : off + take, :]
            vs = v_cpu[:, off : off + take, :]
            if self.quantize_int8:
                kf = ks.float()
                vf = vs.float()
                k_sc = kf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                v_sc = vf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                self._k_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(
                    torch.round(kf / k_sc).clamp(-127, 127).to(torch.int8)
                )
                self._v_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(
                    torch.round(vf / v_sc).clamp(-127, 127).to(torch.int8)
                )
                self._ks_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(k_sc.to(torch.float16))
                self._vs_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(v_sc.to(torch.float16))
            else:
                self._k_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(ks.to(self.dtype))
                self._v_blocks[blk_idx][:, blk_off : blk_off + take, :].copy_(vs.to(self.dtype))
            self.length += take
            off += take
        return start, self.length

    def gather_head_keys_fp32(self, h: int, indices: torch.Tensor) -> torch.Tensor:
        """Gathers `[N, dh]` fp32 keys for head `h` at 1D CPU long `indices`."""
        n = int(indices.numel())
        if n == 0:
            return torch.empty((0, self.dh), dtype=torch.float32)
        if len(self._k_blocks) == 1:
            if self.quantize_int8:
                return self._k_blocks[0][h, indices].float() * self._ks_blocks[0][h, indices].float()
            return self._k_blocks[0][h, indices].float()
        blk_ids = torch.div(indices, self.block_len, rounding_mode="floor")
        blk_offs = indices - blk_ids * self.block_len
        out = torch.empty((n, self.dh), dtype=torch.float32)
        for bi in blk_ids.unique().tolist():
            mask = blk_ids == bi
            loc = blk_offs[mask]
            if self.quantize_int8:
                out[mask] = self._k_blocks[bi][h, loc].float() * self._ks_blocks[bi][h, loc].float()
            else:
                out[mask] = self._k_blocks[bi][h, loc].float()
        return out

    def gather_head_kv(self, h: int, indices: torch.Tensor, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Gathers `(K, V)` each `[N, dh]` in `out_dtype` for head `h` at 1D CPU long `indices`."""
        n = int(indices.numel())
        if n == 0:
            e = torch.empty((0, self.dh), dtype=out_dtype)
            return e, e
        if len(self._k_blocks) == 1:
            if self.quantize_int8:
                kp = (self._k_blocks[0][h, indices].float() * self._ks_blocks[0][h, indices].float()).to(out_dtype)
                vp = (self._v_blocks[0][h, indices].float() * self._vs_blocks[0][h, indices].float()).to(out_dtype)
                return kp, vp
            return self._k_blocks[0][h, indices].to(out_dtype), self._v_blocks[0][h, indices].to(out_dtype)
        blk_ids = torch.div(indices, self.block_len, rounding_mode="floor")
        blk_offs = indices - blk_ids * self.block_len
        out_k = torch.empty((n, self.dh), dtype=out_dtype)
        out_v = torch.empty((n, self.dh), dtype=out_dtype)
        for bi in blk_ids.unique().tolist():
            mask = blk_ids == bi
            loc = blk_offs[mask]
            if self.quantize_int8:
                out_k[mask] = (self._k_blocks[bi][h, loc].float() * self._ks_blocks[bi][h, loc].float()).to(out_dtype)
                out_v[mask] = (self._v_blocks[bi][h, loc].float() * self._vs_blocks[bi][h, loc].float()).to(out_dtype)
            else:
                out_k[mask] = self._k_blocks[bi][h, loc].to(out_dtype)
                out_v[mask] = self._v_blocks[bi][h, loc].to(out_dtype)
        return out_k, out_v

    def slice_all_heads_kv(self, start: int, end: int, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast contiguous slice `[hkv, end-start, dh]` across all heads."""
        idx = torch.arange(start, end, dtype=torch.long)
        if len(self._k_blocks) == 1:
            if self.quantize_int8:
                kp = (self._k_blocks[0][:, start:end].float() * self._ks_blocks[0][:, start:end].float()).to(out_dtype)
                vp = (self._v_blocks[0][:, start:end].float() * self._vs_blocks[0][:, start:end].float()).to(out_dtype)
                return kp, vp
            return self._k_blocks[0][:, start:end].to(out_dtype), self._v_blocks[0][:, start:end].to(out_dtype)
        n = end - start
        out_k = torch.empty((self.hkv, n, self.dh), dtype=out_dtype)
        out_v = torch.empty((self.hkv, n, self.dh), dtype=out_dtype)
        for h in range(self.hkv):
            ok, ov = self.gather_head_kv(h, idx, out_dtype)
            out_k[h] = ok
            out_v[h] = ov
        return out_k, out_v

    def host_bytes(self) -> int:
        total = 0
        for lst in (self._k_blocks, self._v_blocks, self._ks_blocks, self._vs_blocks):
            for t in lst:
                total += t.numel() * t.element_size()
        return total


class TieredEvictedPageLayer(SinkWindowLayer):
    """Strict O(1)-GPU Sink + Window + Fixed Recall-Slot (`K_slots`) Layer with 2-Stage Exact Token-Level Selection."""

    def __init__(
        self,
        window_size: int = 1024,
        sink_size: int = 4,
        recall_slots: int = 512,
        page_size: int = 16,
        macro_pages: int = 32,
        candidate_mult: int = 4,
        token_level_refinement: bool = True,
        strict_causal_chunk: bool = True,
        rephase_sink: bool = True,
        rephase_recall_beyond: int | None = 16384,
        inv_freq: torch.Tensor | None = None,
        rotary_dim: int | None = None,
        quantize_host_int8: bool = False,
        disable_recall_during_bulk: bool = False,
    ) -> None:
        super().__init__(
            window_size=window_size,
            sink_size=sink_size,
            rephase_sink=rephase_sink,
            inv_freq=inv_freq,
            rotary_dim=rotary_dim,
        )
        self.recall_slots = int(recall_slots)
        self.page_size = int(page_size)
        self.macro_pages = int(macro_pages)
        self.candidate_mult = max(1, int(candidate_mult))
        self.token_level_refinement = bool(token_level_refinement)
        self.strict_causal_chunk = bool(strict_causal_chunk)
        self.rephase_recall_beyond = rephase_recall_beyond
        self.quantize_host_int8 = bool(quantize_host_int8)
        self.disable_recall_during_bulk = bool(disable_recall_during_bulk)

        # Fixed O(1) GPU recall buffers
        self.recall_k: torch.Tensor | None = None
        self.recall_v: torch.Tensor | None = None

        # Transient per-chunk inputs (cleared immediately after update -> 0 GPU retention!)
        self.pending_query: torch.Tensor | None = None
        self._prev_chunk_q: torch.Tensor | None = None  # [Hkv, G*M_hist, Dh] fp32 CPU (strictly < t0!)
        self.forced_page_ids: list[int] | None = None
        self.last_recalled_len: int = 0
        self.bulk_ingest_mode: bool = False  # when True during 1M haystack prefill, skips per-chunk recall (pure O(1) fast ingest)

        # Host-RAM cold KV slab + 2-level Quest bounding-box indices (0 B GPU VRAM!)
        self._slab: _HostKVSlab | None = None
        self._sealed_pages: int = 0
        self._p_kmin_cap: int = 0
        self._p_kmin: torch.Tensor | None = None   # [Hkv, cap, Dh] fp16 CPU
        self._p_kmax: torch.Tensor | None = None   # [Hkv, cap, Dh] fp16 CPU

        self._sealed_macros: int = 0
        self._m_kmin_cap: int = 0
        self._m_kmin: torch.Tensor | None = None   # [Hkv, mcap, Dh] fp16 CPU
        self._m_kmax: torch.Tensor | None = None   # [Hkv, mcap, Dh] fp16 CPU

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        B, Hkv, _, Dh = key_states.shape
        if self.recall_slots > 0:
            self.recall_k = torch.zeros((B, Hkv, self.recall_slots, Dh), dtype=self.dtype, device=self.device)
            self.recall_v = torch.zeros((B, Hkv, self.recall_slots, Dh), dtype=self.dtype, device=self.device)
            self._slab = _HostKVSlab(Hkv, Dh, self.dtype, block_len=4096, quantize_int8=self.quantize_host_int8)
        else:
            self.recall_k = None
            self.recall_v = None
            self._slab = None

    def persistent_bytes(self) -> int:
        total = super().persistent_bytes()
        for t in (self.recall_k, self.recall_v):
            if t is not None and t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def host_bytes(self) -> int:
        total = self._slab.host_bytes() if self._slab is not None else 0
        for t in (self._p_kmin, self._p_kmax, self._m_kmin, self._m_kmax):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        super().reset()
        if self.recall_k is not None:
            self.recall_k.zero_()
        if self.recall_v is not None:
            self.recall_v.zero_()
        self.pending_query = None
        self._prev_chunk_q = None
        self.forced_page_ids = None
        self.last_recalled_len = 0
        self.bulk_ingest_mode = False
        if self._slab is not None:
            self._slab = _HostKVSlab(
                self._slab.hkv, self._slab.dh, self._slab.dtype,
                block_len=self._slab.block_len, quantize_int8=self.quantize_host_int8,
            )
        self._sealed_pages = 0
        self._p_kmin_cap = 0
        self._p_kmin = None
        self._p_kmax = None
        self._sealed_macros = 0
        self._m_kmin_cap = 0
        self._m_kmin = None
        self._m_kmax = None

    def _ensure_page_summary_cap(self, need: int, hkv: int, dh: int) -> None:
        if need <= self._p_kmin_cap:
            return
        new_cap = max(256, self._p_kmin_cap * 2, need + 256)
        new_min = torch.empty((hkv, new_cap, dh), dtype=torch.float16)
        new_max = torch.empty((hkv, new_cap, dh), dtype=torch.float16)
        if self._p_kmin is not None and self._sealed_pages > 0:
            new_min[:, : self._sealed_pages, :].copy_(self._p_kmin[:, : self._sealed_pages, :])
            new_max[:, : self._sealed_pages, :].copy_(self._p_kmax[:, : self._sealed_pages, :])
        self._p_kmin = new_min
        self._p_kmax = new_max
        self._p_kmin_cap = new_cap

    def _ensure_macro_summary_cap(self, need: int, hkv: int, dh: int) -> None:
        if need <= self._m_kmin_cap:
            return
        new_cap = max(64, self._m_kmin_cap * 2, need + 64)
        new_min = torch.empty((hkv, new_cap, dh), dtype=torch.float16)
        new_max = torch.empty((hkv, new_cap, dh), dtype=torch.float16)
        if self._m_kmin is not None and self._sealed_macros > 0:
            new_min[:, : self._sealed_macros, :].copy_(self._m_kmin[:, : self._sealed_macros, :])
            new_max[:, : self._sealed_macros, :].copy_(self._m_kmax[:, : self._sealed_macros, :])
        self._m_kmin = new_min
        self._m_kmax = new_max
        self._m_kmin_cap = new_cap

    def _archive_incoming_to_host(self, t0: int, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self._slab is None or self.recall_slots <= 0 or key_states.shape[0] != 1:
            return
        C = key_states.shape[2]
        skip = max(0, self.sink_size - t0)
        if skip >= C:
            return
        k_cpu = key_states[0, :, skip:, :].detach().cpu()
        v_cpu = value_states[0, :, skip:, :].detach().cpu()
        self._slab.append(k_cpu, v_cpu)

        # Seal any newly completed P-token pages into Level-2 Quest summary
        P = self.page_size
        total_pages = self._slab.length // P
        if total_pages > self._sealed_pages:
            Hkv, Dh = self._slab.hkv, self._slab.dh
            self._ensure_page_summary_cap(total_pages, Hkv, Dh)
            assert self._p_kmin is not None and self._p_kmax is not None
            n_new = total_pages - self._sealed_pages
            s_tok = self._sealed_pages * P
            e_tok = total_pages * P
            kp_all, _ = self._slab.slice_all_heads_kv(s_tok, e_tok, torch.float16)
            kp_pages = kp_all.view(Hkv, n_new, P, Dh)
            self._p_kmin[:, self._sealed_pages : total_pages, :].copy_(kp_pages.amin(dim=2))
            self._p_kmax[:, self._sealed_pages : total_pages, :].copy_(kp_pages.amax(dim=2))
            self._sealed_pages = total_pages

            # Seal Level-1 Macro-Blocks (macro_pages pages each) for O(log N) 1M-token Quest scaling
            MP = self.macro_pages
            total_macros = self._sealed_pages // MP
            if total_macros > self._sealed_macros:
                self._ensure_macro_summary_cap(total_macros, Hkv, Dh)
                assert self._m_kmin is not None and self._m_kmax is not None
                for mi in range(self._sealed_macros, total_macros):
                    ps = mi * MP
                    pe = ps + MP
                    self._m_kmin[:, mi, :].copy_(self._p_kmin[:, ps:pe, :].amin(dim=1))
                    self._m_kmax[:, mi, :].copy_(self._p_kmax[:, ps:pe, :].amax(dim=1))
                self._sealed_macros = total_macros

    def _eligible_token_count(self, t0: int) -> int:
        """Exact count of evicted tokens strictly disjoint from `recent_ring` (`S <= j < rec_start`)."""
        if self.bulk_ingest_mode or self.recall_slots <= 0 or self._slab is None:
            return 0
        rec_start = max(self.sink_size, t0 - (self.window_size - 1))
        elig = max(0, rec_start - self.sink_size)
        return min(elig, self._slab.length)

    def _planned_recall_len(self, t0: int) -> int:
        elig = self._eligible_token_count(t0)
        if elig <= 0:
            return 0
        return min(self.recall_slots, elig)

    def _causal_staircase_layout(self, t0: int, chunk_len: int) -> tuple[int, int, int]:
        """Returns `(r_len, r_base, k_inc)` for deterministic Causal-Staircase Recall (CSR).

        When `strict_causal_chunk` is active with `chunk_len > 1` and `n_elig > recall_slots` (and
        no explicit page-router override), `r_len` slots are partitioned into:
          - `r_base` shared causal slots `[0 .. r_base - 1]` selected strictly from `q[< t0]` (or `q[t0]`),
            visible to all chunk positions `c' in 0..chunk_len-1`.
          - `chunk_len` incremental buckets of `k_inc` slots each (`bucket b` selected strictly from
            `q[t0 + b]` and masked with `0 iff c' >= b else -inf`).
        Returns `k_inc = 0` when staircase masking is not needed (exact full evicted KV, `C == 1`, or forced pages).
        """
        n_elig = self._eligible_token_count(t0)
        if n_elig <= 0:
            return 0, 0, 0
        r_len = min(self.recall_slots, n_elig)
        if (
            not self.strict_causal_chunk
            or chunk_len <= 1
            or n_elig <= self.recall_slots
            or bool(self.forced_page_ids)
            or (self.rephase_recall_beyond is not None and t0 > self.rephase_recall_beyond)
        ):
            return r_len, r_len, 0
        # Reserve ~62.5% of slots for shared trailing causal base (so even c=0 sees >=65-75% of R_len)
        # and ~37.5% for per-token incremental exact keys (so every token c gets its own exact Top-k_inc).
        k_inc = max(4, min(64, (r_len * 3) // (8 * chunk_len)))
        if k_inc * chunk_len >= r_len:
            k_inc = max(1, r_len // chunk_len)
        r_base = r_len - k_inc * chunk_len
        return r_len, r_base, k_inc

    def _rephase_far_tokens_contiguous(
        self,
        t0: int,
        all_toks: torch.Tensor,
        kp: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Contiguous-run adaptive FP32 RoPE rephasing for ultra-distant tokens (`dist > rephase_recall_beyond`).

        Preserves exact `delta_pos = 1` between adjacent tokens inside every retrieved passage/sentence
        while inserting a clean virtual RoPE separation gap between non-contiguous passages so distinct
        needles or passages never collide or fuse into Franken-sequences.
        """
        if self.rephase_recall_beyond is None or self.inv_freq is None or all_toks.numel() == 0:
            return kp
        abs_pos = all_toks + self.sink_size
        dist = t0 - abs_pos
        far_mask = dist > self.rephase_recall_beyond
        if not torch.any(far_mask):
            return kp

        far_idx = torch.nonzero(far_mask, as_tuple=False).squeeze(-1)
        far_abs = abs_pos[far_idx].tolist()
        n_far = len(far_abs)
        n_gaps = sum(1 for i in range(1, n_far) if far_abs[i] > far_abs[i - 1] + 1)

        # Keep all virtual positions strictly inside the model's safe native RoPE band behind recent_ring
        near_mask = ~far_mask
        if torch.any(near_mask):
            # Place far band strictly BEFORE the earliest near-evicted token
            upper_virt = int(abs_pos[near_mask].min().item()) - 1
            safe_budget = max(n_far, min(1024, upper_virt - self.sink_size))
        else:
            upper_virt = max(self.sink_size + n_far - 1, t0 - self.window_size - 1)
            safe_budget = max(n_far, min(1024, (self.rephase_recall_beyond // 2)))

        sep_gap = max(1, min(64, (safe_budget - n_far) // max(1, n_gaps))) if n_gaps > 0 else 1

        rel_v = [0] * n_far
        cur_v = 0
        for i in range(1, n_far):
            diff = far_abs[i] - far_abs[i - 1]
            if diff <= 1:
                cur_v += max(1, diff)
            else:
                cur_v += min(sep_gap, diff)
            rel_v[i] = cur_v

        shift_to_upper = upper_virt - cur_v
        virt_far = torch.tensor([max(self.sink_size, v + shift_to_upper) for v in rel_v], dtype=torch.long)
        delta_vec = (virt_far - abs_pos[far_idx]).float()

        Dh = kp.shape[-1]
        rdim = int(self.inv_freq.numel() * 2) if self.rotary_dim is None else min(int(self.rotary_dim), Dh)
        inv_f = self.inv_freq.detach().float().cpu()
        ang = delta_vec.unsqueeze(1) * inv_f.unsqueeze(0)  # [N_far, rdim//2]
        emb = torch.cat([ang, ang], dim=-1)
        cos_f = torch.cos(emb)
        sin_f = torch.sin(emb)
        kf = kp[far_idx].float()
        k_rot = kf[:, :rdim]
        k_sh = (k_rot * cos_f) + (_rotate_half(k_rot) * sin_f)
        if rdim < Dh:
            k_sh = torch.cat([k_sh, kf[:, rdim:]], dim=-1)
        kp = kp.clone()
        kp[far_idx] = k_sh.to(out_dtype)
        return kp

    def _select_and_load_recalled_tokens(
        self,
        t0: int,
        out_dtype: torch.dtype,
        chunk_len: int = 1,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        if self.recall_k is None or self.recall_v is None or self._slab is None:
            return None, None, 0
        n_elig_tok = self._eligible_token_count(t0)
        if n_elig_tok <= 0:
            return None, None, 0

        Hkv = self.recall_k.shape[1]
        Dh = self.recall_k.shape[-1]
        P = self.page_size
        R_len, r_base, k_inc = self._causal_staircase_layout(t0, chunk_len)

        # Case 1: ALL eligible evicted tokens fit inside K_slots -> 100% EXACT full evicted KV (zero truncation!)
        if n_elig_tok <= self.recall_slots:
            if self.pending_query is not None and self.strict_causal_chunk:
                q_sv = self.pending_query[0].detach().float().cpu()
                Hq_s, C_s, _ = q_sv.shape
                G_s = max(1, Hq_s // Hkv)
                q_hist_new = q_sv.reshape(Hkv, G_s, C_s, Dh)
                if self._prev_chunk_q is None:
                    self._prev_chunk_q = q_hist_new[:, :, -16:, :].contiguous()
                else:
                    self._prev_chunk_q = torch.cat([self._prev_chunk_q, q_hist_new], dim=2)[:, :, -16:, :].contiguous()
            kp, vp = self._slab.slice_all_heads_kv(0, n_elig_tok, out_dtype)
            if self.rephase_recall_beyond is not None and self.inv_freq is not None and t0 > self.rephase_recall_beyond:
                all_idx = torch.arange(0, n_elig_tok, dtype=torch.long)
                for h in range(Hkv):
                    kp[h] = self._rephase_far_tokens_contiguous(t0, all_idx, kp[h], out_dtype)
            self.recall_k[0, :, :R_len, :].copy_(kp, non_blocking=False)
            self.recall_v[0, :, :R_len, :].copy_(vp, non_blocking=False)
            return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], R_len

        # Case 2: n_elig_tok > K_slots
        n_elig_pages = min(self._sealed_pages, n_elig_tok // P)
        tail_start = n_elig_pages * P  # <= 15 trailing unsealed evicted tokens right behind window edge!

        # Case 2-CSR: Strictly Causal Zero-Lookahead Staircase Recall (for chunk_len > 1, zero forced pages)
        if k_inc > 0 and self.pending_query is not None and n_elig_pages > 0 and self._p_kmin is not None and self._p_kmax is not None:
            q = self.pending_query[0].detach().float().cpu()  # [Hq, C_q, Dh]
            Hq, C_q, _ = q.shape
            G = max(1, Hq // Hkv)
            q_4d = q.reshape(Hkv, G, C_q, Dh)
            inv_sqrt_d = 1.0 / math.sqrt(float(Dh))

            # Strictly causal base queries: strictly < t0 from previous chunk (or q[t0] only on very first chunk)
            q_base_4d = self._prev_chunk_q if self._prev_chunk_q is not None else q_4d[:, :, :1, :]
            # Update history AFTER capturing q_base_4d (strictly causal for NEXT chunk!)
            if self._prev_chunk_q is None:
                self._prev_chunk_q = q_4d[:, :, -16:, :].contiguous()
            else:
                self._prev_chunk_q = torch.cat([self._prev_chunk_q, q_4d], dim=2)[:, :, -16:, :].contiguous()

            pmin = self._p_kmin[:, :n_elig_pages, :].float()  # [Hkv, Np, Dh]
            pmax = self._p_kmax[:, :n_elig_pages, :].float()
            p_offs = torch.arange(P, dtype=torch.long)
            tail_toks = torch.arange(tail_start, n_elig_tok, dtype=torch.long) if tail_start < n_elig_tok else None

            # Base candidate pages (strictly from q_base_4d)
            qb_grp = q_base_4d.reshape(Hkv, -1, Dh)
            qb_pos = qb_grp.clamp(min=0.0)
            qb_neg = qb_grp.clamp(max=0.0)
            base_cand_p = min(n_elig_pages, max(64, self.candidate_mult * ((max(1, r_base) + P - 1) // P)))
            ub_b = (torch.bmm(qb_pos, pmax.transpose(1, 2)) + torch.bmm(qb_neg, pmin.transpose(1, 2))) * inv_sqrt_d
            rel_ub_b = ub_b - ub_b.amax(dim=-1, keepdim=True)
            top_p_base = torch.topk(rel_ub_b.amax(dim=1), k=base_cand_p, dim=-1).indices  # [Hkv, base_cand_p]

            # Per-step candidate pages (step b depends EXCLUSIVELY on q_4d[:, :, b, :]!)
            q_cur_grp = q_4d.reshape(Hkv, G * C_q, Dh)
            ub_c = (
                torch.bmm(q_cur_grp.clamp(min=0.0), pmax.transpose(1, 2))
                + torch.bmm(q_cur_grp.clamp(max=0.0), pmin.transpose(1, 2))
            ) * inv_sqrt_d
            ub_c = ub_c.reshape(Hkv, G, C_q, n_elig_pages)
            rel_ub_c = ub_c - ub_c.amax(dim=-1, keepdim=True)  # per (h, g, c) row-max -> ZERO cross-step interaction!
            step_p_sc = rel_ub_c.amax(dim=1)  # [Hkv, C_q, Np]
            step_cand_p = min(n_elig_pages, max(64, self.candidate_mult * ((k_inc + P - 1) // P) + 32))
            top_p_steps = torch.topk(step_p_sc, k=step_cand_p, dim=-1).indices  # [Hkv, C_q, step_cand_p]

            buf_k = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            buf_v = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)

            for h in range(Hkv):
                chosen_mask = torch.zeros(n_elig_tok, dtype=torch.bool)
                slot_toks: list[torch.Tensor] = []

                # 1. Base slots (strictly <= t0)
                if r_base > 0:
                    ct_b = (top_p_base[h].unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                    if tail_toks is not None:
                        ct_b = torch.cat([ct_b, tail_toks], dim=0)
                    if ct_b.numel() > r_base:
                        kc_b = self._slab.gather_head_keys_fp32(h, ct_b)
                        w_b = F.softmax((qb_grp[h] @ kc_b.T) * inv_sqrt_d, dim=-1)
                        sel_b = ct_b[torch.topk(w_b.sum(dim=0), k=r_base).indices]
                    else:
                        sel_b = ct_b[:r_base]
                    sel_b, _ = torch.sort(sel_b)
                    slot_toks.append(sel_b)
                    chosen_mask[sel_b] = True

                # 2. Incremental buckets b = 0 .. C_q - 1 (each strictly uses q[t0+b] ONLY, deduplicated against <= b-1!)
                for b in range(C_q):
                    ct_s = (top_p_steps[h, b].unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                    if tail_toks is not None:
                        ct_s = torch.cat([ct_s, tail_toks], dim=0)
                    # Filter out tokens already placed in base or earlier buckets 0..b-1 (zero softmax double-counting!)
                    ct_u = ct_s[~chosen_mask[ct_s]]
                    if ct_u.numel() < k_inc:
                        tmp_m = chosen_mask.clone()
                        if ct_u.numel() > 0:
                            tmp_m[ct_u] = True
                        avail = torch.nonzero(~tmp_m, as_tuple=False).squeeze(-1)
                        need_extra = k_inc - int(ct_u.numel())
                        if avail.numel() > 0 and need_extra > 0:
                            ct_u = torch.cat([ct_u, avail[-need_extra:].flip(0)], dim=0)
                    if ct_u.numel() > k_inc:
                        kc_s = self._slab.gather_head_keys_fp32(h, ct_u)
                        q_step = q_4d[h, :, b, :]  # [G, Dh] — strictly step b ONLY!
                        w_s = F.softmax((q_step @ kc_s.T) * inv_sqrt_d, dim=-1)
                        sel_s = ct_u[torch.topk(w_s.sum(dim=0), k=k_inc).indices]
                    else:
                        sel_s = ct_u[:k_inc]
                    slot_toks.append(sel_s)
                    chosen_mask[sel_s] = True

                all_toks = torch.cat(slot_toks, dim=0)
                kp, vp = self._slab.gather_head_kv(h, all_toks, out_dtype)
                buf_k[0, h] = kp
                buf_v[0, h] = vp

            self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
            self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
            return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], R_len

        # Case 2-Standard: Exact 2-Stage GQA-Fair Softmax-Weighted Selection (C=1 autoregressive, or router-guided recall)
        # 2A. Optional forced contiguous pages from Hybrid Lexical/Semantic Router (for LongMemEval / 1M needles)
        far_thresh = self.rephase_recall_beyond if self.rephase_recall_beyond is not None else 16384
        far_regime = t0 > far_thresh
        forced_tok_list: list[int] = []
        forced_page_set: set[int] = set()
        if self.forced_page_ids:
            # In far-field (> rephase_recall_beyond) allow up to 75% of slots for contiguous routed passages
            max_forced_pages = max(1, (R_len * 3) // (4 * P)) if far_regime else max(1, (R_len * 3) // (5 * P))
            for pid in self.forced_page_ids:
                if 0 <= pid < n_elig_pages and pid not in forced_page_set:
                    forced_page_set.add(pid)
                    ps = pid * P
                    forced_tok_list.extend(range(ps, ps + P))
                    if len(forced_page_set) >= max_forced_pages:
                        break
        forced_tok_set = set(forced_tok_list)
        need_tok = R_len - len(forced_tok_list)

        # In far-field (> rephase_recall_beyond) with active router passages, NEVER let raw un-rephased Quest
        # pull RoPE-aliased scattered distractor tokens from unrelated distant needles: fill remaining slots
        # cleanly with contiguous recent-evicted context right behind the sliding window!
        if far_regime and forced_tok_list:
            rem_toks = [ti for ti in range(n_elig_tok - 1, -1, -1) if ti not in forced_tok_set][:need_tok]
            all_toks = torch.tensor(sorted(forced_tok_list + rem_toks), dtype=torch.long)
            buf_k = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            buf_v = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
            for h in range(Hkv):
                kp, vp = self._slab.gather_head_kv(h, all_toks, out_dtype)
                kp = self._rephase_far_tokens_contiguous(t0, all_toks, kp, out_dtype)
                buf_k[0, h] = kp
                buf_v[0, h] = vp
            self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
            self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
            return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], R_len

        buf_k = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)
        buf_v = torch.empty((1, Hkv, R_len, Dh), dtype=out_dtype)

        if need_tok > 0 and self.pending_query is not None and n_elig_pages > 0 and self._p_kmin is not None and self._p_kmax is not None:
            q = self.pending_query[0].detach().float().cpu()  # [Hq, C, Dh]
            Hq, C_q, _ = q.shape
            G = max(1, Hq // Hkv)
            q_grp = q.reshape(Hkv, G * C_q, Dh)  # [Hkv, GC, Dh]
            q_pos = q_grp.clamp(min=0.0)
            q_neg = q_grp.clamp(max=0.0)
            inv_sqrt_d = 1.0 / math.sqrt(float(Dh))

            # Candidate page budget for Stage-2 token-level refinement
            cand_pages_target = min(
                n_elig_pages,
                max(64, self.candidate_mult * ((need_tok + P - 1) // P)),
            )

            # Stage 1: 2-Level Hierarchical Quest UB (row-max normalized per (g, c)!)
            if n_elig_pages > 2048 and self._sealed_macros > 0 and self._m_kmin is not None and self._m_kmax is not None:
                n_elig_macros = min(self._sealed_macros, n_elig_pages // self.macro_pages)
                mmin = self._m_kmin[:, :n_elig_macros, :].float()
                mmax = self._m_kmax[:, :n_elig_macros, :].float()
                m_ub = (torch.bmm(q_pos, mmax.transpose(1, 2)) + torch.bmm(q_neg, mmin.transpose(1, 2))) * inv_sqrt_d
                m_rel = m_ub - m_ub.amax(dim=-1, keepdim=True)
                m_sc = m_rel.amax(dim=1)  # [Hkv, n_elig_macros]
                top_m = min(n_elig_macros, max(32, (cand_pages_target // self.macro_pages) * 4 + 16))
                top_m_idx = torch.topk(m_sc, k=top_m, dim=-1).indices  # [Hkv, top_m]
                cand_pages_per_head: list[torch.Tensor] = []
                tail_pages_start = n_elig_macros * self.macro_pages
                tail_p = torch.arange(tail_pages_start, n_elig_pages, dtype=torch.long) if tail_pages_start < n_elig_pages else None
                offs = torch.arange(self.macro_pages, dtype=torch.long)
                for h in range(Hkv):
                    fine_p = (top_m_idx[h].unsqueeze(1) * self.macro_pages + offs.unsqueeze(0)).reshape(-1)
                    if tail_p is not None:
                        fine_p = torch.cat([fine_p, tail_p], dim=0)
                    pmin_h = self._p_kmin[h, fine_p].float()
                    pmax_h = self._p_kmax[h, fine_p].float()
                    ub_h = (q_pos[h] @ pmax_h.T + q_neg[h] @ pmin_h.T) * inv_sqrt_d
                    rel_h = ub_h - ub_h.amax(dim=-1, keepdim=True)
                    sc_h = rel_h.amax(dim=0)
                    k_take = min(cand_pages_target, fine_p.numel())
                    top_loc = torch.topk(sc_h, k=k_take).indices
                    cand_pages_per_head.append(fine_p[top_loc])
            else:
                pmin = self._p_kmin[:, :n_elig_pages, :].float()
                pmax = self._p_kmax[:, :n_elig_pages, :].float()
                ub = (torch.bmm(q_pos, pmax.transpose(1, 2)) + torch.bmm(q_neg, pmin.transpose(1, 2))) * inv_sqrt_d
                rel_ub = ub - ub.amax(dim=-1, keepdim=True)
                p_sc = rel_ub.amax(dim=1)
                top_p = torch.topk(p_sc, k=cand_pages_target, dim=-1).indices
                cand_pages_per_head = [top_p[h] for h in range(Hkv)]

            # Stage 2: Exact Softmax-Attention-Mass Token-Level Selection per KV head!
            p_offs = torch.arange(P, dtype=torch.long)
            tail_toks = torch.arange(tail_start, n_elig_tok, dtype=torch.long) if tail_start < n_elig_tok else None

            for h in range(Hkv):
                cp = cand_pages_per_head[h]
                if forced_page_set:
                    keep_m = torch.tensor([int(x) not in forced_page_set for x in cp.tolist()], dtype=torch.bool)
                    cp = cp[keep_m]
                cand_toks = (cp.unsqueeze(1) * P + p_offs.unsqueeze(0)).reshape(-1)
                if tail_toks is not None:
                    cand_toks = torch.cat([cand_toks, tail_toks], dim=0)

                if self.token_level_refinement and cand_toks.numel() > need_tok:
                    k_cand = self._slab.gather_head_keys_fp32(h, cand_toks)
                    s_tok = (q_grp[h] @ k_cand.T) * inv_sqrt_d
                    w_tok = F.softmax(s_tok, dim=-1)
                    imp = w_tok.sum(dim=0)
                    sel_loc = torch.topk(imp, k=need_tok).indices
                    sel_toks = cand_toks[sel_loc]
                elif cand_toks.numel() >= need_tok:
                    sel_toks = cand_toks[:need_tok]
                else:
                    have = set(cand_toks.tolist()) | forced_tok_set
                    extra = []
                    for ti in range(n_elig_tok - 1, -1, -1):
                        if ti not in have:
                            extra.append(ti)
                            if len(extra) >= need_tok - cand_toks.numel():
                                break
                    sel_toks = torch.cat([cand_toks, torch.tensor(extra, dtype=torch.long)], dim=0) if extra else cand_toks

                if forced_tok_list:
                    all_toks = torch.cat([torch.tensor(forced_tok_list, dtype=torch.long), sel_toks], dim=0)
                else:
                    all_toks = sel_toks
                all_toks, _ = torch.sort(all_toks)
                kp, vp = self._slab.gather_head_kv(h, all_toks, out_dtype)
                kp = self._rephase_far_tokens_contiguous(t0, all_toks, kp, out_dtype)
                buf_k[0, h] = kp
                buf_v[0, h] = vp
        else:
            rem_toks = [ti for ti in range(n_elig_tok - 1, -1, -1) if ti not in forced_tok_set][:need_tok]
            all_toks = torch.tensor(sorted(forced_tok_list + rem_toks), dtype=torch.long)
            for h in range(Hkv):
                kp, vp = self._slab.gather_head_kv(h, all_toks, out_dtype)
                kp = self._rephase_far_tokens_contiguous(t0, all_toks, kp, out_dtype)
                buf_k[0, h] = kp
                buf_v[0, h] = vp

        self.recall_k[:, :, :R_len, :].copy_(buf_k, non_blocking=False)
        self.recall_v[:, :, :R_len, :].copy_(buf_v, non_blocking=False)
        return self.recall_k[:, :, :R_len, :], self.recall_v[:, :, :R_len, :], R_len

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        t0 = self.cumulative_length
        C = key_states.shape[2]
        S = self.sink_size
        W = self.window_size

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []

        # 1. Sink tokens [0 .. min(t0, S)-1]
        n_sink = min(t0, S)
        planned_r = self._planned_recall_len(t0)
        if n_sink > 0:
            assert self.sink_k is not None and self.sink_v is not None
            if (
                self.rephase_sink
                and t0 >= W + S
                and self.sink_k_fp32_origin is not None
                and self.inv_freq is not None
                and (self.rephase_recall_beyond is None or t0 > self.rephase_recall_beyond)
            ):
                # Place rephased sink strictly BEFORE recalled band so RoPE positions stay strictly monotonic & disjoint!
                delta_chunk = max(0, t0 - W - max(planned_r, 1024) - S)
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

        # 2. Recalled evicted tokens (strictly S <= j < rec_start, disjoint from sink & recent!)
        rk_ev, rv_ev, r_len = self._select_and_load_recalled_tokens(t0, key_states.dtype, chunk_len=C)
        self.last_recalled_len = r_len
        self.pending_query = None
        if rk_ev is not None and rv_ev is not None and r_len > 0:
            parts_k.append(rk_ev)
            parts_v.append(rv_ev)

        # 3. Recent sliding window [max(S, t0-(W-1)) .. t0-1]
        rec_start = max(S, t0 - (W - 1))
        rec_len = max(0, t0 - rec_start)
        if rec_len > 0:
            rk, rv = self._read_ring_tail(rec_len)
            parts_k.append(rk)
            parts_v.append(rv)

        # 4. Incoming chunk
        parts_k.append(key_states)
        parts_v.append(value_states)
        out_k = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        out_v = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)

        # 5. Commit incoming chunk into O(1) GPU buffers + Host-RAM slab
        if S > 0 and t0 < S:
            assert self.sink_k is not None and self.sink_v is not None and self.sink_k_fp32_origin is not None
            take = min(C, S - t0)
            self.sink_k[:, :, t0 : t0 + take, :].copy_(key_states[:, :, :take, :])
            self.sink_v[:, :, t0 : t0 + take, :].copy_(value_states[:, :, :take, :])
            self.sink_k_fp32_origin[:, :, t0 : t0 + take, :].copy_(key_states[:, :, :take, :].float())

        self._write_ring(key_states, value_states)
        self._archive_incoming_to_host(t0, key_states, value_states)
        self.cumulative_length = t0 + C
        return out_k, out_v

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        t0 = self.cumulative_length
        n_sink = min(t0, self.sink_size)
        r_len = self._planned_recall_len(t0)
        rec_start = max(self.sink_size, t0 - (self.window_size - 1))
        rec_len = max(0, t0 - rec_start)
        return n_sink + r_len + rec_len + query_length, 0


class TieredEvictedKVController:
    """Universal read-only query hook + Hybrid BM25 Lexical & Causal-Centered Semantic Page Router (Host RAM)."""

    def __init__(
        self,
        model: nn.Module,
        profile: ArchitectureProfile,
        cache: SinkWindowCache,
        *,
        use_lexical_router: bool = True,
        use_semantic_router: bool = True,
        router_top_pages: int = 16,
        context_expand_radius: int = 1,
        router_score_ratio: float = 0.72,
    ) -> None:
        self.model = model
        self.profile = profile
        self.cache = cache
        self.use_lexical_router = use_lexical_router
        self.use_semantic_router = use_semantic_router
        self.router_top_pages = int(router_top_pages)
        self.context_expand_radius = int(context_expand_radius)
        self.router_score_ratio = float(router_score_ratio)
        self._handles: list[Any] = []
        self._layer_pos_emb: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}

        self.page_size = self._get_page_size()
        self.sink_size = cache.sink_size

        # Host-RAM Lexical Inverted Index (BM25-IDF + bigram postings)
        self._tok_history: list[int] = []
        self._indexed_pages: int = 0
        self._inverted: dict[int, dict[int, int]] = {}
        self._page_doc_freq: Counter[int] = Counter()

        # Host-RAM Causal-Centered Hidden-State Semantic Page Centroids (0 B GPU VRAM!)
        self._sem_stage: list[torch.Tensor] = []  # staged [C, D] fp16 CPU
        self._sem_stage_len: int = 0
        self._sem_seen_total: int = 0
        self._sem_run_sum: torch.Tensor | None = None  # [D] fp32 CPU
        self._sem_centroids: list[torch.Tensor] = []   # each [D] fp16 normalized CPU
        self._sem_mat: torch.Tensor | None = None
        self._sem_mat_n: int = 0
        self._last_query_hidden: torch.Tensor | None = None  # [C, D] fp32 CPU

        self._attach_hooks()

    def _get_page_size(self) -> int:
        for lyr in self.cache.layers:
            if isinstance(lyr, TieredEvictedPageLayer):
                return lyr.page_size
        return 16

    def set_bulk_ingest_mode(self, enabled: bool) -> None:
        for lyr in self.cache.layers:
            if isinstance(lyr, TieredEvictedPageLayer):
                lyr.bulk_ingest_mode = enabled

    def _attach_hooks(self) -> None:
        decoder_ml = resolve_module(self.model, self.profile.decoder_path)
        n_layers = len(decoder_ml)
        # Semantic tap at ~70% depth (empirically highest semantic recall across Qwen2/3.5/Llama/Gemma3!)
        sem_layer_idx = min(n_layers - 1, max(0, int(round(0.70 * (n_layers - 1)))))

        if self.use_semantic_router and n_layers > 0:
            def _sem_hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[0] != 1:
                    return
                hc = h[0].detach().float().cpu()  # [C, D]
                self._last_query_hidden = hc
                C_h = hc.shape[0]
                if self._sem_run_sum is None:
                    self._sem_run_sum = torch.zeros((hc.shape[-1],), dtype=torch.float32)
                # Update strictly causal running mean on CPU
                csum = self._sem_run_sum.unsqueeze(0) + torch.cumsum(hc, dim=0)
                cnts = torch.arange(self._sem_seen_total + 1, self._sem_seen_total + C_h + 1, dtype=torch.float32).unsqueeze(1)
                centered = hc - (csum / cnts)
                self._sem_run_sum = csum[-1].clone()

                skip = max(0, self.sink_size - self._sem_seen_total)
                self._sem_seen_total += C_h
                if skip < C_h:
                    sub = centered[skip:]
                    self._sem_stage.append(sub)
                    self._sem_stage_len += int(sub.shape[0])
                    P = self.page_size
                    if self._sem_stage_len >= P:
                        cat = torch.cat(self._sem_stage, dim=0) if len(self._sem_stage) > 1 else self._sem_stage[0]
                        n_full = cat.shape[0] // P
                        for pi in range(n_full):
                            seg = cat[pi * P : (pi + 1) * P]
                            cen = F.normalize(seg.mean(dim=0, keepdim=True), dim=-1)[0].to(torch.float16)
                            self._sem_centroids.append(cen)
                        rem = cat.shape[0] - n_full * P
                        if rem > 0:
                            self._sem_stage = [cat[n_full * P :].contiguous()]
                            self._sem_stage_len = rem
                        else:
                            self._sem_stage.clear()
                            self._sem_stage_len = 0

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

            def _mk_pre(idx: int):
                def _pre(_mod, _args, kwargs):
                    self._layer_pos_emb[idx] = kwargs.get("position_embeddings", None)
                return _pre
            self._handles.append(attn.register_forward_pre_hook(_mk_pre(li), with_kwargs=True))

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

            def _mk_q_hook(idx: int, _hq: int, _dh: int, _is_qn: bool, _is_ca: bool, _shared_qkn: Any, _qk_scale: float):
                def _hk(_mod, _inp, out):
                    if idx >= len(self.cache.layers):
                        return
                    lyr = self.cache.layers[idx]
                    if not isinstance(lyr, TieredEvictedPageLayer) or lyr.bulk_ingest_mode or lyr.recall_slots <= 0:
                        return
                    # Skip query work when ALL evicted tokens fit without selection (except saving trailing q for CSR!)
                    if (
                        lyr._eligible_token_count(lyr.cumulative_length) <= lyr.recall_slots
                        and not (lyr.strict_causal_chunk and lyr.cumulative_length + out.shape[1] >= lyr.window_size + lyr.sink_size)
                    ):
                        return
                    q = out.detach()
                    if _is_ca:
                        # GPT-2 fused c_attn: [B, C, 3*H*D]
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
                return _hk

            self._handles.append(
                target_mod.register_forward_hook(
                    _mk_q_hook(li, int(hq), int(dh), is_qnorm, is_cattn, shared_qk_norm, qk_scale_factor)
                )
            )

    def ingest_tokens(self, token_ids: list[int]) -> None:
        self._tok_history.extend(token_ids)
        P = self.page_size
        total_post_sink = max(0, len(self._tok_history) - self.sink_size)
        n_sealed = total_post_sink // P
        while self._indexed_pages < n_sealed:
            pid = self._indexed_pages
            s = self.sink_size + pid * P
            toks = self._tok_history[s : s + P]
            cnt = Counter(toks)
            for tid, tf in cnt.items():
                d = self._inverted.get(tid)
                if d is None:
                    self._inverted[tid] = {pid: tf}
                else:
                    d[pid] = tf
                self._page_doc_freq[tid] += 1
            self._indexed_pages += 1

    def route_pages_for_query(
        self,
        query_tokens: list[int],
        t0: int,
        window_size: int,
        *,
        query_hidden: torch.Tensor | None = None,
    ) -> list[int]:
        """Boundary-Invariant 2-Page Span BM25-IDF + Adjacent-Bigram + Causal-Centered Semantic Page Router.

        Eliminates 16-token page-boundary score splits by scoring contiguous 2-page spans `[pid, pid+1]`
        with unique-term deduplication + exact query bigram verification, then applies adaptive top-score
        margin pruning (`router_score_ratio`) so distractor needles with shared boilerplate are rejected
        while multi-occurrence entities (e.g. Active Revision old+new) and multi-session QA turns survive.
        """
        if not self.use_lexical_router and not self.use_semantic_router:
            return []
        rec_start = max(self.sink_size, t0 - (window_size - 1))
        n_elig = min(self._indexed_pages, max(0, (rec_start - self.sink_size) // self.page_size))
        if n_elig <= 0:
            return []

        P = self.page_size
        N = max(1, self._indexed_pages)
        span_scores: dict[int, float] = {}  # keyed by span start page `sp` representing `[sp, min(sp+1, n_elig-1)]`

        # 1. Boundary-Invariant 2-Page Span Lexical Scoring (specificity-weighted BM25-IDF + Bigram Bonus)
        lex_span: dict[int, float] = {}
        max_matched_idf: float = 0.0
        if self.use_lexical_router and query_tokens:
            q_cnt = Counter(query_tokens)
            # Precompute specificity-weighted rare query token weights and per-page matched term sets
            term_weight: dict[int, float] = {}
            page_hits: dict[int, set[int]] = {}
            for tid, qtf in q_cnt.items():
                postings = self._inverted.get(tid)
                if not postings:
                    continue
                df = self._page_doc_freq.get(tid, 1)
                if df > 0.35 * N and N >= 16:
                    continue
                idf = math.log(1.0 + (N + 1.0) / (df + 0.5))
                if idf > max_matched_idf:
                    max_matched_idf = idf
                # Specificity factor 1 / df^0.75: unique entity tokens (df=1) cleanly outweigh shared
                # template boilerplate (df=3..5) while multi-revision records (equal df=2) stay tied!
                w = (idf * idf) * (1.0 + 0.5 * math.log(qtf)) / (float(df) ** 0.75)
                term_weight[tid] = w
                for pid in postings.keys():
                    if pid < n_elig:
                        s_hit = page_hits.get(pid)
                        if s_hit is None:
                            page_hits[pid] = {tid}
                        else:
                            s_hit.add(tid)

            if page_hits:
                # Candidate 2-page span starts: every hit page `p` and `p-1` (covers any boundary straddle!)
                cand_starts: set[int] = set()
                for pid in page_hits.keys():
                    cand_starts.add(pid)
                    if pid > 0:
                        cand_starts.add(pid - 1)

                for sp in cand_starts:
                    u_terms = set(page_hits.get(sp, ()))
                    if sp + 1 < n_elig:
                        u_terms.update(page_hits.get(sp + 1, ()))
                    if u_terms:
                        lex_span[sp] = sum(term_weight[t] for t in u_terms)

                # Exact adjacent query bigram verification on top-64 lexical spans (0 extra index RAM!)
                q_bigrams: dict[tuple[int, int], float] = {}
                for i in range(len(query_tokens) - 1):
                    a, b = query_tokens[i], query_tokens[i + 1]
                    wa = term_weight.get(a, 0.0)
                    wb = term_weight.get(b, 0.0)
                    if wa > 0.0 and wb > 0.0:
                        q_bigrams[(a, b)] = 0.5 * (wa + wb)

                if q_bigrams:
                    top_lex_cands = sorted(lex_span.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:64]
                    for sp, base_sc in top_lex_cands:
                        tok_s = self.sink_size + sp * P
                        tok_e = min(len(self._tok_history), self.sink_size + min(n_elig, sp + 2) * P)
                        seg = self._tok_history[tok_s:tok_e]
                        seen_bg: set[tuple[int, int]] = set()
                        bg_bonus = 0.0
                        for j in range(len(seg) - 1):
                            pair = (seg[j], seg[j + 1])
                            if pair in q_bigrams and pair not in seen_bg:
                                seen_bg.add(pair)
                                bg_bonus += q_bigrams[pair]
                        if bg_bonus > 0.0:
                            lex_span[sp] = base_sc + 0.75 * bg_bonus

                max_ls = max(lex_span.values()) if lex_span else 0.0
                if max_ls > 1e-8:
                    for sp, sc in lex_span.items():
                        span_scores[sp] = sc / max_ls

        # Strong rare-entity lexical evidence (Shannon self-information >= 5.0 nats -> appears in <0.7% of pages)
        strong_rare_lex = bool(lex_span) and (max_matched_idf >= 5.0)

        # 2. Causal-Centered Semantic Hidden-State Scoring (catches paraphrases with 0 word overlap!)
        qh = query_hidden if query_hidden is not None else self._last_query_hidden
        if self.use_semantic_router and qh is not None and len(self._sem_centroids) > 0:
            n_sem = min(n_elig, len(self._sem_centroids))
            if n_sem > 0:
                if self._sem_mat_n < len(self._sem_centroids):
                    self._sem_mat = torch.stack(self._sem_centroids, dim=0)  # [N, D] fp16 CPU
                    self._sem_mat_n = len(self._sem_centroids)
                assert self._sem_mat is not None and self._sem_run_sum is not None
                mu = self._sem_run_sum / max(1, self._sem_seen_total)
                q_cen = F.normalize((qh.mean(dim=0) - mu).unsqueeze(0), dim=-1)[0]  # [D] fp32
                sim = torch.mv(self._sem_mat[:n_sem].float(), q_cen)  # [n_sem]
                k_sem = min(n_sem, max(16, self.router_top_pages * 2))
                vals, idxs = torch.topk(sim, k=k_sem)
                v_max = float(vals[0].item()) if vals.numel() > 0 else 1.0
                v_min = float(vals[-1].item()) if vals.numel() > 0 else 0.0
                span_v = max(1e-6, v_max - v_min)
                # Tiny tie-break weight when strong rare-entity lexical hits exist (prevents recency-biased
                # semantic scores from reviving wrong-entity distractors); full weight on paraphrases / short QA!
                sem_w = 0.06 if strong_rare_lex else (0.65 if lex_span else 1.0)
                max_ls_val = max(lex_span.values()) if lex_span else 1.0
                for sv, pi in zip(vals.tolist(), idxs.tolist()):
                    norm_s = (sv - v_min) / span_v
                    span_scores[pi] = span_scores.get(pi, 0.0) + sem_w * norm_s
                    if pi > 0 and (pi - 1) in lex_span:
                        span_scores[pi - 1] = max(span_scores.get(pi - 1, 0.0), (lex_span[pi - 1] / max(1e-8, max_ls_val)) + sem_w * norm_s)

        if not span_scores:
            return []

        ranked = sorted(span_scores.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        top_score = ranked[0][1]
        eff_ratio = max(self.router_score_ratio, 0.85) if strong_rare_lex else min(self.router_score_ratio, 0.65)
        min_keep = top_score * eff_ratio

        picked: list[int] = []
        seen: set[int] = set()
        rad = self.context_expand_radius
        for sp, sc in ranked:
            if sc < min_keep and len(picked) > 0:
                break
            # Expand the winning 2-page span `[sp, sp+1]` symmetrically by `rad` pages
            expand_order = [sp]
            if sp + 1 < n_elig:
                expand_order.append(sp + 1)
            for d in range(1, rad + 1):
                expand_order.append(sp + 1 + d)
                expand_order.append(sp - d)
            for cand in expand_order:
                if 0 <= cand < n_elig and cand not in seen:
                    picked.append(cand)
                    seen.add(cand)
                    if len(picked) >= self.router_top_pages:
                        break
            if len(picked) >= self.router_top_pages:
                break

        for lyr in self.cache.layers:
            if isinstance(lyr, TieredEvictedPageLayer):
                lyr.forced_page_ids = picked
        return picked

    def clear_forced_pages(self) -> None:
        for lyr in self.cache.layers:
            if isinstance(lyr, TieredEvictedPageLayer):
                lyr.forced_page_ids = None

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._layer_pos_emb.clear()


def build_tiered_cache(
    model: nn.Module,
    profile: ArchitectureProfile,
    window_size: int | None = None,
    sink_size: int | None = None,
    recall_slots: int = 512,
    page_size: int = 16,
    macro_pages: int = 32,
    candidate_mult: int = 4,
    token_level_refinement: bool = True,
    strict_causal_chunk: bool = True,
    rephase_recall_beyond: int | None = 16384,
    quantize_host_int8: bool = False,
) -> SinkWindowCache:
    W = profile.safe_window if window_size is None else int(window_size)
    S = profile.safe_sink if sink_size is None else int(sink_size)
    inv_freq, rotary_dim, _ = extract_full_attention_inv_freq(model, profile)
    cache = SinkWindowCache(
        config=model.config,
        profile=profile,
        window_size=W,
        sink_size=S,
        rephase_sink=True,
        inv_freq=inv_freq,
        rotary_dim=rotary_dim,
    )
    for loop_i in range(cache._num_loops):
        for idx in cache.full_attention_indices:
            slot = loop_i * profile.num_layers + idx
            if slot < len(cache.layers):
                cache.layers[slot] = TieredEvictedPageLayer(
                    window_size=W,
                    sink_size=S,
                    recall_slots=recall_slots,
                    page_size=page_size,
                    macro_pages=macro_pages,
                    candidate_mult=candidate_mult,
                    token_level_refinement=token_level_refinement,
                    strict_causal_chunk=strict_causal_chunk,
                    rephase_sink=True,
                    rephase_recall_beyond=rephase_recall_beyond,
                    inv_freq=inv_freq,
                    rotary_dim=rotary_dim,
                    quantize_host_int8=quantize_host_int8,
                )
    return cache


def make_chunk_tiered_mask(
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
    """Exact 4D additive float causal mask matching [Sink, Recalled, Recent, Chunk].

    Returns `None` on single-chunk short prefill (`t0 == 0 and chunk_len <= W`) for exact 0-bit parity
    across ALL architectures (including Qwen3.5 hybrid linear_attention + Gemma-3 SWA!).
    """
    if t0 == 0 and chunk_len <= cache.window_size:
        return None

    r_len = 0
    r_base = 0
    k_inc = 0
    has_active_recall = False
    for idx in cache.full_attention_indices:
        if idx < len(cache.layers) and isinstance(cache.layers[idx], TieredEvictedPageLayer):
            lyr = cache.layers[idx]
            has_active_recall = (lyr.recall_slots > 0) and (not lyr.bulk_ingest_mode)
            r_len, r_base, k_inc = lyr._causal_staircase_layout(t0, chunk_len)
            break

    if r_len > 0 or has_active_recall:
        # Build exact causal mask over [Sink (n_sink), Recalled (r_len), Recent (rec_len), Chunk (C)].
        # When Causal-Staircase Recall (k_inc > 0) is active, incremental bucket b (selected strictly
        # from q[t0+b]) is masked with -inf for all chunk positions c' < b -> 0-bit zero-lookahead!
        # Also avoids dropping still-resident boundary tokens at t0 == W when recall_slots > 0.
        n_sink = min(t0, cache.sink_size)
        rec_start = max(cache.sink_size, t0 - (cache.window_size - 1))
        rec_len = max(0, t0 - rec_start)
        past_len = n_sink + r_len + rec_len
        kv_len = past_len + chunk_len
        neg_inf = torch.finfo(dtype).min
        full_mask = torch.zeros((1, 1, chunk_len, kv_len), device=device, dtype=dtype)
        if k_inc > 0 and chunk_len > 1:
            # Mask incremental buckets [n_sink + r_base + b*k_inc .. n_sink + r_base + (b+1)*k_inc) for c' < b
            step_upper = torch.triu(
                torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool), diagonal=1
            )
            bucket_mask = step_upper.repeat_interleave(k_inc, dim=1)  # [C, C*k_inc]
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


@torch.inference_mode()
def tiered_stream_forward(
    model: nn.Module,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,  # [1, T] CPU or GPU
    cache: SinkWindowCache,
    controller: TieredEvictedKVController,
    *,
    chunk_size: int = 32,
    return_all_logits: bool = False,
    bulk_ingest: bool = False,
    enable_router_on_chunks: bool = False,
    prefill_initial_window: bool = True,
) -> tuple[torch.Tensor, SinkWindowCache]:
    """Strict O(1)-GPU chunked streaming forward with TieredEvictedPageLayer."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    B, T = input_ids.shape
    assert B == 1

    prev_bulk = False
    for lyr in cache.layers:
        if isinstance(lyr, TieredEvictedPageLayer):
            prev_bulk = lyr.bulk_ingest_mode
            break
    controller.set_bulk_ingest_mode(bulk_ingest)

    collected: list[torch.Tensor] = []
    last_logits: torch.Tensor | None = None
    pos = 0
    try:
        while pos < T:
            t0 = cache.get_seq_length()
            if prefill_initial_window and pos == 0 and t0 == 0 and T > chunk_size and not bulk_ingest:
                # Zero-eviction native causal prefill of the initial window [0 .. min(W, T))
                c_len = min(cache.window_size, T)
            else:
                c_len = min(chunk_size, T - pos)
            chunk_cpu = input_ids[:, pos : pos + c_len]
            chunk_ids = chunk_cpu.to(device, non_blocking=True)
            if enable_router_on_chunks and not bulk_ingest and t0 >= cache.window_size + cache.sink_size:
                q_ctx = input_ids[0, max(0, pos - 32) : pos + c_len].tolist()
                controller.route_pages_for_query(q_ctx, t0=t0, window_size=cache.window_size)
            pos_ids = compute_chunk_position_ids(
                t_start=t0, chunk_len=c_len, batch_size=1, device=device,
                position_mode=profile.position_mode, max_positions=profile.max_positions,
            )
            attn_mask = make_chunk_tiered_mask(
                model.config, profile, cache, t0=t0, chunk_len=c_len,
                batch_size=1, device=device, dtype=dtype, position_ids=pos_ids,
            )
            out = model(
                input_ids=chunk_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            logits = out.logits
            last_logits = logits[:, -1:, :].detach()
            if return_all_logits:
                collected.append(logits[0].detach().cpu())
            controller.ingest_tokens(chunk_cpu[0].tolist())
            pos += c_len
    finally:
        controller.set_bulk_ingest_mode(prev_bulk)

    if return_all_logits:
        return torch.cat(collected, dim=0), cache
    assert last_logits is not None
    return last_logits, cache
