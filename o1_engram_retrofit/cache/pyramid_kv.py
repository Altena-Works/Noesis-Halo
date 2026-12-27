"""Strict-O(1) Total-Memory Host KV Pyramid (`HostPyramidKV`: R / M / L / D Tiers).

Implements SPEC-O1-TOTAL-V2 §4 with ALL Carbon pre-implementation audit fixes:
  - Fixed pre-allocated Host RAM layout across `L_g` Global layers and `N_tot = N_R + N_M + N_L + N_D` blocks
    of `P = 16` slots each (`0 B` Host growth from 0 to 1B+ tokens; `0 B` disk spill).
  - CRITICAL-1: Eviction-boundary-only commit (`stage_r[16] -> Tier-R -> stage_m[4] -> Tier-M -> stage_l[4] -> Tier-L`
    plus `Tier-D` verbatim pinning), eliminating Layer-0 vs Layer-70% causality conflict and `recent_ring` overlap.
    Chunk-size invariant (`C = 1, 4, 16, 32, 128` yield bit-identical pyramid state on identical evicted inputs).
  - §4.4 Phase-Aligned RoPE Coarsening: FP32 relative rotation `R(p_c - p_i) k_i` before multiplicity-weighted
    averaging (exact identity on NoPE layers like Muse-Glimmer 1.5 30B; preserves scaling on Gemma-3 & partial RoPE
    on Qwen3.5).
  - CRITICAL-5: Per-slot logical `slot_pos`, `slot_mult`, `slot_log_m`, `block_span` stored in fixed arrays.
  - CRITICAL-6: Direct `(d_blk, block_gen[d_blk])` registration, continuation-pair co-pinning for page-straddling
    needles, O(1) anchor re-registration on R->M->L promotion, and Tier-D vs Tier-R overlap deduplication.
  - MAJOR-1: Tracks `block_log_m_max[N_tot]` for Stage-1 Quest UB and per-slot `slot_log_m` for Stage-2 softmax.
  - MAJOR-2: Excess-norm salience `max(0, norm/mean - 1)` + specificity hierarchy for Tier-D priority.
  - MAJOR-4: Back-updates `_sem_ctx[b_prev]` when logically contiguous `b_next` arrives (`gamma_next = 0.15` live!).
  - MAJOR-6: `float64` running sums and `int64` token counters (zero precision stall past 16.7M tokens).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from o1_engram_retrofit.cache.bounded_dict import (
    DICT_ANCHOR,
    DICT_CODE,
    DICT_DECISION,
    DICT_DIRECTIVE,
    DICT_ELASTIC,
    DICT_ENTITY,
    DICT_SPEAKER,
    N_TYPED_CLASSES,
    STATE_ACTIVE,
    STATE_EMPTY,
    STATE_REVOKED,
    STATE_SUPERSEDED,
    BoundedIdentifierDict,
    compute_tier_d_floors,
    extract_attribute_stems,
    extract_code_artifacts,
    extract_content_stems,
    extract_decision_specs,
    extract_directives,
    extract_identifiers_with_spec,
    extract_speaker_turns,
    has_revision_marker,
    hash_str_key,
    hash_tok_key,
    is_question_text,
)
from o1_engram_retrofit.cache.episode_gist import EpisodeGistBank, NeuralTopicGistEncoder
from o1_engram_retrofit.native.rust_ops import ward_merge_1d_native
from o1_engram_retrofit.cache.positions import _rotate_half

TIER_R: int = 0
TIER_M: int = 1
TIER_L: int = 2
TIER_D: int = 3

# Structural session/section header detector (general multi-session/document boundary, zero benchmark templates)
_STRUCT_HEADER_RE = re.compile(
    r"(?:\[(?:Session|Conversation|Date|Meeting|Topic|Chapter|Section)\b|^#{1,4}\s)",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class StrictO1PyramidConfig:
    """Configuration for Strict Total-O(1) Memory Architecture (`Noesis-Halo v2 / Gate 5`)."""

    # Tier-0 GPU working window
    window_size: int = 1024
    sink_size: int = 4
    system_prefix_slots: int = 0    # Optional bounded O(1) system-prefix pin (<=128; 0 = 0-bit default sink_size)
    recall_slots: int = 512
    # Tier-1 Host R/M/L/D pyramid (strictly pre-allocated O(1); iso-memory N_tot=2048)
    page_size: int = 16
    n_recent_blocks: int = 384      # Tier-R: 6,144 raw tokens (1x)
    n_mid_blocks: int = 512         # Tier-M: 32,768 covered tokens (4x)
    n_long_blocks: int = 768        # Tier-L: 196,608+ covered tokens (16x)
    n_dict_blocks: int = 384        # Tier-D: 6,144 verbatim pinned slots (1x)
    mid_anchors: int = 6            # A_M verbatim slots per M-block
    long_anchors: int = 4           # A_L verbatim slots per L-macro
    # Tier-2 Bounded Identifier Dictionary (0 B disk spill)
    dict_max_keys: int = 16384
    dict_max_postings: int = 16
    pin_salience_thresh: float = 2.10
    enable_victim_cache_rescue: bool = True
    victim_rescue_sal_thresh: float = 1.45
    disk_spill_enabled: bool = False  # Hard-enforced False
    # Tier-2.5 Compact Episode / Topic-Direction Gist Bank (strictly O(1), 0 B disk spill)
    n_episodes: int = 256
    enable_episode_gist: bool = True
    episode_max_pages: int = 12
    episode_shift_cos: float = 0.30
    # Tier-3 TBCR Controller (calibrated per Carbon CRITICAL-3)
    gamma_prev: float = 0.25
    gamma_next: float = 0.15
    alpha_soft_id: float = 0.18
    beta_superseded: float = 0.35
    tau_rel: float = 0.18
    tau_swap: float = -0.15
    tau_alt: float = 0.35
    tau_peak_delta5: float = 0.18
    tau_peak_conf: float = 0.45
    k_blk_peaked: int = 8
    k_blk_flat: int = 32
    eta_time_flat: float = 0.35
    # Multiplicity & RoPE & Scratch Mask
    enable_log_mult_bias: bool = True
    enable_phase_aligned_coarsening: bool = True
    rephase_recall_beyond: int | None = 16384
    candidate_mult: int = 4
    strict_causal_chunk: bool = True
    max_chunk_len: int = 128

    @property
    def effective_sink_size(self) -> int:
        return max(int(self.sink_size), min(128, max(0, int(self.system_prefix_slots))))

    @property
    def n_tot(self) -> int:
        return self.n_recent_blocks + self.n_mid_blocks + self.n_long_blocks + self.n_dict_blocks

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def lite(cls, **overrides: Any) -> "StrictO1PyramidConfig":
        base = dict(
            n_recent_blocks=128,
            n_mid_blocks=256,
            n_long_blocks=512,
            n_dict_blocks=128,
        )
        base.update(overrides)
        return cls(**base)


def _quantize_int8_sym(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token INT8 quantization along last dim: returns `(q_int8, scale_fp16)`."""
    sc = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(x_fp32 / sc).clamp(-127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def _quantize_int8_per_channel(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """KIVI-style per-channel-within-block symmetric INT8 along dim=-2 (P): immune to Key channel outliers!"""
    sc = x_fp32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(x_fp32 / sc).clamp(-127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def _quantize_int8_per_channel_asym(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carbon CRITICAL-1 Zero-Cancellation Asymmetric per-channel INT8 along dim=-2 (P).

    Stores independent FP16 center `zp` and independent FP16 scale `sc` so large DC-biased Key
    channels suffer ZERO FP16 catastrophic cancellation while eliminating separate `p_kmin/p_kmax` tensors!
    """
    x_min = x_fp32.amin(dim=-2, keepdim=True)
    x_max = x_fp32.amax(dim=-2, keepdim=True)
    zp = (0.5 * (x_min + x_max)).to(torch.float16)
    zp_f = zp.float()
    half_rng = torch.maximum((x_max - zp_f).abs(), (x_min - zp_f).abs()).clamp(min=1e-6)
    sc = (half_rng / 127.0).to(torch.float16)
    sc_f = sc.float().clamp(min=1e-7)
    q = torch.round((x_fp32 - zp_f) / sc_f).clamp(-127, 127).to(torch.int8)
    return q, sc, zp


def _quantize_int8_per_tok_asym(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-Cancellation Asymmetric per-token INT8 along dim=-1 (Dh) for Values."""
    x_min = x_fp32.amin(dim=-1, keepdim=True)
    x_max = x_fp32.amax(dim=-1, keepdim=True)
    zp = (0.5 * (x_min + x_max)).to(torch.float16)
    zp_f = zp.float()
    half_rng = torch.maximum((x_max - zp_f).abs(), (x_min - zp_f).abs()).clamp(min=1e-6)
    sc = (half_rng / 127.0).to(torch.float16)
    sc_f = sc.float().clamp(min=1e-7)
    q = torch.round((x_fp32 - zp_f) / sc_f).clamp(-127, 127).to(torch.int8)
    return q, sc, zp


def _rotate_keys_batch_fp32(
    k_fp32: torch.Tensor,          # [..., N, Dh] fp32 CPU
    delta_pos: torch.Tensor,       # [N] fp32 CPU
    inv_freq: torch.Tensor | None, # [rdim // 2] fp32 CPU
    rotary_dim: int | None,
) -> torch.Tensor:
    """Exact FP32 relative RoPE rotation by per-slot `delta_pos` (`NoPE` -> identity)."""
    if inv_freq is None or k_fp32.shape[-2] == 0:
        return k_fp32
    if not torch.any(delta_pos != 0.0):
        return k_fp32
    Dh = k_fp32.shape[-1]
    rdim = int(inv_freq.numel() * 2) if rotary_dim is None else min(int(rotary_dim), Dh)
    ang = delta_pos.unsqueeze(-1) * inv_freq.unsqueeze(0)  # [N, rdim//2]
    emb = torch.cat([ang, ang], dim=-1)  # [N, rdim]
    cos_f = torch.cos(emb)
    sin_f = torch.sin(emb)
    while cos_f.ndim < k_fp32.ndim:
        cos_f = cos_f.unsqueeze(0)
        sin_f = sin_f.unsqueeze(0)
    k_rot = k_fp32[..., :rdim]
    k_sh = (k_rot * cos_f) + (_rotate_half(k_rot) * sin_f)
    if rdim < Dh:
        return torch.cat([k_sh, k_fp32[..., rdim:]], dim=-1)
    return k_sh


class HostPyramidKV:
    """Unified Strict-O(1) Host-RAM KV Pyramid (`R / M / L / D`) + Fixed Quest & Semantic Centroids.

    All buffers are pre-allocated ONCE at construction (or first lazy init with exact `(Hkv, Dh, D)`)
    and updated strictly in-place thereafter -> EXACT `0 bytes` Host RAM growth for `T -> infinity`.
    """

    def __init__(
        self,
        cfg: StrictO1PyramidConfig,
        *,
        num_global_layers: int,
        hkv: int,
        dh: int,
        hidden_size: int,
        inv_freq: torch.Tensor | None = None,
        rotary_dim: int | None = None,
        tokenizer: Any | None = None,
        gist_encoder: NeuralTopicGistEncoder | None = None,
    ) -> None:
        if cfg.disk_spill_enabled:
            raise ValueError("HostPyramidKV strictly forbids disk_spill_enabled=True.")
        self.cfg = cfg
        self.L_g = int(num_global_layers)
        self.hkv = int(hkv)
        self.dh = int(dh)
        self.hidden_size = int(hidden_size)
        self.P = int(cfg.page_size)
        self.tokenizer = tokenizer

        self.inv_freq_cpu: torch.Tensor | None = (
            None if inv_freq is None else inv_freq.detach().float().cpu().contiguous()
        )
        self.rotary_dim: int | None = (
            int(self.inv_freq_cpu.numel() * 2)
            if (self.inv_freq_cpu is not None and rotary_dim is None)
            else rotary_dim
        )

        # Tier index ranges in unified block space `[0, N_tot)`
        self.n_r = int(cfg.n_recent_blocks)
        self.n_m = int(cfg.n_mid_blocks)
        self.n_l = int(cfg.n_long_blocks)
        self.n_d = int(cfg.n_dict_blocks)
        self.n_tot = self.n_r + self.n_m + self.n_l + self.n_d

        self.r_off = 0
        self.m_off = self.n_r
        self.l_off = self.n_r + self.n_m
        self.d_off = self.n_r + self.n_m + self.n_l

        # --- Fixed O(1) Host Asymmetric INT8 KV Store [L_g, Hkv, N_tot, P, Dh] ---
        # Carbon CRITICAL-1: K per-channel-within-block (k_zp, k_s) ALSO serves as exact Quest envelope
        # (`[k_zp - 127*k_s, k_zp + 127*k_s]`), saving ~12.7 MiB Host RAM vs storing p_kmin/p_kmax separately!
        self.k_q = torch.zeros((self.L_g, self.hkv, self.n_tot, self.P, self.dh), dtype=torch.int8)
        self.v_q = torch.zeros((self.L_g, self.hkv, self.n_tot, self.P, self.dh), dtype=torch.int8)
        self.k_s = torch.ones((self.L_g, self.hkv, self.n_tot, 1, self.dh), dtype=torch.float16)
        self.k_zp = torch.zeros((self.L_g, self.hkv, self.n_tot, 1, self.dh), dtype=torch.float16)
        self.v_s = torch.ones((self.L_g, self.hkv, self.n_tot, self.P, 1), dtype=torch.float16)
        self.v_zp = torch.zeros((self.L_g, self.hkv, self.n_tot, self.P, 1), dtype=torch.float16)

        # --- Fixed O(1) Semantic Centroids [N_tot, D] (sem_iso: per-vec INT8, sem_ctx: fp16) ---
        self.sem_iso_q = torch.zeros((self.n_tot, self.hidden_size), dtype=torch.int8)
        self.sem_iso_s = torch.ones((self.n_tot, 1), dtype=torch.float16)
        self.sem_ctx = torch.zeros((self.n_tot, self.hidden_size), dtype=torch.float16)

        # --- Fixed O(1) Block & Slot Metadata (NumPy -> zero PyTorch uint32 crashes!) ---
        self.block_valid = np.zeros((self.n_tot,), dtype=np.bool_)
        self.block_tier = np.empty((self.n_tot,), dtype=np.uint8)
        self.block_tier[self.r_off : self.m_off] = TIER_R
        self.block_tier[self.m_off : self.l_off] = TIER_M
        self.block_tier[self.l_off : self.d_off] = TIER_L
        self.block_tier[self.d_off : self.n_tot] = TIER_D

        self.block_gen = np.ones((self.n_tot,), dtype=np.uint32)
        self.block_state = np.full((self.n_tot,), STATE_EMPTY, dtype=np.uint8)
        self.block_sal = np.zeros((self.n_tot,), dtype=np.float32)
        self.block_redundancy = np.zeros((self.n_tot,), dtype=np.float32)
        self.block_hits = np.zeros((self.n_tot,), dtype=np.uint32)
        self.block_orig_page = np.full((self.n_tot,), -1, dtype=np.int64)  # first logical page id
        self.block_orig_page_end = np.full((self.n_tot,), -1, dtype=np.int64)  # inclusive last logical page id
        self.block_header_page = np.full((self.n_tot,), -1, dtype=np.int64)  # enclosing session/section header page id
        # Layer A: Per-Block Inherited Context Headers (~16 KB fixed, 0 B dynamic growth!)
        self.block_speaker_id = np.full((self.n_tot,), -1, dtype=np.int16)
        self.block_scope_id = np.full((self.n_tot,), -1, dtype=np.int16)
        self.block_anchor_id = np.full((self.n_tot,), -1, dtype=np.int16)
        self.block_dict_mask = np.zeros((self.n_tot,), dtype=np.uint8)
        self.block_primary_class = np.full((self.n_tot,), DICT_ELASTIC, dtype=np.uint8)
        self.tier_d_floors: tuple[int, ...] = compute_tier_d_floors(self.n_d)
        self.block_span = np.full((self.n_tot, 2), -1, dtype=np.int64)     # [start_pos, end_pos_inclusive]
        self.block_log_m_max = np.zeros((self.n_tot,), dtype=np.float32)
        self.block_prev_blk = np.full((self.n_tot,), -1, dtype=np.int32)
        self.block_prev_gen = np.zeros((self.n_tot,), dtype=np.uint32)

        self.slot_pos = np.full((self.n_tot, self.P), -1, dtype=np.int64)
        self.slot_mult = np.ones((self.n_tot, self.P), dtype=np.int16)
        self.slot_log_m = np.zeros((self.n_tot, self.P), dtype=np.float32)
        self.slot_sal = np.zeros((self.n_tot, self.P), dtype=np.float32)
        self.slot_tok = np.full((self.n_tot, self.P), -1, dtype=np.int32)

        # --- Fixed O(1) Chunk-Invariant Staging Buffers (Carbon CRITICAL-1 & MAJOR-5) ---
        # Stage R: accumulates 0..P-1 newly evicted raw tokens before sealing a Tier-R page
        self.stage_r_len: int = 0
        self.stage_r_k = torch.zeros((self.L_g, self.hkv, self.P, self.dh), dtype=torch.float32)
        self.stage_r_v = torch.zeros((self.L_g, self.hkv, self.P, self.dh), dtype=torch.float32)
        self.stage_r_h = torch.zeros((self.P, self.hidden_size), dtype=torch.float32)
        self.stage_r_hnorm = np.zeros((self.P,), dtype=np.float32)
        self.stage_r_knorm = np.zeros((self.P,), dtype=np.float32)
        self.stage_r_vnorm = np.zeros((self.P,), dtype=np.float32)
        self.stage_r_pos = np.full((self.P,), -1, dtype=np.int64)
        self.stage_r_tok = np.full((self.P,), -1, dtype=np.int32)

        # Stage M: accumulates 4 evicted Tier-R pages -> 1 Tier-M block (4x coarsening)
        self.stage_m_len: int = 0
        self.stage_m_kq = torch.zeros((4, self.L_g, self.hkv, self.P, self.dh), dtype=torch.int8)
        self.stage_m_vq = torch.zeros((4, self.L_g, self.hkv, self.P, self.dh), dtype=torch.int8)
        self.stage_m_ks = torch.ones((4, self.L_g, self.hkv, 1, self.dh), dtype=torch.float16)
        self.stage_m_kzp = torch.zeros((4, self.L_g, self.hkv, 1, self.dh), dtype=torch.float16)
        self.stage_m_vs = torch.ones((4, self.L_g, self.hkv, self.P, 1), dtype=torch.float16)
        self.stage_m_vzp = torch.zeros((4, self.L_g, self.hkv, self.P, 1), dtype=torch.float16)
        self.stage_m_sem = torch.zeros((4, self.hidden_size), dtype=torch.float16)
        self.stage_m_pos = np.full((4, self.P), -1, dtype=np.int64)
        self.stage_m_mult = np.ones((4, self.P), dtype=np.int16)
        self.stage_m_sal = np.zeros((4, self.P), dtype=np.float32)
        self.stage_m_tok = np.full((4, self.P), -1, dtype=np.int32)
        self.stage_m_state = np.full((4,), STATE_ACTIVE, dtype=np.uint8)
        self.stage_m_span = np.full((4, 2), -1, dtype=np.int64)
        self.stage_m_opage = np.full((4, 2), -1, dtype=np.int64)
        self.stage_m_hdr = np.full((4,), -1, dtype=np.int64)
        self.stage_m_spk = np.full((4,), -1, dtype=np.int16)
        self.stage_m_scope = np.full((4,), -1, dtype=np.int16)
        self.stage_m_anc = np.full((4,), -1, dtype=np.int16)
        self.stage_m_dmask = np.zeros((4,), dtype=np.uint8)

        # Stage L: accumulates 4 evicted Tier-M blocks -> 1 Tier-L macro (16x coarsening)
        self.stage_l_len: int = 0
        self.stage_l_kq = torch.zeros((4, self.L_g, self.hkv, self.P, self.dh), dtype=torch.int8)
        self.stage_l_vq = torch.zeros((4, self.L_g, self.hkv, self.P, self.dh), dtype=torch.int8)
        self.stage_l_ks = torch.ones((4, self.L_g, self.hkv, 1, self.dh), dtype=torch.float16)
        self.stage_l_kzp = torch.zeros((4, self.L_g, self.hkv, 1, self.dh), dtype=torch.float16)
        self.stage_l_vs = torch.ones((4, self.L_g, self.hkv, self.P, 1), dtype=torch.float16)
        self.stage_l_vzp = torch.zeros((4, self.L_g, self.hkv, self.P, 1), dtype=torch.float16)
        self.stage_l_sem = torch.zeros((4, self.hidden_size), dtype=torch.float16)
        self.stage_l_pos = np.full((4, self.P), -1, dtype=np.int64)
        self.stage_l_mult = np.ones((4, self.P), dtype=np.int16)
        self.stage_l_sal = np.zeros((4, self.P), dtype=np.float32)
        self.stage_l_tok = np.full((4, self.P), -1, dtype=np.int32)
        self.stage_l_state = np.full((4,), STATE_ACTIVE, dtype=np.uint8)
        self.stage_l_span = np.full((4, 2), -1, dtype=np.int64)
        self.stage_l_opage = np.full((4, 2), -1, dtype=np.int64)
        self.stage_l_hdr = np.full((4,), -1, dtype=np.int64)
        self.stage_l_spk = np.full((4,), -1, dtype=np.int16)
        self.stage_l_scope = np.full((4,), -1, dtype=np.int16)
        self.stage_l_anc = np.full((4,), -1, dtype=np.int16)
        self.stage_l_dmask = np.zeros((4,), dtype=np.uint8)

        # Tier-2 Pure-RAM Bounded Identifier Dictionary
        self.ident_dict = BoundedIdentifierDict(
            max_keys=cfg.dict_max_keys,
            max_postings=cfg.dict_max_postings,
            n_dict_blocks=self.n_d,
            tok_ring_len=cfg.window_size + max(cfg.max_chunk_len, cfg.window_size) + cfg.page_size + 64,
            disk_spill_enabled=cfg.disk_spill_enabled,
        )

        # Tier-2.5 Compact Episode / Topic-Direction Gist Bank (strictly O(1) pre-allocated!)
        self.episode_bank = EpisodeGistBank(
            n_episodes=cfg.n_episodes,
            hidden_size=self.hidden_size,
            max_pages_per_ep=cfg.episode_max_pages,
            shift_cos_thresh=cfg.episode_shift_cos,
            gist_encoder=gist_encoder,
        )

        # Ring pointers & counts
        self.r_ptr: int = 0
        self.r_cnt: int = 0
        self.m_ptr: int = 0
        self.m_cnt: int = 0
        self.l_cnt: int = 0
        self.d_cnt: int = 0
        self.sealed_pages_total: int = 0
        self.committed_evicted_tokens: int = 0
        self._last_r_blk: int = -1
        self._last_m_blk: int = -1
        self._last_l_blk: int = -1
        self._pin_next_continuation: bool = False
        self._cont_chain_len: int = 0
        self._prev_pin_ent_hashes: list[int] = []
        self._prev_pin_attr_hashes: list[int] = []
        self._prev_pin_spec: float = 0.0
        self._prev_pin_class: int = DICT_ENTITY
        self._cur_struct_header_page: int = -1
        self._cur_speaker_id: int = -1
        self._cur_scope_id: int = -1
        self._cur_scope_hash: int = 0
        self._cur_anchor_id: int = -1

        # Float64 running norm statistics (Carbon MAJOR-6 + Value norm for CRITICAL-3)
        self._hnorm_sum: float = 0.0
        self._knorm_sum: float = 0.0
        self._vnorm_sum: float = 0.0
        self._norm_cnt: int = 0
        # Bounded O(1) tokenizer decode caches (strictly capped -> 0 dynamic RAM growth)
        self._prev_r_page_id: int = -1
        self._prev_r_text: str = ""
        self._prev_r_norms: set[str] = set()
        self._prev_r_hdrs: int = 0
        self._prev_r_spks_len: int = 0
        self._tok_piece_cache: dict[int, str] = {}

    @property
    def p_kmin(self) -> torch.Tensor:
        """0-B persistent compatibility view: exact Quest lower envelope `k_zp - 127*k_s`."""
        return (self.k_zp.float() - 127.0 * self.k_s.float()).squeeze(-2).to(torch.float16)

    @property
    def p_kmax(self) -> torch.Tensor:
        """0-B persistent compatibility view: exact Quest upper envelope `k_zp + 127*k_s`."""
        return (self.k_zp.float() + 127.0 * self.k_s.float()).squeeze(-2).to(torch.float16)

    def reset(self) -> None:
        self.k_q.zero_()
        self.v_q.zero_()
        self.k_s.fill_(1.0)
        self.k_zp.zero_()
        self.v_s.fill_(1.0)
        self.v_zp.zero_()
        self.sem_iso_q.zero_()
        self.sem_iso_s.fill_(1.0)
        self.sem_ctx.zero_()

        self.block_valid.fill(False)
        self.block_gen.fill(1)
        self.block_state.fill(STATE_EMPTY)
        self.block_sal.fill(0.0)
        self.block_redundancy.fill(0.0)
        self.block_hits.fill(0)
        self.block_orig_page.fill(-1)
        self.block_orig_page_end.fill(-1)
        self.block_header_page.fill(-1)
        self.block_speaker_id.fill(-1)
        self.block_scope_id.fill(-1)
        self.block_anchor_id.fill(-1)
        self.block_dict_mask.fill(0)
        self.block_primary_class.fill(DICT_ELASTIC)
        self.block_span.fill(-1)
        self.block_log_m_max.fill(0.0)
        self.block_prev_blk.fill(-1)
        self.block_prev_gen.fill(0)

        self.slot_pos.fill(-1)
        self.slot_mult.fill(1)
        self.slot_log_m.fill(0.0)
        self.slot_sal.fill(0.0)
        self.slot_tok.fill(-1)

        self.stage_r_len = 0
        self.stage_m_len = 0
        self.stage_l_len = 0
        self.r_ptr = 0
        self.r_cnt = 0
        self.m_ptr = 0
        self.m_cnt = 0
        self.l_cnt = 0
        self.d_cnt = 0
        self.sealed_pages_total = 0
        self.committed_evicted_tokens = 0
        self._last_r_blk = -1
        self._last_m_blk = -1
        self._last_l_blk = -1
        self._pin_next_continuation = False
        self._cont_chain_len = 0
        self._prev_pin_ent_hashes = []
        self._prev_pin_attr_hashes = []
        self._prev_pin_spec = 0.0
        self._prev_pin_class = DICT_ENTITY
        self._cur_struct_header_page = -1
        self._cur_speaker_id = -1
        self._cur_scope_id = -1
        self._cur_scope_hash = 0
        self._cur_anchor_id = -1
        self.stage_m_spk.fill(-1)
        self.stage_m_scope.fill(-1)
        self.stage_m_anc.fill(-1)
        self.stage_m_dmask.fill(0)
        self.stage_l_spk.fill(-1)
        self.stage_l_scope.fill(-1)
        self.stage_l_anc.fill(-1)
        self.stage_l_dmask.fill(0)
        self._hnorm_sum = 0.0
        self._knorm_sum = 0.0
        self._vnorm_sum = 0.0
        self._norm_cnt = 0
        self._prev_r_page_id = -1
        self._prev_r_text = ""
        self._prev_r_norms = set()
        self._prev_r_hdrs = 0
        self._prev_r_spks_len = 0
        self.ident_dict.reset()
        self.episode_bank.reset()

    def host_bytes(self) -> int:
        torch_tensors = (
            self.k_q, self.v_q, self.k_s, self.k_zp, self.v_s, self.v_zp,
            self.sem_iso_q, self.sem_iso_s, self.sem_ctx,
            self.stage_r_k, self.stage_r_v, self.stage_r_h,
            self.stage_m_kq, self.stage_m_vq, self.stage_m_ks, self.stage_m_kzp, self.stage_m_vs, self.stage_m_vzp, self.stage_m_sem,
            self.stage_l_kq, self.stage_l_vq, self.stage_l_ks, self.stage_l_kzp, self.stage_l_vs, self.stage_l_vzp, self.stage_l_sem,
        )
        np_arrs = (
            self.block_valid, self.block_tier, self.block_gen, self.block_state,
            self.block_sal, self.block_redundancy, self.block_hits, self.block_orig_page, self.block_orig_page_end,
            self.block_header_page, self.block_speaker_id, self.block_scope_id, self.block_anchor_id,
            self.block_dict_mask, self.block_primary_class,
            self.block_span, self.block_log_m_max, self.block_prev_blk, self.block_prev_gen,
            self.slot_pos, self.slot_mult, self.slot_log_m, self.slot_sal, self.slot_tok,
            self.stage_r_hnorm, self.stage_r_knorm, self.stage_r_vnorm, self.stage_r_pos, self.stage_r_tok,
            self.stage_m_pos, self.stage_m_mult, self.stage_m_sal, self.stage_m_tok,
            self.stage_m_state, self.stage_m_span, self.stage_m_opage, self.stage_m_hdr,
            self.stage_m_spk, self.stage_m_scope, self.stage_m_anc, self.stage_m_dmask,
            self.stage_l_pos, self.stage_l_mult, self.stage_l_sal, self.stage_l_tok,
            self.stage_l_state, self.stage_l_span, self.stage_l_opage, self.stage_l_hdr,
            self.stage_l_spk, self.stage_l_scope, self.stage_l_anc, self.stage_l_dmask,
        )
        total = sum(int(t.numel() * t.element_size()) for t in torch_tensors)
        total += sum(int(a.nbytes) for a in np_arrs)
        total += self.ident_dict.host_bytes()
        total += self.episode_bank.host_bytes()
        return total

    def total_available_slots(self) -> int:
        """Total live non-revoked slots currently stored (including unsealed stage_r tail)."""
        # Count deduplicated active blocks
        active_blks = int(np.sum(self.active_block_mask()))
        return active_blks * self.P + self.stage_r_len

    def tier_r_min_pos(self) -> int:
        """Minimum logical start position currently resident verbatim in Tier-R (or 10**18 if empty)."""
        if self.r_cnt == 0:
            return 10**18
        r_valid = self.block_valid[self.r_off : self.m_off]
        if not np.any(r_valid):
            return 10**18
        r_starts = self.block_span[self.r_off : self.m_off, 0][r_valid]
        return int(r_starts.min())

    def active_block_mask(self, *, deduplicate_tier_d_against_r: bool = True) -> np.ndarray:
        """Returns boolean mask `[N_tot]` of live non-Revoked blocks (with Carbon CRITICAL-6 dedup)."""
        m = self.block_valid & (self.block_state != STATE_REVOKED) & (self.block_state != STATE_EMPTY)
        if deduplicate_tier_d_against_r and self.d_cnt > 0 and self.r_cnt > 0:
            r_min = self.tier_r_min_pos()
            d_sl = slice(self.d_off, self.n_tot)
            # Hide Tier-D copies that are still resident verbatim inside Tier-R!
            still_in_r = self.block_span[d_sl, 0] >= r_min
            m[d_sl] = m[d_sl] & (~still_in_r)
        return m

    def get_sem_iso(self, blk_id: int) -> torch.Tensor:
        """Returns dequantized isolated semantic centroid `[D]` (fp32) for `blk_id`."""
        return self.sem_iso_q[blk_id].float() * self.sem_iso_s[blk_id].float()

    def set_sem_iso(self, blk_id: int, vec: torch.Tensor) -> None:
        """Stores isolated semantic centroid `[D]` in-place as symmetric per-vector INT8."""
        vf = vec.float()
        sc = vf.abs().amax().clamp(min=1e-6) / 127.0
        self.sem_iso_q[blk_id].copy_(torch.round(vf / sc).clamp(-127, 127).to(torch.int8))
        self.sem_iso_s[blk_id, 0] = sc.to(torch.float16)

    def copy_sem_iso(self, dst_blk: int, src_blk: int) -> None:
        self.sem_iso_q[dst_blk].copy_(self.sem_iso_q[src_blk])
        self.sem_iso_s[dst_blk].copy_(self.sem_iso_s[src_blk])

    def _update_sem_ctx(self, blk_id: int, prev_blk: int) -> None:
        """Updates `_sem_ctx[blk_id]` and back-updates `_sem_ctx[prev_blk]` (Carbon MAJOR-4!)."""
        gp = float(self.cfg.gamma_prev)
        gn = float(self.cfg.gamma_next)
        cur_iso = self.get_sem_iso(blk_id)

        has_prev = (
            prev_blk >= 0
            and bool(self.block_valid[prev_blk])
            and int(self.block_tier[prev_blk]) == int(self.block_tier[blk_id])
            and int(self.block_span[prev_blk, 1]) + 1 == int(self.block_span[blk_id, 0])
        )
        if has_prev:
            prev_iso = self.get_sem_iso(prev_blk)
            vec = (1.0 - gp) * cur_iso + gp * prev_iso
            self.sem_ctx[blk_id].copy_(F.normalize(vec.unsqueeze(0), dim=-1)[0].to(torch.float16))
            self.block_prev_blk[blk_id] = np.int32(prev_blk)
            self.block_prev_gen[blk_id] = self.block_gen[prev_blk]

            # Back-update prev_blk with forward neighbor `blk_id` (w_n = gamma_next!)
            pp = int(self.block_prev_blk[prev_blk])
            has_pp = (
                pp >= 0
                and bool(self.block_valid[pp])
                and int(self.block_gen[pp]) == int(self.block_prev_gen[prev_blk])
                and int(self.block_span[pp, 1]) + 1 == int(self.block_span[prev_blk, 0])
            )
            if has_pp:
                pp_iso = self.get_sem_iso(pp)
                p_vec = (1.0 - gp - gn) * prev_iso + gp * pp_iso + gn * cur_iso
            else:
                p_vec = (1.0 - gn) * prev_iso + gn * cur_iso
            self.sem_ctx[prev_blk].copy_(F.normalize(p_vec.unsqueeze(0), dim=-1)[0].to(torch.float16))
        else:
            self.sem_ctx[blk_id].copy_(cur_iso.to(torch.float16))
            self.block_prev_blk[blk_id] = -1
            self.block_prev_gen[blk_id] = 0

    def _update_quest_for_block(self, blk_id: int) -> None:
        """Carbon CRITICAL-1: No-op! `(k_zp, k_s)` IS the exact Quest envelope `[z - 127*s, z + 127*s]`."""
        return

    def _coarsen_4_to_1(
        self,
        src_kq: torch.Tensor,  # [4, L_g, Hkv, P, Dh] int8
        src_vq: torch.Tensor,
        src_ks: torch.Tensor,  # [4, L_g, Hkv, 1, Dh] fp16
        src_kzp: torch.Tensor, # [4, L_g, Hkv, 1, Dh] fp16
        src_vs: torch.Tensor,  # [4, L_g, Hkv, P, 1] fp16
        src_vzp: torch.Tensor, # [4, L_g, Hkv, P, 1] fp16
        src_sem: torch.Tensor, # [4, D] fp16
        src_pos: np.ndarray,   # [4, P] int64
        src_mult: np.ndarray,  # [4, P] int16
        src_sal: np.ndarray,   # [4, P] float32
        src_tok: np.ndarray,   # [4, P] int32
        src_state: np.ndarray, # [4] uint8
        src_span: np.ndarray,  # [4, 2] int64
        src_opage: np.ndarray, # [4, 2] int64
        n_anchors: int,
    ) -> dict[str, Any]:
        """§4.4 + Carbon MAJOR-2 Orthogonal-Isometry Phase-Aligned 1D Ward RoPE Coarsening (64 -> 16 slots).

        Exact invariants:
          - Preserves `sum(out_mult) == sum(src_mult)` (multiplicity conservation).
          - 100% chunk-invariant (uses only sealed block intrinsic KV features + salience).
          - Zero trig calls inside the 1D Ward merge loop via common-frame rotation `R(p_0 - p_i)`.
          - Layer/head RMS energy normalization + mega-cluster multiplicity cap `m_cap = ceil(1.75*tot_m/n_b)`.
          - Zero Jensen/norm bias (exact 0th & 1st cumulant match with `+log(m_r)`).
        """
        P = self.P
        total_in = 4 * P  # 64
        flat_pos = src_pos.reshape(total_in)
        flat_mult = src_mult.reshape(total_in).astype(np.int64)
        flat_sal = src_sal.reshape(total_in)
        flat_tok = src_tok.reshape(total_in)

        # Dequantize all 4 blocks into [L_g, Hkv, 64, Dh] fp32 using zero-cancellation asymmetric params
        kf = (
            (src_kq.float() * src_ks.float() + src_kzp.float())
            .permute(1, 2, 0, 3, 4)
            .reshape(self.L_g, self.hkv, total_in, self.dh)
        )
        vf = (
            (src_vq.float() * src_vs.float() + src_vzp.float())
            .permute(1, 2, 0, 3, 4)
            .reshape(self.L_g, self.hkv, total_in, self.dh)
        )

        do_phase = self.cfg.enable_phase_aligned_coarsening and (self.inv_freq_cpu is not None)
        valid_idxs = [i for i in range(total_in) if int(flat_pos[i]) >= 0]
        p0_ref = int(round(float(np.mean([int(flat_pos[i]) for i in valid_idxs])))) if valid_idxs else 0

        # Carbon MAJOR-2: Rotate all 64 slots ONCE to common reference frame `p0_ref`!
        if do_phase and valid_idxs:
            delta_all = torch.tensor(
                [float(p0_ref - int(flat_pos[i])) if int(flat_pos[i]) >= 0 else 0.0 for i in range(total_in)],
                dtype=torch.float32,
            )
            kf_p0 = _rotate_keys_batch_fp32(kf, delta_all, self.inv_freq_cpu, self.rotary_dim)
        else:
            kf_p0 = kf

        # Layer/head RMS-normalized feature matrix [total_in, F] for Ward distance & KV-outlier detection
        k_rms = kf_p0.pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp(min=1e-4)
        v_rms = vf.pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp(min=1e-4)
        k_feat = (kf_p0 / k_rms).permute(2, 0, 1, 3).reshape(total_in, -1)  # [64, L_g*Hkv*Dh]
        v_feat = (vf / v_rms).permute(2, 0, 1, 3).reshape(total_in, -1) * 0.5
        feat = torch.cat([k_feat, v_feat], dim=-1)  # [64, 2*L_g*Hkv*Dh]

        # Compute chronological adjacent KV distance for intrinsic outlier anchor bonus (Carbon CRITICAL-3)
        outlier_bonus = np.zeros((total_in,), dtype=np.float32)
        if len(valid_idxs) >= 3:
            chron = sorted(valid_idxs, key=lambda i: int(flat_pos[i]))
            chron_t = torch.tensor(chron, dtype=torch.long)
            f_chron = feat[chron_t]
            adj_d2 = (f_chron[1:] - f_chron[:-1]).pow(2).mean(dim=-1).numpy()  # [M-1]
            d_min_arr = np.empty((len(chron),), dtype=np.float32)
            d_min_arr[0] = adj_d2[0]
            d_min_arr[-1] = adj_d2[-1]
            d_min_arr[1:-1] = np.minimum(adj_d2[:-1], adj_d2[1:])
            med_d = float(np.median(d_min_arr))
            if med_d > 1e-6:
                for ci, orig_i in enumerate(chron):
                    outlier_bonus[orig_i] = 0.35 * min(2.0, max(0.0, float(d_min_arr[ci]) / med_d - 1.0))

        # 1. Select up to `n_anchors` verbatim (m == 1) slots with deterministic tie-break (earliest pos)
        raw_idxs = [i for i in valid_idxs if int(flat_mult[i]) == 1]
        raw_idxs.sort(key=lambda i: (-(float(flat_sal[i]) + float(outlier_bonus[i])), int(flat_pos[i])))
        anchor_idxs = raw_idxs[: min(n_anchors, len(raw_idxs))]
        anchor_set = set(anchor_idxs)
        n_a = len(anchor_idxs)
        n_b = P - n_a

        bg_idxs = [i for i in valid_idxs if i not in anchor_set]
        bg_idxs.sort(key=lambda i: int(flat_pos[i]))

        # 2. Carbon MAJOR-2: Fast 1D Contiguous Phase-Aligned Ward Greedy Merging (0 trig calls in loop!)
        groups: list[list[int]] = []
        if n_b > 0 and bg_idxs:
            if len(bg_idxs) <= n_b:
                groups = [[idx] for idx in bg_idxs]
            else:
                bg_m = [int(flat_mult[i]) for i in bg_idxs]
                tot_m = sum(bg_m)
                m_cap = max(2, int(math.ceil(1.75 * float(tot_m) / float(n_b))))
                bg_t = torch.tensor(bg_idxs, dtype=torch.long)
                f_bg = feat[bg_t]
                native_spans = ward_merge_1d_native(
                    f_bg.numpy(),
                    np.asarray(bg_m, dtype=np.int64),
                    n_b,
                    m_cap,
                )
                if native_spans is not None:
                    groups = [bg_idxs[s:e] for (s, e) in native_spans]
                else:
                    # Active doubly-linked / list representation of contiguous clusters in p0-aligned normalized feature space
                    cl_members: list[list[int]] = [[idx] for idx in bg_idxs]
                    cl_mass: list[int] = list(bg_m)
                    cl_vec: list[torch.Tensor] = [f_bg[i] for i in range(len(bg_idxs))]
                    inv_fdim = 1.0 / float(max(1, feat.shape[-1]))

                    def _pair_cost(ia: int, ib: int) -> float:
                        ma, mb = cl_mass[ia], cl_mass[ib]
                        diff = cl_vec[ia] - cl_vec[ib]
                        d2 = float(torch.dot(diff, diff).item()) * inv_fdim
                        return (float(ma * mb) / float(ma + mb)) * d2

                    # Vectorized initial adjacent pair costs (bit-equivalent to loop over _pair_cost)
                    init_d2 = (f_bg[1:] - f_bg[:-1]).pow(2).sum(dim=-1).numpy() * inv_fdim
                    costs: list[float] = [
                        (float(cl_mass[i] * cl_mass[i + 1]) / float(cl_mass[i] + cl_mass[i + 1])) * float(init_d2[i])
                        for i in range(len(cl_members) - 1)
                    ]

                    while len(cl_members) > n_b:
                        n_pairs = len(costs)
                        best_p = -1
                        best_c = 1e30
                        # Respect mega-cluster cap `m_cap` first; relax only if every pair exceeds cap
                        for pi in range(n_pairs):
                            if cl_mass[pi] + cl_mass[pi + 1] <= m_cap:
                                c_val = costs[pi]
                                if c_val < best_c:
                                    best_c = c_val
                                    best_p = pi
                        if best_p < 0:
                            for pi in range(n_pairs):
                                c_val = costs[pi]
                                if c_val < best_c:
                                    best_c = c_val
                                    best_p = pi
                        ma = cl_mass[best_p]
                        mb = cl_mass[best_p + 1]
                        mab = ma + mb
                        cl_vec[best_p] = (cl_vec[best_p] * float(ma) + cl_vec[best_p + 1] * float(mb)) / float(mab)
                        cl_mass[best_p] = mab
                        cl_members[best_p].extend(cl_members[best_p + 1])
                        del cl_members[best_p + 1]
                        del cl_mass[best_p + 1]
                        del cl_vec[best_p + 1]
                        del costs[best_p]
                        if best_p > 0:
                            costs[best_p - 1] = _pair_cost(best_p - 1, best_p)
                        if best_p < len(costs):
                            costs[best_p] = _pair_cost(best_p, best_p + 1)
                    groups = cl_members

        # Build unsorted output slots (anchors + prototypes)
        out_k = torch.zeros((self.L_g, self.hkv, P, self.dh), dtype=torch.float32)
        out_v = torch.zeros((self.L_g, self.hkv, P, self.dh), dtype=torch.float32)
        out_pos = np.full((P,), -1, dtype=np.int64)
        out_mult = np.ones((P,), dtype=np.int16)
        out_log_m = np.zeros((P,), dtype=np.float32)
        out_sal = np.zeros((P,), dtype=np.float32)
        out_tok = np.full((P,), -1, dtype=np.int32)

        slot_i = 0
        for ai in anchor_idxs:
            out_k[:, :, slot_i, :] = kf[:, :, ai, :]
            out_v[:, :, slot_i, :] = vf[:, :, ai, :]
            out_pos[slot_i] = flat_pos[ai]
            out_mult[slot_i] = 1
            out_log_m[slot_i] = 0.0
            out_sal[slot_i] = flat_sal[ai]
            out_tok[slot_i] = flat_tok[ai]
            slot_i += 1

        # Average each prototype group directly in `p0_ref` frame, then rotate ONCE from `p0_ref -> p_rep`!
        proto_start = slot_i
        proto_deltas: list[float] = []
        for grp in groups:
            if slot_i >= P:
                break
            idx_t = torch.tensor(grp, dtype=torch.long)
            m_vec = torch.tensor([int(flat_mult[i]) for i in grp], dtype=torch.float32)
            p_vec = torch.tensor([int(flat_pos[i]) for i in grp], dtype=torch.float64)
            m_sum = int(m_vec.sum().item())
            p_rep = int(round(float((m_vec.double() * p_vec).sum().item() / max(1, m_sum))))

            w = (m_vec / float(max(1, m_sum))).view(1, 1, -1, 1)
            k_grp = kf_p0[:, :, idx_t, :]
            k_mean = (k_grp * w).sum(dim=2)
            # RMS-preserving circular-resultant attenuation `sqrt(r_j)` on RoPE pairs:
            # preserves exact low-frequency phase alignment (r_j -> 1) while eliminating
            # high-frequency aliasing spikes across coarse multi-token spans (0 B extra RAM, chunk-exact).
            if do_phase and len(grp) > 1 and self.inv_freq_cpu is not None:
                rdim_c = int(self.inv_freq_cpu.numel() * 2) if self.rotary_dim is None else min(int(self.rotary_dim), self.dh)
                dp_c = (p_vec - float(p_rep)).float()
                ang_c = dp_c.unsqueeze(1) * self.inv_freq_cpu.unsqueeze(0)
                w1_c = (m_vec / float(max(1, m_sum))).unsqueeze(1)
                c_bar = (w1_c * torch.cos(ang_c)).sum(dim=0)
                s_bar = (w1_c * torch.sin(ang_c)).sum(dim=0)
                r_j = torch.sqrt((c_bar * c_bar + s_bar * s_bar).clamp(min=0.0, max=1.0)).sqrt()
                r_full = torch.cat([r_j, r_j], dim=0).view(1, 1, rdim_c)
                k_mean = k_mean.clone()
                k_mean[:, :, :rdim_c] = k_mean[:, :, :rdim_c] * r_full
            out_k[:, :, slot_i, :] = k_mean
            out_v[:, :, slot_i, :] = (vf[:, :, idx_t, :] * w).sum(dim=2)
            out_pos[slot_i] = p_rep
            out_mult[slot_i] = np.int16(min(32767, max(1, m_sum)))
            if m_sum > 1:
                # Cohesion-calibrated effective multiplicity: rho=1 -> exact log(m), heterogeneous -> damped!
                k_norms = k_grp.norm(dim=-1)  # [L_g, Hkv, G]
                w_norm_sum = (k_norms * w.squeeze(-1)).sum(dim=-1)  # [L_g, Hkv]
                mean_norm = k_mean.norm(dim=-1)  # [L_g, Hkv]
                rho = float((mean_norm / w_norm_sum.clamp(min=1e-8)).clamp(0.0, 1.0).mean().item())
                m_eff = 1.0 + float(m_sum - 1) * (rho * rho)
                out_log_m[slot_i] = np.float32(math.log(max(1.0, m_eff)))
            else:
                out_log_m[slot_i] = 0.0
            out_sal[slot_i] = float(max(float(flat_sal[i]) for i in grp))
            best_m = max(grp, key=lambda i: (float(flat_sal[i]), -int(flat_pos[i])))
            out_tok[slot_i] = flat_tok[best_m]
            proto_deltas.append(float(p_rep - p0_ref))
            slot_i += 1

        if do_phase and proto_deltas:
            d_rot = torch.tensor(proto_deltas, dtype=torch.float32)
            out_k[:, :, proto_start:slot_i, :] = _rotate_keys_batch_fp32(
                out_k[:, :, proto_start:slot_i, :], d_rot, self.inv_freq_cpu, self.rotary_dim
            )

        # Sort all P slots chronologically by `out_pos` (preserving anchor/prototype mapping)
        order = np.argsort(out_pos, kind="mergesort")
        ord_t = torch.from_numpy(order).long()
        out_k = out_k[:, :, ord_t, :]
        out_v = out_v[:, :, ord_t, :]
        out_pos = out_pos[order]
        out_mult = out_mult[order]
        out_log_m = out_log_m[order]
        out_sal = out_sal[order]
        out_tok = out_tok[order]

        kq, ks, kzp = _quantize_int8_per_channel_asym(out_k)
        vq, vs, vzp = _quantize_int8_per_tok_asym(out_v)
        sem_mean = F.normalize(src_sem.float().mean(dim=0, keepdim=True), dim=-1)[0].to(torch.float16)

        # Propagate state conservatively: if ALL 4 inputs are Revoked -> Revoked; else if ALL Superseded/Revoked -> Superseded; else Active
        states_set = set(int(x) for x in src_state.tolist())
        if states_set == {STATE_REVOKED}:
            out_state = STATE_REVOKED
        elif states_set.issubset({STATE_SUPERSEDED, STATE_REVOKED}):
            out_state = STATE_SUPERSEDED
        else:
            out_state = STATE_ACTIVE

        return {
            "kq": kq,
            "vq": vq,
            "ks": ks,
            "kzp": kzp,
            "vs": vs,
            "vzp": vzp,
            "sem": sem_mean,
            "pos": out_pos,
            "mult": out_mult,
            "log_m": out_log_m,
            "sal": out_sal,
            "tok": out_tok,
            "state": out_state,
            "span": np.array([int(src_span[:, 0].min()), int(src_span[:, 1].max())], dtype=np.int64),
            "opage": np.array([int(src_opage[:, 0].min()), int(src_opage[:, 1].max())], dtype=np.int64),
        }

    def _copy_block_to_stage(self, blk_id: int, dst_idx: int, tier_dst: str) -> None:
        if tier_dst == "M":
            self.stage_m_kq[dst_idx].copy_(self.k_q[:, :, blk_id])
            self.stage_m_vq[dst_idx].copy_(self.v_q[:, :, blk_id])
            self.stage_m_ks[dst_idx].copy_(self.k_s[:, :, blk_id])
            self.stage_m_kzp[dst_idx].copy_(self.k_zp[:, :, blk_id])
            self.stage_m_vs[dst_idx].copy_(self.v_s[:, :, blk_id])
            self.stage_m_vzp[dst_idx].copy_(self.v_zp[:, :, blk_id])
            self.stage_m_sem[dst_idx].copy_(self.get_sem_iso(blk_id).to(torch.float16))
            self.stage_m_pos[dst_idx] = self.slot_pos[blk_id]
            self.stage_m_mult[dst_idx] = self.slot_mult[blk_id]
            self.stage_m_sal[dst_idx] = self.slot_sal[blk_id]
            self.stage_m_tok[dst_idx] = self.slot_tok[blk_id]
            self.stage_m_state[dst_idx] = self.block_state[blk_id]
            self.stage_m_span[dst_idx] = self.block_span[blk_id]
            self.stage_m_opage[dst_idx, 0] = self.block_orig_page[blk_id]
            self.stage_m_opage[dst_idx, 1] = self.block_orig_page_end[blk_id]
            self.stage_m_hdr[dst_idx] = self.block_header_page[blk_id]
            self.stage_m_spk[dst_idx] = self.block_speaker_id[blk_id]
            self.stage_m_scope[dst_idx] = self.block_scope_id[blk_id]
            self.stage_m_anc[dst_idx] = self.block_anchor_id[blk_id]
            self.stage_m_dmask[dst_idx] = self.block_dict_mask[blk_id]
        else:
            self.stage_l_kq[dst_idx].copy_(self.k_q[:, :, blk_id])
            self.stage_l_vq[dst_idx].copy_(self.v_q[:, :, blk_id])
            self.stage_l_ks[dst_idx].copy_(self.k_s[:, :, blk_id])
            self.stage_l_kzp[dst_idx].copy_(self.k_zp[:, :, blk_id])
            self.stage_l_vs[dst_idx].copy_(self.v_s[:, :, blk_id])
            self.stage_l_vzp[dst_idx].copy_(self.v_zp[:, :, blk_id])
            self.stage_l_sem[dst_idx].copy_(self.get_sem_iso(blk_id).to(torch.float16))
            self.stage_l_pos[dst_idx] = self.slot_pos[blk_id]
            self.stage_l_mult[dst_idx] = self.slot_mult[blk_id]
            self.stage_l_sal[dst_idx] = self.slot_sal[blk_id]
            self.stage_l_tok[dst_idx] = self.slot_tok[blk_id]
            self.stage_l_state[dst_idx] = self.block_state[blk_id]
            self.stage_l_span[dst_idx] = self.block_span[blk_id]
            self.stage_l_opage[dst_idx, 0] = self.block_orig_page[blk_id]
            self.stage_l_opage[dst_idx, 1] = self.block_orig_page_end[blk_id]
            self.stage_l_hdr[dst_idx] = self.block_header_page[blk_id]
            self.stage_l_spk[dst_idx] = self.block_speaker_id[blk_id]
            self.stage_l_scope[dst_idx] = self.block_scope_id[blk_id]
            self.stage_l_anc[dst_idx] = self.block_anchor_id[blk_id]
            self.stage_l_dmask[dst_idx] = self.block_dict_mask[blk_id]

    def _write_block_from_dict(self, blk_id: int, pkg: dict[str, Any], prev_blk: int) -> None:
        self.block_gen[blk_id] = np.uint32(int(self.block_gen[blk_id]) + 1)
        self.k_q[:, :, blk_id].copy_(pkg["kq"])
        self.v_q[:, :, blk_id].copy_(pkg["vq"])
        self.k_s[:, :, blk_id].copy_(pkg["ks"])
        self.k_zp[:, :, blk_id].copy_(pkg["kzp"])
        self.v_s[:, :, blk_id].copy_(pkg["vs"])
        self.v_zp[:, :, blk_id].copy_(pkg["vzp"])
        self.set_sem_iso(blk_id, pkg["sem"])

        # Compute deterministic chunk-invariant redundancy against immediate predecessor
        if prev_blk >= 0 and bool(self.block_valid[prev_blk]) and int(self.block_tier[prev_blk]) == int(self.block_tier[blk_id]):
            red_v = max(0.0, float(torch.dot(self.get_sem_iso(blk_id), self.get_sem_iso(prev_blk)).item()))
        else:
            red_v = 0.0
        self.block_redundancy[blk_id] = np.float32(red_v)

        self.slot_pos[blk_id] = pkg["pos"]
        self.slot_mult[blk_id] = pkg["mult"]
        if "log_m" in pkg:
            log_m = pkg["log_m"].astype(np.float32)
        else:
            log_m = np.log(np.maximum(1.0, pkg["mult"].astype(np.float32))).astype(np.float32)
        self.slot_log_m[blk_id] = log_m
        self.slot_sal[blk_id] = pkg["sal"]
        self.slot_tok[blk_id] = pkg["tok"]

        self.block_valid[blk_id] = True
        self.block_state[blk_id] = np.uint8(pkg["state"])
        self.block_sal[blk_id] = np.float32(float(np.mean(pkg["sal"])))
        self.block_hits[blk_id] = np.uint32(0)
        self.block_span[blk_id] = pkg["span"]
        self.block_orig_page[blk_id] = pkg["opage"][0]
        self.block_orig_page_end[blk_id] = pkg["opage"][1]
        self.block_header_page[blk_id] = int(pkg.get("hdr_page", -1))
        self.block_speaker_id[blk_id] = np.int16(int(pkg.get("spk_id", -1)))
        self.block_scope_id[blk_id] = np.int16(int(pkg.get("scope_id", -1)))
        self.block_anchor_id[blk_id] = np.int16(int(pkg.get("anc_id", -1)))
        self.block_dict_mask[blk_id] = np.uint8(int(pkg.get("dmask", 0)))
        self.block_primary_class[blk_id] = np.uint8(int(pkg.get("pcls", DICT_ELASTIC)))
        self.block_log_m_max[blk_id] = np.float32(float(log_m.max()))

        self._update_sem_ctx(blk_id, prev_blk)

        # Carbon CRITICAL-6: re-register surviving verbatim anchors (m == 1) into BoundedIdentifierDict!
        gen = int(self.block_gen[blk_id])
        st = int(pkg["state"])
        if st != STATE_REVOKED:
            for s_i in range(self.P):
                if int(pkg["mult"][s_i]) == 1 and int(pkg["tok"][s_i]) >= 0:
                    th = hash_tok_key(int(pkg["tok"][s_i]))
                    self.ident_dict.register_posting(
                        th, blk_id, gen, self.block_gen,
                        tf=1, spec=max(0.4, float(pkg["sal"][s_i]) * 0.5),
                        state=st, increment_df=False,
                        block_sal_arr=self.block_sal, block_hits_arr=self.block_hits,
                        block_orig_page_arr=self.block_orig_page, block_tier_arr=self.block_tier,
                    )

    def _compute_tier_l_priority(self, blk_id: int) -> float:
        st = int(self.block_state[blk_id])
        if st == STATE_REVOKED or st == STATE_EMPTY or not bool(self.block_valid[blk_id]):
            return -1e6
        red_pen = 0.5 * max(0.0, float(self.block_redundancy[blk_id]) - 0.75)
        base = float(self.block_sal[blk_id]) + 0.5 * math.log1p(float(self.block_hits[blk_id])) - red_pen
        if st == STATE_SUPERSEDED:
            return base - 2.0
        return base

    def _register_coarse_block_postings(self, blk_id: int, src_tok_2d: np.ndarray) -> None:
        """Re-registers namespace=2/3 lexical postings from full source tokens onto a coarse Tier-M/L block (0 B RAM)."""
        if blk_id < 0 or self.tokenizer is None:
            return
        st = int(self.block_state[blk_id])
        if st == STATE_REVOKED:
            return
        flat_toks = [int(t) for t in src_tok_2d.reshape(-1).tolist() if int(t) >= 0]
        if not flat_toks:
            return
        try:
            full_txt = self.tokenizer.decode(flat_toks, skip_special_tokens=True)
        except Exception:
            full_txt = ""
        if not full_txt:
            return
        gen = int(self.block_gen[blk_id])
        anc_id = int(self.block_anchor_id[blk_id])
        _pkw = dict(
            block_sal_arr=self.block_sal,
            block_hits_arr=self.block_hits,
            block_orig_page_arr=self.block_orig_page,
            block_tier_arr=self.block_tier,
        )
        ids_all = extract_identifiers_with_spec(full_txt, skip_dates=False)
        id_norms = {cn for _, cn, _ in ids_all}
        for _raw, cn, sp in ids_all[:16]:
            sh = hash_str_key(cn, namespace=2)
            self.ident_dict.register_posting(
                sh, blk_id, gen, self.block_gen,
                tf=1, spec=sp, state=st, increment_df=False,
                structured=True, anchor_id=anc_id, **_pkw
            )
            if "-" in cn:
                for part in cn.split("-"):
                    if len(part) >= 3 and part not in ("the", "for", "and"):
                        self.ident_dict.register_posting(
                            hash_str_key(part, namespace=2), blk_id, gen, self.block_gen,
                            tf=1, spec=sp * 0.85, state=st, increment_df=False,
                            structured=True, anchor_id=anc_id, **_pkw
                        )
        code_arts, _ = extract_code_artifacts(full_txt)
        for _raw_c, cn_c, sp_c in code_arts[:12]:
            self.ident_dict.register_posting(
                hash_str_key(cn_c, namespace=2), blk_id, gen, self.block_gen,
                tf=1, spec=sp_c, state=st, increment_df=False,
                structured=True, anchor_id=anc_id, **_pkw
            )
        dec_specs, _ = extract_decision_specs(full_txt)
        for _raw_d, cn_d, sp_d in dec_specs[:8]:
            self.ident_dict.register_posting(
                hash_str_key(cn_d, namespace=4), blk_id, gen, self.block_gen,
                tf=1, spec=sp_d, state=st, increment_df=False,
                structured=True, anchor_id=anc_id, **_pkw
            )
        c_stems = extract_content_stems(full_txt, id_norms)
        c_stems.sort(key=lambda s: (self.ident_dict.lookup_df(hash_str_key(s, namespace=3)), -len(s), s))
        for cst in c_stems[:20]:
            csh = hash_str_key(cst, namespace=3)
            self.ident_dict.register_posting(
                csh, blk_id, gen, self.block_gen,
                tf=1, spec=0.40, state=st, increment_df=False, structured=False, **_pkw
            )

    def _commit_to_tier_l(self, pkg: dict[str, Any]) -> int:
        if self.n_l <= 0:
            return -1
        if self.l_cnt < self.n_l:
            dst = self.l_off + self.l_cnt
            self.l_cnt += 1
            self._write_block_from_dict(dst, pkg, self._last_l_blk)
            self._last_l_blk = dst
            return dst

        # Full Tier-L: symmetric redundancy penalty on incoming `new_prio` (Carbon MAJOR-3!)
        if self._last_l_blk >= 0 and bool(self.block_valid[self._last_l_blk]):
            new_red = max(0.0, float(torch.dot(pkg["sem"].float(), self.get_sem_iso(self._last_l_blk)).item()))
        else:
            new_red = 0.0
        new_prio = float(np.mean(pkg["sal"])) - 0.5 * max(0.0, new_red - 0.75)
        if int(pkg["state"]) == STATE_SUPERSEDED:
            new_prio -= 2.0
        elif int(pkg["state"]) == STATE_REVOKED:
            return -1

        worst_blk = self.l_off
        worst_p = 1e9
        worst_pos = 10**18
        for b in range(self.l_off, self.d_off):
            p = self._compute_tier_l_priority(b)
            sp = int(self.block_span[b, 0])
            if (p < worst_p) or (p == worst_p and sp < worst_pos):
                worst_p = p
                worst_pos = sp
                worst_blk = b
        if new_prio >= worst_p:
            self._write_block_from_dict(worst_blk, pkg, self._last_l_blk)
            self._last_l_blk = worst_blk
            return worst_blk
        return -1

    def _promote_m_to_l(self, m_blk: int) -> None:
        if self.n_l <= 0:
            return
        self._copy_block_to_stage(m_blk, self.stage_l_len, "L")
        self.stage_l_len += 1
        if self.stage_l_len == 4:
            pkg = self._coarsen_4_to_1(
                self.stage_l_kq, self.stage_l_vq, self.stage_l_ks, self.stage_l_kzp,
                self.stage_l_vs, self.stage_l_vzp,
                self.stage_l_sem, self.stage_l_pos, self.stage_l_mult, self.stage_l_sal,
                self.stage_l_tok, self.stage_l_state, self.stage_l_span, self.stage_l_opage,
                n_anchors=self.cfg.long_anchors,
            )
            valid_l_hdrs = [int(h) for h in self.stage_l_hdr.tolist() if int(h) >= 0]
            pkg["hdr_page"] = valid_l_hdrs[0] if valid_l_hdrs else -1
            v_spks = [int(x) for x in self.stage_l_spk.tolist() if int(x) >= 0]
            v_scps = [int(x) for x in self.stage_l_scope.tolist() if int(x) >= 0]
            v_ancs = [int(x) for x in self.stage_l_anc.tolist() if int(x) >= 0]
            pkg["spk_id"] = v_spks[0] if (v_spks and len(set(v_spks)) == 1) else -1
            pkg["scope_id"] = v_scps[0] if v_scps else -1
            pkg["anc_id"] = v_ancs[0] if v_ancs else -1
            pkg["dmask"] = int(np.bitwise_or.reduce(self.stage_l_dmask))
            dst_l = self._commit_to_tier_l(pkg)
            if dst_l >= 0:
                self._register_coarse_block_postings(dst_l, self.stage_l_tok)
            self.stage_l_len = 0

    def _promote_r_to_m(self, r_blk: int) -> None:
        # Carbon CRITICAL-2: Keep Tier-R -> Stage-M -> Tier-M 100% strict chronological FIFO (0-hole spans!),
        # and rescue high-necessity Active conversational blocks into Tier-D Victim Cache (`kind=0`)!
        if (
            self.cfg.enable_victim_cache_rescue
            and self.n_d > 0
            and int(self.block_state[r_blk]) == STATE_ACTIVE
            and self._find_tier_d_by_orig_page(int(self.block_orig_page[r_blk])) < 0
        ):
            u_res = (
                float(self.block_sal[r_blk])
                + 0.5 * math.log1p(float(self.block_hits[r_blk]))
                - 0.5 * max(0.0, float(self.block_redundancy[r_blk]) - 0.75)
            )
            is_struct_hdr_blk = (
                int(self.block_orig_page[r_blk]) >= 0
                and int(self.block_orig_page[r_blk]) == int(self.block_header_page[r_blk])
            )
            if is_struct_hdr_blk:
                u_res += 0.60
            # Utilize pre-allocated Tier-D slots fairly across the whole stream (`cls_i=1`, always preempted by `kind=1`!).
            # When empty slots exist (`d_cnt < n_d`), fill them with non-redundant victims instead of leaving paid-for
            # verbatim slots zeroed; once full, `_pick_tier_d_slot` strictly keeps global Top-N_D pages.
            eff_rescue_thresh = (
                0.0
                if (self.d_cnt < self.n_d and float(self.block_redundancy[r_blk]) < 0.85)
                else (
                    min(float(self.cfg.victim_rescue_sal_thresh), 0.75)
                    if float(self.block_redundancy[r_blk]) < 0.85
                    else float(self.cfg.victim_rescue_sal_thresh)
                )
            )
            if u_res >= eff_rescue_thresh:
                dst_d = self._copin_r_block_to_tier_d(r_blk, u_res * 0.5, [], [], kind=0)
                if dst_d >= 0:
                    d_gen = int(self.block_gen[dst_d])
                    _pkw = dict(
                        block_sal_arr=self.block_sal,
                        block_hits_arr=self.block_hits,
                        block_orig_page_arr=self.block_orig_page,
                        block_tier_arr=self.block_tier,
                    )
                    # Carbon Post-Audit BUG-2 fix: Re-register BOTH namespace=2 (proper nouns + dates + hyphen parts)
                    # AND rarity-sorted namespace=3 (content stems) & tokens pointing to Tier-D verbatim slot!
                    if self.tokenizer is not None:
                        r_txt = self.decode_block_text(r_blk)
                        r_anc_id = int(self.block_anchor_id[dst_d])
                        if r_txt:
                            r_ids_all = extract_identifiers_with_spec(r_txt, skip_dates=False)
                            r_id_norms = {cn for _, cn, _ in r_ids_all}
                            for _raw, cn, sp in r_ids_all[:10]:
                                sh = hash_str_key(cn, namespace=2)
                                self.ident_dict.register_posting(
                                    sh, dst_d, d_gen, self.block_gen,
                                    tf=1, spec=sp, state=STATE_ACTIVE, increment_df=False,
                                    structured=True, anchor_id=r_anc_id, **_pkw
                                )
                                if "-" in cn:
                                    for part in cn.split("-"):
                                        if len(part) >= 3 and part not in ("the", "for", "and"):
                                            self.ident_dict.register_posting(
                                                hash_str_key(part, namespace=2), dst_d, d_gen, self.block_gen,
                                                tf=1, spec=sp * 0.85, state=STATE_ACTIVE, increment_df=False,
                                                structured=True, anchor_id=r_anc_id, **_pkw
                                            )
                            r_stems = extract_content_stems(r_txt, r_id_norms)
                            r_stems.sort(key=lambda st: (self.ident_dict.lookup_df(hash_str_key(st, namespace=3)), -len(st), st))
                            for cst in r_stems[:12]:
                                csh = hash_str_key(cst, namespace=3)
                                self.ident_dict.register_posting(
                                    csh, dst_d, d_gen, self.block_gen,
                                    tf=1, spec=0.40, state=STATE_ACTIVE, increment_df=False, structured=False, **_pkw
                                )
                    for s_i in range(self.P):
                        tid = int(self.slot_tok[r_blk, s_i])
                        if tid >= 0:
                            self.ident_dict.register_posting(
                                hash_tok_key(tid), dst_d, d_gen, self.block_gen,
                                tf=1, spec=min(1.2, max(0.35, float(self.slot_sal[r_blk, s_i]) * 0.5)),
                                state=STATE_ACTIVE, increment_df=False, structured=False, **_pkw
                            )

        if self.n_m <= 0:
            return
        self._copy_block_to_stage(r_blk, self.stage_m_len, "M")
        self.stage_m_len += 1
        if self.stage_m_len == 4:
            pkg = self._coarsen_4_to_1(
                self.stage_m_kq, self.stage_m_vq, self.stage_m_ks, self.stage_m_kzp,
                self.stage_m_vs, self.stage_m_vzp,
                self.stage_m_sem, self.stage_m_pos, self.stage_m_mult, self.stage_m_sal,
                self.stage_m_tok, self.stage_m_state, self.stage_m_span, self.stage_m_opage,
                n_anchors=self.cfg.mid_anchors,
            )
            valid_m_hdrs = [int(h) for h in self.stage_m_hdr.tolist() if int(h) >= 0]
            pkg["hdr_page"] = valid_m_hdrs[0] if valid_m_hdrs else -1
            v_spks = [int(x) for x in self.stage_m_spk.tolist() if int(x) >= 0]
            v_scps = [int(x) for x in self.stage_m_scope.tolist() if int(x) >= 0]
            v_ancs = [int(x) for x in self.stage_m_anc.tolist() if int(x) >= 0]
            pkg["spk_id"] = v_spks[0] if (v_spks and len(set(v_spks)) == 1) else -1
            pkg["scope_id"] = v_scps[0] if v_scps else -1
            pkg["anc_id"] = v_ancs[0] if v_ancs else -1
            pkg["dmask"] = int(np.bitwise_or.reduce(self.stage_m_dmask))
            dst_m = self.m_off + self.m_ptr
            if bool(self.block_valid[dst_m]):
                self._promote_m_to_l(dst_m)
            self._write_block_from_dict(dst_m, pkg, self._last_m_blk)
            # Inherit namespace=2/3/4 lexical postings from all 64 source tokens onto dst_m (0 B extra RAM!)
            self._register_coarse_block_postings(dst_m, self.stage_m_tok)
            self.stage_m_len = 0
            self._last_m_blk = dst_m
            self.m_ptr = (self.m_ptr + 1) % self.n_m
            self.m_cnt = min(self.n_m, self.m_cnt + 1)

    def _pick_tier_d_slot(
        self,
        new_spec: float,
        *,
        new_kind: int = 1,
        new_class: int = DICT_ENTITY,
    ) -> int:
        """Layer C: 6+1 Typed Dictionary Soft Floor + Elastic Spillover O(1) Tier-D Replacement (Host KV +0 B).

        Guarantees:
          1. Free / Empty / Revoked slots always reused first.
          2. Victim-cache rescue (`kind=0`, DICT_ELASTIC) always yields to any typed class (`kind=1`).
          3. When `new_class` is below its Soft Floor (`cnt[c] < floor[c]`), eviction is restricted
             strictly to `kind=0` or over-floor classes (`cnt[c'] > floor[c']`) -> ZERO starvation!
          4. When `new_class` is at/above its Soft Floor, it competes ONLY within `new_class` and
             other over-floor classes — NEVER evicting any other class at or below its floor!
        """
        if self.n_d <= 0:
            return -1
        if self.d_cnt < self.n_d:
            dl = self.d_cnt
            self.d_cnt += 1
            return self.d_off + dl

        floors = self.tier_d_floors
        cls_cnt = [0] * N_TYPED_CLASSES
        alive_d_ops: set[int] = set()
        for dl in range(self.n_d):
            gb = self.d_off + dl
            st = int(self.block_state[gb])
            if st == STATE_REVOKED or st == STATE_EMPTY or not bool(self.block_valid[gb]):
                return gb
            op_v = int(self.block_orig_page[gb])
            if op_v >= 0:
                alive_d_ops.add(op_v)
            if int(self.ident_dict.tier_d_kind[dl]) >= 1:
                c_i = int(self.ident_dict.tier_d_class[dl])
                if 0 <= c_i < N_TYPED_CLASSES:
                    cls_cnt[c_i] += 1

        nc = int(new_class) if (new_kind >= 1 and 0 <= int(new_class) < N_TYPED_CLASSES) else DICT_ELASTIC
        new_under_floor = (new_kind >= 1) and (0 <= nc < N_TYPED_CLASSES) and (cls_cnt[nc] < floors[nc])
        new_is_hi = (new_spec >= 1.40) or (nc in (DICT_DIRECTIVE, DICT_ANCHOR))
        new_rank_cls = (5 if new_is_hi else 3) if new_kind >= 1 else 1

        best_blk = -1
        best_rank = (999, 999, 1e9, 10**18)
        for dl in range(self.n_d):
            gb = self.d_off + dl
            st = int(self.block_state[gb])
            sp = int(self.block_span[gb, 0])
            d_sp = float(self.ident_dict.tier_d_spec[dl])
            d_kind = int(self.ident_dict.tier_d_kind[dl])
            d_cls = int(self.ident_dict.tier_d_class[dl])

            if d_kind == 0:
                elig_grp = 0
                cls_i = 1
                prio = (
                    d_sp
                    + 0.5 * math.log1p(float(self.block_hits[gb]))
                    - 0.5 * max(0.0, float(self.block_redundancy[gb]) - 0.75)
                )
            else:
                if new_kind == 0:
                    # Victim-cache rescue NEVER evicts a typed `kind=1` slot
                    continue
                is_other_cls = (0 <= d_cls < N_TYPED_CLASSES) and (d_cls != nc)
                over_floor = (0 <= d_cls < N_TYPED_CLASSES) and (cls_cnt[d_cls] > floors[d_cls])
                if new_under_floor:
                    # Under-floor incoming class MUST evict only from strictly over-floor other classes!
                    if not (is_other_cls and over_floor):
                        continue
                    elig_grp = 1
                else:
                    # Never touch another class that is at or below its Soft Floor!
                    if is_other_cls and not over_floor:
                        continue
                    elig_grp = 1

                slot_is_hi = (d_sp >= 1.40) or (d_cls in (DICT_DIRECTIVE, DICT_ANCHOR))
                if st == STATE_SUPERSEDED:
                    cls_i = 4 if d_sp >= 1.40 else 2
                    prio = d_sp
                else:
                    cls_i = 5 if slot_is_hi else 3
                    if d_cls in (DICT_DIRECTIVE, DICT_ANCHOR) or (
                        d_cls == DICT_SPEAKER and cls_cnt[DICT_SPEAKER] <= floors[DICT_SPEAKER]
                    ):
                        # Directives, Temporal Anchors, and within-floor Speakers do NOT suffer IDF decay
                        prio = d_sp + 0.5 * math.log1p(float(self.block_hits[gb]))
                    elif d_cls == DICT_SPEAKER:
                        # Over-floor generic speaker turns yield cleanly to higher-specificity ENTITY/DECISION/CODE facts
                        prio = d_sp * 0.55 + 0.35 * math.log1p(float(self.block_hits[gb]))
                    else:
                        fh = int(self.ident_dict.tier_d_fact_hash[dl])
                        cur_df = max(1, self.ident_dict.lookup_df(fh)) if fh != 0 else 1
                        rarity_decay = 1.0 / (1.0 + 0.5 * float(cur_df - 1))
                        prio = d_sp * rarity_decay + 0.5 * math.log1p(float(self.block_hits[gb]))

                # Protect active continuation chains of alive parent Tier-D facts (e.g., split code `HSM | -9412-Q7`)
                # by giving a modest tie-break shield when `is_cont` and its immediate predecessor `op-1` is alive in Tier-D!
                if bool(self.ident_dict.tier_d_is_cont[dl]):
                    op_cur = int(self.block_orig_page[gb])
                    if op_cur > 0 and ((op_cur - 1) in alive_d_ops):
                        prio += 0.35
            rank = (elig_grp, cls_i, prio, sp)
            if rank < best_rank:
                best_rank = rank
                best_blk = gb

        if best_blk < 0:
            return -1
        if new_under_floor:
            return best_blk
        if best_rank[1] < new_rank_cls or (best_rank[1] == new_rank_cls and new_spec > best_rank[2]):
            return best_blk
        return -1

    def _find_tier_d_by_orig_page(self, orig_page: int) -> int:
        if self.n_d <= 0 or orig_page < 0:
            return -1
        sl = slice(self.d_off, self.n_tot)
        hits = np.nonzero(self.block_valid[sl] & (self.block_orig_page[sl] == orig_page))[0]
        if hits.size > 0:
            return self.d_off + int(hits[0])
        return -1

    def _copin_r_block_to_tier_d(
        self,
        src_r: int,
        eff_spec: float,
        ent_hashes: list[int],
        attr_hashes: list[int],
        *,
        kind: int = 1,
        dict_class: int = DICT_ENTITY,
    ) -> int:
        """Retroactively copies an existing Tier-R block into Tier-D (for cross-boundary IDs or victim rescue)."""
        existing = self._find_tier_d_by_orig_page(int(self.block_orig_page[src_r]))
        if existing >= 0:
            return existing
        eff_cls = DICT_ELASTIC if kind == 0 else dict_class
        dst_d = self._pick_tier_d_slot(eff_spec, new_kind=kind, new_class=eff_cls)
        if dst_d < 0:
            return -1
        dl = dst_d - self.d_off
        self.block_gen[dst_d] = np.uint32(int(self.block_gen[dst_d]) + 1)
        self.k_q[:, :, dst_d].copy_(self.k_q[:, :, src_r])
        self.v_q[:, :, dst_d].copy_(self.v_q[:, :, src_r])
        self.k_s[:, :, dst_d].copy_(self.k_s[:, :, src_r])
        self.k_zp[:, :, dst_d].copy_(self.k_zp[:, :, src_r])
        self.v_s[:, :, dst_d].copy_(self.v_s[:, :, src_r])
        self.v_zp[:, :, dst_d].copy_(self.v_zp[:, :, src_r])
        self.copy_sem_iso(dst_d, src_r)
        self.sem_ctx[dst_d].copy_(self.sem_ctx[src_r])
        self.slot_pos[dst_d] = self.slot_pos[src_r]
        self.slot_mult[dst_d] = self.slot_mult[src_r]
        self.slot_log_m[dst_d] = self.slot_log_m[src_r]
        self.slot_sal[dst_d] = self.slot_sal[src_r]
        self.slot_tok[dst_d] = self.slot_tok[src_r]
        self.block_valid[dst_d] = True
        self.block_state[dst_d] = self.block_state[src_r]
        self.block_sal[dst_d] = self.block_sal[src_r]
        self.block_redundancy[dst_d] = self.block_redundancy[src_r]
        self.block_hits[dst_d] = self.block_hits[src_r] if kind == 0 else 0
        self.block_span[dst_d] = self.block_span[src_r]
        self.block_orig_page[dst_d] = self.block_orig_page[src_r]
        self.block_orig_page_end[dst_d] = self.block_orig_page_end[src_r]
        self.block_header_page[dst_d] = self.block_header_page[src_r]
        self.block_speaker_id[dst_d] = self.block_speaker_id[src_r]
        self.block_scope_id[dst_d] = self.block_scope_id[src_r]
        self.block_anchor_id[dst_d] = self.block_anchor_id[src_r]
        self.block_dict_mask[dst_d] = self.block_dict_mask[src_r]
        self.block_primary_class[dst_d] = np.uint8(eff_cls)
        self.block_log_m_max[dst_d] = 0.0
        f_hash = ent_hashes[0] if ent_hashes else 0
        self.ident_dict.set_tier_d_metadata(
            dl, f_hash, ent_hashes, attr_hashes, eff_spec, is_cont=False, kind=kind, dict_class=eff_cls
        )
        return dst_d

    def _seal_stage_r_page(self) -> None:
        """Seals the 16-token `stage_r` buffer into Tier-R (and conditionally Tier-D + BoundedIdentifierDict)."""
        P = self.P
        page_id = self.sealed_pages_total
        self.sealed_pages_total += 1
        self.ident_dict.total_pages_seen = self.sealed_pages_total

        toks_list = self.stage_r_tok.tolist()
        pos_list = self.stage_r_pos.tolist()

        # Check immediately preceding Tier-R block BEFORE overwriting ring (boundary-aware extraction!)
        prev_r = self._last_r_blk
        has_prev_r = (
            prev_r >= 0
            and bool(self.block_valid[prev_r])
            and int(self.block_orig_page[prev_r]) == page_id - 1
        )
        prev_toks_valid: list[int] = (
            [int(t) for t in self.slot_tok[prev_r].tolist() if t >= 0] if has_prev_r else []
        )

        # 1. Decode page text + 2-page boundary text `[prev_r + cur]` for split-safe 6+1 Typed Extraction
        page_text = ""
        pair_text = ""
        extracted_ids: list[tuple[str, str, float]] = []
        cross_ids: list[tuple[str, str, float]] = []
        pair_ids_all: list[tuple[str, str, float]] = []
        code_arts: list[tuple[str, str, float]] = []
        is_code_def: bool = False
        is_dir_page: bool = False
        dir_prio: float = 0.0
        spk_turns: list[tuple[str, str]] = []
        dec_specs: list[tuple[str, str, float]] = []
        is_dec_page: bool = False
        is_anchor_page: bool = False
        id_norms: set[str] = set()
        max_id_spec: float = 0.0
        max_rare_id_spec: float = 0.0
        max_non_spk_rare_spec: float = 0.0
        max_code_spec: float = 0.0
        if self.tokenizer is not None:
            valid_toks = [t for t in toks_list if t >= 0]
            try:
                page_text = self.tokenizer.decode(valid_toks, skip_special_tokens=True)
            except Exception:
                page_text = ""
            cur_page_norms: set[str] = set()
            cur_page_hdrs: int = 0
            if page_text:
                extracted_ids = extract_identifiers_with_spec(page_text, skip_dates=True)
                cur_page_norms = {cn for _, cn, _ in extracted_ids}
                code_arts, is_code_def = extract_code_artifacts(page_text)
                is_dir_page, dir_prio = extract_directives(page_text)
                spk_turns = extract_speaker_turns(page_text)
                dec_specs, is_dec_page = extract_decision_specs(page_text)
                hdr_matches = _STRUCT_HEADER_RE.findall(page_text)
                cur_page_hdrs = len(hdr_matches)
                if cur_page_hdrs > 0:
                    self._cur_struct_header_page = page_id
                    is_anchor_page = True
            cur_page_spks_len = len(spk_turns)
            if has_prev_r and prev_toks_valid and valid_toks:
                prev_op = int(self.block_orig_page[prev_r])
                if prev_op == self._prev_r_page_id and self._prev_r_page_id >= 0:
                    prev_text = self._prev_r_text
                    prev_norms = self._prev_r_norms
                    prev_hdrs_cached = self._prev_r_hdrs
                    prev_spks_len_cached = self._prev_r_spks_len
                else:
                    try:
                        prev_text = self.tokenizer.decode(prev_toks_valid, skip_special_tokens=True)
                    except Exception:
                        prev_text = ""
                    prev_norms = {cn for _, cn, _ in extract_identifiers_with_spec(prev_text, skip_dates=True)} if prev_text else set()
                    prev_hdrs_cached = len(_STRUCT_HEADER_RE.findall(prev_text)) if prev_text else 0
                    prev_spks_len_cached = len(extract_speaker_turns(prev_text)) if prev_text else 0
                try:
                    pair_text = self.tokenizer.decode(prev_toks_valid + valid_toks, skip_special_tokens=True)
                except Exception:
                    pair_text = ""
                if pair_text:
                    cur_norms = set(cur_page_norms)
                    pair_ids_all = extract_identifiers_with_spec(pair_text, skip_dates=True)
                    for item in pair_ids_all:
                        _raw, cn, sp = item
                        if cn not in cur_norms and cn not in prev_norms:
                            cross_ids.append(item)
                            extracted_ids.append(item)
                            cur_norms.add(cn)
                    # Cross-boundary structural header check (e.g. `[` at end of prev_r + `Session 7 | ...]` on cur_r)
                    if not is_anchor_page:
                        pair_hdrs = len(_STRUCT_HEADER_RE.findall(pair_text))
                        if pair_hdrs > prev_hdrs_cached:
                            self._cur_struct_header_page = page_id
                            is_anchor_page = True
                    # Cross-boundary speaker / code-artifact check (only new tokens spanning boundary!)
                    if not spk_turns:
                        pair_spks = extract_speaker_turns(pair_text)
                        if len(pair_spks) > prev_spks_len_cached:
                            spk_turns = pair_spks[prev_spks_len_cached:]
            self._prev_r_page_id = page_id
            self._prev_r_text = page_text
            self._prev_r_norms = cur_page_norms
            self._prev_r_hdrs = cur_page_hdrs
            self._prev_r_spks_len = cur_page_spks_len
            spk_turn_norms = {sn for _, sn in spk_turns}
            for _raw, cn, sp in extracted_ids:
                id_norms.add(cn)
                if sp > max_id_spec:
                    max_id_spec = sp
                df_prev = self.ident_dict.lookup_df(hash_str_key(cn, namespace=2))
                rare_sp = sp / (1.0 + 0.5 * float(df_prev))
                if rare_sp > max_rare_id_spec:
                    max_rare_id_spec = rare_sp
                if cn not in spk_turn_norms and rare_sp > max_non_spk_rare_spec:
                    max_non_spk_rare_spec = rare_sp
            for _raw_c, cn_c, sp_c in code_arts:
                id_norms.add(cn_c)
                if sp_c > max_code_spec:
                    max_code_spec = sp_c

        # Update deterministic Layer-A context inheritance cursors (100% chunk-invariant on 16-tok boundary!)
        page_new_speaker: bool = False
        if spk_turns:
            for spk_raw, _spk_n in spk_turns:
                prev_cnt = self.ident_dict.spk_cnt
                sid = self.ident_dict.register_speaker(spk_raw, page_id)
                if sid >= 0:
                    self._cur_speaker_id = sid
                    if self.ident_dict.spk_cnt > prev_cnt or int(self.ident_dict.spk_msg_cnt[sid]) <= 2:
                        page_new_speaker = True
        page_speaker_id = self._cur_speaker_id

        page_scope_raw = ""
        if code_arts:
            for raw_c, cn_c, sp_c in code_arts:
                if "/" in raw_c or "." in raw_c or is_code_def:
                    page_scope_raw = raw_c
                    break
            if page_scope_raw:
                scid = self.ident_dict.register_scope(page_scope_raw, page_id, is_def=False)
                if scid >= 0:
                    self._cur_scope_id = scid
                    self._cur_scope_hash = hash_str_key(page_scope_raw.lower(), namespace=6)
        page_scope_id = self._cur_scope_id

        page_dict_mask = 0
        if is_dir_page:
            page_dict_mask |= (1 << DICT_DIRECTIVE)
        if spk_turns or page_speaker_id >= 0:
            page_dict_mask |= (1 << DICT_SPEAKER)
        if code_arts or is_code_def:
            page_dict_mask |= (1 << DICT_CODE)
        if extracted_ids:
            page_dict_mask |= (1 << DICT_ENTITY)
        if dec_specs or is_dec_page:
            page_dict_mask |= (1 << DICT_DECISION)
        if is_anchor_page:
            page_dict_mask |= (1 << DICT_ANCHOR)

        # 2. Compute Carbon MAJOR-2 + CRITICAL-3 synchronized token salience u_i (including Value excess norm!)
        mean_h = (self._hnorm_sum / max(1, self._norm_cnt)) + 1e-6
        mean_k = (self._knorm_sum / max(1, self._norm_cnt)) + 1e-6
        mean_v = (self._vnorm_sum / max(1, self._norm_cnt)) + 1e-6
        N_pages = max(1, self.sealed_pages_total)

        # Map extracted identifier words back to token positions (bounded O(1) piece cache <= 4096 entries!)
        tok_id_bonus = np.zeros((P,), dtype=np.float32)
        if self.tokenizer is not None and extracted_ids:
            pcache = self._tok_piece_cache
            for s_i, tid in enumerate(toks_list):
                if tid < 0:
                    continue
                piece = pcache.get(tid)
                if piece is None:
                    try:
                        piece = self.tokenizer.decode([tid], skip_special_tokens=True).strip().lower()
                    except Exception:
                        piece = ""
                    if len(pcache) < 4096:
                        pcache[tid] = piece
                if len(piece) >= 2:
                    for _raw, cn, sp in extracted_ids:
                        if piece in cn or cn in piece:
                            tok_id_bonus[s_i] = max(tok_id_bonus[s_i], 1.5 * sp)
                            break

        tok_sal = np.zeros((P,), dtype=np.float32)
        tok_idf = np.zeros((P,), dtype=np.float32)
        for s_i, tid in enumerate(toks_list):
            if tid < 0:
                continue
            th = hash_tok_key(tid)
            df_t = self.ident_dict.lookup_df(th)
            idf_raw = math.log(1.0 + (N_pages + 1.0) / (df_t + 0.5))
            idf_norm = min(1.0, idf_raw / max(1.0, math.log(N_pages + 2.0)))
            tok_idf[s_i] = idf_norm
            h_exc = max(0.0, float(self.stage_r_hnorm[s_i]) / mean_h - 1.0)
            k_exc = max(0.0, float(self.stage_r_knorm[s_i]) / mean_k - 1.0)
            v_exc = max(0.0, float(self.stage_r_vnorm[s_i]) / mean_v - 1.0)
            # Token-only fallback identifier bonus when no tokenizer is available
            id_term = float(tok_id_bonus[s_i]) if self.tokenizer is not None else (1.8 if (df_t <= 1 and N_pages >= 8) else 0.0)
            tok_sal[s_i] = id_term + 1.0 * idf_norm + 0.5 * min(2.0, h_exc) + 0.25 * min(2.0, k_exc) + 0.25 * min(2.0, v_exc)

        # Quantize raw page KV to Zero-Cancellation Asymmetric INT8 (Carbon CRITICAL-1)
        kq, ks, kzp = _quantize_int8_per_channel_asym(self.stage_r_k)  # [L_g, Hkv, P, Dh]
        vq, vs, vzp = _quantize_int8_per_tok_asym(self.stage_r_v)
        # Content-salience-weighted causal-centered hidden vector (suppresses stopwords/chat boilerplate!)
        w_h = torch.from_numpy(np.maximum(0.15, 0.15 + tok_idf + 0.35 * np.minimum(2.0, tok_sal))).float()
        content_h = (self.stage_r_h * w_h.unsqueeze(-1)).sum(dim=0) / w_h.sum().clamp(min=1e-6)
        sem_p = F.normalize(content_h.unsqueeze(0), dim=-1, eps=1e-6)[0].to(torch.float16)

        # Compute chunk-invariant redundancy against immediately preceding Tier-R block BEFORE overwrite
        if has_prev_r:
            page_red = max(0.0, float(torch.dot(sem_p.float(), self.get_sem_iso(prev_r)).item()))
        else:
            page_red = 0.0

        # 3. Commit into Tier-R ring (promoting displaced Tier-R page -> Stage-M first!)
        dst_r = self.r_off + self.r_ptr
        if bool(self.block_valid[dst_r]):
            self._promote_r_to_m(dst_r)

        self.block_gen[dst_r] = np.uint32(int(self.block_gen[dst_r]) + 1)
        self.k_q[:, :, dst_r].copy_(kq)
        self.v_q[:, :, dst_r].copy_(vq)
        self.k_s[:, :, dst_r].copy_(ks)
        self.k_zp[:, :, dst_r].copy_(kzp)
        self.v_s[:, :, dst_r].copy_(vs)
        self.v_zp[:, :, dst_r].copy_(vzp)
        self.set_sem_iso(dst_r, sem_p)
        self.slot_pos[dst_r] = self.stage_r_pos
        self.slot_mult[dst_r] = 1
        self.slot_log_m[dst_r] = 0.0
        self.slot_sal[dst_r] = tok_sal
        self.slot_tok[dst_r] = self.stage_r_tok
        self.block_valid[dst_r] = True
        self.block_state[dst_r] = STATE_ACTIVE
        self.block_sal[dst_r] = np.float32(float(tok_sal.mean()))
        self.block_redundancy[dst_r] = np.float32(page_red)
        self.block_hits[dst_r] = 0
        self.block_span[dst_r, 0] = pos_list[0]
        self.block_span[dst_r, 1] = pos_list[-1]
        self.block_orig_page[dst_r] = page_id
        self.block_orig_page_end[dst_r] = page_id
        self.block_header_page[dst_r] = self._cur_struct_header_page
        self.block_speaker_id[dst_r] = np.int16(page_speaker_id)
        self.block_scope_id[dst_r] = np.int16(page_scope_id)
        self.block_anchor_id[dst_r] = np.int16(self._cur_anchor_id)
        self.block_dict_mask[dst_r] = np.uint8(page_dict_mask)
        self.block_primary_class[dst_r] = np.uint8(DICT_ELASTIC)
        self.block_log_m_max[dst_r] = 0.0
        self._update_sem_ctx(dst_r, self._last_r_blk)
        self._last_r_blk = dst_r
        self.r_ptr = (self.r_ptr + 1) % self.n_r
        self.r_cnt = min(self.n_r, self.r_cnt + 1)

        # 4. Decide 6+1 Typed Tier-D Verbatim Pinning (Soft Floor + Elastic Spillover + Continuation Co-Pin!)
        max_sal = float(tok_sal.max())
        is_q_page = bool((page_text and is_question_text(page_text)) or (pair_text and is_question_text(pair_text)))
        is_rev_page = (not is_q_page) and (
            (bool(page_text) and has_revision_marker(page_text))
            or (bool(pair_text) and has_revision_marker(pair_text))
        )
        allow_typed_pin = float(self.cfg.pin_salience_thresh) < 50.0
        has_named_spk_turn = bool(spk_turns) and any(
            sn not in ("user", "assistant", "human", "system", "model", "ai") for _, sn in spk_turns
        )
        # Classify primary dictionary class for Tier-D Soft-Floor routing
        pin_class = DICT_ENTITY
        typed_pin_spec = 0.0
        if allow_typed_pin and is_anchor_page:
            pin_class = DICT_ANCHOR
            typed_pin_spec = 1.65
        elif allow_typed_pin and is_dir_page:
            pin_class = DICT_DIRECTIVE
            typed_pin_spec = max(1.50, dir_prio)
        elif allow_typed_pin and (not is_q_page) and (is_code_def or max_code_spec >= 1.50):
            pin_class = DICT_CODE
            typed_pin_spec = max(1.55 if is_code_def else 0.0, max_code_spec)
        elif (not is_q_page) and (
            is_rev_page
            or (allow_typed_pin and is_dec_page and (bool(dec_specs) or bool(extracted_ids) or bool(code_arts)))
            or (allow_typed_pin and len(dec_specs) >= 1 and max_sal >= self.cfg.pin_salience_thresh * 0.85)
        ):
            pin_class = DICT_DECISION
            typed_pin_spec = max(1.45 if is_rev_page else 1.30, max_id_spec, max_code_spec)
        elif (
            allow_typed_pin
            and (not is_q_page)
            and has_named_spk_turn
            and max_non_spk_rare_spec < 1.40
            and (
                page_new_speaker
                or (max_non_spk_rare_spec < 1.00 and max_sal >= self.cfg.pin_salience_thresh * 1.15)
            )
        ):
            pin_class = DICT_SPEAKER
            typed_pin_spec = 1.35 if page_new_speaker else min(1.20, max_sal * 0.45)
        elif (not is_q_page) and (max_rare_id_spec >= 1.00):
            pin_class = DICT_ENTITY

        # High-specificity RARE code/proper-noun hit, typed class hit, cross-boundary code, or revision triggers Tier-D pin
        is_primary_pin = (
            (typed_pin_spec > 0.0)
            or (max_rare_id_spec >= 1.00 and max_sal >= self.cfg.pin_salience_thresh)
            or (max_rare_id_spec >= 1.40)
            or (is_rev_page and max(max_id_spec, max_code_spec, max((x[2] for x in pair_ids_all), default=0.0)) >= 0.70)
            or (self.tokenizer is None and max_sal >= self.cfg.pin_salience_thresh + 0.4)
        )
        # Do not pin pure questions as primary facts (except explicit structural session/date anchor headers)
        if is_q_page and not is_anchor_page:
            is_primary_pin = False

        is_cont_pin = self._pin_next_continuation
        self._pin_next_continuation = False
        if is_primary_pin:
            self._cont_chain_len = 0
        elif not is_cont_pin:
            self._cont_chain_len = 0

        # Retroactively co-pin `prev_r` into Tier-D if a high-specificity identifier spanned `prev_r | cur_r`!
        prev_d_blk = -1
        if has_prev_r and prev_r != dst_r and (not is_q_page) and self.n_d > 0:
            has_cross_hi = any(sp >= 1.10 for _, _, sp in cross_ids)
            if has_cross_hi:
                prev_ents = [hash_str_key(cn, namespace=2) for _, cn, _ in sorted(pair_ids_all or extracted_ids, key=lambda x: -x[2])[:8]]
                prev_attrs_s = extract_attribute_stems(pair_text or page_text, id_norms) if (pair_text or page_text) else []
                prev_attrs = [hash_str_key(st, namespace=3) for st in prev_attrs_s[:8]]
                prev_spec = max((sp for _, _, sp in cross_ids), default=1.25)
                prev_d_blk = self._copin_r_block_to_tier_d(
                    prev_r, prev_spec, prev_ents, prev_attrs, dict_class=pin_class
                )

        pinned_d_blk = -1
        if (is_primary_pin or is_cont_pin) and self.n_d > 0:
            eff_class = pin_class if is_primary_pin else self._prev_pin_class
            cross_bonus = 2.35 if any(sp >= 1.40 for _, _, sp in cross_ids) else 0.0
            eff_spec = max(
                typed_pin_spec,
                cross_bonus,
                max_rare_id_spec,
                max_id_spec if is_rev_page else 0.0,
                self._prev_pin_spec if is_cont_pin else 0.0,
                max_sal * 0.4,
            )
            dst_d = self._pick_tier_d_slot(eff_spec, new_kind=1, new_class=eff_class)
            if dst_d >= 0:
                dl = dst_d - self.d_off
                self.block_gen[dst_d] = np.uint32(int(self.block_gen[dst_d]) + 1)
                self.k_q[:, :, dst_d].copy_(kq)
                self.v_q[:, :, dst_d].copy_(vq)
                self.k_s[:, :, dst_d].copy_(ks)
                self.k_zp[:, :, dst_d].copy_(kzp)
                self.v_s[:, :, dst_d].copy_(vs)
                self.v_zp[:, :, dst_d].copy_(vzp)
                self.set_sem_iso(dst_d, sem_p)
                self.slot_pos[dst_d] = self.stage_r_pos
                self.slot_mult[dst_d] = 1
                self.slot_log_m[dst_d] = 0.0
                self.slot_sal[dst_d] = tok_sal
                self.slot_tok[dst_d] = self.stage_r_tok
                self.block_valid[dst_d] = True
                self.block_state[dst_d] = STATE_ACTIVE
                self.block_sal[dst_d] = np.float32(float(max_sal))
                self.block_redundancy[dst_d] = np.float32(page_red)
                self.block_hits[dst_d] = 0
                self.block_span[dst_d, 0] = pos_list[0]
                self.block_span[dst_d, 1] = pos_list[-1]
                self.block_orig_page[dst_d] = page_id
                self.block_orig_page_end[dst_d] = page_id
                self.block_header_page[dst_d] = self._cur_struct_header_page
                self.block_speaker_id[dst_d] = np.int16(page_speaker_id)
                self.block_scope_id[dst_d] = np.int16(page_scope_id)
                self.block_anchor_id[dst_d] = np.int16(self._cur_anchor_id)
                self.block_dict_mask[dst_d] = np.uint8(page_dict_mask)
                self.block_primary_class[dst_d] = np.uint8(eff_class)
                self.block_log_m_max[dst_d] = 0.0
                # Copy bidirectional semantic context from Tier-R (keeps neighbor semantics!)
                self.sem_ctx[dst_d].copy_(self.sem_ctx[dst_r])

                ent_hashes = [hash_str_key(cn, namespace=2) for _, cn, sp in sorted(extracted_ids, key=lambda x: -x[2])[:8]]
                if code_arts:
                    for _rc, cn_c, _spc in code_arts[:4]:
                        ch = hash_str_key(cn_c, namespace=2)
                        if ch not in ent_hashes and len(ent_hashes) < 8:
                            ent_hashes.append(ch)
                if is_cont_pin and self._prev_pin_ent_hashes:
                    # Only prepend parent primary hash when this page is a PURE continuation (`not is_primary_pin`)
                    # OR when the parent fact had strictly higher specificity than the new page's own IDs!
                    # Prevents a preceding ordinary page (e.g. `RAM`) from poisoning a brand-new code fact (`North-Rack-04`)!
                    if (not is_primary_pin) or (self._prev_pin_spec > max(max_rare_id_spec, max_code_spec, typed_pin_spec) + 0.15):
                        ent_hashes = list(dict.fromkeys(list(self._prev_pin_ent_hashes) + ent_hashes))[:8]
                    else:
                        ent_hashes = list(dict.fromkeys(ent_hashes + list(self._prev_pin_ent_hashes)))[:8]
                attr_stems = extract_attribute_stems(page_text, id_norms) if page_text else []
                attr_hashes = [hash_str_key(st, namespace=3) for st in attr_stems[:8]]
                if is_cont_pin and not attr_hashes:
                    attr_hashes = list(self._prev_pin_attr_hashes)
                f_hash = ent_hashes[0] if ent_hashes else 0
                # Mark as continuation (`is_cont=True`) unless this page explicitly starts a new structural/typed fact
                # (session header, directive, code definition, decision/revision, or named speaker turn).
                starts_new_fact = bool(
                    is_primary_pin
                    and (is_anchor_page or is_dir_page or is_code_def or is_dec_page or bool(spk_turns))
                )
                is_cont_flag = bool(is_cont_pin and (not starts_new_fact))
                self.ident_dict.set_tier_d_metadata(
                    dl, f_hash, ent_hashes, attr_hashes, eff_spec,
                    is_cont=is_cont_flag, kind=1, dict_class=eff_class,
                )
                pinned_d_blk = dst_d

                # Carbon MAJOR-3 + v2.4 Safe Auto Active Revision detection (bidirectional continuation & all-tier O(1)!)
                if is_rev_page:
                    pair_ent_h = [hash_str_key(cn, namespace=2) for _, cn, _ in sorted(pair_ids_all, key=lambda x: -x[2])[:8]]
                    pair_norms_all = {cn for _, cn, _ in pair_ids_all} | id_norms
                    pair_attr_stems = extract_attribute_stems(pair_text, pair_norms_all) if pair_text else []
                    pair_attr_h = [hash_str_key(st, namespace=3) for st in pair_attr_stems[:8]]
                    comb_ents = list(dict.fromkeys(ent_hashes + pair_ent_h + (self._prev_pin_ent_hashes if is_cont_pin else [])))
                    comb_attrs = list(dict.fromkeys(attr_hashes + pair_attr_h + (self._prev_pin_attr_hashes if is_cont_pin else [])))
                    comb_attr_set = set(comb_attrs)
                    old_locals = self.ident_dict.find_superseded_tier_d_locals(
                        comb_ents, comb_attrs, self.d_off, self.block_state, self.block_valid, exclude_local=dl
                    )
                    sup_ops: set[int] = set()
                    for old_dl in old_locals:
                        old_gb = self.d_off + old_dl
                        old_op = int(self.block_orig_page[old_gb])
                        # Only supersede strictly earlier blocks (never self or current revision pair!)
                        if old_op < page_id - 2:
                            sup_ops.add(old_op)
                            self.block_state[old_gb] = STATE_SUPERSEDED
                            # If matched block is itself a continuation, supersede its predecessor primary page
                            # ONLY when the predecessor also shares a revised attribute (protects unrelated
                            # co-located attributes like reservation code when only catering budget is revised!).
                            if bool(self.ident_dict.tier_d_is_cont[old_dl]) and old_op > 0:
                                pb_d = self._find_tier_d_by_orig_page(old_op - 1)
                                if pb_d >= 0 and pb_d != dst_d and int(self.block_state[pb_d]) != STATE_REVOKED:
                                    pb_attrs = {
                                        int(a)
                                        for a in self.ident_dict.tier_d_attr_hashes[pb_d - self.d_off].tolist()
                                        if int(a) != 0
                                    }
                                    if not pb_attrs.isdisjoint(comb_attr_set):
                                        self.block_state[pb_d] = STATE_SUPERSEDED
                                        sup_ops.add(old_op - 1)
                            # Also supersede attached forward continuation Tier-D block(s) of the superseded fact
                            # ONLY when `nb_d` is a pure continuation (`is_cont=True`) without introducing a new fact class!
                            for next_op in (old_op + 1, old_op + 2):
                                if next_op >= page_id - 2:
                                    break
                                nb_d = self._find_tier_d_by_orig_page(next_op)
                                if (
                                    nb_d >= 0
                                    and nb_d != dst_d
                                    and bool(self.ident_dict.tier_d_is_cont[nb_d - self.d_off])
                                    and int(self.ident_dict.tier_d_class[nb_d - self.d_off]) not in (DICT_DIRECTIVE, DICT_ANCHOR, DICT_SPEAKER)
                                ):
                                    self.block_state[nb_d] = STATE_SUPERSEDED
                                    sup_ops.add(next_op)
                                else:
                                    break
                    # All-tier O(1) revision check for unpinned Tier-R/M natural-language facts (<=4*16=64 postings!)
                    if self.tokenizer is not None and comb_ents and comb_attr_set:
                        for eh in comb_ents[:4]:
                            _, _, e_posts = self.ident_dict.query_postings(eh, self.block_gen, self.block_state)
                            for pb, _tf, p_st in e_posts:
                                if pb == dst_d or pb == dst_r or p_st != STATE_ACTIVE:
                                    continue
                                b_op0 = int(self.block_orig_page[pb])
                                b_op1 = int(self.block_orig_page_end[pb])
                                if b_op0 < 0 or b_op0 != b_op1 or b_op0 >= page_id - 2 or b_op0 in sup_ops:
                                    continue
                                p_txt = self.decode_block_text(pb)
                                if not p_txt:
                                    continue
                                p_attr_h = {hash_str_key(st, namespace=3) for st in extract_attribute_stems(p_txt, pair_norms_all)}
                                if not p_attr_h.isdisjoint(comb_attr_set):
                                    self.block_state[pb] = STATE_SUPERSEDED
                                    sup_ops.add(b_op0)
                    # Propagate STATE_SUPERSEDED conservatively: all matching single-page blocks, and multi-page
                    # coarse blocks (Tier-M/L) ONLY if ALL covered pages are superseded (preserves unrelated pages!).
                    if sup_ops:
                        for b_i in range(self.n_tot):
                            if b_i == dst_d or not bool(self.block_valid[b_i]) or int(self.block_state[b_i]) == STATE_REVOKED:
                                continue
                            b_op0 = int(self.block_orig_page[b_i])
                            b_op1 = int(self.block_orig_page_end[b_i])
                            if b_op0 < 0 or b_op0 >= page_id - 2:
                                continue
                            if b_op0 == b_op1:
                                if b_op0 in sup_ops:
                                    self.block_state[b_i] = STATE_SUPERSEDED
                            else:
                                if all(p_k in sup_ops for p_k in range(b_op0, b_op1 + 1)):
                                    self.block_state[b_i] = STATE_SUPERSEDED

                # Carbon CRITICAL-6 + v2.4: Co-pin next page `p+1` (up to 2 hops when ending mid-code/mid-sentence!)
                tail_has_id = bool(np.any(tok_id_bonus[max(0, P - 6) :] > 0.0))
                ends_clean = bool(page_text.rstrip()) and (page_text.rstrip()[-1] in ".!?\n。！？")
                if is_primary_pin and (tail_has_id or (not ends_clean)) and (eff_class != DICT_ANCHOR or ("[" in page_text and "]" not in page_text[page_text.rfind("[") :])):
                    self._pin_next_continuation = True
                    self._cont_chain_len = 1
                    self._prev_pin_ent_hashes = ent_hashes
                    self._prev_pin_attr_hashes = attr_hashes
                    self._prev_pin_spec = eff_spec
                    self._prev_pin_class = eff_class
                elif is_cont_pin and self._cont_chain_len < 2 and (not ends_clean) and tail_has_id:
                    self._pin_next_continuation = True
                    self._cont_chain_len += 1
                    self._prev_pin_ent_hashes = ent_hashes
                    self._prev_pin_attr_hashes = attr_hashes
                    self._prev_pin_spec = eff_spec
                    self._prev_pin_class = eff_class

        # 5. Register postings into 2-Split Table A (Structured, Anchor-Dispersed) & Table B (Stems/Tokens) + 4 Registries!
        reg_blk = pinned_d_blk if pinned_d_blk >= 0 else dst_r
        reg_gen = int(self.block_gen[reg_blk])

        # Update 4 Fixed Structured Registries with final `reg_blk` (preferring verbatim Tier-D!)
        page_date_hashes: list[int] = []
        if self.tokenizer is not None and page_text:
            for _raw_d, cn_d, sp_d in extract_identifiers_with_spec(page_text, skip_dates=False):
                if 0.50 <= sp_d <= 0.60:
                    page_date_hashes.append(hash_str_key(cn_d, namespace=2))

        if is_anchor_page:
            anc_dh = page_date_hashes[0] if page_date_hashes else 0
            aid = self.ident_dict.register_anchor(
                page_id, reg_blk, reg_gen, int(pos_list[0]), int(pos_list[-1]), date_hash=anc_dh
            )
            if aid >= 0:
                self._cur_anchor_id = aid
                self.block_anchor_id[dst_r] = np.int16(aid)
                if pinned_d_blk >= 0:
                    self.block_anchor_id[pinned_d_blk] = np.int16(aid)
        anc_cur = self._cur_anchor_id

        if is_dir_page:
            self.ident_dict.register_directive(
                reg_blk, reg_gen, page_id, dir_prio, scope_hash=self._cur_scope_hash
            )
        if spk_turns:
            for spk_raw, spk_n in spk_turns:
                self.ident_dict.register_speaker(spk_raw, page_id, blk_id=reg_blk, blk_gen=reg_gen)
                if spk_n not in ("user", "assistant", "human", "system", "model", "ai"):
                    self.ident_dict.register_posting(
                        hash_str_key(spk_n, namespace=2), reg_blk, reg_gen, self.block_gen,
                        tf=1, spec=0.95, state=STATE_ACTIVE, increment_df=True,
                        structured=True, anchor_id=anc_cur,
                        block_sal_arr=self.block_sal, block_hits_arr=self.block_hits,
                        block_orig_page_arr=self.block_orig_page, block_tier_arr=self.block_tier,
                    )
        if code_arts and is_code_def:
            for raw_c, _cn_c, _sp_c in code_arts[:4]:
                self.ident_dict.register_scope(raw_c, page_id, blk_id=reg_blk, blk_gen=reg_gen, is_def=True)

        _post_kw = dict(
            block_sal_arr=self.block_sal,
            block_hits_arr=self.block_hits,
            block_orig_page_arr=self.block_orig_page,
            block_tier_arr=self.block_tier,
        )

        # Table A (Structured): extracted string identifiers + cross-boundary IDs
        for _raw, cn, sp in extracted_ids[:10]:
            sh = hash_str_key(cn, namespace=2)
            self.ident_dict.register_posting(
                sh, reg_blk, reg_gen, self.block_gen, tf=1, spec=sp, state=STATE_ACTIVE, increment_df=True,
                structured=True, anchor_id=anc_cur, **_post_kw
            )
            if prev_d_blk >= 0 and any(c_cn == cn for _, c_cn, _ in cross_ids):
                self.ident_dict.register_posting(
                    sh, prev_d_blk, int(self.block_gen[prev_d_blk]), self.block_gen, tf=1, spec=sp,
                    state=STATE_ACTIVE, increment_df=False, structured=True, anchor_id=anc_cur, **_post_kw
                )
            if "-" in cn:
                for part in cn.split("-"):
                    if len(part) >= 3 and part not in ("the", "for", "and"):
                        ph = hash_str_key(part, namespace=2)
                        self.ident_dict.register_posting(
                            ph, reg_blk, reg_gen, self.block_gen, tf=1, spec=sp * 0.85, state=STATE_ACTIVE,
                            increment_df=True, structured=True, anchor_id=anc_cur, **_post_kw
                        )

        # Table A (Structured): Code artifacts (paths, snake_case, camelCase, ::, --flags, env vars)
        for _raw_c, cn_c, sp_c in code_arts[:10]:
            ch = hash_str_key(cn_c, namespace=2)
            self.ident_dict.register_posting(
                ch, reg_blk, reg_gen, self.block_gen, tf=1, spec=sp_c, state=STATE_ACTIVE,
                increment_df=True, structured=True, anchor_id=anc_cur, **_post_kw
            )

        # Table A (Structured): Decision / Numeric+Unit specs (`ns=4`)
        for _raw_d, cn_d, sp_d in dec_specs[:8]:
            nh = hash_str_key(cn_d, namespace=4)
            self.ident_dict.register_posting(
                nh, reg_blk, reg_gen, self.block_gen, tf=1, spec=sp_d, state=STATE_ACTIVE,
                increment_df=True, structured=True, anchor_id=anc_cur, **_post_kw
            )

        # Table A (Structured): Temporal/date terms (never triggers Tier-D entity pin!)
        for dh in page_date_hashes:
            self.ident_dict.register_posting(
                dh, reg_blk, reg_gen, self.block_gen,
                tf=1, spec=0.55, state=STATE_ACTIVE, increment_df=True,
                structured=True, anchor_id=anc_cur, **_post_kw
            )

        # Table B (General Stems): lowercase/CJK content stems (`namespace=3`, isolated from Table A!)
        ep_stem_items: list[tuple[int, float]] = []
        for _raw, cn, sp in extracted_ids[:8]:
            sh = hash_str_key(cn, namespace=2)
            df_e = self.ident_dict.lookup_df(sh)
            idf_e = math.log(1.0 + (N_pages + 1.0) / (df_e + 0.5))
            ep_stem_items.append((sh, float(sp) * idf_e))
        if self.tokenizer is not None and page_text:
            c_stems = extract_content_stems(page_text, id_norms)
            c_stems.sort(key=lambda st: (self.ident_dict.lookup_df(hash_str_key(st, namespace=3)), -len(st), st))
            for cst in c_stems[:16]:
                csh = hash_str_key(cst, namespace=3)
                self.ident_dict.register_posting(
                    csh, reg_blk, reg_gen, self.block_gen,
                    tf=1, spec=0.40, state=STATE_ACTIVE, increment_df=True,
                    structured=False, **_post_kw
                )
                df_c = self.ident_dict.lookup_df(csh)
                idf_c = math.log(1.0 + (N_pages + 1.0) / (df_c + 0.5))
                ep_stem_items.append((csh, 0.70 * idf_c))

        # 6. Update Compact Episode / Topic-Direction Gist Bank (strictly O(1), chunk-size invariant!)
        if self.cfg.enable_episode_gist:
            self.episode_bank.ingest_sealed_page(
                page_id=page_id,
                start_pos=int(pos_list[0]),
                end_pos=int(pos_list[-1]),
                content_h_vec=content_h,
                page_salience=float(tok_sal.mean()),
                page_text=page_text,
                stem_items=ep_stem_items,
                date_hashes=page_date_hashes,
            )

        # Table B (Raw Tokens): unique tokens in this page (physically isolated from Table A!)
        uniq_tok_tf: dict[int, int] = {}
        uniq_tok_sal: dict[int, float] = {}
        for s_i, tid in enumerate(toks_list):
            if tid < 0:
                continue
            uniq_tok_tf[tid] = uniq_tok_tf.get(tid, 0) + 1
            if float(tok_sal[s_i]) > uniq_tok_sal.get(tid, -1.0):
                uniq_tok_sal[tid] = float(tok_sal[s_i])
        top_tids = sorted(uniq_tok_sal.items(), key=lambda kv: (-kv[1], kv[0]))[:P]
        for tid, sal_v in top_tids:
            th = hash_tok_key(tid)
            self.ident_dict.register_posting(
                th, reg_blk, reg_gen, self.block_gen,
                tf=uniq_tok_tf[tid], spec=min(1.5, max(0.35, sal_v * 0.5)),
                state=STATE_ACTIVE, increment_df=True, structured=False, **_post_kw
            )

    def ingest_evicted_tokens(
        self,
        k_ev: torch.Tensor,      # [L_g, Hkv, n_ev, Dh] fp32/bf16 CPU
        v_ev: torch.Tensor,      # [L_g, Hkv, n_ev, Dh] fp32/bf16 CPU
        h_ev: torch.Tensor,      # [n_ev, D] fp16/fp32 CPU (causal-centered 70% hidden)
        tok_ids: list[int],      # [n_ev]
        start_pos: int,          # logical abs_pos of index 0
    ) -> None:
        """Chunk-invariant ingestion of newly evicted tokens into `stage_r -> R -> M -> L & D`."""
        n_ev = len(tok_ids)
        if n_ev <= 0:
            return
        kf = k_ev.float()
        vf = v_ev.float()
        hf = h_ev.float()
        # Mean key & value norms across all (L_g, Hkv) for each evicted token
        kn = kf.norm(dim=-1).mean(dim=(0, 1)).numpy()  # [n_ev]
        vn = vf.norm(dim=-1).mean(dim=(0, 1)).numpy()  # [n_ev]
        hn = hf.norm(dim=-1).numpy()                   # [n_ev]

        # Contiguous page-slice bulk ingestion (100% bit-identical to 1-tok loop, 16x fewer copy_ calls!)
        tok_arr = np.asarray(tok_ids, dtype=np.int32)
        pos_arr = np.arange(start_pos, start_pos + n_ev, dtype=np.int64)
        i = 0
        P = self.P
        while i < n_ev:
            si = self.stage_r_len
            take = min(P - si, n_ev - i)
            j = i + take
            self._hnorm_sum += float(hn[i:j].sum())
            self._knorm_sum += float(kn[i:j].sum())
            self._vnorm_sum += float(vn[i:j].sum())
            self._norm_cnt += take

            self.stage_r_k[:, :, si : si + take, :].copy_(kf[:, :, i:j, :])
            self.stage_r_v[:, :, si : si + take, :].copy_(vf[:, :, i:j, :])
            self.stage_r_h[si : si + take].copy_(hf[i:j])
            self.stage_r_hnorm[si : si + take] = hn[i:j]
            self.stage_r_knorm[si : si + take] = kn[i:j]
            self.stage_r_vnorm[si : si + take] = vn[i:j]
            self.stage_r_pos[si : si + take] = pos_arr[i:j]
            self.stage_r_tok[si : si + take] = tok_arr[i:j]
            self.stage_r_len = si + take
            self.committed_evicted_tokens += take
            i = j

            if self.stage_r_len == P:
                self._seal_stage_r_page()
                self.stage_r_len = 0

    def revoke_by_text_or_entity(self, entity_or_phrase: str) -> int:
        """Marks ALL blocks (across Tier-D and Tier-R/M/L) matching `entity_or_phrase` as `STATE_REVOKED (11)`."""
        ids = extract_identifiers_with_spec(entity_or_phrase, skip_dates=False)
        target_hashes = [hash_str_key(cn, namespace=2) for _, cn, _ in ids]
        if not target_hashes:
            target_hashes = [hash_str_key(entity_or_phrase.strip().lower(), namespace=2)]
        q_low = entity_or_phrase.strip().lower()
        revoked_blks: set[int] = set()

        for h64 in target_hashes:
            _, _, posts = self.ident_dict.query_postings(h64, self.block_gen, self.block_state)
            for pb, _tf, _st in posts:
                revoked_blks.add(pb)
                # Also revoke any sibling block sharing the exact same orig_page (Tier-D <-> Tier-R pair!)
                op = int(self.block_orig_page[pb])
                if op >= 0:
                    for b_i in range(self.n_tot):
                        if bool(self.block_valid[b_i]) and int(self.block_orig_page[b_i]) <= op <= int(self.block_orig_page_end[b_i]):
                            revoked_blks.add(b_i)

        # Fallback scan over Tier-D & Tier-R decoded text (fixed O(N_R + N_D) <= 512 blocks!)
        if self.tokenizer is not None and q_low:
            for b_i in range(self.n_tot):
                if not bool(self.block_valid[b_i]) or int(self.block_state[b_i]) == STATE_REVOKED:
                    continue
                if int(self.block_tier[b_i]) in (TIER_R, TIER_D):
                    txt = self.decode_block_text(b_i).lower()
                    if q_low in txt:
                        revoked_blks.add(b_i)

        for b_i in revoked_blks:
            self.block_state[b_i] = STATE_REVOKED
        return len(revoked_blks)

    def decode_block_text(self, blk_id: int) -> str:
        if self.tokenizer is None or blk_id < 0 or blk_id >= self.n_tot:
            return ""
        toks = [int(t) for t in self.slot_tok[blk_id].tolist() if t >= 0]
        if not toks:
            return ""
        try:
            return self.tokenizer.decode(toks, skip_special_tokens=True)
        except Exception:
            return ""

    def gather_layer_head_keys_fp32(
        self,
        layer_local_idx: int,
        h: int,
        flat_slots: torch.Tensor,  # [N] CPU long in `[0, n_tot*P + stage_r_len)`
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(keys_fp32 [N, Dh], log_m_fp32 [N])` for flat physical slot indices."""
        n = int(flat_slots.numel())
        if n == 0:
            return torch.empty((0, self.dh), dtype=torch.float32), torch.empty((0,), dtype=torch.float32)
        base_tail = self.n_tot * self.P
        is_tail = flat_slots >= base_tail
        out_k = torch.empty((n, self.dh), dtype=torch.float32)
        out_lm = torch.zeros((n,), dtype=torch.float32)
        if torch.any(~is_tail):
            main_idx = flat_slots[~is_tail]
            blk_ids = torch.div(main_idx, self.P, rounding_mode="floor")
            s_offs = main_idx - blk_ids * self.P
            kq_h = self.k_q[layer_local_idx, h]  # [N_tot, P, Dh]
            ks_h = self.k_s[layer_local_idx, h]  # [N_tot, 1, Dh]
            kzp_h = self.k_zp[layer_local_idx, h]  # [N_tot, 1, Dh]
            out_k[~is_tail] = kq_h[blk_ids, s_offs].float() * ks_h[blk_ids, 0].float() + kzp_h[blk_ids, 0].float()
            out_lm[~is_tail] = torch.from_numpy(self.slot_log_m[blk_ids.numpy(), s_offs.numpy()])
        if torch.any(is_tail):
            t_offs = flat_slots[is_tail] - base_tail
            out_k[is_tail] = self.stage_r_k[layer_local_idx, h, t_offs]
            out_lm[is_tail] = 0.0
        return out_k, out_lm

    def gather_layer_head_kv_with_meta(
        self,
        layer_local_idx: int,
        h: int,
        flat_slots: torch.Tensor,  # [N] CPU long
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """Returns `(K [N, Dh], V [N, Dh], log_m [N] fp32, slot_pos [N] int64, blk_ids [N] int64)`."""
        n = int(flat_slots.numel())
        if n == 0:
            e = torch.empty((0, self.dh), dtype=out_dtype)
            return e, e, torch.empty((0,), dtype=torch.float32), np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
        base_tail = self.n_tot * self.P
        is_tail = flat_slots >= base_tail
        out_k = torch.empty((n, self.dh), dtype=out_dtype)
        out_v = torch.empty((n, self.dh), dtype=out_dtype)
        out_lm = torch.zeros((n,), dtype=torch.float32)
        out_pos = np.empty((n,), dtype=np.int64)
        out_blk = np.full((n,), -1, dtype=np.int64)

        if torch.any(~is_tail):
            m_mask = (~is_tail).numpy()
            main_idx = flat_slots[~is_tail]
            blk_ids = torch.div(main_idx, self.P, rounding_mode="floor")
            s_offs = main_idx - blk_ids * self.P
            bn = blk_ids.numpy()
            sn = s_offs.numpy()
            kq_h = self.k_q[layer_local_idx, h]
            ks_h = self.k_s[layer_local_idx, h]
            kzp_h = self.k_zp[layer_local_idx, h]
            vq_h = self.v_q[layer_local_idx, h]
            vs_h = self.v_s[layer_local_idx, h]
            vzp_h = self.v_zp[layer_local_idx, h]
            out_k[~is_tail] = (kq_h[blk_ids, s_offs].float() * ks_h[blk_ids, 0].float() + kzp_h[blk_ids, 0].float()).to(out_dtype)
            out_v[~is_tail] = (vq_h[blk_ids, s_offs].float() * vs_h[blk_ids, s_offs].float() + vzp_h[blk_ids, s_offs].float()).to(out_dtype)
            out_lm[~is_tail] = torch.from_numpy(self.slot_log_m[bn, sn])
            out_pos[m_mask] = self.slot_pos[bn, sn]
            out_blk[m_mask] = bn
        if torch.any(is_tail):
            t_mask = is_tail.numpy()
            t_offs = flat_slots[is_tail] - base_tail
            tn = t_offs.numpy()
            out_k[is_tail] = self.stage_r_k[layer_local_idx, h, t_offs].to(out_dtype)
            out_v[is_tail] = self.stage_r_v[layer_local_idx, h, t_offs].to(out_dtype)
            out_lm[is_tail] = 0.0
            out_pos[t_mask] = self.stage_r_pos[tn]
            out_blk[t_mask] = self.n_tot  # virtual tail block id
        return out_k, out_v, out_lm, out_pos, out_blk
