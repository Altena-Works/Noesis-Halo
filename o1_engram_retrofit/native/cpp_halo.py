"""Zero-copy ctypes bindings for the native C++17 Noesis-Halo v2 Strict Total-O(1) Core.

Directly wraps `cpp/include/llama-noesis-halo.h` (`noesis_halo_core.dll` / `.so` / `.dylib`):
  - Single Source of Truth shared with `llama.cpp-noesis` (500M Tier-XL, FP64 Cody-Waite RoPE,
    Epoch Rebase, ACT-R Priority Decay, 8-Way BoundedDict, EpisodeGist, Adaptive Per-Turn TBCR).
  - Releases Python GIL automatically during every C++ call.
  - Accepts `torch.Tensor` and `numpy.ndarray` directly with zero extra Python loops.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

from o1_engram_retrofit.native._loader import load_native_library

# Priority class constants matching `llama_noesis_priority_class`
PRIO_P0_USER = 0
PRIO_P1_TERM = 1
PRIO_P2_NORMAL = 2
PRIO_P3_CASUAL = 3
PRIO_AUTO = 255

# Routing regime constants matching `llama_noesis_routing_regime`
REGIME_CSR = 0
REGIME_PEAKED = 1
REGIME_FLAT_HYBRID = 2
REGIME_ABSTAINED = 3


class NativeHaloConfig(ctypes.Structure):
    _fields_ = [
        ("window_size", ctypes.c_int32),
        ("sink_size", ctypes.c_int32),
        ("system_prefix_slots", ctypes.c_int32),
        ("recall_slots", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("n_recent_blocks", ctypes.c_int32),
        ("n_mid_blocks", ctypes.c_int32),
        ("n_long_blocks", ctypes.c_int32),
        ("n_dict_blocks", ctypes.c_int32),
        ("mid_anchors", ctypes.c_int32),
        ("long_anchors", ctypes.c_int32),
        ("dict_max_keys", ctypes.c_int32),
        ("dict_max_postings", ctypes.c_int32),
        ("pin_salience_thresh", ctypes.c_float),
        ("n_episodes", ctypes.c_int32),
        ("enable_episode_gist", ctypes.c_bool),
        ("episode_max_pages", ctypes.c_int32),
        ("episode_shift_cos", ctypes.c_float),
        ("gamma_prev", ctypes.c_float),
        ("gamma_next", ctypes.c_float),
        ("alpha_soft_id", ctypes.c_float),
        ("beta_superseded", ctypes.c_float),
        ("tau_rel", ctypes.c_float),
        ("tau_swap", ctypes.c_float),
        ("tau_alt", ctypes.c_float),
        ("tau_peak_delta5", ctypes.c_float),
        ("tau_peak_conf", ctypes.c_float),
        ("k_blk_peaked", ctypes.c_int32),
        ("k_blk_flat", ctypes.c_int32),
        ("eta_time_flat", ctypes.c_float),
        ("enable_log_mult_bias", ctypes.c_bool),
        ("enable_phase_aligned_coarsening", ctypes.c_bool),
        ("rope_interleaved", ctypes.c_bool),
        ("rephase_recall_beyond", ctypes.c_int32),
        ("n_xl_blocks", ctypes.c_int32),
        ("xl_anchors", ctypes.c_int32),
        ("idf_window_pages", ctypes.c_int32),
        ("dk_reset_pages", ctypes.c_int32),
        ("ema_warmup_tokens", ctypes.c_int32),
        ("decay_tau_pages", ctypes.c_float),
        ("beta_decay_p0", ctypes.c_float),
        ("beta_decay_p1", ctypes.c_float),
        ("beta_decay_p2", ctypes.c_float),
        ("beta_decay_p3", ctypes.c_float),
        ("hit_decay_pages", ctypes.c_float),
        ("enable_priority_decay", ctypes.c_bool),
    ]


class NativeHaloMetrics(ctypes.Structure):
    _fields_ = [
        ("host_bytes", ctypes.c_size_t),
        ("gpu_kv_est_bytes", ctypes.c_size_t),
        ("committed_evicted_tokens", ctypes.c_int64),
        ("sealed_pages_total", ctypes.c_int64),
        ("r_cnt", ctypes.c_int32),
        ("m_cnt", ctypes.c_int32),
        ("l_cnt", ctypes.c_int32),
        ("d_cnt", ctypes.c_int32),
        ("turn_idx", ctypes.c_int32),
        ("last_route_ms", ctypes.c_double),
        ("last_regime", ctypes.c_int32),
        ("last_abstained", ctypes.c_bool),
        ("last_used_continuity", ctypes.c_bool),
        ("gist_encoder_attached", ctypes.c_bool),
        ("gist_d_vec", ctypes.c_int32),
        ("xl_cnt", ctypes.c_int32),
        ("d_p0_cnt", ctypes.c_int32),
        ("d_p1_cnt", ctypes.c_int32),
        ("p0_pages_total", ctypes.c_int64),
        ("p1_pages_total", ctypes.c_int64),
        ("p3_pages_total", ctypes.c_int64),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class NativeHaloRouteResult(ctypes.Structure):
    _fields_ = [
        ("regime", ctypes.c_int32),
        ("abstained", ctypes.c_bool),
        ("used_turn_continuity", ctypes.c_bool),
        ("k_slots_cap", ctypes.c_int32),
        ("forced_max_frac", ctypes.c_float),
        ("max_raw", ctypes.c_float),
        ("top_adj", ctypes.c_float),
        ("delta5", ctypes.c_float),
        ("n_blocks", ctypes.c_int32),
        ("blocks", ctypes.c_int32 * 64),
        ("tiers", ctypes.c_int32 * 64),
        ("reason", ctypes.c_char * 128),
    ]

    def block_list(self) -> list[int]:
        return [int(self.blocks[i]) for i in range(max(0, min(64, int(self.n_blocks))))]

    def tier_list(self) -> list[int]:
        return [int(self.tiers[i]) for i in range(max(0, min(64, int(self.n_blocks))))]

    def reason_str(self) -> str:
        return bytes(self.reason).split(b"\x00", 1)[0].decode("utf-8", errors="replace")


_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_INIT = False


def get_cpp_halo_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH, _LIB_INIT
    if _LIB_INIT:
        return _LIB
    _LIB_INIT = True
    lib, path = load_native_library("noesis_halo_core")
    _LIB_PATH = path
    if lib is None:
        _LIB = None
        return None

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_void_p = ctypes.c_void_p

    lib.llama_noesis_halo_default_config.argtypes = []
    lib.llama_noesis_halo_default_config.restype = NativeHaloConfig

    lib.llama_noesis_halo_effective_sink_size.argtypes = [ctypes.POINTER(NativeHaloConfig)]
    lib.llama_noesis_halo_effective_sink_size.restype = ctypes.c_int32

    lib.llama_noesis_halo_init.argtypes = [
        ctypes.POINTER(NativeHaloConfig),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, ctypes.c_int32,
    ]
    lib.llama_noesis_halo_init.restype = c_void_p

    lib.llama_noesis_halo_free.argtypes = [c_void_p]
    lib.llama_noesis_halo_free.restype = None

    lib.llama_noesis_halo_reset.argtypes = [c_void_p]
    lib.llama_noesis_halo_reset.restype = None

    lib.llama_noesis_halo_reset_turn_state.argtypes = [c_void_p]
    lib.llama_noesis_halo_reset_turn_state.restype = None

    lib.llama_noesis_halo_set_rope_freq_base.argtypes = [c_void_p, ctypes.c_double]
    lib.llama_noesis_halo_set_rope_freq_base.restype = None

    lib.llama_noesis_halo_rotate_k_f32.argtypes = [c_void_p, c_f32_p, ctypes.c_int32, ctypes.c_int64]
    lib.llama_noesis_halo_rotate_k_f32.restype = None

    lib.llama_noesis_halo_ingest_evicted_ex.argtypes = [
        c_void_p, c_f32_p, c_f32_p, c_f32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int64, ctypes.c_char_p, ctypes.c_uint8,
    ]
    lib.llama_noesis_halo_ingest_evicted_ex.restype = None

    lib.llama_noesis_halo_route_turn.argtypes = [
        c_void_p, c_i32_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_char_p, c_f32_p, c_f32_p, ctypes.c_bool,
        ctypes.POINTER(NativeHaloRouteResult),
    ]
    lib.llama_noesis_halo_route_turn.restype = None

    lib.llama_noesis_halo_gather_blocks_kv_epoch.argtypes = [
        c_void_p, ctypes.c_int32, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        c_f32_p, c_f32_p, c_f32_p, c_i64_p,
    ]
    lib.llama_noesis_halo_gather_blocks_kv_epoch.restype = ctypes.c_int32

    lib.llama_noesis_halo_inject_log_mult_mask_f32.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f32_p, ctypes.c_int32,
    ]
    lib.llama_noesis_halo_inject_log_mult_mask_f32.restype = None

    lib.llama_noesis_halo_set_gist_encoder.argtypes = [
        c_void_p, ctypes.c_int32, ctypes.c_int32, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.llama_noesis_halo_set_gist_encoder.restype = ctypes.c_bool

    lib.llama_noesis_halo_load_gist_safetensors.argtypes = [c_void_p, ctypes.c_char_p]
    lib.llama_noesis_halo_load_gist_safetensors.restype = ctypes.c_bool

    lib.llama_noesis_halo_project_gist.argtypes = [c_void_p, c_f32_p, c_f32_p, ctypes.c_int32]
    lib.llama_noesis_halo_project_gist.restype = ctypes.c_int32

    lib.llama_noesis_halo_revoke.argtypes = [c_void_p, ctypes.c_char_p]
    lib.llama_noesis_halo_revoke.restype = ctypes.c_int32

    lib.llama_noesis_halo_get_metrics.argtypes = [c_void_p]
    lib.llama_noesis_halo_get_metrics.restype = NativeHaloMetrics

    lib.llama_noesis_halo_verify_invariants.argtypes = [c_void_p]
    lib.llama_noesis_halo_verify_invariants.restype = ctypes.c_bool

    _LIB = lib
    return _LIB


def cpp_halo_available() -> bool:
    return get_cpp_halo_lib() is not None


def _as_f32_cpu_contig(x: torch.Tensor | np.ndarray | None) -> tuple[Any, ctypes.POINTER(ctypes.c_float) | None]:
    if x is None:
        return None, None
    if isinstance(x, torch.Tensor):
        t = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        return t, ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _as_i32_cpu_contig(x: torch.Tensor | np.ndarray | list[int] | None) -> tuple[Any, ctypes.POINTER(ctypes.c_int32) | None, int]:
    if x is None:
        return None, None, 0
    if isinstance(x, torch.Tensor):
        t = x.detach().to(device="cpu", dtype=torch.int32).contiguous()
        return t, ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int32)), int(t.numel())
    arr = np.ascontiguousarray(x, dtype=np.int32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(arr.size)


class NativeNoesisHaloCtx:
    """High-level Python/PyTorch wrapper over the C++17 `llama_noesis_halo_ctx` engine."""

    def __init__(
        self,
        n_global_layers: int,
        n_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        *,
        config: NativeHaloConfig | None = None,
        inv_freq: torch.Tensor | np.ndarray | None = None,
        rotary_dim: int = 0,
        rope_freq_base: float | None = None,
    ) -> None:
        lib = get_cpp_halo_lib()
        if lib is None:
            raise RuntimeError(
                "Native C++17 `noesis_halo_core` library not found. Run `python scripts/build_native.py`."
            )
        self._lib = lib
        self.cfg = lib.llama_noesis_halo_default_config() if config is None else config
        self.n_global_layers = int(n_global_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)

        inv_keep, inv_ptr = _as_f32_cpu_contig(inv_freq)
        rdim = int(rotary_dim) if rotary_dim > 0 else (int(inv_keep.numel() * 2) if isinstance(inv_keep, torch.Tensor) else (int(inv_keep.size * 2) if inv_keep is not None else 0))

        ptr = lib.llama_noesis_halo_init(
            ctypes.byref(self.cfg),
            self.n_global_layers,
            self.n_kv_heads,
            self.head_dim,
            self.hidden_size,
            inv_ptr,
            rdim,
        )
        if not ptr:
            raise RuntimeError("llama_noesis_halo_init returned NULL")
        self._ptr: ctypes.c_void_p | None = ctypes.c_void_p(ptr)
        if rope_freq_base is not None:
            self.set_rope_freq_base(rope_freq_base)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.llama_noesis_halo_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        self._lib.llama_noesis_halo_reset(self._ptr)

    def reset_turn_state(self) -> None:
        self._lib.llama_noesis_halo_reset_turn_state(self._ptr)

    def set_rope_freq_base(self, freq_base: float) -> None:
        self._lib.llama_noesis_halo_set_rope_freq_base(self._ptr, float(freq_base))

    def rotate_k_inplace(self, k: torch.Tensor, delta_pos: int) -> torch.Tensor:
        """Applies exact FP64 Cody-Waite RoPE rotation in-place to CPU FP32 `[..., head_dim]` keys."""
        assert k.device.type == "cpu" and k.dtype == torch.float32 and k.is_contiguous()
        n_slots = int(k.numel() // self.head_dim)
        self._lib.llama_noesis_halo_rotate_k_f32(
            self._ptr,
            ctypes.cast(k.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            n_slots,
            int(delta_pos),
        )
        return k

    def ingest_evicted(
        self,
        k_ev: torch.Tensor | np.ndarray,
        v_ev: torch.Tensor | np.ndarray,
        h_ev: torch.Tensor | np.ndarray | None,
        tok_ids: torch.Tensor | np.ndarray | list[int],
        start_pos: int,
        utf8_text: str | None = None,
        priority_hint: int = PRIO_AUTO,
    ) -> None:
        """Ingests `n_ev` evicted tokens (`k_ev`/`v_ev`: `[L_g, Hkv, n_ev, Dh]`, `h_ev`: `[n_ev, D]`)."""
        k_keep, k_ptr = _as_f32_cpu_contig(k_ev)
        v_keep, v_ptr = _as_f32_cpu_contig(v_ev)
        h_keep, h_ptr = _as_f32_cpu_contig(h_ev)
        t_keep, t_ptr, n_ev = _as_i32_cpu_contig(tok_ids)
        txt = utf8_text.encode("utf-8", errors="ignore") if utf8_text is not None else None
        self._lib.llama_noesis_halo_ingest_evicted_ex(
            self._ptr, k_ptr, v_ptr, h_ptr, t_ptr,
            int(n_ev), int(start_pos), txt, int(priority_hint),
        )
        _ = (k_keep, v_keep, h_keep, t_keep)

    def route_turn(
        self,
        query_tokens: torch.Tensor | np.ndarray | list[int],
        t0: int,
        *,
        query_text: str | None = None,
        query_hidden: torch.Tensor | np.ndarray | None = None,
        query_q: torch.Tensor | np.ndarray | None = None,
        commit_turn_state: bool = True,
    ) -> NativeHaloRouteResult:
        t_keep, t_ptr, n_q = _as_i32_cpu_contig(query_tokens)
        h_keep, h_ptr = _as_f32_cpu_contig(query_hidden)
        q_keep, q_ptr = _as_f32_cpu_contig(query_q)
        txt = query_text.encode("utf-8", errors="ignore") if query_text is not None else None
        res = NativeHaloRouteResult()
        self._lib.llama_noesis_halo_route_turn(
            self._ptr, t_ptr, int(n_q), int(t0), txt, h_ptr, q_ptr, bool(commit_turn_state), ctypes.byref(res)
        )
        _ = (t_keep, h_keep, q_keep)
        return res

    def gather_blocks_kv(
        self,
        layer_idx: int,
        head_idx: int,
        block_ids: list[int] | np.ndarray | torch.Tensor,
        t0_logical: int,
        *,
        pos_epoch_offset: int = 0,
        max_slots: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_keep, b_ptr, n_blk = _as_i32_cpu_contig(block_ids)
        cap = int(self.cfg.recall_slots if max_slots is None else max_slots)
        out_k = torch.empty((cap, self.head_dim), dtype=torch.float32)
        out_v = torch.empty((cap, self.head_dim), dtype=torch.float32)
        out_lm = torch.empty((cap,), dtype=torch.float32)
        out_pos = torch.empty((cap,), dtype=torch.int64)
        n = int(self._lib.llama_noesis_halo_gather_blocks_kv_epoch(
            self._ptr,
            int(layer_idx),
            int(head_idx),
            b_ptr,
            int(n_blk),
            int(t0_logical),
            int(pos_epoch_offset),
            cap,
            ctypes.cast(out_k.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_v.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_lm.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_pos.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        ))
        _ = b_keep
        return out_k[:n], out_v[:n], out_lm[:n], out_pos[:n]

    def set_gist_encoder(
        self,
        mu_bg: torch.Tensor | np.ndarray,
        whiten_proj: torch.Tensor | np.ndarray,
        res_a: torch.Tensor | np.ndarray,
        res_b: torch.Tensor | np.ndarray,
    ) -> bool:
        m_k, m_p = _as_f32_cpu_contig(mu_bg)
        w_k, w_p = _as_f32_cpu_contig(whiten_proj)
        a_k, a_p = _as_f32_cpu_contig(res_a)
        b_k, b_p = _as_f32_cpu_contig(res_b)
        d_gist = int(whiten_proj.shape[0])
        d_mid = int(res_a.shape[0])
        ok = bool(self._lib.llama_noesis_halo_set_gist_encoder(self._ptr, d_gist, d_mid, m_p, w_p, a_p, b_p))
        _ = (m_k, w_k, a_k, b_k)
        return ok

    def load_gist_safetensors(self, path: str | Path) -> bool:
        return bool(self._lib.llama_noesis_halo_load_gist_safetensors(self._ptr, str(path).encode("utf-8")))

    def revoke(self, entity: str) -> int:
        return int(self._lib.llama_noesis_halo_revoke(self._ptr, entity.encode("utf-8")))

    def get_metrics(self) -> NativeHaloMetrics:
        return self._lib.llama_noesis_halo_get_metrics(self._ptr)

    def verify_invariants(self) -> bool:
        return bool(self._lib.llama_noesis_halo_verify_invariants(self._ptr))
