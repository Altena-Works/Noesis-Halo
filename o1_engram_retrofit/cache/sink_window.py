"""SinkWindowLayer(CacheLayerMixin) & SinkWindowCache(DynamicCache) for transformers 5.20.2.

Enforces strict O(1) GPU KV cache on full_attention layers while preserving Native SWA
(DynamicSlidingWindowLayer) and Native Linear/SSM (LinearAttentionLayer) layers untouched.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers.cache_utils import CacheLayerMixin, DynamicCache

from o1_engram_retrofit.cache.positions import extract_full_attention_inv_freq, rephase_keys_fp32
from o1_engram_retrofit.profile import ArchitectureProfile


class SinkWindowLayer(CacheLayerMixin):
    """Fixed O(1)-VRAM Sink + Sliding-Window KV layer for Global Softmax Attention.

    Invariants:
      - `is_sliding = False` (Carbon CRITICAL-3)
      - `get_seq_length()` returns cumulative tokens seen (`absolute_seen`)
      - `get_max_length()` returns `sink_size + window_size`
      - Persistent GPU buffers never reallocate or grow with sequence length
      - Optional Carbon MAJOR-3 Sink-Only FP32 chunk-constant RoPE rephasing when `t_0 >= W + S`
    """

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(
        self,
        window_size: int = 512,
        sink_size: int = 4,
        rephase_sink: bool = False,
        inv_freq: torch.Tensor | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if sink_size < 0:
            raise ValueError(f"sink_size must be >= 0, got {sink_size}")

        self.window_size = int(window_size)
        self.sink_size = int(sink_size)
        self.rephase_sink = bool(rephase_sink)
        self.inv_freq = inv_freq
        self.rotary_dim = rotary_dim

        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.sink_k_fp32_origin: torch.Tensor | None = None
        self.ring_k: torch.Tensor | None = None
        self.ring_v: torch.Tensor | None = None

        self.cumulative_length: int = 0
        self.ring_ptr: int = 0
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        B, Hkv, _, Dh = key_states.shape
        self.device = key_states.device
        self.dtype = key_states.dtype

        if self.sink_size > 0:
            self.sink_k = torch.zeros((B, Hkv, self.sink_size, Dh), dtype=self.dtype, device=self.device)
            self.sink_v = torch.zeros((B, Hkv, self.sink_size, Dh), dtype=self.dtype, device=self.device)
            self.sink_k_fp32_origin = torch.zeros((B, Hkv, self.sink_size, Dh), dtype=torch.float32, device=self.device)
        else:
            self.sink_k = None
            self.sink_v = None
            self.sink_k_fp32_origin = None

        self.ring_k = torch.zeros((B, Hkv, self.window_size, Dh), dtype=self.dtype, device=self.device)
        self.ring_v = torch.zeros((B, Hkv, self.window_size, Dh), dtype=self.dtype, device=self.device)
        # Keep `.keys` / `.values` attributes pointing to resident buffers for CacheLayerMixin compatibility
        self.keys = self.ring_k
        self.values = self.ring_v
        self.cumulative_length = 0
        self.ring_ptr = 0
        self.is_initialized = True

    def _read_ring_tail(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.ring_k is not None and self.ring_v is not None
        W = self.window_size
        start = (self.ring_ptr - count) % W
        if start + count <= W:
            return self.ring_k[:, :, start : start + count, :], self.ring_v[:, :, start : start + count, :]
        first = W - start
        rem = count - first
        rk = torch.cat([self.ring_k[:, :, start:, :], self.ring_k[:, :, :rem, :]], dim=2)
        rv = torch.cat([self.ring_v[:, :, start:, :], self.ring_v[:, :, :rem, :]], dim=2)
        return rk, rv

    def _write_ring(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        assert self.ring_k is not None and self.ring_v is not None
        C = k_new.shape[2]
        W = self.window_size
        if C == 0:
            return
        if C >= W:
            self.ring_k.copy_(k_new[:, :, -W:, :])
            self.ring_v.copy_(v_new[:, :, -W:, :])
            self.ring_ptr = 0
            return
        end = self.ring_ptr + C
        if end <= W:
            self.ring_k[:, :, self.ring_ptr : end, :].copy_(k_new)
            self.ring_v[:, :, self.ring_ptr : end, :].copy_(v_new)
            self.ring_ptr = end % W
        else:
            first = W - self.ring_ptr
            rem = C - first
            self.ring_k[:, :, self.ring_ptr :, :].copy_(k_new[:, :, :first, :])
            self.ring_v[:, :, self.ring_ptr :, :].copy_(v_new[:, :, :first, :])
            self.ring_k[:, :, :rem, :].copy_(k_new[:, :, first:, :])
            self.ring_v[:, :, :rem, :].copy_(v_new[:, :, first:, :])
            self.ring_ptr = rem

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

        # 1. Assemble past keys/values BEFORE overwriting ring (preserves all keys needed by query t0)
        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []

        n_sink = min(t0, S)
        if n_sink > 0:
            assert self.sink_k is not None and self.sink_v is not None
            if self.rephase_sink and t0 >= W + S and self.sink_k_fp32_origin is not None and self.inv_freq is not None:
                delta_chunk = t0 - W - S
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

        rec_start = max(S, t0 - (W - 1))
        rec_len = max(0, t0 - rec_start)
        if rec_len > 0:
            rk, rv = self._read_ring_tail(rec_len)
            parts_k.append(rk)
            parts_v.append(rv)

        parts_k.append(key_states)
        parts_v.append(value_states)
        out_k = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        out_v = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)

        # 2. Commit incoming chunk into fixed-size O(1) resident buffers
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
        rec_start = max(self.sink_size, t0 - (self.window_size - 1))
        rec_len = max(0, t0 - rec_start)
        kv_length = n_sink + rec_len + query_length
        return kv_length, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_length(self) -> int:
        return self.sink_size + self.window_size

    def persistent_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        total = 0
        for t in (self.sink_k, self.sink_v, self.sink_k_fp32_origin, self.ring_k, self.ring_v):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        if self.is_initialized:
            with torch.inference_mode():
                for t in (self.sink_k, self.sink_v, self.sink_k_fp32_origin, self.ring_k, self.ring_v):
                    if t is not None:
                        t.zero_()
        self.cumulative_length = 0
        self.ring_ptr = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not self.is_initialized or self.cumulative_length == 0:
            return
        for attr in ("sink_k", "sink_v", "sink_k_fp32_origin", "ring_k", "ring_v"):
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.index_select(0, beam_idx.to(t.device)))
        self.keys = self.ring_k
        self.values = self.ring_v


class SinkWindowCache(DynamicCache):
    """Hybrid-safe O(1) cache subclassing DynamicCache.

    Initializes native DynamicCache layers from `config` so `DynamicSlidingWindowLayer`
    (Gemma-3, Muse Glimmer) and `LinearAttentionLayer` (Qwen3.5, Granite) remain 100% native,
    replacing ONLY `full_attention` layers with `SinkWindowLayer`.
    """

    def __init__(
        self,
        config: Any,
        profile: ArchitectureProfile,
        window_size: int | None = None,
        sink_size: int | None = None,
        rephase_sink: bool = False,
        inv_freq: torch.Tensor | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        super().__init__(config=config)
        self.profile = profile
        self.window_size = int(profile.safe_window if window_size is None else window_size)
        self.sink_size = int(profile.safe_sink if sink_size is None else sink_size)
        self.rephase_sink = bool(rephase_sink)
        self.full_attention_indices = set(profile.full_attention_indices)
        self._num_loops = max(1, int(getattr(profile, "num_loops", 1)))
        total_layers = self._num_loops * profile.num_layers

        def _make_swl() -> SinkWindowLayer:
            return SinkWindowLayer(
                window_size=self.window_size,
                sink_size=self.sink_size,
                rephase_sink=self.rephase_sink,
                inv_freq=inv_freq,
                rotary_dim=rotary_dim,
            )

        # Ensure `self.layers` covers all logical layers (including multi-loop models like Nanbeige num_loops=2)
        if len(self.layers) == 0:
            self.layers = [_make_swl() for _ in range(total_layers)]
        else:
            if len(self.layers) < total_layers:
                # Replicate layer classes for additional loop passes so no unbounded DynamicLayer is ever appended
                base_len = len(self.layers)
                for extra_i in range(base_len, total_layers):
                    base_idx = extra_i % profile.num_layers
                    if base_idx in self.full_attention_indices:
                        self.layers.append(_make_swl())
                    else:
                        self.layers.append(type(self.layers[base_idx])())
            for loop_i in range(self._num_loops):
                for idx in self.full_attention_indices:
                    slot = loop_i * profile.num_layers + idx
                    if slot < len(self.layers):
                        self.layers[slot] = _make_swl()

        # Generic split-conv / recurrent state slots for custom hybrid linear-attention models (e.g., OlmicroDynamicCache)
        self._linear_indices = [lp.index for lp in profile.layers if lp.kind == "linear_attention"]
        self.conv_states_q: list[torch.Tensor | None] = [None for _ in range(total_layers)]
        self.conv_states_k: list[torch.Tensor | None] = [None for _ in range(total_layers)]
        self.conv_states_v: list[torch.Tensor | None] = [None for _ in range(total_layers)]
        self.recurrent_states: list[torch.Tensor | None] = [None for _ in range(total_layers)]

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        """Supports both 0-arg hybrid linear caches (Olmicro) and layer-indexed DynamicCache (LFM3/Qwen3.5)."""
        if layer_idx is None:
            if self._linear_indices and any(self.conv_states_q[i] is not None for i in self._linear_indices):
                return self.conv_states_q[self._linear_indices[-1]] is not None
            parent_fn = getattr(super(), "has_previous_state", None)
            if parent_fn is not None:
                try:
                    return bool(parent_fn())
                except Exception:
                    return False
            return False
        if layer_idx < len(self.conv_states_q) and self.conv_states_q[layer_idx] is not None:
            return True
        parent_fn = getattr(super(), "has_previous_state", None)
        if parent_fn is not None:
            try:
                if state_idx is not None:
                    return bool(parent_fn(layer_idx, state_idx))
                return bool(parent_fn(layer_idx))
            except Exception:
                return False
        return False

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # Prefer a full_attention SinkWindowLayer or first initialized layer so hybrid models
        # (where layer 0 might be LinearAttentionLayer without is_initialized/seq_length) return exact cumulative length!
        for idx in self.profile.full_attention_indices:
            if idx < len(self.layers) and getattr(self.layers[idx], "is_initialized", False):
                return self.layers[idx].get_seq_length()
        if layer_idx < len(self.layers) and getattr(self.layers[layer_idx], "is_initialized", False):
            return self.layers[layer_idx].get_seq_length()
        for layer in self.layers:
            if getattr(layer, "is_initialized", False):
                sl = layer.get_seq_length()
                if sl > 0:
                    return sl
        return 0

    def persistent_bytes(self) -> int:
        """Exact total bytes across ALL persistent tensors in the cache (SinkWindow + Native SWA + Native Linear)."""
        total = 0
        for layer in self.layers:
            if isinstance(layer, SinkWindowLayer):
                total += layer.persistent_bytes()
            else:
                for attr in ("keys", "values", "conv_states", "recurrent_states", "ssm_states"):
                    obj = getattr(layer, attr, None)
                    if isinstance(obj, torch.Tensor):
                        total += obj.numel() * obj.element_size()
                    elif isinstance(obj, (list, tuple)):
                        for item in obj:
                            if isinstance(item, torch.Tensor):
                                total += item.numel() * item.element_size()
        for lst in (self.conv_states_q, self.conv_states_k, self.conv_states_v, self.recurrent_states):
            for item in lst:
                if isinstance(item, torch.Tensor):
                    total += item.numel() * item.element_size()
        return total

    def reset_all(self) -> None:
        for layer in self.layers:
            layer.reset()
        for lst in (self.conv_states_q, self.conv_states_k, self.conv_states_v, self.recurrent_states):
            for i in range(len(lst)):
                lst[i] = None


def build_sink_window_cache(
    model: nn.Module,
    profile: ArchitectureProfile,
    window_size: int | None = None,
    sink_size: int | None = None,
    rephase_sink: bool = False,
) -> SinkWindowCache:
    """Factory that extracts exact model RoPE inv_freq and builds a hybrid-safe SinkWindowCache."""
    inv_freq, rotary_dim, _ = (None, None, 1.0)
    if rephase_sink:
        inv_freq, rotary_dim, _ = extract_full_attention_inv_freq(model, profile)
    return SinkWindowCache(
        config=model.config,
        profile=profile,
        window_size=window_size,
        sink_size=sink_size,
        rephase_sink=rephase_sink and (inv_freq is not None),
        inv_freq=inv_freq,
        rotary_dim=rotary_dim,
    )
