"""Exact additive float 4D attention masks & hybrid dict dispatch (Carbon CRITICAL-3)."""
from __future__ import annotations

from typing import Any

import torch
from transformers.masking_utils import create_sliding_window_causal_mask

from o1_engram_retrofit.cache.sink_window import SinkWindowCache
from o1_engram_retrofit.profile import ArchitectureProfile


def make_full_sequence_sink_window_mask(
    seq_len: int,
    window_size: int,
    sink_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact 4D additive float causal mask [1, 1, T, T]: attend to j < S OR (i - W < j <= i)."""
    idx = torch.arange(seq_len, device=device, dtype=torch.long)
    q_pos = idx.view(seq_len, 1)
    k_pos = idx.view(1, seq_len)
    allow = (k_pos <= q_pos) & ((k_pos < sink_size) | ((q_pos - k_pos) < window_size))
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask.masked_fill_(allow.view(1, 1, seq_len, seq_len), 0.0)
    return mask


def make_chunk_sink_window_mask(
    t0: int,
    chunk_len: int,
    window_size: int,
    sink_size: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact 4D additive float causal mask [B, 1, C, kv_len] for non-contiguous Sink + Ring + New chunk.

    Logical key positions match SinkWindowLayer.update() identically:
      [0 .. min(t0, S)-1] U [max(S, t0-(W-1)) .. t0-1] U [t0 .. t0+C-1]
    """
    n_sink = min(t0, sink_size)
    rec_start = max(sink_size, t0 - (window_size - 1))
    rec_len = max(0, t0 - rec_start)

    pos_parts: list[torch.Tensor] = []
    if n_sink > 0:
        pos_parts.append(torch.arange(0, n_sink, device=device, dtype=torch.long))
    if rec_len > 0:
        pos_parts.append(torch.arange(rec_start, t0, device=device, dtype=torch.long))
    pos_parts.append(torch.arange(t0, t0 + chunk_len, device=device, dtype=torch.long))

    k_pos = pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts, dim=0)
    q_pos = torch.arange(t0, t0 + chunk_len, device=device, dtype=torch.long)

    allow = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
        (k_pos.unsqueeze(0) < sink_size) | ((q_pos.unsqueeze(1) - k_pos.unsqueeze(0)) < window_size)
    )  # [C, kv_len]

    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, chunk_len, k_pos.numel()), neg_inf, device=device, dtype=dtype)
    mask.masked_fill_(allow.unsqueeze(0).unsqueeze(0), 0.0)
    if batch_size > 1:
        mask = mask.expand(batch_size, 1, chunk_len, k_pos.numel()).contiguous()
    return mask


def make_full_sequence_sink_window_binary_mask(
    seq_len: int,
    window_size: int,
    sink_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact 4D binary causal mask [1, 1, T, T] (1=attend, 0=mask) for legacy HF 4.38 `_update_causal_mask` models."""
    idx = torch.arange(seq_len, device=device, dtype=torch.long)
    q_pos = idx.view(seq_len, 1)
    k_pos = idx.view(1, seq_len)
    allow = (k_pos <= q_pos) & ((k_pos < sink_size) | ((q_pos - k_pos) < window_size))
    return allow.view(1, 1, seq_len, seq_len).to(dtype=dtype)


def build_full_sequence_attention_mask(
    model_config: Any,
    profile: ArchitectureProfile,
    seq_len: int,
    window_size: int,
    sink_size: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | dict[str, torch.Tensor | None] | None:
    """Builds exact full-sequence (use_cache=False) Oracle mask respecting Native SWA & Linear layers."""
    # When seq_len <= window_size, NO token is evicted on any global layer -> return None so
    # native model causal SDPA kernel runs untouched (0-bit exact B1 == B0 across all architectures!).
    if seq_len <= window_size:
        return None
    mc = profile.mask_contract
    if mc == "tensor_4d_legacy_binary":
        bin_mask = make_full_sequence_sink_window_binary_mask(seq_len, window_size, sink_size, device, dtype)
        if batch_size > 1:
            bin_mask = bin_mask.expand(batch_size, 1, seq_len, seq_len).contiguous()
        return bin_mask
    full_mask = make_full_sequence_sink_window_mask(seq_len, window_size, sink_size, device, dtype)
    if batch_size > 1:
        full_mask = full_mask.expand(batch_size, 1, seq_len, seq_len).contiguous()

    if mc == "tensor_4d":
        return full_mask
    if mc == "dict_full":
        return {"full_attention": full_mask}
    if mc == "dict_hybrid_linear":
        return {"full_attention": full_mask, "linear_attention": None}
    if mc in ("dict_hybrid_swa", "dict_hybrid_swa_conv"):
        text_cfg = model_config.get_text_config(decoder=True) if hasattr(model_config, "get_text_config") else model_config
        dummy_embeds = torch.empty((batch_size, seq_len, 1), device=device, dtype=dtype)
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        swa_idx = next((lp.index for lp in profile.layers if lp.kind == "sliding_attention"), None)
        swa_kwargs: dict[str, Any] = dict(
            config=text_cfg,
            inputs_embeds=dummy_embeds,
            attention_mask=None,
            past_key_values=None,
            position_ids=pos_ids,
        )
        if swa_idx is not None:
            try:
                swa_mask = create_sliding_window_causal_mask(**swa_kwargs, layer_idx=swa_idx)
            except TypeError:
                swa_mask = create_sliding_window_causal_mask(**swa_kwargs)
        else:
            swa_mask = create_sliding_window_causal_mask(**swa_kwargs)
        out_dict: dict[str, torch.Tensor | None] = {"full_attention": full_mask, "sliding_attention": swa_mask}
        if mc == "dict_hybrid_swa_conv":
            out_dict["conv"] = None
        return out_dict
    return full_mask


def build_chunk_attention_mask(
    model_config: Any,
    profile: ArchitectureProfile,
    cache: SinkWindowCache,
    t0: int,
    chunk_len: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor | dict[str, torch.Tensor | None] | None:
    """Builds chunked streaming attention mask dispatching exact contracts per architecture."""
    mc = profile.mask_contract
    if mc == "tensor_4d_legacy_binary":
        # Legacy `_update_causal_mask` crashes on 4D masks when past_seen_tokens > 0; rely on native lower-right SDPA
        return None
    full_mask = make_chunk_sink_window_mask(
        t0=t0,
        chunk_len=chunk_len,
        window_size=cache.window_size,
        sink_size=cache.sink_size,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    if mc == "tensor_4d":
        return full_mask
    if mc == "dict_full":
        return {"full_attention": full_mask}
    if mc == "dict_hybrid_linear":
        return {"full_attention": full_mask, "linear_attention": None}
    if mc in ("dict_hybrid_swa", "dict_hybrid_swa_conv"):
        text_cfg = model_config.get_text_config(decoder=True) if hasattr(model_config, "get_text_config") else model_config
        dummy_embeds = torch.empty((batch_size, chunk_len, 1), device=device, dtype=dtype)
        if position_ids is None:
            position_ids = torch.arange(t0, t0 + chunk_len, device=device, dtype=torch.long).unsqueeze(0)
        swa_idx = next((lp.index for lp in profile.layers if lp.kind == "sliding_attention"), None)
        swa_kwargs2: dict[str, Any] = dict(
            config=text_cfg,
            inputs_embeds=dummy_embeds,
            attention_mask=None,
            past_key_values=cache,
            position_ids=position_ids,
        )
        if swa_idx is not None:
            try:
                swa_mask = create_sliding_window_causal_mask(**swa_kwargs2, layer_idx=swa_idx)
            except TypeError:
                swa_mask = create_sliding_window_causal_mask(**swa_kwargs2)
        else:
            swa_mask = create_sliding_window_causal_mask(**swa_kwargs2)
        out_dict2: dict[str, torch.Tensor | None] = {"full_attention": full_mask, "sliding_attention": swa_mask}
        if mc == "dict_hybrid_swa_conv":
            out_dict2["conv"] = None
        return out_dict2
    return full_mask
