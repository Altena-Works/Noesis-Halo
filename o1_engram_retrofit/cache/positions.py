"""Position handling & Carbon MAJOR-3 Sink-Only FP32 Chunk-Constant RoPE Rephasing."""
from __future__ import annotations

import torch
import torch.nn as nn

from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile


def extract_full_attention_inv_freq(
    model: nn.Module,
    profile: ArchitectureProfile,
) -> tuple[torch.Tensor | None, int | None, float]:
    """Extracts the exact FP32 inv_freq tensor, rotary_dim, and attention_scaling for full_attention layers.

    Supports Llama/Qwen2 (`rotary_emb.inv_freq`), Gemma-3 (`rotary_emb.full_attention_inv_freq`),
    Qwen3.5 (`rotary_emb.inv_freq` with partial_rotary_factor), and NoPE / GPT-2 (returns None).
    """
    if profile.position_mode not in ("sink_rephase", "absolute_native"):
        return None, None, 1.0

    full_layers = [l for l in profile.layers if l.kind == "full_attention"]
    if not full_layers or full_layers[0].position_kind != "rope":
        return None, None, 1.0

    rotary_dim = full_layers[0].rotary_dim
    rotary_mod = resolve_module(model, profile.rotary_emb_path) if profile.rotary_emb_path else None

    if rotary_mod is not None:
        # Gemma-3 style per-layer-type inv_freq
        for attr in ("full_attention_inv_freq", "inv_freq"):
            t = getattr(rotary_mod, attr, None)
            if isinstance(t, torch.Tensor) and not t.is_meta:
                inv_freq = t.detach().float().clone()
                rdim = int(inv_freq.numel() * 2)
                scaling = float(getattr(rotary_mod, "full_attention_attention_scaling", getattr(rotary_mod, "attention_scaling", 1.0)))
                return inv_freq, rdim, scaling

    # Analytical fallback from rope_theta & rotary_dim
    theta = full_layers[0].rope_theta
    rdim = rotary_dim or full_layers[0].head_dim
    if theta is not None and rdim is not None and rdim > 0:
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, rdim, 2, dtype=torch.float32) / float(rdim)))
        return inv_freq, rdim, 1.0

    return None, None, 1.0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def rephase_keys_fp32(
    sink_k_fp32_origin: torch.Tensor,
    delta_pos: int,
    inv_freq: torch.Tensor | None,
    rotary_dim: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Carbon MAJOR-3: Exact FP32 Sink-Only chunk-constant RoPE phase shift by +delta_pos.

    Args:
        sink_k_fp32_origin: [B, Hkv, S, Dh] FP32 keys at original positions 0..S-1.
        delta_pos: integer shift Delta_chunk = t_0 - W - S (>= 0).
        inv_freq: [rotary_dim // 2] FP32 inverse frequencies.
        rotary_dim: rotated prefix dimension (<= Dh; supports partial RoPE like Qwen3.5).
        out_dtype: target output dtype (defaults to sink_k_fp32_origin.dtype).

    Returns:
        Rephased keys [B, Hkv, S, Dh] in out_dtype.
    """
    dst_dtype = out_dtype if out_dtype is not None else sink_k_fp32_origin.dtype
    if delta_pos == 0 or inv_freq is None or sink_k_fp32_origin.shape[2] == 0:
        return sink_k_fp32_origin.to(dst_dtype)

    dh = sink_k_fp32_origin.shape[-1]
    rdim = int(inv_freq.numel() * 2) if rotary_dim is None else min(int(rotary_dim), dh)
    inv_f = inv_freq.to(device=sink_k_fp32_origin.device, dtype=torch.float32)

    # Phase angle for uniform shift +delta_pos (broadcast across B, Hkv, S)
    angles = float(delta_pos) * inv_f  # [rdim // 2]
    emb = torch.cat([angles, angles], dim=-1)  # [rdim]
    cos = torch.cos(emb).view(1, 1, 1, rdim)
    sin = torch.sin(emb).view(1, 1, 1, rdim)

    k_rot = sink_k_fp32_origin[..., :rdim]
    k_shifted = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    if rdim < dh:
        k_out = torch.cat([k_shifted, sink_k_fp32_origin[..., rdim:]], dim=-1)
    else:
        k_out = k_shifted
    return k_out.to(dst_dtype)


def compute_chunk_position_ids(
    t_start: int,
    chunk_len: int,
    batch_size: int,
    device: torch.device,
    position_mode: str,
    max_positions: int | None = None,
) -> torch.Tensor:
    """Returns [B, C] logical position_ids for a chunk starting at t_start."""
    if position_mode == "absolute_rebuild" and max_positions is not None and (t_start + chunk_len) > max_positions:
        # Should be invoked after rollover reset; safety clamp inside [0, max_positions - 1]
        pos = torch.arange(t_start, t_start + chunk_len, device=device, dtype=torch.long) % max_positions
    else:
        pos = torch.arange(t_start, t_start + chunk_len, device=device, dtype=torch.long)
    return pos.unsqueeze(0).expand(batch_size, -1)
