"""Out-of-Core (OOC) Layer-by-Layer O(1)-VRAM Streaming Engine for 30B+ Models on 16 GB GPUs.

Specifically validated against Muse Glimmer 1.5 (30B, 52L, H=6656, 39 SWA + 13 Global NoPE, V=202,048)
and designed generically for any ArchitectureProfile whose full backbone weights exceed GPU VRAM:
  - Keeps ONLY O(1) persistent states on GPU:
      * SinkWindowCache (Native SWA + Bounded Global SinkWindowLayer; ~84.55 MiB for Muse 52L @ W=512, S=4)
      * NoesisSidecar (~13 MiB BF16 weights + ~7 MiB state for H=6656, d_side=384)
      * Optional OnlineEvictedEngramHead (<1 KB) + ScopedByteTokenKKT (Host RAM)
  - Streams ONE decoder layer at a time onto GPU (either from CPU/safetensors weights or a real-dimension
    layer provider for G3-C dry-run verification), guaranteeing peak VRAM << 14 GiB even for 56+ GiB 30B models.
  - Preserves 100% native logit post-processing (e.g., Muse `output_multiplier` + `final_logit_softcapping`)
    BEFORE applying DE-Engram KKT residuals.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from o1_engram_retrofit.cache.masks import build_chunk_attention_mask
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.sink_window import SinkWindowCache
from o1_engram_retrofit.discovery import apply_native_logit_postproc
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import NoesisSidecar, SidecarStreamingState


@dataclass
class OOCLayerStats:
    layer_idx: int
    layer_kind: str
    position_kind: str
    layer_param_bytes: int
    peak_vram_mib: float


class OutOfCoreStreamingEngine:
    """Streams an arbitrary large CausalLM / VLM text backbone 1 decoder layer at a time on a 16 GB GPU.

    Supports two backends seamlessly:
      1. `real_weights`: `layer_provider(i)` moves real layer `i` from CPU/disk onto `device` and returns it.
      2. `dry_run_real_dims`: `layer_provider(i)` materializes an exact-dimension native decoder layer (e.g.,
         `MuseGlimmerDecoderLayer(text_cfg, layer_idx=i)`) on `device` in `dtype` and frees it right after forward.
    """

    def __init__(
        self,
        *,
        config: Any,
        profile: ArchitectureProfile,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        rotary_fn: Callable[[torch.Tensor, torch.Tensor], Any],
        layer_provider: Callable[[int], nn.Module],
        layer_release: Callable[[int, nn.Module], None],
        final_norm_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        sidecar: NoesisSidecar | None = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config
        self.text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
        self.profile = profile
        self.embed_fn = embed_fn
        self.rotary_fn = rotary_fn
        self.layer_provider = layer_provider
        self.layer_release = layer_release
        self.final_norm_fn = final_norm_fn
        self.lm_head_fn = lm_head_fn
        self.sidecar = sidecar
        self.device = torch.device(device)
        self.dtype = dtype

        self.sidecar_state = SidecarStreamingState()
        self.sidecar_enabled = sidecar is not None

        self.tap_idx = profile.tap_layers[0] if profile.tap_layers else max(0, profile.num_layers - 1)
        self.inj_idx = profile.injection_layers[0] if profile.injection_layers else (profile.num_layers - 1)

    def reset_sidecar(self) -> None:
        self.sidecar_state = SidecarStreamingState()

    def persistent_bytes(self, cache: SinkWindowCache) -> int:
        return cache.persistent_bytes() + (self.sidecar_state.persistent_bytes() if self.sidecar is not None else 0)

    @torch.inference_mode()
    def forward_chunk(
        self,
        chunk_ids: torch.Tensor,
        cache: SinkWindowCache,
        *,
        compute_logits: bool = True,
        logits_last_only: bool = True,
        record_layer_stats: bool = False,
        engram_kkt_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, list[OOCLayerStats]]:
        """Runs a single chunk [B, C] through all L layers one-at-a-time in O(1) GPU VRAM."""
        B, C = chunk_ids.shape
        t0 = cache.get_seq_length()
        chunk_gpu = chunk_ids.to(self.device, non_blocking=True)

        pos_ids = compute_chunk_position_ids(
            t_start=t0,
            chunk_len=C,
            batch_size=B,
            device=self.device,
            position_mode=self.profile.position_mode,
            max_positions=self.profile.max_positions,
        )
        attn_mask = build_chunk_attention_mask(
            model_config=self.config,
            profile=self.profile,
            cache=cache,
            t0=t0,
            chunk_len=C,
            batch_size=B,
            device=self.device,
            dtype=self.dtype,
            position_ids=pos_ids,
        )

        hidden = self.embed_fn(chunk_gpu)
        pos_emb = self.rotary_fn(hidden, pos_ids)

        tap_hidden: torch.Tensor | None = None
        layer_stats: list[OOCLayerStats] = []
        layer_types = getattr(self.text_cfg, "layer_types", None)
        layer_rope_theta = getattr(self.text_cfg, "layer_rope_theta", None)

        for i, lp in enumerate(self.profile.layers):
            layer_mod = self.layer_provider(i)
            l_bytes = sum(p.numel() * p.element_size() for p in layer_mod.parameters()) if record_layer_stats else 0

            # Exact native per-layer mask & RoPE/NoPE dispatch
            if isinstance(attn_mask, dict):
                lt_key = layer_types[i] if (layer_types is not None and i < len(layer_types)) else lp.kind
                l_mask = attn_mask.get(lt_key, attn_mask.get("full_attention"))
            else:
                l_mask = attn_mask

            use_rope = (lp.position_kind == "rope")
            if layer_rope_theta is not None and i < len(layer_rope_theta):
                use_rope = bool(layer_rope_theta[i])
            l_pos_emb = pos_emb if use_rope else None

            out = layer_mod(
                hidden,
                attention_mask=l_mask,
                position_embeddings=l_pos_emb,
                position_ids=pos_ids,
                past_key_values=cache,
            )
            hidden = out[0] if isinstance(out, tuple) else out

            if record_layer_stats:
                torch.cuda.synchronize(self.device)
                layer_stats.append(
                    OOCLayerStats(
                        layer_idx=i,
                        layer_kind=lp.kind,
                        position_kind=lp.position_kind,
                        layer_param_bytes=l_bytes,
                        peak_vram_mib=round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 2),
                    )
                )

            self.layer_release(i, layer_mod)
            del layer_mod

            if i == self.tap_idx:
                tap_hidden = hidden.detach().clone()

        # External Noesis 3D/4D Sidecar injection (strictly 0-bit no-op when disabled or t < W+S or W_up==0)
        if self.sidecar is not None and self.sidecar_enabled:
            if self.sidecar.cfg.dual_tap and tap_hidden is not None and self.tap_idx != self.inj_idx:
                hidden = self.sidecar.forward_chunk(hidden, hidden, self.sidecar_state, write_tap_hidden=tap_hidden)
            else:
                t_in = tap_hidden if tap_hidden is not None else hidden
                hidden = self.sidecar.forward_chunk(t_in, hidden, self.sidecar_state)

        del tap_hidden
        if not compute_logits:
            return None, layer_stats

        h_for_head = hidden[:, -1:, :] if logits_last_only else hidden
        h_norm = self.final_norm_fn(h_for_head)
        logits = self.lm_head_fn(h_norm)
        # Apply native post-processing (e.g., Muse output_multiplier + final_logit_softcapping) FIRST
        logits = apply_native_logit_postproc(logits, self.profile)
        # Apply DE-Engram KKT residual AFTER native logit post-processing (§21 contract)
        if engram_kkt_fn is not None:
            logits = engram_kkt_fn(logits)
        return logits, layer_stats
