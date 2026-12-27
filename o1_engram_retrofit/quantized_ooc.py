"""Universal Quantized-Backbone Out-of-Core (OOC) & Hybrid-Residency O(1)-VRAM Runtime.

Supports 0-bit untouched quantized backbones (starting with Meta's QAT `fractional_q4`
Muse Glimmer 1.5 30B INT4, plus `int4_affine`, `int8_symmetric`, and `bf16` passthrough)
without EVER re-quantizing or mutating backbone weights.

Key design invariants:
  1. 0-bit untouched quantized backbone: packed tensors stay in their exact published quantization
     grid (`packed_quant_config.json`), avoiding the +3.1%..+3.7% re-quantization PPL penalty.
  2. Hardware-adaptive memory tiering: loads text-only shards once into Host RAM (~14.36 GB for
     Muse Glimmer 1.5 30B INT4) and stages up to `gpu_packed_budget_gib` of packed decoder layers
     directly in GPU VRAM (0.0 GiB = pure OOC <3.5 GiB peak VRAM; ~10 GiB = 40+ GPU-resident
     packed layers for fast 30B evaluation & 1M streaming on a 16 GB GPU).
  3. Zero-allocation reusable GPU execution layer: pre-allocates ONE native BF16 decoder layer
     on GPU (~0.97 GiB for H=6656) and dequantizes each layer's packed weights in-place on GPU.
  4. Gather-only `embed_tokens` (<30 MiB) & vocab-chunked `lm_head` (<1.2 GiB) for V=202,048.
  5. Full compatibility with:
       - Full-KV Teacher (`DynamicCache`),
       - Bounded KV + `NoesisSidecar` + `OnlineEvictedEngramHead` (`ns4d-v1`),
       - Strict-Causal `TieredEvictedPageLayer` + Hybrid Lexical/Semantic Router (`ns4d-v2`).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

from o1_engram_retrofit.cache.masks import build_chunk_attention_mask
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.sink_window import SinkWindowCache
from o1_engram_retrofit.cache.tiered_kv import (
    TieredEvictedPageLayer,
    make_chunk_tiered_mask,
)
from o1_engram_retrofit.cache.episode_gist import NeuralTopicGistEncoder
from o1_engram_retrofit.cache.pyramid_kv import (
    HostPyramidKV,
    StrictO1PyramidConfig,
)
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    StrictO1PyramidLayer,
    TBCRStrictO1Controller,
    make_chunk_pyramid_mask,
)
from o1_engram_retrofit.discovery import apply_native_logit_postproc, discover_architecture
from o1_engram_retrofit.engram.online_evicted import OnlineEvictedEngramHead
from o1_engram_retrofit.native.kernels import dequant_int8_sym_native, dequant_q4_native
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import NoesisSidecar, SidecarStreamingState


def dequant_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact Meta `fractional_q4` dequantizer (`packed_quant_config.json`).

    Formula:
        q_even = weight_packed & 0x0F
        q_odd  = weight_packed >> 4
        q = stack([q_even, q_odd], -1).reshape(N, K // gs, gs)
        w = ((q.float() + weight_offset.float()[..., None]) * weight_scale.float()[..., None]).reshape(N, K).to(out_dtype)
    """
    native_out = dequant_q4_native(weight_packed, weight_scale, weight_offset, out_dtype, is_fractional=True)
    if native_out is not None:
        return native_out
    N, half_K = weight_packed.shape
    K = half_K * 2
    n_groups = weight_scale.shape[1]
    gs = K // n_groups
    q_even = (weight_packed & 0x0F).to(torch.float32)
    q_odd = (weight_packed >> 4).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).reshape(N, n_groups, gs)
    w = (q + weight_offset.to(torch.float32).unsqueeze(-1)) * weight_scale.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, K).to(out_dtype)


def dequant_int4_affine(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_min: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact `int4_affine` dequantizer (GGUF Q4_1 / MLX 4-bit affine equivalent)."""
    native_out = dequant_q4_native(weight_packed, weight_scale, weight_min, out_dtype, is_fractional=False)
    if native_out is not None:
        return native_out
    N, half_K = weight_packed.shape
    K = half_K * 2
    n_groups = weight_scale.shape[1]
    gs = K // n_groups
    q_even = (weight_packed & 0x0F).to(torch.float32)
    q_odd = (weight_packed >> 4).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).reshape(N, n_groups, gs)
    w = q * weight_scale.to(torch.float32).unsqueeze(-1) + weight_min.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, K).to(out_dtype)


def dequant_int8_symmetric(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact `int8_symmetric` dequantizer (GGUF Q8_0 equivalent)."""
    native_out = dequant_int8_sym_native(weight, weight_scale, out_dtype)
    if native_out is not None:
        return native_out
    N, K = weight.shape
    n_groups = weight_scale.shape[1]
    gs = K // n_groups
    w = weight.to(torch.float32).reshape(N, n_groups, gs) * weight_scale.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, K).to(out_dtype)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class PackedQuantTensor:
    scheme: str  # "fractional_q4" | "int4_affine" | "int8_symmetric" | "raw"
    packed: torch.Tensor
    scale: torch.Tensor | None = None
    offset: torch.Tensor | None = None

    def nbytes(self) -> int:
        tot = self.packed.numel() * self.packed.element_size()
        if self.scale is not None:
            tot += self.scale.numel() * self.scale.element_size()
        if self.offset is not None:
            tot += self.offset.numel() * self.offset.element_size()
        return tot

    def to_device(self, device: torch.device) -> "PackedQuantTensor":
        return PackedQuantTensor(
            scheme=self.scheme,
            packed=self.packed.to(device, non_blocking=False),
            scale=None if self.scale is None else self.scale.to(device, non_blocking=False),
            offset=None if self.offset is None else self.offset.to(device, non_blocking=False),
        )

    def dequant_on(self, device: torch.device, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        p = self.packed if self.packed.device == device else self.packed.to(device, non_blocking=True)
        if self.scheme == "raw":
            return p.to(out_dtype)
        s = self.scale if (self.scale is None or self.scale.device == device) else self.scale.to(device, non_blocking=True)
        o = self.offset if (self.offset is None or self.offset.device == device) else self.offset.to(device, non_blocking=True)
        if self.scheme == "fractional_q4":
            assert s is not None and o is not None
            return dequant_fractional_q4(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int4_affine":
            assert s is not None and o is not None
            return dequant_int4_affine(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int8_symmetric":
            assert s is not None
            return dequant_int8_symmetric(p, s, out_dtype=out_dtype)
        raise ValueError(f"Unsupported scheme: {self.scheme}")

    def dequant_rows_on(
        self,
        row_idx: torch.Tensor,
        device: torch.device,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gathers ONLY selected rows (for embed_tokens or vocab-chunked lm_head) and dequantizes on `device`."""
        idx_src = row_idx.to(self.packed.device)
        p = self.packed.index_select(0, idx_src).to(device, non_blocking=True)
        if self.scheme == "raw":
            return p.to(out_dtype)
        assert self.scale is not None
        s = self.scale.index_select(0, idx_src).to(device, non_blocking=True)
        o = None if self.offset is None else self.offset.index_select(0, idx_src).to(device, non_blocking=True)
        if self.scheme == "fractional_q4":
            assert o is not None
            return dequant_fractional_q4(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int4_affine":
            assert o is not None
            return dequant_int4_affine(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int8_symmetric":
            return dequant_int8_symmetric(p, s, out_dtype=out_dtype)
        raise ValueError(f"Unsupported scheme: {self.scheme}")

    def dequant_slice_on(
        self,
        r0: int,
        r1: int,
        device: torch.device,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Dequantizes contiguous row slice `[r0:r1]` directly onto `device`."""
        p = self.packed[r0:r1].to(device, non_blocking=True)
        if self.scheme == "raw":
            return p.to(out_dtype)
        assert self.scale is not None
        s = self.scale[r0:r1].to(device, non_blocking=True)
        o = None if self.offset is None else self.offset[r0:r1].to(device, non_blocking=True)
        if self.scheme == "fractional_q4":
            assert o is not None
            return dequant_fractional_q4(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int4_affine":
            assert o is not None
            return dequant_int4_affine(p, s, o, out_dtype=out_dtype)
        if self.scheme == "int8_symmetric":
            return dequant_int8_symmetric(p, s, out_dtype=out_dtype)
        raise ValueError(f"Unsupported scheme: {self.scheme}")


_MUSE_QUANT_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_MUSE_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


class QuantizedMuseGlimmerStore:
    """Host-RAM + optional GPU-staged 0-bit untouched store for `Muse-Glimmer-1.5-30B-INT4` text shards."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        gpu_packed_budget_gib: float = 9.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.gpu_packed_budget_gib = float(gpu_packed_budget_gib)

        cfg_raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.quantization_config = cfg_raw.get("quantization_config")
        # Remove custom quantization_config before passing to standard MuseGlimmerConfig so HF builds clean structure
        cfg_clean = {k: v for k, v in cfg_raw.items() if k != "quantization_config"}
        self.config = MuseGlimmerConfig(**cfg_clean)
        self.text_cfg = self.config.text_config
        self.text_cfg._attn_implementation = "sdpa"
        self.config._attn_implementation = "sdpa"
        self.num_layers = int(self.text_cfg.num_hidden_layers)

        idx_json = json.loads((self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx_json["weight_map"]
        self.text_shards = sorted(set(v for k, v in self.weight_map.items() if "vision" not in k))

        # Load text-only tensors once into Host RAM (~14.36 GB)
        raw: dict[str, torch.Tensor] = {}
        t0 = time.perf_counter()
        for shard_name in self.text_shards:
            shard_path = self.model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if "vision" in k:
                        continue
                    raw[k] = f.get_tensor(k)
        self.load_sec = round(time.perf_counter() - t0, 2)

        def _extract_q(prefix: str) -> PackedQuantTensor:
            if f"{prefix}.weight_packed" in raw:
                if f"{prefix}.weight_offset" in raw:
                    return PackedQuantTensor(
                        scheme="fractional_q4",
                        packed=raw.pop(f"{prefix}.weight_packed"),
                        scale=raw.pop(f"{prefix}.weight_scale"),
                        offset=raw.pop(f"{prefix}.weight_offset"),
                    )
                return PackedQuantTensor(
                    scheme="int4_affine",
                    packed=raw.pop(f"{prefix}.weight_packed"),
                    scale=raw.pop(f"{prefix}.weight_scale"),
                    offset=raw.pop(f"{prefix}.weight_min"),
                )
            if f"{prefix}.weight_scale" in raw:
                return PackedQuantTensor(
                    scheme="int8_symmetric",
                    packed=raw.pop(f"{prefix}.weight"),
                    scale=raw.pop(f"{prefix}.weight_scale"),
                    offset=None,
                )
            return PackedQuantTensor(scheme="raw", packed=raw.pop(f"{prefix}.weight"))

        self.embed_tokens: PackedQuantTensor = _extract_q("model.language_model.embed_tokens")
        self.lm_head: PackedQuantTensor = _extract_q("lm_head")
        self.final_norm_weight: torch.Tensor = raw.pop("model.language_model.norm.weight").to(
            device=self.device, dtype=self.dtype
        )

        self.layers_q: list[dict[str, PackedQuantTensor]] = []
        self.layers_norm: list[dict[str, torch.Tensor]] = []
        self.gpu_resident_layers: int = 0
        gpu_budget_bytes = int(max(0.0, self.gpu_packed_budget_gib) * (1024.0 ** 3))
        gpu_used_bytes = 0

        for i in range(self.num_layers):
            pref = f"model.language_model.layers.{i}"
            lq: dict[str, PackedQuantTensor] = {}
            layer_bytes = 0
            for sub in _MUSE_QUANT_LINEARS:
                qt = _extract_q(f"{pref}.{sub}")
                lq[sub] = qt
                layer_bytes += qt.nbytes()
            ln: dict[str, torch.Tensor] = {}
            for nm in _MUSE_NORMS:
                ln[nm] = raw.pop(f"{pref}.{nm}.weight").to(device=self.device, dtype=self.dtype)

            # Stage packed INT4 onto GPU up to budget (zero quality impact; eliminates PCIe H2D!)
            if gpu_used_bytes + layer_bytes <= gpu_budget_bytes:
                lq = {k: v.to_device(self.device) for k, v in lq.items()}
                gpu_used_bytes += layer_bytes
                self.gpu_resident_layers += 1

            self.layers_q.append(lq)
            self.layers_norm.append(ln)

        self.gpu_staged_packed_bytes = gpu_used_bytes
        self.total_packed_bytes = (
            self.embed_tokens.nbytes()
            + self.lm_head.nbytes()
            + sum(sum(qt.nbytes() for qt in lq.values()) for lq in self.layers_q)
        )
        raw.clear()
        gc.collect()

    def shard_hashes(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for s in self.text_shards:
            p = self.model_dir / s
            out[s] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        return out


class QuantizedMuseGlimmerOOCRuntime:
    """Executes real-weight `Muse-Glimmer-1.5-30B-INT4` with 1 reusable BF16 GPU layer + O(1) KV + Tiered Recall / Sidecar."""

    def __init__(
        self,
        store: QuantizedMuseGlimmerStore,
        *,
        window_size: int = 1024,
        sink_size: int = 4,
        sidecar: NoesisSidecar | None = None,
        engram: OnlineEvictedEngramHead | None = None,
        lm_head_vocab_chunk: int = 32768,
    ) -> None:
        self.store = store
        self.config = store.config
        self.text_cfg = store.text_cfg
        self.device = store.device
        self.dtype = store.dtype
        self.lm_head_vocab_chunk = int(lm_head_vocab_chunk)

        # Auto-discover exact 52-layer ArchitectureProfile on meta device (0 bytes VRAM)
        with torch.device("meta"):
            from transformers import MuseGlimmerForConditionalGeneration

            meta_model = MuseGlimmerForConditionalGeneration(self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(str(store.model_dir), local_files_only=True)
        prof = discover_architecture(
            meta_model, tokenizer=self.tokenizer, model_id=str(store.model_dir), run_dry_forward=False
        )
        # Dual tap: last mid-upper global layer (35, ~70% depth) + final layer (51)
        self.profile: ArchitectureProfile = prof.with_updates(
            safe_window=int(window_size),
            safe_sink=int(sink_size),
            tap_layers=(35, 51),
            injection_layers=(51,),
        )
        del meta_model

        # Tiny persistent GPU components
        self.embed_norm = MuseGlimmerRMSNorm(eps=self.text_cfg.rms_norm_eps, with_scale=False).to(self.device).eval()
        self.rotary = MuseGlimmerTextRotaryEmbedding(config=self.text_cfg).to(self.device).eval()
        self.final_norm = MuseGlimmerRMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps).to(
            device=self.device, dtype=self.dtype
        ).eval()
        with torch.no_grad():
            self.final_norm.weight.copy_(store.final_norm_weight)

        # ONE reusable native BF16 decoder layer on GPU (~0.97 GiB!)
        self.work_layer = MuseGlimmerTextDecoderLayer(self.text_cfg, layer_idx=0).to(
            device=self.device, dtype=self.dtype
        ).eval()
        self._work_linears: dict[str, nn.Linear] = {
            "self_attn.q_proj": self.work_layer.self_attn.q_proj,
            "self_attn.k_proj": self.work_layer.self_attn.k_proj,
            "self_attn.v_proj": self.work_layer.self_attn.v_proj,
            "self_attn.gate_proj": self.work_layer.self_attn.gate_proj,
            "self_attn.o_proj": self.work_layer.self_attn.o_proj,
            "mlp.gate_proj": self.work_layer.mlp.gate_proj,
            "mlp.up_proj": self.work_layer.mlp.up_proj,
            "mlp.down_proj": self.work_layer.mlp.down_proj,
        }
        self._work_norms: dict[str, nn.Module] = {
            "input_layernorm": self.work_layer.input_layernorm,
            "post_attention_layernorm": self.work_layer.post_attention_layernorm,
            "pre_feedforward_layernorm": self.work_layer.pre_feedforward_layernorm,
            "post_feedforward_layernorm": self.work_layer.post_feedforward_layernorm,
        }

        self.sidecar = sidecar
        self.engram = engram
        self.sidecar_state = SidecarStreamingState()
        self.sidecar_enabled = sidecar is not None

        # Host-RAM Lexical & Causal-Centered Semantic Page Router (0 B GPU VRAM!)
        self._tok_history: list[int] = []
        self._indexed_pages: int = 0
        self._inverted: dict[int, dict[int, int]] = {}
        self._page_doc_freq: Counter[int] = Counter()
        self._sem_stage: list[torch.Tensor] = []
        self._sem_stage_len: int = 0
        self._sem_seen_total: int = 0
        self._sem_run_sum: torch.Tensor | None = None
        self._sem_centroids: list[torch.Tensor] = []
        self._sem_mat: torch.Tensor | None = None
        self._sem_mat_n: int = 0
        self._last_query_hidden: torch.Tensor | None = None

    def reset_router_and_sidecar(self) -> None:
        self.sidecar_state = SidecarStreamingState()
        self._tok_history.clear()
        self._indexed_pages = 0
        self._inverted.clear()
        self._page_doc_freq.clear()
        self._sem_stage.clear()
        self._sem_stage_len = 0
        self._sem_seen_total = 0
        self._sem_run_sum = None
        self._sem_centroids.clear()
        self._sem_mat = None
        self._sem_mat_n = 0
        self._last_query_hidden = None

    def build_full_kv_cache(self) -> DynamicCache:
        return DynamicCache(config=self.text_cfg)

    def build_bounded_cache(self, window_size: int | None = None, sink_size: int | None = None) -> SinkWindowCache:
        W = self.profile.safe_window if window_size is None else int(window_size)
        S = self.profile.safe_sink if sink_size is None else int(sink_size)
        # All 13 global layers in Muse Glimmer 1.5 are NoPE -> rephase_sink=False, inv_freq=None!
        return SinkWindowCache(
            config=self.text_cfg,
            profile=self.profile,
            window_size=W,
            sink_size=S,
            rephase_sink=False,
            inv_freq=None,
            rotary_dim=None,
        )

    def build_tiered_cache(
        self,
        *,
        window_size: int | None = None,
        sink_size: int | None = None,
        recall_slots: int = 512,
        page_size: int = 16,
        macro_pages: int = 32,
        candidate_mult: int = 4,
        strict_causal_chunk: bool = True,
        quantize_host_int8: bool = True,
    ) -> SinkWindowCache:
        W = self.profile.safe_window if window_size is None else int(window_size)
        S = self.profile.safe_sink if sink_size is None else int(sink_size)
        cache = SinkWindowCache(
            config=self.text_cfg,
            profile=self.profile,
            window_size=W,
            sink_size=S,
            rephase_sink=False,
            inv_freq=None,
            rotary_dim=None,
        )
        for idx in cache.full_attention_indices:
            cache.layers[idx] = TieredEvictedPageLayer(
                window_size=W,
                sink_size=S,
                recall_slots=recall_slots,
                page_size=page_size,
                macro_pages=macro_pages,
                candidate_mult=candidate_mult,
                token_level_refinement=True,
                strict_causal_chunk=strict_causal_chunk,
                rephase_sink=False,  # Global layers are NoPE!
                rephase_recall_beyond=None,  # NoPE needs zero RoPE rephasing even at 1M tokens!
                inv_freq=None,
                rotary_dim=None,
                quantize_host_int8=quantize_host_int8,
            )
        return cache

    def build_strict_o1_pyramid_cache(
        self,
        cfg: StrictO1PyramidConfig | None = None,
        *,
        gist_encoder: NeuralTopicGistEncoder | None = None,
    ) -> tuple[SinkWindowCache, HostPyramidKV, TBCRStrictO1Controller]:
        """Builds Strict Total-O(1) Pyramid Cache + HostPyramidKV + TBCRStrictO1Controller for 30B OOC."""
        if cfg is None:
            cfg = StrictO1PyramidConfig(
                window_size=self.profile.safe_window,
                sink_size=self.profile.safe_sink,
                recall_slots=512,
                rephase_recall_beyond=None,  # All 13 global layers in Muse Glimmer 1.5 are NoPE!
            )
        cache = SinkWindowCache(
            config=self.text_cfg,
            profile=self.profile,
            window_size=cfg.window_size,
            sink_size=cfg.sink_size,
            rephase_sink=False,
            inv_freq=None,
            rotary_dim=None,
        )
        full_indices = sorted(cache.full_attention_indices)
        hkv = int(self.text_cfg.num_key_value_heads)
        dh = int(self.text_cfg.head_dim)
        hidden_size = int(self.text_cfg.hidden_size)
        pyramid = HostPyramidKV(
            cfg,
            num_global_layers=len(full_indices),
            hkv=hkv,
            dh=dh,
            hidden_size=hidden_size,
            inv_freq=None,
            rotary_dim=None,
            tokenizer=self.tokenizer,
            gist_encoder=gist_encoder,
        )
        for li, idx in enumerate(full_indices):
            cache.layers[idx] = StrictO1PyramidLayer(
                cfg,
                pyramid=pyramid,
                layer_local_idx=li,
                rephase_sink=False,
                inv_freq=None,
                rotary_dim=None,
            )
        ctrl = TBCRStrictO1Controller(
            None,
            self.profile,
            cache,
            pyramid,
            cfg,
            device=self.device,
            dtype=self.dtype,
            attach_model_hooks=False,
        )
        return cache, pyramid, ctrl

    @torch.inference_mode()
    def _load_layer_into_work(self, layer_idx: int) -> None:
        lq = self.store.layers_q[layer_idx]
        ln = self.store.layers_norm[layer_idx]
        for sub, lin in self._work_linears.items():
            w = lq[sub].dequant_on(self.device, out_dtype=self.dtype)
            lin.weight.copy_(w)
            del w
        for nm, mod in self._work_norms.items():
            mod.weight.copy_(ln[nm])

        lp = self.profile.layers[layer_idx]
        attn = self.work_layer.self_attn
        attn.layer_idx = layer_idx
        attn.is_local_attention = (lp.kind == "sliding_attention")
        attn.sliding_window = lp.native_window if attn.is_local_attention else None

    @torch.inference_mode()
    def embed(self, chunk_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Gather-only dequantized embedding (<30 MiB VRAM)."""
        B, C = chunk_ids_cpu.shape
        flat = chunk_ids_cpu.reshape(-1).to(torch.long)
        w_rows = self.store.embed_tokens.dequant_rows_on(flat, self.device, out_dtype=self.dtype)
        emb = w_rows.view(B, C, self.text_cfg.hidden_size)
        return self.embed_norm(emb)

    @torch.inference_mode()
    def lm_head_logits(
        self,
        hidden: torch.Tensor,
        *,
        apply_postproc: bool = True,
        out_on_cpu: bool = False,
        seq_chunk: int = 512,
    ) -> torch.Tensor:
        """Vocab-chunked (and seq-chunked for large T) dequantized lm_head (<1.2 GiB peak VRAM for V=202,048)."""
        B, T, _ = hidden.shape
        V = self.text_cfg.vocab_size
        step = self.lm_head_vocab_chunk
        if T <= seq_chunk and not out_on_cpu:
            h_norm = self.final_norm(hidden)
            chunks: list[torch.Tensor] = []
            for r0 in range(0, V, step):
                r1 = min(V, r0 + step)
                w_sub = self.store.lm_head.dequant_slice_on(r0, r1, self.device, out_dtype=self.dtype)
                chunks.append(F.linear(h_norm, w_sub))
                del w_sub
            logits = torch.cat(chunks, dim=-1)
            if apply_postproc:
                logits = apply_native_logit_postproc(logits, self.profile)
            return logits

        # Large-T / CPU-output path: dequantize each vocab slice ONCE across all seq chunks -> fast & O(1) GPU VRAM!
        out_cpu = torch.empty((B, T, V), dtype=self.dtype, device="cpu")
        h_norm_all = self.final_norm(hidden)
        for r0 in range(0, V, step):
            r1 = min(V, r0 + step)
            w_sub = self.store.lm_head.dequant_slice_on(r0, r1, self.device, out_dtype=self.dtype)
            for ts in range(0, T, seq_chunk):
                te = min(T, ts + seq_chunk)
                sub_l = F.linear(h_norm_all[:, ts:te, :], w_sub)
                if apply_postproc:
                    sub_l = apply_native_logit_postproc(sub_l, self.profile)
                out_cpu[:, ts:te, r0:r1].copy_(sub_l.cpu())
                del sub_l
            del w_sub
        return out_cpu if out_on_cpu else out_cpu.to(self.device)

    def _ingest_router_tokens(self, token_ids: list[int], page_size: int = 16) -> None:
        self._tok_history.extend(token_ids)
        S = self.profile.safe_sink
        total_post = max(0, len(self._tok_history) - S)
        n_sealed = total_post // page_size
        while self._indexed_pages < n_sealed:
            pid = self._indexed_pages
            s = S + pid * page_size
            cnt = Counter(self._tok_history[s : s + page_size])
            for tid, tf in cnt.items():
                d = self._inverted.get(tid)
                if d is None:
                    self._inverted[tid] = {pid: tf}
                else:
                    d[pid] = tf
                self._page_doc_freq[tid] += 1
            self._indexed_pages += 1

    def _ingest_semantic_hidden(self, h_gpu: torch.Tensor, page_size: int = 16) -> None:
        if h_gpu.shape[0] != 1:
            return
        hc = h_gpu[0].detach().float().cpu()
        self._last_query_hidden = hc
        C_h = hc.shape[0]
        if self._sem_run_sum is None:
            self._sem_run_sum = torch.zeros((hc.shape[-1],), dtype=torch.float32)
        csum = self._sem_run_sum.unsqueeze(0) + torch.cumsum(hc, dim=0)
        cnts = torch.arange(self._sem_seen_total + 1, self._sem_seen_total + C_h + 1, dtype=torch.float32).unsqueeze(1)
        centered = hc - (csum / cnts)
        self._sem_run_sum = csum[-1].clone()
        S = self.profile.safe_sink
        skip = max(0, S - self._sem_seen_total)
        self._sem_seen_total += C_h
        if skip < C_h:
            sub = centered[skip:]
            self._sem_stage.append(sub)
            self._sem_stage_len += int(sub.shape[0])
            if self._sem_stage_len >= page_size:
                cat = torch.cat(self._sem_stage, dim=0) if len(self._sem_stage) > 1 else self._sem_stage[0]
                n_full = cat.shape[0] // page_size
                for pi in range(n_full):
                    seg = cat[pi * page_size : (pi + 1) * page_size]
                    cen = F.normalize(seg.mean(dim=0, keepdim=True), dim=-1)[0].to(torch.float16)
                    self._sem_centroids.append(cen)
                rem = cat.shape[0] - n_full * page_size
                if rem > 0:
                    self._sem_stage = [cat[n_full * page_size :].contiguous()]
                    self._sem_stage_len = rem
                else:
                    self._sem_stage.clear()
                    self._sem_stage_len = 0

    def route_pages_for_query(
        self,
        cache: SinkWindowCache,
        query_tokens: list[int],
        *,
        t0: int,
        window_size: int,
        page_size: int = 16,
        router_top_pages: int = 24,
        context_expand_radius: int = 1,
        router_score_ratio: float = 0.72,
    ) -> list[int]:
        """Boundary-invariant 2-page span BM25-IDF + Bigram + Causal-Centered Semantic router (identical to Gate 4C)."""
        S = cache.sink_size
        rec_start = max(S, t0 - (window_size - 1))
        n_elig = min(self._indexed_pages, max(0, (rec_start - S) // page_size))
        if n_elig <= 0:
            return []

        N = max(1, self._indexed_pages)
        span_scores: dict[int, float] = {}
        lex_span: dict[int, float] = {}
        max_matched_idf = 0.0

        if query_tokens:
            q_cnt = Counter(query_tokens)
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
                w = (idf * idf) * (1.0 + 0.5 * math.log(qtf)) / (float(df) ** 0.75)
                term_weight[tid] = w
                for pid in postings.keys():
                    if pid < n_elig:
                        page_hits.setdefault(pid, set()).add(tid)

            if page_hits:
                cand_starts: set[int] = set()
                for pid in page_hits:
                    cand_starts.add(pid)
                    if pid > 0:
                        cand_starts.add(pid - 1)
                for sp in cand_starts:
                    u_terms = set(page_hits.get(sp, ()))
                    if sp + 1 < n_elig:
                        u_terms.update(page_hits.get(sp + 1, ()))
                    if u_terms:
                        lex_span[sp] = sum(term_weight[t] for t in u_terms)

                q_bigrams: dict[tuple[int, int], float] = {}
                for i in range(len(query_tokens) - 1):
                    a, b = query_tokens[i], query_tokens[i + 1]
                    if a in term_weight and b in term_weight:
                        q_bigrams[(a, b)] = 0.5 * (term_weight[a] + term_weight[b])
                if q_bigrams:
                    for sp, base_sc in sorted(lex_span.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:64]:
                        tok_s = S + sp * page_size
                        tok_e = min(len(self._tok_history), S + min(n_elig, sp + 2) * page_size)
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

        strong_rare_lex = bool(lex_span) and (max_matched_idf >= 5.0)
        qh = self._last_query_hidden
        if qh is not None and len(self._sem_centroids) > 0:
            n_sem = min(n_elig, len(self._sem_centroids))
            if n_sem > 0:
                if self._sem_mat_n < len(self._sem_centroids):
                    self._sem_mat = torch.stack(self._sem_centroids, dim=0)
                    self._sem_mat_n = len(self._sem_centroids)
                assert self._sem_mat is not None and self._sem_run_sum is not None
                mu = self._sem_run_sum / max(1, self._sem_seen_total)
                q_cen = F.normalize((qh.mean(dim=0) - mu).unsqueeze(0), dim=-1)[0]
                sim = torch.mv(self._sem_mat[:n_sem].float(), q_cen)
                k_sem = min(n_sem, max(16, router_top_pages * 2))
                vals, idxs = torch.topk(sim, k=k_sem)
                v_max = float(vals[0].item())
                v_min = float(vals[-1].item())
                span_v = max(1e-6, v_max - v_min)
                sem_w = 0.06 if strong_rare_lex else (0.65 if lex_span else 1.0)
                max_ls_val = max(lex_span.values()) if lex_span else 1.0
                for sv, pi in zip(vals.tolist(), idxs.tolist()):
                    norm_s = (sv - v_min) / span_v
                    span_scores[pi] = span_scores.get(pi, 0.0) + sem_w * norm_s
                    if pi > 0 and (pi - 1) in lex_span:
                        span_scores[pi - 1] = max(
                            span_scores.get(pi - 1, 0.0), (lex_span[pi - 1] / max(1e-8, max_ls_val)) + sem_w * norm_s
                        )

        if not span_scores:
            return []
        ranked = sorted(span_scores.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        top_score = ranked[0][1]
        eff_ratio = max(router_score_ratio, 0.85) if strong_rare_lex else min(router_score_ratio, 0.65)
        min_keep = top_score * eff_ratio

        picked: list[int] = []
        seen: set[int] = set()
        for sp, sc in ranked:
            if sc < min_keep and picked:
                break
            expand = [sp]
            if sp + 1 < n_elig:
                expand.append(sp + 1)
            for d in range(1, context_expand_radius + 1):
                expand.append(sp + 1 + d)
                expand.append(sp - d)
            for cand in expand:
                if 0 <= cand < n_elig and cand not in seen:
                    picked.append(cand)
                    seen.add(cand)
                    if len(picked) >= router_top_pages:
                        break
            if len(picked) >= router_top_pages:
                break

        for idx in cache.full_attention_indices:
            lyr = cache.layers[idx]
            if isinstance(lyr, TieredEvictedPageLayer):
                lyr.forced_page_ids = picked
        return picked

    def clear_forced_pages(self, cache: SinkWindowCache) -> None:
        for idx in cache.full_attention_indices:
            lyr = cache.layers[idx]
            if isinstance(lyr, TieredEvictedPageLayer):
                lyr.forced_page_ids = None

    @torch.inference_mode()
    def forward_chunk(
        self,
        chunk_ids_cpu: torch.Tensor,  # [1, C] CPU long
        cache: DynamicCache | SinkWindowCache | None,
        *,
        is_tiered: bool = False,
        pyramid_ctrl: TBCRStrictO1Controller | None = None,
        compute_logits: bool = True,
        logits_last_only: bool = False,
        return_taps: bool = False,
        record_router_state: bool = False,
    ) -> dict[str, Any]:
        """Runs a single chunk [1, C] through all 52 layers of real Muse Glimmer 1.5 INT4."""
        B, C = chunk_ids_cpu.shape
        t0 = cache.get_seq_length() if cache is not None else 0
        if pyramid_ctrl is not None:
            pyramid_ctrl.push_tokens(t0, chunk_ids_cpu[0].tolist())
        pos_ids = compute_chunk_position_ids(
            t_start=t0,
            chunk_len=C,
            batch_size=B,
            device=self.device,
            position_mode=self.profile.position_mode,
            max_positions=self.profile.max_positions,
        )

        hidden = self.embed(chunk_ids_cpu)
        pos_emb = self.rotary(hidden, pos_ids)

        if cache is None or not isinstance(cache, SinkWindowCache) or (t0 == 0 and C <= cache.window_size):
            mask_kwargs = {
                "config": self.text_cfg,
                "inputs_embeds": hidden,
                "attention_mask": None,
                "past_key_values": None if (cache is None or t0 == 0) else cache,
                "position_ids": pos_ids,
            }
            attn_mask: Any = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }
        elif pyramid_ctrl is not None:
            attn_mask = make_chunk_pyramid_mask(
                self.config,
                self.profile,
                cache,
                t0=t0,
                chunk_len=C,
                batch_size=B,
                device=self.device,
                dtype=self.dtype,
                position_ids=pos_ids,
            )
        elif is_tiered:
            attn_mask = make_chunk_tiered_mask(
                self.config,
                self.profile,
                cache,
                t0=t0,
                chunk_len=C,
                batch_size=B,
                device=self.device,
                dtype=self.dtype,
                position_ids=pos_ids,
            )
        else:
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

        tap_idx = self.profile.tap_layers[0] if self.profile.tap_layers else 35
        sem_layer_idx = 35  # 35 / 51 = 68.6% depth (also a Global NoPE layer!)
        last_full_idx = max(cache.full_attention_indices) if isinstance(cache, SinkWindowCache) and cache.full_attention_indices else -1
        tap_hidden: torch.Tensor | None = None
        layer_types = self.text_cfg.layer_types
        layer_rope_theta = self.text_cfg.layer_rope_theta
        hq = self.text_cfg.num_attention_heads
        dh = self.text_cfg.head_dim

        for i in range(self.store.num_layers):
            self._load_layer_into_work(i)
            lt_key = layer_types[i]
            if isinstance(attn_mask, dict):
                l_mask = attn_mask.get(lt_key)
            else:
                l_mask = attn_mask
            l_pos_emb = pos_emb if layer_rope_theta[i] else None

            # Populate exact post-qk_norm, post-qk_scale_factor query + bind shared scratch mask for StrictO1PyramidLayer!
            if pyramid_ctrl is not None and isinstance(cache, SinkWindowCache) and i in cache.full_attention_indices:
                lyr = cache.layers[i]
                if isinstance(lyr, StrictO1PyramidLayer):
                    l_mask = pyramid_ctrl.bind_shared_mask_for_layer(lyr, l_mask, C, hq)
                    need_for_router = (i == last_full_idx) and (not lyr.bulk_ingest_mode)
                    if (not lyr.bulk_ingest_mode and lyr.recall_slots > 0) or need_for_router:
                        elig = lyr._eligible_slot_count(lyr.cumulative_length)
                        need_q = (
                            need_for_router
                            or elig > lyr.recall_slots
                            or (lyr.strict_causal_chunk and lyr.cumulative_length + C >= lyr.window_size + lyr.sink_size)
                        )
                        if need_q:
                            h_in = self.work_layer.input_layernorm(hidden)
                            attn = self.work_layer.self_attn
                            q_raw = attn.q_proj(h_in).view(B, C, hq, dh).transpose(1, 2)
                            q_normed = attn.qk_norm(q_raw) * attn.qk_scale_factor
                            lyr.pending_query = q_normed.detach()
                            if i == last_full_idx and B == 1:
                                pyramid_ctrl._last_query_q = q_normed[0, :, -16:, :].detach().float().cpu()
                            del h_in, q_raw
            elif is_tiered and isinstance(cache, SinkWindowCache) and i in cache.full_attention_indices:
                lyr = cache.layers[i]
                if isinstance(lyr, TieredEvictedPageLayer) and (not lyr.bulk_ingest_mode) and lyr.recall_slots > 0:
                    need_q = (
                        lyr._eligible_token_count(lyr.cumulative_length) > lyr.recall_slots
                        or (lyr.strict_causal_chunk and lyr.cumulative_length + C >= lyr.window_size + lyr.sink_size)
                    )
                    if need_q:
                        h_in = self.work_layer.input_layernorm(hidden)
                        attn = self.work_layer.self_attn
                        q_raw = attn.q_proj(h_in).view(B, C, hq, dh).transpose(1, 2)
                        q_normed = attn.qk_norm(q_raw) * attn.qk_scale_factor
                        # Global layers are NoPE (`l_pos_emb is None`), so q_normed is exact final query!
                        lyr.pending_query = q_normed.detach()
                        del h_in, q_raw

            out = self.work_layer(
                hidden,
                attention_mask=l_mask,
                position_embeddings=l_pos_emb,
                position_ids=pos_ids,
                past_key_values=cache,
            )
            hidden = out[0] if isinstance(out, tuple) else out

            if i == tap_idx and (return_taps or (self.sidecar is not None and self.sidecar_enabled)):
                tap_hidden = hidden.detach().clone()
            if i == sem_layer_idx:
                if pyramid_ctrl is not None:
                    pyramid_ctrl.record_semantic_hidden(hidden)
                elif record_router_state:
                    self._ingest_semantic_hidden(hidden)

        if pyramid_ctrl is not None:
            pyramid_ctrl.commit_evicted_after_chunk()
        elif record_router_state:
            self._ingest_router_tokens(chunk_ids_cpu[0].tolist())

        final_pre_sidecar = hidden.detach().clone() if return_taps else None
        if self.sidecar is not None and self.sidecar_enabled:
            if self.sidecar.cfg.dual_tap and tap_hidden is not None:
                hidden = self.sidecar.forward_chunk(hidden, hidden, self.sidecar_state, write_tap_hidden=tap_hidden)
            else:
                t_in = tap_hidden if tap_hidden is not None else hidden
                hidden = self.sidecar.forward_chunk(t_in, hidden, self.sidecar_state)

        logits = None
        if compute_logits:
            h_for_head = hidden[:, -1:, :] if logits_last_only else hidden
            logits = self.lm_head_logits(
                h_for_head,
                apply_postproc=True,
                out_on_cpu=(not logits_last_only and h_for_head.shape[1] > 256),
            )

        return {
            "logits": logits,
            "tap_hidden": tap_hidden,
            "final_hidden": final_pre_sidecar,
        }

    @torch.inference_mode()
    def extract_semantic_hidden(
        self,
        input_ids_cpu: torch.Tensor,  # [1, T]
        *,
        sem_layer_idx: int = 35,
        return_final: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Early-exit forward stopping at `sem_layer_idx` (70% depth), or returning `(h_sem, h_final)` for Affine J-Lens."""
        B, C = input_ids_cpu.shape
        hidden = self.embed(input_ids_cpu)
        pos_ids = torch.arange(0, C, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, C)
        pos_emb = self.rotary(hidden, pos_ids)
        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": hidden,
            "attention_mask": None,
            "past_key_values": None,
            "position_ids": pos_ids,
        }
        attn_mask = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        layer_types = self.text_cfg.layer_types
        layer_rope_theta = self.text_cfg.layer_rope_theta
        sem_idx = min(int(sem_layer_idx), self.store.num_layers - 1)
        stop_idx = (self.store.num_layers - 1) if return_final else sem_idx
        h_sem: torch.Tensor | None = None
        for i in range(stop_idx + 1):
            self._load_layer_into_work(i)
            l_mask = attn_mask.get(layer_types[i])
            l_pos_emb = pos_emb if layer_rope_theta[i] else None
            out = self.work_layer(
                hidden,
                attention_mask=l_mask,
                position_embeddings=l_pos_emb,
                position_ids=pos_ids,
                past_key_values=None,
            )
            hidden = out[0] if isinstance(out, tuple) else out
            if i == sem_idx:
                h_sem = hidden.detach().clone() if return_final else hidden.detach()
        if return_final:
            assert h_sem is not None
            return h_sem, hidden.detach()
        assert h_sem is not None
        return h_sem

    @torch.inference_mode()
    def stream_forward(
        self,
        input_ids_cpu: torch.Tensor,  # [1, T]
        cache: DynamicCache | SinkWindowCache | None,
        *,
        is_tiered: bool = False,
        pyramid_ctrl: TBCRStrictO1Controller | None = None,
        chunk_size: int = 8,
        prefill_initial_window: bool = True,
        return_all_logits: bool = True,
        bulk_ingest: bool = False,
        record_router_state: bool = False,
    ) -> torch.Tensor:
        """Streams `[1, T]` through real Muse Glimmer 1.5 INT4 and returns `[T, V]` CPU BF16 logits (or last `[1, 1, V]`)."""
        _, T = input_ids_cpu.shape
        if pyramid_ctrl is not None:
            pyramid_ctrl.set_bulk_ingest_mode(bulk_ingest)
        elif is_tiered and isinstance(cache, SinkWindowCache):
            for idx in cache.full_attention_indices:
                lyr = cache.layers[idx]
                if isinstance(lyr, TieredEvictedPageLayer):
                    lyr.bulk_ingest_mode = bulk_ingest

        collected: list[torch.Tensor] = []
        last_logits: torch.Tensor | None = None
        pos = 0
        W = cache.window_size if isinstance(cache, SinkWindowCache) else T
        while pos < T:
            t0 = cache.get_seq_length() if cache is not None else 0
            if prefill_initial_window and pos == 0 and t0 == 0 and not bulk_ingest:
                c_len = min(W, T)
            else:
                c_eff = chunk_size if (bulk_ingest or pyramid_ctrl is None) else min(chunk_size, pyramid_ctrl.c_max)
                c_len = min(c_eff, T - pos)
            chunk = input_ids_cpu[:, pos : pos + c_len]
            res = self.forward_chunk(
                chunk,
                cache,
                is_tiered=is_tiered,
                pyramid_ctrl=pyramid_ctrl,
                compute_logits=(return_all_logits or (pos + c_len >= T)),
                logits_last_only=(not return_all_logits),
                record_router_state=record_router_state,
            )
            if return_all_logits:
                assert res["logits"] is not None
                collected.append(res["logits"][0].detach().cpu())
            else:
                last_logits = res["logits"]
            pos += c_len

        if return_all_logits:
            return torch.cat(collected, dim=0)
        assert last_logits is not None
        return last_logits

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_ids_cpu: torch.Tensor,  # [1, L_q]
        cache: SinkWindowCache,
        *,
        max_new_tokens: int = 24,
        is_tiered: bool = True,
        pyramid_ctrl: TBCRStrictO1Controller | None = None,
        use_router: bool = True,
        commit_turn_state: bool = False,
        reroute_interval: int = 8,
    ) -> list[int]:
        """Runs adaptive per-turn TBCR routed query prefill + greedy decoding with Strict O(1) KV (Abstention Always-ON)."""
        t0 = cache.get_seq_length()
        if pyramid_ctrl is not None:
            pyramid_ctrl.set_bulk_ingest_mode(False)
            q_ids_list = prompt_ids_cpu[0].tolist()
            diag: dict[str, Any] = {}
            if use_router:
                diag = pyramid_ctrl.route_blocks_for_query(
                    q_ids_list, t0=t0, commit_turn_state=False, history_end_pos=t0
                )
            if prompt_ids_cpu.shape[1] > 1:
                self.forward_chunk(
                    prompt_ids_cpu[:, :-1],
                    cache,
                    pyramid_ctrl=pyramid_ctrl,
                    compute_logits=False,
                )
                if use_router:
                    diag = pyramid_ctrl.route_blocks_for_query(
                        q_ids_list,
                        t0=cache.get_seq_length(),
                        query_hidden=pyramid_ctrl._last_query_hidden,
                        query_q=pyramid_ctrl._last_query_q,
                        commit_turn_state=commit_turn_state,
                        history_end_pos=t0,
                    )
                res = self.forward_chunk(
                    prompt_ids_cpu[:, -1:],
                    cache,
                    pyramid_ctrl=pyramid_ctrl,
                    compute_logits=True,
                    logits_last_only=True,
                )
            else:
                res = self.forward_chunk(
                    prompt_ids_cpu,
                    cache,
                    pyramid_ctrl=pyramid_ctrl,
                    compute_logits=True,
                    logits_last_only=True,
                )
            next_tok = int(res["logits"][0, -1].argmax().item())
            gen = [next_tok]
            eos_id = self.tokenizer.eos_token_id
            is_flat_hybrid = (not diag.get("abstained", False)) and (diag.get("regime") == "flat_hybrid")
            for step_i in range(max_new_tokens - 1):
                if eos_id is not None and next_tok == eos_id:
                    break
                if use_router and is_flat_hybrid and reroute_interval > 0 and ((step_i + 1) % reroute_interval == 0):
                    pyramid_ctrl.route_blocks_for_query(
                        q_ids_list + gen,
                        t0=cache.get_seq_length(),
                        query_hidden=pyramid_ctrl._last_query_hidden,
                        query_q=pyramid_ctrl._last_query_q,
                        commit_turn_state=False,
                        history_end_pos=t0,
                    )
                step_ids = torch.tensor([[next_tok]], dtype=torch.long)
                res = self.forward_chunk(
                    step_ids,
                    cache,
                    pyramid_ctrl=pyramid_ctrl,
                    compute_logits=True,
                    logits_last_only=True,
                )
                next_tok = int(res["logits"][0, -1].argmax().item())
                gen.append(next_tok)
            if use_router:
                pyramid_ctrl.clear_routing()
            return gen

        if is_tiered and use_router:
            self.route_pages_for_query(
                cache,
                prompt_ids_cpu[0].tolist(),
                t0=t0,
                window_size=cache.window_size,
            )
        # Ensure bulk_ingest is off for query + decode
        if is_tiered:
            for idx in cache.full_attention_indices:
                lyr = cache.layers[idx]
                if isinstance(lyr, TieredEvictedPageLayer):
                    lyr.bulk_ingest_mode = False

        res = self.forward_chunk(
            prompt_ids_cpu,
            cache,
            is_tiered=is_tiered,
            compute_logits=True,
            logits_last_only=True,
            record_router_state=False,
        )
        next_tok = int(res["logits"][0, -1].argmax().item())
        gen = [next_tok]
        eos_id = self.tokenizer.eos_token_id
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and next_tok == eos_id:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long)
            res = self.forward_chunk(
                step_ids,
                cache,
                is_tiered=is_tiered,
                compute_logits=True,
                logits_last_only=True,
                record_router_state=False,
            )
            next_tok = int(res["logits"][0, -1].argmax().item())
            gen.append(next_tok)
        if is_tiered and use_router:
            self.clear_forced_pages(cache)
        return gen
