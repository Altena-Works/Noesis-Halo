"""0-bit Exact BF16 Hybrid Out-of-Core (OOC) Wrapper for Large Dense Models (e.g., llm-jp-4.2-8b-thinking) on 16 GB GPUs.

Keeps 100% of backbone weights bit-exact (`nn.Parameter` unchanged, SHA-256 verifiable):
  - `embed_tokens` stays on CPU (0.05 ms lookup -> CUDA)
  - `lm_head` stays on pinned CPU (4-way vocab-sliced GPU matmul, optional skip during bulk_ingest)
  - First N decoder layers (`<= gpu_layer_budget_gib`) stay permanently resident on CUDA
  - Remaining tail decoder layers stream from pinned CPU RAM one layer at a time during forward
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def model_compute_device(model: nn.Module) -> torch.device:
    """Returns primary CUDA compute device if any parameter resides on CUDA, else first parameter's device."""
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return next(model.parameters()).device


class CPUOffloadEmbedding(nn.Module):
    """0-bit exact CPU embedding lookup returning activations on `target_device`."""

    def __init__(self, orig_embed: nn.Embedding, target_device: torch.device) -> None:
        super().__init__()
        self.weight = orig_embed.weight  # same nn.Parameter on CPU
        self.padding_idx = orig_embed.padding_idx
        self.max_norm = orig_embed.max_norm
        self.norm_type = orig_embed.norm_type
        self.scale_grad_by_freq = orig_embed.scale_grad_by_freq
        self.sparse = orig_embed.sparse
        self.num_embeddings = orig_embed.num_embeddings
        self.embedding_dim = orig_embed.embedding_dim
        self.target_device = target_device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = input_ids.detach().to("cpu", non_blocking=False)
        out_cpu = F.embedding(
            ids_cpu,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
        return out_cpu.to(self.target_device, non_blocking=True)


class SlicedGPUOffloadLMHead(nn.Module):
    """0-bit exact pinned-CPU LM head with vocab-sliced GPU projection and bulk-ingest skip."""

    def __init__(
        self,
        orig_lm_head: nn.Linear,
        target_device: torch.device,
        *,
        vocab_chunks: int = 4,
        time_chunk: int = 64,
    ) -> None:
        super().__init__()
        # Pin weight in-place on CPU without modifying bits
        if not orig_lm_head.weight.is_pinned() and torch.cuda.is_available():
            try:
                orig_lm_head.weight.data = orig_lm_head.weight.data.pin_memory()
            except Exception:
                pass
        self.weight = orig_lm_head.weight
        self.bias = orig_lm_head.bias
        self.in_features = orig_lm_head.in_features
        self.out_features = orig_lm_head.out_features
        self.target_device = target_device
        self.vocab_chunks = max(1, int(vocab_chunks))
        self.time_chunk = max(1, int(time_chunk))
        # Runtime flags (controlled by streaming harness to skip wasted logits during bulk ingestion)
        self.skip_logits: bool = False
        self.last_token_only: bool = False
        self.return_on_cpu_above_t: int = 64

    @torch.inference_mode()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        if self.skip_logits:
            return torch.zeros((B, 1, 1), device=hidden_states.device, dtype=hidden_states.dtype)

        x = hidden_states[:, -1:, :] if self.last_token_only else hidden_states
        T_eff = x.shape[1]
        V = self.out_features
        v_step = (V + self.vocab_chunks - 1) // self.vocab_chunks
        return_cpu = T_eff > self.return_on_cpu_above_t

        if return_cpu:
            out_cpu = torch.empty((B, T_eff, V), device="cpu", dtype=x.dtype)
            for ts in range(0, T_eff, self.time_chunk):
                te = min(T_eff, ts + self.time_chunk)
                xt = x[:, ts:te, :]
                for vs in range(0, V, v_step):
                    ve = min(V, vs + v_step)
                    w_gpu = self.weight[vs:ve].to(self.target_device, non_blocking=True)
                    b_gpu = self.bias[vs:ve].to(self.target_device, non_blocking=True) if self.bias is not None else None
                    out_cpu[:, ts:te, vs:ve] = F.linear(xt, w_gpu, b_gpu).to("cpu")
                    del w_gpu, b_gpu
            return out_cpu

        parts: list[torch.Tensor] = []
        for vs in range(0, V, v_step):
            ve = min(V, vs + v_step)
            w_gpu = self.weight[vs:ve].to(self.target_device, non_blocking=True)
            b_gpu = self.bias[vs:ve].to(self.target_device, non_blocking=True) if self.bias is not None else None
            parts.append(F.linear(x, w_gpu, b_gpu))
            del w_gpu, b_gpu
        return torch.cat(parts, dim=-1)


def _attach_overlap_double_buffer_stream_hooks(
    gpu_resident_layers: list[nn.Module],
    streamed_layers: list[nn.Module],
    target_device: torch.device,
) -> tuple[list[tuple[Any, Any]], dict[str, Any]]:
    """HorizonKV-inspired Overlap-Aware Double-Buffered Async Layer Streaming.

    Uses a dedicated CUDA copy stream and 2 pre-allocated GPU staging buffers so PCIe H2D weight
    transfer for tail layer `j+1` overlaps with GPU attention/MLP compute of layer `j` (0-bit exact,
    zero per-layer cudaMalloc churn).
    """
    if not streamed_layers:
        return [], {"overlap_double_buffer": False, "staging_gib": 0.0}

    # Pin all streamed layer parameters on CPU once for async DMA
    cpu_backups: list[dict[str, torch.Tensor]] = []
    for lyr in streamed_layers:
        bk: dict[str, torch.Tensor] = {}
        for name, p in lyr.named_parameters():
            if p.device.type == "cpu" and torch.cuda.is_available() and not p.is_pinned():
                try:
                    p.data = p.data.pin_memory()
                except Exception:
                    pass
            bk[name] = p.data
        cpu_backups.append(bk)

    # Check if all streamed layers share identical parameter keys/shapes/dtypes for zero-alloc staging reuse
    ref_sig = {k: (tuple(v.shape), v.dtype) for k, v in cpu_backups[0].items()}
    homogeneous = (target_device.type == "cuda") and all(
        {k: (tuple(v.shape), v.dtype) for k, v in bk.items()} == ref_sig for bk in cpu_backups
    )

    hooks: list[tuple[Any, Any]] = []
    if not homogeneous:
        # Fallback for heterogeneous layers: simple async H2D + restore
        for j, lyr in enumerate(streamed_layers):
            bk = cpu_backups[j]

            def _mk_fb(bmap: dict[str, torch.Tensor]):
                def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    for name, p in mod.named_parameters():
                        p.data = bmap[name].to(target_device, non_blocking=True)

                def _post(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
                    for name, p in mod.named_parameters():
                        p.data = bmap[name]

                return _pre, _post

            pre_fn, post_fn = _mk_fb(bk)
            hooks.append((lyr.register_forward_pre_hook(pre_fn, with_kwargs=True), lyr.register_forward_hook(post_fn, with_kwargs=True)))
        return hooks, {"overlap_double_buffer": False, "staging_gib": 0.0}

    n_slots = min(2, len(streamed_layers))
    copy_stream = torch.cuda.Stream(device=target_device)
    staging: list[dict[str, torch.Tensor]] = [
        {name: torch.empty_like(t, device=target_device) for name, t in cpu_backups[0].items()}
        for _ in range(n_slots)
    ]
    staging_bytes = sum(t.numel() * t.element_size() for slot in staging for t in slot.values())
    ev_ready = [torch.cuda.Event() for _ in range(n_slots)]
    ev_done = [torch.cuda.Event() for _ in range(n_slots)]
    slot_owner: list[int] = [-1] * n_slots
    slot_used_once: list[bool] = [False] * n_slots

    def _prefetch(j: int) -> None:
        if j < 0 or j >= len(streamed_layers):
            return
        s = j % n_slots
        if slot_owner[s] == j:
            return
        with torch.cuda.stream(copy_stream):
            if slot_used_once[s]:
                copy_stream.wait_event(ev_done[s])
            st_map = staging[s]
            bk_map = cpu_backups[j]
            for name, cpu_t in bk_map.items():
                st_map[name].copy_(cpu_t, non_blocking=True)
            ev_ready[s].record(copy_stream)
        slot_owner[s] = j

    # Kick off prefetch of streamed layer 0 during the last GPU-resident layer's compute!
    if gpu_resident_layers:
        def _lead_pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            _prefetch(0)

        h_lead = gpu_resident_layers[-1].register_forward_pre_hook(_lead_pre, with_kwargs=True)
        hooks.append((h_lead, None))

    for j, lyr in enumerate(streamed_layers):
        def _mk_pair(idx: int):
            s = idx % n_slots
            bk_map = cpu_backups[idx]
            st_map = staging[s]

            def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if slot_owner[s] != idx:
                    _prefetch(idx)
                torch.cuda.current_stream(target_device).wait_event(ev_ready[s])
                for name, p in mod.named_parameters():
                    p.data = st_map[name]
                # Overlap next layer's H2D copy with THIS layer's attention + MLP compute!
                if idx + 1 < len(streamed_layers) and n_slots >= 2:
                    _prefetch(idx + 1)

            def _post(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
                ev_done[s].record(torch.cuda.current_stream(target_device))
                slot_used_once[s] = True
                slot_owner[s] = -1
                for name, p in mod.named_parameters():
                    p.data = bk_map[name]

            return _pre, _post

        pre_fn, post_fn = _mk_pair(j)
        hooks.append((lyr.register_forward_pre_hook(pre_fn, with_kwargs=True), lyr.register_forward_hook(post_fn, with_kwargs=True)))

    return hooks, {
        "overlap_double_buffer": True,
        "staging_slots": n_slots,
        "staging_gib": round(staging_bytes / (1024.0 ** 3), 3),
        "_keepalive": (copy_stream, staging, ev_ready, ev_done),
    }


def load_bf16_hybrid_ooc_model(
    model_dir: str | Path,
    *,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    gpu_layer_budget_gib: float = 11.5,
    local_files_only: bool = True,
    trust_remote_code: bool = True,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Loads a large dense BF16 model onto a 16 GB GPU with 0-bit exact hybrid CPU/GPU placement."""
    t0 = time.perf_counter()
    target = torch.device(device)
    m_path = str(model_dir)

    cfg = AutoConfig.from_pretrained(m_path, local_files_only=local_files_only, trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(m_path, local_files_only=local_files_only, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        m_path,
        dtype=dtype,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Offload embed_tokens & lm_head to CPU/pinned-CPU (0-bit untouched)
    base_model = model.model
    base_model.embed_tokens = CPUOffloadEmbedding(base_model.embed_tokens, target)
    model.lm_head = SlicedGPUOffloadLMHead(model.lm_head, target, vocab_chunks=4, time_chunk=64)

    # 2. Move norm & rotary_emb onto GPU
    base_model.norm.to(target)
    if hasattr(base_model, "rotary_emb") and base_model.rotary_emb is not None:
        base_model.rotary_emb.to(target)

    # 3. Stage as many decoder layers on GPU as fit within `gpu_layer_budget_gib` (accounting for 2-slot double-buffer
    #    staging when tail streaming is needed), stream the tail with HorizonKV overlap-aware double-buffered prefetch.
    budget_bytes = int(max(0.0, float(gpu_layer_budget_gib)) * (1024.0 ** 3))
    layer_sizes = [sum(p.numel() * p.element_size() for p in lyr.parameters()) for lyr in base_model.layers]
    total_layer_bytes = sum(layer_sizes)
    need_stream = total_layer_bytes > budget_bytes
    staging_reserve = min(2, len(base_model.layers)) * (max(layer_sizes) if layer_sizes else 0) if need_stream else 0
    resident_budget = max(0, budget_bytes - staging_reserve)

    used_bytes = 0
    gpu_resident: list[nn.Module] = []
    streamed_tail: list[nn.Module] = []

    for lyr, l_bytes in zip(base_model.layers, layer_sizes):
        if (not streamed_tail) and (used_bytes + l_bytes <= resident_budget):
            lyr.to(target)
            used_bytes += l_bytes
            gpu_resident.append(lyr)
        else:
            streamed_tail.append(lyr)

    stream_hooks, db_meta = _attach_overlap_double_buffer_stream_hooks(gpu_resident, streamed_tail, target)
    model._hybrid_ooc_stream_hooks = stream_hooks  # type: ignore[attr-defined]
    model._hybrid_ooc_keepalive = db_meta.pop("_keepalive", None)  # type: ignore[attr-defined]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "load_sec": round(time.perf_counter() - t0, 2),
        "gpu_resident_layers": len(gpu_resident),
        "streamed_tail_layers": len(streamed_tail),
        "total_layers": len(base_model.layers),
        "gpu_staged_layer_gib": round(used_bytes / (1024.0 ** 3), 3),
        "embed_offloaded_cpu": True,
        "lm_head_sliced_cpu_gpu": True,
        **db_meta,
    }
    return model, tok, info
