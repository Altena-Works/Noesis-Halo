"""O(1) GPU Persistent State & Peak VRAM Auditor (up to 1M state oracle & 128K real model streaming)."""
from __future__ import annotations

import gc
import time
from typing import Any

import torch
import torch.nn as nn

from o1_engram_retrofit.cache.sink_window import build_sink_window_cache
from o1_engram_retrofit.cache.streaming import stream_forward
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import NoesisSidecar, O1MemoryRuntime, SidecarConfig, SidecarStreamingState


@torch.inference_mode()
def audit_o1_state_oracle(
    lengths: tuple[int, ...] = (4096, 16384, 65536, 131072, 1048576),
    hidden_size: int = 576,
    window_size: int = 512,
    sink_size: int = 4,
    chunk_size: int = 256,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Audits strict O(1) GPU persistent state growth == 0 bytes across 4K..1M tokens for NoesisSidecar."""
    dev = torch.device(device)
    cfg = SidecarConfig(
        hidden_size=hidden_size,
        window_size=window_size,
        sink_size=sink_size,
        eviction_aware=True,
    )
    sidecar = NoesisSidecar(cfg).to(device=dev, dtype=torch.bfloat16).eval()
    state = SidecarStreamingState()

    # Reuse a single fixed chunk tensor (never allocate sequence-length buffers!)
    tap_chunk = torch.randn((1, chunk_size, hidden_size), device=dev, dtype=torch.bfloat16)
    fin_chunk = torch.randn((1, chunk_size, hidden_size), device=dev, dtype=torch.bfloat16)

    # Warm up until FIFO + MLI bank are allocated (past W + 32)
    warm_steps = (window_size + 64 + chunk_size - 1) // chunk_size
    for _ in range(warm_steps):
        _ = sidecar.forward_chunk(tap_chunk, fin_chunk, state)
    torch.cuda.synchronize(dev)

    baseline_persistent = state.persistent_bytes()
    max_len = max(lengths)
    target_set = sorted(set(lengths))
    records: list[dict[str, Any]] = []

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    next_idx = 0
    while state.seen_tokens < max_len:
        cur_c = min(chunk_size, max_len - state.seen_tokens)
        _ = sidecar.forward_chunk(tap_chunk[:, :cur_c], fin_chunk[:, :cur_c], state)
        while next_idx < len(target_set) and state.seen_tokens >= target_set[next_idx]:
            torch.cuda.synchronize(dev)
            p_bytes = state.persistent_bytes()
            records.append(
                {
                    "tokens_seen": state.seen_tokens,
                    "persistent_bytes": p_bytes,
                    "delta_bytes_vs_warm": p_bytes - baseline_persistent,
                    "cuda_allocated_mib": round(torch.cuda.memory_allocated(dev) / (1024**2), 3),
                    "cuda_peak_mib": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 3),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
            )
            next_idx += 1

    growth = max(r["delta_bytes_vs_warm"] for r in records) if records else 0
    peak_span = (max(r["cuda_peak_mib"] for r in records) - min(r["cuda_peak_mib"] for r in records)) if records else 0.0
    return {
        "passed": growth == 0 and peak_span <= 32.0,
        "baseline_persistent_bytes": baseline_persistent,
        "max_persistent_growth_bytes": growth,
        "warm_peak_span_mib": round(peak_span, 3),
        "checkpoints": records,
    }


@torch.inference_mode()
def audit_real_model_streaming_vram(
    model: nn.Module,
    profile: ArchitectureProfile,
    runtime: O1MemoryRuntime | None = None,
    lengths: tuple[int, ...] = (4096, 16384, 65536, 131072),
    chunk_size: int = 256,
    window_size: int | None = None,
    sink_size: int | None = None,
    rephase_sink: bool = True,
) -> dict[str, Any]:
    """Streams real frozen HF model up to 128K tokens in O(1) GPU VRAM with Sink-Only RoPE rephasing."""
    device = next(model.parameters()).device
    W = profile.safe_window if window_size is None else int(window_size)
    S = profile.safe_sink if sink_size is None else int(sink_size)

    if runtime is not None:
        runtime.set_enabled(True)
        runtime.streaming_mode = True
        runtime.reset_state()

    cache = build_sink_window_cache(
        model=model,
        profile=profile,
        window_size=W,
        sink_size=S,
        rephase_sink=rephase_sink,
    )

    # Fixed chunk of real valid token IDs on CPU (never allocate full sequence on GPU)
    torch.manual_seed(123)
    chunk_ids = torch.randint(10, min(5000, profile.vocab_size), (1, chunk_size), dtype=torch.long)

    # Warm up past W + S + 32 so SinkWindowCache & MLI bank allocate all steady-state buffers
    warm_tokens = ((W + S + 64 + chunk_size - 1) // chunk_size) * chunk_size
    seen = 0
    while seen < warm_tokens:
        _, cache, _ = stream_forward(
            model, profile, chunk_ids, chunk_size=chunk_size,
            window_size=W, sink_size=S, rephase_sink=rephase_sink,
            cache=cache, return_all_logits=False, runtime=runtime,
        )
        seen += chunk_size

    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    base_cache_bytes = cache.persistent_bytes()
    base_sidecar_bytes = runtime.persistent_state_bytes() if runtime is not None else 0
    base_total = base_cache_bytes + base_sidecar_bytes

    target_set = sorted(set(lengths))
    max_len = max(target_set)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    next_idx = 0
    finite_ok = True

    while seen < max_len:
        cur_c = min(chunk_size, max_len - seen)
        last_logits, cache, _ = stream_forward(
            model, profile, chunk_ids[:, :cur_c], chunk_size=cur_c,
            window_size=W, sink_size=S, rephase_sink=rephase_sink,
            cache=cache, return_all_logits=False, runtime=runtime,
        )
        seen += cur_c
        if not torch.isfinite(last_logits).all():
            finite_ok = False
            break

        while next_idx < len(target_set) and seen >= target_set[next_idx]:
            torch.cuda.synchronize(device)
            c_bytes = cache.persistent_bytes()
            s_bytes = runtime.persistent_state_bytes() if runtime is not None else 0
            tot = c_bytes + s_bytes
            records.append(
                {
                    "tokens_seen": seen,
                    "cache_persistent_bytes": c_bytes,
                    "sidecar_persistent_bytes": s_bytes,
                    "total_persistent_bytes": tot,
                    "delta_bytes_vs_warm": tot - base_total,
                    "cuda_allocated_mib": round(torch.cuda.memory_allocated(device) / (1024**2), 3),
                    "cuda_peak_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 3),
                    "logits_finite": True,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
            )
            next_idx += 1

    growth = max(r["delta_bytes_vs_warm"] for r in records) if records else 0
    peak_span = (max(r["cuda_peak_mib"] for r in records) - min(r["cuda_peak_mib"] for r in records)) if records else 0.0
    return {
        "model_id": profile.model_id,
        "passed": finite_ok and growth == 0 and peak_span <= 32.0,
        "logits_finite": finite_ok,
        "baseline_persistent_bytes": base_total,
        "max_persistent_growth_bytes": growth,
        "warm_peak_span_mib": round(peak_span, 3),
        "checkpoints": records,
    }
