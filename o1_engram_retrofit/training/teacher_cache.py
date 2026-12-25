"""Frozen Hidden Replay Cache (host RAM / memmap; ZERO [N, T, V] Teacher logits resident in VRAM)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from o1_engram_retrofit.cache.masks import build_full_sequence_attention_mask
from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile


@dataclass
class HiddenReplayDataset:
    """Host-RAM/memmap cached replay dataset for ultra-fast backbone-free sidecar training."""
    input_ids: torch.Tensor          # [N, T] int64 (CPU)
    teacher_top_ids: torch.Tensor    # [N, T-1, K] int32 (CPU)
    teacher_log_p_top: torch.Tensor  # [N, T-1, K] float16 (CPU)
    teacher_log_p_tail: torch.Tensor # [N, T-1] float32 (CPU)
    teacher_final_h: torch.Tensor    # [N, T, D] bfloat16 (CPU)
    bounded_tap_h: torch.Tensor      # [N, T, D] bfloat16 (CPU)
    bounded_final_h: torch.Tensor    # [N, T, D] bfloat16 (CPU)
    top_k: int
    window_size: int
    sink_size: int
    elapsed_teacher_sec: float
    elapsed_bounded_sec: float

    @property
    def num_sequences(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def ram_bytes(self) -> int:
        total = 0
        for t in (
            self.input_ids,
            self.teacher_top_ids,
            self.teacher_log_p_top,
            self.teacher_log_p_tail,
            self.teacher_final_h,
            self.bounded_tap_h,
            self.bounded_final_h,
        ):
            total += t.numel() * t.element_size()
        return total

    def get_batch(self, indices: list[int] | torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[indices].to(device, non_blocking=True),
            "teacher_top_ids": self.teacher_top_ids[indices].to(device=device, dtype=torch.long, non_blocking=True),
            "teacher_log_p_top": self.teacher_log_p_top[indices].to(device=device, dtype=torch.float32, non_blocking=True),
            "teacher_log_p_tail": self.teacher_log_p_tail[indices].to(device=device, dtype=torch.float32, non_blocking=True),
            "teacher_final_h": self.teacher_final_h[indices].to(device, non_blocking=True),
            "bounded_tap_h": self.bounded_tap_h[indices].to(device, non_blocking=True),
            "bounded_final_h": self.bounded_final_h[indices].to(device, non_blocking=True),
        }


@torch.inference_mode()
def build_hidden_replay_cache(
    model: nn.Module,
    profile: ArchitectureProfile,
    input_ids_cpu: torch.Tensor,
    top_k: int = 32,
    micro_batch_size: int = 2,
    logit_chunk_tokens: int = 512,
    window_size: int | None = None,
    sink_size: int | None = None,
) -> HiddenReplayDataset:
    """Extracts Full Teacher top-K log-probs + tail + final hidden, and Bounded Student tap + final hidden.

    Computes log-space top-K & tail in chunks of `logit_chunk_tokens` so even Gemma-3 (V=262,144)
    stays well under 16 GB VRAM without ever retaining full [N, T, V] tensors.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    N, T = input_ids_cpu.shape
    D = profile.hidden_size
    W = profile.safe_window if window_size is None else int(window_size)
    S = profile.safe_sink if sink_size is None else int(sink_size)
    tap_idx = profile.tap_layers[0] if profile.tap_layers else max(0, profile.num_layers - 1)
    inj_idx = profile.injection_layers[0] if profile.injection_layers else (profile.num_layers - 1)
    decoder_ml = resolve_module(model, profile.decoder_path)

    teacher_top_ids = torch.empty((N, T - 1, top_k), dtype=torch.int32)
    teacher_log_p_top = torch.empty((N, T - 1, top_k), dtype=torch.float16)
    teacher_log_p_tail = torch.empty((N, T - 1), dtype=torch.float32)
    teacher_final_h = torch.empty((N, T, D), dtype=torch.bfloat16)
    bounded_tap_h = torch.empty((N, T, D), dtype=torch.bfloat16)
    bounded_final_h = torch.empty((N, T, D), dtype=torch.bfloat16)

    # 1. Full Teacher pass
    t0 = time.perf_counter()
    captured: dict[str, torch.Tensor] = {}

    def _cap_final(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["final"] = h.detach()

    h_fin = decoder_ml[inj_idx].register_forward_hook(_cap_final)
    try:
        for s in range(0, N, micro_batch_size):
            e = min(N, s + micro_batch_size)
            batch_ids = input_ids_cpu[s:e].to(device, non_blocking=True)
            out = model(input_ids=batch_ids, use_cache=False)
            logits = out.logits[:, :-1, :]  # [b, T-1, V]
            teacher_final_h[s:e].copy_(captured["final"].to(torch.bfloat16).cpu())

            # Process logits in token chunks in FP32 log-space (Carbon CRITICAL-4)
            b = e - s
            for ts in range(0, T - 1, logit_chunk_tokens):
                te = min(T - 1, ts + logit_chunk_tokens)
                z = logits[:, ts:te, :].float()  # [b, m, V]
                top_vals, top_idx = torch.topk(z, k=top_k, dim=-1)
                lse_top = torch.logsumexp(top_vals, dim=-1)
                z_masked = z.scatter(-1, top_idx, float("-inf"))
                lse_tail = torch.logsumexp(z_masked, dim=-1)
                lse_all = torch.logaddexp(lse_top, lse_tail)

                lp_top = top_vals - lse_all.unsqueeze(-1)
                lp_tail = lse_tail - lse_all

                teacher_top_ids[s:e, ts:te].copy_(top_idx.to(torch.int32).cpu())
                teacher_log_p_top[s:e, ts:te].copy_(lp_top.to(torch.float16).cpu())
                teacher_log_p_tail[s:e, ts:te].copy_(lp_tail.cpu())
            del out, logits
    finally:
        h_fin.remove()
    elapsed_teacher = time.perf_counter() - t0

    # 2. Bounded Student pass (captures tap_hidden + pre-final-norm hidden; zero logits needed)
    t1 = time.perf_counter()

    def _cap_tap(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["tap"] = h.detach()

    h_tap = decoder_ml[tap_idx].register_forward_hook(_cap_tap)
    h_fin2 = decoder_ml[inj_idx].register_forward_hook(_cap_final)
    try:
        for s in range(0, N, micro_batch_size):
            e = min(N, s + micro_batch_size)
            b = e - s
            batch_ids = input_ids_cpu[s:e].to(device, non_blocking=True)
            b_mask = build_full_sequence_attention_mask(
                model.config, profile, seq_len=T, window_size=W, sink_size=S,
                batch_size=b, device=device, dtype=dtype,
            )
            _ = model(input_ids=batch_ids, attention_mask=b_mask, use_cache=False)
            bounded_tap_h[s:e].copy_(captured["tap"].to(torch.bfloat16).cpu())
            bounded_final_h[s:e].copy_(captured["final"].to(torch.bfloat16).cpu())
    finally:
        h_tap.remove()
        h_fin2.remove()
    elapsed_bounded = time.perf_counter() - t1

    return HiddenReplayDataset(
        input_ids=input_ids_cpu.clone(),
        teacher_top_ids=teacher_top_ids,
        teacher_log_p_top=teacher_log_p_top,
        teacher_log_p_tail=teacher_log_p_tail,
        teacher_final_h=teacher_final_h,
        bounded_tap_h=bounded_tap_h,
        bounded_final_h=bounded_final_h,
        top_k=top_k,
        window_size=W,
        sink_size=S,
        elapsed_teacher_sec=round(elapsed_teacher, 3),
        elapsed_bounded_sec=round(elapsed_bounded, 3),
    )
