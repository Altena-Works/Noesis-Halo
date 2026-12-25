"""Strict O(1)-VRAM chunked streaming forward & greedy/KKT generation runners."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from o1_engram_retrofit.cache.masks import build_chunk_attention_mask
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.sink_window import SinkWindowCache, build_sink_window_cache
from o1_engram_retrofit.profile import ArchitectureProfile


@dataclass
class StreamStepStats:
    total_tokens: int
    last_logits: torch.Tensor
    cache_persistent_bytes: int
    rollovers: int = 0


def _rollover_gpt2_cache(
    model: nn.Module,
    profile: ArchitectureProfile,
    cache: SinkWindowCache,
    retained_ids: torch.Tensor,
    dtype: torch.dtype,
    chunk_size: int,
) -> int:
    """Re-prefills retained sink+window tokens from position 0 for learned-absolute models (GPT-2)."""
    cache.reset_all()
    B, R = retained_ids.shape
    t = 0
    while t < R:
        te = min(R, t + chunk_size)
        sub = retained_ids[:, t:te]
        pos = torch.arange(t, te, device=retained_ids.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        mask = build_chunk_attention_mask(
            model.config, profile, cache, t0=t, chunk_len=te - t,
            batch_size=B, device=retained_ids.device, dtype=dtype, position_ids=pos,
        )
        _ = model(input_ids=sub, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
        t = te
    return R


@torch.inference_mode()
def stream_forward(
    model: nn.Module,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,
    chunk_size: int = 128,
    window_size: int | None = None,
    sink_size: int | None = None,
    rephase_sink: bool = False,
    cache: SinkWindowCache | None = None,
    return_all_logits: bool = False,
    on_chunk_logits: Callable[[int, int, torch.Tensor], None] | None = None,
    runtime: Any | None = None,
) -> tuple[torch.Tensor, SinkWindowCache, int]:
    """Chunked O(1)-VRAM streaming forward pass.

    NEVER accumulates full-sequence logits on GPU unless `return_all_logits=True` (for short tests).
    For 128K+ streaming, leave `return_all_logits=False` and use `on_chunk_logits` callback.
    """
    B, T = input_ids.shape
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if cache is None:
        cache = build_sink_window_cache(
            model=model,
            profile=profile,
            window_size=window_size,
            sink_size=sink_size,
            rephase_sink=rephase_sink,
        )

    W = cache.window_size
    S = cache.sink_size
    rollovers = 0

    # Track retained CPU tokens only if absolute_rebuild (GPT-2 rollover) is active
    need_rebuild = (profile.position_mode == "absolute_rebuild" and profile.max_positions is not None)
    sink_tokens_cpu: list[torch.Tensor] = []
    recent_ring_cpu = torch.empty((B, 0), dtype=torch.long)

    collected_logits: list[torch.Tensor] = []
    last_logits: torch.Tensor | None = None

    pos_in_seq = 0
    while pos_in_seq < T:
        c_len = min(chunk_size, T - pos_in_seq)
        # Check GPT-2 learned_absolute boundary rollover BEFORE exceeding max_positions
        if need_rebuild and profile.max_positions is not None:
            t_cur = cache.get_seq_length()
            if t_cur + c_len > profile.max_positions:
                # Re-prefill retained [0..S-1] U [recent W-1] from pos 0
                parts = []
                if sink_tokens_cpu:
                    parts.append(torch.cat(sink_tokens_cpu, dim=1)[:, :S])
                if recent_ring_cpu.shape[1] > 0:
                    parts.append(recent_ring_cpu[:, -(W - 1) :])
                retained = torch.cat(parts, dim=1).to(device) if parts else torch.empty((B, 0), dtype=torch.long, device=device)
                if runtime is not None and hasattr(runtime, "pause_hooks"):
                    with runtime.pause_hooks():
                        _rollover_gpt2_cache(model, profile, cache, retained, dtype, chunk_size)
                else:
                    _rollover_gpt2_cache(model, profile, cache, retained, dtype, chunk_size)
                rollovers += 1

        t0 = cache.get_seq_length()
        chunk_ids = input_ids[:, pos_in_seq : pos_in_seq + c_len].to(device, non_blocking=True)
        pos_ids = compute_chunk_position_ids(
            t_start=t0,
            chunk_len=c_len,
            batch_size=B,
            device=device,
            position_mode=profile.position_mode,
            max_positions=profile.max_positions,
        )
        attn_mask = build_chunk_attention_mask(
            model_config=model.config,
            profile=profile,
            cache=cache,
            t0=t0,
            chunk_len=c_len,
            batch_size=B,
            device=device,
            dtype=dtype,
            position_ids=pos_ids,
        )

        if runtime is not None and hasattr(runtime, "set_chunk_position"):
            runtime.set_chunk_position(pos_in_seq, c_len)

        out = model(
            input_ids=chunk_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        logits = out.logits
        if runtime is not None and hasattr(runtime, "apply_engram_chunk"):
            logits = runtime.apply_engram_chunk(chunk_ids, logits)
        last_logits = logits[:, -1:, :].detach()

        if on_chunk_logits is not None:
            on_chunk_logits(pos_in_seq, pos_in_seq + c_len, logits)
        if return_all_logits:
            collected_logits.append(logits.detach())

        if need_rebuild:
            cpu_chunk = chunk_ids.detach().cpu()
            if sum(x.shape[1] for x in sink_tokens_cpu) < S:
                sink_tokens_cpu.append(cpu_chunk)
            recent_ring_cpu = torch.cat([recent_ring_cpu, cpu_chunk], dim=1)[:, -W:]

        pos_in_seq += c_len

    if return_all_logits:
        return torch.cat(collected_logits, dim=1), cache, rollovers
    assert last_logits is not None
    return last_logits, cache, rollovers


@torch.inference_mode()
def stream_generate(
    model: nn.Module,
    profile: ArchitectureProfile,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 32,
    chunk_size: int = 128,
    window_size: int | None = None,
    sink_size: int | None = None,
    rephase_sink: bool = False,
    eos_token_id: int | None = None,
    logit_modifier: Callable[[torch.Tensor, list[int]], torch.Tensor] | None = None,
    runtime: Any | None = None,
) -> list[int]:
    """O(1)-VRAM greedy generation with optional per-step Sparse KKT logit modifier (no token-forcing)."""
    assert prompt_ids.shape[0] == 1, "stream_generate supports batch_size=1"
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if runtime is not None and hasattr(runtime, "reset_state"):
        runtime.reset_state()

    last_logits, cache, _ = stream_forward(
        model=model,
        profile=profile,
        input_ids=prompt_ids,
        chunk_size=chunk_size,
        window_size=window_size,
        sink_size=sink_size,
        rephase_sink=rephase_sink,
        return_all_logits=False,
        runtime=runtime,
    )

    history: list[int] = prompt_ids[0].tolist()
    generated: list[int] = []
    cur_pos = len(history)

    for _ in range(max_new_tokens):
        step_logits = last_logits[0, -1, :]
        if logit_modifier is not None:
            step_logits = logit_modifier(step_logits, history)
        next_tok = int(torch.argmax(step_logits).item())
        generated.append(next_tok)
        history.append(next_tok)
        if eos_token_id is not None and next_tok == eos_token_id:
            break

        t0 = cache.get_seq_length()
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_ids = compute_chunk_position_ids(
            t_start=t0,
            chunk_len=1,
            batch_size=1,
            device=device,
            position_mode=profile.position_mode,
            max_positions=profile.max_positions,
        )
        attn_mask = build_chunk_attention_mask(
            model_config=model.config,
            profile=profile,
            cache=cache,
            t0=t0,
            chunk_len=1,
            batch_size=1,
            device=device,
            dtype=dtype,
            position_ids=pos_ids,
        )
        if runtime is not None and hasattr(runtime, "set_chunk_position"):
            runtime.set_chunk_position(cur_pos, 1)
        out = model(
            input_ids=inp,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        step_out_logits = out.logits
        if runtime is not None and hasattr(runtime, "apply_engram_chunk"):
            step_out_logits = runtime.apply_engram_chunk(inp, step_out_logits)
        last_logits = step_out_logits[:, -1:, :].detach()
        cur_pos += 1

    return generated
