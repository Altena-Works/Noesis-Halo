"""Thinking-Model Intra-Turn Isolation & Inter-Turn Purge for Noesis-Halo v2.

Supports OpenAI Harmony (`llm-jp-4.2-8b-thinking`: `<|channel|>analysis<|message|>...<|end|>`
vs `<|channel|>final<|message|>...<|return|>/<|end|>`) as well as standard `<think>...</think>` models.

Guarantees:
  - Intra-turn: full chain-of-thought reasoning runs freely inside GPU `RecentRing` while
    attending to recalled long-term blocks from `HostPyramidKV` (`Tier-R/M/L/D`).
  - Inter-turn: speculative reasoning tokens are NEVER archived into `HostPyramidKV` or
    indexed in `BoundedIdentifierDict`; only the committed `final` answer is persisted across turns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch

from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    ROUTING_ABSTAINED,
    StrictO1PyramidLayer,
    TBCRStrictO1Controller,
    _forward_with_optional_logits_to_keep,
    make_chunk_pyramid_mask,
    pyramid_stream_forward,
)
from o1_engram_retrofit.hybrid_ooc import model_compute_device


@dataclass
class ThinkingTurnResult:
    raw_text: str
    thinking_text: str
    final_text: str
    total_gen_tokens: int
    thinking_tokens_purged: int
    final_tokens_committed: int
    routing_diag: dict[str, Any]
    hit_eos: bool


_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)


def parse_thinking_and_final(raw_with_special: str) -> tuple[str, str]:
    """Extracts `(thinking_text, final_text)` from Harmony or `<think>...</think>` raw decoded output."""
    if "<|channel|>" in raw_with_special:
        m_an = _HARMONY_ANALYSIS_RE.findall(raw_with_special)
        m_fn = _HARMONY_FINAL_RE.findall(raw_with_special)
        thinking = "\n".join(s.strip() for s in m_an if s.strip())
        if m_fn:
            final = m_fn[-1].strip()
        else:
            # Strip special tokens if model stopped before final channel
            cleaned = re.sub(r"<\|[^|]+\|>", "", raw_with_special).strip()
            final = cleaned if not thinking else ""
        return thinking, final

    m_th = _THINK_TAG_RE.search(raw_with_special)
    if m_th:
        return m_th.group(1).strip(), m_th.group(2).strip()

    cleaned = re.sub(r"<\|[^|]+\|>", "", raw_with_special).strip()
    return "", cleaned


def snapshot_gpu_ring_state(cache: Any) -> dict[int, tuple[Any, ...]]:
    """Lightweight GPU-only snapshot of volatile `StrictO1PyramidLayer` ring/sink state (0 B Host copy)."""
    snap: dict[int, tuple[Any, ...]] = {}
    for i, lyr in enumerate(cache.layers):
        if isinstance(lyr, StrictO1PyramidLayer):
            snap[i] = (
                lyr.cumulative_length,
                lyr.ring_ptr,
                lyr.ring_k.clone() if lyr.ring_k is not None else None,
                lyr.ring_v.clone() if lyr.ring_v is not None else None,
                lyr.sink_k.clone() if lyr.sink_k is not None else None,
                lyr.sink_v.clone() if lyr.sink_v is not None else None,
            )
    return snap


def restore_gpu_ring_state(
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    snap: dict[int, tuple[Any, ...]],
    *,
    preserve_routing: bool = False,
) -> None:
    """Restores GPU ring/sink state from `snapshot_gpu_ring_state`."""
    for i, (cl, rp, rk, rv, sk, sv) in snap.items():
        lyr = cache.layers[i]
        assert isinstance(lyr, StrictO1PyramidLayer)
        lyr.cumulative_length = cl
        lyr.ring_ptr = rp
        if rk is not None and lyr.ring_k is not None:
            lyr.ring_k.copy_(rk)
        if rv is not None and lyr.ring_v is not None:
            lyr.ring_v.copy_(rv)
        if sk is not None and lyr.sink_k is not None:
            lyr.sink_k.copy_(sk)
        if sv is not None and lyr.sink_v is not None:
            lyr.sink_v.copy_(sv)
        lyr.pending_query = None
        lyr._prev_chunk_q = None
        lyr._evict_count = 0
        lyr._recall_cache_valid = False
    if not preserve_routing:
        ctrl.clear_routing()
    ctrl._last_query_hidden = None
    ctrl._last_query_q = None
    ctrl._multi_layer_query_q.clear()


def _set_lm_head_flags(model: Any, *, skip_logits: bool = False, last_token_only: bool = False) -> None:
    lm = getattr(model, "lm_head", None)
    if lm is not None and hasattr(lm, "skip_logits"):
        lm.skip_logits = skip_logits
    if lm is not None and hasattr(lm, "last_token_only"):
        lm.last_token_only = last_token_only


@torch.inference_mode()
def run_harmony_thinking_turn(
    model: Any,
    tok: Any,
    prof: Any,
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    user_message_text: str,
    *,
    max_new_tokens: int = 384,
    purge_thinking_on_turn_end: bool = True,
    commit_turn_to_memory: bool = True,
    assistant_prefix: str = "<|start|>assistant",
    final_channel_prefix: str = "<|start|>assistant<|channel|>final<|message|>",
    turn_end_token: str = "<|end|>",
    stop_token_ids: set[int] | None = None,
) -> ThinkingTurnResult:
    """Executes one complete Harmony thinking turn under Strict Total-O(1) Noesis-Halo v2.

    1. Pass-1 clean K=0 probe of the user message -> Pass-2 TBCR 6+1 routing.
    2. Zero-contamination re-encode of the user message (committing user turn to memory if enabled).
    3. Snapshots post-user GPU ring & freezes eviction archive during `<|channel|>analysis` + generation.
    4. Generates reasoning + final response freely in GPU `RecentRing` + recalled `HostPyramidKV` blocks.
    5. On turn end (`purge_thinking_on_turn_end=True`): discards speculative `analysis` KV/tokens from
       GPU ring and commits ONLY `<|start|>assistant<|channel|>final<|message|>{final}<|end|>` to cache & archive!
    """
    ctrl.set_bulk_ingest_mode(False)
    user_only_str = f"<|start|>user<|message|>{user_message_text}<|end|>"
    user_only_ids = tok.encode(user_only_str, add_special_tokens=False)
    asst_prefix_ids = tok.encode(assistant_prefix, add_special_tokens=False)
    if not asst_prefix_ids:
        asst_prefix_ids = user_only_ids[-1:]
        user_only_ids = user_only_ids[:-1]
    q_ids = user_only_ids + asst_prefix_ids
    q_body = q_ids[:-1] if len(q_ids) > 1 else q_ids
    q_last = q_ids[-1:]
    hist_end = cache.get_seq_length()
    pre_user_snap = snapshot_gpu_ring_state(cache)
    prev_freeze = ctrl.freeze_eviction_archive
    prev_cap = ctrl._capture_query_states

    try:
        # Pass 1: Clean K=0 probe of user_block (lm_head skipped!)
        q_h_chunks: list[torch.Tensor] = []
        ctrl.set_capture_query_states(True)
        if len(q_ids) > 1:
            ctrl.set_freeze_eviction_archive(True)
            ctrl.set_routing_mode(
                ROUTING_ABSTAINED,
                forced_block_ids=[],
                k_slots_cap=0,
                forced_max_frac=1.0,
                recent_denoise_active=False,
            )
            _set_lm_head_flags(model, skip_logits=True, last_token_only=False)
            q_step = min(128, max(1, ctrl.c_max))
            for qp in range(0, len(q_body), q_step):
                q_sub = q_body[qp : qp + q_step]
                pyramid_stream_forward(
                    model, prof, torch.tensor([q_sub], dtype=torch.long), cache, ctrl,
                    chunk_size=q_step, return_all_logits=False, bulk_ingest=False,
                    prefill_initial_window=False, need_logits=False,
                )
                if ctrl._last_query_hidden is not None:
                    q_h_chunks.append(ctrl._last_query_hidden.clone())
        q_sem_h = torch.cat(q_h_chunks, dim=0) if q_h_chunks else (
            ctrl._last_query_hidden.clone() if ctrl._last_query_hidden is not None else None
        )
        q_last_q = ctrl._last_query_q.clone() if ctrl._last_query_q is not None else None
        q_multi_q = {k: v.clone() for k, v in ctrl._multi_layer_query_q.items()} if ctrl._multi_layer_query_q else None

        # Pass 2: Full TBCR 6+1 routing
        diag = ctrl.route_blocks_for_query(
            q_ids,
            t0=hist_end,
            query_text=user_message_text,
            query_hidden=q_sem_h,
            query_q=q_last_q,
            query_multi_q=q_multi_q,
            commit_turn_state=commit_turn_to_memory,
            use_cached_query_states=False,
            history_end_pos=hist_end,
        )

        # Disable CPU query-state syncing during Pass-2 re-encode & C=1 decode (0 GPU->CPU stalls!)
        ctrl.set_capture_query_states(False)

        # Restore pre-user GPU ring and re-encode user_only_ids (committing user turn to archive if commit_turn_to_memory!)
        restore_gpu_ring_state(cache, ctrl, pre_user_snap, preserve_routing=True)
        ctrl.set_freeze_eviction_archive(not commit_turn_to_memory)
        if user_only_ids:
            _set_lm_head_flags(model, skip_logits=True, last_token_only=False)
            pyramid_stream_forward(
                model, prof, torch.tensor([user_only_ids], dtype=torch.long), cache, ctrl,
                chunk_size=min(128, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=False,
                prefill_initial_window=False, need_logits=False,
            )

        # Snapshot AFTER user_only_ids is committed (exact boundary right before `<|start|>assistant`!)
        post_user_snap = snapshot_gpu_ring_state(cache) if purge_thinking_on_turn_end else None

        # Long-CoT Question-Retention Guard: if `len(user_only_ids) + len(asst_prefix_ids) + max_new_tokens`
        # exceeds `cache.window_size`, protect the user prompt inside GPU `RecentRing` by capping per-turn
        # thinking window or re-anchoring question tokens before eviction.
        dev = model_compute_device(model)
        dt = next(model.parameters()).dtype
        user_q_len = len(user_only_ids) + len(asst_prefix_ids)
        cot_ring_budget = max(64, int(cache.window_size) - min(user_q_len, int(cache.window_size) // 2) - 8)
        user_q_protected = (max_new_tokens <= cot_ring_budget)

        # Freeze archive during assistant prefix + intra-turn thinking + generation so speculative CoT NEVER contaminates HostPyramidKV!
        ctrl.set_freeze_eviction_archive(True)
        if len(asst_prefix_ids) > 1:
            _set_lm_head_flags(model, skip_logits=True, last_token_only=False)
            pyramid_stream_forward(
                model, prof, torch.tensor([asst_prefix_ids[:-1]], dtype=torch.long), cache, ctrl,
                chunk_size=min(128, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=False,
                prefill_initial_window=False, need_logits=False,
            )
        _set_lm_head_flags(model, skip_logits=False, last_token_only=True)
        t_cur = cache.get_seq_length()
        pos_ids = compute_chunk_position_ids(t_cur, 1, 1, dev, prof.position_mode, prof.max_positions)
        attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, dev, dt, pos_ids)
        out = _forward_with_optional_logits_to_keep(
            model,
            input_ids=torch.tensor([q_last], dtype=torch.long, device=dev),
            attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, logits_to_keep_1=True,
        )
        logits = out.logits[:, -1:, :].detach()

        if stop_token_ids is None:
            stop_token_ids = set()
            eos = getattr(tok, "eos_token_id", None)
            if isinstance(eos, int):
                stop_token_ids.add(eos)
            elif isinstance(eos, (list, tuple)):
                stop_token_ids.update(int(x) for x in eos)
            for st_tok in ("<|return|>", "<|call|>"):
                tid = tok.convert_tokens_to_ids(st_tok)
                if isinstance(tid, int) and tid >= 0:
                    stop_token_ids.add(tid)

        # Pre-resolve final-channel transition tokens for long-CoT graceful transition before question eviction
        final_channel_ids = tok.encode(f"<|end|><|start|>assistant<|channel|>final<|message|>", add_special_tokens=False)
        end_tid = tok.convert_tokens_to_ids("<|end|>")
        in_final_channel = False
        forced_final_transition = False

        gen: list[int] = []
        hit_eos = False
        next_tok = int(logits[0, -1, :].argmax().item())
        for step_i in range(max_new_tokens):
            gen.append(next_tok)
            if next_tok in stop_token_ids:
                hit_eos = True
                break
            # Detect whether model has already entered final channel
            if (not in_final_channel) and len(gen) >= 3 and (not user_q_protected):
                tail_str = tok.decode(gen[-6:], skip_special_tokens=False)
                if "<|channel|>final" in tail_str or "</think>" in tail_str:
                    in_final_channel = True
            # If long CoT is about to evict the user question from RecentRing while still in analysis channel,
            # cleanly close analysis and transition to final channel while user question is still 100% in RecentRing!
            if (
                (not user_q_protected)
                and (not in_final_channel)
                and (not forced_final_transition)
                and (step_i + 1 >= cot_ring_budget)
                and final_channel_ids
            ):
                forced_final_transition = True
                in_final_channel = True
                gen.extend(final_channel_ids)
                _set_lm_head_flags(model, skip_logits=True, last_token_only=False)
                if len(final_channel_ids) > 1:
                    pyramid_stream_forward(
                        model, prof, torch.tensor([final_channel_ids[:-1]], dtype=torch.long), cache, ctrl,
                        chunk_size=min(32, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=False,
                        prefill_initial_window=False, need_logits=False,
                    )
                _set_lm_head_flags(model, skip_logits=False, last_token_only=True)
                next_tok = final_channel_ids[-1]
            t_cur = cache.get_seq_length()
            pos_ids = compute_chunk_position_ids(t_cur, 1, 1, dev, prof.position_mode, prof.max_positions)
            attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, dev, dt, pos_ids)
            out = _forward_with_optional_logits_to_keep(
                model,
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=dev),
                attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, logits_to_keep_1=True,
            )
            logits = out.logits[:, -1:, :].detach()
            next_tok = int(logits[0, -1, :].argmax().item())

        raw_with_special = tok.decode(gen, skip_special_tokens=False)
        thinking_text, final_text = parse_thinking_and_final(raw_with_special)
        thinking_toks_cnt = len(tok.encode(thinking_text, add_special_tokens=False)) if thinking_text else 0

        # Turn-End Thinking Purge: rewind GPU ring to exact post-user boundary and commit ONLY the final answer!
        final_committed_cnt = 0
        if purge_thinking_on_turn_end and post_user_snap is not None:
            restore_gpu_ring_state(cache, ctrl, post_user_snap, preserve_routing=False)
            if commit_turn_to_memory:
                ctrl.set_freeze_eviction_archive(False)
                commit_str = f"{final_channel_prefix}{final_text}{turn_end_token}"
                commit_ids = tok.encode(commit_str, add_special_tokens=False)
                if commit_ids:
                    _set_lm_head_flags(model, skip_logits=True, last_token_only=False)
                    pyramid_stream_forward(
                        model, prof, torch.tensor([commit_ids], dtype=torch.long), cache, ctrl,
                        chunk_size=min(128, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=True,
                        prefill_initial_window=False, need_logits=False,
                    )
                    final_committed_cnt = len(commit_ids)
        else:
            ctrl.clear_routing()
    finally:
        ctrl.set_capture_query_states(prev_cap)
        ctrl.set_freeze_eviction_archive(prev_freeze)
        _set_lm_head_flags(model, skip_logits=False, last_token_only=False)

    return ThinkingTurnResult(
        raw_text=raw_with_special,
        thinking_text=thinking_text,
        final_text=final_text,
        total_gen_tokens=len(gen),
        thinking_tokens_purged=thinking_toks_cnt if purge_thinking_on_turn_end else 0,
        final_tokens_committed=final_committed_cnt,
        routing_diag=diag,
        hit_eos=hit_eos,
    )
