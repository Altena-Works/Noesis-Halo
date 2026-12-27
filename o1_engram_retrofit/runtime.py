"""Unified High-Speed Strict Total-O(1) Session Runtime (`NoesisHaloSession`) & Fixed-Size State Persistence.

Consolidates fast streaming ingestion, 2-pass zero-contamination TBCR query/generation,
Harmony/think intra-turn isolation + inter-turn purge, and explicit `save_state()` / `load_state()`
(strictly preserving `disk_spill=0 B` during online execution).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from o1_engram_retrofit.cache.episode_gist import NeuralTopicGistEncoder
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.pyramid_kv import HostPyramidKV, StrictO1PyramidConfig
from o1_engram_retrofit.cache.sink_window import SinkWindowCache
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    ROUTING_ABSTAINED,
    StrictO1PyramidLayer,
    TBCRStrictO1Controller,
    _forward_with_optional_logits_to_keep,
    build_strict_o1_pyramid_cache,
    make_chunk_pyramid_mask,
    pyramid_stream_forward,
)
from o1_engram_retrofit.cache.thinking_guard import ThinkingTurnResult, run_harmony_thinking_turn
from o1_engram_retrofit.discovery import discover_architecture
from o1_engram_retrofit.hybrid_ooc import model_compute_device
from o1_engram_retrofit.profile import ArchitectureProfile


def snapshot_cache_gpu_state(cache: Any) -> dict[str, Any]:
    """Snapshots ONLY volatile GPU ring/sink/native-SWA/SSM state (0 B Host pyramid copy)."""
    layer_snaps: list[dict[str, Any]] = []
    for lyr in cache.layers:
        if isinstance(lyr, StrictO1PyramidLayer):
            layer_snaps.append({
                "kind": "pyramid",
                "cumulative_length": lyr.cumulative_length,
                "ring_ptr": lyr.ring_ptr,
                "ring_k": None if lyr.ring_k is None else lyr.ring_k.clone(),
                "ring_v": None if lyr.ring_v is None else lyr.ring_v.clone(),
                "sink_k": None if lyr.sink_k is None else lyr.sink_k.clone(),
                "sink_v": None if lyr.sink_v is None else lyr.sink_v.clone(),
            })
        else:
            sn: dict[str, Any] = {"kind": "native"}
            for attr in (
                "keys", "values", "cumulative_length",
                "conv_states", "recurrent_states", "conv_state", "recurrent_state",
                "last_recurrent_state", "ssm_state", "ssm_states",
            ):
                if hasattr(lyr, attr):
                    val = getattr(lyr, attr)
                    if isinstance(val, torch.Tensor):
                        sn[attr] = val.clone()
                    elif isinstance(val, list):
                        sn[attr] = [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val]
                    else:
                        sn[attr] = copy.deepcopy(val)
            layer_snaps.append(sn)
    cache_lists: dict[str, Any] = {}
    for attr in ("conv_states", "recurrent_states", "conv_states_q", "conv_states_k", "conv_states_v"):
        if hasattr(cache, attr):
            val = getattr(cache, attr)
            if isinstance(val, list):
                cache_lists[attr] = [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val]
    return {"layers": layer_snaps, "cache_lists": cache_lists}


def restore_cache_gpu_state(
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    snap: dict[str, Any],
    *,
    preserve_routing: bool = False,
) -> None:
    """Restores GPU ring/sink/native state cleanly and invalidates stale recall cache."""
    for lyr, ls in zip(cache.layers, snap["layers"]):
        if ls["kind"] == "pyramid":
            assert isinstance(lyr, StrictO1PyramidLayer)
            lyr.cumulative_length = ls["cumulative_length"]
            lyr.ring_ptr = ls["ring_ptr"]
            if lyr.ring_k is not None and ls["ring_k"] is not None:
                lyr.ring_k.copy_(ls["ring_k"])
            if lyr.ring_v is not None and ls["ring_v"] is not None:
                lyr.ring_v.copy_(ls["ring_v"])
            if lyr.sink_k is not None and ls["sink_k"] is not None:
                lyr.sink_k.copy_(ls["sink_k"])
            if lyr.sink_v is not None and ls["sink_v"] is not None:
                lyr.sink_v.copy_(ls["sink_v"])
            lyr.pending_query = None
            lyr._prev_chunk_q = None
            lyr._evict_count = 0
            lyr._recall_cache_valid = False
        else:
            for attr, val in ls.items():
                if attr == "kind":
                    continue
                if isinstance(val, torch.Tensor):
                    cur = getattr(lyr, attr, None)
                    if isinstance(cur, torch.Tensor) and cur.shape == val.shape:
                        cur.copy_(val)
                    else:
                        setattr(lyr, attr, val.clone())
                elif isinstance(val, list):
                    setattr(lyr, attr, [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val])
                else:
                    setattr(lyr, attr, copy.deepcopy(val))
    for attr, val in snap["cache_lists"].items():
        setattr(cache, attr, [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val])
    if not preserve_routing:
        ctrl.clear_routing()
    ctrl._last_query_hidden = None
    ctrl._last_query_q = None
    ctrl._multi_layer_query_q.clear()


class NoesisHaloSession:
    """High-speed Strict Total-O(1) runtime session for any HF CausalLM (dense, hybrid, OOC, thinking)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: StrictO1PyramidConfig | None = None,
        *,
        profile: ArchitectureProfile | None = None,
        gist_encoder: NeuralTopicGistEncoder | None = None,
        model_id: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg if cfg is not None else StrictO1PyramidConfig()
        self.profile = (
            profile
            if profile is not None
            else discover_architecture(model, tokenizer, model_id=model_id or "model", run_dry_forward=True)
        )
        self.cache: SinkWindowCache
        self.pyramid: HostPyramidKV
        self.ctrl: TBCRStrictO1Controller
        self.cache, self.pyramid, self.ctrl = build_strict_o1_pyramid_cache(
            model, self.profile, self.cfg, tokenizer=tokenizer, gist_encoder=gist_encoder
        )

    @property
    def device(self) -> torch.device:
        return model_compute_device(self.model)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def reset(self) -> None:
        self.ctrl.reset()
        self.cache.reset_all()

    def close(self) -> None:
        self.ctrl.detach()

    def snapshot_gpu(self) -> dict[str, Any]:
        return snapshot_cache_gpu_state(self.cache)

    def restore_gpu(self, snap: dict[str, Any], *, preserve_routing: bool = False) -> None:
        restore_cache_gpu_state(self.cache, self.ctrl, snap, preserve_routing=preserve_routing)

    @torch.inference_mode()
    def ingest(
        self,
        text_or_ids: str | list[int] | torch.Tensor,
        *,
        chunk_size: int = 512,
        prefill_initial_window: bool = False,
    ) -> int:
        """Fast bulk-ingest of long history into GPU RecentRing + HostPyramidKV (lm_head skipped)."""
        if isinstance(text_or_ids, str):
            ids = self.tokenizer.encode(text_or_ids, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long)
        elif isinstance(text_or_ids, list):
            inp = torch.tensor([text_or_ids], dtype=torch.long)
        else:
            inp = text_or_ids if text_or_ids.ndim == 2 else text_or_ids.unsqueeze(0)
        if inp.shape[1] == 0:
            return self.cache.get_seq_length()
        prev_cap = self.ctrl._capture_query_states
        self.ctrl.set_capture_query_states(False)
        try:
            pyramid_stream_forward(
                self.model,
                self.profile,
                inp,
                self.cache,
                self.ctrl,
                chunk_size=chunk_size,
                return_all_logits=False,
                bulk_ingest=True,
                prefill_initial_window=prefill_initial_window,
                need_logits=False,
            )
        finally:
            self.ctrl.set_capture_query_states(prev_cap)
        return self.cache.get_seq_length()

    @torch.inference_mode()
    def ask(
        self,
        question_text: str,
        *,
        max_new_tokens: int = 48,
        snap: dict[str, Any] | None = None,
        commit_turn_state: bool = False,
        reroute_interval: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        """2-Pass Zero-Contamination TBCR query + cached-recall fast decode."""
        if snap is not None:
            self.restore_gpu(snap)
            self.ctrl.set_freeze_eviction_archive(True)
        self.ctrl.set_bulk_ingest_mode(False)
        dev = self.device
        dt = self.dtype

        q_ids = self.tokenizer.encode(question_text, add_special_tokens=False)
        q_body = q_ids[:-1] if len(q_ids) > 1 else q_ids
        q_last = q_ids[-1:]
        hist_end = self.cache.get_seq_length()
        local_snap = snap if snap is not None else self.snapshot_gpu()
        prev_freeze = self.ctrl.freeze_eviction_archive
        prev_cap = self.ctrl._capture_query_states

        try:
            q_h_chunks: list[torch.Tensor] = []
            self.ctrl.set_capture_query_states(True)
            if len(q_ids) > 1:
                self.ctrl.set_freeze_eviction_archive(True)
                self.ctrl.set_routing_mode(
                    ROUTING_ABSTAINED,
                    forced_block_ids=[],
                    k_slots_cap=0,
                    forced_max_frac=1.0,
                    recent_denoise_active=False,
                )
                q_step = min(128, max(1, self.ctrl.c_max))
                for qp in range(0, len(q_body), q_step):
                    q_sub = q_body[qp : qp + q_step]
                    pyramid_stream_forward(
                        self.model, self.profile, torch.tensor([q_sub], dtype=torch.long),
                        self.cache, self.ctrl, chunk_size=q_step, return_all_logits=False,
                        bulk_ingest=False, prefill_initial_window=False, need_logits=False,
                    )
                    if self.ctrl._last_query_hidden is not None:
                        q_h_chunks.append(self.ctrl._last_query_hidden.clone())

            q_sem_h = torch.cat(q_h_chunks, dim=0) if q_h_chunks else (
                self.ctrl._last_query_hidden.clone() if self.ctrl._last_query_hidden is not None else None
            )
            q_last_q = self.ctrl._last_query_q.clone() if self.ctrl._last_query_q is not None else None
            q_multi_q = (
                {k: v.clone() for k, v in self.ctrl._multi_layer_query_q.items()}
                if self.ctrl._multi_layer_query_q
                else None
            )

            diag = self.ctrl.route_blocks_for_query(
                q_ids, t0=hist_end, query_text=question_text,
                query_hidden=q_sem_h, query_q=q_last_q, query_multi_q=q_multi_q,
                commit_turn_state=commit_turn_state, use_cached_query_states=False, history_end_pos=hist_end,
            )

            self.ctrl.set_capture_query_states(False)
            if len(q_ids) > 1 and (
                ((not diag.get("abstained", False)) and bool(diag.get("blocks")))
                or (int(diag.get("recent_denoised_toks", 0)) > 0)
                or (not prev_freeze)
            ):
                self.restore_gpu(local_snap, preserve_routing=True)
                self.ctrl.set_freeze_eviction_archive(prev_freeze)
                pyramid_stream_forward(
                    self.model, self.profile, torch.tensor([q_body], dtype=torch.long),
                    self.cache, self.ctrl, chunk_size=min(128, max(1, self.ctrl.c_max)),
                    return_all_logits=False, bulk_ingest=False, prefill_initial_window=False, need_logits=False,
                )
            else:
                self.ctrl.set_freeze_eviction_archive(prev_freeze)

            t_cur = self.cache.get_seq_length()
            pos_ids = compute_chunk_position_ids(t_cur, 1, 1, dev, self.profile.position_mode, self.profile.max_positions)
            attn_mask = make_chunk_pyramid_mask(self.model.config, self.profile, self.cache, t_cur, 1, 1, dev, dt, pos_ids)
            out = _forward_with_optional_logits_to_keep(
                self.model,
                input_ids=torch.tensor([q_last], dtype=torch.long, device=dev),
                attention_mask=attn_mask, position_ids=pos_ids, past_key_values=self.cache, logits_to_keep_1=True,
            )
            last_logits = out.logits[:, -1:, :].detach()

            gen: list[int] = []
            eos_id = self.tokenizer.eos_token_id
            is_flat_hybrid = (not diag.get("abstained", False)) and (diag.get("regime") == "flat_hybrid")
            for step_i in range(max_new_tokens):
                nxt = int(torch.argmax(last_logits[0, -1, :]).item())
                gen.append(nxt)
                if eos_id is not None and nxt == eos_id:
                    break
                if is_flat_hybrid and reroute_interval > 0 and ((step_i + 1) % reroute_interval == 0):
                    self.ctrl.route_blocks_for_query(
                        q_ids + gen, t0=self.cache.get_seq_length(),
                        query_text=question_text, query_hidden=q_sem_h,
                        query_q=self.ctrl._last_query_q, commit_turn_state=False, history_end_pos=hist_end,
                    )
                need_cap_next = is_flat_hybrid and reroute_interval > 0 and ((step_i + 2) % reroute_interval == 0)
                self.ctrl.set_capture_query_states(need_cap_next)
                t_cur = self.cache.get_seq_length()
                pos_ids = compute_chunk_position_ids(t_cur, 1, 1, dev, self.profile.position_mode, self.profile.max_positions)
                attn_mask = make_chunk_pyramid_mask(self.model.config, self.profile, self.cache, t_cur, 1, 1, dev, dt, pos_ids)
                out = _forward_with_optional_logits_to_keep(
                    self.model,
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                    attention_mask=attn_mask, position_ids=pos_ids, past_key_values=self.cache, logits_to_keep_1=True,
                )
                last_logits = out.logits[:, -1:, :].detach()
        finally:
            self.ctrl.set_capture_query_states(prev_cap)
            self.ctrl.clear_routing()
        return self.tokenizer.decode(gen, skip_special_tokens=True), diag

    @torch.inference_mode()
    def ask_thinking(self, user_message_text: str, **kwargs: Any) -> ThinkingTurnResult:
        """Runs one Harmony / <think> turn with intra-turn isolation + inter-turn thinking purge."""
        return run_harmony_thinking_turn(
            self.model, self.tokenizer, self.profile, self.cache, self.ctrl, user_message_text, **kwargs
        )

    # ------------------------------------------------------------------
    # Explicit Fixed-Size Session State Persistence (save_state / load_state)
    # ------------------------------------------------------------------
    def save_state(self, path: str | Path) -> Path:
        """Serializes the exact fixed-size GPU ring + HostPyramidKV + BoundedIdentifierDict + EpisodeGist state.

        Runtime execution remains strictly 0 B disk spill; persistence occurs ONLY when explicitly called.
        """
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        pyr = self.pyramid
        d = pyr.ident_dict
        ep = pyr.episode_bank

        gpu_layers_cpu: list[dict[str, Any]] = []
        for lyr in self.cache.layers:
            if isinstance(lyr, StrictO1PyramidLayer):
                gpu_layers_cpu.append({
                    "kind": "pyramid",
                    "is_initialized": bool(lyr.is_initialized),
                    "cumulative_length": int(lyr.cumulative_length),
                    "ring_ptr": int(lyr.ring_ptr),
                    "ring_k": None if lyr.ring_k is None else lyr.ring_k.detach().cpu(),
                    "ring_v": None if lyr.ring_v is None else lyr.ring_v.detach().cpu(),
                    "sink_k": None if lyr.sink_k is None else lyr.sink_k.detach().cpu(),
                    "sink_v": None if lyr.sink_v is None else lyr.sink_v.detach().cpu(),
                    "sink_k_fp32_origin": None if lyr.sink_k_fp32_origin is None else lyr.sink_k_fp32_origin.detach().cpu(),
                })
            else:
                gpu_layers_cpu.append({"kind": "native"})

        payload = {
            "format_version": "noesis_halo_state_v2",
            "cfg": self.cfg.to_dict(),
            "gpu_layers": gpu_layers_cpu,
            "ctrl": {
                "sem_win_ring_q": self.ctrl._sem_win_ring_q.clone(),
                "sem_win_ring_s": self.ctrl._sem_win_ring_s.clone(),
                "sem_win_pos": self.ctrl._sem_win_pos.copy(),
                "sem_run_sum": self.ctrl._sem_run_sum.clone(),
                "sem_seen_total": int(self.ctrl._sem_seen_total),
                "turn_idx": int(self.ctrl._turn_idx),
                "turn_topic_ema": self.ctrl._turn_topic_ema.clone(),
                "turn_topic_active": bool(self.ctrl._turn_topic_active),
                "prev_turn_blocks": self.ctrl._prev_turn_blocks.copy(),
                "prev_turn_gens": self.ctrl._prev_turn_gens.copy(),
                "prev_turn_n": int(self.ctrl._prev_turn_n),
            },
            "pyramid": {
                "k_q": pyr.k_q, "v_q": pyr.v_q, "k_s": pyr.k_s, "k_zp": pyr.k_zp,
                "v_s": pyr.v_s, "v_zp": pyr.v_zp,
                "sem_iso_q": pyr.sem_iso_q, "sem_iso_s": pyr.sem_iso_s, "sem_ctx": pyr.sem_ctx,
                "block_valid": pyr.block_valid, "block_tier": pyr.block_tier,
                "block_gen": pyr.block_gen, "block_state": pyr.block_state,
                "block_sal": pyr.block_sal, "block_redundancy": pyr.block_redundancy,
                "block_hits": pyr.block_hits, "block_orig_page": pyr.block_orig_page,
                "block_orig_page_end": pyr.block_orig_page_end,
                "block_header_page": pyr.block_header_page,
                "block_speaker_id": pyr.block_speaker_id, "block_scope_id": pyr.block_scope_id,
                "block_anchor_id": pyr.block_anchor_id, "block_dict_mask": pyr.block_dict_mask,
                "block_primary_class": pyr.block_primary_class, "block_span": pyr.block_span,
                "block_log_m_max": pyr.block_log_m_max, "block_prev_blk": pyr.block_prev_blk,
                "block_prev_gen": pyr.block_prev_gen,
                "slot_pos": pyr.slot_pos, "slot_mult": pyr.slot_mult, "slot_log_m": pyr.slot_log_m,
                "slot_sal": pyr.slot_sal, "slot_tok": pyr.slot_tok,
                "stage_r_k": pyr.stage_r_k, "stage_r_v": pyr.stage_r_v, "stage_r_h": pyr.stage_r_h,
                "stage_r_hnorm": pyr.stage_r_hnorm, "stage_r_knorm": pyr.stage_r_knorm,
                "stage_r_vnorm": pyr.stage_r_vnorm, "stage_r_pos": pyr.stage_r_pos,
                "stage_r_tok": pyr.stage_r_tok, "stage_r_len": int(pyr.stage_r_len),
                "stage_m_len": int(pyr.stage_m_len), "stage_l_len": int(pyr.stage_l_len),
                "r_ptr": int(pyr.r_ptr), "r_cnt": int(pyr.r_cnt),
                "m_ptr": int(pyr.m_ptr), "m_cnt": int(pyr.m_cnt),
                "l_cnt": int(pyr.l_cnt), "d_cnt": int(pyr.d_cnt),
                "sealed_pages_total": int(pyr.sealed_pages_total),
                "committed_evicted_tokens": int(pyr.committed_evicted_tokens),
                "last_r_blk": int(pyr._last_r_blk), "last_m_blk": int(pyr._last_m_blk),
                "last_l_blk": int(pyr._last_l_blk),
                "cur_struct_header_page": int(pyr._cur_struct_header_page),
                "cur_speaker_id": int(pyr._cur_speaker_id),
                "cur_scope_id": int(pyr._cur_scope_id),
                "cur_anchor_id": int(pyr._cur_anchor_id),
                "hnorm_sum": float(pyr._hnorm_sum), "knorm_sum": float(pyr._knorm_sum),
                "vnorm_sum": float(pyr._vnorm_sum), "norm_cnt": int(pyr._norm_cnt),
            },
            "ident_dict": {
                k: v for k, v in d.__dict__.items()
                if isinstance(v, (np.ndarray, int, float, bool, list, dict))
            },
            "episode_bank": {
                "ep_gist_vec": ep.ep_gist_vec, "ep_dir_vec": ep.ep_dir_vec,
                "ep_head_vec": ep.ep_head_vec, "ep_tail_vec": ep.ep_tail_vec,
                "ep_valid": ep.ep_valid, "ep_gen": ep.ep_gen,
                "ep_page_range": ep.ep_page_range, "ep_span": ep.ep_span,
                "ep_header_page": ep.ep_header_page, "ep_page_cnt": ep.ep_page_cnt,
                "ep_sal_sum": ep.ep_sal_sum, "ep_hits": ep.ep_hits,
                "ep_stem_h": ep.ep_stem_h, "ep_stem_w": ep.ep_stem_w, "ep_date_h": ep.ep_date_h,
                "cur_ep": int(ep._cur_ep), "ep_ptr": int(ep._ep_ptr), "ep_cnt": int(ep.ep_cnt),
                "episodes_created_total": int(ep.episodes_created_total),
                "cur_vec_sum": ep._cur_vec_sum, "cur_w_sum": float(ep._cur_w_sum),
            },
        }
        torch.save(payload, dst)
        return dst

    def load_state(self, path: str | Path) -> None:
        """Restores fixed-size GPU + Host state in-place from `save_state()` (0 B structural growth)."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format_version") != "noesis_halo_state_v2":
            raise ValueError(f"Unsupported state format: {payload.get('format_version')}")
        self.reset()
        dev = self.device

        for lyr, ls in zip(self.cache.layers, payload["gpu_layers"]):
            if ls.get("kind") == "pyramid" and isinstance(lyr, StrictO1PyramidLayer):
                if ls.get("is_initialized") and ls.get("ring_k") is not None:
                    rk_cpu = ls["ring_k"]
                    rv_cpu = ls["ring_v"]
                    if not lyr.is_initialized:
                        dummy_k = torch.zeros((rk_cpu.shape[0], rk_cpu.shape[1], 1, rk_cpu.shape[3]), dtype=rk_cpu.dtype, device=dev)
                        dummy_v = torch.zeros((rv_cpu.shape[0], rv_cpu.shape[1], 1, rv_cpu.shape[3]), dtype=rv_cpu.dtype, device=dev)
                        lyr.lazy_initialization(dummy_k, dummy_v)
                    lyr.cumulative_length = int(ls["cumulative_length"])
                    lyr.ring_ptr = int(ls["ring_ptr"])
                    assert lyr.ring_k is not None and lyr.ring_v is not None
                    lyr.ring_k.copy_(rk_cpu.to(dev))
                    lyr.ring_v.copy_(rv_cpu.to(dev))
                    if lyr.sink_k is not None and ls.get("sink_k") is not None:
                        lyr.sink_k.copy_(ls["sink_k"].to(dev))
                    if lyr.sink_v is not None and ls.get("sink_v") is not None:
                        lyr.sink_v.copy_(ls["sink_v"].to(dev))
                    if lyr.sink_k_fp32_origin is not None and ls.get("sink_k_fp32_origin") is not None:
                        lyr.sink_k_fp32_origin.copy_(ls["sink_k_fp32_origin"].to(dev))

        cs = payload["ctrl"]
        self.ctrl._sem_win_ring_q.copy_(cs["sem_win_ring_q"])
        self.ctrl._sem_win_ring_s.copy_(cs["sem_win_ring_s"])
        np.copyto(self.ctrl._sem_win_pos, cs["sem_win_pos"])
        self.ctrl._sem_run_sum.copy_(cs["sem_run_sum"])
        self.ctrl._sem_seen_total = int(cs["sem_seen_total"])
        self.ctrl._turn_idx = int(cs["turn_idx"])
        self.ctrl._turn_topic_ema.copy_(cs["turn_topic_ema"])
        self.ctrl._turn_topic_active = bool(cs["turn_topic_active"])
        np.copyto(self.ctrl._prev_turn_blocks, cs["prev_turn_blocks"])
        np.copyto(self.ctrl._prev_turn_gens, cs["prev_turn_gens"])
        self.ctrl._prev_turn_n = int(cs["prev_turn_n"])

        ps = payload["pyramid"]
        pyr = self.pyramid
        for k in (
            "k_q", "v_q", "k_s", "k_zp", "v_s", "v_zp", "sem_iso_q", "sem_iso_s", "sem_ctx",
            "stage_r_k", "stage_r_v", "stage_r_h",
        ):
            getattr(pyr, k).copy_(ps[k])
        for k in (
            "block_valid", "block_tier", "block_gen", "block_state", "block_sal", "block_redundancy",
            "block_hits", "block_orig_page", "block_orig_page_end", "block_header_page",
            "block_speaker_id", "block_scope_id", "block_anchor_id", "block_dict_mask",
            "block_primary_class", "block_span", "block_log_m_max", "block_prev_blk", "block_prev_gen",
            "slot_pos", "slot_mult", "slot_log_m", "slot_sal", "slot_tok",
            "stage_r_hnorm", "stage_r_knorm", "stage_r_vnorm", "stage_r_pos", "stage_r_tok",
        ):
            np.copyto(getattr(pyr, k), ps[k])
        pyr.stage_r_len = int(ps["stage_r_len"])
        pyr.stage_m_len = int(ps["stage_m_len"])
        pyr.stage_l_len = int(ps["stage_l_len"])
        pyr.r_ptr = int(ps["r_ptr"])
        pyr.r_cnt = int(ps["r_cnt"])
        pyr.m_ptr = int(ps["m_ptr"])
        pyr.m_cnt = int(ps["m_cnt"])
        pyr.l_cnt = int(ps["l_cnt"])
        pyr.d_cnt = int(ps["d_cnt"])
        pyr.sealed_pages_total = int(ps["sealed_pages_total"])
        pyr.committed_evicted_tokens = int(ps["committed_evicted_tokens"])
        pyr._last_r_blk = int(ps["last_r_blk"])
        pyr._last_m_blk = int(ps["last_m_blk"])
        pyr._last_l_blk = int(ps["last_l_blk"])
        pyr._cur_struct_header_page = int(ps["cur_struct_header_page"])
        pyr._cur_speaker_id = int(ps["cur_speaker_id"])
        pyr._cur_scope_id = int(ps["cur_scope_id"])
        pyr._cur_anchor_id = int(ps["cur_anchor_id"])
        pyr._hnorm_sum = float(ps["hnorm_sum"])
        pyr._knorm_sum = float(ps["knorm_sum"])
        pyr._vnorm_sum = float(ps["vnorm_sum"])
        pyr._norm_cnt = int(ps["norm_cnt"])

        ds = payload["ident_dict"]
        d = pyr.ident_dict
        for k, v in ds.items():
            if not hasattr(d, k):
                continue
            cur = getattr(d, k)
            if isinstance(cur, np.ndarray) and isinstance(v, np.ndarray) and cur.shape == v.shape:
                np.copyto(cur, v)
            elif isinstance(v, (int, float, bool)):
                setattr(d, k, v)
            elif isinstance(v, (list, dict)):
                setattr(d, k, copy.deepcopy(v))

        es = payload["episode_bank"]
        ep = pyr.episode_bank
        for k in ("ep_gist_vec", "ep_dir_vec", "ep_head_vec", "ep_tail_vec"):
            getattr(ep, k).copy_(es[k])
        ep._cur_vec_sum.copy_(es["cur_vec_sum"])
        for k in (
            "ep_valid", "ep_gen", "ep_page_range", "ep_span", "ep_header_page",
            "ep_page_cnt", "ep_sal_sum", "ep_hits", "ep_stem_h", "ep_stem_w", "ep_date_h",
        ):
            np.copyto(getattr(ep, k), es[k])
        ep._cur_ep = int(es["cur_ep"])
        ep._ep_ptr = int(es["ep_ptr"])
        ep.ep_cnt = int(es["ep_cnt"])
        ep.episodes_created_total = int(es["episodes_created_total"])
        ep._cur_w_sum = float(es["cur_w_sum"])
        self.ctrl.clear_routing()
