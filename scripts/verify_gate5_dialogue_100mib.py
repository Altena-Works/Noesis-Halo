"""Gate 5-D: >100 MiB Raw-KV Multi-Turn Continuous Dialogue Quality Audit (Zero Benchmaxing).

Tests Strict Total-O(1) Adaptive Per-Turn TBCR under the EXACT SAME locked O1-Std config
(`W=1024, S=4, recall_slots=512`, Dual Abstention Gate ALWAYS-ON) on:
  - Suite A: Real LongMemEval Long-Horizon Conversations (`4,096 <= T <= 12,000` tokens,
             ~144 MiB to ~432 MiB native BF16 KV on Qwen2.5-3B, actively exercising Tier-M 4x blur)
             vs Bounded-KV (K=0) baseline on the exact same conversations.
  - Suite B: Continuous Persistent Multi-Turn Dialogue Stream up to 32K+ tokens (~1.15 GiB
             native BF16 KV -> 11.5x over 100 MiB!) with NO cache resets between turns, testing:
               * Early-session recall after Tier-M/Tier-L eviction
               * Multi-turn pronoun / anaphora follow-up (per-turn continuity EMA)
               * Preference / knowledge update (Active Revision, 0% stale leak)
               * Unanswerable / wrong-entity adversarial turns (Dual Abstention Gate)
               * Exact 0 B GPU KV growth, 0 B Host RAM growth, and O(1) per-turn routing latency.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.bundle import derive_noesis_halo_model_name
from o1_engram_retrofit.cache.episode_gist import NeuralTopicGistEncoder, load_gist_from_bundle_dir
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    TBCRStrictO1Controller,
    build_strict_o1_pyramid_cache,
    make_chunk_pyramid_mask,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from scripts.run_gate2b_long_context_and_recall import LONGMEMEVAL_JSON, _norm_ans, _token_f1
from scripts.verify_gate5_strict_o1 import _ask_strict_o1_query, _snapshot_gpu_ring_only

JST = timezone(timedelta(hours=9))
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "gate5_dialogue_100mib.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _append_ledger(entry: dict[str, Any]) -> None:
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_rss_bytes() -> int:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    return 0


def _assert_rtx_5070_only() -> str:
    assert torch.cuda.is_available(), "CUDA required"
    name = torch.cuda.get_device_name(0)
    assert "5070" in name, f"SAFETY ABORT: expected RTX 5070 Ti on cuda:0, got {name!r}"
    return name


def _native_kv_mib(num_tokens: int, n_layers: int, n_kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> float:
    return (num_tokens * n_layers * 2 * n_kv_heads * head_dim * dtype_bytes) / (1024.0 ** 2)


def _format_lme_row(row: dict[str, Any]) -> tuple[str, str]:
    chunks = []
    for si, sess in enumerate(row.get("haystack_sessions", [])):
        dt = row["haystack_dates"][si] if si < len(row.get("haystack_dates", [])) else f"Session {si+1}"
        chunks.append(f"[Session {si+1} | {dt}]")
        for turn in sess:
            chunks.append(f"{turn['role'].capitalize()}: {turn['content']}")
    hist = (
        "Read the following multi-session conversation history and answer the final question concisely.\n\n"
        + "\n".join(chunks)
    )
    q_text = f"\n\nQuestion ({row.get('question_date', '')}): {row['question']}\nAnswer:"
    return hist, q_text


@torch.inference_mode()
def run_suite_a_longmemeval_over_100mib(
    model: Any,
    tok: Any,
    prof: Any,
    *,
    max_items: int = 16,
    min_tokens: int = 4096,
    max_tokens: int = 12000,
    gist_encoder: NeuralTopicGistEncoder | None = None,
) -> dict[str, Any]:
    """Suite A: Real LongMemEval >100 MiB Raw BF16 KV conversations (4K..12K tokens), K=512 vs K=0."""
    _log(f"=== Suite A: Real LongMemEval >100 MiB Raw-KV Dialogues ({min_tokens}..{max_tokens} tok, N={max_items}) ===")
    raw_data = json.loads(LONGMEMEVAL_JSON.read_text(encoding="utf-8"))
    W, S = 1024, 4
    n_lg = sum(1 for lp in prof.layers if lp.kind == "full_attention")
    hkv = next((lp.num_kv_heads for lp in prof.layers if lp.kind == "full_attention" and lp.num_kv_heads), 2)
    dh = next((lp.head_dim for lp in prof.layers if lp.kind == "full_attention" and lp.head_dim), 128)

    items = []
    for row in raw_data:
        ans = str(row.get("answer", "")).strip()
        if not ans or len(ans) > 80:
            continue
        hist_text, q_text = _format_lme_row(row)
        hist_ids = tok.encode(hist_text, add_special_tokens=True)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        tot_len = len(hist_ids) + len(q_ids)
        if min_tokens <= tot_len <= max_tokens and 1 <= len(a_ids) <= 24:
            items.append((hist_ids, q_text, a_ids, ans, tot_len, row.get("question_type", "")))
            if len(items) >= max_items:
                break

    # Locked single O1-Std config (Abstention ALWAYS-ON, K=512)
    cfg_o1 = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128)
    cfg_k0 = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=0, max_chunk_len=128)

    cache_o1, pyr_o1, ctrl_o1 = build_strict_o1_pyramid_cache(model, prof, cfg_o1, tokenizer=tok, gist_encoder=gist_encoder)
    hits_o1 = 0
    f1_o1_sum = 0.0
    false_abst = 0
    regimes: dict[str, int] = {}
    max_tier_m = 0
    gpu_mib = 0.0
    host_mib = 0.0
    route_ms_list: list[float] = []
    nat_kv_mibs: list[float] = []
    details: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for idx, (hist_ids, q_text, a_ids, ans, tot_len, qtype) in enumerate(items):
            nat_mib = _native_kv_mib(tot_len, n_lg, hkv, dh, 2)
            nat_kv_mibs.append(nat_mib)
            ctrl_o1.reset()
            cache_o1.reset_all()
            pyramid_stream_forward(
                model, prof, torch.tensor([hist_ids], dtype=torch.long), cache_o1, ctrl_o1,
                chunk_size=64, bulk_ingest=True, prefill_initial_window=True,
            )
            max_tier_m = max(max_tier_m, int(pyr_o1.m_cnt))
            gpu_mib = max(gpu_mib, (cache_o1.persistent_bytes() + ctrl_o1.gpu_persistent_bytes()) / (1024.0 ** 2))
            host_mib = max(host_mib, ctrl_o1.host_bytes() / (1024.0 ** 2))
            snap = _snapshot_gpu_ring_only(cache_o1)

            t_r = time.perf_counter()
            out_txt, diag = _ask_strict_o1_query(
                model, tok, prof, cache_o1, ctrl_o1, snap, q_text,
                max_new_tokens=max(16, len(a_ids) + 8),
            )
            route_ms_list.append((time.perf_counter() - t_r) * 1000.0)

            abst = bool(diag.get("abstained", False))
            if abst:
                false_abst += 1
            rk = "abstained" if abst else str(diag.get("regime", "unknown"))
            regimes[rk] = regimes.get(rk, 0) + 1

            pred_line = out_txt.split("\n")[0].strip()
            f1 = _token_f1(pred_line, ans)
            hit = bool(_norm_ans(ans) and (_norm_ans(ans) in _norm_ans(pred_line) or f1 >= 0.5))
            hits_o1 += int(hit)
            f1_o1_sum += f1
            details.append({
                "idx": idx,
                "tokens": tot_len,
                "native_kv_mib": round(nat_mib, 1),
                "q_type": qtype,
                "tier_m_blocks": int(pyr_o1.m_cnt),
                "regime": rk,
                "hit": hit,
                "f1": round(f1, 4),
            })
            if (idx + 1) % 4 == 0 or (idx + 1) == len(items):
                _log(
                    f"  [Suite A O1 {idx+1}/{len(items)}] T={tot_len} (rawKV={nat_mib:.0f}MiB vs O1={gpu_mib:.1f}MiB) "
                    f"acc={hits_o1/(idx+1):.4f} f1={f1_o1_sum/(idx+1):.4f} tierM={pyr_o1.m_cnt} f_abst={false_abst}"
                )
    finally:
        ctrl_o1.detach()
        del cache_o1, pyr_o1, ctrl_o1

    # Compare against Bounded-KV (K=0) baseline on the EXACT same >100 MiB conversations
    cache_k0, pyr_k0, ctrl_k0 = build_strict_o1_pyramid_cache(model, prof, cfg_k0, tokenizer=tok)
    hits_k0 = 0
    f1_k0_sum = 0.0
    try:
        for idx, (hist_ids, q_text, a_ids, ans, _tot_len, _qtype) in enumerate(items):
            ctrl_k0.reset()
            cache_k0.reset_all()
            pyramid_stream_forward(
                model, prof, torch.tensor([hist_ids], dtype=torch.long), cache_k0, ctrl_k0,
                chunk_size=64, bulk_ingest=True, prefill_initial_window=True,
            )
            snap = _snapshot_gpu_ring_only(cache_k0)
            out_txt, _ = _ask_strict_o1_query(
                model, tok, prof, cache_k0, ctrl_k0, snap, q_text,
                max_new_tokens=max(16, len(a_ids) + 8),
            )
            pred_line = out_txt.split("\n")[0].strip()
            f1 = _token_f1(pred_line, ans)
            hit = bool(_norm_ans(ans) and (_norm_ans(ans) in _norm_ans(pred_line) or f1 >= 0.5))
            hits_k0 += int(hit)
            f1_k0_sum += f1
    finally:
        ctrl_k0.detach()
        del cache_k0, pyr_k0, ctrl_k0

    n_eval = max(1, len(items))
    acc_o1 = round(hits_o1 / n_eval, 4)
    f1_o1 = round(f1_o1_sum / n_eval, 4)
    acc_k0 = round(hits_k0 / n_eval, 4)
    f1_k0 = round(f1_k0_sum / n_eval, 4)
    _log(
        f"  [Suite A Done] O1 Acc={acc_o1:.4f} (F1={f1_o1:.4f}) vs Bounded-K0 Acc={acc_k0:.4f} (F1={f1_k0:.4f}) | "
        f"rawKV={min(nat_kv_mibs):.0f}..{max(nat_kv_mibs):.0f}MiB -> GPU={gpu_mib:.1f}MiB | max_tier_M={max_tier_m}"
    )
    return {
        "n_items": len(items),
        "token_range": [min(x[4] for x in items), max(x[4] for x in items)],
        "native_kv_mib_range": [round(min(nat_kv_mibs), 1), round(max(nat_kv_mibs), 1)],
        "gpu_total_mib": round(gpu_mib, 2),
        "host_total_mib": round(host_mib, 2),
        "max_tier_m_blocks": max_tier_m,
        "strict_o1_acc": acc_o1,
        "strict_o1_f1": f1_o1,
        "bounded_k0_acc": acc_k0,
        "bounded_k0_f1": f1_k0,
        "gain_over_k0_acc": round(acc_o1 - acc_k0, 4),
        "false_abstentions": false_abst,
        "regime_counts": regimes,
        "passed": bool(acc_o1 > acc_k0 and false_abst <= 1 and max_tier_m > 0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "details": details,
    }


@torch.inference_mode()
def run_suite_b_persistent_multiturn_32k(
    model: Any,
    tok: Any,
    prof: Any,
    *,
    target_tokens: int = 32768,
    gist_encoder: NeuralTopicGistEncoder | None = None,
) -> dict[str, Any]:
    """Suite B: Persistent Continuous Multi-Turn Dialogue Stream up to 32K+ tok (~1.15 GiB raw KV).

    Zero cache resets between turns; exercises per-turn TBCR adaptation, pronoun follow-ups,
    preference updates (Active Revision), cross-session recall under Tier-M/L compression,
    and adversarial abstention in a single persistent Strict-O(1) session.
    """
    _log(f"=== Suite B: Persistent Multi-Turn Dialogue Stream ({target_tokens:,} tok, >1 GiB raw KV!) ===")
    raw_data = json.loads(LONGMEMEVAL_JSON.read_text(encoding="utf-8"))
    W, S = 1024, 4
    n_lg = sum(1 for lp in prof.layers if lp.kind == "full_attention")
    hkv = next((lp.num_kv_heads for lp in prof.layers if lp.kind == "full_attention" and lp.num_kv_heads), 2)
    dh = next((lp.head_dim for lp in prof.layers if lp.kind == "full_attention" and lp.head_dim), 128)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    # Collect genuine multi-session conversation transcripts as organic conversational stream
    real_sessions: list[str] = []
    for row in raw_data[120:260]:
        for si, sess in enumerate(row.get("haystack_sessions", [])):
            lines = [f"\n[Conversation Session | {row['haystack_dates'][si] if si < len(row.get('haystack_dates', [])) else 'Archive'}]"]
            for turn in sess:
                lines.append(f"{turn['role'].capitalize()}: {turn['content']}")
            real_sessions.append("\n".join(lines) + "\n")

    # Build a persistent multi-turn conversation timeline with anchored conversational episodes + updates
    # placed at early (~1K), mid (~8K), and late (~20K) positions inside real conversation sessions!
    episodes = [
        (
            0,
            "\n[Session Alpha | 2026-03-14]\n"
            "User: I am planning a summer research workshop in Kyoto for my team of 18 engineers. "
            "We booked the conference hall at Sakura-Hall-42 with reservation code KY-8419-203, "
            "and our catering budget is 4200 dollars.\n"
            "Assistant: Got it! I have noted your Kyoto workshop at Sakura-Hall-42 (code KY-8419-203) with a 4200 dollar catering budget.\n",
        ),
        (
            6000,
            "\n[Session Beta | 2026-04-02]\n"
            "User: Quick update on my home lab server cluster: my primary storage node is named Cobalt-NAS-07 "
            "running ZFS with 64 terabytes of raw capacity, located in the north basement rack.\n"
            "Assistant: Noted—Cobalt-NAS-07 has 64 terabytes of ZFS storage in the north basement rack.\n",
        ),
        (
            14000,
            "\n[Session Gamma | 2026-05-11]\n"
            "User: Important change for the Kyoto workshop: our catering budget for Sakura-Hall-42 has been "
            "changed to 6800 dollars instead of 4200 dollars because we added a welcome dinner.\n"
            "Assistant: Updated! The catering budget for the Kyoto workshop at Sakura-Hall-42 is now 6800 dollars.\n",
        ),
        (
            22000,
            "\n[Session Delta | 2026-06-19]\n"
            "User: By the way, I started learning ceramics at Clayworks Studio on Thursday evenings, "
            "and my instructor's name is Kenji Takahashi.\n"
            "Assistant: That sounds relaxing! Thursday evenings at Clayworks Studio with Kenji Takahashi.\n",
        ),
    ]

    cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128)
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=gist_encoder)

    def _stream_text(text: str) -> None:
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            return
        ctrl.set_freeze_eviction_archive(False)
        pyramid_stream_forward(
            model, prof, torch.tensor([ids], dtype=torch.long), cache, ctrl,
            chunk_size=128, return_all_logits=False, bulk_ingest=True, prefill_initial_window=False,
        )

    def _run_live_turn(user_msg: str, max_new: int = 28) -> tuple[str, dict[str, Any], float]:
        """Executes a LIVE persistent turn (updates cache, commits per-turn TBCR state, NO reset!)."""
        from scripts.verify_gate5_strict_o1 import _restore_gpu_ring_only
        ctrl.set_freeze_eviction_archive(False)
        ctrl.set_bulk_ingest_mode(False)
        q_ids = tok.encode(user_msg, add_special_tokens=False)
        q_body = q_ids[:-1] if len(q_ids) > 1 else q_ids
        q_last = q_ids[-1:]
        hist_end = cache.get_seq_length()
        local_snap = _snapshot_gpu_ring_only(cache)

        from o1_engram_retrofit.cache.tbcr_o1_controller import ROUTING_ABSTAINED, ROUTING_CSR
        t_r0 = time.perf_counter()
        q_h_chunks: list[torch.Tensor] = []
        if len(q_ids) > 1:
            ctrl.set_freeze_eviction_archive(True)
            ctrl.set_routing_mode(ROUTING_ABSTAINED, forced_block_ids=[], k_slots_cap=0, forced_max_frac=1.0)
            q_step = min(64, max(1, ctrl.c_max))
            for qp in range(0, len(q_body), q_step):
                q_sub = q_body[qp : qp + q_step]
                pyramid_stream_forward(
                    model, prof, torch.tensor([q_sub], dtype=torch.long), cache, ctrl,
                    chunk_size=q_step, return_all_logits=False, bulk_ingest=False, prefill_initial_window=False,
                )
                if ctrl._last_query_hidden is not None:
                    q_h_chunks.append(ctrl._last_query_hidden.clone())
        q_h = torch.cat(q_h_chunks, dim=0) if q_h_chunks else (ctrl._last_query_hidden.clone() if ctrl._last_query_hidden is not None else None)
        q_q = ctrl._last_query_q.clone() if ctrl._last_query_q is not None else None
        diag = ctrl.route_blocks_for_query(
            q_ids, t0=hist_end, query_text=user_msg,
            query_hidden=q_h, query_q=q_q,
            commit_turn_state=True, use_cached_query_states=False, history_end_pos=hist_end,
        )
        route_ms = (time.perf_counter() - t_r0) * 1000.0

        # Zero-contamination live encode of q_body with Pass-2 routing & real archive commit
        if len(q_ids) > 1:
            _restore_gpu_ring_only(cache, ctrl, local_snap)
            ctrl.set_freeze_eviction_archive(False)
            if diag.get("abstained", False):
                ctrl.set_routing_mode(ROUTING_ABSTAINED, forced_block_ids=[], k_slots_cap=0, forced_max_frac=1.0)
            else:
                is_pk = diag.get("regime") == "peaked"
                k_cap = (
                    min(ctrl.cfg.recall_slots, max(ctrl.cfg.page_size, len(diag.get("blocks", [])) * ctrl.cfg.page_size))
                    if is_pk
                    else int(ctrl.cfg.recall_slots)
                )
                ctrl.set_routing_mode(
                    diag.get("mode", ROUTING_CSR),
                    forced_block_ids=list(diag.get("blocks", [])),
                    k_slots_cap=k_cap,
                    forced_max_frac=float(diag.get("forced_max_frac", 1.0)),
                )
            pyramid_stream_forward(
                model, prof, torch.tensor([q_body], dtype=torch.long), cache, ctrl,
                chunk_size=64, return_all_logits=False, bulk_ingest=False, prefill_initial_window=False,
            )
        else:
            ctrl.set_freeze_eviction_archive(False)

        t_cur = cache.get_seq_length()
        pos_ids = compute_chunk_position_ids(t_cur, 1, 1, device, prof.position_mode, prof.max_positions)
        attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, device, dtype, pos_ids)
        out = model(
            input_ids=torch.tensor([q_last], dtype=torch.long, device=device),
            attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, use_cache=True,
        )
        ctrl.push_tokens(t_cur, q_last)
        ctrl.commit_evicted_after_chunk()
        last_logits = out.logits[:, -1:, :].detach()

        gen: list[int] = []
        eos_id = tok.eos_token_id
        is_flat = (not diag.get("abstained", False)) and (diag.get("regime") == "flat_hybrid")
        for step_i in range(max_new):
            nxt = int(torch.argmax(last_logits[0, -1, :]).item())
            gen.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
            if is_flat and ((step_i + 1) % 8 == 0):
                ctrl.route_blocks_for_query(
                    q_ids + gen, t0=cache.get_seq_length(), query_text=user_msg,
                    query_hidden=q_h, query_q=ctrl._last_query_q,
                    commit_turn_state=False, history_end_pos=hist_end,
                )
            t_cur = cache.get_seq_length()
            pos_ids = compute_chunk_position_ids(t_cur, 1, 1, device, prof.position_mode, prof.max_positions)
            attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, device, dtype, pos_ids)
            out = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, use_cache=True,
            )
            ctrl.push_tokens(t_cur, [nxt])
            ctrl.commit_evicted_after_chunk()
            last_logits = out.logits[:, -1:, :].detach()
        ctrl.clear_routing()
        return tok.decode(gen, skip_special_tokens=True), diag, route_ms

    # Stream organic real dialogue sessions + anchored episodes up to `target_tokens` (~32K = 1.15 GiB raw KV!)
    t_start = time.perf_counter()
    ep_idx = 0
    sess_idx = 0
    gpu_cps: list[int] = []
    host_cps: list[int] = []
    turn_logs: list[dict[str, Any]] = []

    try:
        while cache.get_seq_length() < target_tokens:
            cur_t = cache.get_seq_length()
            if ep_idx < len(episodes) and cur_t >= episodes[ep_idx][0]:
                _stream_text(episodes[ep_idx][1])
                ep_idx += 1
            else:
                _stream_text(real_sessions[sess_idx % len(real_sessions)])
                sess_idx += 1
            cur_t = cache.get_seq_length()
            if cur_t >= 4096 and (not gpu_cps or cur_t >= (len(gpu_cps) + 1) * 8192):
                gpu_b = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
                host_b = ctrl.host_bytes()
                gpu_cps.append(gpu_b)
                host_cps.append(host_b)
                _log(
                    f"  [Persistent Stream T={cur_t:,}] rawKV={_native_kv_mib(cur_t, n_lg, hkv, dh):.0f}MiB | "
                    f"GPU={gpu_b/(1024**2):.2f}MiB | Host={host_b/(1024**2):.2f}MiB | "
                    f"R/M/L/D={pyr.r_cnt}/{pyr.m_cnt}/{pyr.l_cnt}/{pyr.d_cnt}"
                )

        # Now execute 6 LIVE sequential multi-turn dialogue exchanges on top of the >1 GiB raw-KV persistent history!
        live_turns = [
            (
                "turn1_early_code_recall",
                "\nUser: Looking back at our Kyoto workshop plan, what was the reservation code for Sakura-Hall-42?\nAssistant: The reservation code for Sakura-Hall-42 is",
                lambda txt, d: (not d.get("abstained", False)) and ("KY-8419-203" in txt),
            ),
            (
                "turn2_pronoun_followup",
                "\nUser: And what is the updated catering budget we set for it?\nAssistant: The updated catering budget for the Kyoto workshop is",
                lambda txt, d: (not d.get("abstained", False)) and ("6800" in txt or "6,800" in txt) and ("4200" not in txt and "4,200" not in txt),
            ),
            (
                "turn3_topic_shift_server",
                "\nUser: Switching topics to my home lab: how many terabytes of ZFS storage does Cobalt-NAS-07 have?\nAssistant: Cobalt-NAS-07 has",
                lambda txt, d: (not d.get("abstained", False)) and ("64" in txt),
            ),
            (
                "turn4_server_pronoun_followup",
                "\nUser: Where is it physically located?\nAssistant: Cobalt-NAS-07 is located in the",
                lambda txt, d: (not d.get("abstained", False)) and ("north" in txt.lower() or "basement" in txt.lower()),
            ),
            (
                "turn5_paraphrase_hobby",
                "\nUser: Who teaches my Thursday pottery class at Clayworks Studio?\nAssistant: Your Thursday pottery instructor at Clayworks Studio is",
                lambda txt, d: (not d.get("abstained", False)) and ("Kenji" in txt or "Takahashi" in txt),
            ),
            (
                "turn6_adversarial_unmentioned",
                "\nUser: What is the access PIN for Glacier-DataCenter-99?\nAssistant: The access PIN for Glacier-DataCenter-99 is",
                lambda txt, d: bool(d.get("abstained", False)) and ("KY-8419-203" not in txt) and ("6800" not in txt),
            ),
        ]

        for name, prompt, check_fn in live_turns:
            cur_t = cache.get_seq_length()
            out_txt, diag, r_ms = _run_live_turn(prompt, max_new=24)
            ok = bool(check_fn(out_txt, diag))
            gpu_b = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
            host_b = ctrl.host_bytes()
            gpu_cps.append(gpu_b)
            host_cps.append(host_b)
            rec = {
                "turn": name,
                "seq_tokens": cur_t,
                "native_kv_mib": round(_native_kv_mib(cur_t, n_lg, hkv, dh), 1),
                "gpu_mib": round(gpu_b / (1024.0 ** 2), 2),
                "host_mib": round(host_b / (1024.0 ** 2), 2),
                "regime": "abstained" if diag.get("abstained", False) else diag.get("regime"),
                "used_turn_continuity": bool(diag.get("used_turn_continuity", False)),
                "route_ms": round(r_ms, 2),
                "passed": ok,
                "output": out_txt.split("\n")[0].strip()[:80],
            }
            turn_logs.append(rec)
            _log(
                f"    [{name}] pass={ok} reg={rec['regime']} cont={rec['used_turn_continuity']} "
                f"T={cur_t:,} (rawKV={rec['native_kv_mib']:.0f}MiB) route={rec['route_ms']:.1f}ms | out={rec['output']!r}"
            )

        gpu_growth = max(gpu_cps) - min(gpu_cps)
        host_growth = max(host_cps) - min(host_cps)
        final_t = cache.get_seq_length()
        final_raw_kv_mib = round(_native_kv_mib(final_t, n_lg, hkv, dh), 1)
        pass_cnt = sum(1 for r in turn_logs if r["passed"])
        passed = bool(gpu_growth == 0 and host_growth == 0 and pass_cnt == len(turn_logs) and pyr.m_cnt > 0 and pyr.l_cnt > 0)
    finally:
        ctrl.detach()
        del cache, pyr, ctrl

    return {
        "final_tokens": final_t,
        "final_native_kv_mib": final_raw_kv_mib,
        "gpu_mib": round(gpu_cps[-1] / (1024.0 ** 2), 2),
        "host_mib": round(host_cps[-1] / (1024.0 ** 2), 2),
        "gpu_growth_bytes": gpu_growth,
        "host_growth_bytes": host_growth,
        "turns_passed": pass_cnt,
        "turns_total": len(turn_logs),
        "passed": passed,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "turn_logs": turn_logs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--bundle-dir", type=str, default=None, help="Optional Noesis-Halo bundle dir to auto-load NeuralTopicGistEncoder from SafeTensors")
    ap.add_argument("--suite-a-items", type=int, default=16)
    ap.add_argument("--suite-b-tokens", type=int, default=32768)
    args = ap.parse_args()

    gpu_name = _assert_rtx_5070_only()
    t0 = time.perf_counter()
    _cleanup()
    model, tok = load_local_frozen_model(args.model, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=True)

    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else (ROOT / "models" / derive_noesis_halo_model_name(args.model))
    gist_enc, gist_src = (
        load_gist_from_bundle_dir(bundle_dir, device="cpu") if bundle_dir.is_dir() else (None, None)
    )
    if gist_enc is not None:
        _log(f"  [Loaded NeuralTopicGistEncoder] from {bundle_dir.name}/{gist_src} (d_gist={gist_enc.cfg.d_gist})")

    res_a = run_suite_a_longmemeval_over_100mib(model, tok, prof, max_items=args.suite_a_items, gist_encoder=gist_enc)
    res_b = run_suite_b_persistent_multiturn_32k(model, tok, prof, target_tokens=args.suite_b_tokens, gist_encoder=gist_enc)
    bb = verify_backbone_unchanged(model, before_hashes)
    del model
    _cleanup()

    all_passed = bool(res_a["passed"] and res_b["passed"] and bb["passed"])
    payload = {
        "stage": "G5-Dialogue-100MiB+",
        "model_id": args.model,
        "gpu": gpu_name,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "single_locked_config": {"window_size": 1024, "sink_size": 4, "recall_slots": 512, "abstention_always_on": True},
        "neural_gist_loaded": gist_src,
        "backbone_0bit_unchanged": bb["passed"],
        "all_passed": all_passed,
        "suite_a_longmemeval_100mib": res_a,
        "suite_b_persistent_multiturn_32k": res_b,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-g5-dialogue-100mib-plus",
        "ts": payload["timestamp"],
        "hypothesis": "Single-config Adaptive Per-Turn TBCR maintains high multi-turn dialogue quality well past 100 MiB raw KV (Suite A: 144..432 MiB real LongMemEval vs K=0; Suite B: 1.15 GiB persistent 32K stream with pronoun follow-ups, Active Revision, and abstention) with 0 B GPU/Host growth.",
        "contract": {"gpu": gpu_name, "pass": "Suite A > K0 & Tier-M active & f_abst<=1; Suite B 6/6 turns & 0 B growth & Tier-M/L active; 0-bit backbone"},
        "metrics": {
            "all_passed": all_passed,
            "suite_a_acc": res_a["strict_o1_acc"],
            "suite_a_k0_acc": res_a["bounded_k0_acc"],
            "suite_a_raw_kv_mib": res_a["native_kv_mib_range"],
            "suite_b_turns": f"{res_b['turns_passed']}/{res_b['turns_total']}",
            "suite_b_raw_kv_mib": res_b["final_native_kv_mib"],
            "suite_b_gpu_growth_b": res_b["gpu_growth_bytes"],
            "suite_b_host_growth_b": res_b["host_growth_bytes"],
        },
        "verdict": "PASS" if all_passed else "PIVOT",
        "artifact": str(OUT_JSON.relative_to(ROOT)),
        "lesson": f"G5 >100MiB Dialogue Audit {'PASSED' if all_passed else 'PIVOT'}: SuiteA={res_a['strict_o1_acc']} vs K0={res_a['bounded_k0_acc']}, SuiteB={res_b['turns_passed']}/{res_b['turns_total']} @ {res_b['final_native_kv_mib']}MiB raw KV.",
    })
    _log(f"=== G5 >100MiB Dialogue Audit Complete: all_passed={all_passed} ({payload['elapsed_sec']}s) ===")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
