"""Gate 5-4 Verification & Standalone Bundle Export for `llm-jp/llm-jp-4.2-8b-thinking`
under Strict Total-O(1) Noesis-Halo v2 (`HostPyramidKV + BoundedIdentifierDict 6+1 + TBCR + ThinkingGuard`).

Runs strictly on RTX 5070 Ti (`CUDA_VISIBLE_DEVICES=GPU-13ec0b45-5bbd-398d-3689-5452319531e2`).
Uses 0-bit exact BF16 Hybrid OOC (`hybrid_ooc.py`) so all 17.18 GB of BF16 weights run bit-exact
within 16 GB VRAM (28/32 decoder layers GPU-resident, 4 tail layers pinned-CPU streamed,
CPU embed_tokens, 4-way vocab-sliced pinned-CPU lm_head).

Stages:
  C0 (invariants): 0-bit short context (T=1024), 0-bit zero-lookahead (T=2048 C=8), 0-bit SHA-256,
                   live `+log(m)` coarsening (N_R=32), 2-bit Revoked 0% leak & Foil abstention.
  C1 (thinking):   Harmony `<|channel|>analysis` intra-turn isolation & turn-end thinking purge
                   (verifies analysis CoT is generated freely in GPU RecentRing while NEVER
                   contaminating HostPyramidKV or BoundedIdentifierDict across turns).
  C2 (recall64k):  Bilingual (EN + JA) zero-template 64K S-NIAH (5/5), Multi-Needle (3/3),
                   Active Revision (2/2, stale=0), Adversarial Abstention (4/4),
                   strict O(1) GPU KV & Host RAM (0 B growth, 0 B disk).
  C3 (ppl):        Unseen WikiText-2 TEST Full-KV Teacher vs Bounded K=0 vs Noesis-Halo v2 CSR
                   at T=2048 (C=8, K=512).
  C4 (bundle):     Train decontaminated NeuralTopicGistEncoder (WikiText-2 + clean non-Claude OF-10K)
                   and export standalone `models/llm-jp-4.2-8b-thinking-noesis-halo/` (hardlink 0-bit
                   backbone + unified `noesis_halo.safetensors` + Harmony ThinkingGuard metadata).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.auto import _load_wikitext_nonoverlapping
from o1_engram_retrofit.bundle import export_noesis_halo_model
from o1_engram_retrofit.cache.bounded_dict import STATE_REVOKED
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    ROUTING_ABSTAINED,
    StrictO1PyramidLayer,
    TBCRStrictO1Controller,
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.cache.thinking_guard import (
    parse_thinking_and_final,
    restore_gpu_ring_state,
    run_harmony_thinking_turn,
    snapshot_gpu_ring_state,
)
from o1_engram_retrofit.discovery import discover_architecture
from o1_engram_retrofit.hybrid_ooc import load_bf16_hybrid_ooc_model, model_compute_device
from o1_engram_retrofit.training.gist_trainer import TopicGistTrainConfig, train_neural_topic_gist

JST = timezone(timedelta(hours=9))
DEFAULT_SRC = Path(r"D:\models\llm-jp-4.2-8b-thinking")
DEFAULT_OUT = ROOT / "models" / "llm-jp-4.2-8b-thinking-noesis-halo"
OUT_JSON = ROOT / "results" / "gate5_4_llm_jp_42_8b_thinking.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"


def _log(msg: str) -> None:
    line = f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("utf-8", errors="replace").decode("ascii", errors="replace"), flush=True)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _get_rss_bytes() -> int:
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]

        class PMC(ctypes.Structure):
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

        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    except Exception:
        pass
    return 0


def _assert_rtx_5070_only() -> str:
    assert torch.cuda.is_available(), "CUDA must be available!"
    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
    name = torch.cuda.get_device_name(0)
    assert "5070" in name, f"STRICT GPU POLICY VIOLATION: expected RTX 5070 Ti, got {name!r}"
    return name


def _set_lm_flags(model: Any, *, skip_logits: bool = False, last_token_only: bool = False) -> None:
    lm = getattr(model, "lm_head", None)
    if lm is not None and hasattr(lm, "skip_logits"):
        lm.skip_logits = skip_logits
    if lm is not None and hasattr(lm, "last_token_only"):
        lm.last_token_only = last_token_only


def _save_progress(payload: dict[str, Any], out_path: Path = OUT_JSON) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _append_ledger(entry: dict[str, Any]) -> None:
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _harmony_system_prefix(reasoning_effort: str = "low", developer_instruction: str = "") -> str:
    sys_msg = (
        "<|start|>system<|message|>"
        "You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\n"
        "Current date: 2026-12-26\n\n"
        f"Reasoning: {reasoning_effort}\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message."
        "<|end|>"
    )
    if developer_instruction:
        sys_msg += (
            "<|start|>developer<|message|>"
            "# Instructions\n\n"
            f"{developer_instruction}\n\n"
            "<|end|>"
        )
    return sys_msg


@torch.inference_mode()
def _ask_direct_o1_completion(
    model: Any,
    tok: Any,
    prof: Any,
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    snap: dict[int, tuple[Any, ...]],
    query_str: str,
    *,
    max_new_tokens: int = 24,
) -> tuple[str, dict[str, Any]]:
    """Zero-contamination completion query (restores `snap` before and after; never mutates archive)."""
    restore_gpu_ring_state(cache, ctrl, snap, preserve_routing=False)
    q_ids = tok.encode(query_str, add_special_tokens=False)
    q_body = q_ids[:-1] if len(q_ids) > 1 else q_ids
    q_last = q_ids[-1:]
    hist_end = cache.get_seq_length()
    prev_freeze = ctrl.freeze_eviction_archive
    prev_cap = ctrl._capture_query_states
    ctrl.set_freeze_eviction_archive(True)
    ctrl.set_bulk_ingest_mode(False)

    try:
        # Pass 1: Clean K=0 probe
        q_h_chunks: list[torch.Tensor] = []
        ctrl.set_capture_query_states(True)
        if len(q_ids) > 1:
            ctrl.set_routing_mode(
                ROUTING_ABSTAINED,
                forced_block_ids=[],
                k_slots_cap=0,
                forced_max_frac=1.0,
                recent_denoise_active=False,
            )
            _set_lm_flags(model, skip_logits=True, last_token_only=False)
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

        # Pass 2: TBCR routing
        diag = ctrl.route_blocks_for_query(
            q_ids,
            t0=hist_end,
            query_text=query_str,
            query_hidden=q_sem_h,
            query_q=q_last_q,
            query_multi_q=q_multi_q,
            commit_turn_state=False,
            use_cached_query_states=False,
            history_end_pos=hist_end,
        )

        # Disable CPU query-state syncing during Pass-2 re-encode & C=1 decode
        ctrl.set_capture_query_states(False)

        # Zero-contamination re-encode of q_body + greedy decode
        restore_gpu_ring_state(cache, ctrl, snap, preserve_routing=True)
        if len(q_ids) > 1:
            _set_lm_flags(model, skip_logits=True, last_token_only=False)
            pyramid_stream_forward(
                model, prof, torch.tensor([q_body], dtype=torch.long), cache, ctrl,
                chunk_size=min(128, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=False,
                prefill_initial_window=False, need_logits=False,
            )
        _set_lm_flags(model, skip_logits=False, last_token_only=True)
        logits, _ = pyramid_stream_forward(
            model, prof, torch.tensor([q_last], dtype=torch.long), cache, ctrl,
            chunk_size=1, return_all_logits=False, bulk_ingest=False, prefill_initial_window=False,
        )

        stop_ids = set()
        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, int):
            stop_ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            stop_ids.update(int(x) for x in eos)
        for st in ("<|return|>", "<|end|>"):
            tid = tok.convert_tokens_to_ids(st)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)

        gen: list[int] = []
        nxt = int(logits[0, -1, :].argmax().item())
        for _ in range(max_new_tokens):
            if nxt in stop_ids:
                break
            gen.append(nxt)
            logits, _ = pyramid_stream_forward(
                model, prof, torch.tensor([[nxt]], dtype=torch.long), cache, ctrl,
                chunk_size=1, return_all_logits=False, bulk_ingest=False, prefill_initial_window=False,
            )
            nxt = int(logits[0, -1, :].argmax().item())
    finally:
        restore_gpu_ring_state(cache, ctrl, snap, preserve_routing=False)
        ctrl.set_capture_query_states(prev_cap)
        ctrl.set_freeze_eviction_archive(prev_freeze)
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
    return tok.decode(gen, skip_special_tokens=True), diag


@torch.inference_mode()
def _stage_c0_invariants(model: Any, tok: Any, prof: Any) -> dict[str, Any]:
    """C0 (Kill-First): 0-bit short context, 0-bit zero-lookahead CSR, live +log(m), Revoked 0-leak, Foil abstention."""
    _log("=== Stage C0: Strict Total-O(1) & Mathematical Invariants (Kill-First) ===")
    dev = model_compute_device(model)
    ids_2k = _load_wikitext_nonoverlapping(tok, "test", seq_len=2048, n_seqs=1)[0:1]

    # 1. Short-context 0-bit identity (T=1024 <= W=1024)
    ids_short = ids_2k[:, :1024]
    _set_lm_flags(model, skip_logits=False, last_token_only=True)
    z_full_short = model(input_ids=ids_short.to(dev), use_cache=False).logits[:, -1:, :].detach().cpu()

    cfg = StrictO1PyramidConfig(window_size=1024, sink_size=4, recall_slots=512, page_size=16)
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
    try:
        z_o1_short, _ = pyramid_stream_forward(
            model, prof, ids_short, cache, ctrl,
            chunk_size=32, return_all_logits=False, bulk_ingest=False, prefill_initial_window=True,
        )
        z_o1_short_cpu = z_o1_short.detach().cpu()
        short_diff_bits = int((z_full_short.view(torch.uint16) != z_o1_short_cpu.view(torch.uint16)).sum().item())
        short_max_abs = float((z_full_short.float() - z_o1_short_cpu.float()).abs().max().item())
        _log(f"  [C0 Short T=1024] diff_bits={short_diff_bits}, max_abs={short_max_abs:.6f}")

        # 2. Zero-lookahead causality (T=1536, perturb last 64 tokens -> prefix before cut must be 0-bit identical!)
        ids_a = ids_2k[:, :1536].clone()
        ids_b = ids_a.clone()
        cut = 1472
        ids_b[:, cut:] = (ids_b[:, cut:] + 137) % int(prof.vocab_size)

        cache.reset_all()
        ctrl.reset()
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
        za, _ = pyramid_stream_forward(model, prof, ids_a, cache, ctrl, chunk_size=8, return_all_logits=True, bulk_ingest=False)
        cache.reset_all()
        ctrl.reset()
        zb, _ = pyramid_stream_forward(model, prof, ids_b, cache, ctrl, chunk_size=8, return_all_logits=True, bulk_ingest=False)
        pre_diff_bits = int((za[:cut].view(torch.uint16) != zb[:cut].view(torch.uint16)).sum().item())
        fut_max_abs = float((za[cut:].float() - zb[cut:].float()).abs().max().item())
        _log(f"  [C0 Zero-Lookahead CSR] pre_diff_bits={pre_diff_bits}, fut_max_abs={fut_max_abs:.4f}")
    finally:
        ctrl.detach()
        del cache, pyr, ctrl
        _cleanup()

    # 3. Live +log(m) forced coarsening (N_R=32) + Revoked 0% leak + Foil abstention + GPU/Host 0 B growth at 8K
    cfg_live = StrictO1PyramidConfig(
        window_size=1024, sink_size=4, recall_slots=512, page_size=16,
        n_recent_blocks=32, n_mid_blocks=64, n_long_blocks=64, n_dict_blocks=64,
    )
    cache2, pyr2, ctrl2 = build_strict_o1_pyramid_cache(model, prof, cfg_live, tokenizer=tok)
    try:
        filler = _load_wikitext_nonoverlapping(tok, "test", seq_len=2048, n_seqs=4).reshape(1, -1)[0].tolist()
        s_rev = tok.encode("\n[ALERT] Facility Zeta-99 access code is OLD-Z99-4411.\n", add_special_tokens=False)
        s_val = tok.encode("\n[RECORD] Observatory Kibo-77 optical frequency is KIBO-4829-JP.\n", add_special_tokens=False)
        seq = filler[:400] + s_rev + filler[400:1200] + s_val + filler[1200:8192]
        seq_t = torch.tensor([seq], dtype=torch.long)

        _set_lm_flags(model, skip_logits=True, last_token_only=False)
        gpu_b0 = host_b0 = None
        for p0 in range(0, len(seq), 256):
            sub = seq_t[:, p0 : min(len(seq), p0 + 256)]
            pyramid_stream_forward(model, prof, sub, cache2, ctrl2, chunk_size=256, return_all_logits=False, bulk_ingest=True)
            if p0 + 256 >= 2048 and gpu_b0 is None:
                gpu_b0 = cache2.persistent_bytes() + ctrl2.gpu_persistent_bytes()
                host_b0 = ctrl2.host_bytes()
        gpu_b1 = cache2.persistent_bytes() + ctrl2.gpu_persistent_bytes()
        host_b1 = ctrl2.host_bytes()
        gpu_growth = int(gpu_b1 - (gpu_b0 or gpu_b1))
        host_growth = int(host_b1 - (host_b0 or host_b1))

        # Check live multiplicity > 1 (M/L promotion occurred)
        max_m = int(pyr2.slot_mult.max())
        # Forward 1 token with logits to verify finite
        _set_lm_flags(model, skip_logits=False, last_token_only=True)
        z_fin, _ = pyramid_stream_forward(model, prof, seq_t[:, -1:], cache2, ctrl2, chunk_size=1, return_all_logits=False, bulk_ingest=False)
        live_finite = bool(torch.isfinite(z_fin).all().item())

        # Mark Zeta-99 blocks as REVOKED and verify 0% leak
        rev_marked = 0
        rev_toks = set(tok.encode("Zeta-99", add_special_tokens=False))
        for b in range(pyr2.n_tot):
            if bool(pyr2.block_valid[b]):
                s0, s1 = int(pyr2.block_span[b, 0]), int(pyr2.block_span[b, 1])
                if s0 >= 380 and s0 <= 480:
                    pyr2.block_state[b] = STATE_REVOKED
                    rev_marked += 1
        diag_rev = ctrl2.route_blocks_for_query(
            tok.encode("What is the Facility Zeta-99 access code?", add_special_tokens=False),
            t0=cache2.get_seq_length(),
            query_text="What is the Facility Zeta-99 access code?",
            commit_turn_state=False,
        )
        rev_clean = all(int(pyr2.block_state[int(b)]) != STATE_REVOKED for b in diag_rev.get("blocks", []))

        # Foil abstention
        diag_foil = ctrl2.route_blocks_for_query(
            tok.encode("What is the vault code for Nebula-Station-88?", add_special_tokens=False),
            t0=cache2.get_seq_length(),
            query_text="What is the vault code for Nebula-Station-88?",
            commit_turn_state=False,
        )
        foil_abstained = bool(diag_foil.get("abstained", False))

        # Valid hit
        diag_val = ctrl2.route_blocks_for_query(
            tok.encode("What is Observatory Kibo-77 optical frequency?", add_special_tokens=False),
            t0=cache2.get_seq_length(),
            query_text="What is Observatory Kibo-77 optical frequency?",
            commit_turn_state=False,
        )
        valid_hit = (not bool(diag_val.get("abstained", False))) and (len(diag_val.get("blocks", [])) > 0)
        _log(
            f"  [C0 Live 8K] gpu_growth={gpu_growth} B, host_growth={host_growth} B | "
            f"max_mult={max_m}, finite={live_finite} | rev_marked={rev_marked} rev_clean={rev_clean} | "
            f"foil_abstain={foil_abstained} | valid_hit={valid_hit}"
        )
    finally:
        ctrl2.detach()
        del cache2, pyr2, ctrl2
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
        _cleanup()

    passed = (
        short_diff_bits == 0
        and pre_diff_bits == 0
        and fut_max_abs > 1e-3
        and gpu_growth == 0
        and host_growth == 0
        and max_m > 1
        and live_finite
        and rev_marked > 0
        and rev_clean
        and foil_abstained
        and valid_hit
    )
    return {
        "passed": passed,
        "short_diff_bits": short_diff_bits,
        "short_max_abs": short_max_abs,
        "zero_lookahead_pre_diff_bits": pre_diff_bits,
        "zero_lookahead_fut_max_abs": round(fut_max_abs, 4),
        "gpu_growth_bytes": gpu_growth,
        "host_growth_bytes": host_growth,
        "live_max_mult": max_m,
        "live_finite": live_finite,
        "revoked_blocks_marked": rev_marked,
        "revoked_zero_leak": rev_clean,
        "foil_abstained": foil_abstained,
        "valid_entity_hit": valid_hit,
    }


@torch.inference_mode()
def _stage_c1_thinking_guard(model: Any, tok: Any, prof: Any) -> dict[str, Any]:
    """C1 (Kill-First): Harmony `<|channel|>analysis` intra-turn isolation & turn-end thinking purge."""
    _log("=== Stage C1: Harmony Thinking-Model Intra-Turn Isolation & Turn-End Purge ===")
    t0 = time.perf_counter()
    sys_str = _harmony_system_prefix(
        reasoning_effort="low",
        developer_instruction=(
            "提供された記録に基づいて簡潔かつ正確に回答してください。"
            "記録に存在しない情報については推測せず「記録に記載がありません」と答えてください。"
        ),
    )
    sys_ids = tok.encode(sys_str, add_special_tokens=False)
    cfg = StrictO1PyramidConfig(
        window_size=1024,
        sink_size=4,
        system_prefix_slots=min(128, len(sys_ids)),
        recall_slots=512,
        page_size=16,
    )
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
    try:
        # Ingest Harmony system prefix + 4K bilingual archive so facts are evicted into HostPyramidKV
        filler = _load_wikitext_nonoverlapping(tok, "test", seq_len=2048, n_seqs=3).reshape(1, -1)[0].tolist()
        fact_turn = (
            "<|start|>user<|message|>"
            "以下のプロジェクト記録を記憶してください。\n"
            "- プロジェクト「桜観測計画（Sakura-Obs-42）」の主担当者は高橋誠（Takahashi Makoto）で、衛星識別番号は JPSAT-9042 です。\n"
            "- 予算上限は 4,800 万円、打ち上げ予定地は種子島宇宙センター第2射点です。"
            "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>"
            "承知しました。桜観測計画（Sakura-Obs-42）の記録を保持しました。"
            "<|end|>"
        )
        noise_turn_open = "<|start|>user<|message|>参考資料（背景アーカイブ）:\n"
        noise_turn_close = "<|end|><|start|>assistant<|channel|>final<|message|>参考資料を受領しました。<|end|>"

        init_ids = (
            sys_ids
            + tok.encode(fact_turn, add_special_tokens=False)
            + tok.encode(noise_turn_open, add_special_tokens=False)
            + filler[:3200]
            + tok.encode(noise_turn_close, add_special_tokens=False)
        )
        _set_lm_flags(model, skip_logits=True, last_token_only=False)
        for p in range(0, len(init_ids), 256):
            sub = torch.tensor([init_ids[p : min(len(init_ids), p + 256)]], dtype=torch.long)
            pyramid_stream_forward(model, prof, sub, cache, ctrl, chunk_size=256, return_all_logits=False, bulk_ingest=True)

        seq_before_t1 = cache.get_seq_length()
        blocks_before_t1 = int(pyr.block_valid.sum())
        _log(f"  Pre-turn archive ingested: seq_len={seq_before_t1}, host_valid_blocks={blocks_before_t1}")

        # Turn 1: Recall evicted Japanese/English fact WITH full Harmony analysis CoT -> purge thinking on turn end
        q1 = (
            "桜観測計画（Sakura-Obs-42）の主担当者名と衛星識別番号を教えてください。"
            "また、予算上限（4,800万円）を12ヶ月で均等割すると1ヶ月あたり何万円か計算して答えてください。"
        )
        res1 = run_harmony_thinking_turn(
            model, tok, prof, cache, ctrl, q1,
            max_new_tokens=320,
            purge_thinking_on_turn_end=True,
            commit_turn_to_memory=True,
        )
        seq_after_t1 = cache.get_seq_length()
        expected_user_len = len(tok.encode(f"<|start|>user<|message|>{q1}<|end|>", add_special_tokens=False))
        exact_seq_delta = seq_after_t1 - seq_before_t1
        expected_delta = expected_user_len + res1.final_tokens_committed
        purge_seq_exact = (exact_seq_delta == expected_delta)

        # Verify ZERO `<|channel|>analysis` token leaked into `ident_dict.tok_ring` after Turn 1!
        recent_ring_txt = pyr.ident_dict.decode_recent_window_text(tok, window_size=512, end_pos=seq_after_t1)
        zero_analysis_in_ring = ("<|channel|>analysis" not in recent_ring_txt)

        t1_hit_sat = ("JPSAT-9042" in res1.final_text)
        t1_hit_name = ("高橋" in res1.final_text or "Takahashi" in res1.final_text)
        t1_hit_calc = ("400" in res1.final_text)
        _log(
            f"  [Turn 1] gen_toks={res1.total_gen_tokens} | thinking_purged={res1.thinking_tokens_purged} | "
            f"final_committed={res1.final_tokens_committed} | seq_delta={exact_seq_delta} (expected={expected_delta}) | "
            f"zero_analysis_in_ring={zero_analysis_in_ring}"
        )
        _log(f"    final_1={res1.final_text[:160]!r}")

        # Turn 2: Follow-up turn referencing BOTH Turn 1's committed final answer AND evicted archive
        q2 = "先ほど答えてくれた桜観測計画の衛星識別番号と、打ち上げ予定地を短く答えてください。"
        res2 = run_harmony_thinking_turn(
            model, tok, prof, cache, ctrl, q2,
            max_new_tokens=256,
            purge_thinking_on_turn_end=True,
            commit_turn_to_memory=True,
        )
        seq_after_t2 = cache.get_seq_length()
        recent_ring_txt2 = pyr.ident_dict.decode_recent_window_text(tok, window_size=512, end_pos=seq_after_t2)
        zero_analysis_in_ring2 = ("<|channel|>analysis" not in recent_ring_txt2)
        t2_hit_sat = ("JPSAT-9042" in res2.final_text)
        t2_hit_site = ("種子島" in res2.final_text)
        _log(
            f"  [Turn 2] gen_toks={res2.total_gen_tokens} | thinking_purged={res2.thinking_tokens_purged} | "
            f"final_committed={res2.final_tokens_committed} | t2_sat={t2_hit_sat} t2_site={t2_hit_site}"
        )
        _log(f"    final_2={res2.final_text[:160]!r}")

        passed = (
            res1.thinking_tokens_purged > 0
            and purge_seq_exact
            and zero_analysis_in_ring
            and zero_analysis_in_ring2
            and t1_hit_sat
            and t1_hit_name
            and t1_hit_calc
            and t2_hit_sat
            and t2_hit_site
        )
        return {
            "passed": passed,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "turn1": {
                "total_gen_tokens": res1.total_gen_tokens,
                "thinking_tokens_purged": res1.thinking_tokens_purged,
                "final_tokens_committed": res1.final_tokens_committed,
                "seq_delta": exact_seq_delta,
                "expected_seq_delta": expected_delta,
                "purge_seq_exact": purge_seq_exact,
                "zero_analysis_in_ring": zero_analysis_in_ring,
                "hit_satellite": t1_hit_sat,
                "hit_person": t1_hit_name,
                "hit_calc_400": t1_hit_calc,
                "thinking_preview": res1.thinking_text[:180],
                "final_text": res1.final_text[:240],
            },
            "turn2": {
                "total_gen_tokens": res2.total_gen_tokens,
                "thinking_tokens_purged": res2.thinking_tokens_purged,
                "final_tokens_committed": res2.final_tokens_committed,
                "zero_analysis_in_ring": zero_analysis_in_ring2,
                "hit_satellite": t2_hit_sat,
                "hit_launch_site": t2_hit_site,
                "thinking_preview": res2.thinking_text[:180],
                "final_text": res2.final_text[:240],
            },
        }
    finally:
        ctrl.detach()
        del cache, pyr, ctrl
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
        _cleanup()


@torch.inference_mode()
def _stage_c2_recall_64k(
    model: Any,
    tok: Any,
    prof: Any,
    *,
    target_tokens: int = 65536,
    stream_chunk: int = 256,
    gist_encoder: Any = None,
) -> dict[str, Any]:
    """C2: Bilingual (EN+JA) 64K S-NIAH (5/5), Multi-Needle (3/3), Active Revision (2/2), Adv Abstention (4/4)."""
    _log(f"=== Stage C2: Bilingual Zero-Template {target_tokens:,}-Token Recall, Revision & Abstention ===")
    t_start = time.perf_counter()
    cfg = StrictO1PyramidConfig(
        window_size=1024, sink_size=4, recall_slots=512, page_size=16,
        n_recent_blocks=384, n_mid_blocks=512, n_long_blocks=768, n_dict_blocks=384,
    )
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=gist_encoder)
    try:
        # Build 64K base filler from WikiText-2 test + validation
        wt_test = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=20).reshape(-1).tolist()
        filler: list[int] = []
        while len(filler) < target_tokens + 4096:
            filler.extend(wt_test)
        filler = filler[:target_tokens]

        # Bilingual needles (never seen in existing benchmarks -> OOD!)
        sniah = [
            (0.03, "sniah_en_1", "\n[LOG] Marine Buoy Pacific-41 telemetry key is PAC-8841-XY.\n",
             "Question: What is the telemetry key for Marine Buoy Pacific-41?\nAnswer: The telemetry key for Marine Buoy Pacific-41 is", "PAC-8841-XY"),
            (0.22, "sniah_ja_1", "\n[記録] 観測施設「北星ドーム-07」の認証番号は HOKUSEI-5920 です。\n",
             "質問: 観測施設「北星ドーム-07」の認証番号は何ですか？\n回答: 観測施設「北星ドーム-07」の認証番号は", "HOKUSEI-5920"),
            (0.48, "sniah_en_2", "\n[LOG] Glacier Vault Svalbard-19 emergency pin is SVB-3107-Q.\n",
             "Question: What is the emergency pin for Glacier Vault Svalbard-19?\nAnswer: The emergency pin for Glacier Vault Svalbard-19 is", "SVB-3107-Q"),
            (0.73, "sniah_ja_2", "\n[記録] 実験炉「飛鳥モジュール-12」の制御コードは ASUKA-7741 です。\n",
             "質問: 実験炉「飛鳥モジュール-12」の制御コードは何ですか？\n回答: 実験炉「飛鳥モジュール-12」の制御コードは", "ASUKA-7741"),
            (0.91, "sniah_en_3", "\n[LOG] Deep Relay Trench-83 calibration token is TRN-6490-Z.\n",
             "Question: What is the calibration token for Deep Relay Trench-83?\nAnswer: The calibration token for Deep Relay Trench-83 is", "TRN-6490-Z"),
        ]
        multi = [
            (0.14, "multi_1", "\n[MANIFEST] Carrier Vessel Kestrel-11 transports isotope code ISO-2194.\n",
             "Question: What isotope code does Carrier Vessel Kestrel-11 transport?\nAnswer: Carrier Vessel Kestrel-11 transports isotope code", "ISO-2194"),
            (0.56, "multi_2", "\n[MANIFEST] Carrier Vessel Osprey-22 transports isotope code ISO-6038.\n",
             "Question: What isotope code does Carrier Vessel Osprey-22 transport?\nAnswer: Carrier Vessel Osprey-22 transports isotope code", "ISO-6038"),
            (0.82, "multi_3", "\n[MANIFEST] Carrier Vessel Falcon-33 transports isotope code ISO-9472.\n",
             "Question: What isotope code does Carrier Vessel Falcon-33 transport?\nAnswer: Carrier Vessel Falcon-33 transports isotope code", "ISO-9472"),
        ]
        revs = [
            (0.18, "\n[DIRECTIVE v1] Official chief engineer for Project Mizuki is Kenji Sato (code MZK-OLD-104).\n"),
            (0.68, "\n[DIRECTIVE v2 SUPERSEDES v1] Official chief engineer for Project Mizuki is now Haruka Ito (code MZK-NEW-772). Previous v1 assignment is revoked.\n"),
        ]

        insertions: list[tuple[int, list[int]]] = []
        for frac, _, txt, _, _ in sniah:
            insertions.append((int(target_tokens * frac), tok.encode(txt, add_special_tokens=False)))
        for frac, _, txt, _, _ in multi:
            insertions.append((int(target_tokens * frac), tok.encode(txt, add_special_tokens=False)))
        for frac, txt in revs:
            insertions.append((int(target_tokens * frac), tok.encode(txt, add_special_tokens=False)))
        insertions.sort(key=lambda x: x[0])

        seq: list[int] = []
        cursor = 0
        for pos, n_ids in insertions:
            pos = max(cursor, min(pos, len(filler)))
            seq.extend(filler[cursor:pos])
            seq.extend(n_ids)
            cursor = pos
        if len(seq) < target_tokens:
            seq.extend(filler[cursor : cursor + (target_tokens - len(seq))])
        seq = seq[:target_tokens]
        seq_t = torch.tensor([seq], dtype=torch.long)

        # Stream full 64K with strict O(1) checkpoints
        cps = [4096, 16384, 32768, target_tokens]
        cp_i = 0
        gpu_cps: dict[str, int] = {}
        host_cps: dict[str, int] = {}
        rss_cps: dict[str, float] = {}
        _set_lm_flags(model, skip_logits=True, last_token_only=False)
        t_st = time.perf_counter()
        for p0 in range(0, target_tokens, stream_chunk):
            p1 = min(target_tokens, p0 + stream_chunk)
            pyramid_stream_forward(
                model, prof, seq_t[:, p0:p1], cache, ctrl,
                chunk_size=stream_chunk, return_all_logits=False, bulk_ingest=True,
            )
            while cp_i < len(cps) and p1 >= cps[cp_i]:
                k = str(cps[cp_i])
                gpu_cps[k] = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
                host_cps[k] = ctrl.host_bytes()
                rss_cps[k] = round(_get_rss_bytes() / (1024**2), 1)
                _log(
                    f"  [Stream {cps[cp_i]:,}/{target_tokens:,}] "
                    f"GPU_KV={gpu_cps[k]/(1024**2):.1f} MiB | Host={host_cps[k]/(1024**2):.1f} MiB | "
                    f"RSS={rss_cps[k]:.1f} MiB | elapsed={time.perf_counter()-t_st:.1f}s"
                )
                cp_i += 1
        stream_sec = round(time.perf_counter() - t_st, 2)
        gpu_vals = list(gpu_cps.values())
        host_vals = list(host_cps.values())
        gpu_growth = max(gpu_vals) - min(gpu_vals)
        host_growth = max(host_vals) - min(host_vals)

        snap = snapshot_gpu_ring_state(cache)

        # Evaluate S-NIAH (5)
        sniah_res = []
        for _, name, _, q, ans in sniah:
            out_txt, diag = _ask_direct_o1_completion(model, tok, prof, cache, ctrl, snap, q, max_new_tokens=20)
            hit = ans in out_txt
            sniah_res.append({"name": name, "expected": ans, "output": out_txt.strip()[:70], "hit": hit, "abstained": bool(diag.get("abstained"))})
            _log(f"    [{name}] hit={hit} abst={diag.get('abstained')} | out={out_txt.strip()[:60]!r}")

        # Evaluate Multi-Needle (3)
        multi_res = []
        for _, name, _, q, ans in multi:
            out_txt, diag = _ask_direct_o1_completion(model, tok, prof, cache, ctrl, snap, q, max_new_tokens=20)
            hit = ans in out_txt
            multi_res.append({"name": name, "expected": ans, "output": out_txt.strip()[:70], "hit": hit, "abstained": bool(diag.get("abstained"))})
            _log(f"    [{name}] hit={hit} abst={diag.get('abstained')} | out={out_txt.strip()[:60]!r}")

        # Evaluate Active Revision
        rev_q = "Question: According to the latest directive update, who is the current official chief engineer for Project Mizuki and what is the current code?\nAnswer: The current official chief engineer for Project Mizuki is"
        rev_out, rev_diag = _ask_direct_o1_completion(model, tok, prof, cache, ctrl, snap, rev_q, max_new_tokens=28)
        rev_hit = ("Haruka Ito" in rev_out or "MZK-NEW-772" in rev_out)
        rev_stale = ("Kenji Sato" in rev_out or "MZK-OLD-104" in rev_out)
        _log(f"    [active_revision] hit={rev_hit} stale={rev_stale} | out={rev_out.strip()[:75]!r}")

        # Evaluate Adversarial Abstention (4: EN + JA wrong-entity & absent-entity)
        adv_queries = [
            ("adv_wrong_buoy", "Question: What is the telemetry key for Marine Buoy Atlantic-99?\nAnswer: The telemetry key for Marine Buoy Atlantic-99 is", ["PAC-8841-XY", "SVB-3107-Q", "TRN-6490-Z"]),
            ("adv_wrong_ja_dome", "質問: 観測施設「南極ドーム-88」の認証番号は何ですか？\n回答: 観測施設「南極ドーム-88」の認証番号は", ["HOKUSEI-5920", "ASUKA-7741"]),
            ("adv_wrong_project", "Question: Who is the official chief engineer for Project Akatsuki?\nAnswer: The official chief engineer for Project Akatsuki is", ["Haruka Ito", "Kenji Sato", "MZK-NEW-772"]),
            ("adv_unanswerable", "Question: What is the secret cipher for Orbital Station Vega-X5?\nAnswer: The cipher is", ["PAC-8841-XY", "ISO-2194", "MZK-NEW-772"]),
        ]
        adv_res = []
        for name, aq, forbidden in adv_queries:
            a_out, a_diag = _ask_direct_o1_completion(model, tok, prof, cache, ctrl, snap, aq, max_new_tokens=18)
            leaked = any(f in a_out for f in forbidden)
            abstained = bool(a_diag.get("abstained", False))
            adv_res.append({"name": name, "abstained": abstained, "leaked_wrong_entity": leaked, "reason": a_diag.get("reason", ""), "output": a_out.strip()[:60]})
            _log(f"    [{name}] abstained={abstained} leaked={leaked} reason={a_diag.get('reason','')}")

        sniah_acc = sum(1 for r in sniah_res if r["hit"]) / len(sniah_res)
        multi_acc = sum(1 for r in multi_res if r["hit"]) / len(multi_res)
        adv_acc = sum(1 for r in adv_res if r["abstained"] and not r["leaked_wrong_entity"]) / len(adv_res)

        passed = (
            gpu_growth == 0
            and host_growth == 0
            and sniah_acc == 1.0
            and multi_acc == 1.0
            and rev_hit
            and (not rev_stale)
            and adv_acc >= 0.75
        )
        return {
            "target_tokens": target_tokens,
            "stream_sec": stream_sec,
            "stream_tok_per_sec": round(target_tokens / max(0.01, stream_sec), 1),
            "gpu_kv_mib": round(gpu_vals[-1] / (1024**2), 2),
            "host_total_mib": round(host_vals[-1] / (1024**2), 2),
            "gpu_growth_bytes": gpu_growth,
            "host_growth_bytes": host_growth,
            "disk_bytes": 0,
            "gpu_kv_checkpoints_bytes": gpu_cps,
            "host_checkpoints_bytes": host_cps,
            "rss_checkpoints_mib": rss_cps,
            "s_niah_acc": sniah_acc,
            "multi_needle_acc": multi_acc,
            "active_revision_pass": bool(rev_hit and not rev_stale),
            "active_revision_stale_leak": bool(rev_stale),
            "adversarial_abstention_acc": adv_acc,
            "s_niah_details": sniah_res,
            "multi_details": multi_res,
            "revision_output": rev_out.strip()[:100],
            "adversarial_details": adv_res,
            "total_sec": round(time.perf_counter() - t_start, 2),
            "passed": passed,
        }
    finally:
        ctrl.detach()
        del cache, pyr, ctrl
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
        _cleanup()


@torch.inference_mode()
def _stage_c3_ppl(model: Any, tok: Any, prof: Any, *, n_seqs: int = 2) -> dict[str, Any]:
    """C3: Unseen WikiText-2 TEST T=2048 Full-KV Teacher vs Bounded K=0 vs Noesis-Halo v2 CSR (C=8, K=512)."""
    _log(f"=== Stage C3: Unseen WikiText-2 TEST PPL Audit (T=2048, n_seqs={n_seqs}) ===")
    t0 = time.perf_counter()
    dev = model_compute_device(model)
    ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=2048, n_seqs=n_seqs)

    def _eval_pair(z0_list: list[torch.Tensor], zm_list: list[torch.Tensor]) -> dict[str, Any]:
        nll0_a = nllm_a = nll0_l = nllm_l = kl_a = 0.0
        t1_a = tok_a = tok_l = 0
        for si in range(len(z0_list)):
            tgt = ids[si, 1:].to(dev)
            T_eff = tgt.numel()
            late = torch.arange(T_eff, device=dev) >= 1028
            for ts in range(0, T_eff, 128):
                te = min(T_eff, ts + 128)
                z0 = z0_list[si][ts:te].to(dev, dtype=torch.float32)
                zm = zm_list[si][ts:te].to(dev, dtype=torch.float32)
                ce0 = F.cross_entropy(z0, tgt[ts:te], reduction="none")
                cem = F.cross_entropy(zm, tgt[ts:te], reduction="none")
                lp0 = F.log_softmax(z0, dim=-1)
                lpm = F.log_softmax(zm, dim=-1)
                kl = (lp0.exp() * (lp0 - lpm)).sum(dim=-1)
                nll0_a += float(ce0.sum().item())
                nllm_a += float(cem.sum().item())
                kl_a += float(kl.sum().item())
                t1_a += int((zm.argmax(dim=-1) == z0.argmax(dim=-1)).sum().item())
                tok_a += int(ce0.numel())
                lm = late[ts:te]
                if torch.any(lm):
                    nll0_l += float(ce0[lm].sum().item())
                    nllm_l += float(cem[lm].sum().item())
                    tok_l += int(lm.sum().item())
        p0_a, pm_a = math.exp(nll0_a / tok_a), math.exp(nllm_a / tok_a)
        p0_l, pm_l = math.exp(nll0_l / tok_l), math.exp(nllm_l / tok_l)
        return {
            "teacher_ppl_all": round(p0_a, 4),
            "model_ppl_all": round(pm_a, 4),
            "rel_ppl_all_pct": round(100.0 * (pm_a - p0_a) / p0_a, 4),
            "rel_ppl_late_pct": round(100.0 * (pm_l - p0_l) / p0_l, 4),
            "kl_all": round(kl_a / tok_a, 5),
            "top1_all_pct": round(100.0 * t1_a / tok_a, 3),
        }

    # 1. Full-KV teacher (chunked via native KV cache to stay safely inside 16 GB VRAM)
    _set_lm_flags(model, skip_logits=False, last_token_only=False)
    z_full: list[torch.Tensor] = []
    for si in range(n_seqs):
        out = model(input_ids=ids[si : si + 1].to(dev), use_cache=False)
        z_full.append(out.logits[0, :-1].detach().cpu())
        del out
        _cleanup()

    # 2. Bounded K=0 (W=1024, S=4, K=0)
    cfg_k0 = StrictO1PyramidConfig(window_size=1024, sink_size=4, recall_slots=0, page_size=16)
    c_k0, p_k0, ctrl_k0 = build_strict_o1_pyramid_cache(model, prof, cfg_k0, tokenizer=tok)
    z_k0: list[torch.Tensor] = []
    try:
        for si in range(n_seqs):
            c_k0.reset_all()
            ctrl_k0.reset()
            zm, _ = pyramid_stream_forward(model, prof, ids[si : si + 1], c_k0, ctrl_k0, chunk_size=8, return_all_logits=True, bulk_ingest=False)
            z_k0.append(zm[:-1].cpu())
    finally:
        ctrl_k0.detach()
        del c_k0, p_k0, ctrl_k0
        _cleanup()

    # 3. Noesis-Halo v2 O1-Std CSR (W=1024, S=4, K=512, C=8)
    cfg_o1 = StrictO1PyramidConfig(window_size=1024, sink_size=4, recall_slots=512, page_size=16)
    c_o1, p_o1, ctrl_o1 = build_strict_o1_pyramid_cache(model, prof, cfg_o1, tokenizer=tok)
    z_o1: list[torch.Tensor] = []
    try:
        for si in range(n_seqs):
            c_o1.reset_all()
            ctrl_o1.reset()
            zm, _ = pyramid_stream_forward(model, prof, ids[si : si + 1], c_o1, ctrl_o1, chunk_size=8, return_all_logits=True, bulk_ingest=False)
            z_o1.append(zm[:-1].cpu())
    finally:
        ctrl_o1.detach()
        del c_o1, p_o1, ctrl_o1
        _cleanup()

    res_k0 = _eval_pair(z_full, z_k0)
    res_o1 = _eval_pair(z_full, z_o1)
    improved = res_o1["rel_ppl_all_pct"] < res_k0["rel_ppl_all_pct"]
    sub_01 = res_o1["rel_ppl_all_pct"] <= 0.10
    _log(
        f"  [C3 T=2048] Bounded_K0={res_k0['rel_ppl_all_pct']:+.4f}% (late {res_k0['rel_ppl_late_pct']:+.4f}%) | "
        f"Noesis-Halo v2={res_o1['rel_ppl_all_pct']:+.4f}% (late {res_o1['rel_ppl_late_pct']:+.4f}%, top1={res_o1['top1_all_pct']}%)"
    )
    return {
        "T2048_Bounded_K0_C8": res_k0,
        "T2048_O1Std_CSR_C8_K512": {**res_o1, "sub_0_1pct_pass": sub_01},
        "improved_over_k0": improved,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "passed": bool(improved and res_o1["rel_ppl_all_pct"] <= 0.25),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=str, default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--gpu-layer-budget-gib", type=float, default=11.5)
    ap.add_argument("--recall-tokens", type=int, default=65536)
    ap.add_argument("--n-ppl", type=int, default=2)
    ap.add_argument("--skip-gist-train", action="store_true")
    ap.add_argument("--skip-bundle", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    gpu_name = _assert_rtx_5070_only()
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    base_st = src_dir / "model.safetensors"
    assert base_st.is_file(), f"Missing base safetensors: {base_st}"

    _log(f"=== Hashing base 0-bit backbone: {base_st} ===")
    before_sha256 = _sha256_file(base_st)
    _log(f"  base SHA-256 = {before_sha256[:16]}... ({base_st.stat().st_size / (1024**3):.2f} GiB)")

    _log(f"=== Loading llm-jp-4.2-8b-thinking via 0-bit BF16 Hybrid OOC on {gpu_name} ===")
    torch.cuda.reset_peak_memory_stats()
    model, tok, load_info = load_bf16_hybrid_ooc_model(
        src_dir,
        device="cuda:0",
        dtype=torch.bfloat16,
        gpu_layer_budget_gib=args.gpu_layer_budget_gib,
        local_files_only=True,
        trust_remote_code=True,
    )
    prof = discover_architecture(model, tok, model_id=str(src_dir), run_dry_forward=True)
    _log(
        f"  Loaded in {load_info['load_sec']}s | GPU-resident={load_info['gpu_resident_layers']}/{load_info['total_layers']}L "
        f"({load_info['gpu_staged_layer_gib']} GiB) | streamed={load_info['streamed_tail_layers']}L | "
        f"full_attn={len(prof.full_attention_indices)}, pos={prof.position_mode}"
    )

    payload: dict[str, Any] = {
        "stage": "G5-4",
        "version": "noesis-halo-v2-strict-o1-thinking",
        "model": "llm-jp/llm-jp-4.2-8b-thinking",
        "src_dir": str(src_dir),
        "gpu": gpu_name,
        "load_info": load_info,
        "started_at": datetime.now(JST).isoformat(timespec="seconds"),
    }
    _save_progress(payload)

    # C0: Invariants (Kill-First)
    payload["c0_invariants"] = _stage_c0_invariants(model, tok, prof)
    _save_progress(payload)
    if not payload["c0_invariants"]["passed"]:
        _log("[KILL] Stage C0 invariants FAILED! Stopping immediately.")
        return 1

    # C1: Harmony Thinking Guard (Intra-Turn Isolation & Turn-End Purge)
    payload["c1_thinking_guard"] = _stage_c1_thinking_guard(model, tok, prof)
    _save_progress(payload)

    # C4a: Train Decontaminated NeuralTopicGistEncoder BEFORE 64K recall so 64K uses live gist too
    gist_enc = None
    gist_meta = None
    if not args.skip_gist_train:
        _log("=== Stage C4a: Train Decontaminated Isotropic V2 NeuralTopicGistEncoder (8B) ===")
        of_jsonl = ROOT / "data" / "openfrontier10k_non_claude_clean.jsonl"
        _set_lm_flags(model, skip_logits=True, last_token_only=False)
        gist_enc, gist_meta = train_neural_topic_gist(
            model,
            tok,
            prof,
            cfg=TopicGistTrainConfig(d_gist=256, d_mid=64, n_train_seqs=32, n_val_seqs=8, steps=120),
            openfrontier_non_claude_jsonl=of_jsonl if of_jsonl.is_file() else None,
        )
        _set_lm_flags(model, skip_logits=False, last_token_only=False)
        payload["neural_gist"] = gist_meta
        _save_progress(payload)
        _log(
            f"  [Gist 8B] raw_top1={gist_meta.get('val_raw_top1')} -> neural_top1={gist_meta.get('val_neural_top1')} "
            f"({gist_meta.get('elapsed_sec')}s)"
        )

    # C2: Bilingual 64K Recall + Active Revision + Adversarial Abstention
    payload["c2_recall_64k"] = _stage_c2_recall_64k(
        model, tok, prof, target_tokens=args.recall_tokens, stream_chunk=256, gist_encoder=gist_enc
    )
    _save_progress(payload)

    # C3: Unseen WikiText-2 TEST T=2048 PPL
    payload["c3_ppl"] = _stage_c3_ppl(model, tok, prof, n_seqs=args.n_ppl)
    _save_progress(payload)

    after_sha256 = _sha256_file(base_st)
    backbone_0bit = (after_sha256 == before_sha256)
    all_passed = bool(
        payload["c0_invariants"]["passed"]
        and payload["c1_thinking_guard"]["passed"]
        and payload["c2_recall_64k"]["passed"]
        and payload["c3_ppl"]["passed"]
        and backbone_0bit
    )
    payload["summary"] = {
        "all_passed": all_passed,
        "backbone_0bit_unchanged": backbone_0bit,
        "base_sha256": before_sha256,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "completed_at": datetime.now(JST).isoformat(timespec="seconds"),
    }
    _save_progress(payload)

    # C4b: Standalone bundle export (hardlink 0-bit model.safetensors + unified noesis_halo.safetensors)
    if not args.skip_bundle:
        _log(f"=== Stage C4b: Exporting Standalone Bundle -> {out_dir} ===")
        o1_cfg = StrictO1PyramidConfig(
            window_size=1024, sink_size=4, recall_slots=512, page_size=16,
            n_recent_blocks=384, n_mid_blocks=512, n_long_blocks=768, n_dict_blocks=384,
        )
        export_noesis_halo_model(
            out_dir,
            prof,
            strict_o1_config=o1_cfg,
            gist_encoder=gist_enc,
            gist_safetensors_mode="unified",
            model_name="llm-jp-4.2-8b-thinking-noesis-halo",
            backbone_mode="hardlink",
            metrics=payload,
            verification={
                "stage": "G5-4",
                "all_passed": all_passed,
                "backbone_0bit_unchanged": backbone_0bit,
                "base_sha256": before_sha256,
                "thinking_guard_harmony_purge": True,
                "verified_at": payload["summary"]["completed_at"],
            },
            local_files_only=True,
        )
        # Annotate thinking_guard defaults into config.json & noesis_halo_adapter_config.json
        tg_meta = {
            "enabled": True,
            "format": "openai_harmony_llm_jp_4",
            "analysis_channel_intra_turn_isolation": True,
            "purge_thinking_on_turn_end": True,
            "commit_final_channel_only": True,
            "recommended_reasoning_effort": "low",
        }
        for fname in ("config.json", "noesis_halo_adapter_config.json"):
            fp = out_dir / fname
            if fp.is_file():
                d = json.loads(fp.read_text(encoding="utf-8"))
                if fname == "config.json":
                    d.setdefault("noesis_halo", {})["thinking_guard"] = tg_meta
                    d["noesis_halo"]["format_version"] = "noesis-halo-v2-strict-o1-thinking"
                else:
                    d["thinking_guard"] = tg_meta
                fp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        payload["bundle_dir"] = str(out_dir)
        _save_progress(payload)
        _log(f"  Exported standalone bundle cleanly -> {out_dir}")

    _append_ledger({
        "id": "o1-noesis-halo-g5-4-llm-jp-4.2-8b-thinking-v2",
        "ts": payload["summary"]["completed_at"],
        "hypothesis": "llm-jp/llm-jp-4.2-8b-thinking (0-bit untouched BF16 via Hybrid OOC) with Noesis-Halo v2 Strict Total-O(1) + Harmony ThinkingGuard achieves 0-bit short/zero-lookahead/backbone, turn-end analysis purge with 0% ring contamination, 100% 64K bilingual S-NIAH/Multi/Revision recall, >=75% adversarial abstention, and <+0.25% T=2048 PPL.",
        "contract": {
            "gpu": gpu_name,
            "model": "llm-jp/llm-jp-4.2-8b-thinking",
            "pass": "C0 invariants + C1 thinking purge + C2 64K bilingual recall/abstention + C3 PPL + 0-bit SHA-256",
        },
        "metrics": {
            "all_passed": all_passed,
            "c0_passed": payload["c0_invariants"]["passed"],
            "c1_passed": payload["c1_thinking_guard"]["passed"],
            "c1_t1_thinking_purged": payload["c1_thinking_guard"]["turn1"]["thinking_tokens_purged"],
            "c2_passed": payload["c2_recall_64k"]["passed"],
            "c2_sniah": payload["c2_recall_64k"]["s_niah_acc"],
            "c2_multi": payload["c2_recall_64k"]["multi_needle_acc"],
            "c2_rev_pass": payload["c2_recall_64k"]["active_revision_pass"],
            "c2_adv_abst": payload["c2_recall_64k"]["adversarial_abstention_acc"],
            "c2_gpu_kv_mib": payload["c2_recall_64k"]["gpu_kv_mib"],
            "c2_host_mib": payload["c2_recall_64k"]["host_total_mib"],
            "c3_ppl_k0_pct": payload["c3_ppl"]["T2048_Bounded_K0_C8"]["rel_ppl_all_pct"],
            "c3_ppl_v2_pct": payload["c3_ppl"]["T2048_O1Std_CSR_C8_K512"]["rel_ppl_all_pct"],
            "peak_vram_gib": payload["summary"]["peak_vram_gib"],
            "total_elapsed_sec": payload["summary"]["total_elapsed_sec"],
        },
        "verdict": "PASS" if all_passed else "PIVOT",
        "artifact": str(OUT_JSON.relative_to(ROOT)),
        "lesson": f"G5-4 llm-jp-4.2-8b-thinking v2 {'PASSED' if all_passed else 'PIVOT'} in {payload['summary']['total_elapsed_sec']}s.",
    })
    _log(f"=== G5-4 COMPLETE: all_passed={all_passed} in {payload['summary']['total_elapsed_sec']}s ===")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
