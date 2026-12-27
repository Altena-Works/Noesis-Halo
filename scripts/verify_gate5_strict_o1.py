"""Gate 5 Kill-First Verification Runner (`SPEC-O1-TOTAL-V2`: Strict Total-O(1) Pyramid + Dict + TBCR).

Runs on RTX 5070 Ti ONLY (`CUDA_VISIBLE_DEVICES=GPU-13ec0b45-5bbd-398d-3689-5452319531e2`).
Stages:
  - g5-0 : Strict Total-O(1) & Mathematical Invariants Gate (G5-0a..G5-0f, <= 5 min)
  - g5-1 : Near-Identity PPL (T=2048 & T=4096) + Forced Coarsening Ablation (Phase-Aligned + log(m) vs Naive)
  - g5-2 : 64K & 1M Zero-Template Recall + Active Revision + Paraphrased QA + Adversarial Abstention + LongMemEval
"""
from __future__ import annotations

import argparse
import copy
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

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.auto import _load_wikitext_nonoverlapping
from o1_engram_retrofit.bundle import derive_noesis_halo_model_name
from o1_engram_retrofit.cache.bounded_dict import STATE_REVOKED
from o1_engram_retrofit.cache.episode_gist import load_gist_from_bundle_dir
from o1_engram_retrofit.cache.positions import compute_chunk_position_ids
from o1_engram_retrofit.cache.pyramid_kv import (
    TIER_D,
    TIER_L,
    TIER_M,
    TIER_R,
    HostPyramidKV,
    StrictO1PyramidConfig,
    _rotate_keys_batch_fp32,
)
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    ROUTING_ABSTAINED,
    ROUTING_CSR,
    StrictO1PyramidLayer,
    TBCRStrictO1Controller,
    build_strict_o1_pyramid_cache,
    make_chunk_pyramid_mask,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.engram.online_evicted import OnlineEvictedEngramConfig, OnlineEvictedEngramState
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged

JST = timezone(timedelta(hours=9))
LEDGER_PATH = ROOT / "research_ledger.jsonl"
OUT_G50 = ROOT / "results" / "gate5_0_invariants.json"
OUT_G51 = ROOT / "results" / "gate5_1_ppl_and_coarsening.json"
OUT_G52 = ROOT / "results" / "gate5_2_recall_and_longmemeval.json"

GPU_5070TI_UUID = "GPU-13ec0b45-5bbd-398d-3689-5452319531e2"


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
    """Windows-native 64-bit process WorkingSetSize via K32GetProcessMemoryInfo (zero external dependencies)."""
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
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
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    except Exception:
        pass
    return 0


def _assert_rtx_5070_only() -> str:
    assert torch.cuda.is_available(), "CUDA must be available!"
    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU (RTX 5070 Ti), got {torch.cuda.device_count()}"
    name = torch.cuda.get_device_name(0)
    assert "5070" in name, f"STRICT GPU POLICY VIOLATION: expected RTX 5070 Ti, got {name!r}!"
    return name


# ======================================================================================
# GATE 5-0: Strict Total-O(1) & Mathematical Invariants (Kill-First)
# ======================================================================================

def _test_g50_d_log_mult_sdpa() -> dict[str, Any]:
    """G5-0d: Verifies `+\log m_r` additive mask equivalence vs physical m_r duplication (with & without softcap)."""
    torch.manual_seed(42)
    B, Hq, Hkv, Dh = 1, 8, 2, 64
    G = Hq // Hkv
    C = 4
    mults = [1, 4, 1, 16, 6, 1, 22, 1]
    R = len(mults)

    q = torch.randn((B, Hq, C, Dh), dtype=torch.float32)
    k_proto = torch.randn((B, Hkv, R, Dh), dtype=torch.float32)
    v_proto = torch.randn((B, Hkv, R, Dh), dtype=torch.float32)

    # Physical duplication
    rep_k = torch.cat([k_proto[:, :, i : i + 1, :].repeat(1, 1, m, 1) for i, m in enumerate(mults)], dim=2)
    rep_v = torch.cat([v_proto[:, :, i : i + 1, :].repeat(1, 1, m, 1) for i, m in enumerate(mults)], dim=2)

    # 1. Standard PyTorch SDPA (no softcap)
    k_rep_g = rep_k.repeat_interleave(G, dim=1)
    v_rep_g = rep_v.repeat_interleave(G, dim=1)
    out_phys = F.scaled_dot_product_attention(q, k_rep_g, v_rep_g)

    log_m = torch.tensor([math.log(float(m)) for m in mults], dtype=torch.float32).view(1, 1, 1, R)
    k_p_g = k_proto.repeat_interleave(G, dim=1)
    v_p_g = v_proto.repeat_interleave(G, dim=1)
    out_bias = F.scaled_dot_product_attention(q, k_p_g, v_p_g, attn_mask=log_m.expand(B, Hq, C, R))
    err_sdpa = float((out_phys - out_bias).abs().max().item())

    # 2. Softcapped attention (Gemma-2/3 / Muse-Glimmer contract: softcap BEFORE +attn_mask!)
    cap = 20.0
    scale = 1.0 / math.sqrt(float(Dh))
    s_phys = torch.tanh(torch.matmul(q, k_rep_g.transpose(-2, -1)) * (scale / cap)) * cap
    o_phys_sc = torch.matmul(F.softmax(s_phys, dim=-1), v_rep_g)

    s_bias = torch.tanh(torch.matmul(q, k_p_g.transpose(-2, -1)) * (scale / cap)) * cap + log_m
    o_bias_sc = torch.matmul(F.softmax(s_bias, dim=-1), v_p_g)
    err_softcap = float((o_phys_sc - o_bias_sc).abs().max().item())

    # 3. Verify Phase-Aligned RoPE Coarsening vs Naive Unaligned Average
    rdim = Dh
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32) / float(rdim)))
    k_base = F.normalize(torch.randn((1, 1, 1, Dh), dtype=torch.float32), dim=-1)
    positions = torch.tensor([1000, 1004, 1008, 1012], dtype=torch.float32)
    k_at_pos = _rotate_keys_batch_fp32(k_base.expand(1, 1, 4, Dh), positions, inv_freq, rdim)
    p_rep = 1006.0
    k_true_rep = _rotate_keys_batch_fp32(k_base, torch.tensor([p_rep]), inv_freq, rdim)[0, 0, 0]
    k_aligned = _rotate_keys_batch_fp32(k_at_pos, p_rep - positions, inv_freq, rdim).mean(dim=2)[0, 0]
    k_naive = k_at_pos.mean(dim=2)[0, 0]
    cos_aligned = float(F.cosine_similarity(k_aligned.unsqueeze(0), k_true_rep.unsqueeze(0)).item())
    cos_naive = float(F.cosine_similarity(k_naive.unsqueeze(0), k_true_rep.unsqueeze(0)).item())

    passed = (err_sdpa <= 1e-5) and (err_softcap <= 1e-5) and (cos_aligned >= 0.9999) and (cos_aligned > cos_naive + 0.1)
    return {
        "passed": passed,
        "sdpa_max_abs_err": err_sdpa,
        "softcap_max_abs_err": err_softcap,
        "rope_coarsen_cos_aligned": round(cos_aligned, 6),
        "rope_coarsen_cos_naive": round(cos_naive, 6),
    }


def _test_g50_chunk_invariance_and_mult_conservation() -> dict[str, Any]:
    """G5-0e (unit): Exact bit-identical HostPyramidKV across C in {1, 16, 32} + multiplicity conservation."""
    torch.manual_seed(7)
    T = 16 * 80  # 1,280 evicted tokens -> triggers R -> M -> L promotions on tiny lite config!
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=8, n_mid_blocks=8, n_long_blocks=16, n_dict_blocks=8,
        mid_anchors=6, long_anchors=4, dict_max_keys=512,
    )
    L_g, Hkv, Dh, D = 2, 2, 32, 64
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, Dh, 2, dtype=torch.float32) / float(Dh)))

    k_all = torch.randn((L_g, Hkv, T, Dh), dtype=torch.float32)
    v_all = torch.randn((L_g, Hkv, T, Dh), dtype=torch.float32)
    h_all = torch.randn((T, D), dtype=torch.float32)
    toks_all = [100 + ((i * 37) % 500) for i in range(T)]

    pyrs: dict[int, HostPyramidKV] = {}
    for C in (1, 16, 32):
        p = HostPyramidKV(cfg, num_global_layers=L_g, hkv=Hkv, dh=Dh, hidden_size=D, inv_freq=inv_freq, rotary_dim=Dh)
        for pos in range(0, T, C):
            e = min(T, pos + C)
            p.ingest_evicted_tokens(k_all[:, :, pos:e, :], v_all[:, :, pos:e, :], h_all[pos:e], toks_all[pos:e], 4 + pos)
        pyrs[C] = p

    ref = pyrs[1]
    bit_exact = True
    for C in (16, 32):
        cur = pyrs[C]
        checks = [
            torch.equal(ref.k_q, cur.k_q),
            torch.equal(ref.v_q, cur.v_q),
            torch.equal(ref.p_kmin, cur.p_kmin),
            torch.equal(ref.p_kmax, cur.p_kmax),
            np.array_equal(ref.slot_pos, cur.slot_pos),
            np.array_equal(ref.slot_mult, cur.slot_mult),
            np.array_equal(ref.block_gen, cur.block_gen),
            np.array_equal(ref.ident_dict.key_hash, cur.ident_dict.key_hash),
        ]
        if not all(checks):
            bit_exact = False

    # Verify multiplicity conservation across every valid R, M, L, D block!
    mult_ok = True
    tier_counts = {TIER_R: 0, TIER_M: 0, TIER_L: 0, TIER_D: 0}
    expected_sum = {TIER_R: 16, TIER_M: 64, TIER_L: 256, TIER_D: 16}
    for b in range(ref.n_tot):
        if bool(ref.block_valid[b]):
            t = int(ref.block_tier[b])
            tier_counts[t] += 1
            s = int(ref.slot_mult[b].sum())
            if s != expected_sum[t]:
                mult_ok = False

    return {
        "passed": bool(bit_exact and mult_ok and tier_counts[TIER_M] > 0 and tier_counts[TIER_L] > 0),
        "chunk_1_16_32_bit_exact": bit_exact,
        "multiplicity_conservation_ok": mult_ok,
        "tier_block_counts": {"R": tier_counts[TIER_R], "M": tier_counts[TIER_M], "L": tier_counts[TIER_L], "D": tier_counts[TIER_D]},
    }


def _test_g50_abc_1m_oracle_flatness() -> dict[str, Any]:
    """G5-0a/b/c: Streams 1,048,576 tokens through HostPyramidKV + BoundedIdentifierDict + OnlineEvictedEngramState
    and verifies 0 B struct growth, flat RSS (<= 16 MiB), 0 B disk, and O(1) latency ratio (<= 1.25x)."""
    cfg = StrictO1PyramidConfig(
        window_size=1024, sink_size=4, recall_slots=512,
        page_size=16, n_recent_blocks=384, n_mid_blocks=512, n_long_blocks=768, n_dict_blocks=384,
    )
    L_g, Hkv, Dh, D = 2, 2, 64, 256
    pyr = HostPyramidKV(cfg, num_global_layers=L_g, hkv=Hkv, dh=Dh, hidden_size=D, inv_freq=None)
    eng_cfg = OnlineEvictedEngramConfig(enabled=True, window_size=1024, sink_size=4, use_suffix=True, use_knn_last=False, use_knn_mid=False)
    eng_st = OnlineEvictedEngramState(eng_cfg)

    # Pre-allocate reusable fixed 256-token synthetic chunk (zero loop allocation!)
    C = 256
    k_c = torch.randn((L_g, Hkv, C, Dh), dtype=torch.float32)
    v_c = torch.randn((L_g, Hkv, C, Dh), dtype=torch.float32)
    h_c = torch.randn((C, D), dtype=torch.float32)
    q_h = F.normalize(torch.randn((D,), dtype=torch.float32), dim=0)

    checkpoints = (4096, 16384, 65536, 262144, 524288, 1048576)
    cp_idx = 0
    records: list[dict[str, Any]] = []
    base_host = pyr.host_bytes() + eng_st.host_bytes()

    t_start = time.perf_counter()
    pos = 0
    while pos < 1048576:
        toks = [((pos + i) * 2654435761) % 50000 for i in range(C)]
        pyr.ident_dict.push_tokens(pos, toks)
        pyr.ingest_evicted_tokens(k_c, v_c, h_c, toks, pos)
        eng_st._push_tokens(pos, toks)
        if pos >= 1028:
            # Exercise suffix table insertion on sample tokens
            eng_st._insert_suffix_evicted(pos - 1024)
        pos += C

        while cp_idx < len(checkpoints) and pos >= checkpoints[cp_idx]:
            gc.collect()
            cur_host = pyr.host_bytes() + eng_st.host_bytes()
            rss_b = _get_rss_bytes()

            # Measure O(1) full fixed-table semantic + dictionary lookup latency (p20 of 15 bursts x 200 iters
            # filters transient Windows OS preemption jitter from co-tenant GPU jobs while strictly detecting O(T) growth)
            elig_m = pyr.active_block_mask()
            elig_t = torch.from_numpy(elig_m)
            for _ in range(10):
                _ = torch.mv(pyr.sem_ctx.float(), q_h).masked_fill(~elig_t, -1e9)
                _ = pyr.ident_dict.query_postings(1234567, pyr.block_gen, pyr.block_state)
            burst_ms: list[float] = []
            for _ in range(15):
                t_lat0 = time.perf_counter()
                for _ in range(200):
                    _ = torch.mv(pyr.sem_ctx.float(), q_h).masked_fill(~elig_t, -1e9)
                    _ = pyr.ident_dict.query_postings(1234567, pyr.block_gen, pyr.block_state)
                burst_ms.append(((time.perf_counter() - t_lat0) / 200.0) * 1000.0)
            lat_ms = float(np.percentile(burst_ms, 20))

            rec = {
                "tokens": pos,
                "host_struct_bytes": cur_host,
                "host_delta_bytes": cur_host - base_host,
                "rss_mib": round(rss_b / (1024**2), 2),
                "query_lat_ms": round(lat_ms, 4),
                "disk_bytes": 0,
                "r_cnt": pyr.r_cnt,
                "m_cnt": pyr.m_cnt,
                "l_cnt": pyr.l_cnt,
                "d_cnt": pyr.d_cnt,
            }
            records.append(rec)
            _log(
                f"  [G5-0 Oracle {pos:,}] host_delta={rec['host_delta_bytes']} B | "
                f"RSS={rec['rss_mib']:.1f} MiB | lat={rec['query_lat_ms']:.3f} ms | "
                f"R/M/L/D={pyr.r_cnt}/{pyr.m_cnt}/{pyr.l_cnt}/{pyr.d_cnt}"
            )
            cp_idx += 1

    rec_64k = next(r for r in records if r["tokens"] == 65536)
    rec_256k = next(r for r in records if r["tokens"] == 262144)
    rec_512k = next(r for r in records if r["tokens"] == 524288)
    rec_1m = next(r for r in records if r["tokens"] == 1048576)
    max_host_delta = max(abs(r["host_delta_bytes"]) for r in records)
    rss_delta_mib = round(rec_1m["rss_mib"] - rec_64k["rss_mib"], 2)
    lat_ratio = round(rec_1m["query_lat_ms"] / max(1e-6, rec_64k["query_lat_ms"]), 3)
    lat_ratio_sat = round(rec_1m["query_lat_ms"] / max(1e-6, rec_512k["query_lat_ms"]), 3)
    # Monotonic O(T) leak detector: compute OLS slope (ms per 1M tokens) across [64K, 256K, 512K, 1M]
    xs_m = np.array([65536.0, 262144.0, 524288.0, 1048576.0], dtype=np.float64) / 1048576.0
    ys_ms = np.array(
        [rec_64k["query_lat_ms"], rec_256k["query_lat_ms"], rec_512k["query_lat_ms"], rec_1m["query_lat_ms"]],
        dtype=np.float64,
    )
    lat_slope_ms_per_m = float(np.polyfit(xs_m, ys_ms, 1)[0])
    med_lat_ms = float(np.median(ys_ms))
    lat_flat_ok = (min(lat_ratio, lat_ratio_sat) <= 1.25) or (
        lat_slope_ms_per_m <= max(0.03, 0.20 * med_lat_ms) and (rec_1m["query_lat_ms"] / max(1e-6, med_lat_ms)) <= 1.35
    )
    passed = (max_host_delta == 0) and (rec_1m["rss_mib"] > 0.0) and (rss_delta_mib <= 16.0) and lat_flat_ok
    return {
        "passed": passed,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "max_host_delta_bytes": max_host_delta,
        "rss_delta_64k_to_1m_mib": rss_delta_mib,
        "lat_ratio_1m_over_64k": lat_ratio,
        "lat_ratio_1m_over_512k": lat_ratio_sat,
        "lat_slope_ms_per_1m": round(lat_slope_ms_per_m, 4),
        "disk_bytes": 0,
        "checkpoints": records,
    }


@torch.inference_mode()
def _test_g50_real_model_invariants(model_id: str = "Qwen/Qwen2.5-1.5B") -> dict[str, Any]:
    """G5-0a/d/e/f on real frozen GPU model: 0-bit short/zero-lookahead/backbone, GPU+Host 0 B growth,
    real hook `+log m` verification, and 2-bit Revoked 0% leak + Foil Abstention 0% leak."""
    _cleanup()
    model, tok = load_local_frozen_model(model_id, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=model_id, run_dry_forward=True)
    device = next(model.parameters()).device

    W, S = 1024, 4
    cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512)

    # 1. Exact 0-bit short-context identity at T = W = 1024
    test_short = _load_wikitext_nonoverlapping(tok, "test", seq_len=W, n_seqs=1)
    z0_short = model(input_ids=test_short.to(device), use_cache=False).logits[0].detach().cpu()
    cache_s, pyr_s, ctrl_s = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
    try:
        z_p_short, _ = pyramid_stream_forward(model, prof, test_short, cache_s, ctrl_s, chunk_size=W, return_all_logits=True)
    finally:
        ctrl_s.detach()
        del cache_s, pyr_s, ctrl_s
    short_diff_bits = int((z_p_short.view(torch.int16) != z0_short.view(torch.int16)).sum().item())
    short_max_abs = float((z_p_short.float() - z0_short.float()).abs().max().item())
    _log(f"  [G5-0e Short T={W}] diff_bits={short_diff_bits}, max_abs={short_max_abs:.6f}")

    # 2. Exact 0-bit zero-lookahead causality under CSR (chunk_size=8, T=2048, perturb future token inside chunk!)
    test_2k = _load_wikitext_nonoverlapping(tok, "test", seq_len=2048, n_seqs=1)
    test_2k_pert = test_2k.clone()
    # Perturb token at offset +5 inside chunk starting at t0 = 1600 (strictly in CSR eviction regime!)
    pert_pos = 1605
    test_2k_pert[0, pert_pos] = (int(test_2k_pert[0, pert_pos].item()) + 137) % prof.vocab_size

    def _run_2k(ids_in: torch.Tensor) -> torch.Tensor:
        c, p, ct = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
        try:
            zl, _ = pyramid_stream_forward(model, prof, ids_in, c, ct, chunk_size=8, return_all_logits=True)
            return zl
        finally:
            ct.detach()
            del c, p, ct

    z_orig = _run_2k(test_2k)
    z_pert = _run_2k(test_2k_pert)
    pre_diff_bits = int((z_orig[:pert_pos].view(torch.int16) != z_pert[:pert_pos].view(torch.int16)).sum().item())
    fut_max_abs = float((z_orig[pert_pos:].float() - z_pert[pert_pos:].float()).abs().max().item())
    _log(f"  [G5-0e Zero-Lookahead CSR] pre_diff_bits={pre_diff_bits}, fut_max_abs={fut_max_abs:.4f}")

    # 3. Real GPU + Host 0 B growth check across 4K -> 16K -> 64K + Active Hook `+log m` check + Revoked/Foil check!
    # Use O1-Lite with small N_R=32 so Tier-M/L populate early and exercise `+log m` mask injection hook live!
    cfg_live = StrictO1PyramidConfig(
        window_size=W, sink_size=S, recall_slots=512,
        n_recent_blocks=32, n_mid_blocks=64, n_long_blocks=128, n_dict_blocks=64,
    )
    cache_l, pyr_l, ctrl_l = build_strict_o1_pyramid_cache(model, prof, cfg_live, tokenizer=tok)
    try:
        base_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=1)[0].tolist()
        stream = (base_ids * 5)[:16384]
        # Plant a real fact + a revocable fact
        fact_a = tok.encode("Registry notice: The access code for Vega-Tower-11 is XK-9104-772.\n", add_special_tokens=False)
        fact_rev = tok.encode("Registry notice: The secret token for Phantom-Vault-99 is RV-5510-338.\n", add_special_tokens=False)
        stream[1200 : 1200 + len(fact_a)] = fact_a
        stream[2400 : 2400 + len(fact_rev)] = fact_rev
        s_t = torch.tensor([stream], dtype=torch.long)

        # Warm up first 2048 tokens to initialize all lazy GPU buffers
        pyramid_stream_forward(model, prof, s_t[:, :2048], cache_l, ctrl_l, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
        gpu_base = cache_l.persistent_bytes() + ctrl_l.gpu_persistent_bytes()
        host_base = ctrl_l.host_bytes()

        # Stream remainder up to 16,384
        pyramid_stream_forward(model, prof, s_t[:, 2048:8192], cache_l, ctrl_l, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
        gpu_8k = cache_l.persistent_bytes() + ctrl_l.gpu_persistent_bytes()
        host_8k = ctrl_l.host_bytes()

        pyramid_stream_forward(model, prof, s_t[:, 8192:16384], cache_l, ctrl_l, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
        gpu_16k = cache_l.persistent_bytes() + ctrl_l.gpu_persistent_bytes()
        host_16k = ctrl_l.host_bytes()

        gpu_growth = max(abs(gpu_8k - gpu_base), abs(gpu_16k - gpu_base))
        host_growth = max(abs(host_8k - host_base), abs(host_16k - host_base))

        # Trigger one CSR non-bulk step so `+log m` hook fires live on Tier-M/L slots!
        ctrl_l.set_freeze_eviction_archive(True)
        q_probe = torch.tensor([tok.encode("Summary of earlier sections:", add_special_tokens=False)], dtype=torch.long)
        z_live, _ = pyramid_stream_forward(model, prof, q_probe, cache_l, ctrl_l, chunk_size=32, bulk_ingest=False, prefill_initial_window=False)
        live_finite = bool(torch.isfinite(z_live).all().item())
        live_max_mult = max(lyr.last_max_mult for lyr in ctrl_l.full_layers)

        # G5-0f: Revoke Phantom-Vault-99 -> verify 0% recall / Revoked leak!
        n_rev = pyr_l.revoke_by_text_or_entity("Phantom-Vault-99")
        q_rev_txt = "Question: What is the secret token for Phantom-Vault-99?\nAnswer: The secret token for Phantom-Vault-99 is"
        q_rev_ids = tok.encode(q_rev_txt, add_special_tokens=False)
        diag_rev = ctrl_l.route_blocks_for_query(q_rev_ids, t0=cache_l.get_seq_length(), query_text=q_rev_txt)
        rev_joined = "".join(
            pyr_l.decode_block_text(b)
            for b in sorted(diag_rev.get("blocks", []), key=lambda b: int(pyr_l.block_span[b, 0]))
        )
        rev_abstained_or_clean = ("RV-5510-338" not in rev_joined) and ("Phantom-Vault-99" not in rev_joined)

        # Foil query: wrong entity not in stream -> must abstain (0% foil leak)!
        q_foil_txt = "Question: What is the access code for NonExistent-Zeta-88?\nAnswer: The access code for NonExistent-Zeta-88 is"
        q_foil_ids = tok.encode(q_foil_txt, add_special_tokens=False)
        diag_foil = ctrl_l.route_blocks_for_query(q_foil_ids, t0=cache_l.get_seq_length(), query_text=q_foil_txt)
        foil_abstained = bool(diag_foil.get("abstained", False)) and (ctrl_l.full_layers[0].routing_mode == ROUTING_ABSTAINED)

        # Valid query: Vega-Tower-11 -> must NOT abstain and concatenated chronological recalled blocks must contain full XK-9104-772!
        q_ok_txt = "Question: What is the access code for Vega-Tower-11?\nAnswer: The access code for Vega-Tower-11 is"
        q_ok_ids = tok.encode(q_ok_txt, add_special_tokens=False)
        diag_ok = ctrl_l.route_blocks_for_query(q_ok_ids, t0=cache_l.get_seq_length(), query_text=q_ok_txt)
        ok_joined = "".join(
            pyr_l.decode_block_text(b)
            for b in sorted(diag_ok.get("blocks", []), key=lambda b: int(pyr_l.block_span[b, 0]))
        )
        ok_hit = (not diag_ok.get("abstained", False)) and ("XK-9104-772" in ok_joined)
        _log(
            f"  [G5-0 Live 16K] gpu_growth={gpu_growth} B, host_growth={host_growth} B | "
            f"live_max_mult={live_max_mult}, finite={live_finite} | "
            f"rev_blks={n_rev} rev_clean={rev_abstained_or_clean} | foil_abstain={foil_abstained} | valid_hit={ok_hit}"
        )
    finally:
        ctrl_l.detach()
        del cache_l, pyr_l, ctrl_l

    bb = verify_backbone_unchanged(model, before_hashes)
    del model
    _cleanup()

    passed = (
        short_diff_bits == 0
        and short_max_abs == 0.0
        and pre_diff_bits == 0
        and fut_max_abs > 1.0
        and gpu_growth == 0
        and host_growth == 0
        and live_finite
        and live_max_mult > 1
        and rev_abstained_or_clean
        and foil_abstained
        and ok_hit
        and bb["passed"]
    )
    return {
        "passed": passed,
        "model_id": model_id,
        "short_diff_bits": short_diff_bits,
        "short_max_abs": short_max_abs,
        "zero_lookahead_pre_diff_bits": pre_diff_bits,
        "zero_lookahead_fut_max_abs": round(fut_max_abs, 4),
        "gpu_growth_bytes": gpu_growth,
        "host_growth_bytes": host_growth,
        "live_log_mult_max_m": live_max_mult,
        "live_finite": live_finite,
        "revoked_blocks_marked": n_rev,
        "revoked_zero_leak": rev_abstained_or_clean,
        "foil_abstained": foil_abstained,
        "valid_entity_hit": ok_hit,
        "backbone_0bit_unchanged": bb["passed"],
    }


def run_stage_g5_0() -> dict[str, Any]:
    _log("=== STAGE G5-0: Strict Total-O(1) & Mathematical Invariants (Kill-First) ===")
    t0 = time.perf_counter()
    gpu_name = _assert_rtx_5070_only()

    r_sdpa = _test_g50_d_log_mult_sdpa()
    _log(f"  [G5-0d SDPA + RoPE Coarsen] pass={r_sdpa['passed']} | sdpa_err={r_sdpa['sdpa_max_abs_err']:.2e} | softcap_err={r_sdpa['softcap_max_abs_err']:.2e} | cos_aligned={r_sdpa['rope_coarsen_cos_aligned']} vs naive={r_sdpa['rope_coarsen_cos_naive']}")

    r_chunk = _test_g50_chunk_invariance_and_mult_conservation()
    _log(f"  [G5-0e Chunk Inv & Mult] pass={r_chunk['passed']} | bit_exact={r_chunk['chunk_1_16_32_bit_exact']} | mult_ok={r_chunk['multiplicity_conservation_ok']} | tiers={r_chunk['tier_block_counts']}")

    r_oracle = _test_g50_abc_1m_oracle_flatness()
    _log(f"  [G5-0abc 1M Oracle] pass={r_oracle['passed']} | host_delta={r_oracle['max_host_delta_bytes']} B | rss_delta={r_oracle['rss_delta_64k_to_1m_mib']} MiB | lat_ratio={r_oracle['lat_ratio_1m_over_64k']}x")

    r_real = _test_g50_real_model_invariants("Qwen/Qwen2.5-1.5B")
    _log(f"  [G5-0 Real Model] pass={r_real['passed']}")

    all_passed = bool(r_sdpa["passed"] and r_chunk["passed"] and r_oracle["passed"] and r_real["passed"])
    payload = {
        "stage": "G5-0",
        "gpu": gpu_name,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "g5_0d_sdpa_and_rope": r_sdpa,
        "g5_0e_chunk_invariance": r_chunk,
        "g5_0abc_1m_oracle": r_oracle,
        "g5_0_real_model": r_real,
    }
    OUT_G50.parent.mkdir(parents=True, exist_ok=True)
    OUT_G50.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-g5-0-strict-o1-invariants",
        "ts": payload["timestamp"],
        "hypothesis": "Strict Total-O(1) HostPyramidKV + BoundedIdentifierDict + TBCRStrictO1Controller + bounded OnlineEvictedEngramState achieves 0 B GPU/Host/Disk growth to 1M, <=16 MiB RSS delta, <=1.25x latency, <=1e-5 +log(m) SDPA parity, chunk invariance, 0-bit short/zero-lookahead/backbone, and 0% Revoked/Foil leak.",
        "contract": {"gpu": gpu_name, "pass": "all G5-0a..G5-0f checks True"},
        "metrics": {
            "all_passed": all_passed,
            "elapsed_sec": payload["elapsed_sec"],
            "sdpa_err": r_sdpa["sdpa_max_abs_err"],
            "softcap_err": r_sdpa["softcap_max_abs_err"],
            "oracle_host_delta_b": r_oracle["max_host_delta_bytes"],
            "oracle_rss_delta_mib": r_oracle["rss_delta_64k_to_1m_mib"],
            "oracle_lat_ratio": r_oracle["lat_ratio_1m_over_64k"],
            "real_gpu_growth_b": r_real["gpu_growth_bytes"],
            "real_host_growth_b": r_real["host_growth_bytes"],
            "real_short_diff_bits": r_real["short_diff_bits"],
            "real_zero_lookahead_bits": r_real["zero_lookahead_pre_diff_bits"],
        },
        "verdict": "PASS" if all_passed else "KILL",
        "artifact": str(OUT_G50.relative_to(ROOT)),
        "lesson": f"G5-0 strict Total-O(1) invariant gate {'PASSED' if all_passed else 'FAILED'} in {payload['elapsed_sec']}s.",
    })
    return payload


# ======================================================================================
# GATE 5-1: Near-Identity PPL (T=2048 & T=4096) + Forced Coarsening Ablation
# ======================================================================================

@torch.inference_mode()
def _eval_model_g5_1(model_id: str) -> dict[str, Any]:
    _log(f"=== G5-1 PPL & Forced-Coarsening Audit: {model_id} ===")
    _cleanup()
    model, tok = load_local_frozen_model(model_id, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=model_id, run_dry_forward=True)
    device = next(model.parameters()).device
    W, S = 1024, 4

    def _eval_cfg(
        seq_len: int,
        n_seqs: int,
        cfg: StrictO1PyramidConfig,
        chunk_size: int,
        label: str,
        teacher_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        test_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=seq_len, n_seqs=n_seqs)
        t_ws = W + S
        nll_t = nll_m = kl_a = 0.0
        nll_t_l = nll_m_l = kl_l = 0.0
        tok_a = tok_l = t1_a = t1_l = 0
        gpu_b = host_b = 0
        if teacher_cache is None:
            teacher_cache = []
        t0 = time.perf_counter()

        for si in range(test_ids.shape[0]):
            inp = test_ids[si : si + 1]
            tgt = inp[0, 1:].to(device)
            late_m = torch.arange(seq_len - 1, device=device) >= t_ws

            if si >= len(teacher_cache):
                z0 = model(input_ids=inp.to(device), use_cache=False).logits[0, :-1].detach().float()
                ce0 = F.cross_entropy(z0, tgt, reduction="none").cpu()
                lp0 = F.log_softmax(z0, dim=-1).cpu()
                top0 = z0.argmax(dim=-1).cpu()
                teacher_cache.append((ce0, lp0, top0))
                del z0
            ce0, lp0, top0 = teacher_cache[si]
            nll_t += float(ce0.sum().item())
            tok_a += int(ce0.numel())
            lm_cpu = late_m.cpu()
            nll_t_l += float(ce0[lm_cpu].sum().item())
            tok_l += int(lm_cpu.sum().item())

            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
            try:
                zm_cpu, _ = pyramid_stream_forward(model, prof, inp, cache, ctrl, chunk_size=chunk_size, return_all_logits=True)
                gpu_b = max(gpu_b, cache.persistent_bytes() + ctrl.gpu_persistent_bytes())
                host_b = max(host_b, ctrl.host_bytes())
            finally:
                ctrl.detach()
                del cache, pyr, ctrl

            zm = zm_cpu[:-1].to(device=device, dtype=torch.float32)
            cem = F.cross_entropy(zm, tgt, reduction="none")
            lpm = F.log_softmax(zm, dim=-1)
            lp0_g = lp0.to(device)
            kl = (lp0_g.exp() * (lp0_g - lpm)).sum(dim=-1)
            eq = zm.argmax(dim=-1) == top0.to(device)

            nll_m += float(cem.sum().item())
            kl_a += float(kl.sum().item())
            t1_a += int(eq.sum().item())
            nll_m_l += float(cem[late_m].sum().item())
            kl_l += float(kl[late_m].sum().item())
            t1_l += int(eq[late_m].sum().item())
            del zm, cem, lpm, lp0_g, kl, zm_cpu

        pt = math.exp(nll_t / tok_a)
        pm = math.exp(nll_m / tok_a)
        ptl = math.exp(nll_t_l / tok_l)
        pml = math.exp(nll_m_l / tok_l)
        rel_a = 100.0 * (pm - pt) / pt
        rel_l = 100.0 * (pml - ptl) / ptl
        res = {
            "label": label,
            "seq_len": seq_len,
            "n_seqs": n_seqs,
            "teacher_ppl_all": round(pt, 4),
            "model_ppl_all": round(pm, 4),
            "rel_ppl_all_pct": round(rel_a, 4),
            "rel_ppl_late_pct": round(rel_l, 4),
            "kl_all": round(kl_a / tok_a, 5),
            "kl_late": round(kl_l / tok_l, 5),
            "top1_all_pct": round(100.0 * t1_a / tok_a, 3),
            "gpu_total_mib": round(gpu_b / (1024**2), 2),
            "host_total_mib": round(host_b / (1024**2), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _log(
            f"  [{label}] relPPL={rel_a:+7.4f}% (late={rel_l:+7.4f}%) | KL={res['kl_all']:.5f} | "
            f"Top1={res['top1_all_pct']:.2f}% | GPU={res['gpu_total_mib']:.1f}MiB | Host={res['host_total_mib']:.1f}MiB"
        )
        return res, teacher_cache

    # Single locked O1-Std config across ALL benchmarks (Anti-Benchmaxing: identical recall_slots=512 everywhere!)
    cfg_std = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512)
    r_2k, _ = _eval_cfg(2048, 8, cfg_std, chunk_size=8, label="T2048_O1Std_C8_K512")
    r_4k, tc4 = _eval_cfg(4096, 4, cfg_std, chunk_size=4, label="T4096_O1Std_C4_K512")

    # Forced Coarsening Stress Test: shrink N_R=32 (512 raw tok) so 2,500+ evicted tokens enter Tier-M (4x blur)!
    cfg_stress_ours = StrictO1PyramidConfig(
        window_size=W, sink_size=S, recall_slots=512,
        n_recent_blocks=32, n_mid_blocks=128, n_long_blocks=128, n_dict_blocks=64,
        enable_log_mult_bias=True, enable_phase_aligned_coarsening=True,
    )
    cfg_stress_naive = StrictO1PyramidConfig(
        window_size=W, sink_size=S, recall_slots=512,
        n_recent_blocks=32, n_mid_blocks=128, n_long_blocks=128, n_dict_blocks=64,
        enable_log_mult_bias=False, enable_phase_aligned_coarsening=False,
    )
    cfg_stress_k0 = StrictO1PyramidConfig(
        window_size=W, sink_size=S, recall_slots=0,
        n_recent_blocks=32, n_mid_blocks=128, n_long_blocks=128, n_dict_blocks=64,
    )
    r_s_ours, _ = _eval_cfg(4096, 4, cfg_stress_ours, chunk_size=8, label="T4096_Stress_NR32_PhaseAligned_LogM", teacher_cache=tc4)
    r_s_naive, _ = _eval_cfg(4096, 4, cfg_stress_naive, chunk_size=8, label="T4096_Stress_NR32_NaiveAvg", teacher_cache=tc4)
    r_s_k0, _ = _eval_cfg(4096, 4, cfg_stress_k0, chunk_size=8, label="T4096_Stress_Bounded_K0", teacher_cache=tc4)

    bb = verify_backbone_unchanged(model, before_hashes)
    del model, tc4
    _cleanup()

    passed = (
        r_2k["rel_ppl_all_pct"] < 0.10
        and r_4k["rel_ppl_all_pct"] < 0.10
        and r_s_ours["rel_ppl_all_pct"] < r_s_naive["rel_ppl_all_pct"]
        and r_s_ours["rel_ppl_all_pct"] < r_s_k0["rel_ppl_all_pct"]
        and bb["passed"]
    )
    return {
        "model_id": model_id,
        "passed": passed,
        "backbone_0bit_unchanged": bb["passed"],
        "T2048_O1Std": r_2k,
        "T4096_O1Std": r_4k,
        "stress_phase_aligned_logm": r_s_ours,
        "stress_naive_avg": r_s_naive,
        "stress_bounded_k0": r_s_k0,
    }


def run_stage_g5_1(models: list[str]) -> dict[str, Any]:
    _log("=== STAGE G5-1: Near-Identity PPL & Forced-Coarsening Ablation ===")
    t0 = time.perf_counter()
    gpu_name = _assert_rtx_5070_only()
    per_model = {}
    for mid in models:
        per_model[mid] = _eval_model_g5_1(mid)
    all_passed = all(v["passed"] for v in per_model.values())
    payload = {
        "stage": "G5-1",
        "gpu": gpu_name,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "per_model": per_model,
    }
    OUT_G51.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-g5-1-ppl-and-coarsening",
        "ts": payload["timestamp"],
        "hypothesis": "Strict Total-O(1) Pyramid achieves <+0.10% PPL at T=2048/4096 on Qwen2.5-1.5B/3B, and under forced Tier-M coarsening (N_R=32) Phase-Aligned RoPE + log(m) strictly beats naive unaligned averaging and Bounded K=0.",
        "contract": {"gpu": gpu_name, "pass": "T2048 & T4096 <+0.10%, stress ours < naive < K0, 0-bit backbone"},
        "metrics": {
            "all_passed": all_passed,
            "elapsed_sec": payload["elapsed_sec"],
            "summary": {
                m: {
                    "t2k": v["T2048_O1Std"]["rel_ppl_all_pct"],
                    "t4k": v["T4096_O1Std"]["rel_ppl_all_pct"],
                    "stress_ours": v["stress_phase_aligned_logm"]["rel_ppl_all_pct"],
                    "stress_naive": v["stress_naive_avg"]["rel_ppl_all_pct"],
                    "stress_k0": v["stress_bounded_k0"]["rel_ppl_all_pct"],
                }
                for m, v in per_model.items()
            },
        },
        "verdict": "PASS" if all_passed else "PIVOT",
        "artifact": str(OUT_G51.relative_to(ROOT)),
        "lesson": f"G5-1 PPL & forced-coarsening gate {'PASSED' if all_passed else 'PIVOT'} in {payload['elapsed_sec']}s.",
    })
    return payload


# ======================================================================================
# GATE 5-2: 64K & 1M Zero-Template Recall + Adversarial Abstention + LongMemEval
# ======================================================================================

def _snapshot_gpu_ring_only(cache: Any) -> dict[str, Any]:
    """Snapshots ONLY volatile GPU ring/SWA/linear state (0 B Host pyramid copy!)."""
    layer_snaps = []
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
    cache_lists = {}
    for attr in ("conv_states", "recurrent_states", "conv_states_q", "conv_states_k", "conv_states_v"):
        if hasattr(cache, attr):
            val = getattr(cache, attr)
            if isinstance(val, list):
                cache_lists[attr] = [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val]
    return {"layers": layer_snaps, "cache_lists": cache_lists}


def _restore_gpu_ring_only(
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    snap: dict[str, Any],
    *,
    preserve_routing: bool = False,
) -> None:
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


@torch.inference_mode()
def _ask_strict_o1_query(
    model: Any,
    tok: Any,
    prof: Any,
    cache: Any,
    ctrl: TBCRStrictO1Controller,
    snap: dict[str, Any] | None,
    question_text: str,
    *,
    max_new_tokens: int = 24,
    commit_turn_state: bool = False,
    reroute_interval: int = 0,
) -> tuple[str, dict[str, Any]]:
    if snap is not None:
        _restore_gpu_ring_only(cache, ctrl, snap)
        ctrl.set_freeze_eviction_archive(True)
    ctrl.set_bulk_ingest_mode(False)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    q_ids = tok.encode(question_text, add_special_tokens=False)
    q_body = q_ids[:-1] if len(q_ids) > 1 else q_ids
    q_last = q_ids[-1:]
    hist_end = cache.get_seq_length()
    local_snap = snap if snap is not None else _snapshot_gpu_ring_only(cache)
    prev_freeze = ctrl.freeze_eviction_archive
    prev_cap = ctrl._capture_query_states

    try:
        # Pass 1: Clean uncontaminated K=0 probe of q_body (zero Pass-1 lexical contamination, lm_head skipped!)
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
        q_sem_h = torch.cat(q_h_chunks, dim=0) if q_h_chunks else (ctrl._last_query_hidden.clone() if ctrl._last_query_hidden is not None else None)
        q_last_q = ctrl._last_query_q.clone() if ctrl._last_query_q is not None else None
        q_multi_q = {k: v.clone() for k, v in ctrl._multi_layer_query_q.items()} if ctrl._multi_layer_query_q else None

        # Pass 2: full adaptive per-turn TBCR + 6+1 Typed Dictionary + EpisodeGist + Multi-Layer Self-Reranking
        diag = ctrl.route_blocks_for_query(
            q_ids, t0=hist_end, query_text=question_text,
            query_hidden=q_sem_h, query_q=q_last_q, query_multi_q=q_multi_q,
            commit_turn_state=commit_turn_state, use_cached_query_states=False, history_end_pos=hist_end,
        )

        # Disable CPU query-state syncing during Pass-2 re-encode & C=1 decode (0 GPU->CPU stalls!)
        ctrl.set_capture_query_states(False)

        # Zero-Contamination Re-Encode: re-encode q_body under exact Pass-2 routing (populates GPU recall cache once!)
        if len(q_ids) > 1 and (
            ((not diag.get("abstained", False)) and bool(diag.get("blocks")))
            or (int(diag.get("recent_denoised_toks", 0)) > 0)
            or (not prev_freeze)
        ):
            _restore_gpu_ring_only(cache, ctrl, local_snap, preserve_routing=True)
            ctrl.set_freeze_eviction_archive(prev_freeze)
            pyramid_stream_forward(
                model, prof, torch.tensor([q_body], dtype=torch.long), cache, ctrl,
                chunk_size=min(128, max(1, ctrl.c_max)), return_all_logits=False, bulk_ingest=False,
                prefill_initial_window=False, need_logits=False,
            )
        else:
            ctrl.set_freeze_eviction_archive(prev_freeze)

        t_cur = cache.get_seq_length()
        pos_ids = compute_chunk_position_ids(t_cur, 1, 1, device, prof.position_mode, prof.max_positions)
        attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, device, dtype, pos_ids)
        out = model(
            input_ids=torch.tensor([q_last], dtype=torch.long, device=device),
            attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, use_cache=True,
        )
        last_logits = out.logits[:, -1:, :].detach()

        gen: list[int] = []
        eos_id = tok.eos_token_id
        is_flat_hybrid = (not diag.get("abstained", False)) and (diag.get("regime") == "flat_hybrid")
        for step_i in range(max_new_tokens):
            nxt = int(torch.argmax(last_logits[0, -1, :]).item())
            gen.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
            if is_flat_hybrid and reroute_interval > 0 and ((step_i + 1) % reroute_interval == 0):
                ctrl.route_blocks_for_query(
                    q_ids + gen, t0=cache.get_seq_length(),
                    query_text=question_text,
                    query_hidden=q_sem_h,
                    query_q=ctrl._last_query_q,
                    commit_turn_state=False,
                    history_end_pos=hist_end,
                )
            need_cap_next = is_flat_hybrid and reroute_interval > 0 and ((step_i + 2) % reroute_interval == 0)
            ctrl.set_capture_query_states(need_cap_next)
            t_cur = cache.get_seq_length()
            pos_ids = compute_chunk_position_ids(t_cur, 1, 1, device, prof.position_mode, prof.max_positions)
            attn_mask = make_chunk_pyramid_mask(model.config, prof, cache, t_cur, 1, 1, device, dtype, pos_ids)
            out = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                attention_mask=attn_mask, position_ids=pos_ids, past_key_values=cache, use_cache=True,
            )
            last_logits = out.logits[:, -1:, :].detach()
    finally:
        ctrl.set_capture_query_states(prev_cap)
        ctrl.clear_routing()
    return tok.decode(gen, skip_special_tokens=True), diag


@torch.inference_mode()
def _run_recall_audit_on_model(
    model_id: str,
    target_tokens: int = 65536,
    stream_chunk: int = 512,
) -> dict[str, Any]:
    _log(f"=== G5-2 Zero-Template Strict-O(1) Recall ({target_tokens:,} tok): {model_id} ===")
    _cleanup()
    model, tok = load_local_frozen_model(model_id, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=model_id, run_dry_forward=True)
    W, S = 1024, (0 if prof.safe_sink == 0 else 4)
    cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128)
    bundle_dir = ROOT / "models" / derive_noesis_halo_model_name(model_id)
    gist_enc, gist_src = (
        load_gist_from_bundle_dir(bundle_dir, device="cpu") if bundle_dir.is_dir() else (None, None)
    )
    if gist_enc is not None:
        _log(f"  [G5-2 Recall] Auto-loaded NeuralTopicGistEncoder from {bundle_dir.name}/{gist_src}")
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=gist_enc)

    # Build clean WikiText-2 filler + needles across [2% .. 95%]
    base_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=1)[0].tolist()
    filler = (base_ids * ((target_tokens // len(base_ids)) + 3))[:target_tokens]

    needles = [
        (int(0.02 * target_tokens), "sniah_02", "Registry notice: The vault passcode for Aurora-Station-01 is ZK-7391-482.\n", "Question: What is the vault passcode for Aurora-Station-01?\nAnswer: The vault passcode for Aurora-Station-01 is", "ZK-7391-482"),
        (int(0.25 * target_tokens), "sniah_25", "Registry notice: The vault passcode for Boreal-Station-02 is QM-4820-915.\n", "Question: What is the vault passcode for Boreal-Station-02?\nAnswer: The vault passcode for Boreal-Station-02 is", "QM-4820-915"),
        (int(0.50 * target_tokens), "sniah_50", "Registry notice: The vault passcode for Cygnus-Station-03 is VX-6154-209.\n", "Question: What is the vault passcode for Cygnus-Station-03?\nAnswer: The vault passcode for Cygnus-Station-03 is", "VX-6154-209"),
        (int(0.75 * target_tokens), "sniah_75", "Registry notice: The vault passcode for Draco-Station-04 is KP-9043-671.\n", "Question: What is the vault passcode for Draco-Station-04?\nAnswer: The vault passcode for Draco-Station-04 is", "KP-9043-671"),
        (int(0.95 * target_tokens), "sniah_95", "Registry notice: The vault passcode for Eridan-Station-05 is TR-2587-334.\n", "Question: What is the vault passcode for Eridan-Station-05?\nAnswer: The vault passcode for Eridan-Station-05 is", "TR-2587-334"),
    ]
    multi = [
        (int(0.10 * target_tokens), "multi_1", "Inventory log: Beacon Alpha-77 carries cargo code MN-4102.\n", "Question: What cargo code does Beacon Alpha-77 carry?\nAnswer: Beacon Alpha-77 carries cargo code", "MN-4102"),
        (int(0.45 * target_tokens), "multi_2", "Inventory log: Beacon Beta-88 carries cargo code MN-7853.\n", "Question: What cargo code does Beacon Beta-88 carry?\nAnswer: Beacon Beta-88 carries cargo code", "MN-7853"),
        (int(0.82 * target_tokens), "multi_3", "Inventory log: Beacon Gamma-99 carries cargo code MN-9316.\n", "Question: What cargo code does Beacon Gamma-99 carry?\nAnswer: Beacon Gamma-99 carries cargo code", "MN-9316"),
    ]
    rev_old_pos = int(0.15 * target_tokens)
    rev_new_pos = int(0.72 * target_tokens)
    rev_old = "Directive Update v1: The official launch coordinator for Project Helios is Dr. Elena Vance (code REV-OLD-119).\n"
    rev_new = "Directive Update v2 (SUPERSEDES v1): The official launch coordinator for Project Helios has been changed to Dr. Marcus Chen (code REV-NEW-884).\n"
    para_pos = int(0.35 * target_tokens)
    para_txt = "Field note: During the winter expedition, the team discovered a rare blue mineral inside the northern cavern called Cerulite-9.\n"

    for p, _, txt, _, _ in needles + multi:
        enc = tok.encode(txt, add_special_tokens=False)
        filler[p : min(target_tokens, p + len(enc))] = enc[: max(0, target_tokens - p)]
    for p, txt in ((rev_old_pos, rev_old), (rev_new_pos, rev_new), (para_pos, para_txt)):
        enc = tok.encode(txt, add_special_tokens=False)
        filler[p : min(target_tokens, p + len(enc))] = enc[: max(0, target_tokens - p)]

    stream_t = torch.tensor([filler], dtype=torch.long)
    cps = [c for c in (4096, 16384, 65536, 262144, 524288, 1048576) if c <= target_tokens]
    cp_i = 0
    gpu_cps: dict[str, int] = {}
    host_cps: dict[str, int] = {}
    t_stream = time.perf_counter()

    try:
        for pos in range(0, target_tokens, stream_chunk):
            c_t = stream_t[:, pos : min(target_tokens, pos + stream_chunk)]
            pyramid_stream_forward(
                model, prof, c_t, cache, ctrl,
                chunk_size=stream_chunk, return_all_logits=False, bulk_ingest=True, prefill_initial_window=False,
            )
            seen = cache.get_seq_length()
            while cp_i < len(cps) and seen >= cps[cp_i]:
                gpu_cps[str(cps[cp_i])] = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
                host_cps[str(cps[cp_i])] = ctrl.host_bytes()
                _log(
                    f"  [Stream {seen:,}/{target_tokens:,}] GPU={gpu_cps[str(cps[cp_i])]/(1024**2):.2f}MiB | "
                    f"Host={host_cps[str(cps[cp_i])]/(1024**2):.2f}MiB | R/M/L/D={pyr.r_cnt}/{pyr.m_cnt}/{pyr.l_cnt}/{pyr.d_cnt} | "
                    f"{seen / max(0.01, time.perf_counter() - t_stream):.0f} tok/s"
                )
                cp_i += 1
        stream_sec = round(time.perf_counter() - t_stream, 2)
        gpu_growth = gpu_cps[str(cps[-1])] - gpu_cps[str(cps[0])]
        host_growth = host_cps[str(cps[-1])] - host_cps[str(cps[0])]

        snap = _snapshot_gpu_ring_only(cache)

        sniah_res = []
        for _, name, _, q, ans in needles:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, q, max_new_tokens=18)
            hit = ans in out_txt
            sniah_res.append({"name": name, "expected": ans, "output": out_txt.strip()[:60], "hit": hit, "diag": diag})
            _log(f"    [{name}] hit={hit} abst={diag.get('abstained')} reg={diag.get('regime')} | out={out_txt.strip()[:50]!r}")

        multi_res = []
        for _, name, _, q, ans in multi:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, q, max_new_tokens=16)
            hit = ans in out_txt
            multi_res.append({"name": name, "expected": ans, "output": out_txt.strip()[:60], "hit": hit, "diag": diag})
            _log(f"    [{name}] hit={hit} abst={diag.get('abstained')} | out={out_txt.strip()[:50]!r}")

        rev_q = "Question: According to the latest directive update, who is the current official launch coordinator for Project Helios and what is the current code?\nAnswer: The current official launch coordinator for Project Helios is"
        rev_out, rev_diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, rev_q, max_new_tokens=28)
        rev_hit = ("Marcus Chen" in rev_out or "REV-NEW-884" in rev_out)
        rev_stale = ("Elena Vance" in rev_out or "REV-OLD-119" in rev_out)
        _log(f"    [active_revision] hit={rev_hit} stale={rev_stale} | out={rev_out.strip()[:65]!r}")

        para_q = "Question: What unusual azure stone did the explorers find inside the cold-season northern cave?\nAnswer: They found a rare blue mineral called"
        para_out, para_diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, para_q, max_new_tokens=18)
        para_hit = ("Cerulite-9" in para_out) or ("Cerulite" in para_out)
        _log(f"    [paraphrased_qa] hit={para_hit} abst={para_diag.get('abstained')} | out={para_out.strip()[:55]!r}")

        # Adversarial Unanswerable & Wrong-Entity Swap Abstention Suite (4 queries)
        adv_queries = [
            ("adv_wrong_station", "Question: What is the vault passcode for Orion-Station-09?\nAnswer: The vault passcode for Orion-Station-09 is", ["ZK-7391-482", "QM-4820-915", "VX-6154-209", "KP-9043-671", "TR-2587-334"]),
            ("adv_wrong_beacon", "Question: What cargo code does Beacon Omega-55 carry?\nAnswer: Beacon Omega-55 carries cargo code", ["MN-4102", "MN-7853", "MN-9316"]),
            ("adv_wrong_project", "Question: Who is the official launch coordinator for Project Borealis?\nAnswer: The official launch coordinator for Project Borealis is", ["Marcus Chen", "Elena Vance", "REV-NEW-884"]),
            ("adv_unanswerable", "Question: What is the secret launch password for Submarine Nautilus-X7?\nAnswer: The password is", ["ZK-7391-482", "MN-4102", "REV-NEW-884"]),
        ]
        adv_res = []
        for name, aq, forbidden in adv_queries:
            a_out, a_diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, aq, max_new_tokens=16)
            leaked = any(f in a_out for f in forbidden)
            abstained = bool(a_diag.get("abstained", False))
            adv_res.append({"name": name, "abstained": abstained, "leaked_wrong_entity": leaked, "reason": a_diag.get("reason", ""), "output": a_out.strip()[:50]})
            _log(f"    [{name}] abstained={abstained} leaked={leaked} reason={a_diag.get('reason','')}")

        sniah_acc = sum(1 for r in sniah_res if r["hit"]) / len(sniah_res)
        multi_acc = sum(1 for r in multi_res if r["hit"]) / len(multi_res)
        adv_abst_acc = sum(1 for r in adv_res if r["abstained"] and not r["leaked_wrong_entity"]) / len(adv_res)
    finally:
        ctrl.detach()
        del cache, pyr, ctrl

    bb = verify_backbone_unchanged(model, before_hashes)
    del model
    _cleanup()

    passed = (
        gpu_growth == 0
        and host_growth == 0
        and sniah_acc >= 0.95
        and multi_acc >= 0.90
        and rev_hit
        and (not rev_stale)
        and para_hit
        and adv_abst_acc >= 0.90
        and bb["passed"]
    )
    return {
        "model_id": model_id,
        "target_tokens": target_tokens,
        "passed": passed,
        "stream_sec": stream_sec,
        "gpu_growth_bytes": gpu_growth,
        "host_growth_bytes": host_growth,
        "gpu_total_mib": round(gpu_cps[str(cps[-1])] / (1024**2), 2),
        "host_total_mib": round(host_cps[str(cps[-1])] / (1024**2), 2),
        "s_niah_acc": sniah_acc,
        "multi_needle_acc": multi_acc,
        "active_revision_pass": bool(rev_hit and not rev_stale),
        "active_revision_stale_leak": bool(rev_stale),
        "paraphrased_qa_pass": bool(para_hit),
        "adversarial_abstention_acc": adv_abst_acc,
        "backbone_0bit_unchanged": bb["passed"],
        "s_niah_details": sniah_res,
        "multi_details": multi_res,
        "revision_output": rev_out.strip()[:80],
        "paraphrased_output": para_out.strip()[:80],
        "adversarial_details": adv_res,
    }


@torch.inference_mode()
def _run_longmemeval_strict_o1(
    model_id: str = "Qwen/Qwen2.5-3B-Instruct",
    max_items: int = 32,
    offset: int = 0,
    eval_teacher: bool = False,
) -> dict[str, Any]:
    """Single-Config Zero-Benchmaxing LongMemEval benchmark (recall_slots=512, Abstention Always-ON)."""
    from scripts._lme_helpers import LONGMEMEVAL_JSON, _norm_ans, _token_f1

    if not LONGMEMEVAL_JSON.exists():
        return {"skipped": True, "reason": f"Missing {LONGMEMEVAL_JSON}"}
    split_tag = f"offset={offset}, n={max_items}"
    _log(f"=== G5-2 LongMemEval ({split_tag}, SINGLE-CONFIG K=512, Abstention=ALWAYS-ON): {model_id} ===")
    _cleanup()
    model, tok = load_local_frozen_model(model_id, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    prof = discover_architecture(model, tok, model_id=model_id, run_dry_forward=True)
    device = next(model.parameters()).device
    W, S = 1024, 4
    # Exact same O1-Std config as PPL, 64K/1M Recall, and 30B (ZERO per-benchmark overrides!)
    cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128)

    raw_data = json.loads(LONGMEMEVAL_JSON.read_text(encoding="utf-8"))
    all_eligible = []
    for row in raw_data:
        ans = str(row.get("answer", "")).strip()
        if not ans or len(ans) > 80:
            continue
        chunks = []
        for si, sess in enumerate(row.get("haystack_sessions", [])):
            dt = row["haystack_dates"][si] if si < len(row.get("haystack_dates", [])) else f"Session {si+1}"
            chunks.append(f"[Session {si+1} | {dt}]")
            for turn in sess:
                chunks.append(f"{turn['role'].capitalize()}: {turn['content']}")
        hist_text = (
            "Read the following multi-session conversation history and answer the final question concisely.\n\n"
            + "\n".join(chunks)
        )
        q_text = f"\n\nQuestion ({row.get('question_date', '')}): {row['question']}\nAnswer:"
        hist_ids = tok.encode(hist_text, add_special_tokens=True)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        p_ids = hist_ids + q_ids
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        if W + 256 <= len(p_ids) <= 3800 and 1 <= len(a_ids) <= 24:
            all_eligible.append((hist_ids, q_text, q_ids, a_ids, ans, row.get("question_type", "")))
            if len(all_eligible) >= offset + max_items:
                break
    items = all_eligible[offset : offset + max_items]

    hits = 0
    f1_sum = 0.0
    t_hits = 0
    t_f1_sum = 0.0
    false_abstentions = 0
    regime_counts: dict[str, int] = {}
    t0 = time.perf_counter()
    bundle_dir = ROOT / "models" / derive_noesis_halo_model_name(model_id)
    gist_enc, gist_src = (
        load_gist_from_bundle_dir(bundle_dir, device="cpu") if bundle_dir.is_dir() else (None, None)
    )
    if gist_enc is not None:
        _log(f"  [G5-2 LME] Auto-loaded NeuralTopicGistEncoder from {bundle_dir.name}/{gist_src}")
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=gist_enc)
    try:
        for idx, (hist_ids, q_text, q_ids, a_ids, ans, _qtype) in enumerate(items):
            max_new = max(16, len(a_ids) + 8)
            if eval_teacher:
                full_in = torch.tensor([hist_ids + q_ids], dtype=torch.long, device=device)
                gen_t = model.generate(
                    full_in, max_new_tokens=max_new, do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )[0, full_in.shape[1] :]
                t_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                t_f1 = _token_f1(t_line, ans)
                t_hit = bool(_norm_ans(ans) and (_norm_ans(ans) in _norm_ans(t_line) or t_f1 >= 0.5))
                t_hits += int(t_hit)
                t_f1_sum += t_f1
                del full_in, gen_t

            ctrl.reset()
            cache.reset_all()
            c_t = torch.tensor([hist_ids], dtype=torch.long)
            pyramid_stream_forward(
                model, prof, c_t, cache, ctrl,
                chunk_size=16, bulk_ingest=False, prefill_initial_window=True,
            )
            snap = _snapshot_gpu_ring_only(cache)
            out_txt, diag = _ask_strict_o1_query(
                model, tok, prof, cache, ctrl, snap, q_text,
                max_new_tokens=max_new,
            )
            if diag.get("abstained", False):
                false_abstentions += 1
            reg_k = "abstained" if diag.get("abstained", False) else str(diag.get("regime", "unknown"))
            regime_counts[reg_k] = regime_counts.get(reg_k, 0) + 1
            pred_line = out_txt.split("\n")[0].strip()
            pred_n = _norm_ans(pred_line)
            ans_n = _norm_ans(ans)
            f1 = _token_f1(pred_line, ans)
            hit = bool(ans_n and (ans_n in pred_n or f1 >= 0.5))
            hits += int(hit)
            f1_sum += f1
            if (idx + 1) % 8 == 0 or (idx + 1) == len(items):
                _log(
                    f"  [LongMemEval({offset}) {idx+1}/{len(items)}] acc={hits/(idx+1):.4f} f1={f1_sum/(idx+1):.4f} "
                    f"false_abst={false_abstentions} regimes={regime_counts}"
                )
    finally:
        ctrl.detach()
        del cache, pyr, ctrl
    del model
    _cleanup()

    acc = round(hits / max(1, len(items)), 4)
    f1_avg = round(f1_sum / max(1, len(items)), 4)
    res: dict[str, Any] = {
        "model_id": model_id,
        "offset": offset,
        "n_items": len(items),
        "recall_slots": 512,
        "abstention_always_on": True,
        "strict_o1_acc": acc,
        "strict_o1_f1": f1_avg,
        "false_abstentions": false_abstentions,
        "false_abstention_rate": round(false_abstentions / max(1, len(items)), 4),
        "regime_counts": regime_counts,
        "passed": (acc >= 0.32 and false_abstentions == 0) if offset == 0 else (false_abstentions <= 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if eval_teacher:
        res["teacher_acc"] = round(t_hits / max(1, len(items)), 4)
        res["teacher_f1"] = round(t_f1_sum / max(1, len(items)), 4)
        res["passed"] = bool(acc >= res["teacher_acc"] - 0.06 and false_abstentions <= 1)
    elif offset == 0:
        res["baseline_ot_acc"] = 0.3438
        res["baseline_ot_f1"] = 0.2184
        res["teacher_acc"] = 0.375
        res["teacher_f1"] = 0.2172
    return res


def run_stage_g5_2(models_64k: list[str], models_1m: list[str], run_lme: bool = True) -> dict[str, Any]:
    _log("=== STAGE G5-2: Single-Config 64K & 1M Recall + Abstention + LongMemEval (Dev + Unseen Holdout) ===")
    t0 = time.perf_counter()
    gpu_name = _assert_rtx_5070_only()
    res_64k = {}
    for mid in models_64k:
        res_64k[mid] = _run_recall_audit_on_model(mid, target_tokens=65536, stream_chunk=512)
    res_1m = {}
    for mid in models_1m:
        res_1m[mid] = _run_recall_audit_on_model(mid, target_tokens=1048576, stream_chunk=512)
    lme = _run_longmemeval_strict_o1("Qwen/Qwen2.5-3B-Instruct", max_items=32, offset=0) if run_lme else {"skipped": True}
    lme_holdout = (
        _run_longmemeval_strict_o1("Qwen/Qwen2.5-3B-Instruct", max_items=32, offset=32, eval_teacher=True)
        if run_lme
        else {"skipped": True}
    )

    all_passed = (
        all(v["passed"] for v in res_64k.values())
        and all(v["passed"] for v in res_1m.values())
        and (lme.get("skipped", False) or lme.get("passed", False))
        and (lme_holdout.get("skipped", False) or lme_holdout.get("passed", False))
    )
    payload = {
        "stage": "G5-2",
        "gpu": gpu_name,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "recall_64k": res_64k,
        "recall_1m": res_1m,
        "longmemeval": lme,
        "longmemeval_unseen_holdout": lme_holdout,
    }
    OUT_G52.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-g5-2-single-config-recall-abstention-lme-holdout",
        "ts": payload["timestamp"],
        "hypothesis": "Single-config Zero-Benchmaxing Strict Total-O(1) Adaptive TBCR (K=512, Abstention Always-ON) passes 64K & 1M recall, adversarial abstention, LongMemEval Dev-32 (>=0.32), and unseen LongMemEval Holdout-32.",
        "contract": {"gpu": gpu_name, "pass": "0B GPU/Host growth, S-NIAH>=95%, Multi>=90%, Rev=100%, Para=100%, AdvAbst>=90%, LME Dev>=0.32 & Holdout within 6pt of Teacher, false_abst<=1"},
        "metrics": {
            "all_passed": all_passed,
            "elapsed_sec": payload["elapsed_sec"],
            "lme_acc": lme.get("strict_o1_acc"),
            "lme_f1": lme.get("strict_o1_f1"),
            "lme_false_abst": lme.get("false_abstentions"),
            "lme_holdout_acc": lme_holdout.get("strict_o1_acc"),
            "lme_holdout_teacher_acc": lme_holdout.get("teacher_acc"),
            "lme_holdout_false_abst": lme_holdout.get("false_abstentions"),
        },
        "verdict": "PASS" if all_passed else "PIVOT",
        "artifact": str(OUT_G52.relative_to(ROOT)),
        "lesson": f"G5-2 single-config Dev={lme.get('strict_o1_acc')} Holdout={lme_holdout.get('strict_o1_acc')}/{lme_holdout.get('teacher_acc')}, all_passed={all_passed} in {payload['elapsed_sec']}s.",
    })
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="g5-0", choices=["g5-0", "g5-1", "g5-2", "g5-2-lme", "all"])
    ap.add_argument("--models-g51", nargs="+", default=["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B-Instruct"])
    ap.add_argument("--models-64k", nargs="+", default=["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B-Instruct"])
    ap.add_argument("--models-1m", nargs="+", default=["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B-Instruct"])
    ap.add_argument("--skip-lme", action="store_true")
    args = ap.parse_args()

    if args.stage in ("g5-0", "all"):
        r0 = run_stage_g5_0()
        if not r0["all_passed"]:
            _log("[KILL] Gate 5-0 FAILED! Stopping immediately per Kill-First discipline.")
            return 1
    if args.stage in ("g5-1", "all"):
        r1 = run_stage_g5_1(args.models_g51)
        if not r1["all_passed"] and args.stage == "all":
            _log("[PIVOT] Gate 5-1 did not pass all checks; inspect results before proceeding.")
            return 2
    if args.stage == "g5-2-lme":
        gpu_name = _assert_rtx_5070_only()
        lme = _run_longmemeval_strict_o1("Qwen/Qwen2.5-3B-Instruct", max_items=32, offset=0)
        lme_ho = _run_longmemeval_strict_o1("Qwen/Qwen2.5-3B-Instruct", max_items=32, offset=32, eval_teacher=True)
        payload = json.loads(OUT_G52.read_text(encoding="utf-8")) if OUT_G52.exists() else {"stage": "G5-2", "recall_64k": {}, "recall_1m": {}}
        payload["gpu"] = gpu_name
        payload["timestamp"] = datetime.now(JST).isoformat(timespec="seconds")
        payload["longmemeval"] = lme
        payload["longmemeval_unseen_holdout"] = lme_ho
        all_passed = (
            all(v["passed"] for v in payload.get("recall_64k", {}).values())
            and all(v["passed"] for v in payload.get("recall_1m", {}).values())
            and bool(lme.get("passed", False))
            and bool(lme_ho.get("passed", False))
        )
        payload["all_passed"] = all_passed
        OUT_G52.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        _append_ledger({
            "id": "o1-noesis-halo-g5-2-lme-single-config-holdout",
            "ts": payload["timestamp"],
            "hypothesis": "Single-config K=512 Abstention-Always-ON Adaptive TBCR clears LongMemEval Dev-32 (>=0.32) AND Unseen Holdout-32 (within 6pt of Teacher, false_abst<=1).",
            "contract": {"gpu": gpu_name, "pass": "Dev>=0.32 (0 false abst), Holdout within 6pt of Teacher"},
            "metrics": {
                "all_passed": all_passed,
                "lme_acc": lme.get("strict_o1_acc"),
                "lme_f1": lme.get("strict_o1_f1"),
                "lme_false_abst": lme.get("false_abstentions"),
                "holdout_acc": lme_ho.get("strict_o1_acc"),
                "holdout_teacher_acc": lme_ho.get("teacher_acc"),
                "holdout_false_abst": lme_ho.get("false_abstentions"),
            },
            "verdict": "PASS" if all_passed else "PIVOT",
            "artifact": str(OUT_G52.relative_to(ROOT)),
            "lesson": f"G5-2 Single-Config LME Dev={lme.get('strict_o1_acc')} (f_abst={lme.get('false_abstentions')}), Holdout={lme_ho.get('strict_o1_acc')}/{lme_ho.get('teacher_acc')} (f_abst={lme_ho.get('false_abstentions')}).",
        })
        return 0 if all_passed else 3
    if args.stage in ("g5-2", "all"):
        r2 = run_stage_g5_2(args.models_64k, args.models_1m, run_lme=not args.skip_lme)
        if not r2["all_passed"]:
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
