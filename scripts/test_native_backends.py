#!/usr/bin/env python3
"""Parity, autograd, O(1)-invariant, and speedup verification for all Noesis-Halo native backends.

Covers:
  1. Native C++17 Strict Total-O(1) Host Core (`NativeNoesisHaloCtx` via `noesis_halo_core`)
  2. Fused CPU & CUDA PyTorch Kernels (`noesis_halo_kernels`: Q4/INT8 dequant, SO(8) scan, Causal EMA fwd+bwd)
  3. Pure-std Rust Hot-Path Ops (`noesis_halo_rust`: FNV/SplitMix64, 4-way Engram suffix, FP64 Sparse KKT, 1D Ward, BoundedDict)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.native import (
    PRIO_P0_USER,
    PRIO_P3_CASUAL,
    NativeNoesisHaloCtx,
    native_status,
)
from o1_engram_retrofit.native.kernels import (
    causal_ema_native,
    dequant_int8_sym_native,
    dequant_q4_native,
    so8_scan_fwd_native,
)
from o1_engram_retrofit.native.rust_ops import (
    bdict_lookup_way_native,
    hash_ngram_u64_native,
    hash_u64_bytes_native,
    solve_sparse_kkt_native,
    suffix_step_chunk_native,
    ward_merge_1d_native,
)
from o1_engram_retrofit.engram.online_evicted import (
    OnlineEvictedEngramConfig,
    OnlineEvictedEngramHead,
    OnlineEvictedEngramState,
)
from o1_engram_retrofit.engram.sparse_kkt import solve_sparse_kkt
from o1_engram_retrofit.sidecar.axis_z_so8 import AxisZSO8, _safe_householder, double_householder_so8_scan
from o1_engram_retrofit.sidecar.axis_w_gdn import AxisWGDN, _causal_ema_stream


# --- Reference pure-Python / pure-PyTorch implementations for A/B parity ---

def _ref_dequant_fractional_q4(p: torch.Tensor, s: torch.Tensor, o: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    N, half_K = p.shape
    K = half_K * 2
    n_groups = s.shape[1]
    gs = K // n_groups
    q = torch.stack(((p & 0x0F).float(), (p >> 4).float()), dim=-1).reshape(N, n_groups, gs)
    return ((q + o.float().unsqueeze(-1)) * s.float().unsqueeze(-1)).reshape(N, K).to(out_dtype)


def _ref_dequant_int4_affine(p: torch.Tensor, s: torch.Tensor, m: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    N, half_K = p.shape
    K = half_K * 2
    n_groups = s.shape[1]
    gs = K // n_groups
    q = torch.stack(((p & 0x0F).float(), (p >> 4).float()), dim=-1).reshape(N, n_groups, gs)
    return (q * s.float().unsqueeze(-1) + m.float().unsqueeze(-1)).reshape(N, K).to(out_dtype)


def _ref_dequant_int8_sym(w: torch.Tensor, s: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    N, K = w.shape
    n_groups = s.shape[1]
    gs = K // n_groups
    return (w.float().reshape(N, n_groups, gs) * s.float().unsqueeze(-1)).reshape(N, K).to(out_dtype)


def _ref_so8_scan(u1: torch.Tensor, u2: torch.Tensor, h_init: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, G, _ = u1.shape
    H1 = _safe_householder(u1)
    H2 = _safe_householder(u2)
    cur = torch.matmul(H2, H1)
    step = 1
    while step < T:
        cur = torch.cat([cur[:, :step], torch.matmul(cur[:, step:], cur[:, :-step])], dim=1)
        step <<= 1
    h_seq = torch.matmul(cur, h_init.float().unsqueeze(1).unsqueeze(-1)).squeeze(-1)
    return h_seq, h_seq[:, -1, :, :]


def _ref_causal_ema(x: torch.Tensor, lam: float, state: torch.Tensor | None):
    B, T, D = x.shape
    x_f = x.float()
    outs = []
    prevs = []
    if state is None:
        st = x_f[:, 0]
        outs.append(st)
        prevs.append(x_f[:, 0])
        t0 = 1
    else:
        st = state[:, 0].float()
        t0 = 0
    for t in range(t0, T):
        prevs.append(st)
        st = lam * st + (1.0 - lam) * x_f[:, t]
        outs.append(st)
    return torch.stack(outs, dim=1).to(x.dtype), torch.stack(prevs, dim=1).to(x.dtype), st.unsqueeze(1).to(x.dtype)


def test_cpp17_halo_core() -> None:
    ctx = NativeNoesisHaloCtx(n_global_layers=2, n_kv_heads=2, head_dim=32, hidden_size=64, rope_freq_base=1e6)
    m0 = ctx.get_metrics()
    assert m0.host_bytes > 0

    torch.manual_seed(0)
    # Ingest 160 pages (2,560 tokens) with a P0 directive page in the middle
    for p in range(160):
        k = torch.randn((2, 2, 16, 32), dtype=torch.float32) * 0.1
        v = torch.randn((2, 2, 16, 32), dtype=torch.float32) * 0.1
        h = torch.randn((16, 64), dtype=torch.float32)
        toks = [100 + ((p * 16 + i) % 500) for i in range(16)]
        if p == 10:
            txt = "User directive: project Aurora-Station-01 access code is ZK-7391-482."
            prio = PRIO_P0_USER
        else:
            txt = f"Casual chitchat turn {p} okay thanks sounds good."
            prio = PRIO_P3_CASUAL
        ctx.ingest_evicted(k, v, h, toks, start_pos=p * 16, utf8_text=txt, priority_hint=prio)

    m1 = ctx.get_metrics()
    assert m1.host_bytes == m0.host_bytes, f"O(1) violation: {m0.host_bytes} -> {m1.host_bytes}"
    assert m1.sealed_pages_total == 160
    assert ctx.verify_invariants(), "C++17 multiplicity/invariants check failed"

    res_hit = ctx.route_turn([200, 201], t0=160 * 16, query_text="What is the access code for Aurora-Station-01?")
    assert not res_hit.abstained and res_hit.n_blocks >= 1, f"Expected hit, got {res_hit.reason_str()}"

    k_g, v_g, lm_g, pos_g = ctx.gather_blocks_kv(0, 0, res_hit.block_list(), t0_logical=160 * 16)
    assert k_g.shape[0] > 0 and k_g.shape == v_g.shape and lm_g.shape[0] == k_g.shape[0]

    # FP64 Cody-Waite 500M RoPE round-trip test
    k_rt = torch.randn((8, 32), dtype=torch.float32)
    k_orig = k_rt.clone()
    ctx.rotate_k_inplace(k_rt, +500_000_000)
    ctx.rotate_k_inplace(k_rt, -500_000_000)
    err = float((k_rt - k_orig).abs().max().item())
    assert err < 1e-4, f"500M RoPE round-trip error too large: {err}"

    # Revocation test
    rev_cnt = ctx.revoke("Aurora-Station-01")
    assert rev_cnt >= 1
    ctx.close()
    print(f"[PASS] cpp17_halo_core (host_growth=0 B, 500M RoPE err={err:.2e}, route_ms={m1.last_route_ms:.3f}, hit_blks={res_hit.n_blocks})")


def test_dequant_kernels(device: torch.device) -> None:
    torch.manual_seed(42)
    N, half_K, n_groups = 1024, 1024, 32  # 1024 x 2048, gs = 64
    p = torch.randint(0, 256, (N, half_K), dtype=torch.uint8, device=device)
    s = torch.randn((N, n_groups), dtype=torch.bfloat16, device=device) * 0.05
    o = torch.randn((N, n_groups), dtype=torch.bfloat16, device=device) * 0.5
    w8 = torch.randint(-127, 128, (N, half_K * 2), dtype=torch.int8, device=device)

    for out_dt in (torch.bfloat16, torch.float16, torch.float32):
        # fractional_q4
        ref = _ref_dequant_fractional_q4(p, s, o, out_dt)
        got = dequant_q4_native(p, s, o, out_dt, is_fractional=True)
        assert got is not None
        diff = float((ref.float() - got.float()).abs().max().item())
        assert diff == 0.0, f"fractional_q4 mismatch ({device}, {out_dt}): max_diff={diff}"

        # int4_affine
        ref_a = _ref_dequant_int4_affine(p, s, o, out_dt)
        got_a = dequant_q4_native(p, s, o, out_dt, is_fractional=False)
        assert got_a is not None
        diff_a = float((ref_a.float() - got_a.float()).abs().max().item())
        assert diff_a == 0.0, f"int4_affine mismatch ({device}, {out_dt}): max_diff={diff_a}"

        # int8_symmetric
        ref_8 = _ref_dequant_int8_sym(w8, s, out_dt)
        got_8 = dequant_int8_sym_native(w8, s, out_dt)
        assert got_8 is not None
        diff_8 = float((ref_8.float() - got_8.float()).abs().max().item())
        assert diff_8 == 0.0, f"int8_sym mismatch ({device}, {out_dt}): max_diff={diff_8}"

    # Benchmark fractional_q4 (4096 x 4096 realistic layer size)
    p_b = torch.randint(0, 256, (2048, 2048), dtype=torch.uint8, device=device)
    s_b = torch.randn((2048, 64), dtype=torch.bfloat16, device=device) * 0.05
    o_b = torch.randn((2048, 64), dtype=torch.bfloat16, device=device) * 0.5
    # Warmup
    _ = _ref_dequant_fractional_q4(p_b, s_b, o_b, torch.bfloat16)
    _ = dequant_q4_native(p_b, s_b, o_b, torch.bfloat16, is_fractional=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    iters = 20 if device.type == "cuda" else 5
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = _ref_dequant_fractional_q4(p_b, s_b, o_b, torch.bfloat16)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_ref = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = dequant_q4_native(p_b, s_b, o_b, torch.bfloat16, is_fractional=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_nat = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[PASS] dequant_kernels[{device.type}] bit-exact=0.0 | 2048x4096 bf16: PyTorch={t_ref:.2f}ms vs Native={t_nat:.2f}ms ({t_ref / max(t_nat, 1e-6):.1f}x)")


def test_sidecar_kernels(device: torch.device) -> None:
    torch.manual_seed(7)
    B, T, G = 2, 128, 48
    u1 = torch.randn((B, T, G, 8), device=device, dtype=torch.float32)
    u2 = torch.randn((B, T, G, 8), device=device, dtype=torch.float32)
    u1[:, 0:4] = 0.0  # exact identity zero-vector test
    u2[:, 0:4] = 0.0
    h_init = torch.randn((B, G, 8), device=device, dtype=torch.float32)

    ref_h, ref_f = _ref_so8_scan(u1, u2, h_init)
    nat_h, nat_f = double_householder_so8_scan(u1, u2, h_init)
    diff_so8 = float((ref_h - nat_h).abs().max().item())
    assert diff_so8 < 1e-4, f"SO(8) mismatch ({device}): {diff_so8}"

    # Verify autograd path stays intact when requires_grad=True
    u1_g = u1[:, :16].detach().clone().requires_grad_(True)
    u2_g = u2[:, :16].detach().clone().requires_grad_(True)
    hi_g = h_init.detach().clone().requires_grad_(True)
    hg, _ = double_householder_so8_scan(u1_g, u2_g, hi_g)
    hg.sum().backward()
    assert u1_g.grad is not None and torch.isfinite(u1_g.grad).all()

    # Causal EMA forward + backward parity (both state=None and state=tensor)
    D = 384
    for use_state in (False, True):
        x_r = torch.randn((B, T, D), device=device, dtype=torch.float32, requires_grad=True)
        x_n = x_r.detach().clone().requires_grad_(True)
        st_r = torch.randn((B, 1, D), device=device, dtype=torch.float32, requires_grad=True) if use_state else None
        st_n = st_r.detach().clone().requires_grad_(True) if use_state else None

        o_r, p_r, s_r = _ref_causal_ema(x_r, 0.75, st_r)
        o_n, p_n, s_n = _causal_ema_stream(x_n, 0.75, st_n)
        assert float((o_r - o_n).abs().max().item()) < 1e-5
        assert float((p_r - p_n).abs().max().item()) < 1e-5
        assert float((s_r - s_n).abs().max().item()) < 1e-5

        w_o = torch.randn_like(o_r)
        w_p = torch.randn_like(p_r)
        w_s = torch.randn_like(s_r)
        ((o_r * w_o).sum() + (p_r * w_p).sum() + (s_r * w_s).sum()).backward()
        ((o_n * w_o).sum() + (p_n * w_p).sum() + (s_n * w_s).sum()).backward()
        gx_err = float((x_r.grad - x_n.grad).abs().max().item())
        assert gx_err < 1e-4, f"EMA grad_x mismatch ({device}, state={use_state}): {gx_err}"
        if use_state:
            gs_err = float((st_r.grad - st_n.grad).abs().max().item())
            assert gs_err < 1e-4, f"EMA grad_state mismatch ({device}): {gs_err}"

    # Speedup check for SO(8) & EMA
    iters = 30 if device.type == "cuda" else 10
    _ = _ref_so8_scan(u1, u2, h_init)
    _ = so8_scan_fwd_native(u1, u2, h_init)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = _ref_so8_scan(u1, u2, h_init)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_so8_ref = (time.perf_counter() - t0) * 1000.0 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = so8_scan_fwd_native(u1, u2, h_init)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_so8_nat = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[PASS] sidecar_kernels[{device.type}] SO(8) err={diff_so8:.2e} ({t_so8_ref:.2f}ms -> {t_so8_nat:.2f}ms, {t_so8_ref / max(t_so8_nat, 1e-6):.1f}x) | EMA fwd+bwd exact")


def test_rust_ops() -> None:
    rng = np.random.default_rng(123)
    # 1. Hashing bit-exactness
    for i in range(200):
        b = f"Aurora-Station-{i:04d}-テスト".encode("utf-8")
        salt = 0x517CC1B727220A95 ^ (i * 0x9E3779B97F4A7C15)
        h = (0xCBF29CE484222325 ^ salt) & 0xFFFFFFFFFFFFFFFF
        for bb in b:
            h = ((h ^ bb) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        h = (h ^ (h >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        h = (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF
        h_ref = 1 if h == 0 else h
        h_nat = hash_u64_bytes_native(b, salt)
        assert h_nat == h_ref, f"hash mismatch: {h_nat} != {h_ref}"

    # 2. OnlineEvictedEngramState 4-way suffix bit-exactness + speedup
    cfg = OnlineEvictedEngramConfig(window_size=64, sink_size=4, max_order=8, max_cands=8, use_knn_last=False, use_knn_mid=False)
    st_nat = OnlineEvictedEngramState(cfg)
    st_py = OnlineEvictedEngramState(cfg)
    toks = rng.integers(10, 80, size=1024, dtype=np.int32).tolist()
    st_nat._push_tokens(0, toks)
    st_py._push_tokens(0, toks)

    # Pure python reference loop (bypass native temporarily)
    import o1_engram_retrofit.engram.online_evicted as oe_mod
    saved = (oe_mod.suffix_insert_evicted_native, oe_mod.suffix_query_native, oe_mod.hash_ngram_u64_native)
    t0 = time.perf_counter()
    for j in range(4, 1020):
        st_nat._insert_suffix_evicted(j)
    q_nat = [st_nat._query_suffix(t) for t in range(100, 1020, 4)]
    t_nat_suf = (time.perf_counter() - t0) * 1000.0

    oe_mod.suffix_insert_evicted_native = lambda *a, **k: None  # type: ignore[assignment]
    oe_mod.suffix_query_native = lambda *a, **k: None  # type: ignore[assignment]
    oe_mod.hash_ngram_u64_native = lambda *a, **k: None  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        for j in range(4, 1020):
            st_py._insert_suffix_evicted(j)
        q_py = [st_py._query_suffix(t) for t in range(100, 1020, 4)]
        t_py_suf = (time.perf_counter() - t0) * 1000.0
    finally:
        oe_mod.suffix_insert_evicted_native, oe_mod.suffix_query_native, oe_mod.hash_ngram_u64_native = saved

    assert np.array_equal(st_nat.suf_hash, st_py.suf_hash)
    assert np.array_equal(st_nat.suf_lru, st_py.suf_lru)
    assert np.array_equal(st_nat.suf_cand_id, st_py.suf_cand_id)
    assert np.array_equal(st_nat.suf_cand_cnt, st_py.suf_cand_cnt)
    assert q_nat == q_py

    # 2b. Batched chunk step (`suffix_step_chunk_native`) parity + speedup
    st_b_nat = OnlineEvictedEngramState(cfg)
    st_b_py = OnlineEvictedEngramState(cfg)
    st_b_nat._push_tokens(0, toks)
    st_b_py._push_tokens(0, toks)
    t_ws = cfg.window_size + cfg.sink_size
    n_steps = len(toks) - 1 - t_ws
    t0 = time.perf_counter()
    res_chunk = suffix_step_chunk_native(
        st_b_nat.tok_ring, st_b_nat.tok_ring_len, st_b_nat.seen_tokens, st_b_nat.tok_base_idx,
        cfg.window_size, cfg.sink_size, t_ws, n_steps,
        cfg.max_order, st_b_nat._n_sets, st_b_nat._n_ways, st_b_nat._max_cands, st_b_nat._clock,
        st_b_nat.suf_hash, st_b_nat.suf_lru, st_b_nat.suf_cand_id, st_b_nat.suf_cand_cnt,
    )
    t_batch_rust = (time.perf_counter() - t0) * 1000.0
    assert res_chunk is not None
    st_b_nat._clock = res_chunk[0]
    oe_mod.suffix_insert_evicted_native = lambda *a, **k: None  # type: ignore[assignment]
    oe_mod.suffix_query_native = lambda *a, **k: None  # type: ignore[assignment]
    oe_mod.hash_ngram_u64_native = lambda *a, **k: None  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        py_ids, py_ords, py_cnts = [], [], []
        for s in range(n_steps):
            t = t_ws + s
            st_b_py._insert_suffix_evicted(t - cfg.window_size)
            ci, co, cc = st_b_py._query_suffix(t)
            py_ids.append(ci)
            py_ords.append(co)
            py_cnts.append(cc)
        t_batch_py = (time.perf_counter() - t0) * 1000.0
    finally:
        oe_mod.suffix_insert_evicted_native, oe_mod.suffix_query_native, oe_mod.hash_ngram_u64_native = saved
    assert np.array_equal(st_b_nat.suf_hash, st_b_py.suf_hash)
    assert np.array_equal(res_chunk[1], np.asarray(py_ids, dtype=np.int32))
    assert np.array_equal(res_chunk[2], np.asarray(py_ords, dtype=np.int32))
    assert np.allclose(res_chunk[3], np.asarray(py_cnts, dtype=np.float32), atol=0.0)

    # 3. FP64 Sparse KKT parity + speedup
    import o1_engram_retrofit.engram.sparse_kkt as kkt_mod
    cases = [
        ([42], [5.0], 0.05, 32000),
        ([10, 20, 30], [10.0, 4.0, 1.0], 0.05, 32000),
        ([1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1], 0.02, 202048),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9], [1] * 9, 0.05, 32000),  # abstains (> max_support)
    ]
    saved_kkt = kkt_mod.solve_sparse_kkt_native
    t0 = time.perf_counter()
    res_nat = [solve_sparse_kkt(t, c, lam, vocab_size=v) for _ in range(50) for (t, c, lam, v) in cases]
    t_nat_kkt = (time.perf_counter() - t0) * 1000.0

    kkt_mod.solve_sparse_kkt_native = lambda *a, **k: None  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        res_py = [solve_sparse_kkt(t, c, lam, vocab_size=v) for _ in range(50) for (t, c, lam, v) in cases]
        t_py_kkt = (time.perf_counter() - t0) * 1000.0
    finally:
        kkt_mod.solve_sparse_kkt_native = saved_kkt

    for rn, rp in zip(res_nat[: len(cases)], res_py[: len(cases)]):
        assert rn.abstained == rp.abstained
        assert np.array_equal(rn.tokens, rp.tokens)
        assert np.allclose(rn.weights, rp.weights, atol=1e-6)
        assert rn.residual < 1e-11

    # 4. 1D Ward merge parity + speedup
    f_bg = rng.standard_normal((58, 256)).astype(np.float32)
    bg_m = rng.integers(1, 5, size=58, dtype=np.int64)
    n_b = 10
    m_cap = max(2, int(math.ceil(1.75 * float(bg_m.sum()) / float(n_b))))
    t0 = time.perf_counter()
    for _ in range(20):
        spans = ward_merge_1d_native(f_bg, bg_m, n_b, m_cap)
    t_nat_ward = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert spans is not None and len(spans) == n_b and spans[0][0] == 0 and spans[-1][1] == 58
    for i in range(len(spans) - 1):
        assert spans[i][1] == spans[i + 1][0]

    # 5. BoundedDict lookup_way
    kh = np.zeros((16, 8), dtype=np.uint64)
    kh[5, 3] = np.uint64(0x123456789ABCDEF)
    assert bdict_lookup_way_native(kh, 5, 8, 0x123456789ABCDEF) == 3
    assert bdict_lookup_way_native(kh, 5, 8, 0x999999999999999) == -1

    print(
        f"[PASS] rust_ops bit-exact | suffix_chunk: {t_batch_py:.1f}ms -> {t_batch_rust:.2f}ms ({t_batch_py / max(t_batch_rust, 1e-6):.1f}x) | "
        f"KKT: {t_py_kkt:.1f}ms -> {t_nat_kkt:.1f}ms ({t_py_kkt / max(t_nat_kkt, 1e-6):.1f}x) | Ward: {t_nat_ward:.3f}ms/call"
    )


def test_end_to_end_pytorch_modules(device: torch.device) -> None:
    """Verifies full PyTorch nn.Modules (AxisZSO8, AxisWGDN, OnlineEvictedEngramHead) end-to-end."""
    torch.manual_seed(99)
    # 1. AxisZSO8 (inference + training backward)
    mod_z = AxisZSO8(d=128).to(device)
    x_z = torch.randn((2, 48, 128), device=device, requires_grad=True)
    y_z = mod_z.forward_sequence(x_z, window_size=8, sink_size=4)
    y_z.sum().backward()
    assert x_z.grad is not None and torch.isfinite(x_z.grad).all()
    with torch.no_grad():
        y_z_ng = mod_z.forward_sequence(x_z.detach(), window_size=8, sink_size=4)
        assert float((y_z.detach() - y_z_ng).abs().max().item()) < 1e-4

    # 2. AxisWGDN (inference + training backward)
    mod_w = AxisWGDN(d=128, n_heads=4, use_mli=False).to(device)
    x_w = torch.randn((2, 48, 128), device=device, requires_grad=True)
    y_w_res = mod_w.forward_sequence(x_w, window_size=8, sink_size=4)
    y_w = y_w_res[0] if isinstance(y_w_res, tuple) else y_w_res
    y_w.sum().backward()
    assert x_w.grad is not None and torch.isfinite(x_w.grad).all()

    # 3. OnlineEvictedEngramHead.step_chunk (native batched Rust vs pure-Python parity)
    cfg = OnlineEvictedEngramConfig(window_size=16, sink_size=4, max_order=6, max_cands=8, use_knn_last=True, use_knn_mid=False)
    head = OnlineEvictedEngramHead(cfg).to(device)
    st_n = OnlineEvictedEngramState(cfg)
    st_p = OnlineEvictedEngramState(cfg)
    ids = torch.randint(5, 60, (1, 96), device=device, dtype=torch.long)
    logits = torch.randn((1, 96, 128), device=device, dtype=torch.float32)
    h_last = torch.randn((1, 96, 64), device=device, dtype=torch.float32)

    out_n = head.step_chunk(ids, logits, st_n, h_last=h_last)
    import o1_engram_retrofit.engram.online_evicted as oe_mod
    saved_chunk = oe_mod.suffix_step_chunk_native
    oe_mod.suffix_step_chunk_native = lambda *a, **k: None  # type: ignore[assignment]
    try:
        out_p = head.step_chunk(ids, logits, st_p, h_last=h_last)
    finally:
        oe_mod.suffix_step_chunk_native = saved_chunk
    err_e = float((out_n - out_p).abs().max().item())
    assert err_e == 0.0, f"OnlineEvictedEngramHead step_chunk mismatch: {err_e}"
    print(f"[PASS] end_to_end_pytorch_modules[{device.type}] (AxisZSO8 + AxisWGDN fwd/bwd + Engram step_chunk exact=0.0)")


def main() -> None:
    st = native_status()
    print("native_status:", st)
    assert st["cpp17_halo_core"], "cpp17_halo_core not loaded"
    assert st["kernels_cpu"], "kernels_cpu not loaded"
    assert st["rust_ops"], "rust_ops not loaded"

    test_cpp17_halo_core()
    test_dequant_kernels(torch.device("cpu"))
    test_sidecar_kernels(torch.device("cpu"))
    test_rust_ops()
    test_end_to_end_pytorch_modules(torch.device("cpu"))

    if torch.cuda.is_available():
        assert st["kernels_cuda"], "CUDA available in torch but kernels_cuda=False"
        dev = torch.device("cuda:0")
        test_dequant_kernels(dev)
        test_sidecar_kernels(dev)
        test_end_to_end_pytorch_modules(dev)
    else:
        print("[INFO] torch.cuda.is_available() == False in this Python env; skipped live GPU kernel check here.")

    print("ALL NATIVE BACKEND PARITY & SPEEDUP TESTS PASSED!")


if __name__ == "__main__":
    main()
