"""Zero-copy ctypes bindings for the pure-std Rust native crate (`noesis_halo_rust`).

Accelerates strict-O(1) CPU hot paths with bit-exact parity:
  1. FNV-1a + SplitMix64 64-bit hashing (`hash_u64_bytes_native`, `hash_ngram_u64_native`)
  2. Online Evicted Engram 4-way set-associative suffix insert / query (`suffix_insert_evicted_native`, `suffix_query_native`)
  3. Exact FP64 log-space Sparse KKT solver over |S| <= 8 (`solve_sparse_kkt_native`)
  4. 1D contiguous Ward greedy merging for Pyramid KV coarsening (`ward_merge_1d_native`)
  5. 8-way set-associative BoundedDict way lookup (`bdict_lookup_way_native`)
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from o1_engram_retrofit.native._loader import load_native_library

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_INIT = False


def get_rust_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH, _LIB_INIT
    if _LIB_INIT:
        return _LIB
    _LIB_INIT = True
    lib, path = load_native_library("noesis_halo_rust")
    _LIB_PATH = path
    if lib is None:
        _LIB = None
        return None

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_f64 = ctypes.c_double
    c_sz = ctypes.c_size_t

    lib.nh_hash_u64_bytes.argtypes = [ctypes.c_char_p, c_sz, c_u64]
    lib.nh_hash_u64_bytes.restype = c_u64

    lib.nh_hash_ngram_u64.argtypes = [c_vp, c_i64, c_i32, c_i32]
    lib.nh_hash_ngram_u64.restype = c_u64

    lib.nh_suffix_insert_evicted.argtypes = [
        c_vp, c_i32, c_i64, c_i64, c_i64, c_i64,
        c_i32, c_i32, c_i32, c_i32, c_u32,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.nh_suffix_insert_evicted.restype = c_u32

    lib.nh_suffix_query.argtypes = [
        c_vp, c_i32, c_i64, c_i64,
        c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
    ]
    lib.nh_suffix_query.restype = None

    lib.nh_suffix_step_chunk.argtypes = [
        c_vp, c_i32, c_i64, c_i64, c_i64, c_i64, c_i64, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_u32,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
    ]
    lib.nh_suffix_step_chunk.restype = c_u32

    lib.nh_solve_sparse_kkt_f64.argtypes = [
        c_vp, c_vp, c_vp, c_i32, c_f64, c_f64, c_i32, c_i32,
        c_vp, c_vp, ctypes.POINTER(c_f64), ctypes.POINTER(c_i32), ctypes.POINTER(c_f64),
    ]
    lib.nh_solve_sparse_kkt_f64.restype = c_i32

    lib.nh_ward_merge_1d_f32.argtypes = [
        c_vp, c_vp, c_i32, c_i32, c_i32, c_i64, c_vp, c_vp,
    ]
    lib.nh_ward_merge_1d_f32.restype = c_i32

    lib.nh_bdict_lookup_way.argtypes = [c_vp, c_sz, c_sz, c_u64]
    lib.nh_bdict_lookup_way.restype = c_i32

    _LIB = lib
    return _LIB


def rust_ops_available() -> bool:
    return get_rust_lib() is not None


def hash_u64_bytes_native(data: bytes, salt: int = 0x9E3779B97F4A7C15) -> int | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    return int(lib.nh_hash_u64_bytes(data, len(data), int(salt) & 0xFFFFFFFFFFFFFFFF))


def hash_ngram_u64_native(toks: np.ndarray, start: int, length: int, ring_len: int) -> int | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    return int(lib.nh_hash_ngram_u64(ctypes.c_void_p(toks.ctypes.data), int(start), int(length), int(ring_len)))


def suffix_insert_evicted_native(
    tok_ring: np.ndarray,
    ring_len: int,
    seen_tokens: int,
    tok_base_idx: int,
    sink_size: int,
    j: int,
    max_order: int,
    n_sets: int,
    n_ways: int,
    max_cands: int,
    clock_in: int,
    suf_hash: np.ndarray,
    suf_lru: np.ndarray,
    suf_cand_id: np.ndarray,
    suf_cand_cnt: np.ndarray,
) -> int | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    return int(lib.nh_suffix_insert_evicted(
        ctypes.c_void_p(tok_ring.ctypes.data),
        int(ring_len), int(seen_tokens), int(tok_base_idx), int(sink_size), int(j),
        int(max_order), int(n_sets), int(n_ways), int(max_cands), int(clock_in) & 0xFFFFFFFF,
        ctypes.c_void_p(suf_hash.ctypes.data),
        ctypes.c_void_p(suf_lru.ctypes.data),
        ctypes.c_void_p(suf_cand_id.ctypes.data),
        ctypes.c_void_p(suf_cand_cnt.ctypes.data),
    ))


def suffix_query_native(
    tok_ring: np.ndarray,
    ring_len: int,
    tok_base_idx: int,
    t: int,
    max_order: int,
    n_sets: int,
    n_ways: int,
    max_cands: int,
    suf_hash: np.ndarray,
    suf_cand_id: np.ndarray,
    suf_cand_cnt: np.ndarray,
) -> tuple[list[int], list[int], list[float]] | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    out_ids = np.empty((max_cands,), dtype=np.int32)
    out_ords = np.empty((max_cands,), dtype=np.int32)
    out_cnts = np.empty((max_cands,), dtype=np.float32)
    lib.nh_suffix_query(
        ctypes.c_void_p(tok_ring.ctypes.data),
        int(ring_len), int(tok_base_idx), int(t),
        int(max_order), int(n_sets), int(n_ways), int(max_cands),
        ctypes.c_void_p(suf_hash.ctypes.data),
        ctypes.c_void_p(suf_cand_id.ctypes.data),
        ctypes.c_void_p(suf_cand_cnt.ctypes.data),
        ctypes.c_void_p(out_ids.ctypes.data),
        ctypes.c_void_p(out_ords.ctypes.data),
        ctypes.c_void_p(out_cnts.ctypes.data),
    )
    return out_ids.tolist(), out_ords.tolist(), out_cnts.tolist()


def suffix_step_chunk_native(
    tok_ring: np.ndarray,
    ring_len: int,
    seen_tokens: int,
    tok_base_idx: int,
    window_size: int,
    sink_size: int,
    t_start: int,
    n_steps: int,
    max_order: int,
    n_sets: int,
    n_ways: int,
    max_cands: int,
    clock_in: int,
    suf_hash: np.ndarray,
    suf_lru: np.ndarray,
    suf_cand_id: np.ndarray,
    suf_cand_cnt: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray] | None:
    lib = get_rust_lib()
    if lib is None or n_steps <= 0:
        return None
    out_ids = np.empty((n_steps, max_cands), dtype=np.int32)
    out_ords = np.empty((n_steps, max_cands), dtype=np.int32)
    out_cnts = np.empty((n_steps, max_cands), dtype=np.float32)
    clk = int(lib.nh_suffix_step_chunk(
        ctypes.c_void_p(tok_ring.ctypes.data),
        int(ring_len), int(seen_tokens), int(tok_base_idx),
        int(window_size), int(sink_size), int(t_start), int(n_steps),
        int(max_order), int(n_sets), int(n_ways), int(max_cands),
        int(clock_in) & 0xFFFFFFFF,
        ctypes.c_void_p(suf_hash.ctypes.data),
        ctypes.c_void_p(suf_lru.ctypes.data),
        ctypes.c_void_p(suf_cand_id.ctypes.data),
        ctypes.c_void_p(suf_cand_cnt.ctypes.data),
        ctypes.c_void_p(out_ids.ctypes.data),
        ctypes.c_void_p(out_ords.ctypes.data),
        ctypes.c_void_p(out_cnts.ctypes.data),
    ))
    return clk, out_ids, out_ords, out_cnts


def solve_sparse_kkt_native(
    t: np.ndarray,
    c: np.ndarray,
    lq_s: np.ndarray,
    lq_out: float,
    l1_lambda: float,
    max_support: int,
    n_iters: int,
) -> tuple[np.ndarray, np.ndarray, float, bool, float] | None:
    lib = get_rust_lib()
    if lib is None or t.size > 16:
        return None
    t_c = np.ascontiguousarray(t, dtype=np.int64)
    c_c = np.ascontiguousarray(c, dtype=np.float64)
    lq_c = np.ascontiguousarray(lq_s, dtype=np.float64)
    k = int(t_c.size)
    out_tok = np.empty((max(1, k),), dtype=np.uint32)
    out_w = np.empty((max(1, k),), dtype=np.float32)
    mu_out = ctypes.c_double(0.0)
    abst_out = ctypes.c_int32(0)
    res_out = ctypes.c_double(0.0)
    n_kept = int(lib.nh_solve_sparse_kkt_f64(
        ctypes.c_void_p(t_c.ctypes.data),
        ctypes.c_void_p(c_c.ctypes.data),
        ctypes.c_void_p(lq_c.ctypes.data),
        k, float(lq_out), float(l1_lambda), int(max_support), int(n_iters),
        ctypes.c_void_p(out_tok.ctypes.data),
        ctypes.c_void_p(out_w.ctypes.data),
        ctypes.byref(mu_out),
        ctypes.byref(abst_out),
        ctypes.byref(res_out),
    ))
    if n_kept < 0:
        return None
    return out_tok[:n_kept].copy(), out_w[:n_kept].copy(), float(mu_out.value), bool(abst_out.value), float(res_out.value)


def ward_merge_1d_native(
    f_bg_np: np.ndarray,
    bg_m_np: np.ndarray,
    n_b: int,
    m_cap: int,
) -> list[tuple[int, int]] | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    f_c = np.ascontiguousarray(f_bg_np, dtype=np.float32)
    m_c = np.ascontiguousarray(bg_m_np, dtype=np.int64)
    m, fdim = f_c.shape
    cap = max(int(n_b), int(m))
    out_s = np.empty((cap,), dtype=np.int32)
    out_e = np.empty((cap,), dtype=np.int32)
    n_out = int(lib.nh_ward_merge_1d_f32(
        ctypes.c_void_p(f_c.ctypes.data),
        ctypes.c_void_p(m_c.ctypes.data),
        int(m), int(fdim), int(n_b), int(m_cap),
        ctypes.c_void_p(out_s.ctypes.data),
        ctypes.c_void_p(out_e.ctypes.data),
    ))
    if n_out < 0:
        return None
    return [(int(out_s[i]), int(out_e[i])) for i in range(n_out)]


def bdict_lookup_way_native(key_hash: np.ndarray, set_idx: int, n_ways: int, h64: int) -> int | None:
    lib = get_rust_lib()
    if lib is None:
        return None
    return int(lib.nh_bdict_lookup_way(
        ctypes.c_void_p(key_hash.ctypes.data),
        int(set_idx),
        int(n_ways),
        int(h64) & 0xFFFFFFFFFFFFFFFF,
    ))
