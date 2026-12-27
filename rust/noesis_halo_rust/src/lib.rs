// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// Pure-std Rust native hot-path kernels for Noesis-Halo (zero external crates, C ABI):
//   1. Bit-exact FNV-1a + SplitMix64 hashing (`nh_hash_u64_bytes`, `nh_hash_ngram_u64`)
//   2. Online Evicted Engram 4-way set-associative suffix insert / query (`nh_suffix_*`)
//   3. Exact FP64 log-space Sparse KKT solver over |S| <= 8 (`nh_solve_sparse_kkt_f64`)
//   4. 1D contiguous Ward greedy merging for Pyramid KV coarsening (`nh_ward_merge_1d_f32`)
//   5. 8-way set-associative BoundedDict lookup (`nh_bdict_lookup_way`)

use std::slice;

#[inline]
fn splitmix64_finalize(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x = x ^ (x >> 31);
    if x == 0 { 1 } else { x }
}

/// Bit-exact with `o1_engram_retrofit.cache.bounded_dict.hash_u64_bytes`.
#[no_mangle]
pub unsafe extern "C" fn nh_hash_u64_bytes(data: *const u8, len: usize, salt: u64) -> u64 {
    let bytes = if data.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    };
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ salt;
    for &b in bytes {
        h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01B3);
    }
    splitmix64_finalize(h)
}

#[inline]
fn hash_ngram_slice(tok_ring: &[i32], start: i64, length: usize, ring_len: i64) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for i in 0..length {
        let idx = (start + (i as i64)).rem_euclid(ring_len) as usize;
        let v = (tok_ring[idx] as u32) as u64;
        h = (h ^ v.wrapping_add(0x9E37_79B9)).wrapping_mul(0x0100_0000_01B3);
    }
    splitmix64_finalize(h)
}

/// Bit-exact with `o1_engram_retrofit.engram.online_evicted._hash_ngram_u64`.
#[no_mangle]
pub unsafe extern "C" fn nh_hash_ngram_u64(
    tok_ring: *const i32,
    start: i64,
    length: i32,
    ring_len: i32,
) -> u64 {
    if tok_ring.is_null() || length <= 0 || ring_len <= 0 {
        return 1;
    }
    let toks = slice::from_raw_parts(tok_ring, ring_len as usize);
    hash_ngram_slice(toks, start, length as usize, ring_len as i64)
}

/// Exact in-place 4-way set-associative suffix insert matching `OnlineEvictedEngramState._insert_suffix_evicted`.
/// Returns updated 32-bit LRU clock.
#[no_mangle]
pub unsafe extern "C" fn nh_suffix_insert_evicted(
    tok_ring: *const i32,
    ring_len: i32,
    seen_tokens: i64,
    tok_base_idx: i64,
    sink_size: i64,
    j: i64,
    max_order: i32,
    n_sets: i32,
    n_ways: i32,
    max_cands: i32,
    clock_in: u32,
    suf_hash: *mut u64,
    suf_lru: *mut u32,
    suf_cand_id: *mut i32,
    suf_cand_cnt: *mut u16,
) -> u32 {
    if j < sink_size || j + 1 >= seen_tokens || tok_ring.is_null() || ring_len <= 0 {
        return clock_in;
    }
    let rl = ring_len as i64;
    let toks = slice::from_raw_parts(tok_ring, ring_len as usize);
    let nxt = toks[(j + 1).rem_euclid(rl) as usize];
    let clock = clock_in.wrapping_add(1);

    let n_ord = max_order as usize;
    let ns = n_sets as usize;
    let nw = n_ways as usize;
    let mc = max_cands as usize;
    let set_mask = (ns - 1) as u64;

    let sh = slice::from_raw_parts_mut(suf_hash, n_ord * ns * nw);
    let sl = slice::from_raw_parts_mut(suf_lru, n_ord * ns * nw);
    let cid = slice::from_raw_parts_mut(suf_cand_id, n_ord * ns * nw * mc);
    let ccnt = slice::from_raw_parts_mut(suf_cand_cnt, n_ord * ns * nw * mc);

    for n in 1..=n_ord {
        let start = j - (n as i64) + 1;
        if start < tok_base_idx {
            continue;
        }
        let oi = n - 1;
        let h64 = hash_ngram_slice(toks, start, n, rl);
        let s = (h64 & set_mask) as usize;
        let base_w = (oi * ns + s) * nw;

        let mut way: isize = -1;
        let mut empty_w: isize = -1;
        for w in 0..nw {
            let rh = sh[base_w + w];
            if rh == h64 {
                way = w as isize;
                break;
            }
            if rh == 0 && empty_w < 0 {
                empty_w = w as isize;
            }
        }
        let way_u = if way >= 0 {
            way as usize
        } else {
            let chosen = if empty_w >= 0 {
                empty_w as usize
            } else {
                let mut best_w = 0usize;
                let mut best_lru = sl[base_w];
                for w in 1..nw {
                    let v = sl[base_w + w];
                    if v < best_lru {
                        best_lru = v;
                        best_w = w;
                    }
                }
                best_w
            };
            sh[base_w + chosen] = h64;
            let cbase = (base_w + chosen) * mc;
            for k in 0..mc {
                cid[cbase + k] = -1;
                ccnt[cbase + k] = 0;
            }
            chosen
        };
        sl[base_w + way_u] = clock;

        let cbase = (base_w + way_u) * mc;
        let mut hit_k: isize = -1;
        let mut empty_k: isize = -1;
        for k in 0..mc {
            let id = cid[cbase + k];
            if id == nxt {
                hit_k = k as isize;
                break;
            }
            if id < 0 && empty_k < 0 {
                empty_k = k as isize;
            }
        }
        if hit_k >= 0 {
            let idx = cbase + (hit_k as usize);
            if ccnt[idx] < 65535 {
                ccnt[idx] += 1;
            }
        } else if empty_k >= 0 {
            let idx = cbase + (empty_k as usize);
            cid[idx] = nxt;
            ccnt[idx] = 1;
        } else {
            let mut min_k = 0usize;
            let mut min_v = ccnt[cbase];
            for k in 1..mc {
                let v = ccnt[cbase + k];
                if v < min_v {
                    min_v = v;
                    min_k = k;
                }
            }
            cid[cbase + min_k] = nxt;
            ccnt[cbase + min_k] = 1;
        }
    }
    clock
}

/// Exact 4-way set-associative suffix query matching `OnlineEvictedEngramState._query_suffix`.
#[no_mangle]
pub unsafe extern "C" fn nh_suffix_query(
    tok_ring: *const i32,
    ring_len: i32,
    tok_base_idx: i64,
    t: i64,
    max_order: i32,
    n_sets: i32,
    n_ways: i32,
    max_cands: i32,
    suf_hash: *const u64,
    suf_cand_id: *const i32,
    suf_cand_cnt: *const u16,
    out_ids: *mut i32,
    out_ords: *mut i32,
    out_cnts: *mut f32,
) {
    let mc = max_cands as usize;
    let o_ids = slice::from_raw_parts_mut(out_ids, mc);
    let o_ords = slice::from_raw_parts_mut(out_ords, mc);
    let o_cnts = slice::from_raw_parts_mut(out_cnts, mc);
    for i in 0..mc {
        o_ids[i] = 0;
        o_ords[i] = 0;
        o_cnts[i] = 0.0;
    }
    if tok_ring.is_null() || ring_len <= 0 || mc == 0 {
        return;
    }

    let rl = ring_len as i64;
    let toks = slice::from_raw_parts(tok_ring, ring_len as usize);
    let n_ord = max_order as usize;
    let ns = n_sets as usize;
    let nw = n_ways as usize;
    let set_mask = (ns - 1) as u64;

    let sh = slice::from_raw_parts(suf_hash, n_ord * ns * nw);
    let cid = slice::from_raw_parts(suf_cand_id, n_ord * ns * nw * mc);
    let ccnt = slice::from_raw_parts(suf_cand_cnt, n_ord * ns * nw * mc);

    let mut chosen_len: usize = 0;
    let mut pairs_buf: Vec<(i32, u16)> = Vec::with_capacity(mc);

    for n in (1..=n_ord).rev() {
        let start = t - (n as i64) + 1;
        if start < tok_base_idx {
            continue;
        }
        let oi = n - 1;
        let h64 = hash_ngram_slice(toks, start, n, rl);
        let s = (h64 & set_mask) as usize;
        let base_w = (oi * ns + s) * nw;

        let mut way: isize = -1;
        for w in 0..nw {
            if sh[base_w + w] == h64 {
                way = w as isize;
                break;
            }
        }
        if way < 0 {
            continue;
        }

        let cbase = (base_w + (way as usize)) * mc;
        pairs_buf.clear();
        for k in 0..mc {
            let id = cid[cbase + k];
            if id >= 0 {
                pairs_buf.push((id, ccnt[cbase + k]));
            }
        }
        // Stable descending sort by count (matches Python Timsort on `pairs.sort(key=lambda kv: kv[1], reverse=True)`)
        pairs_buf.sort_by(|a, b| b.1.cmp(&a.1));

        for &(tok_v, cnt_v) in &pairs_buf {
            let mut exists = false;
            for j in 0..chosen_len {
                if o_ids[j] == tok_v {
                    exists = true;
                    break;
                }
            }
            if !exists {
                o_ids[chosen_len] = tok_v;
                o_ords[chosen_len] = n as i32;
                o_cnts[chosen_len] = cnt_v as f32;
                chosen_len += 1;
                if chosen_len >= mc {
                    return;
                }
            }
        }
    }
}

/// Batched streaming chunk step: for each step `s` in `0..n_steps`, with logical position
/// `t = t_start + s`, inserts evicted token `j = t - window_size` and queries suffix at `t`.
/// Eliminates per-token Python->C FFI overhead. Returns updated 32-bit LRU clock.
#[no_mangle]
pub unsafe extern "C" fn nh_suffix_step_chunk(
    tok_ring: *const i32,
    ring_len: i32,
    seen_tokens: i64,
    tok_base_idx: i64,
    window_size: i64,
    sink_size: i64,
    t_start: i64,
    n_steps: i32,
    max_order: i32,
    n_sets: i32,
    n_ways: i32,
    max_cands: i32,
    clock_in: u32,
    suf_hash: *mut u64,
    suf_lru: *mut u32,
    suf_cand_id: *mut i32,
    suf_cand_cnt: *mut u16,
    out_ids: *mut i32,
    out_ords: *mut i32,
    out_cnts: *mut f32,
) -> u32 {
    if n_steps <= 0 {
        return clock_in;
    }
    let mc = max_cands as usize;
    let mut clk = clock_in;
    for s in 0..(n_steps as usize) {
        let t = t_start + (s as i64);
        let ev_j = t - window_size;
        clk = nh_suffix_insert_evicted(
            tok_ring,
            ring_len,
            seen_tokens,
            tok_base_idx,
            sink_size,
            ev_j,
            max_order,
            n_sets,
            n_ways,
            max_cands,
            clk,
            suf_hash,
            suf_lru,
            suf_cand_id,
            suf_cand_cnt,
        );
        let off = s * mc;
        nh_suffix_query(
            tok_ring,
            ring_len,
            tok_base_idx,
            t,
            max_order,
            n_sets,
            n_ways,
            max_cands,
            suf_hash,
            suf_cand_id,
            suf_cand_cnt,
            out_ids.add(off),
            out_ords.add(off),
            out_cnts.add(off),
        );
    }
    clk
}

// -------------------------------------------------------------------------
// Exact FP64 Log-Space Sparse KKT Solver over |S| <= 8 (zero heap alloc)
// -------------------------------------------------------------------------

#[inline]
fn lse_slice_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut m = f64::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut s = 0.0f64;
    for &v in vals {
        s += (v - m).exp();
    }
    m + s.ln()
}

#[inline]
fn compute_kkt_residual_inner(lq_s: &[f64], lq_out: f64, f: &[f64], w: &[f64], lam: f64) -> f64 {
    let k = lq_s.len();
    let mut buf = [0.0f64; 17];
    for i in 0..k {
        buf[i] = lq_s[i] + w[i];
    }
    let (log_z, p_out) = if lq_out.is_finite() {
        buf[k] = lq_out;
        let lz = lse_slice_f64(&buf[..=k]);
        (lz, (lq_out - lz).exp())
    } else {
        (lse_slice_f64(&buf[..k]), 0.0)
    };
    let mut sum_p = 0.0f64;
    let mut dual_err = 0.0f64;
    for i in 0..k {
        let pi = (buf[i] - log_z).exp();
        sum_p += pi;
        let gi = pi - f[i];
        let wi = w[i];
        let err = if wi > 1e-12 {
            (gi + lam).abs()
        } else if wi < -1e-12 {
            (gi - lam).abs()
        } else {
            (gi.abs() - lam).max(0.0)
        };
        if err > dual_err {
            dual_err = err;
        }
    }
    let primal_err = (sum_p + p_out - 1.0).abs();
    primal_err.max(dual_err)
}

/// Exact FP64 log-space Sparse KKT solver matching `o1_engram_retrofit.engram.sparse_kkt.solve_sparse_kkt`.
/// Returns number of active kept tokens (>= 0), or -1 on invalid input.
#[no_mangle]
pub unsafe extern "C" fn nh_solve_sparse_kkt_f64(
    targets: *const i64,
    counts: *const f64,
    lq_s_in: *const f64,
    n_targets: i32,
    lq_out: f64,
    l1_lambda: f64,
    max_support: i32,
    n_iters: i32,
    out_tokens: *mut u32,
    out_weights: *mut f32,
    out_mu: *mut f64,
    out_abstained: *mut i32,
    out_residual: *mut f64,
) -> i32 {
    if out_mu.is_null() || out_abstained.is_null() || out_residual.is_null() {
        return -1;
    }
    *out_mu = 0.0;
    *out_abstained = 0;
    *out_residual = 0.0;

    if n_targets <= 0 {
        return 0;
    }
    if n_targets > max_support || n_targets > 16 {
        *out_abstained = 1;
        return 0;
    }
    if targets.is_null() || counts.is_null() || lq_s_in.is_null() {
        return -1;
    }

    let k = n_targets as usize;
    let t_sl = slice::from_raw_parts(targets, k);
    let c_sl = slice::from_raw_parts(counts, k);
    let lq_s = slice::from_raw_parts(lq_s_in, k);

    let mut c_sum = 0.0f64;
    for &c in c_sl {
        c_sum += c;
    }
    if c_sum <= 0.0 {
        return 0;
    }

    let mut f = [0.0f64; 16];
    for i in 0..k {
        f[i] = c_sl[i] / c_sum;
    }
    let lam = l1_lambda;

    // 1. Analytical singleton shortcut
    if k == 1 {
        let qi = lq_s[0].exp();
        if lam <= 0.0 {
            *out_abstained = 1;
            return 0;
        }
        if qi >= 1.0 - lam || !lq_out.is_finite() || lam >= 1.0 {
            let z = [0.0f64; 1];
            *out_residual = compute_kkt_residual_inner(lq_s, lq_out, &f[..1], &z, lam);
            return 0;
        }
        let mu = lam.ln() - lq_out;
        let w0 = (1.0 - lam).ln() - lq_s[0] - mu;
        let w_arr = [w0];
        *out_mu = mu;
        *out_residual = compute_kkt_residual_inner(lq_s, lq_out, &f[..1], &w_arr, lam);
        if w0.abs() < 1e-7 {
            return 0;
        }
        *out_tokens = t_sl[0] as u32;
        *out_weights = w0 as f32;
        return 1;
    }

    // 2. General |S| <= 16 FP64 log-space bisection
    let mut lower = [0.0f64; 16];
    let mut ll = [f64::NEG_INFINITY; 16];
    let mut lu = [0.0f64; 16];
    let mut sum_lower = 0.0f64;
    for i in 0..k {
        let lo = (f[i] - lam).max(0.0);
        lower[i] = lo;
        sum_lower += lo;
        ll[i] = if lo > 0.0 { lo.ln() } else { f64::NEG_INFINITY };
        lu[i] = (f[i] + lam).ln();
    }

    let eval_f = |mu_val: f64| -> f64 {
        let mut buf = [0.0f64; 17];
        for i in 0..k {
            let v = (lq_s[i] + mu_val).clamp(ll[i], lu[i]);
            buf[i] = v;
        }
        if lq_out.is_finite() {
            buf[k] = lq_out + mu_val;
            lse_slice_f64(&buf[..=k])
        } else {
            lse_slice_f64(&buf[..k])
        }
    };

    let rem_mass = 1.0 - sum_lower;
    let mut w_full = [0.0f64; 16];
    let mu_star;
    if rem_mass <= 0.0 {
        mu_star = 0.0;
        for i in 0..k {
            w_full[i] = f[i].max(1e-300).ln() - lq_s[i];
        }
    } else {
        let mut mu_lo = (0.5 * rem_mass.max(1e-300)).ln();
        let mut has_fin = false;
        let mut max_hi = f64::NEG_INFINITY;
        for i in 0..k {
            if lq_s[i].is_finite() {
                let cand = lu[i] - lq_s[i];
                if !has_fin || cand > max_hi {
                    max_hi = cand;
                    has_fin = true;
                }
            }
        }
        let mut mu_hi = if has_fin {
            max_hi + 1.0
        } else if lq_out.is_finite() {
            -lq_out + 2.0
        } else {
            10.0
        };

        let mut step = 10.0f64;
        while eval_f(mu_lo) > 0.0 && mu_lo > -1e6 {
            mu_lo -= step;
            step *= 2.0;
        }
        step = 10.0f64;
        while eval_f(mu_hi) < 0.0 && mu_hi < 1e6 {
            mu_hi += step;
            step *= 2.0;
        }

        let mut lo = mu_lo;
        let mut hi = mu_hi;
        for _ in 0..n_iters {
            let mid = 0.5 * (lo + hi);
            if eval_f(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        mu_star = 0.5 * (lo + hi);
        for i in 0..k {
            let rf = lq_s[i] + mu_star;
            let p_log = rf.clamp(ll[i], lu[i]);
            let wi = p_log - rf;
            w_full[i] = if wi.abs() < 1e-11 { 0.0 } else { wi };
        }
    }

    *out_mu = mu_star;
    *out_residual = compute_kkt_residual_inner(lq_s, lq_out, &f[..k], &w_full[..k], lam);

    let mut kept = 0usize;
    let ot = slice::from_raw_parts_mut(out_tokens, k);
    let ow = slice::from_raw_parts_mut(out_weights, k);
    for i in 0..k {
        if w_full[i].abs() >= 1e-7 {
            ot[kept] = t_sl[i] as u32;
            ow[kept] = w_full[i] as f32;
            kept += 1;
        }
    }
    kept as i32
}

// -------------------------------------------------------------------------
// 1D Contiguous Phase-Aligned Ward Greedy Merging (matches pyramid_kv.py::_coarsen_4_to_1)
// -------------------------------------------------------------------------

/// Merges `m` contiguous items (`feats` [m, fdim] f32, `masses` [m] i64) down to `n_b` clusters.
/// Writes cluster inclusive-start / exclusive-end index ranges into `out_starts[0..n_out]` and
/// `out_ends[0..n_out]`. Returns `n_out` (<= n_b), or -1 on error.
#[no_mangle]
pub unsafe extern "C" fn nh_ward_merge_1d_f32(
    feats: *const f32,
    masses: *const i64,
    m: i32,
    fdim: i32,
    n_b: i32,
    m_cap: i64,
    out_starts: *mut i32,
    out_ends: *mut i32,
) -> i32 {
    if feats.is_null() || masses.is_null() || out_starts.is_null() || out_ends.is_null() {
        return -1;
    }
    if m <= 0 || fdim <= 0 || n_b <= 0 {
        return 0;
    }
    let mu = m as usize;
    let fu = fdim as usize;
    let nb = n_b as usize;

    let os = slice::from_raw_parts_mut(out_starts, nb.max(mu));
    let oe = slice::from_raw_parts_mut(out_ends, nb.max(mu));

    if mu <= nb {
        for i in 0..mu {
            os[i] = i as i32;
            oe[i] = (i + 1) as i32;
        }
        return m;
    }

    let f_in = slice::from_raw_parts(feats, mu * fu);
    let m_in = slice::from_raw_parts(masses, mu);
    let inv_fdim = 1.0f64 / (fu as f64);

    let mut cl_start: Vec<i32> = (0..m).collect();
    let mut cl_end: Vec<i32> = (1..=m).collect();
    let mut cl_mass: Vec<i64> = m_in.to_vec();
    let mut cl_vec: Vec<Vec<f32>> = (0..mu)
        .map(|i| f_in[i * fu..(i + 1) * fu].to_vec())
        .collect();

    let pair_cost = |va: &[f32], vb: &[f32], ma: i64, mb: i64| -> f64 {
        let mut d2 = 0.0f32;
        for j in 0..fu {
            let diff = va[j] - vb[j];
            d2 += diff * diff;
        }
        let d2_mean = (d2 as f64) * inv_fdim;
        (((ma * mb) as f64) / ((ma + mb) as f64)) * d2_mean
    };

    let mut costs: Vec<f64> = (0..mu - 1)
        .map(|i| pair_cost(&cl_vec[i], &cl_vec[i + 1], cl_mass[i], cl_mass[i + 1]))
        .collect();

    while cl_start.len() > nb {
        let n_pairs = costs.len();
        let mut best_p: isize = -1;
        let mut best_c = 1e30f64;

        for pi in 0..n_pairs {
            if cl_mass[pi] + cl_mass[pi + 1] <= m_cap {
                let cv = costs[pi];
                if cv < best_c {
                    best_c = cv;
                    best_p = pi as isize;
                }
            }
        }
        if best_p < 0 {
            for pi in 0..n_pairs {
                let cv = costs[pi];
                if cv < best_c {
                    best_c = cv;
                    best_p = pi as isize;
                }
            }
        }

        let bp = best_p as usize;
        let ma = cl_mass[bp];
        let mb = cl_mass[bp + 1];
        let mab = ma + mb;
        let fa = ma as f32;
        let fb = mb as f32;
        let inv_ab = 1.0f32 / (mab as f32);

        let right_vec = cl_vec.remove(bp + 1);
        let left_vec = &mut cl_vec[bp];
        for j in 0..fu {
            left_vec[j] = (left_vec[j] * fa + right_vec[j] * fb) * inv_ab;
        }

        cl_mass[bp] = mab;
        cl_mass.remove(bp + 1);
        cl_end[bp] = cl_end[bp + 1];
        cl_start.remove(bp + 1);
        cl_end.remove(bp + 1);
        costs.remove(bp);

        if bp > 0 {
            costs[bp - 1] = pair_cost(&cl_vec[bp - 1], &cl_vec[bp], cl_mass[bp - 1], cl_mass[bp]);
        }
        if bp < costs.len() {
            costs[bp] = pair_cost(&cl_vec[bp], &cl_vec[bp + 1], cl_mass[bp], cl_mass[bp + 1]);
        }
    }

    let n_out = cl_start.len();
    for i in 0..n_out {
        os[i] = cl_start[i];
        oe[i] = cl_end[i];
    }
    n_out as i32
}

// -------------------------------------------------------------------------
// 8-way Set-Associative BoundedDict Fast Lookup
// -------------------------------------------------------------------------

/// Returns way index `[0..n_ways)` if found, else -1.
#[no_mangle]
pub unsafe extern "C" fn nh_bdict_lookup_way(
    key_hash: *const u64,
    set_idx: usize,
    n_ways: usize,
    h64: u64,
) -> i32 {
    if key_hash.is_null() || h64 == 0 {
        return -1;
    }
    let row = slice::from_raw_parts(key_hash.add(set_idx * n_ways), n_ways);
    for w in 0..n_ways {
        if row[w] == h64 {
            return w as i32;
        }
    }
    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_u64_bytes_nonzero_and_deterministic() {
        let s = b"Aurora-Station-01";
        let h1 = unsafe { nh_hash_u64_bytes(s.as_ptr(), s.len(), 0x9E37_79B9_7F4A_7C15) };
        let h2 = unsafe { nh_hash_u64_bytes(s.as_ptr(), s.len(), 0x9E37_79B9_7F4A_7C15) };
        assert_ne!(h1, 0);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_sparse_kkt_singleton_and_multi() {
        let targets = [42i64, 99i64, 7i64];
        let counts = [10.0f64, 4.0, 2.0];
        let v = 32000.0f64;
        let lq_s = [-(v.ln()), -(v.ln()), -(v.ln())];
        let lq_out = ((v - 3.0) / v).ln();
        let mut out_t = [0u32; 3];
        let mut out_w = [0.0f32; 3];
        let mut mu = 0.0f64;
        let mut abst = 0i32;
        let mut res = 1.0f64;
        let n = unsafe {
            nh_solve_sparse_kkt_f64(
                targets.as_ptr(),
                counts.as_ptr(),
                lq_s.as_ptr(),
                3,
                lq_out,
                0.05,
                8,
                100,
                out_t.as_mut_ptr(),
                out_w.as_mut_ptr(),
                &mut mu,
                &mut abst,
                &mut res,
            )
        };
        assert_eq!(abst, 0);
        assert_eq!(n, 3);
        assert!(res < 1e-12, "kkt residual too large: {}", res);
    }

    #[test]
    fn test_ward_merge_1d() {
        let feats: Vec<f32> = vec![
            0.0, 0.0,
            0.01, 0.01,
            10.0, 10.0,
            10.02, 9.99,
        ];
        let masses = [1i64, 1, 1, 1];
        let mut s = [0i32; 4];
        let mut e = [0i32; 4];
        let n = unsafe {
            nh_ward_merge_1d_f32(feats.as_ptr(), masses.as_ptr(), 4, 2, 2, 4, s.as_mut_ptr(), e.as_mut_ptr())
        };
        assert_eq!(n, 2);
        assert_eq!((s[0], e[0]), (0, 2));
        assert_eq!((s[1], e[1]), (2, 4));
    }
}
