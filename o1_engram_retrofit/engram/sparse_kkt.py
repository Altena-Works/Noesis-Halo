"""FP64 Log-Space Sparse KKT Solver over |S| <= 8 with Exact Closed-Form Bracket (Carbon MAJOR-4).

Minimizes:
    -sum_{i in S} f_i log p_i + lambda * sum_{i in S} |w_i|
where p_i = q_i exp(w_i) / Z, w_i = 0 for i not in S.

Operates strictly in FP64 log-space with stored `log_q_out = lse_{not in S} - lse_all`,
handling `q_out -> 0`, `q_out == 0`, `l_i == 0`, plateaus, and singleton analytical shortcut.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from o1_engram_retrofit.native.rust_ops import solve_sparse_kkt_native


@dataclass(frozen=True)
class KKTResult:
    tokens: np.ndarray     # uint32 [K] active nonzero-weight token IDs
    weights: np.ndarray    # float32 [K] sparse logit residuals w_i
    mu: float              # log(c) = -log(Z)
    abstained: bool        # True if |S| > max_support or degenerate input
    residual: float        # Exact FP64 KKT optimality residual


def _logsumexp_fp64(vals: np.ndarray) -> float:
    if vals.size == 0:
        return -math.inf
    m = float(np.max(vals))
    if not math.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(vals - m))))


def extract_sparse_log_q(
    ref_logits: np.ndarray,
    targets: Sequence[int],
) -> tuple[np.ndarray, float]:
    """Extracts exact FP64 `(log_q_S, log_q_out)` from full logits without numerical cancellation."""
    z = np.asarray(ref_logits, dtype=np.float64)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("ref_logits must be finite 1D array")
    t = np.asarray(targets, dtype=np.int64)
    lse_all = _logsumexp_fp64(z)
    log_q_s = z[t] - lse_all

    if t.size >= z.size:
        return log_q_s, -math.inf
    mask = np.ones(z.size, dtype=bool)
    mask[t] = False
    lse_out = _logsumexp_fp64(z[mask])
    log_q_out = lse_out - lse_all
    return log_q_s, float(log_q_out)


def compute_kkt_residual(
    log_q_s: np.ndarray,
    log_q_out: float,
    f: np.ndarray,
    w: np.ndarray,
    l1_lambda: float,
) -> float:
    """Computes exact FP64 primal + dual subgradient KKT residual for sparse weights `w` on support S."""
    log_num_s = log_q_s + w
    if math.isfinite(log_q_out):
        log_z = _logsumexp_fp64(np.append(log_num_s, log_q_out))
        p_out = math.exp(log_q_out - log_z)
    else:
        log_z = _logsumexp_fp64(log_num_s)
        p_out = 0.0
    p_s = np.exp(log_num_s - log_z)
    primal_err = abs(float(np.sum(p_s)) + p_out - 1.0)

    grad = p_s - f
    dual_err = 0.0
    for wi, gi in zip(w.tolist(), grad.tolist()):
        if wi > 1e-12:
            err = abs(gi + l1_lambda)
        elif wi < -1e-12:
            err = abs(gi - l1_lambda)
        else:
            err = max(0.0, abs(gi) - l1_lambda)
        if err > dual_err:
            dual_err = err
    return float(max(primal_err, dual_err))


def solve_sparse_kkt(
    targets: Sequence[int],
    counts: Sequence[float],
    l1_lambda: float = 0.05,
    *,
    vocab_size: int | None = None,
    log_q_targets: Sequence[float] | np.ndarray | None = None,
    log_q_out: float | None = None,
    ref_logits: np.ndarray | None = None,
    max_support: int = 8,
    n_iters: int = 100,
) -> KKTResult:
    """Exact FP64 log-space Sparse KKT solver with closed-form bracket [mu_lo, mu_hi].

    Strictly abstains (returns empty weights, abstained=True) if |S| > max_support.
    """
    t = np.asarray(targets, dtype=np.int64)
    c = np.asarray(counts, dtype=np.float64)
    if t.size == 0 or float(c.sum()) <= 0.0:
        return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, False, 0.0)
    if t.size > max_support:
        # Never silently truncate support > max_support (Astra §12.3)
        return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, True, 0.0)

    f = c / float(c.sum())
    lam = float(l1_lambda)

    if ref_logits is not None:
        lq_s, lq_out = extract_sparse_log_q(ref_logits, t)
    elif log_q_targets is not None and log_q_out is not None:
        lq_s = np.asarray(log_q_targets, dtype=np.float64)
        lq_out = float(log_q_out)
    else:
        if vocab_size is None or vocab_size <= 0:
            raise ValueError("Must provide either (ref_logits), (log_q_targets, log_q_out), or vocab_size")
        V = int(vocab_size)
        lq_s = np.full(t.size, -math.log(float(V)), dtype=np.float64)
        rem_v = V - t.size
        lq_out = math.log(float(rem_v) / float(V)) if rem_v > 0 else -math.inf

    native_kkt = solve_sparse_kkt_native(t, c, lq_s, lq_out, lam, max_support, n_iters)
    if native_kkt is not None:
        return KKTResult(*native_kkt)

    # 1. Analytical singleton shortcut (exact in FP64 for both uniform and model-conditioned!)
    if t.size == 1:
        qi = math.exp(float(lq_s[0]))
        if lam <= 0.0:
            # Exact target p_0 = 1 (undefined if q_out > 0; clamp)
            return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, True, 0.0)
        if qi >= 1.0 - lam or (not math.isfinite(lq_out)):
            res = compute_kkt_residual(lq_s, lq_out, f, np.zeros(1, dtype=np.float64), lam)
            return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, False, res)
        if lam >= 1.0:
            res = compute_kkt_residual(lq_s, lq_out, f, np.zeros(1, dtype=np.float64), lam)
            return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, False, res)
        mu = math.log(lam) - lq_out
        w0 = math.log(1.0 - lam) - float(lq_s[0]) - mu
        w_arr = np.array([w0], dtype=np.float64)
        res = compute_kkt_residual(lq_s, lq_out, f, w_arr, lam)
        if abs(w0) < 1e-7:
            return KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), mu, False, res)
        return KKTResult(t.astype(np.uint32), w_arr.astype(np.float32), mu, False, res)

    # 2. General |S| <= 8 FP64 log-space solver
    lower = np.maximum(f - lam, 0.0)
    upper = f + lam
    with np.errstate(divide="ignore"):
        ll = np.where(lower > 0.0, np.log(lower), -np.inf)
        lu = np.log(upper)

    def _eval_F(mu_val: float) -> float:
        p_log = np.clip(lq_s + mu_val, ll, lu)
        if math.isfinite(lq_out):
            return _logsumexp_fp64(np.append(p_log, lq_out + mu_val))
        return _logsumexp_fp64(p_log)

    # Exact closed-form bracket [mu_lo, mu_hi] (Carbon MAJOR-4):
    # Since sum_i clip(c q_i, l_i, u_i) + c q_out <= sum(l_i) + c * (sum q_i + q_out) = sum(l_i) + c,
    # setting c_lo = 0.5 * (1 - sum(l_i)) guarantees F(mu_lo) < 0 whenever sum(l_i) < 1!
    rem_mass = 1.0 - float(np.sum(lower))
    if rem_mass <= 0.0:
        # Only possible when lam == 0; exact solution p_i = f_i
        mu_star = 0.0
        w_full = np.log(np.maximum(f, 1e-300)) - lq_s
        res = compute_kkt_residual(lq_s, lq_out, f, w_full, lam)
        keep = np.abs(w_full) >= 1e-7
        return KKTResult(t[keep].astype(np.uint32), w_full[keep].astype(np.float32), mu_star, False, res)

    mu_lo = math.log(0.5 * max(rem_mass, 1e-300))
    # Ensure mu_lo is strictly <= root even if lq_out or lq_s are extreme
    finite_q = np.isfinite(lq_s)
    if np.any(finite_q):
        mu_hi = float(np.max(lu[finite_q] - lq_s[finite_q])) + 1.0
    else:
        mu_hi = (-lq_out + 2.0) if math.isfinite(lq_out) else 10.0

    # Defensive verification of bracket endpoints (handles pathological unnormalized inputs)
    step = 10.0
    while _eval_F(mu_lo) > 0.0 and mu_lo > -1e6:
        mu_lo -= step
        step *= 2.0
    step = 10.0
    while _eval_F(mu_hi) < 0.0 and mu_hi < 1e6:
        mu_hi += step
        step *= 2.0

    # High-precision FP64 bisection (100 iters => width < 1e-28, exact even on plateaus & q_out -> 0)
    lo, hi = mu_lo, mu_hi
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        val = _eval_F(mid)
        if val < 0.0:
            lo = mid
        else:
            hi = mid

    mu_star = 0.5 * (lo + hi)
    ref = lq_s + mu_star
    p_log_star = np.clip(ref, ll, lu)
    w_full = p_log_star - ref
    # Clean numerical noise below 1e-11 where inside interior (inactive L1)
    w_full = np.where(np.abs(w_full) < 1e-11, 0.0, w_full)

    res = compute_kkt_residual(lq_s, lq_out, f, w_full, lam)
    keep = np.abs(w_full) >= 1e-7
    return KKTResult(
        tokens=t[keep].astype(np.uint32),
        weights=w_full[keep].astype(np.float32),
        mu=mu_star,
        abstained=False,
        residual=res,
    )
