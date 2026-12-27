"""Native C++17 / CUDA / Rust acceleration backends for Noesis-Halo (PyTorch preserved)."""
from __future__ import annotations

from typing import Any

from o1_engram_retrofit.native.cpp_halo import (
    PRIO_AUTO,
    PRIO_P0_USER,
    PRIO_P1_TERM,
    PRIO_P2_NORMAL,
    PRIO_P3_CASUAL,
    REGIME_ABSTAINED,
    REGIME_CSR,
    REGIME_FLAT_HYBRID,
    REGIME_PEAKED,
    NativeHaloConfig,
    NativeHaloMetrics,
    NativeHaloRouteResult,
    NativeNoesisHaloCtx,
    cpp_halo_available,
)
from o1_engram_retrofit.native.kernels import (
    causal_ema_native,
    dequant_int8_sym_native,
    dequant_q4_native,
    kernels_available,
    kernels_cuda_available,
    so8_scan_fwd_native,
)
from o1_engram_retrofit.native.rust_ops import (
    bdict_lookup_way_native,
    hash_ngram_u64_native,
    hash_u64_bytes_native,
    rust_ops_available,
    solve_sparse_kkt_native,
    suffix_insert_evicted_native,
    suffix_query_native,
    suffix_step_chunk_native,
    ward_merge_1d_native,
)


def native_status() -> dict[str, Any]:
    """Reports availability of each optional native backend."""
    return {
        "cpp17_halo_core": cpp_halo_available(),
        "kernels_cpu": kernels_available(),
        "kernels_cuda": kernels_cuda_available(),
        "rust_ops": rust_ops_available(),
    }


__all__ = [
    "PRIO_AUTO",
    "PRIO_P0_USER",
    "PRIO_P1_TERM",
    "PRIO_P2_NORMAL",
    "PRIO_P3_CASUAL",
    "REGIME_ABSTAINED",
    "REGIME_CSR",
    "REGIME_FLAT_HYBRID",
    "REGIME_PEAKED",
    "NativeHaloConfig",
    "NativeHaloMetrics",
    "NativeHaloRouteResult",
    "NativeNoesisHaloCtx",
    "bdict_lookup_way_native",
    "causal_ema_native",
    "cpp_halo_available",
    "dequant_int8_sym_native",
    "dequant_q4_native",
    "hash_ngram_u64_native",
    "hash_u64_bytes_native",
    "kernels_available",
    "kernels_cuda_available",
    "native_status",
    "rust_ops_available",
    "so8_scan_fwd_native",
    "solve_sparse_kkt_native",
    "suffix_insert_evicted_native",
    "suffix_query_native",
    "suffix_step_chunk_native",
    "ward_merge_1d_native",
]
