"""Tier-4 Scoped DE-Engram: FP64 Log-Space Sparse KKT + 2-bit Belief Revision + SQLite WITHOUT ROWID."""
from o1_engram_retrofit.engram.sparse_kkt import (
    KKTResult,
    compute_kkt_residual,
    extract_sparse_log_q,
    solve_sparse_kkt,
)
from o1_engram_retrofit.engram.scoped_key import (
    DEFAULT_TOKEN_ORDERS,
    ScopedEngramKey,
    canonicalize_text,
    scope_prefix_4b,
)
from o1_engram_retrofit.engram.revision import (
    STATE_ACTIVE,
    STATE_EMPTY,
    STATE_REVOKED,
    STATE_SUPERSEDED,
    MemoryHandle,
    RevisionDirectory,
)
from o1_engram_retrofit.engram.storage import EngramConfig, ScopedByteTokenKKT
from o1_engram_retrofit.engram.tokenizer_bridge import TokenizerEngramBridge

__all__ = [
    "KKTResult",
    "solve_sparse_kkt",
    "compute_kkt_residual",
    "extract_sparse_log_q",
    "DEFAULT_TOKEN_ORDERS",
    "ScopedEngramKey",
    "canonicalize_text",
    "scope_prefix_4b",
    "STATE_EMPTY",
    "STATE_ACTIVE",
    "STATE_SUPERSEDED",
    "STATE_REVOKED",
    "MemoryHandle",
    "RevisionDirectory",
    "EngramConfig",
    "ScopedByteTokenKKT",
    "TokenizerEngramBridge",
]
