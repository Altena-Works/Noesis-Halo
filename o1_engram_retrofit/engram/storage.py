"""ScopedByteTokenKKT: O(1) RAM directory + SQLite WITHOUT ROWID persistent DE-Engram store.

Invariants:
  - 0% foil flips (full-key + scope + entity + attribute + temporal + tokenizer_digest + suffix >= 8).
  - 0% global fallback.
  - 0% revoked direct leaks (2-bit belief state checked on every read).
  - < 50 us warm lookup p95 via O(1) RAM RevisionDirectory.
  - Zero backpropagation; per-sample `reset()` supported cleanly.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from o1_engram_retrofit.engram.revision import (
    STATE_ACTIVE,
    STATE_REVOKED,
    STATE_SUPERSEDED,
    MemoryHandle,
    RevisionDirectory,
)
from o1_engram_retrofit.engram.scoped_key import (
    DEFAULT_TOKEN_ORDERS,
    ScopedEngramKey,
    scope_prefix_4b,
)
from o1_engram_retrofit.engram.sparse_kkt import KKTResult, solve_sparse_kkt


@dataclass
class EngramConfig:
    vocab_size: int = 49152
    tokenizer_digest: str = "default"
    min_token_order: int = 8
    token_orders: tuple[int, ...] = DEFAULT_TOKEN_ORDERS
    max_support: int = 8
    l1_lambda: float = 0.05
    gamma: float = 1.0


class ScopedByteTokenKKT:
    """Scoped, revocable, zero-BP Sparse KKT Engram with O(1) RAM hot path + SQLite WITHOUT ROWID."""

    def __init__(
        self,
        config: EngramConfig | None = None,
        db_path: str | Path | None = None,
        cache_mib: int = 8,
    ) -> None:
        self.config = config or EngramConfig()
        self.db_path = Path(db_path) if db_path is not None else None
        self.directory = RevisionDirectory()
        self._db: sqlite3.Connection | None = None
        # Track all active suffix keys belonging to each (scope, entity, attribute, temporal) fact
        self._fact_keys: dict[bytes, set[bytes]] = {}

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(self.db_path))
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(f"PRAGMA cache_size={-1024 * max(1, int(cache_mib))}")
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._init_schema()
            self._warm_load_directory()

    def _init_schema(self) -> None:
        assert self._db is not None
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    k BLOB PRIMARY KEY,
                    scope_pfx BLOB NOT NULL,
                    scope_id TEXT NOT NULL,
                    fact_id BLOB NOT NULL,
                    state INTEGER NOT NULL,
                    generation INTEGER NOT NULL,
                    tokens BLOB NOT NULL,
                    weights BLOB NOT NULL,
                    updated_at INTEGER NOT NULL
                ) WITHOUT ROWID
                """
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_rec_scope ON records(scope_pfx)")
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_rec_fact ON records(fact_id)")
            cfg_dict = asdict(self.config)
            cfg_dict["token_orders"] = list(self.config.token_orders)
            self._db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('config', ?)",
                (json.dumps(cfg_dict),),
            )

    def _warm_load_directory(self) -> None:
        assert self._db is not None
        rows = self._db.execute(
            "SELECT k, scope_id, fact_id, state, tokens, weights FROM records WHERE state = ?",
            (STATE_ACTIVE,),
        ).fetchall()
        for k_bytes, scope_id, fact_id, _state, tok_blob, wt_blob in rows:
            toks = np.frombuffer(tok_blob, dtype="<u4").copy()
            wts = np.frombuffer(wt_blob, dtype="<f4").copy()
            self.directory.insert_or_supersede(k_bytes, scope_id, toks, wts)
            self._fact_keys.setdefault(fact_id, set()).add(k_bytes)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def reset(self) -> None:
        """Per-sample exact reset (prevents cross-sample contamination)."""
        self.directory.reset()
        self._fact_keys.clear()
        if self._db is not None:
            with self._db:
                self._db.execute("DELETE FROM records")

    def ingest_key_target(
        self,
        key: ScopedEngramKey,
        targets: Sequence[int],
        counts: Sequence[float] | None = None,
        *,
        ref_logits: np.ndarray | None = None,
        log_q_targets: Sequence[float] | None = None,
        log_q_out: float | None = None,
    ) -> tuple[MemoryHandle | None, KKTResult]:
        """Fits Sparse KKT residual for a single verified ScopedEngramKey and stores active handle."""
        if key.suffix_length < self.config.min_token_order:
            res = KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, True, 0.0)
            return None, res
        if key.tokenizer_digest != self.config.tokenizer_digest:
            res = KKTResult(np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32), 0.0, True, 0.0)
            return None, res

        cnts = [1.0] * len(targets) if counts is None else counts
        kkt = solve_sparse_kkt(
            targets=targets,
            counts=cnts,
            l1_lambda=self.config.l1_lambda,
            vocab_size=self.config.vocab_size,
            log_q_targets=log_q_targets,
            log_q_out=log_q_out,
            ref_logits=ref_logits,
            max_support=self.config.max_support,
        )
        if kkt.abstained or kkt.tokens.size == 0:
            return None, kkt

        k_bytes = key.to_bytes()
        fact_id = key.fact_identity_bytes()
        handle = self.directory.insert_or_supersede(k_bytes, key.scope_id, kkt.tokens, kkt.weights)
        self._fact_keys.setdefault(fact_id, set()).add(k_bytes)

        if self._db is not None:
            now_ts = int(time.time())
            with self._db:
                self._db.execute(
                    """
                    INSERT OR REPLACE INTO records
                    (k, scope_pfx, scope_id, fact_id, state, generation, tokens, weights, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        k_bytes,
                        scope_prefix_4b(key.scope_id),
                        key.scope_id,
                        fact_id,
                        STATE_ACTIVE,
                        handle.generation,
                        kkt.tokens.astype("<u4").tobytes(),
                        kkt.weights.astype("<f4").tobytes(),
                        now_ts,
                    ),
                )
        return handle, kkt

    def ingest_continuation(
        self,
        scope_id: str,
        entity: str,
        attribute: str,
        prefix_tokens: Sequence[int],
        value_tokens: Sequence[int],
        temporal_scope: str = "current",
        supersede_existing: bool = True,
    ) -> list[MemoryHandle]:
        """Stores a multi-token continuation (e.g. UUID / passcode) across verified suffix orders >= 8."""
        if supersede_existing:
            self.supersede_fact(scope_id, entity, attribute, temporal_scope=temporal_scope)

        handles: list[MemoryHandle] = []
        seq = list(prefix_tokens)
        orders = sorted([o for o in self.config.token_orders if o >= self.config.min_token_order])

        for nxt in value_tokens:
            for order in orders:
                if len(seq) >= order:
                    key = ScopedEngramKey.create(
                        scope_id=scope_id,
                        tokenizer_digest=self.config.tokenizer_digest,
                        entity=entity,
                        attribute=attribute,
                        suffix_token_ids=tuple(seq[-order:]),
                        temporal_scope=temporal_scope,
                    )
                    h, _ = self.ingest_key_target(key, targets=[int(nxt)], counts=[1.0])
                    if h is not None:
                        handles.append(h)
            seq.append(int(nxt))
        return handles

    def supersede_fact(
        self,
        scope_id: str,
        entity: str,
        attribute: str,
        temporal_scope: str = "current",
    ) -> int:
        """Marks all existing handles for (scope, entity, attribute, temporal) as Superseded (10)."""
        dummy_key = ScopedEngramKey.create(
            scope_id=scope_id,
            tokenizer_digest=self.config.tokenizer_digest,
            entity=entity,
            attribute=attribute,
            suffix_token_ids=(),
            temporal_scope=temporal_scope,
        )
        fact_id = dummy_key.fact_identity_bytes()
        old_keys = self._fact_keys.pop(fact_id, set())
        n = 0
        for kb in old_keys:
            h = self.directory.lookup_active(kb)
            if h is not None:
                h.state = STATE_SUPERSEDED
                self.directory._active_by_key.pop(kb, None)
                n += 1
        if self._db is not None and old_keys:
            with self._db:
                self._db.execute(
                    "UPDATE records SET state = ? WHERE fact_id = ? AND state = ?",
                    (STATE_SUPERSEDED, fact_id, STATE_ACTIVE),
                )
        return n

    def revoke_fact(
        self,
        scope_id: str,
        entity: str,
        attribute: str,
        temporal_scope: str = "current",
    ) -> int:
        """2-bit immediate Revoked (11) flip for all handles of a fact (0% revoked direct leaks!)."""
        dummy_key = ScopedEngramKey.create(
            scope_id=scope_id,
            tokenizer_digest=self.config.tokenizer_digest,
            entity=entity,
            attribute=attribute,
            suffix_token_ids=(),
            temporal_scope=temporal_scope,
        )
        fact_id = dummy_key.fact_identity_bytes()
        keys = self._fact_keys.pop(fact_id, set())
        n = 0
        for kb in keys:
            if self.directory.revoke_by_key(kb):
                n += 1
        if self._db is not None:
            with self._db:
                self._db.execute(
                    "UPDATE records SET state = ? WHERE fact_id = ?",
                    (STATE_REVOKED, fact_id),
                )
        return n

    def lookup(
        self,
        scope_id: str,
        entity: str,
        attribute: str,
        prefix_tokens: Sequence[int],
        temporal_scope: str = "current",
        tokenizer_digest: str | None = None,
    ) -> MemoryHandle | None:
        """O(1) longest-verified-suffix lookup with ZERO global fallback and strict 2-bit Active check."""
        tok_dig = self.config.tokenizer_digest if tokenizer_digest is None else tokenizer_digest
        if tok_dig != self.config.tokenizer_digest:
            return None
        n = len(prefix_tokens)
        if n < self.config.min_token_order:
            return None

        # Check longest verified suffix order first
        orders = sorted((o for o in self.config.token_orders if self.config.min_token_order <= o <= n), reverse=True)
        for order in orders:
            key = ScopedEngramKey.create(
                scope_id=scope_id,
                tokenizer_digest=tok_dig,
                entity=entity,
                attribute=attribute,
                suffix_token_ids=tuple(int(x) for x in prefix_tokens[-order:]),
                temporal_scope=temporal_scope,
            )
            h = self.directory.lookup_active(key.to_bytes())
            if h is not None:
                return h
        return None

    def apply_to_logits(
        self,
        logits,
        scope_id: str,
        entity: str,
        attribute: str,
        prefix_tokens: Sequence[int],
        temporal_scope: str = "current",
        gamma: float | None = None,
    ):
        """Applies sparse KKT residual to 1D logits (returns original object untouched if no Active match)."""
        h = self.lookup(scope_id, entity, attribute, prefix_tokens, temporal_scope=temporal_scope)
        if h is None or h.tokens.size == 0:
            return logits
        g = self.config.gamma if gamma is None else float(gamma)
        if isinstance(logits, np.ndarray):
            out = logits.copy()
            out[h.tokens] += g * h.weights
            return out
        import torch

        out = logits.clone()
        idx = torch.as_tensor(h.tokens.astype(np.int64), dtype=torch.long, device=out.device)
        val = torch.as_tensor(h.weights * g, dtype=out.dtype, device=out.device)
        out.index_add_(0, idx, val)
        return out

    def evict_scope(self, scope_id: str) -> int:
        n = self.directory.evict_scope(scope_id)
        if self._db is not None:
            with self._db:
                self._db.execute("DELETE FROM records WHERE scope_id = ?", (scope_id,))
        return n
