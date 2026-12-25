"""Tokenizer bridge connecting HF tokenizers to ScopedByteTokenKKT with exact digest verification."""
from __future__ import annotations

from typing import Any

from o1_engram_retrofit.discovery import _hash_tokenizer
from o1_engram_retrofit.engram.storage import EngramConfig, ScopedByteTokenKKT


class TokenizerEngramBridge:
    """Deterministic tokenizer <-> ScopedByteTokenKKT helper."""

    def __init__(self, tokenizer: Any, engram: ScopedByteTokenKKT) -> None:
        self.tokenizer = tokenizer
        self.engram = engram
        self.tokenizer_digest = _hash_tokenizer(tokenizer)

    @classmethod
    def create_engram(
        cls,
        tokenizer: Any,
        vocab_size: int,
        db_path: str | None = None,
        l1_lambda: float = 0.05,
        min_token_order: int = 8,
    ) -> "TokenizerEngramBridge":
        digest = _hash_tokenizer(tokenizer)
        cfg = EngramConfig(
            vocab_size=int(vocab_size),
            tokenizer_digest=digest,
            min_token_order=min_token_order,
            l1_lambda=l1_lambda,
        )
        return cls(tokenizer=tokenizer, engram=ScopedByteTokenKKT(config=cfg, db_path=db_path))

    def encode_ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def ingest_fact_text(
        self,
        scope_id: str,
        entity: str,
        attribute: str,
        prompt_prefix_text: str,
        value_text: str,
        temporal_scope: str = "current",
        supersede_existing: bool = True,
    ) -> int:
        prefix_ids = self.encode_ids(prompt_prefix_text)
        value_ids = self.encode_ids(value_text)
        handles = self.engram.ingest_continuation(
            scope_id=scope_id,
            entity=entity,
            attribute=attribute,
            prefix_tokens=prefix_ids,
            value_tokens=value_ids,
            temporal_scope=temporal_scope,
            supersede_existing=supersede_existing,
        )
        return len(handles)
