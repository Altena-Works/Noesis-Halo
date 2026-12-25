"""Strict Full-Key & Scoped Key representation for DE-Engram (0% foil flips, 0% global fallback)."""
from __future__ import annotations

import hashlib
import struct
import unicodedata
from dataclasses import dataclass


SCHEMA_VERSION = 1
DEFAULT_TOKEN_ORDERS: tuple[int, ...] = (8, 12, 16, 24, 32)


def canonicalize_text(text: str) -> str:
    """Deterministic NFKC + whitespace-normalized canonical key component."""
    norm = unicodedata.normalize("NFKC", text).strip()
    return " ".join(norm.split()).lower()


def scope_prefix_4b(scope_id: str) -> bytes:
    return hashlib.sha256(scope_id.encode("utf-8")).digest()[:4]


@dataclass(frozen=True)
class ScopedEngramKey:
    """Full verified composite key:
      schema_version | scope_prefix[4] | full_scope_id | tokenizer_digest |
      canonical_entity | canonical_attribute | temporal_scope | suffix_len | suffix_token_ids
    """

    scope_id: str
    tokenizer_digest: str
    canonical_entity: str
    canonical_attribute: str
    temporal_scope: str
    suffix_token_ids: tuple[int, ...]
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        scope_id: str,
        tokenizer_digest: str,
        entity: str,
        attribute: str,
        suffix_token_ids: tuple[int, ...] | list[int],
        temporal_scope: str = "current",
    ) -> "ScopedEngramKey":
        return cls(
            scope_id=scope_id.strip(),
            tokenizer_digest=tokenizer_digest.strip(),
            canonical_entity=canonicalize_text(entity),
            canonical_attribute=canonicalize_text(attribute),
            temporal_scope=canonicalize_text(temporal_scope),
            suffix_token_ids=tuple(int(x) for x in suffix_token_ids),
            schema_version=SCHEMA_VERSION,
        )

    @property
    def scope_prefix(self) -> bytes:
        return scope_prefix_4b(self.scope_id)

    @property
    def suffix_length(self) -> int:
        return len(self.suffix_token_ids)

    def to_bytes(self) -> bytes:
        """Exact collision-free length-prefixed binary serialization."""
        parts = [
            struct.pack("<H", self.schema_version),
            self.scope_prefix,
        ]
        for s in (
            self.scope_id,
            self.tokenizer_digest,
            self.canonical_entity,
            self.canonical_attribute,
            self.temporal_scope,
        ):
            b = s.encode("utf-8")
            parts.append(struct.pack("<I", len(b)))
            parts.append(b)
        parts.append(struct.pack("<I", len(self.suffix_token_ids)))
        if self.suffix_token_ids:
            parts.append(struct.pack(f"<{len(self.suffix_token_ids)}I", *self.suffix_token_ids))
        return b"".join(parts)

    def fact_identity_bytes(self) -> bytes:
        """Scope + entity + attribute + temporal + tokenizer identity (independent of suffix order)."""
        parts = [struct.pack("<H", self.schema_version), self.scope_prefix]
        for s in (
            self.scope_id,
            self.tokenizer_digest,
            self.canonical_entity,
            self.canonical_attribute,
            self.temporal_scope,
        ):
            b = s.encode("utf-8")
            parts.append(struct.pack("<I", len(b)))
            parts.append(b)
        return b"".join(parts)
