"""O(1) RAM 2-Bit Belief Revision Directory (00 Empty / 01 Active / 10 Superseded / 11 Revoked)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


STATE_EMPTY: int = 0b00
STATE_ACTIVE: int = 0b01
STATE_SUPERSEDED: int = 0b10
STATE_REVOKED: int = 0b11


@dataclass
class MemoryHandle:
    slot_id: int
    generation: int
    scope_id: str
    state: int            # 2-bit belief state: 00/01/10/11
    record_offset: int
    key_bytes: bytes
    tokens: np.ndarray    # uint32 [K]
    weights: np.ndarray   # float32 [K]


class RevisionDirectory:
    """In-RAM O(1) handle directory enforcing exact 2-bit belief revision semantics."""

    def __init__(self) -> None:
        self._handles: list[MemoryHandle] = []
        self._active_by_key: dict[bytes, int] = {}
        self._by_scope: dict[str, set[int]] = {}
        self._generation_counter: int = 0

    def reset(self) -> None:
        self._handles.clear()
        self._active_by_key.clear()
        self._by_scope.clear()
        self._generation_counter = 0

    def insert_or_supersede(
        self,
        key_bytes: bytes,
        scope_id: str,
        tokens: np.ndarray,
        weights: np.ndarray,
        record_offset: int = 0,
    ) -> MemoryHandle:
        """O(1) insert: marks any prior Active handle for `key_bytes` as Superseded (10)."""
        old_slot = self._active_by_key.get(key_bytes)
        if old_slot is not None:
            old_h = self._handles[old_slot]
            if old_h.state == STATE_ACTIVE:
                old_h.state = STATE_SUPERSEDED

        self._generation_counter += 1
        slot_id = len(self._handles)
        handle = MemoryHandle(
            slot_id=slot_id,
            generation=self._generation_counter,
            scope_id=scope_id,
            state=STATE_ACTIVE,
            record_offset=record_offset,
            key_bytes=key_bytes,
            tokens=tokens.astype(np.uint32, copy=True),
            weights=weights.astype(np.float32, copy=True),
        )
        self._handles.append(handle)
        self._active_by_key[key_bytes] = slot_id
        self._by_scope.setdefault(scope_id, set()).add(slot_id)
        return handle

    def revoke_handle(self, slot_id: int, generation: int) -> bool:
        """O(1) 2-bit state flip to Revoked (11) after exact handle+generation verification."""
        if slot_id < 0 or slot_id >= len(self._handles):
            return False
        h = self._handles[slot_id]
        if h.generation != generation:
            return False
        h.state = STATE_REVOKED
        cur = self._active_by_key.get(h.key_bytes)
        if cur == slot_id:
            del self._active_by_key[h.key_bytes]
        return True

    def revoke_by_key(self, key_bytes: bytes) -> bool:
        """O(1) revocation by exact full key."""
        slot_id = self._active_by_key.pop(key_bytes, None)
        if slot_id is None:
            return False
        self._handles[slot_id].state = STATE_REVOKED
        return True

    def lookup_active(self, key_bytes: bytes) -> MemoryHandle | None:
        """O(1) lookup strictly verifying STATE_ACTIVE and exact full key match."""
        slot_id = self._active_by_key.get(key_bytes)
        if slot_id is None:
            return None
        h = self._handles[slot_id]
        if h.state != STATE_ACTIVE or h.key_bytes != key_bytes:
            return None
        return h

    def get_handle(self, slot_id: int) -> MemoryHandle | None:
        if 0 <= slot_id < len(self._handles):
            return self._handles[slot_id]
        return None

    def evict_scope(self, scope_id: str) -> int:
        slots = self._by_scope.pop(scope_id, set())
        count = 0
        for sid in slots:
            h = self._handles[sid]
            if h.state == STATE_ACTIVE:
                count += 1
            h.state = STATE_REVOKED
            if self._active_by_key.get(h.key_bytes) == sid:
                del self._active_by_key[h.key_bytes]
        return count

    def stats(self) -> dict[str, int]:
        counts = {STATE_EMPTY: 0, STATE_ACTIVE: 0, STATE_SUPERSEDED: 0, STATE_REVOKED: 0}
        for h in self._handles:
            counts[h.state] = counts.get(h.state, 0) + 1
        return {
            "total_handles": len(self._handles),
            "active": counts[STATE_ACTIVE],
            "superseded": counts[STATE_SUPERSEDED],
            "revoked": counts[STATE_REVOKED],
        }
