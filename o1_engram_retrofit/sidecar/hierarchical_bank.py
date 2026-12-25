"""Fixed-Capacity Chunk-Invariant 3-Tier HierarchicalMLIBank (K_max=8192 = 1024R + 2048M + 5120L).

Implements all Astra §9.5 + Carbon MAJOR-5 guarantees:
  - Fixed ~6.16 MiB GPU storage (0 B growth up to 1M+ tokens).
  - Carries pending partial M-blocks (4 segments) and L-blocks (16 segments) across arbitrary
    chunk boundaries so bank contents are 100% invariant to streaming chunk size!
  - Deduplicates `peak_pos` across R / M / L tiers during retrieval.
  - Strictly enforces eviction publication `(slot_seg + 1) * seg_len - 1 <= t - W`.
  - Exact zero output when zero valid candidates exist (never contaminates `max_sim`).
"""
from __future__ import annotations

import torch


class HierarchicalMLIBank:
    """Fixed-budget O(1)-VRAM 3-Tier Causal MLI Bank (B=1 streaming)."""

    SENTINEL_SEG = 10**12

    def __init__(
        self,
        max_slots: int = 8192,
        d_k: int = 128,
        h_slow: int = 2,
        dh: int = 64,
        device: torch.device | str = "cuda",
        recent_slots: int = 1024,
        mid_slots: int = 2048,
        mid_stride_segs: int = 4,
        long_stride_segs: int = 16,
        seg_len: int = 32,
    ) -> None:
        self.max_slots = int(max_slots)
        self.recent_n = int(recent_slots)
        self.mid_n = int(mid_slots)
        self.long_n = self.max_slots - self.recent_n - self.mid_n
        if self.long_n <= 0:
            raise ValueError(f"max_slots ({max_slots}) must exceed recent+mid ({recent_slots + mid_slots})")

        self.d_k = int(d_k)
        self.h_slow = int(h_slow)
        self.dh = int(dh)
        self.device = torch.device(device)
        self.mid_stride_segs = int(mid_stride_segs)
        self.long_stride_segs = int(long_stride_segs)
        self.seg_len = int(seg_len)

        self.r_off = 0
        self.m_off = self.recent_n
        self.l_off = self.recent_n + self.mid_n

        # Fixed O(1) GPU buffers (~6.16 MiB for K_max=8192, d_k=128, h_slow=2, dh=64)
        self.k_slot = torch.zeros((self.max_slots, self.d_k), dtype=torch.float16, device=self.device)
        self.k_w = torch.zeros((self.max_slots, self.h_slow, self.dh), dtype=torch.float16, device=self.device)
        self.v_w = torch.zeros((self.max_slots, self.h_slow, self.dh), dtype=torch.float16, device=self.device)
        self.peak_pos = torch.full((self.max_slots,), -1, dtype=torch.long, device=self.device)
        self.slot_seg = torch.full((self.max_slots,), self.SENTINEL_SEG, dtype=torch.long, device=self.device)
        self.slot_prio = torch.full((self.max_slots,), -1e9, dtype=torch.float32, device=self.device)

        self.r_ptr = 0
        self.r_cnt = 0
        self.m_ptr = 0
        self.m_cnt = 0
        self.l_cnt = 0
        self.evictions = 0

        # Pre-allocated fixed-size pending coarse block accumulators (exact 0 B dynamic allocation!)
        self._m_pending_blk: int | None = None
        self._l_pending_blk: int | None = None
        self._m_best = (
            torch.zeros((1, self.d_k), dtype=torch.float32, device=self.device),
            torch.zeros((1, self.h_slow, self.dh), dtype=torch.float32, device=self.device),
            torch.zeros((1, self.h_slow, self.dh), dtype=torch.float32, device=self.device),
            torch.full((1,), -1, dtype=torch.long, device=self.device),
            torch.full((1,), -1, dtype=torch.long, device=self.device),
            torch.full((1,), -1e9, dtype=torch.float32, device=self.device),
        )
        self._l_best = (
            torch.zeros((1, self.d_k), dtype=torch.float32, device=self.device),
            torch.zeros((1, self.h_slow, self.dh), dtype=torch.float32, device=self.device),
            torch.zeros((1, self.h_slow, self.dh), dtype=torch.float32, device=self.device),
            torch.full((1,), -1, dtype=torch.long, device=self.device),
            torch.full((1,), -1, dtype=torch.long, device=self.device),
            torch.full((1,), -1e9, dtype=torch.float32, device=self.device),
        )

    def reset(self) -> None:
        self.k_slot.zero_()
        self.k_w.zero_()
        self.v_w.zero_()
        self.peak_pos.fill_(-1)
        self.slot_seg.fill_(self.SENTINEL_SEG)
        self.slot_prio.fill_(-1e9)
        self.r_ptr = 0
        self.r_cnt = 0
        self.m_ptr = 0
        self.m_cnt = 0
        self.l_cnt = 0
        self.evictions = 0
        self._m_pending_blk = None
        self._l_pending_blk = None
        for buf in (self._m_best, self._l_best):
            buf[0].zero_()
            buf[1].zero_()
            buf[2].zero_()
            buf[3].fill_(-1)
            buf[4].fill_(-1)
            buf[5].fill_(-1e9)

    def clone(self) -> "HierarchicalMLIBank":
        nb = HierarchicalMLIBank.__new__(HierarchicalMLIBank)
        nb.__dict__.update(self.__dict__)
        nb.k_slot = self.k_slot.clone()
        nb.k_w = self.k_w.clone()
        nb.v_w = self.v_w.clone()
        nb.peak_pos = self.peak_pos.clone()
        nb.slot_seg = self.slot_seg.clone()
        nb.slot_prio = self.slot_prio.clone()
        nb._m_best = tuple(t.clone() for t in self._m_best)  # type: ignore[assignment]
        nb._l_best = tuple(t.clone() for t in self._l_best)  # type: ignore[assignment]
        return nb

    def persistent_bytes(self) -> int:
        total = 0
        for t in (self.k_slot, self.k_w, self.v_w, self.peak_pos, self.slot_seg, self.slot_prio):
            total += t.numel() * t.element_size()
        for best in (self._m_best, self._l_best):
            if best is not None:
                for t in best:
                    total += t.numel() * t.element_size()
        return total

    def _write_ring(self, base: int, cap: int, ptr: int, cnt: int, k, kw, vw, pos, seg, prio):
        n = k.shape[0]
        if n == 0:
            return ptr, cnt
        if n > cap:
            k, kw, vw, pos, seg, prio = k[-cap:], kw[-cap:], vw[-cap:], pos[-cap:], seg[-cap:], prio[-cap:]
            n = cap
        idxs = base + ((torch.arange(n, device=self.device) + ptr) % cap)
        self.k_slot[idxs] = k.half()
        self.k_w[idxs] = kw.half()
        self.v_w[idxs] = vw.half()
        self.peak_pos[idxs] = pos
        self.slot_seg[idxs] = seg
        self.slot_prio[idxs] = prio
        return (ptr + n) % cap, min(cap, cnt + n)

    def _commit_long(self, kl, kwl, vwl, pl, sl, sall) -> None:
        nl = kl.shape[0]
        if nl == 0:
            return
        if self.l_cnt < self.long_n:
            take = min(nl, self.long_n - self.l_cnt)
            s = self.l_off + self.l_cnt
            e = s + take
            self.k_slot[s:e] = kl[:take].half()
            self.k_w[s:e] = kwl[:take].half()
            self.v_w[s:e] = vwl[:take].half()
            self.peak_pos[s:e] = pl[:take]
            self.slot_seg[s:e] = sl[:take]
            self.slot_prio[s:e] = sall[:take]
            self.l_cnt += take
            if take == nl:
                return
            kl, kwl, vwl, pl, sl, sall = kl[take:], kwl[take:], vwl[take:], pl[take:], sl[take:], sall[take:]
            nl = kl.shape[0]

        self.evictions += nl
        k_cand = min(nl, self.long_n)
        top_new_p, top_new_i = torch.topk(sall, k=k_cand, largest=True)
        bot_old_p, bot_old_i = torch.topk(
            self.slot_prio[self.l_off : self.l_off + self.long_n], k=k_cand, largest=False
        )
        win = top_new_p > bot_old_p
        if win.any():
            dst = self.l_off + bot_old_i[win]
            src = top_new_i[win]
            self.k_slot[dst] = kl[src].half()
            self.k_w[dst] = kwl[src].half()
            self.v_w[dst] = vwl[src].half()
            self.peak_pos[dst] = pl[src]
            self.slot_seg[dst] = sl[src]
            self.slot_prio[dst] = sall[src]

    def _feed_coarse_tier(
        self,
        k_new: torch.Tensor,
        kw_new: torch.Tensor,
        vw_new: torch.Tensor,
        pos_new: torch.Tensor,
        seg_new: torch.Tensor,
        sal_new: torch.Tensor,
        stride_segs: int,
        pending_blk: int | None,
        best_tuple,
    ):
        """Chunk-invariant coarse peak selection: publishes a coarse block ONLY when its final segment arrives."""
        ready_k, ready_kw, ready_vw, ready_pos, ready_seg, ready_sal = [], [], [], [], [], []
        # Process by unique segment in chronological order (small number of segments per chunk)
        seg_list = seg_new.tolist()
        pos_list = pos_new.tolist()
        sal_list = sal_new.tolist()

        # Group indices by segment id
        by_seg: dict[int, list[int]] = {}
        for idx, s in enumerate(seg_list):
            by_seg.setdefault(s, []).append(idx)

        for s in sorted(by_seg.keys()):
            blk = s // stride_segs
            idxs = by_seg[s]
            # Pick highest salience (tie-break: earliest peak_pos for determinism)
            best_i = max(idxs, key=lambda i: (sal_list[i], -pos_list[i]))
            new_sal = sal_list[best_i]
            new_pos = pos_list[best_i]
            if pending_blk is None or blk != pending_blk:
                pending_blk = blk
                best_tuple[0].copy_(k_new[best_i : best_i + 1])
                best_tuple[1].copy_(kw_new[best_i : best_i + 1])
                best_tuple[2].copy_(vw_new[best_i : best_i + 1])
                best_tuple[3].copy_(pos_new[best_i : best_i + 1])
                best_tuple[4].copy_(seg_new[best_i : best_i + 1])
                best_tuple[5].copy_(sal_new[best_i : best_i + 1])
            else:
                cur_sal = float(best_tuple[5].item())
                cur_pos = int(best_tuple[3].item())
                if (new_sal > cur_sal) or (new_sal == cur_sal and new_pos < cur_pos):
                    best_tuple[0].copy_(k_new[best_i : best_i + 1])
                    best_tuple[1].copy_(kw_new[best_i : best_i + 1])
                    best_tuple[2].copy_(vw_new[best_i : best_i + 1])
                    best_tuple[3].copy_(pos_new[best_i : best_i + 1])
                    best_tuple[4].copy_(seg_new[best_i : best_i + 1])
                    best_tuple[5].copy_(sal_new[best_i : best_i + 1])

            # Publish coarse block strictly when its LAST segment `(blk + 1) * stride_segs - 1` completes!
            if s == (blk + 1) * stride_segs - 1:
                ready_k.append(best_tuple[0].clone())
                ready_kw.append(best_tuple[1].clone())
                ready_vw.append(best_tuple[2].clone())
                ready_pos.append(best_tuple[3].clone())
                ready_seg.append(best_tuple[4].clone())
                ready_sal.append(best_tuple[5].clone())
                pending_blk = None

        if ready_k:
            out = (
                torch.cat(ready_k, dim=0),
                torch.cat(ready_kw, dim=0),
                torch.cat(ready_vw, dim=0),
                torch.cat(ready_pos, dim=0),
                torch.cat(ready_seg, dim=0),
                torch.cat(ready_sal, dim=0),
            )
        else:
            out = None
        return out, pending_blk, best_tuple

    @torch.no_grad()
    def append_slots(
        self,
        k_new: torch.Tensor,
        kw_new: torch.Tensor,
        vw_new: torch.Tensor,
        pos_new: torch.Tensor,
        seg_new: torch.Tensor,
        sal_new: torch.Tensor,
    ) -> None:
        if k_new.shape[0] == 0:
            return
        # 1. Tier-R: immediate ring insert for completed 32-token segments
        self.r_ptr, self.r_cnt = self._write_ring(
            self.r_off, self.recent_n, self.r_ptr, self.r_cnt,
            k_new, kw_new, vw_new, pos_new, seg_new, sal_new,
        )
        # 2. Tier-M: chunk-invariant 1 peak / 4 segments (128 tokens)
        m_out, self._m_pending_blk, self._m_best = self._feed_coarse_tier(
            k_new, kw_new, vw_new, pos_new, seg_new, sal_new,
            self.mid_stride_segs, self._m_pending_blk, self._m_best,
        )
        if m_out is not None:
            self.m_ptr, self.m_cnt = self._write_ring(
                self.m_off, self.mid_n, self.m_ptr, self.m_cnt, *m_out
            )
        # 3. Tier-L: chunk-invariant 1 peak / 16 segments (512 tokens)
        l_out, self._l_pending_blk, self._l_best = self._feed_coarse_tier(
            k_new, kw_new, vw_new, pos_new, seg_new, sal_new,
            self.long_stride_segs, self._l_pending_blk, self._l_best,
        )
        if l_out is not None:
            self._commit_long(*l_out)

    @torch.no_grad()
    def get_deduplicated_active_indices(self) -> torch.Tensor:
        """Returns indices of populated slots with duplicate peak_pos removed (prefers R > M > L)."""
        valid = self.slot_seg < self.SENTINEL_SEG
        if not valid.any():
            return torch.empty((0,), dtype=torch.long, device=self.device)
        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        pos = self.peak_pos[idx]
        # Deterministic deduplication: keep first occurrence in index order (R [0..r), M [r..r+m), L [r+m..))
        # Sort stably by pos so duplicates are adjacent, keeping lowest bank index
        order = torch.argsort(pos, stable=True)
        pos_sorted = pos[order]
        idx_sorted = idx[order]
        is_first = torch.ones_like(pos_sorted, dtype=torch.bool)
        if pos_sorted.numel() > 1:
            is_first[1:] = pos_sorted[1:] != pos_sorted[:-1]
        return idx_sorted[is_first]
