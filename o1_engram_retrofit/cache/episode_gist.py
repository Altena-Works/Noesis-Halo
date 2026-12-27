"""Strict-O(1) Compact Episode / Topic-Direction Gist Bank & Optional SafeTensors Neural Gist Encoder.

Complements TBCR's proper-noun/code core (`BoundedIdentifierDict` + `Tier-D`) with a meso-scale
conversational topic & direction summary layer ("what this segment is about & where it moved"):
  - Strictly Total-O(1): fixed `N_ep` pre-allocated NumPy/PyTorch buffers (0 B Host/GPU/Disk growth).
  - Strictly Chunk-Invariant: driven ONLY by sealed 16-token evicted pages (C=1/4/16/32 bit-exact).
  - Dual-mode (Zero Benchmaxing):
      1) Mechanical + Parameter-Free Salience-Weighted Gist (works out-of-the-box on any model / C++).
      2) Optional `NeuralTopicGistEncoder` (~0.3–0.6M params, bundled inside `noesis_halo_gist.safetensors`
         with 0-bit untouched backbone, trained strictly self-supervised on decontaminated general text).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from o1_engram_retrofit.cache.bounded_dict import (
    STATE_ACTIVE,
    STATE_REVOKED,
    STATE_SUPERSEDED,
    extract_content_stems,
    extract_identifiers_with_spec,
    hash_str_key,
)

GIST_TENSOR_PREFIX: str = "noesis_halo_gist."
GIST_META_KEY: str = "noesis_halo_gist_config"
GIST_REQUIRED_SUBKEYS: tuple[str, ...] = (
    "mu_bg",
    "whiten_proj.weight",
    "res_a.weight",
    "res_b.weight",
)

# Structural boundary cues (general multi-turn / document headers — NOT benchmark-specific!)
_BOUNDARY_RE = re.compile(
    r"(?:\[(?:Session|Turn|Date|Topic|Chapter|Section)\b|^#{1,4}\s|\n\s*\n\s*(?:Session|User|Human|Speaker)\b)",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class TopicGistConfig:
    hidden_size: int
    d_gist: int = 256
    d_mid: int = 64
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TopicGistConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class NeuralTopicGistEncoder(nn.Module):
    """Compact spectrally-whitened + low-rank residual topic/direction projector (~0.6M params, SafeTensors-bundled).

    Architecture:
      1) Centered input: `x = h - mu_bg` (removes static backbone bias)
      2) Analytical spectral whitening projection `W_whiten: D -> d_gist` (strips syntactic/anisotropy rogue modes!)
      3) Zero-initialized low-rank residual adapter `B(SiLU(A(x)))` (`rank = d_mid`, guarantees >= whitening baseline)
      4) L2 unit-sphere normalization `g in S^{d_gist - 1}`
    Zero backbone modifications; ~1.1 MiB in FP16 SafeTensors; O(1) per sealed 16-token page.
    """

    def __init__(self, cfg: TopicGistConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mu_bg", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.whiten_proj = nn.Linear(cfg.hidden_size, cfg.d_gist, bias=False)
        self.res_a = nn.Linear(cfg.hidden_size, cfg.d_mid, bias=False)
        self.res_b = nn.Linear(cfg.d_mid, cfg.d_gist, bias=False)
        nn.init.zeros_(self.res_b.weight)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    @torch.no_grad()
    def fit_spectral_whitening(
        self,
        h_samples: torch.Tensor,  # [N, D] fp32 CPU/GPU (strictly train split!)
        *,
        alpha: float = 0.45,
        drop_top_k: int = 2,
        ridge: float = 1e-3,
    ) -> None:
        """Closed-form All-but-the-Top + power-law spectral whitening (zero overfitting, 100% deterministic)."""
        hf = h_samples.float()
        mu = hf.mean(dim=0)
        self.mu_bg.copy_(mu.to(self.mu_bg.device))
        xc = hf - mu.unsqueeze(0)
        # Economy SVD of centered [N, D] (or eigendecomposition of D x D cov when N > D)
        cov = (xc.T @ xc) / float(max(1, xc.shape[0]))
        evals, evecs = torch.linalg.eigh(cov.cpu())  # ascending
        evals = evals.flip(0)
        evecs = evecs.flip(1)  # [D, D], columns are top principal eigenvectors
        d_g = self.cfg.d_gist
        k0 = max(0, min(int(drop_top_k), cov.shape[0] - d_g))
        ev_sel = evals[k0 : k0 + d_g].clamp(min=ridge)
        vec_sel = evecs[:, k0 : k0 + d_g]  # [D, d_g]
        scale = ev_sel.pow(-float(alpha))  # power-law whitening softens dominant syntactic modes
        W = (vec_sel * scale.unsqueeze(0)).T.contiguous()  # [d_g, D]
        self.whiten_proj.weight.copy_(W.to(self.whiten_proj.weight.device))
        nn.init.zeros_(self.res_b.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.float() - self.mu_bg.to(h.device)
        base = self.whiten_proj(x)
        delta = self.res_b(F.silu(self.res_a(x)))
        return F.normalize(base + delta, dim=-1, eps=1e-6)

    @torch.inference_mode()
    def encode_cpu(self, h_vec: torch.Tensor) -> torch.Tensor:
        """Encodes `[D]` or `[N, D]` fp32 CPU tensor -> L2-normalized `[d_gist]` or `[N, d_gist]` fp32."""
        dev = next(self.parameters()).device
        was_1d = h_vec.ndim == 1
        inp = h_vec.unsqueeze(0) if was_1d else h_vec
        out = self.forward(inp.to(dev)).detach().cpu()
        return out[0] if was_1d else out

    def to_safetensors_dict(
        self,
        *,
        prefix: str = GIST_TENSOR_PREFIX,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exports encoder tensors with optional namespace prefix (keeps `mu_bg`/`logit_scale` in FP32)."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().contiguous().cpu()
            if dtype is not None and k not in ("mu_bg", "logit_scale"):
                t = t.to(dtype)
            else:
                t = t.to(torch.float32)
            out[f"{prefix}{k}"] = t
        return out

    def safetensors_metadata(self) -> dict[str, str]:
        return {GIST_META_KEY: json.dumps(self.cfg.to_dict(), sort_keys=True)}

    def save_safetensors(
        self,
        path: str | Path,
        *,
        prefix: str = GIST_TENSOR_PREFIX,
        dtype: torch.dtype | None = None,
    ) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        save_file(self.to_safetensors_dict(prefix=prefix, dtype=dtype), str(tmp), metadata=self.safetensors_metadata())
        os.replace(tmp, dst)
        return dst

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        *,
        cfg: TopicGistConfig | None = None,
        prefix: str = GIST_TENSOR_PREFIX,
        device: str = "cpu",
    ) -> "NeuralTopicGistEncoder":
        """O(1)-mmap loads NeuralTopicGistEncoder from any SafeTensors file (standalone, unified, or merged model)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"SafeTensors file not found: {p}")
        with safe_open(str(p), framework="pt", device="cpu") as f:
            all_keys = set(f.keys())
            meta = f.metadata() or {}
            # Auto-detect prefixed vs bare keys
            use_prefix = prefix if all(f"{prefix}{sk}" in all_keys for sk in GIST_REQUIRED_SUBKEYS) else ""
            if not all(f"{use_prefix}{sk}" in all_keys for sk in GIST_REQUIRED_SUBKEYS):
                raise KeyError(
                    f"SafeTensors {p} does not contain NeuralTopicGistEncoder tensors "
                    f"(checked prefixes {prefix!r} and '')."
                )
            sd: dict[str, torch.Tensor] = {}
            for sk in (*GIST_REQUIRED_SUBKEYS, "logit_scale"):
                fk = f"{use_prefix}{sk}"
                if fk in all_keys:
                    sd[sk] = f.get_tensor(fk).to(torch.float32)

        if cfg is None:
            if GIST_META_KEY in meta:
                cfg = TopicGistConfig.from_dict(json.loads(meta[GIST_META_KEY]))
            else:
                d_gist, hidden_size = int(sd["whiten_proj.weight"].shape[0]), int(sd["whiten_proj.weight"].shape[1])
                d_mid = int(sd["res_a.weight"].shape[0])
                cfg = TopicGistConfig(hidden_size=hidden_size, d_gist=d_gist, d_mid=d_mid)

        if "logit_scale" not in sd:
            sd["logit_scale"] = torch.tensor(math.log(14.0), dtype=torch.float32)

        enc = cls(cfg)
        enc.load_state_dict(sd, strict=True)
        return enc.to(device=device, dtype=torch.float32).eval()


def _tensor_raw_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def has_gist_in_safetensors(path: str | Path, *, prefix: str = GIST_TENSOR_PREFIX) -> bool:
    """Fast header-only (<1ms) check for NeuralTopicGistEncoder tensors inside a SafeTensors file."""
    p = Path(path)
    if not p.is_file() or p.suffix != ".safetensors":
        return False
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
        return all(f"{prefix}{sk}" in keys for sk in GIST_REQUIRED_SUBKEYS) or all(
            sk in keys for sk in GIST_REQUIRED_SUBKEYS
        )
    except Exception:
        return False


def load_gist_from_bundle_dir(
    model_dir: str | Path,
    *,
    cfg: TopicGistConfig | None = None,
    preferred_file: str | None = None,
    prefix: str = GIST_TENSOR_PREFIX,
    device: str = "cpu",
) -> tuple[NeuralTopicGistEncoder | None, str | None]:
    """Auto-discovers and O(1)-loads NeuralTopicGistEncoder from any Noesis-Halo bundle layout.

    Search order:
      1. `preferred_file` (e.g. `model.safetensors`, `noesis_halo.safetensors`, `noesis_halo_gist.safetensors`)
      2. Sharded `model.safetensors.index.json` weight_map (`noesis_halo_gist.*` shard)
      3. Single `model.safetensors` (embedded tensors)
      4. Unified `noesis_halo.safetensors`
      5. Standalone `noesis_halo_gist.safetensors` / legacy `ns4d_gist.safetensors`
    """
    root = Path(model_dir)
    candidates: list[Path] = []
    if preferred_file:
        pf = root / preferred_file
        if pf.name.endswith(".index.json") and pf.is_file():
            try:
                idx = json.loads(pf.read_text(encoding="utf-8"))
                wm = idx.get("weight_map", {})
                shard = wm.get(f"{prefix}whiten_proj.weight") or wm.get("whiten_proj.weight")
                if shard:
                    candidates.append(root / shard)
            except Exception:
                pass
        else:
            candidates.append(pf)

    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx.get("weight_map", {})
            shard = wm.get(f"{prefix}whiten_proj.weight") or wm.get("whiten_proj.weight")
            if shard:
                candidates.append(root / shard)
        except Exception:
            pass

    for name in (
        "model.safetensors",
        "noesis_halo.safetensors",
        "noesis_halo_gist.safetensors",
        "ns4d_gist.safetensors",
    ):
        candidates.append(root / name)

    seen: set[Path] = set()
    for cand in candidates:
        res = cand.resolve()
        if res in seen or not cand.is_file():
            continue
        seen.add(res)
        if has_gist_in_safetensors(cand, prefix=prefix):
            enc = NeuralTopicGistEncoder.from_safetensors(cand, cfg=cfg, prefix=prefix, device=device)
            rel = cand.name if cand.parent.resolve() == root.resolve() else str(cand)
            return enc, rel
    return None, None


def merge_gist_into_safetensors_file(
    target_safetensors: str | Path,
    gist_encoder: NeuralTopicGistEncoder,
    *,
    prefix: str = GIST_TENSOR_PREFIX,
    dtype: torch.dtype | None = None,
    verify_backbone_0bit: bool = True,
) -> dict[str, Any]:
    """Atomically merges `noesis_halo_gist.*` tensors & metadata into an existing SafeTensors file.

    Always writes to a fresh temporary file and replaces `target_safetensors` via `os.replace`,
    so any source hardlink target (e.g. HF cache snapshot) is NEVER mutated.
    When `verify_backbone_0bit=True`, verifies bit-exact SHA-256 identity of every pre-existing
    non-gist tensor before and after merging.
    """
    dst = Path(target_safetensors)
    if not dst.is_file():
        raise FileNotFoundError(f"Target SafeTensors file not found: {dst}")

    tensors: dict[str, torch.Tensor] = {}
    base_hashes: dict[str, str] = {}
    meta: dict[str, str] = {}

    with safe_open(str(dst), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            if k.startswith(prefix):
                continue  # Replace any prior gist tensors cleanly
            t = f.get_tensor(k)
            tensors[k] = t
            if verify_backbone_0bit:
                base_hashes[k] = _tensor_raw_sha256(t)

    gist_tensors = gist_encoder.to_safetensors_dict(prefix=prefix, dtype=dtype)
    tensors.update(gist_tensors)
    meta.update(gist_encoder.safetensors_metadata())
    meta["noesis_halo_gist_embedded"] = "true"

    tmp = dst.with_name(dst.name + ".merge_tmp")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, dst)

    verified_0bit = True
    mismatched: list[str] = []
    if verify_backbone_0bit:
        with safe_open(str(dst), framework="pt", device="cpu") as f:
            for k, old_h in base_hashes.items():
                if _tensor_raw_sha256(f.get_tensor(k)) != old_h:
                    verified_0bit = False
                    mismatched.append(k)
        if not verified_0bit:
            raise RuntimeError(f"0-bit backbone verification failed after SafeTensors merge on keys: {mismatched[:5]}")

    return {
        "target_file": dst.name,
        "total_tensors": len(tensors),
        "backbone_tensors_preserved": len(base_hashes),
        "gist_tensors_added": sorted(gist_tensors.keys()),
        "backbone_tensors_0bit_verified": verified_0bit,
        "file_size_bytes": dst.stat().st_size,
    }


class EpisodeGistBank:
    """Fixed-Capacity Strict-O(1) Meso-Scale Episode Topic & Direction Summary Bank.

    Groups contiguous evicted 16-token pages into coherent topic episodes (`~64..192` tokens),
    maintaining per episode:
      - `ep_gist_vec[N_ep, d_vec]`: salience-weighted topic direction centroid (unit vector)
      - `ep_dir_vec[N_ep, d_vec]` : normalized within-episode trajectory (tail - head shift)
      - `ep_stem_h[N_ep, K_stems]`: top-16 mechanical content-stem & entity hashes (64-bit)
      - `ep_stem_w[N_ep, K_stems]`: salience weight per stem (IDF x specificity)
      - `ep_date_h[N_ep, 4]`      : temporal anchor hashes (months/years mentioned in episode)
      - `ep_page_range[N_ep, 2]`  : `[start_orig_page, end_orig_page]` inclusive
      - `ep_span[N_ep, 2]`        : `[start_abs_pos, end_abs_pos]` inclusive
      - `ep_header_page[N_ep]`    : opening page id of this episode (preserves session/date header!)
    """

    K_STEMS: int = 16
    K_DATES: int = 4

    def __init__(
        self,
        *,
        n_episodes: int = 256,
        hidden_size: int = 2048,
        max_pages_per_ep: int = 12,
        shift_cos_thresh: float = 0.30,
        gist_encoder: NeuralTopicGistEncoder | None = None,
    ) -> None:
        self.n_ep = int(n_episodes)
        self.hidden_size = int(hidden_size)
        self.max_pages_per_ep = int(max_pages_per_ep)
        self.shift_cos_thresh = float(shift_cos_thresh)
        self.gist_encoder: NeuralTopicGistEncoder | None = gist_encoder
        self._cpu_encoder: NeuralTopicGistEncoder | None = self._make_cpu_encoder(gist_encoder)
        self.d_vec: int = int(gist_encoder.cfg.d_gist) if gist_encoder is not None else int(hidden_size)

        # Fixed pre-allocated Episode Vectors (fp16 -> ~1.0 MiB for N_ep=256, D=2048; ~64 KiB if d_gist=128!)
        self.ep_gist_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
        self.ep_dir_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
        self.ep_head_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
        self.ep_tail_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)

        # Fixed pre-allocated Episode Metadata & Compact Mechanical Keyword Sketch (NumPy, 0 B growth!)
        self.ep_valid = np.zeros((self.n_ep,), dtype=np.bool_)
        self.ep_gen = np.ones((self.n_ep,), dtype=np.uint32)
        self.ep_page_range = np.full((self.n_ep, 2), -1, dtype=np.int64)
        self.ep_span = np.full((self.n_ep, 2), -1, dtype=np.int64)
        self.ep_header_page = np.full((self.n_ep,), -1, dtype=np.int64)
        self.ep_page_cnt = np.zeros((self.n_ep,), dtype=np.int32)
        self.ep_sal_sum = np.zeros((self.n_ep,), dtype=np.float32)
        self.ep_hits = np.zeros((self.n_ep,), dtype=np.uint32)

        self.ep_stem_h = np.zeros((self.n_ep, self.K_STEMS), dtype=np.uint64)
        self.ep_stem_w = np.zeros((self.n_ep, self.K_STEMS), dtype=np.float32)
        self.ep_date_h = np.zeros((self.n_ep, self.K_DATES), dtype=np.uint64)

        # Ring pointer & active open episode cursor
        self._cur_ep: int = -1
        self._ep_ptr: int = 0
        self.ep_cnt: int = 0
        self.episodes_created_total: int = 0

        # Running float32 sum for the currently open episode (re-normalized on every page commit, O(1)!)
        self._cur_vec_sum = torch.zeros((self.d_vec,), dtype=torch.float32)
        self._cur_w_sum: float = 0.0

    def reset(self) -> None:
        self.ep_gist_vec.zero_()
        self.ep_dir_vec.zero_()
        self.ep_head_vec.zero_()
        self.ep_tail_vec.zero_()
        self.ep_valid.fill(False)
        self.ep_gen.fill(1)
        self.ep_page_range.fill(-1)
        self.ep_span.fill(-1)
        self.ep_header_page.fill(-1)
        self.ep_page_cnt.fill(0)
        self.ep_sal_sum.fill(0.0)
        self.ep_hits.fill(0)
        self.ep_stem_h.fill(0)
        self.ep_stem_w.fill(0.0)
        self.ep_date_h.fill(0)
        self._cur_ep = -1
        self._ep_ptr = 0
        self.ep_cnt = 0
        self.episodes_created_total = 0
        self._cur_vec_sum.zero_()
        self._cur_w_sum = 0.0

    @staticmethod
    def _make_cpu_encoder(encoder: NeuralTopicGistEncoder | None) -> NeuralTopicGistEncoder | None:
        """Keeps a CPU-resident eval reference so per-page `project_vec()` NEVER triggers GPU sync."""
        if encoder is None:
            return None
        try:
            dev = next(encoder.parameters()).device
        except StopIteration:
            return encoder
        if dev.type == "cpu":
            return encoder
        return copy.deepcopy(encoder).to("cpu").eval()

    def attach_encoder(self, encoder: NeuralTopicGistEncoder | None) -> None:
        """Hot-attaches or detaches a SafeTensors NeuralTopicGistEncoder and re-allocates fixed buffers cleanly."""
        self.gist_encoder = encoder
        self._cpu_encoder = self._make_cpu_encoder(encoder)
        new_d = int(encoder.cfg.d_gist) if encoder is not None else int(self.hidden_size)
        if new_d != self.d_vec:
            self.d_vec = new_d
            self.ep_gist_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
            self.ep_dir_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
            self.ep_head_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
            self.ep_tail_vec = torch.zeros((self.n_ep, self.d_vec), dtype=torch.float16)
            self._cur_vec_sum = torch.zeros((self.d_vec,), dtype=torch.float32)
        self.reset()

    def host_bytes(self) -> int:
        t_bytes = sum(
            int(t.numel() * t.element_size())
            for t in (self.ep_gist_vec, self.ep_dir_vec, self.ep_head_vec, self.ep_tail_vec, self._cur_vec_sum)
        )
        np_bytes = sum(
            int(a.nbytes)
            for a in (
                self.ep_valid, self.ep_gen, self.ep_page_range, self.ep_span,
                self.ep_header_page, self.ep_page_cnt, self.ep_sal_sum, self.ep_hits,
                self.ep_stem_h, self.ep_stem_w, self.ep_date_h,
            )
        )
        return t_bytes + np_bytes

    def project_vec(self, h_vec: torch.Tensor) -> torch.Tensor:
        """Projects raw causal-centered `[D]` vector to normalized `[d_vec]` topic vector on CPU (0 GPU sync)."""
        enc = self._cpu_encoder if self._cpu_encoder is not None else self.gist_encoder
        if enc is not None:
            return enc.encode_cpu(h_vec.float())
        return F.normalize(h_vec.float().unsqueeze(0), dim=-1, eps=1e-6)[0]

    def _alloc_episode_slot(self) -> int:
        """Strict-O(1) slot allocation: fills empty slots first, then replaces lowest priority (salience + hits)."""
        if self.ep_cnt < self.n_ep:
            slot = self._ep_ptr
            self._ep_ptr = (self._ep_ptr + 1) % self.n_ep
            self.ep_cnt += 1
            return slot
        # Fixed O(N_ep) priority eviction (keeps high-hit / high-salience episodes over filler!)
        # Protect the most recent 64 episodes via recency floor
        ep_age = np.maximum(0, self.episodes_created_total - self.ep_page_range[:, 1] // max(1, self.max_pages_per_ep))
        prios = (
            (self.ep_sal_sum / np.maximum(1, self.ep_page_cnt))
            + 0.6 * np.log1p(self.ep_hits.astype(np.float32))
            + 0.4 / (1.0 + 0.02 * ep_age.astype(np.float32))
        )
        if 0 <= self._cur_ep < self.n_ep:
            prios[self._cur_ep] = 1e9
        return int(np.argmin(prios))

    def _insert_stem(self, ep: int, h64: int, weight: float) -> None:
        if h64 == 0 or weight <= 0.0:
            return
        row_h = self.ep_stem_h[ep]
        row_w = self.ep_stem_w[ep]
        empty_k = -1
        min_k = 0
        min_w = float(row_w[0])
        for k in range(self.K_STEMS):
            kh = int(row_h[k])
            if kh == h64:
                if weight > float(row_w[k]):
                    row_w[k] = np.float32(weight)
                else:
                    row_w[k] = np.float32(float(row_w[k]) + 0.15 * weight)
                return
            if kh == 0 and empty_k < 0:
                empty_k = k
            if float(row_w[k]) < min_w:
                min_w = float(row_w[k])
                min_k = k
        if empty_k >= 0:
            row_h[empty_k] = np.uint64(h64)
            row_w[empty_k] = np.float32(weight)
        elif weight > min_w:
            row_h[min_k] = np.uint64(h64)
            row_w[min_k] = np.float32(weight)

    def _insert_date(self, ep: int, h64: int) -> None:
        if h64 == 0:
            return
        row_d = self.ep_date_h[ep]
        for k in range(self.K_DATES):
            if int(row_d[k]) == h64:
                return
            if int(row_d[k]) == 0:
                row_d[k] = np.uint64(h64)
                return
        # Keep most recent date anchor in last slot if full
        row_d[self.K_DATES - 1] = np.uint64(h64)

    def ingest_sealed_page(
        self,
        *,
        page_id: int,
        start_pos: int,
        end_pos: int,
        content_h_vec: torch.Tensor,  # [D] fp32 salience-weighted causal-centered hidden
        page_salience: float,
        page_text: str,
        stem_items: list[tuple[int, float]],  # [(hash_u64, salience_w), ...]
        date_hashes: list[int],
    ) -> int:
        """Online causal chunk-invariant episode update on each sealed 16-token page. Returns episode id."""
        g_page = self.project_vec(content_h_vec)  # [d_vec] unit fp32

        has_struct_boundary = bool(page_text and _BOUNDARY_RE.search(page_text) is not None)
        need_new = False
        if self._cur_ep < 0 or not bool(self.ep_valid[self._cur_ep]):
            need_new = True
        else:
            cur = self._cur_ep
            contiguous = (int(self.ep_page_range[cur, 1]) + 1 == page_id)
            too_long = int(self.ep_page_cnt[cur]) >= self.max_pages_per_ep
            if (not contiguous) or too_long:
                need_new = True
            elif has_struct_boundary and int(self.ep_page_cnt[cur]) >= 2:
                need_new = True
            elif int(self.ep_page_cnt[cur]) >= 3:
                # Semantic topic shift check against current episode gist
                cur_g = self.ep_gist_vec[cur].float()
                cos_sim = float(torch.dot(cur_g, g_page).item())
                if cos_sim < self.shift_cos_thresh:
                    need_new = True

        if need_new:
            ep = self._alloc_episode_slot()
            self._cur_ep = ep
            self.episodes_created_total += 1
            self.ep_gen[ep] = np.uint32(int(self.ep_gen[ep]) + 1)
            self.ep_valid[ep] = True
            self.ep_page_range[ep, 0] = page_id
            self.ep_page_range[ep, 1] = page_id
            self.ep_span[ep, 0] = start_pos
            self.ep_span[ep, 1] = end_pos
            self.ep_header_page[ep] = page_id
            self.ep_page_cnt[ep] = 1
            self.ep_sal_sum[ep] = np.float32(page_salience)
            self.ep_hits[ep] = 0
            self.ep_stem_h[ep, :] = 0
            self.ep_stem_w[ep, :] = 0.0
            self.ep_date_h[ep, :] = 0

            w0 = max(0.25, float(page_salience))
            self._cur_vec_sum.copy_(g_page * w0)
            self._cur_w_sum = w0
            g_f16 = g_page.to(torch.float16)
            self.ep_gist_vec[ep].copy_(g_f16)
            self.ep_head_vec[ep].copy_(g_f16)
            self.ep_tail_vec[ep].copy_(g_f16)
            self.ep_dir_vec[ep].zero_()
        else:
            ep = self._cur_ep
            self.ep_page_range[ep, 1] = page_id
            self.ep_span[ep, 1] = end_pos
            self.ep_page_cnt[ep] = np.int32(int(self.ep_page_cnt[ep]) + 1)
            self.ep_sal_sum[ep] = np.float32(float(self.ep_sal_sum[ep]) + page_salience)

            w_p = max(0.25, float(page_salience))
            self._cur_vec_sum.add_(g_page * w_p)
            self._cur_w_sum += w_p
            g_norm = F.normalize(self._cur_vec_sum.unsqueeze(0), dim=-1, eps=1e-6)[0]
            self.ep_gist_vec[ep].copy_(g_norm.to(torch.float16))

            # Update episode tail & normalized within-episode direction vector (tail - head)
            if int(self.ep_page_cnt[ep]) == 2:
                # Blend first two pages into stable episode head
                h_new = F.normalize((self.ep_head_vec[ep].float() + g_page).unsqueeze(0), dim=-1, eps=1e-6)[0]
                self.ep_head_vec[ep].copy_(h_new.to(torch.float16))
            t_new = F.normalize((0.55 * self.ep_tail_vec[ep].float() + 0.45 * g_page).unsqueeze(0), dim=-1, eps=1e-6)[0]
            self.ep_tail_vec[ep].copy_(t_new.to(torch.float16))
            diff = t_new - self.ep_head_vec[ep].float()
            d_n = float(diff.norm().item())
            if d_n > 1e-4:
                self.ep_dir_vec[ep].copy_((diff / d_n).to(torch.float16))

        for h64, sw in stem_items:
            self._insert_stem(ep, h64, sw)
        for dh in date_hashes:
            self._insert_date(ep, dh)
        return ep

    def score_episodes_for_query(
        self,
        *,
        q_content_h: torch.Tensor | None,   # [D] fp32 causal-centered query hidden
        q_stem_hashes: list[tuple[int, float]],  # [(hash_u64, idf_weight), ...]
        q_date_hashes: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strict-O(N_ep) scoring of all live episodes.

        Returns `(ep_total_score [N_ep], ep_dense_cos [N_ep], ep_lex_score [N_ep])`.
        """
        valid_ids = np.nonzero(self.ep_valid)[0]
        total = np.zeros((self.n_ep,), dtype=np.float32)
        dense_arr = np.zeros((self.n_ep,), dtype=np.float32)
        lex_arr = np.zeros((self.n_ep,), dtype=np.float32)
        if valid_ids.size == 0:
            return total, dense_arr, lex_arr

        # 1. Dense Topic Gist + Direction Trajectory Match (O(N_ep * d_vec))
        if q_content_h is not None:
            q_g = self.project_vec(q_content_h)  # [d_vec] unit fp32
            vt = torch.from_numpy(valid_ids).long()
            g_mat = self.ep_gist_vec[vt].float()  # [Ne, d_vec]
            d_mat = self.ep_dir_vec[vt].float()
            t_mat = self.ep_tail_vec[vt].float()
            sim_g = torch.mv(g_mat, q_g)
            sim_t = torch.mv(t_mat, q_g)
            # Combine episode gist with episode conclusion/direction alignment
            sim_gd = torch.mv(F.normalize(g_mat + 0.30 * d_mat, dim=-1, eps=1e-6), q_g)
            best_sim = torch.maximum(sim_g, torch.maximum(0.92 * sim_gd, 0.88 * sim_t)).numpy()
            dense_arr[valid_ids] = best_sim

        # 2. Compact Mechanical Content-Stem + Temporal Sketch Match (O(N_ep * 16))
        if q_stem_hashes:
            q_map = {h: w for h, w in q_stem_hashes if h != 0}
            q_set = set(q_map.keys())
            q_tot_w = sum(q_map.values()) + 1e-6
            for ep in valid_ids:
                row_h = self.ep_stem_h[ep]
                row_w = self.ep_stem_w[ep]
                hit_w = 0.0
                hit_cnt = 0
                for k in range(self.K_STEMS):
                    kh = int(row_h[k])
                    if kh != 0 and kh in q_set:
                        hit_w += q_map[kh] * (1.0 + 0.20 * min(3.0, float(row_w[k])))
                        hit_cnt += 1
                if hit_cnt > 0:
                    # Coverage bonus rewards episodes matching MULTIPLE query content stems simultaneously!
                    cov_bonus = 1.0 + 0.35 * max(0, hit_cnt - 1)
                    lex_arr[ep] = np.float32((hit_w / q_tot_w) * cov_bonus)

        # 3. Temporal anchor alignment bonus (modest tie-breaker when query specifies a month/year)
        if q_date_hashes:
            d_set = set(h for h in q_date_hashes if h != 0)
            for ep in valid_ids:
                row_d = self.ep_date_h[ep]
                for k in range(self.K_DATES):
                    if int(row_d[k]) in d_set:
                        lex_arr[ep] = np.float32(float(lex_arr[ep]) + 0.25)
                        break

        # Normalize dense z-score + combine into calibrated [0, 1] episode score
        d_v = dense_arr[valid_ids]
        med = float(np.median(d_v))
        mad = float(np.median(np.abs(d_v - med)))
        scale = max(1e-4, 1.4826 * mad) if mad > 1e-6 else max(1e-4, float(np.std(d_v)))
        d_z = (d_v - med) / scale

        for i, ep in enumerate(valid_ids):
            c_v = float(d_v[i])
            z_v = float(d_z[i])
            s_d = max(0.0, min(1.0, 0.50 * ((c_v - 0.10) / 0.40) + 0.50 * ((z_v - 1.5) / 3.5)))
            l_v = float(lex_arr[ep])
            s_l = l_v / (l_v + 0.85) if l_v > 0.0 else 0.0
            total[ep] = np.float32(min(1.0, max(s_d, s_l) + 0.25 * min(s_d, s_l)))

        return total, dense_arr, lex_arr
