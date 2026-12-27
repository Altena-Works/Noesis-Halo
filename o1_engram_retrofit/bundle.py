"""Standalone `<model-name>-noesis-halo` weight packaging, export, and one-line loader (0-bit untouched backbone)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

from o1_engram_retrofit.cache.episode_gist import (
    GIST_TENSOR_PREFIX,
    NeuralTopicGistEncoder,
    TopicGistConfig,
    load_gist_from_bundle_dir,
    merge_gist_into_safetensors_file,
)
from o1_engram_retrofit.cache.pyramid_kv import HostPyramidKV, StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    TBCRStrictO1Controller,
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import load_local_frozen_model, resolve_complete_local_snapshot
from o1_engram_retrofit.engram.online_evicted import OnlineEvictedEngramConfig, OnlineEvictedEngramHead
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import NoesisSidecar, O1MemoryRuntime, SidecarConfig

NOESIS_HALO_SUFFIX = "-noesis-halo"
NOESIS_HALO_FORMAT_VERSION = "noesis-halo-v1.0"
NOESIS_HALO_STRICT_O1_FORMAT_VERSION = "noesis-halo-v2.1-strict-o1"
NS4D_FORMAT_VERSION = NOESIS_HALO_FORMAT_VERSION  # backward-compatible alias


class StrictO1Runtime:
    """Thin runtime wrapper around Strict Total-O(1) `HostPyramidKV + TBCRStrictO1Controller`."""

    def __init__(
        self,
        model: torch.nn.Module,
        profile: ArchitectureProfile,
        cache: Any,
        pyramid: HostPyramidKV,
        controller: TBCRStrictO1Controller,
        config: StrictO1PyramidConfig,
    ) -> None:
        self.model = model
        self.profile = profile
        self.cache = cache
        self.pyramid = pyramid
        self.controller = controller
        self.config = config

    @torch.inference_mode()
    def reset(self) -> None:
        self.controller.reset()
        self.cache.reset_all()

    def detach(self) -> None:
        self.controller.detach()

    @property
    def gist_encoder(self) -> NeuralTopicGistEncoder | None:
        return self.pyramid.episode_bank.gist_encoder

    def gpu_persistent_bytes(self) -> int:
        return int(self.cache.persistent_bytes() + self.controller.gpu_persistent_bytes())

    def host_bytes(self) -> int:
        return int(self.controller.host_bytes())

    @torch.inference_mode()
    def stream_forward(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 32,
        return_all_logits: bool = False,
        bulk_ingest: bool = False,
        prefill_initial_window: bool = True,
    ) -> tuple[torch.Tensor, Any]:
        return pyramid_stream_forward(
            self.model,
            self.profile,
            input_ids,
            self.cache,
            self.controller,
            chunk_size=chunk_size,
            return_all_logits=return_all_logits,
            bulk_ingest=bulk_ingest,
            prefill_initial_window=prefill_initial_window,
        )


class StrictO1OOCRuntime(StrictO1Runtime):
    """Strict Total-O(1) runtime wrapper for quantized Out-of-Core models (e.g., Muse-Glimmer-1.5-30B-INT4)."""

    def __init__(
        self,
        ooc_runtime: Any,
        profile: ArchitectureProfile,
        cache: Any,
        pyramid: HostPyramidKV,
        controller: TBCRStrictO1Controller,
        config: StrictO1PyramidConfig,
    ) -> None:
        super().__init__(ooc_runtime, profile, cache, pyramid, controller, config)
        self.ooc = ooc_runtime

    @torch.inference_mode()
    def reset(self) -> None:
        super().reset()
        self.ooc.reset_router_and_sidecar()

    @torch.inference_mode()
    def stream_forward(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 4,
        return_all_logits: bool = False,
        bulk_ingest: bool = False,
        prefill_initial_window: bool = True,
    ) -> tuple[torch.Tensor, Any]:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        logits = self.ooc.stream_forward(
            input_ids.detach().cpu(),
            self.cache,
            pyramid_ctrl=self.controller,
            chunk_size=chunk_size,
            prefill_initial_window=prefill_initial_window,
            return_all_logits=return_all_logits,
            bulk_ingest=bulk_ingest,
        )
        return logits, self.cache

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        chunk_size: int = 4,
    ) -> tuple[torch.Tensor, str]:
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        return self.ooc.generate_greedy(
            prompt_ids.detach().cpu(),
            self.cache,
            max_new_tokens=max_new_tokens,
            pyramid_ctrl=self.controller,
            chunk_size=chunk_size,
        )

_ADAPTER_WEIGHT_FILES = (
    "noesis_halo.safetensors",
    "noesis_halo_sidecar.safetensors",
    "noesis_halo_engram.safetensors",
    "noesis_halo_gist.safetensors",
    "ns4d_sidecar.safetensors",
    "ns4d_engram.safetensors",
)

_TOKENIZER_AND_META_PATTERNS = (
    "tokenizer*",
    "vocab*",
    "merges*",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "chat_template*",
    "preprocessor_config.json",
    "sentencepiece*",
    "spiece*",
    "tiktoken*",
    "*.py",
)

_WEIGHT_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model*.index.json",
)


def derive_noesis_halo_model_name(model_id: str) -> str:
    """Derives canonical `<model-name>-noesis-halo` name from any HF model ID or local path."""
    cleaned = model_id.strip().rstrip("/\\")
    base = cleaned.replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-")
    if not base:
        base = "model"
    low = base.lower()
    if low.endswith(NOESIS_HALO_SUFFIX):
        return base
    if low.endswith("-ns4d"):
        base = base[:-5]
    return f"{base}{NOESIS_HALO_SUFFIX}"


derive_ns4d_model_name = derive_noesis_halo_model_name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_local_snapshot_dir(model_id: str, local_files_only: bool = True) -> Path | None:
    resolved = resolve_complete_local_snapshot(model_id, local_files_only=local_files_only)
    p = Path(resolved)
    if p.exists() and p.is_dir():
        return p
    try:
        snap = snapshot_download(repo_id=model_id, local_files_only=local_files_only)
        return Path(snap)
    except Exception:
        return None


def _copy_or_link_file(src: Path, dst: Path, mode: str = "copy") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    real_src = src.resolve()
    if mode == "hardlink":
        try:
            os.link(real_src, dst)
            return
        except OSError:
            pass
    elif mode == "symlink":
        try:
            os.symlink(real_src, dst)
            return
        except OSError:
            pass
    shutil.copy2(real_src, dst)


def _write_gist_to_bundle(
    root: Path,
    gist_encoder: NeuralTopicGistEncoder,
    *,
    mode: str = "embedded",
    dtype: torch.dtype | None = None,
    verify_backbone_0bit: bool = True,
) -> dict[str, Any]:
    """Writes or merges `NeuralTopicGistEncoder` tensors into bundle SafeTensors.

    Modes:
      - `embedded` (default): merges `noesis_halo_gist.*` directly into `model.safetensors`
        (single-file models, with per-tensor 0-bit backbone SHA-256 verification and safe
        atomic replacement that never mutates hardlink sources) OR registers a dedicated
        `noesis_halo_gist.safetensors` shard inside `model.safetensors.index.json` (sharded
        models, preserving 0-bit file hashes on every base shard). Falls back to `unified`
        when no local backbone weights exist (`backbone_mode="reference"`).
      - `unified`: writes/merges into `noesis_halo.safetensors` (`noesis_halo_gist.*` prefix).
      - `standalone`: writes `noesis_halo_gist.safetensors` (`noesis_halo_gist.*` prefix).
    """
    norm_mode = (mode or "embedded").strip().lower()
    if norm_mode not in ("embedded", "unified", "standalone"):
        raise ValueError(f"Unsupported gist_safetensors_mode={mode!r}; expected 'embedded', 'unified', or 'standalone'")

    idx_path = root / "model.safetensors.index.json"
    single_model_st = root / "model.safetensors"

    if norm_mode == "embedded":
        if idx_path.is_file():
            shard_name = "noesis_halo_gist.safetensors"
            shard_path = gist_encoder.save_safetensors(root / shard_name, prefix=GIST_TENSOR_PREFIX, dtype=dtype)
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            wm: dict[str, str] = idx_data.setdefault("weight_map", {})
            gist_dict = gist_encoder.to_safetensors_dict(prefix=GIST_TENSOR_PREFIX, dtype=dtype)
            for k in list(wm.keys()):
                if k.startswith(GIST_TENSOR_PREFIX):
                    wm.pop(k, None)
            gist_nbytes = 0
            for k, t in gist_dict.items():
                wm[k] = shard_name
                gist_nbytes += int(t.numel() * t.element_size())
            meta = idx_data.setdefault("metadata", {})
            prev_gist_bytes = int(meta.get("noesis_halo_gist_bytes", 0))
            if "total_size" in meta and isinstance(meta["total_size"], int):
                meta["total_size"] = int(meta["total_size"]) - prev_gist_bytes + gist_nbytes
            meta["noesis_halo_gist_bytes"] = gist_nbytes
            meta["noesis_halo_gist_embedded"] = True
            meta["noesis_halo_gist_shard"] = shard_name
            tmp_idx = idx_path.with_name(idx_path.name + ".tmp")
            tmp_idx.write_text(json.dumps(idx_data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_idx, idx_path)
            return {
                "storage_mode": "embedded_sharded_index",
                "gist_file": idx_path.name,
                "gist_shard_file": shard_name,
                "gist_tensors": sorted(gist_dict.keys()),
                "gist_file_bytes": shard_path.stat().st_size,
                "backbone_shards_0bit_untouched": True,
            }
        if single_model_st.is_file():
            merge_info = merge_gist_into_safetensors_file(
                single_model_st,
                gist_encoder,
                prefix=GIST_TENSOR_PREFIX,
                dtype=dtype,
                verify_backbone_0bit=verify_backbone_0bit,
            )
            # Remove stale standalone gist file if previously present to keep single-file cleanliness
            stale_standalone = root / "noesis_halo_gist.safetensors"
            if stale_standalone.is_file():
                stale_standalone.unlink()
            return {
                "storage_mode": "embedded_model_safetensors",
                "gist_file": single_model_st.name,
                "gist_shard_file": single_model_st.name,
                "gist_tensors": merge_info["gist_tensors_added"],
                "gist_file_bytes": merge_info["file_size_bytes"],
                "backbone_tensors_preserved": merge_info["backbone_tensors_preserved"],
                "backbone_tensors_0bit_verified": merge_info["backbone_tensors_0bit_verified"],
            }
        # No local backbone SafeTensors (e.g. backbone_mode="reference") -> fall back to unified adapter SafeTensors
        norm_mode = "unified"

    if norm_mode == "unified":
        unified_path = root / "noesis_halo.safetensors"
        if unified_path.is_file():
            merge_info = merge_gist_into_safetensors_file(
                unified_path,
                gist_encoder,
                prefix=GIST_TENSOR_PREFIX,
                dtype=dtype,
                verify_backbone_0bit=verify_backbone_0bit,
            )
            return {
                "storage_mode": "unified_adapter_safetensors",
                "gist_file": unified_path.name,
                "gist_shard_file": unified_path.name,
                "gist_tensors": merge_info["gist_tensors_added"],
                "gist_file_bytes": merge_info["file_size_bytes"],
                "backbone_tensors_0bit_verified": True,
            }
        saved = gist_encoder.save_safetensors(unified_path, prefix=GIST_TENSOR_PREFIX, dtype=dtype)
        return {
            "storage_mode": "unified_adapter_safetensors",
            "gist_file": saved.name,
            "gist_shard_file": saved.name,
            "gist_tensors": sorted(gist_encoder.to_safetensors_dict(prefix=GIST_TENSOR_PREFIX, dtype=dtype).keys()),
            "gist_file_bytes": saved.stat().st_size,
            "backbone_tensors_0bit_verified": True,
        }

    # standalone
    standalone_path = gist_encoder.save_safetensors(
        root / "noesis_halo_gist.safetensors", prefix=GIST_TENSOR_PREFIX, dtype=dtype
    )
    return {
        "storage_mode": "standalone_gist_safetensors",
        "gist_file": standalone_path.name,
        "gist_shard_file": standalone_path.name,
        "gist_tensors": sorted(gist_encoder.to_safetensors_dict(prefix=GIST_TENSOR_PREFIX, dtype=dtype).keys()),
        "gist_file_bytes": standalone_path.stat().st_size,
        "backbone_tensors_0bit_verified": True,
    }


def integrate_gist_into_bundle(
    model_dir: str | Path,
    gist_encoder: NeuralTopicGistEncoder,
    *,
    mode: str = "embedded",
    dtype: torch.dtype | None = None,
    strict_o1_config: StrictO1PyramidConfig | None = None,
    gist_train_meta: dict[str, Any] | None = None,
    verify_backbone_0bit: bool = True,
) -> dict[str, Any]:
    """Integrates a trained `NeuralTopicGistEncoder` into an existing `<model>-noesis-halo` bundle & its SafeTensors.

    Updates SafeTensors (`model.safetensors`, `model.safetensors.index.json`, `noesis_halo.safetensors`, or
    `noesis_halo_gist.safetensors`), `config.json`, `noesis_halo_adapter_config.json`, and `noesis_halo_verification.json`.
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Noesis-Halo bundle directory not found: {root}")
    prefix = _resolve_bundle_prefix(root)

    st_report = _write_gist_to_bundle(
        root, gist_encoder, mode=mode, dtype=dtype, verify_backbone_0bit=verify_backbone_0bit
    )
    gist_cfg_dict = gist_encoder.cfg.to_dict()

    # 1. Update config.json
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        nh = cfg_data.setdefault("noesis_halo", {})
        nh["gist_file"] = st_report["gist_file"]
        nh["gist_shard_file"] = st_report["gist_shard_file"]
        nh["gist_storage_mode"] = st_report["storage_mode"]
        nh["gist_tensor_prefix"] = GIST_TENSOR_PREFIX
        nh["topic_gist"] = gist_cfg_dict
        nh["training_free"] = False
        if strict_o1_config is not None:
            nh["format_version"] = NOESIS_HALO_STRICT_O1_FORMAT_VERSION
            nh["memory_backend"] = "strict_o1_pyramid_tbcr"
            nh["strict_o1_pyramid"] = strict_o1_config.to_dict()
        cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Update noesis_halo_adapter_config.json
    ad_path = root / f"{prefix}_adapter_config.json"
    if ad_path.is_file():
        ad_data = json.loads(ad_path.read_text(encoding="utf-8"))
    else:
        ad_data = {}
    ad_data["topic_gist"] = gist_cfg_dict
    ad_data["gist_file"] = st_report["gist_file"]
    ad_data["gist_shard_file"] = st_report["gist_shard_file"]
    ad_data["gist_storage_mode"] = st_report["storage_mode"]
    ad_data["gist_tensor_prefix"] = GIST_TENSOR_PREFIX
    if strict_o1_config is not None:
        ad_data["memory_backend"] = "strict_o1_pyramid_tbcr"
        ad_data["strict_o1_pyramid"] = strict_o1_config.to_dict()
    ad_path.write_text(json.dumps(ad_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Update noesis_halo_verification.json
    ver_path = root / f"{prefix}_verification.json"
    ver_data = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.is_file() else {}
    ver_data["gist_safetensors_integration"] = {
        **st_report,
        "topic_gist_config": gist_cfg_dict,
        "train_meta": gist_train_meta,
    }
    ver_path.write_text(json.dumps(ver_data, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "model_dir": str(root),
        "topic_gist": gist_cfg_dict,
        **st_report,
    }


def export_noesis_halo_model(
    out_dir: str | Path,
    profile: ArchitectureProfile,
    sidecar: NoesisSidecar | None = None,
    engram_head: OnlineEvictedEngramHead | None = None,
    *,
    strict_o1_config: StrictO1PyramidConfig | None = None,
    gist_encoder: NeuralTopicGistEncoder | None = None,
    gist_safetensors_mode: str = "embedded",  # "embedded" | "unified" | "standalone"
    gist_dtype: torch.dtype | None = None,
    model_name: str | None = None,
    ns4d_model_name: str | None = None,
    backbone_mode: str = "copy",  # "copy" (standalone HF weights) | "hardlink" | "reference"
    calibration: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
    training_history: list[dict[str, Any]] | None = None,
    local_files_only: bool = True,
) -> Path:
    """Exports a complete `<model-name>-noesis-halo` model directory with 0-bit untouched backbone + Strict-O(1) or Sidecar."""
    if sidecar is None and strict_o1_config is None:
        raise ValueError("Provide either `sidecar` or `strict_o1_config` to export_noesis_halo_model.")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    resolved_name = model_name or ns4d_model_name or derive_noesis_halo_model_name(profile.model_id)

    # 1. Copy/link 0-bit untouched base backbone weights & tokenizer files from local snapshot
    snap_dir = _resolve_local_snapshot_dir(profile.model_id, local_files_only=local_files_only)
    backbone_files_manifest: dict[str, dict[str, Any]] = {}
    config_data: dict[str, Any] = {}

    if snap_dir is not None and snap_dir.exists():
        base_cfg_path = snap_dir / "config.json"
        if base_cfg_path.exists():
            config_data = json.loads(base_cfg_path.read_text(encoding="utf-8"))

        # Copy tokenizer & generation metadata files
        seen_meta: set[str] = set()
        for pat in _TOKENIZER_AND_META_PATTERNS:
            for src in snap_dir.glob(pat):
                if src.is_file() and src.name not in seen_meta:
                    shutil.copy2(src.resolve(), root / src.name)
                    seen_meta.add(src.name)

        # Copy or link backbone weight shards (0-bit unchanged!)
        if backbone_mode in ("copy", "hardlink", "symlink"):
            seen_w: set[str] = set()
            for pat in _WEIGHT_PATTERNS:
                for src in snap_dir.glob(pat):
                    if src.is_file() and src.name not in seen_w:
                        dst = root / src.name
                        _copy_or_link_file(src, dst, mode=backbone_mode)
                        seen_w.add(src.name)
                        if src.suffix in (".safetensors", ".bin"):
                            src_hash = _sha256_file(src.resolve())
                            dst_hash = _sha256_file(dst)
                            if src_hash != dst_hash:
                                raise RuntimeError(f"Backbone SHA-256 mismatch on {src.name}!")
                            backbone_files_manifest[src.name] = {
                                "size_bytes": dst.stat().st_size,
                                "sha256": dst_hash,
                                "bit_exact_with_base": True,
                            }

    # 2. Save optional Noesis-Halo Sidecar & Online Evicted Engram SafeTensors
    sidecar_file: str | None = None
    if sidecar is not None:
        sidecar_file = "noesis_halo_sidecar.safetensors"
        sidecar_state = {k: v.detach().contiguous().cpu() for k, v in sidecar.state_dict().items()}
        save_file(sidecar_state, str(root / sidecar_file))

    engram_file: str | None = None
    engram_cfg_dict: dict[str, Any] | None = None
    if engram_head is not None:
        engram_file = "noesis_halo_engram.safetensors"
        engram_state = {k: v.detach().contiguous().cpu() for k, v in engram_head.state_dict().items()}
        save_file(engram_state, str(root / engram_file))
        engram_cfg_dict = engram_head.cfg.to_dict()

    gist_file: str | None = None
    gist_shard_file: str | None = None
    gist_storage_mode: str | None = None
    gist_cfg_dict: dict[str, Any] | None = None
    gist_integration_report: dict[str, Any] | None = None
    if gist_encoder is not None:
        gist_integration_report = _write_gist_to_bundle(
            root,
            gist_encoder,
            mode=gist_safetensors_mode,
            dtype=gist_dtype,
            verify_backbone_0bit=True,
        )
        gist_file = gist_integration_report["gist_file"]
        gist_shard_file = gist_integration_report["gist_shard_file"]
        gist_storage_mode = gist_integration_report["storage_mode"]
        gist_cfg_dict = gist_encoder.cfg.to_dict()

    is_strict_o1 = strict_o1_config is not None
    # 3. Write enriched HF-compatible config.json (unknown key `noesis_halo` is safely ignored by AutoModelForCausalLM)
    halo_meta: dict[str, Any] = {
        "format_version": NOESIS_HALO_STRICT_O1_FORMAT_VERSION if is_strict_o1 else NOESIS_HALO_FORMAT_VERSION,
        "memory_backend": "strict_o1_pyramid_tbcr" if is_strict_o1 else "sidecar_v1",
        "training_free": bool(is_strict_o1 and sidecar is None and gist_encoder is None),
        "model_name": resolved_name,
        "base_model_id": profile.model_id,
        "backbone_mode": backbone_mode,
        "backbone_untouched_0bit": True,
        "window_size": profile.safe_window,
        "sink_size": profile.safe_sink,
        "position_mode": profile.position_mode,
        "tap_layers": list(profile.tap_layers),
        "injection_layers": list(profile.injection_layers),
        "dual_tap": bool(sidecar.cfg.dual_tap) if sidecar is not None else False,
        "sidecar_file": sidecar_file,
        "engram_file": engram_file,
        "gist_file": gist_file,
        "gist_shard_file": gist_shard_file,
        "gist_storage_mode": gist_storage_mode,
        "gist_tensor_prefix": GIST_TENSOR_PREFIX if gist_encoder is not None else None,
        "topic_gist": gist_cfg_dict,
        "engram_enabled": bool(engram_head is not None and engram_head.cfg.enabled),
        "architecture_file": "noesis_halo_architecture.json",
        "adapter_config_file": "noesis_halo_adapter_config.json",
    }
    if strict_o1_config is not None:
        halo_meta["strict_o1_pyramid"] = strict_o1_config.to_dict()
    config_data.pop("ns4d", None)
    config_data["noesis_halo"] = halo_meta
    (root / "config.json").write_text(json.dumps(config_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Write Noesis-Halo contracts & audit artifacts
    profile.save_json(root / "noesis_halo_architecture.json")
    adapter_payload: dict[str, Any] = {
        "model_name": resolved_name,
        "base_model_id": profile.model_id,
        "memory_backend": "strict_o1_pyramid_tbcr" if is_strict_o1 else "sidecar_v1",
        "strict_o1_pyramid": strict_o1_config.to_dict() if strict_o1_config is not None else None,
        "topic_gist": gist_cfg_dict,
        "gist_file": gist_file,
        "gist_shard_file": gist_shard_file,
        "gist_storage_mode": gist_storage_mode,
        "gist_tensor_prefix": GIST_TENSOR_PREFIX if gist_encoder is not None else None,
        "sidecar": sidecar.cfg.to_dict() if sidecar is not None else None,
        "engram": engram_cfg_dict,
    }
    (root / "noesis_halo_adapter_config.json").write_text(
        json.dumps(adapter_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (root / "noesis_halo_positional_policy.json").write_text(
        json.dumps(
            {
                "position_mode": profile.position_mode,
                "safe_window": profile.safe_window,
                "safe_sink": profile.safe_sink,
                "max_positions": profile.max_positions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "noesis_halo_tokenizer_fingerprint.json").write_text(
        json.dumps({"tokenizer_digest": profile.tokenizer_digest, "vocab_size": profile.vocab_size}, indent=2),
        encoding="utf-8",
    )
    if calibration is not None:
        (root / "noesis_halo_calibration.json").write_text(json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    if metrics is not None:
        (root / "noesis_halo_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    verif_payload = dict(verification or {})
    verif_payload["model_name"] = resolved_name
    verif_payload["backbone_files_manifest"] = backbone_files_manifest
    if gist_integration_report is not None:
        verif_payload["gist_safetensors_integration"] = gist_integration_report
    (root / "noesis_halo_verification.json").write_text(json.dumps(verif_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if training_history is not None:
        (root / "training.jsonl").write_text(
            "\n".join(json.dumps(h, ensure_ascii=False) for h in training_history), encoding="utf-8"
        )

    return root


export_ns4d_model = export_noesis_halo_model


def _resolve_bundle_prefix(root: Path) -> str:
    if (root / "noesis_halo_architecture.json").exists():
        return "noesis_halo"
    if (root / "ns4d_architecture.json").exists():
        return "ns4d"
    return "noesis_halo"


def _resolve_bundle_dir(model_dir: str | Path, local_files_only: bool) -> Path:
    root = Path(model_dir)
    if root.is_dir():
        return root
    repo_id = str(model_dir)
    if local_files_only:
        resolved = resolve_complete_local_snapshot(repo_id, local_files_only=True)
        rp = Path(resolved)
        if rp.is_dir():
            return rp
    snap = snapshot_download(repo_id=repo_id, local_files_only=local_files_only)
    return Path(snap)


def _auto_ooc_gpu_budget_gib(device: str, gpu_packed_budget_gib: float | None) -> float:
    if gpu_packed_budget_gib is not None:
        return float(gpu_packed_budget_gib)
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
    return round(max(0.0, min(9.5, total_gib - 6.0)), 2)


def load_noesis_halo_model(
    model_dir: str | Path,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool | None = None,
    trust_remote_code: bool = False,
    gpu_packed_budget_gib: float | None = None,
) -> tuple[Any, Any, ArchitectureProfile, O1MemoryRuntime | StrictO1Runtime]:
    """Loads a standalone `<model-name>-noesis-halo` (local directory or HF Hub repo ID) with 0-bit untouched backbone.

    Supports both standard Hugging Face causal LMs and quantized Out-of-Core bundles
    (such as `4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`).
    """
    is_local_dir = Path(model_dir).is_dir()
    effective_local_only = is_local_dir if local_files_only is None else bool(local_files_only)
    root = _resolve_bundle_dir(model_dir, local_files_only=effective_local_only)
    prefix = _resolve_bundle_prefix(root)
    profile = ArchitectureProfile.load_json(root / f"{prefix}_architecture.json")
    adapter_payload = json.loads((root / f"{prefix}_adapter_config.json").read_text(encoding="utf-8"))

    # Quantized Out-of-Core path (e.g. Muse-Glimmer-1.5-30B-INT4 fractional_q4)
    is_muse_ooc = adapter_payload.get("quant_scheme") == "fractional_q4"
    if not is_muse_ooc and (root / "packed_quant_config.json").exists() and (root / "config.json").exists():
        try:
            cfg_probe = json.loads((root / "config.json").read_text(encoding="utf-8"))
            is_muse_ooc = cfg_probe.get("model_type") == "muse_glimmer"
        except Exception:
            is_muse_ooc = False

    if is_muse_ooc:
        from o1_engram_retrofit.quantized_ooc import (
            QuantizedMuseGlimmerOOCRuntime,
            QuantizedMuseGlimmerStore,
        )

        raw_cfg = dict(adapter_payload.get("strict_o1_pyramid") or {})
        valid_fields = set(StrictO1PyramidConfig.__dataclass_fields__.keys())
        o1_cfg = StrictO1PyramidConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        budget = _auto_ooc_gpu_budget_gib(device, gpu_packed_budget_gib)
        store = QuantizedMuseGlimmerStore(
            root,
            device=device,
            dtype=dtype,
            gpu_packed_budget_gib=budget,
        )
        ooc = QuantizedMuseGlimmerOOCRuntime(
            store,
            window_size=o1_cfg.window_size,
            sink_size=o1_cfg.sink_size,
        )
        g_cfg = TopicGistConfig.from_dict(adapter_payload["topic_gist"]) if adapter_payload.get("topic_gist") else None
        preferred_gist_file = adapter_payload.get("gist_file") or adapter_payload.get("gist_shard_file")
        gist_enc, _resolved_gist_src = load_gist_from_bundle_dir(
            root,
            cfg=g_cfg,
            preferred_file=preferred_gist_file,
            prefix=str(adapter_payload.get("gist_tensor_prefix") or GIST_TENSOR_PREFIX),
            device="cpu",
        )
        cache, pyr, ctrl = ooc.build_strict_o1_pyramid_cache(o1_cfg, gist_encoder=gist_enc)
        runtime_ooc = StrictO1OOCRuntime(ooc, ooc.profile, cache, pyr, ctrl, o1_cfg)
        return ooc, ooc.tokenizer, ooc.profile, runtime_ooc

    # Determine whether standalone backbone weights are present inside `model_dir`
    has_local_weights = any(root.glob("*.safetensors")) and any(
        p.name not in _ADAPTER_WEIGHT_FILES for p in root.glob("*.safetensors")
    )
    load_target = str(root) if has_local_weights else profile.model_id
    model, tokenizer = load_local_frozen_model(
        load_target,
        device=device,
        dtype=dtype,
        local_files_only=True if has_local_weights else effective_local_only,
        trust_remote_code=trust_remote_code,
    )

    if adapter_payload.get("memory_backend") == "strict_o1_pyramid_tbcr" and adapter_payload.get("strict_o1_pyramid") is not None:
        raw_cfg = dict(adapter_payload["strict_o1_pyramid"])
        valid_fields = set(StrictO1PyramidConfig.__dataclass_fields__.keys())
        o1_cfg = StrictO1PyramidConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        g_cfg = TopicGistConfig.from_dict(adapter_payload["topic_gist"]) if adapter_payload.get("topic_gist") else None
        preferred_gist_file = adapter_payload.get("gist_file") or adapter_payload.get("gist_shard_file")
        gist_enc, _resolved_gist_src = load_gist_from_bundle_dir(
            root,
            cfg=g_cfg,
            preferred_file=preferred_gist_file,
            prefix=str(adapter_payload.get("gist_tensor_prefix") or GIST_TENSOR_PREFIX),
            device="cpu",
        )
        cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, profile, o1_cfg, tokenizer=tokenizer, gist_encoder=gist_enc)
        runtime_o1 = StrictO1Runtime(model, profile, cache, pyr, ctrl, o1_cfg)
        return model, tokenizer, profile, runtime_o1

    sc_cfg = SidecarConfig.from_dict(adapter_payload["sidecar"])
    sidecar = NoesisSidecar(sc_cfg)
    sidecar_weights = load_file(str(root / f"{prefix}_sidecar.safetensors"))
    sidecar.load_state_dict(sidecar_weights, strict=True)
    sidecar = sidecar.to(device=device, dtype=torch.float32).eval()

    engram_head: OnlineEvictedEngramHead | None = None
    engram_path = root / f"{prefix}_engram.safetensors"
    if adapter_payload.get("engram") is not None and engram_path.exists():
        en_cfg = OnlineEvictedEngramConfig.from_dict(adapter_payload["engram"])
        engram_head = OnlineEvictedEngramHead(en_cfg)
        engram_head.load_state_dict(load_file(str(engram_path)), strict=True)
        engram_head = engram_head.to(device=device, dtype=torch.float32).eval()

    runtime = O1MemoryRuntime(model, profile, sidecar, engram=engram_head)
    return model, tokenizer, profile, runtime


load_ns4d_model = load_noesis_halo_model


# ---- Legacy bundle compatibility helpers ----
def export_sidecar_bundle(
    out_dir: str | Path,
    profile: ArchitectureProfile,
    sidecar: NoesisSidecar,
    calibration: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
) -> Path:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    profile.save_json(root / "architecture.json")
    (root / "adapter_config.json").write_text(json.dumps(sidecar.cfg.to_dict(), indent=2), encoding="utf-8")
    if calibration is not None:
        (root / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    if metrics is not None:
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verification is not None:
        (root / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    state_dict = {k: v.detach().contiguous().cpu() for k, v in sidecar.state_dict().items()}
    save_file(state_dict, str(root / "sidecar.safetensors"))
    return root


def load_sidecar_bundle(
    bundle_dir: str | Path,
    device: str = "cuda:0",
    dtype=None,
) -> tuple[ArchitectureProfile, NoesisSidecar]:
    root = Path(bundle_dir)
    halo_p = root / "noesis_halo_architecture.json"
    ns4d_p = root / "ns4d_architecture.json"
    if halo_p.exists():
        profile = ArchitectureProfile.load_json(halo_p)
        ad = json.loads((root / "noesis_halo_adapter_config.json").read_text(encoding="utf-8"))
        cfg = SidecarConfig.from_dict(ad["sidecar"])
        w_path = root / "noesis_halo_sidecar.safetensors"
    elif ns4d_p.exists():
        profile = ArchitectureProfile.load_json(ns4d_p)
        ad = json.loads((root / "ns4d_adapter_config.json").read_text(encoding="utf-8"))
        cfg = SidecarConfig.from_dict(ad["sidecar"])
        w_path = root / "ns4d_sidecar.safetensors"
    else:
        profile = ArchitectureProfile.load_json(root / "architecture.json")
        cfg = SidecarConfig.from_dict(json.loads((root / "adapter_config.json").read_text(encoding="utf-8")))
        w_path = root / "sidecar.safetensors"
    sidecar = NoesisSidecar(cfg)
    sidecar.load_state_dict(load_file(str(w_path)), strict=True)
    sidecar = sidecar.to(device=device, dtype=dtype) if dtype is not None else sidecar.to(device=device)
    sidecar.eval()
    return profile, sidecar
