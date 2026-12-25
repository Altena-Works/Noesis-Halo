"""ArchitectureProfile & LayerProfile dataclasses with deterministic JSON serialization."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LayerProfile:
    index: int
    path: str
    kind: str  # "full_attention" | "sliding_attention" | "linear_attention" | "ssm" | "hybrid_unknown"
    native_window: int | None

    position_kind: str  # "rope" | "nope" | "learned_absolute" | "alibi" | "unknown"
    rope_theta: float | None
    rotary_dim: int | None

    num_heads: int | None
    num_kv_heads: int | None
    head_dim: int | None

    qk_norm: bool
    qkv_bias: bool
    cache_kind: str  # "sink_window" | "native_sliding" | "native_linear" | "native_ssm" | "unknown"

    residual_rms: float | None = None
    long_range_energy: float | None = None
    sensitivity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayerProfile":
        return cls(**data)


@dataclass(frozen=True)
class ArchitectureProfile:
    model_id: str
    model_type: str
    config_digest: str
    tokenizer_digest: str
    transformers_version: str

    decoder_path: str
    embedding_path: str
    final_norm_path: str
    lm_head_path: str
    rotary_emb_path: str | None

    hidden_size: int
    vocab_size: int
    max_positions: int | None

    layers: tuple[LayerProfile, ...]
    mask_contract: str  # "dict_hybrid_swa" | "dict_hybrid_linear" | "dict_full" | "tensor_4d" | "unknown"
    logits_contract: str  # "linear" | "softcap" | "scaled" | "scaled_softcap"
    final_logit_softcapping: float | None
    logit_scale: float | None

    safe_window: int
    safe_sink: int
    position_mode: str  # "absolute_native" | "sink_rephase" | "nope" | "absolute_rebuild" | "unsupported"

    tap_layers: tuple[int, ...]
    injection_layers: tuple[int, ...]

    supported: bool
    rejection_reasons: tuple[str, ...]
    num_loops: int = 1

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def full_attention_indices(self) -> tuple[int, ...]:
        return tuple(l.index for l in self.layers if l.kind == "full_attention")

    @property
    def global_attn_layers(self) -> tuple[int, ...]:
        return self.full_attention_indices

    @property
    def sliding_attention_indices(self) -> tuple[int, ...]:
        return tuple(l.index for l in self.layers if l.kind == "sliding_attention")

    @property
    def recurrent_indices(self) -> tuple[int, ...]:
        return tuple(l.index for l in self.layers if l.kind in ("linear_attention", "ssm"))

    def layer_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for l in self.layers:
            counts[l.kind] = counts.get(l.kind, 0) + 1
        return counts

    def with_updates(self, **kwargs: Any) -> "ArchitectureProfile":
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layers"] = [l.to_dict() for l in self.layers]
        d["tap_layers"] = list(self.tap_layers)
        d["injection_layers"] = list(self.injection_layers)
        d["rejection_reasons"] = list(self.rejection_reasons)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchitectureProfile":
        d = dict(data)
        d["layers"] = tuple(LayerProfile.from_dict(x) for x in d["layers"])
        d["tap_layers"] = tuple(int(x) for x in d["tap_layers"])
        d["injection_layers"] = tuple(int(x) for x in d["injection_layers"])
        d["rejection_reasons"] = tuple(str(x) for x in d["rejection_reasons"])
        d.setdefault("num_loops", 1)
        return cls(**d)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "ArchitectureProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
