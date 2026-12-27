"""o1_engram_retrofit — Untouched-Attention O(1)-VRAM Noesis Halo Memory Retrofit for LLMs."""
from __future__ import annotations

from o1_engram_retrofit.profile import ArchitectureProfile, LayerProfile
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.calibration import calibrate_cache
from o1_engram_retrofit.auto import AutoRetrofitRequest, auto_retrofit, auto_retrofit_strict_o1
from o1_engram_retrofit.cache.episode_gist import (
    EpisodeGistBank,
    GIST_META_KEY,
    GIST_TENSOR_PREFIX,
    NeuralTopicGistEncoder,
    TopicGistConfig,
    has_gist_in_safetensors,
    load_gist_from_bundle_dir,
    merge_gist_into_safetensors_file,
)
from o1_engram_retrofit.cache.pyramid_kv import HostPyramidKV, StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import TBCRStrictO1Controller
from o1_engram_retrofit.training.gist_trainer import (
    TopicGistTrainConfig,
    train_neural_topic_gist,
    train_neural_topic_gist_ooc,
)
from o1_engram_retrofit.bundle import (
    NOESIS_HALO_FORMAT_VERSION,
    NOESIS_HALO_STRICT_O1_FORMAT_VERSION,
    NOESIS_HALO_SUFFIX,
    StrictO1Runtime,
    derive_noesis_halo_model_name,
    export_noesis_halo_model,
    integrate_gist_into_bundle,
    load_noesis_halo_model,
)
from o1_engram_retrofit.native import (
    NativeHaloConfig,
    NativeHaloMetrics,
    NativeHaloRouteResult,
    NativeNoesisHaloCtx,
    native_status,
)

__all__ = [
    "NOESIS_HALO_FORMAT_VERSION",
    "NOESIS_HALO_STRICT_O1_FORMAT_VERSION",
    "NOESIS_HALO_SUFFIX",
    "GIST_TENSOR_PREFIX",
    "GIST_META_KEY",
    "ArchitectureProfile",
    "LayerProfile",
    "AutoRetrofitRequest",
    "StrictO1PyramidConfig",
    "HostPyramidKV",
    "TBCRStrictO1Controller",
    "TopicGistConfig",
    "TopicGistTrainConfig",
    "NeuralTopicGistEncoder",
    "EpisodeGistBank",
    "StrictO1Runtime",
    "discover_architecture",
    "load_local_frozen_model",
    "calibrate_cache",
    "auto_retrofit",
    "auto_retrofit_strict_o1",
    "train_neural_topic_gist",
    "train_neural_topic_gist_ooc",
    "derive_noesis_halo_model_name",
    "export_noesis_halo_model",
    "integrate_gist_into_bundle",
    "load_noesis_halo_model",
    "has_gist_in_safetensors",
    "load_gist_from_bundle_dir",
    "merge_gist_into_safetensors_file",
    "NativeHaloConfig",
    "NativeHaloMetrics",
    "NativeHaloRouteResult",
    "NativeNoesisHaloCtx",
    "native_status",
]
