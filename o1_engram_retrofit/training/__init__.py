"""Frozen hidden replay cache, Carbon CRITICAL-4 chunked log-domain Tail KL, and fast AdamW sidecar trainer."""
from o1_engram_retrofit.training.teacher_cache import HiddenReplayDataset, build_hidden_replay_cache
from o1_engram_retrofit.training.losses import LossWeights, compute_chunked_distillation_loss
from o1_engram_retrofit.training.trainer import TrainConfig, TrainResult, train_sidecar_from_replay
from o1_engram_retrofit.training.gist_trainer import (
    TopicGistTrainConfig,
    extract_wikitext_episode_pairs,
    extract_wikitext_episode_pairs_ooc,
    train_neural_topic_gist,
    train_neural_topic_gist_ooc,
)

__all__ = [
    "HiddenReplayDataset",
    "build_hidden_replay_cache",
    "LossWeights",
    "compute_chunked_distillation_loss",
    "TrainConfig",
    "TrainResult",
    "train_sidecar_from_replay",
    "TopicGistTrainConfig",
    "extract_wikitext_episode_pairs",
    "extract_wikitext_episode_pairs_ooc",
    "train_neural_topic_gist",
    "train_neural_topic_gist_ooc",
]
