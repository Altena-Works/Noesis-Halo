"""Evaluation utilities: perplexity & full-vocab KL, memory recall (no token-forcing), and O(1) VRAM audit."""
from o1_engram_retrofit.evaluation.perplexity import evaluate_perplexity_and_kl
from o1_engram_retrofit.evaluation.memory_recall import evaluate_memory_recall_suite
from o1_engram_retrofit.evaluation.vram_audit import audit_o1_state_oracle, audit_real_model_streaming_vram

__all__ = [
    "evaluate_perplexity_and_kl",
    "evaluate_memory_recall_suite",
    "audit_o1_state_oracle",
    "audit_real_model_streaming_vram",
]
