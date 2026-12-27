"""Shared LongMemEval path & answer normalization/F1 helpers for active evaluation scripts."""
from __future__ import annotations

import re
from pathlib import Path

LONGMEMEVAL_JSON = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "datasets--xiaowu0162--longmemeval-cleaned"
    / "snapshots"
    / "98d7416c24c778c2fee6e6f3006e7a073259d48f"
    / "longmemeval_oracle.json"
)


def _norm_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return 0.0
    common: dict[str, int] = {}
    for w in gt:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in pt:
        if common.get(w, 0) > 0:
            hit += 1
            common[w] -= 1
    if hit == 0:
        return 0.0
    prec = hit / len(pt)
    rec = hit / len(gt)
    return 2.0 * prec * rec / (prec + rec)
