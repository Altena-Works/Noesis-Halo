"""Shared LongMemEval path & answer normalization/F1 helpers for active evaluation scripts."""
from __future__ import annotations

import re
from pathlib import Path

def resolve_longmemeval_file(filename: str = "longmemeval_oracle.json") -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--xiaowu0162--longmemeval-cleaned" / "snapshots"
    if hub_dir.is_dir():
        for cand in sorted(hub_dir.rglob(filename)):
            if cand.is_file() and cand.stat().st_size > 1000:
                return cand
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id="xiaowu0162/longmemeval-cleaned", filename=filename, repo_type="dataset"))
    except Exception:
        return hub_dir / "98d7416c24c778c2fee6e6f3006e7a073259d48f" / filename


LONGMEMEVAL_JSON = resolve_longmemeval_file("longmemeval_oracle.json")
LONGMEMEVAL_S_JSON = resolve_longmemeval_file("longmemeval_s_cleaned.json")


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
