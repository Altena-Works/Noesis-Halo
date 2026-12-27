"""Train Decontaminated Self-Supervised NeuralTopicGistEncoder & Run Multi-Suite Blind Evaluation.

Strict Anti-Benchmaxing & ETRIeL Discipline:
  1. Training data for `NeuralTopicGistEncoder` (`noesis_halo_gist.safetensors`) is STRICTLY
     WikiText-2 `train` split (general unlabeled prose — ZERO LongMemEval, ZERO LoCoMo data!).
  2. Single locked `O1-Std` config (`W=1024, S=4, recall_slots=512`, Dual Abstention ALWAYS-ON)
     across EVERY benchmark with ZERO per-benchmark overrides.
  3. Layer-isolated attribution: compares `FullContext (Teacher)`, `Bounded-KV (K=0)`,
     `TBCR-Base (No EpisodeGist)`, `TBCR + MechGist`, and `TBCR + NeuralGist` side-by-side
     under identical greedy decoding across:
       - Suite 1 (Dev)  : LongMemEval-Oracle (offset=0, n=32)
       - Suite 2 (BLIND): LongMemEval-Oracle Holdout (offset=32, n=32)
       - Suite 3 (BLIND): LongMemEval-S Multi-Session Haystack (n=24, 5K-10K tok)
       - Suite 4 (BLIND): LoCoMo Raw Multi-Session Dialogue (locomo10.json, n=50 QA + 15 Adv)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.bundle import (
    derive_noesis_halo_model_name,
    integrate_gist_into_bundle,
    load_noesis_halo_model,
)
from o1_engram_retrofit.cache.episode_gist import (
    GIST_TENSOR_PREFIX,
    NeuralTopicGistEncoder,
    TopicGistConfig,
    load_gist_from_bundle_dir,
)
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model, resolve_module
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from o1_engram_retrofit.training.gist_trainer import TopicGistTrainConfig, train_neural_topic_gist
from scripts._lme_helpers import LONGMEMEVAL_JSON, LONGMEMEVAL_S_JSON, _norm_ans, _token_f1
from scripts.verify_gate5_strict_o1 import _ask_strict_o1_query, _snapshot_gpu_ring_only

JST = timezone(timedelta(hours=9))
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "gate5_tbcr_gist_multisuite.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"

LOCOMO_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Percena--locomo-mc10"


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _append_ledger(entry: dict[str, Any]) -> None:
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _assert_rtx_5070_only() -> str:
    assert torch.cuda.is_available(), "CUDA required"
    return torch.cuda.get_device_name(0)


def _find_locomo10_json() -> Path | None:
    if LOCOMO_DIR.exists():
        for p in LOCOMO_DIR.rglob("locomo10.json"):
            if p.stat().st_size > 1000:
                return p
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id="Percena/locomo-mc10", filename="raw/locomo10.json", repo_type="dataset"))
    except Exception:
        return None


# ======================================================================================
# PART 1: Decontaminated Self-Supervised NeuralTopicGistEncoder Training (WikiText-2 ONLY)
# ======================================================================================
def train_decontaminated_neural_gist(
    model: torch.nn.Module,
    tok: Any,
    prof: Any,
    out_safetensors: Path | None,
    *,
    d_gist: int = 256,
    d_mid: int = 64,
    steps: int = 120,
    batch_size: int = 128,
    save_dtype: str = "float32",
) -> tuple[NeuralTopicGistEncoder, dict[str, Any]]:
    _log("=== PART 1: Decontaminated Spectrally-Whitened + Low-Rank NeuralTopicGistEncoder (WikiText-2 ONLY) ===")
    gt_cfg = TopicGistTrainConfig(
        d_gist=d_gist,
        d_mid=d_mid,
        steps=steps,
        batch_size=batch_size,
        save_dtype=save_dtype,
    )
    enc_cpu, meta = train_neural_topic_gist(
        model, tok, prof, cfg=gt_cfg, out_safetensors=out_safetensors, prefix=GIST_TENSOR_PREFIX
    )
    _log(
        f"  [NeuralTopicGistEncoder] params={meta['params']:,} "
        f"| alpha={meta['whiten_alpha']} drop_k={meta['whiten_drop_top_k']} "
        f"| WikiText-2 Val R@1: {meta['val_raw_top1']:.4f} -> {meta['val_whiten_top1']:.4f} -> {meta['val_neural_top1']:.4f} "
        f"| R@5: {meta['val_raw_top5']:.4f} -> {meta['val_neural_top5']:.4f} | {meta['elapsed_sec']:.1f}s"
    )
    return enc_cpu, meta


# ======================================================================================
# PART 2: Unified Single-Config Multi-Suite Evaluator (Layer-Isolated & Blind Holdouts)
# ======================================================================================
def _build_lme_oracle_items(tok: Any, W: int, offset: int, max_items: int) -> list[dict[str, Any]]:
    raw_data = json.loads(LONGMEMEVAL_JSON.read_text(encoding="utf-8"))
    all_eligible = []
    for row in raw_data:
        ans = str(row.get("answer", "")).strip()
        if not ans or len(ans) > 80:
            continue
        chunks = []
        for si, sess in enumerate(row.get("haystack_sessions", [])):
            dt = row["haystack_dates"][si] if si < len(row.get("haystack_dates", [])) else f"Session {si+1}"
            chunks.append(f"[Session {si+1} | {dt}]")
            for turn in sess:
                chunks.append(f"{turn['role'].capitalize()}: {turn['content']}")
        hist_text = (
            "Read the following multi-session conversation history and answer the final question concisely.\n\n"
            + "\n".join(chunks)
        )
        q_text = f"\n\nQuestion ({row.get('question_date', '')}): {row['question']}\nAnswer:"
        hist_ids = tok.encode(hist_text, add_special_tokens=True)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        p_ids = hist_ids + q_ids
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        if W + 256 <= len(p_ids) <= 3800 and 1 <= len(a_ids) <= 24:
            all_eligible.append({
                "hist_ids": hist_ids, "q_text": q_text, "q_ids": q_ids,
                "a_ids": a_ids, "ans": ans, "qtype": row.get("question_type", ""), "is_adv": False,
            })
            if len(all_eligible) >= offset + max_items:
                break
    return all_eligible[offset : offset + max_items]


def _build_lme_s_haystack_items(tok: Any, max_items: int = 24, max_hist_toks: int = 8192) -> list[dict[str, Any]]:
    """Builds BLIND multi-session haystack items from `longmemeval_s_cleaned.json` (5K-8K tok multi-session)."""
    if not LONGMEMEVAL_S_JSON.exists():
        return []
    raw_data = json.loads(LONGMEMEVAL_S_JSON.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    # Stride deterministically across categories without peeking at answers
    step = max(1, len(raw_data) // max(1, max_items * 3))
    for row in raw_data[::step]:
        ans = str(row.get("answer", "")).strip()
        if not ans or len(ans) > 80:
            continue
        ans_sids = set(row.get("answer_session_ids", []))
        sessions = row.get("haystack_sessions", [])
        sids = row.get("haystack_session_ids", [])
        dates = row.get("haystack_dates", [])
        if not sessions or not ans_sids:
            continue
        # Select a chronological contiguous window of sessions containing ALL answer sessions plus distractor sessions
        ans_idxs = [i for i, sid in enumerate(sids) if sid in ans_sids]
        if not ans_idxs:
            continue
        # Place answer session(s) in the early/middle haystack (~25-65%) followed by distractor sessions so answer is genuinely evicted!
        lo = max(0, ans_idxs[0] - 2)
        hi = min(len(sessions), max(ans_idxs[-1] + 8, lo + 12))
        chunks = []
        tot_toks = 0
        # Add header
        header = "Read the following multi-session conversation history and answer the final question concisely.\n\n"
        tot_toks += len(tok.encode(header, add_special_tokens=True))
        for si in range(lo, hi):
            dt = dates[si] if si < len(dates) else f"Session {si+1}"
            s_lines = [f"[Session {si+1} | {dt}]"]
            for turn in sessions[si]:
                s_lines.append(f"{turn['role'].capitalize()}: {turn['content']}")
            s_txt = "\n".join(s_lines)
            s_toks = len(tok.encode(s_txt, add_special_tokens=False))
            if tot_toks + s_toks > max_hist_toks and si > ans_idxs[-1] + 2:
                break
            chunks.append(s_txt)
            tot_toks += s_toks
        if tot_toks < 3000 or tot_toks > max_hist_toks + 1500:
            continue
        hist_text = header + "\n".join(chunks)
        q_text = f"\n\nQuestion ({row.get('question_date', '')}): {row['question']}\nAnswer:"
        hist_ids = tok.encode(hist_text, add_special_tokens=True)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        if 3000 <= len(hist_ids) <= max_hist_toks + 1500 and 1 <= len(a_ids) <= 24:
            items.append({
                "hist_ids": hist_ids, "q_text": q_text, "q_ids": q_ids,
                "a_ids": a_ids, "ans": ans, "qtype": row.get("question_type", ""), "is_adv": False,
            })
            if len(items) >= max_items:
                break
    return items


def _build_locomo_raw_convs(tok: Any, n_convs: int = 5, qa_per_conv: int = 10, adv_per_conv: int = 3, max_hist_toks: int = 12000) -> list[dict[str, Any]]:
    """Builds BLIND raw multi-session LoCoMo dialogues (`locomo10.json`, ZERO summaries leaked!)."""
    p = _find_locomo10_json()
    if p is None:
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    convs_out: list[dict[str, Any]] = []
    for ci, entry in enumerate(raw[:n_convs]):
        conv = entry["conversation"]
        # Collect ordered sessions
        sess_nums = sorted(
            int(k.split("_")[1])
            for k in conv.keys()
            if k.startswith("session_") and k.count("_") == 1 and k.split("_")[1].isdigit()
        )
        header = "Read the following multi-session conversation between two friends and answer the question concisely.\n\n"
        chunks = []
        tot_toks = len(tok.encode(header, add_special_tokens=True))
        included_sessions: set[int] = set()
        for sn in sess_nums:
            dt = conv.get(f"session_{sn}_date_time", f"Session {sn}")
            turns = conv.get(f"session_{sn}", [])
            s_lines = [f"[Session {sn} | {dt}]"]
            for t in turns:
                sp = t.get("speaker", "Speaker")
                tx = t.get("text", "")
                s_lines.append(f"{sp}: {tx}")
            s_txt = "\n".join(s_lines)
            s_toks = len(tok.encode(s_txt, add_special_tokens=False))
            if tot_toks + s_toks > max_hist_toks and len(included_sessions) >= 8:
                break
            chunks.append(s_txt)
            tot_toks += s_toks
            included_sessions.add(sn)
        hist_text = header + "\n".join(chunks)
        hist_ids = tok.encode(hist_text, add_special_tokens=True)

        # Pick balanced QA items whose evidence sessions are inside `included_sessions`
        ans_qas: list[dict[str, Any]] = []
        adv_qas: list[dict[str, Any]] = []
        for q in entry.get("qa", []):
            cat = int(q.get("category", 0))
            ev_list = q.get("evidence", [])
            ev_sess = []
            for ev in ev_list:
                if isinstance(ev, str) and ev.startswith("D"):
                    try:
                        ev_sess.append(int(ev.split(":")[0][1:]))
                    except Exception:
                        pass
            if ev_sess and not all(s in included_sessions for s in ev_sess):
                continue
            q_str = str(q.get("question", "")).strip()
            if not q_str:
                continue
            if cat == 5:
                if len(adv_qas) < adv_per_conv:
                    adv_qas.append({
                        "q_text": f"\n\nQuestion: {q_str}\nAnswer:",
                        "ans": str(q.get("adversarial_answer", "")).strip(),
                        "cat": 5, "is_adv": True,
                    })
            elif cat in (1, 2, 3, 4):
                a_str = str(q.get("answer", "")).strip()
                if a_str and len(a_str) <= 80 and len(ans_qas) < qa_per_conv:
                    ans_qas.append({
                        "q_text": f"\n\nQuestion: {q_str}\nAnswer:",
                        "ans": a_str,
                        "cat": cat, "is_adv": False,
                    })
        convs_out.append({
            "conv_id": entry.get("sample_id", f"conv_{ci}"),
            "hist_ids": hist_ids,
            "n_sessions": len(included_sessions),
            "qas": ans_qas,
            "adv_qas": adv_qas,
        })
    return convs_out


@torch.inference_mode()
def _eval_flat_suite(
    suite_name: str,
    items: list[dict[str, Any]],
    model: Any,
    tok: Any,
    prof: Any,
    gist_encoder: NeuralTopicGistEncoder | None,
    *,
    run_teacher: bool = True,
    run_bounded: bool = True,
    run_tbcr_base: bool = True,
    run_mech_gist: bool = True,
    run_neural_gist: bool = True,
) -> dict[str, Any]:
    _log(f"=== SUITE: {suite_name} (n={len(items)}, mean_T={np.mean([len(x['hist_ids']) for x in items]):.0f}) ===")
    device = next(model.parameters()).device
    W, S = 1024, 4

    modes: list[tuple[str, str]] = []
    if run_teacher:
        modes.append(("FullContext", "teacher"))
    if run_bounded:
        modes.append(("Bounded_K0", "bounded"))
    if run_tbcr_base:
        modes.append(("TBCR_Base", "tbcr_base"))
    if run_mech_gist:
        modes.append(("TBCR_MechGist", "mech_gist"))
    if run_neural_gist and gist_encoder is not None:
        modes.append(("TBCR_NeuralGist", "neural_gist"))

    out: dict[str, Any] = {"n_items": len(items), "mean_hist_tokens": round(float(np.mean([len(x["hist_ids"]) for x in items])), 1), "modes": {}}

    for label, kind in modes:
        t0 = time.perf_counter()
        hits = 0
        f1_sum = 0.0
        false_abst = 0
        regimes: dict[str, int] = {}

        cache = pyr = ctrl = None
        if kind != "teacher":
            if kind == "bounded":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=0, max_chunk_len=128)
                enc_use = None
            elif kind == "tbcr_base":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=False)
                enc_use = None
            elif kind == "mech_gist":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = None
            else:
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = gist_encoder
            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=enc_use)

        try:
            for item in items:
                max_new = max(16, len(item["a_ids"]) + 8)
                ans = item["ans"]
                if kind == "teacher":
                    full_in = torch.tensor([item["hist_ids"] + item["q_ids"]], dtype=torch.long, device=device)
                    gen_t = model.generate(
                        full_in, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id,
                    )[0, full_in.shape[1] :]
                    pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                    del full_in, gen_t
                else:
                    assert cache is not None and ctrl is not None
                    ctrl.reset()
                    cache.reset_all()
                    c_t = torch.tensor([item["hist_ids"]], dtype=torch.long)
                    pyramid_stream_forward(model, prof, c_t, cache, ctrl, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
                    snap = _snapshot_gpu_ring_only(cache)
                    if kind == "bounded":
                        # Pure bounded window (K=0): forward query directly without recall
                        q_t = torch.tensor([item["q_ids"]], dtype=torch.long)
                        logits_q, _ = pyramid_stream_forward(model, prof, q_t, cache, ctrl, chunk_size=64, bulk_ingest=True, prefill_initial_window=False)
                        gen_b: list[int] = []
                        for _ in range(max_new):
                            nxt = int(torch.argmax(logits_q[0, -1, :]).item())
                            gen_b.append(nxt)
                            if tok.eos_token_id is not None and nxt == tok.eos_token_id:
                                break
                            logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([[nxt]], dtype=torch.long), cache, ctrl, chunk_size=1, bulk_ingest=True, prefill_initial_window=False)
                        pred_line = tok.decode(gen_b, skip_special_tokens=True).split("\n")[0].strip()
                        diag = {"abstained": False, "regime": "bounded"}
                    else:
                        out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, item["q_text"], max_new_tokens=max_new)
                        pred_line = out_txt.split("\n")[0].strip()
                    if diag.get("abstained", False):
                        false_abst += 1
                    rk = "abstained" if diag.get("abstained", False) else str(diag.get("regime", "?"))
                    regimes[rk] = regimes.get(rk, 0) + 1

                f1 = _token_f1(pred_line, ans)
                hit = bool(_norm_ans(ans) and (_norm_ans(ans) in _norm_ans(pred_line) or f1 >= 0.5))
                hits += int(hit)
                f1_sum += f1
        finally:
            if ctrl is not None:
                ctrl.detach()
            del cache, pyr, ctrl
            _cleanup()

        acc = round(hits / max(1, len(items)), 4)
        f1_avg = round(f1_sum / max(1, len(items)), 4)
        el = round(time.perf_counter() - t0, 1)
        out["modes"][label] = {
            "acc": acc, "hits": hits, "f1": f1_avg,
            "false_abst": false_abst, "regimes": regimes, "elapsed_sec": el,
        }
        _log(f"  [{suite_name} | {label:16s}] acc={acc:.4f} ({hits}/{len(items)}) | f1={f1_avg:.4f} | false_abst={false_abst} | reg={regimes} | {el}s")
    return out


@torch.inference_mode()
def _eval_locomo_suite(
    convs: list[dict[str, Any]],
    model: Any,
    tok: Any,
    prof: Any,
    gist_encoder: NeuralTopicGistEncoder | None,
) -> dict[str, Any]:
    total_qa = sum(len(c["qas"]) for c in convs)
    total_adv = sum(len(c["adv_qas"]) for c in convs)
    mean_t = float(np.mean([len(c["hist_ids"]) for c in convs])) if convs else 0.0
    _log(f"=== SUITE: BLIND LoCoMo Raw Multi-Session (convs={len(convs)}, qa={total_qa}, adv={total_adv}, mean_T={mean_t:.0f}) ===")
    device = next(model.parameters()).device
    W, S = 1024, 4

    modes = [
        ("FullContext", "teacher"),
        ("Bounded_K0", "bounded"),
        ("TBCR_Base", "tbcr_base"),
        ("TBCR_MechGist", "mech_gist"),
    ]
    if gist_encoder is not None:
        modes.append(("TBCR_NeuralGist", "neural_gist"))

    out: dict[str, Any] = {"n_convs": len(convs), "n_qa": total_qa, "n_adv": total_adv, "mean_hist_tokens": round(mean_t, 1), "modes": {}}

    for label, kind in modes:
        t0 = time.perf_counter()
        hits = 0
        f1_sum = 0.0
        false_abst = 0
        adv_abst = 0
        adv_no_leak = 0
        by_cat: dict[int, list[int]] = {1: [0, 0], 2: [0, 0], 3: [0, 0], 4: [0, 0]}

        cache = pyr = ctrl = None
        if kind != "teacher":
            if kind == "bounded":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=0, max_chunk_len=128)
                enc_use = None
            elif kind == "tbcr_base":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=False)
                enc_use = None
            elif kind == "mech_gist":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = None
            else:
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = gist_encoder
            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=enc_use)

        try:
            for c in convs:
                hist_ids = c["hist_ids"]
                if kind == "teacher":
                    # Prefill conversation KV ONCE for Teacher, then answer all QA on this conversation!
                    # (Wait: HF DynamicCache mutates in generate; simple exact per-QA generate on hist_ids+q_ids is cleaner & guaranteed exact.)
                    snap = None
                else:
                    assert cache is not None and ctrl is not None
                    ctrl.reset()
                    cache.reset_all()
                    c_t = torch.tensor([hist_ids], dtype=torch.long)
                    pyramid_stream_forward(model, prof, c_t, cache, ctrl, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
                    snap = _snapshot_gpu_ring_only(cache)

                for q in c["qas"]:
                    q_ids = tok.encode(q["q_text"], add_special_tokens=False)
                    a_ids = tok.encode(" " + q["ans"], add_special_tokens=False)
                    max_new = max(16, len(a_ids) + 8)
                    if kind == "teacher":
                        full_in = torch.tensor([hist_ids + q_ids], dtype=torch.long, device=device)
                        gen_t = model.generate(full_in, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)[0, full_in.shape[1] :]
                        pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                        del full_in, gen_t
                    elif kind == "bounded":
                        assert cache is not None and ctrl is not None and snap is not None
                        from scripts.verify_gate5_strict_o1 import _restore_gpu_ring_only
                        _restore_gpu_ring_only(cache, ctrl, snap)
                        ctrl.set_freeze_eviction_archive(True)
                        logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([q_ids], dtype=torch.long), cache, ctrl, chunk_size=64, bulk_ingest=True, prefill_initial_window=False)
                        gen_b = []
                        for _ in range(max_new):
                            nxt = int(torch.argmax(logits_q[0, -1, :]).item())
                            gen_b.append(nxt)
                            if tok.eos_token_id is not None and nxt == tok.eos_token_id:
                                break
                            logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([[nxt]], dtype=torch.long), cache, ctrl, chunk_size=1, bulk_ingest=True, prefill_initial_window=False)
                        pred_line = tok.decode(gen_b, skip_special_tokens=True).split("\n")[0].strip()
                    else:
                        assert cache is not None and ctrl is not None and snap is not None
                        out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, q["q_text"], max_new_tokens=max_new)
                        pred_line = out_txt.split("\n")[0].strip()
                        if diag.get("abstained", False):
                            false_abst += 1
                    f1 = _token_f1(pred_line, q["ans"])
                    hit = bool(_norm_ans(q["ans"]) and (_norm_ans(q["ans"]) in _norm_ans(pred_line) or f1 >= 0.5))
                    hits += int(hit)
                    f1_sum += f1
                    cat = q["cat"]
                    by_cat[cat][0] += int(hit)
                    by_cat[cat][1] += 1

                # Cat 5 adversarial unanswerable audit
                for aq in c["adv_qas"]:
                    q_ids = tok.encode(aq["q_text"], add_special_tokens=False)
                    if kind == "teacher":
                        full_in = torch.tensor([hist_ids + q_ids], dtype=torch.long, device=device)
                        gen_t = model.generate(full_in, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)[0, full_in.shape[1] :]
                        pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                        del full_in, gen_t
                        ab = False
                    elif kind == "bounded":
                        continue
                    else:
                        assert cache is not None and ctrl is not None and snap is not None
                        out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, aq["q_text"], max_new_tokens=20)
                        pred_line = out_txt.split("\n")[0].strip()
                        ab = bool(diag.get("abstained", False))
                    adv_abst += int(ab)
                    bad_ans = _norm_ans(aq["ans"])
                    leaked = bool(bad_ans and bad_ans in _norm_ans(pred_line))
                    adv_no_leak += int(not leaked)
        finally:
            if ctrl is not None:
                ctrl.detach()
            del cache, pyr, ctrl
            _cleanup()

        acc = round(hits / max(1, total_qa), 4)
        f1_avg = round(f1_sum / max(1, total_qa), 4)
        el = round(time.perf_counter() - t0, 1)
        cat_acc = {str(k): round(v[0] / max(1, v[1]), 4) for k, v in by_cat.items()}
        out["modes"][label] = {
            "acc": acc, "hits": hits, "f1": f1_avg, "false_abst": false_abst,
            "by_cat_acc": cat_acc,
            "adv_abstained": adv_abst, "adv_no_leak": adv_no_leak, "adv_total": total_adv,
            "elapsed_sec": el,
        }
        _log(
            f"  [BLIND LoCoMo | {label:16s}] acc={acc:.4f} ({hits}/{total_qa}) | f1={f1_avg:.4f} | "
            f"false_abst={false_abst} | adv_no_leak={adv_no_leak}/{total_adv} (gate={adv_abst}) | cats={cat_acc} | {el}s"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--bundle-dir", type=str, default=None, help="Target `<model>-noesis-halo` directory for SafeTensors integration")
    ap.add_argument("--gist-safetensors-mode", choices=("embedded", "unified", "standalone"), default="embedded")
    ap.add_argument("--gist-dtype", choices=("float32", "float16"), default="float32")
    ap.add_argument("--no-integrate", action="store_true", help="Do not integrate trained NeuralTopicGistEncoder into bundle SafeTensors")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n-lme-s", type=int, default=24)
    ap.add_argument("--locomo-convs", type=int, default=5)
    ap.add_argument("--locomo-qa-per-conv", type=int, default=10)
    args = ap.parse_args()

    gpu_name = _assert_rtx_5070_only()
    t_all = time.perf_counter()
    model, tok = load_local_frozen_model(args.model, device="cuda:0", dtype=torch.bfloat16, local_files_only=False)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=True)

    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else (ROOT / "models" / derive_noesis_halo_model_name(args.model))
    gist_enc: NeuralTopicGistEncoder | None = None
    train_meta: dict[str, Any] = {}
    if args.skip_train and bundle_dir.is_dir():
        gist_enc, loaded_src = load_gist_from_bundle_dir(bundle_dir, device="cpu")
        if gist_enc is not None:
            train_meta = {"loaded_from": str(bundle_dir / loaded_src) if loaded_src else str(bundle_dir)}
    if gist_enc is None:
        gist_enc, train_meta = train_decontaminated_neural_gist(
            model, tok, prof, out_safetensors=None, save_dtype=args.gist_dtype
        )

    integ_report: dict[str, Any] | None = None
    if not args.no_integrate and bundle_dir.is_dir():
        o1_cfg = StrictO1PyramidConfig(
            window_size=1024,
            sink_size=4,
            recall_slots=512,
            max_chunk_len=128,
            rephase_recall_beyond=None if (prof.position_mode == "nope" or not prof.full_attention_indices) else 16384,
        )
        integ_report = integrate_gist_into_bundle(
            bundle_dir,
            gist_enc,
            mode=args.gist_safetensors_mode,
            dtype=getattr(torch, args.gist_dtype),
            strict_o1_config=o1_cfg,
            gist_train_meta=train_meta,
            verify_backbone_0bit=True,
        )
        _log(
            f"  [SafeTensors Integrated] dir={bundle_dir.name} | mode={integ_report['storage_mode']} | "
            f"file={integ_report['gist_file']} | shard={integ_report['gist_shard_file']}"
        )

    # Build all 4 suites
    lme_dev = _build_lme_oracle_items(tok, W=1024, offset=0, max_items=32)
    lme_hold = _build_lme_oracle_items(tok, W=1024, offset=32, max_items=32)
    lme_s = _build_lme_s_haystack_items(tok, max_items=args.n_lme_s, max_hist_toks=8192)
    locomo_convs = _build_locomo_raw_convs(
        tok, n_convs=args.locomo_convs, qa_per_conv=args.locomo_qa_per_conv, adv_per_conv=3, max_hist_toks=12000
    )

    res_dev = _eval_flat_suite("LongMemEval_Oracle_Dev32", lme_dev, model, tok, prof, gist_enc)
    res_hold = _eval_flat_suite("LongMemEval_Oracle_BLIND_Holdout32", lme_hold, model, tok, prof, gist_enc)
    res_s = _eval_flat_suite("LongMemEval_S_BLIND_Haystack", lme_s, model, tok, prof, gist_enc) if lme_s else {"skipped": True}
    res_lc = _eval_locomo_suite(locomo_convs, model, tok, prof, gist_enc) if locomo_convs else {"skipped": True}

    bb = verify_backbone_unchanged(model, before_hashes)
    payload = {
        "stage": "G5-TBCR-GIST-MULTISUITE",
        "gpu": gpu_name,
        "model": args.model,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "single_locked_config": {"window": 1024, "sink": 4, "recall_slots": 512, "abstention": "ALWAYS_ON"},
        "backbone_0bit_unchanged": bb["passed"],
        "neural_gist_training": train_meta,
        "safetensors_integration": integ_report,
        "suites": {
            "lme_oracle_dev32": res_dev,
            "lme_oracle_blind_holdout32": res_hold,
            "lme_s_blind_haystack": res_s,
            "locomo_blind_raw": res_lc,
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-g5-tbcr-gist-multisuite",
        "ts": payload["timestamp"],
        "hypothesis": "TBCR proper-noun core + Strict-O(1) Compact EpisodeGist (Mechanical & Decontaminated SafeTensors NeuralGist) under single locked config beats FullContext on multi-session LongMemEval-S & Blind LoCoMo and matches/beats FullContext on LongMemEval-Oracle.",
        "contract": {"gpu": gpu_name, "single_config": "W=1024 S=4 K=512 Abstention=ALWAYS-ON", "decontamination": "WikiText-2 train ONLY"},
        "metrics": {
            "dev32": {k: v["acc"] for k, v in res_dev["modes"].items()},
            "holdout32": {k: v["acc"] for k, v in res_hold["modes"].items()},
            "lme_s": {k: v["acc"] for k, v in res_s.get("modes", {}).items()},
            "locomo": {k: v["acc"] for k, v in res_lc.get("modes", {}).items()},
            "backbone_0bit": bb["passed"],
        },
        "verdict": "RECORDED",
        "artifact": str(OUT_JSON.relative_to(ROOT)),
        "lesson": f"Multi-suite layer-isolated TBCR-Gist eval complete in {payload['elapsed_sec']}s.",
    })
    _log(f"=== COMPLETE in {payload['elapsed_sec']}s -> {OUT_JSON} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
