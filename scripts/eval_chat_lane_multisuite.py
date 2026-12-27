"""Fair Instruct Chat-Template Multi-Suite Evaluation for Noesis-Halo v2.2 (Single Locked O1-Std Config).

Complements `train_and_eval_tbcr_gist.py` (legacy raw-completion lane) with a fair Instruct
Chat-Template lane (`max_new_tokens=48`, byte-identical `<|im_start|>` prompt for FullContext,
Bounded_K0, TBCR_Base, TBCR_MechGist, and TBCR_NeuralGist) reporting BOTH:
  - `acc_strict`: exact legacy unidirectional metric (`gold in pred or f1 >= 0.5`)
  - `acc_bidir`:  bidirectional normalized match (handles concise answers to full-sentence golds)
  - `f1`, `false_abst`, `adv_abstained`, `adv_no_leak`

Suites (identical splits to legacy lane, strictly zero tuning on blind suites):
  1. LongMemEval-Oracle Dev32 (offset=0, n=32)
  2. LongMemEval-Oracle BLIND Holdout32 (offset=32, n=32)
  3. LongMemEval-S BLIND Haystack (n=24, 5K-8K tok)
  4. LoCoMo BLIND Raw Multi-Session (5 convs x 10 QA + 15 Adv)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.bundle import derive_noesis_halo_model_name
from o1_engram_retrofit.cache.bounded_dict import detect_system_prefix_len
from o1_engram_retrofit.cache.episode_gist import NeuralTopicGistEncoder, load_gist_from_bundle_dir
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from scripts._lme_helpers import LONGMEMEVAL_JSON, _norm_ans, _token_f1
from scripts.train_and_eval_tbcr_gist import LONGMEMEVAL_S_JSON, _find_locomo10_json
from scripts.verify_gate5_strict_o1 import (
    _ask_strict_o1_query,
    _restore_gpu_ring_only,
    _snapshot_gpu_ring_only,
)

JST = timezone(timedelta(hours=9))
OUT_JSON = ROOT / "results" / "gate5_v22_chat_lane_multisuite.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"

SYS_PROMPT = (
    "Answer the user's question directly and concisely using ONLY facts from the conversation history. "
    "Output only the short answer without preamble."
)


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _append_ledger(entry: dict[str, Any]) -> None:
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _strict_hit(pred: str, gold: str) -> bool:
    gn = _norm_ans(gold)
    pn = _norm_ans(pred)
    return bool(gn and (gn in pn or _token_f1(pred, gold) >= 0.5))


def _bidir_hit(pred: str, gold: str) -> bool:
    if _strict_hit(pred, gold):
        return True
    pn = _norm_ans(pred)
    gn = _norm_ans(gold)
    if not pn or not gn:
        return False
    if len(pn) >= 2 and (any(c.isdigit() for c in pn) or len(pn) >= 4) and pn in gn:
        return True
    return False


def _chat_hist_and_q(hist_text: str, q_body_line: str) -> tuple[str, str]:
    hist_chat = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{hist_text}"
    q_chat = f"\n\n{q_body_line}<|im_end|>\n<|im_start|>assistant\n"
    return hist_chat, q_chat


def _build_lme_oracle_chat(tok: Any, W: int, offset: int, max_items: int) -> list[dict[str, Any]]:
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
        # Filter on exact same legacy length criteria so the item set is 100% identical!
        legacy_q = f"\n\nQuestion ({row.get('question_date', '')}): {row['question']}\nAnswer:"
        p_ids_legacy = tok.encode(hist_text, add_special_tokens=True) + tok.encode(legacy_q, add_special_tokens=False)
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        if W + 256 <= len(p_ids_legacy) <= 3800 and 1 <= len(a_ids) <= 24:
            q_line = f"Question ({row.get('question_date', '')}): {row['question']}"
            hist_chat, q_chat = _chat_hist_and_q(hist_text, q_line)
            all_eligible.append({
                "hist_ids": tok.encode(hist_chat, add_special_tokens=False),
                "q_text": q_chat,
                "q_ids": tok.encode(q_chat, add_special_tokens=False),
                "ans": ans,
                "qtype": row.get("question_type", ""),
            })
            if len(all_eligible) >= offset + max_items:
                break
    return all_eligible[offset : offset + max_items]


def _build_lme_s_chat(tok: Any, max_items: int = 24, max_hist_toks: int = 8192) -> list[dict[str, Any]]:
    if not LONGMEMEVAL_S_JSON.exists():
        return []
    raw_data = json.loads(LONGMEMEVAL_S_JSON.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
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
        ans_idxs = [i for i, sid in enumerate(sids) if sid in ans_sids]
        if not ans_idxs:
            continue
        lo = max(0, ans_idxs[0] - 2)
        hi = min(len(sessions), max(ans_idxs[-1] + 8, lo + 12))
        header = "Read the following multi-session conversation history and answer the final question concisely.\n\n"
        chunks = []
        tot_toks = len(tok.encode(header, add_special_tokens=True))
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
        a_ids = tok.encode(" " + ans, add_special_tokens=False)
        if 1 <= len(a_ids) <= 24:
            q_line = f"Question ({row.get('question_date', '')}): {row['question']}"
            hist_chat, q_chat = _chat_hist_and_q(hist_text, q_line)
            items.append({
                "hist_ids": tok.encode(hist_chat, add_special_tokens=False),
                "q_text": q_chat,
                "q_ids": tok.encode(q_chat, add_special_tokens=False),
                "ans": ans,
                "qtype": row.get("question_type", ""),
            })
            if len(items) >= max_items:
                break
    return items


def _build_locomo_chat(tok: Any, n_convs: int = 5, qa_per_conv: int = 10, adv_per_conv: int = 3, max_hist_toks: int = 12000) -> list[dict[str, Any]]:
    p = _find_locomo10_json()
    if p is None:
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    convs_out: list[dict[str, Any]] = []
    for ci, entry in enumerate(raw[:n_convs]):
        conv = entry["conversation"]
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
                s_lines.append(f"{t.get('speaker', 'Speaker')}: {t.get('text', '')}")
            s_txt = "\n".join(s_lines)
            s_toks = len(tok.encode(s_txt, add_special_tokens=False))
            if tot_toks + s_toks > max_hist_toks and len(included_sessions) >= 8:
                break
            chunks.append(s_txt)
            tot_toks += s_toks
            included_sessions.add(sn)
        hist_text = header + "\n".join(chunks)
        hist_chat, _ = _chat_hist_and_q(hist_text, "")
        hist_ids = tok.encode(hist_chat, add_special_tokens=False)

        ans_qas: list[dict[str, Any]] = []
        adv_qas: list[dict[str, Any]] = []
        for q in entry.get("qa", []):
            cat = int(q.get("category", 0))
            ev_sess = []
            for ev in q.get("evidence", []):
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
            _, q_chat = _chat_hist_and_q("", f"Question: {q_str}")
            if cat == 5:
                if len(adv_qas) < adv_per_conv:
                    adv_qas.append({"q_text": q_chat, "ans": str(q.get("adversarial_answer", "")).strip(), "cat": 5})
            elif cat in (1, 2, 3, 4):
                a_str = str(q.get("answer", "")).strip()
                if a_str and len(a_str) <= 80 and len(ans_qas) < qa_per_conv:
                    ans_qas.append({"q_text": q_chat, "ans": a_str, "cat": cat})
        convs_out.append({
            "conv_id": entry.get("sample_id", f"conv_{ci}"),
            "hist_ids": hist_ids,
            "qas": ans_qas,
            "adv_qas": adv_qas,
        })
    return convs_out


@torch.inference_mode()
def _eval_flat_chat(
    suite_name: str,
    items: list[dict[str, Any]],
    model: Any,
    tok: Any,
    prof: Any,
    gist_encoder: NeuralTopicGistEncoder | None,
    max_new: int = 48,
) -> dict[str, Any]:
    _log(f"=== CHAT-LANE SUITE: {suite_name} (n={len(items)}, mean_T={np.mean([len(x['hist_ids']) for x in items]):.0f}) ===")
    device = next(model.parameters()).device
    W, S = 1024, 4
    sys_slots = detect_system_prefix_len(items[0]["hist_ids"], tok, max_slots=128) if items else 0
    modes = [
        ("FullContext", "teacher"),
        ("Bounded_K0", "bounded"),
        ("TBCR_Base", "tbcr_base"),
        ("TBCR_MechGist", "mech_gist"),
    ]
    if gist_encoder is not None:
        modes.append(("TBCR_NeuralGist", "neural_gist"))

    out: dict[str, Any] = {"n_items": len(items), "system_prefix_slots": sys_slots, "modes": {}}
    for label, kind in modes:
        t0 = time.perf_counter()
        s_hits = b_hits = false_abst = 0
        f1_sum = 0.0
        regimes: dict[str, int] = {}
        cache = pyr = ctrl = None
        if kind != "teacher":
            if kind == "bounded":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=0, max_chunk_len=128)
                enc_use = None
            elif kind == "tbcr_base":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=False)
                enc_use = None
            elif kind == "mech_gist":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = None
            else:
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = gist_encoder
            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=enc_use)
        try:
            for item in items:
                ans = item["ans"]
                if kind == "teacher":
                    full_in = torch.tensor([item["hist_ids"] + item["q_ids"]], dtype=torch.long, device=device)
                    gen_t = model.generate(full_in, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)[0, full_in.shape[1] :]
                    pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                    del full_in, gen_t
                else:
                    assert cache is not None and ctrl is not None
                    ctrl.reset()
                    cache.reset_all()
                    ctrl.set_capture_query_states(False)
                    pyramid_stream_forward(model, prof, torch.tensor([item["hist_ids"]], dtype=torch.long), cache, ctrl, chunk_size=512, bulk_ingest=True, prefill_initial_window=False, need_logits=False)
                    snap = _snapshot_gpu_ring_only(cache)
                    if kind == "bounded":
                        ctrl.set_freeze_eviction_archive(True)
                        ctrl.set_capture_query_states(False)
                        logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([item["q_ids"]], dtype=torch.long), cache, ctrl, chunk_size=128, bulk_ingest=True, prefill_initial_window=False)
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
                s_hits += int(_strict_hit(pred_line, ans))
                b_hits += int(_bidir_hit(pred_line, ans))
                f1_sum += _token_f1(pred_line, ans)
        finally:
            if ctrl is not None:
                ctrl.detach()
            del cache, pyr, ctrl
            _cleanup()
        n = max(1, len(items))
        el = round(time.perf_counter() - t0, 1)
        out["modes"][label] = {
            "acc_strict": round(s_hits / n, 4),
            "acc_bidir": round(b_hits / n, 4),
            "hits_strict": s_hits,
            "hits_bidir": b_hits,
            "f1": round(f1_sum / n, 4),
            "false_abst": false_abst,
            "regimes": regimes,
            "elapsed_sec": el,
        }
        _log(
            f"  [Chat {suite_name} | {label:16s}] strict={s_hits/n:.4f} ({s_hits}/{n}) | "
            f"bidir={b_hits/n:.4f} ({b_hits}/{n}) | f1={f1_sum/n:.4f} | f_abst={false_abst} | {el}s"
        )
    return out


@torch.inference_mode()
def _eval_locomo_chat(
    convs: list[dict[str, Any]],
    model: Any,
    tok: Any,
    prof: Any,
    gist_encoder: NeuralTopicGistEncoder | None,
    max_new: int = 48,
    only_modes: set[str] | None = None,
) -> dict[str, Any]:
    total_qa = sum(len(c["qas"]) for c in convs)
    total_adv = sum(len(c["adv_qas"]) for c in convs)
    _log(f"=== CHAT-LANE SUITE: BLIND LoCoMo (convs={len(convs)}, qa={total_qa}, adv={total_adv}) ===")
    device = next(model.parameters()).device
    W, S = 1024, 4
    sys_slots = detect_system_prefix_len(convs[0]["hist_ids"], tok, max_slots=128) if convs else 0
    modes = [("FullContext", "teacher"), ("Bounded_K0", "bounded"), ("TBCR_Base", "tbcr_base"), ("TBCR_MechGist", "mech_gist")]
    if gist_encoder is not None:
        modes.append(("TBCR_NeuralGist", "neural_gist"))
    if only_modes is not None:
        modes = [m for m in modes if m[0] in only_modes]
    out: dict[str, Any] = {"n_convs": len(convs), "n_qa": total_qa, "n_adv": total_adv, "system_prefix_slots": sys_slots, "modes": {}}
    for label, kind in modes:
        t0 = time.perf_counter()
        s_hits = b_hits = false_abst = adv_abst = adv_no_leak = 0
        f1_sum = 0.0
        cache = pyr = ctrl = None
        if kind != "teacher":
            if kind == "bounded":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=0, max_chunk_len=128)
                enc_use = None
            elif kind == "tbcr_base":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=False)
                enc_use = None
            elif kind == "mech_gist":
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = None
            else:
                cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, system_prefix_slots=sys_slots, recall_slots=512, max_chunk_len=128, enable_episode_gist=True)
                enc_use = gist_encoder
            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=enc_use)
        try:
            for c in convs:
                hist_ids = c["hist_ids"]
                snap = None
                if kind != "teacher":
                    assert cache is not None and ctrl is not None
                    ctrl.reset()
                    cache.reset_all()
                    ctrl.set_capture_query_states(False)
                    pyramid_stream_forward(model, prof, torch.tensor([hist_ids], dtype=torch.long), cache, ctrl, chunk_size=512, bulk_ingest=True, prefill_initial_window=False, need_logits=False)
                    snap = _snapshot_gpu_ring_only(cache)
                for q in c["qas"]:
                    q_ids = tok.encode(q["q_text"], add_special_tokens=False)
                    if kind == "teacher":
                        full_in = torch.tensor([hist_ids + q_ids], dtype=torch.long, device=device)
                        gen_t = model.generate(full_in, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)[0, full_in.shape[1] :]
                        pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                        del full_in, gen_t
                    elif kind == "bounded":
                        assert cache is not None and ctrl is not None and snap is not None
                        _restore_gpu_ring_only(cache, ctrl, snap)
                        ctrl.set_freeze_eviction_archive(True)
                        ctrl.set_capture_query_states(False)
                        logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([q_ids], dtype=torch.long), cache, ctrl, chunk_size=128, bulk_ingest=True, prefill_initial_window=False)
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
                    s_hits += int(_strict_hit(pred_line, q["ans"]))
                    b_hits += int(_bidir_hit(pred_line, q["ans"]))
                    f1_sum += _token_f1(pred_line, q["ans"])
                for aq in c["adv_qas"]:
                    q_ids = tok.encode(aq["q_text"], add_special_tokens=False)
                    if kind == "teacher":
                        full_in = torch.tensor([hist_ids + q_ids], dtype=torch.long, device=device)
                        gen_t = model.generate(full_in, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)[0, full_in.shape[1] :]
                        pred_line = tok.decode(gen_t, skip_special_tokens=True).split("\n")[0].strip()
                        del full_in, gen_t
                        ab = False
                    elif kind == "bounded":
                        continue
                    else:
                        assert cache is not None and ctrl is not None and snap is not None
                        out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, aq["q_text"], max_new_tokens=24)
                        pred_line = out_txt.split("\n")[0].strip()
                        ab = bool(diag.get("abstained", False))
                    adv_abst += int(ab)
                    bad_ans = _norm_ans(aq["ans"])
                    adv_no_leak += int(not (bad_ans and bad_ans in _norm_ans(pred_line)))
        finally:
            if ctrl is not None:
                ctrl.detach()
            del cache, pyr, ctrl
            _cleanup()
        n = max(1, total_qa)
        el = round(time.perf_counter() - t0, 1)
        out["modes"][label] = {
            "acc_strict": round(s_hits / n, 4),
            "acc_bidir": round(b_hits / n, 4),
            "f1": round(f1_sum / n, 4),
            "false_abst": false_abst,
            "adv_abstained": adv_abst,
            "adv_no_leak": adv_no_leak,
            "adv_total": total_adv,
            "elapsed_sec": el,
        }
        _log(
            f"  [Chat LoCoMo | {label:16s}] strict={s_hits/n:.4f} | bidir={b_hits/n:.4f} | "
            f"f1={f1_sum/n:.4f} | adv_no_leak={adv_no_leak}/{total_adv} (gate={adv_abst}) | {el}s"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--only-locomo-modes", type=str, default="", help="Comma-separated LoCoMo modes to run standalone")
    ap.add_argument("--out-json", type=str, default="", help="Override output JSON path")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    t_all = time.perf_counter()
    model, tok = load_local_frozen_model(args.model, device="cuda:0", dtype=torch.bfloat16, local_files_only=False)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=True)
    bundle_dir = ROOT / "models" / derive_noesis_halo_model_name(args.model)
    gist_enc, gist_src = load_gist_from_bundle_dir(bundle_dir, device="cpu") if bundle_dir.is_dir() else (None, None)
    _log(f"Loaded {args.model} | NeuralGist={gist_src}")

    if args.only_locomo_modes:
        only_modes = {m.strip() for m in args.only_locomo_modes.split(",") if m.strip()}
        locomo = _build_locomo_chat(tok, n_convs=5, qa_per_conv=10, adv_per_conv=3, max_hist_toks=12000)
        res_lc = _eval_locomo_chat(locomo, model, tok, prof, gist_enc, max_new=args.max_new, only_modes=only_modes)
        bb = verify_backbone_unchanged(model, before_hashes)
        out_p = Path(args.out_json) if args.out_json else (ROOT / "results" / "eval_chat_lane_locomo_part.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "gpu": gpu_name,
                    "model": args.model,
                    "backbone_0bit_unchanged": bb["passed"],
                    "neural_gist_src": gist_src,
                    "locomo_blind_raw": res_lc,
                    "elapsed_sec": round(time.perf_counter() - t_all, 1),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _log(f"=== LOCOMO SHARD COMPLETE -> {out_p} ===")
        return 0

    lme_dev = _build_lme_oracle_chat(tok, W=1024, offset=0, max_items=32)
    lme_hold = _build_lme_oracle_chat(tok, W=1024, offset=32, max_items=32)
    lme_s = _build_lme_s_chat(tok, max_items=24, max_hist_toks=8192)
    locomo = _build_locomo_chat(tok, n_convs=5, qa_per_conv=10, adv_per_conv=3, max_hist_toks=12000)

    res_dev = _eval_flat_chat("LME_Oracle_Dev32", lme_dev, model, tok, prof, gist_enc, max_new=args.max_new)
    res_hold = _eval_flat_chat("LME_Oracle_BLIND_Holdout32", lme_hold, model, tok, prof, gist_enc, max_new=args.max_new)
    res_s = _eval_flat_chat("LME_S_BLIND_Haystack", lme_s, model, tok, prof, gist_enc, max_new=args.max_new) if lme_s else {"skipped": True}
    res_lc = _eval_locomo_chat(locomo, model, tok, prof, gist_enc, max_new=args.max_new) if locomo else {"skipped": True}

    bb = verify_backbone_unchanged(model, before_hashes)
    payload = {
        "stage": "G5-V22-CHAT-LANE-MULTISUITE",
        "gpu": gpu_name,
        "model": args.model,
        "max_new_tokens": args.max_new,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "backbone_0bit_unchanged": bb["passed"],
        "neural_gist_src": gist_src,
        "suites": {
            "lme_oracle_dev32": res_dev,
            "lme_oracle_blind_holdout32": res_hold,
            "lme_s_blind_haystack": res_s,
            "locomo_blind_raw": res_lc,
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    out_target = Path(args.out_json) if args.out_json else OUT_JSON
    out_target.parent.mkdir(parents=True, exist_ok=True)
    out_target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_ledger({
        "id": "o1-noesis-halo-v24-chat-lane-multisuite",
        "ts": payload["timestamp"],
        "hypothesis": "Under fair Instruct Chat-Template (max_new=48, identical prompts across all modes), FullContext and Noesis-Halo v2.4 both climb sharply on LongMemEval/LME-S/LoCoMo while v2.4 closely tracks FullContext under strict O(1) memory.",
        "contract": {"gpu": gpu_name, "single_config": "W=1024 S=4 K=512 Abstention=ALWAYS-ON", "lane": "chat_template_max48"},
        "metrics": {
            "dev32_strict": {k: v["acc_strict"] for k, v in res_dev["modes"].items()},
            "dev32_bidir": {k: v["acc_bidir"] for k, v in res_dev["modes"].items()},
            "holdout32_strict": {k: v["acc_strict"] for k, v in res_hold["modes"].items()},
            "holdout32_bidir": {k: v["acc_bidir"] for k, v in res_hold["modes"].items()},
            "lme_s_bidir": {k: v["acc_bidir"] for k, v in res_s.get("modes", {}).items()},
            "locomo_bidir": {k: v["acc_bidir"] for k, v in res_lc.get("modes", {}).items()},
        },
        "verdict": "RECORDED",
        "artifact": (
            str(out_target.resolve().relative_to(ROOT.resolve()))
            if out_target.resolve().is_relative_to(ROOT.resolve())
            else str(out_target)
        ),
        "lesson": f"Chat-lane fair multi-suite eval complete in {payload['elapsed_sec']}s.",
    })
    _log(f"=== CHAT-LANE COMPLETE in {payload['elapsed_sec']}s -> {out_target} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
