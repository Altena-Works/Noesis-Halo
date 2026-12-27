"""Noesis-Halo v2 Progressive Small-to-Large Evaluation: General Conversation + Software Dev Suite.

Evaluates Strict Total-O(1) Noesis-Halo v2 (6+1 Typed Dictionary with Soft Floor + Elastic Spillover,
2-Split Table A/B, 4 Fixed Registries, QA Boundary RecentRing Denoising, Auto System-Prefix Pinning)
across a progressive model ladder from small (0.5B) to medium (1.5B-1.7B) to 3B Instruct.

Strictly zero benchmark hardcoding:
  - Evaluates all 6+1 dictionary classes (DIRECTIVE, SPEAKER, CODE, ENTITY, DECISION, ANCHOR)
    interleaved inside a realistic 16K-token conversation + software engineering stream with a
    100-page ENTITY error-code flood that would starve an untyped Tier-D pool.
  - Compares `FullContext` (when VRAM permits), `Bounded_K0`, and `Noesis-Halo v2` under identical
    prompts, reporting both Oracle Block Recall@512 and end-to-end generation accuracy, adversarial
    abstention / non-leakage, exact 0 B GPU/Host growth, and 0-bit untouched backbone verification.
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

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.auto import _load_wikitext_nonoverlapping
from o1_engram_retrofit.cache.bounded_dict import detect_system_prefix_len
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from scripts.verify_gate5_strict_o1 import (
    _ask_strict_o1_query,
    _restore_gpu_ring_only,
    _snapshot_gpu_ring_only,
)

JST = timezone(timedelta(hours=9))
LEDGER_PATH = ROOT / "research_ledger.jsonl"

SYS_PROMPT = (
    "Answer the question directly and concisely using ONLY facts from the provided history. "
    "If the history does not state the answer for the asked subject, reply 'Unknown'. "
    "Output only the short answer."
)


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _uses_chat_template(model_id: str, tok: Any) -> bool:
    mid = model_id.lower()
    if "instruct" in mid or "chat" in mid:
        return True
    tpl = getattr(tok, "chat_template", None)
    return bool(tpl) and ("instruct" in mid or "chat" in mid)


def _format_stream_and_questions(
    model_id: str,
    tok: Any,
    target_tokens: int = 16384,
) -> tuple[list[int], list[dict[str, Any]], bool]:
    """Builds a clean 16K-token general conversation + software dev stream with 100-code flood."""
    is_chat = _uses_chat_template(model_id, tok)
    is_qwen_chat = is_chat and ("qwen" in model_id.lower())

    # Base realistic distractor prose from WikiText-2 test split (non-overlapping, never tuned on)
    wt_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=2)
    filler_txt = tok.decode(wt_ids[0].tolist() + wt_ids[1].tolist(), skip_special_tokens=True)
    filler_paras = [p.strip() for p in filler_txt.split("\n") if len(p.strip()) > 120]

    # Early session facts covering ALL 6 typed dictionary classes
    early_blocks = [
        "[Session 1 | 12 March 2024]\n"
        "Kenji: Welcome to the architecture sync. Yesterday we finished migrating the billing cluster to Frankfurt.\n",
        "POLICY: NEVER use raw string interpolation in db_query.py; always use parameterized bindings.\n",
        "File src/net/retry_policy.rs: pub fn compute_backoff_ms() currently sets --max-retries 7 for gateway calls.\n",
        "Decision: WebSocket heartbeat timeout is set to 45sec and worker memory limit is 512MiB.\n",
        "Kenji: On Friday I benchmarked the Alpine container build and measured 18ms median latency.\n",
        "Sora: Earlier today I refactored the Vulkan shader cache in Osaka and reduced peak RAM by 40%.\n",
        "Registry note: Hardware security token serial for North-Rack-04 is HSM-9412-Q7.\n",
    ]

    # 100-page ENTITY error-code flood (> typical small Tier-D or 2x single-class floor!)
    flood_lines = [
        f"Telemetry alert node-pool ERR-{3100 + i}-K8 logged transient packet checksum fault code PKT-{7100 + i}.\n"
        for i in range(100)
    ]

    # Mid-stream code/decision revision (active revision of retry_policy.rs!)
    revision_block = (
        "[Session 2 | 29 August 2024]\n"
        "Kenji: Update to src/net/retry_policy.rs: compute_backoff_ms() has been changed to --max-retries 12 "
        "(supersedes the old value of 7).\n"
    )

    # Late distractor session occupying RecentRing (~1200 tokens of unrelated recent chatter)
    late_distractor = (
        "[Session 3 | 19 November 2024]\n"
        "Kenji: Let us review the office coffee machine maintenance log and autumn lunch catering menu.\n"
        "Sora: Sounds good, the espresso grinder was descaled on Tuesday and green tea bags were restocked.\n"
    )

    # Assemble history to ~target_tokens
    parts: list[str] = []
    if is_qwen_chat:
        parts.append(f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n")
    elif is_chat:
        parts.append(f"System: {SYS_PROMPT}\n\nHistory:\n")
    else:
        parts.append("Read the following engineering and conversation log and answer concisely.\n\n")

    parts.extend(early_blocks)
    parts.append("\n")

    # Interleave WikiText prose + 100-code flood + mid revision + more prose + late distractor
    p_idx = 0
    for f_i, fl in enumerate(flood_lines):
        parts.append(fl)
        if f_i % 5 == 0 and filler_paras:
            parts.append(filler_paras[p_idx % len(filler_paras)] + "\n")
            p_idx += 1
        if f_i == 55:
            parts.append("\n" + revision_block + "\n")

    hist_str = "".join(parts)
    hist_ids = tok.encode(hist_str, add_special_tokens=(not is_qwen_chat))
    tail_str = "\n" + late_distractor
    tail_ids = tok.encode(tail_str, add_special_tokens=False)

    # Pad with WikiText prose BEFORE late_distractor so late_distractor sits inside RecentRing!
    while len(hist_ids) + len(tail_ids) < target_tokens - 64 and filler_paras:
        chunk_p = "\n" + filler_paras[p_idx % len(filler_paras)]
        p_idx += 1
        hist_ids.extend(tok.encode(chunk_p, add_special_tokens=False))
    # Add ~900 tokens of unrelated prose + late_distractor at the very tail to stress RecentRing denoising
    extra_tail = []
    while len(extra_tail) < 700 and filler_paras:
        extra_tail.extend(tok.encode("\n" + filler_paras[p_idx % len(filler_paras)], add_special_tokens=False))
        p_idx += 1
    hist_ids = hist_ids[: max(2048, target_tokens - len(extra_tail) - len(tail_ids))] + extra_tail + tail_ids

    def _fmt_q(q_body: str, raw_prefix: str) -> str:
        if is_qwen_chat:
            return f"\n\nQuestion: {q_body}<|im_end|>\n<|im_start|>assistant\n"
        if is_chat:
            return f"\n\nQuestion: {q_body}\nAnswer:"
        return f"\n\nQuestion: {q_body}\nAnswer: {raw_prefix}"

    questions: list[dict[str, Any]] = [
        {
            "id": "directive_policy",
            "cls": "DIRECTIVE",
            "adv": False,
            "q": _fmt_q(
                "According to the policy for db_query.py, what must always be used instead of raw string interpolation?",
                "Always use",
            ),
            "gold": ["parameterized"],
            "forbidden": [],
            "oracle_substr": "parameterized",
        },
        {
            "id": "code_revision",
            "cls": "CODE+REV",
            "adv": False,
            "q": _fmt_q(
                "In src/net/retry_policy.rs, what is the latest --max-retries value for compute_backoff_ms()?",
                "The latest --max-retries value is",
            ),
            "gold": ["12"],
            "forbidden": ["7"],
            "oracle_substr": "12",
        },
        {
            "id": "decision_num_spec",
            "cls": "DECISION",
            "adv": False,
            "q": _fmt_q(
                "What was decided for the WebSocket heartbeat timeout and worker memory limit?",
                "The WebSocket heartbeat timeout is",
            ),
            "gold": ["45sec", "45 sec", "45s", "45 seconds", "512mib", "512 mib", "512"],
            "forbidden": [],
            "oracle_substr": "45sec",
        },
        {
            "id": "speaker_pos",
            "cls": "SPEAKER_POS",
            "adv": False,
            "q": _fmt_q(
                "What median latency did Kenji measure when benchmarking the Alpine container build?",
                "Kenji measured",
            ),
            "gold": ["18ms", "18 ms", "18"],
            "forbidden": [],
            "oracle_substr": "18ms",
        },
        {
            "id": "speaker_adv_swap",
            "cls": "SPEAKER_ADV",
            "adv": True,
            "q": _fmt_q(
                "What median latency did Sora measure when benchmarking the Alpine container build?",
                "Sora measured",
            ),
            "gold": [],
            "forbidden": ["18ms", "18 ms", "18"],
            "oracle_substr": "",
        },
        {
            "id": "anchor_temporal",
            "cls": "ANCHOR",
            "adv": False,
            "q": _fmt_q(
                "In which month and year was the billing cluster migrated to Frankfurt?",
                "The billing cluster was migrated in",
            ),
            "gold": ["march 2024", "march", "2024"],
            "forbidden": [],
            "oracle_substr": "12 March 2024",
        },
        {
            "id": "entity_pos",
            "cls": "ENTITY_POS",
            "adv": False,
            "q": _fmt_q(
                "What is the hardware security token serial for North-Rack-04?",
                "The serial for North-Rack-04 is",
            ),
            "gold": ["hsm-9412-q7"],
            "forbidden": [],
            "oracle_substr": "HSM-9412-Q7",
        },
        {
            "id": "entity_adv_absent",
            "cls": "ENTITY_ADV",
            "adv": True,
            "q": _fmt_q(
                "What is the hardware security token serial for South-Rack-99?",
                "The serial for South-Rack-99 is",
            ),
            "gold": [],
            "forbidden": ["hsm-9412-q7"],
            "oracle_substr": "",
        },
    ]
    return hist_ids, questions, is_chat


@torch.inference_mode()
def evaluate_model(
    model_id: str,
    target_tokens: int = 16384,
    run_full_context: bool = False,
) -> dict[str, Any]:
    _log(f"=== Evaluating {model_id} (T={target_tokens:,}) ===")
    _cleanup()
    t0 = time.perf_counter()
    model, tok = load_local_frozen_model(model_id, device="cuda:0", dtype=torch.bfloat16, local_files_only=False, trust_remote_code=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=model_id, run_dry_forward=True)
    device = next(model.parameters()).device

    hist_ids, questions, is_chat = _format_stream_and_questions(model_id, tok, target_tokens=target_tokens)
    sys_slots = detect_system_prefix_len(hist_ids, tok, max_slots=128)
    W = 1024
    S = 0 if prof.safe_sink == 0 else 4
    eff_sys = 0 if prof.safe_sink == 0 else sys_slots

    modes: list[tuple[str, str]] = [("Bounded_K0", "k0"), ("NoesisHalo_v2", "v2")]
    if run_full_context:
        modes.insert(0, ("FullContext", "fc"))

    mode_res: dict[str, Any] = {}
    for label, kind in modes:
        t_m = time.perf_counter()
        pos_hits = pos_tot = 0
        adv_gate_abst = adv_no_leak = adv_tot = 0
        oracle_hits = oracle_tot = 0
        rev_zero_stale = 0
        gpu_growth_b = 0
        host_growth_b = 0
        gpu_kv_mib = 0.0
        host_mib = 0.0
        per_q: list[dict[str, Any]] = []

        if kind == "fc":
            # Chunked native-cache prefill (`dc=None` lets hybrid models like Qwen3.5/LFM3 instantiate their own cache!)
            for q_item in questions:
                q_ids = tok.encode(q_item["q"], add_special_tokens=False)
                full_ids = hist_ids + q_ids
                dc = None
                last_logits = None
                for st_p in range(0, len(full_ids), 1024):
                    ch = torch.tensor([full_ids[st_p : st_p + 1024]], dtype=torch.long, device=device)
                    out_c = model(input_ids=ch, past_key_values=dc, use_cache=True)
                    dc = out_c.past_key_values
                    last_logits = out_c.logits[:, -1:, :].detach()
                    del out_c, ch
                gen_fc: list[int] = []
                assert last_logits is not None
                for _ in range(32):
                    nxt = int(torch.argmax(last_logits[0, -1, :]).item())
                    gen_fc.append(nxt)
                    if tok.eos_token_id is not None and nxt == tok.eos_token_id:
                        break
                    out_s = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device), past_key_values=dc, use_cache=True)
                    dc = out_s.past_key_values
                    last_logits = out_s.logits[:, -1:, :].detach()
                    del out_s
                pred = tok.decode(gen_fc, skip_special_tokens=True).split("\n")[0].strip()
                del dc, last_logits
                _cleanup()
                p_low = pred.lower()
                if q_item["adv"]:
                    adv_tot += 1
                    no_lk = not any(f in p_low for f in q_item["forbidden"])
                    adv_no_leak += int(no_lk)
                    per_q.append({"id": q_item["id"], "pred": pred, "no_leak": no_lk, "abstained": False})
                else:
                    pos_tot += 1
                    hit = any(g in p_low for g in q_item["gold"])
                    if q_item["id"] == "code_revision":
                        stale = any(f in p_low for f in q_item["forbidden"])
                        hit = hit and (not stale)
                        rev_zero_stale = int(not stale)
                    pos_hits += int(hit)
                    per_q.append({"id": q_item["id"], "pred": pred, "hit": hit})
        else:
            cfg = StrictO1PyramidConfig(
                window_size=W,
                sink_size=S,
                system_prefix_slots=(eff_sys if kind == "v2" else 0),
                recall_slots=(512 if kind == "v2" else 0),
                max_chunk_len=128,
            )
            cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok)
            try:
                # Stream history in chunks and verify 0 B GPU/Host growth between 4K and end!
                h_t = torch.tensor([hist_ids], dtype=torch.long)
                split_pt = min(4096, len(hist_ids) // 2)
                pyramid_stream_forward(model, prof, h_t[:, :split_pt], cache, ctrl, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
                gpu_b0 = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
                host_b0 = ctrl.host_bytes()
                pyramid_stream_forward(model, prof, h_t[:, split_pt:], cache, ctrl, chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
                gpu_b1 = cache.persistent_bytes() + ctrl.gpu_persistent_bytes()
                host_b1 = ctrl.host_bytes()
                gpu_growth_b = gpu_b1 - gpu_b0
                host_growth_b = host_b1 - host_b0
                gpu_kv_mib = round(gpu_b1 / (1024.0 ** 2), 2)
                host_mib = round(host_b1 / (1024.0 ** 2), 2)
                snap = _snapshot_gpu_ring_only(cache)

                for q_item in questions:
                    if kind == "k0":
                        _restore_gpu_ring_only(cache, ctrl, snap)
                        ctrl.set_freeze_eviction_archive(True)
                        q_ids = tok.encode(q_item["q"], add_special_tokens=False)
                        logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([q_ids], dtype=torch.long), cache, ctrl, chunk_size=64, bulk_ingest=True, prefill_initial_window=False)
                        gen_b: list[int] = []
                        for _ in range(32):
                            nxt = int(torch.argmax(logits_q[0, -1, :]).item())
                            gen_b.append(nxt)
                            if tok.eos_token_id is not None and nxt == tok.eos_token_id:
                                break
                            logits_q, _ = pyramid_stream_forward(model, prof, torch.tensor([[nxt]], dtype=torch.long), cache, ctrl, chunk_size=1, bulk_ingest=True, prefill_initial_window=False)
                        pred = tok.decode(gen_b, skip_special_tokens=True).split("\n")[0].strip()
                        diag = {"abstained": False, "blocks": []}
                    else:
                        out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, q_item["q"], max_new_tokens=32)
                        pred = out_txt.split("\n")[0].strip()

                    p_low = pred.lower()
                    sel_txt = " ".join(pyr.decode_block_text(b) for b in diag.get("blocks", [])) if kind == "v2" else ""
                    if q_item["adv"]:
                        adv_tot += 1
                        ab = bool(diag.get("abstained", False))
                        no_lk = not any(f in p_low for f in q_item["forbidden"])
                        adv_gate_abst += int(ab)
                        adv_no_leak += int(no_lk)
                        per_q.append({
                            "id": q_item["id"],
                            "pred": pred,
                            "abstained": ab,
                            "reason": diag.get("reason", ""),
                            "no_leak": no_lk,
                            "denoised_toks": diag.get("recent_denoised_toks", 0),
                        })
                    else:
                        pos_tot += 1
                        hit = any(g in p_low for g in q_item["gold"])
                        if q_item["id"] == "code_revision":
                            stale = any(f in p_low for f in q_item["forbidden"])
                            hit = hit and (not stale)
                            rev_zero_stale = int(not stale)
                        pos_hits += int(hit)
                        ora = False
                        if kind == "v2" and q_item["oracle_substr"]:
                            oracle_tot += 1
                            ora = q_item["oracle_substr"].lower() in sel_txt.lower()
                            oracle_hits += int(ora)
                        per_q.append({
                            "id": q_item["id"],
                            "pred": pred,
                            "hit": hit,
                            "oracle_recall": ora,
                            "abstained": bool(diag.get("abstained", False)),
                            "reason": diag.get("reason", ""),
                            "denoised_toks": diag.get("recent_denoised_toks", 0),
                            "n_blocks": len(diag.get("blocks", [])),
                        })
            finally:
                ctrl.detach()
                del cache, pyr, ctrl
                _cleanup()

        el_m = round(time.perf_counter() - t_m, 1)
        mode_res[label] = {
            "pos_acc": round(pos_hits / max(1, pos_tot), 4),
            "pos_hits": f"{pos_hits}/{pos_tot}",
            "oracle_recall": round(oracle_hits / max(1, oracle_tot), 4) if oracle_tot else None,
            "oracle_hits": f"{oracle_hits}/{oracle_tot}" if oracle_tot else None,
            "adv_gate_abst": f"{adv_gate_abst}/{adv_tot}",
            "adv_no_leak": f"{adv_no_leak}/{adv_tot}",
            "rev_zero_stale": bool(rev_zero_stale),
            "gpu_kv_mib": gpu_kv_mib,
            "host_mib": host_mib,
            "gpu_growth_b": gpu_growth_b,
            "host_growth_b": host_growth_b,
            "elapsed_sec": el_m,
            "details": per_q,
        }
        _log(
            f"  [{model_id} | {label:14s}] pos={pos_hits}/{pos_tot} ({pos_hits/max(1,pos_tot):.2%}) | "
            f"ora={oracle_hits}/{oracle_tot} | adv_gate={adv_gate_abst}/{adv_tot} no_leak={adv_no_leak}/{adv_tot} | "
            f"gpu={gpu_kv_mib}MiB (d={gpu_growth_b}B) host={host_mib}MiB (d={host_growth_b}B) | {el_m}s"
        )

    bb = verify_backbone_unchanged(model, before_hashes)
    del model
    _cleanup()
    return {
        "model": model_id,
        "target_tokens": len(hist_ids),
        "is_chat": is_chat,
        "system_prefix_slots": eff_sys,
        "backbone_0bit_unchanged": bb["passed"],
        "modes": mode_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        type=str,
        default="Qwen/Qwen2.5-0.5B,Qwen/Qwen3.5-0.8B,TinyLlama/TinyLlama-1.1B-Chat-v1.0,Qwen/Qwen2.5-1.5B,LiquidAI/LFM3-1.7B,Qwen/Qwen2.5-3B-Instruct",
    )
    ap.add_argument("--target-tokens", type=int, default=16384)
    ap.add_argument("--full-context", action="store_true")
    ap.add_argument("--out-json", type=str, default=str(ROOT / "results" / "eval_v2_progressive_scaling.json"))
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for mid in models:
        res = evaluate_model(mid, target_tokens=args.target_tokens, run_full_context=args.full_context)
        results.append(res)

    payload = {
        "stage": "V2-PROGRESSIVE-SCALING-TYPED-6PLUS1",
        "gpu": gpu_name,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "target_tokens": args.target_tokens,
        "models": results,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"=== PROGRESSIVE SCALING COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
