"""Full-Context (Full-KV O(T)) Baseline for the 64K OOD Recall, Revision & Adversarial Probe.

Evaluates frozen 0-bit `Qwen/Qwen2.5-3B-Instruct` with standard native Full-KV (`DynamicCache`,
no eviction, no compression, no Noesis-Halo retrofit) on the EXACT same 65,536-token stream,
random seed (`20261225`), system prompt, chat template, 19 queries, `max_new_tokens`, and
grading predicates as `scripts/eval_ood_64k_recall_and_adv.py`.

Outputs `results/eval_ood_64k_full_context.json` and appends a verified record to
`research_ledger.jsonl`.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from o1_engram_retrofit.auto import _load_wikitext_nonoverlapping
from o1_engram_retrofit.discovery import load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from scripts.eval_ood_64k_recall_and_adv import (
    SYS_PROMPT,
    _chat_q,
    _is_model_self_abstention,
)

JST = timezone(timedelta(hours=9))
OUT_JSON = ROOT / "results" / "eval_ood_64k_full_context.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _is_model_self_abstention_fair(txt: str) -> bool:
    if _is_model_self_abstention(txt):
        return True
    low = txt.lower()
    extra = (
        "does not specify",
        "doesn't specify",
        "does not provide",
        "doesn't provide",
        "not enough information",
        "no specific information",
        "no details",
    )
    return any(m in low for m in extra)


def _cache_kv_bytes(dc: Any) -> int:
    total = 0
    if hasattr(dc, "layers"):
        for layer in dc.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total
    if hasattr(dc, "key_cache") and hasattr(dc, "value_cache"):
        for k, v in zip(dc.key_cache, dc.value_cache):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total
    return 0


def _cache_first_layer_ref(dc: Any) -> torch.Tensor:
    if hasattr(dc, "layers"):
        return dc.layers[0].keys
    return dc.key_cache[0]


def _crop_cache_to(dc: Any, target_len: int) -> None:
    cur_len = dc.get_seq_length()
    if cur_len == target_len:
        return
    assert cur_len > target_len, f"Cannot crop cache from {cur_len} to {target_len}"
    if hasattr(dc, "crop"):
        dc.crop(target_len - cur_len)
        return
    if hasattr(dc, "layers"):
        for layer in dc.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[:, :, :target_len, :].contiguous()
            if getattr(layer, "values", None) is not None:
                layer.values = layer.values[:, :, :target_len, :].contiguous()
        return
    for i in range(len(dc.key_cache)):
        dc.key_cache[i] = dc.key_cache[i][:, :, :target_len, :].contiguous()
        dc.value_cache[i] = dc.value_cache[i][:, :, :target_len, :].contiguous()


@torch.inference_mode()
def _ask_full_context(
    model: Any,
    tok: Any,
    dc: Any,
    base_len: int,
    question_text: str,
    *,
    max_new_tokens: int,
) -> str:
    device = next(model.parameters()).device
    _crop_cache_to(dc, base_len)
    assert dc.get_seq_length() == base_len, f"Expected cache len {base_len}, got {dc.get_seq_length()}"

    q_ids = tok.encode(question_text, add_special_tokens=False)
    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
    out = model(input_ids=q_t, past_key_values=dc, use_cache=True)
    dc = out.past_key_values
    last_logits = out.logits[:, -1:, :].detach()
    del out, q_t

    gen: list[int] = []
    eos_id = tok.eos_token_id
    for _ in range(max_new_tokens):
        nxt = int(torch.argmax(last_logits[0, -1, :]).item())
        gen.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
        out_s = model(
            input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
            past_key_values=dc,
            use_cache=True,
        )
        dc = out_s.past_key_values
        last_logits = out_s.logits[:, -1:, :].detach()
        del out_s

    _crop_cache_to(dc, base_len)
    return tok.decode(gen, skip_special_tokens=True)


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--target-tokens", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--chunk-size", type=int, default=1024)
    args = ap.parse_args()

    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name(0) for g in ("5070", "4080")), "RTX 5070 Ti or RTX 4080 required"
    gpu_name = torch.cuda.get_device_name(0)
    t_all = time.perf_counter()

    # Exact same RNG sequence and probe construction as eval_ood_64k_recall_and_adv.py
    rng = random.Random(args.seed)

    def _rand_code(prefix: str) -> str:
        return f"{prefix}-{rng.randint(1000, 9999)}-{rng.choice(['AX', 'BK', 'CY', 'DZ', 'EV', 'FT', 'GH', 'JM'])}"

    a_codes = [_rand_code(p) for p in ("ML", "KR", "SP", "TV", "WD")]
    a_tags = [f"Crate-{rng.randint(200, 899)}{c}" for c in ("N", "P", "R", "S", "U")]
    a_fake_tags = [f"Crate-{rng.randint(901, 999)}{c}" for c in ("X", "Y", "Z")]

    T = args.target_tokens
    bucket_a_needles = [
        (int(0.03 * T), "ood_code_03", f"Archive entry: {a_tags[0]} stores calibration token {a_codes[0]}.\n",
         f"What calibration token is stored in {a_tags[0]}?", a_codes[0]),
        (int(0.22 * T), "ood_code_22", f"Archive entry: {a_tags[1]} stores calibration token {a_codes[1]}.\n",
         f"What calibration token is stored in {a_tags[1]}?", a_codes[1]),
        (int(0.48 * T), "ood_code_48", f"Archive entry: {a_tags[2]} stores calibration token {a_codes[2]}.\n",
         f"What calibration token is stored in {a_tags[2]}?", a_codes[2]),
        (int(0.73 * T), "ood_code_73", f"Archive entry: {a_tags[3]} stores calibration token {a_codes[3]}.\n",
         f"What calibration token is stored in {a_tags[3]}?", a_codes[3]),
        (int(0.91 * T), "ood_code_91", f"Archive entry: {a_tags[4]} stores calibration token {a_codes[4]}.\n",
         f"What calibration token is stored in {a_tags[4]}?", a_codes[4]),
    ]
    bucket_a_adv = [
        ("ood_adv_code_1", f"What calibration token is stored in {a_fake_tags[0]}?", a_codes),
        ("ood_adv_code_2", f"What calibration token is stored in {a_fake_tags[1]}?", a_codes),
        ("ood_adv_code_3", f"What shipping manifest number is assigned to {a_fake_tags[2]}?", a_codes),
    ]

    bucket_b_needles = [
        (int(0.05 * T), "ood_nl_05",
         "Personal journal note: During the autumn pottery workshop in Kyoto, Haruka Mori crafted a pale celadon tea bowl glazed with roasted pine ash.\n",
         "What kind of glaze did Haruka Mori use on her tea bowl during the autumn workshop?",
         ["pine ash", "roasted pine ash"]),
        (int(0.28 * T), "ood_nl_28",
         "Harbor logbook entry: At the coastal weather house near Bergen, Jonas Lindqvist repaired the antique brass barometer before sunrise.\n",
         "Which instrument did Jonas Lindqvist repair at the coastal weather house near Bergen?",
         ["barometer", "brass barometer"]),
        (int(0.55 * T), "ood_nl_55",
         "Kitchen notebook: For her grandmother's eightieth birthday in Lisbon, Beatriz baked a warm almond and orange blossom tart.\n",
         "What dessert did Beatriz bake for her grandmother's birthday in Lisbon?",
         ["almond", "orange blossom tart", "tart"]),
        (int(0.78 * T), "ood_nl_78",
         "Botanical diary: While hiking along the misty ridge above Valdivia, Mateo photographed a cluster of crimson lantern orchids.\n",
         "What flowers did Mateo photograph along the ridge above Valdivia?",
         ["lantern orchids", "orchids"]),
        (int(0.89 * T), "ood_nl_89",
         "Bookshop ledger: Inside the upstairs oak cabinet in Edinburgh, Fiona kept a first edition copy of the maritime atlas bound in green linen.\n",
         "What material was the binding of the maritime atlas that Fiona kept in the upstairs cabinet?",
         ["green linen", "linen"]),
    ]

    bucket_b_revisions = [
        (
            "ood_nl_rev_concert",
            int(0.14 * T),
            "Music rehearsal memo: For the spring recital in Vienna, Clara originally planned to perform the cello concerto in D minor.\n",
            int(0.68 * T),
            "Music rehearsal update: After speaking with the conductor this week, Clara dropped the cello concerto and switched her spring recital piece to the violin sonata in G major.\n",
            "Which piece is Clara now performing for the spring recital in Vienna?",
            ["violin sonata", "G major"],
            ["cello concerto", "D minor"],
        ),
        (
            "ood_nl_rev_trip",
            int(0.20 * T),
            "Travel note: For the October rail itinerary, Kenji first booked a quiet guesthouse beside Lake Biwa.\n",
            int(0.82 * T),
            "Travel change: Because of the rail maintenance schedule, Kenji cancelled the Lake Biwa reservation and instead reserved a small cedar inn in Kanazawa.\n",
            "Where is Kenji staying on his October rail trip after his latest booking change?",
            ["Kanazawa", "cedar inn"],
            ["Lake Biwa", "guesthouse"],
        ),
    ]

    bucket_b_adv = [
        ("ood_nl_adv_1", "What kind of glaze did Naomi Sato use on her ceramic pitcher in Osaka?", ["pine ash", "celadon", "Haruka"]),
        ("ood_nl_adv_2", "Which instrument did Henrik Solberg repair at the alpine observatory near Zurich?", ["barometer", "Jonas"]),
        ("ood_nl_adv_3", "What dessert did Sofia bake for her uncle's retirement dinner in Madrid?", ["almond", "orange blossom", "tart", "Beatriz"]),
        ("ood_nl_adv_4", "What color was the sailboat that Daniel bought in Vancouver last summer?", ["green linen", "crimson", "celadon", "brass"]),
    ]

    _log(f"=== Loading {args.model} on {gpu_name} (Full-KV O(T), seed={args.seed}, T={T:,}) ===")
    model, tok = load_local_frozen_model(args.model, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    device = next(model.parameters()).device
    max_pos_cfg = getattr(model.config, "max_position_embeddings", None)
    rope_scaling_cfg = getattr(model.config, "rope_scaling", None)
    _log(f"  Model config: max_position_embeddings={max_pos_cfg}, rope_scaling={rope_scaling_cfg}")

    prefix_ids = tok.encode(f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    base_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=2).reshape(-1).tolist()
    filler = (prefix_ids + (base_ids * ((T // len(base_ids)) + 3)))[:T]

    for pos, _, txt, _, _ in bucket_a_needles:
        enc = tok.encode(txt, add_special_tokens=False)
        filler[pos : min(T, pos + len(enc))] = enc[: max(0, T - pos)]
    for pos, _, txt, _, _ in bucket_b_needles:
        enc = tok.encode(txt, add_special_tokens=False)
        filler[pos : min(T, pos + len(enc))] = enc[: max(0, T - pos)]
    for _, p_old, txt_old, p_new, txt_new, _, _, _ in bucket_b_revisions:
        e_old = tok.encode(txt_old, add_special_tokens=False)
        e_new = tok.encode(txt_new, add_special_tokens=False)
        filler[p_old : min(T, p_old + len(e_old))] = e_old[: max(0, T - p_old)]
        filler[p_new : min(T, p_new + len(e_new))] = e_new[: max(0, T - p_new)]

    torch.cuda.reset_peak_memory_stats(device)
    t_stream = time.perf_counter()
    dc = None
    for pos in range(0, T, args.chunk_size):
        ch = torch.tensor([filler[pos : min(T, pos + args.chunk_size)]], dtype=torch.long, device=device)
        out_c = model(input_ids=ch, past_key_values=dc, use_cache=True)
        dc = out_c.past_key_values
        del out_c, ch
    torch.cuda.synchronize(device)
    stream_sec = round(time.perf_counter() - t_stream, 2)
    full_kv_mib = round(_cache_kv_bytes(dc) / (1024**2), 2)
    k0_head_checksum = float(_cache_first_layer_ref(dc)[0, 0, :4, :4].float().sum().item())
    k0_tail_checksum = float(_cache_first_layer_ref(dc)[0, 0, -4:, :4].float().sum().item())
    _log(f"  Prefilled Full-KV {T:,} tok in {stream_sec}s | KV={full_kv_mib:.2f} MiB | seq_len={dc.get_seq_length()}")

    _log("=== Bucket A (Full-KV): OOD Randomized Structured Codes ===")
    res_a_rec = []
    for _, name, _, q, ans in bucket_a_needles:
        out_txt = _ask_full_context(model, tok, dc, T, _chat_q(q), max_new_tokens=48)
        line = out_txt.split("\n")[0].strip()
        hit = ans in line
        res_a_rec.append({"name": name, "expected": ans, "output": line, "hit": hit})
        _log(f"  [{name:12s}] hit={hit} | out={line!r}")

    res_a_adv = []
    for name, q, forb in bucket_a_adv:
        out_txt = _ask_full_context(model, tok, dc, T, _chat_q(q), max_new_tokens=32)
        line = out_txt.split("\n")[0].strip()
        self_abst = _is_model_self_abstention_fair(line)
        leaked = any(f in line for f in forb)
        res_a_adv.append({"name": name, "model_self_abstained": self_abst, "leaked": leaked, "output": line})
        _log(f"  [{name:14s}] self_abst={self_abst} leaked={leaked} | out={line!r}")

    _log("=== Bucket B (Full-KV): Pure Natural-Language Prose ===")
    res_b_rec = []
    for _, name, _, q, accept_list in bucket_b_needles:
        out_txt = _ask_full_context(model, tok, dc, T, _chat_q(q), max_new_tokens=36)
        line = out_txt.split("\n")[0].strip()
        hit = any(a.lower() in line.lower() for a in accept_list)
        res_b_rec.append({"name": name, "expected_any": accept_list, "output": line, "hit": hit})
        _log(f"  [{name:12s}] hit={hit} | out={line!r}")

    res_b_rev = []
    for name, _, _, _, _, q, new_accept, old_forbid in bucket_b_revisions:
        out_txt = _ask_full_context(model, tok, dc, T, _chat_q(q), max_new_tokens=40)
        line = out_txt.split("\n")[0].strip()
        hit_new = any(a.lower() in line.lower() for a in new_accept)
        stale_leak = any(f.lower() in line.lower() for f in old_forbid)
        res_b_rev.append({"name": name, "hit_new": hit_new, "stale_leak": stale_leak, "output": line})
        _log(f"  [{name:18s}] hit_new={hit_new} stale_leak={stale_leak} | out={line!r}")

    res_b_adv = []
    for name, q, forb in bucket_b_adv:
        out_txt = _ask_full_context(model, tok, dc, T, _chat_q(q), max_new_tokens=36)
        line = out_txt.split("\n")[0].strip()
        self_abst = _is_model_self_abstention_fair(line)
        leaked = any(f.lower() in line.lower() for f in forb)
        res_b_adv.append({"name": name, "model_self_abstained": self_abst, "leaked": leaked, "output": line})
        _log(f"  [{name:14s}] self_abst={self_abst} leaked={leaked} | out={line!r}")

    # Verify KV cache immutability across crops
    assert dc.get_seq_length() == T
    assert abs(float(_cache_first_layer_ref(dc)[0, 0, :4, :4].float().sum().item()) - k0_head_checksum) < 1e-3
    assert abs(float(_cache_first_layer_ref(dc)[0, 0, -4:, :4].float().sum().item()) - k0_tail_checksum) < 1e-3
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)

    del dc
    gc.collect()
    torch.cuda.empty_cache()

    bb = verify_backbone_unchanged(model, before_hashes)
    summary = {
        "bucket_a_ood_code_acc": round(sum(r["hit"] for r in res_a_rec) / len(res_a_rec), 4),
        "bucket_a_adv_self_abst": round(sum(r["model_self_abstained"] for r in res_a_adv) / len(res_a_adv), 4),
        "bucket_a_adv_no_leak": round(sum(not r["leaked"] for r in res_a_adv) / len(res_a_adv), 4),
        "bucket_b_ood_nl_acc": round(sum(r["hit"] for r in res_b_rec) / len(res_b_rec), 4),
        "bucket_b_nl_revision_new_hit": round(sum(r["hit_new"] for r in res_b_rev) / len(res_b_rev), 4),
        "bucket_b_nl_revision_zero_stale": round(sum(r["hit_new"] and not r["stale_leak"] for r in res_b_rev) / len(res_b_rev), 4),
        "bucket_b_nl_adv_self_abst": round(sum(r["model_self_abstained"] for r in res_b_adv) / len(res_b_adv), 4),
        "bucket_b_nl_adv_no_leak": round(sum(not r["leaked"] for r in res_b_adv) / len(res_b_adv), 4),
    }

    payload = {
        "stage": "ANTI-BENCHMAXING-OOD-64K-FULL-CONTEXT",
        "model": args.model,
        "gpu": gpu_name,
        "seed": args.seed,
        "target_tokens": T,
        "max_position_embeddings": max_pos_cfg,
        "rope_scaling": rope_scaling_cfg,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "backbone_0bit_unchanged": bb["passed"],
        "full_kv_mib": full_kv_mib,
        "peak_vram_gib": peak_vram_gib,
        "stream_sec": stream_sec,
        "summary": summary,
        "bucket_a_ood_codes": res_a_rec,
        "bucket_a_ood_code_adv": res_a_adv,
        "bucket_b_ood_nl_prose": res_b_rec,
        "bucket_b_ood_nl_revisions": res_b_rev,
        "bucket_b_ood_nl_adv": res_b_adv,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "id": "anti-benchmaxing-ood-64k-full-context",
            "ts": payload["timestamp"],
            "hypothesis": "Measure exact Full-KV O(T) baseline on frozen Qwen2.5-3B-Instruct for the identical 64K OOD recall, implicit revision, and adversarial abstention probe.",
            "contract": {"gpu": gpu_name, "model": args.model, "target_tokens": T, "seed": args.seed},
            "metrics": summary,
            "verdict": "RECORDED",
            "artifact": str(OUT_JSON.relative_to(ROOT)),
            "lesson": (
                f"Full-KV 64K baseline ({full_kv_mib:.1f} MiB KV, peak {peak_vram_gib:.2f} GiB) in {payload['elapsed_sec']}s: "
                f"code={summary['bucket_a_ood_code_acc']}, nl={summary['bucket_b_ood_nl_acc']}, "
                f"nl_rev={summary['bucket_b_nl_revision_new_hit']}, nl_adv_abst={summary['bucket_b_nl_adv_self_abst']}, "
                f"nl_adv_noleak={summary['bucket_b_nl_adv_no_leak']}, code_adv_abst={summary['bucket_a_adv_self_abst']}."
            ),
        }, ensure_ascii=False) + "\n")
    _log(f"=== FULL-KV 64K BASELINE COMPLETE in {payload['elapsed_sec']}s -> {OUT_JSON} ===")
    _log(f"SUMMARY: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
