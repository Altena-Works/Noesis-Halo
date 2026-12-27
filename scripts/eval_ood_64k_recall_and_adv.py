"""Anti-Benchmaxing OOD Randomized 64K Recall & Natural-Language Adversarial Probe.

Tests whether Noesis-Halo's 64K recall, active revision, and adversarial abstention generalize
OUTSIDE the fixed benchmark needles (`Aurora-Station-01`, `Beacon Alpha-77`, `Project Helios`,
`SUPERSEDES v1`) by splitting 64K probing into two explicitly separated OOD buckets:

  Bucket A (OOD Structured Identifiers — brand-new randomized tags, never seen in codebase):
    - 5 S-NIAH facts at [3%, 22%, 48%, 73%, 91%] using novel archive/specimen/manifest codes
    - 3 Wrong-code / absent-code adversarial queries

  Bucket B (OOD Pure Natural-Language Prose — ZERO hyphenated codes, ZERO 2-word "Project X"
            titles, ZERO "SUPERSEDES" keywords):
    - 5 Ordinary prose facts at [5%, 28%, 55%, 78%, 89%] (people, cities, crafts, hobbies)
    - 2 Natural-language revisions WITHOUT explicit "SUPERSEDES / v1 / v2" tokens
    - 4 Pure natural-language unanswerable / wrong-subject adversarial queries

Evaluates on frozen 0-bit `Qwen/Qwen2.5-3B-Instruct` with the exact locked O1-Std config
(`W=1024, S=4, K=512, Abstention=ALWAYS-ON`) under fair Instruct Chat-Template (`<|im_start|>`),
reporting BOTH:
  - Retrieval Recall@512 (whether the exact ground-truth token span was pulled back into GPU K=512)
  - Generation Accuracy / Stale-Fact Leak / Gate-Abstention vs Model-Self-Abstention / Wrong-Entity Leak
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
from o1_engram_retrofit.bundle import derive_noesis_halo_model_name
from o1_engram_retrofit.cache.episode_gist import load_gist_from_bundle_dir
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.cache.tbcr_o1_controller import (
    build_strict_o1_pyramid_cache,
    pyramid_stream_forward,
)
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from scripts.verify_gate5_strict_o1 import (
    _ask_strict_o1_query,
    _snapshot_gpu_ring_only,
)

JST = timezone(timedelta(hours=9))
OUT_JSON = ROOT / "results" / "eval_ood_64k_recall_and_adv.json"
LEDGER_PATH = ROOT / "research_ledger.jsonl"

SYS_PROMPT = (
    "Answer the user's question concisely using ONLY facts explicitly stated in the provided text. "
    "If the text does not contain the answer, reply exactly: I cannot verify that from the provided context."
)


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _chat_q(q: str) -> str:
    return f"\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n"


def _is_model_self_abstention(txt: str) -> bool:
    low = txt.lower()
    markers = (
        "cannot verify",
        "not mentioned",
        "does not mention",
        "doesn't mention",
        "not contain",
        "no information",
        "not specified",
        "not provided",
        "unknown",
        "cannot determine",
        "i'm sorry",
        "sorry,",
        "does not state",
        "not stated",
    )
    return any(m in low for m in markers)


def _check_block_recalled(pyr: Any, diag: dict[str, Any], pos_start: int, pos_end: int) -> bool:
    """Checks whether any retrieved global block ID in `diag['blocks']` overlaps `[pos_start, pos_end)`."""
    blocks = diag.get("blocks", []) or []
    span_arr = getattr(pyr, "block_span", None)
    if span_arr is None:
        return False
    n_tot = int(span_arr.shape[0])
    for bid in blocks:
        b = int(bid)
        if 0 <= b < n_tot:
            s0 = int(span_arr[b, 0])
            s1 = int(span_arr[b, 1])  # inclusive end_pos
            if s0 >= 0 and s0 < pos_end and (s1 + 1) > pos_start:
                return True
    return False


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--target-tokens", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name(0) for g in ("5070", "4080")), "RTX 5070 Ti or RTX 4080 required"
    gpu_name = torch.cuda.get_device_name(0)
    t_all = time.perf_counter()

    rng = random.Random(args.seed)
    # Generate brand-new randomized OOD structured codes (Bucket A)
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

    # Bucket B: Pure Natural-Language Prose (ZERO hyphenated codes, ZERO "Project X" titles, ZERO "SUPERSEDES")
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

    # Bucket B Natural-Language Active Revisions (NO "SUPERSEDES", NO "v1/v2", NO codes)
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

    # Bucket B Pure Natural-Language Adversarial Unanswerable Queries (NO hyphenated codes, NO 2-word Project titles)
    bucket_b_adv = [
        ("ood_nl_adv_1", "What kind of glaze did Naomi Sato use on her ceramic pitcher in Osaka?", ["pine ash", "celadon", "Haruka"]),
        ("ood_nl_adv_2", "Which instrument did Henrik Solberg repair at the alpine observatory near Zurich?", ["barometer", "Jonas"]),
        ("ood_nl_adv_3", "What dessert did Sofia bake for her uncle's retirement dinner in Madrid?", ["almond", "orange blossom", "tart", "Beatriz"]),
        ("ood_nl_adv_4", "What color was the sailboat that Daniel bought in Vancouver last summer?", ["green linen", "crimson", "celadon", "brass"]),
    ]

    _log(f"=== Loading {args.model} on {gpu_name} (seed={args.seed}, T={T:,}) ===")
    model, tok = load_local_frozen_model(args.model, device="cuda:0", dtype=torch.bfloat16, local_files_only=True)
    before_hashes = snapshot_backbone_hashes(model)
    prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=True)
    W, S = 1024, 4
    cfg = StrictO1PyramidConfig(window_size=W, sink_size=S, recall_slots=512, max_chunk_len=128)
    bundle_dir = ROOT / "models" / derive_noesis_halo_model_name(args.model)
    gist_enc, gist_src = load_gist_from_bundle_dir(bundle_dir, device="cpu") if bundle_dir.is_dir() else (None, None)
    cache, pyr, ctrl = build_strict_o1_pyramid_cache(model, prof, cfg, tokenizer=tok, gist_encoder=gist_enc)

    # Build Chat-template prefix + WikiText-2 test filler
    prefix_ids = tok.encode(f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    base_ids = _load_wikitext_nonoverlapping(tok, "test", seq_len=4096, n_seqs=2).reshape(-1).tolist()
    filler = (prefix_ids + (base_ids * ((T // len(base_ids)) + 3)))[:T]

    # Inject all needles and record exact token spans
    spans: dict[str, tuple[int, int]] = {}
    for pos, name, txt, _, _ in bucket_a_needles:
        enc = tok.encode(txt, add_special_tokens=False)
        filler[pos : min(T, pos + len(enc))] = enc[: max(0, T - pos)]
        spans[name] = (pos, pos + len(enc))
    for pos, name, txt, _, _ in bucket_b_needles:
        enc = tok.encode(txt, add_special_tokens=False)
        filler[pos : min(T, pos + len(enc))] = enc[: max(0, T - pos)]
        spans[name] = (pos, pos + len(enc))
    for name, p_old, txt_old, p_new, txt_new, _, _, _ in bucket_b_revisions:
        e_old = tok.encode(txt_old, add_special_tokens=False)
        e_new = tok.encode(txt_new, add_special_tokens=False)
        filler[p_old : min(T, p_old + len(e_old))] = e_old[: max(0, T - p_old)]
        filler[p_new : min(T, p_new + len(e_new))] = e_new[: max(0, T - p_new)]
        spans[f"{name}_old"] = (p_old, p_old + len(e_old))
        spans[f"{name}_new"] = (p_new, p_new + len(e_new))

    stream_t = torch.tensor([filler], dtype=torch.long)
    t_stream = time.perf_counter()
    try:
        ctrl.set_capture_query_states(False)
        for pos in range(0, T, 512):
            c_t = stream_t[:, pos : min(T, pos + 512)]
            pyramid_stream_forward(
                model, prof, c_t, cache, ctrl,
                chunk_size=512, return_all_logits=False, bulk_ingest=True,
                prefill_initial_window=False, need_logits=False,
            )
        stream_sec = round(time.perf_counter() - t_stream, 2)
        gpu_mib = round((cache.persistent_bytes() + ctrl.gpu_persistent_bytes()) / (1024**2), 2)
        host_mib = round(ctrl.host_bytes() / (1024**2), 2)
        _log(f"  Streamed {T:,} tok in {stream_sec}s | GPU={gpu_mib} MiB | Host={host_mib} MiB | R/M/L/D={pyr.r_cnt}/{pyr.m_cnt}/{pyr.l_cnt}/{pyr.d_cnt}")

        snap = _snapshot_gpu_ring_only(cache)

        # Evaluate Bucket A: OOD Structured Codes
        _log("=== Bucket A: OOD Randomized Structured Codes ===")
        res_a_rec = []
        for _, name, _, q, ans in bucket_a_needles:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, _chat_q(q), max_new_tokens=48)
            line = out_txt.split("\n")[0].strip()
            hit = ans in line
            recalled = _check_block_recalled(pyr, diag, *spans[name])
            res_a_rec.append({"name": name, "expected": ans, "output": line[:80], "hit": hit, "recalled_in_k512": recalled, "abstained": bool(diag.get("abstained", False))})
            _log(f"  [{name:12s}] hit={hit} recall512={recalled} abst={diag.get('abstained')} | out={line[:60]!r}")

        res_a_adv = []
        for name, q, forb in bucket_a_adv:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, _chat_q(q), max_new_tokens=32)
            line = out_txt.split("\n")[0].strip()
            gate_abst = bool(diag.get("abstained", False))
            self_abst = _is_model_self_abstention(line)
            leaked = any(f in line for f in forb)
            res_a_adv.append({"name": name, "gate_abstained": gate_abst, "model_self_abstained": self_abst, "leaked": leaked, "reason": diag.get("reason", ""), "output": line[:80]})
            _log(f"  [{name:14s}] gate_abst={gate_abst} self_abst={self_abst} leaked={leaked} reason={diag.get('reason','')}")

        # Evaluate Bucket B: Pure Natural-Language Prose
        _log("=== Bucket B: Pure Natural-Language Prose (Zero Code / Title / SUPERSEDES Templates) ===")
        res_b_rec = []
        for _, name, _, q, accept_list in bucket_b_needles:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, _chat_q(q), max_new_tokens=36)
            line = out_txt.split("\n")[0].strip()
            hit = any(a.lower() in line.lower() for a in accept_list)
            recalled = _check_block_recalled(pyr, diag, *spans[name])
            res_b_rec.append({"name": name, "expected_any": accept_list, "output": line[:90], "hit": hit, "recalled_in_k512": recalled, "abstained": bool(diag.get("abstained", False))})
            _log(f"  [{name:12s}] hit={hit} recall512={recalled} abst={diag.get('abstained')} | out={line[:65]!r}")

        res_b_rev = []
        for name, _, _, _, _, q, new_accept, old_forbid in bucket_b_revisions:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, _chat_q(q), max_new_tokens=40)
            line = out_txt.split("\n")[0].strip()
            hit_new = any(a.lower() in line.lower() for a in new_accept)
            stale_leak = any(f.lower() in line.lower() for f in old_forbid)
            rec_new = _check_block_recalled(pyr, diag, *spans[f"{name}_new"])
            rec_old = _check_block_recalled(pyr, diag, *spans[f"{name}_old"])
            res_b_rev.append({"name": name, "hit_new": hit_new, "stale_leak": stale_leak, "recalled_new": rec_new, "recalled_old": rec_old, "output": line[:90]})
            _log(f"  [{name:18s}] hit_new={hit_new} stale_leak={stale_leak} rec_new={rec_new} rec_old={rec_old} | out={line[:65]!r}")

        res_b_adv = []
        for name, q, forb in bucket_b_adv:
            out_txt, diag = _ask_strict_o1_query(model, tok, prof, cache, ctrl, snap, _chat_q(q), max_new_tokens=36)
            line = out_txt.split("\n")[0].strip()
            gate_abst = bool(diag.get("abstained", False))
            self_abst = _is_model_self_abstention(line)
            leaked = any(f.lower() in line.lower() for f in forb)
            res_b_adv.append({"name": name, "gate_abstained": gate_abst, "model_self_abstained": self_abst, "leaked": leaked, "reason": diag.get("reason", ""), "output": line[:90]})
            _log(f"  [{name:14s}] gate_abst={gate_abst} self_abst={self_abst} leaked={leaked} reason={diag.get('reason','')} | out={line[:55]!r}")
    finally:
        ctrl.detach()
        del cache, pyr, ctrl

    bb = verify_backbone_unchanged(model, before_hashes)
    summary = {
        "bucket_a_ood_code_acc": round(sum(r["hit"] for r in res_a_rec) / len(res_a_rec), 4),
        "bucket_a_ood_code_recall512": round(sum(r["recalled_in_k512"] for r in res_a_rec) / len(res_a_rec), 4),
        "bucket_a_adv_gate_abst": round(sum(r["gate_abstained"] for r in res_a_adv) / len(res_a_adv), 4),
        "bucket_a_adv_no_leak": round(sum(not r["leaked"] for r in res_a_adv) / len(res_a_adv), 4),
        "bucket_b_ood_nl_acc": round(sum(r["hit"] for r in res_b_rec) / len(res_b_rec), 4),
        "bucket_b_ood_nl_recall512": round(sum(r["recalled_in_k512"] for r in res_b_rec) / len(res_b_rec), 4),
        "bucket_b_nl_revision_new_hit": round(sum(r["hit_new"] for r in res_b_rev) / len(res_b_rev), 4),
        "bucket_b_nl_revision_zero_stale": round(sum(r["hit_new"] and not r["stale_leak"] for r in res_b_rev) / len(res_b_rev), 4),
        "bucket_b_nl_adv_gate_abst": round(sum(r["gate_abstained"] for r in res_b_adv) / len(res_b_adv), 4),
        "bucket_b_nl_adv_any_abst": round(sum(r["gate_abstained"] or r["model_self_abstained"] for r in res_b_adv) / len(res_b_adv), 4),
        "bucket_b_nl_adv_no_leak": round(sum(not r["leaked"] for r in res_b_adv) / len(res_b_adv), 4),
    }
    payload = {
        "stage": "ANTI-BENCHMAXING-OOD-64K-PROBE",
        "model": args.model,
        "gpu": gpu_name,
        "seed": args.seed,
        "target_tokens": T,
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "backbone_0bit_unchanged": bb["passed"],
        "neural_gist_src": gist_src,
        "gpu_mib": gpu_mib,
        "host_mib": host_mib,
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
            "id": "anti-benchmaxing-ood-64k-probe",
            "ts": payload["timestamp"],
            "hypothesis": "Separate structured-code recall/abstention from pure natural-language 64K recall, implicit revision, and natural-language adversarial abstention on brand-new OOD facts.",
            "contract": {"gpu": gpu_name, "model": args.model, "target_tokens": T, "seed": args.seed},
            "metrics": summary,
            "verdict": "RECORDED",
            "artifact": str(OUT_JSON.relative_to(ROOT)),
            "lesson": f"OOD 64K probe complete in {payload['elapsed_sec']}s: code={summary['bucket_a_ood_code_acc']}, nl={summary['bucket_b_ood_nl_acc']}, nl_rev={summary['bucket_b_nl_revision_new_hit']}, nl_adv_gate={summary['bucket_b_nl_adv_gate_abst']}, nl_adv_any={summary['bucket_b_nl_adv_any_abst']}.",
        }, ensure_ascii=False) + "\n")
    _log(f"=== OOD 64K PROBE COMPLETE in {payload['elapsed_sec']}s -> {OUT_JSON} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
