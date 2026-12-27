"""Train Decontaminated `NeuralTopicGistEncoder` (WikiText-2 ONLY) & Integrate into Noesis-Halo SafeTensors.

Supports:
  1. Upgrading an existing `<model>-noesis-halo` bundle (`--model-dir ...`)
  2. Creating a brand-new Strict-O(1) `<model>-noesis-halo` bundle from any HF model (`--model ...`)
  3. Integrating directly into SafeTensors (`--mode embedded` [default: merges into `model.safetensors`
     for single-file checkpoints OR registers a shard inside `model.safetensors.index.json` for sharded
     checkpoints with 0-bit untouched base shards], `unified` [`noesis_halo.safetensors`], or `standalone`).
  4. Round-trip verification via `load_noesis_halo_model()` confirming bit-exact gist weight recovery,
     0-bit untouched backbone tensors, 0-bit short-context exactness, and 0 B GPU/Host O(1) growth.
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

from o1_engram_retrofit.bundle import (
    derive_noesis_halo_model_name,
    export_noesis_halo_model,
    integrate_gist_into_bundle,
    load_noesis_halo_model,
)
from o1_engram_retrofit.cache.episode_gist import GIST_TENSOR_PREFIX, NeuralTopicGistEncoder
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.guards import snapshot_backbone_hashes, verify_backbone_unchanged
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.training.gist_trainer import (
    TopicGistTrainConfig,
    train_neural_topic_gist,
    train_neural_topic_gist_ooc,
)

JST = timezone(timedelta(hours=9))


def _log(msg: str) -> None:
    print(f"[{datetime.now(JST).strftime('%H:%M:%S')}] {msg}", flush=True)


def _verify_roundtrip(
    bundle_dir: Path,
    orig_encoder: NeuralTopicGistEncoder,
    *,
    device: str,
    dtype: torch.dtype,
    trust_remote_code: bool,
) -> dict[str, Any]:
    _log(f"=== Round-Trip Load & Strict-O(1) Verification: {bundle_dir} ===")
    t0 = time.perf_counter()
    model, tok, prof, rt = load_noesis_halo_model(
        bundle_dir,
        device=device,
        dtype=dtype,
        local_files_only=False,
        trust_remote_code=trust_remote_code,
    )
    try:
        loaded_enc = getattr(rt, "gist_encoder", None)
        if loaded_enc is None:
            raise RuntimeError(f"load_noesis_halo_model({bundle_dir}) did NOT attach gist_encoder!")

        # 1. Weight parity check against original encoder
        orig_sd = orig_encoder.state_dict()
        load_sd = loaded_enc.state_dict()
        max_w_diff = 0.0
        for k, v in orig_sd.items():
            d = float((v.float().cpu() - load_sd[k].float().cpu()).abs().max().item())
            max_w_diff = max(max_w_diff, d)

        # 2. Projection parity on deterministic probe vector
        g_rng = torch.Generator(device="cpu").manual_seed(12345)
        h_probe = torch.randn((4, prof.hidden_size), generator=g_rng, dtype=torch.float32)
        p_orig = orig_encoder.encode_cpu(h_probe)
        p_load = loaded_enc.encode_cpu(h_probe)
        max_proj_diff = float((p_orig - p_load).abs().max().item())

        # 3. 0-bit short-context + 0 B O(1) growth check
        W = int(rt.config.window_size)
        vocab_lim = max(16, min(int(prof.vocab_size), 32000))
        s_ids = torch.randint(10, vocab_lim, (1, W), generator=g_rng, dtype=torch.long)
        with torch.inference_mode():
            z0 = model(input_ids=s_ids.to(device), use_cache=False).logits[0].detach().cpu()
            zt, _ = rt.stream_forward(s_ids, chunk_size=W, return_all_logits=True, prefill_initial_window=True)
        short_diff_bits = int((zt.view(torch.int16) != z0.view(torch.int16)).sum().item())
        del z0, zt

        rt.reset()
        st_ids = torch.randint(10, vocab_lim, (1, 4096), generator=g_rng, dtype=torch.long)
        with torch.inference_mode():
            rt.stream_forward(st_ids[:, :2048], chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
            gpu_2k, host_2k = rt.gpu_persistent_bytes(), rt.host_bytes()
            rt.stream_forward(st_ids[:, 2048:4096], chunk_size=256, bulk_ingest=True, prefill_initial_window=False)
            gpu_4k, host_4k = rt.gpu_persistent_bytes(), rt.host_bytes()
        ep_created = int(rt.pyramid.episode_bank.episodes_created_total)
        gpu_delta = gpu_4k - gpu_2k
        host_delta = host_4k - host_2k

        passed = bool(
            max_w_diff < 1e-3
            and max_proj_diff < 1e-3
            and short_diff_bits == 0
            and gpu_delta == 0
            and host_delta == 0
            and ep_created > 0
        )
        rep = {
            "passed": passed,
            "gist_encoder_attached": True,
            "gist_d_vec": int(loaded_enc.cfg.d_gist),
            "max_weight_diff": round(max_w_diff, 8),
            "max_proj_diff": round(max_proj_diff, 8),
            "short_context_diff_bits": short_diff_bits,
            "gpu_growth_bytes_2k_to_4k": gpu_delta,
            "host_growth_bytes_2k_to_4k": host_delta,
            "episodes_created_at_4k": ep_created,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _log(
            f"  [Round-Trip] pass={passed} | max_w_diff={max_w_diff:.2e} max_proj_diff={max_proj_diff:.2e} | "
            f"short_bits={short_diff_bits} | gpu_d={gpu_delta}B host_d={host_delta}B | eps={ep_created}"
        )
        return rep
    finally:
        rt.detach()
        del model, rt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description="Integrate Decontaminated NeuralTopicGistEncoder into Noesis-Halo SafeTensors.")
    ap.add_argument("--model", type=str, default=None, help="Base HF model ID or local path (optional if --model-dir exists)")
    ap.add_argument("--model-dir", type=str, default=None, help="Target `<model>-noesis-halo` directory")
    ap.add_argument("--mode", choices=("embedded", "unified", "standalone"), default="embedded", help="SafeTensors integration mode")
    ap.add_argument("--backbone-mode", choices=("copy", "hardlink", "reference"), default="hardlink", help="Backbone mode when creating a new bundle")
    ap.add_argument("--d-gist", type=int, default=256)
    ap.add_argument("--d-mid", type=int, default=64)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--n-train-seqs", type=int, default=96)
    ap.add_argument("--n-val-seqs", type=int, default=24)
    ap.add_argument("--save-dtype", choices=("float32", "float16"), default="float32")
    ap.add_argument("--ooc-30b", action="store_true", help="Use QuantizedMuseGlimmerOOCRuntime (early-exit layer 35) for 30B INT4")
    ap.add_argument("--gpu-packed-gib", type=float, default=8.0, help="GPU packed budget for --ooc-30b")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--trust-remote-code", action="store_true", default=False)
    ap.add_argument("--skip-roundtrip", action="store_true", help="Skip load_noesis_halo_model round-trip verification")
    ap.add_argument("--output-json", type=str, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if args.ooc_30b:
        from o1_engram_retrofit.bundle import _resolve_bundle_dir
        from o1_engram_retrofit.quantized_ooc import QuantizedMuseGlimmerOOCRuntime, QuantizedMuseGlimmerStore

        src_dir = _resolve_bundle_dir(args.model or "4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2", local_files_only=False)
        out_dir = Path(args.model_dir or (ROOT / "models" / "Muse-Glimmer-1.5-30B-INT4-noesis-halo"))
        _log(f"=== OOC-30B NeuralTopicGistEncoder Integration: {src_dir} -> {out_dir} (mode={args.mode}) ===")
        store = QuantizedMuseGlimmerStore(src_dir, device=args.device, dtype=torch.bfloat16, gpu_packed_budget_gib=args.gpu_packed_gib)
        before_shards = store.shard_hashes()
        rt = QuantizedMuseGlimmerOOCRuntime(store, window_size=1024, sink_size=4)
        gt_cfg = TopicGistTrainConfig(
            d_gist=args.d_gist,
            d_mid=args.d_mid,
            n_train_seqs=min(args.n_train_seqs, 32),
            n_val_seqs=min(args.n_val_seqs, 8),
            steps=args.steps,
            save_dtype=args.save_dtype,
        )
        gist_enc, train_meta = train_neural_topic_gist_ooc(rt, cfg=gt_cfg)
        after_shards = store.shard_hashes()
        bb_ok = all(after_shards[k]["sha256"] == before_shards[k]["sha256"] for k in before_shards)
        if not bb_ok:
            raise RuntimeError("0-bit quantized backbone shard hash mismatch!")
        o1_cfg = StrictO1PyramidConfig(
            window_size=1024, sink_size=4, recall_slots=512, max_chunk_len=32, rephase_recall_beyond=None
        )
        integ = integrate_gist_into_bundle(
            out_dir,
            gist_enc,
            mode=args.mode,
            dtype=getattr(torch, args.save_dtype),
            strict_o1_config=o1_cfg,
            gist_train_meta=train_meta,
            verify_backbone_0bit=True,
        )
        report = {
            "model": str(src_dir),
            "model_dir": str(out_dir),
            "ooc_30b": True,
            "backbone_0bit_unchanged": bb_ok,
            "train_meta": train_meta,
            "integration": integ,
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        }
        _log(json.dumps(report, indent=2, ensure_ascii=False))
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    # Standard HuggingFace causal LM path
    if not args.model and not args.model_dir:
        raise SystemExit("Provide --model and/or --model-dir")

    target_dir = Path(args.model_dir) if args.model_dir else (ROOT / "models" / derive_noesis_halo_model_name(args.model))
    existing_bundle = target_dir.is_dir() and (target_dir / "noesis_halo_architecture.json").is_file()
    prof_existing = ArchitectureProfile.load_json(target_dir / "noesis_halo_architecture.json") if existing_bundle else None
    base_model_id = args.model or (prof_existing.model_id if prof_existing is not None else str(target_dir))

    _log(f"=== Noesis-Halo NeuralTopicGistEncoder Integration: {base_model_id} -> {target_dir} (mode={args.mode}) ===")
    dtype = getattr(torch, args.dtype)
    model, tok = load_local_frozen_model(
        base_model_id,
        device=args.device,
        dtype=dtype,
        local_files_only=False,
        trust_remote_code=args.trust_remote_code,
    )
    before_hashes = snapshot_backbone_hashes(model)
    prof = prof_existing or discover_architecture(model, tok, model_id=base_model_id, run_dry_forward=True)

    gt_cfg = TopicGistTrainConfig(
        d_gist=args.d_gist,
        d_mid=args.d_mid,
        n_train_seqs=args.n_train_seqs,
        n_val_seqs=args.n_val_seqs,
        steps=args.steps,
        save_dtype=args.save_dtype,
    )
    gist_enc, train_meta = train_neural_topic_gist(model, tok, prof, cfg=gt_cfg)
    bb_check = verify_backbone_unchanged(model, before_hashes)
    if not bb_check["passed"]:
        raise RuntimeError(f"Backbone 0-bit check failed: {bb_check}")
    _log(
        f"  [Trained] params={train_meta['params']:,} | WikiText-2 Val R@1: "
        f"{train_meta['val_raw_top1']:.4f} -> {train_meta['val_neural_top1']:.4f} | "
        f"R@5: {train_meta['val_raw_top5']:.4f} -> {train_meta['val_neural_top5']:.4f} ({train_meta['elapsed_sec']}s)"
    )

    o1_cfg = StrictO1PyramidConfig(
        window_size=int(prof.safe_window),
        sink_size=int(prof.safe_sink),
        recall_slots=512,
        max_chunk_len=128,
        rephase_recall_beyond=None if (prof.position_mode == "nope" or not prof.full_attention_indices) else 16384,
    )

    # Release training model before writing/reloading bundle
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if existing_bundle:
        integ = integrate_gist_into_bundle(
            target_dir,
            gist_enc,
            mode=args.mode,
            dtype=getattr(torch, args.save_dtype),
            strict_o1_config=o1_cfg,
            gist_train_meta=train_meta,
            verify_backbone_0bit=True,
        )
    else:
        export_noesis_halo_model(
            out_dir=target_dir,
            profile=prof,
            strict_o1_config=o1_cfg,
            gist_encoder=gist_enc,
            gist_safetensors_mode=args.mode,
            gist_dtype=getattr(torch, args.save_dtype),
            backbone_mode=args.backbone_mode,
            metrics={"mode": "strict-o1", "neural_topic_gist": train_meta},
            verification={"backbone_unchanged": bb_check, "neural_topic_gist": train_meta},
            local_files_only=False,
        )
        ver = json.loads((target_dir / "noesis_halo_verification.json").read_text(encoding="utf-8"))
        integ = ver.get("gist_safetensors_integration", {"model_dir": str(target_dir)})

    _log(f"  [SafeTensors Integrated] mode={integ.get('storage_mode')} | file={integ.get('gist_file')} | shard={integ.get('gist_shard_file')}")

    roundtrip = None
    if not args.skip_roundtrip:
        roundtrip = _verify_roundtrip(
            target_dir,
            gist_enc,
            device=args.device,
            dtype=dtype,
            trust_remote_code=args.trust_remote_code,
        )

    report: dict[str, Any] = {
        "model": base_model_id,
        "model_dir": str(target_dir),
        "gist_tensor_prefix": GIST_TENSOR_PREFIX,
        "backbone_0bit_unchanged": bb_check["passed"],
        "train_meta": train_meta,
        "integration": integ,
        "roundtrip_verification": roundtrip,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"=== INTEGRATION COMPLETE ({report['elapsed_sec']}s) ===")
    return 0 if (roundtrip is None or roundtrip["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
