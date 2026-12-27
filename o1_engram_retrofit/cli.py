"""Unified CLI (`inspect`, `auto`, `audit`) for `<model-name>-noesis-halo` O(1)-VRAM Retrofit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from o1_engram_retrofit.auto import AutoRetrofitRequest, auto_retrofit
from o1_engram_retrofit.bundle import (
    derive_noesis_halo_model_name,
    integrate_gist_into_bundle,
    load_noesis_halo_model,
)
from o1_engram_retrofit.cache.pyramid_kv import StrictO1PyramidConfig
from o1_engram_retrofit.discovery import discover_architecture, load_local_frozen_model
from o1_engram_retrofit.evaluation.vram_audit import audit_o1_state_oracle, audit_real_model_streaming_vram
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.training.gist_trainer import TopicGistTrainConfig, train_neural_topic_gist


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="o1-retrofit",
        description="Untouched-Attention O(1)-VRAM Noesis Halo Retrofit CLI (<model-name>-noesis-halo)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # inspect
    pi = sub.add_parser("inspect", help="Inspect any HF model architecture without modifying weights")
    pi.add_argument("--model", required=True, help="HF model ID or local path")
    pi.add_argument("--config-only", action="store_true", help="Inspect on meta device without loading weights")
    pi.add_argument("--device", default="cuda:0")
    pi.add_argument("--dtype", default="bfloat16")
    pi.add_argument("--local-files-only", action="store_true", default=False)
    pi.add_argument("--trust-remote-code", action="store_true", default=False)
    pi.add_argument("--output", default=None, help="Optional JSON output path")

    # auto
    pa = sub.add_parser("auto", help="One-shot convert & verify any HF model into standalone `<model-name>-noesis-halo`")
    pa.add_argument("--model", required=True, help="Base HF model ID or local model directory")
    pa.add_argument("--mode", choices=("strict-o1", "sidecar"), default="strict-o1", help="strict-o1 (training-free Gate 5, ~30-60s) or sidecar (legacy v1)")
    pa.add_argument("--o1-profile", choices=("O1-Std", "O1-Lite"), default="O1-Std", help="Host pyramid capacity profile for strict-o1 mode")
    pa.add_argument("--recall-slots", type=int, default=512, help="Fixed GPU recall slot budget K for strict-o1 mode")
    pa.add_argument("--skip-calibration", action="store_true", help="Skip WikiText (W,S) calibration and use default W=1024")
    pa.add_argument("--models-dir", default=None, help="Root directory where `<model-name>-noesis-halo` will be created")
    pa.add_argument("--output", default=None, help="Explicit output directory (overrides --models-dir/<model-name>-noesis-halo)")
    pa.add_argument("--model-name", "--ns4d-name", dest="model_name", default=None, help="Override `<model-name>-noesis-halo` name")
    pa.add_argument("--backbone-mode", choices=("copy", "hardlink", "reference"), default="copy")
    pa.add_argument("--device", default="cuda:0")
    pa.add_argument("--dtype", default="bfloat16")
    pa.add_argument("--local-files-only", action="store_true", default=False)
    pa.add_argument("--trust-remote-code", action="store_true", default=False)
    pa.add_argument("--budget-sec", type=float, default=300.0)
    pa.add_argument("--max-ppl-regression", type=float, default=0.01)
    pa.add_argument("--explosion-ceiling", type=float, default=0.15)
    pa.add_argument("--seq-len", type=int, default=2048)
    pa.add_argument("--train-sequences", type=int, default=256)
    pa.add_argument("--val-sequences", type=int, default=16)
    pa.add_argument("--stage1-steps", type=int, default=256)
    pa.add_argument("--stage2-steps", type=int, default=288)
    pa.add_argument("--d-side", type=int, default=384)
    pa.add_argument("--no-engram", action="store_true", help="Disable Online Evicted Engram")
    pa.add_argument("--skip-vram-audit", action="store_true", help="Skip 128K streaming VRAM audit")
    pa.add_argument("--no-neural-gist", action="store_true", help="Disable NeuralTopicGistEncoder (use mechanical EpisodeGist only)")
    pa.add_argument("--gist-d-vec", type=int, default=256, help="NeuralTopicGistEncoder output dimension")
    pa.add_argument("--gist-d-mid", type=int, default=64, help="NeuralTopicGistEncoder low-rank residual bottleneck")
    pa.add_argument("--gist-steps", type=int, default=120, help="Self-supervised WikiText-2 residual steps for NeuralTopicGistEncoder")
    pa.add_argument(
        "--gist-safetensors-mode",
        choices=("embedded", "unified", "standalone"),
        default="embedded",
        help="Where to integrate NeuralTopicGistEncoder SafeTensors (embedded in model.safetensors / index, unified noesis_halo.safetensors, or standalone)",
    )
    pa.add_argument("--gist-dtype", choices=("float32", "float16"), default="float32", help="Matrix storage dtype for NeuralTopicGistEncoder")

    # integrate-gist
    pg = sub.add_parser("integrate-gist", help="Train decontaminated NeuralTopicGistEncoder (WikiText-2) & integrate into an existing Noesis-Halo bundle SafeTensors")
    pg.add_argument("--model-dir", required=True, help="Existing `<model>-noesis-halo` directory to upgrade & integrate")
    pg.add_argument("--base-model", default=None, help="Optional base HF model ID/path override (defaults to bundle architecture metadata)")
    pg.add_argument("--gist-d-vec", type=int, default=256)
    pg.add_argument("--gist-d-mid", type=int, default=64)
    pg.add_argument("--gist-steps", type=int, default=120)
    pg.add_argument("--gist-safetensors-mode", choices=("embedded", "unified", "standalone"), default="embedded")
    pg.add_argument("--gist-dtype", choices=("float32", "float16"), default="float32")
    pg.add_argument("--upgrade-strict-o1", action="store_true", help="Also upgrade bundle metadata to strict_o1_pyramid_tbcr (W=1024, S=4, K=512)")
    pg.add_argument("--device", default="cuda:0")
    pg.add_argument("--dtype", default="bfloat16")
    pg.add_argument("--local-files-only", action="store_true", default=False)
    pg.add_argument("--trust-remote-code", action="store_true", default=False)

    # audit
    pu = sub.add_parser("audit", help="Run O(1) GPU VRAM & persistent state audit on a `<model-name>-noesis-halo` directory")
    pu.add_argument("--model-dir", default=None, help="Exported `<model-name>-noesis-halo` model directory")
    pu.add_argument("--model", default=None, help="Base HF model ID (if auditing without sidecar)")
    pu.add_argument("--oracle-only", action="store_true", help="Audit O(1) state oracle up to 1M tokens")
    pu.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384, 65536, 131072])
    pu.add_argument("--chunk-size", type=int, default=256)
    pu.add_argument("--device", default="cuda:0")
    pu.add_argument("--dtype", default="bfloat16")
    pu.add_argument("--output", default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        dtype = getattr(torch, args.dtype)
        model, tok = load_local_frozen_model(
            args.model,
            device=args.device,
            dtype=dtype,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
            config_only=args.config_only,
        )
        prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=not args.config_only)
        payload = prof.to_dict()
        payload["derived_noesis_halo_name"] = derive_noesis_halo_model_name(args.model)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args.output:
            prof.save_json(args.output)
        return 0

    if args.command == "auto":
        req = AutoRetrofitRequest(
            model_id=args.model,
            output_dir=args.output,
            models_root=args.models_dir,
            model_name=args.model_name,
            backbone_mode=args.backbone_mode,
            device=args.device,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
            budget_sec=args.budget_sec,
            max_ppl_regression=args.max_ppl_regression,
            explosion_ceiling=args.explosion_ceiling,
            seq_len=args.seq_len,
            train_sequences=args.train_sequences,
            val_sequences=args.val_sequences,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            d_side=args.d_side,
            enable_engram=not args.no_engram,
            run_vram_audit=not args.skip_vram_audit,
            mode=args.mode,
            strict_o1_profile=args.o1_profile,
            recall_slots=args.recall_slots,
            skip_calibration=args.skip_calibration,
            enable_neural_gist=not args.no_neural_gist,
            gist_d_vec=args.gist_d_vec,
            gist_d_mid=args.gist_d_mid,
            gist_train_steps=args.gist_steps,
            gist_safetensors_mode=args.gist_safetensors_mode,
            gist_save_dtype=args.gist_dtype,
        )
        res = auto_retrofit(req)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "integrate-gist":
        root = Path(args.model_dir)
        arch_path = root / "noesis_halo_architecture.json"
        prof = ArchitectureProfile.load_json(arch_path) if arch_path.is_file() else None
        base_id = args.base_model or (prof.model_id if prof is not None else str(root))
        dtype = getattr(torch, args.dtype)
        model, tok = load_local_frozen_model(
            base_id,
            device=args.device,
            dtype=dtype,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
        )
        if prof is None:
            prof = discover_architecture(model, tok, model_id=base_id, run_dry_forward=True)
        gt_cfg = TopicGistTrainConfig(
            d_gist=args.gist_d_vec,
            d_mid=args.gist_d_mid,
            steps=args.gist_steps,
            save_dtype=args.gist_dtype,
        )
        gist_enc, train_meta = train_neural_topic_gist(model, tok, prof, cfg=gt_cfg)
        o1_cfg = (
            StrictO1PyramidConfig(
                window_size=int(prof.safe_window),
                sink_size=int(prof.safe_sink),
                recall_slots=512,
                max_chunk_len=128,
                rephase_recall_beyond=None if (prof.position_mode == "nope" or not prof.full_attention_indices) else 16384,
            )
            if args.upgrade_strict_o1
            else None
        )
        rep = integrate_gist_into_bundle(
            root,
            gist_enc,
            mode=args.gist_safetensors_mode,
            dtype=getattr(torch, args.gist_dtype),
            strict_o1_config=o1_cfg,
            gist_train_meta=train_meta,
            verify_backbone_0bit=True,
        )
        print(json.dumps({"integration": rep, "train_meta": train_meta}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "audit":
        if args.oracle_only:
            res = audit_o1_state_oracle(lengths=tuple(args.lengths), chunk_size=args.chunk_size, device=args.device)
        else:
            dtype = getattr(torch, args.dtype)
            runtime = None
            if args.model_dir:
                model, _, prof, runtime = load_noesis_halo_model(args.model_dir, device=args.device, dtype=dtype)
            else:
                if not args.model:
                    raise SystemExit("Provide --model-dir, --model, or --oracle-only")
                model, tok = load_local_frozen_model(args.model, device=args.device, dtype=dtype, local_files_only=False)
                prof = discover_architecture(model, tok, model_id=args.model, run_dry_forward=True)
            res = audit_real_model_streaming_vram(
                model, prof, runtime=runtime, lengths=tuple(args.lengths), chunk_size=args.chunk_size
            )
            if runtime is not None:
                runtime.detach()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if args.output:
            Path(args.output).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
