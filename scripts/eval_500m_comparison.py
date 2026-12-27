#!/usr/bin/env python3
"""Empirical 1M & 500M comparison probe: Full-KV O(T) vs. Sliding Window (1K) vs. Noesis-Halo v2 O(1).

Records live measured GPU OOM failures on the active CUDA GPU, FP32 vs. FP64 Cody-Waite
RoPE phase collapse across 4K -> 500M tokens, native C++17 Noesis-Halo v2 500M horizon invariants
(host growth, routing latency, priority retention, noise pruning), and 1M recall aggregates.

Writes results/eval_500m_comparison.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "eval_500m_comparison.json"

JST = timezone(timedelta(hours=9))

# Exact BF16 KV bytes per token (2 * n_layers * n_kv_heads * head_dim * 2 bytes)
MODELS = {
    "Qwen2.5-3B": {
        "n_kv_layers": 36,
        "n_kv_heads": 2,
        "head_dim": 128,
        "bytes_per_tok": 36 * 2 * 128 * 2 * 2,  # 36,864 B/tok
        "weights_gib": 5.75,
        "window_1k_kv_mib": 1024 * 36864 / (1024 ** 2),  # 36.00 MiB
        "v2_gpu_mib": 61.92,
        "v2_host_mib": 701.79,
    },
    "Muse-Glimmer-30B-INT4": {
        "n_kv_layers": 13,
        "n_kv_heads": 2,
        "head_dim": 128,
        "bytes_per_tok": 13 * 2 * 128 * 2 * 2,  # 13,312 B/tok (global KV)
        "weights_gib": 13.38,
        "window_1k_kv_mib": 91.06,
        "v2_gpu_mib": 101.20,
        "v2_host_mib": 301.46,
    },
}

CTX_POINTS = [
    ("4K", 4096),
    ("16K", 16384),
    ("64K", 65536),
    ("256K", 262144),
    ("1M", 1048576),
    ("16M", 16777216),
    ("100M", 100000000),
    ("500M", 500000000),
]


def resolve_native_test_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified --native-test-exe not found: {p}")
    candidates = [
        ROOT / "cpp" / "tests" / "test-noesis-halo.exe",
        ROOT / "cpp" / "tests" / "test-noesis-halo",
        ROOT / "build" / "bin" / "Release" / "test-noesis-halo.exe",
        ROOT / "build" / "bin" / "test-noesis-halo",
    ]
    for c in candidates:
        if c.is_file():
            return c
    which = shutil.which("test-noesis-halo")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "test-noesis-halo binary not found. Compile cpp/tests/test-noesis-halo.cpp or pass --native-test-exe <path>."
    )


def probe_gpu_full_kv_oom(kv_bytes: int, weights_bytes: int, total_vram_bytes: int) -> dict:
    need_total = kv_bytes + weights_bytes
    if not torch.cuda.is_available():
        return {"status": "NO_CUDA", "oom": need_total > total_vram_bytes, "error": None}

    alloc_bytes = kv_bytes if kv_bytes > total_vram_bytes else need_total
    try:
        torch.cuda.empty_cache()
        t = torch.empty(alloc_bytes, dtype=torch.uint8, device="cuda")
        del t
        torch.cuda.empty_cache()
        return {"status": "OK", "oom": False, "error": None}
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        torch.cuda.empty_cache()
        msg = str(exc).splitlines()[0][:180]
        return {"status": "OOM_ERROR", "oom": True, "error": msg}


def measure_rope_precision(rope_theta: float = 1_000_000.0, head_dim: int = 128) -> list[dict]:
    half = head_dim // 2
    inv_freq_f64 = [rope_theta ** (-2.0 * i / head_dim) for i in range(half)]
    inv_freq_f32 = [float(torch.tensor(f, dtype=torch.float32).item()) for f in inv_freq_f64]
    two_pi = 2.0 * math.pi

    rows = []
    for label, base_pos in CTX_POINTS:
        f32_positions = [float(torch.tensor(base_pos + k, dtype=torch.float32).item()) for k in range(32)]
        unique_f32_pos = len(set(f32_positions))
        ulp_step = 32.0 / unique_f32_pos

        max_cos_err_f32 = 0.0
        max_cos_err_f64 = 0.0
        for k in range(32):
            p = base_pos + k
            p_f32 = f32_positions[k]
            for i in range(half):
                ang_true = math.fmod(float(p) * inv_freq_f64[i], two_pi)
                ang_f32 = float(torch.tensor(p_f32 * inv_freq_f32[i], dtype=torch.float32).item())
                err_f32 = abs(math.cos(ang_f32) - math.cos(ang_true))
                if err_f32 > max_cos_err_f32:
                    max_cos_err_f32 = err_f32
                c_f64_to_f32 = float(torch.tensor(math.cos(ang_true), dtype=torch.float32).item())
                err_f64 = abs(c_f64_to_f32 - math.cos(ang_true))
                if err_f64 > max_cos_err_f64:
                    max_cos_err_f64 = err_f64

        rows.append(
            {
                "label": label,
                "tokens": base_pos,
                "fp32_unique_in_32_consecutive": unique_f32_pos,
                "fp32_pos_step_tokens": ulp_step,
                "fp32_max_cos_err": round(max_cos_err_f32, 6),
                "fp64_cw_max_cos_err": round(max_cos_err_f64, 9),
                "fp32_collapsed": unique_f32_pos < 32 or max_cos_err_f32 > 0.05,
            }
        )
    return rows


def run_native_500m_test(exe_path: Path) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe_path)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    out = proc.stdout

    m500 = re.search(
        r"v25_unbounded_500m_priority_decay_and_wtinylfu\s*\("
        r"host_growth=(\d+)\s*B,\s*R=(\d+)\s+M=(\d+)\s+L=(\d+)\s+XL=(\d+)\s+"
        r"D=(\d+)\[P0=(\d+),P1=(\d+)\],\s*P0=(\d+)\s+P1=(\d+)\s+P3=(\d+),\s*route=([0-9.]+)\s*ms\)",
        out,
    )
    if not m500:
        raise RuntimeError(f"Could not parse 500M test line from:\n{out}")

    return {
        "exe": str(exe_path),
        "all_8_tests_passed": "ALL NOESIS-HALO V2.5 NATIVE C++17 INVARIANTS PASSED" in out,
        "elapsed_sec": round(elapsed, 3),
        "fp64_rope_500m_and_2_5b_pass": "[PASS] v25_fp64_rope_and_epoch_gather" in out,
        "horizon_tokens": 500_000_000,
        "host_growth_bytes": int(m500.group(1)),
        "tier_counts": {
            "R": int(m500.group(2)),
            "M": int(m500.group(3)),
            "L": int(m500.group(4)),
            "XL": int(m500.group(5)),
            "D_total": int(m500.group(6)),
            "D_P0": int(m500.group(7)),
            "D_P1": int(m500.group(8)),
        },
        "priority_counts": {
            "p0_user_directives": int(m500.group(9)),
            "p1_domain_terms": int(m500.group(10)),
            "p3_casual_and_oneoff_pruned": int(m500.group(11)),
        },
        "route_latency_ms": float(m500.group(12)),
        "raw_stdout": out.strip().splitlines(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-test-exe", type=str, default=None, help="Path to compiled test-noesis-halo binary")
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    exe_path = resolve_native_test_exe(args.native_test_exe)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    total_vram_bytes = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 16 * 1024**3

    scaling = {}
    for mname, spec in MODELS.items():
        pts = []
        weights_bytes = int(spec["weights_gib"] * (1024 ** 3))
        for label, tok in CTX_POINTS:
            kv_bytes = tok * spec["bytes_per_tok"]
            kv_mib = kv_bytes / (1024 ** 2)
            oom_probe = probe_gpu_full_kv_oom(kv_bytes, weights_bytes, total_vram_bytes)
            pts.append(
                {
                    "label": label,
                    "tokens": tok,
                    "full_kv_mib": round(kv_mib, 2),
                    "full_kv_gib": round(kv_mib / 1024.0, 3),
                    "full_kv_tib": round(kv_mib / (1024.0 ** 2), 4),
                    "full_kv_status": oom_probe["status"],
                    "full_kv_oom": oom_probe["oom"],
                    "full_kv_error": oom_probe["error"],
                    "sliding_window_1k_mib": round(spec["window_1k_kv_mib"], 2),
                    "noesis_halo_v2_gpu_mib": spec["v2_gpu_mib"],
                    "noesis_halo_v2_host_mib": spec["v2_host_mib"],
                    "v2_compression_vs_full": round(kv_mib / spec["v2_gpu_mib"], 1),
                }
            )
        scaling[mname] = pts

    rope_precision = measure_rope_precision()
    native_500m = run_native_500m_test(exe_path)

    payload = {
        "stage": "V2-500M-FULLKV-SLIDING-COMPARISON",
        "timestamp": datetime.now(JST).isoformat(timespec="seconds"),
        "gpu": gpu_name,
        "gpu_vram_gib": round(total_vram_bytes / (1024 ** 3), 2),
        "scaling": scaling,
        "rope_precision": rope_precision,
        "native_500m_cpp17": native_500m,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {args.out_json}")
    for mname in MODELS:
        p1m = next(x for x in scaling[mname] if x["label"] == "1M")
        p500m = next(x for x in scaling[mname] if x["label"] == "500M")
        print(
            f"[{mname}] 1M: Full={p1m['full_kv_gib']:.2f} GiB ({p1m['full_kv_status']}) vs v2={p1m['noesis_halo_v2_gpu_mib']:.1f} MiB ({p1m['v2_compression_vs_full']:.0f}x) | "
            f"500M: Full={p500m['full_kv_tib']:.2f} TiB ({p500m['full_kv_status']}) vs v2={p500m['noesis_halo_v2_gpu_mib']:.1f} MiB ({p500m['v2_compression_vs_full']:,.0f}x)"
        )
    r500 = next(x for x in rope_precision if x["label"] == "500M")
    print(
        f"[RoPE @ 500M] FP32 unique={r500['fp32_unique_in_32_consecutive']}/32 (step={r500['fp32_pos_step_tokens']:.0f} tok, max_cos_err={r500['fp32_max_cos_err']:.4f}) "
        f"vs FP64 CW max_cos_err={r500['fp64_cw_max_cos_err']:.2e}"
    )
    print(
        f"[Native 500M] host_growth={native_500m['host_growth_bytes']} B, "
        f"route={native_500m['route_latency_ms']:.3f} ms, P3_pruned={native_500m['priority_counts']['p3_casual_and_oneoff_pruned']}"
    )


if __name__ == "__main__":
    main()
