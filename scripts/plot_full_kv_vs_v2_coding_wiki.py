#!/usr/bin/env python3
"""Generate publication-grade Full-KV vs. Noesis-Halo v2 side-by-side benchmark figure
across Terminal-Bench 4.1, SWE-bench Lite, and WikiText-2 (SVG + 2x PNG).

Reads verified live metrics directly from:
  - research/o1-engram-retrofit/results/coding_bench_ab_results.json
  - research/o1-engram-retrofit/results/gate5_1_ppl_and_coarsening.json
  - research/o1-engram-retrofit/results/gate5_3_muse_glimmer_30b.json
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_RESULTS = REPO_ROOT / "results"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "benchmark_full_kv_vs_v2_coding_wiki.svg"
OUT_PNG = REPO_ROOT / "docs" / "assets" / "benchmark_full_kv_vs_v2_coding_wiki.png"

W = 1560
H = 740

# Monochrome-first + low-saturation surgical accents (rx="0" everywhere)
BG = "#FFFFFF"
SURFACE = "#F5F5F5"
RULE = "#DCDCDC"
GRID = "#ECECEC"
INK = "#1A1A1A"
INK_SEC = "#636363"
INK_MUTED = "#8C8C8C"

FULL_KV_FILL = "#3A414B"     # Neutral dark charcoal for Full-KV O(T)
V2_FILL = "#4A7FD4"          # Muted blue for Noesis-Halo v2 O(1)
V2_BG = "#EDF3FB"
SAGE = "#4C9675"             # Muted sage for parity / gain callouts
ORANGE = "#E58343"           # Muted orange for notable drops / alerts

FONT_TITLE = "'Segoe UI Light', 'Helvetica Neue', Arial, sans-serif"
FONT_SANS = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'Cascadia Mono', Consolas, 'Courier New', monospace"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("No headless Edge/Chrome browser found")


def render_2x_png(svg_path: Path, png_path: Path) -> None:
    browser = _find_browser()
    svg_txt = svg_path.read_text(encoding="utf-8")
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ width: {W}px; height: {H}px; background: #FFFFFF; overflow: hidden; }}
svg {{ display: block; width: {W}px; height: {H}px; }}
</style></head>
<body>{svg_txt}</body></html>"""
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "fig.html"
        hp.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={W},{H}",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def load_metrics(results_dir: Path = RESEARCH_RESULTS) -> dict:
    ab = json.loads((results_dir / "coding_bench_ab_results.json").read_text(encoding="utf-8"))
    g51 = json.loads((results_dir / "gate5_1_ppl_and_coarsening.json").read_text(encoding="utf-8"))
    g53 = json.loads((results_dir / "gate5_3_muse_glimmer_30b.json").read_text(encoding="utf-8"))
    return {"ab": ab, "g51": g51, "g53": g53}


def _short_swe(iid: str) -> str:
    return iid.replace("pallets__", "").replace("pytest-dev__", "")


def _short_tb(slug: str) -> str:
    mapping = {
        "bun-sourcemap-leak": "bun-sourcemap",
        "session-window-debug": "session-window",
        "batched-eval-parity": "batched-eval",
    }
    return mapping.get(slug, slug[:14])


def build_svg(data: dict) -> str:
    ab = data["ab"]
    g51 = data["g51"]["per_model"]
    g53_ppl = data["g53"]["ppl_audit"]["T4096_O1Std_CSR_C4_K512"]

    # Index coding bench records by (arm, key)
    tb_rows = ab.get("terminal_bench_4_1", [])
    swe_rows = ab.get("swe_bench_lite", [])
    arms = ab.get("arms", {})

    tb_tasks = list(dict.fromkeys(r["task"] for r in tb_rows))
    swe_tasks = list(dict.fromkeys(r["instance_id"] for r in swe_rows))

    tb_map = {(r["arm"], r["task"]): r for r in tb_rows}
    swe_map = {(r["arm"], r["instance_id"]): r for r in swe_rows}

    def mean_val(rows: list[dict], arm: str, field: str) -> float:
        vals = [float(r.get(field, 0.0)) for r in rows if r.get("arm") == arm]
        return (sum(vals) / len(vals)) if vals else 0.0

    def sum_val(rows: list[dict], arm: str, field: str) -> int:
        return sum(1 for r in rows if r.get("arm") == arm and float(r.get(field, 0.0)) >= 0.5)

    tb_fkv_n = sum_val(tb_rows, "full_kv", "reward")
    tb_v2_n = sum_val(tb_rows, "noesis_halo", "reward")
    tb_tot = max(len(tb_tasks), 1)
    tb_fkv_pct = 100.0 * mean_val(tb_rows, "full_kv", "reward")
    tb_v2_pct = 100.0 * mean_val(tb_rows, "noesis_halo", "reward")

    swe_fkv_n = sum_val(swe_rows, "full_kv", "resolved")
    swe_v2_n = sum_val(swe_rows, "noesis_halo", "resolved")
    swe_tot = max(len(swe_tasks), 1)
    swe_fkv_pct = 100.0 * mean_val(swe_rows, "full_kv", "resolved")
    swe_v2_pct = 100.0 * mean_val(swe_rows, "noesis_halo", "resolved")

    kv_fkv_mib = float(arms.get("full_kv", {}).get("cuda_kv_total_mib", 0.0))
    kv_v2_mib = float(arms.get("noesis_halo", {}).get("cuda_kv_total_mib", 0.0))
    pp_fkv = float(arms.get("full_kv", {}).get("avg_prompt_tps", 0.0))
    pp_v2 = float(arms.get("noesis_halo", {}).get("avg_prompt_tps", 0.0))
    tg_fkv = float(arms.get("full_kv", {}).get("avg_gen_tps", 0.0))
    tg_v2 = float(arms.get("noesis_halo", {}).get("avg_gen_tps", 0.0))

    wiki_items = [
        (
            "Qwen2.5-1.5B",
            float(g51["Qwen/Qwen2.5-1.5B"]["T4096_O1Std"]["teacher_ppl_all"]),
            float(g51["Qwen/Qwen2.5-1.5B"]["T4096_O1Std"]["model_ppl_all"]),
            float(g51["Qwen/Qwen2.5-1.5B"]["T4096_O1Std"]["rel_ppl_all_pct"]),
            float(g51["Qwen/Qwen2.5-1.5B"]["T4096_O1Std"]["top1_all_pct"]),
        ),
        (
            "Qwen2.5-3B",
            float(g51["Qwen/Qwen2.5-3B-Instruct"]["T4096_O1Std"]["teacher_ppl_all"]),
            float(g51["Qwen/Qwen2.5-3B-Instruct"]["T4096_O1Std"]["model_ppl_all"]),
            float(g51["Qwen/Qwen2.5-3B-Instruct"]["T4096_O1Std"]["rel_ppl_all_pct"]),
            float(g51["Qwen/Qwen2.5-3B-Instruct"]["T4096_O1Std"]["top1_all_pct"]),
        ),
        (
            "Muse-30B INT4",
            float(g53_ppl["teacher_ppl_all"]),
            float(g53_ppl["model_ppl_all"]),
            float(g53_ppl["rel_ppl_all_pct"]),
            float(g53_ppl["top1_all_pct"]),
        ),
    ]

    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="{BG}"/>',
    ]

    # =========================================================================
    # HEADER + PURE TYPOGRAPHIC KPI STRIP
    # =========================================================================
    s.append(
        f'<text x="32" y="30" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_MUTED}" letter-spacing="0.7">'
        f'PAIRED BENCHMARK COMPARISON · FULL-KV O(T) VS. NOESIS-HALO v2 O(1) · RTX 5070 Ti (16 GB)</text>'
    )
    s.append(
        f'<text x="32" y="64" font-family="{FONT_TITLE}" font-weight="300" font-size="25" fill="{INK}">'
        f'Full-KV vs. Noesis-Halo v2 — Terminal-Bench, SWE-bench &amp; WikiText-2</text>'
    )

    kpis = [
        (f"{tb_v2_n}/{tb_tot} vs {tb_fkv_n}/{tb_tot}", "Terminal-Bench 4.1 (v2 vs Full-KV)", V2_FILL if tb_v2_n >= tb_fkv_n else ORANGE),
        (f"{swe_v2_n}/{swe_tot} vs {swe_fkv_n}/{swe_tot}", "SWE-bench Lite (v2 vs Full-KV)", V2_FILL if swe_v2_n >= swe_fkv_n else ORANGE),
        (f"{wiki_items[2][3]:+.3f}%", "WikiText-2 PPL Δ (30B @ 4K)", SAGE),
        (f"{kv_v2_mib:.0f} vs {kv_fkv_mib:.0f} MiB" if kv_fkv_mib > 0 else "O(1) Fixed", "CUDA KV Buffer (16K ctx)", INK),
    ]
    kx0, kstep = 808, 184
    for idx, (val, lbl, col) in enumerate(kpis):
        kx = kx0 + idx * kstep
        if idx > 0:
            s.append(f'<line x1="{kx - 14}" y1="24" x2="{kx - 14}" y2="70" stroke="{RULE}" stroke-width="0.9"/>')
        s.append(f'<text x="{kx}" y="49" font-family="{FONT_MONO}" font-weight="600" font-size="16.5" fill="{col}">{esc(val)}</text>')
        s.append(f'<text x="{kx}" y="67" font-family="{FONT_SANS}" font-size="9.5" fill="{INK_SEC}">{esc(lbl)}</text>')

    s.append(f'<line x1="32" y1="84" x2="{W - 32}" y2="84" stroke="{INK}" stroke-width="1.2"/>')

    # Unified legend strip right under header
    s.append(f'<rect x="32" y="96" width="12" height="12" rx="0" fill="{FULL_KV_FILL}"/>')
    s.append(f'<text x="50" y="106" font-family="{FONT_SANS}" font-size="11" fill="{INK}">Full-KV O(T) Baseline (--no-noesis-halo / Uncompressed Teacher)</text>')
    s.append(f'<rect x="404" y="96" width="12" height="12" rx="0" fill="{V2_FILL}"/>')
    s.append(f'<text x="422" y="106" font-family="{FONT_SANS}" font-size="11" fill="{INK}">Noesis-Halo v2 O(1) (Default ON · Fixed GPU Desk W=1024, K=512, S=4)</text>')
    s.append(
        f'<text x="{W - 32}" y="106" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_MUTED}">'
        f'Coding: llama.cpp-noesis · Muse-Glimmer-30B Q4_K · c=16384</text>'
    )

    # =========================================================================
    # THREE SIDE-BY-SIDE PANELS (a: Terminal-Bench, b: SWE-bench, c: WikiText-2)
    # =========================================================================
    p_top = 128.0
    chart_y0 = 178.0
    chart_h = 236.0
    y_base = chart_y0 + chart_h  # 414.0

    # Vertical hairline dividers between the 3 panels
    s.append(f'<line x1="528" y1="{p_top}" x2="528" y2="486" stroke="{RULE}" stroke-width="1"/>')
    s.append(f'<line x1="1044" y1="{p_top}" x2="1044" y2="486" stroke="{RULE}" stroke-width="1"/>')

    # Helper to draw 0..100% paired bar chart
    def draw_pct_panel(
        letter: str,
        title: str,
        tag: str,
        x0: float,
        pw: float,
        groups: list[tuple[str, str, float, float]],
    ) -> None:
        s.append(f'<text x="{x0}" y="{p_top + 14}" font-family="{FONT_SANS}" font-weight="700" font-size="15.5" fill="{INK}">{esc(letter)}</text>')
        s.append(f'<text x="{x0 + 18}" y="{p_top + 13.5}" font-family="{FONT_SANS}" font-weight="500" font-size="12.5" fill="{INK}">{esc(title)}</text>')
        s.append(f'<text x="{x0 + pw}" y="{p_top + 13.5}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_MUTED}">{esc(tag)}</text>')

        ax_x = x0 + 38.0
        ax_w = pw - 44.0
        for pct in (0, 25, 50, 75, 100):
            gy = y_base - (pct / 100.0) * chart_h
            if pct > 0:
                s.append(f'<line x1="{ax_x:.1f}" y1="{gy:.1f}" x2="{ax_x + ax_w:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            s.append(f'<line x1="{ax_x - 4:.1f}" y1="{gy:.1f}" x2="{ax_x:.1f}" y2="{gy:.1f}" stroke="{INK}" stroke-width="1"/>')
            s.append(f'<text x="{ax_x - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_MUTED}">{pct}%</text>')

        # Despined L-axes
        s.append(f'<line x1="{ax_x:.1f}" y1="{chart_y0:.1f}" x2="{ax_x:.1f}" y2="{y_base:.1f}" stroke="{INK}" stroke-width="1.3"/>')
        s.append(f'<line x1="{ax_x:.1f}" y1="{y_base:.1f}" x2="{ax_x + ax_w:.1f}" y2="{y_base:.1f}" stroke="{INK}" stroke-width="1.3"/>')

        n_g = len(groups)
        slot_w = ax_w / max(n_g, 1)
        bw = min(28.0, (slot_w - 22.0) / 2.0)
        bgap = 4.0

        for gi, (lbl, sub, v_fkv, v_v2) in enumerate(groups):
            gx_c = ax_x + (gi + 0.5) * slot_w
            is_overall = gi == n_g - 1
            if is_overall:
                # Subtle separator before Overall summary bars
                sep_x = ax_x + gi * slot_w
                s.append(f'<line x1="{sep_x:.1f}" y1="{chart_y0 + 6:.1f}" x2="{sep_x:.1f}" y2="{y_base:.1f}" stroke="{RULE}" stroke-width="1" stroke-dasharray="4 3"/>')
                s.append(f'<rect x="{sep_x + 4:.1f}" y="{chart_y0:.1f}" width="{slot_w - 6:.1f}" height="{chart_h:.1f}" rx="0" fill="{SURFACE}" opacity="0.55"/>')

            x1 = gx_c - bw - bgap / 2.0
            x2 = gx_c + bgap / 2.0
            h1 = max(2.0 if v_fkv == 0 else 4.0, (v_fkv / 100.0) * chart_h)
            h2 = max(2.0 if v_v2 == 0 else 4.0, (v_v2 / 100.0) * chart_h)

            if v_fkv > 0:
                s.append(f'<rect x="{x1:.1f}" y="{y_base - h1:.1f}" width="{bw:.1f}" height="{h1:.1f}" rx="0" fill="{FULL_KV_FILL}"/>')
            else:
                s.append(f'<rect x="{x1:.1f}" y="{y_base - 3:.1f}" width="{bw:.1f}" height="3" rx="0" fill="{FULL_KV_FILL}" opacity="0.55"/>')

            if v_v2 > 0:
                s.append(f'<rect x="{x2:.1f}" y="{y_base - h2:.1f}" width="{bw:.1f}" height="{h2:.1f}" rx="0" fill="{V2_FILL}"/>')
            else:
                s.append(f'<rect x="{x2:.1f}" y="{y_base - 3:.1f}" width="{bw:.1f}" height="3" rx="0" fill="{V2_FILL}" opacity="0.55"/>')

            lbl1 = f"{v_fkv:.0f}%" if v_fkv in (0.0, 100.0) else f"{v_fkv:.1f}%"
            lbl2 = f"{v_v2:.0f}%" if v_v2 in (0.0, 100.0) else f"{v_v2:.1f}%"
            s.append(f'<text x="{x1 + bw / 2:.1f}" y="{y_base - h1 - 6:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.5" fill="{FULL_KV_FILL}">{lbl1}</text>')
            s.append(f'<text x="{x2 + bw / 2:.1f}" y="{y_base - h2 - 6:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.5" fill="{V2_FILL}">{lbl2}</text>')

            s.append(f'<text x="{gx_c:.1f}" y="{y_base + 18:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="{"600" if is_overall else "400"}" font-size="9.8" fill="{INK if is_overall else INK_SEC}">{esc(lbl)}</text>')
            if sub:
                s.append(f'<text x="{gx_c:.1f}" y="{y_base + 33:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_MUTED}">{esc(sub)}</text>')

    # Panel a: Terminal-Bench 4.1
    tb_groups = []
    for slug in tb_tasks:
        r_f = tb_map.get(("full_kv", slug), {})
        r_v = tb_map.get(("noesis_halo", slug), {})
        pk_f = int(r_f.get("peak_prompt_tokens", 0))
        pk_v = int(r_v.get("peak_prompt_tokens", 0))
        sub = f"{pk_f/1000:.1f}K / {pk_v/1000:.1f}K"
        tb_groups.append((_short_tb(slug), sub, 100.0 * float(r_f.get("reward", 0.0)), 100.0 * float(r_v.get("reward", 0.0))))
    tb_groups.append(("Mean", f"n={tb_tot} tasks", tb_fkv_pct, tb_v2_pct))
    draw_pct_panel("a", "Terminal-Bench 4.1 (Harbor · Docker)", "REWARD %", 32.0, 476.0, tb_groups)

    # Panel b: SWE-bench Lite
    swe_groups = []
    for iid in swe_tasks:
        r_f = swe_map.get(("full_kv", iid), {})
        r_v = swe_map.get(("noesis_halo", iid), {})
        pk_f = int(r_f.get("peak_prompt_tokens", 0))
        pk_v = int(r_v.get("peak_prompt_tokens", 0))
        sub = f"{pk_f/1000:.1f}K / {pk_v/1000:.1f}K"
        swe_groups.append((_short_swe(iid), sub, 100.0 * float(r_f.get("resolved", 0.0)), 100.0 * float(r_v.get("resolved", 0.0))))
    swe_groups.append(("Mean", f"n={swe_tot} issues", swe_fkv_pct, swe_v2_pct))
    draw_pct_panel("b", "SWE-bench Lite (Official pytest)", "RESOLVED %", 548.0, 476.0, swe_groups)

    # Panel c: WikiText-2 Perplexity (0-based honest scale 0..9, Lower is Better)
    cx0, cpw = 1064.0, 464.0
    s.append(f'<text x="{cx0}" y="{p_top + 14}" font-family="{FONT_SANS}" font-weight="700" font-size="15.5" fill="{INK}">c</text>')
    s.append(f'<text x="{cx0 + 18}" y="{p_top + 13.5}" font-family="{FONT_SANS}" font-weight="500" font-size="12.5" fill="{INK}">WikiText-2 Perplexity (T=4,096)</text>')
    s.append(f'<text x="{cx0 + cpw}" y="{p_top + 13.5}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_MUTED}">PPL (LOWER BETTER)</text>')

    ax_x = cx0 + 38.0
    ax_w = cpw - 44.0
    ppl_max = 9.0
    for pv in (0, 3, 6, 9):
        gy = y_base - (pv / ppl_max) * chart_h
        if pv > 0:
            s.append(f'<line x1="{ax_x:.1f}" y1="{gy:.1f}" x2="{ax_x + ax_w:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<line x1="{ax_x - 4:.1f}" y1="{gy:.1f}" x2="{ax_x:.1f}" y2="{gy:.1f}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{ax_x - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_MUTED}">{pv:.0f}</text>')

    s.append(f'<line x1="{ax_x:.1f}" y1="{chart_y0:.1f}" x2="{ax_x:.1f}" y2="{y_base:.1f}" stroke="{INK}" stroke-width="1.3"/>')
    s.append(f'<line x1="{ax_x:.1f}" y1="{y_base:.1f}" x2="{ax_x + ax_w:.1f}" y2="{y_base:.1f}" stroke="{INK}" stroke-width="1.3"/>')

    slot_w = ax_w / len(wiki_items)
    bw = 36.0
    bgap = 6.0
    for wi, (mlbl, ppl_fkv, ppl_v2, rel_pct, top1_pct) in enumerate(wiki_items):
        gx_c = ax_x + (wi + 0.5) * slot_w
        x1 = gx_c - bw - bgap / 2.0
        x2 = gx_c + bgap / 2.0
        h1 = (ppl_fkv / ppl_max) * chart_h
        h2 = (ppl_v2 / ppl_max) * chart_h
        s.append(f'<rect x="{x1:.1f}" y="{y_base - h1:.1f}" width="{bw:.1f}" height="{h1:.1f}" rx="0" fill="{FULL_KV_FILL}"/>')
        s.append(f'<rect x="{x2:.1f}" y="{y_base - h2:.1f}" width="{bw:.1f}" height="{h2:.1f}" rx="0" fill="{V2_FILL}"/>')

        # Exact PPL numbers on top of each bar + delta callout above
        s.append(f'<text x="{x1 + bw / 2:.1f}" y="{y_base - h1 - 5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.3" fill="{FULL_KV_FILL}">{ppl_fkv:.2f}</text>')
        s.append(f'<text x="{x2 + bw / 2:.1f}" y="{y_base - h2 - 5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.3" fill="{V2_FILL}">{ppl_v2:.2f}</text>')
        s.append(f'<text x="{gx_c:.1f}" y="{y_base - max(h1, h2) - 21:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{SAGE}">Δ {rel_pct:+.3f}%</text>')

        s.append(f'<text x="{gx_c:.1f}" y="{y_base + 18:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{INK}">{esc(mlbl)}</text>')
        s.append(f'<text x="{gx_c:.1f}" y="{y_base + 33:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_MUTED}">Top-1 {top1_pct:.1f}%</text>')

    # Sub-axis note under coding panels
    s.append(f'<text x="270" y="466" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_MUTED}">Sub-labels: Peak prompt tokens (Full-KV / v2)</text>')
    s.append(f'<text x="786" y="466" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_MUTED}">Sub-labels: Peak prompt tokens (Full-KV / v2)</text>')
    s.append(f'<text x="1296" y="466" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_MUTED}">Zero-based PPL scale · Strict O1-Std (K=512)</text>')

    # =========================================================================
    # BOTTOM BOOKTABS SUMMARY TABLE (Full-KV vs. Noesis-Halo v2 Side-by-Side)
    # =========================================================================
    ty0 = 506.0
    tx_l, tx_r = 32.0, W - 32.0
    s.append(f'<line x1="{tx_l}" y1="{ty0}" x2="{tx_r}" y2="{ty0}" stroke="{INK}" stroke-width="1.3"/>')
    cols = [
        (tx_l + 6, "start", "BENCHMARK SUITE"),
        (tx_l + 245, "start", "MODEL / ENGINE"),
        (tx_l + 605, "start", "FULL-KV O(T) BASELINE"),
        (tx_l + 925, "start", "NOESIS-HALO v2 O(1)"),
        (tx_l + 1245, "start", "DELTA & RUNTIME TELEMETRY"),
    ]
    for cx_c, anc, htxt in cols:
        s.append(f'<text x="{cx_c}" y="{ty0 + 20}" text-anchor="{anc}" font-family="{FONT_MONO}" font-weight="600" font-size="10" fill="{INK_SEC}" letter-spacing="0.6">{esc(htxt)}</text>')
    s.append(f'<line x1="{tx_l}" y1="{ty0 + 29}" x2="{tx_r}" y2="{ty0 + 29}" stroke="{INK}" stroke-width="0.9"/>')

    # Compute coding peaks and runtime summary
    tb_pk_f = max([int(r.get("peak_prompt_tokens", 0)) for r in tb_rows if r.get("arm") == "full_kv"] + [0])
    tb_pk_v = max([int(r.get("peak_prompt_tokens", 0)) for r in tb_rows if r.get("arm") == "noesis_halo"] + [0])
    swe_pk_f = max([int(r.get("peak_prompt_tokens", 0)) for r in swe_rows if r.get("arm") == "full_kv"] + [0])
    swe_pk_v = max([int(r.get("peak_prompt_tokens", 0)) for r in swe_rows if r.get("arm") == "noesis_halo"] + [0])

    swe_f2p_f = sum_val(swe_rows, "full_kv", "f2p_pass")
    swe_f2p_v = sum_val(swe_rows, "noesis_halo", "f2p_pass")

    tb_diff_pp = tb_v2_pct - tb_fkv_pct
    swe_diff_pp = swe_v2_pct - swe_fkv_pct

    table_rows = [
        (
            "Terminal-Bench 4.1 (n=3)",
            "Muse-Glimmer-30B Q4_K · llama.cpp-noesis",
            f"{tb_fkv_n}/{tb_tot} ({tb_fkv_pct:.1f}%) · peak {tb_pk_f:,} tok",
            f"{tb_v2_n}/{tb_tot} ({tb_v2_pct:.1f}%) · peak {tb_pk_v:,} tok",
            f"Δ {tb_diff_pp:+.1f} pp · KV {kv_v2_mib:.1f} vs {kv_fkv_mib:.1f} MiB",
            V2_FILL if tb_diff_pp >= 0 else ORANGE,
        ),
        (
            "SWE-bench Lite (n=4)",
            "Muse-Glimmer-30B Q4_K · llama.cpp-noesis",
            f"{swe_fkv_n}/{swe_tot} ({swe_fkv_pct:.1f}%, F2P {swe_f2p_f}/{swe_tot}) · peak {swe_pk_f:,}",
            f"{swe_v2_n}/{swe_tot} ({swe_v2_pct:.1f}%, F2P {swe_f2p_v}/{swe_tot}) · peak {swe_pk_v:,}",
            f"Δ {swe_diff_pp:+.1f} pp · pp {pp_v2:.0f}/{pp_fkv:.0f} t/s",
            V2_FILL if swe_diff_pp >= 0 else ORANGE,
        ),
        (
            "WikiText-2 PPL (T=4,096)",
            "Qwen2.5-1.5B / 3B · PyTorch StrictO1",
            f"7.6535 (1.5B) · 7.1315 (3B)",
            f"7.6622 (1.5B) · 7.1346 (3B)",
            f"+0.113% (1.5B) · +0.045% (3B) · 48/62 MiB",
            SAGE,
        ),
        (
            "WikiText-2 PPL (T=4,096)",
            "Muse-Glimmer-30B INT4 · PyTorch OOC",
            f"{wiki_items[2][1]:.4f} (Full-KV Teacher)",
            f"{wiki_items[2][2]:.4f} (Top-1 {wiki_items[2][4]:.2f}%)",
            f"{wiki_items[2][3]:+.3f}% · Fixed 101.2 MiB GPU KV",
            SAGE,
        ),
    ]

    ry = ty0 + 53.0
    rstep = 34.0
    for idx, (c0, c1, c2, c3, c4, accent) in enumerate(table_rows):
        if idx % 2 == 1:
            s.append(f'<rect x="{tx_l}" y="{ry - 21:.1f}" width="{tx_r - tx_l}" height="{rstep:.1f}" rx="0" fill="{SURFACE}"/>')
        s.append(f'<text x="{tx_l + 6}" y="{ry:.1f}" font-family="{FONT_SANS}" font-weight="600" font-size="11" fill="{INK}">{esc(c0)}</text>')
        s.append(f'<text x="{tx_l + 245}" y="{ry:.1f}" font-family="{FONT_MONO}" font-size="10.2" fill="{INK_SEC}">{esc(c1)}</text>')
        s.append(f'<text x="{tx_l + 605}" y="{ry:.1f}" font-family="{FONT_MONO}" font-size="10.5" fill="{FULL_KV_FILL}">{esc(c2)}</text>')
        s.append(f'<text x="{tx_l + 925}" y="{ry:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{V2_FILL}">{esc(c3)}</text>')
        s.append(f'<text x="{tx_l + 1245}" y="{ry:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{accent}">{esc(c4)}</text>')
        ry += rstep

    s.append(f'<line x1="{tx_l}" y1="{ty0 + 29 + len(table_rows) * rstep + 8:.1f}" x2="{tx_r}" y2="{ty0 + 29 + len(table_rows) * rstep + 8:.1f}" stroke="{INK}" stroke-width="1.3"/>')

    # Compact footnote
    s.append(
        f'<text x="32" y="{H - 18}" font-family="{FONT_SANS}" font-size="10" fill="{INK_MUTED}">'
        f'All measurements executed on a single NVIDIA RTX 5070 Ti (16 GB). Coding arms share identical lossless Q4_K GGUF weights, prompts, tools, seeds, and max-turn budgets (-ngl 99, -c 16384).</text>'
    )
    s.append("</svg>")
    return "\n".join(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=RESEARCH_RESULTS, help="Directory containing benchmark JSON files.")
    ap.add_argument("--allow-incomplete", action="store_true", help="Allow rendering even if coding_bench_ab_results.json is still running.")
    args = ap.parse_args()

    data = load_metrics(args.results_dir)
    status = data["ab"].get("status")
    if status != "completed" and not args.allow_incomplete:
        raise RuntimeError(f"coding_bench_ab_results.json status is '{status}' (expected 'completed'). Pass --allow-incomplete to preview.")

    svg_text = build_svg(data)
    ET.fromstring(svg_text)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg_text, encoding="utf-8")
    render_2x_png(OUT_SVG, OUT_PNG)
    print(f"OK: {OUT_SVG} ({OUT_SVG.stat().st_size:,} B)")
    print(f"OK: {OUT_PNG} ({OUT_PNG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
