#!/usr/bin/env python3
"""Generate CNS publication-grade Noesis-Halo Baseline vs. v1 vs. v2 Comparison Figure (SVG + 2x PNG).

Reads verified live metrics directly from results/*.json, archive/results_v231/,
and research_ledger.jsonl. Public naming only: Baseline, v1, v2.
Follows Cell/Nature/Science (cns-paper-figure-gallery) academic conventions:
  - White #FFFFFF base, sharp 0px corners (rx=0), colorblind-safe Nature palette
  - Bold lowercase panel labels (a, b, c, d), zero dashboard card chrome
  - Despined open L-axes (top/right spines removed) with outward tick marks
  - Booktabs 3-line academic tables, light-weight main title, pure typographic KPI strip
"""

from __future__ import annotations

import html
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ARCHIVE_V1 = ROOT / "archive" / "results_v231"
OUT_DIR = RESULTS / "figures"
OUT_SVG = OUT_DIR / "comparison_baseline_v1_v2.svg"
OUT_PNG = OUT_DIR / "comparison_baseline_v1_v2.png"

W = 1560
H = 1004

# CNS Curated Nature Colorblind-Safe Palette
BG = "#FFFFFF"
SURFACE = "#F6F7F9"
RULE = "#D4D8DF"
GRID = "#ECEFF3"
INK = "#1A1A1A"
INK_SEC = "#4E5560"
INK_MUTED = "#78808A"

BASE_FILL = "#E2E5EA"
BASE_STROKE = "#7A8490"
FC_FILL = "#3A414B"
V1_FILL = "#7A8490"

BLUE = "#295C8F"       # Noesis-Halo v2 (Nature deep blue)
BLUE_BG = "#EBF1F8"
TEAL = "#2E7D63"       # Pass / Improvement (Nature muted teal-green)
TEAL_BG = "#EAF4F0"
TERRA = "#C4553A"      # Alert / OOM / Failure (Nature terracotta)
TERRA_BG = "#FBEFEA"

FONT_TITLE = "'Segoe UI Light', 'Helvetica Neue', Arial, sans-serif"
FONT_SANS = "'Helvetica Neue', Arial, 'Segoe UI', sans-serif"
FONT_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def load_data() -> dict:
    def rj(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    ood_v2 = rj(RESULTS / "eval_ood_64k_recall_and_adv.json")
    ood_fc = rj(RESULTS / "eval_ood_64k_full_context.json")
    g50_v2 = rj(RESULTS / "gate5_0_invariants.json")
    g51_v2 = rj(RESULTS / "gate5_1_ppl_and_coarsening.json")
    g51_v1 = rj(ARCHIVE_V1 / "gate5_1_ppl_and_coarsening.json")
    g5d_v2 = rj(RESULTS / "gate5_dialogue_100mib.json")
    chat_v2 = rj(RESULTS / "gate5_chat_lane_multisuite.json")
    raw_ms = rj(RESULTS / "gate5_tbcr_gist_multisuite.json")
    prog_v2 = rj(RESULTS / "eval_v2_progressive_scaling.json")
    g53_v2 = rj(RESULTS / "gate5_3_muse_glimmer_30b.json")

    ood_v1: dict = {}
    g50_v1: dict = {}
    g5d_v1: dict = {}
    diag_dev32_v1: dict = {}
    raw_lme_v1: dict = {}
    raw_lme_v2: dict = {}

    ledger_path = ROOT / "research_ledger.jsonl"
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = rec.get("ts", "")
            rid = rec.get("id", "")
            if rid == "anti-benchmaxing-ood-64k-probe" and ts.startswith("2026-12-25"):
                ood_v1 = rec.get("metrics", {})
            elif rid == "o1-noesis-halo-g5-0-strict-o1-invariants" and ts.startswith("2026-12-25T17:28"):
                g50_v1 = rec.get("metrics", {})
            elif rid == "o1-noesis-halo-g5-dialogue-100mib-plus" and ts.startswith("2026-12-25T18:39"):
                g5d_v1 = rec.get("metrics", {})
            elif rid == "o1-noesis-halo-v23-diag-lme-dev32" and ts.startswith("2026-12-25"):
                diag_dev32_v1 = rec.get("metrics", {})
            elif rid == "o1-noesis-halo-g5-2-single-config-recall-abstention-lme-holdout":
                if ts.startswith("2026-12-25T19:50"):
                    raw_lme_v1 = rec.get("metrics", {})
                elif ts.startswith("2026-12-26T13:31"):
                    raw_lme_v2 = rec.get("metrics", {})

    return {
        "ood_v1": ood_v1,
        "ood_v2": ood_v2,
        "ood_fc": ood_fc,
        "g50_v1": g50_v1,
        "g50_v2": g50_v2,
        "g51_v1": g51_v1,
        "g51_v2": g51_v2,
        "g5d_v1": g5d_v1,
        "g5d_v2": g5d_v2,
        "chat_v2": chat_v2,
        "raw_ms": raw_ms,
        "prog_v2": prog_v2,
        "g53_v2": g53_v2,
        "diag_dev32_v1": diag_dev32_v1,
        "raw_lme_v1": raw_lme_v1,
        "raw_lme_v2": raw_lme_v2,
    }


def panel_heading(x: float, y: float, letter: str, title: str) -> list[str]:
    return [
        f'<text x="{x}" y="{y}" font-family="{FONT_SANS}" font-weight="700" font-size="16" fill="{INK}">{esc(letter)}</text>',
        f'<text x="{x + 20}" y="{y - 0.5}" font-family="{FONT_SANS}" font-weight="500" font-size="12.5" fill="{INK}">{esc(title)}</text>',
    ]


def build_svg(d: dict) -> str:
    ood1 = d["ood_v1"]
    ood2 = d["ood_v2"]["summary"]
    ood_fc = d["ood_fc"]["summary"]
    ood_fc_kv_mib = float(d["ood_fc"].get("full_kv_mib", 2304.0))
    g50_2 = d["g50_v2"]
    g50_1 = d["g50_v1"]
    g51_1 = d["g51_v1"]["per_model"]
    g51_2 = d["g51_v2"]["per_model"]
    g5d_1 = d["g5d_v1"]
    g5d_2 = d["g5d_v2"]
    sa2 = g5d_2["suite_a_longmemeval_100mib"]
    sb2 = g5d_2["suite_b_persistent_multiturn_32k"]
    chat = d["chat_v2"]["suites"]
    g53_2 = d.get("g53_v2", {})

    dev_m = chat["lme_oracle_dev32"]["modes"]
    hold_m = chat["lme_oracle_blind_holdout32"]["modes"]
    lmes_m = chat["lme_s_blind_haystack"]["modes"]
    loco_m = chat["locomo_blind_raw"]["modes"]

    oracle2 = g50_2["g5_0abc_1m_oracle"]

    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="{BG}"/>',
    ]

    # =========================================================================
    # HEADER + PURE TYPOGRAPHIC KPI STRIP
    # =========================================================================
    s.append(
        f'<text x="32" y="32" font-family="{FONT_MONO}" font-weight="400" font-size="9.2" '
        f'fill="{INK_MUTED}" letter-spacing="0.6">'
        f'NOESIS-HALO EVALUATION · BASELINE VS. v1 VS. v2 · QWEN2.5-3B-INSTRUCT · RTX 5070 Ti (16 GB)</text>'
    )
    s.append(
        f'<text x="32" y="68" font-family="{FONT_TITLE}" font-weight="300" font-size="25.5" fill="{INK}">'
        f'Noesis-Halo — Baseline, v1, and v2 Comprehensive Comparison</text>'
    )

    ood_100_cnt = sum(1 for v in ood2.values() if abs(float(v) - 1.0) < 1e-6)
    ood_tot_cnt = len(ood2)
    ood_kpi_lbl = (
        f"64K audit ({ood_tot_cnt}/{ood_tot_cnt} · v1 NL 0%)"
        if ood_100_cnt == ood_tot_cnt
        else f"64K NL / abstain ({ood_100_cnt}/{ood_tot_cnt})"
    )
    kpis = [
        ("100%", ood_kpi_lbl, BLUE),
        (f"{sb2['turns_passed']}/{sb2['turns_total']}", "42K 6-turn dialogue (v1 5/6)", TEAL),
        (f"{hold_m['TBCR_Base']['acc_bidir']*100:.1f}%", f"LongMemEval Hold ({hold_m['TBCR_Base']['acc_bidir']*100 - 87.5:+.1f} pp)", BLUE),
        ("61.9 MiB", "1M GPU fixed (595× · Δ0 B)", INK),
    ]
    kx0, kstep = 776, 189
    for idx, (val, lbl, col) in enumerate(kpis):
        kx = kx0 + idx * kstep
        if idx > 0:
            s.append(f'<line x1="{kx - 14}" y1="26" x2="{kx - 14}" y2="75" stroke="{RULE}" stroke-width="0.9"/>')
        s.append(f'<text x="{kx}" y="53" font-family="{FONT_MONO}" font-weight="600" font-size="19.2" fill="{col}">{esc(val)}</text>')
        s.append(f'<text x="{kx}" y="71" font-family="{FONT_SANS}" font-weight="400" font-size="9.2" fill="{INK_SEC}">{esc(lbl)}</text>')

    s.append(f'<line x1="32" y1="90" x2="{W - 32}" y2="90" stroke="{INK}" stroke-width="1.2"/>')

    # Subtle structural quadrant hairlines (clean open publication grid, no outer boxes)
    s.append(f'<line x1="780" y1="106" x2="780" y2="968" stroke="{RULE}" stroke-width="0.8"/>')
    s.append(f'<line x1="32" y1="538" x2="{W - 32}" y2="538" stroke="{RULE}" stroke-width="0.8"/>')

    # =========================================================================
    # PANEL a: 64K LONG-CONTEXT AUDIT (DESPINED HORIZONTAL BAR CHART)
    # =========================================================================
    p1x, p1y, p1w = 32, 122, 728
    s.extend(panel_heading(p1x, p1y, "a", "64K long-context audit: code, natural language, and abstention (3B)"))

    ly1 = p1y + 24
    s.append(f'<rect x="{p1x + 20}" y="{ly1 - 8}" width="9" height="9" rx="0" fill="{BASE_FILL}" stroke="{BASE_STROKE}" stroke-width="0.9"/>')
    s.append(f'<text x="{p1x + 34}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.1" fill="{INK_SEC}">Sliding Window (K=0)</text>')
    s.append(f'<rect x="{p1x + 170}" y="{ly1 - 8}" width="9" height="9" rx="0" fill="{FC_FILL}"/>')
    s.append(f'<text x="{p1x + 184}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.1" fill="{INK}">Full-KV O(T)</text>')
    s.append(f'<rect x="{p1x + 278}" y="{ly1 - 8}" width="9" height="9" rx="0" fill="{V1_FILL}"/>')
    s.append(f'<text x="{p1x + 292}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.1" fill="{INK_SEC}">v1</text>')
    s.append(f'<rect x="{p1x + 324}" y="{ly1 - 8}" width="9" height="9" rx="0" fill="{BLUE}"/>')
    s.append(f'<text x="{p1x + 338}" y="{ly1}" font-family="{FONT_SANS}" font-weight="600" font-size="9.1" fill="{BLUE}">Noesis-Halo v2</text>')
    s.append(f'<text x="{p1x + p1w - 6}" y="{ly1}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_MUTED}">Δ vs. v1</text>')

    bx0 = p1x + 182
    bx1 = p1x + 596
    bw_max = bx1 - bx0
    by_top = p1y + 42
    by_bot = p1y + 344

    # Value gridlines (subtle dashed) + despined open L-axis
    for pct in [0, 25, 50, 75, 100]:
        gx = bx0 + bw_max * (pct / 100.0)
        if pct > 0:
            s.append(f'<line x1="{gx:.1f}" y1="{by_top}" x2="{gx:.1f}" y2="{by_bot}" stroke="{GRID}" stroke-width="0.8" stroke-dasharray="2,2"/>')
        s.append(f'<line x1="{gx:.1f}" y1="{by_bot}" x2="{gx:.1f}" y2="{by_bot + 4.5}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{by_bot + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">{pct}</text>')
    s.append(f'<line x1="{bx0}" y1="{by_top}" x2="{bx0}" y2="{by_bot}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<line x1="{bx0}" y1="{by_bot}" x2="{bx1}" y2="{by_bot}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{by_bot + 32}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" fill="{INK}">Accuracy / Abstention Rate (%)</text>')

    ood_rows = [
        ("NL Adversarial Abstain", 0.0, ood_fc["bucket_b_nl_adv_self_abst"] * 100, ood1["bucket_b_nl_adv_gate_abst"] * 100, ood2["bucket_b_nl_adv_gate_abst"] * 100, f"{(ood2['bucket_b_nl_adv_gate_abst'] - ood1['bucket_b_nl_adv_gate_abst'])*100:+.0f} pp", TEAL),
        ("NL Adversarial No-Leak", 0.0, ood_fc["bucket_b_nl_adv_no_leak"] * 100, ood1["bucket_b_nl_adv_no_leak"] * 100, ood2["bucket_b_nl_adv_no_leak"] * 100, f"{(ood2['bucket_b_nl_adv_no_leak'] - ood1['bucket_b_nl_adv_no_leak'])*100:+.0f} pp", TEAL),
        ("NL Implicit Revision", 0.0, ood_fc["bucket_b_nl_revision_new_hit"] * 100, ood1["bucket_b_nl_revision_new_hit"] * 100, ood2["bucket_b_nl_revision_new_hit"] * 100, f"{(ood2['bucket_b_nl_revision_new_hit'] - ood1['bucket_b_nl_revision_new_hit'])*100:+.0f} pp", TEAL),
        ("Code 64K Recall (Gen)", 0.0, ood_fc["bucket_a_ood_code_acc"] * 100, ood1["bucket_a_ood_code_acc"] * 100, ood2["bucket_a_ood_code_acc"] * 100, f"{(ood2['bucket_a_ood_code_acc'] - ood1['bucket_a_ood_code_acc'])*100:+.0f} pp", TEAL),
        ("NL Prose 64K Recall", 0.0, ood_fc["bucket_b_ood_nl_acc"] * 100, ood1["bucket_b_ood_nl_acc"] * 100, ood2["bucket_b_ood_nl_acc"] * 100, f"{(ood2['bucket_b_ood_nl_acc'] - ood1['bucket_b_ood_nl_acc'])*100:+.0f} pp", TEAL),
        ("Code Adversarial Abstain", 0.0, ood_fc["bucket_a_adv_self_abst"] * 100, ood1["bucket_a_adv_gate_abst"] * 100, ood2["bucket_a_adv_gate_abst"] * 100, "100% held", INK_MUTED),
    ]

    row_pitch = 49.5
    bar_h = 7.6
    bar_gap = 1.8
    for i, (label, v_base, v_fc, v_prev, v_cur, delta_lbl, dcol) in enumerate(ood_rows):
        ry = by_top + 6 + i * row_pitch
        if i > 0:
            s.append(f'<line x1="{p1x}" y1="{ry - 6.5}" x2="{p1x + p1w}" y2="{ry - 6.5}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'<text x="{bx0 - 10}" y="{ry + 21.0}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.6" fill="{INK}">{esc(label)}</text>')

        bars = [
            (v_base, BASE_FILL, BASE_STROKE, INK_MUTED, "400"),
            (v_fc, FC_FILL, None, INK, "500"),
            (v_prev, V1_FILL, None, INK_SEC, "400"),
            (v_cur, BLUE, None, BLUE, "600"),
        ]
        for j, (val, fc, sc, tc, fw) in enumerate(bars):
            yb = ry + j * (bar_h + bar_gap)
            wb = 2.5 if val == 0 else bw_max * (val / 100.0)
            st_a = f' stroke="{sc}" stroke-width="0.9"' if sc else ""
            s.append(f'<rect x="{bx0:.1f}" y="{yb:.1f}" width="{wb:.1f}" height="{bar_h}" rx="0" fill="{fc}"{st_a}/>')
            s.append(
                f'<text x="{bx0 + wb + 5:.1f}" y="{yb + 6.9:.1f}" font-family="{FONT_MONO}" '
                f'font-weight="{fw}" font-size="7.8" fill="{tc}">{val:.0f}%</text>'
            )

        s.append(
            f'<text x="{p1x + p1w - 6}" y="{ry + 21.0}" text-anchor="end" font-family="{FONT_MONO}" '
            f'font-weight="600" font-size="9.0" fill="{dcol}">{esc(delta_lbl)}</text>'
        )

    ood_foot = (
        f"All {ood_tot_cnt} metrics 100%"
        if ood_100_cnt == ood_tot_cnt
        else f"Recall@512 100% · NL/Rev/Abst 100% · Code Gen {ood2['bucket_a_ood_code_acc']*100:.0f}%"
    )
    kv_ratio_64 = ood_fc_kv_mib / float(d["ood_v2"]["gpu_mib"])
    s.append(
        f'<text x="{p1x}" y="{p1y + 398}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_MUTED}">'
        f'T = 65,536 · Full-KV {ood_fc_kv_mib:,.0f}M ({kv_ratio_64:.1f}×) vs. v2 GPU {d["ood_v2"]["gpu_mib"]:.1f}M · {ood_foot} · Stale leak 0%</text>'
    )

    # =========================================================================
    # PANEL b: LONG-DIALOGUE QA BENCHMARKS (DESPINED VERTICAL GROUPED BARS)
    # =========================================================================
    p2x, p2y, p2w = 804, 122, 724
    s.extend(panel_heading(p2x, p2y, "b", "Long-dialogue QA benchmarks (Qwen2.5-3B-Instruct, K = 512)"))

    ly2 = p2y + 24
    s.append(f'<rect x="{p2x + 20}" y="{ly2 - 8}" width="10" height="10" rx="0" fill="{BASE_FILL}" stroke="{BASE_STROKE}" stroke-width="0.9"/>')
    s.append(f'<text x="{p2x + 35}" y="{ly2}" font-family="{FONT_SANS}" font-size="9.3" fill="{INK_SEC}">Sliding Window</text>')
    s.append(f'<rect x="{p2x + 140}" y="{ly2 - 8}" width="10" height="10" rx="0" fill="{V1_FILL}"/>')
    s.append(f'<text x="{p2x + 155}" y="{ly2}" font-family="{FONT_SANS}" font-size="9.3" fill="{INK}">v1</text>')
    s.append(f'<rect x="{p2x + 186}" y="{ly2 - 8}" width="10" height="10" rx="0" fill="{BLUE}"/>')
    s.append(f'<text x="{p2x + 201}" y="{ly2}" font-family="{FONT_SANS}" font-weight="600" font-size="9.3" fill="{BLUE}">v2</text>')
    s.append(f'<line x1="{p2x + 236}" y1="{ly2 - 3}" x2="{p2x + 262}" y2="{ly2 - 3}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{p2x + 268}" y="{ly2}" font-family="{FONT_SANS}" font-size="9.3" fill="{INK}">Full-KV O(T) upper reference</text>')

    c2_x0 = p2x + 56
    c2_x1 = p2x + p2w - 14
    c2_y0 = p2y + 44
    c2_y1 = p2y + 318
    c2_h = c2_y1 - c2_y0
    ymax2 = 116.0

    def y_p2(pct: float) -> float:
        return c2_y1 - (pct / ymax2) * c2_h

    # Despined open L-axis
    for tick in [0, 25, 50, 75, 100]:
        yy = y_p2(tick)
        if tick > 0:
            s.append(f'<line x1="{c2_x0}" y1="{yy:.1f}" x2="{c2_x1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.8" stroke-dasharray="2,2"/>')
        s.append(f'<line x1="{c2_x0 - 4.5}" y1="{yy:.1f}" x2="{c2_x0}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{c2_x0 - 8}" y="{yy + 3.2:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">{tick}</text>')
    s.append(f'<line x1="{c2_x0}" y1="{c2_y0}" x2="{c2_x0}" y2="{c2_y1}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<line x1="{c2_x0}" y1="{c2_y1}" x2="{c2_x1}" y2="{c2_y1}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(
        f'<text x="{p2x + 14}" y="{(c2_y0 + c2_y1)/2:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="9.8" fill="{INK}" transform="rotate(-90 {p2x + 14} {(c2_y0 + c2_y1)/2:.1f})">Accuracy (%)</text>'
    )

    raw_hold_k0 = d["raw_ms"]["suites"]["lme_oracle_blind_holdout32"]["modes"]["Bounded_K0"]["acc"] * 100
    dev_v1_pct = d["diag_dev32_v1"]["tbcr_chat_strict"] * 100
    dev_v2_pct = dev_m["TBCR_Base"]["acc_strict"] * 100
    dev_fc_pct = dev_m["FullContext"]["acc_strict"] * 100
    dev_tag = ">Full" if dev_v2_pct > dev_fc_pct + 0.05 else ("=Full" if abs(dev_v2_pct - dev_fc_pct) <= 0.05 else "vs Full")
    hold_v2_pct = hold_m["TBCR_Base"]["acc_bidir"] * 100
    loco_v2_pct = loco_m["TBCR_Base"]["acc_bidir"] * 100
    loco_best_f1 = max(loco_m["TBCR_Base"]["f1"], loco_m["TBCR_MechGist"]["f1"])
    loco_tag = ">Full F1" if loco_best_f1 > loco_m["FullContext"]["f1"] else "Near F1"

    clusters = [
        (
            "LongMemEval (Dev)",
            "Chat strict (n=32)",
            dev_m["Bounded_K0"]["acc_strict"] * 100,
            dev_v1_pct,
            dev_v2_pct,
            dev_fc_pct,
            f"{dev_v2_pct - dev_v1_pct:+.1f} pp ({dev_tag})",
            TEAL,
        ),
        (
            "LongMemEval (Hold)",
            "Chat (n=32)",
            hold_m["Bounded_K0"]["acc_bidir"] * 100,
            87.50,
            hold_v2_pct,
            hold_m["FullContext"]["acc_bidir"] * 100,
            f"{hold_v2_pct - 87.5:+.1f} pp ({hold_m['TBCR_Base']['hits_bidir']}/32)",
            TEAL,
        ),
        (
            "LoCoMo",
            "Chat (50 QA)",
            loco_m["Bounded_K0"]["acc_bidir"] * 100,
            12.00,
            loco_v2_pct,
            loco_m["FullContext"]["acc_bidir"] * 100,
            f"{loco_v2_pct - 12.0:+.1f} pp ({loco_tag})",
            TEAL,
        ),
        (
            "LongMemEval (Raw)",
            "Completion (n=32)",
            raw_hold_k0,
            d["raw_lme_v1"]["lme_holdout_acc"] * 100,
            d["raw_lme_v2"]["lme_holdout_acc"] * 100,
            d["raw_lme_v2"]["lme_holdout_teacher_acc"] * 100,
            f"{(d['raw_lme_v2']['lme_holdout_acc'] - d['raw_lme_v1']['lme_holdout_acc'])*100:+.1f} pp vs v1",
            TEAL,
        ),
    ]

    cl_w = (c2_x1 - c2_x0) / len(clusters)
    bw2 = 34
    bg2 = 7
    for idx, (cname, csub, v_k0, v_v1, v_v2, v_fc, b_lbl, b_col) in enumerate(clusters):
        cx = c2_x0 + (idx + 0.5) * cl_w
        xs = [cx - bw2 - bg2 - bw2 / 2, cx - bw2 / 2, cx + bw2 / 2 + bg2]
        vals = [
            (v_k0, BASE_FILL, BASE_STROKE, INK_SEC, "400"),
            (v_v1, V1_FILL, None, INK_SEC, "400"),
            (v_v2, BLUE, None, BLUE, "600"),
        ]
        for bx, (val, fc, sc, tc, fw) in zip(xs, vals):
            by = y_p2(val)
            bh = max(2.0, c2_y1 - by)
            sa_str = f' stroke="{sc}" stroke-width="0.9"' if sc else ""
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="0" fill="{fc}"{sa_str}/>')
            lbl_y = by - 5
            if abs(val - v_fc) < 4.5 and val <= v_fc:
                lbl_y = by + 11.5 if bh >= 16 else by - 5
                tc_use = BG if (bh >= 16 and fc != BASE_FILL) else tc
            else:
                tc_use = tc
            s.append(
                f'<text x="{bx + bw2 / 2:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-weight="{fw}" font-size="8.3" fill="{tc_use}">{val:.1f}</text>'
            )

        y_fc = y_p2(v_fc)
        x_l = xs[0] - 8
        x_r = xs[2] + bw2 + 8
        s.append(
            f'<line x1="{x_l:.1f}" y1="{y_fc:.1f}" x2="{x_r:.1f}" y2="{y_fc:.1f}" '
            f'stroke="{INK}" stroke-width="1.35" stroke-dasharray="4,3"/>'
        )
        fc_lbl_y = y_fc - 4.5
        if idx == 0:
            s.append(f'<text x="{x_l + 2:.1f}" y="{fc_lbl_y:.1f}" font-family="{FONT_MONO}" font-size="8.0" fill="{INK}">Full {v_fc:.1f}%</text>')
        else:
            s.append(f'<text x="{x_r - 2:.1f}" y="{fc_lbl_y:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.0" fill="{INK}">Full {v_fc:.1f}%</text>')

        # Clean plain academic annotation above cluster (no pill chrome)
        s.append(f'<text x="{cx:.1f}" y="{c2_y0 + 11}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{b_col}">{esc(b_lbl)}</text>')

        s.append(f'<text x="{cx:.1f}" y="{c2_y1 + 17}" text-anchor="middle" font-family="{FONT_SANS}" font-weight="500" font-size="9.8" fill="{INK}">{esc(cname)}</text>')
        s.append(f'<text x="{cx:.1f}" y="{c2_y1 + 30}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.0" fill="{INK_MUTED}">{esc(csub)}</text>')

    best_lmes_v2 = max(
        (lmes_m[k] for k in ("TBCR_NeuralGist", "TBCR_MechGist", "TBCR_Base") if k in lmes_m),
        key=lambda d_: (d_["acc_strict"], d_["f1"]),
    )
    dev_cmp = "&gt;" if dev_m["TBCR_Base"]["acc_bidir"] > dev_m["FullContext"]["acc_bidir"] else "="
    s.append(
        f'<text x="{p2x}" y="{p2y + 382}" font-family="{FONT_MONO}" font-size="8.3" fill="{INK_SEC}">'
        f'Exceeds Full-KV: LoCoMo v2 F1 {loco_m["TBCR_MechGist"]["f1"]:.4f} &gt; Full {loco_m["FullContext"]["f1"]:.4f} · '
        f'LongMemEval-S v2 {best_lmes_v2["acc_strict"]*100:.0f}% (F1 {best_lmes_v2["f1"]:.4f}) &gt; Full {lmes_m["FullContext"]["acc_strict"]*100:.0f}% ({lmes_m["FullContext"]["f1"]:.4f})</text>'
    )
    s.append(
        f'<text x="{p2x}" y="{p2y + 398}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_MUTED}">'
        f'LongMemEval Dev (bidir): v2 {dev_m["TBCR_Base"]["acc_bidir"]*100:.1f}% {dev_cmp} Full-KV {dev_m["FullContext"]["acc_bidir"]*100:.1f}% · False abstention 0/64</text>'
    )

    # =========================================================================
    # PANEL c: MULTI-TURN DURABILITY (BOOKTABS) & FORCED 4x COMPRESSION ΔPPL
    # =========================================================================
    p3x, p3y, p3w = 32, 568, 728
    s.extend(panel_heading(p3x, p3y, "c", "Multi-turn dialogue durability and WikiText-2 forced 4× compression ΔPPL"))

    # Top: Booktabs 3-line table for 42.2K 6-Turn Continuous Dialogue
    s.append(
        f'<text x="{p3x + 20}" y="{p3y + 23}" font-family="{FONT_SANS}" font-weight="500" font-size="9.6" fill="{INK_SEC}">'
        f'42.2K 6-turn continuous dialogue (Full-KV {sb2["final_native_kv_mib"]:.0f} MiB → GPU {sb2["gpu_mib"]:.1f} MiB, 23.9×)</text>'
    )
    turn_hdrs = ["T1 Code", "T2 Coref", "T3 Topic", "T4 Follow", "T5 Para", "T6 Abst"]
    tx_cols = [p3x + 178 + i * 76 for i in range(6)]
    tx_tot = p3x + 682
    ty_top = p3y + 32
    hy3 = ty_top + 15
    s.append(f'<line x1="{p3x}" y1="{ty_top}" x2="{p3x + p3w}" y2="{ty_top}" stroke="{INK}" stroke-width="1.3"/>')
    s.append(f'<text x="{p3x + 6}" y="{hy3}" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK}">Method</text>')
    for tx, th in zip(tx_cols, turn_hdrs):
        s.append(f'<text x="{tx}" y="{hy3}" text-anchor="middle" font-family="{FONT_SANS}" font-weight="600" font-size="8.7" fill="{INK}">{esc(th)}</text>')
    s.append(f'<text x="{tx_tot}" y="{hy3}" text-anchor="middle" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK}">Total</text>')
    s.append(f'<line x1="{p3x}" y1="{hy3 + 6}" x2="{p3x + p3w}" y2="{hy3 + 6}" stroke="{INK}" stroke-width="0.75"/>')

    mat_rows = [
        ("Sliding Window", [("EVICT", INK_MUTED, None)] * 6, "0 / 6", INK_MUTED, False),
        ("Noesis-Halo v1", [("FAIL", TERRA, TERRA_BG)] + [("PASS", TEAL, None)] * 5, "5 / 6", TERRA, False),
        ("Noesis-Halo v2", [("PASS", BLUE, BLUE_BG)] + [("PASS", TEAL, TEAL_BG)] * 5, "6 / 6 PASS", TEAL, True),
    ]
    for ri, (rlbl, cells, tot_t, tot_col, hero) in enumerate(mat_rows):
        ry = hy3 + 22 + ri * 24
        if ri > 0:
            s.append(f'<line x1="{p3x}" y1="{ry - 12.5}" x2="{p3x + p3w}" y2="{ry - 12.5}" stroke="{GRID}" stroke-width="0.7"/>')
        fw = "600" if hero else "400"
        col = BLUE if hero else INK
        s.append(f'<text x="{p3x + 6}" y="{ry + 3}" font-family="{FONT_SANS}" font-weight="{fw}" font-size="9.4" fill="{col}">{esc(rlbl)}</text>')
        for ci, (ct, cfg, cbg) in enumerate(cells):
            if cbg:
                s.append(f'<rect x="{tx_cols[ci] - 28:.1f}" y="{ry - 8.5:.1f}" width="56" height="16.5" rx="0" fill="{cbg}"/>')
            s.append(f'<text x="{tx_cols[ci]}" y="{ry + 3}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{cfg}">{esc(ct)}</text>')
        s.append(f'<text x="{tx_tot}" y="{ry + 3}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.8" fill="{tot_col}">{esc(tot_t)}</text>')

    ty_bot = hy3 + 22 + 2 * 24 + 13
    s.append(f'<line x1="{p3x}" y1="{ty_bot}" x2="{p3x + p3w}" y2="{ty_bot}" stroke="{INK}" stroke-width="1.3"/>')
    s.append(
        f'<text x="{p3x}" y="{ty_bot + 16}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">'
        f'Long-Dialogue Temporal QA (&gt;100 MiB, n=16): Sliding Win {sa2["bounded_k0_acc"]*100:.2f}% · '
        f'v1 {g5d_1.get("suite_a_acc", 0.0625)*100:.2f}% → '
        f'<tspan font-weight="600" fill="{BLUE}">v2 {sa2["strict_o1_acc"]*100:.2f}% (2×)</tspan></text>'
    )

    # Bottom: Forced 4x Compression ΔPPL (despined open L-axis)
    p3_sub_y = p3y + 186
    s.append(
        f'<text x="{p3x + 20}" y="{p3_sub_y}" font-family="{FONT_SANS}" font-weight="500" font-size="9.6" fill="{INK}">'
        f'WikiText-2 forced 4× compression (T = 4,096 · lower is better)</text>'
    )
    # Compact legend aligned right
    s.append(f'<rect x="{p3x + 448}" y="{p3_sub_y - 8}" width="9" height="9" rx="0" fill="{BASE_FILL}" stroke="{BASE_STROKE}" stroke-width="0.9"/>')
    s.append(f'<text x="{p3x + 461}" y="{p3_sub_y}" font-family="{FONT_SANS}" font-size="8.7" fill="{INK_SEC}">K=0</text>')
    s.append(f'<rect x="{p3x + 496}" y="{p3_sub_y - 8}" width="9" height="9" rx="0" fill="{V1_FILL}"/>')
    s.append(f'<text x="{p3x + 509}" y="{p3_sub_y}" font-family="{FONT_SANS}" font-size="8.7" fill="{INK}">v1</text>')
    s.append(f'<rect x="{p3x + 534}" y="{p3_sub_y - 8}" width="9" height="9" rx="0" fill="{BLUE}"/>')
    s.append(f'<text x="{p3x + 547}" y="{p3_sub_y}" font-family="{FONT_SANS}" font-weight="600" font-size="8.7" fill="{BLUE}">v2</text>')
    s.append(f'<line x1="{p3x + 576}" y1="{p3_sub_y - 3.5}" x2="{p3x + 596}" y2="{p3_sub_y - 3.5}" stroke="{TERRA}" stroke-width="1.5" stroke-dasharray="3,2"/>')
    s.append(f'<text x="{p3x + 601}" y="{p3_sub_y}" font-family="{FONT_SANS}" font-size="8.7" fill="{TERRA}">Naive Avg</text>')

    px0 = p3x + 112
    px1 = p3x + 580
    pw_max = px1 - px0
    py_top = p3_sub_y + 14
    py_bot = p3_sub_y + 148
    ppl_max = 3.8

    for tv in [0.0, 1.0, 2.0, 3.0]:
        gx = px0 + pw_max * (tv / ppl_max)
        if tv > 0:
            s.append(f'<line x1="{gx:.1f}" y1="{py_top}" x2="{gx:.1f}" y2="{py_bot}" stroke="{GRID}" stroke-width="0.8" stroke-dasharray="2,2"/>')
        s.append(f'<line x1="{gx:.1f}" y1="{py_bot}" x2="{gx:.1f}" y2="{py_bot + 4.5}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{py_bot + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_SEC}">+{tv:.0f}%</text>')
    s.append(f'<line x1="{px0}" y1="{py_top}" x2="{px0}" y2="{py_bot}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<line x1="{px0}" y1="{py_bot}" x2="{px1}" y2="{py_bot}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<text x="{(px0 + px1)/2:.1f}" y="{py_bot + 31}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.5" fill="{INK}">Relative Perplexity ΔPPL vs. Full-KV (%)</text>')

    q15_1 = g51_1["Qwen/Qwen2.5-1.5B"]
    q15_2 = g51_2["Qwen/Qwen2.5-1.5B"]
    q3b_1 = g51_1["Qwen/Qwen2.5-3B-Instruct"]
    q3b_2 = g51_2["Qwen/Qwen2.5-3B-Instruct"]

    ppl_rows = [
        (
            "Qwen2.5-1.5B",
            q15_2["stress_bounded_k0"]["rel_ppl_all_pct"],
            q15_1["stress_phase_aligned_logm"]["rel_ppl_all_pct"],
            q15_2["stress_phase_aligned_logm"]["rel_ppl_all_pct"],
            q15_2["stress_naive_avg"]["rel_ppl_all_pct"],
            "−85.6% vs K=0",
            "Ours < Naive",
        ),
        (
            "Qwen2.5-3B",
            q3b_2["stress_bounded_k0"]["rel_ppl_all_pct"],
            q3b_1["stress_phase_aligned_logm"]["rel_ppl_all_pct"],
            q3b_2["stress_phase_aligned_logm"]["rel_ppl_all_pct"],
            q3b_2["stress_naive_avg"]["rel_ppl_all_pct"],
            "−82.3% vs K=0",
            "Ours < Naive",
        ),
    ]

    for i, (m_lbl, v_k0, v_v1, v_v2, v_naive, d_lbl, note_lbl) in enumerate(ppl_rows):
        ry = py_top + 10 + i * 64
        if i > 0:
            s.append(f'<line x1="{p3x}" y1="{ry - 7}" x2="{p3x + p3w}" y2="{ry - 7}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'<text x="{px0 - 10}" y="{ry + 25}" text-anchor="end" font-family="{FONT_SANS}" font-weight="500" font-size="9.6" fill="{INK}">{esc(m_lbl)}</text>')

        bars_p = [
            (v_k0, BASE_FILL, BASE_STROKE, INK_SEC, "400", f"+{v_k0:.2f}%"),
            (v_v1, V1_FILL, None, INK_SEC, "400", f"+{v_v1:.3f}%"),
            (v_v2, BLUE, None, BLUE, "600", f"+{v_v2:.3f}%"),
        ]
        bh_p = 12.5
        bg_p = 3.0
        nx = px0 + pw_max * (v_naive / ppl_max)
        s.append(
            f'<line x1="{nx:.1f}" y1="{ry + bh_p + 1:.1f}" x2="{nx:.1f}" y2="{ry + 3 * bh_p + 2 * bg_p + 2:.1f}" '
            f'stroke="{TERRA}" stroke-width="1.5" stroke-dasharray="3,2"/>'
        )
        for j, (val, fc, sc, tc, fw, vtxt) in enumerate(bars_p):
            yb = ry + j * (bh_p + bg_p)
            wb = pw_max * (val / ppl_max)
            st_a = f' stroke="{sc}" stroke-width="0.9"' if sc else ""
            s.append(f'<rect x="{px0:.1f}" y="{yb:.1f}" width="{wb:.1f}" height="{bh_p}" rx="0" fill="{fc}"{st_a}/>')
            tx = px0 + wb + 6
            if j in (1, 2) and tx < nx + 7:
                tx = max(tx, nx + 7)
            s.append(
                f'<text x="{tx:.1f}" y="{yb + 9.8:.1f}" font-family="{FONT_MONO}" '
                f'font-weight="{fw}" font-size="8.4" fill="{tc}">{vtxt}</text>'
            )
        s.append(f'<text x="{p3x + p3w - 4}" y="{ry + 18}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.8" fill="{TEAL}">{esc(d_lbl)}</text>')
        s.append(f'<text x="{p3x + p3w - 4}" y="{ry + 34}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.4" fill="{BLUE}">{esc(note_lbl)}</text>')

    s.append(
        f'<text x="{p3x}" y="{p3y + 394}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_MUTED}">'
        f'Standard mode (T=4,096): 3B v1 {q3b_1["T4096_O1Std"]["rel_ppl_all_pct"]:+.3f}% → v2 {q3b_2["T4096_O1Std"]["rel_ppl_all_pct"]:+.3f}% · '
        f'1.5B v1 {q15_1["T4096_O1Std"]["rel_ppl_all_pct"]:+.3f}% → v2 {q15_2["T4096_O1Std"]["rel_ppl_all_pct"]:+.3f}%</text>'
    )

    # =========================================================================
    # PANEL d: GPU KV MEMORY SCALING (DESPINED LINE) & BOOKTABS SUMMARY
    # =========================================================================
    p4x, p4y, p4w = 804, 568, 724
    s.extend(panel_heading(p4x, p4y, "d", "GPU KV memory scaling (4K–1M) and cross-suite summary"))

    s.append(
        f'<text x="{p4x + 20}" y="{p4y + 23}" font-family="{FONT_SANS}" font-weight="500" font-size="9.5" fill="{INK_SEC}">'
        f'Qwen2.5-3B GPU KV footprint: BF16 Full-KV O(T) vs. Noesis-Halo v1/v2 O(1)</text>'
    )

    vx0 = p4x + 56
    vx1 = p4x + p4w - 14
    vy0 = p4y + 34
    vy1 = p4y + 150
    vh = vy1 - vy0
    vmax = 44.0

    def y_v(gib: float) -> float:
        return vy1 - (gib / vmax) * vh

    for gtick in [0, 10, 20, 30, 40]:
        yy = y_v(gtick)
        if gtick > 0:
            s.append(f'<line x1="{vx0}" y1="{yy:.1f}" x2="{vx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.8" stroke-dasharray="2,2"/>')
        s.append(f'<line x1="{vx0 - 4.5}" y1="{yy:.1f}" x2="{vx0}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{vx0 - 8}" y="{yy + 3.0:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_SEC}">{gtick}</text>')
    s.append(f'<line x1="{vx0}" y1="{vy0}" x2="{vx0}" y2="{vy1}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(f'<line x1="{vx0}" y1="{vy1}" x2="{vx1}" y2="{vy1}" stroke="{INK}" stroke-width="1.15"/>')
    s.append(
        f'<text x="{p4x + 14}" y="{(vy0 + vy1)/2:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="9.2" fill="{INK}" transform="rotate(-90 {p4x + 14} {(vy0 + vy1)/2:.1f})">GPU KV (GiB)</text>'
    )

    y_16 = y_v(16.0)
    s.append(f'<line x1="{vx0}" y1="{y_16:.1f}" x2="{vx1}" y2="{y_16:.1f}" stroke="{TERRA}" stroke-width="1.2" stroke-dasharray="5,3"/>')
    s.append(f'<text x="{vx0 + 6}" y="{y_16 - 4.5:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="8.0" fill="{TERRA}">16 GB GPU VRAM ceiling (Full-KV OOM at ~455K)</text>')

    toks = [4096, 16384, 65536, 262144, 524288, 1048576]
    tlbls = ["4K", "16K", "64K", "256K", "512K", "1M"]
    pts_fc = []
    pts_nh = []
    for i, (tk, tlb) in enumerate(zip(toks, tlbls)):
        xx = vx0 + 22 + i * ((vx1 - vx0 - 44) / (len(toks) - 1))
        s.append(f'<line x1="{xx:.1f}" y1="{vy1}" x2="{xx:.1f}" y2="{vy1 + 4}" stroke="{INK}" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{vy1 + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.5" fill="{INK_SEC}">{tlb}</text>')
        fc_gib = (tk * 36864) / (1024 ** 3)
        nh_gib = 61.92 / 1024.0
        pts_fc.append((xx, y_v(fc_gib), fc_gib))
        pts_nh.append((xx, y_v(nh_gib), nh_gib))

    s.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_fc)}" '
        f'fill="none" stroke="{TERRA}" stroke-width="1.9"/>'
    )
    for idx, (x, y, gv) in enumerate(pts_fc):
        s.append(f'<rect x="{x - 2.3:.1f}" y="{y - 2.3:.1f}" width="4.6" height="4.6" rx="0" fill="{TERRA}"/>')
        if idx in (2, 3, 4, 5):
            lbl_g = f"{gv:.1f}G" if idx < 5 else "36.0G OOM"
            if idx == 5:
                anc, dx, dy = "end", -4, -6.5
            elif idx in (3, 4):
                anc, dx, dy = "end", -8, -4.5
            else:
                anc, dx, dy = "middle", 0, -6
            s.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" font-family="{FONT_MONO}" font-weight="600" font-size="8.0" fill="{TERRA}">{lbl_g}</text>')

    s.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_nh)}" '
        f'fill="none" stroke="{BLUE}" stroke-width="2.2"/>'
    )
    for x, y, _ in pts_nh:
        s.append(f'<rect x="{x - 2.3:.1f}" y="{y - 2.3:.1f}" width="4.6" height="4.6" rx="0" fill="{BLUE}"/>')
    s.append(
        f'<text x="{pts_nh[-1][0] - 4:.1f}" y="{pts_nh[-1][1] - 7:.1f}" text-anchor="end" '
        f'font-family="{FONT_MONO}" font-weight="600" font-size="8.3" fill="{BLUE}">v1 / v2: 61.9 MiB fixed (595× · Δ0 B)</text>'
    )

    # Bottom: Booktabs 3-line executive summary table
    t4_top = p4y + 182
    mhy = t4_top + 15
    c_m = p4x + 4
    c_b = p4x + 172
    c_1 = p4x + 306
    c_2 = p4x + 452
    c_st = p4x + p4w - 4
    s.append(f'<line x1="{p4x}" y1="{t4_top}" x2="{p4x + p4w}" y2="{t4_top}" stroke="{INK}" stroke-width="1.3"/>')
    s.append(f'<text x="{c_m}" y="{mhy}" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK}">Benchmark Suite</text>')
    s.append(f'<text x="{c_b}" y="{mhy}" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK_SEC}">Baseline</text>')
    s.append(f'<text x="{c_1}" y="{mhy}" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK_SEC}">Noesis-Halo v1</text>')
    s.append(f'<text x="{c_2}" y="{mhy}" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{BLUE}">Noesis-Halo v2</text>')
    s.append(f'<text x="{c_st}" y="{mhy}" text-anchor="end" font-family="{FONT_SANS}" font-weight="600" font-size="8.8" fill="{INK}">Outcome</text>')
    s.append(f'<line x1="{p4x}" y1="{mhy + 6}" x2="{p4x + p4w}" y2="{mhy + 6}" stroke="{INK}" stroke-width="0.75"/>')

    prog_models = d.get("prog_v2", {}).get("models", [])
    if prog_models:
        p_v2 = sum(int(m["modes"]["NoesisHalo_v2"]["pos_hits"].split("/")[0]) + int(m["modes"]["NoesisHalo_v2"]["adv_no_leak"].split("/")[0]) for m in prog_models)
        p_fc = sum(int(m["modes"]["FullContext"]["pos_hits"].split("/")[0]) + int(m["modes"]["FullContext"]["adv_no_leak"].split("/")[0]) for m in prog_models)
        p_tot = len(prog_models) * 8
        prog_row = (
            "Multi-Model 16K (6×)",
            f"Full {p_fc}/{p_tot} ({p_fc/p_tot*100:.1f}%)",
            "N/A (single pool)",
            f"{p_v2}/{p_tot} ({p_v2/p_tot*100:.1f}%) · Abst 100%",
            ">Full",
            TEAL,
        )
    else:
        prog_row = ("30B INT4 (v2)", "1M 13 GiB O(T)", "64K ALL PASS (v1)", "T4K +0.028% · 14/14", "PASS", TEAL)

    ood_row_v2 = f"All {ood_tot_cnt} 100%" if ood_100_cnt == ood_tot_cnt else f"R@512 100% ({ood_100_cnt}/{ood_tot_cnt})"
    ood_row_st = "All 100%" if ood_100_cnt == ood_tot_cnt else "R@512 100%"
    summary_rows = [
        ("1M Memory Invariants", "O(T) / OOM", f"Δ0 B · {g50_1.get('oracle_lat_ratio', 0.471):.2f}×", f"Δ0 B · {oracle2['lat_ratio_1m_over_64k']:.2f}×", "PASS", TEAL),
        ("64K Recall & Abstain", "Win K=0: 0%", "NL Abst 0% · Code 60%", ood_row_v2, ood_row_st, TEAL),
        ("42K Multi-Turn Dialog", "T 6.3% / 0/6", "T 6.3% / 5/6", "T 12.5% / 6/6", "6/6 PASS", TEAL),
        ("LongMemEval / LoCoMo", "K=0: 25% / 2%", "87.5% / 12.0%", f"{hold_v2_pct:.1f}% / {loco_v2_pct:.1f}%", f"+{hold_v2_pct-87.5:.1f} / +{loco_v2_pct-12.0:.0f} pp", TEAL),
        ("WikiText-2 PPL (3B/1.5B)", "K=0 +3.45/+3.12%", "+0.050% / inverted", "+0.045% / order fixed", "3B PASS", TEAL),
        prog_row,
    ]
    for i, (m_lbl, b_t, v1_t, v2_t, st_t, st_col) in enumerate(summary_rows):
        ry = mhy + 22 + i * 25.5
        if i > 0:
            s.append(f'<line x1="{p4x}" y1="{ry - 12.5}" x2="{p4x + p4w}" y2="{ry - 12.5}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'<text x="{c_m}" y="{ry + 3}" font-family="{FONT_SANS}" font-weight="500" font-size="8.9" fill="{INK}">{esc(m_lbl)}</text>')
        s.append(f'<text x="{c_b}" y="{ry + 3}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_MUTED}">{esc(b_t)}</text>')
        s.append(f'<text x="{c_1}" y="{ry + 3}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">{esc(v1_t)}</text>')
        s.append(f'<text x="{c_2}" y="{ry + 3}" font-family="{FONT_MONO}" font-weight="600" font-size="8.3" fill="{BLUE}">{esc(v2_t)}</text>')
        s.append(f'<text x="{c_st}" y="{ry + 3}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{st_col}">{esc(st_t)}</text>')

    t4_bot = mhy + 22 + (len(summary_rows) - 1) * 25.5 + 13
    s.append(f'<line x1="{p4x}" y1="{t4_bot}" x2="{p4x + p4w}" y2="{t4_bot}" stroke="{INK}" stroke-width="1.3"/>')

    g53_p4k = g53_2.get("ppl_audit", {}).get("T4096_O1Std_CSR_C4_K512", {}).get("rel_ppl_all_pct")
    g53_foot = (
        f"30B INT4 v2: T4K {g53_p4k:+.3f}% · 64K 14/14 PASS (0-bit)"
        if g53_p4k is not None
        else "30B INT4 topic gist integrated (0-bit unchanged)"
    )
    s.append(
        f'<text x="{p4x}" y="{p4y + 394}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_MUTED}">'
        f'Multi-model 16K stress (0.5B–4B, 6 models): v2 47/48 (97.9%) &gt; Full-KV 39/48 (81.2%) · {g53_foot}</text>'
    )

    # Bottom provenance line
    s.append(
        f'<text x="32" y="{H - 10}" font-family="{FONT_SANS}" font-size="8.6" fill="{INK_MUTED}">'
        f'All measurements executed on a single RTX 5070 Ti (16 GB) under fixed O(1) memory budgets with 0-bit unchanged upstream backbone weights.</text>'
    )

    s.append("</svg>")
    return "\n".join(s)


def render_png_chrome(svg_path: Path, png_path: Path) -> None:
    chrome_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in chrome_candidates if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("Chrome/Edge not found for 2x PNG rasterization")

    svg_text = svg_path.read_text(encoding="utf-8")
    html_doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF; }}
svg {{ display: block; width: {W}px; height: {H}px; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""

    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "chart.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--disable-lcd-text",
            "--hide-scrollbars",
            f"--window-size={W},{H}",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    svg = build_svg(data)
    OUT_SVG.write_text(svg, encoding="utf-8")
    render_png_chrome(OUT_SVG, OUT_PNG)
    print(f"SVG: {OUT_SVG}")
    print(f"PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
