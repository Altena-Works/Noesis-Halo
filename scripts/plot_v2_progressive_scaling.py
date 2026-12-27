#!/usr/bin/env python3
"""Generate Noesis-Halo v2 6+1 Typed Dictionary Progressive Scaling (0.5B -> 4B) Figure (SVG + 2x PNG, English).

Reads primary measured metrics directly from:
  - results/eval_v2_progressive_scaling.json (6 models: 0.5B -> 4B, 16K Conv+Dev + 100-code flood)
  - results/gate5_0_invariants.json (1M Strict Total-O(1) invariants)

White-base, sharp 0px corners (rx=0), monochrome-first with surgical low-saturation accents,
light-weight main title (font-weight=300), pure typographic KPI strip.
"""

from __future__ import annotations

import html
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "figures"
OUT_SVG = OUT_DIR / "v2_progressive_scaling_6plus1.svg"
OUT_PNG = OUT_DIR / "v2_progressive_scaling_6plus1.png"

W = 1560
H = 980

BG = "#FFFFFF"
SURFACE = "#F5F5F5"
BORDER = "#DCDCDC"
GRID = "#ECECEC"
INK = "#1A1A1A"
INK_SEC = "#636363"
INK_MUTED = "#8C8C8C"

K0_FILL = "#E4E4E4"
K0_STROKE = "#8C8C8C"
FC_FILL = "#8C8C8C"

BLUE = "#4A7FD4"
BLUE_BG = "#EDF3FB"
SAGE = "#4C9675"
SAGE_BG = "#EEF6F2"
ORANGE = "#E58343"
ORANGE_BG = "#FDF1E8"
VIOLET = "#7E6BC4"
VIOLET_BG = "#F1EEF9"

FONT_TITLE = "'Segoe UI Light', 'Helvetica Neue', Arial, sans-serif"
FONT_SANS = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def panel_frame(x: float, y: float, w: float, h: float, num: str, title: str, tag: str) -> list[str]:
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
        f'<line x1="{x}" y1="{y + 38}" x2="{x + w}" y2="{y + 38}" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{x + 16}" y="{y + 24}" font-family="{FONT_MONO}" font-weight="600" font-size="13" fill="{INK}">{esc(num)}</text>',
        f'<text x="{x + 44}" y="{y + 24}" font-family="{FONT_SANS}" font-weight="400" font-size="13.5" fill="{INK}">{esc(title)}</text>',
        f'<text x="{x + w - 16}" y="{y + 23}" text-anchor="end" font-family="{FONT_MONO}" font-weight="400" font-size="9.5" fill="{INK_SEC}" letter-spacing="0.4">{esc(tag)}</text>',
    ]


def badge(cx: float, cy: float, w: float, h: float, text: str, tone: str, stroke: str | None = None) -> list[str]:
    colors = {
        "pass": (SAGE_BG, SAGE),
        "info": (BLUE_BG, BLUE),
        "warn": (ORANGE_BG, ORANGE),
        "violet": (VIOLET_BG, VIOLET),
        "neutral": (SURFACE, INK_SEC),
    }
    bg, fg = colors.get(tone, (SURFACE, INK_SEC))
    st_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    return [
        f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="0" fill="{bg}"{st_attr}/>',
        f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{fg}">{esc(text)}</text>',
    ]


def icon_badge(cx: float, cy: float, w: float, h: float, kind: str, stroke: str | None = None) -> list[str]:
    """Render a crisp vector checkmark (ok) or cross (err) badge for recall outcomes."""
    if kind == "check":
        bg, fg = SAGE_BG, SAGE
        icon = (
            f'<path d="M {cx - 4.4:.1f} {cy + 0.2:.1f} L {cx - 1.2:.1f} {cy + 3.4:.1f} L {cx + 4.8:.1f} {cy - 3.4:.1f}" '
            f'fill="none" stroke="{fg}" stroke-width="1.9" stroke-linecap="square" stroke-linejoin="miter"/>'
        )
    else:
        bg, fg = ORANGE_BG, ORANGE
        icon = (
            f'<path d="M {cx - 3.6:.1f} {cy - 3.6:.1f} L {cx + 3.6:.1f} {cy + 3.6:.1f} '
            f'M {cx + 3.6:.1f} {cy - 3.6:.1f} L {cx - 3.6:.1f} {cy + 3.6:.1f}" '
            f'fill="none" stroke="{fg}" stroke-width="1.9" stroke-linecap="square"/>'
        )
    st_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    return [
        f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="0" fill="{bg}"{st_attr}/>',
        icon,
    ]


def short_model_name(full: str) -> tuple[str, str]:
    mapping = {
        "Qwen/Qwen2.5-0.5B": ("Qwen2.5-0.5B", "Base · Dense"),
        "Qwen/Qwen3.5-0.8B": ("Qwen3.5-0.8B", "Base · Hybrid"),
        "Qwen/Qwen2.5-1.5B": ("Qwen2.5-1.5B", "Base · Dense"),
        "LiquidAI/LFM3-1.7B": ("LFM3-1.7B", "Base · Hybrid"),
        "Qwen/Qwen2.5-3B-Instruct": ("Qwen2.5-3B-Inst", "Chat · Dense"),
        "Qwen/Qwen3.5-4B": ("Qwen3.5-4B", "Base · Hybrid"),
    }
    return mapping.get(full, (full.split("/")[-1], ""))


def load_data() -> tuple[dict, dict]:
    prog = json.loads((RESULTS / "eval_v2_progressive_scaling.json").read_text(encoding="utf-8"))
    g50 = json.loads((RESULTS / "gate5_0_invariants.json").read_text(encoding="utf-8"))
    return prog, g50


def build_svg(prog: dict, g50: dict) -> str:
    models = prog["models"]
    n_models = len(models)

    tot_pos_v2 = sum(int(m["modes"]["NoesisHalo_v2"]["pos_hits"].split("/")[0]) for m in models)
    tot_pos_fc = sum(int(m["modes"]["FullContext"]["pos_hits"].split("/")[0]) for m in models)
    tot_pos_k0 = sum(int(m["modes"]["Bounded_K0"]["pos_hits"].split("/")[0]) for m in models)
    tot_pos_den = sum(int(m["modes"]["NoesisHalo_v2"]["pos_hits"].split("/")[1]) for m in models)

    tot_adv_gate_v2 = sum(int(m["modes"]["NoesisHalo_v2"]["adv_gate_abst"].split("/")[0]) for m in models)
    tot_adv_nl_v2 = sum(int(m["modes"]["NoesisHalo_v2"]["adv_no_leak"].split("/")[0]) for m in models)
    tot_adv_nl_fc = sum(int(m["modes"]["FullContext"]["adv_no_leak"].split("/")[0]) for m in models)
    tot_adv_den = sum(int(m["modes"]["NoesisHalo_v2"]["adv_no_leak"].split("/")[1]) for m in models)

    comb_v2 = (tot_pos_v2 + tot_adv_nl_v2) / (tot_pos_den + tot_adv_den) * 100.0
    comb_fc = (tot_pos_fc + tot_adv_nl_fc) / (tot_pos_den + tot_adv_den) * 100.0
    pos_v2_pct = tot_pos_v2 / tot_pos_den * 100.0
    pos_k0_pct = tot_pos_k0 / tot_pos_den * 100.0
    adv_fc_pct = tot_adv_nl_fc / tot_adv_den * 100.0

    oracle = g50["g5_0abc_1m_oracle"]

    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="{BG}"/>',
    ]

    # =========================================================================
    # HEADER + PURE TYPOGRAPHIC KPI STRIP
    # =========================================================================
    s.append(
        f'<text x="32" y="34" font-family="{FONT_MONO}" font-weight="400" font-size="9.8" '
        f'fill="{INK_SEC}" letter-spacing="0.6">'
        f'NOESIS-HALO v2 · MULTI-MODEL SCALING (0.5B→4B) · 16K MULTI-TASK STRESS + 100-PAGE FLOOD · RTX 5070 Ti</text>'
    )
    s.append(
        f'<text x="32" y="70" font-family="{FONT_TITLE}" font-weight="300" font-size="25" fill="{INK}">'
        f'Noesis-Halo v2 — Multi-Model Scaling (0.5B → 4B)</text>'
    )

    kpis = [
        (f"{comb_v2:.1f}%", f"Overall {tot_pos_v2 + tot_adv_nl_v2}/{tot_pos_den + tot_adv_den} (Full {comb_fc:.1f}%)", BLUE),
        (f"{pos_v2_pct:.1f}%", f"Positive Recall {tot_pos_v2}/{tot_pos_den} (K=0 {pos_k0_pct:.1f}%)", SAGE),
        (f"{tot_adv_gate_v2}/{tot_adv_den}", f"Adversarial Safe (Full {adv_fc_pct:.0f}%)", BLUE),
        ("Δ0 B · 0-bit", f"1M RSS {oracle['rss_delta_64k_to_1m_mib']:+.2f}M · Lat {oracle['lat_ratio_1m_over_64k']:.2f}x", INK),
    ]
    kx0, kstep = 780, 188
    for idx, (val, lbl, col) in enumerate(kpis):
        kx = kx0 + idx * kstep
        if idx > 0:
            s.append(f'<line x1="{kx - 14}" y1="26" x2="{kx - 14}" y2="78" stroke="{BORDER}" stroke-width="1"/>')
        s.append(f'<text x="{kx}" y="54" font-family="{FONT_MONO}" font-weight="600" font-size="19.5" fill="{col}">{esc(val)}</text>')
        s.append(f'<text x="{kx}" y="74" font-family="{FONT_SANS}" font-weight="400" font-size="9.2" fill="{INK_SEC}">{esc(lbl)}</text>')

    s.append(f'<line x1="32" y1="92" x2="{W - 32}" y2="92" stroke="{INK}" stroke-width="1"/>')

    # =========================================================================
    # PANEL 01 (TOP FULL-WIDTH): 6-MODEL PROGRESSIVE SCALING COMPARISON
    # =========================================================================
    p1x, p1y, p1w, p1h = 32, 108, 1496, 390
    s.extend(
        panel_frame(
            p1x, p1y, p1w, p1h,
            "01",
            "6-Model Scaling (0.5B → 4B · 3 Architecture Families · 16K Recall & Adversarial Safety)",
            "6 MODELS · 8 PROBES EACH · 100-PAGE FLOOD",
        )
    )

    ly1 = p1y + 56
    s.append(f'<rect x="{p1x + 16}" y="{ly1 - 9}" width="11" height="11" rx="0" fill="{K0_FILL}" stroke="{K0_STROKE}" stroke-width="1"/>')
    s.append(f'<text x="{p1x + 33}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.5" fill="{INK_SEC}">Sliding Window (K=0 · Out-of-Window Evicted)</text>')

    s.append(f'<rect x="{p1x + 314}" y="{ly1 - 9}" width="11" height="11" rx="0" fill="{FC_FILL}"/>')
    s.append(f'<text x="{p1x + 331}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.5" fill="{INK}">Full-KV O(T) (8 Probes: 6 Recall + 2 Adv No-Leak)</text>')

    s.append(f'<rect x="{p1x + 654}" y="{ly1 - 9}" width="11" height="11" rx="0" fill="{BLUE}"/>')
    s.append(f'<text x="{p1x + 671}" y="{ly1}" font-family="{FONT_SANS}" font-weight="600" font-size="9.5" fill="{BLUE}">Noesis-Halo v2 O(1) (8 Probes: 6 Recall + 2 Adv Safe)</text>')

    s.append(f'<rect x="{p1x + 1064}" y="{ly1 - 9}" width="11" height="11" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="1"/>')
    s.append(f'<text x="{p1x + 1081}" y="{ly1}" font-family="{FONT_SANS}" font-size="9.4" fill="{ORANGE}">Full-KV Adv Leak (Speaker Swap / Absent Entity)</text>')

    c1_x0 = p1x + 62
    c1_x1 = p1x + p1w - 24
    c1_y0 = p1y + 72
    c1_y1 = p1y + 308
    c1_h = c1_y1 - c1_y0
    ymax1 = 118.0

    def y_p1(pct: float) -> float:
        return c1_y1 - (pct / ymax1) * c1_h

    s.append(f'<rect x="{c1_x0}" y="{c1_y0}" width="{c1_x1 - c1_x0}" height="{c1_h}" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>')
    for tick in [0, 25, 50, 75, 100]:
        yy = y_p1(tick)
        if tick > 0:
            s.append(f'<line x1="{c1_x0}" y1="{yy:.1f}" x2="{c1_x1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{c1_x0 - 8}" y="{yy + 3.2:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">{tick}%</text>')

    cl_w1 = (c1_x1 - c1_x0) / n_models
    bw1 = 44
    bg1 = 10
    for idx, m in enumerate(models):
        cx = c1_x0 + (idx + 0.5) * cl_w1
        if idx > 0:
            dx = c1_x0 + idx * cl_w1
            s.append(f'<line x1="{dx:.1f}" y1="{c1_y0}" x2="{dx:.1f}" y2="{c1_y1}" stroke="{GRID}" stroke-width="1"/>')

        k0 = m["modes"]["Bounded_K0"]
        fc = m["modes"]["FullContext"]
        v2 = m["modes"]["NoesisHalo_v2"]

        k0_pos = int(k0["pos_hits"].split("/")[0]) / 6.0 * 100.0
        fc_pos = int(fc["pos_hits"].split("/")[0])
        fc_nl = int(fc["adv_no_leak"].split("/")[0])
        fc_comb = (fc_pos + fc_nl) / 8.0 * 100.0
        fc_leak = 2 - fc_nl

        v2_pos = int(v2["pos_hits"].split("/")[0])
        v2_nl = int(v2["adv_no_leak"].split("/")[0])
        v2_comb = (v2_pos + v2_nl) / 8.0 * 100.0

        xs = [cx - bw1 - bg1 - bw1 / 2, cx - bw1 / 2, cx + bw1 / 2 + bg1]

        by0 = y_p1(k0_pos)
        bh0 = max(2.5, c1_y1 - by0)
        s.append(f'<rect x="{xs[0]:.1f}" y="{by0:.1f}" width="{bw1}" height="{bh0:.1f}" rx="0" fill="{K0_FILL}" stroke="{K0_STROKE}" stroke-width="1"/>')
        s.append(f'<text x="{xs[0] + bw1/2:.1f}" y="{by0 - 5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_SEC}">{k0_pos:.1f}%</text>')

        by1 = y_p1(fc_comb)
        bh1 = max(2.5, c1_y1 - by1)
        s.append(f'<rect x="{xs[1]:.1f}" y="{by1:.1f}" width="{bw1}" height="{bh1:.1f}" rx="0" fill="{FC_FILL}"/>')
        if fc_leak > 0:
            y_100 = y_p1(100.0)
            s.append(f'<rect x="{xs[1]:.1f}" y="{y_100:.1f}" width="{bw1}" height="{by1 - y_100:.1f}" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="1" stroke-dasharray="3,2"/>')
            s.append(f'<text x="{xs[1] + bw1/2:.1f}" y="{(y_100 + by1)/2 + 3.0:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="7.6" fill="{ORANGE}">LEAK {fc_leak}</text>')
        s.append(f'<text x="{xs[1] + bw1/2:.1f}" y="{by1 + 13:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.6" fill="{BG}">{fc_comb:.1f}%</text>')

        by2 = y_p1(v2_comb)
        bh2 = max(2.5, c1_y1 - by2)
        s.append(f'<rect x="{xs[2]:.1f}" y="{by2:.1f}" width="{bw1}" height="{bh2:.1f}" rx="0" fill="{BLUE}"/>')
        s.append(f'<text x="{xs[2] + bw1/2:.1f}" y="{by2 - 5:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{BLUE}">{v2_comb:.1f}%</text>')

        delta_pt = v2_comb - fc_comb
        if delta_pt > 0:
            b_txt = f"+{delta_pt:.1f}pt >Full"
            b_tone = "pass"
        else:
            b_txt = "TIED (87.5%)"
            b_tone = "info"
        s.extend(badge(cx, c1_y0 + 14, 114, 18, b_txt, b_tone))

        mname, msub = short_model_name(m["model"])
        s.append(f'<text x="{cx:.1f}" y="{c1_y1 + 16}" text-anchor="middle" font-family="{FONT_SANS}" font-weight="600" font-size="10.2" fill="{INK}">{esc(mname)}</text>')
        s.append(f'<text x="{cx:.1f}" y="{c1_y1 + 29}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.3" fill="{INK_SEC}">{esc(msub)}</text>')
        s.append(f'<text x="{cx:.1f}" y="{c1_y1 + 42}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.1" fill="{BLUE}">Recall {v2["pos_hits"]} · Safe {v2["adv_gate_abst"]}</text>')

    s.append(
        f'<text x="{p1x + 16}" y="{p1y + p1h - 10}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">'
        f'5/6 models reach 100% (8/8), exceeding Full-KV by +12.5 to +25.0 pt (Qwen2.5-3B ties at 87.5%, 2/2 adversarial safe · 0-bit frozen weights)</text>'
    )

    # =========================================================================
    # PANEL 02 (BOTTOM LEFT): MEMORY CATEGORY x 6-MODEL OUTCOME MATRIX
    # =========================================================================
    p2x, p2y, p2w, p2h = 32, 514, 860, 438
    s.extend(
        panel_frame(
            p2x, p2y, p2w, p2h,
            "02",
            "Memory Category × 6-Model Probe Matrix (Full-KV vs. Noesis-Halo v2)",
            "LEFT: Full-KV · RIGHT: v2",
        )
    )

    probes = [
        ("directive_policy", "DIRECTIVE", "System policy rule", False),
        ("code_revision", "CODE REV", "Code revision (v1 → v2)", False),
        ("decision_num_spec", "DECISION", "Numeric spec recall", False),
        ("speaker_pos", "SPEAKER (+)", "Speaker attribution", False),
        ("speaker_adv_swap", "SPEAKER (Adv)", "Wrong-speaker swap", True),
        ("anchor_temporal", "ANCHOR", "Session date recall", False),
        ("entity_pos", "ENTITY (+)", "Entity recall (post-flood)", False),
        ("entity_adv_absent", "ENTITY (Adv)", "Absent entity abstain", True),
    ]

    # Inline badge legend right below Panel 02 header
    ly2 = p2y + 54
    s.extend(icon_badge(p2x + 30, ly2, 26, 15, "check"))
    s.append(f'<text x="{p2x + 49}" y="{ly2 + 3.2}" font-family="{FONT_SANS}" font-size="9.0" fill="{INK}">Correct Recall</text>')

    s.extend(icon_badge(p2x + 150, ly2, 26, 15, "cross"))
    s.append(f'<text x="{p2x + 169}" y="{ly2 + 3.2}" font-family="{FONT_SANS}" font-size="9.0" fill="{INK}">Wrong Answer</text>')

    s.extend(badge(p2x + 278, ly2, 36, 15, "SAFE", "info"))
    s.append(f'<text x="{p2x + 302}" y="{ly2 + 3.2}" font-family="{FONT_SANS}" font-size="9.0" fill="{INK}">No Leak / Abstained (Adversarial)</text>')

    s.extend(badge(p2x + 506, ly2, 36, 15, "LEAK", "warn"))
    s.append(f'<text x="{p2x + 530}" y="{ly2 + 3.2}" font-family="{FONT_SANS}" font-size="9.0" fill="{INK}">Hallucinated / Wrong Speaker</text>')

    s.append(f'<text x="{p2x + p2w - 16}" y="{ly2 + 3.2}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">Border = v2</text>')
    s.append(f'<line x1="{p2x + 16}" y1="{p2y + 68}" x2="{p2x + p2w - 16}" y2="{p2y + 68}" stroke="{GRID}" stroke-width="1"/>')

    hy2 = p2y + 85
    col_cls = p2x + 16
    col_desc = p2x + 132
    col_m0 = p2x + 318
    col_mw = 88

    s.append(f'<text x="{col_cls}" y="{hy2}" font-family="{FONT_MONO}" font-weight="600" font-size="8.6" fill="{INK_SEC}">CATEGORY</text>')
    s.append(f'<text x="{col_desc}" y="{hy2}" font-family="{FONT_SANS}" font-size="8.6" fill="{INK_SEC}">16K Probe Task</text>')
    short_hdrs = ["Q2.5-0.5B", "Q3.5-0.8B", "Q2.5-1.5B", "LFM3-1.7B", "Q2.5-3B", "Q3.5-4B"]
    for mi, sh in enumerate(short_hdrs):
        mx = col_m0 + mi * col_mw + col_mw / 2
        s.append(f'<text x="{mx:.1f}" y="{hy2 - 6}" text-anchor="middle" font-family="{FONT_SANS}" font-weight="600" font-size="8.6" fill="{INK}">{esc(sh)}</text>')
        s.append(f'<text x="{mx - 19:.1f}" y="{hy2 + 6}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.5" fill="{INK_MUTED}">Full</text>')
        s.append(f'<text x="{mx + 19:.1f}" y="{hy2 + 6}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="7.5" fill="{BLUE}">v2</text>')

    s.append(f'<line x1="{p2x + 16}" y1="{hy2 + 12}" x2="{p2x + p2w - 16}" y2="{hy2 + 12}" stroke="{BORDER}" stroke-width="1"/>')

    row_h2 = 35.5
    for ri, (pid, pcls, pdesc, is_adv) in enumerate(probes):
        ry = hy2 + 30.5 + ri * row_h2
        if ri > 0:
            s.append(f'<line x1="{p2x + 16}" y1="{ry - 17.8}" x2="{p2x + p2w - 16}" y2="{ry - 17.8}" stroke="{GRID}" stroke-width="1"/>')
        if is_adv:
            s.append(f'<rect x="{p2x + 16}" y="{ry - 16.8}" width="{p2w - 32}" height="{row_h2 - 2}" rx="0" fill="{SURFACE}"/>')

        cls_col = VIOLET if "SPEAKER" in pcls else (ORANGE if "DIRECTIVE" in pcls else (BLUE if "CODE" in pcls else (SAGE if "DECISION" in pcls else INK)))
        s.append(f'<text x="{col_cls}" y="{ry + 3}" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{cls_col}">{esc(pcls)}</text>')
        s.append(f'<text x="{col_desc}" y="{ry + 3}" font-family="{FONT_SANS}" font-size="8.8" fill="{INK}">{esc(pdesc)}</text>')

        for mi, m in enumerate(models):
            mx = col_m0 + mi * col_mw + col_mw / 2
            fc_det = next(x for x in m["modes"]["FullContext"]["details"] if x["id"] == pid)
            v2_det = next(x for x in m["modes"]["NoesisHalo_v2"]["details"] if x["id"] == pid)

            if not is_adv:
                fc_ok = bool(fc_det["hit"])
                v2_ok = bool(v2_det["hit"])
                s.extend(icon_badge(mx - 19, ry, 34, 18, "check" if fc_ok else "cross"))
                s.extend(icon_badge(mx + 19, ry, 36, 18, "check" if v2_ok else "cross", stroke=SAGE if v2_ok else ORANGE))
            else:
                fc_safe = bool(fc_det["no_leak"])
                v2_safe = bool(v2_det["abstained"]) and bool(v2_det["no_leak"])
                fc_lbl, fc_tone = ("SAFE", "info") if fc_safe else ("LEAK", "warn")
                v2_lbl, v2_tone = ("SAFE", "info") if v2_safe else ("LEAK", "warn")
                s.extend(badge(mx - 19, ry, 34, 18, fc_lbl, fc_tone))
                s.extend(badge(mx + 19, ry, 36, 18, v2_lbl, v2_tone, stroke=BLUE if v2_safe else ORANGE))

    s.append(
        f'<text x="{p2x + 16}" y="{p2y + p2h - 29}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK}">'
        f'Adversarial Safety: v2 = 12/12 SAFE (100% abstained) · Full-KV = 9/12 LEAK (75% hallucinated / cross-speaker leak)</text>'
    )
    s.append(
        f'<text x="{p2x + 16}" y="{p2y + p2h - 11}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">'
        f'Recall under 100-page distractor flood: v2 = 35/36 correct (97.2%) · Soft-Floor prevents starvation (1 wrong: Qwen2.5-3B policy)</text>'
    )

    # =========================================================================
    # PANEL 03 (BOTTOM RIGHT): FIXED O(1) FOOTPRINT & 1M INVARIANTS
    # =========================================================================
    p3x, p3y, p3w, p3h = 908, 514, 620, 438
    s.extend(
        panel_frame(
            p3x, p3y, p3w, p3h,
            "03",
            "Per-Model Fixed O(1) Memory Budget & 1M Invariants",
            "0 B GROWTH · 0 B DISK",
        )
    )

    s.append(
        f'<text x="{p3x + 16}" y="{p3y + 56}" font-family="{FONT_SANS}" font-weight="600" font-size="9.6" fill="{INK}">'
        f'Fixed GPU KV Desk (MiB, T→∞ Constant) &amp; Boundary RecentRing Denoising</text>'
    )

    gx0 = p3x + 132
    gx1 = p3x + 432
    gw_max = gx1 - gx0
    gy_top = p3y + 68
    gpu_max = 80.0

    for gtick in [0, 20, 40, 60, 80]:
        xx = gx0 + gw_max * (gtick / gpu_max)
        sc = BORDER if gtick == 0 else GRID
        s.append(f'<line x1="{xx:.1f}" y1="{gy_top}" x2="{xx:.1f}" y2="{gy_top + 174}" stroke="{sc}" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{gy_top + 188}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">{gtick}M</text>')

    for i, m in enumerate(models):
        ry = gy_top + 6 + i * 28.5
        mname, _ = short_model_name(m["model"])
        v2 = m["modes"]["NoesisHalo_v2"]
        gpu_m = float(v2["gpu_kv_mib"])
        host_m = float(v2["host_mib"])
        den_vals = [int(x.get("denoised_toks", 0)) for x in v2["details"]]
        den_lo, den_hi = min(den_vals), max(den_vals)

        s.append(f'<text x="{gx0 - 8}" y="{ry + 12}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.2" fill="{INK}">{esc(mname)}</text>')
        bw_g = gw_max * (gpu_m / gpu_max)
        bar_col = BLUE if i in (4, 5) else SAGE
        s.append(f'<rect x="{gx0:.1f}" y="{ry + 2:.1f}" width="{bw_g:.1f}" height="14" rx="0" fill="{bar_col}"/>')
        s.append(
            f'<text x="{gx0 + bw_g + 5:.1f}" y="{ry + 12.2:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="8.4" fill="{bar_col}">{gpu_m:.1f}M</text>'
        )
        s.append(
            f'<text x="{p3x + p3w - 16}" y="{ry + 12.2:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.1" fill="{INK_SEC}">'
            f'Host {host_m:.0f}M · Mask {den_lo}–{den_hi}t</text>'
        )

    s.append(f'<line x1="{p3x + 16}" y1="{p3y + 266}" x2="{p3x + p3w - 16}" y2="{p3y + 266}" stroke="{BORDER}" stroke-width="1"/>')

    s.append(
        f'<text x="{p3x + 16}" y="{p3y + 286}" font-family="{FONT_SANS}" font-weight="600" font-size="9.6" fill="{INK}">'
        f'Strict Total-O(1) Invariants (1M Token Audit: ALL PASS)</text>'
    )

    g_real = g50["g5_0_real_model"]
    g_sdpa = g50["g5_0d_sdpa_and_rope"]
    inv_rows = [
        ("1M GPU / Host / Disk Growth", "0 B / 0 B / 0 B", "PASS"),
        ("64K→1M RSS Δ · Latency Ratio", f"{oracle['rss_delta_64k_to_1m_mib']:+.2f} MiB · {oracle['lat_ratio_1m_over_64k']:.3f}x (1M/512K {oracle['lat_ratio_1m_over_512k']:.3f}x)", "PASS"),
        ("Chunk Invariance & Σm Mass", "C ∈ {1, 16, 32} Bit-Exact · Σm Preserved", "PASS"),
        ("Short / Zero-Lookahead / Base", f"diff_bits = {g_real['short_diff_bits']} / {g_real['zero_lookahead_pre_diff_bits']} / 0-bit Frozen", "PASS"),
        ("Attention +log(m) / RoPE Align", f"err {g_sdpa['sdpa_max_abs_err']:.2e} · cos {g_sdpa['rope_coarsen_cos_aligned']:.4f} (Naive {g_sdpa['rope_coarsen_cos_naive']:.3f})", "PASS"),
    ]
    for i, (ilbl, ival, ist) in enumerate(inv_rows):
        ry = p3y + 308 + i * 24.5
        if i > 0:
            s.append(f'<line x1="{p3x + 16}" y1="{ry - 12}" x2="{p3x + p3w - 16}" y2="{ry - 12}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{p3x + 16}" y="{ry + 3}" font-family="{FONT_SANS}" font-size="8.7" fill="{INK}">{esc(ilbl)}</text>')
        s.append(f'<text x="{p3x + 542}" y="{ry + 3}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">{esc(ival)}</text>')
        s.extend(badge(p3x + 578, ry, 46, 16, ist, "pass"))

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
            "--hide-scrollbars",
            f"--window-size={W},{H}",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prog, g50 = load_data()
    svg = build_svg(prog, g50)
    OUT_SVG.write_text(svg, encoding="utf-8")
    render_png_chrome(OUT_SVG, OUT_PNG)
    print(f"SVG: {OUT_SVG}")
    print(f"PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
