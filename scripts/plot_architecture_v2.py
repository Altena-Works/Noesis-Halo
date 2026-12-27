#!/usr/bin/env python3
"""Generate pure-architecture Noesis-Halo v2 Strict Total-O(1) diagram (SVG + 2x PNG).

Measurement-free architectural specification diagram covering the latest v2 design:
  - Tier-0: Auto System-Prefix Pin (<=128) + Recall[512] + RecentRing[1024] with QA Boundary Denoising Mask
  - Tier-1: HostPyramidKV (R/M/L/D) + Layer A Inherited Context Header + Layer C 6+1 Soft Floor Tier-D
  - Tier-2: Layer B 2-Split 8-Way Table A (Structured) / Table B (General) + 4 Fixed Structured Registries
  - Tier-2.5: EpisodeGistBank (N_ep=256) + Optional SafeTensors Projector
  - Tier-3: CSR + Turn-Boundary Adaptive TBCR (Typed Channels + Triple Abstention incl. Speaker Swap)
  - Bundle & Native C++17 Core

White-base, sharp 0px corners (rx=0), monochrome-first with surgical low-saturation accents.
"""

from __future__ import annotations

import html
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "figures"
OUT_SVG = OUT_DIR / "architecture_noesis_halo_v2.svg"
OUT_PNG = OUT_DIR / "architecture_noesis_halo_v2.png"

W = 1560
H = 980

BG = "#FFFFFF"
SURFACE = "#F5F5F5"
BORDER = "#DCDCDC"
BORDER_DARK = "#999999"
INK = "#1A1A1A"
INK_SEC = "#636363"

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


def arrow_defs() -> str:
    return (
        "<defs>"
        '<marker id="arr-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{INK_SEC}"/></marker>'
        '<marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{BLUE}"/></marker>'
        '<marker id="arr-sage" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{SAGE}"/></marker>'
        '<marker id="arr-violet" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{VIOLET}"/></marker>'
        '<marker id="arr-orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{ORANGE}"/></marker>'
        "</defs>"
    )


def enclosure(x: float, y: float, w: float, h: float, tag: str, title: str, right: str, title_w: float) -> list[str]:
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{BG}" stroke="{BORDER_DARK}" stroke-width="1" stroke-dasharray="5,3"/>',
        f'<rect x="{x + 12}" y="{y - 10}" width="{title_w:.0f}" height="20" rx="0" fill="{BG}"/>',
        f'<text x="{x + 16}" y="{y + 4}" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">{esc(tag)}</text>',
        f'<text x="{x + 42}" y="{y + 4}" font-family="{FONT_SANS}" font-weight="500" font-size="11.5" fill="{INK}">{esc(title)}</text>',
        f'<text x="{x + w - 12}" y="{y + 18}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">{esc(right)}</text>',
    ]


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fill: str = BG,
    stroke: str = BORDER,
    accent: str | None = None,
    badge: str | None = None,
    line_h: float = 15.5,
) -> list[str]:
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
    ]
    if accent:
        out.append(f'<rect x="{x}" y="{y}" width="3.5" height="{h}" rx="0" fill="{accent}"/>')
    tx = x + (13 if accent else 11)
    out.append(
        f'<text x="{tx}" y="{y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.3" fill="{INK}">{esc(title)}</text>'
    )
    if badge:
        bw = len(badge) * 6.0 + 12
        out.append(f'<rect x="{x + w - bw - 8:.1f}" y="{y + 7}" width="{bw:.1f}" height="17" rx="0" fill="{SURFACE}" stroke="{BORDER}" stroke-width="0.8"/>')
        out.append(f'<text x="{x + w - bw/2 - 8:.1f}" y="{y + 18.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.4" font-weight="600" fill="{accent or INK_SEC}">{esc(badge)}</text>')
    for i, ln in enumerate(lines):
        out.append(
            f'<text x="{tx}" y="{y + 38 + i * line_h:.1f}" font-family="{FONT_MONO}" font-size="9.1" fill="{INK_SEC}">{esc(ln)}</text>'
        )
    return out


def build_svg() -> str:
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        arrow_defs(),
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="{BG}"/>',
    ]

    # Header + Pure Typographic Structural Invariant Strip (no benchmark numbers)
    s.append(
        f'<text x="32" y="36" font-family="{FONT_MONO}" font-size="9.8" fill="{INK_SEC}" letter-spacing="0.7">'
        f'ARCHITECTURE · NOESIS-HALO v2 · STRICT TOTAL-O(1) + 6+1 TYPED DICTIONARY · MITNC-1.0</text>'
    )
    s.append(
        f'<text x="32" y="72" font-family="{FONT_TITLE}" font-weight="300" font-size="26.5" fill="{INK}">'
        f'Noesis-Halo v2 — 5-Tier Strict Total-O(1) Architecture</text>'
    )

    kpis = [
        ("0-bit", "Backbone & Short"),
        ("O(1)", "GPU · Host · Step"),
        ("6 + 1", "Soft-Floor Dict"),
        ("0 B", "Disk & Growth"),
    ]
    kx0, kstep = 970, 142
    for i, (v, l) in enumerate(kpis):
        kx = kx0 + i * kstep
        if i > 0:
            s.append(f'<line x1="{kx - 14}" y1="30" x2="{kx - 14}" y2="78" stroke="{BORDER}" stroke-width="1"/>')
        col = BLUE if i in (1, 2) else (SAGE if i == 0 else INK)
        s.append(f'<text x="{kx}" y="56" font-family="{FONT_MONO}" font-weight="600" font-size="19.5" fill="{col}">{esc(v)}</text>')
        s.append(f'<text x="{kx}" y="75" font-family="{FONT_SANS}" font-size="9.8" fill="{INK_SEC}">{esc(l)}</text>')

    s.append(f'<line x1="32" y1="94" x2="{W - 32}" y2="94" stroke="{INK}" stroke-width="1"/>')

    # =========================================================================
    # (a) TIER-0: GPU WORKING DESK & FROZEN BACKBONE
    # =========================================================================
    s.extend(enclosure(32, 136, 1496, 174, "(a)", "Tier-0: GPU Working Desk & Frozen Backbone", "STRICT O(1) GPU VRAM · 0-BIT WEIGHTS", 312))

    s.extend(box(
        52, 166, 232, 124,
        "Input Token Stream",
        [
            "T → ∞ (Unbounded Stream)",
            "Chunk C ∈ {1, 4, 16, 32}",
            "Fixed Token Ring (W+P+64)",
            "Auto System-Prefix Detect",
            "T <= W: 0-bit exact bypass",
        ],
        fill=SURFACE, stroke=BORDER,
    ))

    s.extend(box(
        334, 166, 332, 124,
        "Frozen LLM Backbone",
        [
            "Read-only hooks + Cache API",
            "0-bit SHA-256 unchanged weights",
            "SWA / Linear / SSM: native bypass",
            "Global Attn (Lg): Tier-0 Cache",
            "70%-depth h_t tap (zero recompute)",
        ],
        fill=BG, stroke=INK_SEC, accent=INK, badge="0-BIT FROZEN",
    ))

    gx, gy, gw, gh = 716, 166, 792, 124
    s.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>')
    s.append(f'<text x="{gx + 14}" y="{gy + 21}" font-family="{FONT_SANS}" font-weight="600" font-size="11.3" fill="{INK}">Tier-0: StrictO1PyramidLayer (Fixed GPU Working Desk · Global Layers Only)</text>')
    s.append(
        f'<text x="{gx + gw - 12}" y="{gy + 20}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.0" font-weight="600" fill="{BLUE}">'
        f'Fixed Slots: S_eff+K+W (<=1,664) / Global Layer</text>'
    )

    sy = gy + 34
    # Sink + Auto System Prefix Pin
    s.append(f'<rect x="{gx + 14}" y="{sy}" width="150" height="44" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.1"/>')
    s.append(f'<text x="{gx + 89}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.6" fill="{INK}">Sink / SysPin</text>')
    s.append(f'<text x="{gx + 89}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.5" fill="{SAGE}">S=4 · Auto &lt;=128</text>')

    # Recall Window
    s.append(f'<rect x="{gx + 170}" y="{sy}" width="246" height="44" rx="0" fill="{BG}" stroke="{BLUE}" stroke-width="1.2"/>')
    s.append(f'<text x="{gx + 293}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.8" fill="{BLUE}">Recall Window (K = 512)</text>')
    s.append(f'<text x="{gx + 293}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_SEC}">FP32 RoPE + +log(m_r) Mask</text>')

    # Recent Ring + QA Boundary Denoise Mask
    s.append(f'<rect x="{gx + 422}" y="{sy}" width="356" height="44" rx="0" fill="{BG}" stroke="{BORDER_DARK}" stroke-width="1"/>')
    s.append(f'<text x="{gx + 600}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.8" fill="{INK}">Recent Ring (W = 1,024) + Boundary Denoise</text>')
    s.append(f'<text x="{gx + 600}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.5" fill="{INK_SEC}">Live KV · Masks Unrelated Past on QA Boundary (0 B)</text>')

    s.append(f'<rect x="{gx + 14}" y="{gy + 88}" width="{gw - 28}" height="24" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>')
    s.append(
        f'<text x="{gx + 24}" y="{gy + 103.5}" font-family="{FONT_MONO}" font-size="8.9" fill="{INK_SEC}">'
        f'Shared Scratch Mask [1, Hq, C_max, kv_max] · Post-Softcap +log(m_r) + RecentRing Denoise · Zero-Lookahead CSR</text>'
    )

    s.append(f'<line x1="284" y1="228" x2="334" y2="228" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')
    s.append(f'<line x1="666" y1="228" x2="716" y2="228" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')

    # =========================================================================
    # (b) FIXED-SIZE HOST RAM MEMORY SUBSYSTEMS (TIER-1 / TIER-2 / TIER-2.5)
    # =========================================================================
    host_tag = "PRE-ALLOCATED CONTIGUOUS ARRAYS · 0 B GROWTH · 0 B DISK"
    s.extend(enclosure(32, 358, 1496, 294, "(b)", "Host RAM Memory Bank — Layer A/B/C 6+1 Typed Architecture", host_tag, 412))

    # --- Tier-1: HostPyramidKV ---
    t1x, t1y, t1w, t1h = 52, 386, 566, 248
    s.append(f'<rect x="{t1x}" y="{t1y}" width="{t1w}" height="{t1h}" rx="0" fill="{BG}" stroke="{SAGE}" stroke-width="1.1"/>')
    s.append(f'<rect x="{t1x}" y="{t1y}" width="3.5" height="{t1h}" rx="0" fill="{SAGE}"/>')
    s.append(f'<text x="{t1x + 14}" y="{t1y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.3" fill="{INK}">Tier-1: HostPyramidKV (N_tot = 2,048 blk × P=16)</text>')
    s.append(f'<text x="{t1x + t1w - 10}" y="{t1y + 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" fill="{SAGE}">Asym INT8 K/V · Host +0 B</text>')

    tiers = [
        ("Tier-R (1×)", "256 blk · Raw FIFO Evictions (m = 1)", "4K tok", SURFACE, BORDER_DARK),
        ("Tier-M (4×)", "512 blk · Phase-Aligned FP32 RoPE Ward Coarsen", "32K tok", SAGE_BG, SAGE),
        ("Tier-L (16×)", "1,024 blk · Macro Prototypes + Symm Redundancy", "262K+ tok", SAGE_BG, SAGE),
    ]
    for i, (tn, desc, span, tf, ts) in enumerate(tiers):
        ry = t1y + 30 + i * 31.5
        s.append(f'<rect x="{t1x + 14}" y="{ry:.1f}" width="{t1w - 28}" height="25.5" rx="0" fill="{tf}" stroke="{ts}" stroke-width="0.9"/>')
        s.append(f'<text x="{t1x + 22}" y="{ry + 16.0:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="9.2" fill="{INK}">{esc(tn)}</text>')
        s.append(f'<text x="{t1x + 126}" y="{ry + 16.0:.1f}" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_SEC}">{esc(desc)}</text>')
        s.append(f'<text x="{t1x + t1w - 22}" y="{ry + 16.0:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.9" fill="{INK}">{esc(span)}</text>')

    # Layer C: Tier-D 6+1 Soft Floor + Elastic Spillover box
    dy = t1y + 126
    dw = t1w - 28
    s.append(f'<rect x="{t1x + 14}" y="{dy}" width="{dw}" height="68" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.1"/>')
    s.append(f'<text x="{t1x + 22}" y="{dy + 15}" font-family="{FONT_MONO}" font-weight="600" font-size="9.2" fill="{INK}">Layer C · Tier-D (256 blk, 1× Pin): 6+1 Soft Floor + Elastic Spillover</text>')
    s.append(f'<text x="{t1x + 14 + dw - 8}" y="{dy + 15}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.6" fill="{BLUE}">T → ∞</text>')

    # Proportional 7-segment Soft Floor bar (sum = 256)
    segs = [
        ("DIR", 24, ORANGE_BG, ORANGE),
        ("SPK", 24, VIOLET_BG, VIOLET),
        ("CODE", 48, BLUE_BG, BLUE),
        ("ENT", 48, SURFACE, INK),
        ("DEC", 48, SAGE_BG, SAGE),
        ("ANC", 24, SURFACE, INK_SEC),
        ("ELASTIC", 40, BG, BORDER_DARK),
    ]
    bar_x = t1x + 22
    bar_y = dy + 23
    bar_w = dw - 16
    bar_h = 27
    cx_seg = bar_x
    for idx_s, (slbl, sval, sbg, sfg) in enumerate(segs):
        sw = bar_w * (sval / 256.0)
        s.append(f'<rect x="{cx_seg:.1f}" y="{bar_y}" width="{sw:.1f}" height="{bar_h}" rx="0" fill="{sbg}" stroke="{sfg}" stroke-width="0.9"/>')
        s.append(f'<text x="{cx_seg + sw/2:.1f}" y="{bar_y + 11.5}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.0" fill="{sfg}">{slbl}</text>')
        s.append(f'<text x="{cx_seg + sw/2:.1f}" y="{bar_y + 22.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" fill="{INK_SEC}">{sval}</text>')
        cx_seg += sw
    s.append(f'<text x="{t1x + 22}" y="{dy + 62}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">O(1) Replacement: Below-floor class never evicted; surplus auto-lends to busy classes</text>')

    # Layer A: Per-Block Inherited Context Header strip
    ay = t1y + 201
    s.append(f'<rect x="{t1x + 14}" y="{ay}" width="{dw}" height="36" rx="0" fill="{SURFACE}" stroke="{BORDER_DARK}" stroke-width="0.9"/>')
    s.append(f'<text x="{t1x + 22}" y="{ay + 14}" font-family="{FONT_MONO}" font-weight="600" font-size="8.8" fill="{INK}">Layer A · Per-Block Inherited Context Header (~16 KB fixed, seals at 16-tok boundary)</text>')
    s.append(f'<text x="{t1x + 22}" y="{ay + 28}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">block_speaker_id[N] · block_scope_id[N] · block_anchor_id[N] · block_dict_mask[N] (6-bit)</text>')

    # --- Tier-2: BoundedIdentifierDict (Layer B) ---
    t2x, t2y, t2w, t2h = 638, 386, 466, 248
    s.append(f'<rect x="{t2x}" y="{t2y}" width="{t2w}" height="{t2h}" rx="0" fill="{BG}" stroke="{BORDER_DARK}" stroke-width="1.1"/>')
    s.append(f'<rect x="{t2x}" y="{t2y}" width="3.5" height="{t2h}" rx="0" fill="{ORANGE}"/>')
    s.append(f'<text x="{t2x + 14}" y="{t2y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.3" fill="{INK}">Tier-2: BoundedIdentifierDict (Layer B)</text>')
    bw_t2 = 86
    s.append(f'<rect x="{t2x + t2w - bw_t2 - 8}" y="{t2y + 7}" width="{bw_t2}" height="17" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="0.8"/>')
    s.append(f'<text x="{t2x + t2w - bw_t2/2 - 8}" y="{t2y + 18.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{ORANGE}">PURE RAM O(1)</text>')

    # Sub-box 1: 2-Split 8-Way Inverted Index
    s.append(f'<rect x="{t2x + 14}" y="{t2y + 30}" width="{t2w - 28}" height="82" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="0.9"/>')
    s.append(f'<text x="{t2x + 22}" y="{t2y + 45}" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{INK}">2-Split 8-Way Set-Associative Inverted Index (Isolated)</text>')
    s.append(f'<rect x="{t2x + 22}" y="{t2y + 52}" width="{(t2w - 50)/2:.1f}" height="52" rx="0" fill="{BG}" stroke="{ORANGE}" stroke-width="0.9"/>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 66}" font-family="{FONT_MONO}" font-weight="600" font-size="8.6" fill="{ORANGE}">Table A · Structured</text>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 80}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">8,192 keys × 24 posts</text>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 94}" font-family="{FONT_MONO}" font-size="8.0" fill="{INK_SEC}">Anchor-Dispersed (&lt;=2/sess)</text>')

    tb_x = t2x + 22 + (t2w - 50)/2 + 6
    s.append(f'<rect x="{tb_x:.1f}" y="{t2y + 52}" width="{(t2w - 50)/2:.1f}" height="52" rx="0" fill="{SURFACE}" stroke="{BORDER_DARK}" stroke-width="0.9"/>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 66}" font-family="{FONT_MONO}" font-weight="600" font-size="8.6" fill="{INK}">Table B · General</text>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 80}" font-family="{FONT_MONO}" font-size="8.2" fill="{INK_SEC}">8,192 keys × 16 posts</text>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 94}" font-family="{FONT_MONO}" font-size="8.0" fill="{INK_SEC}">Stems + CJK + Token IDs</text>')

    # Sub-box 2: 4 Fixed Structured Registries
    s.append(f'<rect x="{t2x + 14}" y="{t2y + 120}" width="{t2w - 28}" height="74" rx="0" fill="{SURFACE}" stroke="{BORDER_DARK}" stroke-width="0.9"/>')
    s.append(f'<text x="{t2x + 22}" y="{t2y + 135}" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{INK}">4 Fixed Structured Registries (~100 KB · Zero Dynamic Dict)</text>')
    regs = [
        ("Speaker", "N = 64", "Zero IDF decay", VIOLET),
        ("Scope/Code", "N = 128", "Def blocks[8]", BLUE),
        ("Directive", "N = 64", "O(64) policy scan", ORANGE),
        ("Anchor", "N = 128", "Date/Sess ring", SAGE),
    ]
    rw = (t2w - 44 - 18) / 4.0
    for ri, (rn, rc, rd, rcol) in enumerate(regs):
        rx_r = t2x + 22 + ri * (rw + 6)
        s.append(f'<rect x="{rx_r:.1f}" y="{t2y + 142}" width="{rw:.1f}" height="44" rx="0" fill="{BG}" stroke="{rcol}" stroke-width="0.9"/>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 155}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.3" fill="{rcol}">{rn}</text>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 167}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.0" fill="{INK}">{rc}</text>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 179}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.4" fill="{INK_SEC}">{rd}</text>')

    # Bottom footer inside Tier-2
    s.append(f'<text x="{t2x + 14}" y="{t2y + 212}" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_SEC}">O(1) Generation Check (zero GC): post_gen != block_gen[b] -&gt; stale</text>')
    s.append(f'<text x="{t2x + 14}" y="{t2y + 228}" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_SEC}">2-bit Belief State: Active (01) / Superseded (10) / Revoked (11, -∞)</text>')

    # --- Tier-2.5: EpisodeGistBank ---
    s.extend(box(
        1124, 386, 384, 248,
        "Tier-2.5: EpisodeGistBank",
        [
            "Fixed N_ep = 256 Causal Episodes",
            "  Online Topic-Boundary Segmentation",
            "  Centroid + Head/Tail + dir=(t - h)",
            "  16 Mechanical Stems + 4 Date Anchors",
            "",
            "Optional SafeTensors Topic Projector:",
            "  70%-depth h_t -> Whitened Unit Sphere",
            "  Namespace: noesis_halo_gist.*",
            "  Auto zero-param fallback when absent",
            "",
            "Strictly O(1) RAM & Chunk-Invariant",
            "  0-bit backbone · 0 B disk spill",
        ],
        fill=VIOLET_BG, stroke=VIOLET, accent=VIOLET, badge="EPISODE CH-D", line_h=16.5,
    ))

    # =========================================================================
    # (c) TIER-3 CONTROLLER & (d) PORTABLE BUNDLE / C++17 RUNTIME
    # =========================================================================
    s.extend(enclosure(32, 696, 1028, 254, "(c)", "Tier-3: TBCRStrictO1Controller", "W=1024 · S_eff<=128 · K=512 · SINGLE-CONFIG", 242))

    s.extend(box(
        52, 728, 300, 204,
        "Path 1: Continuous Stream (CSR)",
        [
            "Zero-Lookahead Staircase Mask",
            "  0-bit future-perturbation exact",
            "Z_local-Calibrated GQA Voting",
            "  + 0.85^age recency decay",
            "  + attn.scaling / softcap parity",
            "2-Stage Quest Upper-Bound Select",
            "  No re-encoding, O(1) scan cap",
            "",
            "Short T <= W: 0-bit native bypass",
            "Multiplicity Conservation: +log(m)",
        ],
        fill=SURFACE, stroke=BORDER_DARK, accent=SAGE, badge="LM / STREAM", line_h=16.0,
    ))

    s.extend(box(
        372, 728, 668, 204,
        "Path 2: Turn-Boundary Adaptive TBCR (6-Step Typed Pipeline)",
        [
            "1. 4-Ch RRF (Lex/SemCtx+GS/Quest/Ep) + Typed Channels (Dir/Spk/Scope/Anc)",
            "2. Speaker-Masked Event Query (q_ev) + Candidate-Pool IDF + Echo Filter",
            "3. Dedup (D>R>M>L) + Cont-Page Supersession + 2-bit Belief (Revoked = -∞)",
            "4. Triple Abstention Gate (ALWAYS-ON): Rel Floor + Code/NL + Speaker Swap",
            "   -> speaker_counterfactual_swap blocks cross-speaker misattribution",
            "5. Adaptive Peaked/Flat-Hybrid + Submodular Uncovered MMR + Anchor Headers",
            "6. QA Boundary RecentRing Denoise Mask + Contiguous-Run FP32 RoPE Rephase",
            "   -> Loads Selected KV to Recall[512] & Masks Unrelated RecentRing (0 B)",
            "   Per-Turn EMA Continuity + Implicit & Explicit Revision Handling",
        ],
        fill=BLUE_BG, stroke=BLUE, accent=BLUE, badge="QA / DEV / CHAT", line_h=17.0,
    ))

    s.extend(enclosure(1082, 696, 446, 254, "(d)", "Bundle & Native C++17", "SAFETENSORS · LLAMA.CPP", 198))
    s.extend(box(
        1102, 728, 406, 94,
        "Standalone Retrofit Bundle",
        [
            "0-bit unchanged upstream SafeTensors shards",
            "noesis_halo.safetensors + adapter config (MITNC-1.0)",
            "Atomic os.replace + SHA-256 integrity verification",
        ],
        fill=BG, stroke=BORDER_DARK, accent=VIOLET, line_h=16.5,
    ))
    s.extend(box(
        1102, 836, 406, 96,
        "llama.cpp-noesis C++17 Core",
        [
            "Zero-dependency C++17 HostPyramid + TBCR",
            "O(1) SafeTensors header seek-loader",
            "30B INT4 Hybrid Out-of-Core (OOC) compatible",
        ],
        fill=SURFACE, stroke=BORDER_DARK, accent=SAGE, line_h=16.5,
    ))

    # =========================================================================
    # ORTHOGONAL INTER-TIER ARROWS
    # =========================================================================
    # Input Stream -> Tier-2 Typed Extractors
    s.append(f'<path d="M 168 290 L 168 324 L 870 324 L 870 386" fill="none" stroke="{ORANGE}" stroke-width="1.25" marker-end="url(#arr-orange)"/>')
    s.append(f'<rect x="184" y="314" width="278" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="323" y="326.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" fill="{ORANGE}">6-Class Extractors (Dir/Spk/Code/Ent/Dec/Anc)</text>')

    # Tier-0 RecentRing -> Tier-1 HostPyramidKV eviction
    s.append(f'<path d="M 1260 290 L 1260 336 L 460 336 L 460 386" fill="none" stroke="{SAGE}" stroke-width="1.5" marker-end="url(#arr-sage)"/>')
    s.append(f'<rect x="612" y="326" width="224" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="724" y="338.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" font-weight="600" fill="{SAGE}">Evict 16-tok sealed page (Layer A seal)</text>')

    # Backbone 70%-depth hidden -> Tier-2.5 EpisodeGistBank
    s.append(f'<path d="M 500 290 L 500 348 L 1240 348 L 1240 386" fill="none" stroke="{VIOLET}" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arr-violet)"/>')
    s.append(f'<rect x="960" y="338" width="194" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="1057" y="350.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.7" fill="{VIOLET}">70%-depth hidden + text</text>')

    # Bidirectional Tier-1 <-> Tier-2
    s.append(f'<line x1="618" y1="510" x2="638" y2="510" stroke="{INK_SEC}" stroke-width="1.3" marker-start="url(#arr-ink)" marker-end="url(#arr-ink)"/>')

    # Tier-1 -> Tier-3 CSR & TBCR
    s.append(f'<path d="M 290 634 L 290 712 L 202 712 L 202 728" fill="none" stroke="{SAGE}" stroke-width="1.4" marker-end="url(#arr-sage)"/>')
    s.append(f'<path d="M 480 634 L 480 728" fill="none" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')

    # Tier-2 -> Tier-3 TBCR (routed cleanly left of Tier-3 right-aligned tag)
    s.append(f'<path d="M 700 634 L 700 728" fill="none" stroke="{ORANGE}" stroke-width="1.3" marker-end="url(#arr-orange)"/>')

    # Tier-2.5 -> Tier-3 TBCR (routed cleanly left of Tier-3 right-aligned tag)
    s.append(f'<path d="M 1220 634 L 1220 674 L 760 674 L 760 728" fill="none" stroke="{VIOLET}" stroke-width="1.4" marker-end="url(#arr-violet)"/>')

    # Tier-2.5 <-> Bundle
    s.append(f'<path d="M 1340 634 L 1340 728" fill="none" stroke="{VIOLET}" stroke-width="1.3" stroke-dasharray="3,2" marker-start="url(#arr-violet)" marker-end="url(#arr-violet)"/>')

    # Tier-3 TBCR -> Tier-0 Recall[512] + RecentRing Denoise feedback bus
    s.append(f'<path d="M 620 728 L 620 674 L 14 674 L 14 112 L 1009 112 L 1009 166" fill="none" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arr-blue)"/>')
    s.append(f'<rect x="330" y="103" width="440" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="550" y="115.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.9" font-weight="600" fill="{BLUE}">Selected KV + FP32 RoPE + +log(m_r) → Recall[512] &amp; Denoise Mask</text>')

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
        html_path = Path(td) / "arch.html"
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
    svg = build_svg()
    OUT_SVG.write_text(svg, encoding="utf-8")
    render_png_chrome(OUT_SVG, OUT_PNG)
    print(f"SVG: {OUT_SVG}")
    print(f"PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
