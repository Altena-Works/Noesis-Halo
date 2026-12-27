#!/usr/bin/env python3
"""Generate CNS publication-grade Noesis-Halo v2 Strict Total-O(1) Architecture Figure (SVG + 2x PNG).

Follows Cell/Nature/Science (cns-paper-figure-gallery) conventions:
  - White #FFFFFF canvas, sharp 0px corners (rx=0), colorblind-safe Nature palette
  - Bold lowercase panel labels (a, b, c, d), zero dashboard card chrome
  - Light-weight main title (font-weight=300), pure typographic KPI strip
  - Orthogonal dataflow routing with white knockout halos and zero edge collisions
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

# CNS Curated Nature Colorblind-Safe Palette (monochrome-first + surgical low-saturation accents)
BG = "#FFFFFF"
SURFACE = "#F6F7F9"
RULE = "#D4D8DF"
RULE_DARK = "#8C939D"
INK = "#1A1A1A"
INK_SEC = "#4E5560"
INK_MUTED = "#78808A"

BLUE = "#295C8F"       # Hero / Tier-0 / Recall Bus (Nature deep blue)
BLUE_BG = "#EBF1F8"
TEAL = "#2E7D63"       # Tier-1 / Eviction / Parity (Nature muted teal-green)
TEAL_BG = "#EAF4F0"
TERRA = "#C4553A"      # Tier-2 / Structured Index / Policy (Nature terracotta)
TERRA_BG = "#FBEFEA"
PLUM = "#6A5A9E"       # Tier-2.5 / Topic Bank / Speaker (muted indigo-plum)
PLUM_BG = "#F1EEF8"

FONT_TITLE = "'Segoe UI Light', 'Helvetica Neue', Arial, sans-serif"
FONT_SANS = "'Helvetica Neue', Arial, 'Segoe UI', sans-serif"
FONT_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def arrow_defs() -> str:
    return (
        "<defs>"
        '<marker id="arr-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.6 L 10 5 L 0 8.4 z" fill="{INK_SEC}"/></marker>'
        '<marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.6 L 10 5 L 0 8.4 z" fill="{BLUE}"/></marker>'
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.6 L 10 5 L 0 8.4 z" fill="{TEAL}"/></marker>'
        '<marker id="arr-plum" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.6 L 10 5 L 0 8.4 z" fill="{PLUM}"/></marker>'
        '<marker id="arr-terra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.6 L 10 5 L 0 8.4 z" fill="{TERRA}"/></marker>'
        "</defs>"
    )


def enclosure(
    x: float,
    y: float,
    w: float,
    h: float,
    panel_letter: str,
    title: str,
    right: str,
    title_w: float,
) -> list[str]:
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{BG}" stroke="{RULE_DARK}" stroke-width="0.95" stroke-dasharray="4,3"/>',
        f'<rect x="{x + 10}" y="{y - 11}" width="{title_w:.0f}" height="22" rx="0" fill="{BG}"/>',
        f'<text x="{x + 15}" y="{y + 5}" font-family="{FONT_SANS}" font-weight="700" font-size="15.5" fill="{INK}">{esc(panel_letter)}</text>',
        f'<text x="{x + 34}" y="{y + 4}" font-family="{FONT_SANS}" font-weight="500" font-size="11.8" fill="{INK}">{esc(title)}</text>',
        f'<text x="{x + w - 12}" y="{y + 17}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_MUTED}">{esc(right)}</text>',
    ]


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fill: str = BG,
    stroke: str = RULE,
    accent: str | None = None,
    right_tag: str | None = None,
    line_h: float = 15.5,
) -> list[str]:
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
    ]
    if accent:
        out.append(f'<rect x="{x}" y="{y}" width="3" height="{h}" rx="0" fill="{accent}"/>')
    tx = x + (13 if accent else 11)
    out.append(
        f'<text x="{tx}" y="{y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.1" fill="{INK}">{esc(title)}</text>'
    )
    if right_tag:
        out.append(
            f'<text x="{x + w - 10}" y="{y + 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.3" font-weight="600" fill="{accent or INK_MUTED}">{esc(right_tag)}</text>'
        )
    for i, ln in enumerate(lines):
        out.append(
            f'<text x="{tx}" y="{y + 38 + i * line_h:.1f}" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">{esc(ln)}</text>'
        )
    return out


def build_svg() -> str:
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        arrow_defs(),
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="{BG}"/>',
    ]

    # Header + Pure Typographic Structural Invariant Strip
    s.append(
        f'<text x="32" y="32" font-family="{FONT_MONO}" font-size="9.2" fill="{INK_MUTED}" letter-spacing="0.6">'
        f'SYSTEM ARCHITECTURE · NOESIS-HALO v2 · STRICT TOTAL-O(1) + 6+1 TYPED MEMORY</text>'
    )
    s.append(
        f'<text x="32" y="68" font-family="{FONT_TITLE}" font-weight="300" font-size="26" fill="{INK}">'
        f'Noesis-Halo v2 — Five-Tier Strict Total-O(1) Memory Architecture</text>'
    )

    kpis = [
        ("0-bit", "Frozen backbone"),
        ("O(1)", "GPU · Host · Step"),
        ("6 + 1", "Soft-floor classes"),
        ("0 B", "Disk &amp; growth"),
    ]
    kx0, kstep = 974, 140
    for i, (v, l) in enumerate(kpis):
        kx = kx0 + i * kstep
        if i > 0:
            s.append(f'<line x1="{kx - 14}" y1="28" x2="{kx - 14}" y2="75" stroke="{RULE}" stroke-width="0.9"/>')
        col = BLUE if i in (1, 2) else (TEAL if i == 0 else INK)
        s.append(f'<text x="{kx}" y="53" font-family="{FONT_MONO}" font-weight="600" font-size="18.8" fill="{col}">{v}</text>')
        s.append(f'<text x="{kx}" y="71" font-family="{FONT_SANS}" font-size="9.5" fill="{INK_SEC}">{l}</text>')

    s.append(f'<line x1="32" y1="90" x2="{W - 32}" y2="90" stroke="{INK}" stroke-width="1.2"/>')

    # =========================================================================
    # a — TIER-0: GPU WORKING DESK & FROZEN BACKBONE
    # =========================================================================
    s.extend(enclosure(32, 134, 1496, 174, "a", "Tier-0: GPU working desk and frozen backbone", "Strict O(1) GPU VRAM · 0-bit weights", 322))

    s.extend(box(
        52, 164, 232, 124,
        "Input Token Stream",
        [
            "T -> inf (unbounded stream)",
            "Chunk C in {1, 4, 16, 32}",
            "Fixed token ring (W + P + 64)",
            "Auto system-prefix detection",
            "T <= W: 0-bit exact bypass",
        ],
        fill=SURFACE, stroke=RULE,
    ))

    s.extend(box(
        334, 164, 332, 124,
        "Frozen LLM Backbone",
        [
            "Read-only hooks + Cache API",
            "0-bit SHA-256 unchanged weights",
            "SWA / Linear / SSM: native bypass",
            "Global Attn (Lg): Tier-0 Cache",
            "70%-depth h_t tap (zero recompute)",
        ],
        fill=BG, stroke=RULE_DARK, accent=INK, right_tag="0-BIT FROZEN",
    ))

    gx, gy, gw, gh = 716, 164, 792, 124
    s.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.15"/>')
    s.append(f'<text x="{gx + 14}" y="{gy + 21}" font-family="{FONT_SANS}" font-weight="600" font-size="11.1" fill="{INK}">Tier-0: Fixed GPU Working Desk (Global Attention Layers Only)</text>')
    s.append(
        f'<text x="{gx + gw - 12}" y="{gy + 20}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{BLUE}">'
        f'Fixed slots: S_eff + K + W (<=1,664) / layer</text>'
    )

    sy = gy + 34
    s.append(f'<rect x="{gx + 14}" y="{sy}" width="150" height="44" rx="0" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="1"/>')
    s.append(f'<text x="{gx + 89}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.4" fill="{INK}">Sink / SysPin</text>')
    s.append(f'<text x="{gx + 89}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.3" fill="{TEAL}">S = 4 · Auto &lt;= 128</text>')

    s.append(f'<rect x="{gx + 170}" y="{sy}" width="246" height="44" rx="0" fill="{BG}" stroke="{BLUE}" stroke-width="1.15"/>')
    s.append(f'<text x="{gx + 293}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.6" fill="{BLUE}">Recall Window (K = 512)</text>')
    s.append(f'<text x="{gx + 293}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">FP32 RoPE · +log(m_r) mask</text>')

    s.append(f'<rect x="{gx + 422}" y="{sy}" width="356" height="44" rx="0" fill="{BG}" stroke="{RULE_DARK}" stroke-width="1"/>')
    s.append(f'<text x="{gx + 600}" y="{sy + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="9.5" fill="{INK}">Recent Ring (W = 1,024) + Boundary Denoise</text>')
    s.append(f'<text x="{gx + 600}" y="{sy + 33}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.3" fill="{INK_SEC}">Live KV · Masks unrelated past on QA turn (0 B)</text>')

    s.append(f'<rect x="{gx + 14}" y="{gy + 88}" width="{gw - 28}" height="24" rx="0" fill="{BG}" stroke="{RULE}" stroke-width="0.9"/>')
    s.append(
        f'<text x="{gx + 24}" y="{gy + 103.5}" font-family="{FONT_MONO}" font-size="8.7" fill="{INK_SEC}">'
        f'Shared scratch mask [1, Hq, C_max, kv_max] · Post-softcap +log(m_r) + boundary denoise · Zero-lookahead</text>'
    )

    s.append(f'<line x1="284" y1="226" x2="334" y2="226" stroke="{INK_SEC}" stroke-width="1.25" marker-end="url(#arr-ink)"/>')
    s.append(f'<line x1="666" y1="226" x2="716" y2="226" stroke="{INK_SEC}" stroke-width="1.25" marker-end="url(#arr-ink)"/>')

    # =========================================================================
    # b — HOST RAM MEMORY BANK (TIER-1 / TIER-2 / TIER-2.5)
    # =========================================================================
    s.extend(enclosure(32, 356, 1496, 294, "b", "Host RAM memory bank — 6+1 typed hierarchical store", "Pre-allocated contiguous arrays · 0 B growth · 0 B disk", 392))

    # Tier-1: Hierarchical KV Bank
    t1x, t1y, t1w, t1h = 52, 384, 566, 248
    s.append(f'<rect x="{t1x}" y="{t1y}" width="{t1w}" height="{t1h}" rx="0" fill="{BG}" stroke="{TEAL}" stroke-width="1.05"/>')
    s.append(f'<rect x="{t1x}" y="{t1y}" width="3" height="{t1h}" rx="0" fill="{TEAL}"/>')
    s.append(f'<text x="{t1x + 14}" y="{t1y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.1" fill="{INK}">Tier-1: Hierarchical KV Bank (N_tot = 2,048 blk × P = 16)</text>')
    s.append(f'<text x="{t1x + t1w - 10}" y="{t1y + 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.4" fill="{TEAL}">Asym INT8 K/V · +0 B</text>')

    tiers = [
        ("Raw (1×)", "256 blk · Uncompressed FIFO evictions (m = 1)", "4K tok", SURFACE, RULE_DARK),
        ("Mid-Term (4×)", "512 blk · Phase-aligned FP32 RoPE coarsening", "32K tok", TEAL_BG, TEAL),
        ("Long-Term (16×)", "1,024 blk · Macro prototypes + multiplicity", "262K+ tok", TEAL_BG, TEAL),
    ]
    for i, (tn, desc, span, tf, ts) in enumerate(tiers):
        ry = t1y + 30 + i * 31.5
        s.append(f'<rect x="{t1x + 14}" y="{ry:.1f}" width="{t1w - 28}" height="25.5" rx="0" fill="{tf}" stroke="{ts}" stroke-width="0.85"/>')
        s.append(f'<text x="{t1x + 22}" y="{ry + 16.0:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{INK}">{esc(tn)}</text>')
        s.append(f'<text x="{t1x + 126}" y="{ry + 16.0:.1f}" font-family="{FONT_MONO}" font-size="8.6" fill="{INK_SEC}">{esc(desc)}</text>')
        s.append(f'<text x="{t1x + t1w - 22}" y="{ry + 16.0:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.7" fill="{INK}">{esc(span)}</text>')

    dy = t1y + 126
    dw = t1w - 28
    s.append(f'<rect x="{t1x + 14}" y="{dy}" width="{dw}" height="68" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.05"/>')
    s.append(f'<text x="{t1x + 22}" y="{dy + 15}" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{INK}">Pinned Verbatim Bank (256 blk, 1×): 6+1 Soft Floor + Elastic Pool</text>')
    s.append(f'<text x="{t1x + 14 + dw - 8}" y="{dy + 15}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="8.5" fill="{BLUE}">T → ∞</text>')

    segs = [
        ("DIR", 24, TERRA_BG, TERRA),
        ("SPK", 24, PLUM_BG, PLUM),
        ("CODE", 48, BLUE_BG, BLUE),
        ("ENT", 48, SURFACE, INK),
        ("DEC", 48, TEAL_BG, TEAL),
        ("ANC", 24, SURFACE, INK_SEC),
        ("ELASTIC", 40, BG, RULE_DARK),
    ]
    bar_x = t1x + 22
    bar_y = dy + 23
    bar_w = dw - 16
    bar_h = 27
    cx_seg = bar_x
    for slbl, sval, sbg, sfg in segs:
        sw = bar_w * (sval / 256.0)
        s.append(f'<rect x="{cx_seg:.1f}" y="{bar_y}" width="{sw:.1f}" height="{bar_h}" rx="0" fill="{sbg}" stroke="{sfg}" stroke-width="0.85"/>')
        s.append(f'<text x="{cx_seg + sw/2:.1f}" y="{bar_y + 11.5}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="7.9" fill="{sfg}">{slbl}</text>')
        s.append(f'<text x="{cx_seg + sw/2:.1f}" y="{bar_y + 22.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.7" fill="{INK_SEC}">{sval}</text>')
        cx_seg += sw
    s.append(f'<text x="{t1x + 22}" y="{dy + 62}" font-family="{FONT_MONO}" font-size="8.1" fill="{INK_SEC}">O(1) replacement: below-floor class never evicted; surplus auto-lends to busy classes</text>')

    ay = t1y + 201
    s.append(f'<rect x="{t1x + 14}" y="{ay}" width="{dw}" height="36" rx="0" fill="{SURFACE}" stroke="{RULE_DARK}" stroke-width="0.85"/>')
    s.append(f'<text x="{t1x + 22}" y="{ay + 14}" font-family="{FONT_MONO}" font-weight="600" font-size="8.7" fill="{INK}">Per-Block Context Header (~16 KB fixed, sealed every 16 tokens)</text>')
    s.append(f'<text x="{t1x + 22}" y="{ay + 28}" font-family="{FONT_MONO}" font-size="8.3" fill="{INK_SEC}">speaker_id[N] · scope_id[N] · anchor_id[N] · type_mask[N] (6-bit)</text>')

    # Tier-2: Bounded Identifier Index
    t2x, t2y, t2w, t2h = 638, 384, 466, 248
    s.append(f'<rect x="{t2x}" y="{t2y}" width="{t2w}" height="{t2h}" rx="0" fill="{BG}" stroke="{RULE_DARK}" stroke-width="1.05"/>')
    s.append(f'<rect x="{t2x}" y="{t2y}" width="3" height="{t2h}" rx="0" fill="{TERRA}"/>')
    s.append(f'<text x="{t2x + 14}" y="{t2y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.1" fill="{INK}">Tier-2: Bounded Identifier Index</text>')
    s.append(f'<text x="{t2x + t2w - 10}" y="{t2y + 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.3" font-weight="600" fill="{TERRA}">PURE RAM O(1)</text>')

    s.append(f'<rect x="{t2x + 14}" y="{t2y + 30}" width="{t2w - 28}" height="82" rx="0" fill="{TERRA_BG}" stroke="{TERRA}" stroke-width="0.85"/>')
    s.append(f'<text x="{t2x + 22}" y="{t2y + 45}" font-family="{FONT_MONO}" font-weight="600" font-size="8.9" fill="{INK}">2-Split 8-Way Set-Associative Inverted Index (Isolated)</text>')
    s.append(f'<rect x="{t2x + 22}" y="{t2y + 52}" width="{(t2w - 50)/2:.1f}" height="52" rx="0" fill="{BG}" stroke="{TERRA}" stroke-width="0.85"/>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 66}" font-family="{FONT_MONO}" font-weight="600" font-size="8.5" fill="{TERRA}">Table A · Structured</text>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 80}" font-family="{FONT_MONO}" font-size="8.1" fill="{INK_SEC}">8,192 keys × 24 posts</text>')
    s.append(f'<text x="{t2x + 30}" y="{t2y + 94}" font-family="{FONT_MONO}" font-size="7.9" fill="{INK_SEC}">Anchor-dispersed (&lt;=2/sess)</text>')

    tb_x = t2x + 22 + (t2w - 50)/2 + 6
    s.append(f'<rect x="{tb_x:.1f}" y="{t2y + 52}" width="{(t2w - 50)/2:.1f}" height="52" rx="0" fill="{SURFACE}" stroke="{RULE_DARK}" stroke-width="0.85"/>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 66}" font-family="{FONT_MONO}" font-weight="600" font-size="8.5" fill="{INK}">Table B · General</text>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 80}" font-family="{FONT_MONO}" font-size="8.1" fill="{INK_SEC}">8,192 keys × 16 posts</text>')
    s.append(f'<text x="{tb_x + 8:.1f}" y="{t2y + 94}" font-family="{FONT_MONO}" font-size="7.9" fill="{INK_SEC}">Stems + CJK + Token IDs</text>')

    s.append(f'<rect x="{t2x + 14}" y="{t2y + 120}" width="{t2w - 28}" height="74" rx="0" fill="{SURFACE}" stroke="{RULE_DARK}" stroke-width="0.85"/>')
    s.append(f'<text x="{t2x + 22}" y="{t2y + 135}" font-family="{FONT_MONO}" font-weight="600" font-size="8.9" fill="{INK}">4 Fixed Structured Registries (~100 KB · Zero Dynamic Dict)</text>')
    regs = [
        ("Speaker", "N = 64", "Zero IDF decay", PLUM),
        ("Scope/Code", "N = 128", "Def blocks[8]", BLUE),
        ("Directive", "N = 64", "O(64) scan", TERRA),
        ("Anchor", "N = 128", "Date/Sess ring", TEAL),
    ]
    rw = (t2w - 44 - 18) / 4.0
    for ri, (rn, rc, rd, rcol) in enumerate(regs):
        rx_r = t2x + 22 + ri * (rw + 6)
        s.append(f'<rect x="{rx_r:.1f}" y="{t2y + 142}" width="{rw:.1f}" height="44" rx="0" fill="{BG}" stroke="{rcol}" stroke-width="0.85"/>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 155}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="8.2" fill="{rcol}">{rn}</text>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 167}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.9" fill="{INK}">{rc}</text>')
        s.append(f'<text x="{rx_r + rw/2:.1f}" y="{t2y + 179}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.3" fill="{INK_SEC}">{rd}</text>')

    s.append(f'<text x="{t2x + 14}" y="{t2y + 212}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">O(1) generation check (zero GC): post_gen != block_gen[b] -&gt; stale</text>')
    s.append(f'<text x="{t2x + 14}" y="{t2y + 228}" font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SEC}">2-bit belief state: Active (01) / Superseded (10) / Revoked (11, -inf)</text>')

    # Tier-2.5: Episode Topic Bank
    s.extend(box(
        1124, 384, 384, 248,
        "Tier-2.5: Episode Topic Bank",
        [
            "Fixed N_ep = 256 causal episodes",
            "  Online topic-boundary segmentation",
            "  Centroid + head/tail + dir = (t - h)",
            "  16 mechanical stems + 4 date anchors",
            "",
            "Optional SafeTensors topic encoder:",
            "  70%-depth h_t -> whitened unit sphere",
            "  Namespace: noesis_halo_gist.*",
            "  Auto zero-param fallback when absent",
            "",
            "Strictly O(1) RAM & chunk-invariant",
            "  0-bit backbone · 0 B disk spill",
        ],
        fill=PLUM_BG, stroke=PLUM, accent=PLUM, right_tag="TOPIC BANK", line_h=16.5,
    ))

    # =========================================================================
    # c — TIER-3 CONTROLLER & d — PORTABLE BUNDLE / C++17 RUNTIME
    # =========================================================================
    s.extend(enclosure(32, 694, 1028, 254, "c", "Tier-3: Memory and recall controller", "W=1,024 · S_eff<=128 · K=512 · Single-config", 274))

    s.extend(box(
        52, 726, 300, 204,
        "Path 1: Continuous Stream Recall",
        [
            "Zero-lookahead staircase mask",
            "  0-bit future-perturbation exact",
            "Z_local-calibrated GQA voting",
            "  + 0.85^age recency decay",
            "  + attn.scaling / softcap parity",
            "2-stage attn upper-bound select",
            "  No re-encoding, O(1) scan cap",
            "",
            "Short T <= W: 0-bit native bypass",
            "Multiplicity conservation: +log(m)",
        ],
        fill=SURFACE, stroke=RULE_DARK, accent=TEAL, right_tag="STREAM", line_h=16.0,
    ))

    s.extend(box(
        372, 726, 668, 204,
        "Path 2: Turn-Boundary Adaptive Recall (6-Step Typed Pipeline)",
        [
            "1. 4-ch RRF (Lex/Sem/Attn-Bound/Topic) + Typed Channels (Dir/Spk/Scope/Anc)",
            "2. Speaker-masked event query + Candidate-pool IDF + Echo filter",
            "3. Dedup (Pin>1×>4×>16×) + Supersession + 2-bit Belief (Revoked = -inf)",
            "4. Triple Abstention Gate (always-on): Rel floor + Code/NL + Speaker swap",
            "   -> Counterfactual speaker swap blocks cross-speaker misattribution",
            "5. Adaptive peaked/flat-hybrid + Submodular uncovered MMR + Anchor headers",
            "6. QA boundary denoise mask + Contiguous-run FP32 RoPE rephasing",
            "   -> Loads selected KV to Recall[512] & masks unrelated RecentRing (0 B)",
            "   Per-turn EMA continuity + implicit & explicit revision handling",
        ],
        fill=BLUE_BG, stroke=BLUE, accent=BLUE, right_tag="QA / CHAT", line_h=17.0,
    ))

    s.extend(enclosure(1082, 694, 446, 254, "d", "Portable bundle and C++17 runtime", "SafeTensors · llama.cpp", 268))
    s.extend(box(
        1102, 726, 406, 94,
        "Standalone Retrofit Bundle",
        [
            "0-bit unchanged upstream SafeTensors shards",
            "noesis_halo.safetensors + adapter config (MITNC-1.0)",
            "Atomic os.replace + SHA-256 integrity verification",
        ],
        fill=BG, stroke=RULE_DARK, accent=PLUM, line_h=16.5,
    ))
    s.extend(box(
        1102, 834, 406, 96,
        "Native C++17 Core (llama.cpp)",
        [
            "Zero-dependency C++17 Hierarchical KV + Recall",
            "O(1) SafeTensors header seek-loader",
            "30B INT4 hybrid offloaded (out-of-core) ready",
        ],
        fill=SURFACE, stroke=RULE_DARK, accent=TEAL, line_h=16.5,
    ))

    # =========================================================================
    # ORTHOGONAL INTER-TIER ARROWS
    # =========================================================================
    s.append(f'<path d="M 168 288 L 168 322 L 870 322 L 870 384" fill="none" stroke="{TERRA}" stroke-width="1.25" marker-end="url(#arr-terra)"/>')
    s.append(f'<rect x="184" y="312" width="286" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="327" y="324.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.5" fill="{TERRA}">6-Class Extractors (Dir/Spk/Code/Ent/Dec/Anc)</text>')

    s.append(f'<path d="M 1260 288 L 1260 334 L 460 334 L 460 384" fill="none" stroke="{TEAL}" stroke-width="1.45" marker-end="url(#arr-teal)"/>')
    s.append(f'<rect x="612" y="324" width="232" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="728" y="336.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{TEAL}">Evict 16-tok sealed page (+ header)</text>')

    s.append(f'<path d="M 500 288 L 500 346 L 1240 346 L 1240 384" fill="none" stroke="{PLUM}" stroke-width="1.25" stroke-dasharray="4,2" marker-end="url(#arr-plum)"/>')
    s.append(f'<rect x="958" y="336" width="200" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="1058" y="348.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.5" fill="{PLUM}">70%-depth hidden + text</text>')

    s.append(f'<line x1="618" y1="508" x2="638" y2="508" stroke="{INK_SEC}" stroke-width="1.25" marker-start="url(#arr-ink)" marker-end="url(#arr-ink)"/>')

    # Tier-1 -> Tier-3 Continuous Stream & Turn-Boundary Recall (clear of panel c heading)
    s.append(f'<path d="M 344 632 L 344 712 L 202 712 L 202 726" fill="none" stroke="{TEAL}" stroke-width="1.35" marker-end="url(#arr-teal)"/>')
    s.append(f'<path d="M 480 632 L 480 726" fill="none" stroke="{INK_SEC}" stroke-width="1.25" marker-end="url(#arr-ink)"/>')

    # Tier-2 -> Tier-3 Recall (clear left of Panel c right header tag)
    s.append(f'<path d="M 710 632 L 710 726" fill="none" stroke="{TERRA}" stroke-width="1.25" marker-end="url(#arr-terra)"/>')

    # Tier-2.5 -> Tier-3 Recall (separate horizontal lane y=662, drops at x=660 clear of header tag)
    s.append(f'<path d="M 1220 632 L 1220 662 L 660 662 L 660 726" fill="none" stroke="{PLUM}" stroke-width="1.35" marker-end="url(#arr-plum)"/>')

    # Tier-2.5 <-> Bundle
    s.append(f'<path d="M 1340 632 L 1340 726" fill="none" stroke="{PLUM}" stroke-width="1.25" stroke-dasharray="3,2" marker-start="url(#arr-plum)" marker-end="url(#arr-plum)"/>')

    # Tier-3 Recall -> Tier-0 Recall[512] + Denoise feedback bus (white knockout + clean lane y=678)
    s.append(f'<path d="M 596 726 L 596 678 L 14 678 L 14 110 L 1009 110 L 1009 164" fill="none" stroke="{BG}" stroke-width="4.2"/>')
    s.append(f'<path d="M 596 726 L 596 678 L 14 678 L 14 110 L 1009 110 L 1009 164" fill="none" stroke="{BLUE}" stroke-width="1.55" marker-end="url(#arr-blue)"/>')
    s.append(f'<rect x="330" y="101" width="444" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="552" y="113.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.7" font-weight="600" fill="{BLUE}">Selected KV · FP32 RoPE · +log(m_r) → Recall[512] &amp; Denoise Mask</text>')

    # Compact footer note
    s.append(
        f'<text x="32" y="{H - 11}" font-family="{FONT_SANS}" font-size="8.8" fill="{INK_MUTED}">'
        f'All buffers are pre-allocated at initialization with strict O(1) GPU VRAM, Host RAM, and per-step retrieval bounds; upstream backbone weights remain 0-bit unchanged.</text>'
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
        html_path = Path(td) / "arch.html"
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
    svg = build_svg()
    OUT_SVG.write_text(svg, encoding="utf-8")
    render_png_chrome(OUT_SVG, OUT_PNG)
    print(f"SVG: {OUT_SVG}")
    print(f"PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
