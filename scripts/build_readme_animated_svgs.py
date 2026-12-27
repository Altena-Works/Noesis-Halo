#!/usr/bin/env python3
"""Generate 6 self-contained GitHub-compatible Animated SVGs for Noesis-Halo README.

Design rules:
  - White-base monochrome architectural craft (#FFFFFF, #1A1A1A, sharp rx="0")
    + surgical low-saturation accents (#4A7FD4, #4C9675, #E58343, #7E6BC4).
  - Pure SVG SMIL (<animate>, <animateTransform>) + CSS @keyframes (zero <script>,
    works natively inside GitHub README <img> tags and respects prefers-reduced-motion).
  - No logo, no numbered header badges (01..07 omitted), light-weight display titles.
  - All structural chrome starts visible at t=0 so static/reduced-motion snapshots read cleanly.
"""

from __future__ import annotations

import argparse
import html
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "assets"

W = 1280
H = 560

BG = "#FFFFFF"
SURFACE = "#F5F5F5"
SURFACE_ALT = "#EBEBEB"
SURFACE_DARK = "#E2E2E2"
BORDER = "#DCDCDC"
BORDER_MID = "#B8B8B8"
GRID = "#ECECEC"
INK = "#1A1A1A"
INK_SEC = "#636363"
INK_MUTED = "#8C8C8C"

BLUE = "#4A7FD4"
BLUE_BG = "#EDF3FB"
SAGE = "#4C9675"
SAGE_BG = "#EEF6F2"
ORANGE = "#E58343"
ORANGE_BG = "#FDF1E8"
VIOLET = "#7E6BC4"
VIOLET_BG = "#F1EEF9"

FONT_DISPLAY = "'Segoe UI Light', 'Helvetica Neue', 'Arial', sans-serif"
FONT_SANS = "'Segoe UI', 'Helvetica Neue', 'Arial', sans-serif"
FONT_MONO = "'Cascadia Mono', 'Consolas', 'Courier New', monospace"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def svg_shell(
    pid: str,
    title: str,
    tag: str,
    dur: float,
    accent: str,
    body: str,
    extra_defs: str = "",
    extra_css: str = "",
) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
<defs>
  <marker id="{pid}-arr-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{INK}"/></marker>
  <marker id="{pid}-arr-sec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{INK_SEC}"/></marker>
  <marker id="{pid}-arr-muted" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{INK_MUTED}"/></marker>
  <marker id="{pid}-arr-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{BLUE}"/></marker>
  <marker id="{pid}-arr-sage" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{SAGE}"/></marker>
  <marker id="{pid}-arr-orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{ORANGE}"/></marker>
  {extra_defs}
</defs>
<style>
  .march {{ stroke-dasharray: 7 5; animation: {pid}-march 1.4s linear infinite; }}
  @keyframes {pid}-march {{ from {{ stroke-dashoffset: 24; }} to {{ stroke-dashoffset: 0; }} }}
  @media (prefers-reduced-motion: reduce) {{ .march, * {{ animation: none !important; }} }}
  {extra_css}
</style>
<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>
<line x1="0" y1="50" x2="{W}" y2="50" stroke="{BORDER}" stroke-width="1"/>
<text x="28" y="32" font-family="{FONT_DISPLAY}" font-weight="300" font-size="19.5" fill="{INK}">{esc(title)}</text>
<text x="{W - 28}" y="31" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_SEC}" letter-spacing="1.2">{esc(tag)}</text>
{body}
<rect x="0" y="{H - 3}" width="{W}" height="3" rx="0" fill="{SURFACE_ALT}"/>
<rect x="0" y="{H - 3}" width="0" height="3" rx="0" fill="{accent}">
  <animate attributeName="width" values="0;{W}" keyTimes="0;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
</svg>
"""


# ---------------------------------------------------------------------------
# Zero-Bit Frozen Backbone Lock
# ---------------------------------------------------------------------------

def build_anim_01_zero_bit_lock() -> str:
    dur = 7.0
    vx, vy, vw, vh = 44, 96, 628, 336

    bands = [
        ("EMBED", "Token Embedding Table", 112, 34, False),
        ("L0..L11", "Attention (Q/K/V/O) · MLP (Gate/Up/Down)", 156, 36, False),
        ("L12..L23", "Attention (Q/K/V/O) · MLP (Gate/Up/Down)", 198, 36, False),
        ("L24 (70%)", "Hidden State Tap · Read-Only Forward Hook", 240, 38, True),
        ("L25..L35", "Attention (Q/K/V/O) · MLP (Gate/Up/Down)", 284, 36, False),
        ("LM HEAD", "Final RMSNorm · Output Projection", 328, 34, False),
    ]

    band_svg = []
    scan_x0 = vx + vw - 118
    for lbl, desc, by, bh, is_tap in bands:
        stroke = BLUE if is_tap else BORDER
        fill = BLUE_BG if is_tap else BG
        lbl_col = BLUE if is_tap else INK
        band_svg.append(
            f'<rect x="{vx + 16}" y="{by}" width="{vw - 32}" height="{bh}" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        band_svg.append(
            f'<text x="{vx + 28}" y="{by + bh / 2 + 4:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{lbl_col}">{esc(lbl)}</text>'
        )
        band_svg.append(
            f'<text x="{vx + 124}" y="{by + bh / 2 + 4:.1f}" font-family="{FONT_SANS}" font-size="11.5" fill="{INK_SEC}">{esc(desc)}</text>'
        )
        for ci in range(12):
            tx = vx + vw - 184 + ci * 13
            ty = by + 9
            th = bh - 18
            base_col = SAGE if ci in (4, 5) else BORDER_MID
            t_hit = (0.10 + (ci / 11.0) * 0.65) % 1.0
            t_pre = max(0.01, t_hit - 0.04)
            t_post = min(0.98, t_hit + 0.08)
            band_svg.append(
                f'<rect x="{tx}" y="{ty}" width="9" height="{th}" rx="0" fill="{base_col}">'
                f'<animate attributeName="fill" values="{BORDER_MID};{BORDER_MID};{SAGE};{BORDER_MID};{BORDER_MID}" '
                f'keyTimes="0;{t_pre:.3f};{t_hit:.3f};{t_post:.3f};1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</rect>"
            )

    seal_strip = f"""
<rect x="{vx + 16}" y="376" width="{vw - 32}" height="40" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.2"/>
<text x="{vx + 28}" y="400" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{SAGE}">SHA-256 LOCKED</text>
<text x="{vx + 164}" y="400" font-family="{FONT_MONO}" font-size="11" fill="{INK_SEC}">338 / 338 tensors immutable · 0 LoRA · 0 monkey-patch</text>
<text x="{vx + vw - 28}" y="400" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{SAGE}">
  MATCH
  <animate attributeName="opacity" values="1;0.45;0.45;1;1" keyTimes="0;0.15;0.68;0.78;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</text>
"""

    bx_wall = 754
    sx, sy, sw, sh = 848, 96, 388, 336

    gist_names = [
        ("mu_bg", "[D]"),
        ("whiten_proj", "[256, D]"),
        ("res_a", "[64, D]"),
        ("res_b", "[256, 64]"),
        ("logit_scale", "[]"),
    ]
    gist_rows = []
    for gi, (gname, gshape) in enumerate(gist_names):
        gy = 286 + gi * 26
        gist_rows.append(
            f'<rect x="{sx + 20}" y="{gy}" width="10" height="18" rx="0" fill="{BLUE}"/>'
            f'<rect x="{sx + 34}" y="{gy}" width="{sw - 54}" height="18" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>'
            f'<text x="{sx + 44}" y="{gy + 13}" font-family="{FONT_MONO}" font-size="10.5" fill="{INK}">noesis_halo_gist.{gname}</text>'
            f'<text x="{sx + sw - 28}" y="{gy + 13}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_MUTED}">{gshape}</text>'
        )

    extra_defs = f'<clipPath id="a01-vault-clip"><rect x="{vx + 2}" y="{vy + 2}" width="{vw - 4}" height="{vh - 4}"/></clipPath>'

    body = f"""
<text x="{vx}" y="82" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{INK}" letter-spacing="1.2">FROZEN PRETRAINED BACKBONE</text>
<text x="{vx + vw}" y="82" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{SAGE}" letter-spacing="0.8">READ-ONLY WEIGHT VAULT</text>

<text x="{bx_wall}" y="82" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}" letter-spacing="1.0">BOUNDARY</text>

<text x="{sx}" y="82" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{BLUE}" letter-spacing="1.2">EXTERNAL SIDECAR</text>
<text x="{sx + sw}" y="82" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{INK_SEC}">DETACHED NAMESPACE</text>

<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="0" fill="{SURFACE}" stroke="{INK}" stroke-width="2.0"/>
{''.join(band_svg)}
{seal_strip}

<!-- Sweeping SHA-256 verification scanline -->
<g clip-path="url(#a01-vault-clip)">
  <rect x="{scan_x0 - 16}" y="{vy}" width="32" height="{vh}" fill="{SAGE}" opacity="0.14">
    <animate attributeName="x" values="{scan_x0 - 16};{vx + vw + 10};{vx - 40};{scan_x0 - 16}" keyTimes="0;0.24;0.25;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  </rect>
  <line x1="{scan_x0}" y1="{vy}" x2="{scan_x0}" y2="{vy + vh}" stroke="{SAGE}" stroke-width="1.8" opacity="0.82">
    <animate attributeName="x1" values="{scan_x0};{vx + vw + 26};{vx - 24};{scan_x0}" keyTimes="0;0.24;0.25;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
    <animate attributeName="x2" values="{scan_x0};{vx + vw + 26};{vx - 24};{scan_x0}" keyTimes="0;0.24;0.25;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  </line>
</g>

<!-- Vertical Read-Only Boundary Wall -->
<line x1="{bx_wall}" y1="{vy}" x2="{bx_wall}" y2="{vy + vh}" stroke="{BORDER_MID}" stroke-width="1.5" stroke-dasharray="5 5"/>

<!-- Interface 1: Standard Cache API -->
<line x1="{vx + vw + 4}" y1="158" x2="{sx - 8}" y2="158" stroke="{INK}" stroke-width="1.8" class="march" marker-end="url(#a01-arr-ink)"/>
<rect x="694" y="136" width="120" height="16" rx="0" fill="{BG}"/>
<text x="{bx_wall}" y="148" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10" fill="{INK}">Cache.update()</text>

<line x1="{sx - 4}" y1="196" x2="{vx + vw + 8}" y2="196" stroke="{SAGE}" stroke-width="1.8" class="march" marker-end="url(#a01-arr-sage)"/>
<rect x="690" y="202" width="128" height="16" rx="0" fill="{BG}"/>
<text x="{bx_wall}" y="214" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{SAGE}">+log(m_r) mask</text>

<!-- Interface 2: Read-only 70% depth tap -->
<path d="M {vx + vw + 4} 259 L 790 259 L 790 348 L {sx - 8} 348" fill="none" stroke="{BLUE}" stroke-width="2.0" class="march" marker-end="url(#a01-arr-blue)"/>
<rect x="688" y="240" width="132" height="15" rx="0" fill="{BG}"/>
<text x="{bx_wall}" y="251" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10" fill="{BLUE}">h_0.7L (read-only)</text>

<!-- Interface 3: T <= W bypass -->
<line x1="{vx + vw + 4}" y1="396" x2="{sx - 4}" y2="396" stroke="{BORDER}" stroke-width="1.4" stroke-dasharray="4 4"/>
<rect x="692" y="387" width="124" height="18" rx="0" fill="{BG}"/>
<text x="{bx_wall}" y="399" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{INK_MUTED}">T ≤ W : bypass</text>

<!-- External Sidecar Enclosure -->
<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="0" fill="{BG}" stroke="{BLUE}" stroke-width="1.8"/>

<!-- Upper Bay: Standard Cache API -->
<rect x="{sx + 14}" y="{sy + 16}" width="{sw - 28}" height="114" rx="0" fill="{SURFACE}" stroke="{BORDER}" stroke-width="1.2"/>
<text x="{sx + 24}" y="{sy + 36}" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">STANDARD CACHE INTERFACE</text>
<rect x="{sx + 24}" y="{sy + 48}" width="44" height="28" rx="0" fill="{INK}"/>
<text x="{sx + 46}" y="{sy + 66}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{BG}">S=4</text>
<rect x="{sx + 74}" y="{sy + 48}" width="114" height="28" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.2"/>
<text x="{sx + 131}" y="{sy + 66}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{SAGE}">RECALL K=512</text>
<rect x="{sx + 194}" y="{sy + 48}" width="160" height="28" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
<text x="{sx + 274}" y="{sy + 66}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{BLUE}">RECENT W=1024</text>
<text x="{sx + 24}" y="{sy + 98}" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">Shared scratch mask (~2 MiB) · Host O(1) Pyramid</text>
<text x="{sx + 24}" y="{sy + 114}" font-family="{FONT_MONO}" font-size="10" fill="{SAGE}">No forward() override · T ≤ W diff_bits == 0</text>

<!-- Lower Bay: 5 External Gist Tensors -->
<rect x="{sx + 14}" y="246" width="{sw - 28}" height="174" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
<text x="{sx + 24}" y="268" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{BLUE}">+5 GIST TENSORS (OPTIONAL · ~0.6M)</text>
<text x="{sx + sw - 24}" y="268" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">1.07 ms seek</text>
{''.join(gist_rows)}

<!-- Pure Typographic Bottom KPI Strip -->
<line x1="44" y1="458" x2="1236" y2="458" stroke="{BORDER}" stroke-width="1"/>

<text x="44" y="508" font-family="{FONT_DISPLAY}" font-weight="300" font-size="42" letter-spacing="-1" fill="{SAGE}">0-bit</text>
<text x="150" y="492" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">WEIGHT MUTATION</text>
<text x="150" y="508" font-family="{FONT_SANS}" font-size="11" fill="{INK_SEC}">zero retrain · zero LoRA</text>

<line x1="316" y1="474" x2="316" y2="516" stroke="{GRID}" stroke-width="1.2"/>

<text x="342" y="506" font-family="{FONT_DISPLAY}" font-weight="300" font-size="36" letter-spacing="-0.5" fill="{INK}">338 / 338</text>
<text x="506" y="492" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">SHA-256 IDENTICAL</text>
<text x="506" y="508" font-family="{FONT_SANS}" font-size="11" fill="{INK_SEC}">all shards intact</text>

<line x1="658" y1="474" x2="658" y2="516" stroke="{GRID}" stroke-width="1.2"/>

<text x="684" y="506" font-family="{FONT_DISPLAY}" font-weight="300" font-size="36" letter-spacing="-0.5" fill="{BLUE}">0 bit</text>
<text x="774" y="492" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">SHORT-CTX DIFF</text>
<text x="774" y="508" font-family="{FONT_SANS}" font-size="11" fill="{INK_SEC}">T ≤ W &amp; causal exact</text>

<line x1="948" y1="474" x2="948" y2="516" stroke="{GRID}" stroke-width="1.2"/>

<text x="974" y="506" font-family="{FONT_DISPLAY}" font-weight="300" font-size="36" letter-spacing="-0.5" fill="{INK}">0</text>
<text x="1014" y="492" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">MODEL CODE EDITS</text>
<text x="1014" y="508" font-family="{FONT_SANS}" font-size="11" fill="{INK_SEC}">hooks &amp; Cache API only</text>
"""
    return svg_shell("a01", "Zero-Bit Frozen Backbone Lock", "INV-1 · INV-2 · INV-3", dur, SAGE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# Fixed GPU Desk & 1x -> 4x -> 16x Hierarchical Coarsening Pyramid
# Shows true 16 -> 4 -> 1 spatial resolution coarsening across aligned spans
# ---------------------------------------------------------------------------

def build_anim_02_working_desk_pyramid() -> str:
    dur = 8.0
    cx = W / 2
    dw, dh = 832, 68
    dx = 248.0  # Left-aligned with all tiers so resolution downsampling aligns vertically
    dy = 86.0
    by, bh = dy + 10, dh - 20

    # Live streaming token ticks inside Recent Ring bay
    recent_x = dx + 340
    recent_w = dw - 352
    ticks = []
    step = 24.0
    for ti in range(23):
        x_base = recent_x + 8 + ti * step
        op = 0.28 + 0.68 * min(1.0, max(0.0, ti / 21.0))
        ticks.append(
            f'<rect x="{x_base:.1f}" y="{by + 8}" width="14" height="{bh - 16}" rx="0" fill="{BLUE}" opacity="{op:.2f}"/>'
        )

    # Aligned span width = 832 px -> 32 fine Tier-R blocks (26px pitch) -> 8 mid Tier-M blocks (104px pitch) -> 2 coarse Tier-L blocks (416px pitch)
    # Left half (16 Tier-R -> 4 Tier-M -> 1 Tier-L) animates full 16:4:1 progressive coarsening!
    ty_r, th_r = 212.0, 56.0
    ty_m, th_m = 324.0, 56.0
    ty_l, th_l = 436.0, 56.0

    # 1) Tier-R: 32 fine raw blocks (16 tokens each, high-resolution distinct cells)
    r_svg = []
    r_pitch = dw / 32.0  # 26.0
    r_gap = 3.5
    r_bw = r_pitch - r_gap  # 22.5
    # Varying monochrome heights/bars inside each Tier-R cell to show crisp per-token fine detail
    bar_heights = [0.72, 0.45, 0.88, 0.56, 0.62, 0.90, 0.40, 0.78]
    for bi in range(32):
        bx = dx + bi * r_pitch
        in_left_half = bi < 16
        grp = bi // 4  # 0..3 in left half
        r_svg.append(
            f'<rect x="{bx:.1f}" y="{ty_r}" width="{r_bw:.1f}" height="{th_r}" rx="0" fill="{SURFACE}" stroke="{INK}" stroke-width="1.2"/>'
        )
        # Fine internal token-level vertical strokes (3 crisp micro-bars per raw block)
        for mi in range(3):
            mh = (th_r - 14) * bar_heights[(bi * 3 + mi) % len(bar_heights)]
            mx = bx + 3.5 + mi * 5.6
            my = ty_r + th_r - 7 - mh
            r_svg.append(
                f'<rect x="{mx:.1f}" y="{my:.1f}" width="3.8" height="{mh:.1f}" rx="0" fill="{INK_SEC}" opacity="0.55"/>'
            )
        if in_left_half:
            # All 16 raw blocks in the active span light up in 4-block groups, showing 4x1 -> 1x4
            t_on = 0.08 + grp * 0.055
            t_fade = 0.46 + grp * 0.02
            r_svg.append(
                f'<rect x="{bx:.1f}" y="{ty_r}" width="{r_bw:.1f}" height="{th_r}" rx="0" fill="{BLUE}" opacity="0">'
                f'<animate attributeName="opacity" values="0;0;0.34;0.34;0.10;0" '
                f'keyTimes="0;{t_on:.3f};{t_on + 0.03:.3f};{t_fade:.3f};0.82;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</rect>"
            )

    # 4->1 convergence funnels from Tier-R (4 groups of 4 blocks) into Tier-M (4 mid blocks)
    funnel_rm = []
    for grp in range(4):
        gx0 = dx + grp * 4 * r_pitch + 2
        gx1 = dx + (grp + 1) * 4 * r_pitch - r_gap - 2
        gmid = (gx0 + gx1) / 2.0
        t_f = 0.16 + grp * 0.055
        # Soft shaded trapezoid showing 4 fine blocks collapsing into 1 mid-granularity block
        m_bx0 = dx + grp * (dw / 8.0) + 2
        m_bx1 = dx + (grp + 1) * (dw / 8.0) - 6
        funnel_rm.append(
            f'<polygon points="{gx0:.1f},{ty_r + th_r + 2} {gx1:.1f},{ty_r + th_r + 2} {m_bx1:.1f},{ty_m - 2} {m_bx0:.1f},{ty_m - 2}" '
            f'fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.1" opacity="0.22">'
            f'<animate attributeName="opacity" values="0.16;0.16;0.78;0.78;0.16" '
            f'keyTimes="0;{t_f:.3f};{t_f + 0.05:.3f};0.62;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</polygon>"
            f'<line x1="{gmid:.1f}" y1="{ty_r + th_r + 3}" x2="{gmid:.1f}" y2="{ty_m - 6}" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#a02-arr-blue)" opacity="0.35">'
            f'<animate attributeName="opacity" values="0.25;0.25;0.95;0.95;0.25" '
            f'keyTimes="0;{t_f:.3f};{t_f + 0.05:.3f};0.62;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</line>"
        )
    # Right half subtle static guides
    for grp in range(4, 8):
        gmid = dx + (grp + 0.5) * (dw / 8.0) - 2
        funnel_rm.append(
            f'<line x1="{gmid:.1f}" y1="{ty_r + th_r + 4}" x2="{gmid:.1f}" y2="{ty_m - 6}" stroke="{BORDER_MID}" stroke-width="1.2" stroke-dasharray="3 3"/>'
        )

    # 2) Tier-M: 8 mid-coarsened blocks (each = 4 Tier-R blocks merged -> blurred bands + 1 sharp anchor stripe)
    m_svg = []
    m_pitch = dw / 8.0  # 104.0
    m_gap = 6.0
    m_bw = m_pitch - m_gap  # 98.0
    for mi in range(8):
        bx = dx + mi * m_pitch
        in_left_half = mi < 4
        m_svg.append(
            f'<rect x="{bx:.1f}" y="{ty_m}" width="{m_bw:.1f}" height="{th_m}" rx="0" fill="{SURFACE_ALT}" stroke="{INK_SEC}" stroke-width="1.4"/>'
        )
        # Coarse prototype interior: 2 broad averaged horizontal slabs + 1 thin preserved verbatim anchor strip on left
        m_svg.append(
            f'<rect x="{bx + 5:.1f}" y="{ty_m + 7}" width="5" height="{th_m - 14}" rx="0" fill="{BLUE}" opacity="0.65"/>'
            f'<rect x="{bx + 15:.1f}" y="{ty_m + 10}" width="{m_bw - 22:.1f}" height="15" rx="0" fill="{BORDER_MID}" opacity="0.48"/>'
            f'<rect x="{bx + 15:.1f}" y="{ty_m + 30}" width="{m_bw - 22:.1f}" height="15" rx="0" fill="{BORDER_MID}" opacity="0.34"/>'
        )
        # Subtle label inside showing 4->1 merged prototype
        m_svg.append(
            f'<text x="{bx + m_bw - 8:.1f}" y="{ty_m + th_m - 8}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_SEC}">4→1</text>'
        )
        if in_left_half:
            t_on = 0.24 + mi * 0.055
            m_svg.append(
                f'<rect x="{bx:.1f}" y="{ty_m}" width="{m_bw:.1f}" height="{th_m}" rx="0" fill="{SAGE}" opacity="0">'
                f'<animate attributeName="opacity" values="0;0;0.30;0.30;0.08;0" '
                f'keyTimes="0;{t_on:.3f};{t_on + 0.05:.3f};0.72;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</rect>"
            )

    # 4->1 macro convergence funnel from Tier-M (4 mid blocks) into Tier-L (1 coarse macro block)
    l_pitch = dw / 2.0  # 416.0
    l_gap = 8.0
    l_bw = l_pitch - l_gap  # 408.0
    funnel_ml = [
        f'<polygon points="{dx + 2:.1f},{ty_m + th_m + 2} {dx + l_bw - 2:.1f},{ty_m + th_m + 2} {dx + l_bw - 2:.1f},{ty_l - 2} {dx + 2:.1f},{ty_l - 2}" '
        f'fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.2" opacity="0.22">'
        f'<animate attributeName="opacity" values="0.16;0.16;0.82;0.82;0.16" keyTimes="0;0.50;0.58;0.86;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
        f"</polygon>",
    ]
    # 4 converging arrows from each of the 4 Tier-M blocks down to the single Tier-L center
    l0_cx = dx + l_bw / 2.0
    for mi in range(4):
        mx = dx + mi * m_pitch + m_bw / 2.0
        funnel_ml.append(
            f'<line x1="{mx:.1f}" y1="{ty_m + th_m + 3}" x2="{l0_cx + (mi - 1.5) * 34:.1f}" y2="{ty_l - 6}" '
            f'stroke="{SAGE}" stroke-width="1.8" marker-end="url(#a02-arr-sage)" opacity="0.35">'
            f'<animate attributeName="opacity" values="0.25;0.25;0.95;0.95;0.25" keyTimes="0;0.50;0.58;0.86;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</line>"
        )
    # Right macro subtle guide
    l1_cx = dx + l_pitch + l_bw / 2.0
    for mi in range(4, 8):
        mx = dx + mi * m_pitch + m_bw / 2.0
        funnel_ml.append(
            f'<line x1="{mx:.1f}" y1="{ty_m + th_m + 4}" x2="{l1_cx + (mi - 5.5) * 34:.1f}" y2="{ty_l - 6}" '
            f'stroke="{BORDER_MID}" stroke-width="1.2" stroke-dasharray="4 3"/>'
        )

    # 3) Tier-L: 2 giant coarse macro prototypes (each = 16 Tier-R blocks = 256 logical tokens collapsed into 1 broad prototype)
    l_svg = []
    for li in range(2):
        bx = dx + li * l_pitch
        l_svg.append(
            f'<rect x="{bx:.1f}" y="{ty_l}" width="{l_bw:.1f}" height="{th_l}" rx="0" fill="{SURFACE_DARK}" stroke="{INK_MUTED}" stroke-width="1.6"/>'
        )
        # Single wide smoothed macro bar + minimal verbatim anchor sliver -> unmistakable coarse grain
        l_svg.append(
            f'<rect x="{bx + 7:.1f}" y="{ty_l + 8}" width="4" height="{th_l - 16}" rx="0" fill="{BLUE}" opacity="0.55"/>'
            f'<rect x="{bx + 18:.1f}" y="{ty_l + 11}" width="{l_bw - 28:.1f}" height="{th_l - 22}" rx="0" fill="{BORDER_MID}" opacity="0.40"/>'
            f'<text x="{bx + l_bw / 2 + 5:.1f}" y="{ty_l + th_l / 2 + 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{INK_SEC}">'
            f'16 → 1 MACRO PROTOTYPE (256 TOK · +log m_r)</text>'
        )
        if li == 0:
            l_svg.append(
                f'<rect x="{bx:.1f}" y="{ty_l}" width="{l_bw:.1f}" height="{th_l}" rx="0" fill="{VIOLET}" opacity="0">'
                f'<animate attributeName="opacity" values="0;0;0.24;0.24;0" keyTimes="0;0.58;0.66;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</rect>"
            )

    extra_defs = f'<clipPath id="a02-recent-clip"><rect x="{recent_x + 4:.1f}" y="{by + 4}" width="{recent_w - 8}" height="{bh - 8}"/></clipPath>'

    # Left tier labels & right coarsening badges
    tier_labels = f"""
<text x="{dx - 18:.1f}" y="{ty_r + 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="12.5" fill="{INK}">Tier-R · Raw FIFO</text>
<text x="{dx - 18:.1f}" y="{ty_r + 42:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SEC}">32 fine cells (16 tok)</text>
<text x="{dx + dw + 18:.1f}" y="{ty_r + 27:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="22" fill="{INK}">1×</text>
<text x="{dx + dw + 18:.1f}" y="{ty_r + 44:.1f}" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SEC}">FINE RAW</text>

<text x="{dx - 18:.1f}" y="{ty_m + 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="12.5" fill="{INK_SEC}">Tier-M · Phase-Aligned</text>
<text x="{dx - 18:.1f}" y="{ty_m + 42:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}">8 merged blocks (64 tok)</text>
<text x="{dx + dw + 18:.1f}" y="{ty_m + 27:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="22" fill="{SAGE}">4×</text>
<text x="{dx + dw + 18:.1f}" y="{ty_m + 44:.1f}" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SEC}">COARSENED</text>

<text x="{dx - 18:.1f}" y="{ty_l + 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="12.5" fill="{INK_SEC}">Tier-L · Macro Prototypes</text>
<text x="{dx - 18:.1f}" y="{ty_l + 42:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}">2 macro slabs (256 tok)</text>
<text x="{dx + dw + 18:.1f}" y="{ty_l + 27:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="22" fill="{VIOLET}">16×</text>
<text x="{dx + dw + 18:.1f}" y="{ty_l + 44:.1f}" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SEC}">MACRO GRAIN</text>
"""

    body = f"""
<text x="{dx:.1f}" y="{dy - 10}" font-family="{FONT_MONO}" font-weight="600" font-size="12.5" fill="{INK}" letter-spacing="1.2">FIXED GPU WORKING DESK (S=4 | K=512 | W=1,024)</text>
<text x="{dx + dw:.1f}" y="{dy - 10}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{BLUE}" letter-spacing="1.0">RECENT RING (W=1,024)</text>
<rect x="{dx:.1f}" y="{dy}" width="{dw}" height="{dh}" rx="0" fill="{BG}" stroke="{INK}" stroke-width="2.2"/>
<rect x="{dx + 12:.1f}" y="{by}" width="52" height="{bh}" rx="0" fill="{INK}"/>
<text x="{dx + 38:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{BG}">S=4</text>
<rect x="{dx + 74:.1f}" y="{by}" width="256" height="{bh}" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.6"/>
<text x="{dx + 202:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="12" fill="{SAGE}">RECALL BAY (K=512)</text>
<rect x="{recent_x:.1f}" y="{by}" width="{recent_w}" height="{bh}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.6"/>
<g clip-path="url(#a02-recent-clip)">
  <g>
    <animateTransform attributeName="transform" type="translate" values="0 0;-24 0" dur="0.9s" repeatCount="indefinite"/>
    {''.join(ticks)}
  </g>
</g>
<line x1="{recent_x + 44:.1f}" y1="{dy + dh}" x2="{recent_x + 44:.1f}" y2="{ty_r - 6}" stroke="{INK}" stroke-width="2.0" class="march" marker-end="url(#a02-arr-ink)"/>
<text x="{recent_x + 56:.1f}" y="{dy + dh + 32:.1f}" font-family="{FONT_MONO}" font-size="11" fill="{INK_SEC}">EVICT SEALED 16-TOK PAGES (16 RAW → 4 MID → 1 MACRO)</text>
{''.join(funnel_rm)}
{''.join(r_svg)}
{''.join(funnel_ml)}
{''.join(m_svg)}
{''.join(l_svg)}
{tier_labels}
<text x="{cx:.1f}" y="534" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">Across identical token spans, 16 fine Tier-R blocks progressively coarsen into 4 Tier-M blocks (4×) and 1 Tier-L macro slab (16×).</text>
"""
    return svg_shell("a02", "Fixed GPU Desk & Progressive Coarsening Pyramid", "TIER-0 · TIER-1 · 1× → 4× → 16×", dur, BLUE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# Phase-Aligned FP32 RoPE Coarsening
# ---------------------------------------------------------------------------

def _vec_poly(cx: float, cy: float, length: float, deg: float, head_len: float = 16, head_w: float = 13) -> tuple[float, float, str]:
    rad = math.radians(deg)
    tx = cx + length * math.cos(rad)
    ty = cy + length * math.sin(rad)
    sx = cx + max(0.0, length - head_len) * math.cos(rad)
    sy = cy + max(0.0, length - head_len) * math.sin(rad)
    px = -math.sin(rad) * (head_w / 2.0)
    py = math.cos(rad) * (head_w / 2.0)
    pts = f"{tx:.1f},{ty:.1f} {sx + px:.1f},{sy + py:.1f} {sx - px:.1f},{sy - py:.1f}"
    return sx, sy, pts


def build_anim_03_rope_phase() -> str:
    dur = 7.0
    cy = 278.0
    r = 148.0
    c_left = 355.0
    c_right = 925.0
    target_deg = -22.0
    naive_angles = [-74.0, -26.0, 24.0, 72.0]

    naive_spokes = []
    for ang in naive_angles:
        rad = math.radians(ang)
        x2 = c_left + (r - 12) * math.cos(rad)
        y2 = cy + (r - 12) * math.sin(rad)
        naive_spokes.append(
            f'<line x1="{c_left}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK_MUTED}" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#a03-arr-muted)"/>'
        )
    lsx, lsy, lpts = _vec_poly(c_left, cy, 86.0, -1.5, 16, 13)

    rot_spokes = []
    for ang, arc_frac in [(-74.0, 0.68), (-26.0, 0.36), (24.0, 0.48), (72.0, 0.60)]:
        a0 = math.radians(ang)
        gx = c_right + (r - 12) * math.cos(a0)
        gy = cy + (r - 12) * math.sin(a0)
        rot_spokes.append(
            f'<line x1="{c_right}" y1="{cy}" x2="{gx:.1f}" y2="{gy:.1f}" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="4 4" opacity="0.32"/>'
        )
        d_ang = target_deg - ang
        rot_spokes.append(
            f'<g>'
            f'<animateTransform attributeName="transform" type="rotate" values="0 {c_right} {cy};0 {c_right} {cy};{d_ang:.1f} {c_right} {cy};{d_ang:.1f} {c_right} {cy};0 {c_right} {cy}" '
            f'keyTimes="0;0.14;0.54;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f'<line x1="{c_right}" y1="{cy}" x2="{gx:.1f}" y2="{gy:.1f}" stroke="{BLUE}" stroke-width="2.2" opacity="0.82"/>'
            f"</g>"
        )
        if abs(ang - target_deg) > 10:
            ar = r * arc_frac
            a1 = math.radians(target_deg + (-6.0 if ang < target_deg else 6.0))
            ax0, ay0 = c_right + ar * math.cos(a0), cy + ar * math.sin(a0)
            ax1, ay1 = c_right + ar * math.cos(a1), cy + ar * math.sin(a1)
            sweep = 1 if ang < target_deg else 0
            rot_spokes.append(
                f'<path d="M {ax0:.1f} {ay0:.1f} A {ar:.1f} {ar:.1f} 0 0 {sweep} {ax1:.1f} {ay1:.1f}" fill="none" stroke="{BLUE}" stroke-width="1.8" marker-end="url(#a03-arr-blue)">'
                f'<animate attributeName="opacity" values="0.15;0.15;0.95;0.95;0.15" keyTimes="0;0.18;0.52;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</path>"
            )

    rsx, rsy, rpts = _vec_poly(c_right, cy, r - 6, target_deg, 18, 14)

    body = f"""
<text x="{c_left}" y="{cy - r - 24:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="15" fill="{INK_MUTED}" letter-spacing="2">NAIVE AVERAGING</text>
<circle cx="{c_left}" cy="{cy}" r="{r}" fill="{SURFACE}" stroke="{BORDER_MID}" stroke-width="1.6"/>
<line x1="{c_left - r}" y1="{cy}" x2="{c_left + r}" y2="{cy}" stroke="{BORDER}" stroke-width="1"/>
<line x1="{c_left}" y1="{cy - r}" x2="{c_left}" y2="{cy + r}" stroke="{BORDER}" stroke-width="1"/>
{''.join(naive_spokes)}
<line x1="{c_left}" y1="{cy}" x2="{lsx:.1f}" y2="{lsy:.1f}" stroke="{ORANGE}" stroke-width="5.5"/>
<polygon points="{lpts}" fill="{ORANGE}"/>
<text x="{c_left}" y="{cy + r + 52:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="36" fill="{ORANGE}">0.845</text>
<text x="{c_left}" y="{cy + r + 76:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{INK_SEC}">phase interference collapses resultant norm</text>

<line x1="560" y1="{cy}" x2="710" y2="{cy}" stroke="{INK}" stroke-width="2.4" class="march" marker-end="url(#a03-arr-ink)"/>
<text x="635" y="{cy - 18}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="12.5" fill="{INK}">R(p_c − p_i)</text>
<text x="635" y="{cy + 26}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{VIOLET}">+ log(m_r)</text>

<text x="{c_right}" y="{cy - r - 24:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="15" fill="{BLUE}" letter-spacing="2">PHASE-ALIGNED (FP32)</text>
<circle cx="{c_right}" cy="{cy}" r="{r}" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="2"/>
<line x1="{c_right - r}" y1="{cy}" x2="{c_right + r}" y2="{cy}" stroke="{BORDER}" stroke-width="1"/>
<line x1="{c_right}" y1="{cy - r}" x2="{c_right}" y2="{cy + r}" stroke="{BORDER}" stroke-width="1"/>
{''.join(rot_spokes)}
<g>
  <animate attributeName="opacity" values="0.22;0.22;1;1;0.22" keyTimes="0;0.38;0.58;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <line x1="{c_right}" y1="{cy}" x2="{rsx:.1f}" y2="{rsy:.1f}" stroke="{BLUE}" stroke-width="6"/>
  <polygon points="{rpts}" fill="{BLUE}"/>
</g>
<text x="{c_right}" y="{cy + r + 52:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="36" fill="{BLUE}">1.000</text>
<text x="{c_right}" y="{cy + r + 76:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{INK_SEC}">coherent prototype + exact softmax mass conservation</text>
"""
    return svg_shell("a03", "Phase-Aligned FP32 RoPE Coarsening", "COSINE 0.845 → 1.000", dur, BLUE, body)


# ---------------------------------------------------------------------------
# Tier-D Verbatim Express Bypass
# ---------------------------------------------------------------------------

def build_anim_04_tier_d_bypass() -> str:
    dur = 6.5
    y_in, y_top, y_bot = 286, 166, 396
    in_blocks = [(110, False), (160, False), (210, True), (260, False), (310, False)]
    in_svg = []
    for bx, is_rare in in_blocks:
        fill = BLUE if is_rare else SURFACE_ALT
        stroke = BLUE if is_rare else BORDER_MID
        in_svg.append(
            f'<rect x="{bx}" y="{y_in - 30}" width="38" height="60" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
        )

    press_slabs = []
    for ci in range(4):
        press_slabs.append(
            f'<rect x="{656 + ci * 42}" y="{y_bot - 28}" width="32" height="56" rx="0" fill="{SURFACE_ALT}" stroke="{BORDER_MID}" stroke-width="1.4">'
            f'<animate attributeName="height" values="56;56;38;38;56" keyTimes="0;0.34;0.54;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f'<animate attributeName="y" values="{y_bot - 28};{y_bot - 28};{y_bot - 19};{y_bot - 19};{y_bot - 28}" keyTimes="0;0.34;0.54;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</rect>"
        )

    body = f"""
{''.join(in_svg)}
<text x="229" y="{y_in + 56}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_SEC}">EVICTED STREAM (6+1 TYPED)</text>
<line x1="358" y1="{y_in}" x2="432" y2="{y_in}" stroke="{INK}" stroke-width="2.2"/>

<!-- Upper Express Bypass Rail -->
<path d="M 432 {y_in} L 502 {y_top} L 926 {y_top}" fill="none" stroke="{BLUE}" stroke-width="3.2" marker-end="url(#a04-arr-blue)"/>
<text x="712" y="{y_top - 48}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="11.8" fill="{BLUE}" letter-spacing="0.8">DIRECTIVE · SPEAKER · CODE · ENTITY · DECISION · ANCHOR</text>

<!-- Motion trail + gliding salient blue key -->
<rect x="706" y="{y_top - 30}" width="38" height="60" rx="0" fill="#DCE8F9" stroke="#B6D0F2" stroke-width="1.2" opacity="0.7"/>
<rect x="762" y="{y_top - 30}" width="38" height="60" rx="0" fill="#9BBCEB" stroke="#76A2E1" stroke-width="1.2" opacity="0.85"/>
<rect x="413" y="{y_in - 30}" width="38" height="60" rx="0" fill="{BLUE}" stroke="{BLUE}" stroke-width="1.8">
  <animate attributeName="x" values="413;483;1018;1018;413" keyTimes="0;0.18;0.62;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="y" values="{y_in - 30};{y_top - 30};{y_top - 30};{y_top - 30};{y_in - 30}" keyTimes="0;0.18;0.62;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="opacity" values="0;1;1;0;0" keyTimes="0;0.04;0.88;0.93;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>

<!-- Protected Tier-D Dock -->
<rect x="942" y="{y_top - 52}" width="190" height="104" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="2.4"/>
<text x="1037" y="{y_top - 66}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="16" fill="{BLUE}" letter-spacing="1.5">TIER-D · 1× PIN</text>
<rect x="1018" y="{y_top - 30}" width="38" height="60" rx="0" fill="{BLUE}" opacity="0.25">
  <animate attributeName="opacity" values="0.25;0.25;1;1;0.25" keyTimes="0;0.58;0.64;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>

<!-- Lower 4x Compactor Path -->
<path d="M 432 {y_in} L 502 {y_bot} L 626 {y_bot}" fill="none" stroke="{BORDER_MID}" stroke-width="2.4" marker-end="url(#a04-arr-muted)"/>
<rect x="636" y="{y_bot - 60}" width="206" height="120" rx="0" fill="{SURFACE}" stroke="{BORDER_MID}" stroke-width="1.8" stroke-dasharray="6 5"/>
<line x1="739" y1="{y_bot - 94}" x2="739" y2="{y_bot - 64}" stroke="{INK_SEC}" stroke-width="2" marker-end="url(#a04-arr-sec)">
  <animate attributeName="y1" values="{y_bot - 98};{y_bot - 98};{y_bot - 86};{y_bot - 86};{y_bot - 98}" keyTimes="0;0.34;0.54;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</line>
<line x1="739" y1="{y_bot + 94}" x2="739" y2="{y_bot + 64}" stroke="{INK_SEC}" stroke-width="2" marker-end="url(#a04-arr-sec)">
  <animate attributeName="y1" values="{y_bot + 98};{y_bot + 98};{y_bot + 86};{y_bot + 86};{y_bot + 98}" keyTimes="0;0.34;0.54;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</line>
{''.join(press_slabs)}
<line x1="842" y1="{y_bot}" x2="926" y2="{y_bot}" stroke="{BORDER_MID}" stroke-width="2.4" class="march" marker-end="url(#a04-arr-muted)"/>
<rect x="942" y="{y_bot - 26}" width="190" height="52" rx="0" fill="{SURFACE_DARK}" stroke="{INK_MUTED}" stroke-width="1.8"/>
<text x="1037" y="{y_bot + 6}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="16" fill="{INK_SEC}">TIER-M · 4×</text>

<text x="{W / 2:.1f}" y="532" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">Salient 6+1 typed keys bypass 4× compaction onto a verbatim 1× Tier-D rail with Soft Floor isolation.</text>
"""
    return svg_shell("a04", "Tier-D Verbatim Bypass & 6+1 Soft Floor", "TIER-2 · ANTI-STARVATION", dur, BLUE, body)


# ---------------------------------------------------------------------------
# Dual Abstention Gate & 2-Bit Belief Filter (2-Bit Ratchet Sieve + 2D Decision Plane)
# ---------------------------------------------------------------------------

def build_anim_05_abstention_gate() -> str:
    dur = 7.6

    lx, lw = 44, 426
    ly, lh = 94, 430

    left_svg = f"""
<text x="{lx}" y="80" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{INK}" letter-spacing="1.0">(a) 2-BIT BELIEF SIEVE</text>
<text x="{lx + lw}" y="80" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}">MONOTONIC RATCHET</text>
<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="0" fill="{SURFACE}" stroke="{BORDER_MID}" stroke-width="1.4"/>

<rect x="{lx + 18}" y="114" width="44" height="36" rx="0" fill="{SURFACE_ALT}" stroke="{BORDER}" stroke-width="1.2"/>
<text x="{lx + 40}" y="137" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" fill="{INK_MUTED}">00</text>
<text x="{lx + 74}" y="136" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_MUTED}">EMPTY</text>
<text x="{lx + lw - 18}" y="136" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}">unallocated</text>

<line x1="{lx + 40}" y1="150" x2="{lx + 40}" y2="174" stroke="{BORDER_MID}" stroke-width="1.4" marker-end="url(#a05-arr-muted)"/>
<text x="{lx + 54}" y="167" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_MUTED}">ingest fact</text>

<rect x="{lx + 18}" y="180" width="44" height="48" rx="0" fill="{SAGE}"/>
<text x="{lx + 40}" y="209" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="13.5" fill="{BG}">01</text>
<rect x="{lx + 70}" y="180" width="{lw - 88}" height="48" rx="0" fill="{BG}" stroke="{SAGE}" stroke-width="1.6"/>
<text x="{lx + 84}" y="200" font-family="{FONT_MONO}" font-weight="600" font-size="12" fill="{SAGE}">ACTIVE</text>
<text x="{lx + 84}" y="218" font-family="{FONT_SANS}" font-size="11" fill="{INK_SEC}">score × 1.0 → enter Decision Plane</text>

<line x1="{lx + 40}" y1="228" x2="{lx + 40}" y2="256" stroke="{INK_SEC}" stroke-width="1.4" marker-end="url(#a05-arr-sec)"/>
<text x="{lx + 54}" y="247" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_SEC}">revision / update</text>

<rect x="{lx + 18}" y="262" width="44" height="44" rx="0" fill="{BG}" stroke="{BORDER_MID}" stroke-width="1.4"/>
<text x="{lx + 40}" y="289" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="13" fill="{INK_SEC}">10</text>
<rect x="{lx + 70}" y="262" width="{lw - 88}" height="44" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1.2"/>
<text x="{lx + 84}" y="281" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{INK_SEC}">SUPERSEDED</text>
<text x="{lx + 84}" y="298" font-family="{FONT_SANS}" font-size="11" fill="{INK_MUTED}">penalized ↓ (newer revision wins)</text>

<line x1="{lx + 40}" y1="306" x2="{lx + 40}" y2="334" stroke="{INK}" stroke-width="1.6" marker-end="url(#a05-arr-ink)"/>
<text x="{lx + 54}" y="325" font-family="{FONT_MONO}" font-size="9.5" fill="{INK}">revoke() · irreversible</text>

<rect x="{lx + 18}" y="340" width="44" height="50" rx="0" fill="{INK}"/>
<text x="{lx + 40}" y="370" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="13.5" fill="{BG}">11</text>
<rect x="{lx + 70}" y="340" width="{lw - 88}" height="50" rx="0" fill="{INK}"/>
<text x="{lx + 84}" y="361" font-family="{FONT_MONO}" font-weight="600" font-size="12" fill="{BG}">REVOKED · MASK = −∞</text>
<text x="{lx + 84}" y="379" font-family="{FONT_MONO}" font-size="10.5" fill="#C8CDD5">hard-excluded before scoring · 0% leak</text>

<!-- Bottom KPIs -->
<line x1="{lx + 18}" y1="418" x2="{lx + lw - 18}" y2="418" stroke="{BORDER}" stroke-width="1.2"/>
<text x="{lx + 20}" y="478" font-family="{FONT_DISPLAY}" font-weight="300" font-size="40" letter-spacing="-1" fill="{SAGE}">0%</text>
<text x="{lx + 92}" y="460" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">LEAKAGE</text>
<text x="{lx + 92}" y="476" font-family="{FONT_SANS}" font-size="10.5" fill="{INK_SEC}">revoked &amp; swap</text>

<line x1="{lx + 216}" y1="436" x2="{lx + 216}" y2="490" stroke="{BORDER}" stroke-width="1"/>

<text x="{lx + 232}" y="478" font-family="{FONT_DISPLAY}" font-weight="300" font-size="36" letter-spacing="-1" fill="{BLUE}">100%</text>
<text x="{lx + 334}" y="460" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">ABSTAIN</text>
<text x="{lx + 334}" y="476" font-family="{FONT_SANS}" font-size="10.5" fill="{INK_SEC}">64K OOD</text>
"""

    conn_ab = f"""
<line x1="{lx + lw}" y1="204" x2="520" y2="204" stroke="{SAGE}" stroke-width="2.2" class="march" marker-end="url(#a05-arr-sage)"/>
<line x1="{lx + lw}" y1="284" x2="520" y2="284" stroke="{BORDER_MID}" stroke-width="1.4" stroke-dasharray="4 4" marker-end="url(#a05-arr-muted)"/>
"""

    rx, ry, rw, rh = 528, 94, 708, 430
    px0, py0 = 602.0, 120.0
    pw, ph = 430.0, 344.0

    def map_x(v: float) -> float:
        return px0 + v * pw

    def map_y(v: float) -> float:
        return py0 + (1.0 - v) * ph

    tau_rel = 0.18
    tau_swap = 0.22

    admit_pts = f"{map_x(0):.1f},{map_y(1):.1f} {map_x(1 - tau_swap):.1f},{map_y(1):.1f} {map_x(0):.1f},{map_y(tau_swap):.1f}"
    swap_pts = (
        f"{map_x(0):.1f},{map_y(tau_swap):.1f} "
        f"{map_x(1 - tau_swap):.1f},{map_y(1):.1f} "
        f"{map_x(1):.1f},{map_y(1):.1f} "
        f"{map_x(1):.1f},{map_y(tau_rel):.1f} "
        f"{map_x(0):.1f},{map_y(tau_rel):.1f}"
    )
    floor_pts = (
        f"{map_x(0):.1f},{map_y(tau_rel):.1f} "
        f"{map_x(1):.1f},{map_y(tau_rel):.1f} "
        f"{map_x(1):.1f},{map_y(0):.1f} "
        f"{map_x(0):.1f},{map_y(0):.1f}"
    )

    p1x, p1y = map_x(0.21), map_y(0.79)
    p2x, p2y = map_x(0.51), map_y(0.54)
    p3x, p3y = map_x(0.08), map_y(0.09)

    ox, ow = 1068, 152

    right_svg = f"""
<text x="{rx}" y="80" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{INK}" letter-spacing="1.0">(b) DUAL ABSTENTION DECISION PLANE</text>
<text x="{rx + rw}" y="80" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SEC}">S(q) ≥ τ_rel ∧ Λ_swap ≥ τ</text>
<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="0" fill="{BG}" stroke="{BORDER_MID}" stroke-width="1.4"/>

<!-- Shaded Decision Regions -->
<polygon points="{admit_pts}" fill="{SAGE_BG}"/>
<polygon points="{swap_pts}" fill="{ORANGE_BG}"/>
<polygon points="{floor_pts}" fill="{SURFACE}"/>

<!-- Gridlines at 0.5 -->
<line x1="{map_x(0.5):.1f}" y1="{py0:.1f}" x2="{map_x(0.5):.1f}" y2="{py0 + ph:.1f}" stroke="{BORDER}" stroke-width="0.9" opacity="0.6"/>
<line x1="{px0:.1f}" y1="{map_y(0.5):.1f}" x2="{px0 + pw:.1f}" y2="{map_y(0.5):.1f}" stroke="{BORDER}" stroke-width="0.9" opacity="0.6"/>

<!-- Reference diagonal y = x -->
<line x1="{map_x(0):.1f}" y1="{map_y(0):.1f}" x2="{map_x(1):.1f}" y2="{map_y(1):.1f}" stroke="{BORDER_MID}" stroke-width="1.1" stroke-dasharray="4 4"/>
<text x="{map_x(0.76):.1f}" y="{map_y(0.66):.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_MUTED}" transform="rotate(-38.5 {map_x(0.76):.1f} {map_y(0.66):.1f})">S(q) = S(q_swap)</text>

<!-- Boundary 1: Swap Margin Line -->
<line x1="{map_x(0):.1f}" y1="{map_y(tau_swap):.1f}" x2="{map_x(1 - tau_swap):.1f}" y2="{map_y(1):.1f}" stroke="{ORANGE}" stroke-width="2.2"/>
<text x="{map_x(0.36):.1f}" y="{map_y(0.62):.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{ORANGE}" transform="rotate(-38.5 {map_x(0.36):.1f} {map_y(0.62):.1f})">Λ_swap = τ</text>

<!-- Boundary 2: Relevance Floor -->
<line x1="{map_x(0):.1f}" y1="{map_y(tau_rel):.1f}" x2="{map_x(1):.1f}" y2="{map_y(tau_rel):.1f}" stroke="{INK_SEC}" stroke-width="1.8" stroke-dasharray="6 4"/>
<text x="{map_x(0.98):.1f}" y="{map_y(tau_rel) - 7:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="10" fill="{INK_SEC}">τ_rel = 0.18</text>

<!-- Region Labels -->
<text x="{map_x(0.04):.1f}" y="{map_y(0.93):.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{SAGE}">ADMIT REGION</text>

<text x="{map_x(0.96):.1f}" y="{map_y(0.32):.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{ORANGE}">ABSTAIN · SWAP ZONE</text>
<text x="{map_x(0.96):.1f}" y="{map_y(0.26):.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">entity swap collapses margin</text>

<text x="{map_x(0.96):.1f}" y="{map_y(0.07):.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="{INK_MUTED}">ABSTAIN · LOW EVIDENCE FLOOR</text>

<!-- Plot Axes -->
<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="0" fill="none" stroke="{INK}" stroke-width="1.6"/>
<text x="{map_x(0):.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">0.0</text>
<text x="{map_x(0.5):.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">0.5</text>
<text x="{map_x(1):.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">1.0</text>
<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">Counterfactual Swap Score  S(q_swap)</text>

<text x="{px0 - 8:.1f}" y="{map_y(0) + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">0.0</text>
<text x="{px0 - 8:.1f}" y="{map_y(0.5) + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">0.5</text>
<text x="{px0 - 8:.1f}" y="{map_y(1) + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">1.0</text>
<text x="{px0 - 44:.1f}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}" transform="rotate(-90 {px0 - 44:.1f} {py0 + ph / 2:.1f})">Query Evidence Score  S(q)</text>

<!-- PROBE 1: VALID MATCH ("Atlas") -->
<line x1="{p1x:.1f}" y1="{p1y:.1f}" x2="{p1x:.1f}" y2="{map_y(0.21):.1f}" stroke="{SAGE}" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.75"/>
<rect x="{p1x - 11:.1f}" y="{p1y - 11:.1f}" width="22" height="22" rx="0" fill="none" stroke="{BLUE}" stroke-width="1.6" opacity="0.7">
  <animate attributeName="opacity" values="0.7;0.1;0.9;0.1;0.7" keyTimes="0;0.25;0.5;0.75;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<rect x="{p1x - 6:.1f}" y="{p1y - 6:.1f}" width="12" height="12" rx="0" fill="{BLUE}" stroke="{INK}" stroke-width="1.2"/>
<text x="{p1x + 14:.1f}" y="{p1y - 4:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{BLUE}">"Atlas" match</text>
<text x="{p1x + 14:.1f}" y="{p1y + 11:.1f}" font-family="{FONT_MONO}" font-size="9.5" fill="{SAGE}">Λ = +0.58 ≥ τ</text>

<!-- Exit arrow to GPU RECALL -->
<line x1="{p1x + 108:.1f}" y1="{p1y:.1f}" x2="{ox - 8}" y2="{p1y:.1f}" stroke="{SAGE}" stroke-width="2.2" class="march" marker-end="url(#a05-arr-sage)"/>

<!-- PROBE 2: SWAPPED ENTITY ("Borealis") -->
<rect x="{p2x - 11:.1f}" y="{p2y - 11:.1f}" width="22" height="22" rx="0" fill="none" stroke="{ORANGE}" stroke-width="1.6" opacity="0.2">
  <animate attributeName="opacity" values="0.2;0.95;0.2;0.2" keyTimes="0;0.55;0.80;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<rect x="{p2x - 6:.1f}" y="{p2y - 6:.1f}" width="12" height="12" rx="0" fill="{ORANGE}" stroke="{INK}" stroke-width="1.2"/>
<text x="{p2x + 14:.1f}" y="{p2y - 4:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="10.5" fill="{ORANGE}">"Borealis" swap</text>
<text x="{p2x + 14:.1f}" y="{p2y + 11:.1f}" font-family="{FONT_MONO}" font-size="9.5" fill="{INK_SEC}">Λ = +0.03 &lt; τ</text>

<!-- PROBE 3: OOD / ABSENT -->
<rect x="{p3x - 5:.1f}" y="{p3y - 5:.1f}" width="10" height="10" rx="0" fill="{INK_SEC}"/>
<text x="{p3x + 14:.1f}" y="{p3y + 4:.1f}" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">OOD absent (0.09)</text>

<!-- Output Terminals -->
<rect x="{ox}" y="120" width="{ow}" height="122" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.8">
  <animate attributeName="fill" values="{SAGE_BG};#D8EFE3;{SAGE_BG};{SAGE_BG}" keyTimes="0;0.24;0.46;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<text x="{ox + 12}" y="144" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{SAGE}">GPU RECALL</text>
<line x1="{ox + 12}" y1="154" x2="{ox + ow - 12}" y2="154" stroke="{SAGE}" stroke-width="1" opacity="0.4"/>
<text x="{ox + 12}" y="176" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{INK}">"Atlas" KV</text>
<text x="{ox + 12}" y="194" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">1× Tier-D slot</text>
<text x="{ox + 12}" y="214" font-family="{FONT_MONO}" font-size="10" fill="{SAGE}">ADMITTED ✓</text>

<rect x="{ox}" y="264" width="{ow}" height="200" rx="0" fill="{SURFACE}" stroke="{BORDER_MID}" stroke-width="1.4" stroke-dasharray="5 4"/>
<text x="{ox + 12}" y="290" font-family="{FONT_MONO}" font-weight="600" font-size="11" fill="{ORANGE}">ABSTAIN</text>
<line x1="{ox + 12}" y1="300" x2="{ox + ow - 12}" y2="300" stroke="{BORDER}" stroke-width="1"/>
<text x="{ox + 12}" y="324" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">No KV injected</text>
<text x="{ox + 12}" y="344" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">Swap rejected</text>
<text x="{ox + 12}" y="364" font-family="{FONT_MONO}" font-size="10" fill="{INK_SEC}">OOD rejected</text>
<rect x="{ox + 12}" y="394" width="{ow - 24}" height="48" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>
<text x="{ox + ow / 2:.1f}" y="416" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{INK}">"Not specified"</text>
<text x="{ox + ow / 2:.1f}" y="432" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SAGE}">0% LEAK</text>
"""

    body = left_svg + conn_ab + right_svg
    return svg_shell("a05", "Dual Abstention Gate & 2-Bit Belief Filter", "TIER-3 · 2-BIT SIEVE & DUAL DECISION PLANE", dur, ORANGE, body)


# ---------------------------------------------------------------------------
# Strict Total-O(1) Flat VRAM 4K -> 1M
# ---------------------------------------------------------------------------

def build_anim_06_flat_o1_1m() -> str:
    dur = 7.5
    cx0, cy0, cw, ch = 152, 86, 950, 354
    log_min, log_max = math.log10(16.0), math.log10(65536.0)

    def y_for_mib(mib: float) -> float:
        f = (math.log10(max(mib, 16.0)) - log_min) / (log_max - log_min)
        return cy0 + ch * (1.0 - f)

    px0, pw = cx0 + 28, cw - 28
    ticks = [(0.0, "4K"), (0.25, "16K"), (0.5, "64K"), (0.75, "256K"), (1.0, "1M")]

    grids = []
    for mib_v, lbl in [(16384, "16 GB"), (1024, "1 GB"), (64, "64 MB")]:
        gy = y_for_mib(mib_v)
        is_ceil = mib_v == 16384
        dash = ' stroke-dasharray="8 6"' if is_ceil else ""
        grids.append(
            f'<line x1="{cx0}" y1="{gy:.1f}" x2="{cx0 + cw}" y2="{gy:.1f}" stroke="{ORANGE if is_ceil else GRID}" stroke-width="{2.0 if is_ceil else 1.1}"{dash}/>'
            f'<text x="{cx0 - 16}" y="{gy + 5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="{"600" if is_ceil else "400"}" font-size="14" fill="{ORANGE if is_ceil else INK_MUTED}">{lbl}</text>'
        )

    fkv_pts = []
    for frac, _ in ticks:
        toks = 4096 * (256 ** frac)
        mib = 144.0 * (toks / 4096.0)
        fkv_pts.append(f"{px0 + frac * pw:.1f},{y_for_mib(mib):.1f}")

    y_flat = y_for_mib(61.92)
    nodes = []
    x_labels = []
    for frac, lbl in ticks:
        xx = px0 + frac * pw
        t_hit = 0.20 + frac * 0.48
        nodes.append(
            f'<rect x="{xx - 5:.1f}" y="{y_flat - 5:.1f}" width="10" height="10" rx="0" fill="{BLUE}">'
            f'<animate attributeName="opacity" values="0.2;0.2;1;1;0.2" keyTimes="0;{max(0.01, t_hit - 0.04):.2f};{t_hit:.2f};0.92;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</rect>"
        )
        x_labels.append(
            f'<text x="{xx:.1f}" y="{cy0 + ch + 28}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14" fill="{INK_SEC}">{lbl}</text>'
        )

    extra_defs = (
        f'<clipPath id="a06-fkv-clip"><rect x="{px0 - 8}" y="{cy0 - 8}" width="{pw + 16}" height="{ch + 16}">'
        f'<animate attributeName="width" values="180;{pw + 16};{pw + 16};180" keyTimes="0;0.38;0.92;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
        f"</rect></clipPath>"
    )

    body = f"""
{''.join(grids)}
<text x="{cx0 + 18}" y="{y_for_mib(16384) - 10:.1f}" text-anchor="start" font-family="{FONT_MONO}" font-size="12" fill="{ORANGE}">FULL-KV O(T) BREACHES 16 GB VRAM</text>
<polyline points="{' '.join(fkv_pts)}" fill="none" stroke="{ORANGE}" stroke-width="1.4" stroke-dasharray="6 6" opacity="0.30"/>
<g clip-path="url(#a06-fkv-clip)">
  <polyline points="{' '.join(fkv_pts)}" fill="none" stroke="{ORANGE}" stroke-width="2.8" stroke-dasharray="9 6" opacity="0.90"/>
</g>
<line x1="{px0}" y1="{y_flat:.1f}" x2="{px0 + pw}" y2="{y_flat:.1f}" stroke="{BLUE}" stroke-width="2.0" opacity="0.28"/>
<line x1="{px0}" y1="{y_flat:.1f}" x2="{px0 + pw}" y2="{y_flat:.1f}" stroke="{BLUE}" stroke-width="5.2">
  <animate attributeName="x2" values="{px0 + 180};{px0 + 180};{px0 + pw};{px0 + pw}" keyTimes="0;0.14;0.68;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</line>
{''.join(nodes)}
<rect x="{px0 + pw - 14:.1f}" y="{y_flat - 14:.1f}" width="28" height="28" rx="0" fill="none" stroke="{BLUE}" stroke-width="1.8" opacity="0">
  <animate attributeName="opacity" values="0;0;0.85;0;0" keyTimes="0;0.68;0.74;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0 + ch}" stroke="{INK}" stroke-width="1.8"/>
<line x1="{cx0}" y1="{cy0 + ch}" x2="{cx0 + cw}" y2="{cy0 + ch}" stroke="{INK}" stroke-width="1.8"/>
{''.join(x_labels)}
<text x="{cx0 + cw + 14}" y="{y_flat + 5:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="16" fill="{BLUE}">61.9 MiB</text>
<text x="{cx0 + cw - 12}" y="{y_flat - 44:.1f}" text-anchor="end" font-family="{FONT_DISPLAY}" font-weight="300" font-size="68" letter-spacing="-1.5" fill="{BLUE}">Δ = 0 B</text>
<text x="{W / 2:.1f}" y="532" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">GPU KV VRAM stays strictly flat at 61.9 MiB (Qwen2.5-3B) from 4K to 1M tokens — 0 B growth.</text>
"""
    return svg_shell("a06", "Strict Total-O(1) VRAM Across 4K → 1M Tokens", "INV-4 · INV-5 · INV-6", dur, BLUE, body, extra_defs=extra_defs)


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("No headless Chromium/Edge browser found")


def render_contact_sheet(svg_paths: list[Path], out_png: Path) -> None:
    browser = _find_browser()
    cards = []
    for p in svg_paths:
        svg_txt = p.read_text(encoding="utf-8")
        cards.append(
            f'<div class="card"><div class="cap">{esc(p.name)}</div><div class="box">{svg_txt}</div></div>'
        )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<style>
body {{ margin: 20px; background: #F0F0F0; font-family: 'Cascadia Mono', Consolas, monospace; }}
.grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; width: 2000px; }}
.card {{ background: #FFF; padding: 10px; border: 1px solid #CCC; }}
.cap {{ font-size: 14px; color: #333; margin-bottom: 6px; }}
.box svg {{ display: block; width: 100%; height: auto; }}
</style></head>
<body><div class="grid">{''.join(cards)}</div></body></html>"""
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "qa.html"
        hp.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--virtual-time-budget=4200",
                "--window-size=2040,1480",
                "--force-device-scale-factor=1",
                f"--screenshot={out_png}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 6 technical animated SVGs for Noesis-Halo README (no logo, no numbered badges).")
    ap.add_argument("--qa-out", type=Path, default=None, help="Optional path to render a 2x3 visual QA contact sheet PNG.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("anim_01_zero_bit_lock.svg", build_anim_01_zero_bit_lock),
        ("anim_02_working_desk_pyramid.svg", build_anim_02_working_desk_pyramid),
        ("anim_03_rope_phase.svg", build_anim_03_rope_phase),
        ("anim_04_tier_d_bypass.svg", build_anim_04_tier_d_bypass),
        ("anim_05_abstention_gate.svg", build_anim_05_abstention_gate),
        ("anim_06_flat_o1_1m.svg", build_anim_06_flat_o1_1m),
    ]
    paths: list[Path] = []
    for fname, fn in specs:
        svg_text = fn()
        ET.fromstring(svg_text)  # Strict XML validation
        out_p = OUT_DIR / fname
        out_p.write_text(svg_text, encoding="utf-8")
        paths.append(out_p)
        print(f"OK: {fname} ({out_p.stat().st_size:,} B)")

    if args.qa_out is not None:
        args.qa_out.parent.mkdir(parents=True, exist_ok=True)
        render_contact_sheet(paths, args.qa_out)
        print(f"QA SHEET: {args.qa_out} ({args.qa_out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
