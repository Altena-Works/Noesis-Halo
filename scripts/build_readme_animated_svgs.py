#!/usr/bin/env python3
"""Generate 8 self-contained GitHub-compatible Animated SVGs for Noesis-Halo README.

Adapted directly from the 12-scene launch video visual grammar
(`video/noesis-halo/remotion/src/scenes/Scene*.tsx`):
  - White-base monochrome architectural craft (#FFFFFF, #1A1A1A, sharp rx="0")
    + surgical low-saturation accents (#4A7FD4, #4C9675, #E58343, #7E6BC4).
  - Pure SVG SMIL (<animate>, <animateTransform>) + CSS @keyframes (zero <script>,
    works natively inside GitHub README <img> tags and respects prefers-reduced-motion).
  - Compact 1280x560 widescreen frame tailored for inline README section walkthroughs.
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

TERM_BG = "#141619"
TERM_BAR = "#1D2026"
TERM_BORDER = "#2F343D"
TERM_INK = "#ECEEF2"
TERM_DIM = "#8E96A4"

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
    num: str,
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
<text x="28" y="31" font-family="{FONT_MONO}" font-weight="600" font-size="13" fill="{accent}">{esc(num)}</text>
<text x="60" y="32" font-family="{FONT_DISPLAY}" font-weight="300" font-size="19" fill="{INK}">{esc(title)}</text>
<text x="{W - 28}" y="31" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_SEC}" letter-spacing="1.2">{esc(tag)}</text>
{body}
<rect x="0" y="{H - 3}" width="{W}" height="3" rx="0" fill="{SURFACE_ALT}"/>
<rect x="0" y="{H - 3}" width="0" height="3" rx="0" fill="{accent}">
  <animate attributeName="width" values="0;{W}" keyTimes="0;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
</svg>
"""


# ---------------------------------------------------------------------------
# 01. Zero-Bit Frozen Backbone Lock (Scene05ZeroBitLock)
# ---------------------------------------------------------------------------

def build_anim_01_zero_bit_lock() -> str:
    dur = 7.0
    cols, rows = 26, 13
    cell, gap = 20, 5
    grid_w = cols * cell + (cols - 1) * gap  # 645
    grid_h = rows * cell + (rows - 1) * gap  # 320
    pad = 18
    vault_w = grid_w + pad * 2  # 681
    vault_h = grid_h + pad * 2  # 356
    vx, vy = 152, 86

    rx_final = vx + vault_w + 68  # 901
    rail_w = cell + pad * 2  # 56
    rail_cells = 5
    rail_h = rail_cells * cell + (rail_cells - 1) * gap + pad * 2  # 156
    ry = vy + (vault_h - rail_h) / 2  # 186

    cells_svg = []
    for r in range(rows):
        for c in range(cols):
            cx_i = vx + pad + c * (cell + gap)
            cy_i = vy + pad + r * (cell + gap)
            # Subtle shimmer as SHA-256 verification sweep passes column c
            t_hit = 0.28 + (c / max(cols - 1, 1)) * 0.34
            t_pre = max(0.0, t_hit - 0.03)
            t_post = min(0.99, t_hit + 0.06)
            cells_svg.append(
                f'<rect x="{cx_i}" y="{cy_i}" width="{cell}" height="{cell}" rx="0" fill="{INK}">'
                f'<animate attributeName="fill" values="{INK};{INK};{SAGE};{INK};{INK}" '
                f'keyTimes="0;{t_pre:.3f};{t_hit:.3f};{t_post:.3f};1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                f"</rect>"
            )

    # +5 External Gist Rail cells
    rail_rects = []
    for k in range(rail_cells):
        ky = ry + pad + k * (cell + gap)
        rail_rects.append(
            f'<rect x="{rx_final + pad}" y="{ky:.1f}" width="{cell}" height="{cell}" rx="0" fill="{BLUE}"/>'
        )

    # Magnetic dock connectors
    conns = []
    for sq_idx in (1, 3):
        yc = ry + pad + sq_idx * (cell + gap) + cell / 2
        conns.append(
            f'<line x1="{rx_final}" y1="{yc:.1f}" x2="{vx + vault_w + 8}" y2="{yc:.1f}" '
            f'stroke="{BLUE}" stroke-width="2.2" marker-end="url(#a01-arr-blue)">'
            f'<animate attributeName="opacity" values="0.25;0.25;1;1;0.25" keyTimes="0;0.14;0.24;0.92;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</line>"
        )

    extra_defs = f'<clipPath id="a01-vault-clip"><rect x="{vx + 2}" y="{vy + 2}" width="{vault_w - 4}" height="{vault_h - 4}"/></clipPath>'

    body = f"""
<rect x="{vx}" y="{vy}" width="{vault_w}" height="{vault_h}" rx="0" fill="{SURFACE}" stroke="{INK}" stroke-width="2.5"/>
{''.join(cells_svg)}
<g clip-path="url(#a01-vault-clip)">
  <rect x="{vx - 50}" y="{vy}" width="46" height="{vault_h}" fill="{SAGE}" opacity="0.20">
    <animate attributeName="x" values="{vx - 50};{vx - 50};{vx + vault_w + 10};{vx + vault_w + 10}" keyTimes="0;0.26;0.64;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  </rect>
  <line x1="{vx - 27}" y1="{vy}" x2="{vx - 27}" y2="{vy + vault_h}" stroke="{SAGE}" stroke-width="2.2" opacity="0.75">
    <animate attributeName="x1" values="{vx - 27};{vx - 27};{vx + vault_w + 33};{vx + vault_w + 33}" keyTimes="0;0.26;0.64;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
    <animate attributeName="x2" values="{vx - 27};{vx - 27};{vx + vault_w + 33};{vx + vault_w + 33}" keyTimes="0;0.26;0.64;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  </line>
</g>
{''.join(conns)}
<g>
  <animateTransform attributeName="transform" type="translate" values="64 0;0 0;0 0;64 0" keyTimes="0;0.18;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <rect x="{rx_final}" y="{ry:.1f}" width="{rail_w}" height="{rail_h:.1f}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="2.2"/>
  {''.join(rail_rects)}
  <text x="{rx_final + rail_w / 2:.1f}" y="{ry + rail_h + 30:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="18" fill="{BLUE}">+5 GIST</text>
  <text x="{rx_final + rail_w / 2:.1f}" y="{ry - 14:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_SEC}">EXTERNAL</text>
</g>
<text x="{vx}" y="502" font-family="{FONT_DISPLAY}" font-weight="300" font-size="56" letter-spacing="-1.5" fill="{SAGE}">0-bit</text>
<text x="{vx + 158}" y="497" font-family="{FONT_SANS}" font-size="13" fill="{INK_SEC}">weight mutation · read-only hooks &amp; Cache API</text>
<text x="{vx + vault_w}" y="497" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="15.5" fill="{INK}">338 / 338 FROZEN</text>
<text x="{rx_final + rail_w / 2:.1f}" y="497" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" fill="{SAGE}" opacity="0.72">
  SHA-256 VERIFIED
  <animate attributeName="opacity" values="0.65;0.65;1;1;0.65" keyTimes="0;0.58;0.66;0.92;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</text>
"""
    return svg_shell("a01", "01", "Zero-Bit Frozen Backbone Lock", "INV-1 · INV-2 · INV-3", dur, SAGE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# 02. Fixed GPU Desk & 1x -> 4x -> 16x Pyramid (Scene06WorkingDesk)
# ---------------------------------------------------------------------------

def build_anim_02_working_desk_pyramid() -> str:
    dur = 7.0
    cx = W / 2
    dw, dh = 860, 74
    dx, dy = cx - dw / 2, 92
    by, bh = dy + 11, dh - 22

    # Live streaming token ticks inside Recent bay
    recent_x = dx + 350
    recent_w = 496
    ticks = []
    step = 24.0
    for ti in range(23):
        x_base = recent_x + 8 + ti * step
        op = 0.30 + 0.65 * min(1.0, max(0.0, (ti / 21.0)))
        ticks.append(
            f'<rect x="{x_base:.1f}" y="{by + 9}" width="15" height="{bh - 18}" rx="0" fill="{BLUE}" opacity="{op:.2f}"/>'
        )

    tiers = [
        ("Tier-R · Raw FIFO", 216, 860, 32, SURFACE, INK, "1×", 0.16, 0.32),
        ("Tier-M · Phase-Aligned", 326, 640, 12, SURFACE_ALT, INK_SEC, "4×", 0.36, 0.56),
        ("Tier-L · Macro Prototypes", 436, 420, 4, SURFACE_DARK, INK_MUTED, "16×", 0.58, 0.78),
    ]
    th = 58
    tiers_svg = []
    for idx, (label, ty, tw, n, fill, stroke, mult, t0, t1) in enumerate(tiers):
        tx = cx - tw / 2
        gap_b = 5
        bw = (tw - (n - 1) * gap_b) / n
        rects = []
        for bi in range(n):
            bx = tx + bi * (bw + gap_b)
            is_hi = (bi == 0 or bi == n // 2)
            rects.append(
                f'<rect x="{bx:.1f}" y="{ty}" width="{bw:.1f}" height="{th}" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
            )
            if is_hi:
                rects.append(
                    f'<rect x="{bx:.1f}" y="{ty}" width="{bw:.1f}" height="{th}" rx="0" fill="{SAGE}" opacity="0">'
                    f'<animate attributeName="opacity" values="0;0;0.28;0.28;0;0" keyTimes="0;{t0:.2f};{(t0+0.05):.2f};{t1:.2f};{(t1+0.06):.2f};1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
                    f"</rect>"
                )
        tiers_svg.append("".join(rects))
        tiers_svg.append(
            f'<text x="{cx + 455:.1f}" y="{ty + th / 2 + 7:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="21" fill="{INK if idx == 0 else INK_SEC}">{mult}</text>'
        )
        tiers_svg.append(
            f'<text x="{cx - 455:.1f}" y="{ty + th / 2 + 5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{INK_SEC}">{esc(label)}</text>'
        )
        if idx < len(tiers) - 1:
            _, nty, ntw, *_ = tiers[idx + 1]
            tiers_svg.append(
                f'<line x1="{tx:.1f}" y1="{ty + th + 4}" x2="{cx - ntw / 2:.1f}" y2="{nty - 4}" stroke="{BORDER_MID}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                f'<line x1="{tx + tw:.1f}" y1="{ty + th + 4}" x2="{cx + ntw / 2:.1f}" y2="{nty - 4}" stroke="{BORDER_MID}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                f'<line x1="{cx:.1f}" y1="{ty + th}" x2="{cx:.1f}" y2="{nty - 6}" stroke="{INK_SEC}" stroke-width="1.8" class="march" marker-end="url(#a02-arr-sec)"/>'
            )

    extra_defs = f'<clipPath id="a02-recent-clip"><rect x="{recent_x + 4:.1f}" y="{by + 4}" width="{recent_w - 8}" height="{bh - 8}"/></clipPath>'

    body = f"""
<text x="{dx:.1f}" y="{dy - 12}" font-family="{FONT_MONO}" font-weight="600" font-size="13" fill="{INK}" letter-spacing="1.5">FIXED GPU WORKING DESK (S=4 | K=512 | W=1,024)</text>
<text x="{dx + dw:.1f}" y="{dy - 12}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="11.5" fill="{BLUE}" letter-spacing="1.0">RECENT RING (W=1,024)</text>
<rect x="{dx:.1f}" y="{dy}" width="{dw}" height="{dh}" rx="0" fill="{BG}" stroke="{INK}" stroke-width="2.4"/>
<rect x="{dx + 14:.1f}" y="{by}" width="54" height="{bh}" rx="0" fill="{INK}"/>
<text x="{dx + 41:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{BG}">S=4</text>
<rect x="{dx + 78:.1f}" y="{by}" width="260" height="{bh}" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="1.8"/>
<text x="{dx + 208:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="12" fill="{SAGE}">RECALL BAY (K=512)</text>
<rect x="{recent_x:.1f}" y="{by}" width="{recent_w}" height="{bh}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.8"/>
<g clip-path="url(#a02-recent-clip)">
  <g>
    <animateTransform attributeName="transform" type="translate" values="0 0;-24 0" dur="0.9s" repeatCount="indefinite"/>
    {''.join(ticks)}
  </g>
</g>
<line x1="{cx:.1f}" y1="{dy + dh}" x2="{cx:.1f}" y2="210" stroke="{INK}" stroke-width="2.2" class="march" marker-end="url(#a02-arr-ink)"/>
<rect x="{cx - 7:.1f}" y="{dy + dh + 2}" width="14" height="14" rx="0" fill="{BLUE}">
  <animate attributeName="y" values="{dy + dh + 2};216;326;436;436" keyTimes="0;0.24;0.52;0.78;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="opacity" values="0;1;1;0.9;0" keyTimes="0;0.08;0.76;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
{''.join(tiers_svg)}
<text x="{cx:.1f}" y="534" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">Fixed GPU desk evicts sealed 16-token pages downward into a bounded 1× → 4× → 16× Host pyramid.</text>
"""
    return svg_shell("a02", "02", "Fixed GPU Desk & Hierarchical KV Pyramid", "TIER-0 · TIER-1 · O(1)", dur, BLUE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# 03. Phase-Aligned FP32 RoPE Coarsening (Scene08RopePhase)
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

    # Left naive spokes
    naive_spokes = []
    for ang in naive_angles:
        rad = math.radians(ang)
        x2 = c_left + (r - 12) * math.cos(rad)
        y2 = cy + (r - 12) * math.sin(rad)
        naive_spokes.append(
            f'<line x1="{c_left}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK_MUTED}" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#a03-arr-muted)"/>'
        )
    lsx, lsy, lpts = _vec_poly(c_left, cy, 86.0, -1.5, 16, 13)

    # Right rotating spokes + curved guide arcs converging to target_deg (-22 deg)
    rot_spokes = []
    for ang, arc_frac in [(-74.0, 0.68), (-26.0, 0.36), (24.0, 0.48), (72.0, 0.60)]:
        a0 = math.radians(ang)
        gx = c_right + (r - 12) * math.cos(a0)
        gy = cy + (r - 12) * math.sin(a0)
        rot_spokes.append(
            f'<line x1="{c_right}" y1="{cy}" x2="{gx:.1f}" y2="{gy:.1f}" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="4 4" opacity="0.32"/>'
        )
        # Animated rotating spoke from ang -> target_deg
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
    return svg_shell("a03", "03", "Phase-Aligned FP32 RoPE Coarsening", "COSINE 0.845 → 1.000", dur, BLUE, body)


# ---------------------------------------------------------------------------
# 04. Tier-D Verbatim Express Bypass (Scene07TierDBypass)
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

    # 4 slabs inside compression press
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
    return svg_shell("a04", "04", "Tier-D Verbatim Bypass & 6+1 Soft Floor", "TIER-2 · ANTI-STARVATION", dur, BLUE, body)


# ---------------------------------------------------------------------------
# 05. Dual Abstention Gate (Scene09AbstentionGate)
# ---------------------------------------------------------------------------

def build_anim_05_abstention_gate() -> str:
    dur = 6.5
    cy = 292
    shutter_x = 640
    rx, ry, rw, rh = 776, 152, 290, 280

    sparks = []
    for dy_i in (-44, -20, 20, 44):
        sparks.append(
            f'<line x1="{shutter_x - 24}" y1="{cy + dy_i * 0.55:.1f}" x2="{shutter_x - 42}" y2="{cy + dy_i}" '
            f'stroke="{ORANGE}" stroke-width="2.4" opacity="0">'
            f'<animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.41;0.45;0.74;0.86;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
            f"</line>"
        )

    body = f"""
<line x1="176" y1="{cy - 34}" x2="176" y2="{cy + 34}" stroke="{BORDER_MID}" stroke-width="2.5"/>
<line x1="176" y1="{cy}" x2="{shutter_x - 24}" y2="{cy}" stroke="{ORANGE}" stroke-width="4.5" stroke-dasharray="14 10" class="march"/>
<text x="176" y="{cy + 62}" font-family="{FONT_MONO}" font-size="11.5" fill="{ORANGE}">UNMATCHED / SWAPPED / REVOKED</text>

<!-- Incoming probe block rushing & recoiling off shutter -->
<g>
  <animateTransform attributeName="transform" type="translate" values="0 0;224 0;174 0;174 0;0 0" keyTimes="0;0.42;0.54;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <rect x="210" y="{cy - 44}" width="88" height="88" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="2.6"/>
  <line x1="236" y1="{cy - 18}" x2="272" y2="{cy + 18}" stroke="{ORANGE}" stroke-width="3.6"/>
  <line x1="272" y1="{cy - 18}" x2="236" y2="{cy + 18}" stroke="{ORANGE}" stroke-width="3.6"/>
</g>
{''.join(sparks)}

<!-- Mechanical shutter track & slamming barrier -->
<text x="{shutter_x}" y="90" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="17" fill="{ORANGE}" letter-spacing="3">ABSTAIN</text>
<rect x="{shutter_x - 18}" y="106" width="36" height="372" rx="0" fill="{SURFACE}" stroke="{BORDER_MID}" stroke-width="1.4"/>
<rect x="{shutter_x - 13}" y="146" width="26" height="302" rx="0" fill="{INK}">
  <animate attributeName="height" values="42;42;302;302;42" keyTimes="0;0.24;0.42;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<rect x="{shutter_x - 13}" y="146" width="6" height="302" rx="0" fill="{ORANGE}">
  <animate attributeName="height" values="42;42;302;302;42" keyTimes="0;0.24;0.42;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<line x1="{shutter_x}" y1="114" x2="{shutter_x}" y2="140" stroke="{INK}" stroke-width="2.4" marker-end="url(#a05-arr-ink)"/>

<!-- Right spotless GPU Recall Field -->
<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="0" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="2.2"/>
<text x="{rx + rw / 2:.1f}" y="{ry - 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{SAGE}" letter-spacing="1.5">PROTECTED GPU RECALL</text>
<text x="{rx + rw / 2:.1f}" y="{cy + 14}" text-anchor="middle" font-family="{FONT_DISPLAY}" font-weight="300" font-size="84" letter-spacing="-2" fill="{SAGE}">0%</text>
<text x="{rx + rw / 2:.1f}" y="{cy + 56}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="18" fill="{INK_SEC}" letter-spacing="3">LEAK</text>

<text x="{W / 2:.1f}" y="528" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">Counterfactual swap margin + 2-bit belief gate block absent, swapped, or revoked memories with 0% leakage.</text>
"""
    return svg_shell("a05", "05", "Dual Abstention Gate & 2-Bit Revocation", "TIER-3 · 0% REVOKED LEAK", dur, ORANGE, body)


# ---------------------------------------------------------------------------
# 06. Strict Total-O(1) Flat VRAM 4K -> 1M (Scene10FlatO11m)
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

    # Grid lines
    grids = []
    for mib_v, lbl in [(16384, "16 GB"), (1024, "1 GB"), (64, "64 MB")]:
        gy = y_for_mib(mib_v)
        is_ceil = mib_v == 16384
        dash = ' stroke-dasharray="8 6"' if is_ceil else ""
        grids.append(
            f'<line x1="{cx0}" y1="{gy:.1f}" x2="{cx0 + cw}" y2="{gy:.1f}" stroke="{ORANGE if is_ceil else GRID}" stroke-width="{2.0 if is_ceil else 1.1}"{dash}/>'
            f'<text x="{cx0 - 16}" y="{gy + 5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="{"600" if is_ceil else "400"}" font-size="14" fill="{ORANGE if is_ceil else INK_MUTED}">{lbl}</text>'
        )

    # O(T) Full-KV curve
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
    return svg_shell("a06", "06", "Strict Total-O(1) VRAM Across 4K → 1M Tokens", "INV-4 · INV-5 · INV-6", dur, BLUE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# 07. One-Command Retrofit CLI (Scene04OneCommand)
# ---------------------------------------------------------------------------

def build_anim_07_one_command() -> str:
    dur = 6.5
    tw, th = 1040, 344
    tx, ty = (W - tw) / 2, 108
    cmd_x, cmd_y = tx + 68, ty + 168
    bar_x, bar_y, bar_w = cmd_x, ty + 250, 770

    extra_defs = (
        f'<clipPath id="a07-type-clip"><rect x="{cmd_x}" y="{cmd_y - 36}" width="880" height="52">'
        f'<animate attributeName="width" values="880;880;880;140;880;880" keyTimes="0;0.42;0.44;0.45;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>'
        f"</rect></clipPath>"
    )

    body = f"""
<rect x="{tx:.1f}" y="{ty}" width="{tw}" height="{th}" rx="0" fill="{TERM_BG}" stroke="{INK}" stroke-width="2"/>
<rect x="{tx:.1f}" y="{ty}" width="{tw}" height="36" rx="0" fill="{TERM_BAR}"/>
<line x1="{tx:.1f}" y1="{ty + 36}" x2="{tx + tw:.1f}" y2="{ty + 36}" stroke="{TERM_BORDER}" stroke-width="1"/>
<rect x="{tx + 18:.1f}" y="{ty + 13}" width="10" height="10" rx="0" fill="{TERM_BORDER}"/>
<rect x="{tx + 36:.1f}" y="{ty + 13}" width="10" height="10" rx="0" fill="{TERM_BORDER}"/>
<rect x="{tx + 54:.1f}" y="{ty + 13}" width="10" height="10" rx="0" fill="{TERM_BORDER}"/>
<text x="{tx + tw - 18:.1f}" y="{ty + 23}" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{TERM_DIM}">noesis-halo · strict-o1</text>

<text x="{cmd_x:.1f}" y="{cmd_y}" font-family="{FONT_MONO}" font-size="25.5" fill="{TERM_INK}" opacity="0.22" xml:space="preserve"><tspan fill="{BLUE}" font-weight="600">$</tspan><tspan> noesis-halo auto --model </tspan><tspan fill="#FFFFFF" font-weight="600">Qwen2.5-3B</tspan><tspan fill="{TERM_DIM}"> --mode strict-o1</tspan></text>
<g clip-path="url(#a07-type-clip)">
  <text x="{cmd_x:.1f}" y="{cmd_y}" font-family="{FONT_MONO}" font-size="25.5" fill="{TERM_INK}" xml:space="preserve"><tspan fill="{BLUE}" font-weight="600">$</tspan><tspan> noesis-halo auto --model </tspan><tspan fill="#FFFFFF" font-weight="600">Qwen2.5-3B</tspan><tspan fill="{TERM_DIM}"> --mode strict-o1</tspan></text>
</g>

<!-- Sliding block cursor -->
<rect x="{cmd_x + 882:.1f}" y="{cmd_y - 22}" width="13" height="27" rx="0" fill="{SAGE}">
  <animate attributeName="x" values="{cmd_x + 882:.1f};{cmd_x + 882:.1f};{cmd_x + 882:.1f};{cmd_x + 142:.1f};{cmd_x + 882:.1f};{cmd_x + 882:.1f}" keyTimes="0;0.42;0.44;0.45;0.84;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="fill" values="{SAGE};{SAGE};{BLUE};{BLUE};{SAGE};{SAGE}" keyTimes="0;0.43;0.45;0.86;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="opacity" values="1;0;1;1;1;0;1" keyTimes="0;0.18;0.34;0.45;0.84;0.92;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>

<rect x="{bar_x:.1f}" y="{bar_y}" width="{bar_w}" height="8" rx="0" fill="{TERM_BORDER}"/>
<rect x="{bar_x:.1f}" y="{bar_y}" width="{bar_w}" height="8" rx="0" fill="{SAGE}">
  <animate attributeName="width" values="{bar_w};{bar_w};0;0;{bar_w};{bar_w}" keyTimes="0;0.42;0.45;0.58;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="fill" values="{SAGE};{SAGE};{BLUE};{BLUE};{SAGE};{SAGE}" keyTimes="0;0.42;0.45;0.86;0.88;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<text x="{tx + tw - 68:.1f}" y="{bar_y + 9}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="18" fill="{SAGE}" opacity="1">
  READY
  <animate attributeName="opacity" values="1;1;0.25;0.25;1;1" keyTimes="0;0.42;0.46;0.84;0.90;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</text>
<text x="{cmd_x:.1f}" y="{bar_y + 42}" font-family="{FONT_MONO}" font-size="12" fill="{TERM_DIM}">→ 0-bit base weights preserved · WikiText-2 Gist trained (~3s) · SafeTensors merged</text>

<text x="{W / 2:.1f}" y="528" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">One CLI command retrofits any pretrained Hugging Face LLM into Strict Total-O(1) mode.</text>
"""
    return svg_shell("a07", "07", "One-Command Strict O(1) Retrofit", "CLI · ZERO RETRAINING", dur, SAGE, body, extra_defs=extra_defs)


# ---------------------------------------------------------------------------
# 08. WikiText-2 Perplexity Preserved (Scene11PplIntact)
# ---------------------------------------------------------------------------

def build_anim_08_ppl_intact() -> str:
    dur = 6.5
    y_base = 428.0
    max_h = 276.0
    ppl_nh, ppl_sw = 0.045, 3.449
    h_sw = max_h
    h_nh = max(4.0, max_h * (ppl_nh / ppl_sw))
    col_w = 220.0
    x_left, x_right = 300.0, 760.0

    body = f"""
<rect x="{x_left}" y="{y_base - h_sw:.1f}" width="{col_w}" height="{h_sw:.1f}" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.40"/>
<rect x="{x_left}" y="{y_base - h_sw:.1f}" width="{col_w}" height="{h_sw:.1f}" rx="0" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="2.4">
  <animate attributeName="height" values="{h_sw:.1f};{h_sw:.1f};12;{h_sw:.1f};{h_sw:.1f}" keyTimes="0;0.42;0.46;0.78;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
  <animate attributeName="y" values="{y_base - h_sw:.1f};{y_base - h_sw:.1f};{y_base - 12:.1f};{y_base - h_sw:.1f};{y_base - h_sw:.1f}" keyTimes="0;0.42;0.46;0.78;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<rect x="{x_left}" y="{y_base - h_sw:.1f}" width="{col_w}" height="8" rx="0" fill="{ORANGE}">
  <animate attributeName="y" values="{y_base - h_sw:.1f};{y_base - h_sw:.1f};{y_base - 12:.1f};{y_base - h_sw:.1f};{y_base - h_sw:.1f}" keyTimes="0;0.42;0.46;0.78;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</rect>
<text x="{x_left + col_w / 2:.1f}" y="{y_base - h_sw - 18:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="38" fill="{ORANGE}">+3.45%</text>
<text x="{x_left + col_w / 2:.1f}" y="{y_base + 34:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="15" fill="{INK_MUTED}" letter-spacing="1.5">SLIDING WINDOW</text>

<rect x="{x_right}" y="{y_base - h_nh:.1f}" width="{col_w}" height="{h_nh:.1f}" rx="0" fill="{SAGE}"/>
<text x="{x_right + col_w / 2:.1f}" y="{y_base - h_nh - 26:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="44" fill="{SAGE}">
  +0.045%
  <animate attributeName="opacity" values="1;1;0.45;1;1" keyTimes="0;0.42;0.54;0.82;1" dur="{dur:.1f}s" repeatCount="indefinite"/>
</text>
<text x="{x_right + col_w / 2:.1f}" y="{y_base - h_nh - 78:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{INK_SEC}">76× LOWER PPL DRIFT</text>
<text x="{x_right + col_w / 2:.1f}" y="{y_base + 34:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="15" fill="{INK}" letter-spacing="1.5">NOESIS-HALO v2</text>

<line x1="168" y1="{y_base:.1f}" x2="1112" y2="{y_base:.1f}" stroke="{INK}" stroke-width="2.2"/>
<text x="152" y="{y_base + 5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="14" fill="{INK_MUTED}">0%</text>
<text x="{W / 2:.1f}" y="530" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{INK_SEC}">WikiText-2 PPL drift at T=4,096 (Qwen2.5-3B): +0.045% (+0.028% on 30B INT4) vs +3.45% Sliding Window.</text>
"""
    return svg_shell("a08", "08", "WikiText-2 Perplexity Preserved", "TRUE 76:1 PROPORTIONAL SCALE", dur, SAGE, body)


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
                "--virtual-time-budget=3800",
                "--window-size=2040,1920",
                "--force-device-scale-factor=1",
                f"--screenshot={out_png}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate technical animated SVGs for Noesis-Halo README (no logo).")
    ap.add_argument("--qa-out", type=Path, default=None, help="Optional path to render a 2x4 visual QA contact sheet PNG.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("anim_01_zero_bit_lock.svg", build_anim_01_zero_bit_lock),
        ("anim_02_working_desk_pyramid.svg", build_anim_02_working_desk_pyramid),
        ("anim_03_rope_phase.svg", build_anim_03_rope_phase),
        ("anim_04_tier_d_bypass.svg", build_anim_04_tier_d_bypass),
        ("anim_05_abstention_gate.svg", build_anim_05_abstention_gate),
        ("anim_06_flat_o1_1m.svg", build_anim_06_flat_o1_1m),
        ("anim_07_one_command.svg", build_anim_07_one_command),
        ("anim_08_ppl_intact.svg", build_anim_08_ppl_intact),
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
