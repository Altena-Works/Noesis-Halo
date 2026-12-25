#!/usr/bin/env python3
"""Generate pure-architecture Noesis-Halo Strict Total-O(1) diagram (SVG + 2x PNG).

Measurement-free architectural specification diagram (no benchmark numbers or J-Lens comparisons).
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

W = 1520
H = 920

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
) -> list[str]:
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
    ]
    if accent:
        out.append(f'<rect x="{x}" y="{y}" width="3.5" height="{h}" rx="0" fill="{accent}"/>')
    tx = x + (13 if accent else 11)
    out.append(
        f'<text x="{tx}" y="{y + 20}" font-family="{FONT_SANS}" font-weight="600" font-size="11.4" fill="{INK}">{esc(title)}</text>'
    )
    if badge:
        bw = len(badge) * 6.2 + 12
        out.append(f'<rect x="{x + w - bw - 8:.1f}" y="{y + 7}" width="{bw:.1f}" height="17" rx="0" fill="{SURFACE}" stroke="{BORDER}" stroke-width="0.8"/>')
        out.append(f'<text x="{x + w - bw/2 - 8:.1f}" y="{y + 18.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{accent or INK_SEC}">{esc(badge)}</text>')
    for i, ln in enumerate(lines):
        out.append(
            f'<text x="{tx}" y="{y + 38 + i * 16}" font-family="{FONT_MONO}" font-size="9.3" fill="{INK_SEC}">{esc(ln)}</text>'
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
        f'<text x="32" y="38" font-family="{FONT_MONO}" font-size="10.0" fill="{INK_SEC}" letter-spacing="0.7">'
        f'ARCHITECTURE · NOESIS-HALO · STRICT TOTAL-O(1) MEMORY RETROFIT · MITNC-1.0</text>'
    )
    s.append(
        f'<text x="32" y="75" font-family="{FONT_TITLE}" font-weight="300" font-size="27" fill="{INK}">'
        f'Noesis-Halo — 5-Tier Strict Total-O(1) Architecture</text>'
    )

    kpis = [
        ("0-bit", "Backbone & Short"),
        ("O(1)", "GPU · Host · Step"),
        ("0 B", "Disk Spill & Growth"),
        ("Zero-Grad", "Pure Forward Core"),
    ]
    kx0, kstep = 940, 142
    for i, (v, l) in enumerate(kpis):
        kx = kx0 + i * kstep
        if i > 0:
            s.append(f'<line x1="{kx - 14}" y1="32" x2="{kx - 14}" y2="82" stroke="{BORDER}" stroke-width="1"/>')
        col = BLUE if i == 1 else (SAGE if i == 0 else INK)
        s.append(f'<text x="{kx}" y="59" font-family="{FONT_MONO}" font-weight="600" font-size="20.0" fill="{col}">{esc(v)}</text>')
        s.append(f'<text x="{kx}" y="78" font-family="{FONT_SANS}" font-size="10.0" fill="{INK_SEC}">{esc(l)}</text>')

    s.append(f'<line x1="32" y1="98" x2="{W - 32}" y2="98" stroke="{INK}" stroke-width="1"/>')

    # (a) GPU WORKING DESK & FROZEN BACKBONE
    s.extend(enclosure(32, 142, 1456, 174, "(a)", "Tier-0: GPU Working Desk & Frozen Backbone", "STRICT O(1) GPU VRAM · 0-BIT WEIGHTS", 308))

    s.extend(box(
        52, 172, 232, 124,
        "Input Token Stream",
        [
            "T → ∞ (Unbounded Stream)",
            "Chunk C ∈ {1, 4, 16, 32}",
            "Fixed Token Ring:",
            "  W + P + 64 slots",
            "T <= W: 0-bit exact bypass",
        ],
        fill=SURFACE, stroke=BORDER,
    ))

    s.extend(box(
        334, 172, 336, 124,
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

    gx, gy, gw, gh = 720, 172, 748, 124
    s.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" rx="0" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>')
    s.append(f'<text x="{gx + 14}" y="{gy + 21}" font-family="{FONT_SANS}" font-weight="600" font-size="11.4" fill="{INK}">Tier-0: StrictO1PyramidLayer (Fixed GPU Working Desk · Global Layers Only)</text>')
    s.append(
        f'<text x="{gx + gw - 12}" y="{gy + 20}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.1" font-weight="600" fill="{BLUE}">'
        f'Fixed Slots: S+K+W = 1,540 / Global Layer</text>'
    )

    sy = gy + 34
    s.append(f'<rect x="{gx + 14}" y="{sy}" width="86" height="44" rx="0" fill="{SURFACE}" stroke="{BORDER_DARK}" stroke-width="1"/>')
    s.append(f'<text x="{gx + 57}" y="{sy + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{INK}">Sink</text>')
    s.append(f'<text x="{gx + 57}" y="{sy + 34}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">S = 4</text>')

    s.append(f'<rect x="{gx + 106}" y="{sy}" width="256" height="44" rx="0" fill="{BG}" stroke="{BLUE}" stroke-width="1.2"/>')
    s.append(f'<text x="{gx + 234}" y="{sy + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{BLUE}">Recall Window (K = 512)</text>')
    s.append(f'<text x="{gx + 234}" y="{sy + 34}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">FP32 RoPE + +log(m_r) Mask</text>')

    s.append(f'<rect x="{gx + 368}" y="{sy}" width="366" height="44" rx="0" fill="{BG}" stroke="{BORDER_DARK}" stroke-width="1"/>')
    s.append(f'<text x="{gx + 551}" y="{sy + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-weight="600" font-size="10.2" fill="{INK}">Recent Ring Buffer (W = 1,024)</text>')
    s.append(f'<text x="{gx + 551}" y="{sy + 34}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{INK_SEC}">Exact Uncompressed Live KV · Evicts 16-tok Sealed Pages</text>')

    s.append(f'<rect x="{gx + 14}" y="{gy + 88}" width="{gw - 28}" height="24" rx="0" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>')
    s.append(
        f'<text x="{gx + 24}" y="{gy + 103.5}" font-family="{FONT_MONO}" font-size="9.1" fill="{INK_SEC}">'
        f'Shared Scratch Mask [1, Hq, C_max, kv_max] · Post-Softcap +log(m_r) Injection · Zero-Lookahead CSR Staircase</text>'
    )

    s.append(f'<line x1="284" y1="234" x2="334" y2="234" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')
    s.append(f'<line x1="670" y1="234" x2="720" y2="234" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')

    # (b) FIXED-SIZE HOST RAM MEMORY SUBSYSTEMS
    host_tag = "PRE-ALLOCATED CONTIGUOUS ARRAYS · 0 B GROWTH · 0 B DISK"
    s.extend(enclosure(32, 366, 1456, 250, "(b)", "Host RAM Memory Bank (Tier-1 / Tier-2 / Tier-2.5)", host_tag, 336))

    t1x, t1y, t1w, t1h = 52, 394, 566, 204
    s.append(f'<rect x="{t1x}" y="{t1y}" width="{t1w}" height="{t1h}" rx="0" fill="{BG}" stroke="{SAGE}" stroke-width="1.1"/>')
    s.append(f'<rect x="{t1x}" y="{t1y}" width="3.5" height="{t1h}" rx="0" fill="{SAGE}"/>')
    s.append(f'<text x="{t1x + 14}" y="{t1y + 21}" font-family="{FONT_SANS}" font-weight="600" font-size="11.4" fill="{INK}">Tier-1: HostPyramidKV (N_tot = 2,048 blk × P=16)</text>')
    s.append(f'<text x="{t1x + t1w - 10}" y="{t1y + 20}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.7" fill="{SAGE}">Asym Per-Ch INT8 K · Per-Tok V</text>')

    tiers = [
        ("Tier-R (1×)", "256 blk · Raw FIFO Evictions (m = 1)", "4K tok", SURFACE, BORDER_DARK),
        ("Tier-M (4×)", "512 blk · Phase-Aligned FP32 RoPE Ward Coarsen", "32K tok", SAGE_BG, SAGE),
        ("Tier-L (16×)", "1,024 blk · Macro Prototypes + Symm Redundancy", "262K+ tok", SAGE_BG, SAGE),
        ("Tier-D (1× Pin)", "256 blk · Rare-ID (k=1) + Victim-Cache (k=0)", "T → ∞", BLUE_BG, BLUE),
    ]
    for i, (tn, desc, span, tf, ts) in enumerate(tiers):
        ry = t1y + 32 + i * 33.5
        s.append(f'<rect x="{t1x + 14}" y="{ry:.1f}" width="{t1w - 28}" height="26.5" rx="0" fill="{tf}" stroke="{ts}" stroke-width="0.9"/>')
        s.append(f'<text x="{t1x + 22}" y="{ry + 16.5:.1f}" font-family="{FONT_MONO}" font-weight="600" font-size="9.4" fill="{INK}">{esc(tn)}</text>')
        s.append(f'<text x="{t1x + 132}" y="{ry + 16.5:.1f}" font-family="{FONT_MONO}" font-size="8.9" fill="{INK_SEC}">{esc(desc)}</text>')
        s.append(f'<text x="{t1x + t1w - 22}" y="{ry + 16.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-weight="600" font-size="9.0" fill="{INK}">{esc(span)}</text>')

    s.append(
        f'<text x="{t1x + 14}" y="{t1y + t1h - 12}" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_SEC}">'
        f'Asym INT8 K/V · Cont-Page Supersession Propagation · Quest (kmin/kmax fp16) + SemIso/Ctx</text>'
    )

    s.extend(box(
        640, 394, 392, 204,
        "Tier-2: BoundedIdentifierDict",
        [
            "8-Way Set-Associative Pure-RAM Table",
            "  2,048 sets × 8 ways = 16,384 keys",
            "  16 postings/key (utility-aware evict)",
            "O(1) Generation Check (zero GC):",
            "  post_gen != block_gen[b] -> stale",
            "2-bit Belief State:",
            "  Active / Superseded / Revoked (-∞)",
            "Dual Tokenization (RustXNG):",
            "  len>=3 stems + CJK bigrams + code ID",
        ],
        fill=BG, stroke=BORDER_DARK, accent=ORANGE, badge="PURE RAM O(1)",
    ))

    s.extend(box(
        1054, 394, 414, 204,
        "Tier-2.5: EpisodeGistBank",
        [
            "Fixed N_ep = 256 Causal Episodes",
            "  Online Topic-Boundary Segmentation",
            "  Centroid + Head/Tail + dir=(t - h)",
            "  16 Mechanical Stems + 4 Date Anchors",
            "Optional SafeTensors Topic Projector:",
            "  70%-depth hidden -> Whitened Unit Sphere",
            "  Automatic zero-param fallback when absent",
            "  SafeTensors namespace: noesis_halo_gist.*",
            "  O(1) memory & chunk-width invariant",
        ],
        fill=VIOLET_BG, stroke=VIOLET, accent=VIOLET, badge="EPISODE CH-D",
    ))

    # (c) TIER-3 CONTROLLER & (d) PORTABLE BUNDLE / C++17 RUNTIME
    s.extend(enclosure(32, 660, 988, 232, "(c)", "Tier-3: TBCRStrictO1Controller", "W=1024 · S=4 · K=512 · SINGLE-CONFIG", 242))

    s.extend(box(
        52, 692, 294, 182,
        "Path 1: Continuous Stream (CSR)",
        [
            "Zero-Lookahead Staircase Mask",
            "  0-bit future-perturbation exact",
            "Z_local-Calibrated GQA Voting",
            "  + 0.85^age recency decay",
            "  + attn.scaling / softcap parity",
            "2-Stage Quest Upper-Bound Select",
            "  No re-encoding, O(1) scan cap",
        ],
        fill=SURFACE, stroke=BORDER_DARK, accent=SAGE, badge="LM / STREAM",
    ))

    s.extend(box(
        366, 692, 634, 182,
        "Path 2: Turn-Boundary Adaptive TBCR (6-Step O(1) Pipeline)",
        [
            "1. 4-Ch Asymmetric RRF: [A] Lexical BM25 + [B] SemCtx+GS + [C] Quest + [D] Episode",
            "2. Candidate-Pool IDF Coverage + Proximity + Echo Filter + Cross-Ch Consensus",
            "3. Dedup (D>R>M>L) + Cont-Page Supersession + 2-bit Belief (Revoked = -∞)",
            "4. Dual Abstention Gate (ALWAYS-ON): Relevance Floor + Code & NL Counterfactual Swap",
            "5. Adaptive Regime: Peaked (K=8) vs Flat-Hybrid (K=24 + Submodular Uncovered MMR)",
            "6. Contiguous-Run FP32 RoPE Rephasing -> Tier-0 Recall[512] (0 B allocation)",
            "   Per-Turn EMA Continuity + Implicit & Explicit Revision Handling",
        ],
        fill=BLUE_BG, stroke=BLUE, accent=BLUE, badge="QA / DIALOGUE",
    ))

    s.extend(enclosure(1042, 660, 446, 232, "(d)", "Bundle & Native C++17", "SAFETENSORS · LLAMA.CPP", 198))
    s.extend(box(
        1062, 692, 406, 82,
        "Standalone Retrofit Bundle",
        [
            "0-bit unchanged upstream SafeTensors shards",
            "noesis_halo.safetensors + adapter config (MITNC-1.0)",
            "Atomic os.replace + SHA-256 integrity verification",
        ],
        fill=BG, stroke=BORDER_DARK, accent=VIOLET,
    ))
    s.extend(box(
        1062, 788, 406, 86,
        "llama.cpp-noesis C++17 Core",
        [
            "Zero-dependency C++17 HostPyramid + TBCR",
            "O(1) SafeTensors header seek-loader",
            "30B INT4 Hybrid Out-of-Core (OOC) compatible",
        ],
        fill=SURFACE, stroke=BORDER_DARK, accent=SAGE,
    ))

    # ORTHOGONAL INTER-TIER ARROWS
    s.append(f'<path d="M 168 296 L 168 330 L 836 330 L 836 394" fill="none" stroke="{INK_SEC}" stroke-width="1.2" marker-end="url(#arr-ink)"/>')
    s.append(f'<rect x="192" y="320" width="166" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="275" y="332.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{INK_SEC}">IDs / Stems / CJK</text>')

    s.append(f'<path d="M 1180 296 L 1180 342 L 460 342 L 460 394" fill="none" stroke="{SAGE}" stroke-width="1.5" marker-end="url(#arr-sage)"/>')
    s.append(f'<rect x="572" y="332" width="196" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="670" y="344.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" font-weight="600" fill="{SAGE}">Evict 16-tok sealed page</text>')

    s.append(f'<path d="M 502 296 L 502 354 L 1160 354 L 1160 394" fill="none" stroke="{VIOLET}" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arr-violet)"/>')
    s.append(f'<rect x="920" y="344" width="194" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="1017" y="356.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.9" fill="{VIOLET}">70%-depth hidden + text</text>')

    s.append(f'<line x1="618" y1="496" x2="640" y2="496" stroke="{INK_SEC}" stroke-width="1.3" marker-start="url(#arr-ink)" marker-end="url(#arr-ink)"/>')
    s.append(f'<path d="M 320 598 L 320 678 L 210 678 L 210 692" fill="none" stroke="{SAGE}" stroke-width="1.4" marker-end="url(#arr-sage)"/>')
    s.append(f'<path d="M 470 598 L 470 692" fill="none" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')
    s.append(f'<path d="M 740 598 L 740 692" fill="none" stroke="{INK_SEC}" stroke-width="1.3" marker-end="url(#arr-ink)"/>')
    s.append(f'<path d="M 1160 598 L 1160 638 L 780 638 L 780 692" fill="none" stroke="{VIOLET}" stroke-width="1.4" marker-end="url(#arr-violet)"/>')
    s.append(f'<path d="M 1280 598 L 1280 692" fill="none" stroke="{VIOLET}" stroke-width="1.3" stroke-dasharray="3,2" marker-start="url(#arr-violet)" marker-end="url(#arr-violet)"/>')

    s.append(f'<path d="M 600 692 L 600 638 L 14 638 L 14 118 L 954 118 L 954 172" fill="none" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arr-blue)"/>')
    s.append(f'<rect x="366" y="109" width="336" height="18" rx="0" fill="{BG}"/>')
    s.append(f'<text x="534" y="121.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" font-weight="600" fill="{BLUE}">Selected KV + FP32 RoPE + +log(m_r) → Recall[512]</text>')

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
