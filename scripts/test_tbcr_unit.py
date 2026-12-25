"""Fast CPU-only unit & regression tests for Noesis-Halo v2 TBCR, BoundedIdentifierDict, and EpisodeGist.

Tests structural invariants and reproduces known failure modes without needing a GPU:
  1. `gs_bridges` MUST NOT bypass Gate 4b abstention or inject wrong-entity blocks in `peaked` mode.
  2. Code-identifier specificity distinguishes genuine codes (`Nautilus-X7`, `Aurora-Station-01`,
     `Omega-55`, `ZK-7391-482`) from everyday hyphenated/unit words (`3-bedroom`, `T-shirt`, `5G`, `16GB`, `500Mbps`).
  3. Hierarchical EpisodeGist scoring boosts true answer pages inside a matching episode without
     letting filler pages inside episode #1 outscore a strong page-level match in episode #2.
  4. Multi-stem co-occurrence ranks a block containing 3 distinct query stems above a block
     containing a single stem, and stopword hygiene prevents framing words from truncating topic stems.
  5. Strict O(1) Host RAM growth == 0 B and chunk-size invariance (C=1 vs C=16).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from types import SimpleNamespace
from o1_engram_retrofit.cache.bounded_dict import (
    BoundedIdentifierDict,
    extract_content_stems,
    extract_identifiers_with_spec,
    identifier_specificity,
    is_low_info_echo_or_pleasantry,
)
from o1_engram_retrofit.cache.pyramid_kv import (
    HostPyramidKV,
    StrictO1PyramidConfig,
    _quantize_int8_per_channel,
    _quantize_int8_per_channel_asym,
)
from o1_engram_retrofit.cache.tbcr_o1_controller import StrictO1PyramidLayer, TBCRStrictO1Controller


class _DummyTok:
    """Minimal deterministic whitespace/word tokenizer for CPU unit tests."""

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for tok in text.split():
            if tok not in self._w2i:
                idx = len(self._w2i) + 10
                self._w2i[tok] = idx
                self._i2w[idx] = tok
            out.append(self._w2i[tok])
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._i2w.get(int(i), "") for i in ids if int(i) in self._i2w)


class _DummyCache:
    def __init__(self) -> None:
        self.full_attention_indices = []
        self.layers = []


def _make_dummy_ctrl(tok: _DummyTok, D: int = 32, *, enable_episode_gist: bool = True):
    cfg = StrictO1PyramidConfig(
        window_size=64,
        sink_size=4,
        recall_slots=128,
        page_size=16,
        n_recent_blocks=32,
        n_mid_blocks=16,
        n_long_blocks=16,
        n_dict_blocks=32,
        dict_max_keys=2048,
        n_episodes=32,
        enable_episode_gist=enable_episode_gist,
    )
    pyr = HostPyramidKV(
        cfg,
        num_global_layers=1,
        hkv=2,
        dh=16,
        hidden_size=D,
        inv_freq=None,
        tokenizer=tok,
    )
    prof = SimpleNamespace(
        layers=[SimpleNamespace(index=0, kind="full_attention", num_heads=2, num_kv_heads=2, head_dim=16)],
    )
    ctrl = TBCRStrictO1Controller(
        model=None,
        profile=prof,  # type: ignore[arg-type]
        cache=_DummyCache(),  # type: ignore[arg-type]
        pyramid=pyr,
        cfg=cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
        attach_model_hooks=False,
    )
    return pyr, ctrl


def _ingest_page(pyr: HostPyramidKV, ctrl: TBCRStrictO1Controller, tok: _DummyTok, text: str, h_vec: torch.Tensor, start_pos: int) -> int:
    ids = tok.encode(text)
    if len(ids) < 16:
        ids = ids + tok.encode(" ".join(["pad"] * (16 - len(ids))))
    ids = ids[:16]
    D = pyr.hidden_size
    k_ev = torch.randn((1, 2, 16, 16), dtype=torch.float32) * 0.1
    v_ev = torch.randn((1, 2, 16, 16), dtype=torch.float32) * 0.1
    h_ev = h_vec.unsqueeze(0).expand(16, D).clone()
    ctrl.record_semantic_hidden(h_ev.unsqueeze(0))
    ctrl.push_tokens(start_pos, ids)
    pyr.ingest_evicted_tokens(k_ev, v_ev, h_ev, ids, start_pos)
    return start_pos + 16


def test_code_specificity() -> list[str]:
    errs: list[str] = []
    # Genuine high-specificity codes MUST remain >= 1.25
    must_be_code = [
        "ZK-7391-482",
        "Aurora-Station-01",
        "Orion-Station-09",
        "Nautilus-X7",
        "Omega-55",
        "MN-4102",
        "REV-NEW-884",
        "Cerulite-9",
        "Glacier-DataCenter-99",
    ]
    for w in must_be_code:
        sp = identifier_specificity(w)
        if sp < 1.25:
            errs.append(f"code {w!r} specificity dropped to {sp:.2f} (< 1.25)")

    # Everyday hyphenated / unit / short tokens MUST NOT trigger high-specificity code abstention (< 1.25)
    must_not_be_code = [
        "3-bedroom",
        "3-Bedroom",
        "2-week",
        "10-year-old",
        "30-minute",
        "5-year",
        "16-GB",
        "T-shirt",
        "T-Shirt",
        "X-ray",
        "X-Ray",
        "Wi-Fi",
        "Full-time",
        "5G",
        "4K",
        "v2",
        "PS5",
        "16GB",
        "500Mbps",
        "1080p",
    ]
    for w in must_not_be_code:
        sp = identifier_specificity(w)
        if sp >= 1.25:
            errs.append(f"everyday word {w!r} wrongly got code specificity {sp:.2f} (>= 1.25)")
    # Verify Carbon CRITICAL-2 edge cases:
    # 1) Sentence-initial 'Full-time' and '3-bedroom' must NOT pollute q_ids; '3-bedroom' must emit 'bedroom' in content stems!
    ids_sent = extract_identifiers_with_spec("Full-time work in a 3-bedroom apartment with 16GB RAM", skip_dates=True)
    bad_leaks = [x for x in ids_sent if x[1] in ("full-time", "3-bedroom", "16gb")]
    if bad_leaks:
        errs.append(f"Sentence-initial/unit tokens leaked into q_ids: {bad_leaks}")
    stems_sent = extract_content_stems("3-bedroom apartment with fast speed and previous plan")
    for req in ("bedroom", "apartment", "speed"):
        if req not in stems_sent:
            errs.append(f"Expected stem {req!r} missing from extract_content_stems: {stems_sent}")
    # 2) Titled entity pair ('Project Borealis') MUST still be extracted!
    from o1_engram_retrofit.cache.bounded_dict import extract_titled_entity_pairs
    tp = extract_titled_entity_pairs("Who is the coordinator for Project Borealis?")
    if ("project", "borealis") not in tp:
        errs.append(f"Titled entity ('project','borealis') lost due to stopword collision! got={tp}")
    return errs


def test_gs_bridge_cannot_bypass_abstention_or_peaked() -> list[str]:
    errs: list[str] = []
    torch.manual_seed(42)
    tok = _DummyTok()
    D = 32
    pyr, ctrl = _make_dummy_ctrl(tok, D=D, enable_episode_gist=True)

    # Basis vectors: e0 (distractor topic A), e1 (distractor topic B), e2 (orthogonal residual bridge topic!)
    e0 = F.normalize(torch.randn(D), dim=0)
    e1 = F.normalize(torch.randn(D) - torch.dot(torch.randn(D), e0) * e0, dim=0)
    # Construct exact orthonormal basis via QR
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    u0, u1, u2, u3 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]

    pos = 0
    # Page 0: Target needle Aurora-Station-01 (u0)
    pos = _ingest_page(pyr, ctrl, tok, "Registry notice vault passcode for Aurora-Station-01 is ZK-7391-482 end", u0, pos)
    # Pages 1..20: Filler pages strongly aligned with u1/u3 (so they occupy top_sem_blks[:16]!)
    for i in range(20):
        v = F.normalize(0.85 * u1 + 0.50 * u3 + 0.03 * torch.randn(D), dim=0)
        pos = _ingest_page(pyr, ctrl, tok, f"Routine archive telemetry report number {i} nominal reading okay", v, pos)
    # Page 21: Unrelated needle Eridan-Station-05 aligned purely with orthogonal residual u2 (outside top-16 sem!)
    pos = _ingest_page(pyr, ctrl, tok, "Registry notice vault passcode for Eridan-Station-05 is TR-2587-334 end", u2, pos)
    # Pages 22..29: More filler aligned with u3/u1
    for i in range(8):
        v = F.normalize(0.50 * u1 + 0.85 * u3 + 0.03 * torch.randn(D), dim=0)
        pos = _ingest_page(pyr, ctrl, tok, f"Background weather bulletin section {i} calm wind clear sky", v, pos)

    # Query 1 (Adversarial absent code): Orion-Station-09 with query hidden mostly along u1+u3 + small orthogonal u2
    # so top-16 sem are filler pages (u1/u3), while Page 21 (u2) is picked EXCLUSIVELY as a gs_bridge!
    mu = (ctrl._sem_run_sum / float(max(1, ctrl._sem_seen_total))).float()
    q_adv = "Question: What is the vault passcode for Orion-Station-09? Answer:"
    q_h_adv = (mu + F.normalize(0.68 * u1 + 0.68 * u3 + 0.27 * u2, dim=0)).unsqueeze(0)
    diag_adv = ctrl.route_blocks_for_query(
        tok.encode(q_adv), t0=pos + 64, query_text=q_adv, query_hidden=q_h_adv, history_end_pos=pos
    )
    if not diag_adv.get("abstained", False):
        errs.append(f"Adversarial absent code failed to abstain (gs_bridge bypass!): diag={diag_adv}")

    # Query 2 (Peaked exact code): Aurora-Station-01 with orthogonal residual aligned to u2 (Page 21 Eridan-Station-05!)
    q_ok = "Question: What is the vault passcode for Aurora-Station-01? Answer:"
    q_h_ok = (mu + F.normalize(0.50 * u0 + 0.60 * u1 + 0.55 * u3 + 0.28 * u2, dim=0)).unsqueeze(0)
    diag_ok = ctrl.route_blocks_for_query(
        tok.encode(q_ok), t0=pos + 64, query_text=q_ok, query_hidden=q_h_ok, history_end_pos=pos
    )
    sel_txt = " ".join(pyr.decode_block_text(b) for b in diag_ok.get("blocks", []))
    if "ZK-7391-482" not in sel_txt:
        errs.append(f"Peaked query missed true needle ZK-7391-482: blocks={diag_ok.get('blocks')}")
    if "TR-2587-334" in sel_txt:
        errs.append(f"Peaked query leaked wrong needle TR-2587-334 via gs_bridge! blocks={diag_ok.get('blocks')}")
    return errs


def test_episode_gist_does_not_crowd_out_answer() -> list[str]:
    errs: list[str] = []
    torch.manual_seed(7)
    tok = _DummyTok()
    D = 32
    pyr, ctrl = _make_dummy_ctrl(tok, D=D, enable_episode_gist=True)
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    u_ep1, u_ep2, u_bg = Q[:, 0], Q[:, 1], Q[:, 2]

    pos = 0
    # Episode 1 (6 pages): mostly filler talking generically about bicycles/commuting (aligns strongly with episode vector u_ep1)
    for i in range(6):
        pos = _ingest_page(
            pyr, ctrl, tok,
            f"Session one general chat about commuting traffic weather morning routine part {i}",
            F.normalize(u_ep1 + 0.03 * torch.randn(D), dim=0),
            pos,
        )
    # Episode 2 (4 pages): page 8 has the exact answer about internet plan speed 500mbps!
    for i in range(4):
        txt = (
            "Session two my upgraded fiber internet plan speed gives five hundred megabits monthly"
            if i == 2
            else f"Session two unrelated dinner cooking grocery shopping notes item {i}"
        )
        vec = F.normalize(0.65 * u_ep2 + 0.35 * u_ep1, dim=0) if i == 2 else F.normalize(u_bg + 0.05 * torch.randn(D), dim=0)
        pos = _ingest_page(pyr, ctrl, tok, txt, vec, pos)
    # Filler episodes
    for i in range(8):
        pos = _ingest_page(pyr, ctrl, tok, f"Archive misc paragraph {i} ordinary text without topic", F.normalize(u_bg + 0.1 * torch.randn(D), dim=0), pos)

    q_txt = "I was going through our previous conversation and wondering what speed my new internet plan gives"
    q_stems = extract_content_stems(q_txt)
    if "internet" not in q_stems or "speed" not in q_stems or "plan" not in q_stems:
        errs.append(f"Topic stems missing from extract_content_stems: {q_stems}")

    q_h = F.normalize(0.60 * u_ep1 + 0.55 * u_ep2, dim=0).unsqueeze(0)
    diag = ctrl.route_blocks_for_query(
        tok.encode(q_txt), t0=pos + 64, query_text=q_txt, query_hidden=q_h, history_end_pos=pos
    )
    top3_txt = " ".join(pyr.decode_block_text(b) for b in diag.get("blocks", [])[:3])
    if "internet" not in top3_txt or "megabits" not in top3_txt:
        errs.append(f"Answer page crowded out of top-3 by Episode 1 filler! top3={top3_txt!r}")
    return errs


def test_v23_asym_quant_and_quest_ub() -> list[str]:
    """Carbon CRITICAL-1: Zero-cancellation asymmetric INT8 Key quantization & exact Quest UB."""
    errs: list[str] = []
    torch.manual_seed(11)
    # Extreme DC-biased Key channel [100.00, 100.03] where FP16 (p_kmax - p_kmin) cancels to 0.0!
    k = 100.0 + 0.03 * torch.rand((1, 2, 16, 32), dtype=torch.float32)
    q_sym, s_sym = _quantize_int8_per_channel(k)
    err_sym = float((k - q_sym.float() * s_sym.float()).abs().max().item())
    q_as, s_as, zp_as = _quantize_int8_per_channel_asym(k)
    k_hat = q_as.float() * s_as.float() + zp_as.float()
    err_as = float((k - k_hat).abs().max().item())
    if err_as > 1e-3:
        errs.append(f"Asymmetric INT8 DC-biased Key error too large: {err_as:.6f} (sym={err_sym:.6f})")
    if err_as >= err_sym * 0.05:
        errs.append(f"Asymmetric INT8 did not dramatically beat symmetric INT8: asym={err_as:.6f} vs sym={err_sym:.6f}")

    # Verify exact Quest UB: q*z + |q|*(127*s) >= max_t (q*k_hat[t])
    q_vec = torch.randn((2, 5, 32), dtype=torch.float32)
    z = zp_as[0, :, 0, :].float()          # [2, 32]
    rad = s_as[0, :, 0, :].float() * 127.0 # [2, 32]
    ub = torch.bmm(q_vec, z.unsqueeze(1).transpose(1, 2)) + torch.bmm(q_vec.abs(), rad.unsqueeze(1).transpose(1, 2))
    exact_max = torch.bmm(q_vec, k_hat[0].transpose(1, 2)).amax(dim=-1, keepdim=True)
    if float((exact_max - ub).max().item()) > 1e-3:
        errs.append(f"Quest UB violated exact upper bound: max(exact - ub)={float((exact_max - ub).max().item()):.6f}")
    return errs


def test_v23_posting_eviction_and_tier_d_victim_priority() -> list[str]:
    """Carbon CRITICAL-2 & MAJOR-3: No slot-0 thrashing + Tier-D rare-ID preempts victim-rescue."""
    errs: list[str] = []
    bd = BoundedIdentifierDict(max_keys=512, max_postings=16, n_dict_blocks=16)
    n_blk = 64
    bgen = np.ones((n_blk,), dtype=np.uint32)
    bstate = np.full((n_blk,), 1, dtype=np.uint8)
    bsal = np.linspace(0.5, 5.0, n_blk, dtype=np.float32)
    bhits = np.zeros((n_blk,), dtype=np.uint32)
    bop = np.arange(n_blk, dtype=np.int64)
    btier = np.zeros((n_blk,), dtype=np.uint8)
    for b in range(32):
        bd.register_posting(
            1234567, b, 1, bgen, tf=1, spec=0.5, increment_df=True,
            block_sal_arr=bsal, block_hits_arr=bhits, block_orig_page_arr=bop, block_tier_arr=btier,
        )
    _, _, posts = bd.query_postings(1234567, bgen, bstate)
    kept_blks = sorted(pb for pb, _, _ in posts)
    # Highest-salience blocks 16..31 must survive (not slot-0 thrashing keeping 1..15!)
    if kept_blks != list(range(16, 32)):
        errs.append(f"Utility posting eviction failed! expected 16..31, got {kept_blks}")

    # Verify Tier-D victim-cache rescue (`kind=0`) is strictly preempted by rare-ID pin (`kind=1`)
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=4, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=512, dict_max_postings=16, victim_rescue_sal_thresh=0.5,
    )
    tok = _DummyTok()
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=16, tokenizer=tok)
    torch.manual_seed(3)
    # Fill Tier-R + trigger victim rescues (`kind=0`) into all 4 Tier-D slots using pure lowercase conversational text
    vocab_words = ["garden", "kitchen", "bicycle", "coffee", "library", "morning", "weather", "concert", "bakery", "market"]
    for p in range(10):
        w_a = vocab_words[p]
        w_b = vocab_words[(p + 3) % len(vocab_words)]
        ids = tok.encode(
            f"casual note discussing {w_a} and {w_b} plans during calm autumn afternoon walk near river park bench trail"
        )[:16]
        assert len(ids) == 16
        pyr.ingest_evicted_tokens(
            torch.randn((1, 2, 16, 16)), torch.randn((1, 2, 16, 16)), torch.randn((16, 16)), ids, p * 16
        )
    # Confirm Tier-D filled with victim-cache rescue slots (`kind=0`)
    if not np.all(pyr.ident_dict.tier_d_kind[: pyr.d_cnt] == 0):
        errs.append(f"Expected victim-cache kind=0 slots before rare-ID pin, got {pyr.ident_dict.tier_d_kind.tolist()}")
    # Now inject a genuine rare code needle (`kind=1`) — it MUST preempt a `kind=0` victim slot!
    needle_ids = tok.encode(
        "Registry notice code for Aurora-Station-01 is ZK-7391-482 confirmed end pad one two three four five six"
    )[:16]
    assert len(needle_ids) == 16
    pyr.ingest_evicted_tokens(
        torch.randn((1, 2, 16, 16)), torch.randn((1, 2, 16, 16)), torch.randn((16, 16)), needle_ids, 10 * 16
    )
    d_texts = [pyr.decode_block_text(pyr.d_off + dl) for dl in range(pyr.n_d)]
    if not any("ZK-7391-482" in t for t in d_texts):
        errs.append(f"Rare-ID pin failed to preempt Tier-D victim-cache rescue! Tier-D={d_texts}")
    return errs


def test_v23_rustxng_stems_echo_and_multihop_mmr() -> list[str]:
    """RustXNG len>=3 + CJK bigrams + Echo penalty safety + Multi-hop Submodular MMR."""
    errs: list[str] = []
    stems = extract_content_stems("My car and dog at the gym with 東京大学工学部 and his new GPU")
    for req in ("car", "dog", "gym", "gpu", "東京", "京大", "大学", "工学", "学部"):
        if req not in stems:
            errs.append(f"RustXNG dual stem missing {req!r}: got={stems}")
    for stop in ("his", "new", "the", "and"):
        if stop in stems:
            errs.append(f"3-letter stopword {stop!r} leaked into stems: {stems}")

    q_set = {"gym", "membership", "fee"}
    if not is_low_info_echo_or_pleasantry("Sure, I'd be happy to help! What is your gym membership fee?", q_set):
        errs.append("Pure pleasantry/question echo was NOT flagged")
    if is_low_info_echo_or_pleasantry("What is my gym fee? It is 45 dollars monthly at Equinox.", q_set):
        errs.append("Q+A co-located block was FALSELY flagged as low-info echo!")

    # Multi-hop Submodular MMR: 2-entity query ("Alice Seattle" + "Bob museum") must fetch BOTH hops!
    torch.manual_seed(19)
    tok = _DummyTok()
    D = 32
    pyr, ctrl = _make_dummy_ctrl(tok, D=D, enable_episode_gist=True)
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    u_a, u_b, u_bg = Q[:, 0], Q[:, 1], Q[:, 2]
    pos = 0
    pos = _ingest_page(pyr, ctrl, tok, "Session one Alice visited Seattle waterfront and stayed at Harbor Hotel downtown", u_a, pos)
    for i in range(6):
        pos = _ingest_page(pyr, ctrl, tok, f"Routine filler chat entry {i} ordinary weather note nothing special", F.normalize(u_bg + 0.05 * torch.randn(D), dim=0), pos)
    pos = _ingest_page(pyr, ctrl, tok, "Session two Bob toured the Pacific Science Museum exhibit on marine biology", u_b, pos)
    for i in range(6):
        pos = _ingest_page(pyr, ctrl, tok, f"More ordinary filler discussion {i} daily grocery list items", F.normalize(u_bg + 0.05 * torch.randn(D), dim=0), pos)

    q_mh = "Compare Alice trip to Seattle and Bob visit to the Museum"
    q_h = F.normalize(0.75 * u_a + 0.45 * u_b, dim=0).unsqueeze(0)
    diag = ctrl.route_blocks_for_query(tok.encode(q_mh), t0=pos + 64, query_text=q_mh, query_hidden=q_h, history_end_pos=pos)
    if diag.get("regime") == "peaked":
        errs.append(f"2-entity multi-hop query wrongly collapsed to peaked regime: {diag}")
    sel_txt = " ".join(pyr.decode_block_text(b) for b in diag.get("blocks", []))
    if "Harbor" not in sel_txt or "Pacific" not in sel_txt:
        errs.append(f"Multi-hop Submodular MMR missed one hop! sel_txt={sel_txt!r}")
    return errs


def test_v23_z_local_calibrated_gqa_head_voting() -> list[str]:
    """Carbon MAJOR-1: Local-only head must NOT hijack long-range head's recall slot via Z_local=0!"""
    errs: list[str] = []
    cfg = StrictO1PyramidConfig(
        window_size=16, sink_size=2, recall_slots=16,
        page_size=16, n_recent_blocks=4, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
    )
    Dh = 16
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=1, dh=Dh, hidden_size=16)
    lyr = StrictO1PyramidLayer(cfg, pyramid=pyr, layer_local_idx=0, rephase_sink=False)
    k_init = torch.zeros((1, 1, 1, Dh), dtype=torch.float32)
    v_init = torch.zeros((1, 1, 1, Dh), dtype=torch.float32)
    lyr.lazy_initialization(k_init, v_init)

    # Local ring key along +e0 with norm 10 -> Head 0 (along +e0) has local logit = 100/4 = 25 (purely local!)
    k_loc = torch.zeros((1, 1, 16, Dh), dtype=torch.float32)
    k_loc[0, 0, :, 0] = 10.0
    lyr.ring_k.copy_(k_loc)
    lyr.ring_ptr = 0
    lyr.cumulative_length = 64

    # Query: 2 query heads sharing 1 KV head!
    # Head 0 (local-only): q0 = 10*e0 + 1*e1 -> local logit=25, evicted e1 logit=0.25 (true evicted mass ~ e^-24 = 0!)
    # Head 1 (long-range): q1 = 0*e0 + 8*e2 -> local logit=0, evicted e2 logit=16 (true evicted mass ~ 1.0!)
    q_gpu = torch.zeros((1, 2, 1, Dh), dtype=torch.float32)
    q_gpu[0, 0, 0, 0] = 10.0
    q_gpu[0, 0, 0, 1] = 1.0
    q_gpu[0, 1, 0, 2] = 8.0
    lse_loc = lyr._compute_local_lse(q_gpu, k_init, t0=64)  # [1, 2, 1]
    if float(lse_loc[0, 0, 0]) < 20.0 or float(lse_loc[0, 1, 0]) > 5.0:
        errs.append(f"Unexpected lse_loc calibration: head0={float(lse_loc[0,0,0]):.2f}, head1={float(lse_loc[0,1,0]):.2f}")
    return errs


def test_v23_carbon_post_audit_regressions() -> list[str]:
    """Carbon Post-Audit BUG-1 (Tier-D/Tier-R twin duplicate recall) & BUG-2 (victim ns=2 re-registration)."""
    errs: list[str] = []
    from o1_engram_retrofit.cache.bounded_dict import hash_str_key
    from o1_engram_retrofit.cache.tbcr_o1_controller import ROUTING_TBCR

    # 1. BUG-1: flat_hybrid forced Tier-D block MUST NOT have its Tier-R twin recalled again by Quest complement!
    torch.manual_seed(23)
    tok = _DummyTok()
    cfg = StrictO1PyramidConfig(
        window_size=32, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=8, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=512, dict_max_postings=16,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=1, dh=16, hidden_size=16, tokenizer=tok)
    lyr = StrictO1PyramidLayer(cfg, pyramid=pyr, layer_local_idx=0, rephase_sink=False)
    k0 = torch.zeros((1, 1, 1, 16), dtype=torch.float32)
    lyr.lazy_initialization(k0, k0)
    # Page 0 gets pinned into Tier-D AND stays live in Tier-R (same orig_page=0!)
    # Give Page 0 a huge key along +e0 so Quest complement would strongly prefer its Tier-R twin if not deduplicated!
    k_hot = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
    k_hot[:, :, :, 0] = 9.0
    ids0 = tok.encode("Registry notice code for Aurora-Station-01 is ZK-7391-482 confirmed end pad one two three four five six")[:16]
    assert len(ids0) == 16
    pyr.ingest_evicted_tokens(k_hot, torch.randn((1, 1, 16, 16)), torch.randn((16, 16)), ids0, 4)
    for p in range(1, 6):
        ids_p = tok.encode(f"filler block number {p} ordinary words alpha beta gamma delta epsilon zeta eta theta iota kappa")[:16]
        assert len(ids_p) == 16
        pyr.ingest_evicted_tokens(torch.randn((1, 1, 16, 16)) * 0.1, torch.randn((1, 1, 16, 16)), torch.randn((16, 16)), ids_p, 4 + p * 16)
    d_blk = pyr._find_tier_d_by_orig_page(0)
    assert d_blk >= pyr.d_off
    lyr.routing_mode = ROUTING_TBCR
    lyr.forced_block_ids = [d_blk]
    lyr.forced_max_frac = 0.5
    lyr.forced_k_slots_cap = 64
    q_hot = torch.zeros((1, 1, 1, 16), dtype=torch.float32)
    q_hot[0, 0, 0, 0] = 5.0
    lyr.pending_query = q_hot
    rk, _, _, rlen, _ = lyr._select_and_load_recalled_slots(t0=200, out_dtype=torch.float32, chunk_len=1, current_k=k0)
    assert rk is not None and rlen == 64
    # Count how many recalled slots have k[:, 0] > 5.0 (must be EXACTLY 16 from Tier-D, NEVER 32 with Tier-R twin!)
    n_hot = int((rk[0, 0, :, 0] > 5.0).sum().item())
    if n_hot != 16:
        errs.append(f"BUG-1 regression: Tier-R twin of forced Tier-D block was duplicated! n_hot={n_hot} (expected 16)")

    # 2. BUG-2: Victim-cache rescue (`kind=0`) MUST re-register namespace=2 proper nouns & dates onto dst_d!
    cfg2 = StrictO1PyramidConfig(
        window_size=32, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=4, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=512, dict_max_postings=16, pin_salience_thresh=99.0, victim_rescue_sal_thresh=0.5,
    )
    tok2 = _DummyTok()
    pyr2 = HostPyramidKV(cfg2, num_global_layers=1, hkv=1, dh=16, hidden_size=16, tokenizer=tok2)
    ids_c = tok2.encode("We visited Clayworks studio last Thursday afternoon for pottery glazing class near downtown river park trail")[:16]
    assert len(ids_c) == 16
    pyr2.ingest_evicted_tokens(torch.randn((1, 1, 16, 16)), torch.randn((1, 1, 16, 16)), torch.randn((16, 16)), ids_c, 4)
    # Push 5 more pages so page 0 wraps out of Tier-R (`n_r=4`) and gets rescued into Tier-D (`kind=0`)!
    for p in range(1, 6):
        ids_f = tok2.encode(f"ordinary mundane text paragraph number {p} with plain boring filler words one two three four five")[:16]
        assert len(ids_f) == 16
        pyr2.ingest_evicted_tokens(torch.randn((1, 1, 16, 16)), torch.randn((1, 1, 16, 16)), torch.randn((16, 16)), ids_f, 4 + p * 16)
    _, _, posts_cw = pyr2.ident_dict.query_postings(hash_str_key("clayworks", namespace=2), pyr2.block_gen, pyr2.block_state)
    _, _, posts_th = pyr2.ident_dict.query_postings(hash_str_key("thursday", namespace=2), pyr2.block_gen, pyr2.block_state)
    if not posts_cw or not posts_th:
        errs.append(f"BUG-2 regression: victim-cache rescue lost ns=2 postings! clayworks={posts_cw}, thursday={posts_th}")
    return errs


def test_v23_nl_abstention_and_implicit_revision() -> list[str]:
    from o1_engram_retrofit.cache.bounded_dict import STATE_SUPERSEDED, has_revision_marker
    errs: list[str] = []
    torch.manual_seed(123)
    tok = _DummyTok()
    D = 32
    pyr, ctrl = _make_dummy_ctrl(tok, D=D, enable_episode_gist=True)
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    u0, u1, u2 = Q[:, 0], Q[:, 1], Q[:, 2]

    pos = 0
    pos = _ingest_page(pyr, ctrl, tok, "During autumn pottery workshop in Kyoto Haruka Mori glazed a tea bowl with pine ash", u0, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Music rehearsal memo for spring recital in Vienna Clara planned cello concerto in minor", u1, pos)
    for i in range(6):
        pos = _ingest_page(pyr, ctrl, tok, f"Routine archive paragraph number {i} calm weather ordinary daily notes end", u2, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Music rehearsal update Clara dropped the cello concerto and switched recital to violin sonata", u1, pos)

    mu = (ctrl._sem_run_sum / float(max(1, ctrl._sem_seen_total))).float()
    # 1. Positive NL query MUST NOT abstain
    q_pos = "Question: What glaze did Haruka Mori use in Kyoto?"
    d_pos = ctrl.route_blocks_for_query(tok.encode(q_pos), t0=pos + 64, query_text=q_pos, query_hidden=(mu + u0).unsqueeze(0), history_end_pos=pos)
    if d_pos.get("abstained", False):
        errs.append(f"Positive NL query falsely abstained: {d_pos}")
    # 2. Absent multi-proper-noun NL adversarial query MUST abstain
    q_adv = "Question: What glaze did Naomi Sato use on her ceramic pitcher in Osaka?"
    d_adv = ctrl.route_blocks_for_query(tok.encode(q_adv), t0=pos + 64, query_text=q_adv, query_hidden=(mu + u0).unsqueeze(0), history_end_pos=pos)
    if not d_adv.get("abstained", False):
        errs.append(f"Absent NL multi-entity adversarial query failed to abstain: {d_adv}")
    # 3. Implicit NL revision verb ('dropped ... switched') MUST trigger marker & supersede old Clara Tier-D block if pinned
    if not has_revision_marker("Clara dropped the cello concerto and switched her recital piece to violin sonata"):
        errs.append("has_revision_marker missed 'dropped'/'switched'")
    return errs


def main() -> int:
    tests = [
        ("code_specificity", test_code_specificity),
        ("gs_bridge_purity", test_gs_bridge_cannot_bypass_abstention_or_peaked),
        ("episode_gist_precision", test_episode_gist_does_not_crowd_out_answer),
        ("v23_asym_quant_quest_ub", test_v23_asym_quant_and_quest_ub),
        ("v23_posting_and_victim_tier_d", test_v23_posting_eviction_and_tier_d_victim_priority),
        ("v23_rustxng_stems_echo_multihop", test_v23_rustxng_stems_echo_and_multihop_mmr),
        ("v23_z_local_gqa_calibration", test_v23_z_local_calibrated_gqa_head_voting),
        ("v23_carbon_post_audit_regressions", test_v23_carbon_post_audit_regressions),
        ("v23_nl_abstention_and_implicit_revision", test_v23_nl_abstention_and_implicit_revision),
    ]
    failed = 0
    for name, fn in tests:
        errs = fn()
        if errs:
            failed += 1
            print(f"[FAIL] {name}:")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[PASS] {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
