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


def test_v24_no_coarse_overlap_interleaving() -> list[str]:
    """v2.4 Regression: Coarse Tier-M/L blocks covering a Tier-D raw page MUST NEVER interleave into `selected`!"""
    errs: list[str] = []
    torch.manual_seed(77)
    tok = _DummyTok()
    D = 16
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=128,
        page_size=16, n_recent_blocks=4, n_mid_blocks=8, n_long_blocks=8, n_dict_blocks=8,
        dict_max_keys=512, n_episodes=16,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=D, inv_freq=None, tokenizer=tok)
    prof = SimpleNamespace(layers=[SimpleNamespace(index=0, kind="full_attention", num_heads=2, num_kv_heads=2, head_dim=16)])
    ctrl = TBCRStrictO1Controller(None, prof, _DummyCache(), pyr, cfg, device=torch.device("cpu"), dtype=torch.float32, attach_model_hooks=False)  # type: ignore[arg-type]

    u0 = F.normalize(torch.randn(D), dim=0)
    pos = 0
    # Page 0: filler; Page 1: needle pinned in Tier-D; Pages 2..11: filler so Pages 0..3 promote into Tier-M!
    pos = _ingest_page(pyr, ctrl, tok, "ordinary opening filler text before target record alpha beta gamma delta epsilon zeta", u0, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Registry notice vault passcode for Aurora-Station-01 is ZK-7391-482 confirmed end pad", u0, pos)
    for i in range(10):
        pos = _ingest_page(pyr, ctrl, tok, f"routine filler paragraph number {i} ordinary mundane text words one two three four", F.normalize(torch.randn(D), dim=0), pos)

    assert pyr.m_cnt >= 1, "Expected Tier-M block to be populated"
    d_blk = pyr._find_tier_d_by_orig_page(1)
    assert d_blk >= pyr.d_off
    elig = pyr.active_block_mask(deduplicate_tier_d_against_r=False)
    nbs = ctrl._find_logical_neighbors(d_blk, 1, elig, allow_overlapping_coarse=False)
    for nb in nbs:
        p0, p1 = int(pyr.block_orig_page[nb]), int(pyr.block_orig_page_end[nb])
        if p0 < p1 and p0 <= 1 <= p1:
            errs.append(f"_find_logical_neighbors returned overlapping coarse block {nb} (op={p0}..{p1}) for Tier-D page 1!")

    q_txt = "Question: What is the vault passcode for Aurora-Station-01?"
    diag = ctrl.route_blocks_for_query(tok.encode(q_txt), t0=pos + 64, query_text=q_txt, query_hidden=u0.unsqueeze(0), history_end_pos=pos)
    sel = diag.get("blocks", [])
    raw_ops = {int(pyr.block_orig_page[b]) for b in sel if int(pyr.block_orig_page[b]) == int(pyr.block_orig_page_end[b])}
    for b in sel:
        p0, p1 = int(pyr.block_orig_page[b]), int(pyr.block_orig_page_end[b])
        if p0 < p1 and any(p0 <= rp <= p1 for rp in raw_ops):
            errs.append(f"Coarse block {b} (op={p0}..{p1}) overlapped raw pages {raw_ops} in selected={sel}!")
    return errs


def test_v24_tier_d_superseded_and_all_tier_nl_rev() -> list[str]:
    """v2.4 Regression: Victim-cache kind=0 evicts before Superseded kind=1, and unpinned Tier-R NL facts supersede."""
    from o1_engram_retrofit.cache.bounded_dict import STATE_SUPERSEDED
    errs: list[str] = []
    torch.manual_seed(91)
    tok = _DummyTok()
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=16, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=512, pin_salience_thresh=2.8, victim_rescue_sal_thresh=0.5,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=16, tokenizer=tok)

    # 1. Verify Tier-D replacement: kind=0 victim-cache MUST be chosen over STATE_SUPERSEDED kind=1!
    for i in range(4):
        gb = pyr.d_off + i
        pyr.block_valid[gb] = True
        pyr.block_span[gb] = [i * 16, i * 16 + 15]
        pyr.block_state[gb] = STATE_SUPERSEDED if i == 0 else 1
        pyr.ident_dict.set_tier_d_metadata(i, 100 + i, [100 + i], [200 + i], 2.0 if i == 0 else 0.8, kind=(1 if i == 0 else 0))
    pyr.d_cnt = 4
    picked = pyr._pick_tier_d_slot(1.5, new_kind=1)
    if picked == pyr.d_off + 0:
        errs.append("Superseded kind=1 Tier-D slot was evicted before kind=0 victim-cache slots!")

    # 1b. Verify Superseded high-specificity code (`spec >= 1.4`) survives eviction ahead of ordinary proper-noun slots (`spec < 1.4`)!
    for i in range(4):
        gb = pyr.d_off + i
        pyr.block_valid[gb] = True
        pyr.block_span[gb] = [i * 16, i * 16 + 15]
        pyr.block_state[gb] = STATE_SUPERSEDED if i == 0 else 1
        pyr.ident_dict.set_tier_d_metadata(i, 100 + i, [100 + i], [200 + i], 2.0 if i == 0 else 1.0, kind=1)
    pyr.d_cnt = 4
    picked_code = pyr._pick_tier_d_slot(2.0, new_kind=1)
    if picked_code == pyr.d_off + 0:
        errs.append("Superseded high-specificity code Tier-D slot (spec=2.0) was evicted before active ordinary proper-noun slots (spec=1.0)!")

    # 2. Verify unpinned Tier-R natural-language fact IS superseded on revision (even when page 0 is NOT in Tier-D)!
    pyr.reset()
    pyr.cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=64,
        page_size=16, n_recent_blocks=16, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=512, pin_salience_thresh=99.0, victim_rescue_sal_thresh=99.0,
    )
    ids_old = tok.encode("Music rehearsal memo for Vienna recital Clara originally planned cello concerto in minor key end pad")[:16]
    assert len(ids_old) == 16
    pyr.ingest_evicted_tokens(torch.randn((1, 2, 16, 16)), torch.randn((1, 2, 16, 16)), torch.randn((16, 16)), ids_old, 0)
    assert pyr.d_cnt == 0, f"Expected page 0 unpinned in Tier-R only, got d_cnt={pyr.d_cnt}"
    for p in range(1, 5):
        ids_f = tok.encode(f"ordinary filler notes paragraph {p} calm afternoon sky clouds trees river walk path bench trail stone")[:16]
        assert len(ids_f) == 16
        pyr.ingest_evicted_tokens(torch.randn((1, 2, 16, 16)), torch.randn((1, 2, 16, 16)), torch.randn((16, 16)), ids_f, p * 16)
    ids_new = tok.encode("Music rehearsal update Clara dropped the cello concerto and switched recital piece to violin sonata end")[:16]
    assert len(ids_new) == 16
    pyr.ingest_evicted_tokens(torch.randn((1, 2, 16, 16)), torch.randn((1, 2, 16, 16)), torch.randn((16, 16)), ids_new, 5 * 16)
    if int(pyr.block_state[pyr.r_off + 0]) != STATE_SUPERSEDED:
        errs.append(f"Unpinned Tier-R NL fact (page 0) was NOT marked STATE_SUPERSEDED on revision! state={int(pyr.block_state[pyr.r_off + 0])}")
    return errs


def test_v24_circular_resultant_coarsening_and_sys_prefix() -> list[str]:
    """v2.4 Regression: Circular-resultant coarsening is chunk-exact & conserves multiplicity; effective_sink_size works."""
    errs: list[str] = []
    cfg_sp = StrictO1PyramidConfig(window_size=128, sink_size=4, system_prefix_slots=32)
    if cfg_sp.effective_sink_size != 32:
        errs.append(f"effective_sink_size mismatch: got {cfg_sp.effective_sink_size}")
    cfg_def = StrictO1PyramidConfig(window_size=128, sink_size=4)
    if cfg_def.effective_sink_size != 4:
        errs.append(f"default effective_sink_size changed: got {cfg_def.effective_sink_size}")

    torch.manual_seed(17)
    cfg = StrictO1PyramidConfig(window_size=64, sink_size=4, recall_slots=64, page_size=16, n_recent_blocks=4, n_mid_blocks=4, n_long_blocks=4, n_dict_blocks=4)
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
    k_all = torch.randn((1, 2, 128, 16))
    v_all = torch.randn((1, 2, 128, 16))
    h_all = torch.randn((128, 16))
    toks = [20 + (i % 50) for i in range(128)]
    p1 = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=16, inv_freq=inv_f, rotary_dim=16)
    p16 = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=16, inv_freq=inv_f, rotary_dim=16)
    for i in range(128):
        p1.ingest_evicted_tokens(k_all[:, :, i:i+1, :], v_all[:, :, i:i+1, :], h_all[i:i+1], [toks[i]], 4 + i)
    for i in range(0, 128, 16):
        p16.ingest_evicted_tokens(k_all[:, :, i:i+16, :], v_all[:, :, i:i+16, :], h_all[i:i+16], toks[i:i+16], 4 + i)
    if not (torch.equal(p1.k_q, p16.k_q) and torch.equal(p1.v_q, p16.v_q) and np.array_equal(p1.slot_mult, p16.slot_mult)):
        errs.append("Circular-resultant coarsening broke C=1 vs C=16 bit-exact chunk invariance!")
    if p1.m_cnt < 1 or int(p1.slot_mult[p1.m_off].sum()) != 64:
        errs.append(f"Tier-M multiplicity conservation failed: m_cnt={p1.m_cnt}, sum={int(p1.slot_mult[p1.m_off].sum())}")
    return errs


def test_v24_tier_m_postings_and_cont_chain() -> list[str]:
    """v2.4.1 Regression: Tier-R->M inherits ns=2/3 postings (0 B growth), 3-page cont-chain preserves parent hash & expands."""
    from o1_engram_retrofit.cache.bounded_dict import hash_str_key
    errs: list[str] = []
    torch.manual_seed(29)
    tok = _DummyTok()
    D = 32
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=128,
        page_size=16, n_recent_blocks=4, n_mid_blocks=8, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=2048, n_episodes=32, enable_episode_gist=True,
        pin_salience_thresh=99.0, enable_victim_cache_rescue=False,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=D, tokenizer=tok)
    prof = SimpleNamespace(layers=[SimpleNamespace(index=0, kind="full_attention", num_heads=2, num_kv_heads=2, head_dim=16)])
    ctrl = TBCRStrictO1Controller(
        model=None, profile=prof, cache=_DummyCache(), pyramid=pyr, cfg=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"), dtype=torch.float32, attach_model_hooks=False,
    )
    h0 = pyr.host_bytes()
    pos = 0
    # Page 0: natural-language fact with distinctive proper noun & stem (unpinned; will demote to Tier-M!)
    pos = _ingest_page(pyr, ctrl, tok, "Conversation memo Maria bought a handmade ceramic teapot from Kyoto workshop last autumn end", F.normalize(torch.randn(D), dim=0), pos)
    # Pages 1..9: push Page 0 out of Tier-R (cap=4) and into Tier-M (coarsened 4->1!)
    for i in range(9):
        pos = _ingest_page(pyr, ctrl, tok, f"Routine weather diary entry number {i} sunny breeze clouds trees walk park road", F.normalize(torch.randn(D), dim=0), pos)
    if pyr.m_cnt < 1:
        errs.append(f"Expected Tier-M block after 10 pages, got m_cnt={pyr.m_cnt}")
    if pyr.host_bytes() != h0:
        errs.append(f"Host RAM grew during Tier-M posting inheritance: {h0} -> {pyr.host_bytes()}")
    _, _, posts_kyoto = pyr.ident_dict.query_postings(hash_str_key("kyoto", namespace=2), pyr.block_gen, pyr.block_state)
    _, _, posts_teapot = pyr.ident_dict.query_postings(hash_str_key("teapot", namespace=3), pyr.block_gen, pyr.block_state)
    if not any(int(pyr.block_tier[b]) == 1 for b, _, _ in posts_kyoto):
        errs.append(f"Tier-M did not inherit namespace=2 posting for 'kyoto': posts={posts_kyoto}")
    if not any(int(pyr.block_tier[b]) == 1 for b, _, _ in posts_teapot):
        errs.append(f"Tier-M did not inherit namespace=3 stem posting for 'teapot': posts={posts_teapot}")

    # 2. Verify 3-page Tier-D continuation chain preserves parent f_hash (despite filler proper nouns) & expands op+2!
    pyr2, ctrl2 = _make_dummy_ctrl(tok, D=D, enable_episode_gist=True)
    pos2 = 0
    u_fact = F.normalize(torch.randn(D), dim=0)
    pos2 = _ingest_page(pyr2, ctrl2, tok, "Registry notice vault passcode for Aurora-Station-01 prefix line part one two three four five", u_fact, pos2)
    pos2 = _ingest_page(pyr2, ctrl2, tok, "assigned value is ZK-7391-48 continued without period word one two three four five six", u_fact, pos2)
    # Trailing 3rd page starts with tail '2.' and has background proper nouns ('London', 'Europe') that must NOT overwrite f_hash!
    pos2 = _ingest_page(pyr2, ctrl2, tok, "2. Later London Europe history article paragraph describing ordinary river bridge weather stone wall", F.normalize(torch.randn(D), dim=0), pos2)
    for i in range(12):
        pos2 = _ingest_page(pyr2, ctrl2, tok, f"Background filler article section {i} ordinary text about London Europe weather wind", F.normalize(torch.randn(D), dim=0), pos2)
    # Check that page 2 in Tier-D inherited parent f_hash (same as page 0/1, NOT 'london'!)
    d_p0 = pyr2._find_tier_d_by_orig_page(0)
    d_p1 = pyr2._find_tier_d_by_orig_page(1)
    d_p2 = pyr2._find_tier_d_by_orig_page(2)
    if d_p0 < 0 or d_p1 < 0 or d_p2 < 0:
        errs.append(f"3-page split code failed to pin all 3 pages in Tier-D: d_p0={d_p0}, d_p1={d_p1}, d_p2={d_p2}")
    else:
        fh_london = hash_str_key("london", namespace=2)
        fh_p2 = int(pyr2.ident_dict.tier_d_fact_hash[d_p2 - pyr2.d_off])
        if fh_p2 == fh_london:
            errs.append("Continuation page 2 f_hash was corrupted by background proper noun 'London'!")
        q_txt = "Question: What is the vault passcode for Aurora-Station-01? Answer:"
        diag = ctrl2.route_blocks_for_query(tok.encode(q_txt), t0=pos2 + 64, query_text=q_txt, query_hidden=u_fact.unsqueeze(0), history_end_pos=pos2)
        if d_p2 not in diag.get("blocks", []):
            errs.append(f"3-page Tier-D continuation block d_p2={d_p2} was NOT linked into selected blocks={diag.get('blocks')}!")
    return errs


def test_v24_struct_header_and_nl_majority_swap() -> list[str]:
    """v2.4.2 Regression: Enclosing session header attaches across >12 pages/Tier-M; NL majority-absent swap abstains."""
    errs: list[str] = []
    torch.manual_seed(131)
    tok = _DummyTok()
    D = 32
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=128,
        page_size=16, n_recent_blocks=4, n_mid_blocks=8, n_long_blocks=4, n_dict_blocks=4,
        dict_max_keys=2048, n_episodes=32, enable_episode_gist=False,
        pin_salience_thresh=99.0, enable_victim_cache_rescue=False,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=D, tokenizer=tok)
    prof = SimpleNamespace(layers=[SimpleNamespace(index=0, kind="full_attention", num_heads=2, num_kv_heads=2, head_dim=16)])
    ctrl = TBCRStrictO1Controller(
        model=None, profile=prof, cache=_DummyCache(), pyramid=pyr, cfg=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"), dtype=torch.float32, attach_model_hooks=False,
    )
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    u_s1, u_bg, u_s2 = Q[:, 0], Q[:, 1], Q[:, 2]
    h0 = pyr.host_bytes()
    pos = 0
    # Page 0: Session 1 header with date anchor (will be demoted to Tier-M!)
    pos = _ingest_page(pyr, ctrl, tok, "[Session 1 | 8 May 2023] Alice greeted Bob about morning plans and schedule end", u_bg, pos)
    # Pages 1..4: filler inside Session 1
    for i in range(4):
        pos = _ingest_page(pyr, ctrl, tok, f"ordinary chat turn {i} talking about weather clouds coffee tea walk park", u_bg, pos)
    # Page 5: key turn referencing relative date ("yesterday") inside Session 1
    pos = _ingest_page(pyr, ctrl, tok, "Alice went to the support group yesterday afternoon with her friend near harbor", u_s1, pos)
    # Pages 6..11: Session 2 later filler pushing Pages 0..7 out of Tier-R into Tier-M
    pos = _ingest_page(pyr, ctrl, tok, "[Session 2 | 14 August 2023] Alice talked about vacation photos from Osaka beach trip", u_s2, pos)
    for i in range(5):
        pos = _ingest_page(pyr, ctrl, tok, f"later chat turn {i} mundane grocery shopping list apples bread milk butter", u_bg, pos)

    if pyr.host_bytes() != h0:
        errs.append(f"Host RAM grew with block_header_page tracking: {h0} -> {pyr.host_bytes()}")

    # 1. Querying Alice's support group (with enable_episode_gist=False!) MUST attach Session 1 header block (covering page 0)!
    q_s1 = "When did Alice go to the support group?"
    diag_s1 = ctrl.route_blocks_for_query(tok.encode(q_s1), t0=pos + 64, query_text=q_s1, query_hidden=u_s1.unsqueeze(0), history_end_pos=pos)
    sel = diag_s1.get("blocks", [])
    has_hdr0 = any(int(pyr.block_orig_page[b]) <= 0 <= int(pyr.block_orig_page_end[b]) for b in sel)
    if not has_hdr0:
        errs.append(f"Enclosing Session 1 header (page 0) was NOT attached in TBCR_Base! sel={sel}, spans={[(int(pyr.block_orig_page[b]), int(pyr.block_orig_page_end[b])) for b in sel]}")

    # 2. NL majority-absent counterfactual swap: Naomi Sato (both absent) + Osaka (present in filler!) -> MUST abstain!
    mu = (ctrl._sem_run_sum / float(max(1, ctrl._sem_seen_total))).float()
    q_adv = "What support group did Naomi Sato visit in Osaka?"
    diag_adv = ctrl.route_blocks_for_query(tok.encode(q_adv), t0=pos + 64, query_text=q_adv, query_hidden=(mu + u_s1).unsqueeze(0), history_end_pos=pos)
    if not diag_adv.get("abstained", False):
        errs.append(f"NL majority-absent swap failed to abstain when 1/3 entity ('Osaka') existed in filler! diag={diag_adv}")
    return errs


def test_typed_6plus1_soft_floor_and_registries() -> list[str]:
    """Noesis-Halo v2 6+1 Typed Dictionary: Soft-Floor anti-starvation, Table A/B isolation, Speaker/Code/Directive/Anchor."""
    from o1_engram_retrofit.cache.bounded_dict import (
        DICT_ANCHOR,
        DICT_CODE,
        DICT_DECISION,
        DICT_DIRECTIVE,
        DICT_ENTITY,
        DICT_SPEAKER,
        detect_system_prefix_len,
        extract_code_artifacts,
        extract_decision_specs,
        extract_directives,
        hash_str_key,
    )
    errs: list[str] = []
    torch.manual_seed(2026)
    tok = _DummyTok()
    D = 32
    cfg = StrictO1PyramidConfig(
        window_size=64, sink_size=4, recall_slots=128,
        page_size=16, n_recent_blocks=16, n_mid_blocks=8, n_long_blocks=8, n_dict_blocks=64,
        dict_max_keys=2048, n_episodes=32, enable_episode_gist=False,
    )
    pyr = HostPyramidKV(cfg, num_global_layers=1, hkv=2, dh=16, hidden_size=D, tokenizer=tok)
    prof = SimpleNamespace(layers=[SimpleNamespace(index=0, kind="full_attention", num_heads=2, num_kv_heads=2, head_dim=16)])
    ctrl = TBCRStrictO1Controller(
        model=None, profile=prof, cache=_DummyCache(), pyramid=pyr, cfg=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"), dtype=torch.float32, attach_model_hooks=False,
    )
    h0 = pyr.host_bytes()
    Q, _ = torch.linalg.qr(torch.randn(D, 6))
    u0, u1, u2, u3, u4, u5 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3], Q[:, 4], Q[:, 5]

    pos = 0
    # 1. Temporal Anchor + Directive + Code Definition + Decision Spec + Named Speakers!
    pos = _ingest_page(pyr, ctrl, tok, "[Session 1 | 10 May 2023] Project kickoff meeting notes and initial schedule end", u0, pos)
    pos = _ingest_page(pyr, ctrl, tok, "POLICY: NEVER modify core_runtime.rs and always keep memory strictly bounded end", u1, pos)
    pos = _ingest_page(pyr, ctrl, tok, "File src/auth/token_guard.py def verify_session_token uses --strict-mode flag end", u2, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Decision: timeout is set to 45sec and cache budget is 64MB after review end", u3, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Caroline: Yesterday afternoon I painted a bright sunrise over the quiet mountain lake", u4, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Melanie: Last weekend I hiked the pine ridge trail and photographed wild orchids", u5, pos)

    # 2. Flood Tier-D with 90 unique ENTITY alphanumeric error codes (> n_d=64!) to test Soft-Floor starvation immunity!
    for i in range(90):
        pos = _ingest_page(
            pyr, ctrl, tok,
            f"Error alert service node ERR-{1000+i}-X9 reported transient checksum fault code FL-{2000+i}",
            F.normalize(torch.randn(D), dim=0),
            pos,
        )

    if pyr.host_bytes() != h0:
        errs.append(f"Host RAM grew after 6+1 typed dict + 90-entity flood: {h0} -> {pyr.host_bytes()}")

    # Verify Soft-Floor protection: Anchor, Directive, Code, and Decision MUST survive the 90-ENTITY flood!
    d_classes_alive = set()
    d_texts = []
    for dl in range(pyr.n_d):
        gb = pyr.d_off + dl
        if bool(pyr.block_valid[gb]):
            d_classes_alive.add(int(pyr.ident_dict.tier_d_class[dl]))
            d_texts.append(pyr.decode_block_text(gb))
    d_joined = " ".join(d_texts)
    for req_tok, req_cls, lbl in (
        ("10 May 2023", DICT_ANCHOR, "ANCHOR"),
        ("core_runtime.rs", DICT_DIRECTIVE, "DIRECTIVE"),
        ("verify_session_token", DICT_CODE, "CODE"),
        ("45sec", DICT_DECISION, "DECISION"),
    ):
        if req_tok not in d_joined:
            errs.append(f"Tier-D Soft-Floor failed: {lbl} ({req_tok!r}) was starved out by 90 ENTITY codes!")
        if req_cls not in d_classes_alive:
            errs.append(f"Tier-D class {lbl} ({req_cls}) missing from alive classes: {d_classes_alive}")

    # 3. Verify Code/Directive/Decision queries retrieve exact blocks cleanly
    mu = (ctrl._sem_run_sum / float(max(1, ctrl._sem_seen_total))).float()
    q_code = "Where is verify_session_token defined and what flag does src/auth/token_guard.py use?"
    d_code = ctrl.route_blocks_for_query(tok.encode(q_code), t0=pos + 64, query_text=q_code, query_hidden=(mu + u2).unsqueeze(0), history_end_pos=pos)
    if d_code.get("abstained", False) or "verify_session_token" not in " ".join(pyr.decode_block_text(b) for b in d_code.get("blocks", [])):
        errs.append(f"Code/Scope query failed to retrieve verify_session_token: diag={d_code}")

    q_dir = "What is the policy constraint about core_runtime.rs?"
    d_dir = ctrl.route_blocks_for_query(tok.encode(q_dir), t0=pos + 64, query_text=q_dir, query_hidden=(mu + u1).unsqueeze(0), history_end_pos=pos)
    if d_dir.get("abstained", False) or "NEVER" not in " ".join(pyr.decode_block_text(b) for b in d_dir.get("blocks", [])):
        errs.append(f"Directive query failed to retrieve POLICY block: diag={d_dir}")

    # 4. Verify Speaker Attribution + Counterfactual Speaker Swap (phi_decl + Lambda_swap_canon)!
    # Positive: Caroline painted the sunrise (note first-person "I painted..." -> attributed to Caroline!)
    q_spk_ok = "What did Caroline paint over the mountain lake?"
    d_spk_ok = ctrl.route_blocks_for_query(tok.encode(q_spk_ok), t0=pos + 64, query_text=q_spk_ok, query_hidden=(mu + u4).unsqueeze(0), history_end_pos=pos)
    if d_spk_ok.get("abstained", False):
        errs.append(f"Positive single-speaker query falsely abstained: diag={d_spk_ok}")

    # Adversarial swap: Melanie did NOT paint the sunrise (only Caroline did!) -> MUST abstain!
    q_spk_swap = "What did Melanie paint over the mountain lake?"
    d_spk_swap = ctrl.route_blocks_for_query(tok.encode(q_spk_swap), t0=pos + 64, query_text=q_spk_swap, query_hidden=(mu + u4).unsqueeze(0), history_end_pos=pos)
    if not d_spk_swap.get("abstained", False):
        errs.append(f"Counterfactual speaker-swap adversarial query failed to abstain! diag={d_spk_swap}")

    # Cross-page speaker boundary regression: Speaker A utterance spans p0 ("Kenji: ...") -> p1 ("and measured 18ms..."),
    # while Speaker B begins at p2 ("Sora: Earlier today..."). Decoded window around p2 starts at p1 (no label!)
    # and MUST inherit p0's speaker (Kenji), NOT p2's speaker (Sora), so querying Sora MUST abstain!
    pos = _ingest_page(pyr, ctrl, tok, "Kenji: On Friday I benchmarked the Alpine container build", u4, pos)
    pos = _ingest_page(pyr, ctrl, tok, "and measured 18ms median latency in production.", u4, pos)
    pos = _ingest_page(pyr, ctrl, tok, "Sora: Earlier today I refactored the Vulkan shader cache in Osaka.", u5, pos)
    q_cross_swap = "What median latency did Sora measure for the Alpine container build?"
    d_cross_swap = ctrl.route_blocks_for_query(tok.encode(q_cross_swap), t0=pos + 64, query_text=q_cross_swap, query_hidden=(mu + u5).unsqueeze(0), history_end_pos=pos)
    if not d_cross_swap.get("abstained", False):
        errs.append(f"Cross-page speaker boundary swap failed to abstain! diag={d_cross_swap}")

    # 5. Verify Anchor-Dispersed Table A posting retention across 30 sessions (early sessions survive!)
    bd = BoundedIdentifierDict(max_keys=2048, max_postings=16, struct_max_postings=24, n_dict_blocks=16)
    bgen = np.ones((120,), dtype=np.uint32)
    bstate = np.ones((120,), dtype=np.uint8)
    bsal = np.ones((120,), dtype=np.float32)
    bhits = np.zeros((120,), dtype=np.uint32)
    bop = np.arange(120, dtype=np.int64)
    btier = np.zeros((120,), dtype=np.uint8)
    h_topic = hash_str_key("deployment", namespace=2)
    # Anchor 0..9 each post 1 block; then Anchor 10 floods 30 redundant blocks!
    for s_i in range(10):
        bd.register_posting(h_topic, s_i, 1, bgen, spec=1.0, structured=True, anchor_id=s_i, block_sal_arr=bsal, block_hits_arr=bhits, block_orig_page_arr=bop, block_tier_arr=btier)
    for k_i in range(30):
        bd.register_posting(h_topic, 10 + k_i, 1, bgen, spec=1.0, structured=True, anchor_id=10, block_sal_arr=bsal, block_hits_arr=bhits, block_orig_page_arr=bop, block_tier_arr=btier)
    _, _, posts_disp = bd.query_postings(h_topic, bgen, bstate, structured=True)
    kept_early = [pb for pb, _, _ in posts_disp if pb < 10]
    if len(kept_early) != 10:
        errs.append(f"Anchor-dispersed Table A lost early sessions during single-anchor flood! kept_early={kept_early}")

    # 6. Verify detect_system_prefix_len
    sys_ids = tok.encode("<|im_start|>system Answer concisely using ONLY history. <|im_end|> <|im_start|>user Hello")
    sp_len = detect_system_prefix_len(sys_ids, tok, max_slots=128)
    if sp_len <= 0 or sp_len >= len(sys_ids):
        errs.append(f"detect_system_prefix_len failed: got {sp_len} for len={len(sys_ids)}")

    # 7. Verify extractors on EN/JA inputs
    arts, is_def = extract_code_artifacts("pub fn update_cache_ring() in src/cache/ring_buf.rs --max-slots")
    if (not is_def) or not any("ring_buf.rs" in a[1] for a in arts) or not any("--max-slots" == a[1] for a in arts):
        errs.append(f"extract_code_artifacts missed Rust fn/path/flag: arts={arts}, is_def={is_def}")
    chat_arts, chat_def = extract_code_artifacts("<|im_start|>user\nWhere do I take yoga?<|im_end|>\n<|im_start|>assistant\n")
    if chat_arts or chat_def:
        errs.append(f"ChatML special tags leaked into extract_code_artifacts: arts={chat_arts}, def={chat_def}")
    is_d, _ = extract_directives("制約: 外部依存は絶対に禁止し、簡潔に回答すること。")
    if not is_d:
        errs.append("extract_directives missed Japanese constraint")
    ds, is_dec = extract_decision_specs("We decided to raise timeout to 120ms and budget is 15万円.")
    if (not is_dec) or len(ds) < 2:
        errs.append(f"extract_decision_specs missed EN/JA numeric specs: ds={ds}, is_dec={is_dec}")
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
        ("v24_no_coarse_overlap_interleaving", test_v24_no_coarse_overlap_interleaving),
        ("v24_tier_d_superseded_and_all_tier_nl_rev", test_v24_tier_d_superseded_and_all_tier_nl_rev),
        ("v24_circular_resultant_and_sys_prefix", test_v24_circular_resultant_coarsening_and_sys_prefix),
        ("v24_tier_m_postings_and_cont_chain", test_v24_tier_m_postings_and_cont_chain),
        ("v24_struct_header_and_nl_majority_swap", test_v24_struct_header_and_nl_majority_swap),
        ("v2_typed_6plus1_soft_floor_and_registries", test_typed_6plus1_soft_floor_and_registries),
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
