"""Memory-safe Perplexity, Top-1 agreement, Full-Vocab KL, and 0-bit Short-Context Exactness Evaluator."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from o1_engram_retrofit.cache.masks import build_full_sequence_attention_mask
from o1_engram_retrofit.discovery import apply_native_logit_postproc, resolve_module
from o1_engram_retrofit.engram.online_evicted import precompute_engram_caches
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import O1MemoryRuntime


@torch.inference_mode()
def check_short_context_bit_exact(
    model: nn.Module,
    profile: ArchitectureProfile,
    input_ids_1: torch.Tensor,
    runtime: O1MemoryRuntime,
    window_size: int | None = None,
    sink_size: int | None = None,
) -> dict[str, Any]:
    """Verifies exact 0-bit logit identity across B0 (Teacher), B1 (Bounded), and B2 (NS4D) for T <= W."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    W = profile.safe_window if window_size is None else int(window_size)
    S = profile.safe_sink if sink_size is None else int(sink_size)
    t_short = min(int(input_ids_1.shape[1]), W)
    if profile.max_positions is not None:
        t_short = min(t_short, profile.max_positions)
    x = input_ids_1[:1, :t_short].to(device)
    b_mask = build_full_sequence_attention_mask(
        model.config, profile, seq_len=t_short, window_size=W, sink_size=S,
        batch_size=1, device=device, dtype=dtype,
    )

    runtime.set_enabled(False)
    z0 = model(input_ids=x, use_cache=False).logits
    z1 = model(input_ids=x, attention_mask=b_mask, use_cache=False).logits

    runtime.set_enabled(True)
    runtime.streaming_mode = False
    runtime.reset_state()
    z2 = model(input_ids=x, attention_mask=b_mask, use_cache=False).logits
    if runtime.engram is not None:
        z2 = runtime.apply_engram_chunk(x, z2)

    view_dt = torch.int16 if z0.dtype in (torch.bfloat16, torch.float16) else torch.int32
    diff_b1_b0 = int((z1.view(view_dt) != z0.view(view_dt)).sum().item())
    diff_b2_b1 = int((z2.view(view_dt) != z1.view(view_dt)).sum().item())
    max_abs = float((z2.float() - z0.float()).abs().max().item())
    return {
        "seq_len": t_short,
        "diff_bits_B1_vs_B0": diff_b1_b0,
        "diff_bits_B2_vs_B1": diff_b2_b1,
        "max_abs_B2_vs_B0": round(max_abs, 7),
        "bit_exact_pass": (diff_b2_b1 == 0 and max_abs == 0.0),
    }


@torch.inference_mode()
def evaluate_perplexity_and_kl(
    model: nn.Module,
    profile: ArchitectureProfile,
    eval_input_ids: torch.Tensor,
    runtime: O1MemoryRuntime | None = None,
    window_size: int | None = None,
    sink_size: int | None = None,
    late_start: int | None = None,
) -> dict[str, Any]:
    """Memory-safe exact full-vocab evaluation (handles V=262,144 Gemma-3/Qwen3.5 without OOM!).

    Evaluates B0 (Teacher), B1 (Bounded), B2_noesis (Sidecar), and B2_ns4d (Sidecar + Online Engram).
    Computes sequence-by-sequence in token chunks so peak VRAM stays tiny.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    W = profile.safe_window if window_size is None else int(window_size)
    S = profile.safe_sink if sink_size is None else int(sink_size)
    seq_len = int(eval_input_ids.shape[1])
    if profile.max_positions is not None and seq_len > profile.max_positions:
        seq_len = profile.max_positions
    x_all = eval_input_ids[:, :seq_len]
    t_ws = min(W + S, max(0, seq_len - 2))
    late_idx = t_ws if late_start is None else min(int(late_start), max(0, seq_len - 2))
    chunk_toks = 256 if profile.vocab_size >= 150_000 else 512

    final_norm = resolve_module(model, profile.final_norm_path)
    lm_head = resolve_module(model, profile.lm_head_path)
    decoder_ml = resolve_module(model, profile.decoder_path)
    tap_idx = profile.tap_layers[0] if profile.tap_layers else max(0, profile.num_layers - 1)
    inj_idx = profile.injection_layers[0] if profile.injection_layers else (profile.num_layers - 1)

    b_mask = build_full_sequence_attention_mask(
        model.config, profile, seq_len=seq_len, window_size=W, sink_size=S,
        batch_size=1, device=device, dtype=dtype,
    )

    has_sidecar = runtime is not None
    has_engram = bool(
        runtime is not None
        and runtime.engram is not None
        and getattr(getattr(runtime.engram, "cfg", None), "enabled", False)
    )
    has_dual = bool(runtime is not None and runtime.sidecar.cfg.dual_tap and tap_idx != inj_idx)

    # Accumulators
    modes = ["teacher", "bounded"]
    if has_sidecar:
        modes.append("sidecar")
    if has_engram:
        modes.append("ns4d")

    acc = {
        m: {"nll_all": 0.0, "tok_all": 0, "nll_late": 0.0, "tok_late": 0, "kl_all": 0.0, "kl_late": 0.0, "t1_all": 0, "t1_late": 0}
        for m in modes
    }

    if runtime is not None:
        runtime.set_enabled(False)

    cap: dict[str, torch.Tensor] = {}

    def _cap_fn(key: str):
        def _hk(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cap[key] = h.detach()
        return _hk

    for i in range(x_all.shape[0]):
        inp_cpu = x_all[i : i + 1]
        inp = inp_cpu.to(device)
        tgt = inp[0, 1:]

        # 1. Full Teacher hidden at injection layer
        h_fin = decoder_ml[inj_idx].register_forward_hook(_cap_fn("t_fin"))
        try:
            _ = model(input_ids=inp, use_cache=False)
        finally:
            h_fin.remove()
        u_t = cap.pop("t_fin")

        # 2. Bounded hidden at tap & injection layers
        hooks = [decoder_ml[inj_idx].register_forward_hook(_cap_fn("b_fin"))]
        if tap_idx != inj_idx:
            hooks.append(decoder_ml[tap_idx].register_forward_hook(_cap_fn("b_tap")))
        try:
            _ = model(input_ids=inp, attention_mask=b_mask, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        u_b = cap.pop("b_fin")
        u_mid = cap.pop("b_tap") if tap_idx != inj_idx else u_b

        # 3. Sidecar output hidden (exact full-sequence mode, 0-bit identical on t < W + S)
        u_s: torch.Tensor | None = None
        if has_sidecar and runtime is not None:
            if has_dual:
                out_s = runtime.sidecar.forward_sequence(u_b, u_b, token_ids=inp, write_tap_hidden=u_mid)
            else:
                out_s = runtime.sidecar.forward_sequence(u_mid, u_b, token_ids=inp)
            u_s = out_s["hidden"]

        # 4. Precompute causal evicted engram cache for this single sequence if enabled
        ec: dict[str, torch.Tensor] | None = None
        if has_engram and runtime is not None:
            cc_flag = bool(getattr(getattr(runtime.engram, "cfg", None), "causal_center", False))
            ec = precompute_engram_caches(
                inp_cpu, u_b.cpu(), u_mid.cpu() if has_dual else None,
                window_size=W, sink_size=S, device=device, max_seqs=1,
                causal_center=cc_flag,
            )[0]

        # 5. Chunked exact full-vocab logits & metrics
        T_eff = seq_len - 1
        for ts in range(0, T_eff, chunk_toks):
            te = min(T_eff, ts + chunk_toks)
            t_slice = tgt[ts:te]
            late_mask = torch.arange(ts, te, device=device) >= late_idx

            z0 = apply_native_logit_postproc(lm_head(final_norm(u_t[0, ts:te].to(dtype))), profile).float()
            lp0 = F.log_softmax(z0, dim=-1)
            p0 = lp0.exp()
            top0 = z0.argmax(dim=-1)

            z_map: dict[str, torch.Tensor] = {
                "teacher": z0,
                "bounded": apply_native_logit_postproc(lm_head(final_norm(u_b[0, ts:te].to(dtype))), profile).float(),
            }
            if u_s is not None:
                z_s = apply_native_logit_postproc(lm_head(final_norm(u_s[0, ts:te].to(dtype))), profile).float()
                z_map["sidecar"] = z_s
                if has_engram and runtime is not None and ec is not None:
                    if te > t_ws:
                        act_s = max(ts, t_ws)
                        off = act_s - ts
                        z_mod = runtime.engram.apply_to_logits(
                            z_s[off:],
                            suf_ids=ec["suf_ids"][act_s:te].to(device),
                            suf_ord=ec["suf_ord"][act_s:te].to(device),
                            suf_cnt=ec["suf_cnt"][act_s:te].to(device),
                            knn_last_sim=ec["kl_sim"][act_s:te].to(device),
                            knn_last_tok=ec["kl_tok"][act_s:te].to(device),
                            knn_mid_sim=ec["km_sim"][act_s:te].to(device) if "km_sim" in ec else None,
                            knn_mid_tok=ec["km_tok"][act_s:te].to(device) if "km_tok" in ec else None,
                        )
                        z_map["ns4d"] = torch.cat([z_s[:off], z_mod], dim=0)
                    else:
                        z_map["ns4d"] = z_s

            for m_name, zm in z_map.items():
                ce = F.cross_entropy(zm, t_slice, reduction="none")
                a = acc[m_name]
                a["nll_all"] += float(ce.sum().item())
                a["tok_all"] += int(ce.numel())
                if torch.any(late_mask):
                    a["nll_late"] += float(ce[late_mask].sum().item())
                    a["tok_late"] += int(late_mask.sum().item())
                if m_name != "teacher":
                    lpm = F.log_softmax(zm, dim=-1)
                    kl = (p0 * (lp0 - lpm)).sum(dim=-1)
                    eq = (zm.argmax(dim=-1) == top0)
                    a["kl_all"] += float(kl.sum().item())
                    a["t1_all"] += int(eq.sum().item())
                    if torch.any(late_mask):
                        a["kl_late"] += float(kl[late_mask].sum().item())
                        a["t1_late"] += int(eq[late_mask].sum().item())

        del u_t, u_b, u_mid, u_s, ec

    if runtime is not None:
        runtime.set_enabled(True)

    def _finish(m_name: str, t_ref: dict[str, float] | None, b_ref: dict[str, float] | None) -> dict[str, float]:
        a = acc[m_name]
        nll_a = a["nll_all"] / max(1, a["tok_all"])
        nll_l = a["nll_late"] / max(1, a["tok_late"]) if a["tok_late"] > 0 else nll_a
        ppl_a = math.exp(min(nll_a, 20.0))
        ppl_l = math.exp(min(nll_l, 20.0))
        res: dict[str, float] = {
            "ppl_all": round(ppl_a, 4),
            "nll_all": round(nll_a, 5),
            "ppl_late": round(ppl_l, 4),
            "nll_late": round(nll_l, 5),
        }
        if t_ref is not None:
            res["rel_ppl_all"] = round((ppl_a - t_ref["ppl_all"]) / max(1e-9, t_ref["ppl_all"]), 5)
            res["rel_ppl_late"] = round((ppl_l - t_ref["ppl_late"]) / max(1e-9, t_ref["ppl_late"]), 5)
            res["rel_ppl_all_pct"] = round(100.0 * res["rel_ppl_all"], 3)
            res["rel_ppl_late_pct"] = round(100.0 * res["rel_ppl_late"], 3)
            res["mean_full_vocab_kl"] = round(a["kl_all"] / max(1, a["tok_all"]), 5)
            res["mean_full_vocab_kl_late"] = round(a["kl_late"] / max(1, a["tok_late"]), 5) if a["tok_late"] > 0 else 0.0
            res["top1_agreement"] = round(a["t1_all"] / max(1, a["tok_all"]), 5)
            res["top1_agreement_late"] = round(a["t1_late"] / max(1, a["tok_late"]), 5) if a["tok_late"] > 0 else 0.0
        if t_ref is not None and b_ref is not None:
            gap = max(b_ref["nll_late"] - t_ref["nll_late"], 1e-12)
            res["nll_recovery_late_pct"] = round(100.0 * (b_ref["nll_late"] - nll_l) / gap, 2)
        return res

    t_res = _finish("teacher", None, None)
    b_res = _finish("bounded", t_res, None)
    out_dict: dict[str, Any] = {
        "seq_len": seq_len,
        "n_seqs": int(x_all.shape[0]),
        "window": W,
        "sink": S,
        "late_start": late_idx,
        "teacher": t_res,
        "bounded": b_res,
    }
    if "sidecar" in acc:
        out_dict["sidecar"] = _finish("sidecar", t_res, b_res)
    if "ns4d" in acc:
        final_res = _finish("ns4d", t_res, b_res)
        out_dict["noesis_halo"] = final_res
        out_dict["ns4d"] = dict(final_res)
    elif "sidecar" in out_dict:
        out_dict["noesis_halo"] = dict(out_dict["sidecar"])
        out_dict["ns4d"] = dict(out_dict["sidecar"])
    return out_dict
