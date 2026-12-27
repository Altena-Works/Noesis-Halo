"""Decontaminated Self-Supervised Trainer for Noesis-Halo `NeuralTopicGistEncoder`.

Strict Anti-Benchmaxing Discipline:
  - Uses ONLY general unlabeled prose (`Salesforce/wikitext`, `wikitext-2-raw-v1`: `train` for fitting,
    `validation` for spectral whitening hyperparameter selection & early stopping).
  - ZERO dialogue/QA/benchmark data (no LongMemEval, no LoCoMo, no S-NIAH templates).
  - 0-bit untouched frozen backbone: only trains the ~0.6M-param `NeuralTopicGistEncoder` projector.
  - Supports both standard HuggingFace causal LMs and 30B quantized Out-of-Core runtimes.
"""
from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from o1_engram_retrofit.cache.episode_gist import (
    GIST_TENSOR_PREFIX,
    NeuralTopicGistEncoder,
    TopicGistConfig,
)
from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile


@dataclass(frozen=True)
class TopicGistTrainConfig:
    d_gist: int = 256
    d_mid: int = 64
    n_train_seqs: int = 96
    n_val_seqs: int = 24
    seq_len: int = 1024
    seg_len: int = 128
    steps: int = 120
    batch_size: int = 128
    lr: float = 1.0e-3
    weight_decay: float = 0.15
    seed: int = 42
    save_dtype: str = "float32"  # "float32" (~2.2 MiB, C++ bit-near-exact) | "float16" (~1.1 MiB)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_wikitext_sequences(tokenizer: Any, split: str, seq_len: int, n_seqs: int) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x for x in ds["text"] if x.strip())
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    stride = seq_len - 1
    need = n_seqs * stride + 2048
    ids: list[int] = []
    step = 200_000
    pos = 0
    while len(ids) < need and pos < len(text):
        ids.extend(tokenizer.encode(text[pos : pos + step], add_special_tokens=False))
        pos += step
    seqs = []
    for i in range(n_seqs):
        seg = ids[i * stride : (i + 1) * stride]
        if len(seg) < stride:
            break
        seqs.append([bos] + seg if bos is not None else seg + [ids[0]])
    if not seqs:
        raise ValueError(f"Could not build WikiText-2 sequences of len={seq_len} from split={split}")
    return torch.tensor(seqs, dtype=torch.long)


def _slice_causal_centered_pairs(
    h_seq: torch.Tensor,  # [T, D] fp32 CPU
    seg_len: int = 128,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Extracts causal running-mean-centered same-segment (head, tail) pairs (matches TBCR runtime exactly)."""
    csum = torch.cumsum(h_seq.double(), dim=0)
    cnts = torch.arange(1, h_seq.shape[0] + 1, dtype=torch.float64).unsqueeze(1)
    h_cen = (h_seq.double() - csum / cnts).float()

    half = seg_len // 2
    pairs_a: list[torch.Tensor] = []
    pairs_b: list[torch.Tensor] = []
    for st in range(64, h_seq.shape[0] - seg_len + 1, seg_len):
        pairs_a.append(h_cen[st : st + half].mean(dim=0))
        pairs_b.append(h_cen[st + half : st + seg_len].mean(dim=0))
        pairs_a.append(h_cen[st : st + 32].mean(dim=0))
        pairs_b.append(h_cen[st + seg_len - 32 : st + seg_len].mean(dim=0))
    return pairs_a, pairs_b


@torch.inference_mode()
def extract_wikitext_episode_pairs(
    model: torch.nn.Module,
    tokenizer: Any,
    profile: ArchitectureProfile,
    split: str,
    *,
    n_seqs: int = 96,
    seq_len: int = 1024,
    seg_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts causal-centered 70%-depth `(head_h, tail_h)` episode pairs strictly from WikiText-2."""
    from o1_engram_retrofit.hybrid_ooc import model_compute_device
    device = model_compute_device(model)
    eff_len = min(int(seq_len), int(profile.max_positions)) if profile.max_positions else int(seq_len)
    if eff_len < seg_len + 64:
        eff_len = seg_len + 64
    seqs = _load_wikitext_sequences(tokenizer, split, seq_len=eff_len, n_seqs=n_seqs)
    decoder_ml = resolve_module(model, profile.decoder_path)
    sem_idx = min(len(decoder_ml) - 1, max(0, int(round(0.70 * (len(decoder_ml) - 1)))))
    captured: list[torch.Tensor] = []

    def _hk(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0].detach().to(device="cpu", dtype=torch.float32))

    handle = decoder_ml[sem_idx].register_forward_hook(_hk)
    pairs_a: list[torch.Tensor] = []
    pairs_b: list[torch.Tensor] = []
    try:
        for i in range(seqs.shape[0]):
            captured.clear()
            inp = seqs[i : i + 1].to(device)
            _ = model(input_ids=inp, use_cache=False)
            pa, pb = _slice_causal_centered_pairs(captured[0], seg_len=seg_len)
            pairs_a.extend(pa)
            pairs_b.extend(pb)
    finally:
        handle.remove()

    return torch.stack(pairs_a, dim=0), torch.stack(pairs_b, dim=0)


@torch.inference_mode()
def extract_wikitext_episode_pairs_ooc(
    ooc_runtime: Any,
    split: str,
    *,
    n_seqs: int = 32,
    seq_len: int = 1024,
    seg_len: int = 128,
    sem_layer_idx: int = 35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast early-exit 70%-depth hidden extraction for 30B Quantized OOC (stops right after `sem_layer_idx`)."""
    seqs = _load_wikitext_sequences(ooc_runtime.tokenizer, split, seq_len=seq_len, n_seqs=n_seqs)
    pairs_a: list[torch.Tensor] = []
    pairs_b: list[torch.Tensor] = []
    for i in range(seqs.shape[0]):
        h_sem = ooc_runtime.extract_semantic_hidden(seqs[i : i + 1], sem_layer_idx=sem_layer_idx)
        pa, pb = _slice_causal_centered_pairs(h_sem[0].cpu().float(), seg_len=seg_len)
        pairs_a.extend(pa)
        pairs_b.extend(pb)
    return torch.stack(pairs_a, dim=0), torch.stack(pairs_b, dim=0)


def _fit_encoder_from_pairs(
    tr_a: torch.Tensor,
    tr_b: torch.Tensor,
    va_a: torch.Tensor,
    va_b: torch.Tensor,
    *,
    cfg: TopicGistTrainConfig,
    device: torch.device | str,
    out_safetensors: str | Path | None = None,
    prefix: str = GIST_TENSOR_PREFIX,
) -> tuple[NeuralTopicGistEncoder, dict[str, Any]]:
    t0 = time.perf_counter()
    hidden_size = int(tr_a.shape[1])
    eff_d_gist = min(int(cfg.d_gist), hidden_size)
    eff_d_mid = min(int(cfg.d_mid), eff_d_gist)

    # Raw cosine baseline on unseen WikiText-2 validation
    raw_va_a = F.normalize(va_a, dim=-1)
    raw_va_b = F.normalize(va_b, dim=-1)
    raw_sim = raw_va_a @ raw_va_b.T
    n_va = va_a.shape[0]
    k5 = min(5, n_va)
    ar_cpu = torch.arange(n_va)
    raw_top1 = float((raw_sim.argmax(dim=-1) == ar_cpu).float().mean().item())
    raw_top5 = float((raw_sim.topk(k5, dim=-1).indices == ar_cpu.unsqueeze(1)).any(dim=-1).float().mean().item())

    dev = torch.device(device)
    g_cfg = TopicGistConfig(hidden_size=hidden_size, d_gist=eff_d_gist, d_mid=eff_d_mid)
    enc = NeuralTopicGistEncoder(g_cfg).to(dev)
    tr_all = torch.cat([tr_a, tr_b], dim=0)
    va_a_g = va_a.to(dev)
    va_b_g = va_b.to(dev)
    ar_dev = torch.arange(n_va, device=dev)

    @torch.inference_mode()
    def _eval_val() -> tuple[float, float]:
        gva = enc(va_a_g)
        gvb = enc(va_b_g)
        nsim = gva @ gvb.T
        t1 = float((nsim.argmax(dim=-1) == ar_dev).float().mean().item())
        t5 = float((nsim.topk(k5, dim=-1).indices == ar_dev.unsqueeze(1)).any(dim=-1).float().mean().item())
        return t1, t5

    # Step 1: Closed-form spectral whitening (fit on WikiText-2 train, select strictly on WikiText-2 val)
    best_wh = (-1.0, -1.0, 0.35, 0)
    for drop_k in (0, 2, 4, 8):
        if drop_k + eff_d_gist > hidden_size:
            continue
        for alpha in (0.25, 0.40, 0.55):
            enc.fit_spectral_whitening(tr_all, alpha=alpha, drop_top_k=drop_k, ridge=1e-3)
            t1, t5 = _eval_val()
            if (t1, t5) > (best_wh[0], best_wh[1]):
                best_wh = (t1, t5, alpha, drop_k)
    enc.fit_spectral_whitening(tr_all, alpha=best_wh[2], drop_top_k=best_wh[3], ridge=1e-3)
    wh_top1, wh_top5 = _eval_val()

    # Step 2: Regularized low-rank residual adapter (frozen whitening base; keep ONLY if beats WikiText-2 val!)
    best_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    best_t1, best_t5 = wh_top1, wh_top5
    if cfg.steps > 0:
        enc.whiten_proj.weight.requires_grad_(False)
        opt = torch.optim.AdamW(
            [p for p in enc.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.steps))
        tr_a_g = tr_a.to(dev)
        tr_b_g = tr_b.to(dev)
        n_tr = tr_a_g.shape[0]
        rng = torch.Generator(device=dev)
        rng.manual_seed(cfg.seed)

        enc.train()
        for step in range(cfg.steps):
            bs = min(cfg.batch_size, n_tr)
            idx = torch.randint(0, n_tr, (bs,), generator=rng, device=dev)
            ga = enc(tr_a_g[idx])
            gb = enc(tr_b_g[idx])
            scale = enc.logit_scale.exp().clamp(max=30.0)
            logits = scale * (ga @ gb.T)
            labels = torch.arange(bs, device=dev)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 30 == 0 or (step + 1) == cfg.steps:
                enc.eval()
                t1, t5 = _eval_val()
                if (t1, t5) > (best_t1, best_t5):
                    best_t1, best_t5 = t1, t5
                    best_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
                enc.train()
        del tr_a_g, tr_b_g

    enc.load_state_dict(best_state, strict=True)
    enc.eval()
    n_top1, n_top5 = _eval_val()
    enc_cpu = enc.to("cpu").eval()

    save_dtype = getattr(torch, cfg.save_dtype) if cfg.save_dtype else torch.float32
    saved_path: str | None = None
    size_mb: float | None = None
    if out_safetensors is not None:
        out_p = enc_cpu.save_safetensors(out_safetensors, prefix=prefix, dtype=save_dtype)
        saved_path = str(out_p)
        size_mb = round(out_p.stat().st_size / (1024.0 ** 2), 3)

    n_params = sum(p.numel() for p in enc_cpu.parameters())
    meta: dict[str, Any] = {
        "train_corpus": "wikitext-2-raw-v1:train (ZERO LongMemEval/LoCoMo data)",
        "config": g_cfg.to_dict(),
        "train_config": cfg.to_dict(),
        "n_train_pairs": int(tr_a.shape[0]),
        "n_val_pairs": int(va_a.shape[0]),
        "whiten_alpha": best_wh[2],
        "whiten_drop_top_k": best_wh[3],
        "params": n_params,
        "safetensors_mib": size_mb,
        "val_raw_top1": round(raw_top1, 4),
        "val_raw_top5": round(raw_top5, 4),
        "val_whiten_top1": round(wh_top1, 4),
        "val_whiten_top5": round(wh_top5, 4),
        "val_neural_top1": round(n_top1, 4),
        "val_neural_top5": round(n_top5, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "path": saved_path,
    }
    del va_a_g, va_b_g
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return enc_cpu, meta


def train_neural_topic_gist(
    model: torch.nn.Module,
    tokenizer: Any,
    profile: ArchitectureProfile,
    *,
    cfg: TopicGistTrainConfig | None = None,
    out_safetensors: str | Path | None = None,
    prefix: str = GIST_TENSOR_PREFIX,
    openfrontier_non_claude_jsonl: str | Path | None = None,
) -> tuple[NeuralTopicGistEncoder, dict[str, Any]]:
    """Trains a decontaminated isotropic `NeuralTopicGistEncoder` from any frozen HF causal LM.

    Uses WikiText-2 train/val, optionally mixed with pre-decontaminated non-Claude OpenFrontier-10K
    (pure isotropic spectral whitening `V2_Wiki+OF_Iso`; J-Lens disabled per locked-test falsification).
    """
    t_cfg = cfg or TopicGistTrainConfig()
    from o1_engram_retrofit.hybrid_ooc import model_compute_device
    device = model_compute_device(model)
    tr_a, tr_b = extract_wikitext_episode_pairs(
        model, tokenizer, profile, "train",
        n_seqs=t_cfg.n_train_seqs, seq_len=t_cfg.seq_len, seg_len=t_cfg.seg_len,
    )
    va_a, va_b = extract_wikitext_episode_pairs(
        model, tokenizer, profile, "validation",
        n_seqs=t_cfg.n_val_seqs, seq_len=t_cfg.seq_len, seg_len=t_cfg.seg_len,
    )
    of_path = Path(openfrontier_non_claude_jsonl) if openfrontier_non_claude_jsonl else None
    if of_path is not None and of_path.is_file():
        eff_len = min(int(t_cfg.seq_len), int(profile.max_positions)) if profile.max_positions else int(t_cfg.seq_len)
        o_tr_seq, o_va_seq = _load_openfrontier_non_claude_sequences(
            tokenizer, of_path, seq_len=eff_len, n_train=t_cfg.n_train_seqs, n_val=t_cfg.n_val_seqs
        )
        decoder_ml = resolve_module(model, profile.decoder_path)
        sem_idx = min(len(decoder_ml) - 1, max(0, int(round(0.70 * (len(decoder_ml) - 1)))))
        captured: list[torch.Tensor] = []

        def _hk_of(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h[0].detach().to(device="cpu", dtype=torch.float32))

        handle = decoder_ml[sem_idx].register_forward_hook(_hk_of)
        try:
            def _extract_of(seqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                pa_l, pb_l = [], []
                with torch.inference_mode():
                    for i in range(seqs.shape[0]):
                        captured.clear()
                        _ = model(input_ids=seqs[i : i + 1].to(device), use_cache=False)
                        pa, pb = _slice_causal_centered_pairs(captured[0], seg_len=t_cfg.seg_len)
                        pa_l.extend(pa)
                        pb_l.extend(pb)
                return torch.stack(pa_l, dim=0), torch.stack(pb_l, dim=0)

            o_tr_a, o_tr_b = _extract_of(o_tr_seq)
            o_va_a, o_va_b = _extract_of(o_va_seq)
        finally:
            handle.remove()
        tr_a = torch.cat([tr_a, o_tr_a], dim=0)
        tr_b = torch.cat([tr_b, o_tr_b], dim=0)
        va_a = torch.cat([va_a, o_va_a], dim=0)
        va_b = torch.cat([va_b, o_va_b], dim=0)
        enc_cpu, meta = _fit_encoder_from_pairs(
            tr_a, tr_b, va_a, va_b, cfg=t_cfg, device=device, out_safetensors=out_safetensors, prefix=prefix
        )
        meta["train_corpus"] = f"wikitext-2-raw-v1:train + {of_path.name} (13-gram decontaminated, isotropic V2)"
        return enc_cpu, meta

    return _fit_encoder_from_pairs(
        tr_a, tr_b, va_a, va_b, cfg=t_cfg, device=device, out_safetensors=out_safetensors, prefix=prefix
    )


def _load_openfrontier_non_claude_sequences(
    tokenizer: Any,
    jsonl_path: str | Path,
    *,
    seq_len: int = 1024,
    n_train: int = 32,
    n_val: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loads strictly non-Anthropic/non-Claude rows from OpenFrontier-10K (MITNC-1.0 clean)."""
    import json

    preferred = (
        "long_context",
        "omniscience_cal",
        "low_refusal_aligned",
        "calibration_style",
        "ai_ml_research",
        "ai_research",
        "engineering_swe",
    )
    rows = [json.loads(line) for line in Path(jsonl_path).open("r", encoding="utf-8")]
    for r in rows:
        m = str(r.get("model", "")).lower()
        if "anthropic" in m or "claude" in m:
            raise ValueError(f"MITNC-1.0 violation: found Anthropic/Claude row in {jsonl_path}: {m}")

    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in preferred}
    other: list[dict[str, Any]] = []
    for r in rows:
        d = str(r.get("domain", ""))
        if d in by_dom:
            by_dom[d].append(r)
        else:
            other.append(r)

    ordered: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_dom.values()), default=0)
    for i in range(max_len):
        for d in preferred:
            if i < len(by_dom[d]):
                ordered.append(by_dom[d][i])
    ordered.extend(other)

    val_rows = [r for i, r in enumerate(ordered) if i % 4 == 0]
    tr_rows = [r for i, r in enumerate(ordered) if i % 4 != 0]
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    def _pack(rlist: list[dict[str, Any]], target_n: int) -> torch.Tensor:
        seqs: list[list[int]] = []
        buf: list[int] = []
        stride = seq_len - 1
        for r in rlist:
            txt = f"User: {r['prompt']}\n\nAssistant:\n{r['solution']}\n\n"
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            while len(buf) >= stride and len(seqs) < target_n:
                seg = buf[:stride]
                buf = buf[stride:]
                seqs.append(([bos] + seg) if bos is not None else (seg + [seg[0]]))
            if len(seqs) >= target_n:
                break
        if not seqs:
            raise ValueError(f"Could not pack OpenFrontier sequences from {jsonl_path}")
        return torch.tensor(seqs, dtype=torch.long)

    return _pack(tr_rows, n_train), _pack(val_rows, n_val)


def _compute_affine_jlens_metric(h_mid: torch.Tensor, h_last: torch.Tensor, ridge: float = 1.0) -> torch.Tensor:
    """OOC-compatible Affine Jacobian Lens readout metric `M_J = J_hat^T J_hat` (zero autograd)."""
    xm = h_mid.double() - h_mid.double().mean(dim=0, keepdim=True)
    xl = h_last.double() - h_last.double().mean(dim=0, keepdim=True)
    n = float(max(1, xm.shape[0]))
    s_mm = (xm.T @ xm) / n
    s_lm = (xl.T @ xm) / n
    d = s_mm.shape[0]
    reg = max(1e-4, float(ridge) * (float(torch.trace(s_mm).item()) / float(d)))
    j_t = torch.linalg.solve(s_mm + reg * torch.eye(d, dtype=torch.float64), s_lm.T)
    m_j = j_t @ j_t.T
    m_j = m_j * (float(d) / max(1e-8, float(torch.trace(m_j).item())))
    return m_j.float()


def train_neural_topic_gist_ooc(
    ooc_runtime: Any,
    *,
    cfg: TopicGistTrainConfig | None = None,
    out_safetensors: str | Path | None = None,
    prefix: str = GIST_TENSOR_PREFIX,
    sem_layer_idx: int = 35,
    openfrontier_non_claude_jsonl: str | Path | None = None,
    use_jlens: bool = False,
) -> tuple[NeuralTopicGistEncoder, dict[str, Any]]:
    """Trains a decontaminated isotropic `NeuralTopicGistEncoder` on a 30B Quantized OOC runtime (WikiText-2 + optional decontaminated non-Claude OpenFrontier-10K; J-Lens disabled by default per locked-test falsification)."""
    t0 = time.perf_counter()
    t_cfg = cfg or TopicGistTrainConfig(n_train_seqs=32, n_val_seqs=8, seq_len=1024, seg_len=128)
    of_path = Path(openfrontier_non_claude_jsonl) if openfrontier_non_claude_jsonl else None
    use_of = of_path is not None and of_path.is_file()

    w_tr_seq = _load_wikitext_sequences(ooc_runtime.tokenizer, "train", seq_len=t_cfg.seq_len, n_seqs=t_cfg.n_train_seqs)
    w_va_seq = _load_wikitext_sequences(ooc_runtime.tokenizer, "validation", seq_len=t_cfg.seq_len, n_seqs=t_cfg.n_val_seqs)

    def _extract_seqs(seqs: torch.Tensor, n_affine: int = 0) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        pa_all: list[torch.Tensor] = []
        pb_all: list[torch.Tensor] = []
        am_list: list[torch.Tensor] = []
        al_list: list[torch.Tensor] = []
        for i in range(seqs.shape[0]):
            if i < n_affine:
                h_s, h_f = ooc_runtime.extract_semantic_hidden(seqs[i : i + 1], sem_layer_idx=sem_layer_idx, return_final=True)
                hs_cpu = h_s[0].cpu().float()
                hf_cpu = h_f[0].cpu().float()
                am_list.append(hs_cpu[32::8])
                al_list.append(hf_cpu[32::8])
            else:
                hs_cpu = ooc_runtime.extract_semantic_hidden(seqs[i : i + 1], sem_layer_idx=sem_layer_idx)[0].cpu().float()
            pa, pb = _slice_causal_centered_pairs(hs_cpu, seg_len=t_cfg.seg_len)
            pa_all.extend(pa)
            pb_all.extend(pb)
        return torch.stack(pa_all, dim=0), torch.stack(pb_all, dim=0), am_list, al_list

    n_aff = 6 if use_jlens else 0
    tr_a, tr_b, am_w, al_w = _extract_seqs(w_tr_seq, n_affine=n_aff)
    va_a, va_b, _, _ = _extract_seqs(w_va_seq, n_affine=0)
    am_all = list(am_w)
    al_all = list(al_w)

    va_of_a: torch.Tensor | None = None
    va_of_b: torch.Tensor | None = None
    if use_of and of_path is not None:
        o_tr_seq, o_va_seq = _load_openfrontier_non_claude_sequences(
            ooc_runtime.tokenizer, of_path, seq_len=t_cfg.seq_len, n_train=t_cfg.n_train_seqs, n_val=t_cfg.n_val_seqs
        )
        o_tr_a, o_tr_b, am_o, al_o = _extract_seqs(o_tr_seq, n_affine=n_aff)
        va_of_a, va_of_b, _, _ = _extract_seqs(o_va_seq, n_affine=0)
        tr_a = torch.cat([tr_a, o_tr_a], dim=0)
        tr_b = torch.cat([tr_b, o_tr_b], dim=0)
        am_all.extend(am_o)
        al_all.extend(al_o)

    if not use_of and not use_jlens:
        return _fit_encoder_from_pairs(
            tr_a, tr_b, va_a, va_b, cfg=t_cfg, device=ooc_runtime.device, out_safetensors=out_safetensors, prefix=prefix
        )

    # Joint-validation whitening with optional OOC Affine J-Lens metric (beta=0.0 always in grid -> guaranteed >= iso!)
    dev = torch.device(ooc_runtime.device)
    D = int(tr_a.shape[1])
    d_g = min(int(t_cfg.d_gist), D)
    d_m = min(int(t_cfg.d_mid), d_g)
    g_cfg = TopicGistConfig(hidden_size=D, d_gist=d_g, d_mid=d_m)
    enc = NeuralTopicGistEncoder(g_cfg).to(dev)

    tr_all = torch.cat([tr_a, tr_b], dim=0).float()
    mu = tr_all.mean(dim=0)
    xc = tr_all - mu.unsqueeze(0)
    cov = ((xc.T @ xc) / float(max(1, xc.shape[0]))).cpu()

    j_evals, j_evecs = (None, None)
    if use_jlens and am_all:
        m_j = _compute_affine_jlens_metric(torch.cat(am_all, dim=0), torch.cat(al_all, dim=0), ridge=1.0)
        je, jv = torch.linalg.eigh(0.5 * (m_j.double() + m_j.double().T))
        j_evals = je.clamp(min=1e-4)
        j_evecs = jv

    def _raw_r(ea: torch.Tensor, eb: torch.Tensor) -> tuple[float, float]:
        sim = F.normalize(ea, dim=-1) @ F.normalize(eb, dim=-1).T
        ar = torch.arange(len(ea))
        return (
            float((sim.argmax(-1) == ar).float().mean().item()),
            float((sim.topk(min(5, len(ea)), -1).indices == ar.unsqueeze(1)).any(-1).float().mean().item()),
        )

    raw_w1, raw_w5 = _raw_r(va_a, va_b)
    raw_o1, raw_o5 = _raw_r(va_of_a, va_of_b) if (va_of_a is not None and va_of_b is not None) else (raw_w1, raw_w5)

    va_ag, va_bg = va_a.to(dev), va_b.to(dev)
    vo_ag = va_of_a.to(dev) if va_of_a is not None else None
    vo_bg = va_of_b.to(dev) if va_of_b is not None else None

    @torch.inference_mode()
    def _eval_pair(ea: torch.Tensor, eb: torch.Tensor) -> tuple[float, float]:
        ga, gb = enc(ea), enc(eb)
        sim = ga @ gb.T
        n = ea.shape[0]
        ar = torch.arange(n, device=dev)
        return (
            float((sim.argmax(-1) == ar).float().mean().item()),
            float((sim.topk(min(5, n), -1).indices == ar.unsqueeze(1)).any(-1).float().mean().item()),
        )

    def _joint_eval() -> tuple[float, float, float, float]:
        w1, w5 = _eval_pair(va_ag, va_bg)
        if vo_ag is not None and vo_bg is not None:
            o1, o5 = _eval_pair(vo_ag, vo_bg)
        else:
            o1, o5 = w1, w5
        return w1, w5, o1, o5

    # Cache eigendecomposition per beta (9x fewer 6656x6656 eigh calls; mathematically identical)
    _beta_cache: dict[float, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}

    def _get_eigh(beta: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if beta not in _beta_cache:
            if j_evals is not None and beta > 0.0:
                m_half = (j_evecs * j_evals.pow(0.5 * beta).unsqueeze(0)) @ j_evecs.T
                cov_j = m_half @ cov.double() @ m_half
                evals, evecs = torch.linalg.eigh(0.5 * (cov_j + cov_j.T))
                _beta_cache[beta] = (evals.flip(0), evecs.flip(1), m_half)
            else:
                evals, evecs = torch.linalg.eigh(cov.double())
                _beta_cache[beta] = (evals.flip(0), evecs.flip(1), None)
        return _beta_cache[beta]

    def _fit_wh(alpha: float, drop_k: int, beta: float) -> None:
        enc.mu_bg.copy_(mu.to(dev))
        evals, evecs, m_half = _get_eigh(beta)
        k0 = max(0, min(drop_k, D - d_g))
        basis = (evecs[:, k0 : k0 + d_g] * evals[k0 : k0 + d_g].clamp(min=1e-3).pow(-alpha).unsqueeze(0)).T
        W = (basis @ m_half if m_half is not None else basis).float().contiguous()
        with torch.no_grad():
            enc.whiten_proj.weight.copy_(W.to(dev))
            torch.nn.init.zeros_(enc.res_b.weight)

    betas = (0.0, 0.25, 0.50, 0.75) if j_evals is not None else (0.0,)
    best_wh = (-1.0, -1.0, 0.40, 2, 0.0)
    for beta in betas:
        for drop_k in (0, 2, 4):
            for alpha in (0.25, 0.40, 0.55):
                _fit_wh(alpha, drop_k, beta)
                w1, w5, o1, o5 = _joint_eval()
                sc1, sc5 = 0.5 * (w1 + o1), 0.5 * (w5 + o5)
                if (sc1, sc5) > (best_wh[0], best_wh[1]):
                    best_wh = (sc1, sc5, alpha, drop_k, beta)

    _fit_wh(best_wh[2], best_wh[3], best_wh[4])
    wh_w1, wh_w5, wh_o1, wh_o5 = _joint_eval()
    best_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    best_jt = (0.5 * (wh_w1 + wh_o1), 0.5 * (wh_w5 + wh_o5))

    if t_cfg.steps > 0:
        enc.whiten_proj.weight.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in enc.parameters() if p.requires_grad], lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, t_cfg.steps))
        tr_ag, tr_bg = tr_a.to(dev), tr_b.to(dev)
        n_tr = tr_ag.shape[0]
        rng = torch.Generator(device=dev)
        rng.manual_seed(t_cfg.seed)
        enc.train()
        for step in range(t_cfg.steps):
            bs = min(t_cfg.batch_size, n_tr)
            idx = torch.randint(0, n_tr, (bs,), generator=rng, device=dev)
            ga, gb = enc(tr_ag[idx]), enc(tr_bg[idx])
            logits = enc.logit_scale.exp().clamp(max=30.0) * (ga @ gb.T)
            labels = torch.arange(bs, device=dev)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 30 == 0 or (step + 1) == t_cfg.steps:
                enc.eval()
                w1, w5, o1, o5 = _joint_eval()
                jt = (0.5 * (w1 + o1), 0.5 * (w5 + o5))
                if jt > best_jt:
                    best_jt = jt
                    best_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
                enc.train()
        del tr_ag, tr_bg

    enc.load_state_dict(best_state, strict=True)
    enc.eval()
    fn_w1, fn_w5, fn_o1, fn_o5 = _joint_eval()
    enc_cpu = enc.to("cpu").eval()

    save_dtype = getattr(torch, t_cfg.save_dtype) if t_cfg.save_dtype else torch.float32
    saved_path: str | None = None
    size_mb: float | None = None
    if out_safetensors is not None:
        out_p = enc_cpu.save_safetensors(out_safetensors, prefix=prefix, dtype=save_dtype)
        saved_path = str(out_p)
        size_mb = round(out_p.stat().st_size / (1024.0 ** 2), 3)

    meta: dict[str, Any] = {
        "train_corpus": (
            "wikitext-2-raw-v1:train + OpenFrontier-10K(non-Claude gemini-4-neon ONLY, MITNC-1.0 clean)"
            if use_of else "wikitext-2-raw-v1:train"
        ),
        "jlens_affine_enabled": bool(use_jlens and j_evals is not None),
        "jlens_beta_selected": best_wh[4],
        "config": g_cfg.to_dict(),
        "train_config": t_cfg.to_dict(),
        "n_train_pairs": int(tr_a.shape[0]),
        "n_val_wiki_pairs": int(va_a.shape[0]),
        "n_val_of_pairs": int(va_of_a.shape[0]) if va_of_a is not None else 0,
        "whiten_alpha": best_wh[2],
        "whiten_drop_top_k": best_wh[3],
        "params": sum(p.numel() for p in enc_cpu.parameters()),
        "safetensors_mib": size_mb,
        "val_raw_wiki_top1": round(raw_w1, 4),
        "val_raw_wiki_top5": round(raw_w5, 4),
        "val_raw_of_top1": round(raw_o1, 4),
        "val_raw_of_top5": round(raw_o5, 4),
        "val_neural_wiki_top1": round(fn_w1, 4),
        "val_neural_wiki_top5": round(fn_w5, 4),
        "val_neural_of_top1": round(fn_o1, 4),
        "val_neural_of_top5": round(fn_o5, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "path": saved_path,
    }
    del va_ag, va_bg, vo_ag, vo_bg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return enc_cpu, meta
