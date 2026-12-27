"""Model-name-agnostic topology discovery for arbitrary HuggingFace CausalLM / VLM text backbones."""
from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any

import torch
import torch.nn as nn
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from o1_engram_retrofit.profile import ArchitectureProfile, LayerProfile


def resolve_module(root: nn.Module, path: str) -> nn.Module:
    if not path:
        return root
    cur: nn.Module = root
    for part in path.split("."):
        if part.isdigit():
            cur = cur[int(part)]  # type: ignore[index]
        else:
            cur = getattr(cur, part)
    return cur


def _hash_config(config: Any) -> str:
    try:
        d = config.to_dict()
    except Exception:
        d = {k: repr(v) for k, v in vars(config).items() if not k.startswith("_")}
    blob = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _hash_tokenizer(tokenizer: Any | None) -> str:
    if tokenizer is None:
        return "none"
    h = hashlib.sha256()
    try:
        vocab = tokenizer.get_vocab()
        for tok, idx in sorted(vocab.items(), key=lambda kv: kv[1]):
            h.update(f"{idx}:{tok}\n".encode("utf-8", errors="replace"))
    except Exception:
        h.update(repr(tokenizer).encode("utf-8", errors="replace"))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "vocab_size"):
        h.update(f"{attr}={getattr(tokenizer, attr, None)};".encode("utf-8"))
    return h.hexdigest()[:16]


def _get_text_config(config: Any) -> Any:
    if hasattr(config, "get_text_config"):
        try:
            return config.get_text_config(decoder=True)
        except TypeError:
            return config.get_text_config()
    if hasattr(config, "text_config") and config.text_config is not None:
        return config.text_config
    return config


def _is_norm_module(mod: nn.Module) -> bool:
    cls_name = type(mod).__name__.lower()
    if any(k in cls_name for k in ("norm", "rmsnorm", "layernorm")):
        return True
    return isinstance(mod, (nn.LayerNorm,))


def _find_module_path(root: nn.Module, target: nn.Module | None) -> str:
    if target is None:
        return ""
    for name, mod in root.named_modules():
        if mod is target:
            return name
    return ""


def _score_decoder_modulelist(
    name: str,
    ml: nn.ModuleList,
    expected_layers: int | None,
    hidden_size: int | None,
) -> float:
    if len(ml) == 0:
        return -1e9
    lname = name.lower()
    # Explicitly exclude vision / audio / expert ModuleLists
    if any(bad in lname for bad in ("vision", "visual", "audio", "speech", "expert", "connector", "projector")):
        return -1e6

    score = 0.0
    if expected_layers is not None and len(ml) == expected_layers:
        score += 100.0
    elif expected_layers is not None:
        score -= abs(len(ml) - expected_layers) * 5.0

    elem0 = ml[0]
    elem_cls = type(elem0).__name__.lower()
    if any(k in elem_cls for k in ("decoder", "block", "layer")):
        score += 20.0
    if any(k in elem_cls for k in ("vision", "encoder", "expert")):
        score -= 80.0

    # Check if child has attention / mixer / mlp structure matching hidden_size
    sub_names = [n for n, _ in elem0.named_children()]
    has_mixer = any(
        any(k in sn.lower() for k in ("attn", "mamba", "linear_attn", "ssm", "mixer", "conv"))
        for sn in sub_names
    )
    has_mlp = any(any(k in sn.lower() for k in ("mlp", "ffn", "feed_forward", "moe")) for sn in sub_names)
    if has_mixer:
        score += 25.0
    if has_mlp:
        score += 15.0

    if hidden_size is not None:
        for p in elem0.parameters(recurse=True):
            if hidden_size in p.shape:
                score += 10.0
                break

    if any(k in lname for k in ("language_model", "decoder", "transformer.h", "model.layers")):
        score += 5.0
    return score


def _discover_decoder_list(
    model: nn.Module,
    text_cfg: Any,
    executed_paths: list[str] | None = None,
) -> tuple[str, nn.ModuleList | None, list[str]]:
    expected_layers = getattr(text_cfg, "num_hidden_layers", None)
    if expected_layers is None:
        expected_layers = getattr(text_cfg, "n_layer", None)
    hidden_size = getattr(text_cfg, "hidden_size", getattr(text_cfg, "n_embd", None))

    candidates: list[tuple[float, str, nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList):
            sc = _score_decoder_modulelist(name, mod, expected_layers, hidden_size)
            if executed_paths is not None and len(mod) > 0:
                first_path = f"{name}.0" if name else "0"
                if first_path in executed_paths:
                    sc += 50.0
                else:
                    sc -= 50.0
            candidates.append((sc, name, mod))

    if not candidates:
        return "", None, ["NO_MODULELIST_FOUND"]
    candidates.sort(key=lambda x: x[0], reverse=True)
    top_score, top_name, top_ml = candidates[0]
    if top_score < 0:
        return "", None, [f"UNSUPPORTED_TOPOLOGY: best ModuleList '{top_name}' score={top_score:.1f}"]
    if len(candidates) > 1 and abs(candidates[1][0] - top_score) < 1e-6:
        return "", None, [f"UNSUPPORTED_TOPOLOGY: tied decoder candidates '{top_name}' and '{candidates[1][1]}'"]
    return top_name, top_ml, []


def _discover_final_norm_path(
    model: nn.Module,
    decoder_path: str,
    executed_paths: list[str] | None = None,
) -> str:
    parent_path = decoder_path.rsplit(".", 1)[0] if "." in decoder_path else ""
    parent = resolve_module(model, parent_path) if parent_path else model

    # Prefer executed norm right after last decoder layer
    if executed_paths:
        ml = resolve_module(model, decoder_path)
        last_layer_prefix = f"{decoder_path}.{len(ml) - 1}" if decoder_path else f"{len(ml) - 1}"
        last_idx = -1
        for i, p in enumerate(executed_paths):
            if p == last_layer_prefix or p.startswith(last_layer_prefix + "."):
                last_idx = i
        if last_idx >= 0:
            for p in executed_paths[last_idx + 1 :]:
                try:
                    mod = resolve_module(model, p)
                    if _is_norm_module(mod):
                        return p
                except Exception:
                    pass

    # Structural fallback on parent module
    for attr in ("norm", "ln_f", "final_layernorm", "final_norm", "norm_f"):
        if hasattr(parent, attr) and isinstance(getattr(parent, attr), nn.Module):
            return f"{parent_path}.{attr}" if parent_path else attr
    for cname, child in parent.named_children():
        if _is_norm_module(child):
            return f"{parent_path}.{cname}" if parent_path else cname
    return ""


def _discover_rotary_emb_path(model: nn.Module, decoder_path: str) -> str | None:
    parent_path = decoder_path.rsplit(".", 1)[0] if "." in decoder_path else ""
    parent = resolve_module(model, parent_path) if parent_path else model
    for attr in ("rotary_emb", "rotary_embedding"):
        if hasattr(parent, attr) and getattr(parent, attr) is not None:
            return f"{parent_path}.{attr}" if parent_path else attr
    # Check inside decoder layer 0
    ml = resolve_module(model, decoder_path)
    if len(ml) > 0:
        for name, mod in ml[0].named_modules():
            if "rotary" in type(mod).__name__.lower() or "rotary" in name.lower():
                return f"{decoder_path}.0.{name}" if decoder_path else f"0.{name}"
    return None


def _get_rope_params_for_layer(
    idx: int, text_cfg: Any, kind: str, layer_mod: nn.Module, rotary_mod: nn.Module | None
) -> tuple[str, float | None, int | None]:
    # Check explicit per-layer rope_theta (e.g. MuseGlimmer layer_rope_theta[i] == 0 => NoPE)
    layer_rope_thetas = getattr(text_cfg, "layer_rope_theta", None)
    if layer_rope_thetas is not None and idx < len(layer_rope_thetas):
        lrt = layer_rope_thetas[idx]
        if not lrt:
            return "nope", None, None

    # Check explicit NoPE on config or layer
    pos_emb_type = getattr(text_cfg, "position_embedding_type", None)
    if isinstance(pos_emb_type, str) and pos_emb_type.lower() == "nope":
        return "nope", None, None

    # Check learned absolute position embedding (e.g., GPT-2 wpe)
    if getattr(text_cfg, "n_positions", None) is not None and rotary_mod is None:
        return "learned_absolute", None, None

    # Check ALiBi
    if getattr(text_cfg, "alibi", False) or (isinstance(pos_emb_type, str) and "alibi" in pos_emb_type.lower()):
        return "alibi", None, None

    # Check if this specific layer actually uses RoPE vs NoPE (e.g., MuseGlimmer Global NoPE, OLMicro NoPE)
    layer_src = ""
    try:
        layer_src = inspect.getsource(type(layer_mod).forward)
    except Exception:
        pass
    attn_mod = getattr(layer_mod, "self_attn", getattr(layer_mod, "attn", None))
    attn_src = ""
    if attn_mod is not None:
        try:
            attn_src = inspect.getsource(type(attn_mod).forward)
        except Exception:
            pass

    # If model has no rotary_emb at all -> NoPE (or learned_absolute already handled above)
    if rotary_mod is None:
        rope_p = getattr(text_cfg, "rope_parameters", None)
        if rope_p is None and getattr(text_cfg, "rope_theta", None) is None:
            return "nope", None, None
        if isinstance(rope_p, dict) and rope_p.get("rope_theta") is None and kind not in rope_p:
            return "nope", None, None

    # MuseGlimmer-style: full_attention layers skip RoPE (`is_sliding` / `layer_type == "sliding_attention"`)
    if kind == "full_attention" and attn_mod is not None:
        if (
            ("is_sliding" in attn_src and "apply_rotary_pos_emb" in attn_src and "if self.is_sliding" in attn_src)
            or ("apply_rotary_pos_emb" not in attn_src and "rotary" not in attn_src and "position_embeddings" not in attn_src)
        ):
            return "nope", None, None
        # Check MuseGlimmer specific attribute or source check: `if self.sliding_window is not None:`
        if "apply_rotary_pos_emb" in attn_src:
            for line in attn_src.splitlines():
                ls = line.strip()
                if "apply_rotary_pos_emb" in ls:
                    break
            # Check if MuseGlimmer uses RoPE only on sliding layers
            if getattr(attn_mod, "layer_type", None) == "full_attention" and getattr(attn_mod, "use_rope", True) is False:
                return "nope", None, None
            if "self.layer_type ==" in attn_src and "sliding_attention" in attn_src and "apply_rotary_pos_emb" in attn_src:
                # Verify if apply_rotary_pos_emb is guarded by sliding_attention
                lines = attn_src.splitlines()
                for idx, line in enumerate(lines):
                    if "apply_rotary_pos_emb" in line:
                        prev = "\n".join(lines[max(0, idx - 4) : idx])
                        if "sliding_attention" in prev or "is_sliding" in prev or "sliding_window" in prev:
                            return "nope", None, None

    if kind in ("linear_attention", "ssm", "short_conv"):
        return "nope", None, None

    # Extract rope_theta and rotary_dim
    rope_theta: float | None = None
    rotary_dim: int | None = None

    rope_params = getattr(text_cfg, "rope_parameters", None)
    if isinstance(rope_params, dict):
        sub = rope_params.get(kind, rope_params)
        if isinstance(sub, dict):
            th = sub.get("rope_theta", rope_params.get("rope_theta"))
            if th is not None:
                rope_theta = float(th)
            prf = sub.get("partial_rotary_factor", rope_params.get("partial_rotary_factor"))
            if prf is not None:
                hd = getattr(text_cfg, "head_dim", None)
                if hd is None and getattr(text_cfg, "hidden_size", None) and getattr(text_cfg, "num_attention_heads", None):
                    hd = text_cfg.hidden_size // text_cfg.num_attention_heads
                if hd is not None:
                    rotary_dim = int(hd * float(prf))

    if rope_theta is None:
        th = getattr(text_cfg, "rope_theta", None)
        if th is not None:
            rope_theta = float(th)

    # Check rotary_emb buffers for exact rotary_dim
    if rotary_mod is not None and rotary_dim is None:
        inv_f = getattr(rotary_mod, f"{kind}_inv_freq", getattr(rotary_mod, "inv_freq", None))
        if isinstance(inv_f, torch.Tensor):
            rotary_dim = int(inv_f.numel() * 2)

    if rope_theta is None and rotary_mod is None:
        return "nope", None, None

    if rotary_dim is None:
        hd = getattr(text_cfg, "head_dim", None)
        if hd is None and getattr(text_cfg, "hidden_size", None) and getattr(text_cfg, "num_attention_heads", None):
            hd = text_cfg.hidden_size // text_cfg.num_attention_heads
        rotary_dim = hd

    return "rope", rope_theta, rotary_dim


def _classify_layer(
    idx: int,
    layer_mod: nn.Module,
    text_cfg: Any,
) -> tuple[str, int | None, str]:
    """Classifies a decoder layer via normalized config + module structure (never model name)."""
    # 1. Explicit layer_types or layers_block_type on config
    cfg_lt = getattr(text_cfg, "layer_types", None)
    if cfg_lt is None:
        cfg_lt = getattr(text_cfg, "layers_block_type", None)

    explicit: str | None = None
    if cfg_lt is not None and idx < len(cfg_lt):
        explicit = str(cfg_lt[idx]).lower()

    # 2. Module structure inspection
    has_mamba = any(
        any(k in n.lower() for k in ("mamba", "ssm"))
        for n, _ in layer_mod.named_children()
    ) or "mamba" in type(layer_mod).__name__.lower()
    has_linear_attn = any(
        any(k in n.lower() for k in ("linear_attn", "deltanet", "gated_delta", "gla"))
        for n, _ in layer_mod.named_children()
    ) or "linearattention" in type(layer_mod).__name__.lower()

    has_short_conv = any(
        any(k in n.lower() for k in ("short_conv", "conv")) and "attn" not in n.lower()
        for n, _ in layer_mod.named_children()
    ) or "shortconv" in type(layer_mod).__name__.lower()

    if has_mamba:
        return "ssm", None, "native_ssm"
    if has_linear_attn or explicit == "linear_attention":
        return "linear_attention", None, "native_linear"
    if explicit in ("mamba", "ssm"):
        return "ssm", None, "native_ssm"
    if explicit in ("conv", "short_conv") or (has_short_conv and explicit not in ("full_attention", "sliding_attention")):
        return "short_conv", None, "native_conv"

    # 3. Sliding attention vs Full attention (watch Qwen2.5 trap: check use_sliding_window!)
    sw = getattr(text_cfg, "sliding_window", None)
    use_sw = getattr(text_cfg, "use_sliding_window", None)
    attn_mod = getattr(layer_mod, "self_attn", getattr(layer_mod, "attn", None))
    layer_sw = getattr(attn_mod, "sliding_window", None) if attn_mod is not None else None

    if explicit == "sliding_attention":
        win = layer_sw if layer_sw is not None else sw
        return "sliding_attention", int(win) if win is not None else None, "native_sliding"
    if explicit == "full_attention":
        return "full_attention", None, "sink_window"

    # No explicit layer_types: check layer-level sliding_window AND config use_sliding_window
    if use_sw is False:
        return "full_attention", None, "sink_window"
    if layer_sw is not None:
        return "sliding_attention", int(layer_sw), "native_sliding"
    if sw is not None and use_sw is True:
        return "sliding_attention", int(sw), "native_sliding"

    # Default: standard softmax global attention
    if attn_mod is not None:
        return "full_attention", None, "sink_window"
    return "hybrid_unknown", None, "unknown"


def _detect_mask_contract(model: nn.Module, decoder_path: str, layers: tuple[LayerProfile, ...], text_cfg: Any) -> str:
    parent_path = decoder_path.rsplit(".", 1)[0] if "." in decoder_path else ""
    parent = resolve_module(model, parent_path) if parent_path else model
    src = ""
    try:
        src = inspect.getsource(type(parent).forward)
    except Exception:
        pass

    kinds = {l.kind for l in layers}
    accepts_dict = "isinstance(" in src and "dict)" in src and "attention_mask" in src
    if accepts_dict:
        if "sliding_attention" in kinds and "short_conv" in kinds:
            return "dict_hybrid_swa_conv"
        if "sliding_attention" in kinds:
            return "dict_hybrid_swa"
        if "linear_attention" in kinds or "ssm" in kinds or "short_conv" in kinds:
            return "dict_hybrid_linear"
        return "dict_full"

    # Legacy HF 4.38-style `_update_causal_mask` that treats 4D attention_mask as binary {1=attend, 0=mask}
    # and computes `offset = cache_position[0]` (crashing on 4D masks during cached chunked streaming).
    if hasattr(parent, "_update_causal_mask"):
        ucm_src = ""
        try:
            ucm_src = inspect.getsource(type(parent)._update_causal_mask)
        except Exception:
            pass
        if "attention_mask.eq(0.0)" in ucm_src:
            return "tensor_4d_legacy_binary"

    # Models like Llama, GPT-2, OLMicro accept a 4D float tensor
    if "sliding_attention" in kinds:
        return "tensor_4d_swa"
    return "tensor_4d"


def _detect_logits_contract(model: nn.Module, text_cfg: Any) -> tuple[str, float | None, float | None]:
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None:
        softcap = float(softcap)

    logit_scale: float | None = None
    # Check output_multiplier (MuseGlimmer) or logits_scaling (Granite divides by logits_scaling)
    out_mult = getattr(text_cfg, "output_multiplier", None)
    if out_mult is not None and float(out_mult) != 1.0:
        logit_scale = float(out_mult)
    else:
        l_div = getattr(text_cfg, "logits_scaling", None)
        if l_div is not None and float(l_div) != 1.0:
            logit_scale = 1.0 / float(l_div)

    if logit_scale is not None and softcap is not None:
        return "scaled_softcap", softcap, logit_scale
    if softcap is not None:
        return "softcap", softcap, None
    if logit_scale is not None:
        return "scaled", None, logit_scale
    return "linear", None, None


def apply_native_logit_postproc(
    logits: torch.Tensor,
    profile: ArchitectureProfile,
) -> torch.Tensor:
    """Applies model-native output_multiplier / logits_scaling and final_logit_softcapping."""
    out = logits
    if profile.logit_scale is not None:
        out = out * profile.logit_scale
    if profile.final_logit_softcapping is not None:
        cap = profile.final_logit_softcapping
        out = torch.tanh(out / cap) * cap
    return out


def _detect_position_mode(
    layers: tuple[LayerProfile, ...],
    text_cfg: Any,
    model: nn.Module,
) -> str:
    full_layers = [l for l in layers if l.kind == "full_attention"]
    if not full_layers:
        return "nope"

    pos_kinds = {l.position_kind for l in full_layers}
    if pos_kinds == {"nope"}:
        return "nope"
    if pos_kinds == {"learned_absolute"}:
        return "absolute_rebuild"
    if pos_kinds == {"alibi"}:
        return "alibi_native"
    if pos_kinds == {"rope"}:
        # Check if RoPE is fixed-frequency rephasable (not dynamic/non-linear)
        rope_p = getattr(text_cfg, "rope_parameters", None)
        if isinstance(rope_p, dict):
            sub = rope_p.get("full_attention", rope_p)
            rtype = sub.get("rope_type", "default") if isinstance(sub, dict) else "default"
            if rtype in ("dynamic",):
                return "absolute_native"
            if sub.get("mrope_interleaved", False):
                # Multi-axis MRoPE: 1D text positions are still fixed-freq across dims,
                # so sink_rephase works when rotary_emb inv_freq is fixed, else absolute_native
                return "sink_rephase"
        return "sink_rephase"
    return "unsupported"


def _dry_forward_trace(model: nn.Module, vocab_size: int) -> tuple[list[str], bool]:
    """Runs a 4-token forward pass to record exact execution order of submodules."""
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.is_meta:
        return [], False
    from o1_engram_retrofit.hybrid_ooc import model_compute_device
    device = model_compute_device(model)
    executed: list[str] = []
    hooks = []
    for name, mod in model.named_modules():
        if not name:
            continue
        def _mk(nm: str):
            def _hk(_m, _i, _o):
                executed.append(nm)
            return _hk
        hooks.append(mod.register_forward_hook(_mk(name)))

    was_training = model.training
    model.eval()
    try:
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device) % max(2, vocab_size)
        with torch.inference_mode():
            out = model(input_ids=inp, use_cache=False)
        ok = hasattr(out, "logits") and out.logits is not None and out.logits.shape[:2] == (1, 4)
    except Exception:
        ok = False
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return executed, ok


def discover_architecture(
    model: nn.Module,
    tokenizer: Any | None = None,
    model_id: str | None = None,
    run_dry_forward: bool = True,
) -> ArchitectureProfile:
    """Automatic, model-name-agnostic topology & contract discovery."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Model must expose `.config`")
    text_cfg = _get_text_config(cfg)
    model_type = str(getattr(text_cfg, "model_type", type(model).__name__))
    mid = model_id or getattr(cfg, "_name_or_path", "") or model_type

    hidden_size = int(getattr(text_cfg, "hidden_size", getattr(text_cfg, "n_embd", 0)))
    vocab_size = int(getattr(text_cfg, "vocab_size", 0))
    max_pos = getattr(text_cfg, "max_position_embeddings", getattr(text_cfg, "n_positions", None))
    max_pos = int(max_pos) if max_pos is not None else None

    executed_paths: list[str] | None = None
    dry_ok = False
    if run_dry_forward:
        exec_list, dry_ok = _dry_forward_trace(model, vocab_size)
        if dry_ok:
            executed_paths = exec_list

    decoder_path, decoder_ml, rej = _discover_decoder_list(model, text_cfg, executed_paths)
    reasons = list(rej)

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    embedding_path = _find_module_path(model, in_emb)
    lm_head_path = _find_module_path(model, out_emb)
    if not lm_head_path and hasattr(model, "lm_head"):
        lm_head_path = "lm_head"

    final_norm_path = _discover_final_norm_path(model, decoder_path, executed_paths) if decoder_ml is not None else ""
    rotary_emb_path = _discover_rotary_emb_path(model, decoder_path) if decoder_ml is not None else None
    rotary_mod = resolve_module(model, rotary_emb_path) if rotary_emb_path else None

    layer_profiles: list[LayerProfile] = []
    if decoder_ml is not None:
        default_heads = getattr(text_cfg, "num_attention_heads", getattr(text_cfg, "n_head", None))
        default_kv = getattr(text_cfg, "num_key_value_heads", default_heads)
        default_hd = getattr(text_cfg, "head_dim", None)
        if default_hd is None and default_heads and hidden_size:
            default_hd = hidden_size // int(default_heads)

        for idx, lmod in enumerate(decoder_ml):
            lpath = f"{decoder_path}.{idx}" if decoder_path else str(idx)
            kind, native_win, cache_kind = _classify_layer(idx, lmod, text_cfg)
            pos_kind, rope_theta, rotary_dim = _get_rope_params_for_layer(idx, text_cfg, kind, lmod, rotary_mod)

            attn_mod = getattr(lmod, "self_attn", getattr(lmod, "attn", None))
            qk_norm = bool(
                attn_mod is not None
                and (
                    getattr(attn_mod, "q_norm", None) is not None
                    or getattr(attn_mod, "k_norm", None) is not None
                    or getattr(attn_mod, "qk_norm", None) is not None
                )
            )
            qkv_bias = False
            if attn_mod is not None:
                for p_attr in ("q_proj", "k_proj", "v_proj", "c_attn", "qkv_proj"):
                    pm = getattr(attn_mod, p_attr, None)
                    if pm is not None and getattr(pm, "bias", None) is not None:
                        qkv_bias = True
                        break

            n_h = int(default_heads) if (default_heads is not None and kind in ("full_attention", "sliding_attention")) else None
            n_kv = int(default_kv) if (default_kv is not None and kind in ("full_attention", "sliding_attention")) else None
            hd = int(default_hd) if (default_hd is not None and kind in ("full_attention", "sliding_attention")) else None

            layer_profiles.append(
                LayerProfile(
                    index=idx,
                    path=lpath,
                    kind=kind,
                    native_window=native_win,
                    position_kind=pos_kind,
                    rope_theta=rope_theta,
                    rotary_dim=rotary_dim,
                    num_heads=n_h,
                    num_kv_heads=n_kv,
                    head_dim=hd,
                    qk_norm=qk_norm,
                    qkv_bias=qkv_bias,
                    cache_kind=cache_kind,
                )
            )

    layers_tuple = tuple(layer_profiles)
    mask_contract = _detect_mask_contract(model, decoder_path, layers_tuple, text_cfg) if decoder_ml is not None else "unknown"
    logits_contract, softcap, logit_scale = _detect_logits_contract(model, text_cfg)
    pos_mode = _detect_position_mode(layers_tuple, text_cfg, model)

    if any(l.kind == "hybrid_unknown" for l in layers_tuple):
        reasons.append("HYBRID_UNKNOWN_LAYER")
    if pos_mode == "unsupported":
        reasons.append("UNSUPPORTED_POSITION_ENCODING")
    if not decoder_path or decoder_ml is None:
        reasons.append("MISSING_DECODER")

    # Sensible default window/sink respecting max_positions
    if max_pos is not None and max_pos <= 1024:
        default_w, default_s = min(256, max_pos // 2), 4
    else:
        default_w, default_s = 512, 4

    # Default tap layer (mid-late, excluding L0/L1), updated by calibrate_cache
    n_l = len(layers_tuple)
    if n_l > 2:
        default_tap = (max(2, int(round(0.67 * (n_l - 1)))),)
        default_inj = (n_l - 1,)
    elif n_l > 0:
        default_tap = (n_l - 1,)
        default_inj = (n_l - 1,)
    else:
        default_tap = ()
        default_inj = ()

    # Detect recursive/looped decoders (e.g. num_loops=2 running physical layers twice per forward)
    loop_w = getattr(text_cfg, "loop_loss_weights", None)
    num_loops = (len(loop_w) + 1) if loop_w else int(getattr(text_cfg, "num_loops", 1) or 1)
    num_loops = max(1, int(num_loops))

    return ArchitectureProfile(
        model_id=mid,
        model_type=model_type,
        config_digest=_hash_config(cfg),
        tokenizer_digest=_hash_tokenizer(tokenizer),
        transformers_version=str(transformers.__version__),
        decoder_path=decoder_path,
        embedding_path=embedding_path,
        final_norm_path=final_norm_path,
        lm_head_path=lm_head_path,
        rotary_emb_path=rotary_emb_path,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        max_positions=max_pos,
        layers=layers_tuple,
        mask_contract=mask_contract,
        logits_contract=logits_contract,
        final_logit_softcapping=softcap,
        logit_scale=logit_scale,
        safe_window=default_w,
        safe_sink=default_s,
        position_mode=pos_mode,
        tap_layers=default_tap,
        injection_layers=default_inj,
        supported=(len(reasons) == 0),
        rejection_reasons=tuple(reasons),
        num_loops=num_loops,
    )


def _score_local_snapshot_dir(snap_dir: Any) -> tuple[int, float]:
    """Scores a local HF snapshot directory: 2=valid config+weights, 1=valid config only, 0=incomplete."""
    from pathlib import Path

    d = Path(snap_dir)
    if not d.is_dir():
        return (0, 0.0)
    cfg_path = d / "config.json"
    has_valid_cfg = False
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            has_valid_cfg = isinstance(data, dict) and ("model_type" in data or "architectures" in data)
        except Exception:
            has_valid_cfg = False
    if not has_valid_cfg:
        return (0, 0.0)
    has_weights = any(d.glob("*.safetensors")) or any(d.glob("*.bin"))
    try:
        mtime = float(d.stat().st_mtime)
    except OSError:
        mtime = 0.0
    return (2 if has_weights else 1, mtime)


def resolve_complete_local_snapshot(model_id: str, local_files_only: bool = True) -> str:
    """Resolves a cached HF repo_id to a COMPLETE local snapshot directory (guarding against partial refs/main)."""
    from pathlib import Path

    if not local_files_only or Path(model_id).exists():
        return model_id
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id=model_id, local_files_only=True))
    except Exception:
        return model_id

    best_path = snap
    best_score = _score_local_snapshot_dir(snap)
    if best_score[0] < 2 and snap.parent.is_dir():
        for sib in snap.parent.iterdir():
            if not sib.is_dir() or sib == snap:
                continue
            sc = _score_local_snapshot_dir(sib)
            if sc > best_score:
                best_score = sc
                best_path = sib
    return str(best_path)


def _resolve_offline_model_path(model_id: str, local_files_only: bool) -> str:
    """Resolves a cached HF repo_id to its complete local snapshot directory so `trust_remote_code=True` works offline."""
    return resolve_complete_local_snapshot(model_id, local_files_only=local_files_only)


def load_local_frozen_model(
    model_id: str,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = True,
    trust_remote_code: bool = False,
    config_only: bool = False,
) -> tuple[nn.Module, Any | None]:
    """Loads a frozen HF model (or meta-device config-only model) without modifying any weight."""
    resolved_id = _resolve_offline_model_path(model_id, local_files_only=True)
    effective_local = local_files_only or (resolved_id != model_id)
    cfg = AutoConfig.from_pretrained(
        resolved_id,
        local_files_only=effective_local,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = None
    if not config_only:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_id,
                local_files_only=effective_local,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            tokenizer = None

    if config_only:
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, tokenizer

    model = AutoModelForCausalLM.from_pretrained(
        resolved_id,
        dtype=dtype,
        local_files_only=effective_local,
        trust_remote_code=trust_remote_code,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer
