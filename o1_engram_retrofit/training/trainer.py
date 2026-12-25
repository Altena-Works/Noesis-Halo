"""Fast <=300s AdamW Sidecar Trainer on Frozen Hidden Replay with PPL Explosion Rollback Guard."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from o1_engram_retrofit.discovery import apply_native_logit_postproc, resolve_module
from o1_engram_retrofit.guards import ExplosionGuardConfig, check_ppl_guard
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.attachment import NoesisSidecar
from o1_engram_retrofit.sidecar.cayley import compute_inverse_stereographic_target
from o1_engram_retrofit.training.losses import LossWeights, compute_chunked_distillation_loss, log_domain_tail_kl
from o1_engram_retrofit.training.teacher_cache import HiddenReplayDataset


@dataclass
class TwoStageTrainConfig:
    stage1_steps: int = 192
    stage2_steps: int = 352
    stage1_batch_size: int = 4
    stage2_eff_batch: int = 4
    stage2_micro_batch: int = 2
    s1_lr_side: float = 1.0e-3
    s1_lr_down: float = 1.2e-3
    s1_lr_up: float = 3.0e-4
    s1_lr_mli: float = 1.0e-3
    s2_lr_side: float = 5.0e-4
    s2_lr_down: float = 5.0e-4
    s2_lr_up: float = 2.0e-4
    s2_lr_mli: float = 5.0e-4
    w_tan_s2: float = 0.05
    w_nce: float = 0.05
    w_sal: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    logit_chunk_tokens: int = 512
    budget_sec: float = 240.0
    eval_every: int = 64
    seed: int = 42


@dataclass
class TrainConfig:
    steps: int = 128
    effective_batch_size: int = 4
    micro_batch_size: int = 2
    lr_sidecar: float = 8e-4
    lr_proj: float = 1.5e-3
    lr_mli: float = 1e-3
    lr_gate: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 8
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0
    logit_chunk_tokens: int = 256
    budget_sec: float = 240.0
    eval_every: int = 32
    seed: int = 42
    loss_weights: LossWeights = field(default_factory=LossWeights)


@dataclass
class TrainResult:
    steps_completed: int
    elapsed_sec: float
    final_loss: float
    best_val_loss: float
    rolled_back: bool
    history: list[dict[str, Any]]


def _build_param_groups(sidecar: NoesisSidecar, cfg: TrainConfig) -> list[dict[str, Any]]:
    proj_decay, proj_nodecay = [], []
    mli_decay, mli_nodecay = [], []
    gate_params = []
    other_decay, other_nodecay = [], []

    for name, p in sidecar.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (
            p.ndim <= 1
            or "norm" in name
            or "bias" in name
            or "gamma" in name
            or "tau_" in name
            or "kappa" in name
            or "lambda_" in name
            or "theta" in name
            or "alpha_q2" in name
        )
        if "injector" in name:
            gate_params.append(p)
        elif "down_proj" in name or "up_proj" in name:
            (proj_nodecay if is_nodecay else proj_decay).append(p)
        elif ".mli." in name:
            (mli_nodecay if is_nodecay else mli_decay).append(p)
        else:
            (other_nodecay if is_nodecay else other_decay).append(p)

    groups: list[dict[str, Any]] = []
    if proj_decay:
        groups.append({"params": proj_decay, "lr": cfg.lr_proj, "weight_decay": cfg.weight_decay})
    if proj_nodecay:
        groups.append({"params": proj_nodecay, "lr": cfg.lr_proj, "weight_decay": 0.0})
    if mli_decay:
        groups.append({"params": mli_decay, "lr": cfg.lr_mli, "weight_decay": cfg.weight_decay})
    if mli_nodecay:
        groups.append({"params": mli_nodecay, "lr": cfg.lr_mli, "weight_decay": 0.0})
    if gate_params:
        groups.append({"params": gate_params, "lr": cfg.lr_gate, "weight_decay": 0.0})
    if other_decay:
        groups.append({"params": other_decay, "lr": cfg.lr_sidecar, "weight_decay": cfg.weight_decay})
    if other_nodecay:
        groups.append({"params": other_nodecay, "lr": cfg.lr_sidecar, "weight_decay": 0.0})
    return groups


def _lr_multiplier(step: int, total_steps: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def train_sidecar_from_replay(
    model: nn.Module,
    profile: ArchitectureProfile,
    sidecar: NoesisSidecar,
    train_replay: HiddenReplayDataset,
    val_replay: HiddenReplayDataset | None = None,
    cfg: TrainConfig | None = None,
    guard_cfg: ExplosionGuardConfig | None = None,
) -> TrainResult:
    """Trains NoesisSidecar via AdamW on frozen hidden replay with automatic explosion rollback."""
    cfg = cfg or TrainConfig()
    guard_cfg = guard_cfg or ExplosionGuardConfig()
    device = next(sidecar.parameters()).device

    # Ensure frozen backbone stays strictly grad-free
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    param_groups = _build_param_groups(sidecar, cfg)
    base_lrs = [g["lr"] for g in param_groups]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    rng = torch.Generator().manual_seed(cfg.seed)
    n_train = train_replay.num_sequences
    grad_accum = max(1, cfg.effective_batch_size // max(1, cfg.micro_batch_size))

    best_state = copy.deepcopy(sidecar.state_dict())
    best_val_loss = float("inf")
    base_val_ppl: float | None = None
    consecutive_explosions = 0
    rolled_back = False
    history: list[dict[str, Any]] = []

    @torch.inference_mode()
    def _eval_replay(ds: HiddenReplayDataset) -> tuple[float, float]:
        sidecar.eval()
        tot_ce = 0.0
        tot_kd = 0.0
        n_batches = 0
        for s in range(0, ds.num_sequences, cfg.micro_batch_size):
            e = min(ds.num_sequences, s + cfg.micro_batch_size)
            batch = ds.get_batch(list(range(s, e)), device)
            out = sidecar.forward_sequence(
                batch["bounded_tap_h"], batch["bounded_final_h"], token_ids=batch["input_ids"]
            )
            losses = compute_chunked_distillation_loss(
                model=model,
                profile=profile,
                u_pred=out["hidden"],
                u_bounded=batch["bounded_final_h"],
                u_teacher=batch["teacher_final_h"],
                input_ids=batch["input_ids"],
                teacher_top_ids=batch["teacher_top_ids"],
                teacher_log_p_top=batch["teacher_log_p_top"],
                teacher_log_p_tail=batch["teacher_log_p_tail"],
                g_sal=out["g_sal"],
                nce_loss=out["nce_loss"],
                angle_reg=out["angle_reg"],
                window_size=ds.window_size,
                sink_size=ds.sink_size,
                weights=cfg.loss_weights,
                chunk_tokens=cfg.logit_chunk_tokens,
            )
            tot_ce += float(losses["ce"].item())
            tot_kd += float(losses["kd"].item())
            n_batches += 1
        sidecar.train()
        mean_ce = tot_ce / max(1, n_batches)
        mean_kd = tot_kd / max(1, n_batches)
        return math.exp(min(mean_ce, 20.0)), mean_kd

    if val_replay is not None:
        base_val_ppl, base_val_kd = _eval_replay(val_replay)
        best_val_loss = base_val_kd

    t0 = time.perf_counter()
    sidecar.train()
    last_total_loss = 0.0
    steps_done = 0

    for step in range(cfg.steps):
        if (time.perf_counter() - t0) >= cfg.budget_sec and step >= 1:
            break

        mult = _lr_multiplier(step, cfg.steps, cfg.warmup_steps, cfg.min_lr_ratio)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * mult

        optimizer.zero_grad(set_to_none=True)
        step_metrics = {"total": 0.0, "kd": 0.0, "ce": 0.0, "hidden": 0.0, "nce": 0.0, "angle_reg": 0.0}

        for _ in range(grad_accum):
            idx = torch.randint(0, n_train, (min(cfg.micro_batch_size, n_train),), generator=rng).tolist()
            batch = train_replay.get_batch(idx, device)
            out = sidecar.forward_sequence(
                batch["bounded_tap_h"], batch["bounded_final_h"], token_ids=batch["input_ids"]
            )
            losses = compute_chunked_distillation_loss(
                model=model,
                profile=profile,
                u_pred=out["hidden"],
                u_bounded=batch["bounded_final_h"],
                u_teacher=batch["teacher_final_h"],
                input_ids=batch["input_ids"],
                teacher_top_ids=batch["teacher_top_ids"],
                teacher_log_p_top=batch["teacher_log_p_top"],
                teacher_log_p_tail=batch["teacher_log_p_tail"],
                g_sal=out["g_sal"],
                nce_loss=out["nce_loss"],
                angle_reg=out["angle_reg"],
                window_size=train_replay.window_size,
                sink_size=train_replay.sink_size,
                weights=cfg.loss_weights,
                chunk_tokens=cfg.logit_chunk_tokens,
            )
            loss = losses["total"] / float(grad_accum)
            if not torch.isfinite(loss):
                sidecar.load_state_dict(best_state)
                rolled_back = True
                return TrainResult(
                    steps_completed=steps_done,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                    final_loss=float("nan"),
                    best_val_loss=best_val_loss,
                    rolled_back=True,
                    history=history,
                )
            loss.backward()
            for k in step_metrics:
                step_metrics[k] += float(losses[k].item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), cfg.grad_clip)
        optimizer.step()
        steps_done = step + 1
        last_total_loss = step_metrics["total"]

        rec: dict[str, Any] = {
            "step": steps_done,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "lr_mult": round(mult, 4),
            **{k: round(v, 5) for k, v in step_metrics.items()},
        }

        if val_replay is not None and (steps_done % cfg.eval_every == 0 or steps_done == cfg.steps):
            val_ppl, val_kd = _eval_replay(val_replay)
            rec["val_ppl"] = round(val_ppl, 4)
            rec["val_kd"] = round(val_kd, 5)
            verdict = check_ppl_guard(val_ppl, base_val_ppl or val_ppl, cfg=guard_cfg)
            if not verdict.passed:
                consecutive_explosions += 1
                rec["guard_triggered"] = verdict.reason
                sidecar.load_state_dict(best_state)
                rolled_back = True
                if consecutive_explosions >= guard_cfg.max_consecutive_explosions:
                    history.append(rec)
                    break
            else:
                consecutive_explosions = 0
                if val_kd < best_val_loss:
                    best_val_loss = val_kd
                    best_state = copy.deepcopy(sidecar.state_dict())

        history.append(rec)

    if val_replay is not None:
        sidecar.load_state_dict(best_state)
    sidecar.eval()

    return TrainResult(
        steps_completed=steps_done,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        final_loss=round(last_total_loss, 5),
        best_val_loss=round(best_val_loss, 5),
        rolled_back=rolled_back,
        history=history,
    )


def _build_two_stage_groups(
    sidecar: NoesisSidecar,
    lr_side: float,
    lr_down: float,
    lr_up: float,
    lr_mli: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in sidecar.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (
            p.ndim <= 1
            or "norm" in name
            or "bias" in name
            or "gamma" in name
            or "tau_" in name
            or "kappa" in name
            or "lambda_" in name
            or "theta" in name
            or "alpha_q2" in name
        )
        wd = 0.0 if is_nodecay else weight_decay
        if "up_proj" in name:
            lr = lr_up
        elif "down_proj" in name:
            lr = lr_down
        elif ".mli." in name:
            lr = lr_mli
        else:
            lr = lr_side
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def train_sidecar_two_stage(
    model: nn.Module,
    profile: ArchitectureProfile,
    sidecar: NoesisSidecar,
    train_replay: HiddenReplayDataset,
    val_replay: HiddenReplayDataset | None = None,
    cfg: TwoStageTrainConfig | None = None,
    guard_cfg: ExplosionGuardConfig | None = None,
) -> TrainResult:
    """Proven Gate 1B Two-Stage Recipe (Zero CE Shortcut!):
      Stage 1: Exact Inverse-Stereographic Tangent Warm-Start (zero lm_head calls -> ultra-fast, scale-invariant).
      Stage 2: Pure Teacher Log-Domain Tail KL Polish (w_ce = 0.0, w_tan = 0.05) with explosion rollback guard.
    """
    cfg = cfg or TwoStageTrainConfig()
    guard_cfg = guard_cfg or ExplosionGuardConfig()
    device = next(sidecar.parameters()).device
    dtype = next(model.parameters()).dtype
    final_norm = resolve_module(model, profile.final_norm_path)
    lm_head = resolve_module(model, profile.lm_head_path)
    t_ws = int(train_replay.window_size + train_replay.sink_size)
    T = int(train_replay.seq_len)
    has_dual = bool(sidecar.cfg.dual_tap)
    chunk_toks = min(cfg.logit_chunk_tokens, 256 if profile.vocab_size >= 150_000 else 512)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rng = torch.Generator().manual_seed(cfg.seed)
    n_train = train_replay.num_sequences
    t0 = time.perf_counter()
    s1_budget = cfg.budget_sec * 0.35

    @torch.inference_mode()
    def _eval_val_kd_and_ppl(ds: HiddenReplayDataset) -> tuple[float, float]:
        sidecar.eval()
        tot_kd, tot_ce, tot_tok = 0.0, 0.0, 0
        for s in range(0, ds.num_sequences, cfg.stage2_micro_batch):
            e = min(ds.num_sequences, s + cfg.stage2_micro_batch)
            b = ds.get_batch(list(range(s, e)), device)
            w_tap = b["bounded_tap_h"] if has_dual else None
            u_q = b["bounded_final_h"] if has_dual else b["bounded_tap_h"]
            out = sidecar.forward_sequence(u_q, b["bounded_final_h"], token_ids=b["input_ids"], write_tap_hidden=w_tap)
            u_p = out["hidden"]
            u_act = u_p[:, t_ws : T - 1, :].reshape(-1, profile.hidden_size)
            tgt_act = b["input_ids"][:, t_ws + 1 : T].reshape(-1)
            ti_act = b["teacher_top_ids"][:, t_ws : T - 1, :].reshape(-1, ds.top_k)
            lpt_act = b["teacher_log_p_top"][:, t_ws : T - 1, :].reshape(-1, ds.top_k)
            lptail_act = b["teacher_log_p_tail"][:, t_ws : T - 1].reshape(-1)
            for ms in range(0, u_act.shape[0], chunk_toks):
                me = min(u_act.shape[0], ms + chunk_toks)
                z = apply_native_logit_postproc(lm_head(final_norm(u_act[ms:me].to(dtype))), profile).float()
                tot_kd += float(log_domain_tail_kl(z, ti_act[ms:me], lpt_act[ms:me], lptail_act[ms:me]).sum().item())
                tot_ce += float(torch.nn.functional.cross_entropy(z, tgt_act[ms:me], reduction="sum").item())
                tot_tok += int(me - ms)
        sidecar.train()
        return math.exp(min(tot_ce / max(1, tot_tok), 20.0)), tot_kd / max(1, tot_tok)

    best_state = copy.deepcopy(sidecar.state_dict())
    best_val_kd = float("inf")
    base_val_ppl: float | None = None
    if val_replay is not None:
        base_val_ppl, best_val_kd = _eval_val_kd_and_ppl(val_replay)

    history: list[dict[str, Any]] = []
    rolled_back = False
    consecutive_explosions = 0
    steps_done = 0
    last_loss = 0.0

    # ---- STAGE 1: Inverse-Stereographic Tangent Warm-Start (zero lm_head calls!) ----
    s1_groups = _build_two_stage_groups(
        sidecar, cfg.s1_lr_side, cfg.s1_lr_down, cfg.s1_lr_up, cfg.s1_lr_mli, cfg.weight_decay
    )
    s1_blrs = [g["lr"] for g in s1_groups]
    opt1 = torch.optim.AdamW(s1_groups, betas=(0.9, 0.95))
    sidecar.train()

    for step in range(cfg.stage1_steps):
        if (time.perf_counter() - t0) >= s1_budget and step >= 16:
            break
        mult = _lr_multiplier(step, cfg.stage1_steps, warmup=12, min_ratio=0.15)
        for g, blr in zip(opt1.param_groups, s1_blrs):
            g["lr"] = blr * mult
        opt1.zero_grad(set_to_none=True)

        bs = min(cfg.stage1_batch_size, n_train)
        idx = torch.randint(0, n_train, (bs,), generator=rng).tolist()
        b = train_replay.get_batch(idx, device)
        w_tap = b["bounded_tap_h"] if has_dual else None
        u_q = b["bounded_final_h"] if has_dual else b["bounded_tap_h"]
        out = sidecar.forward_sequence(u_q, b["bounded_final_h"], token_ids=b["input_ids"], write_tap_hidden=w_tap)
        eta_star = compute_inverse_stereographic_target(
            b["bounded_final_h"][:, t_ws:, :], b["teacher_final_h"][:, t_ws:, :]
        )
        loss_tan = (out["tilde_eta"][:, t_ws:, :] - eta_star).pow(2).sum(dim=-1).mean()
        loss_sal = cfg.w_sal * (out["g_sal"][:, 1:, :].float().mean() - 0.15).pow(2)
        loss_nce = cfg.w_nce * out["nce_loss"].float()
        loss = loss_tan + loss_nce + loss_sal
        if not torch.isfinite(loss):
            sidecar.load_state_dict(best_state)
            rolled_back = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), cfg.grad_clip)
        opt1.step()
        steps_done += 1
        last_loss = float(loss.item())

    if val_replay is not None and not rolled_back:
        vppl, vkd = _eval_val_kd_and_ppl(val_replay)
        history.append({"stage": 1, "step": steps_done, "elapsed_sec": round(time.perf_counter() - t0, 2), "val_ppl": round(vppl, 4), "val_kd": round(vkd, 5)})
        if vkd < best_val_kd:
            best_val_kd = vkd
            best_state = copy.deepcopy(sidecar.state_dict())

    # ---- STAGE 2: Pure Teacher Log-Domain Tail KL Polish (w_ce = 0.0!) ----
    # Curvature-adaptive LR scaling from measured final-norm sensitivity C_last (prevents Stage-2 spike on high-C models like Gemma-3/Muse)
    c_last = float(profile.layers[-1].sensitivity or 0.0) if profile.layers else 0.0
    curv_scale = 1.0 / math.sqrt(1.0 + 0.05 * max(0.0, c_last))
    s2_groups = _build_two_stage_groups(
        sidecar,
        cfg.s2_lr_side * curv_scale,
        cfg.s2_lr_down * curv_scale,
        cfg.s2_lr_up * curv_scale,
        cfg.s2_lr_mli * curv_scale,
        cfg.weight_decay,
    )
    s2_blrs = [g["lr"] for g in s2_groups]
    opt2 = torch.optim.AdamW(s2_groups, betas=(0.9, 0.95))
    grad_accum = max(1, cfg.stage2_eff_batch // max(1, cfg.stage2_micro_batch))
    sidecar.train()

    for step in range(cfg.stage2_steps):
        if (time.perf_counter() - t0) >= cfg.budget_sec and step >= 16:
            break
        mult = _lr_multiplier(step, cfg.stage2_steps, warmup=24, min_ratio=0.05)
        for g, blr in zip(opt2.param_groups, s2_blrs):
            g["lr"] = blr * mult
        opt2.zero_grad(set_to_none=True)
        kd_acc = 0.0
        bad = False

        for _ in range(grad_accum):
            bs = min(cfg.stage2_micro_batch, n_train)
            idx = torch.randint(0, n_train, (bs,), generator=rng).tolist()
            b = train_replay.get_batch(idx, device)
            w_tap = b["bounded_tap_h"] if has_dual else None
            u_q = b["bounded_final_h"] if has_dual else b["bounded_tap_h"]
            out = sidecar.forward_sequence(u_q, b["bounded_final_h"], token_ids=b["input_ids"], write_tap_hidden=w_tap)
            u_p = out["hidden"]

            u_act = u_p[:, t_ws : T - 1, :].reshape(-1, profile.hidden_size)
            ti_act = b["teacher_top_ids"][:, t_ws : T - 1, :].reshape(-1, train_replay.top_k)
            lpt_act = b["teacher_log_p_top"][:, t_ws : T - 1, :].reshape(-1, train_replay.top_k)
            lptail_act = b["teacher_log_p_tail"][:, t_ws : T - 1].reshape(-1)

            kd_sum = u_p.new_zeros((), dtype=torch.float32)
            total_m = int(u_act.shape[0])
            for ms in range(0, total_m, chunk_toks):
                me = min(total_m, ms + chunk_toks)
                z_c = apply_native_logit_postproc(lm_head(final_norm(u_act[ms:me].to(dtype))), profile).float()
                kd_sum = kd_sum + log_domain_tail_kl(z_c, ti_act[ms:me], lpt_act[ms:me], lptail_act[ms:me]).sum()
            loss_kd = kd_sum / float(max(1, total_m))
            kd_acc += float(loss_kd.item()) / float(grad_accum)

            eta_star = compute_inverse_stereographic_target(
                b["bounded_final_h"][:, t_ws:, :], b["teacher_final_h"][:, t_ws:, :]
            )
            loss_tan = (out["tilde_eta"][:, t_ws:, :] - eta_star).pow(2).sum(dim=-1).mean()
            loss_sal = cfg.w_sal * (out["g_sal"][:, 1:, :].float().mean() - 0.15).pow(2)
            loss_nce = cfg.w_nce * out["nce_loss"].float()
            loss = (loss_kd + cfg.w_tan_s2 * loss_tan + loss_nce + loss_sal) / float(grad_accum)
            if not torch.isfinite(loss):
                bad = True
                break
            loss.backward()

        if bad:
            sidecar.load_state_dict(best_state)
            rolled_back = True
            break

        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), cfg.grad_clip)
        opt2.step()
        steps_done += 1
        last_loss = kd_acc

        s2_step = step + 1
        if val_replay is not None and (s2_step % cfg.eval_every == 0 or s2_step == cfg.stage2_steps):
            vppl, vkd = _eval_val_kd_and_ppl(val_replay)
            rec: dict[str, Any] = {
                "stage": 2,
                "step": steps_done,
                "s2_step": s2_step,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "train_kd": round(kd_acc, 5),
                "val_ppl": round(vppl, 4),
                "val_kd": round(vkd, 5),
            }
            verdict = check_ppl_guard(vppl, base_val_ppl or vppl, cfg=guard_cfg)
            if not verdict.passed:
                consecutive_explosions += 1
                rec["guard_triggered"] = verdict.reason
                sidecar.load_state_dict(best_state)
                rolled_back = True
                history.append(rec)
                if consecutive_explosions >= guard_cfg.max_consecutive_explosions:
                    break
            else:
                consecutive_explosions = 0
                if vkd < best_val_kd:
                    best_val_kd = vkd
                    best_state = copy.deepcopy(sidecar.state_dict())
                history.append(rec)

    if val_replay is not None:
        sidecar.load_state_dict(best_state)
    sidecar.eval()

    return TrainResult(
        steps_completed=steps_done,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        final_loss=round(last_loss, 5),
        best_val_loss=round(best_val_kd, 5),
        rolled_back=rolled_back,
        history=history,
    )
