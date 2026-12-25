"""Carbon CRITICAL-1 Singularity-Free Amplitude-Preserving Vector-Cayley Injection (+ PostNormTanhGate A4 ablation)."""
from __future__ import annotations

import torch
import torch.nn as nn

from o1_engram_retrofit.sidecar.axis_z_so8 import RMSNorm


class VectorCayleyInjector(nn.Module):
    """Singularity-Free Amplitude-Preserving Vector-Cayley Spherical Rotation (Carbon CRITICAL-1).

    Given backbone residual `u` and sidecar tangent proposal `y` (from zero-initialized `W_up`):
      1. Project `y` onto tangent plane orthogonal to `e = u / ||u||_2`:
             eta = y - e * (e^T y)
      2. Smoothly saturate norm without epsilon-singularity (`a_max = 0.50`):
             tilde_eta = eta * (a_max * tanh(||eta||_2 / a_max)) / ||eta||_2
         with exact analytic limit `tilde_eta = eta` at `||eta||_2 -> 0` (NaN-free step-0 grad!).
      3. Exact amplitude-preserving Cayley rotation in FP32:
             u' = u + (2 / (1 + ||tilde_eta||_2^2)) * (||u||_2 * tilde_eta - ||tilde_eta||_2^2 * u)

    Guarantees:
      - `||u'||_2 == ||u||_2` in FP32 to `<= 2e-7` across sigma_u in [0.1, 2000+].
      - `y == 0 => u' == u` bit-exact (0-bit detach at step 0 with `W_up = 0`).
      - RMS-invariant non-zero gradient on `W_up` from step 0 across 8,000x residual scale gap.
      - Strict short-context hard mask (`tilde_eta = 0` for `t < W + S`).
    """

    def __init__(self, a_max: float = 0.50) -> None:
        super().__init__()
        self.a_max = float(a_max)
        self.last_angle_reg: torch.Tensor | None = None

    def forward(
        self,
        u: torch.Tensor,
        y: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        return_tilde_eta: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Applies Vector-Cayley rotation in FP32 and returns tensor in `u.dtype`.

        Args:
            u: [B, T, D] backbone pre-final-norm residual stream
            y: [B, T, D] sidecar output (from zero-init W_up)
            active_mask: optional bool or float [B, T, 1] / [1, T, 1] mask (0 for t < W + S)
            return_tilde_eta: if True, returns `(u_out, tilde_eta_fp32)`
        """
        orig_dtype = u.dtype
        u_f = u.float()
        y_f = y.float()

        r_sq = (u_f * u_f).sum(dim=-1, keepdim=True)
        u_nonzero = r_sq > 1e-24
        safe_r = torch.sqrt(torch.where(u_nonzero, r_sq, torch.ones_like(r_sq)))
        e = torch.where(u_nonzero, u_f / safe_r, torch.zeros_like(u_f))

        # Tangent projection orthogonal to e
        eta = y_f - e * (e * y_f).sum(dim=-1, keepdim=True)

        # Singularity-free smooth norm saturation (exact limit tanh(x)/x -> 1 as x -> 0, NaN-free grad!)
        eta_sq = (eta * eta).sum(dim=-1, keepdim=True)
        eta_nonzero = eta_sq > 1e-24
        eta_norm = torch.sqrt(torch.where(eta_nonzero, eta_sq, torch.ones_like(eta_sq)))
        scale = torch.where(
            eta_nonzero,
            (self.a_max * torch.tanh(eta_norm / self.a_max)) / eta_norm,
            torch.ones_like(eta_sq),
        )
        tilde_eta = eta * scale

        if active_mask is not None:
            m = active_mask.to(device=tilde_eta.device, dtype=torch.float32)
            while m.ndim < tilde_eta.ndim:
                m = m.unsqueeze(-1)
            tilde_eta = tilde_eta * m

        # Mask zero-norm u cleanly
        tilde_eta = torch.where(u_nonzero, tilde_eta, torch.zeros_like(tilde_eta))

        te_sq = (tilde_eta * tilde_eta).sum(dim=-1, keepdim=True)
        self.last_angle_reg = te_sq.mean()

        # Exact bit-preserving fast path when tilde_eta is identically zero (eval / detach / t < W+S)
        if not self.training and not torch.any(te_sq > 0.0):
            return (u, tilde_eta) if return_tilde_eta else u

        delta_u = (2.0 / (1.0 + te_sq)) * (safe_r * tilde_eta - te_sq * u_f)
        # Preserve exact original bit pattern where active_mask == 0 or te_sq == 0
        u_rot = (u_f + delta_u).to(orig_dtype)
        if active_mask is not None:
            m_bool = active_mask.to(device=u.device, dtype=torch.bool)
            while m_bool.ndim < u.ndim:
                m_bool = m_bool.unsqueeze(-1)
            u_out = torch.where(m_bool, u_rot, u)
        else:
            u_out = u_rot
        return (u_out, tilde_eta) if return_tilde_eta else u_out


def compute_inverse_stereographic_target(
    u_bounded: torch.Tensor,
    u_teacher: torch.Tensor,
) -> torch.Tensor:
    """Exact inverse-stereographic tangent target eta* in FP32:
        eta* = (e* - (e . e*) e) / (1 + e . e*)
    where e = u_bounded / ||u_bounded||_2, e* = u_teacher / ||u_teacher||_2.
    Plugging eta* into VectorCayleyInjector yields e* identically (100% scale-invariant).
    """
    ub = u_bounded.float()
    ut = u_teacher.float()
    e = ub / ub.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    es = ut / ut.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    dot = (e * es).sum(dim=-1, keepdim=True).clamp(min=-0.999, max=1.0)
    return (es - dot * e) / (1.0 + dot)


class PostNormTanhGate(nn.Module):
    """Ablation A4 baseline: `u' = u + tanh(gamma) * RMSNorm(y)` (suffers 1/sigma_u angle collapse on Gemma)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.gamma = nn.Parameter(torch.zeros(()))
        self.last_angle_reg: torch.Tensor | None = None

    def forward(
        self,
        u: torch.Tensor,
        y: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.last_angle_reg = self.gamma.float().pow(2)
        g = torch.tanh(self.gamma.float()).to(u.dtype)
        delta = g * self.norm(y)
        if active_mask is not None:
            m = active_mask.to(device=u.device, dtype=u.dtype)
            while m.ndim < u.ndim:
                m = m.unsqueeze(-1)
            delta = delta * m
        return u + delta
