"""NoesisSidecar (Axis Z SO(8) + Axis W GDN + Tier-3 MLI + Vector-Cayley) & non-invasive O1MemoryRuntime."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from o1_engram_retrofit.discovery import resolve_module
from o1_engram_retrofit.profile import ArchitectureProfile
from o1_engram_retrofit.sidecar.axis_w_gdn import AxisWGDN, GDNState
from o1_engram_retrofit.sidecar.axis_z_so8 import AxisZSO8, SO8State
from o1_engram_retrofit.sidecar.cayley import PostNormTanhGate, VectorCayleyInjector


@dataclass
class SidecarConfig:
    hidden_size: int
    d_side: int = 384
    n_heads: int = 6
    chunk_size: int = 32
    window_size: int = 512
    sink_size: int = 4
    eviction_aware: bool = True
    use_so8: bool = True
    use_gdn: bool = True
    use_mli: bool = True
    use_wht: bool = True
    dual_read: bool = True
    injection_kind: str = "vector_cayley"  # "vector_cayley" | "post_norm_tanh" (A4 ablation)
    cayley_a_max: float = 0.50
    mli_seg_len: int = 32
    mli_top_k: int = 4
    mli_top_m: int = 4
    dual_tap: bool = False
    use_write_token_emb: bool = False
    normalize_input_rms: bool = True
    standardize_input_channels: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SidecarConfig":
        d = dict(data)
        d.setdefault("normalize_input_rms", False)
        d.setdefault("standardize_input_channels", False)
        return cls(**d)


@dataclass
class SidecarStreamingState:
    seen_tokens: int = 0
    fifo_buf: torch.Tensor | None = None  # [B, W, d_side] ring FIFO (384 KiB in BF16 for W=512, d=384)
    fifo_ptr: int = 0
    so8_state: SO8State | None = None
    gdn_state: GDNState | None = None

    def clone(self) -> "SidecarStreamingState":
        return SidecarStreamingState(
            seen_tokens=self.seen_tokens,
            fifo_buf=None if self.fifo_buf is None else self.fifo_buf.clone(),
            fifo_ptr=self.fifo_ptr,
            so8_state=None if self.so8_state is None else self.so8_state.clone(),
            gdn_state=None if self.gdn_state is None else self.gdn_state.clone(),
        )

    def persistent_bytes(self) -> int:
        total = 0
        if self.fifo_buf is not None:
            total += self.fifo_buf.numel() * self.fifo_buf.element_size()
        if self.so8_state is not None:
            total += self.so8_state.persistent_bytes()
        if self.gdn_state is not None:
            total += self.gdn_state.persistent_bytes()
        return total


class NoesisSidecar(nn.Module):
    """Complete external O(1)-VRAM memory sidecar (0 backbone modifications, <2% params).

    Architecture:
      tap_hidden -> down_proj (D -> 384)
        -> [Eviction FIFO (W tokens) if eviction_aware]
        -> Axis Z (SO(8), pure delta) + Axis W (GDN + Dual-Read + WHT-64 + Tier-3 MLI, pure delta)
        -> up_proj (384 -> D, ZERO-INITIALIZED -> 0-bit exact detach at step 0!)
        -> Vector-Cayley spherical injection into pre-final-norm residual (hard-masked 0 for t < W + S).
    """

    def __init__(self, cfg: SidecarConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.down_proj = nn.Linear(cfg.hidden_size, cfg.d_side, bias=False)
        self.write_down_proj: nn.Linear | None = (
            nn.Linear(cfg.hidden_size, cfg.d_side, bias=False) if cfg.dual_tap else None
        )
        self.emb_down_proj: nn.Linear | None = (
            nn.Linear(cfg.hidden_size, cfg.d_side, bias=False) if cfg.use_write_token_emb else None
        )
        self.axis_z: AxisZSO8 | None = AxisZSO8(d=cfg.d_side) if cfg.use_so8 else None
        self.axis_w: AxisWGDN | None = (
            AxisWGDN(
                d=cfg.d_side,
                n_heads=cfg.n_heads,
                chunk_size=cfg.chunk_size,
                dual_read=cfg.dual_read,
                use_wht=cfg.use_wht,
                use_mli=cfg.use_mli,
                mli_seg_len=cfg.mli_seg_len,
                mli_top_k=cfg.mli_top_k,
                mli_top_m=cfg.mli_top_m,
            )
            if cfg.use_gdn
            else None
        )
        self.up_proj = nn.Linear(cfg.d_side, cfg.hidden_size, bias=False)
        # Carbon CRITICAL-1: W_up zero-initialized -> 0-bit exact detach at init & non-zero step-0 grad!
        nn.init.zeros_(self.up_proj.weight)

        # Optional per-channel standardization buffers (neutralizes static massive-activation channels & DC bias; 0 streaming state!)
        if cfg.standardize_input_channels:
            self.register_buffer("in_q_mu", torch.zeros(cfg.hidden_size, dtype=torch.float32))
            self.register_buffer("in_q_inv_std", torch.ones(cfg.hidden_size, dtype=torch.float32))
            if cfg.dual_tap:
                self.register_buffer("in_w_mu", torch.zeros(cfg.hidden_size, dtype=torch.float32))
                self.register_buffer("in_w_inv_std", torch.ones(cfg.hidden_size, dtype=torch.float32))

        if cfg.injection_kind == "vector_cayley":
            self.injector: nn.Module = VectorCayleyInjector(a_max=cfg.cayley_a_max)
        elif cfg.injection_kind == "post_norm_tanh":
            self.injector = PostNormTanhGate(cfg.hidden_size)
        else:
            raise ValueError(f"Unknown injection_kind: {cfg.injection_kind}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _eviction_active_mask(self, t_start: int, seq_len: int, device: torch.device) -> torch.Tensor | None:
        """Carbon CRITICAL-2 & MAJOR-5: strict hard mask tilde_eta = 0 for t < W + S."""
        if not self.cfg.eviction_aware:
            return None
        threshold = self.cfg.window_size + self.cfg.sink_size
        pos = torch.arange(t_start, t_start + seq_len, device=device, dtype=torch.long)
        return (pos >= threshold).view(1, seq_len, 1)

    @staticmethod
    def _unit_rms_norm(x: torch.Tensor) -> torch.Tensor:
        """Parameter-free scale-invariant unit-RMS norm preventing gradient explosion on RMS~1500+ models (Gemma-3/Muse)."""
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    @torch.no_grad()
    def fit_input_standardization(
        self,
        q_hidden: torch.Tensor,
        w_hidden: torch.Tensor | None = None,
        max_seqs: int = 64,
    ) -> None:
        """Fits frozen per-channel (mu, inv_std) on train replay hidden states to neutralize massive activations."""
        if not self.cfg.standardize_input_channels:
            return
        dev = self.in_q_mu.device
        # Subsample every 4th token across up to max_seqs sequences (fast & exact statistics)
        q_sub = q_hidden[: min(max_seqs, q_hidden.shape[0]), ::4, :].float()
        q_mu = q_sub.mean(dim=(0, 1))
        q_std = q_sub.std(dim=(0, 1), unbiased=False).clamp(min=1e-2)
        self.in_q_mu.copy_(q_mu.to(dev))
        self.in_q_inv_std.copy_((1.0 / q_std).clamp(1e-4, 100.0).to(dev))

        if self.cfg.dual_tap and hasattr(self, "in_w_mu") and w_hidden is not None:
            w_sub = w_hidden[: min(max_seqs, w_hidden.shape[0]), ::4, :].float()
            w_mu = w_sub.mean(dim=(0, 1))
            w_std = w_sub.std(dim=(0, 1), unbiased=False).clamp(min=1e-2)
            self.in_w_mu.copy_(w_mu.to(dev))
            self.in_w_inv_std.copy_((1.0 / w_std).clamp(1e-4, 100.0).to(dev))

    def _proj_inputs(
        self,
        tap_hidden: torch.Tensor,
        write_tap_hidden: torch.Tensor | None,
        write_token_emb: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_dtype = self.down_proj.weight.dtype
        if self.cfg.standardize_input_channels and hasattr(self, "in_q_mu"):
            t_in = (tap_hidden.float() - self.in_q_mu) * self.in_q_inv_std
            if self.cfg.normalize_input_rms:
                t_in = self._unit_rms_norm(t_in)
        else:
            t_in = self._unit_rms_norm(tap_hidden) if self.cfg.normalize_input_rms else tap_hidden
        x_side = self.down_proj(t_in.to(w_dtype))

        if self.write_down_proj is not None and write_tap_hidden is not None:
            if self.cfg.standardize_input_channels and hasattr(self, "in_w_mu"):
                w_in = (write_tap_hidden.float() - self.in_w_mu) * self.in_w_inv_std
                if self.cfg.normalize_input_rms:
                    w_in = self._unit_rms_norm(w_in)
            else:
                w_in = self._unit_rms_norm(write_tap_hidden) if self.cfg.normalize_input_rms else write_tap_hidden
            x_write = self.write_down_proj(w_in.to(w_dtype))
        else:
            x_write = x_side
        if self.emb_down_proj is not None and write_token_emb is not None:
            e_in = self._unit_rms_norm(write_token_emb) if self.cfg.normalize_input_rms else write_token_emb
            x_write = x_write + self.emb_down_proj(e_in.to(w_dtype))
        return x_side, x_write

    def forward_sequence(
        self,
        tap_hidden: torch.Tensor,
        final_hidden: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        write_tap_hidden: torch.Tensor | None = None,
        write_token_emb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full-sequence forward (hidden replay training & exact parity oracle)."""
        B, T, _ = tap_hidden.shape
        x_side, x_write = self._proj_inputs(tap_hidden, write_tap_hidden, write_token_emb)

        delta_side = x_side.new_zeros(x_side.shape)
        if self.axis_z is not None:
            delta_z = self.axis_z.forward_sequence(
                x_side,
                window_size=self.cfg.window_size,
                sink_size=self.cfg.sink_size,
                eviction_aware=self.cfg.eviction_aware,
                x_write=x_write,
            )
            delta_side = delta_side + delta_z

        g_sal = x_side.new_zeros((B, T, 1))
        nce_loss = x_side.new_zeros(())
        if self.axis_w is not None:
            delta_w, g_sal, nce_loss = self.axis_w.forward_sequence(
                x_side,
                window_size=self.cfg.window_size,
                sink_size=self.cfg.sink_size,
                eviction_aware=self.cfg.eviction_aware,
                token_ids=token_ids,
                x_write=x_write,
            )
            delta_side = delta_side + delta_w

        y = self.up_proj(delta_side)
        active_mask = self._eviction_active_mask(0, T, tap_hidden.device)
        if isinstance(self.injector, VectorCayleyInjector):
            u_out, tilde_eta = self.injector(final_hidden, y, active_mask=active_mask, return_tilde_eta=True)
        else:
            u_out = self.injector(final_hidden, y, active_mask=active_mask)
            tilde_eta = y.float()
        angle_reg = getattr(self.injector, "last_angle_reg", None)
        if angle_reg is None:
            angle_reg = x_side.new_zeros(())

        return {
            "hidden": u_out,
            "tilde_eta": tilde_eta,
            "g_sal": g_sal,
            "nce_loss": nce_loss,
            "angle_reg": angle_reg,
        }

    def _fifo_push_and_pop(
        self,
        x_side: torch.Tensor,
        state: SidecarStreamingState,
    ) -> tuple[torch.Tensor | None, int, int]:
        """Pushes chunk x_side [B, C, d_side] into fixed W-token ring FIFO and returns evicted tokens.

        Returns:
            (evicted_x [B, E, d_side] or None, evicted_j_start, evicted_offset_in_chunk)
        """
        B, C, D = x_side.shape
        W = self.cfg.window_size
        t0 = state.seen_tokens

        if not self.cfg.eviction_aware or W <= 0:
            state.seen_tokens = t0 + C
            return x_side, t0, 0

        if state.fifo_buf is None:
            state.fifo_buf = torch.zeros((B, W, D), device=x_side.device, dtype=x_side.dtype)
            state.fifo_ptr = 0

        # Logical positions in this chunk are t in [t0 .. t0 + C - 1].
        # Evicted tokens correspond to t >= W, with j = t - W!
        first_evict_t = max(t0, W)
        if first_evict_t >= t0 + C:
            # No token evicted during this chunk; simply write chunk into FIFO
            end = state.fifo_ptr + C
            if end <= W:
                state.fifo_buf[:, state.fifo_ptr : end, :].copy_(x_side)
            else:
                first = W - state.fifo_ptr
                state.fifo_buf[:, state.fifo_ptr :, :].copy_(x_side[:, :first, :])
                state.fifo_buf[:, : C - first, :].copy_(x_side[:, first:, :])
            state.fifo_ptr = end % W
            state.seen_tokens = t0 + C
            return None, 0, C

        evict_off = first_evict_t - t0       # offset inside [0..C-1] where first eviction occurs
        n_evict = (t0 + C) - first_evict_t   # total evicted tokens in this chunk
        j_start = first_evict_t - W          # logical index of first evicted token

        # Assemble evicted tokens in exact chronological order [j_start .. j_start + n_evict - 1]:
        # Tokens with j < t0 are currently in fifo_buf; tokens with j >= t0 are inside x_side!
        n_from_fifo = min(n_evict, max(0, t0 - j_start))
        n_from_chunk = n_evict - n_from_fifo

        parts: list[torch.Tensor] = []
        if n_from_fifo > 0:
            # In fifo_buf, the oldest stored token `j_start` is at:
            # if t0 <= W, fifo holds [0..t0-1] starting at index 0 -> j_start is at index j_start.
            # if t0 > W, fifo holds [t0-W..t0-1] starting at fifo_ptr -> j_start = t0 - W is at fifo_ptr!
            start_idx = j_start if t0 <= W else state.fifo_ptr
            if start_idx + n_from_fifo <= W:
                parts.append(state.fifo_buf[:, start_idx : start_idx + n_from_fifo, :].clone())
            else:
                first = W - start_idx
                parts.append(
                    torch.cat(
                        [
                            state.fifo_buf[:, start_idx:, :],
                            state.fifo_buf[:, : n_from_fifo - first, :],
                        ],
                        dim=1,
                    ).clone()
                )
        if n_from_chunk > 0:
            # j = t0 .. t0 + n_from_chunk - 1 -> x_side[:, :n_from_chunk]
            parts.append(x_side[:, :n_from_chunk, :])

        evicted_x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

        # Now update fixed W-token ring FIFO with incoming x_side
        if C >= W:
            state.fifo_buf.copy_(x_side[:, -W:, :])
            state.fifo_ptr = 0
        else:
            end = state.fifo_ptr + C
            if end <= W:
                state.fifo_buf[:, state.fifo_ptr : end, :].copy_(x_side)
                state.fifo_ptr = end % W
            else:
                first = W - state.fifo_ptr
                state.fifo_buf[:, state.fifo_ptr :, :].copy_(x_side[:, :first, :])
                state.fifo_buf[:, : C - first, :].copy_(x_side[:, first:, :])
                state.fifo_ptr = C - first

        state.seen_tokens = t0 + C
        return evicted_x, j_start, evict_off

    @torch.no_grad()
    def forward_chunk(
        self,
        tap_hidden: torch.Tensor,
        final_hidden: torch.Tensor,
        state: SidecarStreamingState,
        write_tap_hidden: torch.Tensor | None = None,
        write_token_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact O(1)-VRAM streaming chunk forward matching forward_sequence (including dual-tap!)."""
        B, C, _ = tap_hidden.shape
        t0 = state.seen_tokens
        x_side, x_write = self._proj_inputs(tap_hidden, write_tap_hidden, write_token_emb)

        # Push write stream into W-token eviction FIFO so evicted tokens match forward_sequence bit-for-bit!
        evicted_x, j_start, evict_off = self._fifo_push_and_pop(x_write, state)

        delta_side = x_side.new_zeros(x_side.shape)
        if self.axis_z is not None:
            if state.so8_state is None:
                state.so8_state = SO8State()
            delta_z = self.axis_z.forward_chunk(
                chunk_len=C,
                batch_size=B,
                out_dtype=x_side.dtype,
                device=x_side.device,
                state=state.so8_state,
                evicted_x=evicted_x,
                evicted_j_start=j_start,
                evicted_offset_in_chunk=evict_off,
                sink_size=self.cfg.sink_size if self.cfg.eviction_aware else 0,
            )
            delta_side = delta_side + delta_z

        if self.axis_w is not None:
            if state.gdn_state is None:
                state.gdn_state = GDNState()
            delta_w = self.axis_w.forward_chunk(
                x_query=x_side,
                t_start=t0,
                state=state.gdn_state,
                evicted_x=evicted_x,
                evicted_j_start=j_start,
                evicted_offset_in_chunk=evict_off,
                window_size=self.cfg.window_size,
                sink_size=self.cfg.sink_size,
                eviction_aware=self.cfg.eviction_aware,
            )
            delta_side = delta_side + delta_w

        y = self.up_proj(delta_side)
        active_mask = self._eviction_active_mask(t0, C, tap_hidden.device)
        return self.injector(final_hidden, y, active_mask=active_mask)


class O1MemoryRuntime:
    """Non-invasive forward-hook runtime attaching NoesisSidecar + optional OnlineEvictedEngram to ANY frozen HF model.

    Guarantees:
      - Zero backbone weight modifications (0 Attention weights changed, 0 backbone grads).
      - Exact 0-bit detach when disabled, at init (W_up == 0), and for t < W + S.
      - Supports both single-tap and dual-tap (mid write layer + final query/injection layer).
    """

    def __init__(
        self,
        model: nn.Module,
        profile: ArchitectureProfile,
        sidecar: NoesisSidecar,
        engram: Any | None = None,
    ) -> None:
        self.model = model
        self.profile = profile
        self.sidecar = sidecar
        self.engram = engram

        self.enabled: bool = True
        self._paused: bool = False
        self.streaming_mode: bool = True
        self.state = SidecarStreamingState()
        self.engram_state: Any | None = None
        if self.engram is not None and hasattr(self.engram, "cfg"):
            from o1_engram_retrofit.engram.online_evicted import OnlineEvictedEngramState
            self.engram_state = OnlineEvictedEngramState(self.engram.cfg)

        self._captured_tap: torch.Tensor | None = None
        self._last_mid_h: torch.Tensor | None = None
        self._last_final_h: torch.Tensor | None = None
        self._chunk_pos: int = 0
        self._num_loops: int = max(1, int(getattr(profile, "num_loops", 1)))
        self._tap_loop_ctr: int = 0
        self._inj_loop_ctr: int = 0
        self._hooks: list[Any] = []

        self._attach_hooks()

    def _attach_hooks(self) -> None:
        tap_idx = self.profile.tap_layers[0] if self.profile.tap_layers else max(0, self.profile.num_layers - 1)
        inj_idx = self.profile.injection_layers[0] if self.profile.injection_layers else (self.profile.num_layers - 1)
        decoder_ml = resolve_module(self.model, self.profile.decoder_path)
        use_dual = bool(self.sidecar.cfg.dual_tap and tap_idx != inj_idx)

        def _tap_hook(_mod, _inp, out):
            if not self.enabled or self._paused:
                return out
            if self._num_loops > 1:
                self._tap_loop_ctr = (self._tap_loop_ctr + 1) % self._num_loops
                if self._tap_loop_ctr != 0:
                    return out
            h = out[0] if isinstance(out, tuple) else out
            self._captured_tap = h
            self._last_mid_h = h.detach()
            return out

        def _inj_hook(_mod, _inp, out):
            if not self.enabled or self._paused:
                return out
            if self._num_loops > 1:
                self._inj_loop_ctr = (self._inj_loop_ctr + 1) % self._num_loops
                if self._inj_loop_ctr != 0:
                    return out
            h = out[0] if isinstance(out, tuple) else out
            self._last_final_h = h.detach()
            tap_h = self._captured_tap if self._captured_tap is not None else h
            self._captured_tap = None

            if use_dual:
                if self.streaming_mode:
                    h_new = self.sidecar.forward_chunk(h, h, self.state, write_tap_hidden=tap_h)
                else:
                    h_new = self.sidecar.forward_sequence(h, h, write_tap_hidden=tap_h)["hidden"]
            else:
                if self.streaming_mode:
                    h_new = self.sidecar.forward_chunk(tap_h, h, self.state)
                else:
                    h_new = self.sidecar.forward_sequence(tap_h, h)["hidden"]

            if h_new is h:
                return out
            if isinstance(out, tuple):
                return (h_new,) + out[1:]
            return h_new

        if tap_idx == inj_idx:
            def _combined_hook(_mod, _inp, out):
                if not self.enabled or self._paused:
                    return out
                if self._num_loops > 1:
                    self._inj_loop_ctr = (self._inj_loop_ctr + 1) % self._num_loops
                    if self._inj_loop_ctr != 0:
                        return out
                h = out[0] if isinstance(out, tuple) else out
                self._last_final_h = h.detach()
                self._last_mid_h = None
                if self.streaming_mode:
                    h_new = self.sidecar.forward_chunk(h, h, self.state)
                else:
                    h_new = self.sidecar.forward_sequence(h, h)["hidden"]
                if h_new is h:
                    return out
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            self._hooks.append(decoder_ml[inj_idx].register_forward_hook(_combined_hook))
        else:
            self._hooks.append(decoder_ml[tap_idx].register_forward_hook(_tap_hook))
            self._hooks.append(decoder_ml[inj_idx].register_forward_hook(_inj_hook))

    def apply_engram_chunk(self, chunk_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Applies O(1)-VRAM Online Evicted Improved Engram on chunk logits (strictly 0-bit no-op when disabled or t < W+S)."""
        if not self.enabled or self._paused or self.engram is None or self.engram_state is None:
            return logits
        if hasattr(self.engram, "step_chunk"):
            return self.engram.step_chunk(
                chunk_ids=chunk_ids,
                logits=logits,
                state=self.engram_state,
                h_last=self._last_final_h,
                h_mid=self._last_mid_h,
            )
        return logits

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def set_chunk_position(self, pos: int, chunk_len: int) -> None:
        self._chunk_pos = pos

    def reset_state(self) -> None:
        self.state = SidecarStreamingState()
        self._captured_tap = None
        self._last_mid_h = None
        self._last_final_h = None
        self._tap_loop_ctr = 0
        self._inj_loop_ctr = 0
        if self.engram is not None:
            if hasattr(self.engram, "cfg"):
                from o1_engram_retrofit.engram.online_evicted import OnlineEvictedEngramState
                self.engram_state = OnlineEvictedEngramState(self.engram.cfg)
            elif hasattr(self.engram, "reset"):
                self.engram.reset()

    @contextmanager
    def pause_hooks(self):
        prev = self._paused
        self._paused = True
        try:
            yield
        finally:
            self._paused = prev

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def persistent_state_bytes(self) -> int:
        total = self.state.persistent_bytes()
        if self.engram_state is not None and hasattr(self.engram_state, "persistent_bytes"):
            total += int(self.engram_state.persistent_bytes())
        return total
