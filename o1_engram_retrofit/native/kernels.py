"""PyTorch-integrated C++/CUDA fused kernels for Noesis-Halo (`noesis_halo_kernels`).

Provides zero-intermediate-allocation fused kernels for:
  1. Frozen 0-bit backbone dequantizers: `fractional_q4`, `int4_affine`, `int8_symmetric` (CPU & CUDA).
  2. Double-Householder SO(8) forward scan (register-only O(T), CPU & CUDA).
  3. BOS-safe Causal EMA forward + exact analytical autograd backward (CPU & CUDA).
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from o1_engram_retrofit.native._loader import load_native_library

_DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_INIT = False
_HAS_CUDA_KERNELS = False


def get_kernels_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH, _LIB_INIT, _HAS_CUDA_KERNELS
    if _LIB_INIT:
        return _LIB
    _LIB_INIT = True
    lib, path = load_native_library("noesis_halo_kernels")
    _LIB_PATH = path
    if lib is None:
        _LIB = None
        return None

    c_vp = ctypes.c_void_p
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    lib.nh_kernels_has_cuda.argtypes = []
    lib.nh_kernels_has_cuda.restype = c_i32

    lib.nh_dequant_fractional_q4_cpu.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32, c_i32]
    lib.nh_dequant_fractional_q4_cpu.restype = c_i32
    lib.nh_dequant_int4_affine_cpu.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32, c_i32]
    lib.nh_dequant_int4_affine_cpu.restype = c_i32
    lib.nh_dequant_int8_sym_cpu.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32]
    lib.nh_dequant_int8_sym_cpu.restype = c_i32

    lib.nh_dequant_fractional_q4_cuda.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32, c_i32, c_vp]
    lib.nh_dequant_fractional_q4_cuda.restype = c_i32
    lib.nh_dequant_int4_affine_cuda.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32, c_i32, c_vp]
    lib.nh_dequant_int4_affine_cuda.restype = c_i32
    lib.nh_dequant_int8_sym_cuda.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i32, c_i32, c_vp]
    lib.nh_dequant_int8_sym_cuda.restype = c_i32

    lib.nh_so8_scan_fwd_cpu.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.nh_so8_scan_fwd_cpu.restype = c_i32
    lib.nh_so8_scan_fwd_cuda.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_vp]
    lib.nh_so8_scan_fwd_cuda.restype = c_i32

    lib.nh_causal_ema_fwd_cpu.argtypes = [c_vp, c_vp, c_i32, c_f32, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.nh_causal_ema_fwd_cpu.restype = c_i32
    lib.nh_causal_ema_bwd_cpu.argtypes = [c_vp, c_vp, c_vp, c_i32, c_f32, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.nh_causal_ema_bwd_cpu.restype = c_i32
    lib.nh_causal_ema_fwd_cuda.argtypes = [c_vp, c_vp, c_i32, c_f32, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_vp]
    lib.nh_causal_ema_fwd_cuda.restype = c_i32
    lib.nh_causal_ema_bwd_cuda.argtypes = [c_vp, c_vp, c_vp, c_i32, c_f32, c_vp, c_vp, c_i64, c_i64, c_i64, c_vp]
    lib.nh_causal_ema_bwd_cuda.restype = c_i32

    _HAS_CUDA_KERNELS = bool(lib.nh_kernels_has_cuda())
    _LIB = lib
    return _LIB


def kernels_available() -> bool:
    return get_kernels_lib() is not None


def kernels_cuda_available() -> bool:
    return get_kernels_lib() is not None and _HAS_CUDA_KERNELS


def _cuda_stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


def dequant_q4_native(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_off_or_min: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    is_fractional: bool,
) -> torch.Tensor | None:
    lib = get_kernels_lib()
    if lib is None:
        return None
    if weight_packed.dtype != torch.uint8:
        return None
    sc_code = _DTYPE_TO_CODE.get(weight_scale.dtype)
    of_code = _DTYPE_TO_CODE.get(weight_off_or_min.dtype)
    out_code = _DTYPE_TO_CODE.get(out_dtype)
    if sc_code is None or of_code is None or out_code is None:
        return None
    dev = weight_packed.device
    if dev.type == "cuda" and not _HAS_CUDA_KERNELS:
        return None
    if dev.type not in ("cpu", "cuda"):
        return None

    p = weight_packed.contiguous()
    s = weight_scale.contiguous()
    o = weight_off_or_min.contiguous()
    N, half_K = p.shape
    n_groups = s.shape[1]
    out = torch.empty((N, half_K * 2), device=dev, dtype=out_dtype)

    if dev.type == "cuda":
        fn = lib.nh_dequant_fractional_q4_cuda if is_fractional else lib.nh_dequant_int4_affine_cuda
        rc = fn(
            ctypes.c_void_p(p.data_ptr()),
            ctypes.c_void_p(s.data_ptr()),
            ctypes.c_void_p(o.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(N), int(half_K), int(n_groups),
            sc_code, of_code, out_code,
            _cuda_stream_ptr(dev),
        )
    else:
        fn = lib.nh_dequant_fractional_q4_cpu if is_fractional else lib.nh_dequant_int4_affine_cpu
        rc = fn(
            ctypes.c_void_p(p.data_ptr()),
            ctypes.c_void_p(s.data_ptr()),
            ctypes.c_void_p(o.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(N), int(half_K), int(n_groups),
            sc_code, of_code, out_code,
        )
    return out if rc == 0 else None


def dequant_int8_sym_native(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    lib = get_kernels_lib()
    if lib is None or weight.dtype != torch.int8:
        return None
    sc_code = _DTYPE_TO_CODE.get(weight_scale.dtype)
    out_code = _DTYPE_TO_CODE.get(out_dtype)
    if sc_code is None or out_code is None:
        return None
    dev = weight.device
    if dev.type == "cuda" and not _HAS_CUDA_KERNELS:
        return None
    if dev.type not in ("cpu", "cuda"):
        return None

    w = weight.contiguous()
    s = weight_scale.contiguous()
    N, K = w.shape
    n_groups = s.shape[1]
    out = torch.empty((N, K), device=dev, dtype=out_dtype)

    if dev.type == "cuda":
        rc = lib.nh_dequant_int8_sym_cuda(
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(s.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(N), int(K), int(n_groups),
            sc_code, out_code,
            _cuda_stream_ptr(dev),
        )
    else:
        rc = lib.nh_dequant_int8_sym_cpu(
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(s.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(N), int(K), int(n_groups),
            sc_code, out_code,
        )
    return out if rc == 0 else None


def so8_scan_fwd_native(
    u1: torch.Tensor,
    u2: torch.Tensor,
    h_init: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused register-only Double-Householder SO(8) forward scan (no-grad path)."""
    lib = get_kernels_lib()
    if lib is None:
        return None
    dev = u1.device
    if dev.type == "cuda" and not _HAS_CUDA_KERNELS:
        return None
    if dev.type not in ("cpu", "cuda"):
        return None

    B, T, G, _ = u1.shape
    if T == 0:
        return h_init.new_empty((B, 0, G, 8), dtype=torch.float32), h_init.float()

    u1_f = u1.float().contiguous()
    u2_f = u2.float().contiguous()
    hi_f = h_init.float().contiguous()
    h_seq = torch.empty((B, T, G, 8), device=dev, dtype=torch.float32)

    if dev.type == "cuda":
        rc = lib.nh_so8_scan_fwd_cuda(
            ctypes.c_void_p(u1_f.data_ptr()),
            ctypes.c_void_p(u2_f.data_ptr()),
            ctypes.c_void_p(hi_f.data_ptr()),
            ctypes.c_void_p(h_seq.data_ptr()),
            int(B), int(T), int(G),
            _cuda_stream_ptr(dev),
        )
    else:
        rc = lib.nh_so8_scan_fwd_cpu(
            ctypes.c_void_p(u1_f.data_ptr()),
            ctypes.c_void_p(u2_f.data_ptr()),
            ctypes.c_void_p(hi_f.data_ptr()),
            ctypes.c_void_p(h_seq.data_ptr()),
            int(B), int(T), int(G),
        )
    if rc != 0:
        return None
    return h_seq, h_seq[:, -1, :, :]


class _NativeCausalEMAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_f: torch.Tensor,
        state_f: torch.Tensor | None,
        lam: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = get_kernels_lib()
        assert lib is not None
        dev = x_f.device
        B, T, D = x_f.shape
        xc = x_f.contiguous()
        has_state = 1 if state_f is not None else 0
        sc = state_f.contiguous() if state_f is not None else None

        out = torch.empty((B, T, D), device=dev, dtype=torch.float32)
        ema_prev = torch.empty((B, T, D), device=dev, dtype=torch.float32)
        final_st = torch.empty((B, 1, D), device=dev, dtype=torch.float32)

        s_ptr = ctypes.c_void_p(sc.data_ptr()) if sc is not None else ctypes.c_void_p(0)
        if dev.type == "cuda":
            rc = lib.nh_causal_ema_fwd_cuda(
                ctypes.c_void_p(xc.data_ptr()), s_ptr, has_state, float(lam),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(ema_prev.data_ptr()),
                ctypes.c_void_p(final_st.data_ptr()),
                int(B), int(T), int(D),
                _cuda_stream_ptr(dev),
            )
        else:
            rc = lib.nh_causal_ema_fwd_cpu(
                ctypes.c_void_p(xc.data_ptr()), s_ptr, has_state, float(lam),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(ema_prev.data_ptr()),
                ctypes.c_void_p(final_st.data_ptr()),
                int(B), int(T), int(D),
            )
        if rc != 0:
            raise RuntimeError(f"nh_causal_ema_fwd failed with code {rc}")
        ctx.lam = float(lam)
        ctx.has_state = has_state
        ctx.shape = (B, T, D)
        ctx.device = dev
        return out, ema_prev, final_st

    @staticmethod
    def backward(ctx, grad_out, grad_ema_prev, grad_final_st):
        lib = get_kernels_lib()
        assert lib is not None
        B, T, D = ctx.shape
        dev = ctx.device
        go = grad_out.float().contiguous() if grad_out is not None else None
        ge = grad_ema_prev.float().contiguous() if grad_ema_prev is not None else None
        gf = grad_final_st.float().contiguous() if grad_final_st is not None else None

        grad_x = torch.empty((B, T, D), device=dev, dtype=torch.float32)
        grad_st = torch.empty((B, 1, D), device=dev, dtype=torch.float32) if ctx.has_state else None

        go_p = ctypes.c_void_p(go.data_ptr()) if go is not None else ctypes.c_void_p(0)
        ge_p = ctypes.c_void_p(ge.data_ptr()) if ge is not None else ctypes.c_void_p(0)
        gf_p = ctypes.c_void_p(gf.data_ptr()) if gf is not None else ctypes.c_void_p(0)
        gs_p = ctypes.c_void_p(grad_st.data_ptr()) if grad_st is not None else ctypes.c_void_p(0)

        if dev.type == "cuda":
            rc = lib.nh_causal_ema_bwd_cuda(
                go_p, ge_p, gf_p, ctx.has_state, ctx.lam,
                ctypes.c_void_p(grad_x.data_ptr()), gs_p,
                int(B), int(T), int(D),
                _cuda_stream_ptr(dev),
            )
        else:
            rc = lib.nh_causal_ema_bwd_cpu(
                go_p, ge_p, gf_p, ctx.has_state, ctx.lam,
                ctypes.c_void_p(grad_x.data_ptr()), gs_p,
                int(B), int(T), int(D),
            )
        if rc != 0:
            raise RuntimeError(f"nh_causal_ema_bwd failed with code {rc}")
        return grad_x, grad_st, None


def causal_ema_native(
    x: torch.Tensor,
    lam: float = 0.75,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    lib = get_kernels_lib()
    if lib is None:
        return None
    dev = x.device
    if dev.type == "cuda" and not _HAS_CUDA_KERNELS:
        return None
    if dev.type not in ("cpu", "cuda"):
        return None
    x_f = x.float()
    s_f = None if state is None else state[:, :1, :].float()
    out_f, prev_f, st_f = _NativeCausalEMAFn.apply(x_f, s_f, float(lam))
    return out_f.to(x.dtype), prev_f.to(x.dtype), st_f.to(x.dtype)
