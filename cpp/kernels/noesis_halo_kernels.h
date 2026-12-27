// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
#pragma once

#include <stdint.h>

#if defined(_WIN32) && !defined(__MINGW32__)
#  ifdef NH_KERNELS_BUILD
#    define NH_KERNEL_API __declspec(dllexport)
#  else
#    define NH_KERNEL_API __declspec(dllimport)
#  endif
#else
#  define NH_KERNEL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum nh_dtype_code {
    NH_DTYPE_FP32 = 0,
    NH_DTYPE_FP16 = 1,
    NH_DTYPE_BF16 = 2,
};

// Returns 1 if CUDA kernels were compiled into this shared library, 0 otherwise.
NH_KERNEL_API int32_t nh_kernels_has_cuda(void);

// -------------------------------------------------------------------------
// 1. Fused 0-bit Frozen Backbone Dequantizers (CPU & CUDA)
// -------------------------------------------------------------------------
NH_KERNEL_API int32_t nh_dequant_fractional_q4_cpu(
        const uint8_t * packed,
        const void * scale,
        const void * offset,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t offset_dtype,
        int32_t out_dtype);

NH_KERNEL_API int32_t nh_dequant_int4_affine_cpu(
        const uint8_t * packed,
        const void * scale,
        const void * min_val,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t min_dtype,
        int32_t out_dtype);

NH_KERNEL_API int32_t nh_dequant_int8_sym_cpu(
        const int8_t * weight,
        const void * scale,
        void * out,
        int64_t N,
        int64_t K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t out_dtype);

NH_KERNEL_API int32_t nh_dequant_fractional_q4_cuda(
        const uint8_t * packed,
        const void * scale,
        const void * offset,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t offset_dtype,
        int32_t out_dtype,
        void * cuda_stream);

NH_KERNEL_API int32_t nh_dequant_int4_affine_cuda(
        const uint8_t * packed,
        const void * scale,
        const void * min_val,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t min_dtype,
        int32_t out_dtype,
        void * cuda_stream);

NH_KERNEL_API int32_t nh_dequant_int8_sym_cuda(
        const int8_t * weight,
        const void * scale,
        void * out,
        int64_t N,
        int64_t K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t out_dtype,
        void * cuda_stream);

// -------------------------------------------------------------------------
// 2. Fused Double-Householder SO(8) Scan (Forward, FP32, register-only O(T))
// -------------------------------------------------------------------------
NH_KERNEL_API int32_t nh_so8_scan_fwd_cpu(
        const float * u1,
        const float * u2,
        const float * h_init,
        float * h_seq,
        int64_t B,
        int64_t T,
        int64_t G);

NH_KERNEL_API int32_t nh_so8_scan_fwd_cuda(
        const float * u1,
        const float * u2,
        const float * h_init,
        float * h_seq,
        int64_t B,
        int64_t T,
        int64_t G,
        void * cuda_stream);

// -------------------------------------------------------------------------
// 3. Fused BOS-safe Causal EMA Scan (Forward + Exact Autograd Backward, FP32)
// -------------------------------------------------------------------------
NH_KERNEL_API int32_t nh_causal_ema_fwd_cpu(
        const float * x,
        const float * init_state,
        int32_t has_state,
        float lam,
        float * out,
        float * ema_prev,
        float * final_state,
        int64_t B,
        int64_t T,
        int64_t D);

NH_KERNEL_API int32_t nh_causal_ema_bwd_cpu(
        const float * grad_out,
        const float * grad_ema_prev,
        const float * grad_final_state,
        int32_t has_state,
        float lam,
        float * grad_x,
        float * grad_init_state,
        int64_t B,
        int64_t T,
        int64_t D);

NH_KERNEL_API int32_t nh_causal_ema_fwd_cuda(
        const float * x,
        const float * init_state,
        int32_t has_state,
        float lam,
        float * out,
        float * ema_prev,
        float * final_state,
        int64_t B,
        int64_t T,
        int64_t D,
        void * cuda_stream);

NH_KERNEL_API int32_t nh_causal_ema_bwd_cuda(
        const float * grad_out,
        const float * grad_ema_prev,
        const float * grad_final_state,
        int32_t has_state,
        float lam,
        float * grad_x,
        float * grad_init_state,
        int64_t B,
        int64_t T,
        int64_t D,
        void * cuda_stream);

#ifdef __cplusplus
}
#endif
