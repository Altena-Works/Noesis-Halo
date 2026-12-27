// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// Fused CPU (OpenMP/SIMD) & CUDA kernels for Noesis-Halo PyTorch runtime:
//   - Bit-exact 0-bit frozen backbone dequantizers (fractional_q4, int4_affine, int8_symmetric)
//   - Register-only Double-Householder SO(8) state scan
//   - BOS-safe Causal EMA forward + exact analytical backward

#define NH_KERNELS_BUILD
#include "noesis_halo_kernels.h"

#include <cmath>
#include <cstring>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif

namespace {

// --- IEEE 754 BF16 / FP16 bit-exact host converters (RNE) ---

static inline float bf16_to_f32_host(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float fp16_to_f32_host(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline uint16_t f32_to_fp16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp   = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        uint32_t shift = static_cast<uint32_t>(1 - exp);
        uint32_t full = mant | 0x00800000u;
        uint32_t sticky = ((full & ((1u << shift) - 1u)) != 0u) ? 1u : 0u;
        uint32_t shifted = (full >> shift) | sticky;
        if ((shifted & 0x00001000u) && ((shifted & 0x00002FFFu) != 0u)) {
            shifted += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (shifted >> 13));
    }
    if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    if ((mant & 0x00001000u) && ((mant & 0x00002FFFu) != 0u)) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp += 1;
        }
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline float load_scalar_host(const void * ptr, int64_t idx, int32_t dtype) {
    if (dtype == NH_DTYPE_FP32) return static_cast<const float *>(ptr)[idx];
    if (dtype == NH_DTYPE_BF16) return bf16_to_f32_host(static_cast<const uint16_t *>(ptr)[idx]);
    return fp16_to_f32_host(static_cast<const uint16_t *>(ptr)[idx]);
}

static inline void store_scalar_host(void * ptr, int64_t idx, float v, int32_t dtype) {
    if (dtype == NH_DTYPE_FP32) {
        static_cast<float *>(ptr)[idx] = v;
    } else if (dtype == NH_DTYPE_BF16) {
        static_cast<uint16_t *>(ptr)[idx] = f32_to_bf16_host(v);
    } else {
        static_cast<uint16_t *>(ptr)[idx] = f32_to_fp16_host(v);
    }
}

#ifdef __CUDACC__
__device__ __forceinline__ float load_scalar_dev(const void * ptr, int64_t idx, int32_t dtype) {
    if (dtype == NH_DTYPE_FP32) return static_cast<const float *>(ptr)[idx];
    if (dtype == NH_DTYPE_BF16) return __bfloat162float(static_cast<const __nv_bfloat16 *>(ptr)[idx]);
    return __half2float(static_cast<const __half *>(ptr)[idx]);
}

__device__ __forceinline__ void store_scalar_dev(void * ptr, int64_t idx, float v, int32_t dtype) {
    if (dtype == NH_DTYPE_FP32) {
        static_cast<float *>(ptr)[idx] = v;
    } else if (dtype == NH_DTYPE_BF16) {
        static_cast<__nv_bfloat16 *>(ptr)[idx] = __float2bfloat16_rn(v);
    } else {
        static_cast<__half *>(ptr)[idx] = __float2half_rn(v);
    }
}

__global__ void k_dequant_q4(
        const uint8_t * __restrict__ packed,
        const void * __restrict__ scale,
        const void * __restrict__ off_or_min,
        void * __restrict__ out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int64_t gs,
        int32_t scale_dtype,
        int32_t off_dtype,
        int32_t out_dtype,
        int32_t is_fractional) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = N * half_K;
    if (tid >= total) return;

    int64_t row = tid / half_K;
    int64_t col = tid - row * half_K;
    int64_t k0  = col * 2;
    uint8_t p   = packed[tid];
    float q_even = static_cast<float>(p & 0x0Fu);
    float q_odd  = static_cast<float>(p >> 4);

    int64_t g0 = k0 / gs;
    int64_t g1 = ((gs & 1) == 0) ? g0 : ((k0 + 1) / gs);
    int64_t gi0 = row * n_groups + g0;
    float s0 = load_scalar_dev(scale, gi0, scale_dtype);
    float o0 = load_scalar_dev(off_or_min, gi0, off_dtype);
    float s1 = s0;
    float o1 = o0;
    if (g1 != g0) {
        int64_t gi1 = row * n_groups + g1;
        s1 = load_scalar_dev(scale, gi1, scale_dtype);
        o1 = load_scalar_dev(off_or_min, gi1, off_dtype);
    }

    float w0 = is_fractional ? ((q_even + o0) * s0) : (q_even * s0 + o0);
    float w1 = is_fractional ? ((q_odd  + o1) * s1) : (q_odd  * s1 + o1);

    int64_t out_idx = tid * 2;
    store_scalar_dev(out, out_idx,     w0, out_dtype);
    store_scalar_dev(out, out_idx + 1, w1, out_dtype);
}

__global__ void k_dequant_int8_sym(
        const int8_t * __restrict__ weight,
        const void * __restrict__ scale,
        void * __restrict__ out,
        int64_t N,
        int64_t K,
        int64_t n_groups,
        int64_t gs,
        int32_t scale_dtype,
        int32_t out_dtype) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = N * K;
    if (tid >= total) return;

    int64_t row = tid / K;
    int64_t col = tid - row * K;
    int64_t g   = col / gs;
    float s = load_scalar_dev(scale, row * n_groups + g, scale_dtype);
    float w = static_cast<float>(weight[tid]) * s;
    store_scalar_dev(out, tid, w, out_dtype);
}

__global__ void k_so8_scan_fwd(
        const float * __restrict__ u1,
        const float * __restrict__ u2,
        const float * __restrict__ h_init,
        float * __restrict__ h_seq,
        int64_t B,
        int64_t T,
        int64_t G) {
    int64_t bg = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bg >= B * G) return;
    int64_t b = bg / G;
    int64_t g = bg - b * G;

    float h[8];
    const float * hi = h_init + bg * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = hi[i];

    for (int64_t t = 0; t < T; ++t) {
        int64_t off = ((b * T + t) * G + g) * 8;
        const float * p1 = u1 + off;
        const float * p2 = u2 + off;

        // First Householder reflection: h <- H(u1) h
        float sq1 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = p1[i];
            sq1 += v * v;
            dot1 += v * h[i];
        }
        if (sq1 > 1e-24f) {
            float coef1 = 2.0f * dot1 / sq1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) h[i] -= coef1 * p1[i];
        }

        // Second Householder reflection: h <- H(u2) h
        float sq2 = 0.0f;
        float dot2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = p2[i];
            sq2 += v * v;
            dot2 += v * h[i];
        }
        if (sq2 > 1e-24f) {
            float coef2 = 2.0f * dot2 / sq2;
            #pragma unroll
            for (int i = 0; i < 8; ++i) h[i] -= coef2 * p2[i];
        }

        float * ho = h_seq + off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ho[i] = h[i];
    }
}

__global__ void k_causal_ema_fwd(
        const float * __restrict__ x,
        const float * __restrict__ init_state,
        int32_t has_state,
        float lam,
        float * __restrict__ out,
        float * __restrict__ ema_prev,
        float * __restrict__ final_state,
        int64_t B,
        int64_t T,
        int64_t D) {
    int64_t bd = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bd >= B * D) return;
    int64_t b = bd / D;
    int64_t d = bd - b * D;
    const float one_m = 1.0f - lam;

    float st = 0.0f;
    for (int64_t t = 0; t < T; ++t) {
        int64_t idx = (b * T + t) * D + d;
        float xv = x[idx];
        if (t == 0) {
            if (has_state) {
                float prev = init_state[bd];
                ema_prev[idx] = prev;
                st = lam * prev + one_m * xv;
            } else {
                ema_prev[idx] = xv;
                st = xv;
            }
        } else {
            ema_prev[idx] = st;
            st = lam * st + one_m * xv;
        }
        out[idx] = st;
    }
    final_state[bd] = st;
}

__global__ void k_causal_ema_bwd(
        const float * __restrict__ grad_out,
        const float * __restrict__ grad_ema_prev,
        const float * __restrict__ grad_final_state,
        int32_t has_state,
        float lam,
        float * __restrict__ grad_x,
        float * __restrict__ grad_init_state,
        int64_t B,
        int64_t T,
        int64_t D) {
    int64_t bd = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bd >= B * D) return;
    int64_t b = bd / D;
    int64_t d = bd - b * D;
    const float one_m = 1.0f - lam;

    float g_st = (grad_final_state != nullptr) ? grad_final_state[bd] : 0.0f;
    for (int64_t t = T - 1; t >= 0; --t) {
        int64_t idx = (b * T + t) * D + d;
        float g_y = ((grad_out != nullptr) ? grad_out[idx] : 0.0f) + g_st;
        if (t + 1 < T && grad_ema_prev != nullptr) {
            g_y += grad_ema_prev[(b * T + (t + 1)) * D + d];
        }
        if (t == 0 && !has_state) {
            float g_ep0 = (grad_ema_prev != nullptr) ? grad_ema_prev[idx] : 0.0f;
            grad_x[idx] = g_y + g_ep0;
            g_st = 0.0f;
        } else {
            grad_x[idx] = one_m * g_y;
            g_st = lam * g_y;
        }
    }
    if (has_state && grad_init_state != nullptr) {
        float g_ep0 = (grad_ema_prev != nullptr) ? grad_ema_prev[(b * T) * D + d] : 0.0f;
        grad_init_state[bd] = g_st + g_ep0;
    }
}
#endif // __CUDACC__

} // namespace

extern "C" {

int32_t nh_kernels_has_cuda(void) {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

int32_t nh_dequant_fractional_q4_cpu(
        const uint8_t * packed,
        const void * scale,
        const void * offset,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t offset_dtype,
        int32_t out_dtype) {
    if (!packed || !scale || !offset || !out || N <= 0 || half_K <= 0 || n_groups <= 0) return -1;
    const int64_t K = half_K * 2;
    const int64_t gs = K / n_groups;
    const int64_t half_gs = gs / 2;
    const bool even_gs = ((gs & 1) == 0) && (gs * n_groups == K);

    #pragma omp parallel for schedule(static) if(N * half_K >= 65536)
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t * p_row = packed + r * half_K;
        const int64_t out_row = r * K;
        const int64_t g_base  = r * n_groups;
        if (even_gs) {
            for (int64_t g = 0; g < n_groups; ++g) {
                const float sc  = load_scalar_host(scale,  g_base + g, scale_dtype);
                const float off = load_scalar_host(offset, g_base + g, offset_dtype);
                const int64_t c0 = g * half_gs;
                const int64_t c1 = c0 + half_gs;
                for (int64_t c = c0; c < c1; ++c) {
                    const uint8_t p = p_row[c];
                    const float w0 = (static_cast<float>(p & 0x0Fu) + off) * sc;
                    const float w1 = (static_cast<float>(p >> 4)    + off) * sc;
                    store_scalar_host(out, out_row + c * 2,     w0, out_dtype);
                    store_scalar_host(out, out_row + c * 2 + 1, w1, out_dtype);
                }
            }
        } else {
            for (int64_t c = 0; c < half_K; ++c) {
                const uint8_t p = p_row[c];
                const int64_t g0 = (c * 2) / gs;
                const int64_t g1 = (c * 2 + 1) / gs;
                const float w0 = (static_cast<float>(p & 0x0Fu) + load_scalar_host(offset, g_base + g0, offset_dtype))
                               * load_scalar_host(scale, g_base + g0, scale_dtype);
                const float w1 = (static_cast<float>(p >> 4) + load_scalar_host(offset, g_base + g1, offset_dtype))
                               * load_scalar_host(scale, g_base + g1, scale_dtype);
                store_scalar_host(out, out_row + c * 2,     w0, out_dtype);
                store_scalar_host(out, out_row + c * 2 + 1, w1, out_dtype);
            }
        }
    }
    return 0;
}

int32_t nh_dequant_int4_affine_cpu(
        const uint8_t * packed,
        const void * scale,
        const void * min_val,
        void * out,
        int64_t N,
        int64_t half_K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t min_dtype,
        int32_t out_dtype) {
    if (!packed || !scale || !min_val || !out || N <= 0 || half_K <= 0 || n_groups <= 0) return -1;
    const int64_t K = half_K * 2;
    const int64_t gs = K / n_groups;
    const int64_t half_gs = gs / 2;
    const bool even_gs = ((gs & 1) == 0) && (gs * n_groups == K);

    #pragma omp parallel for schedule(static) if(N * half_K >= 65536)
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t * p_row = packed + r * half_K;
        const int64_t out_row = r * K;
        const int64_t g_base  = r * n_groups;
        if (even_gs) {
            for (int64_t g = 0; g < n_groups; ++g) {
                const float sc = load_scalar_host(scale,   g_base + g, scale_dtype);
                const float mn = load_scalar_host(min_val, g_base + g, min_dtype);
                const int64_t c0 = g * half_gs;
                const int64_t c1 = c0 + half_gs;
                for (int64_t c = c0; c < c1; ++c) {
                    const uint8_t p = p_row[c];
                    const float w0 = static_cast<float>(p & 0x0Fu) * sc + mn;
                    const float w1 = static_cast<float>(p >> 4)    * sc + mn;
                    store_scalar_host(out, out_row + c * 2,     w0, out_dtype);
                    store_scalar_host(out, out_row + c * 2 + 1, w1, out_dtype);
                }
            }
        } else {
            for (int64_t c = 0; c < half_K; ++c) {
                const uint8_t p = p_row[c];
                const int64_t g0 = (c * 2) / gs;
                const int64_t g1 = (c * 2 + 1) / gs;
                const float w0 = static_cast<float>(p & 0x0Fu) * load_scalar_host(scale, g_base + g0, scale_dtype)
                               + load_scalar_host(min_val, g_base + g0, min_dtype);
                const float w1 = static_cast<float>(p >> 4) * load_scalar_host(scale, g_base + g1, scale_dtype)
                               + load_scalar_host(min_val, g_base + g1, min_dtype);
                store_scalar_host(out, out_row + c * 2,     w0, out_dtype);
                store_scalar_host(out, out_row + c * 2 + 1, w1, out_dtype);
            }
        }
    }
    return 0;
}

int32_t nh_dequant_int8_sym_cpu(
        const int8_t * weight,
        const void * scale,
        void * out,
        int64_t N,
        int64_t K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t out_dtype) {
    if (!weight || !scale || !out || N <= 0 || K <= 0 || n_groups <= 0) return -1;
    const int64_t gs = K / n_groups;

    #pragma omp parallel for schedule(static) if(N * K >= 65536)
    for (int64_t r = 0; r < N; ++r) {
        const int8_t * w_row = weight + r * K;
        const int64_t out_row = r * K;
        const int64_t g_base = r * n_groups;
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = load_scalar_host(scale, g_base + g, scale_dtype);
            const int64_t c0 = g * gs;
            const int64_t c1 = (g + 1 == n_groups) ? K : (c0 + gs);
            for (int64_t c = c0; c < c1; ++c) {
                store_scalar_host(out, out_row + c, static_cast<float>(w_row[c]) * sc, out_dtype);
            }
        }
    }
    return 0;
}

int32_t nh_so8_scan_fwd_cpu(
        const float * u1,
        const float * u2,
        const float * h_init,
        float * h_seq,
        int64_t B,
        int64_t T,
        int64_t G) {
    if (!u1 || !u2 || !h_init || !h_seq || B <= 0 || G <= 0) return -1;
    if (T <= 0) return 0;

    #pragma omp parallel for schedule(static) if(B * G >= 32)
    for (int64_t bg = 0; bg < B * G; ++bg) {
        const int64_t b = bg / G;
        const int64_t g = bg - b * G;
        float h[8];
        std::memcpy(h, h_init + bg * 8, 8 * sizeof(float));

        for (int64_t t = 0; t < T; ++t) {
            const int64_t off = ((b * T + t) * G + g) * 8;
            const float * p1 = u1 + off;
            const float * p2 = u2 + off;

            float sq1 = 0.0f, dot1 = 0.0f;
            for (int i = 0; i < 8; ++i) { sq1 += p1[i] * p1[i]; dot1 += p1[i] * h[i]; }
            if (sq1 > 1e-24f) {
                const float c1 = 2.0f * dot1 / sq1;
                for (int i = 0; i < 8; ++i) h[i] -= c1 * p1[i];
            }

            float sq2 = 0.0f, dot2 = 0.0f;
            for (int i = 0; i < 8; ++i) { sq2 += p2[i] * p2[i]; dot2 += p2[i] * h[i]; }
            if (sq2 > 1e-24f) {
                const float c2 = 2.0f * dot2 / sq2;
                for (int i = 0; i < 8; ++i) h[i] -= c2 * p2[i];
            }

            std::memcpy(h_seq + off, h, 8 * sizeof(float));
        }
    }
    return 0;
}

int32_t nh_causal_ema_fwd_cpu(
        const float * x,
        const float * init_state,
        int32_t has_state,
        float lam,
        float * out,
        float * ema_prev,
        float * final_state,
        int64_t B,
        int64_t T,
        int64_t D) {
    if (!x || !out || !ema_prev || !final_state || B <= 0 || T <= 0 || D <= 0) return -1;
    const float one_m = 1.0f - lam;

    #pragma omp parallel for schedule(static) if(B * D >= 256)
    for (int64_t bd = 0; bd < B * D; ++bd) {
        const int64_t b = bd / D;
        const int64_t d = bd - b * D;
        float st = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t idx = (b * T + t) * D + d;
            const float xv = x[idx];
            if (t == 0) {
                if (has_state) {
                    const float prev = init_state[bd];
                    ema_prev[idx] = prev;
                    st = lam * prev + one_m * xv;
                } else {
                    ema_prev[idx] = xv;
                    st = xv;
                }
            } else {
                ema_prev[idx] = st;
                st = lam * st + one_m * xv;
            }
            out[idx] = st;
        }
        final_state[bd] = st;
    }
    return 0;
}

int32_t nh_causal_ema_bwd_cpu(
        const float * grad_out,
        const float * grad_ema_prev,
        const float * grad_final_state,
        int32_t has_state,
        float lam,
        float * grad_x,
        float * grad_init_state,
        int64_t B,
        int64_t T,
        int64_t D) {
    if (!grad_x || B <= 0 || T <= 0 || D <= 0) return -1;
    const float one_m = 1.0f - lam;

    #pragma omp parallel for schedule(static) if(B * D >= 256)
    for (int64_t bd = 0; bd < B * D; ++bd) {
        const int64_t b = bd / D;
        const int64_t d = bd - b * D;
        float g_st = (grad_final_state != nullptr) ? grad_final_state[bd] : 0.0f;
        for (int64_t t = T - 1; t >= 0; --t) {
            const int64_t idx = (b * T + t) * D + d;
            float g_y = ((grad_out != nullptr) ? grad_out[idx] : 0.0f) + g_st;
            if (t + 1 < T && grad_ema_prev != nullptr) {
                g_y += grad_ema_prev[(b * T + (t + 1)) * D + d];
            }
            if (t == 0 && !has_state) {
                const float g_ep0 = (grad_ema_prev != nullptr) ? grad_ema_prev[idx] : 0.0f;
                grad_x[idx] = g_y + g_ep0;
                g_st = 0.0f;
            } else {
                grad_x[idx] = one_m * g_y;
                g_st = lam * g_y;
            }
        }
        if (has_state && grad_init_state != nullptr) {
            const float g_ep0 = (grad_ema_prev != nullptr) ? grad_ema_prev[(b * T) * D + d] : 0.0f;
            grad_init_state[bd] = g_st + g_ep0;
        }
    }
    return 0;
}

int32_t nh_dequant_fractional_q4_cuda(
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
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!packed || !scale || !offset || !out || N <= 0 || half_K <= 0 || n_groups <= 0) return -1;
    const int64_t total = N * half_K;
    const int64_t gs = (half_K * 2) / n_groups;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dequant_q4<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        packed, scale, offset, out, N, half_K, n_groups, gs, scale_dtype, offset_dtype, out_dtype, 1);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)packed; (void)scale; (void)offset; (void)out; (void)N; (void)half_K;
    (void)n_groups; (void)scale_dtype; (void)offset_dtype; (void)out_dtype; (void)cuda_stream;
    return -99;
#endif
}

int32_t nh_dequant_int4_affine_cuda(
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
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!packed || !scale || !min_val || !out || N <= 0 || half_K <= 0 || n_groups <= 0) return -1;
    const int64_t total = N * half_K;
    const int64_t gs = (half_K * 2) / n_groups;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dequant_q4<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        packed, scale, min_val, out, N, half_K, n_groups, gs, scale_dtype, min_dtype, out_dtype, 0);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)packed; (void)scale; (void)min_val; (void)out; (void)N; (void)half_K;
    (void)n_groups; (void)scale_dtype; (void)min_dtype; (void)out_dtype; (void)cuda_stream;
    return -99;
#endif
}

int32_t nh_dequant_int8_sym_cuda(
        const int8_t * weight,
        const void * scale,
        void * out,
        int64_t N,
        int64_t K,
        int64_t n_groups,
        int32_t scale_dtype,
        int32_t out_dtype,
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!weight || !scale || !out || N <= 0 || K <= 0 || n_groups <= 0) return -1;
    const int64_t total = N * K;
    const int64_t gs = K / n_groups;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dequant_int8_sym<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        weight, scale, out, N, K, n_groups, gs, scale_dtype, out_dtype);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)weight; (void)scale; (void)out; (void)N; (void)K;
    (void)n_groups; (void)scale_dtype; (void)out_dtype; (void)cuda_stream;
    return -99;
#endif
}

int32_t nh_so8_scan_fwd_cuda(
        const float * u1,
        const float * u2,
        const float * h_init,
        float * h_seq,
        int64_t B,
        int64_t T,
        int64_t G,
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!u1 || !u2 || !h_init || !h_seq || B <= 0 || G <= 0) return -1;
    if (T <= 0) return 0;
    const int64_t total = B * G;
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_so8_scan_fwd<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        u1, u2, h_init, h_seq, B, T, G);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)u1; (void)u2; (void)h_init; (void)h_seq; (void)B; (void)T; (void)G; (void)cuda_stream;
    return -99;
#endif
}

int32_t nh_causal_ema_fwd_cuda(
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
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!x || !out || !ema_prev || !final_state || B <= 0 || T <= 0 || D <= 0) return -1;
    const int64_t total = B * D;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_causal_ema_fwd<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        x, init_state, has_state, lam, out, ema_prev, final_state, B, T, D);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)x; (void)init_state; (void)has_state; (void)lam; (void)out; (void)ema_prev;
    (void)final_state; (void)B; (void)T; (void)D; (void)cuda_stream;
    return -99;
#endif
}

int32_t nh_causal_ema_bwd_cuda(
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
        void * cuda_stream) {
#ifdef __CUDACC__
    if (!grad_x || B <= 0 || T <= 0 || D <= 0) return -1;
    const int64_t total = B * D;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_causal_ema_bwd<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        grad_out, grad_ema_prev, grad_final_state, has_state, lam, grad_x, grad_init_state, B, T, D);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
#else
    (void)grad_out; (void)grad_ema_prev; (void)grad_final_state; (void)has_state; (void)lam;
    (void)grad_x; (void)grad_init_state; (void)B; (void)T; (void)D; (void)cuda_stream;
    return -99;
#endif
}

} // extern "C"
