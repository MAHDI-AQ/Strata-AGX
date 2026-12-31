// src/agx/cuda/vision_graph_pipeline_vit.cu - Fixed-Resolution ViT CUDA Graph Capture,
// Constant-Memory ULDC RoPE Frequency LUT & Zero-Copy Pinned Output Pipeline
// (`STRATA_VIT_CUDA_GRAPH=1`, `STRATA_VISION_ZERO_COPY_OUT=1`, `STRATA_VISION_PIPELINE_DEPTH=2`).
//
// Compiled ONLY into `strata_vit_own` (never with `-use_fast_math`, never globbed into
// `strata_kernels`). Zero register spills (`STACK=0`, `LOCAL=0`) on both `sm_86` and `sm_89`.
//
// Key guarantees:
//   - Eliminates ~224M per-frame `powf()` calls in `k_qkv_rope` via 1-cycle `__constant__`
//     `ULDC`/`LDC` frequency table uploaded once outside capture with stream-0 visibility sync.
//   - Dedicated `cudaStreamNonBlocking` `vit_stream` + 4-slot LRU `cudaGraphExec_t` cache keyed
//     by `(pw, ph, N, kRows, fp8_mode, fa2_active, round_out, d_patch_in, d_x, d_out)`.
//   - Warmup-then-capture lifecycle: 1st frame of a shape runs stream-direct to warm BLAS/FA2
//     workspaces (zero wasted work); 2nd frame captures into `cudaGraphExec_t` + launches;
//     subsequent frames launch via a single `cudaGraphLaunch()`.
//   - Fail-closed capture recovery: any unsupported path falls back cleanly to stream-direct.
//   - Zero-copy D2H bypass (`skip_host_d2h`) keeps `d_out` on device for same-GPU CUDA IPC or
//     direct SHM DMA; otherwise uses reusable portable pinned D2H slab.
//   - Anti-Xid teardown guarding `cudaErrorCudartUnloading` and synchronizing `vit_stream` first.

#include "strata/agx/vision_graph_pipeline.hpp"
#include "strata/agx/vit_fa2_hd72.hpp"
#include "strata/agx/vit_fp8_kgrp128.hpp"
#include "strata/agx/vit_int8_imma_sm86.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::agx {

#if (defined(STRATA_AGX_VIT_FP8_KGRP128) || defined(STRATA_AGX_EXT)) && !defined(STRATA_VIT_HIP)
// Forward declarations for fused K_GRP=128 prequant helpers defined in vit_fp8_kgrp128_vit.cu
// (keeps public vit_fp8_kgrp128.hpp and env.hpp untouched).
bool vit_fp8_kgrp128_fused_prequant_enabled() noexcept;
bool vit_fp8_kgrp128_is_registered(int device, const void* key_ptr, int N, int K) noexcept;
uint64_t vit_fp8_kgrp128_scratch_epoch(int device) noexcept;
bool vit_fp8_kgrp128_acquire_prequant_scratch(int device, const void* key_ptr,
                                              int M, int N, int K, void* stream,
                                              uint8_t** out_act_e4m3,
                                              float** out_act_scale,
                                              int* out_k_pad,
                                              int* out_n_grp) noexcept;
#else
inline bool vit_fp8_kgrp128_fused_prequant_enabled() noexcept { return false; }
inline bool vit_fp8_kgrp128_is_registered(int, const void*, int, int) noexcept { return false; }
inline uint64_t vit_fp8_kgrp128_scratch_epoch(int) noexcept { return 0ull; }
inline bool vit_fp8_kgrp128_acquire_prequant_scratch(int, const void*, int, int, int, void*,
                                                     uint8_t**, float**, int*, int*) noexcept {
    return false;
}
#endif

#if defined(STRATA_AGX_VIT_INT8_IMMA_SM86) && !defined(STRATA_VIT_HIP)
uint64_t vit_int8_imma_sm86_scratch_epoch(int device) noexcept;
#else
inline uint64_t vit_int8_imma_sm86_scratch_epoch(int) noexcept { return 0ull; }
#endif

#if (defined(STRATA_AGX_VIT_FA2_HD72) || defined(STRATA_AGX_EXT)) && !defined(STRATA_VIT_HIP)
uint64_t vit_fp8_fa2_hd72_scratch_epoch(int device) noexcept;
#else
inline uint64_t vit_fp8_fa2_hd72_scratch_epoch(int) noexcept { return 0ull; }
#endif

#if defined(STRATA_AGX_VULCAN_VIT_FP8) && !defined(STRATA_VIT_HIP)
uint64_t vulcan_vit_fp8_scratch_epoch(int device) noexcept;
#else
inline uint64_t vulcan_vit_fp8_scratch_epoch(int) noexcept { return 0ull; }
#endif

namespace {

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedCudaDevice(int target) noexcept {
        if (target < 0) return;
        const cudaError_t gd = cudaGetDevice(&prev);
        if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) return;
        if (gd != cudaSuccess) {
            prev = -1;
            (void) cudaGetLastError();
        }
        if (prev == target) {
            ok = true;
            return;
        }
        if (cudaSetDevice(target) == cudaSuccess) {
            switched = true;
            ok = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
            (void) cudaGetLastError();
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

enum MatKind : int {
    kMatF32  = 0,
    kMatF16  = 1,
    kMatBF16 = 2,
    kMatBH   = 3,
    kMatHF   = 4,
};

constexpr int kSoftmaxThreads    = 256;
constexpr int kSoftmaxRegMaxCols = 4096;  // Cap register-resident softmax at PER<=16 (0 B ptxas reg-spills on sm_86/sm_89)

__constant__ float c_vit_rope_freq_lut[kVisionGraphMaxQuarterDim];

__device__ __forceinline__ float vg_f16_clamp(float v) noexcept {
    return fmaxf(-65504.0f, fminf(65504.0f, v));
}

__device__ __forceinline__ uint16_t vg_f_to_bf16(float f) noexcept {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint16_t vg_f_to_f16bits(float f) noexcept {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ void vg_store_kind(void* out, size_t i, float v, int kind) noexcept {
    if (kind == kMatF32) static_cast<float*>(out)[i] = v;
    else if (kind == kMatF16) static_cast<uint16_t*>(out)[i] = vg_f_to_f16bits(v);
    else if (kind == kMatBH) static_cast<uint16_t*>(out)[i] = vg_f_to_f16bits(__uint_as_float(static_cast<uint32_t>(vg_f_to_bf16(v)) << 16));
    else if (kind == kMatHF) static_cast<uint16_t*>(out)[i] = vg_f_to_f16bits(vg_f16_clamp(v));
    else static_cast<uint16_t*>(out)[i] = vg_f_to_bf16(v);
}

// 0-ULP round-trip helper matching vg_store_kind + k_vit_fp8_quant_kgrp128_kernel 16-bit unpack.
__device__ __forceinline__ float vg_round_kind_f32(float v, int kind) noexcept {
    if (kind == kMatHF)   return __half2float(__float2half_rn(vg_f16_clamp(v)));
    if (kind == kMatF16)  return __half2float(__float2half_rn(v));
    if (kind == kMatBH)   return __half2float(__float2half_rn(__uint_as_float(static_cast<uint32_t>(vg_f_to_bf16(v)) << 16)));
    if (kind == kMatBF16) return __uint_as_float(static_cast<uint32_t>(vg_f_to_bf16(v)) << 16);
    return v;
}

__device__ __forceinline__ float vg_gelu_tanh(float x) noexcept {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ uint16_t vg_cvt_2f32_to_e4m3x2_sat(float a, float b) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const float fa = isfinite(a) ? a : 0.0f;
    const float fb = isfinite(b) ? b : 0.0f;
    uint16_t out = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(fa), "f"(fb));
    return out;
#else
    (void) a; (void) b;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t vg_cvt_4f32_to_e4m3x4_sat(float a0, float a1, float a2, float a3) noexcept {
    const uint16_t lo = vg_cvt_2f32_to_e4m3x2_sat(a0, a1);
    const uint16_t hi = vg_cvt_2f32_to_e4m3x2_sat(a2, a3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float vg_warp_max(float v) noexcept {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float vg_block_sum(float v) noexcept {
    __shared__ float red[32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nw = (static_cast<int>(blockDim.x) + 31) >> 5;
    v = (lane < nw) ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(256, 4)
k_vg_patch_post(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos,
                int G, int pw, int ph, int nbx, int D) {
    const int t  = static_cast<int>(blockIdx.x);
    const int b  = t >> 2;
    const int r  = t & 3;
    const int ty = 2 * (b / nbx) + (r >> 1);
    const int tx = 2 * (b % nbx) + (r & 1);
    float sfx = static_cast<float>(pw) / static_cast<float>(G);
    float sfy = static_cast<float>(ph) / static_cast<float>(G);
    if (pw > 1 && G > 1) sfx = static_cast<float>(pw - 1) / static_cast<float>(G - 1);
    if (ph > 1 && G > 1) sfy = static_cast<float>(ph - 1) / static_cast<float>(G - 1);
    const float fy = static_cast<float>(ty) / sfy;
    const float fx = static_cast<float>(tx) / sfx;
    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1));
    y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1));
    x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(fy - static_cast<float>(y0), 1.0f));
    const float dx = fmaxf(0.0f, fminf(fx - static_cast<float>(x0), 1.0f));
    const float* a  = pos + (static_cast<size_t>(y0) * G + x0) * D;
    const float* bb = pos + (static_cast<size_t>(y0) * G + x1) * D;
    const float* c  = pos + (static_cast<size_t>(y1) * G + x0) * D;
    const float* d  = pos + (static_cast<size_t>(y1) * G + x1) * D;
    float* xr = x + static_cast<size_t>(t) * D;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        xr[i] += bias[i] + (a[i] * (1.0f - dx) * (1.0f - dy) + bb[i] * dx * (1.0f - dy) +
                            c[i] * (1.0f - dx) * dy + d[i] * dx * dy);
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
               float eps, int D, void* __restrict__ out, int kind) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * D;
    float s = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) s += xr[i];
    const float mean = vg_block_sum(s) / static_cast<float>(D);
    float v = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float scale = rsqrtf(vg_block_sum(v) / static_cast<float>(D) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        vg_store_kind(out, static_cast<size_t>(blockIdx.x) * D + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
    }
}

/// Fused LayerNorm + K_GRP=128 E4M3 producer quantizer (`STRATA_VIT_FP8_FUSED_PREQUANT=1`, sm_89+).
/// Uses exact 256-thread mean/var reductions matching `k_vg_layernorm` (0-ULP `mean`/`scale`), then
/// assigns 1 warp = 1 K_GRP=128 group (`32 lanes x 4 elems/lane`, 0 extra SMEM, 0 extra barriers)
/// with exact `0x00` tail zero-pad `[D .. K_pad - 1]` and group-major `dst_scale[g * rows + r]`.
__global__ void __launch_bounds__(256, 4)
k_vg_layernorm_kgrp128_e4m3(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ b, float eps, int rows, int D,
                            int K_pad, int n_grp, int kind,
                            uint8_t* __restrict__ dst_e4m3, float* __restrict__ dst_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * D;
    float s = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) s += xr[i];
    const float mean = vg_block_sum(s) / static_cast<float>(D);
    float v = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float scale = rsqrtf(vg_block_sum(v) / static_cast<float>(D) + eps);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_e4m3 + static_cast<size_t>(r) * K_pad);
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w)  & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(b)  & 15u) == 0u);

    for (int g = warp; g < n_grp; g += 8) {
        const int k = g * kVitFp8KGrpSize + (lane << 2);
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (k + 4 <= D) {
            if (vec4_ok) {
                const float4 xv = *reinterpret_cast<const float4*>(xr + k);
                const float4 wv = *reinterpret_cast<const float4*>(w + k);
                const float4 bv = *reinterpret_cast<const float4*>(b + k);
                f0 = vg_round_kind_f32((xv.x - mean) * scale * wv.x + bv.x, kind);
                f1 = vg_round_kind_f32((xv.y - mean) * scale * wv.y + bv.y, kind);
                f2 = vg_round_kind_f32((xv.z - mean) * scale * wv.z + bv.z, kind);
                f3 = vg_round_kind_f32((xv.w - mean) * scale * wv.w + bv.w, kind);
            } else {
                f0 = vg_round_kind_f32((xr[k + 0] - mean) * scale * w[k + 0] + b[k + 0], kind);
                f1 = vg_round_kind_f32((xr[k + 1] - mean) * scale * w[k + 1] + b[k + 1], kind);
                f2 = vg_round_kind_f32((xr[k + 2] - mean) * scale * w[k + 2] + b[k + 2], kind);
                f3 = vg_round_kind_f32((xr[k + 3] - mean) * scale * w[k + 3] + b[k + 3], kind);
            }
        } else if (k < D) {
            if (k + 0 < D) f0 = vg_round_kind_f32((xr[k + 0] - mean) * scale * w[k + 0] + b[k + 0], kind);
            if (k + 1 < D) f1 = vg_round_kind_f32((xr[k + 1] - mean) * scale * w[k + 1] + b[k + 1], kind);
            if (k + 2 < D) f2 = vg_round_kind_f32((xr[k + 2] - mean) * scale * w[k + 2] + b[k + 2], kind);
            if (k + 3 < D) f3 = vg_round_kind_f32((xr[k + 3] - mean) * scale * w[k + 3] + b[k + 3], kind);
        }

        float mx = 0.0f;
        if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
        if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
        if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
        if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
        mx = vg_warp_max(mx);

        const float sc  = (mx > 1e-30f) ? (mx * (1.0f / kVitFp8E4M3Max)) : 0.0f;
        const float inv = (mx > 1e-30f) ? (kVitFp8E4M3Max / mx) : 0.0f;
        if (lane == 0) {
            dst_scale[static_cast<size_t>(g) * rows + r] = sc;
        }
        const int out_idx4 = (g << 5) + lane;
        if (k < D) {
            drow4[out_idx4] = vg_cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
        } else {
            drow4[out_idx4] = 0u;
        }
    }
#else
    (void) x; (void) w; (void) b; (void) eps; (void) rows; (void) D;
    (void) K_pad; (void) n_grp; (void) kind; (void) dst_e4m3; (void) dst_scale;
#endif
}

/// Zero-`powf()` QKV bias + 2D RoPE kernel: preloads `c_vit_rope_freq_lut[0..23]` via
/// compile-time immediate constant loads into `__shared__ float s_freq[24]` once per CTA
/// (0 lane-divergent `LDC[R*]`, 0 B ptxas reg-spills on `sm_86;sm_89`).
__global__ void __launch_bounds__(256, 4)
k_vg_qkv_rope_uldc(const float* __restrict__ y, const float* __restrict__ bias,
                   int row0, int nbx, int heads, int hd, float qscale,
                   uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    __shared__ float s_freq[kVisionGraphMaxQuarterDim];
    if (threadIdx.x == 0u) {
#pragma unroll
        for (int idx = 0; idx < kVisionGraphMaxQuarterDim; ++idx) {
            s_freq[idx] = c_vit_rope_freq_lut[idx];
        }
    }
    __syncthreads();

    const int t       = row0 + static_cast<int>(blockIdx.x);
    const int D       = heads * hd;
    const int half    = hd >> 1;
    const int quarter = hd >> 2;
    const int b       = t >> 2;
    const int r       = t & 3;
    const int ty      = 2 * (b / nbx) + (r >> 1);
    const int tx      = 2 * (b % nbx) + (r & 1);
    const float* yr   = y + static_cast<size_t>(blockIdx.x) * 3u * static_cast<size_t>(D);
    const int total_pairs = 2 * heads * half;
    for (int i = static_cast<int>(threadIdx.x); i < total_pairs; i += static_cast<int>(blockDim.x)) {
        const int part = i / (heads * half);
        const int rem  = i % (heads * half);
        const int h    = rem / half;
        const int j    = rem % half;
        const int base = part * D + h * hd;
        const float a  = yr[base + j] + bias[base + j];
        const float c  = yr[base + j + half] + bias[base + j + half];
        const int qj   = (j < quarter) ? j : (j - quarter);
        const float freq = s_freq[qj];
        float sn = 0.0f, cs = 1.0f;
        sincosf(static_cast<float>(j < quarter ? ty : tx) * freq, &sn, &cs);
        uint16_t* dst = (part == 0 ? q : k) + static_cast<size_t>(t) * D + h * hd;
        const float sc = (part == 0) ? qscale : 1.0f;
        dst[j]        = vg_f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = vg_f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = static_cast<int>(threadIdx.x); e < D; e += static_cast<int>(blockDim.x)) {
        v[static_cast<size_t>(t) * D + e] = vg_f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_cast(const float* __restrict__ x, size_t n, void* __restrict__ out, int kind) {
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        vg_store_kind(out, i, x[i], kind);
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_add_bias_res(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ b, int D) {
    float* xr = x + static_cast<size_t>(blockIdx.x) * D;
    const float* yr = y + static_cast<size_t>(blockIdx.x) * D;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        xr[i] += yr[i] + b[i];
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_add_bias(float* __restrict__ y, const float* __restrict__ b, int D) {
    float* yr = y + static_cast<size_t>(blockIdx.x) * D;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        yr[i] += b[i];
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_bias_gelu_cast(const float* __restrict__ y, const float* __restrict__ b, int F,
                    void* __restrict__ out, int kind) {
    const float* yr = y + static_cast<size_t>(blockIdx.x) * F;
    for (int i = static_cast<int>(threadIdx.x); i < F; i += static_cast<int>(blockDim.x)) {
        const float g = vg_gelu_tanh(yr[i] + b[i]);
        vg_store_kind(out, static_cast<size_t>(blockIdx.x) * F + i, g, kind);
    }
}

/// Fused Bias+GELU + K_GRP=128 E4M3 producer quantizer (`STRATA_VIT_FP8_FUSED_PREQUANT=1`, sm_89+).
/// Grid: `dim3(n_grp, (rows + 7) / 8)`, Block: 256 (8 warps = 8 rows per CTA, 1 warp = 128 elems),
/// 0 B SMEM, 0 `__syncthreads()`, 8x L1 bias reuse, coalesced group-major `dst_scale[g * rows + r]`,
/// exact Prime-269 `0x00` zero-padding `[F .. K_pad - 1]` (e.g. `4304 -> 4352`), 0-ULP parity vs
/// `k_vg_bias_gelu_cast` + `k_vit_fp8_quant_kgrp128_kernel`.
__global__ void __launch_bounds__(256, 4)
k_vg_bias_gelu_kgrp128_e4m3(const float* __restrict__ y, const float* __restrict__ b,
                            int rows, int F, int K_pad, int kind,
                            uint8_t* __restrict__ dst_e4m3, float* __restrict__ dst_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int g    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;

    const int k = g * kVitFp8KGrpSize + (lane << 2);
    const float* yr = y + static_cast<size_t>(r) * F;
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_e4m3 + static_cast<size_t>(r) * K_pad);
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(b)  & 15u) == 0u);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (k + 4 <= F) {
        if (vec4_ok) {
            const float4 yv = *reinterpret_cast<const float4*>(yr + k);
            const float4 bv = *reinterpret_cast<const float4*>(b + k);
            f0 = vg_round_kind_f32(vg_gelu_tanh(yv.x + bv.x), kind);
            f1 = vg_round_kind_f32(vg_gelu_tanh(yv.y + bv.y), kind);
            f2 = vg_round_kind_f32(vg_gelu_tanh(yv.z + bv.z), kind);
            f3 = vg_round_kind_f32(vg_gelu_tanh(yv.w + bv.w), kind);
        } else {
            f0 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 0] + b[k + 0]), kind);
            f1 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 1] + b[k + 1]), kind);
            f2 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 2] + b[k + 2]), kind);
            f3 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 3] + b[k + 3]), kind);
        }
    } else if (k < F) {
        if (k + 0 < F) f0 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 0] + b[k + 0]), kind);
        if (k + 1 < F) f1 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 1] + b[k + 1]), kind);
        if (k + 2 < F) f2 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 2] + b[k + 2]), kind);
        if (k + 3 < F) f3 = vg_round_kind_f32(vg_gelu_tanh(yr[k + 3] + b[k + 3]), kind);
    }

    float mx = 0.0f;
    if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
    if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
    if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
    if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
    mx = vg_warp_max(mx);

    const float sc  = (mx > 1e-30f) ? (mx * (1.0f / kVitFp8E4M3Max)) : 0.0f;
    const float inv = (mx > 1e-30f) ? (kVitFp8E4M3Max / mx) : 0.0f;
    if (lane == 0) {
        dst_scale[static_cast<size_t>(g) * rows + r] = sc;
    }

    const int out_idx4 = (g << 5) + lane;
    if (k < F) {
        drow4[out_idx4] = vg_cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    } else {
        drow4[out_idx4] = 0u;
    }
#else
    (void) y; (void) b; (void) rows; (void) F; (void) K_pad; (void) kind;
    (void) dst_e4m3; (void) dst_scale;
#endif
}

__global__ void __launch_bounds__(256, 4)
k_vg_round(float* __restrict__ x, size_t n, int kind) {
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const float v = x[i];
        x[i] = (kind == kMatF16) ? __half2float(__float2half_rn(v))
                                 : __uint_as_float(static_cast<uint32_t>(vg_f_to_bf16(v)) << 16);
    }
}

__global__ void __launch_bounds__(256, 4)
k_vg_dequant_q8_0_f16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    const size_t total = n_blocks * 32u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        const size_t blk = i >> 5;
        const size_t q   = i & 31u;
        const uint8_t* bp = src + blk * 34u;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t v = static_cast<int8_t>(bp[2u + q]);
        dst[i] = vg_f_to_f16bits(d * static_cast<float>(v));
    }
}

template <int T, int PER>
__global__ void __launch_bounds__(T)
k_vg_softmax_rows(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + static_cast<size_t>(blockIdx.x) * ld;
    __shared__ float red[32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int nw   = (static_cast<int>(blockDim.x) + 31) >> 5;
    float v[PER];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = static_cast<int>(threadIdx.x) + k * T;
        v[k] = (j < n) ? __half2float(__ushort_as_half(s[j])) : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = (lane < nw) ? red[lane] : -FLT_MAX;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = static_cast<int>(threadIdx.x) + k * T;
        v[k] = (j < n) ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = (lane < nw) ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = static_cast<int>(threadIdx.x) + k * T;
        if (j < n) s[j] = vg_f_to_f16bits(v[k] * inv);
    }
}

__global__ void __launch_bounds__(kSoftmaxThreads)
k_vg_softmax_rows_long(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + static_cast<size_t>(blockIdx.x) * ld;
    __shared__ float red[32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int nw   = (static_cast<int>(blockDim.x) + 31) >> 5;
    float m = -FLT_MAX;
    for (int j = static_cast<int>(threadIdx.x); j < n; j += static_cast<int>(blockDim.x)) {
        m = fmaxf(m, __half2float(__ushort_as_half(s[j])));
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = (lane < nw) ? red[lane] : -FLT_MAX;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    float sum = 0.0f;
    for (int j = static_cast<int>(threadIdx.x); j < n; j += static_cast<int>(blockDim.x)) {
        sum += expf(__half2float(__ushort_as_half(s[j])) - m);
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = (lane < nw) ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.0f / sum;
    for (int j = static_cast<int>(threadIdx.x); j < n; j += static_cast<int>(blockDim.x)) {
        s[j] = vg_f_to_f16bits(expf(__half2float(__ushort_as_half(s[j])) - m) * inv);
    }
}

inline int vg_blocks_for(size_t n, int per = 256) noexcept {
    return static_cast<int>(std::min<size_t>((n + static_cast<size_t>(per) - 1u) / static_cast<size_t>(per), 65535u));
}

inline cudaDataType_t vg_dtype(int kind) noexcept {
    if (kind == kMatF32) return CUDA_R_32F;
    if (kind == kMatF16 || kind == kMatBH || kind == kMatHF) return CUDA_R_16F;
    return CUDA_R_16BF;
}

inline void vg_softmax_rows(uint16_t* S, int n, int ld, int rows, cudaStream_t st) noexcept {
    if (n <= 128) k_vg_softmax_rows<64, 2><<<rows, 64, 0, st>>>(S, n, ld);
    else if (n <= 512) k_vg_softmax_rows<64, 8><<<rows, 64, 0, st>>>(S, n, ld);
    else if (n <= 1024) k_vg_softmax_rows<128, 8><<<rows, 128, 0, st>>>(S, n, ld);
    else k_vg_softmax_rows<256, 16><<<rows, 256, 0, st>>>(S, n, ld);
}

inline size_t vg_padded(size_t n, int n_pad) noexcept {
    const size_t p = (n_pad != 0) ? static_cast<size_t>(n_pad) : (n > 16384u ? 64u : 8u);
    return ((n + p - 1u) / p) * p;
}

inline int vg_align_for(size_t n, int q_align) noexcept {
    return (q_align != 0) ? q_align : (n > 16384u ? 64 : 1);
}

bool vg_gemm_on_stream(const VisionGraphTowerDesc& td, cublasHandle_t blas, cudaStream_t st,
                       const VisionGraphMatDesc& w, const void* A, int M, void* y,
                       cudaDataType_t kind_a, std::string& err) noexcept {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    bool done = false;
    if (kind_a != CUDA_R_32F) {
        if (!w.is_q8 && td.fp8_gemm != nullptr) {
            done = td.fp8_gemm(td.device, w.ptr, A, kind_a == CUDA_R_16BF,
                               M, w.rows, w.cols, static_cast<float*>(y), err, static_cast<void*>(st));
        } else if (!w.is_q8 && strata::agx::vit_fp8_kgrp128_active(td.device)) {
            done = strata::agx::vit_fp8_kgrp128_gemm(
                td.device, w.ptr, A,
                (kind_a == CUDA_R_16BF) ? strata::agx::kVitFp8SrcBF16 : strata::agx::kVitFp8SrcF16,
                M, w.rows, w.cols, static_cast<float*>(y), err, static_cast<void*>(st));
        } else if (strata::agx::vit_int8_imma_sm86_active(td.device)) {
            // Supports BOTH compact Q8_0 weights (skipping k_vg_dequant_q8_0_f16) and F16/BF16 weights on sm_86/sm_89.
            done = strata::agx::vit_int8_imma_sm86_gemm(
                td.device, w.ptr, A,
                (kind_a == CUDA_R_16BF) ? strata::agx::kVitInt8SrcBF16 : strata::agx::kVitInt8SrcF16,
                M, w.rows, w.cols, static_cast<float*>(y), err, static_cast<void*>(st));
        }
    }
    if (!done) {
        const void* wp = w.ptr;
        if (w.is_q8) {
            const size_t n = static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols);
            k_vg_dequant_q8_0_f16<<<vg_blocks_for(n), 256, 0, st>>>(
                static_cast<const uint8_t*>(w.ptr), td.d_q8_f16, n / 32u);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("vision_graph_pipeline: Q8_0 dequant failed: ") + cudaGetErrorString(e);
                return false;
            }
            wp = td.d_q8_f16;
        }
        const cublasStatus_t s = cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols,
            &alpha, wp, kind_a, w.cols, A, kind_a, w.cols,
            &beta, y, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) {
            err = "vision_graph_pipeline: cuBLAS GEMM failed (status " + std::to_string(static_cast<int>(s)) + ")";
            return false;
        }
    }
    if (td.round_out && w.kind != kMatF32) {
        const size_t n = static_cast<size_t>(M) * static_cast<size_t>(w.rows);
        k_vg_round<<<vg_blocks_for(n), 256, 0, st>>>(static_cast<float*>(y), n, w.kind);
    }
    return true;
}

bool vg_layernorm_gemm_on_stream(const VisionGraphTowerDesc& td, cublasHandle_t blas, cudaStream_t st,
                                 const float* x_in, const float* ln_w, const float* ln_b,
                                 int D, int rows, uint16_t* a16,
                                 const VisionGraphMatDesc& w, float* y_out,
                                 bool fused_prequant_on, std::string& err) noexcept {
    const cudaDataType_t kind_a = vg_dtype(w.kind);
    if (fused_prequant_on && !w.is_q8 && td.fp8_gemm == nullptr &&
        kind_a != CUDA_R_32F && w.cols == D &&
        (reinterpret_cast<uintptr_t>(y_out) & 7u) == 0u) {
        uint8_t* d_act_e4m3 = nullptr;
        float*   d_act_scale = nullptr;
        int      k_pad = 0;
        int      n_grp = 0;
        if (strata::agx::vit_fp8_kgrp128_acquire_prequant_scratch(
                td.device, w.ptr, rows, w.rows, w.cols, static_cast<void*>(st),
                &d_act_e4m3, &d_act_scale, &k_pad, &n_grp)) {
            k_vg_layernorm_kgrp128_e4m3<<<rows, 256, 0, st>>>(
                x_in, ln_w, ln_b, td.eps, rows, D, k_pad, n_grp, w.kind, d_act_e4m3, d_act_scale);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                err = std::string("vision_graph_pipeline: fused layernorm kgrp128 launch failed: ") + cudaGetErrorString(le);
                return false;
            }
            std::string pq_err;
            if (strata::agx::vit_fp8_kgrp128_gemm_only_prequant(
                    td.device, w.ptr, rows, w.rows, w.cols, y_out, pq_err, static_cast<void*>(st))) {
                if (td.round_out && w.kind != kMatF32) {
                    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(w.rows);
                    k_vg_round<<<vg_blocks_for(n), 256, 0, st>>>(y_out, n, w.kind);
                }
                return true;
            }
            if (!pq_err.empty()) {
                err = pq_err;
                return false;
            }
            // Soft fallback: preserve exact a16 materialization before running vg_gemm_on_stream.
        }
    }
    k_vg_layernorm<<<rows, 256, 0, st>>>(x_in, ln_w, ln_b, td.eps, D, a16, w.kind);
    return vg_gemm_on_stream(td, blas, st, w, a16, rows, y_out, kind_a, err);
}

bool vg_bias_gelu_gemm_on_stream(const VisionGraphTowerDesc& td, cublasHandle_t blas, cudaStream_t st,
                                 const float* y_in, const float* bias, int F, int rows, uint16_t* d_f16,
                                 const VisionGraphMatDesc& w, float* y_out,
                                 bool fused_prequant_on, std::string& err) noexcept {
    const cudaDataType_t kind_a = vg_dtype(w.kind);
    if (fused_prequant_on && !w.is_q8 && td.fp8_gemm == nullptr &&
        kind_a != CUDA_R_32F && w.cols == F &&
        (reinterpret_cast<uintptr_t>(y_out) & 7u) == 0u) {
        uint8_t* d_act_e4m3 = nullptr;
        float*   d_act_scale = nullptr;
        int      k_pad = 0;
        int      n_grp = 0;
        if (strata::agx::vit_fp8_kgrp128_acquire_prequant_scratch(
                td.device, w.ptr, rows, w.rows, w.cols, static_cast<void*>(st),
                &d_act_e4m3, &d_act_scale, &k_pad, &n_grp)) {
            const dim3 qgrid(static_cast<unsigned>(n_grp), static_cast<unsigned>((rows + 7) / 8));
            k_vg_bias_gelu_kgrp128_e4m3<<<qgrid, 256, 0, st>>>(
                y_in, bias, rows, F, k_pad, w.kind, d_act_e4m3, d_act_scale);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                err = std::string("vision_graph_pipeline: fused bias_gelu kgrp128 launch failed: ") + cudaGetErrorString(le);
                return false;
            }
            std::string pq_err;
            if (strata::agx::vit_fp8_kgrp128_gemm_only_prequant(
                    td.device, w.ptr, rows, w.rows, w.cols, y_out, pq_err, static_cast<void*>(st))) {
                if (td.round_out && w.kind != kMatF32) {
                    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(w.rows);
                    k_vg_round<<<vg_blocks_for(n), 256, 0, st>>>(y_out, n, w.kind);
                }
                return true;
            }
            if (!pq_err.empty()) {
                err = pq_err;
                return false;
            }
            // Soft fallback: preserve exact d_f16 materialization before running vg_gemm_on_stream.
        }
    }
    k_vg_bias_gelu_cast<<<rows, 256, 0, st>>>(y_in, bias, F, d_f16, w.kind);
    return vg_gemm_on_stream(td, blas, st, w, d_f16, rows, y_out, kind_a, err);
}

bool vg_bgemm_on_stream(cublasHandle_t blas, bool ta, bool tb, int m, int n, int k,
                        const void* A, cudaDataType_t at, int lda, long long sa,
                        const void* B, cudaDataType_t bt, int ldb, long long sb,
                        void* C, cudaDataType_t ct, int ldc, long long sc,
                        int batch, std::string& err) noexcept {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t s = cublasGemmStridedBatchedEx(
        blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
        m, n, k, &alpha, A, at, lda, sa, B, bt, ldb, sb, &beta, C, ct, ldc, sc,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) {
        err = "vision_graph_pipeline: batched cuBLAS GEMM failed (status " + std::to_string(static_cast<int>(s)) + ")";
        return false;
    }
    return true;
}

bool vg_emit_tower_ops(const VisionGraphTowerDesc& td, cublasHandle_t blas, cudaStream_t st,
                       const float* d_patch_in, int pw, int ph, int nbx,
                       bool fa2_active, bool fused_prequant_on, std::string& err) noexcept {
    const int P  = td.patch;
    const int D  = td.width;
    const int H  = td.heads;
    const int HD = td.head_dim;
    const int F  = td.ffn;
    const int N  = pw * ph;
    const int K0 = 3 * P * P;
    const int R  = td.k_rows;

    // 1. Patch embedding (FP16 K_HF Tensor-Core GEMM with kFp16 TEX input or cast, FP32 fallback) + bias + pos.
    const bool use_pw16 = (td.patch_w_f16 != nullptr) && (td.patch_in_f16 || K0 <= D);
    VisionGraphMatDesc pw_w{};
    pw_w.ptr  = use_pw16 ? static_cast<const void*>(td.patch_w_f16) : static_cast<const void*>(td.patch_w);
    pw_w.kind = use_pw16 ? kMatHF : kMatF32;
    pw_w.rows = D;
    pw_w.cols = K0;
    const void* pw_in = static_cast<const void*>(d_patch_in);
    if (use_pw16 && !td.patch_in_f16) {
        const size_t n_in = static_cast<size_t>(N) * static_cast<size_t>(K0);
        k_vg_cast<<<vg_blocks_for(n_in), 256, 0, st>>>(d_patch_in, n_in, td.d_q16, kMatHF);
        pw_in = static_cast<const void*>(td.d_q16);
    }
    if (!vg_gemm_on_stream(td, blas, st, pw_w, pw_in, N, td.d_x, use_pw16 ? CUDA_R_16F : CUDA_R_32F, err)) return false;
    k_vg_patch_post<<<N, 256, 0, st>>>(td.d_x, td.patch_b, td.pos, td.pos_grid, pw, ph, nbx, D);

    const float kq_scale = 1.0f / sqrtf(static_cast<float>(HD));
    uint16_t* const a16  = td.d_a;

    // 2. ViT transformer layers.
    for (int il = 0; il < td.n_layers; ++il) {
        const VisionGraphLayerDesc& L = td.layers[il];
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            if (!vg_layernorm_gemm_on_stream(td, blas, st,
                                             td.d_x + static_cast<size_t>(r0) * D, L.ln1_w, L.ln1_b,
                                             D, rows, a16, L.qkv, td.d_y, fused_prequant_on, err)) {
                return false;
            }
            k_vg_qkv_rope_uldc<<<rows, 256, 0, st>>>(
                td.d_y, L.qkv_b, r0, nbx, H, HD, kq_scale, td.d_q16, td.d_k16, td.d_v16);
        }

        bool fa2_wrote_16 = false;
        if (fa2_active) {
            if (!strata::agx::vit_fa2_hd72_dispatch_layer_f16(
                    td.device, il, td.n_layers, L.o.kind,
                    td.d_q16, td.d_k16, td.d_v16, td.d_ctx, N, H, D, 1.0f,
                    static_cast<void*>(st), fa2_wrote_16, err)) {
                return false;
            }
        } else {
            const int Np = static_cast<int>(vg_padded(static_cast<size_t>(N), td.n_pad));
            int QC = static_cast<int>(std::max<size_t>(
                1u, std::min<size_t>(static_cast<size_t>(N), td.sp_elems / (static_cast<size_t>(H) * Np))));
            const int qa = vg_align_for(static_cast<size_t>(N), td.q_align);
            if (qa > 1 && QC < N && QC >= qa) QC -= QC % qa;
            for (int q0 = 0; q0 < N; q0 += QC) {
                const int qc = std::min(QC, N - q0);
                if (!vg_bgemm_on_stream(blas, true, false, N, qc, HD,
                                        td.d_k16, CUDA_R_16F, D, HD,
                                        td.d_q16 + static_cast<size_t>(q0) * D, CUDA_R_16F, D, HD,
                                        td.d_S, CUDA_R_16F, Np, static_cast<long long>(qc) * Np, H, err)) {
                    return false;
                }
                if (N <= kSoftmaxRegMaxCols) vg_softmax_rows(td.d_S, N, Np, H * qc, st);
                else k_vg_softmax_rows_long<<<H * qc, kSoftmaxThreads, 0, st>>>(td.d_S, N, Np);
                if (!vg_bgemm_on_stream(blas, false, false, HD, qc, N,
                                        td.d_v16, CUDA_R_16F, D, HD,
                                        td.d_S, CUDA_R_16F, Np, static_cast<long long>(qc) * Np,
                                        td.d_ctx + static_cast<size_t>(q0) * D, CUDA_R_32F, D, HD, H, err)) {
                    return false;
                }
            }
        }

        const uint16_t* const ctx16 = reinterpret_cast<const uint16_t*>(td.d_ctx);
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            const void* o_in = a16;
            if (fa2_wrote_16) {
                // FA2 epilogue wrote direct F16/HF/BF16 into d_ctx -> skip k_vg_cast (deletes 27+ launches).
                o_in = ctx16 + static_cast<size_t>(r0) * D;
            } else {
                k_vg_cast<<<vg_blocks_for(static_cast<size_t>(rows) * D), 256, 0, st>>>(
                    td.d_ctx + static_cast<size_t>(r0) * D, static_cast<size_t>(rows) * D, a16, L.o.kind);
            }
            if (!vg_gemm_on_stream(td, blas, st, L.o, o_in, rows, td.d_y, vg_dtype(L.o.kind), err)) return false;
            k_vg_add_bias_res<<<rows, 256, 0, st>>>(td.d_x + static_cast<size_t>(r0) * D, td.d_y, L.o_b, D);
        }

        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            if (!vg_layernorm_gemm_on_stream(td, blas, st,
                                             td.d_x + static_cast<size_t>(r0) * D, L.ln2_w, L.ln2_b,
                                             D, rows, a16, L.up, td.d_y, fused_prequant_on, err)) {
                return false;
            }
            if (!vg_bias_gelu_gemm_on_stream(td, blas, st,
                                             td.d_y, L.up_b, F, rows, td.d_f16,
                                             L.down, td.d_y, fused_prequant_on, err)) {
                return false;
            }
            k_vg_add_bias_res<<<rows, 256, 0, st>>>(td.d_x + static_cast<size_t>(r0) * D, td.d_y, L.down_b, D);
        }
    }

    // 3. Post-LayerNorm + 2x2 patch merger projector -> td.d_out.
    const int M  = N / 4;
    const int RM = std::max(1, R / 4);
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rows = std::min(RM, M - r0);
        // DO NOT fuse post_ln -> td.mm0: post_ln emits (rows*4 x D=1152) while td.mm0 consumes (rows x 4D=4608).
        k_vg_layernorm<<<rows * 4, 256, 0, st>>>(
            td.d_x + static_cast<size_t>(r0) * 4u * D, td.post_w, td.post_b, td.eps, D, a16, td.mm0.kind);
        if (!vg_gemm_on_stream(td, blas, st, td.mm0, a16, rows, td.d_y, vg_dtype(td.mm0.kind), err)) return false;
        if (!vg_bias_gelu_gemm_on_stream(td, blas, st,
                                         td.d_y, td.mm0_b, td.merger_hidden, rows, td.d_f16,
                                         td.mm2, td.d_out + static_cast<size_t>(r0) * td.out_dim,
                                         fused_prequant_on, err)) {
            return false;
        }
        k_vg_add_bias<<<rows, 256, 0, st>>>(td.d_out + static_cast<size_t>(r0) * td.out_dim, td.mm2_b, td.out_dim);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vision_graph_pipeline: kernel launch error: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

struct VisionGraphPipelineCtx {
    std::mutex mu;
    int device = 0;
    cudaStream_t vit_stream = nullptr;
    cudaEvent_t  stream0_fence_ev = nullptr;

    VisionGraphLruTracker<kVisionGraphLruCapacity> lru{};
    std::array<cudaGraphExec_t, kVisionGraphLruCapacity> graph_execs{};
    bool has_work_sig = false;
    VisionGraphWorkBufSig work_sig{};
    bool has_kgrp128_sig = false;
    bool kgrp128_fused_prequant = false;
    uint64_t kgrp128_scratch_epoch = 0;
    uint64_t int8_imma_scratch_epoch = 0;
    uint64_t fp8_fa2_scratch_epoch = 0;
    uint64_t vulcan_fp8_scratch_epoch = 0;

    bool  rope_lut_ready = false;
    float rope_lut_theta_scale = 0.0f;
    int   rope_lut_hd = 0;

    float* d_ctx_alt = nullptr;
    size_t d_ctx_alt_cap = 0;

    float* h_pinned_out = nullptr;
    size_t h_pinned_out_cap = 0;

    VisionGraphPipelineStats stats{};

    bool init(int dev) noexcept {
        device = dev;
        ScopedCudaDevice dev_guard(device);
        if (!dev_guard.ok) return false;
        cudaError_t e = cudaSuccess;
        if (vision_low_prio_stream_enabled()) {
            int least_prio = 0, greatest_prio = 0;
            if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
                e = cudaStreamCreateWithPriority(&vit_stream, cudaStreamNonBlocking, least_prio);
            } else {
                (void) cudaGetLastError();
                e = cudaStreamCreateWithFlags(&vit_stream, cudaStreamNonBlocking);
            }
        } else {
            e = cudaStreamCreateWithFlags(&vit_stream, cudaStreamNonBlocking);
        }
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&stream0_fence_ev, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            if (stream0_fence_ev != nullptr) { (void) cudaEventDestroy(stream0_fence_ev); stream0_fence_ev = nullptr; }
            if (vit_stream != nullptr) { (void) cudaStreamDestroy(vit_stream); vit_stream = nullptr; }
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool ensure_rope_lut_locked(float theta_scale, int head_dim, std::string& err) noexcept {
        if (rope_lut_ready && rope_lut_theta_scale == theta_scale && rope_lut_hd == head_dim) {
            return true;
        }
        float h_lut[kVisionGraphMaxQuarterDim]{};
        int quarter = 0;
        if (!vision_build_rope_freq_table(theta_scale, head_dim, h_lut, quarter)) {
            err = "vision_graph_pipeline: invalid head_dim for RoPE frequency LUT";
            return false;
        }
        cudaError_t e = cudaMemcpyToSymbol(c_vit_rope_freq_lut, h_lut, sizeof(h_lut));
        // Mandatory stream-0 sync so cudaStreamNonBlocking vit_stream sees __constant__ immediately.
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
        if (e != cudaSuccess) {
            err = std::string("vision_graph_pipeline: RoPE constant LUT upload failed: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        rope_lut_ready = true;
        rope_lut_theta_scale = theta_scale;
        rope_lut_hd = head_dim;
        ++stats.rope_lut_uploads;
        return true;
    }

    bool ensure_pinned_out_locked(size_t n_floats, std::string& err) noexcept {
        if (h_pinned_out != nullptr && h_pinned_out_cap >= n_floats) return true;
        if (h_pinned_out != nullptr) {
            if (vit_stream != nullptr) (void) cudaStreamSynchronize(vit_stream);
            (void) cudaFreeHost(h_pinned_out);
            h_pinned_out = nullptr;
            h_pinned_out_cap = 0;
        }
        void* p = nullptr;
        const cudaError_t e = cudaHostAlloc(&p, n_floats * sizeof(float), cudaHostAllocPortable);
        if (e != cudaSuccess) {
            err = std::string("vision_graph_pipeline: pinned D2H alloc failed: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        h_pinned_out = static_cast<float*>(p);
        h_pinned_out_cap = n_floats;
        return true;
    }

    void teardown() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        ScopedCudaDevice dev_guard(device);
        if (!dev_guard.ok) {
            lru.invalidate_all();
            has_work_sig = false;
            has_kgrp128_sig = false;
            kgrp128_fused_prequant = false;
            kgrp128_scratch_epoch = 0;
            int8_imma_scratch_epoch = 0;
            fp8_fa2_scratch_epoch = 0;
            vulcan_fp8_scratch_epoch = 0;
            return;
        }

        if (vit_stream != nullptr) (void) cudaStreamSynchronize(vit_stream);
        for (auto& gx : graph_execs) {
            if (gx != nullptr) {
                (void) cudaGraphExecDestroy(gx);
                gx = nullptr;
            }
        }
        lru.invalidate_all();
        has_work_sig = false;
        has_kgrp128_sig = false;
        kgrp128_fused_prequant = false;
        kgrp128_scratch_epoch = 0;
        int8_imma_scratch_epoch = 0;
        fp8_fa2_scratch_epoch = 0;
        vulcan_fp8_scratch_epoch = 0;

        if (d_ctx_alt != nullptr) { (void) cudaFree(d_ctx_alt); d_ctx_alt = nullptr; d_ctx_alt_cap = 0; }
        if (h_pinned_out != nullptr) { (void) cudaFreeHost(h_pinned_out); h_pinned_out = nullptr; h_pinned_out_cap = 0; }
        strata::agx::vit_fp8_fa2_hd72_release_device(device);
        strata::agx::vit_fp8_kgrp128_release_device(device);
        strata::agx::vit_int8_imma_sm86_release_device(device);
        if (stream0_fence_ev != nullptr) { (void) cudaEventDestroy(stream0_fence_ev); stream0_fence_ev = nullptr; }
        if (vit_stream != nullptr) { (void) cudaStreamDestroy(vit_stream); vit_stream = nullptr; }
        (void) cudaGetLastError();
    }
};

VisionGraphPipelineCtx* vision_graph_pipeline_create(int device) noexcept {
    auto* ctx = new (std::nothrow) VisionGraphPipelineCtx();
    if (ctx == nullptr) return nullptr;
    if (!ctx->init(device)) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void vision_graph_pipeline_destroy(VisionGraphPipelineCtx* ctx) noexcept {
    if (ctx == nullptr) return;
    ctx->teardown();
    delete ctx;
}

void* vision_graph_pipeline_vit_stream(VisionGraphPipelineCtx* ctx) noexcept {
    return ctx ? static_cast<void*>(ctx->vit_stream) : nullptr;
}

float* vision_graph_pipeline_acquire_alt_ctx(VisionGraphPipelineCtx* ctx, size_t elems, std::string& err) noexcept {
    if (ctx == nullptr || elems == 0u) return nullptr;
    std::lock_guard<std::mutex> lk(ctx->mu);
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vision_graph_pipeline: cudaSetDevice failed";
        return nullptr;
    }
    if (ctx->d_ctx_alt != nullptr && ctx->d_ctx_alt_cap >= elems) return ctx->d_ctx_alt;
    if (ctx->d_ctx_alt != nullptr) {
        if (ctx->vit_stream != nullptr) (void) cudaStreamSynchronize(ctx->vit_stream);
        (void) cudaFree(ctx->d_ctx_alt);
        ctx->d_ctx_alt = nullptr;
        ctx->d_ctx_alt_cap = 0;
    }
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, elems * sizeof(float));
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("vision_graph_pipeline: alt d_ctx alloc failed: ") + cudaGetErrorString(e);
        return nullptr;
    }
    ctx->d_ctx_alt = static_cast<float*>(p);
    ctx->d_ctx_alt_cap = elems;
    return ctx->d_ctx_alt;
}

bool vision_graph_pipeline_encode(
    VisionGraphPipelineCtx* ctx,
    const VisionGraphTowerDesc& tower,
    const float* d_patch_in,
    int pw,
    int ph,
    int nbx,
    bool skip_host_d2h,
    std::vector<float>& rows_out,
    int& nx,
    int& ny,
    std::string& err) noexcept {
    if (ctx == nullptr || tower.cublas_handle == nullptr || d_patch_in == nullptr ||
        tower.layers == nullptr || tower.n_layers <= 0 || pw <= 0 || ph <= 0 || nbx <= 0) {
        err = "vision_graph_pipeline: invalid encode arguments";
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vision_graph_pipeline: cudaSetDevice failed";
        return false;
    }

    const float theta_scale = powf(tower.rope_theta, -2.0f / static_cast<float>(tower.head_dim / 2));
    if (!ctx->ensure_rope_lut_locked(theta_scale, tower.head_dim, err)) return false;

    const int N = pw * ph;
    const int M = N / 4;
    nx = pw / 2;
    ny = ph / 2;

    const bool fa2_active     = strata::agx::vit_fa2_hd72_active(tower.device, tower.head_dim);
    const bool fp8_fa2_active = strata::agx::vit_fp8_fa2_hd72_active(tower.device, tower.head_dim);
    const bool int8_tc_active = strata::agx::vit_int8_imma_sm86_active(tower.device);
    const bool direct_out16   = fa2_active && !strata::agx::vit_fa2_out_f32_forced();
    int fp8_mode = tower.fp8_mode;
    if (fp8_mode == 0 && strata::agx::vit_fp8_kgrp128_active(tower.device)) {
        fp8_mode = 3;
    }
    const bool fused_prequant_on =
        (fp8_mode == 3) &&
        strata::agx::vit_fp8_kgrp128_active(tower.device) &&
        strata::agx::vit_fp8_kgrp128_fused_prequant_enabled();
    const uint64_t cur_kgrp128_epoch =
        (fp8_mode == 3) ? strata::agx::vit_fp8_kgrp128_scratch_epoch(tower.device) : 0ull;
    const uint64_t cur_int8_epoch =
        int8_tc_active ? strata::agx::vit_int8_imma_sm86_scratch_epoch(tower.device) : 0ull;
    const uint64_t cur_fp8_fa2_epoch = strata::agx::vit_fp8_fa2_hd72_scratch_epoch(tower.device);
    const uint64_t cur_vulcan_fp8_epoch = strata::agx::vulcan_vit_fp8_scratch_epoch(tower.device);

    // Order vit_stream strictly after any stream-0 upload / TEX fence that produced `d_patch_in`.
    if (ctx->stream0_fence_ev != nullptr) {
        cudaError_t fe = cudaEventRecord(ctx->stream0_fence_ev, nullptr);
        if (fe == cudaSuccess) fe = cudaStreamWaitEvent(ctx->vit_stream, ctx->stream0_fence_ev, 0u);
        if (fe != cudaSuccess) {
            err = std::string("vision_graph_pipeline: stream-0 input fence failed: ") + cudaGetErrorString(fe);
            (void) cudaGetLastError();
            return false;
        }
    }

    auto blas = static_cast<cublasHandle_t>(tower.cublas_handle);
    cudaStream_t prev_blas_stream = nullptr;
    (void) cublasGetStream(blas, &prev_blas_stream);
    struct BlasStreamGuard {
        cublasHandle_t h;
        cudaStream_t   prev;
        ~BlasStreamGuard() noexcept { (void) cublasSetStream(h, prev); }
    } blas_guard{blas, prev_blas_stream};
    if (cublasSetStream(blas, ctx->vit_stream) != CUBLAS_STATUS_SUCCESS) {
        err = "vision_graph_pipeline: cublasSetStream(vit_stream) failed";
        return false;
    }

    // Invalidate all cached executable graphs immediately if VitGpuImpl::size_buffers()
    // reallocated any work buffer (prevents stale device-pointer replay / Xid 31 UAF).
    VisionGraphWorkBufSig cur_sig{};
    cur_sig.cap_patches = tower.cap_patches;
    cur_sig.sp_elems    = tower.sp_elems;
    cur_sig.d_x         = reinterpret_cast<uintptr_t>(tower.d_x);
    cur_sig.d_ctx       = reinterpret_cast<uintptr_t>(tower.d_ctx);
    cur_sig.d_y         = reinterpret_cast<uintptr_t>(tower.d_y);
    cur_sig.d_out       = reinterpret_cast<uintptr_t>(tower.d_out);
    cur_sig.d_a         = reinterpret_cast<uintptr_t>(tower.d_a);
    cur_sig.d_f16       = reinterpret_cast<uintptr_t>(tower.d_f16);
    cur_sig.d_q16       = reinterpret_cast<uintptr_t>(tower.d_q16);
    cur_sig.d_k16       = reinterpret_cast<uintptr_t>(tower.d_k16);
    cur_sig.d_v16       = reinterpret_cast<uintptr_t>(tower.d_v16);
    cur_sig.d_S         = reinterpret_cast<uintptr_t>(tower.d_S);
    const bool kgrp128_sig_changed = ctx->has_kgrp128_sig &&
        (ctx->kgrp128_fused_prequant != fused_prequant_on ||
         ctx->kgrp128_scratch_epoch != cur_kgrp128_epoch ||
         ctx->int8_imma_scratch_epoch != cur_int8_epoch ||
         ctx->fp8_fa2_scratch_epoch != cur_fp8_fa2_epoch ||
         ctx->vulcan_fp8_scratch_epoch != cur_vulcan_fp8_epoch);
    if ((ctx->has_work_sig && ctx->work_sig != cur_sig) || kgrp128_sig_changed) {
        if (ctx->vit_stream != nullptr) (void) cudaStreamSynchronize(ctx->vit_stream);
        for (auto& gx : ctx->graph_execs) {
            if (gx != nullptr) {
                (void) cudaGraphExecDestroy(gx);
                gx = nullptr;
            }
        }
        ctx->lru.invalidate_all();
    }
    ctx->work_sig                 = cur_sig;
    ctx->has_work_sig             = true;
    ctx->kgrp128_fused_prequant   = fused_prequant_on;
    ctx->kgrp128_scratch_epoch    = cur_kgrp128_epoch;
    ctx->int8_imma_scratch_epoch  = cur_int8_epoch;
    ctx->fp8_fa2_scratch_epoch    = cur_fp8_fa2_epoch;
    ctx->vulcan_fp8_scratch_epoch = cur_vulcan_fp8_epoch;
    ctx->has_kgrp128_sig          = true;

    VisionGraphKey key{};
    key.pw             = pw;
    key.ph             = ph;
    key.n_patches      = N;
    key.k_rows         = tower.k_rows;
    key.fp8_mode       = fp8_mode;
    key.protect_ends   = strata::agx::vit_fp8_fa2_protect_ends_level();
    key.fa2_active     = fa2_active ? 1 : 0;
    key.fp8_fa2_active = fp8_fa2_active ? 1 : 0;
    key.int8_tc_active = int8_tc_active ? 1 : 0;
    key.direct_out16   = direct_out16 ? 1 : 0;
    key.patch_in_f16   = (tower.patch_w_f16 != nullptr && tower.patch_in_f16) ? 1 : 0;
    key.round_out      = tower.round_out ? 1 : 0;
    key.d_patch_in     = reinterpret_cast<uintptr_t>(d_patch_in);
    key.d_x            = reinterpret_cast<uintptr_t>(tower.d_x);
    key.d_out          = reinterpret_cast<uintptr_t>(tower.d_out);

    const bool graph_on = vision_vit_cuda_graph_enabled();
    static std::atomic<bool> s_logged_active{false};
    static std::atomic<bool> s_logged_zero_copy{false};
    if (!s_logged_active.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vision_graph_pipeline: active (dev=%d, graph=%d, zero_copy_out=%d, depth=%d, fp8_mode=%d, fused_prequant=%d, fa2=%d, fp8_fa2=%d, int8_tc=%d, out16=%d, low_prio=%d)\n",
                     tower.device, graph_on ? 1 : 0, skip_host_d2h ? 1 : 0,
                     vision_pipeline_depth(), fp8_mode, fused_prequant_on ? 1 : 0,
                     fa2_active ? 1 : 0, fp8_fa2_active ? 1 : 0, int8_tc_active ? 1 : 0,
                     direct_out16 ? 1 : 0, vision_low_prio_stream_enabled() ? 1 : 0);
        if (skip_host_d2h) s_logged_zero_copy.store(true, std::memory_order_relaxed);
    } else if (skip_host_d2h && !s_logged_zero_copy.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vision_graph_pipeline: zero_copy_out=1 engaged (dev=%d, graph=%d, fp8_mode=%d, fa2=%d, fp8_fa2=%d)\n",
                     tower.device, graph_on ? 1 : 0, fp8_mode, fa2_active ? 1 : 0, fp8_fa2_active ? 1 : 0);
    }
    VisionGraphSlotAction action = VisionGraphSlotAction::kFallbackDirect;
    bool evicted = false;
    const int slot_idx = ctx->lru.lookup_or_allocate(key, graph_on, action, evicted);
    if (evicted && ctx->graph_execs[static_cast<size_t>(slot_idx)] != nullptr) {
        (void) cudaStreamSynchronize(ctx->vit_stream);
        (void) cudaGraphExecDestroy(ctx->graph_execs[static_cast<size_t>(slot_idx)]);
        ctx->graph_execs[static_cast<size_t>(slot_idx)] = nullptr;
    }

    bool executed = false;
    if (action == VisionGraphSlotAction::kReplayCached &&
        ctx->graph_execs[static_cast<size_t>(slot_idx)] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(ctx->graph_execs[static_cast<size_t>(slot_idx)], ctx->vit_stream);
        if (le == cudaSuccess) {
            executed = true;
        } else {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize(ctx->vit_stream);
            (void) cudaGraphExecDestroy(ctx->graph_execs[static_cast<size_t>(slot_idx)]);
            ctx->graph_execs[static_cast<size_t>(slot_idx)] = nullptr;
            ctx->lru.mark_capture_failed(slot_idx);
        }
    } else if (action == VisionGraphSlotAction::kCaptureAndRun) {
        // Sync before capture so cuBLAS/FA2 state is quiescent, then capture in ThreadLocal mode.
        (void) cudaStreamSynchronize(ctx->vit_stream);
        cudaError_t ce = cudaStreamBeginCapture(ctx->vit_stream, cudaStreamCaptureModeThreadLocal);
        cudaGraph_t graph = nullptr;
        std::string cap_err;
        bool emit_ok = false;
        if (ce == cudaSuccess) {
            emit_ok = vg_emit_tower_ops(tower, blas, ctx->vit_stream, d_patch_in, pw, ph, nbx,
                                        fa2_active, fused_prequant_on, cap_err);
            ce = cudaStreamEndCapture(ctx->vit_stream, &graph);
        }
        if (ce == cudaSuccess && emit_ok && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            const cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void) cudaGraphDestroy(graph);
            graph = nullptr;
            if (ie == cudaSuccess && exec != nullptr) {
                ctx->graph_execs[static_cast<size_t>(slot_idx)] = exec;
                ctx->lru.mark_captured(slot_idx);
                if (cudaGraphLaunch(exec, ctx->vit_stream) == cudaSuccess) {
                    executed = true;
                } else {
                    (void) cudaGetLastError();
                    (void) cudaGraphExecDestroy(exec);
                    ctx->graph_execs[static_cast<size_t>(slot_idx)] = nullptr;
                    ctx->lru.mark_capture_failed(slot_idx);
                }
            } else {
                (void) cudaGetLastError();
                ctx->lru.mark_capture_failed(slot_idx);
            }
        } else {
            if (graph != nullptr) (void) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            ctx->lru.mark_capture_failed(slot_idx);
        }
    }

    if (!executed) {
        if (!vg_emit_tower_ops(tower, blas, ctx->vit_stream, d_patch_in, pw, ph, nbx,
                               fa2_active, fused_prequant_on, err)) {
            return false;
        }
        ++ctx->stats.direct_encodes;
        if (action == VisionGraphSlotAction::kWarmupDirect) {
            ctx->lru.mark_warmed(slot_idx);
        }
    }

    ctx->stats.graph_hits      = ctx->lru.hits;
    ctx->stats.graph_misses    = ctx->lru.misses;
    ctx->stats.graph_captures  = ctx->lru.captures;
    ctx->stats.graph_evictions = ctx->lru.evictions;
    ctx->stats.graph_fallbacks = ctx->lru.fallbacks;

    if (skip_host_d2h) {
        // Keep output resident in `tower.d_out` (zero pageable host D2H). Synchronize `vit_stream`
        // so same-GPU CUDA IPC export or direct SHM DMA observes complete FP32 rows immediately.
        const cudaError_t se = cudaStreamSynchronize(ctx->vit_stream);
        if (se != cudaSuccess) {
            err = std::string("vision_graph_pipeline: vit_stream sync failed: ") + cudaGetErrorString(se);
            (void) cudaGetLastError();
            return false;
        }
        rows_out.clear();
        ++ctx->stats.zero_copy_skips;
        return true;
    }

    const size_t n_floats = static_cast<size_t>(M) * static_cast<size_t>(tower.out_dim);
    rows_out.resize(n_floats);
    if (n_floats == 0u) return true;
    if (!ctx->ensure_pinned_out_locked(n_floats, err)) return false;
    cudaError_t de = cudaMemcpyAsync(
        ctx->h_pinned_out, tower.d_out, n_floats * sizeof(float), cudaMemcpyDeviceToHost, ctx->vit_stream);
    if (de == cudaSuccess) de = cudaStreamSynchronize(ctx->vit_stream);
    if (de != cudaSuccess) {
        err = std::string("vision_graph_pipeline: pinned D2H failed: ") + cudaGetErrorString(de);
        (void) cudaGetLastError();
        return false;
    }
    std::memcpy(rows_out.data(), ctx->h_pinned_out, n_floats * sizeof(float));
    ++ctx->stats.pinned_d2h_runs;
    return true;
}

VisionGraphPipelineStats vision_graph_pipeline_stats(const VisionGraphPipelineCtx* ctx) noexcept {
    if (ctx == nullptr) return VisionGraphPipelineStats{};
    std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(ctx->mu));
    return ctx->stats;
}

}  // namespace strata::agx
