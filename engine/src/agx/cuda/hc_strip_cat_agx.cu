// src/agx/cuda/hc_strip_cat_agx.cu - 0-ULP Static [wd;wi] [264, 8192] Cat-GEMM helpers,
// fused Cat-SiLU-Split, bitwise 0-ULP GPU parity comparator, and fused stage-exit gr_write + BF16 pack.
//
// Compiled into strata_kernels WITHOUT -use_fast_math so all FP32 divisions, expf, and BF16 round-to-nearest-even
// match prefill/kernels.cu and handoff_bf16_agx.cu bit-for-bit (0-ULP, 0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kMaxDevs = 16;
constexpr size_t kVramFloorBytes = size_t(600) << 20;

__device__ __forceinline__ uint16_t hc_bf_exact(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float hc_sigm_exact(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t hc_f32_to_bf16_pack_scalar(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t out = 0;
    memcpy(&out, &b, sizeof(out));
    return out;
#else
    return hc_bf_exact(f);
#endif
}

__device__ __forceinline__ uint32_t hc_f32x2_to_bf16x2_pack(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a, b));
    uint32_t out = 0;
    memcpy(&out, &b2, sizeof(out));
    return out;
#else
    return static_cast<uint32_t>(hc_bf_exact(a)) |
           (static_cast<uint32_t>(hc_bf_exact(b)) << 16);
#endif
}

// Build [wd (LR x D); wi (HC x D); pad (4 x D zero rows)] -> [LR + HC + 4, D] BF16 (128-bit vectorized).
__global__ void __launch_bounds__(256)
pf_hc_cat_wdwi_build_vec_kernel(const uint4* __restrict__ wd,
                                const uint4* __restrict__ wi,
                                uint4* __restrict__ dst,
                                int64_t row_v8,
                                int64_t lr,
                                int64_t hc,
                                int64_t total_rows) {
    const int64_t total_v = total_rows * row_v8;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t wd_end = lr * row_v8;
    const int64_t wi_end = (lr + hc) * row_v8;
    for (int64_t i = gid; i < total_v; i += stride) {
        if (i < wd_end) {
            dst[i] = wd[i];
        } else if (i < wi_end) {
            dst[i] = wi[i - wd_end];
        } else {
            dst[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void __launch_bounds__(256)
pf_hc_cat_wdwi_build_scalar_kernel(const uint16_t* __restrict__ wd,
                                   const uint16_t* __restrict__ wi,
                                   uint16_t* __restrict__ dst,
                                   int64_t D,
                                   int64_t lr,
                                   int64_t hc,
                                   int64_t total_rows) {
    const int64_t total = total_rows * D;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t wd_end = lr * D;
    const int64_t wi_end = (lr + hc) * D;
    for (int64_t i = gid; i < total; i += stride) {
        if (i < wd_end) {
            dst[i] = wd[i];
        } else if (i < wi_end) {
            dst[i] = wi[i - wd_end];
        } else {
            dst[i] = 0u;
        }
    }
}

// Fast 4-tokens/CTA 128-bit coalesced Cat-SiLU-Split for standard Qwen4 geometry (LR=256, HC=4, cat_ld%4==0).
// Bit-exact (0-ULP) to kernels.cu::gr_silu_kernel + direct inject copy.
__global__ void __launch_bounds__(256, 4)
pf_hc_cat_silu_split_256x4_kernel(const float* __restrict__ cat_out,
                                  int64_t cat_ld,
                                  uint16_t* __restrict__ lo16,
                                  float* __restrict__ inj_out,
                                  int64_t inj_ld,
                                  int64_t T) {
    // 64 threads per token -> 4 tokens per 256-thread CTA.
    const int tok_in_blk = threadIdx.x >> 6;  // 0..3
    const int lane64 = threadIdx.x & 63;      // 0..63 (each handles 4 floats of LR=256)
    const int64_t t = static_cast<int64_t>(blockIdx.x) * 4 + tok_in_blk;
    if (t >= T) return;

    const float* const row = cat_out + t * cat_ld;
    const float4 a = reinterpret_cast<const float4*>(row)[lane64];
    const float x0 = a.x / 4.0f;
    const float x1 = a.y / 4.0f;
    const float x2 = a.z / 4.0f;
    const float x3 = a.w / 4.0f;
    const uint16_t h0 = hc_bf_exact(x0 / (1.0f + __expf(-x0)));
    const uint16_t h1 = hc_bf_exact(x1 / (1.0f + __expf(-x1)));
    const uint16_t h2 = hc_bf_exact(x2 / (1.0f + __expf(-x2)));
    const uint16_t h3 = hc_bf_exact(x3 / (1.0f + __expf(-x3)));
    reinterpret_cast<uint2*>(lo16 + t * 256)[lane64] = make_uint2(
        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));

    if (lane64 == 0) {
        const float4 iv = *reinterpret_cast<const float4*>(row + 256);
        float* const dst_i = inj_out + t * inj_ld;
        if (inj_ld == 4 && (reinterpret_cast<uintptr_t>(dst_i) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst_i) = iv;
        } else {
            dst_i[0] = iv.x;
            dst_i[1] = iv.y;
            dst_i[2] = iv.z;
            dst_i[3] = iv.w;
        }
    }
}

__global__ void __launch_bounds__(256)
pf_hc_cat_silu_split_generic_kernel(const float* __restrict__ cat_out,
                                    int64_t cat_ld,
                                    uint16_t* __restrict__ lo16,
                                    float* __restrict__ inj_out,
                                    int64_t inj_ld,
                                    int64_t T,
                                    int64_t LR,
                                    int64_t HC) {
    const int64_t cols = LR + HC;
    const int64_t total = T * cols;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float inv_hc = 1.0f / static_cast<float>(HC);
    for (int64_t idx = gid; idx < total; idx += stride) {
        const int64_t t = idx / cols;
        const int64_t c = idx - t * cols;
        const float val = cat_out[t * cat_ld + c];
        if (c < LR) {
            const float x = (HC == 4) ? (val / 4.0f) : (val * inv_hc);
            lo16[t * LR + c] = hc_bf_exact(x / (1.0f + __expf(-x)));
        } else {
            inj_out[t * inj_ld + (c - LR)] = val;
        }
    }
}

__global__ void __launch_bounds__(256)
pf_hc_cat_compare_0ulp_kernel(const float* __restrict__ cat_out,
                              int64_t cat_ld,
                              const float* __restrict__ lo_ref,
                              const float* __restrict__ inj_ref,
                              int64_t T,
                              int64_t LR,
                              int64_t HC,
                              uint32_t* __restrict__ diff_count) {
    const int64_t cols = LR + HC;
    const int64_t total = T * cols;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t local_diff = 0u;
    for (int64_t idx = gid; idx < total; idx += stride) {
        const int64_t t = idx / cols;
        const int64_t c = idx - t * cols;
        const uint32_t got = __float_as_uint(cat_out[t * cat_ld + c]);
        const uint32_t ref = __float_as_uint((c < LR) ? lo_ref[t * LR + c] : inj_ref[t * HC + (c - LR)]);
        if (got != ref) ++local_diff;
    }
    if (local_diff != 0u) {
        atomicAdd(diff_count, local_diff);
    }
}

// 0-ULP fused stage-exit gr_write + BF16 pack for standard N=2048, HC=4 (1 CTA/token, reads bo 1x).
__global__ void __launch_bounds__(256, 4)
gr_write_and_pack_bf16_2048x4_kernel(float* __restrict__ R,
                                     const float* __restrict__ bo,
                                     const float* __restrict__ inj,
                                     int64_t inj_ld,
                                     uint16_t* __restrict__ dst_bf16) {
    constexpr int kN = 2048;
    constexpr int kHC = 4;
    constexpr int kD = kN * kHC;  // 8192

    __shared__ float s_sc[kHC];
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (tid < kHC) {
        s_sc[tid] = 2.0f * hc_sigm_exact(inj[t * inj_ld + tid] / 4.0f);
    }
    __syncthreads();

    const float4* const bo4 = reinterpret_cast<const float4*>(bo + t * kN);
    const float4 bo_v0 = __ldg(bo4 + tid);
    const float4 bo_v1 = __ldg(bo4 + tid + 256);

#pragma unroll
    for (int c = 0; c < kHC; ++c) {
        const float sc = s_sc[c];
        const int64_t base = t * kD + static_cast<int64_t>(c) * kN;
        float4* const r4 = reinterpret_cast<float4*>(R + base);
        uint2* const d2 = reinterpret_cast<uint2*>(dst_bf16 + base);

        {
            const float4 rv = r4[tid];
            const float4 xv = make_float4(
                fmaf(bo_v0.x, sc, rv.x), fmaf(bo_v0.y, sc, rv.y),
                fmaf(bo_v0.z, sc, rv.z), fmaf(bo_v0.w, sc, rv.w));
            r4[tid] = xv;
            d2[tid] = make_uint2(hc_f32x2_to_bf16x2_pack(xv.x, xv.y),
                                 hc_f32x2_to_bf16x2_pack(xv.z, xv.w));
        }
        {
            const int d4 = tid + 256;
            const float4 rv = r4[d4];
            const float4 xv = make_float4(
                fmaf(bo_v1.x, sc, rv.x), fmaf(bo_v1.y, sc, rv.y),
                fmaf(bo_v1.z, sc, rv.z), fmaf(bo_v1.w, sc, rv.w));
            r4[d4] = xv;
            d2[d4] = make_uint2(hc_f32x2_to_bf16x2_pack(xv.x, xv.y),
                                hc_f32x2_to_bf16x2_pack(xv.z, xv.w));
        }
    }
}

__global__ void __launch_bounds__(256)
gr_write_and_pack_bf16_generic_kernel(float* __restrict__ R,
                                      const float* __restrict__ bo,
                                      const float* __restrict__ inj,
                                      int64_t inj_ld,
                                      uint16_t* __restrict__ dst_bf16,
                                      int64_t T,
                                      int64_t N,
                                      int64_t HC) {
    const int64_t D = N * HC;
    const int64_t total = T * D;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = gid; i < total; i += stride) {
        const int64_t t = i / D;
        const int64_t rem = i - t * D;
        const int64_t c = rem / N;
        const int64_t d = rem - c * N;
        const float xv = fmaf(bo[t * N + d],
                              2.0f * hc_sigm_exact(inj[t * inj_ld + c] / static_cast<float>(HC)),
                              R[i]);
        R[i] = xv;
        dst_bf16[i] = hc_f32_to_bf16_pack_scalar(xv);
    }
}

struct CatWeightEntry {
    const uint16_t* wd = nullptr;
    const uint16_t* wi = nullptr;
    int64_t lr = 0;
    int64_t hc = 0;
    int64_t D = 0;
    uint16_t* d_cat = nullptr;
    cudaStream_t build_stream = nullptr;
    cudaEvent_t build_ev = nullptr;
};

struct ParityEntry {
    int64_t T = 0;
    int64_t ldx = 0;
    bool passed = false;
};

struct DevCatState {
    std::mutex mu;
    uint64_t epoch = 0;
    std::vector<CatWeightEntry> entries;
    std::vector<ParityEntry> parity;
    uint32_t* d_diff = nullptr;
    bool floor_warned = false;
};

DevCatState& dev_cat_state(int dev) noexcept {
    static DevCatState arr[kMaxDevs];
    return arr[dev];
}

void clear_dev_cat_locked(int dev, DevCatState& st) noexcept {
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(dev) == cudaSuccess) {
        if (!st.entries.empty()) {
            (void) cudaDeviceSynchronize();
            for (auto& e : st.entries) {
                if (e.build_ev != nullptr) (void) cudaEventDestroy(e.build_ev);
                if (e.d_cat != nullptr) (void) cudaFree(e.d_cat);
            }
            st.entries.clear();
        }
        st.parity.clear();
        (void) cudaGetLastError();
    } else {
        (void) cudaGetLastError();
    }
    if (have_prev && prev_dev != dev) {
        (void) cudaSetDevice(prev_dev);
        (void) cudaGetLastError();
    }
}

bool stream_is_capturing(cudaStream_t cs) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(cs, &st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture-status query error
    }
    return st != cudaStreamCaptureStatusNone;
}

}  // namespace

bool pf_hc_cat_wdwi_build_direct_agx(const uint16_t* wd_bf16,
                                     const uint16_t* wi_bf16,
                                     uint16_t* dst_cat,
                                     int64_t LR,
                                     int64_t HC,
                                     int64_t D,
                                     void* stream) noexcept {
    if (wd_bf16 == nullptr || wi_bf16 == nullptr || dst_cat == nullptr ||
        LR <= 0 || HC <= 0 || D <= 0) {
        return false;
    }
    if (LR > INT64_MAX - HC - 7) return false;
    const int64_t total_rows = ((LR + HC + 7) & ~int64_t(7));
    if (total_rows <= 0 || D > INT64_MAX / total_rows) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool aligned16 =
        ((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(wd_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(wi_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_cat) & 15u) == 0u);
    if (aligned16) {
        const int64_t row_v8 = D >> 3;
        const int64_t total_v = total_rows * row_v8;
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total_v + 255) / 256, 2048));
        pf_hc_cat_wdwi_build_vec_kernel<<<grid, 256, 0, cs>>>(
            reinterpret_cast<const uint4*>(wd_bf16),
            reinterpret_cast<const uint4*>(wi_bf16),
            reinterpret_cast<uint4*>(dst_cat),
            row_v8, LR, HC, total_rows);
    } else {
        const int64_t total = total_rows * D;
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 2048));
        pf_hc_cat_wdwi_build_scalar_kernel<<<grid, 256, 0, cs>>>(
            wd_bf16, wi_bf16, dst_cat, D, LR, HC, total_rows);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

const uint16_t* pf_hc_cat_wdwi_get_cached_agx(const uint16_t* wd_bf16,
                                              const uint16_t* wi_bf16,
                                              int64_t LR,
                                              int64_t HC,
                                              int64_t D,
                                              void* stream) noexcept {
    if (wd_bf16 == nullptr || wi_bf16 == nullptr || LR <= 0 || HC <= 0 || D <= 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint64_t cur_epoch = w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    DevCatState& st = dev_cat_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);

    if (st.epoch != cur_epoch) {
        if (stream_is_capturing(cs)) return nullptr;
        clear_dev_cat_locked(dev, st);
        st.epoch = cur_epoch;
    }

    for (const auto& e : st.entries) {
        if (e.wd == wd_bf16 && e.wi == wi_bf16 && e.lr == LR && e.hc == HC && e.D == D) {
            if (e.build_ev != nullptr && e.build_stream != cs) {
                if (cudaStreamWaitEvent(cs, e.build_ev, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
            }
            return e.d_cat;
        }
    }

    if (stream_is_capturing(cs)) return nullptr;
    if (LR > INT64_MAX - HC - 7) return nullptr;
    const int64_t total_rows = ((LR + HC + 7) & ~int64_t(7));
    if (total_rows <= 0 || D > INT64_MAX / total_rows ||
        static_cast<uint64_t>(total_rows) * static_cast<uint64_t>(D) > SIZE_MAX / sizeof(uint16_t)) {
        return nullptr;
    }
    const size_t need_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(D) * sizeof(uint16_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (free_b < need_bytes + kVramFloorBytes) {
        if (!st.floor_warned) {
            st.floor_warned = true;
            std::fprintf(stderr,
                         "strata-agx prefill: [wd;wi] cat cache skipped on GPU%d (free %.1f MiB < 600 MiB floor + %.2f MiB)\n",
                         dev, static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(need_bytes) / (1024.0 * 1024.0));
        }
        return nullptr;
    }

    uint16_t* d_cat = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_cat), need_bytes) != cudaSuccess || d_cat == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (!pf_hc_cat_wdwi_build_direct_agx(wd_bf16, wi_bf16, d_cat, LR, HC, D, stream)) {
        (void) cudaFree(d_cat);
        return nullptr;
    }
    cudaEvent_t bev = nullptr;
    if (cudaEventCreateWithFlags(&bev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(bev, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        if (bev != nullptr) (void) cudaEventDestroy(bev);
        (void) cudaStreamSynchronize(cs);
        (void) cudaFree(d_cat);
        (void) cudaGetLastError();
        return nullptr;
    }
    st.entries.push_back(CatWeightEntry{wd_bf16, wi_bf16, LR, HC, D, d_cat, cs, bev});
    return d_cat;
}

void pf_hc_cat_wdwi_clear_cache_agx(int dev) noexcept {
    if (dev >= 0 && dev < kMaxDevs) {
        DevCatState& st = dev_cat_state(dev);
        std::lock_guard<std::mutex> lk(st.mu);
        clear_dev_cat_locked(dev, st);
        st.floor_warned = false;
        return;
    }
    for (int d = 0; d < kMaxDevs; ++d) {
        DevCatState& st = dev_cat_state(d);
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.entries.empty() || !st.parity.empty()) {
            clear_dev_cat_locked(d, st);
        }
        st.floor_warned = false;
    }
}

bool pf_hc_cat_compare_0ulp_agx(const float* cat_out,
                                int64_t cat_ld,
                                const float* lo_ref,
                                const float* inj_ref,
                                int64_t T,
                                int64_t LR,
                                int64_t HC,
                                uint32_t& out_diffs,
                                void* stream) noexcept {
    out_diffs = 0u;
    if (cat_out == nullptr || lo_ref == nullptr || inj_ref == nullptr ||
        T <= 0 || LR <= 0 || HC <= 0 || LR > INT64_MAX - HC || cat_ld < (LR + HC) ||
        T > INT64_MAX / (LR + HC)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (stream_is_capturing(cs)) return false;

    DevCatState& st = dev_cat_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.d_diff == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&st.d_diff), sizeof(uint32_t)) != cudaSuccess || st.d_diff == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
    }
    uint32_t* const d_diff = st.d_diff;

    if (cudaMemsetAsync(d_diff, 0, sizeof(uint32_t), cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int64_t total = T * (LR + HC);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 1024));
    if (grid == 0) return false;
    pf_hc_cat_compare_0ulp_kernel<<<grid, 256, 0, cs>>>(
        cat_out, cat_ld, lo_ref, inj_ref, T, LR, HC, d_diff);
    uint32_t h_diff = 0u;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&h_diff, d_diff, sizeof(uint32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out_diffs = h_diff;
    return true;
}

int pf_hc_cat_wdwi_parity_lookup_agx(int dev, int64_t T, int64_t ldx) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return -1;
    const uint64_t cur_epoch = w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    DevCatState& st = dev_cat_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.epoch != cur_epoch) return -1;
    for (const auto& p : st.parity) {
        if (p.T == T && p.ldx == ldx) return p.passed ? 1 : 0;
    }
    return -1;
}

void pf_hc_cat_wdwi_parity_store_agx(int dev, int64_t T, int64_t ldx, bool passed) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return;
    DevCatState& st = dev_cat_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    for (auto& p : st.parity) {
        if (p.T == T && p.ldx == ldx) {
            p.passed = passed;
            return;
        }
    }
    st.parity.push_back(ParityEntry{T, ldx, passed});
}

void pf_hc_cat_wdwi_parity_reset_agx(int dev) noexcept {
    if (dev >= 0 && dev < kMaxDevs) {
        DevCatState& st = dev_cat_state(dev);
        std::lock_guard<std::mutex> lk(st.mu);
        st.parity.clear();
        return;
    }
    for (int d = 0; d < kMaxDevs; ++d) {
        DevCatState& st = dev_cat_state(d);
        std::lock_guard<std::mutex> lk(st.mu);
        st.parity.clear();
    }
}

bool try_pf_hc_cat_silu_split_agx(const float* cat_out,
                                  int64_t cat_ld,
                                  uint16_t* lo16,
                                  float* inj_out,
                                  int64_t inj_ld,
                                  int64_t T,
                                  int64_t LR,
                                  int64_t HC,
                                  void* stream) noexcept {
    if (cat_out == nullptr || lo16 == nullptr || inj_out == nullptr ||
        T <= 0 || LR <= 0 || HC <= 0 || LR > INT64_MAX - HC ||
        cat_ld < (LR + HC) || inj_ld < HC || T > INT64_MAX / (LR + HC)) {
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool fast_256x4 =
        (LR == 256) && (HC == 4) && ((cat_ld & 3) == 0) &&
        (T <= (int64_t(1) << 30)) &&
        ((reinterpret_cast<uintptr_t>(cat_out) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(lo16) & 7u) == 0u);
    if (fast_256x4) {
        const unsigned grid = static_cast<unsigned>((T + 3) / 4);
        pf_hc_cat_silu_split_256x4_kernel<<<grid, 256, 0, cs>>>(
            cat_out, cat_ld, lo16, inj_out, inj_ld, T);
    } else {
        const int64_t total = T * (LR + HC);
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 2048));
        if (grid == 0) return false;
        pf_hc_cat_silu_split_generic_kernel<<<grid, 256, 0, cs>>>(
            cat_out, cat_ld, lo16, inj_out, inj_ld, T, LR, HC);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool try_gr_write_and_pack_bf16_agx(float* R,
                                    const float* bo,
                                    const float* inj,
                                    int64_t inj_ld,
                                    uint16_t* dst_bf16,
                                    int64_t T,
                                    int64_t N,
                                    int64_t HC,
                                    void* stream) noexcept {
    if (R == nullptr || bo == nullptr || inj == nullptr || dst_bf16 == nullptr ||
        T <= 0 || N <= 0 || HC <= 0 || inj_ld < HC ||
        N > INT64_MAX / HC || T > INT64_MAX / (N * HC)) {
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool fast_2048x4 =
        (N == 2048) && (HC == 4) &&
        (T <= (int64_t(1) << 30)) &&
        ((reinterpret_cast<uintptr_t>(R) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_bf16) & 7u) == 0u);
    if (fast_2048x4) {
        gr_write_and_pack_bf16_2048x4_kernel<<<static_cast<unsigned>(T), 256, 0, cs>>>(
            R, bo, inj, inj_ld, dst_bf16);
    } else {
        const int64_t total = T * N * HC;
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 4096));
        if (grid == 0) return false;
        gr_write_and_pack_bf16_generic_kernel<<<grid, 256, 0, cs>>>(
            R, bo, inj, inj_ld, dst_bf16, T, N, HC);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::agx::cuda
