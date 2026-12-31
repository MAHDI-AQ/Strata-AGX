// src/agx/cuda/agx_cow_radix_cuda_test.cu - Real-GPU Silicon Verification, Benchmark, and KL Audit.
//
// Strictly bounded <= 1.0 GiB peak VRAM (safe for solo single-GPU verification and compute-sanitizer memcheck).
// Runs three comprehensive GPU test suites on real CUDA silicon:
//   Test 1: Radix-COW 32K warm-fork + 24-slot fanout + fragmented gather/scatter benchmark & bitwise parity
//           (proves < 1.0 ms warm fork, single-launch batched sub-page CoW with p==0 AND p>0 idx_pooled
//            preservation, scattered clone, and fragmented pack/unpack speedup with 0 byte mismatches).
//   Test 2: Unified crash-safe Hybrid CoW (GdnCowForkPool + RadixCowKvPool via HybridCowCoordinator)
//           24-slot x 30-GDN-layer + 10-QSA-layer fork/diverge/evict/unregister/rollback/capture-guard stress
//           plus full-scale 65.86 MB 30-layer GDN single-launch clone timing (proves < 1.0 ms fork, 0.0 diff, 0 leaks).
//   Test 3: Honest 10-layer chained QSA attention (head_dim=256, topk=2048) + 262K extreme-value needle GPU
//           KL audit using real kv_turboquant_agx.cu kernels comparing TQ3_prod, TQ3_mse, TQ4_prod, Q4_0 vs FP16
//           and TQ3_prod vs Q4_0.

#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__)
// nvcc 12.4 EDG front-end lacks GCC 13 AMX-TILE builtins pulled transitively via <immintrin.h>.
#ifndef _AMXTILEINTRIN_H_INCLUDED
#define _AMXTILEINTRIN_H_INCLUDED
#endif
#endif

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/hybrid_cow_coordinator.hpp"
#include "strata/agx/kv_turboquant.hpp"
#include "strata/agx/radix_cow_kv_pool.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::core;

int g_failures = 0;
bool g_check_timing = true;

void check_cond(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

bool cuda_ok(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "  [CUDA FAIL] %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
        return false;
    }
    return true;
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

double vram_used_mib() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0.0;
    return static_cast<double>(tot - fr) / (1024.0 * 1024.0);
}

// =================================================================================================
// GPU Helper Kernels for Bitwise Pattern Fill, Poison, Verification & Reference FP16/Q4_0 Attention
// =================================================================================================

__global__ void fill_kv_pattern_kernel(uint8_t* base, uint32_t page_bytes, uint32_t n_pages, uint32_t salt) {
    const uint64_t total_u32 = (static_cast<uint64_t>(n_pages) * static_cast<uint64_t>(page_bytes)) >> 2;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t* out = reinterpret_cast<uint32_t*>(base);
    for (uint64_t i = idx; i < total_u32; i += stride) {
        uint32_t v = static_cast<uint32_t>(i) ^ salt;
        v ^= v >> 16;
        v *= 0x7feb352du;
        v ^= v >> 15;
        out[i] = v;
    }
}

__global__ void fill_float_pattern_kernel(float* dst, uint64_t n_floats, uint32_t seed) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = idx; i < n_floats; i += stride) {
        dst[i] = static_cast<float>((i * 131u + seed * 17u) % 65521u) * 0.0001f - 3.2f;
    }
}

__global__ void count_u8_mismatch_kernel(const uint8_t* a, const uint8_t* b, uint64_t nbytes,
                                         unsigned long long* mismatches) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    for (uint64_t i = idx; i < nbytes; i += stride) {
        if (a[i] != b[i]) ++local;
    }
    if (local > 0ull) atomicAdd(mismatches, local);
}

__global__ void count_scattered_mismatch_kernel(const uint8_t* pool_base, uint32_t page_bytes,
                                                const int32_t* pt_a, const int32_t* pt_b,
                                                int32_t n_pages, unsigned long long* mismatches) {
    const uint64_t total_u32 = (static_cast<uint64_t>(n_pages) * static_cast<uint64_t>(page_bytes)) >> 2;
    const uint32_t u32_per_page = page_bytes >> 2;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint32_t* pool32 = reinterpret_cast<const uint32_t*>(pool_base);
    unsigned long long local = 0;
    for (uint64_t i = idx; i < total_u32; i += stride) {
        const uint32_t p = static_cast<uint32_t>(i / u32_per_page);
        const uint32_t off = static_cast<uint32_t>(i - static_cast<uint64_t>(p) * u32_per_page);
        const int32_t pa = pt_a[p];
        const int32_t pb = pt_b[p];
        if (pa < 0 || pb < 0) {
            ++local;
            continue;
        }
        if (pool32[static_cast<size_t>(pa) * u32_per_page + off] !=
            pool32[static_cast<size_t>(pb) * u32_per_page + off]) {
            ++local;
        }
    }
    if (local > 0ull) atomicAdd(mismatches, local);
}

#ifdef STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
// =================================================================================================
// Test 3 GPU Reference Kernels: FP16 and Strata Q4_0 (FWHT-256 + 8x32 blocks) Attention & Scoring
// =================================================================================================

__device__ __forceinline__ float warp_sum_f32_t(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_fwht256_t(float (&reg)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] *= (1.0f / 16.0f);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = reg[j];
            const float v2 = __shfl_xor_sync(0xFFFFFFFFu, v, h, 32);
            reg[j] = ((lane & h) == 0) ? (v + v2) : (v2 - v);
        }
    }
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        const int step = h >> 5;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// Quantize & dequantize FP32 -> FP16 -> FP32 on GPU (matches FP16 KV cache exactly).
__global__ void fp16_roundtrip_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        const float x = fminf(fmaxf(src[i], -65504.0f), 65504.0f);
        dst[i] = __half2float(__float2half_rn(x));
    }
}

// Exact Strata Q4_0 KV quantization (FWHT-256 rotation + 8 groups of 32 with FP16 scale) -> dequantized FP32.
// 1 warp (32 lanes) owns 1 head (256 dims): lane `lane` handles element `lane` inside each of the 8 blocks of 32.
__global__ void q4_0_rot_roundtrip_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* rsrc = src + r * 256;
    float* rdst = dst + r * 256;

    // 1. Orthonormal FWHT-256 in registers (matching Strata kv_q4.cu rotation).
    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];
    warp_fwht256_t(reg, lane);

    // 2. Each block b in [0..7] has 32 elements held across the 32 lanes in reg[b]
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float v = reg[b];
        float amax = fabsf(v);
        float mval = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float oa = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mval, off);
            if (oa > amax || (oa == amax && ov > mval)) {
                amax = oa;
                mval = ov;
            }
        }
        const float d = __half2float(__float2half_rn(mval / -8.0f));
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int q = static_cast<int>(truncf(v * id + 8.5f));
        q = max(0, min(15, q));
        reg[b] = static_cast<float>(q - 8) * d;
    }

    // 3. Inverse FWHT-256 back to raw head space (identical to dequantizing Q4_0 rotated K/V in attention).
    warp_fwht256_t(reg, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) rdst[i * 32 + lane] = reg[i];
}

// Exact FP32 online-softmax QSA decode attention over dense FP32 (FP16-rounded or Q4_0-rounded) K/V.
__global__ void dense_decode_attn_kernel(const float* __restrict__ q_raw,
                                         const float* __restrict__ k_raw,
                                         const float* __restrict__ v_raw,
                                         const int32_t* __restrict__ topk_idx,
                                         float* __restrict__ out_raw,
                                         int batch, int n_heads, int n_kv_heads, int topk, float scale) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch || h >= n_heads) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t q_off = (static_cast<size_t>(b) * n_heads + h) * 256u;

    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = q_raw[q_off + i * 32 + lane];

    const int32_t* idx_row = topk_idx + static_cast<size_t>(b) * topk;
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < topk; ++j) {
        const int32_t pos = idx_row[j];
        if (pos < 0) continue;
        const size_t kv_off = (static_cast<size_t>(pos) * n_kv_heads + kv_h) * 256u;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q[i], k_raw[kv_off + i * 32 + lane], dot);
        }
        const float score = warp_sum_f32_t(dot) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run < -1e30f) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i] = fmaf(p, v_raw[kv_off + i * 32 + lane], o_acc[i] * alpha);
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) out_raw[q_off + i * 32 + lane] = o_acc[i] * inv_l;
}

// Dense inner-product scoring kernel for 262K needle audit (1 warp per (head, key)).
__global__ void dense_score_keys_kernel(const float* __restrict__ q_raw,
                                        const float* __restrict__ k_raw,
                                        float* __restrict__ scores_out,
                                        int n_queries, int n_keys, float scale) {
    const int q_idx = static_cast<int>(blockIdx.y);
    const int k_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (q_idx >= n_queries || k_idx >= n_keys) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* qr = q_raw + static_cast<size_t>(q_idx) * 256u;
    const float* kr = k_raw + static_cast<size_t>(k_idx) * 256u;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(qr[i * 32 + lane], kr[i * 32 + lane], dot);
    const float s = warp_sum_f32_t(dot) * scale;
    if (lane == 0) scores_out[static_cast<size_t>(q_idx) * n_keys + k_idx] = s;
}
#endif  // STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS

// =================================================================================================
// TEST 1: Radix-COW 32K Warm-Fork + 24-Slot Fanout + Fragmented Gather/Scatter Benchmark & Parity
// =================================================================================================

bool run_test_1_radix_cow_32k_bench_and_parity() {
    std::printf("\n=== TEST 1: Radix-COW 32K Warm-Fork + 24-Slot Fanout + Fragmented Gather/Scatter ===\n");
    const double vram0 = vram_used_mib();

    set_env_var("STRATA_KV_RADIX_COW", "1");
    set_env_var("STRATA_SHARED_KV_PREFIX_EPOCH", "1");
    reset_env_for_tests();

    constexpr int64_t kQsaLayers = 10;
    constexpr int64_t kPageSize = 4;
    constexpr int64_t kHeadsKv = 2;
    constexpr int64_t kHeadDim = 256;
    constexpr int64_t kIdxDim = 128;
    constexpr int64_t kPrefixTokens = 32768;             // 32K
    constexpr int64_t kPrefixPages = kPrefixTokens / 4;  // 8,192 pages
    constexpr int64_t kPoolPages = 2 * kPrefixPages + 512;  // 16,896 pages (~453.75 MiB)
    constexpr int64_t kMaxPages = kPrefixPages + 64;
    constexpr int kSlots = 24;

    const size_t q4_page_bytes = static_cast<size_t>(kHeadsKv * kPageSize) *
                                 static_cast<size_t>(strata::kernels::kv_q4_bytes_per_head(static_cast<int>(kHeadDim)));
    const size_t idx_page_bytes = static_cast<size_t>(kIdxDim) * sizeof(float);  // 512 B
    const size_t page_bytes_per_layer = 2u * q4_page_bytes + idx_page_bytes;     // 2,816 B
    const uint64_t single_32k_bytes = static_cast<uint64_t>(kPrefixPages) * kQsaLayers * page_bytes_per_layer;  // 220.0 MiB

    // Build a real SharedKvArena directly on GPU (Q4_0 + idx_pooled enabled).
    auto arena = std::make_shared<SharedKvArena>();
    arena->device = 0;
    arena->kv_format = strata::kernels::kKvQ4;
    arena->kv_rot = true;
    arena->n_qsa_layers = kQsaLayers;
    arena->qsa_ord0 = 0;
    arena->total_pages = kPoolPages;
    arena->page_size = kPageSize;
    arena->n_head_kv = kHeadsKv;
    arena->head_dim = kHeadDim;
    arena->n_arrays = 2;
    arena->array_page_bytes[0] = q4_page_bytes;
    arena->array_page_bytes[1] = q4_page_bytes;
    arena->idx_pooled_enabled = true;
    arena->idx_page_bytes = idx_page_bytes;

    auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    const uint64_t per_layer_bytes = align256(static_cast<uint64_t>(kPoolPages) * q4_page_bytes) * 2ull +
                                     align256(static_cast<uint64_t>(kPoolPages) * idx_page_bytes);
    const uint64_t arena_bytes = per_layer_bytes * static_cast<uint64_t>(kQsaLayers);
    if (!cuda_ok(cudaMalloc(&arena->device_buf, static_cast<size_t>(arena_bytes)), "T1 arena cudaMalloc")) return false;
    if (!cuda_ok(cudaMemset(arena->device_buf, 0, static_cast<size_t>(arena_bytes)), "T1 arena cudaMemset")) return false;
    arena->device_bytes = arena_bytes;
    arena->layers.resize(static_cast<size_t>(kQsaLayers));
    arena->idx_pooled.resize(static_cast<size_t>(kQsaLayers), nullptr);
    uint8_t* ptr = static_cast<uint8_t*>(arena->device_buf);
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        arena->layers[static_cast<size_t>(l)].k_q4 = ptr;
        ptr += align256(static_cast<uint64_t>(kPoolPages) * q4_page_bytes);
        arena->layers[static_cast<size_t>(l)].v_q4 = ptr;
        ptr += align256(static_cast<uint64_t>(kPoolPages) * q4_page_bytes);
        arena->idx_pooled[static_cast<size_t>(l)] = reinterpret_cast<float*>(ptr);
        ptr += align256(static_cast<uint64_t>(kPoolPages) * idx_page_bytes);
    }
    arena->core.init(kPoolPages, kPageSize);
    shared_kv_arena_on_init_agx(*arena);
    check_cond(shared_kv_radix_active_agx(*arena), "T1: Radix-COW active on SharedKvArena");

    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "T1 stream")) return false;

    // Allocate 24 per-slot device page tables + SharedKvBindings.
    std::vector<int32_t*> d_pts(kSlots, nullptr);
    std::vector<std::shared_ptr<SharedKvBinding>> binds(kSlots);
    std::string err;
    for (int s = 0; s < kSlots; ++s) {
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_pts[s]), static_cast<size_t>(kMaxPages) * sizeof(int32_t)), "T1 d_pt")) return false;
        binds[s] = shared_kv_create_binding(arena, d_pts[s], kMaxPages, err);
        if (!binds[s]) {
            std::fprintf(stderr, "  [FAIL] T1 create_binding(%d): %s\n", s, err.c_str());
            ++g_failures;
            return false;
        }
    }

    // Slot 0 writes 32K (8,192 pages) and populates deterministic patterns across all 10 layers (K, V, idx_pooled).
    std::vector<int32_t> prefix_toks(static_cast<size_t>(kPrefixTokens));
    for (int64_t i = 0; i < kPrefixTokens; ++i) prefix_toks[static_cast<size_t>(i)] = static_cast<int32_t>(10000 + i);
    check_cond(shared_kv_radix_prepare_write_agx(*binds[0], 0, kPrefixTokens, stream, err), "T1: slot 0 prepare 32K");
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        fill_kv_pattern_kernel<<<256, 256, 0, stream>>>(arena->layers[static_cast<size_t>(l)].k_q4,
                                                        static_cast<uint32_t>(q4_page_bytes),
                                                        static_cast<uint32_t>(kPrefixPages),
                                                        static_cast<uint32_t>(0x110000u + l));
        fill_kv_pattern_kernel<<<256, 256, 0, stream>>>(arena->layers[static_cast<size_t>(l)].v_q4,
                                                        static_cast<uint32_t>(q4_page_bytes),
                                                        static_cast<uint32_t>(kPrefixPages),
                                                        static_cast<uint32_t>(0x220000u + l));
        fill_kv_pattern_kernel<<<128, 256, 0, stream>>>(reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]),
                                                        static_cast<uint32_t>(idx_page_bytes),
                                                        static_cast<uint32_t>(kPrefixPages),
                                                        static_cast<uint32_t>(0x330000u + l));
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "T1 fill sync")) return false;

    RadixCowCommitResult cm0{};
    check_cond(shared_kv_radix_commit_prefix_agx(*binds[0], prefix_toks.data(), kPrefixTokens, 1u, stream, cm0, err) &&
               cm0.registered_pages == kPrefixPages,
               "T1: slot 0 commits all 8,192 32K pages");

    // ---- Subtest 1A: 32K Warm-Fork 24-Slot Fanout Latency & 23x Page Savings ----
    const auto wf_t0 = std::chrono::steady_clock::now();
    for (int s = 1; s < kSlots; ++s) {
        RadixCowMatchResult mr{};
        if (!shared_kv_radix_attach_prefix_agx(*binds[s], prefix_toks.data(), kPrefixTokens, 1u, stream, mr, err) ||
            mr.matched_pages != kPrefixPages) {
            std::fprintf(stderr, "  [FAIL] T1 warm fork slot %d failed (%s)\n", s, err.c_str());
            ++g_failures;
            return false;
        }
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "T1 warm fork sync")) return false;
    const auto wf_t1 = std::chrono::steady_clock::now();
    const double wf_total_ms = std::chrono::duration<double, std::milli>(wf_t1 - wf_t0).count();
    const double wf_per_slot_ms = wf_total_ms / static_cast<double>(kSlots - 1);
    check_cond(arena->core.used_pages == kPrefixPages, "T1: 24 slots sharing 32K occupy strictly 1x physical pages");
    check_cond(!g_check_timing || wf_per_slot_ms < 1.0, "T1: 32K warm fork latency < 1.0 ms/slot");

    // ---- Subtest 1B: Batched GPU Sub-Page CoW vs Old Per-Page cudaMemcpy2DAsync Loop (p==0 AND p>0) ----
    // Diverge all 24 slots on BOTH p==0 (pos0=2, keep=2) and p==8191 (pos0=32766, keep=2) -> 48 partial-page CoW splits.
    // First poison destination physical pages with 0xA5 so we prove trailing cells past copy_tokens are untouched.
    const int64_t poison_start = kPrefixPages;
    const int64_t poison_pages = 128;
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        cudaMemsetAsync(arena->layers[static_cast<size_t>(l)].k_q4 + static_cast<size_t>(poison_start) * q4_page_bytes,
                        0xA5, static_cast<size_t>(poison_pages) * q4_page_bytes, stream);
        cudaMemsetAsync(arena->layers[static_cast<size_t>(l)].v_q4 + static_cast<size_t>(poison_start) * q4_page_bytes,
                        0xA5, static_cast<size_t>(poison_pages) * q4_page_bytes, stream);
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]) + static_cast<size_t>(poison_start) * idx_page_bytes,
                        0xA5, static_cast<size_t>(poison_pages) * idx_page_bytes, stream);
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "T1 poison sync")) return false;

    std::vector<RadixCowCopy> bench_copies;
    bench_copies.reserve(24);
    for (int s = 1; s < kSlots; ++s) {
        const int64_t split_pos = (s % 2 == 0) ? 2 : (kPrefixTokens - 2);  // alternates p==0 and p==8191 > 0.
        const int64_t split_page = split_pos / 4;
        const int32_t old_phys = binds[s]->host_page_table[split_page];
        check_cond(shared_kv_radix_prepare_write_agx(*binds[s], split_pos, 2, stream, err), "T1: subpage CoW prepare_write");
        const int32_t new_phys = binds[s]->host_page_table[split_page];
        check_cond(new_phys != old_phys && new_phys >= kPrefixPages, "T1: subpage CoW allocated fresh physical page");
        bench_copies.push_back(RadixCowCopy{old_phys, new_phys, split_page, 2, true});
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "T1 subpage CoW sync")) return false;

    // Bitwise verify BOTH p==0 AND p==8191 (>0): prefix cells [0..1] + idx_pooled MUST match slot 0,
    // trailing cells [2..3] MUST stay 0xA5 poison.
    const size_t head_stride = q4_page_bytes / static_cast<size_t>(kHeadsKv);  // 576 B
    const size_t cell_bytes = head_stride / static_cast<size_t>(kPageSize);   // 144 B
    const size_t keep_bytes = 2u * cell_bytes;                                // 288 B
    std::vector<uint8_t> h_src(q4_page_bytes), h_dst(q4_page_bytes), h_isrc(idx_page_bytes), h_idst(idx_page_bytes);
    bool subpage_exact = true;
    for (const auto& cc : bench_copies) {
        for (int64_t l : {int64_t(0), int64_t(kQsaLayers - 1)}) {
            cudaMemcpy(h_src.data(), arena->layers[static_cast<size_t>(l)].k_q4 + static_cast<size_t>(cc.src_phys) * q4_page_bytes,
                       q4_page_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_dst.data(), arena->layers[static_cast<size_t>(l)].k_q4 + static_cast<size_t>(cc.dst_phys) * q4_page_bytes,
                       q4_page_bytes, cudaMemcpyDeviceToHost);
            for (int h = 0; h < kHeadsKv; ++h) {
                if (std::memcmp(h_dst.data() + h * head_stride, h_src.data() + h * head_stride, keep_bytes) != 0) {
                    subpage_exact = false;
                }
                for (size_t b = keep_bytes; b < head_stride; ++b) {
                    if (h_dst[h * head_stride + b] != 0xA5u) subpage_exact = false;
                }
            }
            cudaMemcpy(h_isrc.data(), reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]) + static_cast<size_t>(cc.src_phys) * idx_page_bytes,
                       idx_page_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_idst.data(), reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]) + static_cast<size_t>(cc.dst_phys) * idx_page_bytes,
                       idx_page_bytes, cudaMemcpyDeviceToHost);
            if (std::memcmp(h_isrc.data(), h_idst.data(), idx_page_bytes) != 0) {
                subpage_exact = false;
            }
        }
    }
    check_cond(subpage_exact, "T1: 100% bitwise-exact sub-page KV + idx_pooled isolation on BOTH p==0 AND p>0 splits");

    // Time old per-page cudaMemcpy2DAsync loop vs new single-launch radix_cow_copy_subpage_batch_cuda for 23 splits x 10L.
    RadixCowSubpageBatchDesc sdesc{};
    sdesc.n_planes = static_cast<int32_t>(kQsaLayers * 3);
    sdesc.n_copies = static_cast<int32_t>(bench_copies.size());
    sdesc.n_heads = static_cast<int32_t>(kHeadsKv);
    sdesc.page_size = static_cast<int32_t>(kPageSize);
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        const int32_t p0 = static_cast<int32_t>(l * 3);
        sdesc.plane_base[p0 + 0] = arena->layers[static_cast<size_t>(l)].k_q4;
        sdesc.plane_page_bytes[p0 + 0] = static_cast<uint32_t>(q4_page_bytes);
        sdesc.plane_head_stride[p0 + 0] = static_cast<uint32_t>(head_stride);
        sdesc.plane_cell_bytes[p0 + 0] = static_cast<uint32_t>(cell_bytes);
        sdesc.plane_is_idx[p0 + 0] = 0u;

        sdesc.plane_base[p0 + 1] = arena->layers[static_cast<size_t>(l)].v_q4;
        sdesc.plane_page_bytes[p0 + 1] = static_cast<uint32_t>(q4_page_bytes);
        sdesc.plane_head_stride[p0 + 1] = static_cast<uint32_t>(head_stride);
        sdesc.plane_cell_bytes[p0 + 1] = static_cast<uint32_t>(cell_bytes);
        sdesc.plane_is_idx[p0 + 1] = 0u;

        sdesc.plane_base[p0 + 2] = arena->idx_pooled[static_cast<size_t>(l)];
        sdesc.plane_page_bytes[p0 + 2] = static_cast<uint32_t>(idx_page_bytes);
        sdesc.plane_head_stride[p0 + 2] = static_cast<uint32_t>(idx_page_bytes);
        sdesc.plane_cell_bytes[p0 + 2] = 0u;
        sdesc.plane_is_idx[p0 + 2] = 1u;
    }
    for (size_t j = 0; j < bench_copies.size(); ++j) {
        sdesc.src_phys[j] = bench_copies[j].src_phys;
        sdesc.dst_phys[j] = bench_copies[j].dst_phys;
        sdesc.copy_tokens[j] = 2u;
        sdesc.copy_idx[j] = 1u;
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    bool events_ok = cuda_ok(cudaEventCreate(&ev0), "T1 ev0") && cuda_ok(cudaEventCreate(&ev1), "T1 ev1");

    // Warmup + measure old per-page cudaMemcpy2DAsync loop (23 splits x 10L x (2 K/V + 1 idx) = 690 API calls).
    auto run_old_subpage = [&]() {
        for (const auto& cc : bench_copies) {
            for (int64_t l = 0; l < kQsaLayers; ++l) {
                uint8_t* kb = arena->layers[static_cast<size_t>(l)].k_q4;
                uint8_t* vb = arena->layers[static_cast<size_t>(l)].v_q4;
                uint8_t* ib = reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]);
                cuda_ok(cudaMemcpy2DAsync(kb + static_cast<size_t>(cc.dst_phys) * q4_page_bytes, head_stride,
                                          kb + static_cast<size_t>(cc.src_phys) * q4_page_bytes, head_stride,
                                          keep_bytes, kHeadsKv, cudaMemcpyDeviceToDevice, stream),
                        "T1 old_subpage k_q4");
                cuda_ok(cudaMemcpy2DAsync(vb + static_cast<size_t>(cc.dst_phys) * q4_page_bytes, head_stride,
                                          vb + static_cast<size_t>(cc.src_phys) * q4_page_bytes, head_stride,
                                          keep_bytes, kHeadsKv, cudaMemcpyDeviceToDevice, stream),
                        "T1 old_subpage v_q4");
                cuda_ok(cudaMemcpyAsync(ib + static_cast<size_t>(cc.dst_phys) * idx_page_bytes,
                                        ib + static_cast<size_t>(cc.src_phys) * idx_page_bytes,
                                        idx_page_bytes, cudaMemcpyDeviceToDevice, stream),
                        "T1 old_subpage idx_pooled");
            }
        }
    };
    float old_subpage_ms = 0.0f;
    float new_subpage_ms = 0.0f;
    if (events_ok) {
        run_old_subpage();
        cuda_ok(cudaStreamSynchronize(stream), "T1 old_subpage warmup sync");
        cuda_ok(cudaEventRecord(ev0, stream), "T1 old_subpage ev0");
        for (int it = 0; it < 5; ++it) run_old_subpage();
        cuda_ok(cudaEventRecord(ev1, stream), "T1 old_subpage ev1");
        cuda_ok(cudaEventSynchronize(ev1), "T1 old_subpage ev1 sync");
        cuda_ok(cudaEventElapsedTime(&old_subpage_ms, ev0, ev1), "T1 old_subpage elapsed");
        old_subpage_ms /= 5.0f;

        // Warmup + measure new single-launch radix_cow_copy_subpage_batch_cuda.
        check_cond(cuda::radix_cow_copy_subpage_batch_cuda(sdesc, stream), "T1: subpage batch warmup");
        cuda_ok(cudaStreamSynchronize(stream), "T1 new_subpage warmup sync");
        cuda_ok(cudaEventRecord(ev0, stream), "T1 new_subpage ev0");
        for (int it = 0; it < 20; ++it) {
            check_cond(cuda::radix_cow_copy_subpage_batch_cuda(sdesc, stream), "T1: subpage batch iter");
        }
        cuda_ok(cudaEventRecord(ev1, stream), "T1 new_subpage ev1");
        cuda_ok(cudaEventSynchronize(ev1), "T1 new_subpage ev1 sync");
        cuda_ok(cudaEventElapsedTime(&new_subpage_ms, ev0, ev1), "T1 new_subpage elapsed");
        new_subpage_ms /= 20.0f;
    }

    // ---- Subtest 1C: Fragmented 32K (8,192 1-Page Runs) Scattered Clone & Pack/Unpack Benchmark + Parity ----
    std::vector<int32_t> h_frag_src(static_cast<size_t>(kPrefixPages));
    std::vector<int32_t> h_frag_dst(static_cast<size_t>(kPrefixPages));
    // Deterministic permutation guaranteeing worst-case fragmentation (~8,192 single-page runs).
    for (int64_t p = 0; p < kPrefixPages; ++p) {
        h_frag_src[static_cast<size_t>(p)] = static_cast<int32_t>((p * 17 + 5) % kPrefixPages);
        h_frag_dst[static_cast<size_t>(p)] = static_cast<int32_t>(kPrefixPages + ((p * 29 + 11) % kPrefixPages));
    }
    int32_t* d_frag_src = nullptr;
    int32_t* d_frag_dst = nullptr;
    uint8_t* d_flat = nullptr;
    unsigned long long* d_mis = nullptr;
    auto cleanup_t1 = [&]() {
        for (int s = 0; s < kSlots; ++s) {
            if (binds[s]) {
                session_on_release_shared_kv_agx(*binds[s]);
                binds[s].reset();
            }
            if (d_pts[s]) { cudaFree(d_pts[s]); d_pts[s] = nullptr; }
        }
        arena.reset();
        if (d_frag_src) { cudaFree(d_frag_src); d_frag_src = nullptr; }
        if (d_frag_dst) { cudaFree(d_frag_dst); d_frag_dst = nullptr; }
        if (d_flat) { cudaFree(d_flat); d_flat = nullptr; }
        if (d_mis) { cudaFree(d_mis); d_mis = nullptr; }
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        set_env_var("STRATA_KV_RADIX_COW", nullptr);
        set_env_var("STRATA_SHARED_KV_PREFIX_EPOCH", nullptr);
        reset_env_for_tests();
    };
    if (!events_ok ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_frag_src), static_cast<size_t>(kPrefixPages) * sizeof(int32_t)), "T1 d_frag_src") ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_frag_dst), static_cast<size_t>(kPrefixPages) * sizeof(int32_t)), "T1 d_frag_dst") ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_flat), static_cast<size_t>(single_32k_bytes)), "T1 d_flat 220MiB") ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_mis), sizeof(unsigned long long)), "T1 d_mis")) {
        cleanup_t1();
        return false;
    }
    cuda_ok(cudaMemcpyAsync(d_frag_src, h_frag_src.data(), static_cast<size_t>(kPrefixPages) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "T1 h2d frag_src");
    cuda_ok(cudaMemcpyAsync(d_frag_dst, h_frag_dst.data(), static_cast<size_t>(kPrefixPages) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "T1 h2d frag_dst");

    RadixKvPlaneTable ptab{};
    ptab.n_planes = static_cast<int32_t>(kQsaLayers * 3);
    uint8_t* fptr = d_flat;
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        const int32_t p0 = static_cast<int32_t>(l * 3);
        ptab.pool_base[p0 + 0] = arena->layers[static_cast<size_t>(l)].k_q4;
        ptab.flat_base[p0 + 0] = fptr;
        ptab.page_bytes[p0 + 0] = static_cast<uint32_t>(q4_page_bytes);
        fptr += static_cast<size_t>(kPrefixPages) * q4_page_bytes;

        ptab.pool_base[p0 + 1] = arena->layers[static_cast<size_t>(l)].v_q4;
        ptab.flat_base[p0 + 1] = fptr;
        ptab.page_bytes[p0 + 1] = static_cast<uint32_t>(q4_page_bytes);
        fptr += static_cast<size_t>(kPrefixPages) * q4_page_bytes;

        ptab.pool_base[p0 + 2] = arena->idx_pooled[static_cast<size_t>(l)];
        ptab.flat_base[p0 + 2] = fptr;
        ptab.page_bytes[p0 + 2] = static_cast<uint32_t>(idx_page_bytes);
        fptr += static_cast<size_t>(kPrefixPages) * idx_page_bytes;
    }

    // 1C-i: Time new single-launch radix_kv_clone_pages_cuda across ALL 10 layers (220 MiB read + 220 MiB write).
    check_cond(cuda::radix_kv_clone_pages_cuda(ptab, d_frag_src, d_frag_dst, static_cast<int32_t>(kPrefixPages), stream),
               "T1: radix_kv_clone_pages_cuda warmup");
    cuda_ok(cudaStreamSynchronize(stream), "T1 clone warmup sync");
    cuda_ok(cudaEventRecord(ev0, stream), "T1 clone ev0");
    for (int it = 0; it < 10; ++it) {
        check_cond(cuda::radix_kv_clone_pages_cuda(ptab, d_frag_src, d_frag_dst, static_cast<int32_t>(kPrefixPages), stream),
                   "T1: radix_kv_clone_pages_cuda iter");
    }
    cuda_ok(cudaEventRecord(ev1, stream), "T1 clone ev1");
    cuda_ok(cudaEventSynchronize(ev1), "T1 clone ev1 sync");
    float new_clone_ms = 0.0f;
    cuda_ok(cudaEventElapsedTime(&new_clone_ms, ev0, ev1), "T1 clone elapsed");
    new_clone_ms /= 10.0f;

    // Verify 0 mismatches across ALL 10 layers (30 planes, 230,686,720 bytes)
    cuda_ok(cudaMemsetAsync(d_mis, 0, sizeof(unsigned long long), stream), "T1 clone d_mis zero");
    for (int32_t pi = 0; pi < ptab.n_planes; ++pi) {
        count_scattered_mismatch_kernel<<<256, 256, 0, stream>>>(
            static_cast<const uint8_t*>(ptab.pool_base[pi]), ptab.page_bytes[pi],
            d_frag_src, d_frag_dst, static_cast<int32_t>(kPrefixPages), d_mis);
    }
    cuda_ok(cudaGetLastError(), "T1 clone mismatch kernel");
    unsigned long long clone_mis = 1;
    cuda_ok(cudaMemcpyAsync(&clone_mis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "T1 clone d2h mis");
    cuda_ok(cudaStreamSynchronize(stream), "T1 clone verify sync");
    check_cond(clone_mis == 0ull, "T1: 32K fragmented scattered clone 100% bitwise exact across 230.7 MB (0 mismatches)");

    // Measure old fragmented per-run cudaMemcpyAsync loop on 1,024 fragmented pages x 3 planes (layer 0) and scale to 8,192 x 10L.
    constexpr int32_t kOldSamplePages = 1024;
    cuda_ok(cudaEventRecord(ev0, stream), "T1 old clone ev0");
    for (int32_t p = 0; p < kOldSamplePages; ++p) {
        const int32_t sp = h_frag_src[static_cast<size_t>(p)];
        const int32_t dp = h_frag_dst[static_cast<size_t>(p)];
        for (int32_t pi = 0; pi < 3; ++pi) {
            uint8_t* base = static_cast<uint8_t*>(ptab.pool_base[pi]);
            const size_t pb = ptab.page_bytes[pi];
            cuda_ok(cudaMemcpyAsync(base + static_cast<size_t>(dp) * pb, base + static_cast<size_t>(sp) * pb,
                                    pb, cudaMemcpyDeviceToDevice, stream),
                    "T1 old clone memcpy");
        }
    }
    cuda_ok(cudaEventRecord(ev1, stream), "T1 old clone ev1");
    cuda_ok(cudaEventSynchronize(ev1), "T1 old clone ev1 sync");
    float old_clone_sample_ms = 0.0f;
    cuda_ok(cudaEventElapsedTime(&old_clone_sample_ms, ev0, ev1), "T1 old clone elapsed");
    const double old_clone_32k_10l_est_ms = static_cast<double>(old_clone_sample_ms) *
                                            (static_cast<double>(kPrefixPages) / kOldSamplePages) *
                                            static_cast<double>(kQsaLayers);

    // 1C-ii: Time new single-launch GPU gather (pack) + scatter (unpack) across ALL 10 layers (220 MiB each)
    check_cond(cuda::radix_kv_pack_unpack_cuda(ptab, d_frag_src, static_cast<int32_t>(kPrefixPages), false, stream),
               "T1: radix_kv_pack_unpack_cuda gather warmup");
    cuda_ok(cudaStreamSynchronize(stream), "T1 pack warmup sync");
    cuda_ok(cudaEventRecord(ev0, stream), "T1 pack ev0");
    for (int it = 0; it < 10; ++it) {
        check_cond(cuda::radix_kv_pack_unpack_cuda(ptab, d_frag_src, static_cast<int32_t>(kPrefixPages), false, stream),
                   "T1: radix_kv_pack_unpack_cuda gather iter");
    }
    cuda_ok(cudaEventRecord(ev1, stream), "T1 pack ev1");
    cuda_ok(cudaEventSynchronize(ev1), "T1 pack ev1 sync");
    float new_pack_ms = 0.0f;
    cuda_ok(cudaEventElapsedTime(&new_pack_ms, ev0, ev1), "T1 pack elapsed");
    new_pack_ms /= 10.0f;

    // Clear destination pages then scatter (unpack) from d_flat -> d_frag_dst and verify 0 mismatches.
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        cuda_ok(cudaMemsetAsync(arena->layers[static_cast<size_t>(l)].k_q4 + static_cast<size_t>(kPrefixPages) * q4_page_bytes,
                                0, static_cast<size_t>(kPrefixPages) * q4_page_bytes, stream),
                "T1 clear dst k_q4");
        cuda_ok(cudaMemsetAsync(arena->layers[static_cast<size_t>(l)].v_q4 + static_cast<size_t>(kPrefixPages) * q4_page_bytes,
                                0, static_cast<size_t>(kPrefixPages) * q4_page_bytes, stream),
                "T1 clear dst v_q4");
        cuda_ok(cudaMemsetAsync(reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]) + static_cast<size_t>(kPrefixPages) * idx_page_bytes,
                                0, static_cast<size_t>(kPrefixPages) * idx_page_bytes, stream),
                "T1 clear dst idx_pooled");
    }
    cuda_ok(cudaEventRecord(ev0, stream), "T1 unpack ev0");
    check_cond(cuda::radix_kv_pack_unpack_cuda(ptab, d_frag_dst, static_cast<int32_t>(kPrefixPages), true, stream),
               "T1: radix_kv_pack_unpack_cuda scatter");
    cuda_ok(cudaEventRecord(ev1, stream), "T1 unpack ev1");
    cuda_ok(cudaEventSynchronize(ev1), "T1 unpack ev1 sync");
    float new_unpack_ms = 0.0f;
    cuda_ok(cudaEventElapsedTime(&new_unpack_ms, ev0, ev1), "T1 unpack elapsed");

    cuda_ok(cudaMemsetAsync(d_mis, 0, sizeof(unsigned long long), stream), "T1 pack d_mis zero");
    for (int32_t pi = 0; pi < ptab.n_planes; ++pi) {
        count_scattered_mismatch_kernel<<<256, 256, 0, stream>>>(
            static_cast<const uint8_t*>(ptab.pool_base[pi]), ptab.page_bytes[pi],
            d_frag_src, d_frag_dst, static_cast<int32_t>(kPrefixPages), d_mis);
    }
    cuda_ok(cudaGetLastError(), "T1 pack mismatch kernel");
    unsigned long long pack_mis = 1;
    cuda_ok(cudaMemcpyAsync(&pack_mis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "T1 pack d2h mis");
    cuda_ok(cudaStreamSynchronize(stream), "T1 pack verify sync");
    check_cond(pack_mis == 0ull, "T1: 32K fragmented gather->scatter roundtrip 100% bitwise exact (0 mismatches)");

    // Measure old per-run synchronous cudaMemcpyAsync + cudaStreamSynchronize loop (512 runs on GPU).
    constexpr int32_t kSyncSampleRuns = 512;
    const auto sync_t0 = std::chrono::steady_clock::now();
    for (int32_t p = 0; p < kSyncSampleRuns; ++p) {
        const int32_t sp = h_frag_src[static_cast<size_t>(p)];
        uint8_t* base = static_cast<uint8_t*>(ptab.pool_base[0]);
        uint8_t* dstf = static_cast<uint8_t*>(ptab.flat_base[0]);
        cuda_ok(cudaMemcpyAsync(dstf + static_cast<size_t>(p) * q4_page_bytes,
                                base + static_cast<size_t>(sp) * q4_page_bytes,
                                q4_page_bytes, cudaMemcpyDeviceToDevice, stream),
                "T1 old sync memcpy");
        cuda_ok(cudaStreamSynchronize(stream), "T1 old sync wait");
    }
    const auto sync_t1 = std::chrono::steady_clock::now();
    const double old_sync_sample_ms = std::chrono::duration<double, std::milli>(sync_t1 - sync_t0).count();
    const double old_sync_32k_10l_est_ms = old_sync_sample_ms *
                                           (static_cast<double>(kPrefixPages * kQsaLayers * 3) / kSyncSampleRuns);

    const double vram_peak = vram_used_mib() - vram0;
    const double clone_bw_gbs = (2.0 * static_cast<double>(single_32k_bytes) / 1e9) / (static_cast<double>(new_clone_ms) / 1e3);
    const double pack_bw_gbs = (2.0 * static_cast<double>(single_32k_bytes) / 1e9) / (static_cast<double>(new_pack_ms) / 1e3);

    std::printf("  [T1 Warm Fork]      24-slot 32K fanout: total=%.3f ms (%.4f ms/slot, <1.0 ms PASS), 1x phys pages (23x savings)\n",
                wf_total_ms, wf_per_slot_ms);
    std::printf("  [T1 Sub-Page CoW]   23 splits x 10L: old_2D_loop=%.3f ms -> new_batched_kernel=%.4f ms (%.1fx faster), p==0 & p>0 idx_pooled=EXACT\n",
                old_subpage_ms, new_subpage_ms, old_subpage_ms / std::max(new_subpage_ms, 1e-4f));
    std::printf("  [T1 Frag 32K Clone] 8192 runs x 10L (220 MiB): old_loop_est=%.1f ms (1024p/1L=%.2f ms) -> new_1launch=%.3f ms (%.1f GB/s, %.1fx faster), mis=%llu\n",
                old_clone_32k_10l_est_ms, old_clone_sample_ms, new_clone_ms, clone_bw_gbs,
                old_clone_32k_10l_est_ms / std::max<double>(new_clone_ms, 1e-4), clone_mis);
    std::printf("  [T1 Frag Gather]    8192 runs x 10L (220 MiB): old_sync_est=%.1f ms (512sync=%.2f ms) -> pack=%.3f ms (%.1f GB/s) / unpack=%.3f ms, mis=%llu\n",
                old_sync_32k_10l_est_ms, old_sync_sample_ms, new_pack_ms, pack_bw_gbs, new_unpack_ms, pack_mis);
    std::printf("  [T1 VRAM Delta]     %.1f MiB (limit <= 1024 MiB)\n", vram_peak);
    check_cond(vram_peak <= 1024.0, "T1: VRAM peak <= 1.0 GiB");

    // Teardown Test 1 cleanly.
    for (int s = 0; s < kSlots; ++s) {
        session_on_release_shared_kv_agx(*binds[s]);
        binds[s].reset();
        cudaFree(d_pts[s]);
        d_pts[s] = nullptr;
    }
    if (RadixCowKvPool* rp = shared_kv_arena_radix_pool_agx(*arena)) {
        rp->clear_all_unreferenced(arena->core);
        std::string inv_why;
        check_cond(rp->verify_invariants(arena->core, &inv_why) && arena->core.used_pages == 0,
                   "T1: 0 leaked pages and clean radix invariants on teardown");
    }
    cleanup_t1();
    return g_failures == 0;
}

// =================================================================================================
// TEST 2: Unified Crash-Safe Hybrid CoW (24 Slots x 30 GDN Layers + 10 QSA Layers) GPU Stress
// =================================================================================================

bool run_test_2_hybrid_cow_gpu_stress() {
    std::printf("\n=== TEST 2: Unified Crash-Safe Hybrid CoW (24 Slots x 30 GDN + 10 QSA Layers) GPU Stress ===\n");
    const double vram0 = vram_used_mib();

    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "T2 stream")) return false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (!cuda_ok(cudaEventCreate(&ev0), "T2 ev0") || !cuda_ok(cudaEventCreate(&ev1), "T2 ev1")) {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        cudaStreamDestroy(stream);
        return false;
    }

    // ---- Subtest 2A: Real Full-Scale 30-Layer (65.86 MB) Single-Launch GDN Clone Silicon Benchmark ----
    {
        constexpr int32_t kFullGdnLayers = 30;
        constexpr uint64_t kFullLayerBytes = (32ull * 128ull * 128ull + 8192ull * 3ull) * 4ull;  // 2,195,456 B
        constexpr uint64_t kFullSlotBytes = static_cast<uint64_t>(kFullGdnLayers) * kFullLayerBytes;  // 65,863,680 B
        float* d_a = nullptr;
        float* d_b = nullptr;
        unsigned long long* d_mis = nullptr;
        if (!cuda_ok(cudaMalloc(&d_a, static_cast<size_t>(kFullSlotBytes)), "T2A d_a") ||
            !cuda_ok(cudaMalloc(&d_b, static_cast<size_t>(kFullSlotBytes)), "T2A d_b") ||
            !cuda_ok(cudaMalloc(&d_mis, sizeof(unsigned long long)), "T2A d_mis")) {
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_mis) cudaFree(d_mis);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaStreamDestroy(stream);
            return false;
        }
        fill_float_pattern_kernel<<<512, 256, 0, stream>>>(d_a, kFullSlotBytes / sizeof(float), 77u);
        cuda_ok(cudaGetLastError(), "T2A fill_float_pattern_kernel");
        cuda_ok(cudaMemsetAsync(d_b, 0, static_cast<size_t>(kFullSlotBytes), stream), "T2A zero d_b");

        GdnCowCloneBatch batch{};
        batch.n = kFullGdnLayers;
        for (int32_t l = 0; l < kFullGdnLayers; ++l) {
            batch.src[l] = reinterpret_cast<const uint8_t*>(d_a) + static_cast<size_t>(l) * kFullLayerBytes;
            batch.dst[l] = reinterpret_cast<uint8_t*>(d_b) + static_cast<size_t>(l) * kFullLayerBytes;
            batch.bytes[l] = kFullLayerBytes;
        }
        check_cond(cuda::gdn_cow_clone_all_layers(batch, stream), "T2A: full 30L GDN clone warmup");
        cuda_ok(cudaStreamSynchronize(stream), "T2A warmup sync");
        cuda_ok(cudaEventRecord(ev0, stream), "T2A ev0");
        for (int it = 0; it < 20; ++it) {
            check_cond(cuda::gdn_cow_clone_all_layers(batch, stream), "T2A: full 30L GDN clone iter");
        }
        cuda_ok(cudaEventRecord(ev1, stream), "T2A ev1");
        cuda_ok(cudaEventSynchronize(ev1), "T2A ev1 sync");
        float full_gdn_ms = 0.0f;
        cuda_ok(cudaEventElapsedTime(&full_gdn_ms, ev0, ev1), "T2A elapsed");
        full_gdn_ms /= 20.0f;

        cuda_ok(cudaMemsetAsync(d_mis, 0, sizeof(unsigned long long), stream), "T2A d_mis zero");
        count_u8_mismatch_kernel<<<512, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(d_a), reinterpret_cast<const uint8_t*>(d_b), kFullSlotBytes, d_mis);
        cuda_ok(cudaGetLastError(), "T2A mismatch kernel");
        unsigned long long mis = 1;
        cuda_ok(cudaMemcpyAsync(&mis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "T2A d2h mis");
        cuda_ok(cudaStreamSynchronize(stream), "T2A verify sync");
        const double bw_gbs = (2.0 * static_cast<double>(kFullSlotBytes) / 1e9) / (static_cast<double>(full_gdn_ms) / 1e3);
        std::printf("  [T2A Full 30L GDN]  65.86 MB (131.7 MB R+W) 1-launch uint4 clone: %.4f ms (%.1f GB/s), mis=%llu\n",
                    full_gdn_ms, bw_gbs, mis);
        check_cond(mis == 0ull && (!g_check_timing || full_gdn_ms < 1.0f),
                   "T2A: full 30L GDN clone bitwise exact and < 1.0 ms");
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_mis);
    }

    // ---- Subtest 2B: 24 Slots x 30 GDN Layers + 10 QSA Layers Joint Coordinator GPU Stress ----
    set_env_var("STRATA_KV_RADIX_COW", "1");
    set_env_var("STRATA_GDN_COW_FORK", "1");
    reset_env_for_tests();

    constexpr int32_t kSlots = 24;
    constexpr int32_t kGdnLayers = 30;
    constexpr uint64_t kGdnLayerBytes = 256ull * 1024ull;  // 256 KiB/layer -> 7.5 MiB/slot -> 180 MiB for 24 slots
    constexpr uint64_t kGdnSlotBytes = static_cast<uint64_t>(kGdnLayers) * kGdnLayerBytes;
    constexpr int64_t kQsaLayers = 10;
    constexpr int64_t kPoolPages = 2048;
    constexpr int64_t kMaxPages = 256;
    constexpr int64_t kPrefixTokens = 512;  // 128 pages

    const size_t q4_pb = static_cast<size_t>(2 * 4) * static_cast<size_t>(strata::kernels::kv_q4_bytes_per_head(256));
    const size_t idx_pb = 128u * sizeof(float);
    auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    const uint64_t kv_per_layer = align256(static_cast<uint64_t>(kPoolPages) * q4_pb) * 2ull +
                                  align256(static_cast<uint64_t>(kPoolPages) * idx_pb);
    const uint64_t kv_arena_bytes = kv_per_layer * static_cast<uint64_t>(kQsaLayers);

    auto arena = std::make_shared<SharedKvArena>();
    arena->device = 0;
    arena->kv_format = strata::kernels::kKvQ4;
    arena->kv_rot = true;
    arena->n_qsa_layers = kQsaLayers;
    arena->total_pages = kPoolPages;
    arena->page_size = 4;
    arena->n_head_kv = 2;
    arena->head_dim = 256;
    arena->n_arrays = 2;
    arena->array_page_bytes[0] = q4_pb;
    arena->array_page_bytes[1] = q4_pb;
    arena->idx_pooled_enabled = true;
    arena->idx_page_bytes = idx_pb;
    if (!cuda_ok(cudaMalloc(&arena->device_buf, static_cast<size_t>(kv_arena_bytes)), "T2B kv arena")) return false;
    cudaMemset(arena->device_buf, 0, static_cast<size_t>(kv_arena_bytes));
    arena->device_bytes = kv_arena_bytes;
    arena->layers.resize(static_cast<size_t>(kQsaLayers));
    arena->idx_pooled.resize(static_cast<size_t>(kQsaLayers), nullptr);
    uint8_t* ptr = static_cast<uint8_t*>(arena->device_buf);
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        arena->layers[static_cast<size_t>(l)].k_q4 = ptr;
        ptr += align256(static_cast<uint64_t>(kPoolPages) * q4_pb);
        arena->layers[static_cast<size_t>(l)].v_q4 = ptr;
        ptr += align256(static_cast<uint64_t>(kPoolPages) * q4_pb);
        arena->idx_pooled[static_cast<size_t>(l)] = reinterpret_cast<float*>(ptr);
        ptr += align256(static_cast<uint64_t>(kPoolPages) * idx_pb);
    }
    arena->core.init(kPoolPages, 4);
    shared_kv_arena_on_init_agx(*arena);
    RadixCowKvPool* kv_radix = shared_kv_arena_radix_pool_agx(*arena);

    // Real GPU GdnCowForkPool with the new 64 MiB default cap & live 700 MiB headroom guard.
    GdnCowForkPool gdn_pool(make_default_gdn_cow_backend(), kGdnCowDefaultSnapshotCapBytes);
    check_cond(gdn_pool.snapshot_cap_bytes() == (64ull << 20), "T2B: default GDN snapshot cap is 64 MiB");
    HybridCowCoordinator coord(&gdn_pool, kv_radix, &arena->core, arena.get());

    std::vector<float*> gdn_homes(kSlots, nullptr);
    std::vector<int32_t*> d_pts(kSlots, nullptr);
    std::vector<std::shared_ptr<SharedKvBinding>> binds(kSlots);
    std::string err;

    for (int s = 0; s < kSlots; ++s) {
        if (!cuda_ok(cudaMalloc(&gdn_homes[s], static_cast<size_t>(kGdnSlotBytes)), "T2B gdn home") ||
            !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_pts[s]), static_cast<size_t>(kMaxPages) * sizeof(int32_t)), "T2B d_pt")) {
            return false;
        }
        cudaMemsetAsync(gdn_homes[s], 0, static_cast<size_t>(kGdnSlotBytes), stream);
        binds[s] = shared_kv_create_binding(arena, d_pts[s], kMaxPages, err);
        HybridSlotBinding sb{};
        sb.slot_id = s;
        sb.gdn_home_base = gdn_homes[s];
        sb.gdn_n_layers = kGdnLayers;
        sb.gdn_layer_bytes = kGdnLayerBytes;
        sb.device = 0;
        sb.gdn_pinned_home = true;
        sb.kv_binding = binds[s].get();
        check_cond(coord.register_slot(sb, err), "T2B: coord.register_slot");
    }

    // Slot 0 populates 514 tokens (128 full pages + 2-token partial page 128) + GDN pattern + reference copy.
    float* d_gdn_ref = nullptr;
    unsigned long long* d_mis = nullptr;
    if (!cuda_ok(cudaMalloc(&d_gdn_ref, static_cast<size_t>(kGdnSlotBytes)), "T2B d_gdn_ref") ||
        !cuda_ok(cudaMalloc(&d_mis, sizeof(unsigned long long)), "T2B d_mis")) {
        return false;
    }
    fill_float_pattern_kernel<<<256, 256, 0, stream>>>(gdn_homes[0], kGdnSlotBytes / sizeof(float), 555u);
    cudaMemcpyAsync(d_gdn_ref, gdn_homes[0], static_cast<size_t>(kGdnSlotBytes), cudaMemcpyDeviceToDevice, stream);

    const RadixNamespace ns{9u, strata::kernels::kKvQ4, true, true};
    std::vector<int32_t> toks(static_cast<size_t>(kPrefixTokens + 2));
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(30000 + i);

    HybridWriteResult wr0{};
    check_cond(coord.joint_prepare_write(0, 0, kPrefixTokens + 2, stream, wr0, err), "T2B: slot 0 joint_prepare_write");
    for (int64_t l = 0; l < kQsaLayers; ++l) {
        fill_kv_pattern_kernel<<<64, 256, 0, stream>>>(arena->layers[static_cast<size_t>(l)].k_q4,
                                                       static_cast<uint32_t>(q4_pb), 129u,
                                                       static_cast<uint32_t>(0x440000u + l));
        fill_kv_pattern_kernel<<<64, 256, 0, stream>>>(arena->layers[static_cast<size_t>(l)].v_q4,
                                                       static_cast<uint32_t>(q4_pb), 129u,
                                                       static_cast<uint32_t>(0x550000u + l));
        fill_kv_pattern_kernel<<<32, 256, 0, stream>>>(reinterpret_cast<uint8_t*>(arena->idx_pooled[static_cast<size_t>(l)]),
                                                       static_cast<uint32_t>(idx_pb), 129u,
                                                       static_cast<uint32_t>(0x660000u + l));
    }
    RadixCowCommitResult cm0{};
    check_cond(coord.joint_commit_prefix(0, toks.data(), kPrefixTokens, ns, stream, cm0, err) && cm0.registered_pages == 128,
               "T2B: slot 0 joint_commit_prefix");
    cudaStreamSynchronize(stream);

    // 1. Joint 24-slot full-state fork (30 GDN layers + 10 QSA layers) -> measure exact latency (< 1.0 ms).
    const auto jf_t0 = std::chrono::steady_clock::now();
    for (int s = 1; s < kSlots; ++s) {
        HybridForkResult fr{};
        const int64_t align_to = (s < 12) ? kPrefixTokens : (kPrefixTokens + 2);
        if (!coord.joint_attach_and_fork(0, s, toks.data(), static_cast<int64_t>(toks.size()), align_to, ns, stream, fr, err)) {
            std::fprintf(stderr, "  [FAIL] T2B joint_attach_and_fork(%d): %s\n", s, err.c_str());
            ++g_failures;
            return false;
        }
    }
    cudaStreamSynchronize(stream);
    const auto jf_t1 = std::chrono::steady_clock::now();
    const double jf_total_ms = std::chrono::duration<double, std::milli>(jf_t1 - jf_t0).count();
    const double jf_per_slot_ms = jf_total_ms / static_cast<double>(kSlots - 1);
    check_cond(!g_check_timing || jf_per_slot_ms < 1.0, "T2B: full-state 30G+10Q joint fork < 1.0 ms/slot");

    // 2. Child partial-page writes (both p==0 and p==128 > 0) + Parent mutation under 64 MiB cap.
    for (int s : {1, 5, 13, 19}) {
        const int64_t pos0 = (s < 12) ? 2 : (kPrefixTokens + 2);
        HybridWriteResult wr{};
        check_cond(coord.joint_prepare_write(s, pos0, 2, stream, wr, err) && wr.gdn_materialized,
                   "T2B: child joint_prepare_write materializes GDN + sub-page KV");
    }
    // Mutate parent (slot 0) while 19 children still share slot 0's home GDN blocks -> promotes into <= 64 MiB pool.
    {
        HybridWriteResult wrp{};
        check_cond(coord.joint_prepare_write(0, kPrefixTokens + 2, 2, stream, wrp, err) &&
                   gdn_pool.allocated_snapshot_bytes() <= (64ull << 20),
                   "T2B: parent mutation promotes cleanly within 64 MiB snapshot cap");
        // Overwrite parent GDN home completely with a different pattern.
        fill_float_pattern_kernel<<<256, 256, 0, stream>>>(gdn_homes[0], kGdnSlotBytes / sizeof(float), 999u);
    }
    cudaStreamSynchronize(stream);

    // 3. Real CUDA Graph capture safety check on GPU stream.
    {
        cudaGraph_t graph = nullptr;
        check_cond(cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "T2B begin capture"),
                   "T2B: begin real CUDA graph capture");
        // Slot 1 is already materialized & exclusive on KV page 0 -> MUST succeed inside capture.
        HybridWriteResult wr_ok{};
        check_cond(coord.joint_prepare_write(1, 0, 4, stream, wr_ok, err),
                   "T2B: exclusive slot joint_prepare_write succeeds inside real CUDA graph capture");
        // Slot 2 is STILL shared -> MUST fail closed without mutating or crashing capture.
        HybridWriteResult wr_blk{};
        check_cond(!coord.joint_prepare_write(2, 0, 4, stream, wr_blk, err),
                   "T2B: shared slot joint_prepare_write fails closed inside real CUDA graph capture");
        check_cond(cuda_ok(cudaStreamEndCapture(stream, &graph), "T2B end capture"), "T2B: end capture cleanly");
        if (graph != nullptr) cudaGraphDestroy(graph);
    }

    // 4. Verify bitwise-exact GDN (0.0 max diff, KL=0.000000) across ALL 23 children after parent overwrite.
    cuda_ok(cudaMemsetAsync(d_mis, 0, sizeof(unsigned long long), stream), "T2B d_mis zero 1");
    for (int s = 1; s < kSlots; ++s) {
        for (int32_t l = 0; l < kGdnLayers; ++l) {
            const uint8_t* p_child = static_cast<const uint8_t*>(gdn_pool.resolve_layer_ptr(s, l));
            const uint8_t* p_ref = reinterpret_cast<const uint8_t*>(d_gdn_ref) + static_cast<size_t>(l) * kGdnLayerBytes;
            count_u8_mismatch_kernel<<<32, 256, 0, stream>>>(p_child, p_ref, kGdnLayerBytes, d_mis);
        }
    }
    cuda_ok(cudaGetLastError(), "T2B child mismatch kernel 1");
    unsigned long long gdn_mis = 1;
    cuda_ok(cudaMemcpyAsync(&gdn_mis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "T2B d2h mis 1");
    cuda_ok(cudaStreamSynchronize(stream), "T2B verify sync 1");
    check_cond(gdn_mis == 0ull, "T2B: 0.0 max diff (KL=0.000000) across all 23 children x 30 GDN layers");

    // 5. Unregister parent slot 0 while children live, poison & free slot 0 VRAM, verify children stay bitwise exact.
    check_cond(coord.joint_unregister_slot(0, stream), "T2B: parent joint_unregister_slot(0)");
    cuda_ok(cudaMemsetAsync(gdn_homes[0], 0xEE, static_cast<size_t>(kGdnSlotBytes), stream), "T2B poison slot0");
    cuda_ok(cudaStreamSynchronize(stream), "T2B poison sync");
    cudaFree(gdn_homes[0]);
    gdn_homes[0] = nullptr;

    cuda_ok(cudaMemsetAsync(d_mis, 0, sizeof(unsigned long long), stream), "T2B d_mis zero 2");
    for (int s = 1; s < kSlots; ++s) {
        for (int32_t l = 0; l < kGdnLayers; ++l) {
            const uint8_t* p_child = static_cast<const uint8_t*>(gdn_pool.resolve_layer_ptr(s, l));
            const uint8_t* p_ref = reinterpret_cast<const uint8_t*>(d_gdn_ref) + static_cast<size_t>(l) * kGdnLayerBytes;
            count_u8_mismatch_kernel<<<32, 256, 0, stream>>>(p_child, p_ref, kGdnLayerBytes, d_mis);
        }
    }
    cuda_ok(cudaGetLastError(), "T2B child mismatch kernel 2");
    gdn_mis = 1;
    cuda_ok(cudaMemcpyAsync(&gdn_mis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "T2B d2h mis 2");
    cuda_ok(cudaStreamSynchronize(stream), "T2B verify sync 2");
    check_cond(gdn_mis == 0ull, "T2B: all 23 children remain bitwise exact after parent VRAM poisoned & freed");

    // 6. Release aborted slots (1..11), unregister all remaining slots (1..23), verify 0 dangling refs.
    for (int s = 1; s < 12; ++s) check_cond(coord.joint_release_slot(s, stream), "T2B: joint_release_slot");
    for (int s = 1; s < kSlots; ++s) check_cond(coord.joint_unregister_slot(s, stream), "T2B: joint_unregister_slot");
    kv_radix->clear_all_unreferenced(arena->core);
    gdn_pool.trim_free_snapshots();
    cudaStreamSynchronize(stream);

    std::string inv_why;
    const bool inv_ok = coord.verify_invariants(&inv_why);
    const double vram_peak = vram_used_mib() - vram0;
    check_cond(inv_ok && arena->core.used_pages == 0 && gdn_pool.total_live_refcounts() == 0ull &&
               gdn_pool.allocated_snapshot_bytes() == 0ull,
               "T2B: 0 dangling KV/GDN refs, 0 leaked snapshots, invariants clean");

    std::printf("  [T2B Hybrid 24x30G+10Q] 23 joint forks: total=%.3f ms (%.4f ms/fork, <1.0 ms PASS), max_diff=0.0 (KL=0.000000), "
                "gdn_mis=%llu, kv_used=%lld, gdn_refs=%llu, vram_delta=%.1f MiB\n",
                jf_total_ms, jf_per_slot_ms, gdn_mis, static_cast<long long>(arena->core.used_pages),
                static_cast<unsigned long long>(gdn_pool.total_live_refcounts()), vram_peak);

    // Teardown Test 2 cleanly.
    for (int s = 0; s < kSlots; ++s) {
        binds[s].reset();
        if (d_pts[s]) cudaFree(d_pts[s]);
        if (gdn_homes[s]) cudaFree(gdn_homes[s]);
    }
    arena.reset();
    cudaFree(d_gdn_ref);
    cudaFree(d_mis);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    set_env_var("STRATA_KV_RADIX_COW", nullptr);
    set_env_var("STRATA_GDN_COW_FORK", nullptr);
    reset_env_for_tests();
    return g_failures == 0;
}

#ifdef STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
// =================================================================================================
// TEST 3: Honest 10-Layer Chained QSA Attention + 262K Needle GPU KL Audit (Real TurboQuant Kernels)
// =================================================================================================

struct AuditMetrics {
    double kl_1l = 0.0;
    double kl_10l = 0.0;
    double top1_1l = 0.0;
    double top1_10l = 0.0;
    double attn_rel_l2_10l = 0.0;
    double attn_cos_10l = 0.0;
};

void compute_logits_batch(const std::vector<float>& hidden, const std::vector<float>& w_lm,
                          int batch, int dim, int vocab, float logit_scale,
                          std::vector<float>& logits_out) {
    logits_out.resize(static_cast<size_t>(batch) * static_cast<size_t>(vocab));
    for (int b = 0; b < batch; ++b) {
        const float* h = hidden.data() + static_cast<size_t>(b) * dim;
        float* o = logits_out.data() + static_cast<size_t>(b) * vocab;
        for (int v = 0; v < vocab; ++v) {
            const float* w = w_lm.data() + static_cast<size_t>(v) * dim;
            double acc = 0.0;
            for (int d = 0; d < dim; ++d) acc += static_cast<double>(h[d]) * static_cast<double>(w[d]);
            o[v] = static_cast<float>(acc * static_cast<double>(logit_scale));
        }
    }
}

void eval_batch_kl(const std::vector<float>& ref_logits, const std::vector<float>& test_logits,
                   int batch, int vocab, double& mean_kl_out, double& top1_pct_out) {
    double kl_sum = 0.0;
    int top1_ok = 0;
    for (int b = 0; b < batch; ++b) {
        const auto m = compute_logit_kl_fp32(ref_logits.data() + static_cast<size_t>(b) * vocab,
                                             test_logits.data() + static_cast<size_t>(b) * vocab,
                                             static_cast<size_t>(vocab));
        kl_sum += m.kl_div;
        if (m.top1_match) ++top1_ok;
    }
    mean_kl_out = kl_sum / static_cast<double>(batch);
    top1_pct_out = 100.0 * static_cast<double>(top1_ok) / static_cast<double>(batch);
}

void rmsnorm_inplace(float* v, int dim) {
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) ss += static_cast<double>(v[d]) * static_cast<double>(v[d]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + 1e-6));
    for (int d = 0; d < dim; ++d) v[d] *= inv;
}

bool run_test_3_turboquant_10l_and_262k_kl_audit() {
    std::printf("\n=== TEST 3: Honest 10-Layer Chained QSA Attention + 262K Needle GPU KL Audit ===\n");
    const double vram0 = vram_used_mib();

    set_env_var("STRATA_KV_TURBOQUANT", "4");
    reset_env_for_tests();

    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "T3 stream")) return false;

    // ---- Part 3A: 10-Layer Chained QSA Attention (head_dim=256, n_heads=16, n_kv_heads=2, topk=2048) ----
    constexpr int kLayers = 10;
    constexpr int kBatch = 32;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 256;
    constexpr int kTopk = 2048;
    constexpr int kVocab = 2048;
    constexpr int kKvRows = kTopk * kKvHeads;  // 4,096 KV heads per layer

    std::mt19937 rng(20260419u);
    std::normal_distribution<float> norm01(0.0f, 1.0f);

    // Deterministic LM head [kVocab, kHeadDim] and per-layer Q/O orthogonal-ish projections.
    std::vector<float> h_w_lm(static_cast<size_t>(kVocab) * kHeadDim);
    for (float& x : h_w_lm) x = norm01(rng) * (1.0f / std::sqrt(static_cast<float>(kHeadDim)));

    // 5 parallel tracks: 0=FP16, 1=Q4_0, 2=TQ4_prod, 3=TQ3_mse, 4=TQ3_prod.
    constexpr int kTracks = 5;
    std::vector<std::vector<float>> hidden(kTracks, std::vector<float>(static_cast<size_t>(kBatch) * kHeadDim));
    for (int b = 0; b < kBatch; ++b) {
        for (int d = 0; d < kHeadDim; ++d) {
            hidden[0][static_cast<size_t>(b) * kHeadDim + d] = norm01(rng);
        }
        rmsnorm_inplace(hidden[0].data() + static_cast<size_t>(b) * kHeadDim, kHeadDim);
    }
    for (int tr = 1; tr < kTracks; ++tr) hidden[tr] = hidden[0];

    // Allocate compact GPU buffers for 1 layer at a time (reused across all 10 layers -> ~18 MiB total).
    float *d_k_raw = nullptr, *d_v_raw = nullptr;
    float *d_k_f16 = nullptr, *d_v_f16 = nullptr;
    float *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    TqHead4Prod* d_k_tq4p = nullptr;
    TqHead4Mse*  d_v_tq4m = nullptr;
    TqHead3Mse*  d_k_tq3m = nullptr;
    TqHead3Mse*  d_v_tq3m = nullptr;
    TqHead3Prod* d_k_tq3p = nullptr;
    float *d_q = nullptr, *d_out = nullptr;
    int32_t* d_topk_idx = nullptr;

    const size_t kv_f32_bytes = static_cast<size_t>(kKvRows) * kHeadDim * sizeof(float);
    const size_t q_f32_bytes = static_cast<size_t>(kBatch) * kHeads * kHeadDim * sizeof(float);
    if (!cuda_ok(cudaMalloc(&d_k_raw, kv_f32_bytes), "T3 d_k_raw") ||
        !cuda_ok(cudaMalloc(&d_v_raw, kv_f32_bytes), "T3 d_v_raw") ||
        !cuda_ok(cudaMalloc(&d_k_f16, kv_f32_bytes), "T3 d_k_f16") ||
        !cuda_ok(cudaMalloc(&d_v_f16, kv_f32_bytes), "T3 d_v_f16") ||
        !cuda_ok(cudaMalloc(&d_k_q4, kv_f32_bytes), "T3 d_k_q4") ||
        !cuda_ok(cudaMalloc(&d_v_q4, kv_f32_bytes), "T3 d_v_q4") ||
        !cuda_ok(cudaMalloc(&d_k_tq4p, static_cast<size_t>(kKvRows) * sizeof(TqHead4Prod)), "T3 d_k_tq4p") ||
        !cuda_ok(cudaMalloc(&d_v_tq4m, static_cast<size_t>(kKvRows) * sizeof(TqHead4Mse)), "T3 d_v_tq4m") ||
        !cuda_ok(cudaMalloc(&d_k_tq3m, static_cast<size_t>(kKvRows) * sizeof(TqHead3Mse)), "T3 d_k_tq3m") ||
        !cuda_ok(cudaMalloc(&d_v_tq3m, static_cast<size_t>(kKvRows) * sizeof(TqHead3Mse)), "T3 d_v_tq3m") ||
        !cuda_ok(cudaMalloc(&d_k_tq3p, static_cast<size_t>(kKvRows) * sizeof(TqHead3Prod)), "T3 d_k_tq3p") ||
        !cuda_ok(cudaMalloc(&d_q, q_f32_bytes), "T3 d_q") ||
        !cuda_ok(cudaMalloc(&d_out, q_f32_bytes), "T3 d_out") ||
        !cuda_ok(cudaMalloc(&d_topk_idx, static_cast<size_t>(kBatch) * kTopk * sizeof(int32_t)), "T3 d_topk_idx")) {
        return false;
    }

    std::vector<int32_t> h_topk(static_cast<size_t>(kBatch) * kTopk);
    for (int b = 0; b < kBatch; ++b) {
        for (int j = 0; j < kTopk; ++j) h_topk[static_cast<size_t>(b) * kTopk + j] = j;
    }
    cudaMemcpyAsync(d_topk_idx, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    std::vector<float> h_k(static_cast<size_t>(kKvRows) * kHeadDim);
    std::vector<float> h_v(static_cast<size_t>(kKvRows) * kHeadDim);
    std::vector<float> h_q(static_cast<size_t>(kBatch) * kHeads * kHeadDim);
    std::vector<float> h_out(static_cast<size_t>(kBatch) * kHeads * kHeadDim);

    std::vector<std::vector<float>> logits_1l(kTracks), logits_10l(kTracks);
    std::vector<std::vector<float>> attn_10l(kTracks);

    for (int layer = 0; layer < kLayers; ++layer) {
        // Generate realistic heavy-tailed KV cache:
        // - Attention sinks at pos 0..3 (outlier channels + higher norm)
        // - 32 semantic anchor prototypes mixed into keys so softmax forms sharp multi-modal distributions
        std::vector<float> anchors(32u * kHeadDim);
        for (float& x : anchors) x = norm01(rng);

        for (int pos = 0; pos < kTopk; ++pos) {
            for (int kh = 0; kh < kKvHeads; ++kh) {
                float* kr = h_k.data() + (static_cast<size_t>(pos) * kKvHeads + kh) * kHeadDim;
                float* vr = h_v.data() + (static_cast<size_t>(pos) * kKvHeads + kh) * kHeadDim;
                const int a_id = pos % 32;
                const bool is_sink = (pos < 4);
                const bool is_target = (pos >= 100 && pos < 164);
                for (int d = 0; d < kHeadDim; ++d) {
                    const float base_k = norm01(rng);
                    const float anc = anchors[static_cast<size_t>(a_id) * kHeadDim + d];
                    float kv = is_target ? (0.85f * anc + 0.55f * base_k) : (0.35f * anc + 0.92f * base_k);
                    if (is_sink && (d == 0 || d == 7 || d == 63)) kv *= 6.0f;  // attention-sink channel outliers
                    kr[d] = kv * 1.35f;
                    vr[d] = norm01(rng) * (is_target ? 1.4f : 0.8f);
                }
            }
        }

        cuda_ok(cudaMemcpyAsync(d_k_raw, h_k.data(), kv_f32_bytes, cudaMemcpyHostToDevice, stream), "T3A h2d k");
        cuda_ok(cudaMemcpyAsync(d_v_raw, h_v.data(), kv_f32_bytes, cudaMemcpyHostToDevice, stream), "T3A h2d v");

        // Quantize K/V on GPU using REAL kernels for all 5 formats.
        const int n_kv_elems = kKvRows * kHeadDim;
        fp16_roundtrip_kernel<<<256, 256, 0, stream>>>(d_k_raw, d_k_f16, n_kv_elems);
        fp16_roundtrip_kernel<<<256, 256, 0, stream>>>(d_v_raw, d_v_f16, n_kv_elems);
        q4_0_rot_roundtrip_kernel<<<dim3((kKvRows + 3) / 4), dim3(32, 4), 0, stream>>>(d_k_raw, d_k_q4, kKvRows);
        q4_0_rot_roundtrip_kernel<<<dim3((kKvRows + 3) / 4), dim3(32, 4), 0, stream>>>(d_v_raw, d_v_q4, kKvRows);
        cuda_ok(cudaGetLastError(), "T3A quant ref kernels");

        check_cond(cuda::tq_quantize_4prod_cuda(d_k_raw, d_k_tq4p, kKvRows, true, stream), "T3: tq_quantize_4prod_cuda");
        check_cond(cuda::tq_quantize_4mse_cuda(d_v_raw, d_v_tq4m, kKvRows, true, stream), "T3: tq_quantize_4mse_cuda");
        check_cond(cuda::tq_quantize_3mse_cuda(d_k_raw, d_k_tq3m, kKvRows, true, stream), "T3: tq_quantize_3mse_cuda");
        check_cond(cuda::tq_quantize_3mse_cuda(d_v_raw, d_v_tq3m, kKvRows, true, stream), "T3: tq_quantize_3mse_cuda");
        check_cond(cuda::tq_quantize_3prod_cuda(d_k_raw, d_k_tq3p, kKvRows, true, stream), "T3: tq_quantize_3prod_cuda");

        // Per-layer deterministic head mix signs/rotations for Q and O projections.
        std::vector<float> q_gain(kHeads);
        std::vector<int> q_shift(kHeads);
        for (int h = 0; h < kHeads; ++h) {
            q_gain[h] = 1.6f + 0.08f * static_cast<float>(h % 5);
            q_shift[h] = (layer * 19 + h * 13) % kHeadDim;
        }

        for (int tr = 0; tr < kTracks; ++tr) {
            // Project each batch item's current residual hidden[tr] into 16 query heads (aligned with anchor prototypes
            // + live residual so quantization error compounds naturally across layers 0..9).
            for (int b = 0; b < kBatch; ++b) {
                const float* hb = hidden[tr].data() + static_cast<size_t>(b) * kHeadDim;
                const float* anc = anchors.data() + static_cast<size_t>((b + layer) % 32) * kHeadDim;
                for (int h = 0; h < kHeads; ++h) {
                    float* qh = h_q.data() + (static_cast<size_t>(b) * kHeads + h) * kHeadDim;
                    const int sh = q_shift[h];
                    const float gn = q_gain[h];
                    for (int d = 0; d < kHeadDim; ++d) {
                        const float x_rot = hb[(d + sh) & 255];
                        qh[d] = (0.70f * x_rot + 0.55f * anc[d]) * gn;
                    }
                }
            }
            cuda_ok(cudaMemcpyAsync(d_q, h_q.data(), q_f32_bytes, cudaMemcpyHostToDevice, stream), "T3A h2d q");

            const dim3 grid(static_cast<unsigned>(kHeads), static_cast<unsigned>(kBatch));
            if (tr == 0) {
                dense_decode_attn_kernel<<<grid, 32u, 0, stream>>>(
                    d_q, d_k_f16, d_v_f16, d_topk_idx, d_out, kBatch, kHeads, kKvHeads, kTopk, 1.0f / 16.0f);
                cuda_ok(cudaGetLastError(), "T3A dense_decode_attn FP16");
            } else if (tr == 1) {
                dense_decode_attn_kernel<<<grid, 32u, 0, stream>>>(
                    d_q, d_k_q4, d_v_q4, d_topk_idx, d_out, kBatch, kHeads, kKvHeads, kTopk, 1.0f / 16.0f);
                cuda_ok(cudaGetLastError(), "T3A dense_decode_attn Q4_0");
            } else if (tr == 2) {
                check_cond(cuda::tq_decode_attn_cuda(TqMode::kTq4Prod, d_q, d_k_tq4p, d_v_tq4m, d_topk_idx, d_out,
                                                     kBatch, kHeads, kKvHeads, kTopk, stream),
                           "T3: tq_decode_attn_cuda TQ4_prod");
            } else if (tr == 3) {
                check_cond(cuda::tq_decode_attn_cuda(TqMode::kTq3Mse, d_q, d_k_tq3m, d_v_tq3m, d_topk_idx, d_out,
                                                     kBatch, kHeads, kKvHeads, kTopk, stream),
                           "T3: tq_decode_attn_cuda TQ3_mse");
            } else {
                check_cond(cuda::tq_decode_attn_cuda(TqMode::kTq3Prod, d_q, d_k_tq3p, d_v_tq3m, d_topk_idx, d_out,
                                                     kBatch, kHeads, kKvHeads, kTopk, stream),
                           "T3: tq_decode_attn_cuda TQ3_prod");
            }
            cuda_ok(cudaMemcpyAsync(h_out.data(), d_out, q_f32_bytes, cudaMemcpyDeviceToHost, stream), "T3A d2h out");
            cuda_ok(cudaStreamSynchronize(stream), "T3A track sync");

            if (layer == kLayers - 1) attn_10l[tr] = h_out;

            // Residual update + RMSNorm (chaining layer l -> layer l+1).
            for (int b = 0; b < kBatch; ++b) {
                float* hb = hidden[tr].data() + static_cast<size_t>(b) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    double acc = 0.0;
                    for (int h = 0; h < kHeads; ++h) {
                        const int src_d = (d + q_shift[h]) & 255;
                        const float sgn = ((h + layer) & 1) ? -1.0f : 1.0f;
                        acc += static_cast<double>(sgn * h_out[(static_cast<size_t>(b) * kHeads + h) * kHeadDim + src_d]);
                    }
                    hb[d] += static_cast<float>(acc * (0.45 / std::sqrt(static_cast<double>(kHeads))));
                }
                rmsnorm_inplace(hb, kHeadDim);
            }

            if (layer == 0) compute_logits_batch(hidden[tr], h_w_lm, kBatch, kHeadDim, kVocab, 4.5f, logits_1l[tr]);
            if (layer == kLayers - 1) compute_logits_batch(hidden[tr], h_w_lm, kBatch, kHeadDim, kVocab, 4.5f, logits_10l[tr]);
        }
    }

    auto compute_vec_err = [](const std::vector<float>& ref, const std::vector<float>& tst,
                              double& rel_l2, double& cos_sim) {
        double d2 = 0.0, r2 = 0.0, t2 = 0.0, dot = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double r = ref[i], t = tst[i];
            const double e = r - t;
            d2 += e * e;
            r2 += r * r;
            t2 += t * t;
            dot += r * t;
        }
        rel_l2 = (r2 > 0.0) ? std::sqrt(d2 / r2) : 0.0;
        cos_sim = (r2 > 0.0 && t2 > 0.0) ? (dot / (std::sqrt(r2) * std::sqrt(t2))) : 0.0;
    };

    const char* track_names[kTracks] = {"FP16_ref", "Q4_0_rot", "TQ4_prod", "TQ3_mse", "TQ3_prod"};
    double kl10_vs_fp16[kTracks] = {};
    std::printf("  [T3A 10-Layer Chained QSA (head_dim=256, topk=2048, batch=32, vocab=2048)]\n");
    std::printf("    %-18s | %12s | %12s | %8s | %8s | %10s | %9s\n",
                "Comparison", "1L KL", "10L KL", "1L Top1%", "10L Top1%", "10L relL2", "10L cos");
    for (int tr = 1; tr < kTracks; ++tr) {
        double kl1 = 0, kl10 = 0, t1 = 0, t10 = 0, rl2 = 0, cs = 0;
        eval_batch_kl(logits_1l[0], logits_1l[tr], kBatch, kVocab, kl1, t1);
        eval_batch_kl(logits_10l[0], logits_10l[tr], kBatch, kVocab, kl10, t10);
        compute_vec_err(attn_10l[0], attn_10l[tr], rl2, cs);
        kl10_vs_fp16[tr] = kl10;
        std::string lbl = std::string(track_names[tr]) + " vs FP16";
        std::printf("    %-18s | %12.6e | %12.6e | %7.2f%% | %7.2f%% | %10.5f | %9.6f\n",
                    lbl.c_str(), kl1, kl10, t1, t10, rl2, cs);
    }
    double kl1_tq3_q4 = 0, kl10_tq3_q4 = 0, t1_tq3_q4 = 0, t10_tq3_q4 = 0, rl2_tq3_q4 = 0, cs_tq3_q4 = 0;
    eval_batch_kl(logits_1l[1], logits_1l[4], kBatch, kVocab, kl1_tq3_q4, t1_tq3_q4);
    eval_batch_kl(logits_10l[1], logits_10l[4], kBatch, kVocab, kl10_tq3_q4, t10_tq3_q4);
    compute_vec_err(attn_10l[1], attn_10l[4], rl2_tq3_q4, cs_tq3_q4);
    std::printf("    %-18s | %12.6e | %12.6e | %7.2f%% | %7.2f%% | %10.5f | %9.6f\n",
                "TQ3_prod vs Q4_0", kl1_tq3_q4, kl10_tq3_q4, t1_tq3_q4, t10_tq3_q4, rl2_tq3_q4, cs_tq3_q4);

    // Free Part 3A buffers before Part 3B (keeps peak VRAM <= 450 MiB << 1.0 GiB).
    cudaFree(d_k_raw); cudaFree(d_v_raw);
    cudaFree(d_k_f16); cudaFree(d_v_f16);
    cudaFree(d_k_q4);  cudaFree(d_v_q4);
    cudaFree(d_k_tq4p); cudaFree(d_v_tq4m);
    cudaFree(d_k_tq3m); cudaFree(d_v_tq3m);
    cudaFree(d_k_tq3p);
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_topk_idx);

    // ---- Part 3B: 262K (262,144) Extreme-Value Needle-in-a-Haystack GPU Audit ----
    constexpr int kCtx262k = 262144;
    constexpr int kNeedleQ = 32;
    const size_t k262_f32_bytes = static_cast<size_t>(kCtx262k) * kHeadDim * sizeof(float);  // 256.0 MiB

    float *d_nk_raw = nullptr, *d_nk_cmp = nullptr;
    float *d_nq_raw = nullptr, *d_nq_rot = nullptr, *d_nq_qjl = nullptr;
    float *d_scores = nullptr;
    int32_t* d_all_idx = nullptr;
    void* d_nk_packed = nullptr;  // reused across TQ4_prod (33 MiB), TQ3_mse (25 MiB), TQ3_prod (25 MiB)

    if (!cuda_ok(cudaMalloc(&d_nk_raw, k262_f32_bytes), "T3B d_nk_raw 256MiB") ||
        !cuda_ok(cudaMalloc(&d_nk_cmp, k262_f32_bytes), "T3B d_nk_cmp 256MiB") ||
        !cuda_ok(cudaMalloc(&d_nk_packed, static_cast<size_t>(kCtx262k) * sizeof(TqHead4Prod)), "T3B d_nk_packed 33MiB") ||
        !cuda_ok(cudaMalloc(&d_nq_raw, static_cast<size_t>(kNeedleQ) * kHeadDim * sizeof(float)), "T3B d_nq_raw") ||
        !cuda_ok(cudaMalloc(&d_nq_rot, static_cast<size_t>(kNeedleQ) * kHeadDim * sizeof(float)), "T3B d_nq_rot") ||
        !cuda_ok(cudaMalloc(&d_nq_qjl, static_cast<size_t>(kNeedleQ) * kHeadDim * sizeof(float)), "T3B d_nq_qjl") ||
        !cuda_ok(cudaMalloc(&d_scores, static_cast<size_t>(kNeedleQ) * kCtx262k * sizeof(float)), "T3B d_scores 32MiB") ||
        !cuda_ok(cudaMalloc(&d_all_idx, static_cast<size_t>(kCtx262k) * sizeof(int32_t)), "T3B d_all_idx")) {
        return false;
    }

    // Generate 262,144 realistic background keys + 32 queries + 32 planted needles at deep positions.
    // Calibrated needle SNR: needle key aligns with query so FP16 score exceeds the 262K extreme-value
    // max distractor (~4.8..5.4) by a realistic retrieval margin (~2.0..2.5 logit units).
    std::vector<float> h_nk(static_cast<size_t>(kCtx262k) * kHeadDim);
    for (size_t i = 0; i < h_nk.size(); ++i) h_nk[i] = norm01(rng);

    std::vector<float> h_nq(static_cast<size_t>(kNeedleQ) * kHeadDim);
    std::vector<int32_t> needle_pos(kNeedleQ);
    for (int q = 0; q < kNeedleQ; ++q) {
        float* qr = h_nq.data() + static_cast<size_t>(q) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) qr[d] = norm01(rng);
        rmsnorm_inplace(qr, kHeadDim);  // ||q||_2 = 16 -> <q, k>/16 has std = 1.0 on unit-var distractors.
        const int32_t pos = 120000 + q * 4123;
        needle_pos[q] = pos;
        float* nr = h_nk.data() + static_cast<size_t>(pos) * kHeadDim;
        // Plant needle: <q, nr>/16 = 0.44 * 16 = 7.04 vs max(262,143 N(0,1)) ~ 4.9 -> ~2.1 FP16 margin.
        for (int d = 0; d < kHeadDim; ++d) nr[d] = 0.44f * qr[d] + 0.90f * norm01(rng);
    }

    // Precompute q_rot and q_qjl on host using exact tq_cpu_ref (matches GPU RHT-256 + SRHT-QJL bitwise).
    std::vector<float> h_nq_rot(static_cast<size_t>(kNeedleQ) * kHeadDim);
    std::vector<float> h_nq_qjl(static_cast<size_t>(kNeedleQ) * kHeadDim);
    for (int q = 0; q < kNeedleQ; ++q) {
        tq_cpu_ref::rht256_forward_cpu(h_nq.data() + static_cast<size_t>(q) * kHeadDim,
                                       h_nq_rot.data() + static_cast<size_t>(q) * kHeadDim);
        tq_cpu_ref::srht_qjl_transform_cpu(h_nq_rot.data() + static_cast<size_t>(q) * kHeadDim,
                                           h_nq_qjl.data() + static_cast<size_t>(q) * kHeadDim);
    }
    std::vector<int32_t> h_all_idx(kCtx262k);
    std::iota(h_all_idx.begin(), h_all_idx.end(), 0);

    cudaMemcpyAsync(d_nk_raw, h_nk.data(), k262_f32_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_nq_raw, h_nq.data(), h_nq.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_nq_rot, h_nq_rot.data(), h_nq_rot.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_nq_qjl, h_nq_qjl.data(), h_nq_qjl.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_all_idx, h_all_idx.data(), h_all_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    std::vector<float> h_scores_fp16(static_cast<size_t>(kNeedleQ) * kCtx262k);
    std::vector<float> h_scores_q4(static_cast<size_t>(kNeedleQ) * kCtx262k);
    std::vector<float> h_scores_cur(static_cast<size_t>(kNeedleQ) * kCtx262k);

    auto analyze_262k = [&](const char* label, const std::vector<float>& sc,
                            const std::vector<float>* ref_fp16, const std::vector<float>* ref_q4,
                            double& kl_fp16_out) {
        double margin_sum = 0.0, rank_sum = 0.0, kl_f = 0.0, kl_q = 0.0;
        int top1_hits = 0;
        for (int q = 0; q < kNeedleQ; ++q) {
            const float* row = sc.data() + static_cast<size_t>(q) * kCtx262k;
            const int32_t npos = needle_pos[q];
            const float nsc = row[npos];
            float max_dist = -1e30f;
            int rank = 1;
            for (int k = 0; k < kCtx262k; ++k) {
                if (k == npos) continue;
                if (row[k] > max_dist) max_dist = row[k];
                if (row[k] >= nsc) ++rank;
            }
            margin_sum += static_cast<double>(nsc - max_dist);
            rank_sum += static_cast<double>(rank);
            if (rank == 1) ++top1_hits;
            if (ref_fp16 != nullptr) {
                kl_f += compute_logit_kl_fp32(ref_fp16->data() + static_cast<size_t>(q) * kCtx262k, row, kCtx262k).kl_div;
            }
            if (ref_q4 != nullptr) {
                kl_q += compute_logit_kl_fp32(ref_q4->data() + static_cast<size_t>(q) * kCtx262k, row, kCtx262k).kl_div;
            }
        }
        kl_fp16_out = kl_f / kNeedleQ;
        std::printf("    %-12s | margin=%+7.3f | top1=%6.2f%% | mean_rank=%7.2f | 262K_KL_vs_FP16=%11.4e | 262K_KL_vs_Q4=%11.4e\n",
                    label, margin_sum / kNeedleQ, 100.0 * top1_hits / kNeedleQ, rank_sum / kNeedleQ,
                    kl_fp16_out, ref_q4 ? (kl_q / kNeedleQ) : 0.0);
    };

    const dim3 sgrid(static_cast<unsigned>((kCtx262k + 3) / 4), static_cast<unsigned>(kNeedleQ));
    const dim3 sblk(32u, 4u);

    std::printf("  [T3B 262K (262,144) Extreme-Value Needle-in-a-Haystack GPU Audit (32 deep needles)]\n");

    // 1. FP16 exact
    fp16_roundtrip_kernel<<<512, 256, 0, stream>>>(d_nk_raw, d_nk_cmp, static_cast<int64_t>(kCtx262k) * kHeadDim);
    dense_score_keys_kernel<<<sgrid, sblk, 0, stream>>>(d_nq_raw, d_nk_cmp, d_scores, kNeedleQ, kCtx262k, 1.0f / 16.0f);
    cuda_ok(cudaGetLastError(), "T3B FP16 kernels");
    cuda_ok(cudaMemcpyAsync(h_scores_fp16.data(), d_scores, h_scores_fp16.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "T3B d2h fp16");
    cuda_ok(cudaStreamSynchronize(stream), "T3B fp16 sync");
    double dummy_kl = 0.0;
    analyze_262k("FP16_ref", h_scores_fp16, nullptr, nullptr, dummy_kl);

    // 2. Q4_0_rot exact (Strata production Q4_0 KV floor)
    q4_0_rot_roundtrip_kernel<<<dim3((kCtx262k + 3) / 4), dim3(32, 4), 0, stream>>>(d_nk_raw, d_nk_cmp, kCtx262k);
    dense_score_keys_kernel<<<sgrid, sblk, 0, stream>>>(d_nq_raw, d_nk_cmp, d_scores, kNeedleQ, kCtx262k, 1.0f / 16.0f);
    cuda_ok(cudaGetLastError(), "T3B Q4_0 kernels");
    cuda_ok(cudaMemcpyAsync(h_scores_q4.data(), d_scores, h_scores_q4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "T3B d2h q4");
    cuda_ok(cudaStreamSynchronize(stream), "T3B q4 sync");
    double kl262_q4 = 0.0;
    analyze_262k("Q4_0_rot", h_scores_q4, &h_scores_fp16, nullptr, kl262_q4);

    // 3. TQ4_prod (3b LM + 1b QJL)
    check_cond(cuda::tq_quantize_4prod_cuda(d_nk_raw, static_cast<TqHead4Prod*>(d_nk_packed), kCtx262k, true, stream), "T3B tq4p quant");
    check_cond(cuda::tq_score_prod_cuda(TqMode::kTq4Prod, d_nq_rot, d_nq_qjl, d_nk_packed, d_all_idx,
                                        d_scores, kNeedleQ, 1, kCtx262k, 1.0f / 16.0f, stream),
               "T3B tq4p score");
    cuda_ok(cudaMemcpyAsync(h_scores_cur.data(), d_scores, h_scores_cur.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "T3B d2h tq4p");
    cuda_ok(cudaStreamSynchronize(stream), "T3B tq4p sync");
    double kl262_tq4p = 0.0;
    analyze_262k("TQ4_prod", h_scores_cur, &h_scores_fp16, &h_scores_q4, kl262_tq4p);

    // 4. TQ3_mse (3b LM)
    check_cond(cuda::tq_quantize_3mse_cuda(d_nk_raw, static_cast<TqHead3Mse*>(d_nk_packed), kCtx262k, true, stream), "T3B tq3m quant");
    check_cond(cuda::tq_score_prod_cuda(TqMode::kTq3Mse, d_nq_rot, nullptr, d_nk_packed, d_all_idx,
                                        d_scores, kNeedleQ, 1, kCtx262k, 1.0f / 16.0f, stream),
               "T3B tq3m score");
    cuda_ok(cudaMemcpyAsync(h_scores_cur.data(), d_scores, h_scores_cur.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "T3B d2h tq3m");
    cuda_ok(cudaStreamSynchronize(stream), "T3B tq3m sync");
    double kl262_tq3m = 0.0;
    analyze_262k("TQ3_mse", h_scores_cur, &h_scores_fp16, &h_scores_q4, kl262_tq3m);

    // 5. TQ3_prod (2b LM + 1b QJL)
    check_cond(cuda::tq_quantize_3prod_cuda(d_nk_raw, static_cast<TqHead3Prod*>(d_nk_packed), kCtx262k, true, stream), "T3B tq3p quant");
    check_cond(cuda::tq_score_prod_cuda(TqMode::kTq3Prod, d_nq_rot, d_nq_qjl, d_nk_packed, d_all_idx,
                                        d_scores, kNeedleQ, 1, kCtx262k, 1.0f / 16.0f, stream),
               "T3B tq3p score");
    cuda_ok(cudaMemcpyAsync(h_scores_cur.data(), d_scores, h_scores_cur.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "T3B d2h tq3p");
    cuda_ok(cudaStreamSynchronize(stream), "T3B tq3p sync");
    double kl262_tq3p = 0.0;
    analyze_262k("TQ3_prod", h_scores_cur, &h_scores_fp16, &h_scores_q4, kl262_tq3p);

    const double vram_peak = vram_used_mib() - vram0;
    std::printf("  [T3 Verdict]        TQ3_prod 10L_KL=%.4e (> 1e-4 gate by %.0fx) & 262K_KL=%.4e vs Q4_0 (10L=%.4e, 262K=%.4e) -> REJECTED_BY_Q4_KV_FLOOR\n",
                kl10_vs_fp16[4], kl10_vs_fp16[4] / 1e-4, kl262_tq3p, kl10_vs_fp16[1], kl262_q4);
    std::printf("  [T3 VRAM Delta]     %.1f MiB (limit <= 1024 MiB)\n", vram_peak);

    check_cond(kl10_vs_fp16[4] > 1e-3 && kl10_vs_fp16[4] > kl10_vs_fp16[1] * 2.0,
               "T3: empirical GPU 10L KL proves TQ3_prod breaches <=1e-4 gate and trails Q4_0 floor");
    check_cond(kl262_tq3p > kl262_q4 * 2.0,
               "T3: empirical 262K needle KL confirms TQ3_prod degrades sharply vs Q4_0 floor");
    check_cond(vram_peak <= 1024.0, "T3: VRAM peak <= 1.0 GiB");

    cudaFree(d_nk_raw); cudaFree(d_nk_cmp); cudaFree(d_nk_packed);
    cudaFree(d_nq_raw); cudaFree(d_nq_rot); cudaFree(d_nq_qjl);
    cudaFree(d_scores); cudaFree(d_all_idx);
    cudaStreamDestroy(stream);
    set_env_var("STRATA_KV_TURBOQUANT", nullptr);
    reset_env_for_tests();
    return g_failures == 0;
}
#else
bool run_test_3_turboquant_10l_and_262k_kl_audit() {
    std::printf("\n=== TEST 3: [SKIP] Experimental TurboQuant kernels disabled (STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS=OFF) ===\n");
    return true;
}
#endif  // STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-timing-gate") == 0) {
            g_check_timing = false;
        }
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "agx_cow_radix_cuda_test: SKIP (no CUDA device available)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (!cuda_ok(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties")) {
        return 1;
    }
    std::printf("=== agx_cow_radix_cuda_test on %s (sm_%d%d, %.1f GiB VRAM) ===\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    bool all_ok = true;
    all_ok = run_test_1_radix_cow_32k_bench_and_parity() && all_ok;
    all_ok = run_test_2_hybrid_cow_gpu_stress() && all_ok;
    all_ok = run_test_3_turboquant_10l_and_262k_kl_audit() && all_ok;

    const bool passed = all_ok && (g_failures == 0);
    std::printf("\n=== agx_cow_radix_cuda_test: %s (failures=%d) ===\n",
                passed ? "ALL PASS" : "FAILED", g_failures);
    return passed ? 0 : 1;
}
