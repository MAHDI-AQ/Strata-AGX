// src/agx/cuda/vit_fa2_hd72_agx.cu - Head-dim 72 fused FlashAttention-2 CUDA sidecar (sm_80+,
// 0 B ptxas local-memory register spills, CUDA-Graph safe):
//   1. FP16/BF16 FA2 (`STRATA_VIT_FA2_HD72=1`): direct row-major `[N, 72]` loads, 5 QK^T + 9 PV
//      `mma.m16n8k16` tiles, optional FP16/BF16 epilogue, 33 KiB static SMEM (3 CTAs/SM).
//   2. sm_89 FP8 E4M3 FA2 (`STRATA_VIT_FP8_FA2=1`): Smooth-K / Smooth-V + per-channel V scaling,
//      pre-transposed `V_T[72][64]` avoiding `ldmatrix.trans` b8 limits, FP32 online softmax, 25.5 KiB SMEM.

#ifndef STRATA_AGX_VIT_FA2_HD72
#define STRATA_AGX_VIT_FA2_HD72 1
#endif
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/vit_fa2_hd72.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace strata::agx {
namespace {

constexpr int   kHD          = kVitFa2HeadDim;         // 72
constexpr int   kSmemCols    = kVitFa2SmemCols;        // 88 (176 B/row -> bank-conflict-free ldmatrix)
constexpr int   kBM          = kVitFa2BlockM;          // 64 (4 warps x 16 queries)
constexpr int   kBN          = kVitFa2BlockN;          // 64 keys per tile
constexpr int   kThreads     = kVitFa2Threads;         // 128 (4 warps)
constexpr int   kKStepsQ     = 5;                      // ceil(72 / 16) = 5 (internal pad 72 -> 80)
constexpr int   kNTilesS     = 8;                      // 64 / 8 = 8
constexpr int   kKStepsPV    = 4;                      // 64 / 16 = 4
constexpr int   kNTilesO     = 9;                      // 72 / 8 = 9 (exact, zero wasted O tiles)
constexpr int   kChunks72    = 9;                      // 72 * 2B / 16B = 9 exact 16-byte chunks/row
constexpr int   kTotalChunks = kBN * kChunks72;        // 576 chunks per tile (4.5 chunks/thread)
constexpr float kLog2E       = 1.4426950408889634074f;
constexpr int   kMaxDevs     = 64;
constexpr int   kFp8StatsMaxSplits = 8;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define STRATA_VIT_FA2_SM80 1
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define STRATA_VIT_FA2_SM89 1
#endif

struct alignas(16) VitFa2Smem {
    uint16_t K[2][kBN][kSmemCols];  // 22,528 B
    uint16_t V[kBN][kSmemCols];     // 11,264 B
};

static_assert(sizeof(VitFa2Smem) == kVitFa2StaticSmemBytes, "VitFa2Smem size mismatch");

struct alignas(16) VitFp8Fa2Smem {
    uint8_t K[2][kBN][kVitFp8Fa2SmemKCols];  // 16,384 B (8 x 16B chunks/row, c ^ (r & 7) swizzle)
    uint8_t V_T[2][kHD][kBN];                //  9,216 B (4 x 16B chunks/row, c ^ ((r >> 1) & 3) swizzle)
    float   s_sk[2][kBN];                    //    512 B (per-token K scales for current/next 64-key tile)
};

static_assert(sizeof(VitFp8Fa2Smem) == kVitFp8Fa2StaticSmemBytes, "VitFp8Fa2Smem size mismatch");

#if defined(STRATA_VIT_FA2_SM80)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_glob, int src_bytes) {
    const uint32_t d = smem_addr(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src_glob), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_full(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_addr(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(d), "l"(src_glob));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_addr(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* src_smem) {
    const uint32_t a = smem_addr(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_addr(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* src_smem) {
    const uint32_t a = smem_addr(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}

template <bool IsBF16>
__device__ __forceinline__ void mma_m16n8k16_f32(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
    if constexpr (IsBF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool IsBF16>
__device__ __forceinline__ uint32_t pack_pair16(float x, float y) {
    if constexpr (IsBF16) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&v);
    } else {
        const __half2 v = __floats2half2_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
}

__device__ __forceinline__ uint32_t pack_out16_pair(float x, float y, int out_kind) {
    if (out_kind == kVitFa2OutBF16) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
    if (out_kind == kVitFa2OutHF) {
        x = fmaxf(-65504.0f, fminf(65504.0f, x));
        y = fmaxf(-65504.0f, fminf(65504.0f, y));
    }
    const __half2 v = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Cooperatively stage 64 rows x 72 elements (576 x 16-byte chunks) from global [N, D] into SMEM [64][88].
// Out-of-bounds rows use src_bytes=0 (hardware zero-fill) while clamping src pointer to a safe in-bounds row.
__device__ __forceinline__ void stage_tile_72(uint16_t (&dst)[kBN][kSmemCols],
                                              const uint16_t* __restrict__ head_base,
                                              int row_start, int seq_start, int seq_end,
                                              int D, int tid) {
#pragma unroll
    for (int iter = 0; iter < 5; ++iter) {
        const int idx = tid + iter * kThreads;
        if (idx < kTotalChunks) {
            const int r = idx / kChunks72;
            const int c = idx - r * kChunks72;
            const int g_row = row_start + r;
            const bool valid = (g_row < seq_end);
            const int safe_row = valid ? g_row : seq_start;
            const uint16_t* src = head_base + static_cast<size_t>(safe_row) * static_cast<size_t>(D) + c * 8;
            cp_async_cg_16(&dst[r][c * 8], src, valid ? 16 : 0);
        }
    }
}

#endif  // STRATA_VIT_FA2_SM80

#if defined(STRATA_VIT_FA2_SM89)

__device__ __forceinline__ uint16_t fp8_cvt_2f32_to_e4m3x2_sat(float a, float b) {
    const float fa = isfinite(a) ? a : 0.0f;
    const float fb = isfinite(b) ? b : 0.0f;
    uint16_t out = 0u;
    // PTX operand order: %2 -> low byte (b? NO: %1 -> low byte, %2 -> high byte).
    // Matches proven vit_fp8_kgrp128_vit.cu: `cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1` -> fa in byte 0, fb in byte 1.
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ uint8_t fp8_cvt_1f32_to_e4m3_sat(float a) {
    return static_cast<uint8_t>(fp8_cvt_2f32_to_e4m3x2_sat(a, 0.0f) & 0xFFu);
}

__device__ __forceinline__ void qmma_m16n8k32_e4m3_f32(float (&d)[4], const uint32_t (&a)[4],
                                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Stage 64 rows x 80 B (320 x 16B chunks = 2.5 chunks/thread) from head-major [H, N, 80] into
// bank-conflict-free swizzled SMEM [64][128] (c ^ (r & 7)), plus 64 FP32 K scales if `dst_sk != nullptr`.
__device__ __forceinline__ void stage_fp8_qk_tile(uint8_t (&dst_k)[kBN][kVitFp8Fa2SmemKCols],
                                                  float* __restrict__ dst_sk,
                                                  const uint8_t* __restrict__ src_head_80,
                                                  const float* __restrict__ src_sk_head,
                                                  int row_start, int seq_start, int seq_end,
                                                  int tid) {
    constexpr int kChunks80 = 5;            // 80 / 16 = 5 chunks/row
    constexpr int kTotKChunks = kBN * 5;    // 320 chunks
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int idx = tid + iter * kThreads;
        if (idx < kTotKChunks) {
            const int r = idx / kChunks80;
            const int c = idx - r * kChunks80;
            const int sw_c = c ^ (r & 7);
            const int g_row = row_start + r;
            const bool valid = (g_row < seq_end);
            const int safe_row = valid ? g_row : seq_start;
            const uint8_t* src = src_head_80 + static_cast<size_t>(safe_row) * kVitFp8Fa2GlobalKStride + (c << 4);
            cp_async_cg_16(&dst_k[r][sw_c << 4], src, valid ? 16 : 0);
        }
    }
    if (dst_sk != nullptr && tid < kBN) {
        const int g_row = row_start + tid;
        dst_sk[tid] = (g_row < seq_end) ? src_sk_head[g_row] : 0.0f;
    }
}

// Stage pre-transposed & perm16-ordered V_T tile [72][64] (288 x 16B chunks = 2.25 chunks/thread)
// into bank-conflict-free swizzled SMEM [72][64] (c ^ ((r >> 1) & 3)).
__device__ __forceinline__ void stage_fp8_vt_tile(uint8_t (&dst_vt)[kHD][kBN],
                                                  const uint8_t* __restrict__ src_vt_tile,
                                                  int tid) {
    constexpr int kTotVChunks = kHD * 4;  // 72 * 4 = 288 chunks
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int idx = tid + iter * kThreads;
        if (idx < kTotVChunks) {
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sw_c = c ^ ((r >> 1) & 3);
            cp_async_cg_16_full(&dst_vt[r][sw_c << 4], src_vt_tile + (static_cast<size_t>(idx) << 4));
        }
    }
}

__device__ __forceinline__ float fp8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

#endif  // STRATA_VIT_FA2_SM89

}  // namespace

// =================================================================================================
// 1. Dedicated head_dim=72 FP16/BF16 Fused FlashAttention-2 Kernel (sm_80+, 0 B ptxas reg-spills)
//
// Grid:
//   Ragged=false: dim3((N + 63) / 64, H, 1)
//   Ragged=true : dim3((max_win_len + 63) / 64, H, num_windows)
// Block: 128 threads (4 warps x 16 query rows = 64 queries/CTA)
// Out16=false -> FP32 `float*` output; Out16=true -> direct 16-bit `uint16_t*` (`out_kind` in {F16, HF, BF16}).
// =================================================================================================
template <bool IsBF16, bool Ragged, bool Out16>
__global__ void __launch_bounds__(kThreads, 3)
vit_fa2_hd72_kernel(const uint16_t* __restrict__ q_all,
                    const uint16_t* __restrict__ k_all,
                    const uint16_t* __restrict__ v_all,
                    void* __restrict__ out_all,
                    int out_kind,
                    int N, int D, float scale_log2e,
                    const int* __restrict__ cu_seqlens) {
#if defined(STRATA_VIT_FA2_SM80)
    int seq_start = 0;
    int seq_end = N;
    if constexpr (Ragged) {
        const int win = static_cast<int>(blockIdx.z);
        seq_start = cu_seqlens[win];
        seq_end = cu_seqlens[win + 1];
    }
    const int seq_len = seq_end - seq_start;
    const int q_tile_start = seq_start + static_cast<int>(blockIdx.x) * kBM;
    if (seq_len <= 0 || q_tile_start >= seq_end) return;

    __shared__ VitFa2Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid = lane >> 2;   // 0..7 (query row within 8-row half)
    const int tig = lane & 3;    // 0..3 (pair index along inner axis)
    const int h = static_cast<int>(blockIdx.y);
    const size_t hoff = static_cast<size_t>(h) * static_cast<size_t>(kHD);

    const uint16_t* const q_head = q_all + hoff;
    const uint16_t* const k_head = k_all + hoff;
    const uint16_t* const v_head = v_all + hoff;

    // 1. Zero internal padding columns [72..79] in BOTH K staging buffers ONCE.
    if (tid < kBN) {
        *reinterpret_cast<uint4*>(&smem.K[0][tid][72]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem.K[1][tid][72]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // 2. Stage Q tile [q_tile_start .. q_tile_start + 63] into smem.K[0], then load qa[5][4] into registers.
    stage_tile_72(smem.K[0], q_head, q_tile_start, seq_start, seq_end, D, tid);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    uint32_t qa[kKStepsQ][4];
    {
        const int q_ld_row = warp * 16 + (lane & 15);
        const int q_ld_col_off = (lane >> 4) * 8;
#pragma unroll
        for (int ks = 0; ks < kKStepsQ; ++ks) {
            ldmatrix_x4(qa[ks], &smem.K[0][q_ld_row][ks * 16 + q_ld_col_off]);
        }
    }
    __syncthreads();  // smem.K[0] is now completely free for K_0.

    // 3. Initialize FP32 O accumulators (9 N-tiles = exact 72 dims) and online softmax state (2 rows/lane).
    float o[kNTilesO][4];
#pragma unroll
    for (int dt = 0; dt < kNTilesO; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
        o[dt][2] = 0.0f;
        o[dt][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    // 4. Prologue: issue K_0 into smem.K[0] and V_0 into smem.V (2 async groups in flight).
    const int n_tiles = (seq_len + kBN - 1) / kBN;
    stage_tile_72(smem.K[0], k_head, seq_start, seq_start, seq_end, D, tid);
    cp_commit();
    stage_tile_72(smem.V, v_head, seq_start, seq_start, seq_end, D, tid);
    cp_commit();

    // Precompute warp-invariant ldmatrix offsets for K and V.
    const int k_ld_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_col_off = ((lane >> 3) & 1) * 8;
    const int v_ld_row_off = lane & 15;
    const int v_ld_col_off = (lane >> 4) * 8;

    // 5. Main pipelined FlashAttention-2 loop over K/V tiles.
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        const int k0 = tile * kBN;
        const bool has_next = (tile + 1 < n_tiles);

        cp_wait<1>();
        __syncthreads();

        // 5a. Compute S = Q @ K_tile^T in FP32 registers (16 queries x 64 keys per warp).
        float s[kNTilesS][4];
#pragma unroll
        for (int jt = 0; jt < kNTilesS; ++jt) {
            s[jt][0] = 0.0f;
            s[jt][1] = 0.0f;
            s[jt][2] = 0.0f;
            s[jt][3] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < kKStepsQ; ++ks) {
#pragma unroll
            for (int kp = 0; kp < kKStepsPV; ++kp) {
                uint32_t kb[4];
                ldmatrix_x4(kb, &smem.K[cur][kp * 16 + k_ld_row_off][ks * 16 + k_ld_col_off]);
                mma_m16n8k16_f32<IsBF16>(s[kp * 2 + 0], qa[ks], kb[0], kb[1]);
                mma_m16n8k16_f32<IsBF16>(s[kp * 2 + 1], qa[ks], kb[2], kb[3]);
            }
        }

        // 5b. Overlap next K tile load into smem.K[nxt] with softmax & P@V.
        if (has_next) {
            stage_tile_72(smem.K[nxt], k_head, seq_start + (tile + 1) * kBN, seq_start, seq_end, D, tid);
            cp_commit();
        }

        // 5c. Online softmax in FP32 + direct register packing of P fragments (zero SMEM sP).
        const bool full_tile = (k0 + kBN <= seq_len);
        uint32_t p_frag[kKStepsPV][4];
        float corr[2];

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float mx = -INFINITY;
            if (full_tile) {
#pragma unroll
                for (int jt = 0; jt < kNTilesS; ++jt) {
                    mx = fmaxf(mx, fmaxf(s[jt][u * 2 + 0], s[jt][u * 2 + 1]));
                }
            } else {
#pragma unroll
                for (int jt = 0; jt < kNTilesS; ++jt) {
                    const int kj0 = k0 + jt * 8 + tig * 2;
                    const float v0 = (kj0 < seq_len) ? s[jt][u * 2 + 0] : -INFINITY;
                    const float v1 = (kj0 + 1 < seq_len) ? s[jt][u * 2 + 1] : -INFINITY;
                    s[jt][u * 2 + 0] = v0;
                    s[jt][u * 2 + 1] = v1;
                    mx = fmaxf(mx, fmaxf(v0, v1));
                }
            }

            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_old = m_row[u];
            const float m_new = fmaxf(m_old, mx);
            const float c = (m_old == -INFINITY) ? 0.0f : fast_exp2f((m_old - m_new) * scale_log2e);
            corr[u] = c;
            m_row[u] = m_new;
            const float neg_m_scaled = -m_new * scale_log2e;

            float sum = 0.0f;
#pragma unroll
            for (int kp = 0; kp < kKStepsPV; ++kp) {
                const float e0 = fast_exp2f(fmaf(s[kp * 2 + 0][u * 2 + 0], scale_log2e, neg_m_scaled));
                const float e1 = fast_exp2f(fmaf(s[kp * 2 + 0][u * 2 + 1], scale_log2e, neg_m_scaled));
                const float e2 = fast_exp2f(fmaf(s[kp * 2 + 1][u * 2 + 0], scale_log2e, neg_m_scaled));
                const float e3 = fast_exp2f(fmaf(s[kp * 2 + 1][u * 2 + 1], scale_log2e, neg_m_scaled));
                sum += (e0 + e1) + (e2 + e3);
                p_frag[kp][0 + u] = pack_pair16<IsBF16>(e0, e1);
                p_frag[kp][2 + u] = pack_pair16<IsBF16>(e2, e3);
            }

            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l_row[u] = fmaf(l_row[u], c, sum);
        }

#pragma unroll
        for (int dt = 0; dt < kNTilesO; ++dt) {
            o[dt][0] *= corr[0];
            o[dt][1] *= corr[0];
            o[dt][2] *= corr[1];
            o[dt][3] *= corr[1];
        }

        if (has_next) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // 5e. Compute O += P @ V_tile over EXACTLY 9 N-tiles (72 head dims, zero wasted padding).
#pragma unroll
        for (int kp = 0; kp < kKStepsPV; ++kp) {
            const int v_row = kp * 16 + v_ld_row_off;
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &smem.V[v_row][dp * 16 + v_ld_col_off]);
                mma_m16n8k16_f32<IsBF16>(o[dp * 2 + 0], p_frag[kp], vb[0], vb[1]);
                mma_m16n8k16_f32<IsBF16>(o[dp * 2 + 1], p_frag[kp], vb[2], vb[3]);
            }
            uint32_t vb8_0, vb8_1;
            ldmatrix_x2_trans(vb8_0, vb8_1, &smem.V[v_row][64]);
            mma_m16n8k16_f32<IsBF16>(o[8], p_frag[kp], vb8_0, vb8_1);
        }

        if (has_next) {
            __syncthreads();
            stage_tile_72(smem.V, v_head, seq_start + (tile + 1) * kBN, seq_start, seq_end, D, tid);
            cp_commit();
        }
    }

    // 6. Normalize O / l_row and write coalesced FP32 (float2) OR direct 16-bit (uint32_t) output.
    const int qi0 = q_tile_start + warp * 16 + gid;
    const int qi1 = qi0 + 8;
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

    if constexpr (Out16) {
        uint16_t* const o16_head = static_cast<uint16_t*>(out_all) + hoff;
        if (qi0 < seq_end) {
            uint16_t* const dst0 = o16_head + static_cast<size_t>(qi0) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kNTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                *reinterpret_cast<uint32_t*>(dst0 + d) =
                    pack_out16_pair(o[dt][0] * inv0, o[dt][1] * inv0, out_kind);
            }
        }
        if (qi1 < seq_end) {
            uint16_t* const dst1 = o16_head + static_cast<size_t>(qi1) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kNTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                *reinterpret_cast<uint32_t*>(dst1 + d) =
                    pack_out16_pair(o[dt][2] * inv1, o[dt][3] * inv1, out_kind);
            }
        }
    } else {
        (void) out_kind;
        float* const o_head = static_cast<float*>(out_all) + hoff;
        if (qi0 < seq_end) {
            float* const dst0 = o_head + static_cast<size_t>(qi0) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kNTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(dst0 + d) = make_float2(o[dt][0] * inv0, o[dt][1] * inv0);
            }
        }
        if (qi1 < seq_end) {
            float* const dst1 = o_head + static_cast<size_t>(qi1) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kNTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(dst1 + d) = make_float2(o[dt][2] * inv1, o[dt][3] * inv1);
            }
        }
    }
#else
    (void) q_all; (void) k_all; (void) v_all; (void) out_all; (void) out_kind;
    (void) N; (void) D; (void) scale_log2e; (void) cu_seqlens;
#endif
}

// =================================================================================================
// 2. Ada sm_89 FP8 E4M3 ViT FlashAttention-2 Prep & Main Kernels (0 B ptxas reg-spills on sm_86;sm_89)
// =================================================================================================

// Prep Kernel A: Single-pass deterministic per-head window stats (sum_k, sum_v, min_v, max_v).
// Grid: dim3(H, split_n, num_windows), Block: 288 threads (9 warps = 4 rows x 72 channels, 100% active).
// Zero atomics -> 100% bit-deterministic across runs; ~0.08 ms at 1440p across 128 CTAs.
template <bool Ragged>
__global__ void __launch_bounds__(288, 4)
k_vit_fp8_fa2_stats_kernel(const uint16_t* __restrict__ k_all,
                           const uint16_t* __restrict__ v_all,
                           float* __restrict__ d_part_stats,
                           int N, int H, int D, int split_n,
                           const int* __restrict__ cu_seqlens) {
#if defined(STRATA_VIT_FA2_SM89)
    const int h   = static_cast<int>(blockIdx.x);
    const int sp  = static_cast<int>(blockIdx.y);
    const int win = static_cast<int>(blockIdx.z);
    int seq_start = 0;
    int seq_end   = N;
    if constexpr (Ragged) {
        seq_start = cu_seqlens[win];
        seq_end   = cu_seqlens[win + 1];
    }
    const int seq_len = seq_end - seq_start;
    const int tid = static_cast<int>(threadIdx.x);
    const int row_lane = tid / kHD;   // 0..3
    const int d        = tid - row_lane * kHD;  // 0..71

    const size_t wh = static_cast<size_t>(win) * static_cast<size_t>(H) + static_cast<size_t>(h);
    float* const out_base = d_part_stats + ((wh * static_cast<size_t>(split_n) + static_cast<size_t>(sp)) * 4u) * kHD;

    if (seq_len <= 0) {
        if (tid < kHD) {
            out_base[0 * kHD + tid] = 0.0f;
            out_base[1 * kHD + tid] = 0.0f;
            out_base[2 * kHD + tid] = FLT_MAX;
            out_base[3 * kHD + tid] = -FLT_MAX;
        }
        return;
    }

    const int chunk = (seq_len + split_n - 1) / split_n;
    const int r_begin = seq_start + sp * chunk;
    const int r_end   = min(seq_end, r_begin + chunk);
    const size_t hoff = static_cast<size_t>(h) * static_cast<size_t>(kHD) + static_cast<size_t>(d);

    float sum_k = 0.0f;
    float sum_v = 0.0f;
    float min_v = FLT_MAX;
    float max_v = -FLT_MAX;

    for (int r = r_begin + row_lane; r < r_end; r += 4) {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(D) + hoff;
        const float kv = __half2float(__ushort_as_half(k_all[off]));
        const float vv = __half2float(__ushort_as_half(v_all[off]));
        if (isfinite(kv)) sum_k += kv;
        if (isfinite(vv)) {
            sum_v += vv;
            min_v = fminf(min_v, vv);
            max_v = fmaxf(max_v, vv);
        }
    }

    __shared__ float s_sk[4][kHD];
    __shared__ float s_sv[4][kHD];
    __shared__ float s_mn[4][kHD];
    __shared__ float s_mx[4][kHD];
    s_sk[row_lane][d] = sum_k;
    s_sv[row_lane][d] = sum_v;
    s_mn[row_lane][d] = min_v;
    s_mx[row_lane][d] = max_v;
    __syncthreads();

    if (tid < kHD) {
        const float tot_k = (s_sk[0][tid] + s_sk[1][tid]) + (s_sk[2][tid] + s_sk[3][tid]);
        const float tot_v = (s_sv[0][tid] + s_sv[1][tid]) + (s_sv[2][tid] + s_sv[3][tid]);
        const float tot_mn = fminf(fminf(s_mn[0][tid], s_mn[1][tid]), fminf(s_mn[2][tid], s_mn[3][tid]));
        const float tot_mx = fmaxf(fmaxf(s_mx[0][tid], s_mx[1][tid]), fmaxf(s_mx[2][tid], s_mx[3][tid]));
        out_base[0 * kHD + tid] = tot_k;
        out_base[1 * kHD + tid] = tot_v;
        out_base[2 * kHD + tid] = tot_mn;
        out_base[3 * kHD + tid] = tot_mx;
    }
#else
    (void) k_all; (void) v_all; (void) d_part_stats;
    (void) N; (void) H; (void) D; (void) split_n; (void) cu_seqlens;
#endif
}

// Prep Kernel B: Fused Q (per-token E4M3) + Smooth-K (per-token E4M3) + Smooth-V per-channel [72]
// E4M3 pre-transposed & perm16-permuted V_T[72][64] quantizer.
// Grid: dim3(max_tiles, H, num_windows), Block: 256 threads (8 warps), ~6 KiB SMEM, 0 B ptxas reg-spills.
template <bool Ragged>
__global__ void __launch_bounds__(256, 4)
k_vit_fp8_fa2_quant_qkv_kernel(const uint16_t* __restrict__ q_all,
                               const uint16_t* __restrict__ k_all,
                               const uint16_t* __restrict__ v_all,
                               const float* __restrict__ d_part_stats,
                               uint8_t* __restrict__ d_q_fp8,
                               uint8_t* __restrict__ d_k_fp8,
                               uint8_t* __restrict__ d_vt_fp8,
                               float* __restrict__ d_s_q,
                               float* __restrict__ d_s_k,
                               float* __restrict__ d_s_v,
                               float* __restrict__ d_mu_v,
                               int N, int H, int D, int split_n, int max_tiles,
                               const int* __restrict__ cu_seqlens) {
#if defined(STRATA_VIT_FA2_SM89)
    const int tile = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);
    const int win  = static_cast<int>(blockIdx.z);
    int seq_start = 0;
    int seq_end   = N;
    if constexpr (Ragged) {
        seq_start = cu_seqlens[win];
        seq_end   = cu_seqlens[win + 1];
    }
    const int seq_len = seq_end - seq_start;
    const int t0 = seq_start + tile * kBN;
    if (seq_len <= 0 || t0 >= seq_end) return;

    __shared__ float s_mu_k[kHD];
    __shared__ float s_mu_v[kHD];
    __shared__ float s_inv_v[kHD];
    __shared__ __align__(16) uint8_t s_row[8][kVitFp8Fa2GlobalKStride];  // 640 B (8 warps x 80 B)
    __shared__ __align__(16) uint8_t s_vt[kHD][kBN];                     // 4,608 B

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t wh = static_cast<size_t>(win) * static_cast<size_t>(H) + static_cast<size_t>(h);

    // 1. Reduce split_n partials deterministically from L2 (< 50 ns).
    if (tid < kHD) {
        float sk = 0.0f, sv = 0.0f, mn = FLT_MAX, mx = -FLT_MAX;
        const float* base = d_part_stats + (wh * static_cast<size_t>(split_n) * 4u) * kHD;
        for (int s = 0; s < split_n; ++s) {
            const float* p = base + static_cast<size_t>(s) * (4u * kHD);
            sk += p[0 * kHD + tid];
            sv += p[1 * kHD + tid];
            mn  = fminf(mn, p[2 * kHD + tid]);
            mx  = fmaxf(mx, p[3 * kHD + tid]);
        }
        const float inv_len = 1.0f / static_cast<float>(seq_len);
        const float mk = sk * inv_len;
        const float mv = sv * inv_len;
        const float amax_v = (mn <= mx) ? fmaxf(mx - mv, mv - mn) : 0.0f;
        const float scale_v = (amax_v > 1e-30f) ? (amax_v * (1.0f / kVitFp8Fa2E4M3Max)) : 0.0f;
        const float inv_v   = (amax_v > 1e-30f) ? (kVitFp8Fa2E4M3Max / amax_v) : 0.0f;
        s_mu_k[tid]  = mk;
        s_mu_v[tid]  = mv;
        s_inv_v[tid] = inv_v;
        if (tile == 0) {
            d_s_v[wh * kHD + tid]  = scale_v;
            d_mu_v[wh * kHD + tid] = mv;
        }
    }
    __syncthreads();

    const size_t hoff = static_cast<size_t>(h) * static_cast<size_t>(kHD);
    const size_t h_n_base = static_cast<size_t>(h) * static_cast<size_t>(N);
    uint8_t* const q_dst_head = d_q_fp8 + h_n_base * kVitFp8Fa2GlobalKStride;
    uint8_t* const k_dst_head = d_k_fp8 + h_n_base * kVitFp8Fa2GlobalKStride;
    float* const   sq_head    = d_s_q + h_n_base;
    float* const   sk_head    = d_s_k + h_n_base;

    // 2. Quantize Q and Smooth-K (per-token E4M3, 1 warp = 1 row, 8 rows/iter x 8 iters = 64 rows).
    for (int r = warp; r < kBN; r += 8) {
        const int gr = t0 + r;
        if (gr >= seq_end) break;
        const uint16_t* qrow = q_all + static_cast<size_t>(gr) * D + hoff;
        const uint16_t* krow = k_all + static_cast<size_t>(gr) * D + hoff;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f;
        q0 = __half2float(__ushort_as_half(qrow[lane]));
        q1 = __half2float(__ushort_as_half(qrow[lane + 32]));
        k0 = __half2float(__ushort_as_half(krow[lane])) - s_mu_k[lane];
        k1 = __half2float(__ushort_as_half(krow[lane + 32])) - s_mu_k[lane + 32];
        if (lane < 8) {
            q2 = __half2float(__ushort_as_half(qrow[lane + 64]));
            k2 = __half2float(__ushort_as_half(krow[lane + 64])) - s_mu_k[lane + 64];
        }

        float amq = 0.0f, amk = 0.0f;
        if (isfinite(q0)) amq = fmaxf(amq, fabsf(q0));
        if (isfinite(q1)) amq = fmaxf(amq, fabsf(q1));
        if (lane < 8 && isfinite(q2)) amq = fmaxf(amq, fabsf(q2));
        amq = fp8_warp_max(amq);

        if (isfinite(k0)) amk = fmaxf(amk, fabsf(k0));
        if (isfinite(k1)) amk = fmaxf(amk, fabsf(k1));
        if (lane < 8 && isfinite(k2)) amk = fmaxf(amk, fabsf(k2));
        amk = fp8_warp_max(amk);

        const float sc_q  = (amq > 1e-30f) ? (amq * (1.0f / kVitFp8Fa2E4M3Max)) : 0.0f;
        const float inv_q = (amq > 1e-30f) ? (kVitFp8Fa2E4M3Max / amq) : 0.0f;
        const float sc_k  = (amk > 1e-30f) ? (amk * (1.0f / kVitFp8Fa2E4M3Max)) : 0.0f;
        const float inv_k = (amk > 1e-30f) ? (kVitFp8Fa2E4M3Max / amk) : 0.0f;

        if (lane == 0) {
            sq_head[gr] = sc_q;
            sk_head[gr] = sc_k;
        }

        // Pack Q into s_row[warp][0..79] (bytes 72..79 = 0), then coalesced 5 x 16B store.
        s_row[warp][lane]      = fp8_cvt_1f32_to_e4m3_sat(q0 * inv_q);
        s_row[warp][lane + 32] = fp8_cvt_1f32_to_e4m3_sat(q1 * inv_q);
        if (lane < 8) {
            s_row[warp][lane + 64] = fp8_cvt_1f32_to_e4m3_sat(q2 * inv_q);
            s_row[warp][lane + 72] = 0u;
        }
        __syncwarp();
        if (lane < 5) {
            reinterpret_cast<uint4*>(q_dst_head + static_cast<size_t>(gr) * kVitFp8Fa2GlobalKStride)[lane] =
                reinterpret_cast<const uint4*>(s_row[warp])[lane];
        }
        __syncwarp();

        // Pack Smooth-K into s_row[warp][0..79] (bytes 72..79 = 0), then coalesced 5 x 16B store.
        s_row[warp][lane]      = fp8_cvt_1f32_to_e4m3_sat(k0 * inv_k);
        s_row[warp][lane + 32] = fp8_cvt_1f32_to_e4m3_sat(k1 * inv_k);
        if (lane < 8) {
            s_row[warp][lane + 64] = fp8_cvt_1f32_to_e4m3_sat(k2 * inv_k);
            s_row[warp][lane + 72] = 0u;
        }
        __syncwarp();
        if (lane < 5) {
            reinterpret_cast<uint4*>(k_dst_head + static_cast<size_t>(gr) * kVitFp8Fa2GlobalKStride)[lane] =
                reinterpret_cast<const uint4*>(s_row[warp])[lane];
        }
        __syncwarp();
    }

    // 3. Smooth-V + per-channel [72] E4M3 quantize + transpose & perm16 layout into s_vt[72][64].
    constexpr int kTileElems = kBN * kHD;  // 4,608 elements
    for (int idx = tid; idx < kTileElems; idx += 256) {
        const int r = idx / kHD;
        const int d = idx - r * kHD;
        const int gr = t0 + r;
        const int k_perm = vit_fp8_fa2_perm16(r);
        uint8_t qv = 0u;
        if (gr < seq_end) {
            const float vv = __half2float(__ushort_as_half(v_all[static_cast<size_t>(gr) * D + hoff + d]));
            qv = fp8_cvt_1f32_to_e4m3_sat((vv - s_mu_v[d]) * s_inv_v[d]);
        }
        s_vt[d][k_perm] = qv;
    }
    __syncthreads();

    // Coalesced 288 x 16B store of s_vt[72][64] -> d_vt_fp8[(wh * max_tiles + tile) * 4608].
    uint4* const vt_dst = reinterpret_cast<uint4*>(
        d_vt_fp8 + (wh * static_cast<size_t>(max_tiles) + static_cast<size_t>(tile)) * static_cast<size_t>(kHD * kBN));
    const uint4* const vt_src = reinterpret_cast<const uint4*>(&s_vt[0][0]);
    for (int idx = tid; idx < kHD * 4; idx += 256) {
        vt_dst[idx] = vt_src[idx];
    }
#else
    (void) q_all; (void) k_all; (void) v_all; (void) d_part_stats;
    (void) d_q_fp8; (void) d_k_fp8; (void) d_vt_fp8;
    (void) d_s_q; (void) d_s_k; (void) d_s_v; (void) d_mu_v;
    (void) N; (void) H; (void) D; (void) split_n; (void) max_tiles; (void) cu_seqlens;
#endif
}

// =================================================================================================
// 3. Ada sm_89 FP8 E4M3 ViT FlashAttention-2 Main Kernel (25.5 KiB SMEM, 3 CTAs/SM, 0 B ptxas reg-spills)
// =================================================================================================
template <bool Ragged, bool Out16>
__global__ void __launch_bounds__(kThreads, 3)
vit_fp8_fa2_hd72_kernel(const uint8_t* __restrict__ q_fp8,
                        const uint8_t* __restrict__ k_fp8,
                        const uint8_t* __restrict__ vt_fp8,
                        const float* __restrict__ s_q,
                        const float* __restrict__ s_k,
                        const float* __restrict__ s_v,
                        const float* __restrict__ mu_v,
                        void* __restrict__ out_all,
                        int out_kind,
                        int N, int H, int D, float scale_log2e, int max_tiles,
                        const int* __restrict__ cu_seqlens) {
#if defined(STRATA_VIT_FA2_SM89)
    int seq_start = 0;
    int seq_end   = N;
    const int win = static_cast<int>(blockIdx.z);
    if constexpr (Ragged) {
        seq_start = cu_seqlens[win];
        seq_end   = cu_seqlens[win + 1];
    }
    const int seq_len = seq_end - seq_start;
    const int q_tile_start = seq_start + static_cast<int>(blockIdx.x) * kBM;
    if (seq_len <= 0 || q_tile_start >= seq_end) return;

    __shared__ VitFp8Fa2Smem smem;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3
    const int h    = static_cast<int>(blockIdx.y);
    const size_t wh       = static_cast<size_t>(win) * static_cast<size_t>(H) + static_cast<size_t>(h);
    const size_t h_n_base = static_cast<size_t>(h) * static_cast<size_t>(N);
    const size_t hoff     = static_cast<size_t>(h) * static_cast<size_t>(kHD);

    const uint8_t* const q_head  = q_fp8 + h_n_base * kVitFp8Fa2GlobalKStride;
    const uint8_t* const k_head  = k_fp8 + h_n_base * kVitFp8Fa2GlobalKStride;
    const uint8_t* const vt_head = vt_fp8 + (wh * static_cast<size_t>(max_tiles)) * static_cast<size_t>(kHD * kBN);
    const float* const   sq_head = s_q + h_n_base;
    const float* const   sk_head = s_k + h_n_base;

    // 1. Zero padding chunk 5 (bytes [80..95], swizzled `(5 ^ (r & 7)) << 4`) ONCE in both K buffers.
    //    stage_fp8_qk_tile only writes chunks 0..4, so chunk 5 stays zero for the entire CTA lifetime.
    if (tid < kBN) {
        const int sw5 = (5 ^ (tid & 7)) << 4;
        *reinterpret_cast<uint4*>(&smem.K[0][tid][sw5]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem.K[1][tid][sw5]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // 2. Stage Q tile into smem.K[0], load qa[3][4] via bank-conflict-free ldmatrix.x4, load s_Q[2].
    stage_fp8_qk_tile(smem.K[0], nullptr, q_head, nullptr, q_tile_start, seq_start, seq_end, tid);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    uint32_t qa[kVitFp8Fa2KStepsQ][4];
    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;
    {
        const int rQ = warp * 16 + ldm_r;
#pragma unroll
        for (int ks = 0; ks < kVitFp8Fa2KStepsQ; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            const int sw_c = c_chunk ^ (rQ & 7);
            ldmatrix_x4(qa[ks], &smem.K[0][rQ][sw_c << 4]);
        }
    }
    __syncthreads();  // smem.K[0] is now completely free for K_0.

    const int qi0 = q_tile_start + warp * 16 + gid;
    const int qi1 = qi0 + 8;
    const float sq_scaled[2] = {
        (qi0 < seq_end) ? (sq_head[qi0] * scale_log2e) : 0.0f,
        (qi1 < seq_end) ? (sq_head[qi1] * scale_log2e) : 0.0f,
    };

    // 3. Initialize FP32 O accumulators (9 exact N-tiles = 72 dims) and FP32 online softmax state.
    float o[kVitFp8Fa2NTilesO][4];
#pragma unroll
    for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
        o[dt][2] = 0.0f;
        o[dt][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};  // stored directly in log2 score units
    float l_row[2] = {0.0f, 0.0f};            // scaled by kVitFp8Fa2PScale (224.0f) -> cancels identically in O/l_row.

    // 4. Prologue: issue K_0 (+ s_sk_0) into stage 0 and V_T_0 into stage 0 (2 async groups in flight).
    const int n_tiles = (seq_len + kBN - 1) / kBN;
    stage_fp8_qk_tile(smem.K[0], smem.s_sk[0], k_head, sk_head, seq_start, seq_start, seq_end, tid);
    cp_commit();
    stage_fp8_vt_tile(smem.V_T[0], vt_head, tid);
    cp_commit();

    // Precompute ldmatrix.x2 offsets for the 9th V_T tile (d = 64..71).
    const int vt8_r = 64 + (lane & 7);
    const int vt8_h = (lane >> 3) & 1;

    // 5. Main double-buffered FlashAttention-2 loop (only 2 __syncthreads() per tile).
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        const int k0  = tile * kBN;
        const bool has_next = (tile + 1 < n_tiles);

        // Wait for K_tile + s_sk_tile (leaves V_T_tile in flight).
        cp_wait<1>();
        __syncthreads();

        // 5a. S = Q_q @ K_q^T via 24 sm_89 QMMA.16832.F32.E4M3.E4M3 instructions.
        float s[kNTilesS][4];
#pragma unroll
        for (int jt = 0; jt < kNTilesS; ++jt) {
            s[jt][0] = 0.0f;
            s[jt][1] = 0.0f;
            s[jt][2] = 0.0f;
            s[jt][3] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < kVitFp8Fa2KStepsQ; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
#pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const int rK = kp * 16 + ldm_r;
                const int sw_c = c_chunk ^ (rK & 7);
                uint32_t kb[4];
                ldmatrix_x4(kb, &smem.K[cur][rK][sw_c << 4]);
                qmma_m16n8k32_e4m3_f32(s[kp * 2 + 0], qa[ks], kb[0], kb[2]);
                qmma_m16n8k32_e4m3_f32(s[kp * 2 + 1], qa[ks], kb[1], kb[3]);
            }
        }

        // 5b. Overlap K_{tile+1} + s_sk_{tile+1} load into stage `nxt` with softmax & P@V.
        if (has_next) {
            stage_fp8_qk_tile(smem.K[nxt], smem.s_sk[nxt], k_head, sk_head,
                              seq_start + (tile + 1) * kBN, seq_start, seq_end, tid);
            cp_commit();
        }

        // 5c. Strict FP32 online softmax + per-token s_Q*s_K scaling + direct E4M3 P register handoff
        //     (0 warp shuffles, 0 SMEM sP, 0 extra mul for s_P=1/224).
        const bool full_tile = (k0 + kBN <= seq_len);
        uint32_t p_frag[kVitFp8Fa2KStepsPV][4];
        float corr[2];

        // Scale S by per-token s_sk[cur] and s_Q_scaled[u], masking tail keys strictly to -INFINITY.
        float mx_row[2] = {-INFINITY, -INFINITY};
        if (full_tile) {
#pragma unroll
            for (int jt = 0; jt < kNTilesS; ++jt) {
                const float2 sk2 = *reinterpret_cast<const float2*>(&smem.s_sk[cur][jt * 8 + tig * 2]);
                const float sc00 = sq_scaled[0] * sk2.x;
                const float sc01 = sq_scaled[0] * sk2.y;
                const float sc10 = sq_scaled[1] * sk2.x;
                const float sc11 = sq_scaled[1] * sk2.y;
                s[jt][0] *= sc00;
                s[jt][1] *= sc01;
                s[jt][2] *= sc10;
                s[jt][3] *= sc11;
                mx_row[0] = fmaxf(mx_row[0], fmaxf(s[jt][0], s[jt][1]));
                mx_row[1] = fmaxf(mx_row[1], fmaxf(s[jt][2], s[jt][3]));
            }
        } else {
#pragma unroll
            for (int jt = 0; jt < kNTilesS; ++jt) {
                const int kj0 = k0 + jt * 8 + tig * 2;
                const float2 sk2 = *reinterpret_cast<const float2*>(&smem.s_sk[cur][jt * 8 + tig * 2]);
                const bool ok0 = (kj0 < seq_len);
                const bool ok1 = (kj0 + 1 < seq_len);
                s[jt][0] = ok0 ? (s[jt][0] * (sq_scaled[0] * sk2.x)) : -INFINITY;
                s[jt][1] = ok1 ? (s[jt][1] * (sq_scaled[0] * sk2.y)) : -INFINITY;
                s[jt][2] = ok0 ? (s[jt][2] * (sq_scaled[1] * sk2.x)) : -INFINITY;
                s[jt][3] = ok1 ? (s[jt][3] * (sq_scaled[1] * sk2.y)) : -INFINITY;
                mx_row[0] = fmaxf(mx_row[0], fmaxf(s[jt][0], s[jt][1]));
                mx_row[1] = fmaxf(mx_row[1], fmaxf(s[jt][2], s[jt][3]));
            }
        }

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float mx = mx_row[u];
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_old = m_row[u];
            const float m_new = fmaxf(m_old, mx);
            const float c = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : fast_exp2f(m_old - m_new);
            corr[u] = c;
            m_row[u] = m_new;
            // Fold +log2(224) directly into offset so ex2 outputs 224 * exp2(s - m_new) in [0, 224]
            const float neg_m_p = kVitFp8Fa2Log2PScale - m_new;

            float sum = 0.0f;
#pragma unroll
            for (int kp = 0; kp < kVitFp8Fa2KStepsPV; ++kp) {
                const int jbase = kp * 4;
                float e0, e1, e2, e3, e4, e5, e6, e7;
                if (full_tile) {
                    e0 = fast_exp2f(s[jbase + 0][u * 2 + 0] + neg_m_p);
                    e1 = fast_exp2f(s[jbase + 0][u * 2 + 1] + neg_m_p);
                    e2 = fast_exp2f(s[jbase + 1][u * 2 + 0] + neg_m_p);
                    e3 = fast_exp2f(s[jbase + 1][u * 2 + 1] + neg_m_p);
                    e4 = fast_exp2f(s[jbase + 2][u * 2 + 0] + neg_m_p);
                    e5 = fast_exp2f(s[jbase + 2][u * 2 + 1] + neg_m_p);
                    e6 = fast_exp2f(s[jbase + 3][u * 2 + 0] + neg_m_p);
                    e7 = fast_exp2f(s[jbase + 3][u * 2 + 1] + neg_m_p);
                } else {
                    const int b0 = k0 + (jbase + 0) * 8 + tig * 2;
                    const int b1 = b0 + 8;
                    const int b2 = b0 + 16;
                    const int b3 = b0 + 24;
                    e0 = (b0 < seq_len)     ? fast_exp2f(s[jbase + 0][u * 2 + 0] + neg_m_p) : 0.0f;
                    e1 = (b0 + 1 < seq_len) ? fast_exp2f(s[jbase + 0][u * 2 + 1] + neg_m_p) : 0.0f;
                    e2 = (b1 < seq_len)     ? fast_exp2f(s[jbase + 1][u * 2 + 0] + neg_m_p) : 0.0f;
                    e3 = (b1 + 1 < seq_len) ? fast_exp2f(s[jbase + 1][u * 2 + 1] + neg_m_p) : 0.0f;
                    e4 = (b2 < seq_len)     ? fast_exp2f(s[jbase + 2][u * 2 + 0] + neg_m_p) : 0.0f;
                    e5 = (b2 + 1 < seq_len) ? fast_exp2f(s[jbase + 2][u * 2 + 1] + neg_m_p) : 0.0f;
                    e6 = (b3 < seq_len)     ? fast_exp2f(s[jbase + 3][u * 2 + 0] + neg_m_p) : 0.0f;
                    e7 = (b3 + 1 < seq_len) ? fast_exp2f(s[jbase + 3][u * 2 + 1] + neg_m_p) : 0.0f;
                }
                sum += ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
                // Direct m16n8k32 C->A register handoff matching perm16-ordered V_T (0 shuffles).
                const uint16_t lo0 = fp8_cvt_2f32_to_e4m3x2_sat(e0, e1);
                const uint16_t hi0 = fp8_cvt_2f32_to_e4m3x2_sat(e2, e3);
                const uint16_t lo1 = fp8_cvt_2f32_to_e4m3x2_sat(e4, e5);
                const uint16_t hi1 = fp8_cvt_2f32_to_e4m3x2_sat(e6, e7);
                p_frag[kp][0 + u] = static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(hi0) << 16);
                p_frag[kp][2 + u] = static_cast<uint32_t>(lo1) | (static_cast<uint32_t>(hi1) << 16);
            }

            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l_row[u] = fmaf(l_row[u], c, sum);
        }

        // Rescale FP32 O accumulators.
#pragma unroll
        for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
            o[dt][0] *= corr[0];
            o[dt][1] *= corr[0];
            o[dt][2] *= corr[1];
            o[dt][3] *= corr[1];
        }

        // 5d. Wait for V_T_tile (leaving K_{tile+1} in flight when has_next).
        if (has_next) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // 5e. O += P @ V_T_tile via 18 sm_89 QMMAs using plain non-transposed ldmatrix (0 bank conflicts).
#pragma unroll
        for (int kp = 0; kp < kVitFp8Fa2KStepsPV; ++kp) {
            const int c_chunk = (kp << 1) | ldm_h;
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int rV = dp * 16 + ldm_r;
                const int sw_c = c_chunk ^ ((rV >> 1) & 3);
                uint32_t vb[4];
                ldmatrix_x4(vb, &smem.V_T[cur][rV][sw_c << 4]);
                qmma_m16n8k32_e4m3_f32(o[dp * 2 + 0], p_frag[kp], vb[0], vb[2]);
                qmma_m16n8k32_e4m3_f32(o[dp * 2 + 1], p_frag[kp], vb[1], vb[3]);
            }
            // Exact 9th tile: head dims [64..71] (zero wasted output tiles)
            const int c8 = (kp << 1) | vt8_h;
            const int sw8 = c8 ^ ((vt8_r >> 1) & 3);
            uint32_t vb8_0, vb8_1;
            ldmatrix_x2(vb8_0, vb8_1, &smem.V_T[cur][vt8_r][sw8 << 4]);
            qmma_m16n8k32_e4m3_f32(o[8], p_frag[kp], vb8_0, vb8_1);
        }

        // 5f. Overlap V_T_{tile+1} into double-buffered smem.V_T[nxt] (free since tile-1).
        if (has_next) {
            stage_fp8_vt_tile(smem.V_T[nxt],
                              vt_head + static_cast<size_t>(tile + 1) * static_cast<size_t>(kHD * kBN),
                              tid);
            cp_commit();
        }
    }

    // 6. Epilogue: O_final[:, d] = fmaf(o_acc[:, d] * inv_l, s_v[d], mu_v[d]) -> FP32 or direct 16-bit.
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const float* const sv_head  = s_v + wh * kHD;
    const float* const muv_head = mu_v + wh * kHD;

    if constexpr (Out16) {
        uint16_t* const o16_head = static_cast<uint16_t*>(out_all) + hoff;
        if (qi0 < seq_end) {
            uint16_t* const dst0 = o16_head + static_cast<size_t>(qi0) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                const float2 sv2 = *reinterpret_cast<const float2*>(sv_head + d);
                const float2 mv2 = *reinterpret_cast<const float2*>(muv_head + d);
                const float y0 = fmaf(o[dt][0] * inv0, sv2.x, mv2.x);
                const float y1 = fmaf(o[dt][1] * inv0, sv2.y, mv2.y);
                *reinterpret_cast<uint32_t*>(dst0 + d) = pack_out16_pair(y0, y1, out_kind);
            }
        }
        if (qi1 < seq_end) {
            uint16_t* const dst1 = o16_head + static_cast<size_t>(qi1) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                const float2 sv2 = *reinterpret_cast<const float2*>(sv_head + d);
                const float2 mv2 = *reinterpret_cast<const float2*>(muv_head + d);
                const float y0 = fmaf(o[dt][2] * inv1, sv2.x, mv2.x);
                const float y1 = fmaf(o[dt][3] * inv1, sv2.y, mv2.y);
                *reinterpret_cast<uint32_t*>(dst1 + d) = pack_out16_pair(y0, y1, out_kind);
            }
        }
    } else {
        (void) out_kind;
        float* const o_head = static_cast<float*>(out_all) + hoff;
        if (qi0 < seq_end) {
            float* const dst0 = o_head + static_cast<size_t>(qi0) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                const float2 sv2 = *reinterpret_cast<const float2*>(sv_head + d);
                const float2 mv2 = *reinterpret_cast<const float2*>(muv_head + d);
                *reinterpret_cast<float2*>(dst0 + d) = make_float2(
                    fmaf(o[dt][0] * inv0, sv2.x, mv2.x),
                    fmaf(o[dt][1] * inv0, sv2.y, mv2.y));
            }
        }
        if (qi1 < seq_end) {
            float* const dst1 = o_head + static_cast<size_t>(qi1) * static_cast<size_t>(D);
#pragma unroll
            for (int dt = 0; dt < kVitFp8Fa2NTilesO; ++dt) {
                const int d = dt * 8 + tig * 2;
                const float2 sv2 = *reinterpret_cast<const float2*>(sv_head + d);
                const float2 mv2 = *reinterpret_cast<const float2*>(muv_head + d);
                *reinterpret_cast<float2*>(dst1 + d) = make_float2(
                    fmaf(o[dt][2] * inv1, sv2.x, mv2.x),
                    fmaf(o[dt][3] * inv1, sv2.y, mv2.y));
            }
        }
    }
#else
    (void) q_fp8; (void) k_fp8; (void) vt_fp8; (void) s_q; (void) s_k; (void) s_v; (void) mu_v;
    (void) out_all; (void) out_kind; (void) N; (void) H; (void) D; (void) scale_log2e;
    (void) max_tiles; (void) cu_seqlens;
#endif
}

namespace {

int query_device_cc(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) {
        ScopedCaptureRelaxed relax;
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        return maj * 10 + min;
    }
    static std::atomic<int> cached_cc[kMaxDevs]{};
    const int c = cached_cc[device].load(std::memory_order_acquire);
    if (c != 0) return c > 0 ? c : 0;
    ScopedCaptureRelaxed relax;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        cached_cc[device].store(-1, std::memory_order_release);
        return 0;
    }
    const int cc = maj * 10 + min;
    cached_cc[device].store(cc, std::memory_order_release);
    return cc;
}

template <bool IsBF16, bool Ragged, bool Out16>
void configure_carveout_once(int dev, cudaStream_t stream) noexcept {
    static std::atomic<bool> configured[kMaxDevs]{};
    if (dev >= 0 && dev < kMaxDevs && configured[dev].load(std::memory_order_acquire)) return;
    {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return;
        }
    }
    ScopedCaptureRelaxed relax;
    const cudaError_t ae = cudaFuncSetAttribute(
        vit_fa2_hd72_kernel<IsBF16, Ragged, Out16>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (ae != cudaSuccess) (void) cudaGetLastError();
    if (dev >= 0 && dev < kMaxDevs) configured[dev].store(true, std::memory_order_release);
}

template <bool Ragged, bool Out16>
void configure_fp8_carveout_once(int dev, cudaStream_t stream) noexcept {
    static std::atomic<bool> configured[kMaxDevs]{};
    if (dev >= 0 && dev < kMaxDevs && configured[dev].load(std::memory_order_acquire)) return;
    {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return;
        }
    }
    ScopedCaptureRelaxed relax;
    const cudaError_t ae = cudaFuncSetAttribute(
        vit_fp8_fa2_hd72_kernel<Ragged, Out16>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (ae != cudaSuccess) (void) cudaGetLastError();
    if (dev >= 0 && dev < kMaxDevs) configured[dev].store(true, std::memory_order_release);
}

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

// Per-device capture-safe scratch buffers for FP8 FA2 (pre-warmed before CUDA Graph capture).
// Each pointer owns its own independent capacity field so growth on 4K never leaves a sibling undersized.
struct Fp8Fa2DevScratch {
    uint8_t* d_q_fp8      = nullptr;
    size_t   q_cap        = 0;
    uint8_t* d_k_fp8      = nullptr;
    size_t   k_cap        = 0;
    uint8_t* d_vt_fp8     = nullptr;
    size_t   vt_cap       = 0;
    float*   d_s_q        = nullptr;
    size_t   sq_cap       = 0;
    float*   d_s_k        = nullptr;
    size_t   sk_cap       = 0;
    float*   d_s_v        = nullptr;
    size_t   sv_cap       = 0;
    float*   d_mu_v       = nullptr;
    size_t   muv_cap      = 0;
    float*   d_part_stats = nullptr;
    size_t   part_cap     = 0;
    uint64_t scratch_epoch = 0;
};

struct Fp8Fa2ScratchPool {
    std::mutex mu;
    Fp8Fa2DevScratch dev[kMaxDevs]{};
};

Fp8Fa2ScratchPool& fp8_fa2_scratch_pool() noexcept {
    static Fp8Fa2ScratchPool pool;
    return pool;
}

template <typename T>
bool ensure_dev_buf(T*& ptr, size_t& cap, size_t need, size_t min_init,
                    bool capturing, bool& dev_synced, uint64_t& epoch) noexcept {
    if (ptr != nullptr && cap >= need) return true;
    if (capturing) return false;
    const size_t alloc_n = std::max(need, min_init);
    T* nb = nullptr;
    if (cudaMalloc(&nb, alloc_n * sizeof(T)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (ptr != nullptr) {
        if (!dev_synced) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaFree(nb);
                (void) cudaGetLastError();
                return false;
            }
            dev_synced = true;
        }
        (void) cudaFree(ptr);
    }
    ptr = nb;
    cap = alloc_n;
    ++epoch;
    return true;
}

template <bool IsBF16, bool Out16>
bool launch_vit_fa2_hd72(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    void* d_out, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_out == nullptr) {
        err = "vit_fa2_hd72: null device pointer";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "vit_fa2_hd72: cudaGetDevice failed";
        return false;
    }
    if (query_device_cc(dev) < 80) {
        err = "vit_fa2_hd72: requires CUDA compute capability sm_80+";
        return false;
    }
    const uintptr_t out_align_mask = Out16 ? 3u : 7u;
    if ((((reinterpret_cast<uintptr_t>(d_q) | reinterpret_cast<uintptr_t>(d_k) |
           reinterpret_cast<uintptr_t>(d_v)) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(d_out) & out_align_mask) != 0u)) {
        err = "vit_fa2_hd72: misaligned device pointer";
        return false;
    }
    if (!std::isfinite(sm_scale) || !(sm_scale > 0.0f)) {
        err = "vit_fa2_hd72: sm_scale must be finite and positive";
        return false;
    }
    if (N <= 0 || H <= 0 || D != H * kHD) {
        err = "vit_fa2_hd72: invalid dimensions (requires D == H * 72, N > 0, H > 0)";
        return false;
    }
    const bool ragged = (d_cu_seqlens != nullptr && num_windows > 0);
    const VitFa2LaunchPlan plan = compute_vit_fa2_launch_plan(
        N, H, kHD, ragged ? num_windows : 0, ragged ? max_win_len : 0, nullptr);
    if (!plan.valid) {
        err = "vit_fa2_hd72: invalid launch plan";
        return false;
    }

    const dim3 grid(static_cast<unsigned>(plan.grid_x),
                    static_cast<unsigned>(plan.grid_y),
                    static_cast<unsigned>(plan.grid_z));
    const dim3 block(static_cast<unsigned>(plan.block_x));
    const float scale_log2e = sm_scale * kLog2E;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (ragged) {
        configure_carveout_once<IsBF16, true, Out16>(dev, stream);
        vit_fa2_hd72_kernel<IsBF16, true, Out16><<<grid, block, 0, stream>>>(
            d_q, d_k, d_v, d_out, out_kind, N, D, scale_log2e, d_cu_seqlens);
    } else {
        configure_carveout_once<IsBF16, false, Out16>(dev, stream);
        vit_fa2_hd72_kernel<IsBF16, false, Out16><<<grid, block, 0, stream>>>(
            d_q, d_k, d_v, d_out, out_kind, N, D, scale_log2e, nullptr);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit_fa2_hd72 launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

bool vit_fa2_hd72_active(int device, int head_dim) noexcept {
    if (head_dim != kHD) return false;
    const bool fp16_req = vit_fa2_hd72_enabled();
    const bool fp8_req  = vit_fp8_fa2_enabled();
    if (!fp16_req && !fp8_req) return false;
    const int cc = query_device_cc(device);
    const bool ok = fp16_req ? (cc >= 80) : (cc >= 89);
    if (ok) {
        static std::atomic<bool> s_logged_vit_fa2{false};
        if (!s_logged_vit_fa2.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] vit_fa2_hd72: active (dev=%d, sm_%d, fp8_fa2=%d, out16=%d)\n",
                         device, cc, (fp8_req && cc >= 89) ? 1 : 0, vit_fa2_out_f32_forced() ? 0 : 1);
        }
    }
    return ok;
}

bool vit_fp8_fa2_hd72_active(int device, int head_dim) noexcept {
    if (head_dim != kHD || !vit_fp8_fa2_enabled()) return false;
    const int cc = query_device_cc(device);
    const bool ok = (cc >= 89);
    if (ok) {
        static std::atomic<bool> s_logged_fp8_fa2{false};
        if (!s_logged_fp8_fa2.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] vit_fp8_fa2_hd72: active (dev=%d, sm_%d, protect_ends=%d, out16=%d)\n",
                         device, cc, vit_fp8_fa2_protect_ends_level(), vit_fa2_out_f32_forced() ? 0 : 1);
        }
    }
    return ok;
}

bool vit_fa2_hd72_forward_f16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_out, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    return launch_vit_fa2_hd72<false, false>(
        d_q, d_k, d_v, static_cast<void*>(d_out), kVitFa2OutF32, N, H, D, sm_scale,
        d_cu_seqlens, num_windows, max_win_len, cuda_stream, err);
}

bool vit_fa2_hd72_forward_f16_out16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    uint16_t* d_out16, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    if (out_kind != kVitFa2OutF16 && out_kind != kVitFa2OutHF && out_kind != kVitFa2OutBF16) {
        err = "vit_fa2_hd72_out16: unsupported 16-bit out_kind";
        return false;
    }
    return launch_vit_fa2_hd72<false, true>(
        d_q, d_k, d_v, static_cast<void*>(d_out16), out_kind, N, H, D, sm_scale,
        d_cu_seqlens, num_windows, max_win_len, cuda_stream, err);
}

bool vit_fa2_hd72_forward_bf16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_out, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    return launch_vit_fa2_hd72<true, false>(
        d_q, d_k, d_v, static_cast<void*>(d_out), kVitFa2OutF32, N, H, D, sm_scale,
        d_cu_seqlens, num_windows, max_win_len, cuda_stream, err);
}

bool vit_fa2_hd72_forward_bf16_out16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    uint16_t* d_out16, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    if (out_kind != kVitFa2OutF16 && out_kind != kVitFa2OutHF && out_kind != kVitFa2OutBF16) {
        err = "vit_fa2_hd72_bf16_out16: unsupported 16-bit out_kind";
        return false;
    }
    return launch_vit_fa2_hd72<true, true>(
        d_q, d_k, d_v, static_cast<void*>(d_out16), out_kind, N, H, D, sm_scale,
        d_cu_seqlens, num_windows, max_win_len, cuda_stream, err);
}

bool vit_fp8_fa2_hd72_forward_f16(
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    void* d_out, int out_kind, int N, int H, int D, float sm_scale,
    const int* d_cu_seqlens, int num_windows, int max_win_len,
    void* cuda_stream, std::string& err) {
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_out == nullptr) {
        err = "vit_fp8_fa2_hd72: null device pointer";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        err = "vit_fp8_fa2_hd72: cudaGetDevice failed";
        return false;
    }
    if (query_device_cc(dev) < 89) {
        err = "vit_fp8_fa2_hd72: requires CUDA Ada sm_89+";
        return false;
    }
    const bool out16 = (out_kind != kVitFa2OutF32);
    if (out16 && out_kind != kVitFa2OutF16 && out_kind != kVitFa2OutHF && out_kind != kVitFa2OutBF16) {
        err = "vit_fp8_fa2_hd72: unsupported out_kind";
        return false;
    }
    const uintptr_t out_mask = out16 ? 3u : 7u;
    if ((((reinterpret_cast<uintptr_t>(d_q) | reinterpret_cast<uintptr_t>(d_k) |
           reinterpret_cast<uintptr_t>(d_v)) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(d_out) & out_mask) != 0u)) {
        err = "vit_fp8_fa2_hd72: misaligned device pointer";
        return false;
    }
    if (!std::isfinite(sm_scale) || !(sm_scale > 0.0f) || N <= 0 || H <= 0 || D != H * kHD) {
        err = "vit_fp8_fa2_hd72: invalid arguments";
        return false;
    }

    const bool ragged = (d_cu_seqlens != nullptr && num_windows > 0);
    const VitFa2LaunchPlan plan = compute_vit_fp8_fa2_launch_plan(
        N, H, kHD, ragged ? num_windows : 0, ragged ? max_win_len : 0, nullptr);
    if (!plan.valid) {
        err = "vit_fp8_fa2_hd72: invalid launch plan";
        return false;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    bool capturing = true;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) {
        capturing = (cap_st != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    const int eff_wins  = ragged ? num_windows : 1;
    const int eff_maxl  = ragged ? max_win_len : N;
    const int max_tiles = (eff_maxl + kBN - 1) / kBN;
    const int split_n   = (eff_maxl >= 1024) ? kFp8StatsMaxSplits : 1;

    const size_t need_qk   = static_cast<size_t>(H) * static_cast<size_t>(N) * kVitFp8Fa2GlobalKStride;
    const size_t need_vt   = static_cast<size_t>(eff_wins) * static_cast<size_t>(H) *
                             static_cast<size_t>(max_tiles) * static_cast<size_t>(kHD * kBN);
    const size_t need_sqk  = static_cast<size_t>(H) * static_cast<size_t>(N);
    const size_t need_sv   = static_cast<size_t>(eff_wins) * static_cast<size_t>(H) * kHD;
    const size_t need_part = static_cast<size_t>(eff_wins) * static_cast<size_t>(H) *
                             static_cast<size_t>(split_n) * 4u * kHD;

    // Pre-size minimum for 1440p (N=16,384, H=16) or 4K (N=32,768, H=16 when zero-downscale or
    // large frame requested) on first non-capturing call so subsequent CUDA Graph captures never
    // fall back due to scratch reallocation.
    const bool presize_4k = [&]() noexcept {
        if (N > 16384 || max_tiles > 256) return true;
        const char* zd = std::getenv("STRATA_VISION_ZERO_DOWNSCALE");
        return zd != nullptr && zd[0] != '\0' && zd[0] != '0';
    }();
    const size_t min_n      = presize_4k ? size_t(32768) : size_t(16384);
    const size_t min_tiles  = presize_4k ? size_t(512)   : size_t(256);
    const size_t kMinQk     = size_t(16) * min_n * kVitFp8Fa2GlobalKStride;
    const size_t kMinVt     = size_t(16) * min_tiles * kHD * kBN;
    const size_t kMinSqk    = size_t(16) * min_n;
    constexpr size_t kMinSv   = size_t(16) * 16u * kHD;
    constexpr size_t kMinPart = size_t(16) * 16u * kFp8StatsMaxSplits * 4u * kHD;

    uint8_t* d_q_fp8 = nullptr;
    uint8_t* d_k_fp8 = nullptr;
    uint8_t* d_vt_fp8 = nullptr;
    float*   d_s_q = nullptr;
    float*   d_s_k = nullptr;
    float*   d_s_v = nullptr;
    float*   d_mu_v = nullptr;
    float*   d_part = nullptr;
    {
        std::lock_guard<std::mutex> lk(fp8_fa2_scratch_pool().mu);
        auto& sc = fp8_fa2_scratch_pool().dev[dev];
        bool dev_synced = false;
        if (!ensure_dev_buf(sc.d_q_fp8, sc.q_cap, need_qk, kMinQk, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_k_fp8, sc.k_cap, need_qk, kMinQk, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_vt_fp8, sc.vt_cap, need_vt, kMinVt, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_s_q, sc.sq_cap, need_sqk, kMinSqk, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_s_k, sc.sk_cap, need_sqk, kMinSqk, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_s_v, sc.sv_cap, need_sv, kMinSv, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_mu_v, sc.muv_cap, need_sv, kMinSv, capturing, dev_synced, sc.scratch_epoch) ||
            !ensure_dev_buf(sc.d_part_stats, sc.part_cap, need_part, kMinPart, capturing, dev_synced, sc.scratch_epoch)) {
            err = capturing
                      ? "vit_fp8_fa2_hd72: scratch reallocation forbidden during CUDA Graph capture"
                      : "vit_fp8_fa2_hd72: scratch cudaMalloc failed";
            return false;
        }
        d_q_fp8  = sc.d_q_fp8;
        d_k_fp8  = sc.d_k_fp8;
        d_vt_fp8 = sc.d_vt_fp8;
        d_s_q    = sc.d_s_q;
        d_s_k    = sc.d_s_k;
        d_s_v    = sc.d_s_v;
        d_mu_v   = sc.d_mu_v;
        d_part   = sc.d_part_stats;
    }

    const dim3 stats_grid(static_cast<unsigned>(H),
                          static_cast<unsigned>(split_n),
                          static_cast<unsigned>(eff_wins));
    const dim3 quant_grid(static_cast<unsigned>(max_tiles),
                          static_cast<unsigned>(H),
                          static_cast<unsigned>(eff_wins));
    const dim3 fa_grid(static_cast<unsigned>(plan.grid_x),
                       static_cast<unsigned>(plan.grid_y),
                       static_cast<unsigned>(plan.grid_z));
    const float scale_log2e = sm_scale * kLog2E;

    if (ragged) {
        k_vit_fp8_fa2_stats_kernel<true><<<stats_grid, 288, 0, stream>>>(
            d_k, d_v, d_part, N, H, D, split_n, d_cu_seqlens);
        k_vit_fp8_fa2_quant_qkv_kernel<true><<<quant_grid, 256, 0, stream>>>(
            d_q, d_k, d_v, d_part, d_q_fp8, d_k_fp8, d_vt_fp8,
            d_s_q, d_s_k, d_s_v, d_mu_v, N, H, D, split_n, max_tiles, d_cu_seqlens);
        if (out16) {
            configure_fp8_carveout_once<true, true>(dev, stream);
            vit_fp8_fa2_hd72_kernel<true, true><<<fa_grid, kThreads, 0, stream>>>(
                d_q_fp8, d_k_fp8, d_vt_fp8, d_s_q, d_s_k, d_s_v, d_mu_v,
                d_out, out_kind, N, H, D, scale_log2e, max_tiles, d_cu_seqlens);
        } else {
            configure_fp8_carveout_once<true, false>(dev, stream);
            vit_fp8_fa2_hd72_kernel<true, false><<<fa_grid, kThreads, 0, stream>>>(
                d_q_fp8, d_k_fp8, d_vt_fp8, d_s_q, d_s_k, d_s_v, d_mu_v,
                d_out, kVitFa2OutF32, N, H, D, scale_log2e, max_tiles, d_cu_seqlens);
        }
    } else {
        k_vit_fp8_fa2_stats_kernel<false><<<stats_grid, 288, 0, stream>>>(
            d_k, d_v, d_part, N, H, D, split_n, nullptr);
        k_vit_fp8_fa2_quant_qkv_kernel<false><<<quant_grid, 256, 0, stream>>>(
            d_q, d_k, d_v, d_part, d_q_fp8, d_k_fp8, d_vt_fp8,
            d_s_q, d_s_k, d_s_v, d_mu_v, N, H, D, split_n, max_tiles, nullptr);
        if (out16) {
            configure_fp8_carveout_once<false, true>(dev, stream);
            vit_fp8_fa2_hd72_kernel<false, true><<<fa_grid, kThreads, 0, stream>>>(
                d_q_fp8, d_k_fp8, d_vt_fp8, d_s_q, d_s_k, d_s_v, d_mu_v,
                d_out, out_kind, N, H, D, scale_log2e, max_tiles, nullptr);
        } else {
            configure_fp8_carveout_once<false, false>(dev, stream);
            vit_fp8_fa2_hd72_kernel<false, false><<<fa_grid, kThreads, 0, stream>>>(
                d_q_fp8, d_k_fp8, d_vt_fp8, d_s_q, d_s_k, d_s_v, d_mu_v,
                d_out, kVitFa2OutF32, N, H, D, scale_log2e, max_tiles, nullptr);
        }
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit_fp8_fa2_hd72 launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool vit_fa2_hd72_dispatch_layer_f16(
    int device, int layer_idx, int n_layers, int o_mat_kind,
    const uint16_t* d_q, const uint16_t* d_k, const uint16_t* d_v,
    float* d_ctx, int N, int H, int D, float sm_scale,
    void* cuda_stream, bool& out_wrote_16, std::string& err) {
    out_wrote_16 = false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) {
        err = "vit_fa2_hd72: cudaSetDevice failed";
        return false;
    }
    const int out_kind = vit_fa2_out_f32_forced() ? kVitFa2OutF32 : vit_fa2_out_kind_from_mat(o_mat_kind);
    const bool use_out16 = (out_kind != kVitFa2OutF32);
    const bool use_fp8 =
        vit_fp8_fa2_hd72_active(device, kHD) &&
        vit_fp8_fa2_layer_eligible(layer_idx, n_layers, vit_fp8_fa2_protect_ends_level());

    if (use_fp8) {
        std::string fp8_err;
        if (vit_fp8_fa2_hd72_forward_f16(
                d_q, d_k, d_v, static_cast<void*>(d_ctx), out_kind,
                N, H, D, sm_scale, nullptr, 0, 0, cuda_stream, fp8_err)) {
            out_wrote_16 = use_out16;
            return true;
        }
        // Fail closed cleanly to exact FP16 FA2 if scratch couldn't grow during capture.
    }

    if (use_out16) {
        if (vit_fa2_hd72_forward_f16_out16(
                d_q, d_k, d_v, reinterpret_cast<uint16_t*>(d_ctx), out_kind,
                N, H, D, sm_scale, nullptr, 0, 0, cuda_stream, err)) {
            out_wrote_16 = true;
            return true;
        }
        return false;
    }
    return vit_fa2_hd72_forward_f16(
        d_q, d_k, d_v, d_ctx, N, H, D, sm_scale, nullptr, 0, 0, cuda_stream, err);
}

uint64_t vit_fp8_fa2_hd72_scratch_epoch(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return 0ull;
    std::lock_guard<std::mutex> lk(fp8_fa2_scratch_pool().mu);
    return fp8_fa2_scratch_pool().dev[device].scratch_epoch;
}

void vit_fp8_fa2_hd72_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    std::lock_guard<std::mutex> lk(fp8_fa2_scratch_pool().mu);
    auto& sc = fp8_fa2_scratch_pool().dev[device];
    const uint64_t next_epoch = sc.scratch_epoch + 1ull;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) {
        sc = Fp8Fa2DevScratch{};
        sc.scratch_epoch = next_epoch;
        return;
    }
    (void) cudaDeviceSynchronize();
    if (sc.d_q_fp8)      (void) cudaFree(sc.d_q_fp8);
    if (sc.d_k_fp8)      (void) cudaFree(sc.d_k_fp8);
    if (sc.d_vt_fp8)     (void) cudaFree(sc.d_vt_fp8);
    if (sc.d_s_q)        (void) cudaFree(sc.d_s_q);
    if (sc.d_s_k)        (void) cudaFree(sc.d_s_k);
    if (sc.d_s_v)        (void) cudaFree(sc.d_s_v);
    if (sc.d_mu_v)       (void) cudaFree(sc.d_mu_v);
    if (sc.d_part_stats) (void) cudaFree(sc.d_part_stats);
    sc = Fp8Fa2DevScratch{};
    sc.scratch_epoch = next_epoch;
    (void) cudaGetLastError();
}

}  // namespace strata::agx
