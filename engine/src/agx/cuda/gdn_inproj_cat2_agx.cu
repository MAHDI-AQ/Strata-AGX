// src/agx/cuda/gdn_inproj_cat2_agx.cu - 0-ULP CUDA GDN in-projection fusion
// (`STRATA_PF_GDN_QKVZ_CAT2=1` and `STRATA_PF_GDN_AB_CAT2=1`) for sm_86 and sm_89.
// Compiled without `-use_fast_math` (0 B ptxas reg-spills):
//   1. `try_gemm_w8a8_cat2_agx`: dual-output symmetric INT8 IMMA.16832 GEMM (`attn_qkv` + `attn_gate`)
//      with fused IEEE-754 rescale epilogue matching cuBLAS INT32 + rescale bitwise.
//   2. `try_gemm_bf16_ab_cat2_lt_agx`: GPU-verified 0-ULP cuBLASLt fusion for `m.ab` (fails closed).

#include "strata/agx/prefill_s28_agx.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cublasLt.h>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kMaxDevs = 64;

std::atomic<uint64_t> g_qkvz_w8a8_f32_hits{0};
std::atomic<uint64_t> g_qkvz_w8a8_bf16_hits{0};
std::atomic<uint64_t> g_qkvz_kgrp32_hits{0};
std::atomic<uint64_t> g_ab_cat2_strided_hits{0};
std::atomic<uint64_t> g_ab_cat2_wcat_hits{0};
std::atomic<uint64_t> g_w8a8_f32_fused_hits{0};
std::atomic<uint64_t> g_w8a8_pipelined_hits{0};
std::atomic<uint64_t> g_qsa_cat3_w8a8_hits{0};
std::atomic<uint64_t> g_qsa_cat3_kgrp32_hits{0};

// Opt-in CUTLASS-pipelined W8A8 IMMA.16832 mainloop (`STRATA_PREFILL_W8A8_PIPELINED`, default 0):
//   0: stock `i8_gemm_perrow_fused_agx_kernel` (unchanged)
//   1: `dense_gemm_w8a8_imma_pipelined_kernel` (double-buffered a_frag[2][4] + interleaved
//      cp.async.cg across ks=0 + hoisted epilogue ws[WN_TILES][2], 0-ULP)
//   2: mode 1 + isolated opt-in <64,128> tile on single-output GEMMs with grid_128 <= 256
int pf_w8a8_pipelined_mode() noexcept {
    const char* v = std::getenv("STRATA_PREFILL_W8A8_PIPELINED");
    if (!v || !v[0]) return 0;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 0);
    if (end != v) {
        if (n <= 0) return 0;
        return (n >= 2) ? 2 : 1;
    }
    return 1;
}

void pf_note_w8a8_pipelined_hit(int mode) noexcept {
    if (mode <= 0) return;
    if (g_w8a8_pipelined_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
        std::fprintf(stderr,
                     "[strata-agx] prefill: w8a8_pipelined active=1 "
                     "(mode=%d, kernel=dense_gemm_w8a8_imma_pipelined_kernel, 0 extra VRAM, 0-ULP)\n",
                     mode);
    }
}

struct Cat2BypassDiag {
    std::mutex mu;
    std::vector<std::string> seen;
    std::string last_reason;

    void note(const char* prefix, const char* reason) noexcept {
        if (!reason || reason[0] == '\0') return;
        std::lock_guard<std::mutex> lk(mu);
        last_reason = reason;
        for (const auto& s : seen) {
            if (s == reason) return;
        }
        seen.emplace_back(reason);
        std::fprintf(stderr, "[strata-agx] prefill: %s active=0 reason=%s\n", prefix, reason);
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        seen.clear();
        last_reason.clear();
    }

    const char* last() noexcept {
        thread_local std::string tl_last;
        try {
            std::lock_guard<std::mutex> lk(mu);
            tl_last = last_reason;
            return tl_last.c_str();
        } catch (...) {
            return "";
        }
    }
};

Cat2BypassDiag& qkvz_bypass_diag() noexcept {
    static Cat2BypassDiag d;
    return d;
}

Cat2BypassDiag& ab_bypass_diag() noexcept {
    static Cat2BypassDiag d;
    return d;
}

Cat2BypassDiag& w8a8_fused_bypass_diag() noexcept {
    static Cat2BypassDiag d;
    return d;
}

Cat2BypassDiag& qsa_cat3_bypass_diag() noexcept {
    static Cat2BypassDiag d;
    return d;
}

int cached_cat2_device_cc(int dev) noexcept {
    static std::atomic<int> cc_by_dev[kMaxDevs]{};
    if (dev < 0 || dev >= kMaxDevs) return -1;
    int cc = cc_by_dev[dev].load(std::memory_order_acquire);
    if (cc <= 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, minr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc = maj * 10 + minr;
            cc_by_dev[dev].store(cc, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
            cc = -1;
        }
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
    }
    return cc;
}

__device__ __forceinline__ uint32_t cat2_i8_swz_off(int row, int chunk16) {
    const int sw_chunk = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw_chunk << 4));
}

// =================================================================================================
// 1. Universal Single/Dual/Triple-Output Per-Row Symmetric INT8 IMMA.16832 GEMM
//    - Covers single-output (`N_OUTS=1`, universal W8A8 replacing cuBLAS+rescale), dual-output
//      (`N_OUTS=2`, GDN QKVZ-Cat2), and triple-output (`N_OUTS=3`, QSA QKV-Cat3).
//    - Reuses mainloop SMEM (`49,152 B` on 128x128, `36,864 B` on 64x128, `24,576 B` on 64x64)
//      for bank-conflict-free SMEM-staged coalesced `float4 STG.128` epilogue (`0` extra SMEM,
//      `2 CTAs/SM` on 128x128 via two `64 x 136 x 4 B = 34,816 B` half-passes with explicit
//      `__syncthreads()` before SMEM reuse and between half-passes).
//    - Alignment guard: checks `(N & 3) == 0 && (ldy & 3) == 0 && (((uintptr_t)Y & 15u) == 0u)`
//      and falls back cleanly to exact scalar FP32 stores when unaligned.
//    - Strict `0-ULP` left-associative `__fmul_rn(__fmul_rn(__int2float_rn(acc), ws), xs)`.
// =================================================================================================

template <int A_ITERS, int ROW_STRIDE, uint32_t STAGE_A_BYTES, int CI, int CP_END>
__device__ __forceinline__ void w8a8_issue_cp_range(
    uint32_t next_stage_a,
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W_cur,
    int64_t K,
    int m0,
    int n0_cur,
    int T32,
    int N_cur,
    int ld_row0,
    int ld_chunk,
    int next_gk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (CI < CP_END) {
        if constexpr (CI < A_ITERS) {
            const int r = ld_row0 + CI * ROW_STRIDE;
            const int gm = m0 + r;
            const bool ok = (gm < T32);
            const uint32_t dst = next_stage_a + cat2_i8_swz_off(r, ld_chunk);
            const int8_t* src = ok ? (X + static_cast<int64_t>(gm) * K + next_gk) : X;
            const int sb = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb) : "memory");
        } else {
            constexpr int BI = CI - A_ITERS;
            const int r = ld_row0 + BI * ROW_STRIDE;
            const int gn = n0_cur + r;
            const bool ok = (gn < N_cur);
            const uint32_t dst = next_stage_a + STAGE_A_BYTES + cat2_i8_swz_off(r, ld_chunk);
            const int8_t* src = ok ? (W_cur + static_cast<int64_t>(gn) * K + next_gk) : W_cur;
            const int sb = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb) : "memory");
        }
        if constexpr (CI + 1 < CP_END) {
            w8a8_issue_cp_range<A_ITERS, ROW_STRIDE, STAGE_A_BYTES, CI + 1, CP_END>(
                next_stage_a, X, W_cur, K, m0, n0_cur, T32, N_cur, ld_row0, ld_chunk, next_gk);
        }
    }
#else
    (void) next_stage_a; (void) X; (void) W_cur; (void) K; (void) m0; (void) n0_cur;
    (void) T32; (void) N_cur; (void) ld_row0; (void) ld_chunk; (void) next_gk;
#endif
}

template <int WM_TILES, int WN_TILES, int WN_PAIRS,
          int A_ITERS, int B_ITERS, int ROW_STRIDE, uint32_t STAGE_A_BYTES,
          int KS, int MI>
__device__ __forceinline__ void w8a8_pipelined_mi_loop(
    uint32_t stage_a,
    uint32_t next_stage_a,
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W_cur,
    int64_t K,
    int m0,
    int n0_cur,
    int T32,
    int N_cur,
    int warp_m0,
    int a_lane_row,
    int a_lane_c,
    int ld_row0,
    int ld_chunk,
    int next_gk,
    bool has_next,
    uint32_t (&a_frag)[2][4],
    const uint32_t (&b_frags)[WN_PAIRS][4],
    int32_t (&acc)[WM_TILES][WN_TILES][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int CUR_BUF = (KS * WM_TILES + MI) & 1;
    constexpr int NXT_BUF = (KS * WM_TILES + MI + 1) & 1;

    // (1) Double-buffer a_frag[2][4] (+4 GPRs, guarded by if constexpr (WM_TILES > 1))
    //     across mi=0..WM_TILES-1 and preload (ks=1, mi=0) during (ks=0, mi=WM_TILES-1).
    if constexpr (WM_TILES > 1 && MI + 1 < WM_TILES) {
        const int r_a = warp_m0 + (MI + 1) * 16 + a_lane_row;
        const uint32_t addr_a = stage_a + cat2_i8_swz_off(r_a, (KS << 1) | a_lane_c);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_frag[NXT_BUF][0]), "=r"(a_frag[NXT_BUF][1]),
                       "=r"(a_frag[NXT_BUF][2]), "=r"(a_frag[NXT_BUF][3])
                     : "r"(addr_a));
    } else if constexpr (KS == 0) {
        const int r_a = warp_m0 + a_lane_row;
        const uint32_t addr_a = stage_a + cat2_i8_swz_off(r_a, (1 << 1) | a_lane_c);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_frag[NXT_BUF][0]), "=r"(a_frag[NXT_BUF][1]),
                       "=r"(a_frag[NXT_BUF][2]), "=r"(a_frag[NXT_BUF][3])
                     : "r"(addr_a));
    }

    // (2) Interleave A_iter & B_iter cp.async.cg across ks=0 mi=0..WM_TILES-1 between
    //     the WN_PAIRS IMMA groups so MIO queue drains inside IMMA shadows.
    constexpr int kTotalCp = A_ITERS + B_ITERS;
    constexpr int CP_BEGIN = (KS == 0) ? ((MI * kTotalCp) / WM_TILES) : 0;
    constexpr int CP_END = (KS == 0) ? (((MI + 1) * kTotalCp) / WM_TILES) : 0;
    if constexpr (KS != 0 || CP_BEGIN >= CP_END) {
        (void) next_stage_a; (void) X; (void) W_cur; (void) K; (void) m0; (void) n0_cur;
        (void) T32; (void) N_cur; (void) ld_row0; (void) ld_chunk; (void) next_gk; (void) has_next;
    }

#pragma unroll
    for (int np = 0; np < WN_PAIRS; ++np) {
        const int ni0 = np * 2;
        const int ni1 = ni0 + 1;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[MI][ni0][0]), "+r"(acc[MI][ni0][1]),
              "+r"(acc[MI][ni0][2]), "+r"(acc[MI][ni0][3])
            : "r"(a_frag[CUR_BUF][0]), "r"(a_frag[CUR_BUF][1]),
              "r"(a_frag[CUR_BUF][2]), "r"(a_frag[CUR_BUF][3]),
              "r"(b_frags[np][0]), "r"(b_frags[np][1]));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[MI][ni1][0]), "+r"(acc[MI][ni1][1]),
              "+r"(acc[MI][ni1][2]), "+r"(acc[MI][ni1][3])
            : "r"(a_frag[CUR_BUF][0]), "r"(a_frag[CUR_BUF][1]),
              "r"(a_frag[CUR_BUF][2]), "r"(a_frag[CUR_BUF][3]),
              "r"(b_frags[np][2]), "r"(b_frags[np][3]));
        if constexpr (KS == 0 && CP_BEGIN < CP_END) {
            if (np == 0 && has_next) {
                w8a8_issue_cp_range<A_ITERS, ROW_STRIDE, STAGE_A_BYTES, CP_BEGIN, CP_END>(
                    next_stage_a, X, W_cur, K, m0, n0_cur, T32, N_cur,
                    ld_row0, ld_chunk, next_gk);
            }
        }
    }

    if constexpr (MI + 1 < WM_TILES) {
        w8a8_pipelined_mi_loop<WM_TILES, WN_TILES, WN_PAIRS,
                               A_ITERS, B_ITERS, ROW_STRIDE, STAGE_A_BYTES,
                               KS, MI + 1>(
            stage_a, next_stage_a, X, W_cur, K, m0, n0_cur, T32, N_cur,
            warp_m0, a_lane_row, a_lane_c, ld_row0, ld_chunk, next_gk, has_next,
            a_frag, b_frags, acc);
    }
#else
    (void) stage_a; (void) next_stage_a; (void) X; (void) W_cur; (void) K; (void) m0;
    (void) n0_cur; (void) T32; (void) N_cur; (void) warp_m0; (void) a_lane_row;
    (void) a_lane_c; (void) ld_row0; (void) ld_chunk; (void) next_gk; (void) has_next;
    (void) a_frag; (void) b_frags; (void) acc;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int N_OUTS, bool OUT_BF16,
          bool PIPELINED>
__device__ __forceinline__ void dense_gemm_w8a8_imma_body(
    uint8_t* smem_raw,
    const int8_t* __restrict__ X,
    const float* __restrict__ x_sc,
    const int8_t* __restrict__ W1, const float* __restrict__ w1_sc,
    const int8_t* __restrict__ W2, const float* __restrict__ w2_sc,
    const int8_t* __restrict__ W3, const float* __restrict__ w3_sc,
    void* __restrict__ Y1_raw, void* __restrict__ Y2_raw, void* __restrict__ Y3_raw,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
    int64_t ldy1, int64_t ldy2, int64_t ldy3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(STAGES == 3, "1-barrier pipeline requires STAGES == 3");
    static_assert(N_OUTS >= 1 && N_OUTS <= 3, "N_OUTS must be 1, 2, or 3");
    static_assert(!OUT_BF16 || N_OUTS == 2, "BF16 epilogue is instantiated only for N_OUTS == 2");
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;
    constexpr int PASS_M = (BM > 64) ? (BM / 2) : BM;
    constexpr int NUM_PASSES = BM / PASS_M;
    constexpr int EP_STRIDE = BN + 8;
    static_assert(WM_TILES >= 1 && WN_PAIRS >= 1 && A_ITERS >= 1 && B_ITERS >= 1,
                  "Invalid W8A8 IMMA tile geometry");
    static_assert(NUM_PASSES == 1 || (NUM_PASSES == 2 && WM == 2 && WARP_M == PASS_M),
                  "Two-half-pass SMEM epilogue maps WM=2 warp rows to PASS_M halves");
    static_assert(!OUT_BF16 || (static_cast<size_t>(BM) * static_cast<size_t>(EP_STRIDE) * 2u <=
                                static_cast<size_t>(STAGES) * static_cast<size_t>(STAGE_BYTES)),
                  "BF16 epilogue staging must fit inside mainloop SMEM");
    static_assert(OUT_BF16 || (static_cast<size_t>(PASS_M) * static_cast<size_t>(EP_STRIDE) * sizeof(float) <=
                               static_cast<size_t>(STAGES) * static_cast<size_t>(STAGE_BYTES)),
                  "FP32 STG.128 epilogue staging must fit inside mainloop SMEM");

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n1 = (N_OUTS == 1) ? static_cast<int>((N1 + BN - 1) / BN) : static_cast<int>(N1 / BN);
    const int grid_n2 = (N_OUTS == 2) ? static_cast<int>((N2 + BN - 1) / BN)
                                      : ((N_OUTS == 3) ? static_cast<int>(N2 / BN) : 0);
    const int grid_n3 = (N_OUTS == 3) ? static_cast<int>((N3 + BN - 1) / BN) : 0;
    const int grid_n = grid_n1 + grid_n2 + grid_n3;
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;

    const int8_t* W_cur = W1;
    int n0_cur = tile_n * BN;
    int N_cur = static_cast<int>(N1);
    if constexpr (N_OUTS == 2) {
        if (tile_n >= grid_n1) {
            W_cur = W2;
            n0_cur = (tile_n - grid_n1) * BN;
            N_cur = static_cast<int>(N2);
        }
    } else if constexpr (N_OUTS == 3) {
        if (tile_n >= grid_n1 + grid_n2) {
            W_cur = W3;
            n0_cur = (tile_n - grid_n1 - grid_n2) * BN;
            N_cur = static_cast<int>(N3);
        } else if (tile_n >= grid_n1) {
            W_cur = W2;
            n0_cur = (tile_n - grid_n1) * BN;
            N_cur = static_cast<int>(N2);
        }
    }
    const int T32 = static_cast<int>(T);
    const int K32 = static_cast<int>(K);

    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;

    int32_t acc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    const int kbt = K32 / BK;
    const int ld_row0 = tid >> 2;
    const int ld_chunk = tid & 3;
    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gm = m0 + r;
            const bool ok = (gm < T32);
            const uint32_t dst = stage_a + cat2_i8_swz_off(r, ld_chunk);
            const int8_t* src = ok ? (X + static_cast<int64_t>(gm) * K + gk) : X;
            const int sb = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gn = n0_cur + r;
            const bool ok = (gn < N_cur);
            const uint32_t dst = stage_b + cat2_i8_swz_off(r, ld_chunk);
            const int8_t* src = ok ? (W_cur + static_cast<int64_t>(gn) * K + gk) : W_cur;
            const int sb = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb) : "memory");
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < kbt) issue_stage(st, st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = (lane & 7) | ((lane & 16) >> 1);
    const int b_lane_c = (lane >> 3) & 1;

    if constexpr (!PIPELINED) {
#pragma unroll 1
        for (int kb = 0; kb < kbt; ++kb) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
            __syncthreads();

            const int cur_stage = kb % STAGES;
            const int next_kb = kb + (STAGES - 1);
            if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            const uint32_t stage_a = smem_base + static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
            const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b_frags[WN_PAIRS][4];
#pragma unroll
                for (int np = 0; np < WN_PAIRS; ++np) {
                    const int r_b = warp_n0 + np * 16 + b_lane_row;
                    const uint32_t addr_b = stage_b + cat2_i8_swz_off(r_b, (ks << 1) | b_lane_c);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b_frags[np][0]), "=r"(b_frags[np][1]),
                                   "=r"(b_frags[np][2]), "=r"(b_frags[np][3])
                                 : "r"(addr_b));
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    uint32_t a_frag[4];
                    const int r_a = warp_m0 + mi * 16 + a_lane_row;
                    const uint32_t addr_a = stage_a + cat2_i8_swz_off(r_a, (ks << 1) | a_lane_c);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_frag[0]), "=r"(a_frag[1]),
                                   "=r"(a_frag[2]), "=r"(a_frag[3])
                                 : "r"(addr_a));
#pragma unroll
                    for (int np = 0; np < WN_PAIRS; ++np) {
                        const int ni0 = np * 2;
                        const int ni1 = ni0 + 1;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(acc[mi][ni0][0]), "+r"(acc[mi][ni0][1]),
                              "+r"(acc[mi][ni0][2]), "+r"(acc[mi][ni0][3])
                            : "r"(a_frag[0]), "r"(a_frag[1]),
                              "r"(a_frag[2]), "r"(a_frag[3]),
                              "r"(b_frags[np][0]), "r"(b_frags[np][1]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(acc[mi][ni1][0]), "+r"(acc[mi][ni1][1]),
                              "+r"(acc[mi][ni1][2]), "+r"(acc[mi][ni1][3])
                            : "r"(a_frag[0]), "r"(a_frag[1]),
                              "r"(a_frag[2]), "r"(a_frag[3]),
                              "r"(b_frags[np][2]), "r"(b_frags[np][3]));
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int kb = 0; kb < kbt; ++kb) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
            __syncthreads();

            const int cur_stage = kb % STAGES;
            const int next_kb = kb + (STAGES - 1);
            const bool has_next = (next_kb < kbt);
            const uint32_t stage_a = smem_base + static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
            const uint32_t stage_b = stage_a + STAGE_A_BYTES;
            const uint32_t next_stage_a =
                smem_base + static_cast<uint32_t>(next_kb % STAGES) * STAGE_BYTES;
            const int next_gk = next_kb * BK + (ld_chunk << 4);

            uint32_t a_frag[2][4];
            uint32_t b_frags[WN_PAIRS][4];

            // Preload (ks=0, mi=0) A fragment before ks=0 B fragments.
            {
                const int r_a = warp_m0 + a_lane_row;
                const uint32_t addr_a = stage_a + cat2_i8_swz_off(r_a, a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frag[0][0]), "=r"(a_frag[0][1]),
                               "=r"(a_frag[0][2]), "=r"(a_frag[0][3])
                             : "r"(addr_a));
            }

            // ks = 0: load B fragments, run double-buffered IMMA + interleaved cp.async.cg.
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + cat2_i8_swz_off(r_b, b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frags[np][0]), "=r"(b_frags[np][1]),
                               "=r"(b_frags[np][2]), "=r"(b_frags[np][3])
                             : "r"(addr_b));
            }
            w8a8_pipelined_mi_loop<WM_TILES, WN_TILES, WN_PAIRS,
                                   A_ITERS, B_ITERS, ROW_STRIDE, STAGE_A_BYTES,
                                   0, 0>(
                stage_a, next_stage_a, X, W_cur, K, m0, n0_cur, T32, N_cur,
                warp_m0, a_lane_row, a_lane_c, ld_row0, ld_chunk, next_gk, has_next,
                a_frag, b_frags, acc);

            // UNCONDITIONAL commit_group once per kb after ks=0 mi=WM_TILES-1 (even when
            // next_kb >= kbt) to preserve exact STAGES=3 FIFO depth for K={64,128}.
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            // ks = 1: a_frag[WM_TILES & 1] already holds preloaded (ks=1, mi=0).
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + cat2_i8_swz_off(r_b, (1 << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frags[np][0]), "=r"(b_frags[np][1]),
                               "=r"(b_frags[np][2]), "=r"(b_frags[np][3])
                             : "r"(addr_b));
            }
            w8a8_pipelined_mi_loop<WM_TILES, WN_TILES, WN_PAIRS,
                                   A_ITERS, B_ITERS, ROW_STRIDE, STAGE_A_BYTES,
                                   1, 0>(
                stage_a, next_stage_a, X, W_cur, K, m0, n0_cur, T32, N_cur,
                warp_m0, a_lane_row, a_lane_c, ld_row0, ld_chunk, next_gk, has_next,
                a_frag, b_frags, acc);
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    // Recompute tile coordinates after the K-loop so nvcc does not keep epilogue regs live across K.
    int ep_tid = static_cast<int>(threadIdx.x);
    asm("" : "+r"(ep_tid));
    int ep_lin = static_cast<int>(blockIdx.x);
    asm("" : "+r"(ep_lin));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm0 = (ep_warp / WN) * WARP_M;
    const int ep_wn0 = (ep_warp % WN) * WARP_N;
    const int ep_g = ep_lane >> 2;
    const int ep_t = ep_lane & 3;
    const int ep_gm = static_cast<int>((T + BM - 1) / BM);
    const int ep_gn1 = (N_OUTS == 1) ? static_cast<int>((N1 + BN - 1) / BN) : static_cast<int>(N1 / BN);
    const int ep_gn2 = (N_OUTS == 2) ? static_cast<int>((N2 + BN - 1) / BN)
                                     : ((N_OUTS == 3) ? static_cast<int>(N2 / BN) : 0);
    const int ep_gn3 = (N_OUTS == 3) ? static_cast<int>((N3 + BN - 1) / BN) : 0;
    const int ep_gn = ep_gn1 + ep_gn2 + ep_gn3;
    const int ep_gt = kGroupM * ep_gn;
    const int ep_gid = ep_lin / ep_gt;
    const int ep_fm = ep_gid * kGroupM;
    const int ep_rm = ep_gm - ep_fm;
    const int ep_gms = ep_rm < kGroupM ? ep_rm : kGroupM;
    const int ep_rem = ep_lin - ep_gid * ep_gt;
    const int ep_tn = ep_rem / ep_gms;
    const int ep_m0 = (ep_fm + (ep_rem - ep_tn * ep_gms)) * BM;

    const int ep_T = static_cast<int>(T);
    int ep_n0 = ep_tn * BN;
    int ep_N = static_cast<int>(N1);
    int ep_ldy = static_cast<int>(ldy1);
    const float* ep_wsc = w1_sc;
    void* ep_Y_raw = Y1_raw;
    if constexpr (N_OUTS == 2) {
        if (ep_tn >= ep_gn1) {
            ep_n0 = (ep_tn - ep_gn1) * BN;
            ep_N = static_cast<int>(N2);
            ep_ldy = static_cast<int>(ldy2);
            ep_wsc = w2_sc;
            ep_Y_raw = Y2_raw;
        }
    } else if constexpr (N_OUTS == 3) {
        if (ep_tn >= ep_gn1 + ep_gn2) {
            ep_n0 = (ep_tn - ep_gn1 - ep_gn2) * BN;
            ep_N = static_cast<int>(N3);
            ep_ldy = static_cast<int>(ldy3);
            ep_wsc = w3_sc;
            ep_Y_raw = Y3_raw;
        } else if (ep_tn >= ep_gn1) {
            ep_n0 = (ep_tn - ep_gn1) * BN;
            ep_N = static_cast<int>(N2);
            ep_ldy = static_cast<int>(ldy2);
            ep_wsc = w2_sc;
            ep_Y_raw = Y2_raw;
        }
    }

    if constexpr (!OUT_BF16) {
        float* const ep_Y = static_cast<float*>(ep_Y_raw);
        // CTA-uniform 16B alignment check: SMEM-staged coalesced float4 STG.128 when aligned,
        // exact scalar FP32 fallback when N, ldy, or Y pointer is unaligned.
        const bool stg128_ok = ((ep_N & 3) == 0) && ((ep_ldy & 3) == 0) &&
                               ((reinterpret_cast<uintptr_t>(ep_Y) & 15u) == 0u);
        if (stg128_ok) {
            __syncthreads();  // Drain all mainloop SMEM reads before reusing smem_raw for FP32 staging.
            float* const s_f32 = reinterpret_cast<float*>(smem_raw);
#pragma unroll
            for (int hp = 0; hp < NUM_PASSES; ++hp) {
                if (hp > 0) {
                    __syncthreads();  // Complete prior half-pass LDS.128 reads before next half-pass writes.
                }
                const int pass_m0 = hp * PASS_M;
                const bool warp_active = (NUM_PASSES == 1) || ((ep_warp / WN) == hp);
                if (warp_active) {
                    const int lr_warp0 = (NUM_PASSES == 1) ? ep_wm0 : 0;
                    if constexpr (PIPELINED) {
                        // (3) Hoist ws[WN_TILES][2] strictly inside epilogue behind asm barriers,
                        //     keeping exact __fmul_rn(__fmul_rn(i2f(acc), ws), xs) 0-ULP order.
                        float ws[WN_TILES][2];
#pragma unroll
                        for (int ni = 0; ni < WN_TILES; ++ni) {
                            const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                            const int gc = ep_n0 + lc;
                            ws[ni][0] = (gc < ep_N) ? __ldg(&ep_wsc[gc]) : 0.0f;
                            ws[ni][1] = (gc + 1 < ep_N) ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
                        }
#pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            const int lr0 = lr_warp0 + mi * 16 + ep_g;
                            const int lr1 = lr0 + 8;
                            const int r0 = ep_m0 + pass_m0 + lr0;
                            const int r1 = r0 + 8;
                            const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                            const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                            for (int ni = 0; ni < WN_TILES; ++ni) {
                                const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                                const float f0 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws[ni][0]), xs0);
                                const float f1 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws[ni][1]), xs0);
                                const float f2 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws[ni][0]), xs1);
                                const float f3 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws[ni][1]), xs1);
                                *reinterpret_cast<float2*>(&s_f32[lr0 * EP_STRIDE + lc]) = make_float2(f0, f1);
                                *reinterpret_cast<float2*>(&s_f32[lr1 * EP_STRIDE + lc]) = make_float2(f2, f3);
                            }
                        }
                    } else {
#pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            const int lr0 = lr_warp0 + mi * 16 + ep_g;
                            const int lr1 = lr0 + 8;
                            const int r0 = ep_m0 + pass_m0 + lr0;
                            const int r1 = r0 + 8;
                            const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                            const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                            for (int ni = 0; ni < WN_TILES; ++ni) {
                                const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                                const int gc = ep_n0 + lc;
                                const float ws0 = (gc < ep_N) ? __ldg(&ep_wsc[gc]) : 0.0f;
                                const float ws1 = (gc + 1 < ep_N) ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
                                const float f0 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws0), xs0);
                                const float f1 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws1), xs0);
                                const float f2 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws0), xs1);
                                const float f3 = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws1), xs1);
                                *reinterpret_cast<float2*>(&s_f32[lr0 * EP_STRIDE + lc]) = make_float2(f0, f1);
                                *reinterpret_cast<float2*>(&s_f32[lr1 * EP_STRIDE + lc]) = make_float2(f2, f3);
                            }
                        }
                    }
                }
                __syncthreads();  // Publish s_f32 half-pass before coalesced float4 STG.128 drain.

                constexpr int kVecCols = BN / 4;
                constexpr int kTotalVecs = PASS_M * kVecCols;
#pragma unroll 1
                for (int idx = ep_tid; idx < kTotalVecs; idx += NT) {
                    const int lr = idx / kVecCols;
                    const int lc = (idx - lr * kVecCols) << 2;
                    const int gm = ep_m0 + pass_m0 + lr;
                    const int gn = ep_n0 + lc;
                    if (gm < ep_T && gn < ep_N) {
                        const float4 v = *reinterpret_cast<const float4*>(&s_f32[lr * EP_STRIDE + lc]);
                        *reinterpret_cast<float4*>(ep_Y + static_cast<int64_t>(gm) * ep_ldy + gn) = v;
                    }
                }
            }
        } else {
            if constexpr (PIPELINED) {
                float ws[WN_TILES][2];
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int gc = ep_n0 + ep_wn0 + ni * 8 + ep_t * 2;
                    ws[ni][0] = (gc < ep_N) ? __ldg(&ep_wsc[gc]) : 0.0f;
                    ws[ni][1] = (gc + 1 < ep_N) ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g;
                    const int r1 = r0 + 8;
                    const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                    const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        const int gc = ep_n0 + ep_wn0 + ni * 8 + ep_t * 2;
                        const bool c0_ok = (gc < ep_N);
                        const bool c1_ok = (gc + 1 < ep_N);
                        if (c0_ok || c1_ok) {
                            if (r0 < ep_T) {
                                float* row0 = ep_Y + static_cast<int64_t>(r0) * ep_ldy + gc;
                                if (c0_ok) row0[0] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws[ni][0]), xs0);
                                if (c1_ok) row0[1] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws[ni][1]), xs0);
                            }
                            if (r1 < ep_T) {
                                float* row1 = ep_Y + static_cast<int64_t>(r1) * ep_ldy + gc;
                                if (c0_ok) row1[0] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws[ni][0]), xs1);
                                if (c1_ok) row1[1] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws[ni][1]), xs1);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g;
                    const int r1 = r0 + 8;
                    const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                    const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        const int gc = ep_n0 + ep_wn0 + ni * 8 + ep_t * 2;
                        const bool c0_ok = (gc < ep_N);
                        const bool c1_ok = (gc + 1 < ep_N);
                        if (c0_ok || c1_ok) {
                            const float ws0 = c0_ok ? __ldg(&ep_wsc[gc]) : 0.0f;
                            const float ws1 = c1_ok ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
                            if (r0 < ep_T) {
                                float* row0 = ep_Y + static_cast<int64_t>(r0) * ep_ldy + gc;
                                if (c0_ok) row0[0] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws0), xs0);
                                if (c1_ok) row0[1] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws1), xs0);
                            }
                            if (r1 < ep_T) {
                                float* row1 = ep_Y + static_cast<int64_t>(r1) * ep_ldy + gc;
                                if (c0_ok) row1[0] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws0), xs1);
                                if (c1_ok) row1[1] = __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws1), xs1);
                            }
                        }
                    }
                }
            }
        }
    } else {
        __syncthreads();  // Finish all mainloop SMEM reads before reusing smem_raw for BF16 staging.
        uint16_t* const s_out = reinterpret_cast<uint16_t*>(smem_raw);
        uint16_t* const ep_Y = static_cast<uint16_t*>(ep_Y_raw);
        if constexpr (PIPELINED) {
            float ws[WN_TILES][2];
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                const int gc = ep_n0 + lc;
                ws[ni][0] = (gc < ep_N) ? __ldg(&ep_wsc[gc]) : 0.0f;
                ws[ni][1] = (gc + 1 < ep_N) ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
            }
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int lr0 = ep_wm0 + mi * 16 + ep_g;
                const int lr1 = lr0 + 8;
                const int r0 = ep_m0 + lr0;
                const int r1 = r0 + 8;
                const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws[ni][0]), xs0),
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws[ni][1]), xs0));
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws[ni][0]), xs1),
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws[ni][1]), xs1));
                    *reinterpret_cast<uint32_t*>(&s_out[lr0 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b0);
                    *reinterpret_cast<uint32_t*>(&s_out[lr1 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b1);
                }
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int lr0 = ep_wm0 + mi * 16 + ep_g;
                const int lr1 = lr0 + 8;
                const int r0 = ep_m0 + lr0;
                const int r1 = r0 + 8;
                const float xs0 = (r0 < ep_T) ? __ldg(&x_sc[r0]) : 0.0f;
                const float xs1 = (r1 < ep_T) ? __ldg(&x_sc[r1]) : 0.0f;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int lc = ep_wn0 + ni * 8 + ep_t * 2;
                    const int gc = ep_n0 + lc;
                    const float ws0 = (gc < ep_N) ? __ldg(&ep_wsc[gc]) : 0.0f;
                    const float ws1 = (gc + 1 < ep_N) ? __ldg(&ep_wsc[gc + 1]) : 0.0f;
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][0]), ws0), xs0),
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][1]), ws1), xs0));
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][2]), ws0), xs1),
                        __fmul_rn(__fmul_rn(__int2float_rn(acc[mi][ni][3]), ws1), xs1));
                    *reinterpret_cast<uint32_t*>(&s_out[lr0 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b0);
                    *reinterpret_cast<uint32_t*>(&s_out[lr1 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b1);
                }
            }
        }
        __syncthreads();

        constexpr int kVecCols = BN / 8;
        constexpr int kTotalVecs = BM * kVecCols;
#pragma unroll
        for (int idx = ep_tid; idx < kTotalVecs; idx += NT) {
            const int lr = idx / kVecCols;
            const int lc = (idx - lr * kVecCols) << 3;
            const int gm = ep_m0 + lr;
            const int gn = ep_n0 + lc;
            if (gm < ep_T && gn < ep_N) {
                *reinterpret_cast<uint4*>(ep_Y + static_cast<int64_t>(gm) * ep_ldy + gn) =
                    *reinterpret_cast<const uint4*>(&s_out[lr * EP_STRIDE + lc]);
            }
        }
    }
#else
    (void) smem_raw;
    (void) X; (void) x_sc; (void) W1; (void) w1_sc; (void) W2; (void) w2_sc; (void) W3; (void) w3_sc;
    (void) Y1_raw; (void) Y2_raw; (void) Y3_raw; (void) T; (void) N1; (void) N2; (void) N3; (void) K;
    (void) ldy1; (void) ldy2; (void) ldy3;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int N_OUTS, bool OUT_BF16>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_perrow_fused_agx_kernel(
    const int8_t* __restrict__ X,
    const float* __restrict__ x_sc,
    const int8_t* __restrict__ W1, const float* __restrict__ w1_sc,
    const int8_t* __restrict__ W2, const float* __restrict__ w2_sc,
    const int8_t* __restrict__ W3, const float* __restrict__ w3_sc,
    void* __restrict__ Y1_raw, void* __restrict__ Y2_raw, void* __restrict__ Y3_raw,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
    int64_t ldy1, int64_t ldy2, int64_t ldy3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t smem_raw[];
    dense_gemm_w8a8_imma_body<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16, false>(
        smem_raw, X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
        Y1_raw, Y2_raw, Y3_raw, T, N1, N2, N3, K, ldy1, ldy2, ldy3);
#else
    (void) X; (void) x_sc; (void) W1; (void) w1_sc; (void) W2; (void) w2_sc; (void) W3; (void) w3_sc;
    (void) Y1_raw; (void) Y2_raw; (void) Y3_raw; (void) T; (void) N1; (void) N2; (void) N3; (void) K;
    (void) ldy1; (void) ldy2; (void) ldy3;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int N_OUTS, bool OUT_BF16>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
dense_gemm_w8a8_imma_pipelined_kernel(
    const int8_t* __restrict__ X,
    const float* __restrict__ x_sc,
    const int8_t* __restrict__ W1, const float* __restrict__ w1_sc,
    const int8_t* __restrict__ W2, const float* __restrict__ w2_sc,
    const int8_t* __restrict__ W3, const float* __restrict__ w3_sc,
    void* __restrict__ Y1_raw, void* __restrict__ Y2_raw, void* __restrict__ Y3_raw,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
    int64_t ldy1, int64_t ldy2, int64_t ldy3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t smem_raw[];
    dense_gemm_w8a8_imma_body<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16, true>(
        smem_raw, X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
        Y1_raw, Y2_raw, Y3_raw, T, N1, N2, N3, K, ldy1, ldy2, ldy3);
#else
    (void) X; (void) x_sc; (void) W1; (void) w1_sc; (void) W2; (void) w2_sc; (void) W3; (void) w3_sc;
    (void) Y1_raw; (void) Y2_raw; (void) Y3_raw; (void) T; (void) N1; (void) N2; (void) N3; (void) K;
    (void) ldy1; (void) ldy2; (void) ldy3;
#endif
}

bool cat2_stream_is_capturing(cudaStream_t cs) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // Fail closed on capture query error.
    }
    return st != cudaStreamCaptureStatusNone;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int N_OUTS, bool OUT_BF16,
          bool PIPELINED>
bool launch_perrow_fused_tile_impl(
    const int8_t* X, const float* x_sc,
    const int8_t* W1, const float* w1_sc,
    const int8_t* W2, const float* w2_sc,
    const int8_t* W3, const float* w3_sc,
    void* Y1, void* Y2, void* Y3,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
    int64_t ldy1, int64_t ldy2, int64_t ldy3, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) * static_cast<size_t>(BM + BN) * 64u;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || smem > 49152u) {
        static std::atomic<uint64_t> carve_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (cat2_stream_is_capturing(s)) {
                    if constexpr (smem > 49152u) return false;
                } else {
                    const void* fn_ptr = nullptr;
                    if constexpr (PIPELINED) {
                        fn_ptr = reinterpret_cast<const void*>(
                            &dense_gemm_w8a8_imma_pipelined_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16>);
                    } else {
                        fn_ptr = reinterpret_cast<const void*>(
                            &i8_gemm_perrow_fused_agx_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16>);
                    }
                    bool attr_ok = true;
                    if constexpr (smem > 49152u) {
                        if (cudaFuncSetAttribute(fn_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(smem)) != cudaSuccess) {
                            attr_ok = false;
                        }
                    }
                    if (attr_ok &&
                        cudaFuncSetAttribute(fn_ptr, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        attr_ok = false;
                    }
                    if (!attr_ok) (void) cudaGetLastError();
                    if (attr_ok) {
                        carve_mask.fetch_or(bit, std::memory_order_release);
                    } else if constexpr (smem > 49152u) {
                        return false;
                    }
                }
            }
        } else if constexpr (smem > 49152u) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n1 = (N_OUTS == 1) ? ((N1 + BN - 1) / BN) : (N1 / BN);
    const int64_t grid_n2 = (N_OUTS == 2) ? ((N2 + BN - 1) / BN)
                                          : ((N_OUTS == 3) ? (N2 / BN) : 0);
    const int64_t grid_n3 = (N_OUTS == 3) ? ((N3 + BN - 1) / BN) : 0;
    const unsigned grid = static_cast<unsigned>(grid_m * (grid_n1 + grid_n2 + grid_n3));
    if constexpr (PIPELINED) {
        dense_gemm_w8a8_imma_pipelined_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16>
            <<<grid, WM * WN * 32, smem, s>>>(
                X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
                Y1, Y2, Y3, T, N1, N2, N3, K, ldy1, ldy2, ldy3);
    } else {
        i8_gemm_perrow_fused_agx_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16>
            <<<grid, WM * WN * 32, smem, s>>>(
                X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
                Y1, Y2, Y3, T, N1, N2, N3, K, ldy1, ldy2, ldy3);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int N_OUTS, bool OUT_BF16>
bool launch_perrow_fused_tile(
    const int8_t* X, const float* x_sc,
    const int8_t* W1, const float* w1_sc,
    const int8_t* W2, const float* w2_sc,
    const int8_t* W3, const float* w3_sc,
    void* Y1, void* Y2, void* Y3,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
    int64_t ldy1, int64_t ldy2, int64_t ldy3, cudaStream_t s,
    bool pipelined = false) {
    if (pipelined) {
        return launch_perrow_fused_tile_impl<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16, true>(
            X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
            Y1, Y2, Y3, T, N1, N2, N3, K, ldy1, ldy2, ldy3, s);
    }
    return launch_perrow_fused_tile_impl<BM, BN, WM, WN, STAGES, MIN_CTA, N_OUTS, OUT_BF16, false>(
        X, x_sc, W1, w1_sc, W2, w2_sc, W3, w3_sc,
        Y1, Y2, Y3, T, N1, N2, N3, K, ldy1, ldy2, ldy3, s);
}

// =================================================================================================
// 2. Zero-Extra-VRAM GPU-Verified Strict 0-ULP cuBLASLt `ab_cat2` (`ssm_alpha + ssm_beta -> m.ab`)
//    Mode 1 (preferred): 0-copy strided-batch (`batchCount=2`, `strideB=0`, 1 launch).
//    Mode 2 (fallback):  `W_cat = [W1; W2]` packed into existing `scratch_` (`M=N1+N2`, `batchCount=1`).
//    Both modes accept ONLY algorithms verified `0` u32 diffs (`memcmp==0`) against caller `2x Gemm::bf16`
//    on the live GPU, failing closed (`false`) otherwise so `KL == 0.0` is guaranteed on sm_86 & sm_89.
// =================================================================================================

#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

constexpr size_t kMaxAbCat2Plans = 64u;
constexpr int64_t kMaxStridedElems = int64_t(1) << 30;  // 2 GiB element span guard for strided-batch

constexpr size_t cat2_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

// 16B-coalesced weight packer: concatenates `W1[N1, K]` and `W2[N2, K]` into `W_cat[N1+N2, K]` in `scratch_`.
__global__ void __launch_bounds__(256)
cat2_bf16_pack_w_kernel(const uint4* __restrict__ w1,
                        const uint4* __restrict__ w2,
                        uint4* __restrict__ w_cat,
                        size_t n1_u4,
                        size_t tot_u4) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < tot_u4; i += stride) {
        w_cat[i] = (i < n1_u4) ? w1[i] : w2[i - n1_u4];
    }
}

// Bitwise FP32 comparator + nonzero counter over `[0..T-1] x [0..n_tot-1]` with row stride `ldy`.
__global__ void __launch_bounds__(256)
cat2_u32_diff_nz_kernel(const float* __restrict__ ref,
                        const float* __restrict__ got,
                        int64_t T,
                        int64_t n_tot,
                        int64_t ldy,
                        uint32_t* __restrict__ stats) {
    const int64_t total = T * n_tot;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t diffs = 0u;
    uint32_t nz = 0u;
    for (int64_t idx = gid; idx < total; idx += stride) {
        const int64_t r = idx / n_tot;
        const int64_t c = idx - r * n_tot;
        const int64_t off = r * ldy + c;
        const uint32_t ra = __float_as_uint(ref[off]);
        const uint32_t rb = __float_as_uint(got[off]);
        if (ra != rb) ++diffs;
        if ((ra & 0x7fffffffu) != 0u) ++nz;
    }
    if (diffs != 0u) atomicAdd(&stats[0], diffs);
    if (nz != 0u) atomicAdd(&stats[1], nz);
}

enum class AbCat2Mode : int {
    kNone = 0,
    kStridedB2 = 1,
    kWcatM = 2,
};

struct AbCat2PlanKey {
    int dev = 0;
    int64_t T = 0;
    int64_t N1 = 0;
    int64_t N2 = 0;
    int64_t K = 0;
    int64_t ldy = 0;
    size_t ws_bytes = 0;
    bool neg_stride = false;

    bool operator==(const AbCat2PlanKey& o) const noexcept {
        return dev == o.dev && T == o.T && N1 == o.N1 && N2 == o.N2 &&
               K == o.K && ldy == o.ldy && ws_bytes == o.ws_bytes &&
               neg_stride == o.neg_stride;
    }
};

struct AbCat2PlanEntry {
    AbCat2PlanKey key{};
    AbCat2Mode mode = AbCat2Mode::kNone;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;

    void destroy() noexcept {
        if (layC) { cublasLtMatrixLayoutDestroy(layC); layC = nullptr; }
        if (layB) { cublasLtMatrixLayoutDestroy(layB); layB = nullptr; }
        if (layA) { cublasLtMatrixLayoutDestroy(layA); layA = nullptr; }
        if (desc) { cublasLtMatmulDescDestroy(desc); desc = nullptr; }
        mode = AbCat2Mode::kNone;
    }
};

struct PfGdnAbCat2LtState {
    cublasLtHandle_t lt = nullptr;
    int dev = -1;
    std::vector<AbCat2PlanEntry> cache;

    ~PfGdnAbCat2LtState() {
        for (auto& e : cache) e.destroy();
        cache.clear();
        if (lt != nullptr) {
            (void) cublasLtDestroy(lt);
            lt = nullptr;
        }
    }

    bool ensure_handle(int cur_dev) noexcept {
        if (lt != nullptr && dev == cur_dev) return true;
        if (lt != nullptr) {
            for (auto& e : cache) e.destroy();
            cache.clear();
            (void) cublasLtDestroy(lt);
            lt = nullptr;
        }
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            lt = nullptr;
            return false;
        }
        dev = cur_dev;
        return true;
    }

    AbCat2PlanEntry* find(const AbCat2PlanKey& key) noexcept {
        for (auto& e : cache) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }
};

bool ab_cat2_stream_capturing(cudaStream_t cs) noexcept {
    return cat2_stream_is_capturing(cs);
}

bool create_bf16_f32_desc(cublasLtMatmulDesc_t& desc) noexcept {
    desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        desc = nullptr;
        return false;
    }
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(desc);
        desc = nullptr;
        return false;
    }
    return true;
}

bool ab_algo_check(cublasLtHandle_t lt,
                   cublasLtMatmulDesc_t desc,
                   cublasLtMatrixLayout_t layA,
                   cublasLtMatrixLayout_t layB,
                   cublasLtMatrixLayout_t layC,
                   size_t ws_bytes,
                   const cublasLtMatmulAlgo_t& algo) noexcept {
    cublasLtMatmulHeuristicResult_t chk{};
    const cublasStatus_t st = cublasLtMatmulAlgoCheck(lt, desc, layA, layB, layC, layC, &algo, &chk);
    return st == CUBLAS_STATUS_SUCCESS && chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
}

int ab_pick_red_scheme(const cublasLtMatmulAlgo_t& a, int ref_sk, int ref_red) noexcept {
    if (ref_sk <= 1) return 0;
    uint32_t red_mask = 0u;
    size_t rmsz = 0u;
    (void) cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK,
                                             &red_mask, sizeof(red_mask), &rmsz);
    if (ref_red != CUBLASLT_REDUCTION_SCHEME_INPLACE && (red_mask & static_cast<uint32_t>(ref_red))) {
        return ref_red;
    }
    if (red_mask & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (red_mask & CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE) return CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
    if (red_mask & static_cast<uint32_t>(ref_red)) return ref_red;
    return -1;
}

bool launch_pack_w_cat2(const uint16_t* w1, const uint16_t* w2, uint16_t* w_cat,
                        int64_t N1, int64_t N2, int64_t K, cudaStream_t cs) noexcept {
    const size_t n1_u4 = static_cast<size_t>(N1) * static_cast<size_t>(K) / 8u;
    const size_t tot_u4 = static_cast<size_t>(N1 + N2) * static_cast<size_t>(K) / 8u;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((tot_u4 + 255u) / 256u, 512u));
    cat2_bf16_pack_w_kernel<<<blocks, 256, 0, cs>>>(
        reinterpret_cast<const uint4*>(w1),
        reinterpret_cast<const uint4*>(w2),
        reinterpret_cast<uint4*>(w_cat),
        n1_u4, tot_u4);
    return cudaGetLastError() == cudaSuccess;
}

bool exec_ab_cat2_plan(cublasLtHandle_t lt,
                       AbCat2PlanEntry& entry,
                       void* ws, size_t ws_bytes,
                       uint16_t* scratch, size_t scratch_bytes,
                       cudaStream_t cs,
                       const uint16_t* x_bf16,
                       const uint16_t* w1_bf16,
                       const uint16_t* w2_bf16,
                       float* y_ab) noexcept {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (entry.mode == AbCat2Mode::kStridedB2) {
        const intptr_t diff_bytes =
            reinterpret_cast<intptr_t>(w2_bf16) - reinterpret_cast<intptr_t>(w1_bf16);
        if ((diff_bytes & 15) != 0) return false;
        const int64_t delta = static_cast<int64_t>(diff_bytes / 2);
        const bool neg = (delta < 0);
        if (neg != entry.key.neg_stride) return false;
        const int64_t strideA = neg ? -delta : delta;
        if (strideA > kMaxStridedElems) return false;
        const uint16_t* const a0 = neg ? w2_bf16 : w1_bf16;
        float* const c0 = neg ? (y_ab + entry.key.N1) : y_ab;
        if (cublasLtMatrixLayoutSetAttribute(
                entry.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &strideA, sizeof(strideA)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        return cublasLtMatmul(
            lt, entry.desc, &alpha,
            a0, entry.layA, x_bf16, entry.layB,
            &beta, c0, entry.layC, c0, entry.layC,
            &entry.algo, ws, ws_bytes, cs) == CUBLAS_STATUS_SUCCESS;
    }
    if (entry.mode == AbCat2Mode::kWcatM) {
        const size_t w_cat_bytes =
            cat2_align256(static_cast<size_t>(entry.key.N1 + entry.key.N2) *
                          static_cast<size_t>(entry.key.K) * sizeof(uint16_t));
        if (scratch == nullptr || scratch_bytes < w_cat_bytes) return false;
        if (!launch_pack_w_cat2(w1_bf16, w2_bf16, scratch, entry.key.N1, entry.key.N2, entry.key.K, cs)) {
            return false;
        }
        return cublasLtMatmul(
            lt, entry.desc, &alpha,
            scratch, entry.layA, x_bf16, entry.layB,
            &beta, y_ab, entry.layC, y_ab, entry.layC,
            &entry.algo, ws, ws_bytes, cs) == CUBLAS_STATUS_SUCCESS;
    }
    return false;
}

// One-time GPU 0-ULP verification + selection of fastest exact cuBLASLt plan (Mode 1 strided-batch vs Mode 2 W_cat).
// Uses ONLY caller's existing `scratch_` (`W_cat` + `dY_ref` + `d_stats`) and `y_ab`, leaving `ws` (`ws_bytes`)
// 100% untouched so `run_base_ref` (`2x Gemm::bf16`) and `cublasLtMatmul` see identical workspace budgets.
bool build_ab_cat2_plan(cublasLtHandle_t lt,
                        const AbCat2PlanKey& key,
                        void* ws, size_t ws_bytes,
                        uint16_t* scratch, size_t scratch_bytes,
                        cudaStream_t cs,
                        const uint16_t* x_bf16,
                        const uint16_t* w1_bf16,
                        const uint16_t* w2_bf16,
                        float* y_ab,
                        PfGdnAbBaseRefFn run_base_ref,
                        void* base_ref_ctx,
                        AbCat2PlanEntry& out_entry,
                        bool& allow_cache) noexcept {
    allow_cache = true;
    out_entry.destroy();
    out_entry.key = key;

    const int64_t n_tot = key.N1 + key.N2;
    const size_t w_cat_bytes = cat2_align256(static_cast<size_t>(n_tot) * static_cast<size_t>(key.K) * sizeof(uint16_t));
    const size_t y_ref_bytes = cat2_align256(static_cast<size_t>(key.T) * static_cast<size_t>(key.ldy) * sizeof(float));
    const size_t probe_need = w_cat_bytes + y_ref_bytes + 256u;
    if (scratch == nullptr || scratch_bytes < probe_need || run_base_ref == nullptr) {
        ab_bypass_diag().note("GDN ab_cat2", "scratch_too_small_for_0ulp_probe");
        allow_cache = false;
        return false;
    }

    uint8_t* const scr_u8 = reinterpret_cast<uint8_t*>(scratch);
    uint16_t* const d_wcat = scratch;
    float* const dY_ref = reinterpret_cast<float*>(scr_u8 + w_cat_bytes);
    uint32_t* const d_stats = reinterpret_cast<uint32_t*>(scr_u8 + w_cat_bytes + y_ref_bytes);

    // 1. Run exact caller BASE (`2x Gemm::bf16`) into `dY_ref` and verify non-zero signal before trusting 0-ULP probes.
    run_base_ref(base_ref_ctx, x_bf16, w1_bf16, w2_bf16, dY_ref);
    uint32_t h_stats[2] = {0u, 0u};
    const int64_t total_elems = key.T * n_tot;
    const unsigned cmp_blocks = static_cast<unsigned>(std::min<int64_t>((total_elems + 255) / 256, 256));
    if (cudaMemsetAsync(d_stats, 0, sizeof(h_stats), cs) != cudaSuccess) {
        allow_cache = false;
        return false;
    }
    cat2_u32_diff_nz_kernel<<<cmp_blocks, 256, 0, cs>>>(dY_ref, dY_ref, key.T, n_tot, key.ldy, d_stats);
    if (cudaMemcpyAsync(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        allow_cache = false;
        return false;
    }
    if (h_stats[1] == 0u) {
        // All-zero input: defer 0-ULP probing until non-zero activations arrive.
        allow_cache = false;
        return false;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    if (!create_bf16_f32_desc(desc)) {
        ab_bypass_diag().note("GDN ab_cat2", "lt_desc_create_failed");
        return false;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(desc);
        ab_bypass_diag().note("GDN ab_cat2", "lt_pref_create_failed");
        return false;
    }
    (void) cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    // 2. Query single-batch heuristic `(M=N1, N=T, K=K, ldc=ldy)` to capture BASE's split-K & reduction scheme.
    cublasLtMatmulHeuristicResult_t heur_ref[8];
    int n_ref = 0;
    int ref_sk = 1;
    int ref_red = 0;
    {
        cublasLtMatrixLayout_t lA1 = nullptr, lB1 = nullptr, lC1 = nullptr;
        if (cublasLtMatrixLayoutCreate(&lA1, CUDA_R_16BF, key.K, key.N1, key.K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lB1, CUDA_R_16BF, key.K, key.T, key.K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lC1, CUDA_R_32F, key.N1, key.T, key.ldy) == CUBLAS_STATUS_SUCCESS) {
            if (cublasLtMatmulAlgoGetHeuristic(lt, desc, lA1, lB1, lC1, lC1, pref, 8, heur_ref, &n_ref) == CUBLAS_STATUS_SUCCESS &&
                n_ref > 0) {
                size_t sz = 0u;
                (void) cublasLtMatmulAlgoConfigGetAttribute(
                    &heur_ref[0].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk), &sz);
                (void) cublasLtMatmulAlgoConfigGetAttribute(
                    &heur_ref[0].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &ref_red, sizeof(ref_red), &sz);
            }
        }
        if (lC1) cublasLtMatrixLayoutDestroy(lC1);
        if (lB1) cublasLtMatrixLayoutDestroy(lB1);
        if (lA1) cublasLtMatrixLayoutDestroy(lA1);
    }

    cudaEvent_t ea = nullptr, eb = nullptr;
    const bool ev_ok = (cudaEventCreate(&ea) == cudaSuccess && cudaEventCreate(&eb) == cudaSuccess);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    auto verify_y_0ulp = [&]() -> bool {
        if (cudaMemsetAsync(d_stats, 0, sizeof(h_stats), cs) != cudaSuccess) return false;
        cat2_u32_diff_nz_kernel<<<cmp_blocks, 256, 0, cs>>>(dY_ref, y_ab, key.T, n_tot, key.ldy, d_stats);
        uint32_t st_out[2] = {1u, 0u};
        if (cudaMemcpyAsync(st_out, d_stats, sizeof(st_out), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return st_out[0] == 0u;
    };

    // 3. Mode 1 search: 0-copy strided-batch (`batchCount=2`, `strideB=0`, 1 kernel launch).
    bool found_b2 = false;
    float best_b2_ms = 1e9f;
    cublasLtMatmulAlgo_t best_b2_algo{};
    cublasLtMatrixLayout_t layA_b2 = nullptr, layB_b2 = nullptr, layC_b2 = nullptr;
    {
        const intptr_t diff_bytes =
            reinterpret_cast<intptr_t>(w2_bf16) - reinterpret_cast<intptr_t>(w1_bf16);
        const int64_t delta = static_cast<int64_t>(diff_bytes / 2);
        const int64_t strideA = (delta < 0) ? -delta : delta;
        const int64_t strideB = 0;
        const int64_t strideC = key.neg_stride ? -key.N1 : key.N1;
        const int32_t bcnt = 2;
        if (key.N1 == key.N2 && (diff_bytes & 15) == 0 && strideA <= kMaxStridedElems &&
            cublasLtMatrixLayoutCreate(&layA_b2, CUDA_R_16BF, key.K, key.N1, key.K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&layB_b2, CUDA_R_16BF, key.K, key.T, key.K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&layC_b2, CUDA_R_32F, key.N1, key.T, key.ldy) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layA_b2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layB_b2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layC_b2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layA_b2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layB_b2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(layC_b2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof(strideC)) == CUBLAS_STATUS_SUCCESS) {
            const uint16_t* const a0 = key.neg_stride ? w2_bf16 : w1_bf16;
            float* const c0 = key.neg_stride ? (y_ab + key.N1) : y_ab;
            std::vector<cublasLtMatmulAlgo_t> tried;
            tried.reserve(32);

            auto try_b2 = [&](const cublasLtMatmulAlgo_t& cand) {
                int32_t sb_sup = 0;
                size_t sbsz = 0u;
                (void) cublasLtMatmulAlgoCapGetAttribute(
                    &cand, CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT, &sb_sup, sizeof(sb_sup), &sbsz);
                if (sb_sup == 0) return;
                if (!ab_algo_check(lt, desc, layA_b2, layB_b2, layC_b2, ws_bytes, cand)) return;
                for (const auto& prev : tried) {
                    if (std::memcmp(&prev, &cand, sizeof(cand)) == 0) return;
                }
                tried.push_back(cand);
                if (cublasLtMatmul(lt, desc, &alpha, a0, layA_b2, x_bf16, layB_b2, &beta,
                                   c0, layC_b2, c0, layC_b2, &cand, ws, ws_bytes, cs) != CUBLAS_STATUS_SUCCESS) {
                    return;
                }
                if (!verify_y_0ulp()) return;
                float ms = 1e6f;
                if (ev_ok && cudaEventRecord(ea, cs) == cudaSuccess) {
                    bool ok_t = true;
                    for (int it = 0; it < 2; ++it) {
                        if (cublasLtMatmul(lt, desc, &alpha, a0, layA_b2, x_bf16, layB_b2, &beta,
                                           c0, layC_b2, c0, layC_b2, &cand, ws, ws_bytes, cs) != CUBLAS_STATUS_SUCCESS) {
                            ok_t = false;
                            break;
                        }
                    }
                    if (ok_t && cudaEventRecord(eb, cs) == cudaSuccess && cudaEventSynchronize(eb) == cudaSuccess) {
                        (void) cudaEventElapsedTime(&ms, ea, eb);
                    }
                }
                if (!found_b2 || ms < best_b2_ms) {
                    found_b2 = true;
                    best_b2_ms = ms;
                    best_b2_algo = cand;
                }
            };

            for (int i = 0; i < n_ref; ++i) try_b2(heur_ref[i].algo);

            cublasLtMatmulHeuristicResult_t heur_b2[16];
            int n_b2 = 0;
            if (cublasLtMatmulAlgoGetHeuristic(
                    lt, desc, layA_b2, layB_b2, layC_b2, layC_b2, pref, 16, heur_b2, &n_b2) == CUBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < n_b2; ++i) {
                    try_b2(heur_b2[i].algo);
                    if (ref_sk > 1) {
                        cublasLtMatmulAlgo_t c = heur_b2[i].algo;
                        const int r = ab_pick_red_scheme(c, ref_sk, ref_red);
                        if (r >= 0) {
                            (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                            (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &r, sizeof(r));
                            try_b2(c);
                        }
                    }
                }
            }
        }
    }

    // 4. Mode 2 search: `M = N1 + N2`, `batchCount = 1`, `W_cat = [W1; W2]` in existing `scratch_`.
    bool found_wcat = false;
    float best_wcat_ms = 1e9f;
    cublasLtMatmulAlgo_t best_wcat_algo{};
    cublasLtMatrixLayout_t layA_cat = nullptr, layB_cat = nullptr, layC_cat = nullptr;
    if (cublasLtMatrixLayoutCreate(&layA_cat, CUDA_R_16BF, key.K, n_tot, key.K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB_cat, CUDA_R_16BF, key.K, key.T, key.K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC_cat, CUDA_R_32F, n_tot, key.T, key.ldy) == CUBLAS_STATUS_SUCCESS &&
        launch_pack_w_cat2(w1_bf16, w2_bf16, d_wcat, key.N1, key.N2, key.K, cs)) {
        std::vector<cublasLtMatmulAlgo_t> tried;
        tried.reserve(48);

        auto try_wcat = [&](const cublasLtMatmulAlgo_t& cand) -> float {
            if (!ab_algo_check(lt, desc, layA_cat, layB_cat, layC_cat, ws_bytes, cand)) return 1e9f;
            for (const auto& prev : tried) {
                if (std::memcmp(&prev, &cand, sizeof(cand)) == 0) return 1e9f;
            }
            tried.push_back(cand);
            if (cublasLtMatmul(lt, desc, &alpha, d_wcat, layA_cat, x_bf16, layB_cat, &beta,
                               y_ab, layC_cat, y_ab, layC_cat, &cand, ws, ws_bytes, cs) != CUBLAS_STATUS_SUCCESS) {
                return 1e9f;
            }
            if (!verify_y_0ulp()) return 1e9f;
            float ms = 1e6f;
            if (ev_ok && cudaEventRecord(ea, cs) == cudaSuccess) {
                bool ok_t = true;
                for (int it = 0; it < 2; ++it) {
                    if (!launch_pack_w_cat2(w1_bf16, w2_bf16, d_wcat, key.N1, key.N2, key.K, cs) ||
                        cublasLtMatmul(lt, desc, &alpha, d_wcat, layA_cat, x_bf16, layB_cat, &beta,
                                       y_ab, layC_cat, y_ab, layC_cat, &cand, ws, ws_bytes, cs) != CUBLAS_STATUS_SUCCESS) {
                        ok_t = false;
                        break;
                    }
                }
                if (ok_t && cudaEventRecord(eb, cs) == cudaSuccess && cudaEventSynchronize(eb) == cudaSuccess) {
                    (void) cudaEventElapsedTime(&ms, ea, eb);
                }
            }
            if (!found_wcat || ms < best_wcat_ms) {
                found_wcat = true;
                best_wcat_ms = ms;
                best_wcat_algo = cand;
            }
            return ms;
        };

        // Phase 1: single-batch BASE heuristics + concatenated-M heuristics (with BASE ref_sk adaptation).
        for (int i = 0; i < n_ref; ++i) (void) try_wcat(heur_ref[i].algo);

        cublasLtMatmulHeuristicResult_t heur_c[16];
        int n_c = 0;
        if (cublasLtMatmulAlgoGetHeuristic(
                lt, desc, layA_cat, layB_cat, layC_cat, layC_cat, pref, 16, heur_c, &n_c) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < n_c; ++i) {
                (void) try_wcat(heur_c[i].algo);
                if (ref_sk > 1) {
                    cublasLtMatmulAlgo_t c = heur_c[i].algo;
                    const int r = ab_pick_red_scheme(c, ref_sk, ref_red);
                    if (r >= 0) {
                        (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                        (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &r, sizeof(r));
                        (void) try_wcat(c);
                    }
                }
            }
        }

        // Phase 2 (only if neither Mode 1 nor Mode 2 Phase 1 found a 0-ULP hit): bounded 1-tile-per-ID probe.
        if (!found_b2 && !found_wcat) {
            int algo_ids[64];
            int n_ids = 0;
            if (cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                         CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
                                         64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
                for (int ii = 0; ii < n_ids; ++ii) {
                    cublasLtMatmulAlgo_t base{};
                    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                               CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
                                               algo_ids[ii], &base) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    int red = 0;
                    if (ref_sk > 1) {
                        int32_t sk_sup = 0;
                        size_t ssz = 0u;
                        (void) cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sk_sup, sizeof(sk_sup), &ssz);
                        if (sk_sup == 0) continue;
                        red = ab_pick_red_scheme(base, ref_sk, ref_red);
                        if (red < 0) continue;
                    }
                    uint32_t tiles[64];
                    size_t tsz = 0u;
                    (void) cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &tsz);
                    const int nt = (tsz > 0u) ? static_cast<int>(tsz / sizeof(uint32_t)) : 1;
                    uint32_t stages[32];
                    size_t stsz = 0u;
                    (void) cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &stsz);
                    const int ns = (stsz > 0u) ? static_cast<int>(stsz / sizeof(uint32_t)) : 1;

                    bool id_tested = false;
                    bool id_matched = false;
                    for (int ti = 0; ti < nt && !id_tested; ++ti) {
                        for (int si = 0; si < ns && !id_tested; ++si) {
                            cublasLtMatmulAlgo_t c = base;
                            int tid = static_cast<int>(tiles[ti]);
                            int sid = static_cast<int>(stages[si]);
                            if (tsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid));
                            if (stsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid));
                            if (ref_sk > 1) {
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                            }
                            if (!ab_algo_check(lt, desc, layA_cat, layB_cat, layC_cat, ws_bytes, c)) continue;
                            id_tested = true;
                            id_matched = (try_wcat(c) < 1e8f);
                        }
                    }
                    if (!id_matched) continue;

                    // Sweep first valid stage per tile on this confirmed 0-ULP ID.
                    for (int ti = 0; ti < nt; ++ti) {
                        for (int si = 0; si < ns; ++si) {
                            cublasLtMatmulAlgo_t c = base;
                            int tid = static_cast<int>(tiles[ti]);
                            int sid = static_cast<int>(stages[si]);
                            if (tsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid));
                            if (stsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid));
                            if (ref_sk > 1) {
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                            }
                            if (!ab_algo_check(lt, desc, layA_cat, layB_cat, layC_cat, ws_bytes, c)) continue;
                            (void) try_wcat(c);
                            break;
                        }
                    }
                }
            }
        }
    }

    if (ea) (void) cudaEventDestroy(ea);
    if (eb) (void) cudaEventDestroy(eb);
    cublasLtMatmulPreferenceDestroy(pref);

    if (found_b2 && (!found_wcat || best_b2_ms <= best_wcat_ms)) {
        if (layC_cat) cublasLtMatrixLayoutDestroy(layC_cat);
        if (layB_cat) cublasLtMatrixLayoutDestroy(layB_cat);
        if (layA_cat) cublasLtMatrixLayoutDestroy(layA_cat);
        out_entry.mode = AbCat2Mode::kStridedB2;
        out_entry.algo = best_b2_algo;
        out_entry.desc = desc;
        out_entry.layA = layA_b2;
        out_entry.layB = layB_b2;
        out_entry.layC = layC_b2;
        return true;
    }
    if (found_wcat) {
        if (layC_b2) cublasLtMatrixLayoutDestroy(layC_b2);
        if (layB_b2) cublasLtMatrixLayoutDestroy(layB_b2);
        if (layA_b2) cublasLtMatrixLayoutDestroy(layA_b2);
        out_entry.mode = AbCat2Mode::kWcatM;
        out_entry.algo = best_wcat_algo;
        out_entry.desc = desc;
        out_entry.layA = layA_cat;
        out_entry.layB = layB_cat;
        out_entry.layC = layC_cat;
        return true;
    }

    if (layC_b2) cublasLtMatrixLayoutDestroy(layC_b2);
    if (layB_b2) cublasLtMatrixLayoutDestroy(layB_b2);
    if (layA_b2) cublasLtMatrixLayoutDestroy(layA_b2);
    if (layC_cat) cublasLtMatrixLayoutDestroy(layC_cat);
    if (layB_cat) cublasLtMatrixLayoutDestroy(layB_cat);
    if (layA_cat) cublasLtMatrixLayoutDestroy(layA_cat);
    cublasLtMatmulDescDestroy(desc);
    ab_bypass_diag().note("GDN ab_cat2", "no_0ulp_lt_plan");
    return false;
}

#endif  // STRATA_AGX_CUBLASLT && !__HIPCC__ && !STRATA_USE_HIP

}  // namespace

PfGdnCat2Stats pf_gdn_cat2_stats_agx() noexcept {
    PfGdnCat2Stats st{};
    st.qkvz_w8a8_f32_hits = g_qkvz_w8a8_f32_hits.load(std::memory_order_relaxed);
    st.qkvz_w8a8_bf16_hits = g_qkvz_w8a8_bf16_hits.load(std::memory_order_relaxed);
    st.qkvz_kgrp32_hits = g_qkvz_kgrp32_hits.load(std::memory_order_relaxed);
    st.ab_cat2_strided_hits = g_ab_cat2_strided_hits.load(std::memory_order_relaxed);
    st.ab_cat2_wcat_hits = g_ab_cat2_wcat_hits.load(std::memory_order_relaxed);
    st.ab_cat2_hits = st.ab_cat2_strided_hits + st.ab_cat2_wcat_hits;
    return st;
}

void pf_gdn_cat2_reset_stats_agx() noexcept {
    g_qkvz_w8a8_f32_hits.store(0, std::memory_order_relaxed);
    g_qkvz_w8a8_bf16_hits.store(0, std::memory_order_relaxed);
    g_qkvz_kgrp32_hits.store(0, std::memory_order_relaxed);
    g_ab_cat2_strided_hits.store(0, std::memory_order_relaxed);
    g_ab_cat2_wcat_hits.store(0, std::memory_order_relaxed);
}

void pf_gdn_cat2_note_kgrp32_hit_agx() noexcept {
    const uint64_t prev = g_qkvz_kgrp32_hits.fetch_add(1, std::memory_order_relaxed);
    if (prev == 0) {
        std::fprintf(stderr, "strata-agx prefill: GDN qkvz_cat2 active=1 (backend=w8i8_kgrp32, 0 extra VRAM, 0-ULP)\n");
    }
}

void pf_gdn_qkvz_cat2_note_bypass_agx(const char* reason) noexcept {
    qkvz_bypass_diag().note("GDN qkvz_cat2", reason);
}

void pf_gdn_ab_cat2_note_bypass_agx(const char* reason) noexcept {
    ab_bypass_diag().note("GDN ab_cat2", reason);
}

void pf_gdn_cat2_reset_diagnostics_agx() noexcept {
    qkvz_bypass_diag().reset();
    ab_bypass_diag().reset();
}

const char* pf_gdn_qkvz_cat2_last_bypass_reason_agx() noexcept {
    return qkvz_bypass_diag().last();
}

const char* pf_gdn_ab_cat2_last_bypass_reason_agx() noexcept {
    return ab_bypass_diag().last();
}

PfFusedW8A8Stats pf_fused_w8a8_stats_agx() noexcept {
    PfFusedW8A8Stats st{};
    st.w8a8_f32_fused_hits = g_w8a8_f32_fused_hits.load(std::memory_order_relaxed);
    st.qsa_cat3_w8a8_hits = g_qsa_cat3_w8a8_hits.load(std::memory_order_relaxed);
    st.qsa_cat3_kgrp32_hits = g_qsa_cat3_kgrp32_hits.load(std::memory_order_relaxed);
    return st;
}

void pf_fused_w8a8_reset_stats_agx() noexcept {
    g_w8a8_f32_fused_hits.store(0, std::memory_order_relaxed);
    g_qsa_cat3_w8a8_hits.store(0, std::memory_order_relaxed);
    g_qsa_cat3_kgrp32_hits.store(0, std::memory_order_relaxed);
}

void pf_qsa_cat3_note_kgrp32_hit_agx() noexcept {
    const uint64_t prev = g_qsa_cat3_kgrp32_hits.fetch_add(1, std::memory_order_relaxed);
    if (prev == 0) {
        std::fprintf(stderr, "[strata-agx] prefill: QSA qkv_cat3 active=1 (backend=w8i8_kgrp32, T>=128, 0 extra VRAM, 0-ULP)\n");
    }
}

void pf_w8a8_fused_note_bypass_agx(const char* reason) noexcept {
    w8a8_fused_bypass_diag().note("w8a8_fused", reason);
}

void pf_qsa_qkv_cat3_note_bypass_agx(const char* reason) noexcept {
    qsa_cat3_bypass_diag().note("QSA qkv_cat3", reason);
}

void pf_fused_w8a8_reset_diagnostics_agx() noexcept {
    w8a8_fused_bypass_diag().reset();
    qsa_cat3_bypass_diag().reset();
}

const char* pf_w8a8_fused_last_bypass_reason_agx() noexcept {
    return w8a8_fused_bypass_diag().last();
}

const char* pf_qsa_qkv_cat3_last_bypass_reason_agx() noexcept {
    return qsa_cat3_bypass_diag().last();
}

bool try_gemm_w8a8_f32_fused_agx(const int8_t* x_i8, const float* x_sc,
                                 const int8_t* w_i8, const float* w_sc,
                                 float* y_out, int64_t T, int64_t N, int64_t K,
                                 int64_t ldy, void* stream) noexcept {
    if (!x_i8 || !x_sc || !w_i8 || !w_sc || !y_out) {
        pf_w8a8_fused_note_bypass_agx("null_ptrs");
        return false;
    }
    if (T < 128) {
        pf_w8a8_fused_note_bypass_agx("T_lt_128");
        return false;
    }
    if (N <= 0 || K <= 0 || (K & 63) != 0) {
        pf_w8a8_fused_note_bypass_agx("invalid_dims");
        return false;
    }
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX) {
        pf_w8a8_fused_note_bypass_agx("dims_gt_int_max");
        return false;
    }
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;
    if (eff_ldy < N || eff_ldy > INT_MAX) {
        pf_w8a8_fused_note_bypass_agx("invalid_ldy");
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w_i8)) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_out) & 3u) != 0u) {
        pf_w8a8_fused_note_bypass_agx("unaligned_ptrs");
        return false;
    }

    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs);
    const int cc = got_dev ? cached_cat2_device_cc(dev) : 80;
    if (cc < 80) {
        pf_w8a8_fused_note_bypass_agx("arch_lt_sm80");
        return false;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int pipe_mode = pf_w8a8_pipelined_mode();
    const bool pipelined = (pipe_mode > 0);
    const int64_t grid_128 = ((T + 127) / 128) * ((N + 127) / 128);
    const bool prefer_64x128 = (pipe_mode >= 2) && (grid_128 <= 256);
    bool ok = false;
    if (cc >= 89 && N > 512 && grid_128 >= 128 && !prefer_64x128) {
        ok = launch_perrow_fused_tile<128, 128, 2, 4, 3, 2, 1, false>(
            x_i8, x_sc, w_i8, w_sc, nullptr, nullptr, nullptr, nullptr,
            y_out, nullptr, nullptr, T, N, 0, 0, K, eff_ldy, 0, 0, s, pipelined);
    } else if (N <= 512) {
        ok = launch_perrow_fused_tile<64, 64, 2, 2, 3, 4, 1, false>(
            x_i8, x_sc, w_i8, w_sc, nullptr, nullptr, nullptr, nullptr,
            y_out, nullptr, nullptr, T, N, 0, 0, K, eff_ldy, 0, 0, s, pipelined);
    } else {
        ok = launch_perrow_fused_tile<64, 128, 2, 4, 3, 2, 1, false>(
            x_i8, x_sc, w_i8, w_sc, nullptr, nullptr, nullptr, nullptr,
            y_out, nullptr, nullptr, T, N, 0, 0, K, eff_ldy, 0, 0, s, pipelined);
    }
    if (ok) {
        if (g_w8a8_f32_fused_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[strata-agx] prefill: w8a8_fused active=1 (backend=imma16832_stg128, T>=128, 0 extra VRAM, 0-ULP)\n");
        }
        pf_note_w8a8_pipelined_hit(pipe_mode);
    }
    return ok;
}

bool try_gemm_w8a8_cat2_agx(const int8_t* x_i8, const float* x_sc,
                            const int8_t* w1_i8, const float* w1_sc,
                            const int8_t* w2_i8, const float* w2_sc,
                            void* y1_out, void* y2_out,
                            int64_t T, int64_t N1, int64_t N2, int64_t K,
                            bool out_bf16, void* stream) noexcept {
    if (!x_i8 || !x_sc || !w1_i8 || !w1_sc || !w2_i8 || !w2_sc || !y1_out || !y2_out) return false;
    if (T < 128) {
        pf_gdn_qkvz_cat2_note_bypass_agx("T_lt_128");
        return false;
    }
    if (N1 <= 0 || N2 <= 0 || K <= 0 || (N1 & 63) != 0 || (K & 63) != 0) return false;
    if (out_bf16 && (N2 & 7) != 0) return false;
    const uintptr_t align_mask = out_bf16 ? uintptr_t(15u) : uintptr_t(3u);
    if (((reinterpret_cast<uintptr_t>(y1_out) | reinterpret_cast<uintptr_t>(y2_out)) & align_mask) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w1_i8) |
          reinterpret_cast<uintptr_t>(w2_i8)) & 15u) != 0u) return false;

    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs);
    const int cc = got_dev ? cached_cat2_device_cc(dev) : 80;
    if (cc < 80) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int pipe_mode = pf_w8a8_pipelined_mode();
    const bool pipelined = (pipe_mode > 0);
    bool ok = false;
    if (cc >= 89 && N1 >= 128 && (N1 & 127) == 0 && N2 >= 128) {
        ok = out_bf16
            ? launch_perrow_fused_tile<128, 128, 2, 4, 3, 2, 2, true>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined)
            : launch_perrow_fused_tile<128, 128, 2, 4, 3, 2, 2, false>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined);
    } else if (N1 >= 128 && (N1 & 127) == 0 && N2 >= 128) {
        ok = out_bf16
            ? launch_perrow_fused_tile<64, 128, 2, 4, 3, 2, 2, true>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined)
            : launch_perrow_fused_tile<64, 128, 2, 4, 3, 2, 2, false>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined);
    } else {
        ok = out_bf16
            ? launch_perrow_fused_tile<64, 64, 2, 2, 3, 4, 2, true>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined)
            : launch_perrow_fused_tile<64, 64, 2, 2, 3, 4, 2, false>(
                  x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, nullptr, nullptr,
                  y1_out, y2_out, nullptr, T, N1, N2, 0, K, N1, N2, 0, s, pipelined);
    }
    if (ok) {
        if (out_bf16) {
            if (g_qkvz_w8a8_bf16_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr, "[strata-agx] prefill: GDN qkvz_cat2 active=1 (backend=w8a8_bf16, T>=128, 0 extra VRAM, 0-ULP)\n");
            }
        } else {
            if (g_qkvz_w8a8_f32_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr, "[strata-agx] prefill: GDN qkvz_cat2 active=1 (backend=w8a8_f32_stg128, T>=128, 0 extra VRAM, 0-ULP)\n");
            }
        }
        pf_note_w8a8_pipelined_hit(pipe_mode);
    }
    return ok;
}

bool try_gemm_w8a8_cat3_agx(const int8_t* x_i8, const float* x_sc,
                            const int8_t* w1_i8, const float* w1_sc,
                            const int8_t* w2_i8, const float* w2_sc,
                            const int8_t* w3_i8, const float* w3_sc,
                            float* y1_out, float* y2_out, float* y3_out,
                            int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
                            int64_t ldy1, int64_t ldy2, int64_t ldy3, void* stream) noexcept {
    if (!x_i8 || !x_sc || !w1_i8 || !w1_sc || !w2_i8 || !w2_sc || !w3_i8 || !w3_sc ||
        !y1_out || !y2_out || !y3_out) {
        pf_qsa_qkv_cat3_note_bypass_agx("null_ptrs");
        return false;
    }
    if (T < 128) {
        pf_qsa_qkv_cat3_note_bypass_agx("T_lt_128");
        return false;
    }
    if (N1 <= 0 || N2 <= 0 || N3 <= 0 || K <= 0 ||
        (N1 & 63) != 0 || (N2 & 63) != 0 || (K & 63) != 0) {
        pf_qsa_qkv_cat3_note_bypass_agx("invalid_dims");
        return false;
    }
    if (T > INT_MAX || N1 > INT_MAX || N2 > INT_MAX || N3 > INT_MAX || K > INT_MAX) {
        pf_qsa_qkv_cat3_note_bypass_agx("dims_gt_int_max");
        return false;
    }
    const int64_t eff_ldy1 = (ldy1 > 0) ? ldy1 : N1;
    const int64_t eff_ldy2 = (ldy2 > 0) ? ldy2 : N2;
    const int64_t eff_ldy3 = (ldy3 > 0) ? ldy3 : N3;
    if (eff_ldy1 < N1 || eff_ldy2 < N2 || eff_ldy3 < N3 ||
        eff_ldy1 > INT_MAX || eff_ldy2 > INT_MAX || eff_ldy3 > INT_MAX) {
        pf_qsa_qkv_cat3_note_bypass_agx("invalid_ldy");
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w1_i8) |
          reinterpret_cast<uintptr_t>(w2_i8) | reinterpret_cast<uintptr_t>(w3_i8)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(y1_out) | reinterpret_cast<uintptr_t>(y2_out) |
          reinterpret_cast<uintptr_t>(y3_out)) & 3u) != 0u) {
        pf_qsa_qkv_cat3_note_bypass_agx("unaligned_ptrs");
        return false;
    }

    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs);
    const int cc = got_dev ? cached_cat2_device_cc(dev) : 80;
    if (cc < 80) {
        pf_qsa_qkv_cat3_note_bypass_agx("arch_lt_sm80");
        return false;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int pipe_mode = pf_w8a8_pipelined_mode();
    const bool pipelined = (pipe_mode > 0);
    const bool bn128_ok = ((N1 & 127) == 0) && ((N2 & 127) == 0);
    bool ok = false;
    if (cc >= 89 && bn128_ok) {
        ok = launch_perrow_fused_tile<128, 128, 2, 4, 3, 2, 3, false>(
            x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, w3_i8, w3_sc,
            y1_out, y2_out, y3_out, T, N1, N2, N3, K, eff_ldy1, eff_ldy2, eff_ldy3, s, pipelined);
    } else if (bn128_ok) {
        ok = launch_perrow_fused_tile<64, 128, 2, 4, 3, 2, 3, false>(
            x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, w3_i8, w3_sc,
            y1_out, y2_out, y3_out, T, N1, N2, N3, K, eff_ldy1, eff_ldy2, eff_ldy3, s, pipelined);
    } else {
        ok = launch_perrow_fused_tile<64, 64, 2, 2, 3, 4, 3, false>(
            x_i8, x_sc, w1_i8, w1_sc, w2_i8, w2_sc, w3_i8, w3_sc,
            y1_out, y2_out, y3_out, T, N1, N2, N3, K, eff_ldy1, eff_ldy2, eff_ldy3, s, pipelined);
    }
    if (ok) {
        if (g_qsa_cat3_w8a8_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[strata-agx] prefill: QSA qkv_cat3 active=1 (backend=w8a8_f32_stg128, T>=128, 0 extra VRAM, 0-ULP)\n");
        }
        pf_note_w8a8_pipelined_hit(pipe_mode);
    }
    return ok;
}

void destroy_pf_gdn_ab_cat2_lt_state_agx(void*& state) noexcept {
#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (state != nullptr) {
        delete static_cast<PfGdnAbCat2LtState*>(state);
        state = nullptr;
    }
#else
    state = nullptr;
#endif
}

bool try_gemm_bf16_ab_cat2_lt_agx(void*& lt_state,
                                  void* workspace, size_t ws_bytes,
                                  uint16_t* scratch, size_t scratch_bytes,
                                  void* stream,
                                  const uint16_t* x_bf16,
                                  const uint16_t* w1_bf16,
                                  const uint16_t* w2_bf16,
                                  float* y_ab,
                                  int64_t T, int64_t N1, int64_t N2, int64_t K,
                                  int64_t ldy,
                                  PfGdnAbBaseRefFn run_base_ref,
                                  void* base_ref_ctx) noexcept {
#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!x_bf16 || !w1_bf16 || !w2_bf16 || !y_ab) {
        ab_bypass_diag().note("GDN ab_cat2", "null_ptrs");
        return false;
    }
    if (T <= 0 || N1 <= 0 || N2 <= 0 || K <= 0 || (N1 & 7) != 0 || (N2 & 7) != 0 || (K & 63) != 0) {
        ab_bypass_diag().note("GDN ab_cat2", "invalid_dims");
        return false;
    }
    const int64_t eff_ldy = (ldy > 0) ? ldy : (N1 + N2);
    if (eff_ldy < N1 + N2 || (eff_ldy & 1) != 0) {
        ab_bypass_diag().note("GDN ab_cat2", "invalid_ldy");
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(w1_bf16) |
          reinterpret_cast<uintptr_t>(w2_bf16)) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_ab) & 7u) != 0u) {
        ab_bypass_diag().note("GDN ab_cat2", "unaligned_ptrs");
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        ab_bypass_diag().note("GDN ab_cat2", "cuda_get_device_failed");
        return false;
    }
    if (cached_cat2_device_cc(dev) < 80) {
        ab_bypass_diag().note("GDN ab_cat2", "arch_lt_sm80");
        return false;
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* st = static_cast<PfGdnAbCat2LtState*>(lt_state);
    if (st == nullptr) {
        if (ab_cat2_stream_capturing(cs)) {
            ab_bypass_diag().note("GDN ab_cat2", "capturing_without_cached_plan");
            return false;
        }
        st = new PfGdnAbCat2LtState();
        lt_state = st;
    }
    if (!st->ensure_handle(dev)) {
        ab_bypass_diag().note("GDN ab_cat2", "lt_handle_create_failed");
        return false;
    }

    const intptr_t diff_bytes =
        reinterpret_cast<intptr_t>(w2_bf16) - reinterpret_cast<intptr_t>(w1_bf16);
    const AbCat2PlanKey key{dev, T, N1, N2, K, eff_ldy, ws_bytes, diff_bytes < 0};

    AbCat2PlanEntry* entry = st->find(key);
    if (entry == nullptr) {
        if (ab_cat2_stream_capturing(cs)) {
            ab_bypass_diag().note("GDN ab_cat2", "capturing_without_cached_plan");
            return false;
        }
        AbCat2PlanEntry built{};
        bool allow_cache = true;
        (void) build_ab_cat2_plan(
            st->lt, key, workspace, ws_bytes, scratch, scratch_bytes, cs,
            x_bf16, w1_bf16, w2_bf16, y_ab, run_base_ref, base_ref_ctx,
            built, allow_cache);
        if (!allow_cache) {
            built.destroy();
            return false;
        }
        if (st->cache.size() >= kMaxAbCat2Plans) {
            st->cache.front().destroy();
            st->cache.erase(st->cache.begin());
        }
        st->cache.push_back(built);
        entry = &st->cache.back();
    }

    if (entry->mode == AbCat2Mode::kNone) return false;
    const bool ok = exec_ab_cat2_plan(
        st->lt, *entry, workspace, ws_bytes, scratch, scratch_bytes, cs,
        x_bf16, w1_bf16, w2_bf16, y_ab);
    if (!ok) {
        ab_bypass_diag().note("GDN ab_cat2", "lt_exec_failed");
        return false;
    }

    if (entry->mode == AbCat2Mode::kStridedB2) {
        if (g_ab_cat2_strided_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "strata-agx prefill: GDN ab_cat2 active=1 (backend=cublaslt_strided_b2, 0 extra VRAM, 0-ULP)\n");
        }
    } else if (entry->mode == AbCat2Mode::kWcatM) {
        if (g_ab_cat2_wcat_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "strata-agx prefill: GDN ab_cat2 active=1 (backend=cublaslt_wcat, 0 extra VRAM, 0-ULP)\n");
        }
    }
    return true;
#else
    (void) lt_state; (void) workspace; (void) ws_bytes;
    (void) scratch; (void) scratch_bytes; (void) stream;
    (void) x_bf16; (void) w1_bf16; (void) w2_bf16; (void) y_ab;
    (void) T; (void) N1; (void) N2; (void) K; (void) ldy;
    (void) run_base_ref; (void) base_ref_ctx;
    ab_bypass_diag().note("GDN ab_cat2", "cublaslt_unavailable");
    return false;
#endif
}

}  // namespace strata::agx::cuda
