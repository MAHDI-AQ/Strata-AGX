// src/agx/cuda/hc_strip_lt_agx.cu - 0-ULP cuBLASLt strip-matched BF16->FP32 GEMM for STRATA_PF_HC_STRIP.
//
// Why this exists:
//   Default cublasGemmEx(CUBLAS_GEMM_DEFAULT) with a 32 MiB workspace chooses an M-dependent split-K count
//   and K-reduction tree. Splitting a monolithic T-token HC projection (wd [T, 256] or wi [T, 4], K=8192)
//   into strips of height Ts = min(strip_t, T - s0) changes split-K (e.g. T=544 sk=7 vs Ts=512 / Ts=32),
//   creating 1e-5..2e-4 FP32 rounding drift that amplifies across 40 top-8/256 MoE layers into KL ~ 0.26..0.80.
//
// How this guarantees strict 0-ULP parity with monolithic BASE cublasGemmEx(T) at full L2-hot speed:
//   1. Query cublasLtMatmulAlgoGetHeuristic for the monolithic shape (M = T_ref) -> extracts exact ref_algo
//      (ref_sk, ref_red) used by BASE cublasGemmEx(T_ref).
//   2. Once per (dev, T_ref, strip_t, N, K, ldy, ldx, ws_bytes), search cublasLt candidates with matching
//      SPLITK_NUM = ref_sk (Phase 1: strip heuristic top-32; Phase 2 only if Phase 1 yields no alternate
//      0-ULP hit: 1-tile-per-ID gate + tile/stage sweep on verified 0-ULP IDs), accepting ONLY candidates
//      that prove exact bitwise 0-ULP equality (0 u32 diffs) against ref_algo on BOTH M = strip_t AND
//      M = tail_t = T_ref % strip_t on the GPU, then picking the fastest timed 0-ULP algorithm.
//   3. Cache the winning cublasLtMatmulAlgo_t + pre-built descriptors/layouts per Gemm instance so steady-state
//      strip dispatch has zero host alloc/sync overhead and zero extra VRAM.
//
// Compiled into strata_kernels WITHOUT -use_fast_math (`0 B` local spills on sm_86 & sm_89).

#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_runtime.h>

#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cublasLt.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::agx::cuda {
namespace {

#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

constexpr size_t kMaxCacheEntries = 64u;
constexpr size_t kMaxProbeBytes = size_t(4) << 20;
constexpr size_t kMinWorkspaceLeft = size_t(4) << 20;

// Bitwise FP32 comparator + nonzero counter (out[0] = u32 diffs, out[1] = nonzero elements in ref).
__global__ void __launch_bounds__(256)
pf_hc_strip_u32_diff_nz_kernel(const float* __restrict__ ref,
                               const float* __restrict__ got,
                               int64_t n,
                               uint32_t* __restrict__ stats) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t diffs = 0u;
    uint32_t nz = 0u;
    for (int64_t i = gid; i < n; i += stride) {
        const uint32_t ra = __float_as_uint(ref[i]);
        const uint32_t rb = __float_as_uint(got[i]);
        if (ra != rb) ++diffs;
        if ((ra & 0x7fffffffu) != 0u) ++nz;
    }
    if (diffs != 0u) atomicAdd(&stats[0], diffs);
    if (nz != 0u) atomicAdd(&stats[1], nz);
}

struct StripPlanKey {
    int dev = 0;
    int64_t T_ref = 0;
    int64_t strip_t = 0;
    int64_t N = 0;
    int64_t K = 0;
    int64_t ldy = 0;
    int64_t ldx = 0;
    size_t ws_bytes = 0;

    bool operator==(const StripPlanKey& o) const noexcept {
        return dev == o.dev && T_ref == o.T_ref && strip_t == o.strip_t &&
               N == o.N && K == o.K && ldy == o.ldy && ldx == o.ldx && ws_bytes == o.ws_bytes;
    }
};

struct StripPlanEntry {
    StripPlanKey key{};
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB_strip = nullptr;
    cublasLtMatrixLayout_t layC_strip = nullptr;
    cublasLtMatrixLayout_t layB_tail = nullptr;
    cublasLtMatrixLayout_t layC_tail = nullptr;
    int64_t tail_t = 0;
    bool ok = false;

    void destroy() noexcept {
        if (layC_tail) { cublasLtMatrixLayoutDestroy(layC_tail); layC_tail = nullptr; }
        if (layB_tail) { cublasLtMatrixLayoutDestroy(layB_tail); layB_tail = nullptr; }
        if (layC_strip) { cublasLtMatrixLayoutDestroy(layC_strip); layC_strip = nullptr; }
        if (layB_strip) { cublasLtMatrixLayoutDestroy(layB_strip); layB_strip = nullptr; }
        if (layA) { cublasLtMatrixLayoutDestroy(layA); layA = nullptr; }
        if (desc) { cublasLtMatmulDescDestroy(desc); desc = nullptr; }
        ok = false;
    }
};

struct PfHcStripLtState {
    cublasLtHandle_t lt = nullptr;
    int dev = -1;
    std::vector<StripPlanEntry> cache;

    ~PfHcStripLtState() {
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

    const StripPlanEntry* find(const StripPlanKey& key) const noexcept {
        for (const auto& e : cache) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }
};

bool is_stream_capturing_local(cudaStream_t cs) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

bool device_supports_bf16_tc(int dev) noexcept {
    if (dev < 0 || dev >= 64) return false;
    static int cc_cache[64] = {};
    int cached = cc_cache[dev];
    if (cached == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cached = (maj >= 8) ? 1 : -1;
        cc_cache[dev] = cached;
    }
    return cached > 0;
}

bool algo_valid_for_M(cublasLtHandle_t lt,
                      cublasLtMatmulDesc_t desc,
                      cublasLtMatrixLayout_t layA,
                      int64_t M,
                      int64_t N,
                      int64_t K,
                      int64_t ldy,
                      int64_t ldx,
                      size_t ws_bytes,
                      const cublasLtMatmulAlgo_t& algo) noexcept {
    cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
    if (cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, K, M, ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, N, M, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        return false;
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const cublasStatus_t st = cublasLtMatmulAlgoCheck(lt, desc, layA, lB, lC, lC, &algo, &chk);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    return st == CUBLAS_STATUS_SUCCESS && chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
}

bool run_lt_with_layouts(cublasLtHandle_t lt,
                         cublasLtMatmulDesc_t desc,
                         cublasLtMatrixLayout_t layA,
                         cublasLtMatrixLayout_t layB,
                         cublasLtMatrixLayout_t layC,
                         const cublasLtMatmulAlgo_t& algo,
                         const uint16_t* X,
                         const uint16_t* W,
                         float* Y,
                         void* ws,
                         size_t ws_bytes,
                         cudaStream_t cs) noexcept {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasLtMatmul(
        lt, desc, &alpha, W, layA, X, layB, &beta, Y, layC, Y, layC, &algo, ws, ws_bytes, cs);
    return st == CUBLAS_STATUS_SUCCESS;
}

bool create_desc_and_layouts(StripPlanEntry& e,
                             int64_t strip_t,
                             int64_t tail_t,
                             int64_t N,
                             int64_t K,
                             int64_t ldy,
                             int64_t ldx) noexcept {
    e.tail_t = tail_t;
    if (cublasLtMatmulDescCreate(&e.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        e.destroy();
        return false;
    }
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) {
        e.destroy();
        return false;
    }
    if (cublasLtMatrixLayoutCreate(&e.layA, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&e.layB_strip, CUDA_R_16BF, K, strip_t, ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&e.layC_strip, CUDA_R_32F, N, strip_t, ldy) != CUBLAS_STATUS_SUCCESS) {
        e.destroy();
        return false;
    }
    if (tail_t > 0) {
        if (cublasLtMatrixLayoutCreate(&e.layB_tail, CUDA_R_16BF, K, tail_t, ldx) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&e.layC_tail, CUDA_R_32F, N, tail_t, ldy) != CUBLAS_STATUS_SUCCESS) {
            e.destroy();
            return false;
        }
    }
    return true;
}

// Build & select the fastest 0-ULP cublasLtMatmulAlgo_t matching monolithic cublasGemmEx(T_ref).
// Returns true iff `out_entry` holds a verified valid plan. `allow_cache` is set false if input was all-zero
// so the next non-zero call can run tile optimization cleanly while this call still runs exact ref_algo.
bool build_strip_plan(cublasLtHandle_t lt,
                      const StripPlanKey& key,
                      void* ws,
                      size_t ws_bytes,
                      cudaStream_t cs,
                      const uint16_t* X_probe,
                      const uint16_t* W_probe,
                      float* Y_scratch,
                      int64_t Ts_probe,
                      StripPlanEntry& out_entry,
                      bool& allow_cache) noexcept {
    allow_cache = true;
    out_entry.key = key;
    const int64_t tail_t = key.T_ref % key.strip_t;
    if (!create_desc_and_layouts(out_entry, key.strip_t, tail_t, key.N, key.K, key.ldy, key.ldx)) {
        return false;
    }

    cublasLtMatrixLayout_t layB_ref = nullptr, layC_ref = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatrixLayoutCreate(&layB_ref, CUDA_R_16BF, key.K, key.T_ref, key.ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layC_ref, CUDA_R_32F, key.N, key.T_ref, key.ldy) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_bytes, sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layB_ref) cublasLtMatrixLayoutDestroy(layB_ref);
        if (layC_ref) cublasLtMatrixLayoutDestroy(layC_ref);
        out_entry.destroy();
        return false;
    }

    cublasLtMatmulHeuristicResult_t heur_ref{};
    int n_ref = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, out_entry.desc, out_entry.layA, layB_ref, layC_ref, layC_ref, pref, 1, &heur_ref, &n_ref);
    cublasLtMatrixLayoutDestroy(layB_ref);
    cublasLtMatrixLayoutDestroy(layC_ref);

    if (hst != CUBLAS_STATUS_SUCCESS || n_ref < 1) {
        cublasLtMatmulPreferenceDestroy(pref);
        out_entry.destroy();
        return false;
    }

    if (!algo_valid_for_M(lt, out_entry.desc, out_entry.layA, key.strip_t, key.N, key.K, key.ldy, key.ldx, ws_bytes, heur_ref.algo) ||
        (tail_t > 0 && !algo_valid_for_M(lt, out_entry.desc, out_entry.layA, tail_t, key.N, key.K, key.ldy, key.ldx, ws_bytes, heur_ref.algo))) {
        cublasLtMatmulPreferenceDestroy(pref);
        out_entry.destroy();
        return false;
    }

    // Default guaranteed 0-ULP algorithm is the monolithic heuristic itself.
    out_entry.algo = heur_ref.algo;
    out_entry.ok = true;

    // Optional one-time 0-ULP tile optimization strictly inside the tail of `ws` (0 extra VRAM, no cudaMalloc).
    // Only runs when caller passed a full strip (`Ts_probe == strip_t`), `ldy == N` (contiguous probe), and
    // workspace has ample slack for reference output + diff counters without starving split-K workspace.
    const size_t y_bytes = ((size_t) key.strip_t * (size_t) key.ldy * sizeof(float) + 255u) & ~size_t(255u);
    const size_t yt_bytes = tail_t > 0
        ? (((size_t) tail_t * (size_t) key.ldy * sizeof(float) + 255u) & ~size_t(255u))
        : 0u;
    const size_t probe_need = y_bytes + yt_bytes + 256u;

    if (ws != nullptr && Ts_probe == key.strip_t && key.ldy == key.N &&
        probe_need <= kMaxProbeBytes && ws_bytes >= probe_need + kMinWorkspaceLeft &&
        !is_stream_capturing_local(cs)) {
        const size_t eff_ws = (ws_bytes - probe_need) & ~size_t(255u);
        if (algo_valid_for_M(lt, out_entry.desc, out_entry.layA, key.strip_t, key.N, key.K, key.ldy, key.ldx, eff_ws, heur_ref.algo) &&
            (tail_t == 0 || algo_valid_for_M(lt, out_entry.desc, out_entry.layA, tail_t, key.N, key.K, key.ldy, key.ldx, eff_ws, heur_ref.algo))) {
            uint8_t* const probe_base = static_cast<uint8_t*>(ws) + eff_ws;
            float* const dY_ref = reinterpret_cast<float*>(probe_base);
            float* const dY_tref = tail_t > 0 ? reinterpret_cast<float*>(probe_base + y_bytes) : nullptr;
            uint32_t* const d_stats = reinterpret_cast<uint32_t*>(probe_base + y_bytes + yt_bytes);

            int ref_sk = 1;
            int ref_red = 0;
            size_t sz = 0;
            (void) cublasLtMatmulAlgoConfigGetAttribute(&heur_ref.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk), &sz);
            (void) cublasLtMatmulAlgoConfigGetAttribute(&heur_ref.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &ref_red, sizeof(ref_red), &sz);

            bool ref_ran = run_lt_with_layouts(
                lt, out_entry.desc, out_entry.layA, out_entry.layB_strip, out_entry.layC_strip,
                heur_ref.algo, X_probe, W_probe, dY_ref, ws, eff_ws, cs);
            if (ref_ran && tail_t > 0) {
                ref_ran = run_lt_with_layouts(
                    lt, out_entry.desc, out_entry.layA, out_entry.layB_tail, out_entry.layC_tail,
                    heur_ref.algo, X_probe, W_probe, dY_tref, ws, eff_ws, cs);
            }

            if (ref_ran) {
                // Verify reference output is non-zero before trusting alternate-tile 0-ULP probes.
                uint32_t h_stats[2] = {0u, 0u};
                (void) cudaMemsetAsync(d_stats, 0, sizeof(h_stats), cs);
                const int64_t ne_s = key.strip_t * key.N;
                const unsigned blk_s = static_cast<unsigned>(std::min<int64_t>((ne_s + 255) / 256, 256));
                pf_hc_strip_u32_diff_nz_kernel<<<blk_s, 256, 0, cs>>>(dY_ref, dY_ref, ne_s, d_stats);
                (void) cudaMemcpyAsync(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost, cs);
                const bool sync_ok = (cudaStreamSynchronize(cs) == cudaSuccess);

                if (!sync_ok || h_stats[1] == 0u) {
                    // All-zero input: execute exact ref_algo now, defer tile optimization until real data arrives.
                    allow_cache = false;
                } else {
                    auto verify_0ulp = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
                        if (!run_lt_with_layouts(lt, out_entry.desc, out_entry.layA, out_entry.layB_strip, out_entry.layC_strip,
                                                 cand, X_probe, W_probe, Y_scratch, ws, eff_ws, cs)) {
                            return false;
                        }
                        if (cudaMemsetAsync(d_stats, 0, sizeof(h_stats), cs) != cudaSuccess) return false;
                        pf_hc_strip_u32_diff_nz_kernel<<<blk_s, 256, 0, cs>>>(dY_ref, Y_scratch, ne_s, d_stats);
                        if (tail_t > 0) {
                            if (!run_lt_with_layouts(lt, out_entry.desc, out_entry.layA, out_entry.layB_tail, out_entry.layC_tail,
                                                     cand, X_probe, W_probe, Y_scratch, ws, eff_ws, cs)) {
                                return false;
                            }
                            const int64_t ne_t = tail_t * key.N;
                            const unsigned blk_t = static_cast<unsigned>(std::min<int64_t>((ne_t + 255) / 256, 256));
                            pf_hc_strip_u32_diff_nz_kernel<<<blk_t, 256, 0, cs>>>(dY_tref, Y_scratch, ne_t, d_stats);
                        }
                        uint32_t st_out[2] = {1u, 0u};
                        if (cudaMemcpyAsync(st_out, d_stats, sizeof(st_out), cudaMemcpyDeviceToHost, cs) != cudaSuccess) return false;
                        if (cudaStreamSynchronize(cs) != cudaSuccess) return false;
                        return st_out[0] == 0u;
                    };

                    cudaEvent_t ea = nullptr, eb = nullptr;
                    const bool ev_ok = (cudaEventCreate(&ea) == cudaSuccess && cudaEventCreate(&eb) == cudaSuccess);
                    float best_ms = 1e9f;
                    int n_alt_0ulp = 0;

                    auto eval_cand = [&](const cublasLtMatmulAlgo_t& cand, bool is_ref) -> float {
                        if (!is_ref && !verify_0ulp(cand)) return 1e9f;
                        if (!is_ref) ++n_alt_0ulp;
                        if (!ev_ok) return 1e9f;
                        // Both `is_ref` (ran above) and non-ref (ran inside `verify_0ulp`) are already warmed up.
                        if (cudaEventRecord(ea, cs) != cudaSuccess) return 1e9f;
                        for (int it = 0; it < 2; ++it) {
                            if (!run_lt_with_layouts(lt, out_entry.desc, out_entry.layA, out_entry.layB_strip, out_entry.layC_strip,
                                                     cand, X_probe, W_probe, Y_scratch, ws, eff_ws, cs)) {
                                return 1e9f;
                            }
                        }
                        if (cudaEventRecord(eb, cs) != cudaSuccess || cudaEventSynchronize(eb) != cudaSuccess) return 1e9f;
                        float ms = 1e9f;
                        if (cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess && ms < best_ms) {
                            best_ms = ms;
                            out_entry.algo = cand;
                        }
                        return ms;
                    };

                    std::vector<cublasLtMatmulAlgo_t> tried;
                    tried.reserve(48);
                    auto push_try = [&](const cublasLtMatmulAlgo_t& cand, bool is_ref) -> float {
                        if (!algo_valid_for_M(lt, out_entry.desc, out_entry.layA, key.strip_t, key.N, key.K, key.ldy, key.ldx, eff_ws, cand)) {
                            return 1e9f;
                        }
                        if (tail_t > 0 &&
                            !algo_valid_for_M(lt, out_entry.desc, out_entry.layA, tail_t, key.N, key.K, key.ldy, key.ldx, eff_ws, cand)) {
                            return 1e9f;
                        }
                        for (const auto& prev : tried) {
                            if (std::memcmp(&prev, &cand, sizeof(cand)) == 0) return 1e9f;
                        }
                        tried.push_back(cand);
                        return eval_cand(cand, is_ref);
                    };

                    auto pick_red_scheme = [&](const cublasLtMatmulAlgo_t& a) -> int {
                        if (ref_sk <= 1) return 0;
                        uint32_t red_mask = 0u;
                        size_t rmsz = 0u;
                        (void) cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask), &rmsz);
                        if (ref_red != CUBLASLT_REDUCTION_SCHEME_INPLACE && (red_mask & static_cast<uint32_t>(ref_red))) {
                            return ref_red;
                        }
                        if (red_mask & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                        if (red_mask & CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE) return CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
                        if (red_mask & static_cast<uint32_t>(ref_red)) return ref_red;
                        return -1;
                    };

                    // Phase 1: ref_algo + top 8 unique valid strip-heuristic candidates adapted to ref_sk.
                    (void) push_try(heur_ref.algo, true);

                    cublasLtMatmulHeuristicResult_t heur_s[32];
                    int n_s = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(
                            lt, out_entry.desc, out_entry.layA, out_entry.layB_strip, out_entry.layC_strip,
                            out_entry.layC_strip, pref, 32, heur_s, &n_s) == CUBLAS_STATUS_SUCCESS) {
                        constexpr int kMaxPhase1Cands = 8;
                        int phase1_tested = 0;
                        for (int i = 0; i < n_s && phase1_tested < kMaxPhase1Cands; ++i) {
                            cublasLtMatmulAlgo_t c = heur_s[i].algo;
                            if (ref_sk > 1) {
                                int r = pick_red_scheme(c);
                                if (r < 0) continue;
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &r, sizeof(r));
                            } else {
                                int sk1 = 1;
                                int r0 = 0;
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk1, sizeof(sk1));
                                (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &r0, sizeof(r0));
                            }
                            const size_t before = tried.size();
                            (void) push_try(c, false);
                            if (tried.size() > before) ++phase1_tested;
                        }
                    }

                    // Phase 2 (only if Phase 1 found no alternate 0-ULP algo, e.g. T=4096 N=256 where heur_s
                    // omits the 0-ULP family): gate each algo ID on 1 tile, sweep 1 stage/tile to pick best tile,
                    // then sweep stages only on that best tile (15x fewer GEMMs, identical optimum).
                    if (n_alt_0ulp == 0 && ev_ok) {
                        int algo_ids[64];
                        int n_ids = 0;
                        if (cublasLtMatmulAlgoGetIds(
                                lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                CUDA_R_32F, CUDA_R_32F, 64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
                            for (int ii = 0; ii < n_ids; ++ii) {
                                cublasLtMatmulAlgo_t base{};
                                if (cublasLtMatmulAlgoInit(
                                        lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                        CUDA_R_32F, CUDA_R_32F, algo_ids[ii], &base) != CUBLAS_STATUS_SUCCESS) {
                                    continue;
                                }
                                uint32_t sk_sup = 0u;
                                size_t ssz = 0u;
                                (void) cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sk_sup, sizeof(sk_sup), &ssz);
                                if (ref_sk > 1 && sk_sup == 0u) continue;

                                int red = pick_red_scheme(base);
                                if (red < 0) continue;

                                uint32_t tiles[64];
                                size_t tsz = 0u;
                                int nt = 1;
                                tiles[0] = 0u;
                                if (cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &tsz) == CUBLAS_STATUS_SUCCESS && tsz > 0u) {
                                    nt = static_cast<int>(tsz / sizeof(uint32_t));
                                }
                                uint32_t stages[32];
                                size_t stsz = 0u;
                                int ns = 1;
                                stages[0] = 0u;
                                if (cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &stsz) == CUBLAS_STATUS_SUCCESS && stsz > 0u) {
                                    ns = static_cast<int>(stsz / sizeof(uint32_t));
                                }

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
                                        if (!algo_valid_for_M(lt, out_entry.desc, out_entry.layA, key.strip_t, key.N, key.K, key.ldy, key.ldx, eff_ws, c)) continue;
                                        if (tail_t > 0 && !algo_valid_for_M(lt, out_entry.desc, out_entry.layA, tail_t, key.N, key.K, key.ldy, key.ldx, eff_ws, c)) continue;
                                        id_tested = true;
                                        id_matched = verify_0ulp(c);
                                    }
                                }
                                if (!id_matched) continue;

                                // Step 2a: test first valid stage per tile to pick the fastest tile for this 0-ULP ID.
                                int best_ti = -1;
                                float best_tile_ms = 1e9f;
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
                                        if (!algo_valid_for_M(lt, out_entry.desc, out_entry.layA, key.strip_t, key.N, key.K, key.ldy, key.ldx, eff_ws, c)) continue;
                                        if (tail_t > 0 && !algo_valid_for_M(lt, out_entry.desc, out_entry.layA, tail_t, key.N, key.K, key.ldy, key.ldx, eff_ws, c)) continue;
                                        const float tms = push_try(c, false);
                                        if (tms < best_tile_ms) {
                                            best_tile_ms = tms;
                                            best_ti = ti;
                                        }
                                        break;
                                    }
                                }
                                // Step 2b: sweep remaining stages only on the single winning tile.
                                if (best_ti >= 0) {
                                    int tid = static_cast<int>(tiles[best_ti]);
                                    for (int si = 0; si < ns; ++si) {
                                        cublasLtMatmulAlgo_t c = base;
                                        int sid = static_cast<int>(stages[si]);
                                        if (tsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid));
                                        if (stsz > 0u) (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid));
                                        if (ref_sk > 1) {
                                            (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &ref_sk, sizeof(ref_sk));
                                            (void) cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                                        }
                                        (void) push_try(c, false);
                                    }
                                }
                            }
                        }
                    }

                    if (ea) (void) cudaEventDestroy(ea);
                    if (eb) (void) cudaEventDestroy(eb);
                }
            }
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    (void) cudaGetLastError();
    return out_entry.ok;
}

#endif  // STRATA_AGX_CUBLASLT && !__HIPCC__ && !STRATA_USE_HIP

}  // namespace

void destroy_pf_hc_strip_lt_state_agx(void*& state) noexcept {
#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (state != nullptr) {
        delete static_cast<PfHcStripLtState*>(state);
        state = nullptr;
    }
#else
    state = nullptr;
#endif
}

bool pf_hc_strip_lt_supported_agx(void* state,
                                  int64_t T_ref,
                                  int64_t strip_t,
                                  int64_t N,
                                  int64_t K,
                                  int64_t ldy,
                                  int64_t ldx,
                                  size_t ws_bytes,
                                  void* stream) noexcept {
#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (T_ref <= 0 || strip_t <= 0 || T_ref <= strip_t || N <= 0 || K <= 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (ldy < N || ldx < K || T_ref > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX || ldx > INT_MAX) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !device_supports_bf16_tc(dev)) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (is_stream_capturing_local(cs)) {
        // Under CUDA Graph capture, only allow if this exact shape is already cached (never sync during capture).
        if (state == nullptr) return false;
        const auto* st = static_cast<const PfHcStripLtState*>(state);
        const StripPlanKey key{dev, T_ref, strip_t, N, K, ldy, ldx, ws_bytes};
        const StripPlanEntry* e = st->find(key);
        return e != nullptr && e->ok;
    }
    return true;
#else
    (void) state; (void) T_ref; (void) strip_t; (void) N; (void) K;
    (void) ldy; (void) ldx; (void) ws_bytes; (void) stream;
    return false;
#endif
}

bool try_pf_hc_strip_bf16_lt_agx(void*& state,
                                 void* ws,
                                 size_t ws_bytes,
                                 void* stream,
                                 const uint16_t* X,
                                 const uint16_t* W,
                                 float* Y,
                                 int64_t Ts,
                                 int64_t N,
                                 int64_t K,
                                 int64_t T_ref,
                                 int64_t strip_t,
                                 int64_t ldy,
                                 int64_t ldx) noexcept {
#if defined(STRATA_AGX_CUBLASLT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!X || !W || !Y || Ts <= 0 || N <= 0 || K <= 0 || T_ref <= strip_t || strip_t <= 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (ldy < N || ldx < K || Ts > INT_MAX || T_ref > INT_MAX || N > INT_MAX || K > INT_MAX) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !device_supports_bf16_tc(dev)) {
        (void) cudaGetLastError();
        return false;
    }
    if (state == nullptr) {
        state = new PfHcStripLtState();
    }
    auto* st = static_cast<PfHcStripLtState*>(state);
    if (!st->ensure_handle(dev)) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const StripPlanKey key{dev, T_ref, strip_t, N, K, ldy, ldx, ws_bytes};
    const StripPlanEntry* cached = st->find(key);

    StripPlanEntry transient{};
    const StripPlanEntry* active = cached;
    if (active == nullptr) {
        if (is_stream_capturing_local(cs)) return false;
        bool allow_cache = true;
        if (!build_strip_plan(st->lt, key, ws, ws_bytes, cs, X, W, Y, Ts, transient, allow_cache)) {
            return false;
        }
        if (allow_cache) {
            if (st->cache.size() >= kMaxCacheEntries) {
                st->cache.front().destroy();
                st->cache.erase(st->cache.begin());
            }
            st->cache.push_back(transient);
            transient = StripPlanEntry{};  // ownership transferred to cache
            active = &st->cache.back();
        } else {
            active = &transient;
        }
    }

    bool ok = false;
    if (Ts == key.strip_t) {
        ok = run_lt_with_layouts(
            st->lt, active->desc, active->layA, active->layB_strip, active->layC_strip,
            active->algo, X, W, Y, ws, ws_bytes, cs);
    } else if (active->tail_t > 0 && Ts == active->tail_t) {
        ok = run_lt_with_layouts(
            st->lt, active->desc, active->layA, active->layB_tail, active->layC_tail,
            active->algo, X, W, Y, ws, ws_bytes, cs);
    } else {
        cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
        if (cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, K, Ts, ldx) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, N, Ts, ldy) == CUBLAS_STATUS_SUCCESS) {
            ok = run_lt_with_layouts(
                st->lt, active->desc, active->layA, lB, lC, active->algo, X, W, Y, ws, ws_bytes, cs);
        }
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lC) cublasLtMatrixLayoutDestroy(lC);
    }

    if (active == &transient) {
        transient.destroy();
    }
    return ok;
#else
    (void) state; (void) ws; (void) ws_bytes; (void) stream; (void) X; (void) W; (void) Y;
    (void) Ts; (void) N; (void) K; (void) T_ref; (void) strip_t; (void) ldy; (void) ldx;
    return false;
#endif
}

}  // namespace strata::agx::cuda
