// src/agx/cuda/agx_l2_hot_0ulp_test.cu
// Real-upstream GPU-vs-GPU 0.0-ULP (`memcmp == 0`) parity + AD102 L2 Persistence + Cold-L2 ABBA
// verification suite for `ad102_l2_persist` + `l2_hot_kernels_agx`:
//   1. `ad102_l2_persist`: AD102 (49.5 MiB / 127.996 MiB) & GA102 (4.125 MiB) clamps, live GPU init,
//      CUDA Graph capture inside `Ad102L2AccessWindowGuard` (`missProp=Normal`), post-exit clear check.
//   2. `bf16_router_aux_tc_l2hot_agx` vs REAL upstream `bf16_gemv_fp32_mmvf_multi_aux`
//      across T={9, 12, 13, 15, 16, 24, 32} (both y and y_aux, adversarial subnormals/-0.0f).
//   3. `sh_gu_swiglu_q8_tc_w64_l2hot_agx` + 32-row `sh_down_q8_tc_w64_l2hot_agx` vs REAL upstream
//      `shared_expert_multi` (`STRATA_SH_W64_TC=2`) across T={9, 12, 13, 15, 16, 24, 32} (gated & ungated).
//   4. `router_gemv_and_plan_256x8_l2hot_agx` vs REAL upstream `router_gemv_and_plan_256x8`
//      across T={1, 5, 6, 7, 8} (with/without plan, with/without w_aux, FM=true/false).
//   5. Dual 4 KiB 0xDEADBEEF guard canaries + Cold-L2 ABBA latency micro-benchmark on solo GPU.

#include "strata/agx/ad102_l2_persist.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/l2_hot_kernels_agx.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kN  = 2048;
constexpr int kFF = 512;
constexpr int kNE = 256;
constexpr int kMaxTestT = 32;
constexpr size_t kCanaryBytes = 4096u;
constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;

int g_fail = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        std::exit(1);
    }
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

bool bytes_equal_f32(const void* a, const void* b, size_t nbytes, const char* lbl) {
    if (std::memcmp(a, b, nbytes) == 0) return true;
    const auto* fa = static_cast<const float*>(a);
    const auto* fb = static_cast<const float*>(b);
    const size_t nf = nbytes / 4u;
    for (size_t i = 0; i < nf; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, fa + i, 4);
        std::memcpy(&ub, fb + i, 4);
        if (ua != ub) {
            std::fprintf(stderr, "[FAIL] %s mismatch at float[%zu]: ref=%.9g (0x%08x) vs agx=%.9g (0x%08x)\n",
                         lbl, i, fa[i], ua, fb[i], ub);
            break;
        }
    }
    ++g_fail;
    return false;
}

bool bytes_equal_raw(const void* a, const void* b, size_t nbytes, const char* lbl) {
    if (std::memcmp(a, b, nbytes) == 0) return true;
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < nbytes; ++i) {
        if (pa[i] != pb[i]) {
            std::fprintf(stderr, "[FAIL] %s mismatch at byte[%zu]: ref=0x%02x vs agx=0x%02x\n",
                         lbl, i, pa[i], pb[i]);
            break;
        }
    }
    ++g_fail;
    return false;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

void fill_f32_adv(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    static const uint32_t kSpec[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x000116c2u, 0x800116c2u, 0x33d6bf95u, 0xc3fa0000u,
    };
    for (size_t i = 0; i < v.size(); ++i) {
        if (i % 29u == 0u) {
            const uint32_t bits = kSpec[(i / 29u + seed) % (sizeof(kSpec) / sizeof(kSpec[0]))];
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            v[i] = f;
        } else {
            v[i] = dist(rng);
        }
    }
}

void fill_bf16_adv(std::vector<uint16_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (i % 37u == 0u) ? 0x8000u : f32_to_bf16(dist(rng));
    }
}

// Pack valid Q8_0 blocks (2B half scale + 32B int8 qs = 34 B/block).
void fill_q8_0(std::vector<uint8_t>& buf, int n_rows, int n_cols, uint32_t seed) {
    const size_t nb_row = static_cast<size_t>(n_cols / 32);
    buf.resize(static_cast<size_t>(n_rows) * nb_row * 34u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sdist(0.005f, 0.08f);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (size_t b = 0; b < static_cast<size_t>(n_rows) * nb_row; ++b) {
        uint8_t* p = buf.data() + b * 34u;
        const __half h = __float2half_rn(sdist(rng));
        std::memcpy(p, &h, 2);
        for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qdist(rng)));
    }
}

__global__ void l2_flush_sweep_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t k = i; k < n_u4; k += stride) {
        buf[k] = make_uint4(seed + static_cast<uint32_t>(k), seed ^ 0x5555u, 1u, 2u);
    }
}

__global__ void dummy_window_kernel(float* __restrict__ x, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) x[i] = x[i] * 1.0001f + 0.0001f;
}

}  // namespace

int main() {
    // Arm upstream wide/TC/fused-router env vars BEFORE first kernel call (default AGX L2 hot OFF initially).
    set_env_var("STRATA_WIDE_LFUSE_16", "1");
    set_env_var("STRATA_BF16_TC", "1");
    set_env_var("STRATA_SH_W64_TC", "2");
    set_env_var("STRATA_ROUTER_FUSED", "1");
    set_env_var("STRATA_L2_EVICT_LAST_HOT", "0");
    set_env_var("STRATA_L2_PERSIST_MIB", "0");
    strata::agx::reset_env_for_tests();

    // ---- Suite 1a: Host Pure Planner Checks (AD102 & GA102 Clamps) ----
    {
        const int fail0 = g_fail;
        constexpr size_t kAd102L2   = 72ull << 20;
        constexpr size_t kAd102PMax = 51904512ull;    // 49.500 MiB (11/16)
        constexpr size_t kAd102WMax = 134213632ull;   // 127.996 MiB (128 MiB - 4 KiB)
        const auto p_ad = strata::agx::plan_ad102_l2_persistence(64, kAd102L2, kAd102PMax, kAd102WMax, 256ull << 20);
        if (!p_ad.active || p_ad.set_aside_bytes != kAd102PMax || p_ad.window_bytes != kAd102WMax ||
            p_ad.hit_ratio <= 0.0f || p_ad.hit_ratio > 1.0f) {
            std::fprintf(stderr, "[FAIL] AD102 planner clamp failed\n");
            ++g_fail;
        }
        constexpr size_t kGa102L2   = 6ull << 20;
        constexpr size_t kGa102PMax = 4325376ull;     // 4.125 MiB (11/16)
        const auto p_ga = strata::agx::plan_ad102_l2_persistence(8, kGa102L2, kGa102PMax, kGa102PMax, 32ull << 20);
        if (!p_ga.active || p_ga.set_aside_bytes != kGa102PMax || p_ga.window_bytes != kGa102PMax ||
            std::fabs(p_ga.hit_ratio - 1.0f) > 1e-6f) {
            std::fprintf(stderr, "[FAIL] GA102 planner clamp failed\n");
            ++g_fail;
        }
        const auto p_off = strata::agx::plan_ad102_l2_persistence(0, kAd102L2, kAd102PMax, kAd102WMax, 32ull << 20);
        if (p_off.active || p_off.set_aside_bytes != 0u) {
            std::fprintf(stderr, "[FAIL] default req_mib=0 must stay inactive\n");
            ++g_fail;
        }
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 1a: AD102 (49.500 MiB / 127.996 MiB) & GA102 (4.125 MiB) L2 clamp planner\n");
        }
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] no CUDA device visible\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    int maj = 0, min = 0;
    check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0), "getCC maj");
    check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0), "getCC min");
    std::printf("[INFO] agx_l2_hot_0ulp_test on sm_%d%d (N=%d, FF=%d, NE=%d, maxVerifyT=%d)\n",
                maj, min, kN, kFF, kNE, strata::kernels::kVerifyMaxT);
    if (maj < 8) {
        std::printf("[SKIP] requires sm_80+\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    // ---- Suite 1b: Live GPU AD102 L2 Persist Init + CUDA-Graph Capture Window Guard & Post-Exit Clear ----
    {
        const int fail0 = g_fail;
        const size_t pmax = strata::agx::ad102_l2_persisting_max_agx(0);
        const size_t wmax = strata::agx::ad102_l2_max_window_agx(0);
        // Intentionally request 64 MiB (> 49.5 MiB AD102 / > 4.125 MiB GA102) -> MUST clamp with zero CUDA error!
        const size_t applied = strata::agx::ad102_l2_init_device_with_mib_agx(0, 64ull);
        if (pmax > 0u && (applied == 0u || applied > pmax)) {
            std::fprintf(stderr, "[FAIL] live ad102_l2_init_device clamp: applied=%zu pmax=%zu\n", applied, pmax);
            ++g_fail;
        }
        float* d_win = nullptr;
        check_cuda(cudaMalloc(&d_win, 4ull << 20), "d_win");
        check_cuda(cudaMemsetAsync(d_win, 0, 4ull << 20, st), "z d_win");
        check_cuda(cudaStreamSynchronize(st), "sync d_win");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        {
            // Request oversized 256 MiB window -> MUST clamp to <= accessPolicyMaxWindowSize (127.996 MiB)!
            strata::agx::Ad102L2AccessWindowGuard guard(st, 0, d_win, 256ull << 20);
            if (pmax > 0u && (!guard.active() || guard.applied_window_bytes() > wmax)) {
                std::fprintf(stderr, "[FAIL] Ad102L2AccessWindowGuard clamp: win=%zu wmax=%zu\n",
                             guard.applied_window_bytes(), wmax);
                ++g_fail;
            }
            check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "beginCap L2");
            dummy_window_kernel<<<64u, 256u, 0, st>>>(d_win, 16384);
            check_cuda(cudaStreamEndCapture(st, &graph), "endCap L2");
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst L2");
        }
        // Verify stream access policy window was cleared to num_bytes == 0 on scope exit (no sticky leak!)
        cudaStreamAttrValue chk{};
        check_cuda(cudaStreamGetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &chk), "getAttr L2");
        if (chk.accessPolicyWindow.num_bytes != 0u) {
            std::fprintf(stderr, "[FAIL] Sticky L2 accessPolicyWindow leaked after guard exit (num_bytes=%zu)!\n",
                         chk.accessPolicyWindow.num_bytes);
            ++g_fail;
        }
        check_cuda(cudaGraphLaunch(exec, st), "launch L2 graph");
        check_cuda(cudaStreamSynchronize(st), "sync L2 graph");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_win);
        if (!strata::agx::ad102_l2_reset_device_for_tests_agx(0)) {
            std::fprintf(stderr, "[FAIL] ad102_l2_reset_device_for_tests_agx failed\n");
            ++g_fail;
        }
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 1b: Live AD102 L2 Persist (set_aside=%.3f MiB <= pmax=%.3f MiB, wmax=%.3f MiB, graph-safe clear=0)\n",
                        static_cast<double>(applied) / (1024.0 * 1024.0),
                        static_cast<double>(pmax) / (1024.0 * 1024.0),
                        static_cast<double>(wmax) / (1024.0 * 1024.0));
        }
    }

    // ---- Shared guarded-buffer helpers ----
    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);
    auto alloc_guarded = [&](void*& ptr_out, uint8_t*& base_out, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMalloc(&base_out, payload_bytes + 2u * kCanaryBytes), lbl);
        check_cuda(cudaMemcpyAsync(base_out, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, st), "can_pre");
        check_cuda(cudaMemcpyAsync(base_out + kCanaryBytes + payload_bytes, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, st), "can_post");
        ptr_out = base_out + kCanaryBytes;
    };
    auto check_guarded = [&](const uint8_t* base, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMemcpy(h_canary_chk.data(), base, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h pre");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] FRONT 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
        check_cuda(cudaMemcpy(h_canary_chk.data(), base + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h post");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] BACK 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
    };

    // Allocate device buffers (<= 30 MiB for parity suites)
    const size_t x_b    = static_cast<size_t>(kMaxTestT) * kN * 4u;
    const size_t wr_b   = static_cast<size_t>(kNE) * kN * 2u;
    const size_t wa_b   = static_cast<size_t>(kN) * 2u;
    const size_t y_b    = static_cast<size_t>(kMaxTestT) * kNE * 4u;
    const size_t ya_b   = static_cast<size_t>(kMaxTestT) * 4u;
    const size_t xq_b   = static_cast<size_t>(kMaxTestT) * (kN / 32) * 36u;
    const size_t hq_b   = static_cast<size_t>(kMaxTestT) * (kFF / 32) * 36u;
    const size_t wgu_b  = static_cast<size_t>(kFF) * (kN / 32) * 34u;
    const size_t wdn_b  = static_cast<size_t>(kN) * (kFF / 32) * 34u;
    const size_t shg_b  = static_cast<size_t>(kMaxTestT) * kFF * 4u;
    const size_t sho_b  = static_cast<size_t>(kMaxTestT) * kN * 4u;
    const size_t ids_b  = static_cast<size_t>(kMaxTestT) * 8u * 4u;
    const long long kCapX = 64;
    const size_t plan_b = static_cast<size_t>(((4 + (kCapX + 1) + 2 * kCapX + 1) & ~1ll) + 4 * kCapX + 8) * 4u;

    float *d_x = nullptr, *d_y_ref = nullptr, *d_ya_ref = nullptr;
    float *d_sh_gate = nullptr, *d_sh_up = nullptr, *d_sh_g_ref = nullptr, *d_sh_out_ref = nullptr;
    uint16_t *d_wr = nullptr, *d_wa = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    void *d_xq = nullptr, *d_hq = nullptr;
    int32_t *d_ids_ref = nullptr, *d_res = nullptr, *d_plan_ref = nullptr;
    float *d_wts_ref = nullptr;
    uint32_t *d_ctr = nullptr, *d_perr_ref = nullptr, *d_perr_agx = nullptr;

    void *d_y_agx_v = nullptr, *d_ya_agx_v = nullptr, *d_sh_out_agx_v = nullptr, *d_sh_g_agx_v = nullptr;
    void *d_ids_agx_v = nullptr, *d_wts_agx_v = nullptr, *d_plan_agx_v = nullptr;
    uint8_t *b_y_agx = nullptr, *b_ya_agx = nullptr, *b_sh_out_agx = nullptr, *b_sh_g_agx = nullptr;
    uint8_t *b_ids_agx = nullptr, *b_wts_agx = nullptr, *b_plan_agx = nullptr;

    check_cuda(cudaMalloc(&d_x, x_b), "d_x");
    check_cuda(cudaMalloc(&d_wr, wr_b), "d_wr");
    check_cuda(cudaMalloc(&d_wa, wa_b), "d_wa");
    check_cuda(cudaMalloc(&d_y_ref, y_b), "d_y_ref");
    check_cuda(cudaMalloc(&d_ya_ref, ya_b), "d_ya_ref");
    alloc_guarded(d_y_agx_v, b_y_agx, y_b, "d_y_agx");
    alloc_guarded(d_ya_agx_v, b_ya_agx, ya_b, "d_ya_agx");
    check_cuda(cudaMalloc(&d_wg, wgu_b), "d_wg");
    check_cuda(cudaMalloc(&d_wu, wgu_b), "d_wu");
    check_cuda(cudaMalloc(&d_wd, wdn_b), "d_wd");
    check_cuda(cudaMalloc(&d_xq, xq_b), "d_xq");
    check_cuda(cudaMalloc(&d_hq, hq_b), "d_hq");
    check_cuda(cudaMalloc(&d_sh_gate, shg_b), "d_sh_gate");
    check_cuda(cudaMalloc(&d_sh_up, shg_b), "d_sh_up");
    check_cuda(cudaMalloc(&d_sh_g_ref, ya_b), "d_sh_g_ref");
    check_cuda(cudaMalloc(&d_sh_out_ref, sho_b), "d_sh_out_ref");
    alloc_guarded(d_sh_g_agx_v, b_sh_g_agx, ya_b, "d_sh_g_agx");
    alloc_guarded(d_sh_out_agx_v, b_sh_out_agx, sho_b, "d_sh_out_agx");
    check_cuda(cudaMalloc(&d_ids_ref, ids_b), "d_ids_ref");
    check_cuda(cudaMalloc(&d_wts_ref, ids_b), "d_wts_ref");
    check_cuda(cudaMalloc(&d_res, kNE * 4u), "d_res");
    check_cuda(cudaMalloc(&d_plan_ref, plan_b), "d_plan_ref");
    check_cuda(cudaMalloc(&d_ctr, 16u), "d_ctr");
    check_cuda(cudaMalloc(&d_perr_ref, 16u), "d_perr_ref");
    check_cuda(cudaMalloc(&d_perr_agx, 16u), "d_perr_agx");
    alloc_guarded(d_ids_agx_v, b_ids_agx, ids_b, "d_ids_agx");
    alloc_guarded(d_wts_agx_v, b_wts_agx, ids_b, "d_wts_agx");
    alloc_guarded(d_plan_agx_v, b_plan_agx, plan_b, "d_plan_agx");
    check_cuda(cudaStreamSynchronize(st), "init sync");

    auto* d_y_agx      = static_cast<float*>(d_y_agx_v);
    auto* d_ya_agx     = static_cast<float*>(d_ya_agx_v);
    auto* d_sh_g_agx   = static_cast<float*>(d_sh_g_agx_v);
    auto* d_sh_out_agx = static_cast<float*>(d_sh_out_agx_v);
    auto* d_ids_agx    = static_cast<int32_t*>(d_ids_agx_v);
    auto* d_wts_agx    = static_cast<float*>(d_wts_agx_v);
    auto* d_plan_agx   = static_cast<int32_t*>(d_plan_agx_v);

    std::vector<float> h_x(static_cast<size_t>(kMaxTestT) * kN);
    std::vector<uint16_t> h_wr(static_cast<size_t>(kNE) * kN), h_wa(kN);
    std::vector<uint8_t> h_wg, h_wu, h_wd;
    fill_f32_adv(h_x, 5001u);
    fill_bf16_adv(h_wr, 5002u);
    fill_bf16_adv(h_wa, 5003u);
    fill_q8_0(h_wg, kFF, kN, 5004u);
    fill_q8_0(h_wu, kFF, kN, 5005u);
    fill_q8_0(h_wd, kN, kFF, 5006u);

    std::vector<int32_t> h_res(kNE);
    for (int e = 0; e < kNE; ++e) h_res[e] = (e * 37 + 11) % kNE;

    check_cuda(cudaMemcpyAsync(d_x, h_x.data(), x_b, cudaMemcpyHostToDevice, st), "h2d x");
    check_cuda(cudaMemcpyAsync(d_wr, h_wr.data(), wr_b, cudaMemcpyHostToDevice, st), "h2d wr");
    check_cuda(cudaMemcpyAsync(d_wa, h_wa.data(), wa_b, cudaMemcpyHostToDevice, st), "h2d wa");
    check_cuda(cudaMemcpyAsync(d_wg, h_wg.data(), wgu_b, cudaMemcpyHostToDevice, st), "h2d wg");
    check_cuda(cudaMemcpyAsync(d_wu, h_wu.data(), wgu_b, cudaMemcpyHostToDevice, st), "h2d wu");
    check_cuda(cudaMemcpyAsync(d_wd, h_wd.data(), wdn_b, cudaMemcpyHostToDevice, st), "h2d wd");
    check_cuda(cudaMemcpyAsync(d_res, h_res.data(), kNE * 4u, cudaMemcpyHostToDevice, st), "h2d res");
    for (int t0 = 0; t0 < kMaxTestT; t0 += strata::kernels::kVerifyMaxT) {
        const int nt = std::min(strata::kernels::kVerifyMaxT, kMaxTestT - t0);
        strata::kernels::native_quantize_q8_1(
            d_x + static_cast<size_t>(t0) * kN,
            static_cast<uint8_t*>(d_xq) + static_cast<size_t>(t0) * (kN / 32) * 36u,
            kN, nt, st);
    }
    check_cuda(cudaStreamSynchronize(st), "upload sync");

    // ---- Suite 2: bf16_router_aux_tc_l2hot_agx vs REAL upstream bf16_gemv_fp32_mmvf_multi_aux ----
    {
        const int fail0 = g_fail;
        const int router_Ts[] = {9, 12, 13, 15, 16, 24, 32};
        for (int T : router_Ts) {
            const size_t cy_b  = static_cast<size_t>(T) * kNE * 4u;
            const size_t cya_b = static_cast<size_t>(T) * 4u;
            check_cuda(cudaMemsetAsync(d_y_ref, 0x55, cy_b, st), "clr y_ref");
            check_cuda(cudaMemsetAsync(d_ya_ref, 0x55, cya_b, st), "clr ya_ref");
            check_cuda(cudaMemsetAsync(d_y_agx, 0xAA, cy_b, st), "clr y_agx");
            check_cuda(cudaMemsetAsync(d_ya_agx, 0xAA, cya_b, st), "clr ya_agx");

            // Upstream reference (L2_EVICT_LAST_HOT=0; upstream wide_lfuse_16_max_n caps at 16 even on WT=32)
            set_env_var("STRATA_L2_EVICT_LAST_HOT", "0");
            strata::agx::reset_env_for_tests();
            const int kUpstreamWide16Cap = std::min(16, strata::kernels::kVerifyMaxT);
            if (T <= kUpstreamWide16Cap) {
                const bool ok_ref = strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                    d_x, kN, d_wr, d_y_ref, kNE, kN, kNE, T, d_wa, d_ya_ref, 1, st);
                if (!ok_ref) {
                    std::fprintf(stderr, "[FAIL] upstream bf16_gemv_fp32_mmvf_multi_aux returned false T=%d\n", T);
                    ++g_fail;
                }
            } else {
                // Chunk in 8-aligned TC slices with nt > 8 (upstream TC triggers for nt > 8; e.g. T=24 -> [0..15] + [8..23]).
                for (int t0 = 0; t0 < T; t0 += 16) {
                    int call_t0 = t0;
                    int nt = std::min(16, T - t0);
                    if (nt <= 8 && T >= 16) {
                        call_t0 = T - 16;
                        nt = 16;
                    }
                    strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                        d_x + static_cast<size_t>(call_t0) * kN, kN, d_wr,
                        d_y_ref + static_cast<size_t>(call_t0) * kNE, kNE,
                        kN, kNE, nt, d_wa, d_ya_ref + call_t0, 1, st);
                }
            }

            // AGX L2::evict_last + T-tiled + fused aux CTA
            set_env_var("STRATA_L2_EVICT_LAST_HOT", "1");
            strata::agx::reset_env_for_tests();
            bool ok_agx = false;
            if (T <= kUpstreamWide16Cap) {
                // Route through real upstream hook in native_bf16.cu!
                ok_agx = strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                    d_x, kN, d_wr, d_y_agx, kNE, kN, kNE, T, d_wa, d_ya_agx, 1, st);
            } else {
                ok_agx = strata::agx::cuda::try_bf16_router_aux_tc_l2hot_agx(
                    d_x, kN, d_wr, d_y_agx, kNE, d_wa, d_ya_agx, 1, kN, kNE, T, st);
            }
            if (!ok_agx) {
                std::fprintf(stderr, "[FAIL] bf16_router_aux_tc_l2hot_agx failed T=%d\n", T);
                ++g_fail;
            }
            check_cuda(cudaStreamSynchronize(st), "sync router tc");

            std::vector<float> gr(static_cast<size_t>(T) * kNE), ga(static_cast<size_t>(T) * kNE);
            std::vector<float> gar(T), gaa(T);
            check_cuda(cudaMemcpy(gr.data(), d_y_ref, cy_b, cudaMemcpyDeviceToHost), "d2h yr");
            check_cuda(cudaMemcpy(ga.data(), d_y_agx, cy_b, cudaMemcpyDeviceToHost), "d2h ya");
            check_cuda(cudaMemcpy(gar.data(), d_ya_ref, cya_b, cudaMemcpyDeviceToHost), "d2h yar");
            check_cuda(cudaMemcpy(gaa.data(), d_ya_agx, cya_b, cudaMemcpyDeviceToHost), "d2h yaa");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "bf16_router_tc_y_T%d", T);
            bytes_equal_f32(gr.data(), ga.data(), cy_b, lbl);
            std::snprintf(lbl, sizeof lbl, "bf16_router_tc_aux_T%d", T);
            bytes_equal_f32(gar.data(), gaa.data(), cya_b, lbl);
        }
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 2: bf16_router_aux_tc_l2hot_agx (T=9,12,13,15,16,24,32): y & y_aux memcmp == 0!\n");
        }
    }

    // ---- Suite 3: sh_gu_swiglu + 32-row sh_down_q8_tc_w64_l2hot_agx vs REAL upstream shared_expert_multi ----
    {
        const int fail0 = g_fail;
        strata::kernels::shared_expert_set_native_bf16(true);
        strata::kernels::NativeSharedWeights nw{};
        nw.gate_type = 8; nw.up_type = 8; nw.down_type = 8;
        nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd;
        nw.q8_1 = d_hq; nw.x_q8_1 = d_xq;

        const int sh_Ts[] = {9, 12, 13, 15, 16, 24, 32};
        for (int T : sh_Ts) {
            for (bool do_gate : {false, true}) {
                const size_t co_b = static_cast<size_t>(T) * kN * 4u;
                const size_t cg_b = static_cast<size_t>(T) * 4u;
                check_cuda(cudaMemsetAsync(d_sh_out_ref, 0x55, co_b, st), "clr sho_ref");
                check_cuda(cudaMemsetAsync(d_sh_out_agx, 0xAA, co_b, st), "clr sho_agx");
                check_cuda(cudaMemsetAsync(d_sh_g_ref, 0x55, cg_b, st), "clr shg_ref");
                check_cuda(cudaMemsetAsync(d_sh_g_agx, 0xAA, cg_b, st), "clr shg_agx");

                // Upstream sh_w64_tc reference (L2_EVICT_LAST_HOT=0)
                set_env_var("STRATA_L2_EVICT_LAST_HOT", "0");
                strata::agx::reset_env_for_tests();
                const int lfuse = do_gate ? 0 : 1;
                if (T <= strata::kernels::kVerifyMaxT) {
                    strata::kernels::shared_expert_multi(
                        T, d_x, nullptr, nw, d_wa, d_sh_gate, d_sh_up, d_sh_g_ref, d_sh_out_ref,
                        kN, kFF, st, d_xq, lfuse);
                } else {
                    // Keep every slice 8-aligned with nt > 8 so upstream stays on sh_w64_tc (not dp4a MMVQ).
                    for (int t0 = 0; t0 < T; t0 += 16) {
                        int call_t0 = t0;
                        int nt = std::min(16, T - t0);
                        if (nt <= 8 && T >= 16) {
                            call_t0 = T - 16;
                            nt = 16;
                        }
                        strata::kernels::NativeSharedWeights nw_sub = nw;
                        nw_sub.q8_1 = static_cast<uint8_t*>(d_hq) + static_cast<size_t>(call_t0) * (kFF / 32) * 36u;
                        const void* xq_sub = static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(call_t0) * (kN / 32) * 36u;
                        strata::kernels::shared_expert_multi(
                            nt, d_x + static_cast<size_t>(call_t0) * kN, nullptr, nw_sub, d_wa,
                            d_sh_gate, d_sh_up, d_sh_g_ref + call_t0, d_sh_out_ref + static_cast<size_t>(call_t0) * kN,
                            kN, kFF, st, xq_sub, lfuse);
                    }
                }

                // AGX L2::evict_last + 32-row 128-SM sh_down
                set_env_var("STRATA_L2_EVICT_LAST_HOT", "1");
                strata::agx::reset_env_for_tests();
                if (T <= strata::kernels::kVerifyMaxT) {
                    // Route through real upstream hook in shared_expert.cu!
                    strata::kernels::shared_expert_multi(
                        T, d_x, nullptr, nw, d_wa, d_sh_gate, d_sh_up, d_sh_g_agx, d_sh_out_agx,
                        kN, kFF, st, d_xq, lfuse);
                } else {
                    const bool ok = strata::agx::cuda::try_sh_w64_tc_l2hot_agx(
                        d_wg, d_wu, d_wd, d_xq, d_hq,
                        do_gate ? d_x : nullptr, do_gate ? d_wa : nullptr, do_gate ? d_sh_g_agx : nullptr,
                        d_sh_out_agx, kN, kFF, T, do_gate, st);
                    if (!ok) {
                        std::fprintf(stderr, "[FAIL] try_sh_w64_tc_l2hot_agx failed T=%d gate=%d\n", T, do_gate ? 1 : 0);
                        ++g_fail;
                    }
                }
                check_cuda(cudaStreamSynchronize(st), "sync sh_w64");

                std::vector<float> gor(static_cast<size_t>(T) * kN), goa(static_cast<size_t>(T) * kN);
                check_cuda(cudaMemcpy(gor.data(), d_sh_out_ref, co_b, cudaMemcpyDeviceToHost), "d2h shor");
                check_cuda(cudaMemcpy(goa.data(), d_sh_out_agx, co_b, cudaMemcpyDeviceToHost), "d2h shoa");
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "sh_w64_out_T%d_gate%d", T, do_gate ? 1 : 0);
                bytes_equal_f32(gor.data(), goa.data(), co_b, lbl);
                if (do_gate) {
                    std::vector<float> ggr(T), gga(T);
                    check_cuda(cudaMemcpy(ggr.data(), d_sh_g_ref, cg_b, cudaMemcpyDeviceToHost), "d2h shgr");
                    check_cuda(cudaMemcpy(gga.data(), d_sh_g_agx, cg_b, cudaMemcpyDeviceToHost), "d2h shga");
                    std::snprintf(lbl, sizeof lbl, "sh_w64_g_T%d", T);
                    bytes_equal_f32(ggr.data(), gga.data(), cg_b, lbl);
                }
            }
        }
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 3: sh_gu_swiglu + 32-row 128-SM sh_down_q8_tc_w64_l2hot_agx (T=9..32, gated & ungated): memcmp == 0!\n");
        }
    }

    // ---- Suite 4: router_gemv_and_plan_256x8_l2hot_agx vs REAL upstream router_gemv_and_plan_256x8 ----
    {
        const int fail0 = g_fail;
        const int rf_Ts[] = {1, 5, 6, 7, 8};
        const uint8_t* fake_cache = reinterpret_cast<const uint8_t*>(0x10000000ull);
        for (int T : rf_Ts) {
            for (bool do_plan : {false, true}) {
                for (bool with_aux : {false, true}) {
                    const size_t cy_b  = static_cast<size_t>(T) * kNE * 4u;
                    const size_t cya_b = static_cast<size_t>(T) * 4u;
                    const size_t ci_b  = static_cast<size_t>(T) * 8u * 4u;

                    check_cuda(cudaMemsetAsync(d_ctr, 0, 16u, st), "z ctr");
                    check_cuda(cudaMemsetAsync(d_perr_ref, 0, 16u, st), "z perr_r");
                    check_cuda(cudaMemsetAsync(d_perr_agx, 0, 16u, st), "z perr_a");
                    check_cuda(cudaMemsetAsync(d_y_ref, 0x55, cy_b, st), "clr yr");
                    check_cuda(cudaMemsetAsync(d_y_agx, 0xAA, cy_b, st), "clr ya");
                    check_cuda(cudaMemsetAsync(d_ya_ref, 0x55, cya_b, st), "clr yar");
                    check_cuda(cudaMemsetAsync(d_ya_agx, 0xAA, cya_b, st), "clr yaa");
                    check_cuda(cudaMemsetAsync(d_plan_ref, 0, plan_b, st), "z pr");
                    check_cuda(cudaMemsetAsync(d_plan_agx, 0, plan_b, st), "z pa");

                    // Upstream reference
                    set_env_var("STRATA_L2_EVICT_LAST_HOT", "0");
                    strata::agx::reset_env_for_tests();
                    const bool ok_r = strata::kernels::router_gemv_and_plan_256x8(
                        d_x, kN, d_wr, d_y_ref, kNE,
                        with_aux ? d_wa : nullptr, with_aux ? d_ya_ref : nullptr, 1,
                        d_ids_ref, d_wts_ref, T, do_plan,
                        do_plan ? d_res : nullptr, fake_cache, nullptr, 4096ll,
                        do_plan ? d_plan_ref : nullptr, kCapX, d_perr_ref, d_ctr, st);
                    if (!ok_r) {
                        std::fprintf(stderr, "[FAIL] upstream router_gemv_and_plan_256x8 returned false T=%d\n", T);
                        ++g_fail;
                    }

                    // AGX L2::evict_last hook (through real upstream verify_kernels.cu!)
                    set_env_var("STRATA_L2_EVICT_LAST_HOT", "1");
                    strata::agx::reset_env_for_tests();
                    const bool ok_a = strata::kernels::router_gemv_and_plan_256x8(
                        d_x, kN, d_wr, d_y_agx, kNE,
                        with_aux ? d_wa : nullptr, with_aux ? d_ya_agx : nullptr, 1,
                        d_ids_agx, d_wts_agx, T, do_plan,
                        do_plan ? d_res : nullptr, fake_cache, nullptr, 4096ll,
                        do_plan ? d_plan_agx : nullptr, kCapX, d_perr_agx, d_ctr, st);
                    if (!ok_a) {
                        std::fprintf(stderr, "[FAIL] agx router_gemv_and_plan_256x8 returned false T=%d\n", T);
                        ++g_fail;
                    }
                    check_cuda(cudaStreamSynchronize(st), "sync router fused");

                    std::vector<float> yr(static_cast<size_t>(T) * kNE), ya(static_cast<size_t>(T) * kNE);
                    std::vector<int32_t> ir(static_cast<size_t>(T) * 8u), ia(static_cast<size_t>(T) * 8u);
                    std::vector<float> wr(static_cast<size_t>(T) * 8u), wa(static_cast<size_t>(T) * 8u);
                    check_cuda(cudaMemcpy(yr.data(), d_y_ref, cy_b, cudaMemcpyDeviceToHost), "d2h yr");
                    check_cuda(cudaMemcpy(ya.data(), d_y_agx, cy_b, cudaMemcpyDeviceToHost), "d2h ya");
                    check_cuda(cudaMemcpy(ir.data(), d_ids_ref, ci_b, cudaMemcpyDeviceToHost), "d2h ir");
                    check_cuda(cudaMemcpy(ia.data(), d_ids_agx, ci_b, cudaMemcpyDeviceToHost), "d2h ia");
                    check_cuda(cudaMemcpy(wr.data(), d_wts_ref, ci_b, cudaMemcpyDeviceToHost), "d2h wr");
                    check_cuda(cudaMemcpy(wa.data(), d_wts_agx, ci_b, cudaMemcpyDeviceToHost), "d2h wa");
                    char lbl[80];
                    std::snprintf(lbl, sizeof lbl, "rf256x8_y_T%d_p%d_a%d", T, do_plan ? 1 : 0, with_aux ? 1 : 0);
                    bytes_equal_f32(yr.data(), ya.data(), cy_b, lbl);
                    std::snprintf(lbl, sizeof lbl, "rf256x8_ids_T%d_p%d_a%d", T, do_plan ? 1 : 0, with_aux ? 1 : 0);
                    bytes_equal_raw(ir.data(), ia.data(), ci_b, lbl);
                    std::snprintf(lbl, sizeof lbl, "rf256x8_wts_T%d_p%d_a%d", T, do_plan ? 1 : 0, with_aux ? 1 : 0);
                    bytes_equal_f32(wr.data(), wa.data(), ci_b, lbl);
                    if (with_aux) {
                        std::vector<float> yar(T), yaa(T);
                        check_cuda(cudaMemcpy(yar.data(), d_ya_ref, cya_b, cudaMemcpyDeviceToHost), "d2h yar");
                        check_cuda(cudaMemcpy(yaa.data(), d_ya_agx, cya_b, cudaMemcpyDeviceToHost), "d2h yaa");
                        std::snprintf(lbl, sizeof lbl, "rf256x8_aux_T%d_p%d", T, do_plan ? 1 : 0);
                        bytes_equal_f32(yar.data(), yaa.data(), cya_b, lbl);
                    }
                    if (do_plan) {
                        std::vector<uint8_t> pr(plan_b), pa(plan_b);
                        check_cuda(cudaMemcpy(pr.data(), d_plan_ref, plan_b, cudaMemcpyDeviceToHost), "d2h pr");
                        check_cuda(cudaMemcpy(pa.data(), d_plan_agx, plan_b, cudaMemcpyDeviceToHost), "d2h pa");
                        std::snprintf(lbl, sizeof lbl, "rf256x8_plan_T%d_a%d", T, with_aux ? 1 : 0);
                        bytes_equal_raw(pr.data(), pa.data(), plan_b, lbl);
                    }
                }
            }
        }
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 4: router_gemv_and_plan_256x8_l2hot_agx (T=1,5,6,7,8, plan/noplan, aux/noaux): memcmp == 0!\n");
        }
    }

    // ---- Suite 5: Dual 4 KiB 0xDEADBEEF Guard Canaries ----
    {
        const int fail0 = g_fail;
        check_guarded(b_y_agx, y_b, "d_y_agx");
        check_guarded(b_ya_agx, ya_b, "d_ya_agx");
        check_guarded(b_sh_g_agx, ya_b, "d_sh_g_agx");
        check_guarded(b_sh_out_agx, sho_b, "d_sh_out_agx");
        check_guarded(b_ids_agx, ids_b, "d_ids_agx");
        check_guarded(b_wts_agx, ids_b, "d_wts_agx");
        check_guarded(b_plan_agx, plan_b, "d_plan_agx");
        if (g_fail == fail0) {
            std::printf("[PASS] Suite 5: Dual 4 KiB 0xDEADBEEF guard canaries intact across all odd-tail tests\n");
        }
    }

    // ---- Suite 6: Cold-L2 ABBA Latency Micro-Benchmark Receipt on Solo GPU (<= 200 MiB VRAM) ----
    {
        constexpr size_t kFlushBytes = 128ull << 20;  // 128 MiB > 72 MiB AD102 L2
        uint4* d_flush = nullptr;
        if (cudaMalloc(&d_flush, kFlushBytes) == cudaSuccess) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            check_cuda(cudaEventCreate(&ev0), "ev0");
            check_cuda(cudaEventCreate(&ev1), "ev1");

            strata::kernels::NativeSharedWeights nw{};
            nw.gate_type = 8; nw.up_type = 8; nw.down_type = 8;
            nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd;
            nw.q8_1 = d_hq; nw.x_q8_1 = d_xq;

            auto time_router_us = [&](bool l2hot) -> float {
                set_env_var("STRATA_L2_EVICT_LAST_HOT", l2hot ? "1" : "0");
                strata::agx::reset_env_for_tests();
                constexpr int kIters = 20;
                float total_ms = 0.0f;
                for (int it = 0; it < kIters; ++it) {
                    l2_flush_sweep_kernel<<<256u, 256u, 0, st>>>(d_flush, kFlushBytes / 16u, static_cast<uint32_t>(it));
                    check_cuda(cudaEventRecord(ev0, st), "r ev0");
                    strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                        d_x, kN, d_wr, d_y_agx, kNE, kN, kNE, 16, d_wa, d_ya_agx, 1, st);
                    check_cuda(cudaEventRecord(ev1, st), "r ev1");
                    check_cuda(cudaEventSynchronize(ev1), "r sync");
                    float ms = 0.0f;
                    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "r elapsed");
                    total_ms += ms;
                }
                return (total_ms / kIters) * 1000.0f;
            };

            auto time_shexp_us = [&](bool l2hot) -> float {
                set_env_var("STRATA_L2_EVICT_LAST_HOT", l2hot ? "1" : "0");
                strata::agx::reset_env_for_tests();
                constexpr int kIters = 20;
                float total_ms = 0.0f;
                for (int it = 0; it < kIters; ++it) {
                    l2_flush_sweep_kernel<<<256u, 256u, 0, st>>>(d_flush, kFlushBytes / 16u, static_cast<uint32_t>(it + 100));
                    check_cuda(cudaEventRecord(ev0, st), "s ev0");
                    strata::kernels::shared_expert_multi(
                        16, d_x, nullptr, nw, d_wa, d_sh_gate, d_sh_up, d_sh_g_agx, d_sh_out_agx,
                        kN, kFF, st, d_xq, 0);
                    check_cuda(cudaEventRecord(ev1, st), "s ev1");
                    check_cuda(cudaEventSynchronize(ev1), "s sync");
                    float ms = 0.0f;
                    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "s elapsed");
                    total_ms += ms;
                }
                return (total_ms / kIters) * 1000.0f;
            };

            const float r_a1 = time_router_us(false), r_b1 = time_router_us(true);
            const float r_b2 = time_router_us(true),  r_a2 = time_router_us(false);
            const float r_a = 0.5f * (r_a1 + r_a2), r_b = 0.5f * (r_b1 + r_b2);

            const float s_a1 = time_shexp_us(false), s_b1 = time_shexp_us(true);
            const float s_b2 = time_shexp_us(true),  s_a2 = time_shexp_us(false);
            const float s_a = 0.5f * (s_a1 + s_a2), s_b = 0.5f * (s_b1 + s_b2);

            std::printf("[ABBA Cold-L2 T=16] router+aux: A=%.2f us (%.2f/%.2f) vs B(l2hot)=%.2f us (%.2f/%.2f) -> %.2fx\n",
                        r_a, r_a1, r_a2, r_b, r_b1, r_b2, r_b > 0.0f ? (r_a / r_b) : 0.0f);
            std::printf("[ABBA Cold-L2 T=16] sh_w64_tc:  A=%.2f us (%.2f/%.2f) vs B(l2hot)=%.2f us (%.2f/%.2f) -> %.2fx\n",
                        s_a, s_a1, s_a2, s_b, s_b1, s_b2, s_b > 0.0f ? (s_a / s_b) : 0.0f);

            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaFree(d_flush);
        } else {
            (void) cudaGetLastError();
        }
    }

    set_env_var("STRATA_L2_EVICT_LAST_HOT", "0");
    strata::agx::reset_env_for_tests();

    cudaFree(b_plan_agx); cudaFree(b_wts_agx); cudaFree(b_ids_agx);
    cudaFree(d_perr_agx); cudaFree(d_perr_ref); cudaFree(d_ctr);
    cudaFree(d_plan_ref); cudaFree(d_res); cudaFree(d_wts_ref); cudaFree(d_ids_ref);
    cudaFree(b_sh_out_agx); cudaFree(b_sh_g_agx);
    cudaFree(d_sh_out_ref); cudaFree(d_sh_g_ref); cudaFree(d_sh_up); cudaFree(d_sh_gate);
    cudaFree(d_hq); cudaFree(d_xq); cudaFree(d_wd); cudaFree(d_wu); cudaFree(d_wg);
    cudaFree(b_ya_agx); cudaFree(b_y_agx);
    cudaFree(d_ya_ref); cudaFree(d_y_ref); cudaFree(d_wa); cudaFree(d_wr); cudaFree(d_x);
    cudaStreamDestroy(st);

    if (g_fail == 0) {
        std::printf("[PASS] ALL AD102 L2 PERSIST & L2::EVICT_LAST HOT KERNEL 0-ULP TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
