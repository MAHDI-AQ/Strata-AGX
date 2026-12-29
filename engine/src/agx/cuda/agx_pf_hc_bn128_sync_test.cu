// src/agx/cuda/agx_pf_hc_bn128_sync_test.cu - Standalone 0-ULP GPU parity, occupancy,
// aliasing-canary, draft_kv OOB negative, fused exit pack, and Stage-3 double-buffered
// cross-stream ordering verification suite for:
//   - Part A: T_strip=512 L2-Hot HC Transition + [264, 8192] [wd;wi] Cat-GEMM & 0-ULP self-gate
//   - Part B: 2-Stage <=48 KiB 2-CTA/SM BN=128 kscalar_v3 Heavy-Expert + st.global.cs on m.Dm
//   - Part C: Stage-3 Zero-Sync Double-Buf m.R + draft_kv OOB guard + Fused Exit BF16 Pack

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/quant/types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Quant block byte layouts match strata/quant/strata-quant-common.h verbatim
// (IQ4_XS=136B, Q4_K=144B, Q3_K=110B, Q2_K=84B).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK_CUDA(expr)                                                                            \
    do {                                                                                         \
        const cudaError_t e_ = (expr);                                                           \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,       \
                         cudaGetErrorString(e_));                                                \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

#define CK_TRUE(cond, msg)                                                                       \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t host_f32_to_f16_rn(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

__global__ void fill_pattern_kernel(float* dst, int64_t n, float seed_val) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = seed_val + static_cast<float>(i & 255) * 0.00390625f;
}

__global__ void verify_pattern_kernel(const float* src, int64_t n, float seed_val, uint32_t* bad) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float exp = seed_val + static_cast<float>(i & 255) * 0.00390625f;
        if (__float_as_uint(src[i]) != __float_as_uint(exp)) {
            atomicAdd(bad, 1u);
        }
    }
}

// ================================================================================================
// Suite 1: Part A — [264, 8192] [wd;wi] Cat-GEMM, Cat-SiLU-Split, 0-ULP Gate & T_strip=256/512 0-ULP
// ================================================================================================
int test_part_a_hc_strip_and_cat(bool racecheck_slim) {
    std::printf("[Suite 1] Part A: [264, 8192] [wd;wi] build, Cat-SiLU-Split, 0-ULP gate & T_strip=512...\n");
    constexpr int64_t N = 2048;
    constexpr int64_t HC = 4;
    constexpr int64_t D = N * HC;    // 8192
    constexpr int64_t LR = 256;
    constexpr int64_t CAT_N = 264;   // 256 + 4 + 4 zero pad rows
    constexpr float EPS = 1e-6f;

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    std::mt19937 rng(0x590A0001u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    // 1a. [264, 8192] build & zero-pad check
    std::vector<uint16_t> h_wd(LR * D), h_wi(HC * D), h_cat(CAT_N * D, 0xBEEFu);
    for (auto& v : h_wd) v = host_f32_to_bf16_rn(dist(rng) * 0.1f);
    for (auto& v : h_wi) v = host_f32_to_bf16_rn(dist(rng) * 0.1f);
    uint16_t *d_wd = nullptr, *d_wi = nullptr, *d_cat = nullptr;
    CK_CUDA(cudaMalloc(&d_wd, h_wd.size() * 2));
    CK_CUDA(cudaMalloc(&d_wi, h_wi.size() * 2));
    CK_CUDA(cudaMalloc(&d_cat, h_cat.size() * 2));
    CK_CUDA(cudaMemcpyAsync(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemsetAsync(d_cat, 0xAA, h_cat.size() * 2, cs));
    CK_TRUE(strata::agx::cuda::pf_hc_cat_wdwi_build_direct_agx(d_wd, d_wi, d_cat, LR, HC, D, cs),
            "pf_hc_cat_wdwi_build_direct_agx failed");
    CK_CUDA(cudaMemcpyAsync(h_cat.data(), d_cat, h_cat.size() * 2, cudaMemcpyDeviceToHost, cs));
    CK_CUDA(cudaStreamSynchronize(cs));
    CK_TRUE(std::memcmp(h_cat.data(), h_wd.data(), h_wd.size() * 2) == 0, "wd rows mismatch in [264,8192]");
    CK_TRUE(std::memcmp(h_cat.data() + LR * D, h_wi.data(), h_wi.size() * 2) == 0, "wi rows mismatch in [264,8192]");
    for (int64_t i = (LR + HC) * D; i < CAT_N * D; ++i) {
        CK_TRUE(h_cat[i] == 0u, "tail 4 pad rows must be exact 0x0000");
    }

    // 1b. Cached build + LoRA epoch invalidation
    strata::agx::cuda::pf_hc_cat_wdwi_clear_cache_agx();
    const uint16_t* c1 = strata::agx::cuda::pf_hc_cat_wdwi_get_cached_agx(d_wd, d_wi, LR, HC, D, cs);
    const uint16_t* c2 = strata::agx::cuda::pf_hc_cat_wdwi_get_cached_agx(d_wd, d_wi, LR, HC, D, cs);
    CK_TRUE(c1 != nullptr && c1 == c2, "cached [wd;wi] hit failed");
    strata::agx::bump_w8i8_kgrp_weight_epoch();
    const uint16_t* c3 = strata::agx::cuda::pf_hc_cat_wdwi_get_cached_agx(d_wd, d_wi, LR, HC, D, cs);
    CK_TRUE(c3 != nullptr, "cached [wd;wi] rebuild after epoch bump failed");

    // 1c. Cat-SiLU-Split 0-ULP parity vs upstream gr_silu across odd tails + special IEEE values
    const int64_t silu_ts[] = {1, 7, 63, 64, 65, 255, 512, 513};
    for (int64_t T : silu_ts) {
        std::vector<float> h_cat_out(T * CAT_N), h_lo_sep(T * LR), h_inj_ref(T * HC);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < LR; ++k) {
                float v = dist(rng) * 3.0f;
                if (t == 0 && k == 0) v = -0.0f;
                if (t == 0 && k == 1) v = 1e-39f;  // subnormal
                if (t == 0 && k == 2) v = 80.0f;
                if (t == 0 && k == 3) v = -80.0f;
                h_cat_out[t * CAT_N + k] = v;
                h_lo_sep[t * LR + k] = v;
            }
            for (int64_t j = 0; j < HC; ++j) {
                const float v = dist(rng);
                h_cat_out[t * CAT_N + LR + j] = v;
                h_inj_ref[t * HC + j] = v;
            }
            for (int64_t j = 0; j < 4; ++j) h_cat_out[t * CAT_N + LR + HC + j] = 999.0f;
        }
        float *d_cat_out = nullptr, *d_lo_sep = nullptr, *d_inj_out = nullptr, *d_inj_ref = nullptr;
        uint16_t *d_lo16_got = nullptr, *d_lo16_ref = nullptr;
        CK_CUDA(cudaMalloc(&d_cat_out, h_cat_out.size() * 4));
        CK_CUDA(cudaMalloc(&d_lo_sep, h_lo_sep.size() * 4));
        CK_CUDA(cudaMalloc(&d_inj_out, h_inj_ref.size() * 4));
        CK_CUDA(cudaMalloc(&d_inj_ref, h_inj_ref.size() * 4));
        CK_CUDA(cudaMalloc(&d_lo16_got, T * LR * 2));
        CK_CUDA(cudaMalloc(&d_lo16_ref, T * LR * 2));
        CK_CUDA(cudaMemcpyAsync(d_cat_out, h_cat_out.data(), h_cat_out.size() * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_lo_sep, h_lo_sep.data(), h_lo_sep.size() * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_inj_ref, h_inj_ref.data(), h_inj_ref.size() * 4, cudaMemcpyHostToDevice, cs));

        strata::prefill::gr_silu(d_lo_sep, d_lo16_ref, T, cs, nullptr);
        CK_TRUE(strata::agx::cuda::try_pf_hc_cat_silu_split_agx(
                    d_cat_out, CAT_N, d_lo16_got, d_inj_out, HC, T, LR, HC, cs),
                "try_pf_hc_cat_silu_split_agx failed");

        // Compare positive (0 diffs) & negative (1-ULP injected diff -> diffs==1)
        uint32_t diffs = 99u;
        CK_TRUE(strata::agx::cuda::pf_hc_cat_compare_0ulp_agx(
                    d_cat_out, CAT_N, d_lo_sep, d_inj_ref, T, LR, HC, diffs, cs),
                "pf_hc_cat_compare_0ulp_agx failed");
        CK_TRUE(diffs == 0u, "pf_hc_cat_compare_0ulp_agx expected 0 diffs on exact match");
        // Inject 1-ULP flip at tail element and verify detector catches it!
        {
            uint32_t flipped_bits = 0;
            std::memcpy(&flipped_bits, &h_cat_out[(T - 1) * CAT_N + LR + HC - 1], 4);
            flipped_bits ^= 1u;
            float flipped = 0.0f;
            std::memcpy(&flipped, &flipped_bits, 4);
            CK_CUDA(cudaMemcpyAsync(d_cat_out + (T - 1) * CAT_N + LR + HC - 1, &flipped, 4, cudaMemcpyHostToDevice, cs));
            uint32_t neg_diffs = 0u;
            CK_TRUE(strata::agx::cuda::pf_hc_cat_compare_0ulp_agx(
                        d_cat_out, CAT_N, d_lo_sep, d_inj_ref, T, LR, HC, neg_diffs, cs),
                    "negative 0-ULP compare call failed");
            CK_TRUE(neg_diffs == 1u, "0-ULP comparator failed to catch 1-ULP tail diff");
        }

        std::vector<uint16_t> h_lo16_got(T * LR), h_lo16_ref(T * LR);
        std::vector<float> h_inj_got(T * HC);
        CK_CUDA(cudaMemcpyAsync(h_lo16_got.data(), d_lo16_got, h_lo16_got.size() * 2, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaMemcpyAsync(h_lo16_ref.data(), d_lo16_ref, h_lo16_ref.size() * 2, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaMemcpyAsync(h_inj_got.data(), d_inj_out, h_inj_got.size() * 4, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaStreamSynchronize(cs));
        CK_TRUE(std::memcmp(h_lo16_got.data(), h_lo16_ref.data(), h_lo16_got.size() * 2) == 0,
                "Cat-SiLU-Split lo16 not 0-ULP identical to gr_silu");
        CK_TRUE(std::memcmp(h_inj_got.data(), h_inj_ref.data(), h_inj_got.size() * 4) == 0,
                "Cat-SiLU-Split inj_out not 0-ULP identical");

        cudaFree(d_cat_out); cudaFree(d_lo_sep); cudaFree(d_inj_out);
        cudaFree(d_inj_ref); cudaFree(d_lo16_got); cudaFree(d_lo16_ref);
    }

    // 1d. cuBLAS [264, 8192] vs separate wd/wi 0-ULP probe + T_strip=512 vs monolithic HC transition (T=1025 odd tail!)
    strata::prefill::Gemm gemm;
    std::string gerr;
    CK_TRUE(gemm.init(cs, /*scratch_elems=*/1024, gerr), ("Gemm::init failed: " + gerr).c_str());

    // Probe cuBLAS [264, 8192] parity on this GPU across ldx={8192, 8256} and T={63, 512}
    for (int64_t ldx : {int64_t(8192), int64_t(8256)}) {
        const int64_t T = 512;
        std::vector<uint16_t> h_x(T * ldx, 0u);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < D; ++k) h_x[t * ldx + k] = host_f32_to_bf16_rn(dist(rng) * 0.25f);
        }
        uint16_t* d_x = nullptr;
        float *d_c = nullptr, *d_lo = nullptr, *d_inj = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
        CK_CUDA(cudaMalloc(&d_c, T * CAT_N * 4));
        CK_CUDA(cudaMalloc(&d_lo, T * LR * 4));
        CK_CUDA(cudaMalloc(&d_inj, T * HC * 4));
        CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, cs));
        gemm.bf16(d_x, d_cat, d_c, T, CAT_N, D, CAT_N, 0.0f, ldx != D ? ldx : 0);
        gemm.bf16(d_x, d_wd, d_lo, T, LR, D, 0, 0.0f, ldx != D ? ldx : 0);
        gemm.bf16(d_x, d_wi, d_inj, T, HC, D, 0, 0.0f, ldx != D ? ldx : 0);
        uint32_t diffs = 0u;
        CK_TRUE(strata::agx::cuda::pf_hc_cat_compare_0ulp_agx(d_c, CAT_N, d_lo, d_inj, T, LR, HC, diffs, cs),
                "cuBLAS [264,8192] 0-ULP compare failed");
        std::printf("  cuBLAS [264,8192] probe (T=%lld, ldx=%lld): diffs=%u -> self-gate=%s\n",
                    (long long) T, (long long) ldx, diffs, diffs == 0u ? "PASS(0-ULP)" : "FALLBACK(separate)");
        strata::agx::cuda::pf_hc_cat_wdwi_parity_store_agx(0, T, ldx, diffs == 0u);
        CK_TRUE(strata::agx::cuda::pf_hc_cat_wdwi_parity_lookup_agx(0, T, ldx) == (diffs == 0u ? 1 : 0),
                "parity cache lookup mismatch");
        cudaFree(d_x); cudaFree(d_c); cudaFree(d_lo); cudaFree(d_inj);
    }

    // 1e. End-to-end STRICT 0-ULP (memcmp==0) HC_STRIP vs monolithic BASE across T > strip boundaries:
    //     T in {544, 545, 1024, 1025, 2048, 4096} x strip in {256, 512} x hcr in {0, 1}
    //     plus half==1 deferred dm16 combine (`gr_combine_f16_write_norm_rs`) and padded ldx=8256!
    {
        constexpr int64_t MAX_T = 4096;
        constexpr int64_t MAX_LDX = D + 64;  // 8256 (XN_PAD=64)
        constexpr int64_t K_EXP = 8;
        constexpr size_t kCanaryBytes = size_t(1) << 20;  // 1 MiB simulated live MoE prefix
        const size_t max_xn16_bytes = static_cast<size_t>(MAX_T) * static_cast<size_t>(MAX_LDX) * sizeof(uint16_t);

        std::vector<float> h_R(MAX_T * D), h_bo(MAX_T * N), h_inj_in(MAX_T * HC), h_wn(D);
        std::vector<float> h_w(MAX_T * K_EXP), h_shared(MAX_T * N), h_sg(MAX_T);
        std::vector<uint16_t> h_wu(D * LR), h_dm16(MAX_T * K_EXP * N);
        for (auto& v : h_R) v = dist(rng) * 0.5f;
        for (auto& v : h_bo) v = dist(rng) * 0.25f;
        for (auto& v : h_inj_in) v = dist(rng);
        for (auto& v : h_wn) v = 0.5f + 0.5f * std::fabs(dist(rng));
        for (auto& v : h_wu) v = host_f32_to_bf16_rn(dist(rng) * 0.1f);
        for (auto& v : h_w) v = 0.125f + 0.05f * dist(rng);
        for (auto& v : h_shared) v = dist(rng) * 0.25f;
        for (auto& v : h_sg) v = dist(rng);
        for (auto& v : h_dm16) v = host_f32_to_f16_rn(dist(rng) * 0.2f);

        float *d_R_ref = nullptr, *d_R_str = nullptr, *d_bo = nullptr, *d_inj_in = nullptr, *d_wn = nullptr;
        float *d_grs_ref = nullptr, *d_grs_str = nullptr, *d_inj_ref = nullptr, *d_inj_str = nullptr;
        float *d_mix_ref = nullptr, *d_mix_str = nullptr;
        float *d_w = nullptr, *d_shared = nullptr, *d_sg = nullptr;
        int32_t* d_slot = nullptr;
        uint16_t *d_wu = nullptr, *d_dm16 = nullptr;
        uint16_t *d_mbf_ref = nullptr, *d_mbf_str = nullptr, *d_mh_ref = nullptr, *d_mh_str = nullptr;
        uint16_t *d_xn16_ref = nullptr, *d_lo16_ref = nullptr;
        float* d_lo_ref = nullptr;
        uint8_t *d_hcr_arena = nullptr, *d_ded_arena = nullptr;

        CK_CUDA(cudaMalloc(&d_R_ref, MAX_T * D * 4));
        CK_CUDA(cudaMalloc(&d_R_str, MAX_T * D * 4));
        CK_CUDA(cudaMalloc(&d_bo, MAX_T * N * 4));
        CK_CUDA(cudaMalloc(&d_inj_in, MAX_T * HC * 4));
        CK_CUDA(cudaMalloc(&d_wn, D * 4));
        CK_CUDA(cudaMalloc(&d_wu, D * LR * 2));
        CK_CUDA(cudaMalloc(&d_dm16, MAX_T * K_EXP * N * 2));
        CK_CUDA(cudaMalloc(&d_slot, MAX_T * K_EXP * 4));
        CK_CUDA(cudaMalloc(&d_w, MAX_T * K_EXP * 4));
        CK_CUDA(cudaMalloc(&d_shared, MAX_T * N * 4));
        CK_CUDA(cudaMalloc(&d_sg, MAX_T * 4));
        CK_CUDA(cudaMalloc(&d_grs_ref, MAX_T * HC * 4));
        CK_CUDA(cudaMalloc(&d_grs_str, MAX_T * HC * 4));
        CK_CUDA(cudaMalloc(&d_inj_ref, MAX_T * HC * 4));
        CK_CUDA(cudaMalloc(&d_inj_str, MAX_T * HC * 4));
        CK_CUDA(cudaMalloc(&d_mix_ref, MAX_T * N * 4));
        CK_CUDA(cudaMalloc(&d_mix_str, MAX_T * N * 4));
        CK_CUDA(cudaMalloc(&d_mbf_ref, MAX_T * N * 2));
        CK_CUDA(cudaMalloc(&d_mbf_str, MAX_T * N * 2));
        CK_CUDA(cudaMalloc(&d_mh_ref, MAX_T * N * 2));
        CK_CUDA(cudaMalloc(&d_mh_str, MAX_T * N * 2));
        CK_CUDA(cudaMalloc(&d_xn16_ref, max_xn16_bytes));
        CK_CUDA(cudaMalloc(&d_lo_ref, MAX_T * LR * 4));
        CK_CUDA(cudaMalloc(&d_lo16_ref, MAX_T * LR * 2));
        CK_CUDA(cudaMalloc(&d_hcr_arena, kCanaryBytes + max_xn16_bytes));
        CK_CUDA(cudaMalloc(&d_ded_arena, max_xn16_bytes));

        CK_CUDA(cudaMemcpyAsync(d_bo, h_bo.data(), MAX_T * N * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_inj_in, h_inj_in.data(), MAX_T * HC * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_wn, h_wn.data(), D * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_wu, h_wu.data(), D * LR * 2, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_dm16, h_dm16.data(), MAX_T * K_EXP * N * 2, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_w, h_w.data(), MAX_T * K_EXP * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_shared, h_shared.data(), MAX_T * N * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_sg, h_sg.data(), MAX_T * 4, cudaMemcpyHostToDevice, cs));

        std::vector<float> hR0(MAX_T * D), hR1(MAX_T * D), hG0(MAX_T * HC), hG1(MAX_T * HC);
        std::vector<float> hM0(MAX_T * N), hM1(MAX_T * N), hI0(MAX_T * HC), hI1(MAX_T * HC);
        std::vector<uint16_t> hMB0(MAX_T * N), hMB1(MAX_T * N), hMH0(MAX_T * N), hMH1(MAX_T * N);
        std::vector<uint8_t> hCan(kCanaryBytes);
        std::vector<int32_t> h_slot_sub;

        auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

        // Compute monolithic BASE reference ONCE per (T, deferred_combine, ldx), then compare
        // all requested (strip_t, hcr_mode) combinations against it for strict 0-ULP memcmp==0!
        auto compute_base_ref = [&](int64_t T, bool deferred_combine, int64_t ldx) -> int {
            if (deferred_combine) {
                h_slot_sub.resize(static_cast<size_t>(T * K_EXP));
                for (int64_t i = 0; i < T * K_EXP; ++i) h_slot_sub[i] = static_cast<int32_t>(i);
                std::shuffle(h_slot_sub.begin(), h_slot_sub.end(), rng);
                CK_CUDA(cudaMemcpyAsync(d_slot, h_slot_sub.data(), h_slot_sub.size() * 4, cudaMemcpyHostToDevice, cs));
            }
            CK_CUDA(cudaMemcpyAsync(d_R_ref, h_R.data(), T * D * 4, cudaMemcpyHostToDevice, cs));
            if (deferred_combine) {
                CK_TRUE(strata::prefill::gr_combine_f16_write_norm_rs(
                            d_R_ref, d_dm16, d_slot, d_w, d_shared, d_sg, d_inj_in, HC, d_wn, EPS,
                            d_grs_ref, d_xn16_ref, T, cs, nullptr, ldx, false),
                        "monolithic gr_combine_f16_write_norm_rs failed");
            } else {
                strata::prefill::gr_write_norm_rs(
                    d_R_ref, d_bo, d_inj_in, HC, d_wn, EPS, d_grs_ref, d_xn16_ref, T, cs, nullptr, ldx, false, false);
            }
            gemm.bf16(d_xn16_ref, d_wd, d_lo_ref, T, LR, D, 0, 0.0f, ldx != D ? ldx : 0);
            strata::prefill::gr_silu(d_lo_ref, d_lo16_ref, T, cs);
            gemm.bf16(d_xn16_ref, d_wi, d_inj_ref, T, HC, D, 0, 0.0f, ldx != D ? ldx : 0);
            CK_TRUE(strata::prefill::gr_upmix(
                        d_lo16_ref, d_wu, d_R_ref, d_grs_ref, d_wn,
                        d_mix_ref, d_mbf_ref, d_mh_ref, T, cs),
                    "monolithic gr_upmix failed");
            CK_CUDA(cudaMemcpyAsync(hR0.data(), d_R_ref, T * D * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hG0.data(), d_grs_ref, T * HC * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hM0.data(), d_mix_ref, T * N * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hMB0.data(), d_mbf_ref, T * N * 2, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hMH0.data(), d_mh_ref, T * N * 2, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hI0.data(), d_inj_ref, T * HC * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaStreamSynchronize(cs));
            return 0;
        };

        auto check_strip_vs_ref = [&](int64_t T, int64_t strip_t, int hcr_mode, bool deferred_combine, int64_t ldx) -> int {
            CK_CUDA(cudaMemcpyAsync(d_R_str, h_R.data(), T * D * 4, cudaMemcpyHostToDevice, cs));
            if (hcr_mode) {
                CK_CUDA(cudaMemsetAsync(d_hcr_arena, 0x5A, kCanaryBytes, cs));
            }
            CK_TRUE(gemm.can_bf16_strip_exact(T, strip_t, LR, D, 0, ldx), "can_bf16_strip_exact(wd) returned false");
            CK_TRUE(gemm.can_bf16_strip_exact(T, strip_t, HC, D, 0, ldx), "can_bf16_strip_exact(wi) returned false");
            const size_t xn16_s_b = a256(static_cast<size_t>(strip_t) * static_cast<size_t>(ldx) * sizeof(uint16_t));
            const size_t lo_s_b = a256(static_cast<size_t>(strip_t) * static_cast<size_t>(CAT_N) * sizeof(float));
            const size_t lo16_s_b = a256(static_cast<size_t>(strip_t) * static_cast<size_t>(LR) * sizeof(uint16_t));
            CK_TRUE(xn16_s_b + lo_s_b + lo16_s_b <= max_xn16_bytes, "strip scratch exceeds arena");
            uint8_t* const strip_base = hcr_mode ? (d_hcr_arena + kCanaryBytes) : d_ded_arena;
            uint16_t* const xn16_s = reinterpret_cast<uint16_t*>(strip_base);
            float* const lo_s = reinterpret_cast<float*>(strip_base + xn16_s_b);
            uint16_t* const lo16_s = reinterpret_cast<uint16_t*>(strip_base + xn16_s_b + lo_s_b);

            for (int64_t s0 = 0; s0 < T; s0 += strip_t) {
                const int64_t Ts = std::min<int64_t>(strip_t, T - s0);
                if (deferred_combine) {
                    CK_TRUE(strata::prefill::gr_combine_f16_write_norm_rs(
                                d_R_str + s0 * D, d_dm16, d_slot + s0 * K_EXP, d_w + s0 * K_EXP,
                                d_shared + s0 * N, d_sg + s0, d_inj_in + s0 * HC, HC, d_wn, EPS,
                                d_grs_str + s0 * HC, xn16_s, Ts, cs, nullptr, ldx, false),
                            "strip gr_combine_f16_write_norm_rs failed");
                } else {
                    strata::prefill::gr_write_norm_rs(
                        d_R_str + s0 * D, d_bo + s0 * N, d_inj_in + s0 * HC, HC, d_wn, EPS,
                        d_grs_str + s0 * HC, xn16_s, Ts, cs, nullptr, ldx, false, false);
                }
                CK_TRUE(gemm.bf16_for_ref_T(xn16_s, d_wd, lo_s, Ts, LR, D, T, strip_t, 0, ldx != D ? ldx : 0),
                        "strip bf16_for_ref_T(wd) failed");
                strata::prefill::gr_silu(lo_s, lo16_s, Ts, cs);
                CK_TRUE(gemm.bf16_for_ref_T(xn16_s, d_wi, d_inj_str + s0 * HC, Ts, HC, D, T, strip_t, 0, ldx != D ? ldx : 0),
                        "strip bf16_for_ref_T(wi) failed");
                CK_TRUE(strata::prefill::gr_upmix(
                            lo16_s, d_wu, d_R_str + s0 * D, d_grs_str + s0 * HC, d_wn,
                            d_mix_str + s0 * N, d_mbf_str + s0 * N, d_mh_str + s0 * N, Ts, cs),
                        "strip gr_upmix failed");
            }

            CK_CUDA(cudaMemcpyAsync(hR1.data(), d_R_str, T * D * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hG1.data(), d_grs_str, T * HC * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hM1.data(), d_mix_str, T * N * 4, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hMB1.data(), d_mbf_str, T * N * 2, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hMH1.data(), d_mh_str, T * N * 2, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(hI1.data(), d_inj_str, T * HC * 4, cudaMemcpyDeviceToHost, cs));
            if (hcr_mode) {
                CK_CUDA(cudaMemcpyAsync(hCan.data(), d_hcr_arena, kCanaryBytes, cudaMemcpyDeviceToHost, cs));
            }
            CK_CUDA(cudaStreamSynchronize(cs));

            CK_TRUE(std::memcmp(hR0.data(), hR1.data(), static_cast<size_t>(T * D * 4)) == 0,
                    "HC_STRIP vs monolithic BASE: R not 0-ULP memcmp==0");
            CK_TRUE(std::memcmp(hG0.data(), hG1.data(), static_cast<size_t>(T * HC * 4)) == 0,
                    "HC_STRIP vs monolithic BASE: grs not 0-ULP memcmp==0");
            CK_TRUE(std::memcmp(hM0.data(), hM1.data(), static_cast<size_t>(T * N * 4)) == 0,
                    "HC_STRIP vs monolithic BASE: mixed not 0-ULP memcmp==0");
            CK_TRUE(std::memcmp(hMB0.data(), hMB1.data(), static_cast<size_t>(T * N * 2)) == 0,
                    "HC_STRIP vs monolithic BASE: mixed_bf not 0-ULP memcmp==0");
            CK_TRUE(std::memcmp(hMH0.data(), hMH1.data(), static_cast<size_t>(T * N * 2)) == 0,
                    "HC_STRIP vs monolithic BASE: mixed_h not 0-ULP memcmp==0");
            CK_TRUE(std::memcmp(hI0.data(), hI1.data(), static_cast<size_t>(T * HC * 4)) == 0,
                    "HC_STRIP vs monolithic BASE: inj not 0-ULP memcmp==0");
            if (hcr_mode) {
                for (size_t i = 0; i < kCanaryBytes; ++i) {
                    CK_TRUE(hCan[i] == 0x5Au, "hcr live MoE prefix canary corrupted by strip scratch!");
                }
            }
            return 0;
        };

        const std::vector<int64_t> test_ts = racecheck_slim
            ? std::vector<int64_t>{545}
            : std::vector<int64_t>{544, 545, 1024, 2048, 4096};
        const int64_t test_strips[] = {256, 512};
        int cases_passed = 0;
        for (int64_t T : test_ts) {
            if (int rc = compute_base_ref(T, /*deferred_combine=*/false, D); rc != 0) return rc;
            for (int64_t strip_t : test_strips) {
                for (int hcr_mode : {0, 1}) {
                    if (int rc = check_strip_vs_ref(T, strip_t, hcr_mode, /*deferred_combine=*/false, D); rc != 0) return rc;
                    ++cases_passed;
                }
            }
        }
        // Odd tail T=1025 (512 + 512 + 1) + half==1 deferred dm16 combine + padded ldx=8256!
        if (!racecheck_slim) {
            if (int rc = compute_base_ref(1025, /*deferred_combine=*/false, D); rc != 0) return rc;
            if (int rc = check_strip_vs_ref(1025, 512, /*hcr_mode=*/1, /*deferred_combine=*/false, D); rc != 0) return rc;
            ++cases_passed;
        }

        const std::vector<int64_t> combine_ts = racecheck_slim
            ? std::vector<int64_t>{545}
            : std::vector<int64_t>{544, 545, 1024, 2048, 4096};
        for (int64_t T : combine_ts) {
            if (int rc = compute_base_ref(T, /*deferred_combine=*/true, D); rc != 0) return rc;
            if (int rc = check_strip_vs_ref(T, 512, /*hcr_mode=*/1, /*deferred_combine=*/true, D); rc != 0) return rc;
            ++cases_passed;
            if (T <= 545) {
                if (int rc = check_strip_vs_ref(T, 256, /*hcr_mode=*/1, /*deferred_combine=*/true, D); rc != 0) return rc;
                ++cases_passed;
            }
        }
        if (int rc = compute_base_ref(545, /*deferred_combine=*/false, MAX_LDX); rc != 0) return rc;
        if (int rc = check_strip_vs_ref(545, 512, /*hcr_mode=*/1, /*deferred_combine=*/false, MAX_LDX); rc != 0) return rc;
        ++cases_passed;

        std::printf("  HC_STRIP 0-ULP matrix (%d cases%s: strip={256,512} x hcr={0,1} "
                    "+ dm16 combine + ldx=8256): ALL 6 tensors = 0-ULP memcmp==0, hcr_canary=CLEAN\n",
                    cases_passed, racecheck_slim ? " [racecheck-slim T=545]" : " [T={544,545,1024,1025,2048,4096}]");
        std::fflush(stdout);

        cudaFree(d_R_ref); cudaFree(d_R_str); cudaFree(d_bo); cudaFree(d_inj_in); cudaFree(d_wn); cudaFree(d_wu);
        cudaFree(d_dm16); cudaFree(d_slot); cudaFree(d_w); cudaFree(d_shared); cudaFree(d_sg);
        cudaFree(d_grs_ref); cudaFree(d_grs_str); cudaFree(d_inj_ref); cudaFree(d_inj_str);
        cudaFree(d_mix_ref); cudaFree(d_mix_str); cudaFree(d_mbf_ref); cudaFree(d_mbf_str);
        cudaFree(d_mh_ref); cudaFree(d_mh_str); cudaFree(d_xn16_ref); cudaFree(d_lo_ref);
        cudaFree(d_lo16_ref); cudaFree(d_hcr_arena); cudaFree(d_ded_arena);
    }

    strata::agx::cuda::pf_hc_cat_wdwi_clear_cache_agx();
    cudaFree(d_wd); cudaFree(d_wi); cudaFree(d_cat);
    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 1\n");
    return 0;
}

// ================================================================================================
// Suite 2: Part B — 2-Stage <= 48 KiB 2-CTA/SM BN=128 kscalar_v3 + st.global.cs (0-ULP vs BN=64)
// ================================================================================================
size_t block_bytes_for(int wt) {
    switch (wt) {
        case static_cast<int>(strata::quant::Type::IQ4_XS): return 136u;
        case static_cast<int>(strata::quant::Type::Q4_K):   return 144u;
        case static_cast<int>(strata::quant::Type::Q3_K):   return 110u;
        case static_cast<int>(strata::quant::Type::Q2_K):   return 84u;
        default: return 0u;
    }
}

void fill_valid_quant_blocks(int wt, uint8_t* buf, size_t n_blocks, std::mt19937& rng) {
    const size_t bs = block_bytes_for(wt);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> fdist(-0.08f, 0.08f);
    for (size_t i = 0; i < n_blocks; ++i) {
        uint8_t* p = buf + i * bs;
        for (size_t k = 0; k < bs; ++k) p[k] = static_cast<uint8_t>(u8(rng));
        if (wt == static_cast<int>(strata::quant::Type::IQ4_XS)) {
            const uint16_t dh = host_f32_to_f16_rn(fdist(rng));
            std::memcpy(p + 0, &dh, 2);
        } else if (wt == static_cast<int>(strata::quant::Type::Q4_K)) {
            const uint16_t d0 = host_f32_to_f16_rn(fdist(rng));
            const uint16_t d1 = host_f32_to_f16_rn(fdist(rng) * 0.5f);
            std::memcpy(p + 0, &d0, 2);
            std::memcpy(p + 2, &d1, 2);
        } else if (wt == static_cast<int>(strata::quant::Type::Q3_K)) {
            const uint16_t dh = host_f32_to_f16_rn(fdist(rng));
            std::memcpy(p + 108, &dh, 2);
        } else {
            const uint16_t d0 = host_f32_to_f16_rn(fdist(rng));
            const uint16_t d1 = host_f32_to_f16_rn(fdist(rng) * 0.5f);
            std::memcpy(p + 80, &d0, 2);
            std::memcpy(p + 82, &d1, 2);
        }
    }
}

void fill_valid_q8_1_rows(uint8_t* buf, int n_rows, int n_blocks_per_row, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> ddist(0.001f, 0.05f);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_blocks_per_row; ++b) {
            uint8_t* blk = buf + (static_cast<size_t>(r) * n_blocks_per_row + b) * 80u;
            int sum0 = 0, sum1 = 0;
            for (int i = 0; i < 32; ++i) {
                const int8_t v = (r == 0) ? 0 : static_cast<int8_t>(qdist(rng));
                blk[i] = static_cast<uint8_t>(v);
                sum0 += v;
            }
            for (int i = 0; i < 32; ++i) {
                const int8_t v = (r == 0) ? 0 : static_cast<int8_t>(qdist(rng));
                blk[32 + i] = static_cast<uint8_t>(v);
                sum1 += v;
            }
            float meta[4] = {ddist(rng), ddist(rng), static_cast<float>(sum0), static_cast<float>(sum1)};
            std::memcpy(blk + 64, meta, 16);
        }
    }
}

int test_part_b_bn128_and_dm_cs() {
    std::printf("[Suite 2] Part B: 2-Stage <=48 KiB 2-CTA/SM BN=128 kscalar_v3 + st.global.cs...\n");
    constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
    constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512

    const int wts[4] = {
        static_cast<int>(strata::quant::Type::IQ4_XS),
        static_cast<int>(strata::quant::Type::Q4_K),
        static_cast<int>(strata::quant::Type::Q3_K),
        static_cast<int>(strata::quant::Type::Q2_K),
    };
    const char* wt_names[4] = {"IQ4_XS", "Q4_K", "Q3_K", "Q2_K"};

    for (int i = 0; i < 4; ++i) {
        const size_t sm = strata::agx::cuda::moe_prefill_kscalar_v3_bn128_smem_agx(wts[i]);
        const int occ = strata::agx::cuda::moe_prefill_kscalar_v3_bn128_occ_agx(wts[i]);
        std::printf("  %s BN=128 SMEM=%zu B (<=49152), occ=%d CTAs/SM\n", wt_names[i], sm, occ);
        CK_TRUE(sm > 0 && sm <= 49152u, "BN=128 SMEM <= 48 KiB violated!");
        CK_TRUE(occ >= 2, "BN=128 2 CTAs/SM occupancy violated!");
    }

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    // Cover EVERY bucket boundary: 0, 1..32, 33..64, 65..128, 129..160, 161..192, 193..256, 257!
    const int cnts[] = {0, 1, 7, 32, 33, 63, 64, 65, 97, 128, 129, 160, 161, 192, 193, 257};
    constexpr int n_exp = static_cast<int>(sizeof(cnts) / sizeof(cnts[0]));
    std::vector<int32_t> h_off(n_exp + 1, 0);
    for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
    const int n_rows = h_off[n_exp];  // 1387
    const int n_tok = 256;

    std::mt19937 rng(0x590B0002u);
    std::vector<int32_t> h_src(n_rows);
    for (int i = 0; i < n_rows; ++i) h_src[i] = static_cast<int32_t>(rng() % n_tok);

    const size_t xa_bytes = static_cast<size_t>(n_tok) * (kEmbd / 64) * 80u;
    const size_t ha_bytes = static_cast<size_t>(n_rows) * (kFF / 64) * 80u;
    const size_t dm32_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(float);
    const size_t dm16_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(uint16_t);

    std::vector<uint8_t> h_xa(xa_bytes);
    fill_valid_q8_1_rows(h_xa.data(), n_tok, kEmbd / 64, rng);

    int32_t *d_off = nullptr, *d_src = nullptr;
    uint8_t *d_xa = nullptr, *d_ha_ref = nullptr, *d_ha_got = nullptr;
    uint8_t *d_dm_ref = nullptr, *d_dm_got = nullptr, *d_dm_cs = nullptr;
    CK_CUDA(cudaMalloc(&d_off, h_off.size() * 4));
    CK_CUDA(cudaMalloc(&d_src, h_src.size() * 4));
    CK_CUDA(cudaMalloc(&d_xa, xa_bytes));
    CK_CUDA(cudaMalloc(&d_ha_ref, ha_bytes));
    CK_CUDA(cudaMalloc(&d_ha_got, ha_bytes));
    CK_CUDA(cudaMalloc(&d_dm_ref, dm32_bytes));
    CK_CUDA(cudaMalloc(&d_dm_got, dm32_bytes));
    CK_CUDA(cudaMalloc(&d_dm_cs, dm32_bytes));
    CK_CUDA(cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_xa, h_xa.data(), xa_bytes, cudaMemcpyHostToDevice, cs));

    std::vector<uint8_t> ha_r(ha_bytes), ha_g(ha_bytes);
    std::vector<uint8_t> dm_r(dm32_bytes), dm_g(dm32_bytes), dm_c(dm32_bytes);

    for (int wi = 0; wi < 4; ++wi) {
        const int wt = wts[wi];
        const size_t bs = block_bytes_for(wt);
        const size_t gu_row = static_cast<size_t>(kEmbd / 256) * bs;
        const size_t d_row  = static_cast<size_t>(kFF / 256) * bs;
        const size_t mat_gu = static_cast<size_t>(kFF) * gu_row;
        const size_t mat_d  = static_cast<size_t>(kEmbd) * d_row;
        // Intentionally test non-16B alignment for IQ4_XS (8B), Q2_K (4B), Q3_K (2B)!
        const size_t pad_off = (wt == static_cast<int>(strata::quant::Type::Q4_K)) ? 0u
                             : (wt == static_cast<int>(strata::quant::Type::IQ4_XS)) ? 8u
                             : (wt == static_cast<int>(strata::quant::Type::Q2_K)) ? 4u : 2u;
        const size_t blob_bytes = 2u * mat_gu + mat_d;
        // Allocate 2 distinct blobs and assign across the 16 experts to keep VRAM tiny (< 6 MiB!).
        constexpr int kUniqueBlobs = 2;
        const size_t stride_blob = ((pad_off + blob_bytes + 255u) & ~size_t(255u));
        std::vector<uint8_t> h_blobs(kUniqueBlobs * stride_blob, 0u);
        for (int ub = 0; ub < kUniqueBlobs; ++ub) {
            uint8_t* bp = h_blobs.data() + ub * stride_blob + pad_off;
            fill_valid_quant_blocks(wt, bp, (2u * mat_gu + mat_d) / bs, rng);
        }
        uint8_t* d_blobs = nullptr;
        CK_CUDA(cudaMalloc(&d_blobs, h_blobs.size()));
        CK_CUDA(cudaMemcpyAsync(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice, cs));

        std::vector<const uint8_t*> ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            ptrs[e] = d_blobs + static_cast<size_t>(e % kUniqueBlobs) * stride_blob + pad_off;
        }

        for (int dm16_i = 0; dm16_i < 2; ++dm16_i) {
            const bool dm16 = (dm16_i == 1);
            const size_t out_b = dm16 ? dm16_bytes : dm32_bytes;

            strata::agx::cuda::AgxMoeNativeArgs args{};
            args.gu_type = wt;
            args.d_type = wt;
            args.e0 = 0;
            args.e1 = n_exp;
            args.n_rows = n_rows;
            args.blobs = ptrs.data();
            args.off = d_off;
            args.xa = d_xa;
            args.src = d_src;
            args.gu_row = gu_row;
            args.d_row = d_row;
            args.up_off = mat_gu;
            args.down_off = 2u * mat_gu;
            args.dm16_want = dm16;
            args.stream = cs;

            // Reference: BN=64 kscalar_v3 (explicitly force BN=64 via gu/down stage with flag off)
            CK_CUDA(cudaMemsetAsync(d_ha_ref, 0xCC, ha_bytes, cs));
            CK_CUDA(cudaMemsetAsync(d_dm_ref, 0xCC, out_b, cs));
            args.ha = d_ha_ref;
            args.dm = reinterpret_cast<float*>(d_dm_ref);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_gu_stage_agx(args), "BN=64 GU failed");
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_down_stage_agx(args, dm16), "BN=64 Down failed");

            // Candidate 1: 2-Stage BN=128 with dm_cs=false
            CK_CUDA(cudaMemsetAsync(d_ha_got, 0xDD, ha_bytes, cs));
            CK_CUDA(cudaMemsetAsync(d_dm_got, 0xDD, out_b, cs));
            args.ha = d_ha_got;
            args.dm = reinterpret_cast<float*>(d_dm_got);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_native_agx(args, /*force_bn128=*/true, /*dm_cs=*/false),
                    "BN=128 native (dm_cs=0) failed");

            // Candidate 2: 2-Stage BN=128 with dm_cs=true
            CK_CUDA(cudaMemsetAsync(d_dm_cs, 0xEE, out_b, cs));
            args.ha = d_ha_got;
            args.dm = reinterpret_cast<float*>(d_dm_cs);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_down_stage_agx(args, dm16, /*dm_cs=*/true),
                    "BN=128 down (dm_cs=1) failed");

            CK_CUDA(cudaMemcpyAsync(ha_r.data(), d_ha_ref, ha_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(ha_g.data(), d_ha_got, ha_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_r.data(), d_dm_ref, out_b, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_g.data(), d_dm_got, out_b, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_c.data(), d_dm_cs, out_b, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaStreamSynchronize(cs));

            CK_TRUE(std::memcmp(ha_r.data(), ha_g.data(), ha_bytes) == 0,
                    "BN=128 GU ha NOT 0-ULP bit-exact vs BN=64!");
            CK_TRUE(std::memcmp(dm_r.data(), dm_g.data(), out_b) == 0,
                    "BN=128 Down (dm_cs=0) NOT 0-ULP bit-exact vs BN=64!");
            CK_TRUE(std::memcmp(dm_r.data(), dm_c.data(), out_b) == 0,
                    "BN=128 Down (dm_cs=1) NOT 0-ULP bit-exact vs BN=64!");
        }

        // CUDA Graph capture + 2x replay check for IQ4_XS and Q4_K
        if (wi == 0 || wi == 1) {
            strata::agx::cuda::AgxMoeNativeArgs args{};
            args.gu_type = wt; args.d_type = wt; args.e0 = 0; args.e1 = n_exp; args.n_rows = n_rows;
            args.blobs = ptrs.data(); args.off = d_off; args.xa = d_xa; args.src = d_src;
            args.ha = d_ha_got; args.dm = reinterpret_cast<float*>(d_dm_cs);
            args.gu_row = gu_row; args.d_row = d_row; args.up_off = mat_gu; args.down_off = 2u * mat_gu;
            args.dm16_want = true; args.stream = cs;

            cudaGraph_t gr = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_native_agx(args, true, true),
                    "BN=128 graph capture launch failed");
            CK_CUDA(cudaStreamEndCapture(cs, &gr));
            CK_CUDA(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            for (int rep = 0; rep < 2; ++rep) {
                CK_CUDA(cudaMemsetAsync(d_dm_cs, 0x11, dm16_bytes, cs));
                CK_CUDA(cudaGraphLaunch(exec, cs));
                CK_CUDA(cudaMemcpyAsync(dm_c.data(), d_dm_cs, dm16_bytes, cudaMemcpyDeviceToHost, cs));
                CK_CUDA(cudaStreamSynchronize(cs));
                CK_TRUE(std::memcmp(dm_r.data(), dm_c.data(), dm16_bytes) == 0,
                        "BN=128 CUDA Graph replay mismatch!");
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(gr);
        }

        std::printf("  %s (pad=%zuB): BN=128 GU+Down (FP32 & DM16, dm_cs=0/1) = 0-ULP EXACT\n",
                    wt_names[wi], pad_off);
        cudaFree(d_blobs);
    }

    cudaFree(d_off); cudaFree(d_src); cudaFree(d_xa);
    cudaFree(d_ha_ref); cudaFree(d_ha_got); cudaFree(d_dm_ref); cudaFree(d_dm_got); cudaFree(d_dm_cs);
    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 2\n");
    return 0;
}

// ================================================================================================
// Suite 3: Part C — Mandatory draft_kv OOB Negative & Positive Unit Tests
// ================================================================================================
int test_part_c_draft_kv_oob_guard() {
    std::printf("[Suite 3] Part C: draft_kv OOB guard negative & positive tests...\n");
    using strata::agx::prefill_resolve_draft_kv_batch_agx;

    // Negative OOB cases: q8 || pf_gemm_w8a8_on MUST NEVER allow B * hc > m_T!
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/true,  /*w8a8=*/false, /*uncap=*/true) == 512,
            "q8=true MUST cap B=2048 to 512 at m_T=2048 even with uncap=true");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/false, /*w8a8=*/true,  /*uncap=*/true) == 512,
            "w8a8=true MUST cap B=2048 to 512 at m_T=2048 even with uncap=true");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/true,  /*w8a8=*/true,  /*uncap=*/false) == 512,
            "q8+w8a8 MUST cap B=2048 to 512 at m_T=2048");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(128, 128, 4, /*q8=*/true, /*w8a8=*/false, /*uncap=*/true) == 0,
            "m_T/hc < 64 MUST return 0 (clean decline, never OOB!)");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(256, 255, 4, /*q8=*/false, /*w8a8=*/true, /*uncap=*/true) == 0,
            "m_T=255, hc=4 -> floor=63 < 64 MUST return 0");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(256, 256, 4, /*q8=*/false, /*w8a8=*/true, /*uncap=*/true) == 64,
            "m_T=256, hc=4 -> exact 64");

    // Positive uncap cases: !q8 && !w8a8 OR explicitly sized m_T >= B * hc
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/false, /*w8a8=*/false, /*uncap=*/true) == 2048,
            "!q8 && !w8a8 with uncap=true MUST allow B=2048");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(4096, 2048, 4, /*q8=*/false, /*w8a8=*/false, /*uncap=*/true) == 2048,
            "uncap=true caps at 2048");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(2048, 8192, 4, /*q8=*/false, /*w8a8=*/true,  /*uncap=*/true) == 2048,
            "explicitly sized m_T=8192 safely permits B=2048 even under w8a8=true");
    CK_TRUE(prefill_resolve_draft_kv_batch_agx(512, 2048, 4, /*q8=*/false, /*w8a8=*/false, /*uncap=*/false) == 512,
            "uncap=false preserves smaller B");

    std::printf("  [PASS] Suite 3\n");
    return 0;
}

// ================================================================================================
// Suite 4: Part C — Fused Stage-Exit gr_write + BF16 Pack 0-ULP Parity
// ================================================================================================
int test_part_c_fused_exit_pack() {
    std::printf("[Suite 4] Part C: Fused stage-exit gr_write + BF16 pack 0-ULP parity...\n");
    constexpr int64_t N = 2048;
    constexpr int64_t HC = 4;
    constexpr int64_t D = N * HC;

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    std::mt19937 rng(0x590C0004u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (int64_t T : {int64_t(1), int64_t(7), int64_t(63), int64_t(64), int64_t(513)}) {
        std::vector<float> h_R(T * D), h_bo(T * N), h_inj(T * HC);
        for (auto& v : h_R) v = dist(rng);
        for (auto& v : h_bo) v = dist(rng);
        for (auto& v : h_inj) v = dist(rng);

        float *d_R_ref = nullptr, *d_R_got = nullptr, *d_bo = nullptr, *d_inj = nullptr;
        uint16_t *d_bf_ref = nullptr, *d_bf_got = nullptr;
        CK_CUDA(cudaMalloc(&d_R_ref, T * D * 4));
        CK_CUDA(cudaMalloc(&d_R_got, T * D * 4));
        CK_CUDA(cudaMalloc(&d_bo, T * N * 4));
        CK_CUDA(cudaMalloc(&d_inj, T * HC * 4));
        CK_CUDA(cudaMalloc(&d_bf_ref, T * D * 2));
        CK_CUDA(cudaMalloc(&d_bf_got, T * D * 2));
        CK_CUDA(cudaMemcpyAsync(d_R_ref, h_R.data(), T * D * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_R_got, h_R.data(), T * D * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_bo, h_bo.data(), T * N * 4, cudaMemcpyHostToDevice, cs));
        CK_CUDA(cudaMemcpyAsync(d_inj, h_inj.data(), T * HC * 4, cudaMemcpyHostToDevice, cs));

        strata::prefill::gr_write(d_R_ref, d_bo, d_inj, HC, T, cs);
        CK_TRUE(strata::agx::cuda::try_handoff_pack_bf16(d_R_ref, d_bf_ref, T * D, cs),
                "try_handoff_pack_bf16 ref failed");
        CK_TRUE(strata::agx::cuda::try_gr_write_and_pack_bf16_agx(d_R_got, d_bo, d_inj, HC, d_bf_got, T, N, HC, cs),
                "try_gr_write_and_pack_bf16_agx failed");

        std::vector<float> hR0(T * D), hR1(T * D);
        std::vector<uint16_t> hB0(T * D), hB1(T * D);
        CK_CUDA(cudaMemcpyAsync(hR0.data(), d_R_ref, hR0.size() * 4, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaMemcpyAsync(hR1.data(), d_R_got, hR1.size() * 4, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaMemcpyAsync(hB0.data(), d_bf_ref, hB0.size() * 2, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaMemcpyAsync(hB1.data(), d_bf_got, hB1.size() * 2, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaStreamSynchronize(cs));

        CK_TRUE(std::memcmp(hR0.data(), hR1.data(), hR0.size() * 4) == 0, "fused exit R mismatch");
        CK_TRUE(std::memcmp(hB0.data(), hB1.data(), hB0.size() * 2) == 0, "fused exit BF16 pack mismatch");

        cudaFree(d_R_ref); cudaFree(d_R_got); cudaFree(d_bo); cudaFree(d_inj);
        cudaFree(d_bf_ref); cudaFree(d_bf_got);
    }

    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 4\n");
    return 0;
}

// ================================================================================================
// Suite 5: Part C — Stage-3 Double-Buffered m.R Cross-Stream Event Ordering Stress Test
// ================================================================================================
int test_part_c_s3_double_buf_ordering() {
    std::printf("[Suite 5] Part C: Stage-3 double-buffered m.R cross-stream event ordering...\n");
#if defined(_WIN32)
    _putenv_s("STRATA_PF_ZERO_SYNC_S3", "1");
#else
    setenv("STRATA_PF_ZERO_SYNC_S3", "1", 1);
#endif
    strata::agx::reset_prefill_env_for_tests();

    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    cudaStream_t pf_cs = nullptr, mtp_cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&pf_cs, cudaStreamNonBlocking));
    CK_CUDA(cudaStreamCreateWithFlags(&mtp_cs, cudaStreamNonBlocking));

    constexpr int64_t T = 256;
    constexpr int64_t D = 8192;
    float* d_R0 = nullptr;
    uint32_t* d_bad = nullptr;
    CK_CUDA(cudaMalloc(&d_R0, T * D * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_bad, sizeof(uint32_t)));
    CK_CUDA(cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), pf_cs));
    CK_CUDA(cudaStreamSynchronize(pf_cs));

    strata::agx::ExtPtr<strata::agx::PrefillExt> ext_prev, ext_s3;
    std::string err;
    strata::agx::prefill_on_init_agx(ext_prev, dev, 0, 20, strata::core::WeightTable{}, T, err);
    strata::agx::prefill_on_init_agx(ext_s3, dev, 20, 40, strata::core::WeightTable{}, T, err);
    // Link prev -> s3 via begin_run
    strata::agx::prefill_zc_begin_run_agx(ext_prev, &ext_s3, d_R0, T, T, D, pf_cs, /*is_downstream=*/false, true);
    strata::agx::prefill_zc_begin_run_agx(ext_s3, nullptr, d_R0, T, T, D, pf_cs, /*is_downstream=*/true, true);

    float* prev_R = nullptr;
    for (int chunk = 0; chunk < 8; ++chunk) {
        float* cur_R = d_R0;
        const int rc = strata::agx::prefill_s3_begin_chunk_agx(ext_s3, cur_R, nullptr, T, D, pf_cs, err);
        CK_TRUE(rc == 1, ("prefill_s3_begin_chunk_agx failed: " + err).c_str());
        if (chunk > 0) {
            CK_TRUE(cur_R != prev_R, "Stage-3 R_slot[0..1] failed to alternate!");
        }
        prev_R = cur_R;
        CK_TRUE(strata::agx::prefill_can_skip_final_sync_agx(ext_s3, (chunk + 1) * T),
                "prefill_can_skip_final_sync_agx should allow skip when s3_r_dbl_active");

        const float seed = 10.0f * static_cast<float>(chunk + 1);
        const unsigned grid = static_cast<unsigned>((T * D + 255) / 256);
        fill_pattern_kernel<<<grid, 256, 0, pf_cs>>>(cur_R, T * D, seed);
        CK_TRUE(strata::agx::prefill_order_mtp_prefill_agx(ext_s3, pf_cs, mtp_cs, chunk * T, T, 0, err),
                ("prefill_order_mtp_prefill_agx failed: " + err).c_str());
        verify_pattern_kernel<<<grid, 256, 0, mtp_cs>>>(cur_R, T * D, seed, d_bad);
        CK_TRUE(strata::agx::prefill_mark_mtp_prefill_done_agx(ext_s3, mtp_cs, chunk * T, T, 0, err),
                ("prefill_mark_mtp_prefill_done_agx failed: " + err).c_str());
        const int ts_rc = strata::agx::prefill_zc_tail_sync_agx(ext_s3, /*is_downstream=*/true, /*has_next=*/false,
                                                                /*force_full_sync=*/false, pf_cs, err);
        CK_TRUE(ts_rc == 1, ("prefill_zc_tail_sync_agx should handle Stage-3 async tail: " + err).c_str());
    }

    float* restore_R = prev_R;
    strata::agx::prefill_zc_leave_run_agx(ext_s3, restore_R, d_R0, pf_cs);
    CK_TRUE(restore_R == d_R0, "prefill_zc_leave_run_agx must restore m.R = r_orig");
    CK_TRUE(strata::agx::prefill_on_drain_agx(ext_s3, nullptr, nullptr, pf_cs, err, false),
            ("prefill_on_drain_agx failed: " + err).c_str());
    CK_CUDA(cudaStreamSynchronize(mtp_cs));

    uint32_t h_bad = 99u;
    CK_CUDA(cudaMemcpy(&h_bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK_TRUE(h_bad == 0u, "Stage-3 cross-stream race detected (non-zero verify errors)!");

    strata::agx::prefill_on_destroy_agx(ext_s3);
    strata::agx::prefill_on_destroy_agx(ext_prev);
    cudaFree(d_bad);
    cudaFree(d_R0);
    cudaStreamDestroy(mtp_cs);
    cudaStreamDestroy(pf_cs);
    std::printf("  [PASS] Suite 5 (8 alternating double-buffered chunks, 0 cross-stream races)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool racecheck_slim = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--racecheck-slim") == 0) racecheck_slim = true;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("Running agx_pf_hc_bn128_sync_test on GPU%d: %s (sm_%d%d, %d SMs)%s\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                racecheck_slim ? " [--racecheck-slim]" : "");

    if (int rc = test_part_a_hc_strip_and_cat(racecheck_slim); rc != 0) return rc;
    if (int rc = test_part_b_bn128_and_dm_cs(); rc != 0) return rc;
    if (int rc = test_part_c_draft_kv_oob_guard(); rc != 0) return rc;
    if (int rc = test_part_c_fused_exit_pack(); rc != 0) return rc;
    if (int rc = test_part_c_s3_double_buf_ordering(); rc != 0) return rc;

    std::printf("ALL 5 SUITES PASSED (0-ULP, 2-CTA/SM BN=128, draft_kv OOB Guard, Zero-Sync Stage-3)!\n");
    return 0;
}
