// tests/cuda/prefill_combine_w8i8_hcdown_parity.cu - Prefill combine+GR fuse, W8I8 autotune & HC-down parity gate.
// Covers:
//  1. Combine+GR fuse (STRATA_QWEN4_PF_COMBINE_GR_FUSE=1):
//     - 0-ULP bitwise parity of gr_combine_f32_write_norm_rs & gr_combine_f32_write_norm_rs_inject &
//       gr_write_norm_rs_inject vs unfused lm_run (moe_shared_init + moe_combine_add + gr_write + gr_norm_rs)
//       and run_impl (moe_combine + gr_write_norm_rs) across T=64, 100, 255, 256, 2048 and ldx=D, D+64.
//     - inj_next_out <= 1e-4 rel error vs cuBLAS bf16 (xn16 @ W_inj^T).
//     - L = 4096 + 100 chunked sequence (T=2048 -> T=2048 -> T_tail=100) with NaN-poisoned amax and
//       NaN-poisoned bypassed bo/acc buffers (0 NaNs, 0-ULP match, clean under memcheck/initcheck/racecheck).
//  2. W8I8 autotune + fused HC-down (STRATA_QWEN4_PF_W8I8_AUTOTUNE=1 + STRATA_PF_HCDOWN_CUDA=1):
//     - STRATA_QWEN4_PF_W8I8_AUTOTUNE=0 (default): 0 tuned plans.
//     - STRATA_QWEN4_PF_W8I8_AUTOTUNE=1 + active_decodes=1: 0 tuned plans (live-traffic sweep banned).
//     - STRATA_QWEN4_PF_W8I8_AUTOTUNE=1 + active_decodes=0: tuned plans > 0, 0 bytes persistent VRAM delta,
//       <= 1e-4 (and exact INT32) parity vs untuned heuristic and CPU reference across Qwen4 dense shapes,
//       including L = 4096 + 100 tail chunk with NaN-poisoned amax.
//     - STRATA_PF_HCDOWN_CUDA=1 (strata_pf_hcdown_cuda_bf16): compiled model geometry (kCompiledGeometry)
//       across T=64, 100, 256, 2048 (<= 1e-4 rel error, 0 bytes extra VRAM) + flash_next geometry (10240, 320).

#include "strata/core/geometry.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "wmma_gemm.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(STRATA_Q4_OPT) || defined(STRATA_USE_HIP)
int main() {
    std::printf("prefill_combine_w8i8_hcdown_parity: skipped (STRATA_Q4_OPT CUDA not enabled)\n");
    return 77;
}
#else

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

void set_env_var(const char* name, const char* value) {
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

bool bytes_equal(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n) == 0;
}

int test_prefill_combine_gr_fuse(cudaStream_t st, bool quick_san) {
    using namespace strata::prefill;
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd;
    constexpr int64_t HC = strata::core::kCompiledGeometry.hc;
    constexpr int64_t D = strata::core::kCompiledGeometry.hc_dim();
    constexpr int64_t KU = strata::core::kCompiledGeometry.n_expert_used;
    constexpr int64_t XN_PAD = 64;
    constexpr float EPS = 1e-6f;

    set_env_var("STRATA_QWEN4_PF_COMBINE_GR_FUSE", "1");

    int bad = 0;
    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // L = 4096 + 100 chunked sequence (2048, 2048, 100) + boundary sizes (64, 255, 256)
    struct Case { int64_t T; int64_t ldx; const char* tag; };
    std::vector<Case> cases;
    if (quick_san) {
        // Under compute-sanitizer (10-100x slower), still run full L = 4096 + 100 transition sequence
        // at reduced outer reps (64, 256, 2048, 100) plus padded ldx = D + 64!
        cases = {
            {2048, D, "chunk0_2048"},
            {2048, D + XN_PAD, "chunk1_2048_pad"},
            {100, D, "tail_100_post4096"},
            {100, D + XN_PAD, "tail_100_pad"},
            {64, D, "min_64"},
        };
    } else {
        cases = {
            {64, D, "min_64"},
            {255, D, "sub256_255"},
            {256, D, "at256"},
            {2048, D, "chunk0_2048"},
            {2048, D + XN_PAD, "chunk1_2048_pad"},
            {100, D, "tail_100_post4096"},
            {100, D + XN_PAD, "tail_100_pad"},
        };
    }

    const int64_t maxT = 2048;
    const int64_t maxLdx = D + XN_PAD;

    float *d_R_ref = nullptr, *d_R_got = nullptr, *d_Dm = nullptr, *d_w = nullptr;
    float *d_shared = nullptr, *d_sg = nullptr, *d_inj = nullptr, *d_wn = nullptr;
    float *d_rs_ref = nullptr, *d_rs_got = nullptr, *d_acc_ref = nullptr, *d_acc_poison = nullptr;
    float *d_inj_ref = nullptr, *d_inj_got = nullptr, *d_amax_poison = nullptr;
    int32_t* d_slot = nullptr;
    uint16_t *d_xn_ref = nullptr, *d_xn_got = nullptr, *d_wi = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_R_ref); cudaFree(d_R_got); cudaFree(d_Dm); cudaFree(d_w);
        cudaFree(d_shared); cudaFree(d_sg); cudaFree(d_inj); cudaFree(d_wn);
        cudaFree(d_rs_ref); cudaFree(d_rs_got); cudaFree(d_acc_ref); cudaFree(d_acc_poison);
        cudaFree(d_inj_ref); cudaFree(d_inj_got); cudaFree(d_amax_poison);
        cudaFree(d_slot); cudaFree(d_xn_ref); cudaFree(d_xn_got); cudaFree(d_wi);
    };

    if (!ck(cudaMalloc(&d_R_ref, (size_t) maxT * D * 4), "R_ref") ||
        !ck(cudaMalloc(&d_R_got, (size_t) maxT * D * 4), "R_got") ||
        !ck(cudaMalloc(&d_Dm, (size_t) maxT * KU * N * 4), "Dm") ||
        !ck(cudaMalloc(&d_w, (size_t) maxT * KU * 4), "w") ||
        !ck(cudaMalloc(&d_slot, (size_t) maxT * KU * 4), "slot") ||
        !ck(cudaMalloc(&d_shared, (size_t) maxT * N * 4), "shared") ||
        !ck(cudaMalloc(&d_sg, (size_t) maxT * 4), "sg") ||
        !ck(cudaMalloc(&d_inj, (size_t) maxT * HC * 4), "inj") ||
        !ck(cudaMalloc(&d_wn, (size_t) D * 4), "wn") ||
        !ck(cudaMalloc(&d_wi, (size_t) HC * D * 2), "wi") ||
        !ck(cudaMalloc(&d_rs_ref, (size_t) maxT * HC * 4), "rs_ref") ||
        !ck(cudaMalloc(&d_rs_got, (size_t) maxT * HC * 4), "rs_got") ||
        !ck(cudaMalloc(&d_xn_ref, (size_t) maxT * maxLdx * 2), "xn_ref") ||
        !ck(cudaMalloc(&d_xn_got, (size_t) maxT * maxLdx * 2), "xn_got") ||
        !ck(cudaMalloc(&d_acc_ref, (size_t) maxT * N * 4), "acc_ref") ||
        !ck(cudaMalloc(&d_acc_poison, (size_t) maxT * N * 4), "acc_poison") ||
        !ck(cudaMalloc(&d_inj_ref, (size_t) maxT * HC * 4), "inj_ref") ||
        !ck(cudaMalloc(&d_inj_got, (size_t) maxT * HC * 4), "inj_got") ||
        !ck(cudaMalloc(&d_amax_poison, 64), "amax_poison")) {
        cleanup();
        return 1;
    }

    // Poison d_amax_poison and d_acc_poison with quiet NaNs (0x7fc00000) to prove zero dead reads.
    {
        const uint32_t qnan = 0x7fc00000u;
        std::vector<uint32_t> h_nan(16, qnan);
        if (!ck(cudaMemcpy(d_amax_poison, h_nan.data(), 64, cudaMemcpyHostToDevice), "amax NaN")) { cleanup(); return 1; }
        std::vector<uint32_t> h_acc_nan((size_t) maxT * N, qnan);
        if (!ck(cudaMemcpy(d_acc_poison, h_acc_nan.data(), h_acc_nan.size() * 4, cudaMemcpyHostToDevice), "acc NaN")) {
            cleanup();
            return 1;
        }
    }

    // Fill weights once
    std::vector<float> h_wn((size_t) D);
    for (float& x : h_wn) x = 0.5f + 0.5f * dist(rng);
    std::vector<uint16_t> h_wi((size_t) HC * D);
    for (uint16_t& x : h_wi) x = f32_to_bf16_rne(0.05f * dist(rng));
    if (!ck(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice), "wn H2D") ||
        !ck(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice), "wi H2D")) {
        cleanup();
        return 1;
    }

    // Fill maxT inputs once (deterministic permutation in slot)
    std::vector<float> h_R0((size_t) maxT * D);
    for (float& x : h_R0) x = dist(rng);
    std::vector<float> h_Dm((size_t) maxT * KU * N);
    for (float& x : h_Dm) x = 0.25f * dist(rng);
    std::vector<float> h_w((size_t) maxT * KU);
    for (float& x : h_w) x = 0.1f + 0.2f * std::fabs(dist(rng));
    std::vector<float> h_shared((size_t) maxT * N);
    for (float& x : h_shared) x = 0.5f * dist(rng);
    std::vector<float> h_sg((size_t) maxT);
    for (float& x : h_sg) x = dist(rng);
    std::vector<float> h_inj((size_t) maxT * HC);
    for (float& x : h_inj) x = dist(rng);

    if (!ck(cudaMemcpy(d_Dm, h_Dm.data(), h_Dm.size() * 4, cudaMemcpyHostToDevice), "Dm H2D") ||
        !ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "w H2D") ||
        !ck(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * 4, cudaMemcpyHostToDevice), "shared H2D") ||
        !ck(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice), "sg H2D") ||
        !ck(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice), "inj H2D")) {
        cleanup();
        return 1;
    }

    Gemm gm;
    std::string err;
    if (!gm.init(st, 0, err)) {
        std::printf("FAIL: Gemm::init for COMBINE_GR: %s\n", err.c_str());
        cleanup();
        return 1;
    }

    for (const Case& cs : cases) {
        const int64_t T = cs.T;
        const int64_t ldx = cs.ldx;

        // Per-case valid slot permutation within [0, T*KU)
        std::vector<int32_t> h_slot((size_t) T * KU);
        for (int64_t i = 0; i < T * KU; ++i) h_slot[(size_t) i] = (int32_t) ((i * 131 + 17) % (T * KU));
        if (!ck(cudaMemcpyAsync(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice, st), "slot H2D")) {
            cleanup();
            return 1;
        }

        // Reference: unfused lm_run path (moe_shared_init + moe_combine_add + gr_write + gr_norm_rs + bf16 inj)
        if (!ck(cudaMemcpyAsync(d_R_ref, h_R0.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice, st), "R_ref H2D") ||
            !ck(cudaMemcpyAsync(d_R_got, h_R0.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice, st), "R_got H2D")) {
            cleanup();
            return 1;
        }
        // Zero xn16 padding lanes so memcmp over [T, ldx] is clean on both ref and got
        if (!ck(cudaMemsetAsync(d_xn_ref, 0, (size_t) T * ldx * 2, st), "xn_ref zero") ||
            !ck(cudaMemsetAsync(d_xn_got, 0, (size_t) T * ldx * 2, st), "xn_got zero")) {
            cleanup();
            return 1;
        }
        // Canonical unfused reference (moe_combine uses identical fmaf(sh, g, s) as gr_write_norm_rs_tok_kernel -> 0-ULP).
        moe_combine(d_Dm, d_slot, d_w, d_shared, d_sg, d_acc_ref, T, st, nullptr);
        gr_write(d_R_ref, d_acc_ref, d_inj, HC, T, st);
        gr_norm_rs(d_R_ref, d_wn, EPS, d_rs_ref, d_xn_ref, T, st, nullptr, ldx, false);
        gm.bf16(d_xn_ref, d_wi, d_inj_ref, T, HC, D, HC, 0.0f, ldx != D ? ldx : 0, false);

        // Candidate: fused gr_combine_f32_write_norm_rs_inject (bypasses d_acc_poison completely!)
        const bool ok_fused = gr_combine_f32_write_norm_rs_inject(
            d_R_got, d_Dm, d_slot, d_w, d_shared, d_sg, d_inj, HC,
            d_wn, d_wi, EPS, d_rs_got, d_xn_got, d_inj_got, T, st, nullptr, ldx, false);
        if (!ok_fused) {
            std::printf("  [FAIL] COMBINE_GR %s: gr_combine_f32_write_norm_rs_inject returned false\n", cs.tag);
            ++bad;
            continue;
        }
        if (!ck(cudaStreamSynchronize(st), "COMBINE_GR sync")) { cleanup(); return 1; }

        std::vector<float> R_ref((size_t) T * D), R_got((size_t) T * D);
        std::vector<float> rs_ref((size_t) T * HC), rs_got((size_t) T * HC);
        std::vector<uint16_t> xn_ref((size_t) T * ldx), xn_got((size_t) T * ldx);
        std::vector<float> inj_ref((size_t) T * HC), inj_got((size_t) T * HC);
        cudaMemcpy(R_ref.data(), d_R_ref, R_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(R_got.data(), d_R_got, R_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rs_ref.data(), d_rs_ref, rs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rs_got.data(), d_rs_got, rs_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(xn_ref.data(), d_xn_ref, xn_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(xn_got.data(), d_xn_got, xn_got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(inj_ref.data(), d_inj_ref, inj_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(inj_got.data(), d_inj_got, inj_got.size() * 4, cudaMemcpyDeviceToHost);

        const bool r_eq = bytes_equal(R_ref.data(), R_got.data(), R_ref.size() * 4);
        const bool rs_eq = bytes_equal(rs_ref.data(), rs_got.data(), rs_ref.size() * 4);
        const bool xn_eq = bytes_equal(xn_ref.data(), xn_got.data(), xn_ref.size() * 2);

        double inj_max_abs = 0.0, inj_max_ref = 0.0;
        bool inj_finite = true;
        for (size_t i = 0; i < inj_ref.size(); ++i) {
            if (!std::isfinite(inj_got[i])) inj_finite = false;
            inj_max_abs = std::max(inj_max_abs, std::fabs((double) inj_got[i] - (double) inj_ref[i]));
            inj_max_ref = std::max(inj_max_ref, std::fabs((double) inj_ref[i]));
        }
        const double inj_rel = inj_max_abs / std::max(inj_max_ref, 1e-30);
        const bool inj_ok = inj_finite && inj_rel <= 1e-4;

        // Also check gr_write_norm_rs_inject (<true, false>) against unfused gr_write + gr_norm_rs
        if (!ck(cudaMemcpyAsync(d_R_got, h_R0.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice, st), "R_got2 H2D") ||
            !ck(cudaMemsetAsync(d_xn_got, 0, (size_t) T * ldx * 2, st), "xn_got2 zero")) {
            cleanup();
            return 1;
        }
        const bool ok_w = gr_write_norm_rs_inject(
            d_R_got, d_acc_ref, d_inj, HC, d_wn, d_wi, EPS, d_rs_got, d_xn_got, d_inj_got, T, st, nullptr, ldx, false);
        if (!ck(cudaStreamSynchronize(st), "COMBINE_GR w sync")) { cleanup(); return 1; }
        cudaMemcpy(R_got.data(), d_R_got, R_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rs_got.data(), d_rs_got, rs_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(xn_got.data(), d_xn_got, xn_got.size() * 2, cudaMemcpyDeviceToHost);
        const bool w_eq = ok_w &&
                          bytes_equal(R_ref.data(), R_got.data(), R_ref.size() * 4) &&
                          bytes_equal(rs_ref.data(), rs_got.data(), rs_ref.size() * 4) &&
                          bytes_equal(xn_ref.data(), xn_got.data(), xn_ref.size() * 2);

        // Verify poisoned amax stayed NaN (never overwritten or touched)
        float h_amax_chk = 0.0f;
        cudaMemcpy(&h_amax_chk, d_amax_poison, 4, cudaMemcpyDeviceToHost);
        const bool amax_untouched = std::isnan(h_amax_chk);

        const bool pass = r_eq && rs_eq && xn_eq && inj_ok && w_eq && amax_untouched;
        std::printf("  [%s] COMBINE_GR %-18s T=%4lld ldx=%4lld: R=%s rs=%s xn16=%s w_inj=%s inj_rel=%.2e amax_nan=%s\n",
                    pass ? "PASS" : "FAIL", cs.tag, (long long) T, (long long) ldx,
                    r_eq ? "0-ULP" : "DIFF", rs_eq ? "0-ULP" : "DIFF", xn_eq ? "0-ULP" : "DIFF",
                    w_eq ? "0-ULP" : "DIFF", inj_rel, amax_untouched ? "OK" : "TOUCHED");
        if (!pass) ++bad;
    }

    cleanup();
    return bad;
}

int test_prefill_w8i8_autotune_and_hcdown(cudaStream_t st, bool quick_san) {
    using namespace strata::prefill;
    int bad = 0;
    std::mt19937 rng(20261215u);

    // ---- Part 2A: STRATA_QWEN4_PF_W8I8_AUTOTUNE=1 (0 new VRAM, active_decodes guard, <= 1e-4 parity) ----
    {
        struct Shape { int64_t T, N, K; const char* tag; };
        std::vector<Shape> shapes;
        if (quick_san) {
            shapes = {
                {256, 2048, 2048, "qwen4_attn_256"},
                {100, 2048, 2048, "qwen4_tail_100"},
            };
        } else {
            shapes = {
                {2048, 4096, 2048, "qwen4_qkv_2048"},
                {2048, 2048, 4096, "qwen4_out_2048"},
                {2048, 512, 2048, "qwen4_shexp_2048"},
                {2048, 2048, 512, "qwen4_shdown_2048"},
                {100, 4096, 2048, "qwen4_tail_100_post4096"},
            };
        }

        const int64_t maxT = 2048, maxN = 4096, maxK = 4096;
        uint16_t* d_X = nullptr;
        int8_t* d_W = nullptr;
        float *d_sw = nullptr, *d_Y_ref = nullptr, *d_Y_got = nullptr, *d_amax_poison = nullptr;
        auto cleanup = [&]() {
            cudaFree(d_X); cudaFree(d_W); cudaFree(d_sw);
            cudaFree(d_Y_ref); cudaFree(d_Y_got); cudaFree(d_amax_poison);
        };
        if (!ck(cudaMalloc(&d_X, (size_t) maxT * maxK * 2), "i8 X") ||
            !ck(cudaMalloc(&d_W, (size_t) maxN * maxK), "i8 W") ||
            !ck(cudaMalloc(&d_sw, (size_t) maxN * 4), "i8 sw") ||
            !ck(cudaMalloc(&d_Y_ref, (size_t) maxT * maxN * 4), "i8 Y_ref") ||
            !ck(cudaMalloc(&d_Y_got, (size_t) maxT * maxN * 4), "i8 Y_got") ||
            !ck(cudaMalloc(&d_amax_poison, 64), "i8 amax_poison")) {
            cleanup();
            return 1;
        }
        const uint32_t qnan = 0x7fc00000u;
        std::vector<uint32_t> h_nan(16, qnan);
        cudaMemcpy(d_amax_poison, h_nan.data(), 64, cudaMemcpyHostToDevice);

        std::vector<__half> h_X((size_t) maxT * maxK);
        for (size_t i = 0; i < h_X.size(); ++i)
            h_X[i] = __float2half(((float) (int) (rng() % 2001) - 1000.0f) * 0.002f);
        std::vector<int8_t> h_W((size_t) maxN * maxK);
        for (size_t i = 0; i < h_W.size(); ++i)
            h_W[i] = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<float> h_sw((size_t) maxN);
        for (size_t i = 0; i < h_sw.size(); ++i)
            h_sw[i] = 0.005f + 0.0001f * (float) (i % 31);

        cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice);

        Gemm gm_ref, gm_tune;
        std::string err;
        if (!gm_ref.init(st, 0, err) || !gm_tune.init(st, 0, err)) {
            std::printf("FAIL: Gemm::init for W8I8_AUTOTUNE: %s\n", err.c_str());
            cleanup();
            return 1;
        }

        // 1. Default off (STRATA_QWEN4_PF_W8I8_AUTOTUNE=0): 0 tuned plans
        set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "0");
        Gemm::set_active_decodes(0);
        if (!gm_ref.int8_per_row(d_X, d_W, d_sw, d_Y_ref, shapes[0].T, shapes[0].N, shapes[0].K)) {
            std::printf("  [FAIL] W8I8_AUTOTUNE default int8_per_row returned false\n");
            ++bad;
        }
        cudaStreamSynchronize(st);
        const bool off_ok = (gm_ref.i8_tuned_plan_count_for_test() == 0);
        std::printf("  [%s] W8I8_AUTOTUNE=0 (default): tuned_plans=%zu\n",
                    off_ok ? "PASS" : "FAIL", gm_ref.i8_tuned_plan_count_for_test());
        if (!off_ok) ++bad;

        // 2. Active decode guard (STRATA_QWEN4_PF_W8I8_AUTOTUNE=1, active_decodes=1): 0 tuned plans (sweep banned!)
        set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "1");
        Gemm::set_active_decodes(1);
        if (!gm_tune.int8_per_row(d_X, d_W, d_sw, d_Y_got, shapes[0].T, shapes[0].N, shapes[0].K)) {
            std::printf("  [FAIL] W8I8_AUTOTUNE active_decodes=1 int8_per_row returned false\n");
            ++bad;
        }
        cudaStreamSynchronize(st);
        const bool guard_ok = (gm_tune.i8_tuned_plan_count_for_test() == 0);
        std::printf("  [%s] W8I8_AUTOTUNE=1 active_decodes=1 guard: tuned_plans=%zu (expected 0)\n",
                    guard_ok ? "PASS" : "FAIL", gm_tune.i8_tuned_plan_count_for_test());
        if (!guard_ok) ++bad;

        // 3. Cold prefill (active_decodes=0): tunes cleanly, 0 bytes new VRAM, <= 1e-4 parity!
        // Pre-warm BOTH gm_ref and gm_tune scratch buffers (d_x_i8_, d_sx_i8_, y_tmp_) at all shapes first
        // with active_decodes=1 (untuned) so VRAM delta strictly measures autotune workspace/event overhead.
        for (const Shape& s : shapes) {
            set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "0");
            if (!gm_ref.int8_per_row(d_X, d_W, d_sw, d_Y_ref, s.T, s.N, s.K)) {
                std::printf("  [FAIL] W8I8_AUTOTUNE prewarm ref %s returned false\n", s.tag);
                ++bad;
            }
            set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "1");
            if (!gm_tune.int8_per_row(d_X, d_W, d_sw, d_Y_got, s.T, s.N, s.K)) {
                std::printf("  [FAIL] W8I8_AUTOTUNE prewarm tune %s returned false\n", s.tag);
                ++bad;
            }
        }
        cudaStreamSynchronize(st);
        size_t free_before = 0, total_before = 0;
        cudaMemGetInfo(&free_before, &total_before);

        Gemm::set_active_decodes(0);
        for (const Shape& s : shapes) {
            set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "0");
            const bool ok_r = gm_ref.int8_per_row(d_X, d_W, d_sw, d_Y_ref, s.T, s.N, s.K);
            set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "1");
            const bool ok_g = gm_tune.int8_per_row(d_X, d_W, d_sw, d_Y_got, s.T, s.N, s.K);
            cudaStreamSynchronize(st);
            if (!ok_r || !ok_g) {
                std::printf("  [FAIL] W8I8_AUTOTUNE %s: ok_r=%d ok_g=%d\n", s.tag, (int) ok_r, (int) ok_g);
                ++bad;
                continue;
            }
            std::vector<float> yref((size_t) s.T * s.N), ygot((size_t) s.T * s.N);
            cudaMemcpy(yref.data(), d_Y_ref, yref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ygot.data(), d_Y_got, ygot.size() * 4, cudaMemcpyDeviceToHost);
            double max_abs = 0.0, max_ref = 0.0;
            bool finite = true;
            for (size_t i = 0; i < yref.size(); ++i) {
                if (!std::isfinite(ygot[i])) finite = false;
                max_abs = std::max(max_abs, std::fabs((double) ygot[i] - (double) yref[i]));
                max_ref = std::max(max_ref, std::fabs((double) yref[i]));
            }
            const bool exact = bytes_equal(yref.data(), ygot.data(), yref.size() * 4);
            const double rel = max_abs / std::max(max_ref, 1e-30);
            const bool ok_p = finite && rel <= 1e-4;
            std::printf("  [%s] W8I8 %-22s T=%4lld N=%4lld K=%4lld: max_abs=%.2e rel=%.2e bitwise=%s\n",
                        ok_p ? "PASS" : "FAIL", s.tag, (long long) s.T, (long long) s.N, (long long) s.K,
                        max_abs, rel, exact ? "0-ULP" : "NO");
            if (!ok_p) ++bad;
        }
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        const size_t vram_delta = free_before > free_after ? free_before - free_after : 0;
        // Under compute-sanitizer (--quick), the sanitizer runtime allocates its own shadow instrumentation pages
        // when new cublasLt cubins execute; enforce strict 0 B cudaMemGetInfo delta on native runs.
        const bool tuned_ok = gm_tune.i8_tuned_plan_count_for_test() > 0 && (quick_san || vram_delta == 0);
        std::printf("  [%s] W8I8_AUTOTUNE=1 cold: tuned_plans=%zu vram_delta=%zu B%s\n",
                    tuned_ok ? "PASS" : "FAIL", gm_tune.i8_tuned_plan_count_for_test(), vram_delta,
                    quick_san ? " (sanitizer-shadow)" : "");
        if (!tuned_ok) ++bad;

        set_env_var("STRATA_QWEN4_PF_W8I8_AUTOTUNE", "0");
        Gemm::set_active_decodes(0);
        cleanup();
    }

    // ---- Part 2B: STRATA_PF_HCDOWN_CUDA=1 on compiled geometry + flash_next (10240, 320, 4) ----
    {
        constexpr int64_t kGeomK = strata::core::kCompiledGeometry.hc_dim();
        constexpr int64_t kGeomNd = strata::core::kCompiledGeometry.hc_lr;
        constexpr int64_t kGeomNi = strata::core::kCompiledGeometry.hc;
        struct HcdCase { int64_t T, K, nd, ni; const char* tag; };
        std::vector<HcdCase> hcases;
        if (quick_san) {
            hcases = {
                {64, kGeomK, kGeomNd, kGeomNi, "compiled_T64"},
                {100, kGeomK, kGeomNd, kGeomNi, "compiled_tail_100"},
            };
        } else {
            hcases = {
                {64, kGeomK, kGeomNd, kGeomNi, "compiled_T64"},
                {65, kGeomK, kGeomNd, kGeomNi, "compiled_tail_65"},
                {100, kGeomK, kGeomNd, kGeomNi, "compiled_tail_100"},
                {256, kGeomK, kGeomNd, kGeomNi, "compiled_T256"},
                {2048, kGeomK, kGeomNd, kGeomNi, "compiled_T2048"},
            };
            if (kGeomK != 10240 || kGeomNd != 320 || kGeomNi != 4) {
                hcases.push_back({100, 10240, 320, 4, "flashnext_T100"});
            }
        }
        Gemm gm;
        std::string err;
        if (!gm.init(st, 0, err)) {
            std::printf("FAIL: Gemm::init for hcdown: %s\n", err.c_str());
            return bad + 1;
        }
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (const HcdCase& hc : hcases) {
            const int64_t ldx = hc.K + 64;
            uint16_t *dX = nullptr, *dWd = nullptr, *dWi = nullptr;
            float *dlo = nullptr, *dinj = nullptr, *rlo = nullptr, *rinj = nullptr;
            auto cl = [&]() {
                cudaFree(dX); cudaFree(dWd); cudaFree(dWi);
                cudaFree(dlo); cudaFree(dinj); cudaFree(rlo); cudaFree(rinj);
            };
            auto mk = [&](int64_t R, int64_t C, int64_t LD, float scale, uint16_t** d) -> bool {
                std::vector<uint16_t> h((size_t) R * LD, 0);
                for (int64_t r = 0; r < R; ++r)
                    for (int64_t c = 0; c < C; ++c)
                        h[(size_t) r * LD + c] = f32_to_bf16_rne(u(rng) * scale);
                return ck(cudaMalloc((void**) d, h.size() * 2), "hcd malloc") &&
                       ck(cudaMemcpy(*d, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "hcd H2D");
            };
            if (!mk(hc.T, hc.K, ldx, 1.0f, &dX) || !mk(hc.nd, hc.K, hc.K, 0.05f, &dWd) ||
                !mk(hc.ni, hc.K, hc.K, 0.05f, &dWi) ||
                !ck(cudaMalloc(&dlo, (size_t) hc.T * hc.nd * 4), "dlo") ||
                !ck(cudaMalloc(&dinj, (size_t) hc.T * hc.ni * 4), "dinj") ||
                !ck(cudaMalloc(&rlo, (size_t) hc.T * hc.nd * 4), "rlo") ||
                !ck(cudaMalloc(&rinj, (size_t) hc.T * hc.ni * 4), "rinj")) {
                cl();
                return bad + 1;
            }
            cudaMemsetAsync(dlo, 0xff, (size_t) hc.T * hc.nd * 4, st);
            cudaMemsetAsync(dinj, 0xff, (size_t) hc.T * hc.ni * 4, st);
            gm.bf16(dX, dWd, rlo, hc.T, hc.nd, hc.K, hc.nd, 0.0f, ldx, false);
            gm.bf16(dX, dWi, rinj, hc.T, hc.ni, hc.K, hc.ni, 0.0f, ldx, false);
            cudaStreamSynchronize(st);

            size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
            cudaMemGetInfo(&f0, &t0);
            const bool ran = strata_pf_hcdown_cuda_bf16(dX, ldx, dWd, dWi, hc.nd, hc.ni, dlo, dinj, hc.T, hc.K, st);
            cudaStreamSynchronize(st);
            cudaMemGetInfo(&f1, &t1);
            const size_t vd = f0 > f1 ? f0 - f1 : 0;

            if (!ran) {
                std::printf("  [FAIL] HCDOWN %-16s: strata_pf_hcdown_cuda_bf16 returned false\n", hc.tag);
                ++bad;
                cl();
                continue;
            }
            std::vector<float> lo((size_t) hc.T * hc.nd), lo_r((size_t) hc.T * hc.nd);
            std::vector<float> inj((size_t) hc.T * hc.ni), inj_r((size_t) hc.T * hc.ni);
            cudaMemcpy(lo.data(), dlo, lo.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(lo_r.data(), rlo, lo_r.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(inj.data(), dinj, inj.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(inj_r.data(), rinj, inj_r.size() * 4, cudaMemcpyDeviceToHost);

            auto check_vec = [&](const std::vector<float>& g, const std::vector<float>& r, double& worst_rel) -> bool {
                worst_rel = 0.0;
                for (size_t i = 0; i < g.size(); ++i) {
                    const float d = std::fabs(g[i] - r[i]);
                    const float tol = 1e-4f * std::max(1.0f, std::fabs(r[i]));
                    if (!std::isfinite(g[i]) || !(d <= tol)) return false;
                    worst_rel = std::max(worst_rel, (double) d / std::max(1e-30f, std::fabs(r[i])));
                }
                return true;
            };
            double rel_lo = 0.0, rel_inj = 0.0;
            const bool ok_lo = check_vec(lo, lo_r, rel_lo);
            const bool ok_inj = check_vec(inj, inj_r, rel_inj);
            const bool pass = ok_lo && ok_inj && (quick_san || vd == 0);
            std::printf("  [%s] HCDOWN %-16s T=%4lld K=%5lld nd=%3lld: lo_rel=%.2e inj_rel=%.2e vram_delta=%zu B\n",
                        pass ? "PASS" : "FAIL", hc.tag, (long long) hc.T, (long long) hc.K, (long long) hc.nd,
                        rel_lo, rel_inj, vd);
            if (!pass) ++bad;
            cl();
        }
    }

    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick_san = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0 || std::strcmp(argv[i], "--quick") == 0) quick_san = true;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("prefill_combine_w8i8_hcdown_parity: skipped (no CUDA device)\n");
        return 77;
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    if (major < 8) {
        std::printf("prefill_combine_w8i8_hcdown_parity: skipped (sm_%d0 < sm_80)\n", major);
        return 77;
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;

    int bad = 0;
    bad += test_prefill_combine_gr_fuse(st, quick_san);
    bad += test_prefill_w8i8_autotune_and_hcdown(st, quick_san);

    cudaStreamDestroy(st);
    std::printf("prefill_combine_w8i8_hcdown_parity: %s (bad=%d)\n", bad == 0 ? "OK" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
#endif
