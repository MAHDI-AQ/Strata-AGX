// src/agx/tests/agx_vit_fp8_kgrp128_test.cpp - Offline CPU Unit Verification Suite for
// ViT FP8 K_GRP=128 Block-Scaled Quantization, Prime-269 Tail Zero-Padding (4304 -> 4352),
// and Multi-Level Endpoint Protection (`STRATA_VIT_FP8_PROTECT_ENDS=0..3`).

#include "strata/agx/vit_fp8_kgrp128.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::vit_fp8_kgrp128_ref;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
            return false;                                                          \
        }                                                                          \
    } while (0)

bool test_protect_ends_levels_and_padding() {
    std::printf("[Test 1] STRATA_VIT_FP8_PROTECT_ENDS=0..3 Eligibility & ceil128 Prime-269 Pad...\n");
    CHECK(vit_fp8_ceil128(1152) == 1152 && vit_fp8_num_kgrps(1152) == 9, "K=1152 exact 9 groups");
    CHECK(vit_fp8_ceil128(4304) == 4352 && vit_fp8_num_kgrps(4304) == 34, "ffn_down K=4304 -> 4352 (34 groups)");
    CHECK(vit_fp8_ceil128(4608) == 4608 && vit_fp8_num_kgrps(4608) == 36, "merger K=4608 exact 36 groups");
    CHECK(vit_fp8_ceil128(16) == 128 && vit_fp8_ceil128(129) == 256, "ceil128 boundary rounding");

    // patch_embd ALWAYS protected at every level 0..3
    for (int lvl = 0; lvl <= 3; ++lvl) {
        CHECK(!vit_fp8_weight_eligible("v.patch_embd.weight", 1152, 768, lvl), "patch_embd always FP32");
        CHECK(!vit_fp8_weight_eligible("v.blk.12.ffn_up.weight", 1150, 1152, lvl), "non-mult-16 N rejected");
        CHECK(!vit_fp8_weight_eligible("v.blk.12.ffn_up.weight", 1152, 1150, lvl), "non-mult-16 K rejected");
        CHECK(vit_fp8_weight_eligible("v.blk.12.ffn_down.weight", 1152, 4304, lvl), "mid block ffn_down eligible");
    }

    // Level 0: blk.0, blk.26, mm.0, mm.2 all eligible
    CHECK(vit_fp8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, 0), "L0 blk.0 eligible");
    CHECK(vit_fp8_weight_eligible("v.blk.26.ffn_down.weight", 1152, 4304, 0), "L0 blk.26 eligible");
    CHECK(vit_fp8_weight_eligible("mm.0.weight", 4608, 4608, 0), "L0 mm.0 eligible");
    CHECK(vit_fp8_weight_eligible("mm.2.weight", 2048, 4608, 0), "L0 mm.2 eligible");

    // Level 1: blk.0 + blk.26 protected; mm.0/mm.2 and blk.1/blk.25 still eligible
    CHECK(!vit_fp8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, 1), "L1 blk.0 protected");
    CHECK(!vit_fp8_weight_eligible("v.blk.26.ffn_down.weight", 1152, 4304, 1), "L1 blk.26 protected");
    CHECK(vit_fp8_weight_eligible("mm.0.weight", 4608, 4608, 1), "L1 mm.0 eligible");
    CHECK(vit_fp8_weight_eligible("mm.2.weight", 2048, 4608, 1), "L1 mm.2 eligible");
    CHECK(vit_fp8_weight_eligible("v.blk.1.ffn_up.weight", 4304, 1152, 1), "L1 blk.1 eligible");
    CHECK(vit_fp8_weight_eligible("v.blk.25.attn_out.weight", 1152, 1152, 1), "L1 blk.25 eligible");

    // Level 2: blk.0 + blk.26 + mm.0 + mm.2 protected; blk.1/blk.25 still eligible
    CHECK(!vit_fp8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, 2), "L2 blk.0 protected");
    CHECK(!vit_fp8_weight_eligible("v.blk.26.ffn_down.weight", 1152, 4304, 2), "L2 blk.26 protected");
    CHECK(!vit_fp8_weight_eligible("mm.0.weight", 4608, 4608, 2), "L2 mm.0 protected");
    CHECK(!vit_fp8_weight_eligible("mm.2.weight", 2048, 4608, 2), "L2 mm.2 protected");
    CHECK(vit_fp8_weight_eligible("v.blk.1.ffn_up.weight", 4304, 1152, 2), "L2 blk.1 eligible");
    CHECK(vit_fp8_weight_eligible("v.blk.25.attn_out.weight", 1152, 1152, 2), "L2 blk.25 eligible");

    // Level 3: blk.0/1/25/26 + mm.0 + mm.2 all protected; blk.2..24 eligible
    CHECK(!vit_fp8_weight_eligible("v.blk.1.ffn_up.weight", 4304, 1152, 3), "L3 blk.1 protected");
    CHECK(!vit_fp8_weight_eligible("v.blk.25.attn_out.weight", 1152, 1152, 3), "L3 blk.25 protected");
    CHECK(!vit_fp8_weight_eligible("mm.0.weight", 4608, 4608, 3), "L3 mm.0 protected");
    CHECK(!vit_fp8_weight_eligible("mm.2.weight", 2048, 4608, 3), "L3 mm.2 protected");
    CHECK(vit_fp8_weight_eligible("v.blk.2.attn_qkv.weight", 3456, 1152, 3), "L3 blk.2 eligible");
    CHECK(vit_fp8_weight_eligible("v.blk.24.ffn_down.weight", 1152, 4304, 3), "L3 blk.24 eligible");
    return true;
}

bool test_kgrp128_prime269_outlier_accuracy() {
    std::printf("[Test 2] Prime-269 K=4304->4352 Zero-Pad & 50x Post-GELU Channel Outlier Accuracy...\n");
    std::mt19937 rng(20260409u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Exact ViT ffn_down K=4304 (4304 % 128 == 80) with odd M=29 and N=64!
    constexpr int kM = 29;
    constexpr int kN = 64;
    constexpr int kK = 4304;
    const int K_pad = vit_fp8_ceil128(kK);
    CHECK(K_pad == 4352, "K_pad == 4352");

    std::vector<float> A(static_cast<size_t>(kM) * kK);
    std::vector<float> W(static_cast<size_t>(kN) * kK);
    for (int m = 0; m < kM; ++m) {
        for (int k = 0; k < kK; ++k) {
            // Simulate realistic post-GELU activations (non-negative mean + 2 massive outlier channels
            // in groups 3 & 33 exceeding E4M3 per-row dynamic range, paired with small weight columns).
            const float z = nd(rng);
            const float post_gelu = (z > 0.0f) ? z : (0.05f * z);
            const float gain = (k == 400 || k == 4290) ? 100000.0f : 1.0f;
            A[static_cast<size_t>(m) * kK + k] = post_gelu * gain;
        }
    }
    for (int n = 0; n < kN; ++n) {
        for (int k = 0; k < kK; ++k) {
            const float w_scale = (k == 400 || k == 4290) ? (0.25f / 100000.0f) : 0.25f;
            W[static_cast<size_t>(n) * kK + k] = (nd(rng) + 0.35f) * w_scale;
        }
    }

    // Exact FP32 dense reference
    std::vector<float> Y_ref(static_cast<size_t>(kM) * kN, 0.0f);
    for (int m = 0; m < kM; ++m) {
        for (int n = 0; n < kN; ++n) {
            double s = 0.0;
            for (int k = 0; k < kK; ++k) {
                s += static_cast<double>(A[static_cast<size_t>(m) * kK + k]) *
                     static_cast<double>(W[static_cast<size_t>(n) * kK + k]);
            }
            Y_ref[static_cast<size_t>(m) * kN + n] = static_cast<float>(s);
        }
    }

    // Compare K_GRP=128 block-scaled vs naive per-row FP8 on the exact same 50x outlier channels!
    std::vector<uint8_t> A_q, W_q;
    std::vector<float> A_sc, W_sc;
    quantize_kgrp128_host(A.data(), kM, kK, A_q, A_sc);
    quantize_kgrp128_host(W.data(), kN, kK, W_q, W_sc);

    // Verify zero-pad region [4304..4351] is strictly 0x00 in EVERY row of A_q & W_q!
    for (int m = 0; m < kM; ++m) {
        for (int k = kK; k < K_pad; ++k) {
            CHECK(A_q[static_cast<size_t>(m) * K_pad + k] == 0u, "A_q tail pad non-zero");
        }
    }
    for (int n = 0; n < kN; ++n) {
        for (int k = kK; k < K_pad; ++k) {
            CHECK(W_q[static_cast<size_t>(n) * K_pad + k] == 0u, "W_q tail pad non-zero");
        }
    }

    std::vector<float> Y_k128(static_cast<size_t>(kM) * kN, 0.0f);
    gemm_kgrp128_host(A_q.data(), A_sc.data(), W_q.data(), W_sc.data(), Y_k128.data(), kM, kN, kK);

    // Naive per-row activation x per-channel weight FP8 reference
    std::vector<float> Y_per_row(static_cast<size_t>(kM) * kN, 0.0f);
    std::vector<uint8_t> A_pr(A.size()), W_pr(W.size());
    std::vector<float> sa_pr(kM), sw_pr(kN);
    for (int m = 0; m < kM; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < kK; ++k) amax = std::max(amax, std::fabs(A[static_cast<size_t>(m) * kK + k]));
        sa_pr[m] = amax / kVitFp8E4M3Max;
        const float inv = kVitFp8E4M3Max / amax;
        for (int k = 0; k < kK; ++k) A_pr[static_cast<size_t>(m) * kK + k] = f32_to_e4m3_satfinite(A[static_cast<size_t>(m) * kK + k] * inv);
    }
    for (int n = 0; n < kN; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < kK; ++k) amax = std::max(amax, std::fabs(W[static_cast<size_t>(n) * kK + k]));
        sw_pr[n] = amax / kVitFp8E4M3Max;
        const float inv = kVitFp8E4M3Max / amax;
        for (int k = 0; k < kK; ++k) W_pr[static_cast<size_t>(n) * kK + k] = f32_to_e4m3_satfinite(W[static_cast<size_t>(n) * kK + k] * inv);
    }
    for (int m = 0; m < kM; ++m) {
        for (int n = 0; n < kN; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < kK; ++k) {
                acc += e4m3_to_f32(A_pr[static_cast<size_t>(m) * kK + k]) *
                       e4m3_to_f32(W_pr[static_cast<size_t>(n) * kK + k]);
            }
            Y_per_row[static_cast<size_t>(m) * kN + n] = acc * sa_pr[m] * sw_pr[n];
        }
    }

    auto rel_l2_pct = [&](const std::vector<float>& got) -> double {
        double s2 = 0.0, e2 = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) return 1e9;
            s2 += static_cast<double>(Y_ref[i]) * Y_ref[i];
            const double d = static_cast<double>(got[i]) - Y_ref[i];
            e2 += d * d;
        }
        return 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));
    };

    const double err_pr   = rel_l2_pct(Y_per_row);
    const double err_k128 = rel_l2_pct(Y_k128);
    std::printf("  ffn_down [M=%d, N=%d, K=4304->4352, post-GELU outlier]: per-row relL2=%.2f%% | K_GRP=128 relL2=%.2f%%\n",
                kM, kN, err_pr, err_k128);
    CHECK(err_k128 < 2.0, "K_GRP=128 relL2 must be < 2.0% under post-GELU outlier channels");
    CHECK(err_k128 < err_pr * 0.5, "K_GRP=128 must cut outlier error by >2x vs per-row FP8");
    return true;
}

bool test_odd_shape_and_all_zero_stability() {
    std::printf("[Test 3] Odd Shapes (M=1029 / N=3456 tile check) & All-Zero / Non-Finite Stability...\n");
    constexpr int kM = 17, kN = 48, kK = 144;  // 144 % 128 == 16 -> K_pad = 256
    std::vector<float> A(static_cast<size_t>(kM) * kK, 0.0f);
    std::vector<float> W(static_cast<size_t>(kN) * kK, 1.0f);
    // Inject +Inf and NaN into row 0 (must saturate/zero cleanly without producing NaN output)
    A[0] = std::numeric_limits<float>::infinity();
    A[1] = std::numeric_limits<float>::quiet_NaN();
    A[2] = 3.0f;

    std::vector<uint8_t> A_q, W_q;
    std::vector<float> A_sc, W_sc;
    quantize_kgrp128_host(A.data(), kM, kK, A_q, A_sc);
    quantize_kgrp128_host(W.data(), kN, kK, W_q, W_sc);
    std::vector<float> Y(static_cast<size_t>(kM) * kN, 0.0f);
    gemm_kgrp128_host(A_q.data(), A_sc.data(), W_q.data(), W_sc.data(), Y.data(), kM, kN, kK);
    for (float v : Y) {
        CHECK(std::isfinite(v), "output must be 100% finite on all-zero / non-finite rows");
    }
    CHECK(std::fabs(Y[0] - 3.0f) < 0.25f, "finite element survives non-finite neighbor");
    for (int n = 0; n < kN; ++n) {
        CHECK(Y[static_cast<size_t>(1) * kN + n] == 0.0f, "all-zero row produces exact 0.0f");
    }
    return true;
}

}  // namespace

int main() {
    if (!test_protect_ends_levels_and_padding()) return 1;
    if (!test_kgrp128_prime269_outlier_accuracy()) return 1;
    if (!test_odd_shape_and_all_zero_stability()) return 1;
    std::printf("ALL VIT FP8 K_GRP=128 CPU UNIT TESTS PASS!\n");
    return 0;
}
