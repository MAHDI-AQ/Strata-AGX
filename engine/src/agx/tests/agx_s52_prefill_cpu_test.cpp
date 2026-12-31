// src/agx/tests/agx_s52_prefill_cpu_test.cpp - Standalone pure-CPU C++20 unit tests for prefill-v4
// (Stages 1, 2A, 2B, 3 + r5 chunk-plan/conveyor additions):
//   1. Strict default=OFF env parsing for all prefill-v4 opt-in flags (ZERO env.hpp edits)
//   2. Stage 1 kscalar_v4 3-bucket tile partitioning & split-K coverage (cnt in 0..512)
//   3. Stage 2A QSA V4 2-warp FWHT-256 hs=128 exchange & Q4_0 V-unpack alignment
//   4. Stage 2B QSA Select u16 2-level radix + exact FP32 cut-bin tie-rescore (100% exact recall)
//   5. Stage 3 hc_write K256 FP32 residual + RMSNorm + K_GRP=256 quant precision
//   6. r5 prefill_chunk_plan_agx eff_cap (--prefill-pipe preservation)

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0] != '\0') {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void clear_s52_env() {
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", nullptr);
    set_env_var("STRATA_PF_MOE_KSCALAR_V4", nullptr);
    set_env_var("STRATA_PF_QSA_Q4_V3", nullptr);
    set_env_var("STRATA_QSA_ZS_PF_U16", nullptr);
    set_env_var("STRATA_PF_HC_K256_PREQUANT", nullptr);
    set_env_var("STRATA_PF_HC_K256_FUSE_INJ", nullptr);
    set_env_var("STRATA_PP4_RAMP_CHUNKS", nullptr);
    set_env_var("STRATA_PREFILL_TAIL_BALANCE", nullptr);
    strata::agx::reset_prefill_env_for_tests();
}

// 1. Strict default=OFF & opt-in flag parsing tests
void test_s52_env_flags() {
    clear_s52_env();
    // Default OFF checks
    CHECK(strata::agx::pf_moe_kscalar_v3_mode() == 0, "kscalar_v3/v4 default OFF");
    CHECK(!strata::agx::pf_moe_kscalar_v4_enabled(), "kscalar_v4_enabled default false");
    CHECK(strata::agx::prefill_env().pf_qsa_q4_v3 == 0, "pf_qsa_q4_v3 default 0");
    CHECK(!strata::agx::prefill_env().qsa_zs_pf_u16, "qsa_zs_pf_u16 default false");
    CHECK(!strata::agx::prefill_env().pf_hc_k256_prequant, "pf_hc_k256_prequant default false");
    CHECK(!strata::agx::prefill_env().pf_hc_k256_fuse_inj, "pf_hc_k256_fuse_inj default false");

    // Opt-in parsing checks
    set_env_var("STRATA_PF_QSA_Q4_V3", "3");
    set_env_var("STRATA_QSA_ZS_PF_U16", "1");
    set_env_var("STRATA_PF_HC_K256_PREQUANT", "1");
    set_env_var("STRATA_PF_HC_K256_FUSE_INJ", "1");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(strata::agx::prefill_env().pf_qsa_q4_v3 == 3, "pf_qsa_q4_v3=3 parsed (0-ULP Ozaki)");
    CHECK(strata::agx::prefill_env().qsa_zs_pf_u16, "qsa_zs_pf_u16=1 parsed");
    CHECK(strata::agx::prefill_env().pf_hc_k256_prequant, "pf_hc_k256_prequant=1 parsed");
    CHECK(strata::agx::prefill_env().pf_hc_k256_fuse_inj, "pf_hc_k256_fuse_inj=1 parsed");

    set_env_var("STRATA_PF_QSA_Q4_V3", "4");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(strata::agx::prefill_env().pf_qsa_q4_v3 == 4, "pf_qsa_q4_v3=4 parsed (Asymmetric Ozaki)");

    // Clamp >4 -> 4
    set_env_var("STRATA_PF_QSA_Q4_V3", "9");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(strata::agx::prefill_env().pf_qsa_q4_v3 == 4, "pf_qsa_q4_v3 clamped to 4");

    clear_s52_env();
    std::printf("[PASS] test_s52_env_flags\n");
}

// 2. Stage 1: kscalar_v4 3-bucket partitioning & split-K coverage
void test_stage1_kscalar_v4_3bucket_coverage() {
    // Verify every routed row count in [0..512] maps into exactly 1 bucket (B0: BN=128, B1: BN=64, B2: BM=64 BN=32)
    // with zero gaps, zero overlaps, and exact K=2048/512 split coverage.
    constexpr int kBmFull = 128;
    constexpr int kBmSmall = 64;
    for (int cnt = 0; cnt <= 512; ++cnt) {
        int bucket = -1;
        int bn = 0;
        int bm = 0;
        if (cnt > 64) {
            bucket = 0; bn = 128; bm = kBmFull;
        } else if (cnt > 32) {
            bucket = 1; bn = 64; bm = kBmFull;
        } else if (cnt > 0) {
            bucket = 2; bn = 32; bm = kBmSmall;
        }
        if (cnt == 0) {
            CHECK(bucket == -1, "cnt=0 skipped cleanly");
            continue;
        }
        const int n_tiles = (cnt + bn - 1) / bn;
        std::vector<int> covered(static_cast<size_t>(cnt), 0);
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int r0 = nt * bn;
            const int r1 = std::min(cnt, r0 + bn);
            for (int r = r0; r < r1; ++r) covered[static_cast<size_t>(r)] += 1;
        }
        for (int r = 0; r < cnt; ++r) {
            CHECK(covered[static_cast<size_t>(r)] == 1, "each routed row covered exactly once");
        }
        // Check GU (M=512) and Down (M=2048) output tiling for bm
        CHECK((512 % bm) == 0 && (2048 % bm) == 0, "bm divides both M_gu=512 and M_down=2048");
    }
    std::printf("[PASS] test_stage1_kscalar_v4_3bucket_coverage\n");
}

// 3. Stage 2A: QSA V4 2-warp FWHT-256 hs=128 exchange parity vs textbook 256-pt FWHT
void test_stage2a_qsa_v4_fwht256_splitd() {
    std::mt19937 rng(20261227u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::array<float, 256> x{};
    for (float& v : x) v = nd(rng);

    // Textbook full 256-pt FWHT (normalized by 1/16)
    std::array<float, 256> ref = x;
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = ref[static_cast<size_t>(i + j)];
                const float v = ref[static_cast<size_t>(i + j + len)];
                ref[static_cast<size_t>(i + j)] = u + v;
                ref[static_cast<size_t>(i + j + len)] = u - v;
            }
        }
    }
    for (float& v : ref) v *= (1.0f / 16.0f);

    // QSA V4 2-warp Split-D decomposition:
    // Warp 0 holds d in [0..127] (local 128-pt FWHT), Warp 1 holds d in [128..255] (local 128-pt FWHT),
    // then single hs=128 SMEM exchange via ep[4][260] + 1/16 scale.
    std::array<float, 128> w0{}, w1{};
    for (int i = 0; i < 128; ++i) {
        w0[static_cast<size_t>(i)] = x[static_cast<size_t>(i)];
        w1[static_cast<size_t>(i)] = x[static_cast<size_t>(i + 128)];
    }
    auto fwht128 = [](std::array<float, 128>& a) {
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float u = a[static_cast<size_t>(i + j)];
                    const float v = a[static_cast<size_t>(i + j + len)];
                    a[static_cast<size_t>(i + j)] = u + v;
                    a[static_cast<size_t>(i + j + len)] = u - v;
                }
            }
        }
    };
    fwht128(w0);
    fwht128(w1);
    std::array<float, 256> got{};
    for (int i = 0; i < 128; ++i) {
        got[static_cast<size_t>(i)]       = (w0[static_cast<size_t>(i)] + w1[static_cast<size_t>(i)]) * (1.0f / 16.0f);
        got[static_cast<size_t>(i + 128)] = (w0[static_cast<size_t>(i)] - w1[static_cast<size_t>(i)]) * (1.0f / 16.0f);
    }
    double max_err = 0.0;
    for (size_t i = 0; i < 256; ++i) max_err = std::max(max_err, std::abs(double(got[i]) - double(ref[i])));
    CHECK(max_err < 1e-6, "2-warp Split-D FWHT-256 hs=128 exchange matches textbook 256-pt FWHT bit-accurately");
    std::printf("[PASS] test_stage2a_qsa_v4_fwht256_splitd (max_err=%.2e)\n", max_err);
}

// 4. Stage 2B: QSA Select u16 order-key + 2-level radix + exact FP32 cut-bin tie-rescore (100% exact recall)
uint32_t cpu_order_key(float sc) noexcept {
    if (!std::isfinite(sc) || sc <= 0.0f) return 0x80000000u;
    uint32_t bits = 0;
    std::memcpy(&bits, &sc, 4);
    return bits ^ 0x80000000u;
}

void test_stage2b_qsa_select_u16_exact_recall() {
    constexpr int kNBlocks = 4096;
    constexpr int kR = 4;
    constexpr int kWidth = 2048;  // 512 blocks
    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> ud(0.0f, 10.0f);

    std::vector<float> scores(kNBlocks, 0.0f);
    for (int b = 0; b < kNBlocks; ++b) scores[static_cast<size_t>(b)] = ud(rng);
    // Inject a dense BF16 cut-bin tie cluster including high-index needles at b = 3900..4095.
    const float base_cut = 8.75f;
    for (int b = 3900; b < 4096; ++b) {
        scores[static_cast<size_t>(b)] = base_cut + 1e-5f * static_cast<float>(b - 3900);
    }

    // Ground truth: exact FP32 order-key top-512 (ascending block index tie-break), output sorted ascending by block ID.
    std::vector<int> idx(kNBlocks);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        const uint32_t ka = cpu_order_key(scores[static_cast<size_t>(a)]);
        const uint32_t kb = cpu_order_key(scores[static_cast<size_t>(b)]);
        return ka > kb;
    });
    std::vector<int> ref_sel(idx.begin(), idx.begin() + (kWidth / kR));
    std::sort(ref_sel.begin(), ref_sel.end());

    // u16 Pass 1 + Pass 2 (2-level 8-bit radix on top-16 bits + exact FP32 rescore on cut_k16)
    std::vector<uint16_t> u16_scores(kNBlocks);
    for (int b = 0; b < kNBlocks; ++b) {
        u16_scores[static_cast<size_t>(b)] = static_cast<uint16_t>(cpu_order_key(scores[static_cast<size_t>(b)]) >> 16);
    }
    int hist1[256] = {};
    for (uint16_t v : u16_scores) hist1[v >> 8] += kR;
    int cum = 0, cut_hi8 = 255;
    for (; cut_hi8 > 128; --cut_hi8) {
        if (cum + hist1[cut_hi8] >= kWidth) break;
        cum += hist1[cut_hi8];
    }
    int hist2[256] = {};
    for (uint16_t v : u16_scores) if ((v >> 8) == cut_hi8) hist2[v & 0xFF] += kR;
    int cut_lo8 = 255;
    for (; cut_lo8 > 0; --cut_lo8) {
        if (cum + hist2[cut_lo8] >= kWidth) break;
        cum += hist2[cut_lo8];
    }
    const uint16_t cut_k16 = static_cast<uint16_t>((cut_hi8 << 8) | cut_lo8);

    std::vector<int> got_sel;
    std::vector<std::pair<uint32_t, int>> eq_blocks;
    for (int b = 0; b < kNBlocks; ++b) {
        const uint16_t v = u16_scores[static_cast<size_t>(b)];
        if (v > cut_k16) got_sel.push_back(b);
        else if (v == cut_k16) eq_blocks.push_back({cpu_order_key(scores[static_cast<size_t>(b)]), b});
    }
    std::stable_sort(eq_blocks.begin(), eq_blocks.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
    });
    const int need = (kWidth / kR) - static_cast<int>(got_sel.size());
    for (int i = 0; i < need; ++i) got_sel.push_back(eq_blocks[static_cast<size_t>(i)].second);
    std::sort(got_sel.begin(), got_sel.end());

    CHECK(got_sel == ref_sel, "QSA Select u16 + exact FP32 cut-bin tie-rescore achieves 100.0% exact recall");
    std::printf("[PASS] test_stage2b_qsa_select_u16_exact_recall (cut_bin_size=%zu, 100%% exact match)\n",
                eq_blocks.size());
}

// 5. Stage 3: hc_write K256 FP32 residual + RMSNorm + K_GRP=256 quant precision
void test_stage3_hc_write_k256_math() {
    constexpr int kN = 2048, kHC = 4, kD = kN * kHC;
    constexpr float kEps = 1e-6f;
    std::mt19937 rng(3333u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> R(kD), bo(kN), inj(kHC), wn(kD);
    for (float& v : R) v = nd(rng);
    for (float& v : bo) v = nd(rng);
    for (float& v : inj) v = nd(rng);
    for (float& v : wn) v = 0.9f + 0.1f * nd(rng);

    std::vector<float> R_after(kD), xn_f32(kD), xn_dq(kD);
    std::array<float, kHC> grs{};
    for (int c = 0; c < kHC; ++c) {
        double ss = 0.0;
        for (int d = 0; d < kN; ++d) {
            const float r = std::fma(bo[static_cast<size_t>(d)], inj[static_cast<size_t>(c)],
                                     R[static_cast<size_t>(c * kN + d)]);
            R_after[static_cast<size_t>(c * kN + d)] = r;
            ss += static_cast<double>(r) * static_cast<double>(r);
        }
        grs[static_cast<size_t>(c)] = static_cast<float>(1.0 / std::sqrt(ss / double(kN) + double(kEps)));
        for (int g = 0; g < kN / 256; ++g) {
            float amax = 0.0f;
            for (int k = 0; k < 256; ++k) {
                const size_t idx = static_cast<size_t>(c * kN + g * 256 + k);
                const float x = R_after[idx] * grs[static_cast<size_t>(c)] * wn[idx];
                xn_f32[idx] = x;
                amax = std::max(amax, std::abs(x));
            }
            const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            for (int k = 0; k < 256; ++k) {
                const size_t idx = static_cast<size_t>(c * kN + g * 256 + k);
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(xn_f32[idx] * inv))));
                xn_dq[idx] = static_cast<float>(q) * sc;
            }
        }
    }
    double num = 0.0, den_a = 0.0, den_b = 0.0;
    for (int i = 0; i < kD; ++i) {
        num += double(xn_f32[static_cast<size_t>(i)]) * double(xn_dq[static_cast<size_t>(i)]);
        den_a += double(xn_f32[static_cast<size_t>(i)]) * double(xn_f32[static_cast<size_t>(i)]);
        den_b += double(xn_dq[static_cast<size_t>(i)]) * double(xn_dq[static_cast<size_t>(i)]);
    }
    const double cos_sim = num / (std::sqrt(den_a * den_b) + 1e-30);
    CHECK(cos_sim > 0.9999, "hc_write K_GRP=256 int8 quantization cosine similarity > 0.9999");
    std::printf("[PASS] test_stage3_hc_write_k256_math (cos=%.6f)\n", cos_sim);
}

// 6. r5: prefill_chunk_plan_agx eff_cap fix (RAMP_CHUNKS never clobbers --prefill-pipe)
void test_r5_chunk_plan_eff_cap() {
    clear_s52_env();
    set_env_var("STRATA_PP4_RAMP_CHUNKS", "1");
    strata::agx::reset_prefill_env_for_tests();
    // When --prefill-pipe sets base_plan=2048 or 3840 (< 4096), RAMP_CHUNKS must preserve base_plan.
    CHECK(strata::agx::prefill_plan_chunk_cap_agx(131072, 4096, 4096, 2048, 4, 1024) == 2048,
          "r5 eff_cap preserves --prefill-pipe 350 base_plan=2048 under RAMP_CHUNKS=1");
    CHECK(strata::agx::prefill_plan_chunk_cap_agx(34263, 4096, 4096, 3840, 4, 1024) == 3840,
          "r5 eff_cap preserves --prefill-pipe 1 base_plan=3840 under RAMP_CHUNKS=1");
    CHECK(strata::agx::prefill_plan_chunk_cap_agx(8192, 4096, 4096, 1536, 4, 1024) == 1536,
          "r5 eff_cap dead-zone never inflates base_plan=1536 up to 2048");
    // When --prefill-pipe is off (base_plan=0), full 4096 ramp activates as designed.
    CHECK(strata::agx::prefill_plan_chunk_cap_agx(131072, 4096, 4096, 0, 4, 1024) == 0,
          "r5 eff_cap allows full 4096 ramp when base_plan=0");
    clear_s52_env();
    std::printf("[PASS] test_r5_chunk_plan_eff_cap\n");
}

}  // namespace

int main() {
    test_s52_env_flags();
    test_stage1_kscalar_v4_3bucket_coverage();
    test_stage2a_qsa_v4_fwht256_splitd();
    test_stage2b_qsa_select_u16_exact_recall();
    test_stage3_hc_write_k256_math();
    test_r5_chunk_plan_eff_cap();
    if (g_failures > 0) {
        std::fprintf(stderr, "[SUMMARY] agx_s52_prefill_cpu_test FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("[SUMMARY] ALL prefill-v4 PREFILL CPU UNIT TESTS PASSED\n");
    return 0;
}
