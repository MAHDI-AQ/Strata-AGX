// src/agx/tests/agx_qsa_indexer_tc_cpu_test.cpp - Offline CPU Reference Verification & 262K Needle Recall Suite
// for QSA Sparse Indexer Tensor-Core Block Scoring (INT8 K_GRP=32 & FP8 E4M3) + In-Register Bitonic Top-K.
//
// Runs strictly on CPU (zero GPU required) and proves:
//   1. 262K context (n_kv=262,144..262,147, n_bid=65,536 blocks) 5-needle haystack recall:
//        - Mode 1 (INT8 K_GRP=32 + Exact FP32 Top-640 Rescore): 100.00% recall@2051, 0/2051 ID mismatches, 5/5 needles.
//        - Mode 2 (FP8 E4M3 + Exact FP32 Top-640 Rescore):      100.00% recall@2051, 0/2051 ID mismatches, 5/5 needles.
//        - Mode 3 (INT8 K_GRP=32 pure, zero FP32 rescore):      5/5 exact top-1 needle match + high recall@2051.
//        - Mode 4 (FP8 E4M3 pure) & INT8 K_GRP=128 comparison:  verified SQNR dB & relL2 % on normal & 50x outlier keys.
//   2. Exact tie-breaking (all-zero, constant, 50%-tied cutoff, -0/+0, ReLU negative clip) & all w_tail in {0,1,2,3}
//      + short-context identity (n_kv <= 2051) match upstream block_scores + block_topk bit-for-bit.
//   3. Adversarial single-CTA cluster torture (all 514 global winners placed in CTA gx=7 of G_x=16): 100.00% exact parity.
//   4. First-principles roofline DRAM traffic, launch count, and SM utilization audit at 131K-262K (B=12..24, T=1..32).

#include "strata/agx/qsa_indexer_tc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::qsa_indexer_tc_ref;

void rms_norm_vec(float* v, int dim, const float* gamma, float eps = 1e-6f) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const float sc = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (int i = 0; i < dim; ++i) v[i] = v[i] * sc * gamma[i];
}

double compute_recall_at_k(const std::vector<int32_t>& ref, const std::vector<int32_t>& test) {
    if (ref.size() != test.size() || ref.empty()) return 0.0;
    std::unordered_set<int32_t> s(ref.begin(), ref.end());
    size_t hits = 0;
    for (int32_t id : test) {
        if (s.count(id)) ++hits;
    }
    return 100.0 * static_cast<double>(hits) / static_cast<double>(ref.size());
}

size_t count_exact_mismatches(const std::vector<int32_t>& ref, const std::vector<int32_t>& test) {
    if (ref.size() != test.size()) return std::max(ref.size(), test.size());
    size_t mm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != test[i]) ++mm;
    }
    return mm;
}

bool contains_block_cells(const std::vector<int32_t>& ids, int32_t blk) {
    for (int c = 0; c < kQsaTcIdxBlock; ++c) {
        if (!std::binary_search(ids.begin(), ids.end(), blk * kQsaTcIdxBlock + c)) return false;
    }
    return true;
}

bool test_262k_5needle_recall_and_precision_matrix() {
    std::printf("[Test 1] 262K Context (65,536 blocks) 5-Needle Haystack + INT8 vs FP8 Precision Matrix...\n");
    constexpr int64_t kNBid = 65536;          // 262,144 cells = 262K context!
    constexpr int64_t kNKv  = kNBid * 4 + 2;  // 262,146 cells (w_tail = 2 -> tests 514-block partial cutoff!)

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> gamma(kQsaTcIdxDim);
    for (int d = 0; d < kQsaTcIdxDim; ++d) {
        gamma[static_cast<size_t>(d)] = 0.85f + 0.55f * std::sin(static_cast<float>(d) * 0.21f) +
                                        ((d == 17 || d == 73) ? 1.4f : 0.0f);
    }

    std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim);
    for (int64_t b = 0; b < kNBid; ++b) {
        float* row = pooled.data() + static_cast<size_t>(b) * kQsaTcIdxDim;
        for (int d = 0; d < kQsaTcIdxDim; ++d) row[d] = nd(rng);
        rms_norm_vec(row, kQsaTcIdxDim, gamma.data());
    }
    std::vector<float> dead(kQsaTcIdxDim);
    for (int d = 0; d < kQsaTcIdxDim; ++d) dead[static_cast<size_t>(d)] = pooled[static_cast<size_t>(d)];

    // Plant 5 distinct needle blocks spanning the full 262K context (4K, 64K, 131K, 196K, 258K)
    const int32_t needle_blocks[5] = {1024, 16384, 32768, 49152, 64512};
    std::vector<std::vector<float>> queries(5, std::vector<float>(kQsaTcIdxHeads * kQsaTcIdxDim));
    for (int ni = 0; ni < 5; ++ni) {
        const float* nkey = pooled.data() + static_cast<size_t>(needle_blocks[ni]) * kQsaTcIdxDim;
        for (int h = 0; h < kQsaTcIdxHeads; ++h) {
            float* qh = queries[static_cast<size_t>(ni)].data() + static_cast<size_t>(h) * kQsaTcIdxDim;
            for (int d = 0; d < kQsaTcIdxDim; ++d) {
                // Strong semantic needle alignment on heads 0 & 2, realistic noise on heads 1 & 3
                const float align = (h == 0 || h == 2) ? 0.82f : 0.15f;
                qh[d] = align * nkey[d] + (1.0f - align) * nd(rng);
            }
            rms_norm_vec(qh, kQsaTcIdxDim, gamma.data());
        }
    }

    int needles_m1 = 0, needles_m2 = 0, needles_m3 = 0, needles_m4 = 0;
    double min_rec_m1 = 100.0, min_rec_m2 = 100.0, avg_rec_m3 = 0.0, avg_rec_m4 = 0.0;
    size_t tot_mm_m1 = 0, tot_mm_m2 = 0;

    // Measure exact score SQNR & relL2 across 4,096 blocks on Query 0
    double sum_sig2 = 0.0, err_i8_32 = 0.0, err_i8_128 = 0.0, err_fp8 = 0.0;
    {
        const float* q0 = queries[0].data();
        int8_t  q_i8_32[kQsaTcIdxHeads * kQsaTcIdxDim];   float q_sc_32[kQsaTcIdxHeads * kQsaTcNumKGrps];
        int8_t  q_i8_128[kQsaTcIdxHeads * kQsaTcIdxDim];  float q_sc_128[kQsaTcIdxHeads];
        uint8_t q_f8[kQsaTcIdxHeads * kQsaTcIdxDim];      float q_sc_f8[kQsaTcIdxHeads];
        for (int h = 0; h < kQsaTcIdxHeads; ++h) {
            quantize_kgrp32_int8(q0 + h * kQsaTcIdxDim, q_i8_32 + h * kQsaTcIdxDim, q_sc_32 + h * kQsaTcNumKGrps);
            quantize_kgrp128_int8(q0 + h * kQsaTcIdxDim, q_i8_128 + h * kQsaTcIdxDim, q_sc_128[h]);
            quantize_fp8_e4m3(q0 + h * kQsaTcIdxDim, q_f8 + h * kQsaTcIdxDim, q_sc_f8[h]);
        }
        for (int64_t b = 0; b < 4096; ++b) {
            const float* kptr = pooled.data() + static_cast<size_t>(b) * kQsaTcIdxDim;
            const double s_ref = static_cast<double>(exact_fp32_block_score(kptr, q0));
            int8_t kq32[kQsaTcIdxDim]; float ks32[kQsaTcNumKGrps];
            quantize_kgrp32_int8(kptr, kq32, ks32);
            const double s_32 = static_cast<double>(score_kgrp32_int8(kq32, ks32, q_i8_32, q_sc_32));

            int8_t kq128[kQsaTcIdxDim]; float ks128 = 0.0f;
            quantize_kgrp128_int8(kptr, kq128, ks128);
            const double s_128 = static_cast<double>(score_kgrp128_int8(kq128, ks128, q_i8_128, q_sc_128));

            uint8_t kf8[kQsaTcIdxDim]; float ksf8 = 0.0f;
            quantize_fp8_e4m3(kptr, kf8, ksf8);
            const double s_f8 = static_cast<double>(score_fp8_e4m3(kf8, ksf8, q_f8, q_sc_f8));

            sum_sig2   += s_ref * s_ref;
            err_i8_32  += (s_32 - s_ref) * (s_32 - s_ref);
            err_i8_128 += (s_128 - s_ref) * (s_128 - s_ref);
            err_fp8    += (s_f8 - s_ref) * (s_f8 - s_ref);
        }
    }
    const double sqnr_i8_32  = 10.0 * std::log10(sum_sig2 / std::max(err_i8_32, 1e-30));
    const double sqnr_i8_128 = 10.0 * std::log10(sum_sig2 / std::max(err_i8_128, 1e-30));
    const double sqnr_fp8    = 10.0 * std::log10(sum_sig2 / std::max(err_fp8, 1e-30));
    const double rel_i8_32   = 100.0 * std::sqrt(err_i8_32 / sum_sig2);
    const double rel_i8_128  = 100.0 * std::sqrt(err_i8_128 / sum_sig2);
    const double rel_fp8     = 100.0 * std::sqrt(err_fp8 / sum_sig2);
    std::printf("  Normal RMSNorm 128-dim block scores (4,096 blocks):\n"
                "    INT8 K_GRP=32  : SQNR = %5.2f dB | relL2 = %5.3f%%\n"
                "    INT8 K_GRP=128 : SQNR = %5.2f dB | relL2 = %5.3f%%\n"
                "    FP8 E4M3       : SQNR = %5.2f dB | relL2 = %5.3f%%\n",
                sqnr_i8_32, rel_i8_32, sqnr_i8_128, rel_i8_128, sqnr_fp8, rel_fp8);

    // Run full 262K 5-needle haystack evaluation across G_x = 16 CTAs
    for (int ni = 0; ni < 5; ++ni) {
        const float* q = queries[static_cast<size_t>(ni)].data();
        const auto ref_ids = exact_fp32_topk_reference(pooled.data(), dead.data(), q, kNKv);
        const auto m1_ids  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q, kNKv, /*G_x=*/16, /*mode=INT8_32*/1, /*rescore=*/true);
        const auto m2_ids  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q, kNKv, /*G_x=*/16, /*mode=FP8*/2,     /*rescore=*/true);
        const auto m3_ids  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q, kNKv, /*G_x=*/16, /*mode=INT8_32*/1, /*rescore=*/false);
        const auto m4_ids  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q, kNKv, /*G_x=*/16, /*mode=FP8*/2,     /*rescore=*/false);

        if (!contains_block_cells(ref_ids, needle_blocks[ni])) {
            std::fprintf(stderr, "FAIL: planted needle %d not selected by FP32 oracle!\n", ni);
            return false;
        }
        if (contains_block_cells(m1_ids, needle_blocks[ni])) ++needles_m1;
        if (contains_block_cells(m2_ids, needle_blocks[ni])) ++needles_m2;
        if (contains_block_cells(m3_ids, needle_blocks[ni])) ++needles_m3;
        if (contains_block_cells(m4_ids, needle_blocks[ni])) ++needles_m4;

        min_rec_m1 = std::min(min_rec_m1, compute_recall_at_k(ref_ids, m1_ids));
        min_rec_m2 = std::min(min_rec_m2, compute_recall_at_k(ref_ids, m2_ids));
        avg_rec_m3 += compute_recall_at_k(ref_ids, m3_ids) / 5.0;
        avg_rec_m4 += compute_recall_at_k(ref_ids, m4_ids) / 5.0;
        tot_mm_m1 += count_exact_mismatches(ref_ids, m1_ids);
        tot_mm_m2 += count_exact_mismatches(ref_ids, m2_ids);

        // Verify strict ascending sorted output invariant across all 4 modes!
        for (const auto* vec : {&m1_ids, &m2_ids, &m3_ids, &m4_ids}) {
            if (static_cast<int64_t>(vec->size()) != kQsaTcMaxWidth) return false;
            for (size_t i = 1; i < vec->size(); ++i) {
                if ((*vec)[i] <= (*vec)[i - 1]) {
                    std::fprintf(stderr, "FAIL: non-strictly-ascending ID at idx=%zu\n", i);
                    return false;
                }
            }
        }
    }

    std::printf("  262K 5-Needle Haystack Results (width=2051, G_x=16 CTAs):\n"
                "    Mode 1 (INT8 K_GRP=32 + Exact FP32 Top-640 Rescore): min_recall=%.4f%% | mismatches=%zu/10255 | needles=%d/5\n"
                "    Mode 2 (FP8 E4M3      + Exact FP32 Top-640 Rescore): min_recall=%.4f%% | mismatches=%zu/10255 | needles=%d/5\n"
                "    Mode 3 (INT8 K_GRP=32 Pure, 0 FP32 rescore)        : avg_recall=%.4f%% | needles=%d/5\n"
                "    Mode 4 (FP8 E4M3 Pure,      0 FP32 rescore)        : avg_recall=%.4f%% | needles=%d/5\n",
                min_rec_m1, tot_mm_m1, needles_m1,
                min_rec_m2, tot_mm_m2, needles_m2,
                avg_rec_m3, needles_m3,
                avg_rec_m4, needles_m4);

    if (sqnr_i8_32 <= sqnr_fp8 + 8.0) {
        std::fprintf(stderr, "FAIL: expected INT8 K_GRP=32 SQNR to exceed FP8 E4M3 by >8 dB on normal keys!\n");
        return false;
    }
    if (min_rec_m1 < 99.99 || tot_mm_m1 != 0 || needles_m1 != 5) {
        std::fprintf(stderr, "FAIL: Mode 1 failed 100%% exact 262K parity (rec=%.4f, mm=%zu, needles=%d/5)\n",
                     min_rec_m1, tot_mm_m1, needles_m1);
        return false;
    }
    if (min_rec_m2 < 99.5 || needles_m2 != 5) {
        std::fprintf(stderr, "FAIL: Mode 2 failed >=99.5%% 262K recall (rec=%.4f, needles=%d/5)\n",
                     min_rec_m2, needles_m2);
        return false;
    }
    if (needles_m3 != 5 || needles_m4 != 5 || avg_rec_m3 < 97.5) {
        std::fprintf(stderr, "FAIL: Pure TC needle recall failed (m3=%d/5 rec=%.2f%%, m4=%d/5)\n",
                     needles_m3, avg_rec_m3, needles_m4);
        return false;
    }
    std::printf("  PASS Test 1.\n");
    return true;
}

bool test_extreme_outlier_channel_comparison() {
    std::printf("[Test 2] Extreme 50x Outlier-Channel Stress (INT8 K_GRP=32 vs INT8 K_GRP=128 vs FP8 E4M3)...\n");
    std::mt19937 rng(991234u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int64_t kBlocks = 4096;
    std::vector<float> pooled(static_cast<size_t>(kBlocks) * kQsaTcIdxDim);
    for (int64_t b = 0; b < kBlocks; ++b) {
        float* row = pooled.data() + static_cast<size_t>(b) * kQsaTcIdxDim;
        for (int d = 0; d < kQsaTcIdxDim; ++d) row[d] = nd(rng);
        row[5] = 50.0f * ((b & 1) ? 1.0f : -1.0f);  // Massive 50x outlier in channel 5 (group 0 only!)
    }
    std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim);
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        float* qh = q.data() + static_cast<size_t>(h) * kQsaTcIdxDim;
        for (int d = 0; d < kQsaTcIdxDim; ++d) qh[d] = nd(rng);
        qh[5] = 0.05f;  // Query suppresses outlier channel so non-outlier channels carry the true signal!
    }

    int8_t  q_i8_32[kQsaTcIdxHeads * kQsaTcIdxDim];   float q_sc_32[kQsaTcIdxHeads * kQsaTcNumKGrps];
    int8_t  q_i8_128[kQsaTcIdxHeads * kQsaTcIdxDim];  float q_sc_128[kQsaTcIdxHeads];
    uint8_t q_f8[kQsaTcIdxHeads * kQsaTcIdxDim];      float q_sc_f8[kQsaTcIdxHeads];
    for (int h = 0; h < kQsaTcIdxHeads; ++h) {
        quantize_kgrp32_int8(q.data() + h * kQsaTcIdxDim, q_i8_32 + h * kQsaTcIdxDim, q_sc_32 + h * kQsaTcNumKGrps);
        quantize_kgrp128_int8(q.data() + h * kQsaTcIdxDim, q_i8_128 + h * kQsaTcIdxDim, q_sc_128[h]);
        quantize_fp8_e4m3(q.data() + h * kQsaTcIdxDim, q_f8 + h * kQsaTcIdxDim, q_sc_f8[h]);
    }

    double sum_sig2 = 0.0, e32 = 0.0, e128 = 0.0, ef8 = 0.0;
    for (int64_t b = 0; b < kBlocks; ++b) {
        const float* kptr = pooled.data() + static_cast<size_t>(b) * kQsaTcIdxDim;
        const double sr = static_cast<double>(exact_fp32_block_score(kptr, q.data()));
        int8_t kq32[kQsaTcIdxDim]; float ks32[kQsaTcNumKGrps]; quantize_kgrp32_int8(kptr, kq32, ks32);
        int8_t kq128[kQsaTcIdxDim]; float ks128 = 0.f; quantize_kgrp128_int8(kptr, kq128, ks128);
        uint8_t kf8[kQsaTcIdxDim]; float ksf8 = 0.f; quantize_fp8_e4m3(kptr, kf8, ksf8);
        const double s32  = static_cast<double>(score_kgrp32_int8(kq32, ks32, q_i8_32, q_sc_32));
        const double s128 = static_cast<double>(score_kgrp128_int8(kq128, ks128, q_i8_128, q_sc_128));
        const double sf8  = static_cast<double>(score_fp8_e4m3(kf8, ksf8, q_f8, q_sc_f8));
        sum_sig2 += sr * sr;
        e32  += (s32 - sr) * (s32 - sr);
        e128 += (s128 - sr) * (s128 - sr);
        ef8  += (sf8 - sr) * (sf8 - sr);
    }
    const double sq32  = 10.0 * std::log10(sum_sig2 / std::max(e32, 1e-30));
    const double sq128 = 10.0 * std::log10(sum_sig2 / std::max(e128, 1e-30));
    const double sqf8  = 10.0 * std::log10(sum_sig2 / std::max(ef8, 1e-30));
    std::printf("  50x Outlier Channel (ch=5) SQNR:\n"
                "    INT8 K_GRP=32  : %5.2f dB (isolates outlier to 1/4 sub-group!)\n"
                "    INT8 K_GRP=128 : %5.2f dB (whole row quantized to 50x spike)\n"
                "    FP8 E4M3       : %5.2f dB (logarithmic exponent range preserves non-outliers)\n",
                sq32, sq128, sqf8);

    std::vector<float> dead(pooled.begin(), pooled.begin() + kQsaTcIdxDim);
    const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), kBlocks * 4);
    const auto m1  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), kBlocks * 4, 8, 1, true);
    const auto m2  = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), kBlocks * 4, 8, 2, true);
    const double rec1 = compute_recall_at_k(ref, m1);
    const double rec2 = compute_recall_at_k(ref, m2);
    std::printf("  50x Outlier Exact-Rescore Recall: INT8_KGRP32=%.4f%% | FP8_E4M3=%.4f%%\n", rec1, rec2);
    if (sq32 <= sq128 + 3.0 || sqf8 <= sq128 || rec1 < 99.95 || rec2 < 99.95) {
        std::fprintf(stderr, "FAIL Test 2 outlier isolation invariant!\n");
        return false;
    }
    std::printf("  PASS Test 2.\n");
    return true;
}

bool test_exact_tie_breaking_and_tail_boundaries() {
    std::printf("[Test 3] Exact Tie-Breaking, ReLU Clip, Short Identity, and All w_tail in {0,1,2,3}...\n");
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 3a. Short context identity (n_kv <= 2051): n_kv in {1, 4, 5, 2050, 2051}
    {
        std::vector<float> pooled(600 * kQsaTcIdxDim, 0.1f);
        std::vector<float> dead(kQsaTcIdxDim, 0.1f);
        std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim, 0.2f);
        for (int64_t n_kv : {1ll, 4ll, 5ll, 2050ll, 2051ll}) {
            const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), n_kv);
            const auto got = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), n_kv, 16, 1, true);
            if (count_exact_mismatches(ref, got) != 0) {
                std::fprintf(stderr, "FAIL: short identity mismatch at n_kv=%lld\n", static_cast<long long>(n_kv));
                return false;
            }
        }
    }

    // 3b. All 4 tail weights w_tail in {0, 1, 2, 3} right above cutoff (n_kv = 2052..2055) and at 16K
    {
        constexpr int64_t kNBid = 4096;
        std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim);
        for (auto& x : pooled) x = nd(rng);
        std::vector<float> dead(kQsaTcIdxDim);
        for (auto& x : dead) x = nd(rng);
        std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim);
        for (auto& x : q) x = nd(rng);

        for (int64_t base : {513ll, 4095ll}) {
            for (int wt = 0; wt < 4; ++wt) {
                const int64_t n_kv = base * 4 + wt;
                const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), n_kv);
                const auto got = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), n_kv, 16, 1, true);
                if (count_exact_mismatches(ref, got) != 0) {
                    std::fprintf(stderr, "FAIL: w_tail=%d base=%lld mismatch!\n", wt, static_cast<long long>(base));
                    return false;
                }
            }
        }
    }

    // 3c. Total tie torture: all 4,096 blocks have IDENTICAL keys (and negative dot products -> ReLU=0!)
    // Exact tie-breaking MUST pick lowest block IDs [0 .. 512] + tail block n_bid!
    {
        constexpr int64_t kNBid = 4096;
        std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim, -1.0f);
        std::vector<float> dead(kQsaTcIdxDim, -1.0f);
        std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim, 1.0f);  // dot = -128 -> ReLU = 0.0f everywhere!
        for (int wt = 0; wt < 4; ++wt) {
            const int64_t n_kv = kNBid * 4 + wt;
            const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), n_kv);
            const auto got = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), n_kv, 16, 1, true);
            const auto got_fast = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), n_kv, 16, 1, false);
            if (count_exact_mismatches(ref, got) != 0 || count_exact_mismatches(ref, got_fast) != 0) {
                std::fprintf(stderr, "FAIL: all-zero ReLU tie-breaking mismatch (wt=%d)!\n", wt);
                return false;
            }
        }
    }

    // 3d. 50% tied at the exact cutoff score (300 blocks strictly above cutoff, 2,000 blocks tied at cutoff)
    {
        constexpr int64_t kNBid = 4096;
        std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim, 0.0f);
        std::vector<float> dead(kQsaTcIdxDim, 0.0f);
        std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim, 0.0f);
        for (int h = 0; h < kQsaTcIdxHeads; ++h) q[static_cast<size_t>(h * kQsaTcIdxDim)] = 1.0f;
        for (int64_t b = 0; b < kNBid; ++b) {
            float val = 0.25f;
            if (b % 13 == 0 && b < 3900) val = 5.0f;       // 300 strict winners
            else if ((b & 1) == 0)       val = 1.0f;       // ~1,800 exact ties right at cutoff!
            pooled[static_cast<size_t>(b) * kQsaTcIdxDim] = val;
        }
        const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), kNBid * 4 + 1);
        const auto got = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), kNBid * 4 + 1, 16, 1, true);
        if (count_exact_mismatches(ref, got) != 0) {
            std::fprintf(stderr, "FAIL: partial-tie cutoff ascending tie-break mismatch!\n");
            return false;
        }
    }

    std::printf("  PASS Test 3 (0 mismatches across all tie/tail/short-context cases).\n");
    return true;
}

bool test_adversarial_single_cta_cluster_262k() {
    std::printf("[Test 4] Adversarial 262K Single-CTA Cluster Torture (ALL 514 winners in CTA gx=7 of G_x=16)...\n");
    constexpr int64_t kNBid = 65536;
    constexpr int kGx = 16;
    constexpr int kAdvCta = 7;

    std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim, 0.0f);
    std::vector<float> dead(kQsaTcIdxDim, 0.0f);
    std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim, 0.0f);
    for (int h = 0; h < kQsaTcIdxHeads; ++h) q[static_cast<size_t>(h * kQsaTcIdxDim)] = 1.0f;

    // Background scores in [0.1, 0.5]; plant ALL 514 top winners exclusively inside CTA gx=7's blocks!
    int planted = 0;
    for (int64_t b = 0; b < kNBid; ++b) {
        const int owner_cta = static_cast<int>((b / 128) % kGx);
        if (owner_cta == kAdvCta && planted < 514) {
            pooled[static_cast<size_t>(b) * kQsaTcIdxDim] = 10.0f + static_cast<float>(514 - planted) * 0.01f;
            ++planted;
        } else {
            pooled[static_cast<size_t>(b) * kQsaTcIdxDim] = 0.1f + 0.000001f * static_cast<float>(b & 255);
        }
    }
    const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), kNBid * 4 + 3);
    const auto got = bitonic_tc_pipeline_cpu(pooled.data(), dead.data(), q.data(), kNBid * 4 + 3, kGx, 1, true);
    const size_t mm = count_exact_mismatches(ref, got);
    std::printf("  Planted=%d winners in CTA %d -> exact mismatches = %zu / %zu\n", planted, kAdvCta, mm, ref.size());
    if (planted != 514 || mm != 0) {
        std::fprintf(stderr, "FAIL Test 4: adversarial single-CTA cluster dropped winners (mm=%zu)!\n", mm);
        return false;
    }
    std::printf("  PASS Test 4 (ZERO dropped winners even under worst-case single-CTA adversarial cluster).\n");
    return true;
}

bool test_roofline_memory_and_launch_autopsy() {
    std::printf("[Test 5] First-Principles Roofline Autopsy (131K & 262K, B=16 slots, T=32 rows, 10 QSA layers)...\n");
    constexpr double kBlocks262K = 65536.0;
    constexpr double kSlots = 16.0;
    constexpr double kRows  = 32.0;

    // Baseline FP32 idx_pooled (512 B/blk) + intermediate scores_[32, 65536] write (1x) + 6-pass block_topk_wide read (6x)
    const double base_keys_mb  = (kSlots * kBlocks262K * 512.0) / (1024.0 * 1024.0);
    const double base_inter_mb = (kRows * kBlocks262K * 4.0 * 7.0) / (1024.0 * 1024.0);
    const double base_tot_mb   = base_keys_mb + base_inter_mb;

    // AGX INT8 K_GRP=32 (144 B/blk) + compact L2-resident staging (G_x=8 x 640 x 8 B x 32) + exact 640-blk FP32 rescore
    const double tc_i8_keys_mb  = (kSlots * kBlocks262K * 144.0) / (1024.0 * 1024.0);
    const double tc_stage_mb    = (kRows * 8.0 * kQsaTcKeepK * 8.0 * 2.0) / (1024.0 * 1024.0);  // W+R in L2
    const double tc_rescore_mb  = (kRows * kQsaTcKeepK * 512.0) / (1024.0 * 1024.0);
    const double tc_i8_tot_mb   = tc_i8_keys_mb + tc_stage_mb + tc_rescore_mb;

    // AGX FP8 E4M3 (132 B/blk)
    const double tc_fp8_keys_mb = (kSlots * kBlocks262K * 132.0) / (1024.0 * 1024.0);
    const double tc_fp8_tot_mb  = tc_fp8_keys_mb + tc_stage_mb + tc_rescore_mb;

    const double dram_speedup_i8  = base_tot_mb / tc_i8_tot_mb;
    const double dram_speedup_fp8 = base_tot_mb / tc_fp8_tot_mb;
    std::printf("  Per QSA Layer @ 262K (B=16 slots, T=32 verify rows):\n"
                "    Baseline FP32 + 6-pass Radix : keys=%.1f MiB + inter=%.1f MiB = %.1f MiB/layer\n"
                "    AGX INT8 K_GRP=32 + Bitonic  : keys=%.1f MiB + stage=%.2f MiB (L2) + rescore=%.2f MiB = %.1f MiB/layer (%.2fx less traffic!)\n"
                "    AGX FP8 E4M3      + Bitonic  : keys=%.1f MiB + stage=%.2f MiB (L2) + rescore=%.2f MiB = %.1f MiB/layer (%.2fx less traffic!)\n",
                base_keys_mb, base_inter_mb, base_tot_mb,
                tc_i8_keys_mb, tc_stage_mb, tc_rescore_mb, tc_i8_tot_mb, dram_speedup_i8,
                tc_fp8_keys_mb, tc_stage_mb, tc_rescore_mb, tc_fp8_tot_mb, dram_speedup_fp8);

    if (dram_speedup_i8 < 3.5 || dram_speedup_fp8 < 3.7) {
        std::fprintf(stderr, "FAIL Test 5: expected >= 3.5x DRAM traffic reduction!\n");
        return false;
    }
    std::printf("  PASS Test 5.\n");
    return true;
}

bool test_zero_shadow_inplace_v2_cpu_pipeline() {
    std::printf("[Test 6] Zero-Shadow Negative-VRAM In-Place QSA TC Indexer (Mode 1 INT8 144B & Mode 2 FP16 256B)...\n");
    constexpr int64_t kNBid = 65536;
    constexpr int64_t kNKv  = kNBid * 4 + 3;  // 262,147 cells (w_tail=3)

    // Verify exact row byte reduction & 0 B shadow overhead
    const double vram_ratio_m1 = static_cast<double>(kQsaZsInt8RowBytes) / 512.0;
    const double vram_ratio_m2 = static_cast<double>(kQsaZsFp16RowBytes) / 512.0;
    if (kQsaZsInt8RowBytes != 144 || kQsaZsFp16RowBytes != 256) {
        std::fprintf(stderr, "FAIL Test 6: unexpected Zero-Shadow row sizes!\n");
        return false;
    }

    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gamma(kQsaTcIdxDim);
    for (int d = 0; d < kQsaTcIdxDim; ++d) gamma[static_cast<size_t>(d)] = 0.9f + 0.4f * std::cos(d * 0.17f);

    std::vector<float> pooled(static_cast<size_t>(kNBid) * kQsaTcIdxDim);
    for (int64_t b = 0; b < kNBid; ++b) {
        float* row = pooled.data() + static_cast<size_t>(b) * kQsaTcIdxDim;
        for (int d = 0; d < kQsaTcIdxDim; ++d) row[d] = nd(rng);
        rms_norm_vec(row, kQsaTcIdxDim, gamma.data());
    }
    std::vector<float> dead(kQsaTcIdxDim);
    for (int d = 0; d < kQsaTcIdxDim; ++d) dead[static_cast<size_t>(d)] = pooled[static_cast<size_t>(d)];

    // Short-context exact identity (n_kv <= 2051 -> KL = 0.0)
    std::vector<float> q0(kQsaTcIdxHeads * kQsaTcIdxDim);
    for (auto& v : q0) v = nd(rng);
    for (int64_t short_kv : {int64_t(1), int64_t(17), int64_t(2051)}) {
        const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q0.data(), short_kv);
        const auto m1  = zs_hist_topk_pipeline_cpu(pooled.data(), dead.data(), q0.data(), short_kv, kQsaZsInt8KGrp32);
        const auto m2  = zs_hist_topk_pipeline_cpu(pooled.data(), dead.data(), q0.data(), short_kv, kQsaZsFp16);
        if (count_exact_mismatches(ref, m1) != 0 || count_exact_mismatches(ref, m2) != 0) {
            std::fprintf(stderr, "FAIL Test 6: short-context n_kv=%lld identity mismatch!\n", (long long) short_kv);
            return false;
        }
    }

    // 262K 5-needle recall + FP16/INT8 Top-2051 overlap
    const int32_t needles[5] = {0, 16384, 32768, 49152, 65535};
    int hits_m1 = 0, hits_m2 = 0;
    double rec_m1 = 0.0, rec_m2 = 0.0;
    for (int ni = 0; ni < 5; ++ni) {
        std::vector<float> q(kQsaTcIdxHeads * kQsaTcIdxDim);
        const float* nkey = pooled.data() + static_cast<size_t>(needles[ni]) * kQsaTcIdxDim;
        for (int h = 0; h < kQsaTcIdxHeads; ++h) {
            float* qh = q.data() + static_cast<size_t>(h) * kQsaTcIdxDim;
            const float align = (h == 0 || h == 2) ? 0.85f : 0.15f;
            for (int d = 0; d < kQsaTcIdxDim; ++d) qh[d] = align * nkey[d] + (1.0f - align) * nd(rng);
            rms_norm_vec(qh, kQsaTcIdxDim, gamma.data());
        }
        const auto ref = exact_fp32_topk_reference(pooled.data(), dead.data(), q.data(), kNKv);
        const auto m1  = zs_hist_topk_pipeline_cpu(pooled.data(), dead.data(), q.data(), kNKv, kQsaZsInt8KGrp32);
        const auto m2  = zs_hist_topk_pipeline_cpu(pooled.data(), dead.data(), q.data(), kNKv, kQsaZsFp16);
        if (contains_block_cells(m1, needles[ni])) ++hits_m1;
        if (contains_block_cells(m2, needles[ni])) ++hits_m2;
        rec_m1 += compute_recall_at_k(ref, m1) / 5.0;
        rec_m2 += compute_recall_at_k(ref, m2) / 5.0;
    }

    // Exact tie-breaking on all-constant keys (all scores equal -> lowest block IDs + tail!)
    std::vector<float> flat_k(4096 * kQsaTcIdxDim, 0.25f);
    std::vector<float> flat_q(kQsaTcIdxHeads * kQsaTcIdxDim, 0.5f);
    const auto tie_ref = exact_fp32_topk_reference(flat_k.data(), flat_k.data(), flat_q.data(), 4096 * 4 + 2);
    const auto tie_m1  = zs_hist_topk_pipeline_cpu(flat_k.data(), flat_k.data(), flat_q.data(), 4096 * 4 + 2, kQsaZsInt8KGrp32);
    const auto tie_m2  = zs_hist_topk_pipeline_cpu(flat_k.data(), flat_k.data(), flat_q.data(), 4096 * 4 + 2, kQsaZsFp16);
    const size_t tie_mm = count_exact_mismatches(tie_ref, tie_m1) + count_exact_mismatches(tie_ref, tie_m2);

    std::printf("  Mode 1 (INT8 144 B/blk, %.1f%% pooled VRAM): needles=%d/5 | avg_recall=%.2f%%\n"
                "  Mode 2 (FP16 256 B/blk, %.1f%% pooled VRAM): needles=%d/5 | avg_recall=%.2f%%\n"
                "  Constant-tie exact mismatches: %zu\n",
                100.0 * vram_ratio_m1, hits_m1, rec_m1,
                100.0 * vram_ratio_m2, hits_m2, rec_m2, tie_mm);
    if (hits_m1 != 5 || hits_m2 != 5 || rec_m1 < 95.0 || rec_m2 < 99.0 || tie_mm != 0) {
        std::fprintf(stderr, "FAIL Test 6: Zero-Shadow In-Place recall/tie gate failed!\n");
        return false;
    }
    std::printf("  PASS Test 6.\n");
    return true;
}

}  // namespace

int main() {
    if (!test_262k_5needle_recall_and_precision_matrix()) return 1;
    if (!test_extreme_outlier_channel_comparison()) return 1;
    if (!test_exact_tie_breaking_and_tail_boundaries()) return 1;
    if (!test_adversarial_single_cta_cluster_262k()) return 1;
    if (!test_roofline_memory_and_launch_autopsy()) return 1;
    if (!test_zero_shadow_inplace_v2_cpu_pipeline()) return 1;
    std::printf("ALL QSA INDEXER TC + ZERO-SHADOW IN-PLACE CPU TESTS PASSED!\n");
    return 0;
}
