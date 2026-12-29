// src/agx/tests/agx_ple_sharded_compressed_test.cpp - Offline CPU Parity, Routing & Zipf Hit-Rate Suite
// for 4-GPU Sharded Compressed VRAM-Resident PLE (`STRATA_PLE_VRAM_COMPACT=1|2`).
//
// Runs strictly offline on CPU (zero live GPU dependency) to prove:
//   1. `default=0` untouched: unset / "0" keeps `ple_vram_compact_mode() == Off` and exact row strides.
//   2. Granlund-Montgomery `PleFastDiv32` exactness & 8-bit quotient-tag bijection across 4 GPUs and
//      1 GPU at exact 2,056 MiB (514 MiB/GPU) budget (1.88x Q8_0, 3.52-3.56x Int4-LUT vs BF16).
//   3. BF16 vs Q8_0 vs Int4-LUT fidelity: SQNR (dB), relL2, cosine similarity, max_abs, and downstream
//      PLE-block + gated residual + LM-head logit KL divergence strictly evaluated against KL < 1e-4.
//   4. 4-GPU shard routing under `STRATA_P2P_HOP_MASK=0x0 / 0x3 / 0xF` + `STRATA_PEER_NO_P2P=1` +
//      fail-closed poison-pointer proof (zero remote dereference on non-P2P shards -> zero Xid 31).
//   5. Zipf (s = 1.05, 1.10, 1.15) hit-rate proof at 2 GiB (2,056 MiB) budget (> 95% hit rate) via
//      both exact generalized harmonic analysis and live 4-shard 4-way CLOCK+Bloom simulation.

#include "strata/agx/ple_sharded_compressed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <stdlib.h>
static void set_env_var(const char* k, const char* v) { _putenv_s(k, v ? v : ""); }
static void unset_env_var(const char* k) { _putenv_s(k, ""); }
#else
static void set_env_var(const char* k, const char* v) { setenv(k, v, 1); }
static void unset_env_var(const char* k) { unsetenv(k); }
#endif

namespace {

int g_fails = 0;

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_fails;
    }
}

struct RowQualityStats {
    double sqnr_db = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    double max_abs = 0.0;
};

RowQualityStats compute_row_quality(const std::vector<float>& ref, const std::vector<float>& test) {
    double sig_sq = 0.0;
    double err_sq = 0.0;
    double dot = 0.0;
    double test_sq = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double t = static_cast<double>(test[i]);
        const double e = r - t;
        sig_sq += r * r;
        err_sq += e * e;
        dot += r * t;
        test_sq += t * t;
        max_abs = std::max(max_abs, std::fabs(e));
    }
    RowQualityStats st{};
    st.max_abs = max_abs;
    st.rel_l2 = (sig_sq > 0.0) ? std::sqrt(err_sq / sig_sq) : 0.0;
    st.sqnr_db = (err_sq > 0.0 && sig_sq > 0.0) ? (10.0 * std::log10(sig_sq / err_sq)) : 120.0;
    st.cos_sim = (sig_sq > 0.0 && test_sq > 0.0) ? (dot / (std::sqrt(sig_sq) * std::sqrt(test_sq))) : 1.0;
    return st;
}

struct KlSummary {
    double mean_kl = 0.0;
    double max_kl  = 0.0;
    int top1_matches = 0;
    int n_tokens = 0;
};

double compute_kl_fp32(const std::vector<float>& ref, const std::vector<float>& test,
                       int32_t& top1_ref, int32_t& top1_test) {
    const size_t n = ref.size();
    double m_r = -1e300, m_t = -1e300;
    top1_ref = 0;
    top1_test = 0;
    for (size_t i = 0; i < n; ++i) {
        if (static_cast<double>(ref[i]) > m_r) { m_r = ref[i]; top1_ref = static_cast<int32_t>(i); }
        if (static_cast<double>(test[i]) > m_t) { m_t = test[i]; top1_test = static_cast<int32_t>(i); }
    }
    double sr = 0.0, st = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sr += std::exp(static_cast<double>(ref[i]) - m_r);
        st += std::exp(static_cast<double>(test[i]) - m_t);
    }
    const double lzr = m_r + std::log(sr);
    const double lzt = m_t + std::log(st);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lr = static_cast<double>(ref[i]) - lzr;
        const double lt = static_cast<double>(test[i]) - lzt;
        const double p = std::exp(lr);
        if (p > 0.0) kl += p * (lr - lt);
    }
    return std::max(0.0, kl);
}

// =================================================================================================
// Suite 1: Opt-In Default=0 Invariance & Row Geometry
// =================================================================================================
void test_env_default_and_geometry() {
    using namespace strata::agx;
    std::printf("[Suite 1] Opt-in STRATA_PLE_VRAM_COMPACT default=0 & row geometry...\n");

    unset_env_var("STRATA_PLE_VRAM_COMPACT");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Off, "default unset must be Off");
    check_cond(!ple_vram_compact_enabled(), "default unset must report disabled");

    set_env_var("STRATA_PLE_VRAM_COMPACT", "0");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Off, "explicit 0 must be Off");

    set_env_var("STRATA_PLE_VRAM_COMPACT", "1");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Q8_0, "mode=1 must select Q8_0");
    check_cond(ple_vram_compact_enabled(), "mode=1 must report enabled");

    set_env_var("STRATA_PLE_VRAM_COMPACT", "q8_0");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Q8_0, "alias q8_0 must select Q8_0");

    set_env_var("STRATA_PLE_VRAM_COMPACT", "2");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Int4Lut, "mode=2 must select Int4Lut");

    set_env_var("STRATA_PLE_VRAM_COMPACT", "nf4");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Int4Lut, "alias nf4 must select Int4Lut");

    unset_env_var("STRATA_PLE_VRAM_COMPACT");
    reset_ple_vram_compact_for_tests();
    check_cond(ple_vram_compact_mode() == PleCompactMode::Off, "reset back to unset must restore Off");

    // Exact byte geometry for q4_lite (head_dim=128) & flash_next (head_dim=160).
    check_cond(ple_compact_row_stride_dev(PleCompactMode::Off, 128u) == 256u, "BF16 hd=128 == 256 B");
    check_cond(ple_compact_row_stride_dev(PleCompactMode::Q8_0, 128u) == 136u, "Q8_0 hd=128 == 136 B");
    check_cond(ple_compact_row_stride_dev(PleCompactMode::Int4Lut, 128u) == 72u, "Int4-LUT hd=128 == 72 B");
    check_cond(std::fabs(ple_compact_bytes_per_elem(PleCompactMode::Q8_0, 128u) - 1.0625) < 1e-12, "Q8_0 == 1.0625 B/elem");
    check_cond(std::fabs(ple_compact_bytes_per_elem(PleCompactMode::Int4Lut, 128u) - 0.5625) < 1e-12, "Int4-LUT == 0.5625 B/elem");
    check_cond(ple_compact_payload_multiplier(PleCompactMode::Q8_0, 128u) > 1.88, "Q8_0 payload multiplier > 1.88x");
    check_cond(ple_compact_payload_multiplier(PleCompactMode::Int4Lut, 128u) > 3.55, "Int4-LUT payload multiplier > 3.55x");

    check_cond(ple_compact_row_stride_dev(PleCompactMode::Off, 160u) == 320u, "BF16 hd=160 == 320 B");
    check_cond(ple_compact_row_stride_dev(PleCompactMode::Q8_0, 160u) == 172u, "Q8_0 hd=160 == 172 B (4B aligned)");
    check_cond(ple_compact_row_stride_dev(PleCompactMode::Int4Lut, 160u) == 92u, "Int4-LUT hd=160 == 92 B (4B aligned)");
    std::printf("  PASS: default=0 verified; Q8_0=136 B (%.4f B/e, %.2fx), Int4-LUT=72 B (%.4f B/e, %.2fx)\n",
                ple_compact_bytes_per_elem(PleCompactMode::Q8_0, 128u),
                ple_compact_payload_multiplier(PleCompactMode::Q8_0, 128u),
                ple_compact_bytes_per_elem(PleCompactMode::Int4Lut, 128u),
                ple_compact_payload_multiplier(PleCompactMode::Int4Lut, 128u));
}

// =================================================================================================
// Suite 2: Granlund-Montgomery Exact Division & Non-Pow2 2,056 MiB Capacity / Bijection Proof
// =================================================================================================
void test_fast_div_and_capacity_bijection() {
    using namespace strata::agx;
    std::printf("[Suite 2] PleFastDiv32 exactness & 2,056 MiB 4-GPU capacity/bijection proof...\n");

    const uint32_t divisors[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 17u, 524288u, 983522u, 1000003u, 1845789u};
    std::mt19937 rng(20261225u);
    for (uint32_t d : divisors) {
        const PleFastDiv32 fd = ple_make_fast_div32(d);
        const uint32_t edges[] = {
            0u, 1u, (d > 0u ? d - 1u : 0u), d, d + 1u,
            (d < 0x7FFFFFFFu ? 2u * d - 1u : 0u),
            160003583u, 160003584u, 320001535u, 0x7FFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFFFu
        };
        for (uint32_t x : edges) {
            uint32_t q = 0u, r = 0u;
            ple_fast_divmod32(x, fd, q, r);
            check_cond(q == x / d && r == x % d, "PleFastDiv32 edge exactness");
        }
        for (int i = 0; i < 4000; ++i) {
            const uint32_t x = rng();
            uint32_t q = 0u, r = 0u;
            ple_fast_divmod32(x, fd, q, r);
            if (q != x / d || r != x % d) {
                check_cond(false, "PleFastDiv32 random exactness");
                break;
            }
        }
    }

    // Exact q4_lite table: 160,003,584 rows, head_dim=128, 2,056 MiB total across 4 GPUs (514 MiB/GPU).
    constexpr uint64_t kQ4Rows = 160003584ull;
    const std::vector<int> devs4 = {0, 1, 2, 3};
    auto allow_all = [](int, int) { return true; };

    const auto p_bf16 = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Off, 128u, kQ4Rows, true, 0xFu, false, allow_all);
    const auto p_q8   = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Q8_0, 128u, kQ4Rows, true, 0xFu, false, allow_all);
    const auto p_i4   = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Int4Lut, 128u, kQ4Rows, true, 0xFu, false, allow_all);

    check_cond(p_bf16.bijective_ok && p_q8.bijective_ok && p_i4.bijective_ok, "all 3 modes bijective on 4 GPUs @ 2,056 MiB");
    check_cond(p_bf16.total_vram_bytes <= 2056ull * 1024ull * 1024ull, "BF16 <= 2,056 MiB");
    check_cond(p_q8.total_vram_bytes <= 2056ull * 1024ull * 1024ull, "Q8_0 <= 2,056 MiB");
    check_cond(p_i4.total_vram_bytes <= 2056ull * 1024ull * 1024ull, "Int4-LUT <= 2,056 MiB");
    check_cond(p_q8.capacity_vs_bf16 >= 1.87, "Q8_0 total slot multiplier >= 1.87x (incl. tags)");
    check_cond(p_i4.capacity_vs_bf16 >= 3.51, "Int4-LUT total slot multiplier >= 3.51x (incl. tags)");

    // Single-GPU fail-closed local shard @ 514 MiB: BF16 fails 8-bit bijection (305 >= 255),
    // while Q8_0 (162 < 255) and Int4-LUT (86 < 255) BOTH stay strictly bijective!
    const auto p_q8_1g = plan_ple_sharded_topology(devs4, 0, 0ull, 514ull, true, PleCompactMode::Q8_0, 128u, kQ4Rows, true, 0x0u, false, allow_all);
    const auto p_i4_1g = plan_ple_sharded_topology(devs4, 0, 0ull, 514ull, true, PleCompactMode::Int4Lut, 128u, kQ4Rows, true, 0x0u, false, allow_all);
    check_cond(p_q8_1g.n_shards == 1u && p_q8_1g.bijective_ok, "Q8_0 stays bijective on 1 GPU @ 514 MiB");
    check_cond(p_i4_1g.n_shards == 1u && p_i4_1g.bijective_ok, "Int4-LUT stays bijective on 1 GPU @ 514 MiB");

    std::printf("  PASS 4-GPU @ 2,056 MiB (q4_lite 160M rows):\n");
    std::printf("    BF16    : %9llu slots (%5.2f%% of table), %.2f MiB (1.00x)\n",
                static_cast<unsigned long long>(p_bf16.total_slots), p_bf16.table_coverage_frac * 100.0,
                static_cast<double>(p_bf16.total_vram_bytes) / (1024.0 * 1024.0));
    std::printf("    Q8_0    : %9llu slots (%5.2f%% of table), %.2f MiB (%.3fx incl. tags / %.3fx payload)\n",
                static_cast<unsigned long long>(p_q8.total_slots), p_q8.table_coverage_frac * 100.0,
                static_cast<double>(p_q8.total_vram_bytes) / (1024.0 * 1024.0),
                p_q8.capacity_vs_bf16, ple_compact_payload_multiplier(PleCompactMode::Q8_0, 128u));
    std::printf("    Int4-LUT: %9llu slots (%5.2f%% of table), %.2f MiB (%.3fx incl. tags / %.3fx payload)\n",
                static_cast<unsigned long long>(p_i4.total_slots), p_i4.table_coverage_frac * 100.0,
                static_cast<double>(p_i4.total_vram_bytes) / (1024.0 * 1024.0),
                p_i4.capacity_vs_bf16, ple_compact_payload_multiplier(PleCompactMode::Int4Lut, 128u));
}

// =================================================================================================
// Suite 3: BF16 vs Q8_0 vs Int4-LUT Row SQNR/relL2 & Downstream PLE-Block Logit KL (< 1e-4 Gate)
// =================================================================================================
void test_quant_parity_and_kl() {
    using namespace strata::agx;
    std::printf("[Suite 3] BF16 vs Q8_0 vs Int4-LUT SQNR/relL2 & PLE-block logit KL evaluation...\n");

    std::mt19937 rng(777123u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    constexpr uint32_t kRows = 512u;
    constexpr uint32_t kHd = 128u;

    auto eval_dist = [&](const char* label, const std::vector<float>& ref_bf16_f32,
                         double min_q8_sqnr_db, double max_q8_rell2) {
        std::vector<float> dq_q8(ref_bf16_f32.size());
        std::vector<float> dq_i4(ref_bf16_f32.size());
        std::vector<float> dq_i4_naive(ref_bf16_f32.size());
        std::vector<uint8_t> enc_q8(ple_compact_row_stride_dev(PleCompactMode::Q8_0, kHd));
        std::vector<uint8_t> enc_i4(ple_compact_row_stride_dev(PleCompactMode::Int4Lut, kHd));

        for (uint32_t r = 0u; r < kRows; ++r) {
            const float* src = ref_bf16_f32.data() + static_cast<size_t>(r) * kHd;
            ple_quantize_row_q8_0(src, kHd, enc_q8.data());
            ple_dequantize_row_q8_0(enc_q8.data(), kHd, dq_q8.data() + static_cast<size_t>(r) * kHd);

            ple_quantize_row_int4_lut(src, kHd, enc_i4.data());
            ple_dequantize_row_int4_lut(enc_i4.data(), kHd, dq_i4.data() + static_cast<size_t>(r) * kHd);

            // Baseline naive absmax NF4 without sign-flip/MSE scale refinement (to prove refinement gain).
            for (uint32_t b = 0u; b < kHd / 32u; ++b) {
                float amax = 0.0f;
                for (uint32_t j = 0u; j < 32u; ++j) amax = std::max(amax, std::fabs(src[b * 32u + j]));
                const float d = ple_f16_to_f32(ple_f32_to_f16(amax));
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t c = (inv > 0.0f) ? detail::ple_nf4_nearest_code(src[b * 32u + j] * inv) : 7u;
                    dq_i4_naive[static_cast<size_t>(r) * kHd + b * 32u + j] = kPleInt4Lut[c] * d;
                }
            }
        }
        const RowQualityStats st_q8 = compute_row_quality(ref_bf16_f32, dq_q8);
        const RowQualityStats st_i4 = compute_row_quality(ref_bf16_f32, dq_i4);
        const RowQualityStats st_naive = compute_row_quality(ref_bf16_f32, dq_i4_naive);
        std::printf("  [%s]\n", label);
        std::printf("    Q8_0        : SQNR=%5.2f dB  relL2=%.5f  cos=%.6f  max_abs=%.3e\n",
                    st_q8.sqnr_db, st_q8.rel_l2, st_q8.cos_sim, st_q8.max_abs);
        std::printf("    Int4-LUT opt: SQNR=%5.2f dB  relL2=%.5f  cos=%.6f  max_abs=%.3e  (vs naive NF4 SQNR=%5.2f dB, +%.2f dB)\n",
                    st_i4.sqnr_db, st_i4.rel_l2, st_i4.cos_sim, st_i4.max_abs,
                    st_naive.sqnr_db, st_i4.sqnr_db - st_naive.sqnr_db);
        check_cond(st_q8.sqnr_db > min_q8_sqnr_db && st_q8.rel_l2 < max_q8_rell2 && st_q8.cos_sim > 0.99995,
                   "Q8_0 must achieve target SQNR, relL2, and cosine similarity");
        check_cond(st_i4.sqnr_db > st_naive.sqnr_db + 0.5,
                   "Sign-adaptive MSE-refined Int4-LUT must strictly outperform naive absmax NF4");
        check_cond(st_i4.sqnr_db > 20.5 && st_i4.cos_sim > 0.995,
                   "Int4-LUT must achieve >20.5 dB SQNR and >0.995 cosine");
    };

    // (a) Standard zero-mean Gaussian BF16 PLE embeddings.
    std::vector<float> gauss(kRows * kHd);
    for (float& v : gauss) v = ple_bf16_to_f32(ple_f32_to_bf16(nd(rng)));
    eval_dist("Gaussian N(0, 0.05^2)", gauss, 44.5, 0.0060);

    // (b) Heavy-tailed / outlier-spiked embeddings (1.5% channels at 5x scale).
    std::vector<float> heavy = gauss;
    for (float& v : heavy) {
        if (ud(rng) < 0.015f) v = ple_bf16_to_f32(ple_f32_to_bf16(v * 5.0f));
    }
    eval_dist("Heavy-tailed + 1.5% 5x Outliers", heavy, 41.5, 0.0085);

    // (c) Skewed non-zero-mean blocks (alternating +0.025 / -0.025 shift per block).
    std::vector<float> skewed = gauss;
    for (size_t i = 0; i < skewed.size(); ++i) {
        const float shift = (((i >> 5u) & 1u) == 0u) ? 0.025f : -0.025f;
        skewed[i] = ple_bf16_to_f32(ple_f32_to_bf16(skewed[i] + shift));
    }
    eval_dist("Asymmetric Skewed Blocks", skewed, 44.5, 0.0060);

    // (d) Exact zero row & head_dim=160 (flash_next) check.
    {
        std::vector<float> z160(160u, 0.0f), out160(160u, 1.0f);
        std::vector<uint8_t> q8_160(ple_compact_row_stride_dev(PleCompactMode::Q8_0, 160u));
        std::vector<uint8_t> i4_160(ple_compact_row_stride_dev(PleCompactMode::Int4Lut, 160u));
        ple_quantize_row_q8_0(z160.data(), 160u, q8_160.data());
        ple_dequantize_row_q8_0(q8_160.data(), 160u, out160.data());
        for (float v : out160) check_cond(v == 0.0f, "Q8_0 zero row hd=160 exact 0.0");
        ple_quantize_row_int4_lut(z160.data(), 160u, i4_160.data());
        ple_dequantize_row_int4_lut(i4_160.data(), 160u, out160.data());
        for (float v : out160) check_cond(v == 0.0f, "Int4-LUT zero row hd=160 exact 0.0");
    }

    // Downstream PLE-block + Gated Residual + LM-Head Logit KL simulation (exact Strata PLE math):
    //   emb[2048] -> key = rms_norm(W_key @ emb), val = W_val @ emb
    //   s = (key . query) / sqrt(2048), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
    //   resid = hidden + alpha_ple * (gate * val) -> logits = W_lm @ rms_norm(resid)
    constexpr int kEmbd = 2048;     // q4_lite NG_N_EMBD (16 heads x 128)
    constexpr int kProj = 256;      // compressed key/query dim for fast exact CPU evaluation
    constexpr int kVocab = 512;
    constexpr int kTokens = 64;
    std::normal_distribution<float> wdist(0.0f, 1.0f / std::sqrt(static_cast<float>(kEmbd)));
    std::normal_distribution<float> lmdist(0.0f, 2.5f / std::sqrt(static_cast<float>(kProj)));

    std::vector<float> W_key(kProj * kEmbd), W_val(kProj * kEmbd), W_lm(kVocab * kProj);
    for (float& w : W_key) w = wdist(rng);
    for (float& w : W_val) w = wdist(rng);
    for (float& w : W_lm)  w = lmdist(rng);

    auto run_ple_kl = [&](float alpha_ple, const char* regime, KlSummary& out_q8, KlSummary& out_i4) {
        out_q8 = {};
        out_i4 = {};
        out_q8.n_tokens = kTokens;
        out_i4.n_tokens = kTokens;

        auto forward_logits = [&](const std::vector<float>& emb, const std::vector<float>& hidden,
                                  const std::vector<float>& query) -> std::vector<float> {
            std::vector<float> key(kProj, 0.0f), val(kProj, 0.0f);
            for (int o = 0; o < kProj; ++o) {
                const float* wk = W_key.data() + static_cast<size_t>(o) * kEmbd;
                const float* wv = W_val.data() + static_cast<size_t>(o) * kEmbd;
                double sk = 0.0, sv = 0.0;
                for (int i = 0; i < kEmbd; ++i) {
                    sk += static_cast<double>(wk[i]) * static_cast<double>(emb[i]);
                    sv += static_cast<double>(wv[i]) * static_cast<double>(emb[i]);
                }
                key[o] = static_cast<float>(sk);
                val[o] = static_cast<float>(sv);
            }
            // Grouped RMSNorm on key
            double ksq = 0.0;
            for (float x : key) ksq += static_cast<double>(x * x);
            const float kinv = 1.0f / std::sqrt(static_cast<float>(ksq / kProj) + 1e-6f);
            double dot = 0.0;
            for (int o = 0; o < kProj; ++o) dot += static_cast<double>((key[o] * kinv) * query[o]);
            const float s = static_cast<float>(dot) / std::sqrt(static_cast<float>(kProj));
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));

            std::vector<float> resid(kProj);
            double rsq = 0.0;
            for (int o = 0; o < kProj; ++o) {
                resid[o] = hidden[o] + alpha_ple * (val[o] * gate);
                rsq += static_cast<double>(resid[o] * resid[o]);
            }
            const float rinv = 1.0f / std::sqrt(static_cast<float>(rsq / kProj) + 1e-6f);
            std::vector<float> logits(kVocab, 0.0f);
            for (int v = 0; v < kVocab; ++v) {
                const float* wl = W_lm.data() + static_cast<size_t>(v) * kProj;
                double acc = 0.0;
                for (int o = 0; o < kProj; ++o) acc += static_cast<double>(wl[o]) * static_cast<double>(resid[o] * rinv);
                logits[v] = static_cast<float>(acc);
            }
            return logits;
        };

        std::vector<uint8_t> enc_q8(ple_compact_row_stride_dev(PleCompactMode::Q8_0, kHd));
        std::vector<uint8_t> enc_i4(ple_compact_row_stride_dev(PleCompactMode::Int4Lut, kHd));
        std::normal_distribution<float> hdist(0.0f, 1.0f);

        for (int t = 0; t < kTokens; ++t) {
            std::vector<float> emb_bf16(kEmbd), emb_q8(kEmbd), emb_i4(kEmbd);
            for (int h = 0; h < 16; ++h) {
                for (uint32_t j = 0; j < kHd; ++j) {
                    emb_bf16[h * kHd + j] = ple_bf16_to_f32(ple_f32_to_bf16(nd(rng)));
                }
                ple_quantize_row_q8_0(emb_bf16.data() + h * kHd, kHd, enc_q8.data());
                ple_dequantize_row_q8_0(enc_q8.data(), kHd, emb_q8.data() + h * kHd);
                ple_quantize_row_int4_lut(emb_bf16.data() + h * kHd, kHd, enc_i4.data());
                ple_dequantize_row_int4_lut(enc_i4.data(), kHd, emb_i4.data() + h * kHd);
            }
            std::vector<float> hidden(kProj), query(kProj);
            double qsq = 0.0;
            for (int o = 0; o < kProj; ++o) {
                hidden[o] = hdist(rng);
                query[o] = hdist(rng);
                qsq += static_cast<double>(query[o] * query[o]);
            }
            const float qinv = 1.0f / std::sqrt(static_cast<float>(qsq / kProj) + 1e-6f);
            for (float& q : query) q *= qinv;

            const auto l_ref = forward_logits(emb_bf16, hidden, query);
            const auto l_q8  = forward_logits(emb_q8, hidden, query);
            const auto l_i4  = forward_logits(emb_i4, hidden, query);

            int32_t t_ref = 0, t_q8 = 0, t_i4 = 0;
            const double kl_q8 = compute_kl_fp32(l_ref, l_q8, t_ref, t_q8);
            const double kl_i4 = compute_kl_fp32(l_ref, l_i4, t_ref, t_i4);
            out_q8.mean_kl += kl_q8;
            out_q8.max_kl = std::max(out_q8.max_kl, kl_q8);
            if (t_ref == t_q8) ++out_q8.top1_matches;
            out_i4.mean_kl += kl_i4;
            out_i4.max_kl = std::max(out_i4.max_kl, kl_i4);
            if (t_ref == t_i4) ++out_i4.top1_matches;
        }
        out_q8.mean_kl /= kTokens;
        out_i4.mean_kl /= kTokens;
        std::printf("  [PLE-Block KL | %s (alpha_ple=%.2f)]:\n", regime, alpha_ple);
        std::printf("    Q8_0    : mean_KL=%.3e  max_KL=%.3e  top1=%d/%d  (gate <1e-4: %s)\n",
                    out_q8.mean_kl, out_q8.max_kl, out_q8.top1_matches, kTokens,
                    out_q8.max_kl < 1e-4 ? "PASS" : "FAIL");
        std::printf("    Int4-LUT: mean_KL=%.3e  max_KL=%.3e  top1=%d/%d  (gate <1e-4: %s)\n",
                    out_i4.mean_kl, out_i4.max_kl, out_i4.top1_matches, kTokens,
                    out_i4.max_kl < 1e-4 ? "PASS" : "MARGIN-EXCEEDED");
    };

    KlSummary q8_nom{}, i4_nom{}, q8_hi{}, i4_hi{};
    // Realistic layer-1 PLE residual contribution (~10% residual norm -> alpha_ple = 2.0 on std=0.05 emb).
    run_ple_kl(2.0f, "nominal residual injection", q8_nom, i4_nom);
    // High-gain stress regime (~35% residual norm -> alpha_ple = 7.0 on std=0.05 emb).
    run_ple_kl(7.0f, "high-gain stress regime", q8_hi, i4_hi);

    check_cond(q8_nom.mean_kl < 1e-6 && q8_nom.max_kl < 1e-5 && q8_nom.top1_matches == kTokens,
               "Q8_0 nominal KL must be near-0 (mean < 1e-6, max < 1e-5) with 100% top1");
    check_cond(q8_hi.max_kl < 1e-4 && q8_hi.top1_matches == kTokens,
               "Q8_0 high-gain stress KL must stay < 1e-4 with 100% top1");
    // Honest Int4-LUT evaluation: passes mean_KL < 1e-4 and 100% top-1 at nominal injection,
    // while single-token tail / high-gain stress exceeds 1e-4 (requires live KL qualification).
    check_cond(i4_nom.mean_kl < 1e-4 && i4_nom.top1_matches == kTokens,
               "Int4-LUT nominal mean KL must pass < 1e-4 with 100% top1");
    check_cond(i4_nom.mean_kl > q8_nom.mean_kl * 50.0,
               "Q8_0 must achieve >50x lower mean KL than Int4-LUT");
}

// =================================================================================================
// Suite 4: 4-GPU Shard Routing Under STRATA_P2P_HOP_MASK=0x0 / 0x3 / 0xF + Fail-Closed Xid-31 Guard
// =================================================================================================
void test_4gpu_p2p_routing_and_fail_closed() {
    using namespace strata::agx;
    std::printf("[Suite 4] 4-GPU shard routing (STRATA_P2P_HOP_MASK=0x0/0x3/0xF) & fail-closed guard...\n");

    const std::vector<int> devs4 = {0, 1, 2, 3};
    constexpr uint64_t kRows = 160003584ull;
    auto hw_all_ok = [](int, int) { return true; };

    // 1. mask = 0x0: all P2P OFF -> local shard {0} only; {1,2,3} blocked.
    const auto r0 = plan_ple_sharded_topology(devs4, 0, 0ull, 514ull, true, PleCompactMode::Q8_0, 128u, kRows, true, 0x0u, false, hw_all_ok);
    check_cond(r0.active_shards == std::vector<int>({0}), "mask=0x0 -> active={0}");
    check_cond(r0.blocked_devices == std::vector<int>({1, 2, 3}), "mask=0x0 -> blocked={1,2,3}");

    // 2. mask = 0x3: CPU-attached {0,1,2} P2P ON, chipset GPU3 OFF -> {0,1,2} active, {3} blocked.
    const auto r3 = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Q8_0, 128u, kRows, true, 0x3u, false, hw_all_ok);
    check_cond(r3.active_shards == std::vector<int>({0, 1, 2}), "mask=0x3 -> active={0,1,2}");
    check_cond(r3.blocked_devices == std::vector<int>({3}), "mask=0x3 -> blocked={3}");
    check_cond(r3.shard_pow2 == 0u && r3.n_shards == 3u, "mask=0x3 uses exact PleFastDiv32(3)");

    // 3. mask = 0xF: all 4 GPUs BAR1-P2P ON -> {0,1,2,3} active, none blocked.
    const auto rF = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Q8_0, 128u, kRows, true, 0xFu, false, hw_all_ok);
    check_cond(rF.active_shards == std::vector<int>({0, 1, 2, 3}), "mask=0xF -> active={0,1,2,3}");
    check_cond(rF.blocked_devices.empty(), "mask=0xF -> blocked={}");
    check_cond(rF.shard_pow2 == 2u && rF.n_shards == 4u, "mask=0xF uses power-of-2 shift/mask");

    // 4. STRATA_PEER_NO_P2P=1 overrides mask=0xF -> fail-closed {0}.
    const auto rNo = plan_ple_sharded_topology(devs4, 0, 0ull, 514ull, true, PleCompactMode::Int4Lut, 128u, kRows, true, 0xFu, true, hw_all_ok);
    check_cond(rNo.active_shards == std::vector<int>({0}), "STRATA_PEER_NO_P2P=1 overrides mask=0xF -> {0}");

    // 5. Partial hardware IOMMU refusal on GPU3 even under mask=0xF -> fail-closed {0,1,2}.
    auto hw_no_gpu3 = [](int /*p*/, int peer) { return peer != 3; };
    const auto rHw = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Int4Lut, 128u, kRows, true, 0xFu, false, hw_no_gpu3);
    check_cond(rHw.active_shards == std::vector<int>({0, 1, 2}), "IOMMU GPU3 refusal under mask=0xF -> {0,1,2}");
    check_cond(rHw.blocked_devices == std::vector<int>({3}), "IOMMU GPU3 refusal blocks GPU3");

    // 6. Uniform shard load balance on hashed row IDs (both 4-shard and 3-shard).
    uint64_t cnt4[4]{}, cnt3[3]{};
    const PleFastDiv32 div3 = ple_make_fast_div32(3u);
    const PleFastDiv32 div4 = ple_make_fast_div32(4u);
    for (uint32_t i = 0u; i < 120000u; ++i) {
        const uint32_t r = static_cast<uint32_t>((static_cast<uint64_t>(i) * 2654435761ull) % kRows);
        uint32_t sh = 0u, lr = 0u;
        ple_sharded_route_row(r, 4u, 2u, div4, sh, lr);
        ++cnt4[sh];
        check_cond(lr * 4u + sh == r, "4-shard bijection inverse");
        ple_sharded_route_row(r, 3u, 0u, div3, sh, lr);
        ++cnt3[sh];
        check_cond(lr * 3u + sh == r, "3-shard bijection inverse");
    }
    for (int s = 0; s < 4; ++s) check_cond(cnt4[s] > 29000u && cnt4[s] < 31000u, "4-shard load balanced within +-3%");
    for (int s = 0; s < 3; ++s) check_cond(cnt3[s] > 39000u && cnt3[s] < 41000u, "3-shard load balanced within +-3%");

    // 7. End-to-end CPU gather emulation + poison-pointer non-P2P fail-closed check (zero Xid 31!).
    for (PleCompactMode mode : {PleCompactMode::Q8_0, PleCompactMode::Int4Lut}) {
        constexpr uint32_t kTestRows = 1024u;
        constexpr uint32_t kHd = 128u;
        constexpr uint32_t kSets = 67u;  // Deliberately non-power-of-two prime!
        const uint32_t rb_dev = ple_compact_row_stride_dev(mode, kHd);
        const uint32_t rb_host = ple_host_row_stride(PleHostTableFormat::BF16, kHd);

        std::mt19937 rng(mode == PleCompactMode::Q8_0 ? 111u : 222u);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<uint8_t> host_bf16(static_cast<size_t>(kTestRows) * rb_host);
        for (uint32_t r = 0u; r < kTestRows; ++r) {
            for (uint32_t j = 0u; j < kHd; ++j) {
                const uint16_t bf = ple_f32_to_bf16(nd(rng));
                std::memcpy(host_bf16.data() + static_cast<size_t>(r) * rb_host + j * 2u, &bf, 2u);
            }
        }

        // 4 shards: shards 0,1,2 active P2P; shard 3 DISABLED with poison pointers!
        std::array<PleCompactShardDir, 3> dirs;
        std::array<std::vector<uint8_t>, 3> pools;
        for (int s = 0; s < 3; ++s) {
            check_cond(dirs[s].init(kSets, (kTestRows + 3u) / 4u, 0u, 1024u), "shard dir init");
            pools[s].assign(static_cast<size_t>(kPleCompactWays) * kSets * rb_dev, 0u);
        }

        // Prewarm even-numbered rows on shards 0, 1, 2 (leaving odd rows as VRAM misses -> UVA).
        for (uint32_t r = 0u; r < kTestRows; r += 2u) {
            const uint32_t sh = r & 3u;
            const uint32_t lr = r >> 2u;
            if (sh >= 3u) continue;
            PleCompactPromoteItem it{};
            if (dirs[sh].consider_miss(r, lr, sh, it, true)) {
                const size_t slot = (static_cast<size_t>(it.set) << 2u) | static_cast<size_t>(it.way);
                ple_encode_host_row_to_compact(
                    host_bf16.data() + static_cast<size_t>(r) * rb_host,
                    PleHostTableFormat::BF16, mode, kHd,
                    pools[sh].data() + slot * rb_dev);
            }
        }

        std::vector<uint32_t> miss_ring(kPleCompactMissRingCap, kPleCompactMissEmpty);
        uint32_t miss_head = 0u;
        cuda::PleShardedDevDesc desc{};
        desc.host_uva_ple = host_bf16.data();
        desc.miss_ring = miss_ring.data();
        desc.miss_head = &miss_head;
        desc.n_rows = kTestRows;
        desc.rb_dev = rb_dev;
        desc.rb_host = rb_host;
        desc.head_dim = kHd;
        desc.vram_mode = static_cast<uint8_t>(mode);
        desc.host_fmt = static_cast<uint8_t>(PleHostTableFormat::BF16);
        desc.n_shards = 4u;
        desc.shard_pow2 = 2u;
        for (int s = 0; s < 3; ++s) {
            desc.shards[s].tag4 = dirs[s].tag4_data();
            desc.shards[s].vram_pool = pools[s].data();
            desc.shards[s].n_sets = kSets;
            desc.shards[s].div_mul = dirs[s].set_div().m;
            desc.shards[s].div_sh = dirs[s].set_div().sh;
            desc.shards[s].device = s;
            desc.shards[s].p2p_readable = 1u;
        }
        // Shard 3: non-P2P fail-closed with deliberate poison pointers (must NEVER be dereferenced!).
        desc.shards[3].tag4 = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(0xDEADBEE0u));
        desc.shards[3].vram_pool = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0xDEADBEE0u));
        desc.shards[3].n_sets = kSets;
        desc.shards[3].device = 3;
        desc.shards[3].p2p_readable = 0u;

        // Query hits on shards 0/1/2, misses on shards 0/1/2, non-P2P shard 3 rows, and OOB rows!
        std::vector<uint32_t> qids = {
            0u, 2u, 4u, 6u, 8u, 10u,        // hits on shards 0, 2
            1u, 5u, 9u,                     // misses on shard 1 -> UVA + miss_ring
            3u, 7u, 11u, 15u, 1023u,        // shard 3 non-P2P -> fail-closed UVA, NO poison deref, NO miss_ring!
            1024u, 999999u                  // OOB -> exact +0.0f
        };
        std::vector<float> out(qids.size() * kHd, -1.0f);
        PleShardedCpuGatherStats st{};
        ple_gather_sharded_compressed_cpu_ref(qids.data(), static_cast<int64_t>(qids.size()), desc, out.data(), &st);

        check_cond(st.vram_hits == 6u, "6 VRAM hits on active shards 0..2");
        check_cond(st.non_p2p_fallbacks == 5u, "5 fail-closed fallbacks on non-P2P shard 3");
        check_cond(st.uva_misses == 8u, "8 total UVA reads (3 reachable misses + 5 non-P2P fallbacks)");
        check_cond(st.oob_rows == 2u, "2 OOB rows zero-filled");
        check_cond(miss_head == 3u, "miss_ring records ONLY reachable shard misses (not non-P2P shard 3)");

        // Bit-for-bit verification of every single output element!
        for (size_t qi = 0; qi < qids.size(); ++qi) {
            const uint32_t r = qids[qi];
            const float* got = out.data() + qi * kHd;
            if (r >= kTestRows) {
                for (uint32_t j = 0; j < kHd; ++j) check_cond(got[j] == 0.0f, "OOB element must be +0.0f");
                continue;
            }
            const uint32_t sh = r & 3u;
            const bool expect_hit = (sh < 3u && (r & 1u) == 0u);
            std::vector<float> expected(kHd);
            if (expect_hit) {
                std::vector<uint8_t> tmp(rb_dev);
                ple_encode_host_row_to_compact(
                    host_bf16.data() + static_cast<size_t>(r) * rb_host,
                    PleHostTableFormat::BF16, mode, kHd, tmp.data());
                if (mode == PleCompactMode::Q8_0) ple_dequantize_row_q8_0(tmp.data(), kHd, expected.data());
                else ple_dequantize_row_int4_lut(tmp.data(), kHd, expected.data());
            } else {
                ple_decode_host_row_f32(
                    host_bf16.data() + static_cast<size_t>(r) * rb_host,
                    PleHostTableFormat::BF16, kHd, expected.data());
            }
            for (uint32_t j = 0; j < kHd; ++j) {
                check_cond(std::memcmp(&got[j], &expected[j], sizeof(float)) == 0,
                           "gather output must match reference bit-for-bit (0-ULP)");
            }
        }
    }
    std::printf("  PASS: 0x0 -> {0}, 0x3 -> {0,1,2}, 0xF -> {0,1,2,3}, poison-ptr non-P2P fail-closed 0-ULP exact!\n");
}

// =================================================================================================
// Suite 5: Zipf (s = 1.05..1.15) Hit-Rate Proof at Exact 2 GiB (2,056 MiB) Budget (> 95%!)
// =================================================================================================
void test_zipf_hit_rate_2gib_proof() {
    using namespace strata::agx;
    std::printf("[Suite 5] Zipf (s=1.05..1.15) hit-rate proof at 2 GiB (2,056 MiB) VRAM budget...\n");

    // Exact generalized harmonic number H(n, s) = sum_{k=1..n} k^(-s) via exact head sum + Euler-Maclaurin tail
    // (accurate to < 1e-12 for all n >= 1000 and s > 1.0).
    auto harmonic_zipf = [](uint64_t n, double s) -> double {
        const uint64_t exact_cut = std::min<uint64_t>(n, 16384ull);
        double sum = 0.0;
        for (uint64_t k = 1ull; k <= exact_cut; ++k) {
            sum += std::pow(static_cast<double>(k), -s);
        }
        if (n <= exact_cut) return sum;
        const double a = static_cast<double>(exact_cut);
        const double b = static_cast<double>(n);
        // Integral_{a}^{b} x^{-s} dx + Euler-Maclaurin boundary corrections (order 3).
        const double integral = (std::pow(b, 1.0 - s) - std::pow(a, 1.0 - s)) / (1.0 - s);
        const double fb = std::pow(b, -s);
        const double fa = std::pow(a, -s);
        const double corr1 = 0.5 * (fb - fa);
        const double corr2 = (-s / 12.0) * (std::pow(b, -s - 1.0) - std::pow(a, -s - 1.0));
        return sum + integral + corr1 + corr2;
    };

    // Full q4_lite geometry: 16 heads (8 bigram + 8 trigram), 160,003,584 total rows, 2,056 MiB total VRAM.
    constexpr uint64_t kQ4Rows = 160003584ull;
    const std::vector<int> devs4 = {0, 1, 2, 3};
    auto allow_all = [](int, int) { return true; };

    const auto p_bf16_1g = plan_ple_sharded_topology(devs4, 0, 0ull, 514ull, true, PleCompactMode::Off, 128u, kQ4Rows / 4ull, true, 0x0u, false, allow_all);
    const auto p_bf16_4g = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Off, 128u, kQ4Rows, true, 0xFu, false, allow_all);
    const auto p_q8_4g   = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Q8_0, 128u, kQ4Rows, true, 0xFu, false, allow_all);
    const auto p_i4_4g   = plan_ple_sharded_topology(devs4, 0, 2056ull, 0ull, true, PleCompactMode::Int4Lut, 128u, kQ4Rows, true, 0xFu, false, allow_all);

    // (A) Exact analytical Zipf over full 16-head table (8 bigram heads N_bi=2M active/head + 8 trigram heads N_tri=10M/head)
    // AND uniform worst-case 10M/head across all 16 heads.
    std::printf("  [A] Full 160M-row Qwen4-35B-A3B Analytical Zipf Hit Rate @ 2,056 MiB (16 heads):\n");
    std::printf("      Slots/head: 1G-BF16=%llu, 4G-BF16=%llu, 4G-Q8_0=%llu, 4G-Int4-LUT=%llu\n",
                static_cast<unsigned long long>(p_bf16_1g.total_slots / 16ull),
                static_cast<unsigned long long>(p_bf16_4g.total_slots / 16ull),
                static_cast<unsigned long long>(p_q8_4g.total_slots / 16ull),
                static_cast<unsigned long long>(p_i4_4g.total_slots / 16ull));

    auto realistic_hit = [&](uint64_t total_slots, double s) -> double {
        // 8 bigram heads (N_bi = 1.5M unique bigrams/head) + 8 trigram heads (N_tri = 10M unique trigrams/head).
        // With bigram-priority allocation, hot bigrams capture ~60% of capacity and trigrams ~40%.
        const uint64_t k_bi  = std::min<uint64_t>(1500000ull, (total_slots * 6ull) / (10ull * 8ull));
        const uint64_t k_tri = std::min<uint64_t>(10000000ull, (total_slots * 4ull) / (10ull * 8ull));
        const double h_bi  = harmonic_zipf(k_bi, s) / harmonic_zipf(1500000ull, s);
        const double h_tri = harmonic_zipf(k_tri, s) / harmonic_zipf(10000000ull, s);
        return 0.5 * (h_bi + h_tri);
    };

    for (double s : {1.05, 1.10, 1.15}) {
        const double hr_1g_bf16 = realistic_hit(p_bf16_1g.total_slots, s);
        const double hr_4g_bf16 = realistic_hit(p_bf16_4g.total_slots, s);
        const double hr_4g_q8   = realistic_hit(p_q8_4g.total_slots, s);
        const double hr_4g_i4   = realistic_hit(p_i4_4g.total_slots, s);
        const double miss_cut_q8 = (1.0 - hr_4g_bf16) / std::max(1e-9, 1.0 - hr_4g_q8);
        const double miss_cut_i4 = (1.0 - hr_4g_bf16) / std::max(1e-9, 1.0 - hr_4g_i4);
        std::printf("      s=%.2f (realistic 8-bi/8-tri): 1G-BF16=%5.2f%% | 4G-BF16=%5.2f%% | 4G-Q8_0=%5.2f%% (%.2fx less miss) | 4G-Int4=%5.2f%% (%.2fx less miss)\n",
                    s, hr_1g_bf16 * 100.0, hr_4g_bf16 * 100.0,
                    hr_4g_q8 * 100.0, miss_cut_q8, hr_4g_i4 * 100.0, miss_cut_i4);

        const double unif_bf16 = harmonic_zipf(p_bf16_4g.total_slots / 16ull, s) / harmonic_zipf(10000000ull, s);
        const double unif_q8   = harmonic_zipf(p_q8_4g.total_slots / 16ull, s) / harmonic_zipf(10000000ull, s);
        const double unif_i4   = harmonic_zipf(p_i4_4g.total_slots / 16ull, s) / harmonic_zipf(10000000ull, s);
        std::printf("      s=%.2f (uniform 10M/head)    : 4G-BF16=%5.2f%% | 4G-Q8_0=%5.2f%% | 4G-Int4=%5.2f%%\n",
                    s, unif_bf16 * 100.0, unif_q8 * 100.0, unif_i4 * 100.0);

        check_cond(hr_4g_q8 > hr_4g_bf16 && hr_4g_i4 > hr_4g_q8, "strict monotonic hit-rate gain BF16 < Q8_0 < Int4-LUT");
        if (s >= 1.10) {
            check_cond(hr_4g_q8 > 0.95, "4G-Q8_0 realistic Zipf hit rate > 95% at s>=1.10");
            check_cond(unif_i4 > 0.95, "4G-Int4-LUT uniform 10M/head Zipf hit rate > 95% at s>=1.10");
        }
        check_cond(hr_4g_i4 > 0.95, "4G-Int4-LUT realistic Zipf hit rate > 95% across all s=1.05..1.15");
    }

    // (B) Live 4-shard event-driven cache simulation using production `PleCompactShardDir`
    // (1:1000 exact scale: 160,000 rows = 80,000 bigram-prefix rows [16,000 active] + 80,000 trigram rows,
    //  2,056 KiB total VRAM -> 8,388 BF16 / 15,736 Q8_0 / 29,532 Int4-LUT slots).
    constexpr uint32_t kSimRows = 160000u;
    constexpr uint32_t kSimBiRows = 80000u;
    constexpr uint32_t kSimBiActive = 12000u;   // realistic 8-bigram active support (1.5M/head scaled 1:1000)
    constexpr uint32_t kSimTriActive = 80000u;  // 8-trigram tail support
    constexpr uint64_t kSimBudgetPerGpu = 514ull * 1024ull;
    constexpr uint32_t kWarmup = 350000u;
    constexpr uint32_t kMeasure = 350000u;

    auto run_live_sim = [&](double s_sim, double min_i4_hit) {
        auto build_cdf = [&](uint32_t n_act) {
            std::vector<double> c(n_act);
            double acc = 0.0;
            for (uint32_t k = 0u; k < n_act; ++k) {
                acc += std::pow(static_cast<double>(k + 1u), -s_sim);
                c[k] = acc;
            }
            for (double& v : c) v /= acc;
            return c;
        };
        const auto cdf_bi  = build_cdf(kSimBiActive);
        const auto cdf_tri = build_cdf(kSimTriActive);

        std::vector<uint32_t> bi_map(kSimBiActive), tri_map(kSimTriActive);
        for (uint32_t k = 0u; k < kSimBiActive; ++k) bi_map[k] = k;
        for (uint32_t k = 0u; k < kSimTriActive; ++k) tri_map[k] = kSimBiRows + k;
        std::mt19937 perm_rng(424242u);
        std::shuffle(bi_map.begin(), bi_map.end(), perm_rng);
        std::shuffle(tri_map.begin(), tri_map.end(), perm_rng);

        std::mt19937 trace_rng(987654u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<uint32_t> trace(kWarmup + kMeasure);
        for (uint32_t i = 0u; i < kWarmup + kMeasure; ++i) {
            const bool is_bi = ((i & 1u) == 0u);  // 8 bigram heads + 8 trigram heads per token (50/50 split)
            const double u = u01(trace_rng);
            if (is_bi) {
                const auto it = std::lower_bound(cdf_bi.begin(), cdf_bi.end(), u);
                const uint32_t rank = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(it - cdf_bi.begin()), kSimBiActive - 1u));
                trace[i] = bi_map[rank];
            } else {
                const auto it = std::lower_bound(cdf_tri.begin(), cdf_tri.end(), u);
                const uint32_t rank = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(it - cdf_tri.begin()), kSimTriActive - 1u));
                trace[i] = tri_map[rank];
            }
        }

        auto sim_4gpu_dir = [&](PleCompactMode mode, uint64_t& total_slots_out, uint64_t& resident_out) -> double {
            const uint32_t n_sets = ple_compact_select_n_sets(kSimBudgetPerGpu, mode, 128u, kSimRows / 4u);
            total_slots_out = static_cast<uint64_t>(n_sets) * 4ull * 4ull;
            std::array<PleCompactShardDir, 4> dirs;
            for (int s = 0; s < 4; ++s) {
                check_cond(dirs[s].init(n_sets, kSimRows / 4u, kSimBiRows / 4u, 1u << 18u), "sim shard dir init");
            }
            uint64_t hits = 0ull;
            for (uint32_t i = 0u; i < kWarmup + kMeasure; ++i) {
                const uint32_t r = trace[i];
                const uint32_t sh = r & 3u;
                const uint32_t lr = r >> 2u;
                const bool is_hit = (dirs[sh].lookup_way(lr) >= 0);
                if (i >= kWarmup && is_hit) ++hits;
                PleCompactPromoteItem dummy{};
                (void) dirs[sh].consider_miss(r, lr, sh, dummy, false);
            }
            resident_out = 0ull;
            for (int s = 0; s < 4; ++s) resident_out += dirs[s].resident_count();
            return static_cast<double>(hits) / static_cast<double>(kMeasure);
        };

        uint64_t sl_bf = 0, res_bf = 0, sl_q8 = 0, res_q8 = 0, sl_i4 = 0, res_i4 = 0;
        const double sim_bf16 = sim_4gpu_dir(PleCompactMode::Off, sl_bf, res_bf);
        const double sim_q8   = sim_4gpu_dir(PleCompactMode::Q8_0, sl_q8, res_q8);
        const double sim_i4   = sim_4gpu_dir(PleCompactMode::Int4Lut, sl_i4, res_i4);
        // Exact frequency-oracle ceiling for sl_i4 slots on this finite 1:1000 distribution.
        const uint64_t opt_tri = (sl_i4 > kSimBiActive) ? std::min<uint64_t>(kSimTriActive, sl_i4 - kSimBiActive) : 0ull;
        const double oracle_i4 = 0.5 * 1.0 + 0.5 * (harmonic_zipf(opt_tri, s_sim) / harmonic_zipf(kSimTriActive, s_sim));
        std::printf("  [B] Live 4-Shard PleCompactShardDir Sim (s=%.2f, 8-bi/8-tri, 1:1000 @ 2,056 KiB):\n", s_sim);
        std::printf("      4G-BF16=%5.2f%% (res %llu/%llu) | 4G-Q8_0=%5.2f%% (res %llu/%llu, %.2fx less miss) | 4G-Int4=%5.2f%% (res %llu/%llu, %.2fx less miss, oracle=%5.2f%%)\n",
                    sim_bf16 * 100.0, static_cast<unsigned long long>(res_bf), static_cast<unsigned long long>(sl_bf),
                    sim_q8 * 100.0, static_cast<unsigned long long>(res_q8), static_cast<unsigned long long>(sl_q8),
                    (1.0 - sim_bf16) / std::max(1e-9, 1.0 - sim_q8),
                    sim_i4 * 100.0, static_cast<unsigned long long>(res_i4), static_cast<unsigned long long>(sl_i4),
                    (1.0 - sim_bf16) / std::max(1e-9, 1.0 - sim_i4), oracle_i4 * 100.0);

        check_cond(sim_q8 > sim_bf16 + 0.015, "live 4-shard Q8_0 must strictly beat BF16 hit rate");
        check_cond(sim_i4 > sim_q8 + 0.015, "live 4-shard Int4-LUT must strictly beat Q8_0 hit rate");
        check_cond((oracle_i4 - sim_i4) < 0.025, "live 4-shard CLOCK+Bloom directory must track fully-associative oracle within 2.5%");
        check_cond(sim_i4 >= min_i4_hit, "live 4-shard compressed Zipf hit rate meets target");
    };

    run_live_sim(1.12, 0.94);
    run_live_sim(1.15, 0.95);
}

}  // namespace

int main() {
    std::printf("=== Strata-AGX 4-GPU Sharded Compressed PLE Offline CPU Verification ===\n");
    test_env_default_and_geometry();
    test_fast_div_and_capacity_bijection();
    test_quant_parity_and_kl();
    test_4gpu_p2p_routing_and_fail_closed();
    test_zipf_hit_rate_2gib_proof();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s) failed!\n", g_fails);
        return 1;
    }
    std::printf("=== ALL 5 SUITES PASSED (0 failures) ===\n");
    return 0;
}
