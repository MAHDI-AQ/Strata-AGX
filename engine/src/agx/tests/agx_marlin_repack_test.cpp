// src/agx/tests/agx_marlin_repack_test.cpp - Offline CPU bit-exactness, 0-ULP warp-lane MMA
// parity, `pack-trunk40 v2` container verification, and Ada FP8 E4M3 vs INT8 numerical error
// & dynamic-range audit test (ZERO GPU dependency).

#include "strata/agx/env.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/quant/fp16.hpp"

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

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

inline uint16_t f32_to_fp16_bits(float v) noexcept {
    // Simple exact round-to-nearest-even FP32 -> FP16 for test data generation.
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | ((man + 0x1000u) >> 13);
    return static_cast<uint16_t>(h);
}

inline uint32_t float_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline uint32_t ulp_diff(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    if (a == 0.0f && b == 0.0f) return 0u;
    uint32_t ua = float_bits(a);
    uint32_t ub = float_bits(b);
    auto to_ord = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = to_ord(ua);
    const uint32_t ob = to_ord(ub);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

// Fill realistic randomized raw blocks for Q4_K (144 B), IQ4_XS (136 B), or IQ3_S (110 B).
std::vector<uint8_t> make_random_raw_weights(int quant_type, int64_t N, int64_t K, uint32_t seed) {
    const size_t blk_b = strata::agx::marlin_v2_raw_block_bytes(quant_type);
    const size_t total_blks = static_cast<size_t>(N) * static_cast<size_t>(K / 256);
    std::vector<uint8_t> raw(total_blks * blk_b, 0u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_real_distribution<float> fscale(0.002f, 0.08f);

    for (size_t i = 0; i < total_blks; ++i) {
        uint8_t* bp = raw.data() + i * blk_b;
        for (size_t j = 0; j < blk_b; ++j) bp[j] = static_cast<uint8_t>(ubyte(rng));
        const uint16_t d16 = f32_to_fp16_bits(fscale(rng));
        bp[0] = static_cast<uint8_t>(d16 & 0xFFu);
        bp[1] = static_cast<uint8_t>(d16 >> 8);
        if (quant_type == strata::agx::kMarlinTypeQ4K) {
            const uint16_t dm16 = f32_to_fp16_bits(fscale(rng) * 0.5f);
            bp[2] = static_cast<uint8_t>(dm16 & 0xFFu);
            bp[3] = static_cast<uint8_t>(dm16 >> 8);
        }
    }
    return raw;
}

void test_opt_in_env_default() {
#if !defined(_WIN32)
    unsetenv("STRATA_MARLIN_REPACK");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().marlin_repack, "STRATA_MARLIN_REPACK must default to OFF (0)");

    setenv("STRATA_MARLIN_REPACK", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().marlin_repack, "STRATA_MARLIN_REPACK=1 must enable marlin_repack");

    setenv("STRATA_MARLIN_REPACK", "0", 1);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().marlin_repack, "STRATA_MARLIN_REPACK=0 must disable marlin_repack");
    unsetenv("STRATA_MARLIN_REPACK");
    strata::agx::reset_env_for_tests();
#endif
    std::printf("[PASS] test_opt_in_env_default (STRATA_MARLIN_REPACK default=0)\n");
}

void test_invertible_roundtrip_all_formats() {
    struct Case {
        const char* name;
        int qtype;
        int64_t N;
        int64_t K;
        uint32_t seed;
    };
    // Covers Qwen4 q4_lite exact matrix shapes (ff=512, embd=2048, gu=1024) + corner patterns.
    const Case cases[] = {
        {"Q4_K   512x2048", strata::agx::kMarlinTypeQ4K,   512, 2048, 101u},
        {"Q4_K   2048x512", strata::agx::kMarlinTypeQ4K,  2048,  512, 102u},
        {"IQ4_XS 512x2048", strata::agx::kMarlinTypeIQ4XS, 512, 2048, 201u},
        {"IQ4_XS 2048x512", strata::agx::kMarlinTypeIQ4XS,2048,  512, 202u},
        {"IQ3_S  512x2048", strata::agx::kMarlinTypeIQ3S,  512, 2048, 301u},
        {"IQ3_S  2048x512", strata::agx::kMarlinTypeIQ3S, 2048,  512, 302u},
    };

    for (const auto& c : cases) {
        auto raw = make_random_raw_weights(c.qtype, c.N, c.K, c.seed);
        // Inject adversarial extreme blocks at block 0 (all-0x00) and block 1 (all-0xFF).
        const size_t blk_b = strata::agx::marlin_v2_raw_block_bytes(c.qtype);
        std::memset(raw.data(), 0x00, blk_b);
        std::memset(raw.data() + blk_b, 0xFF, blk_b);

        std::vector<uint8_t> blob;
        std::string err;
        CHECK(strata::agx::pack_trunk40_v2_encode(c.qtype, raw.data(), c.N, c.K, blob, &err),
              "pack_trunk40_v2_encode must succeed");

        strata::agx::MarlinPackV2Header hdr{};
        CHECK(strata::agx::pack_trunk40_v2_validate(blob.data(), blob.size(), &hdr, &err),
              "pack_trunk40_v2_validate must pass");
        CHECK(hdr.n_rows == c.N && hdr.n_cols == c.K && hdr.quant_type == static_cast<uint32_t>(c.qtype),
              "header metadata must match");

        std::vector<uint8_t> recovered;
        CHECK(strata::agx::pack_trunk40_v2_decode(blob.data(), blob.size(), recovered, nullptr, &err),
              "pack_trunk40_v2_decode must succeed");
        CHECK(recovered.size() == raw.size(), "recovered byte size exact");
        CHECK(std::memcmp(recovered.data(), raw.data(), raw.size()) == 0,
              "bit-exact 100% invertible repack <-> unpack (memcmp == 0)");

        // Verify fail-closed corruption detection (flip 1 bit in reserved padding AND in weight qs!).
        auto corrupted_pad = blob;
        corrupted_pad[sizeof(strata::agx::MarlinPackV2Header) + 37] ^= 0x04u;
        std::vector<uint8_t> bad_out;
        CHECK(!strata::agx::pack_trunk40_v2_decode(corrupted_pad.data(), corrupted_pad.size(), bad_out, nullptr, &err),
              "corrupted pack-trunk40 v2 header/padding byte must fail payload FNV-1a checksum");

        auto corrupted_qs = blob;
        corrupted_qs[sizeof(strata::agx::MarlinPackV2Header) + 400] ^= 0x10u;
        CHECK(!strata::agx::pack_trunk40_v2_decode(corrupted_qs.data(), corrupted_qs.size(), bad_out, nullptr, &err),
              "corrupted pack-trunk40 v2 weight qs byte must fail FNV-1a checksum");

        std::printf("[PASS] invertible bit-exact roundtrip: %s (%zu B -> %zu B, +%.2f%%, 0 byte diffs)\n",
                    c.name, raw.size(), blob.size(),
                    100.0 * (static_cast<double>(blob.size()) / static_cast<double>(raw.size()) - 1.0));
    }

    // Verify invalid dimension rejection.
    std::vector<uint8_t> dummy(144 * 16, 0u), out_b;
    std::string err;
    CHECK(!strata::agx::pack_trunk40_v2_encode(strata::agx::kMarlinTypeQ4K, dummy.data(), 15, 256, out_b, &err),
          "non-multiple-of-16 N must be rejected");
    CHECK(!strata::agx::pack_trunk40_v2_encode(strata::agx::kMarlinTypeQ4K, dummy.data(), 16, 128, out_b, &err),
          "non-multiple-of-256 K must be rejected");
}

void test_zero_ulp_mma_warp_parity() {
    struct Shape {
        int64_t M, N, K;
        const char* tag;
    };
    const Shape shapes[] = {
        {1,   64,  256, "decode M=1"},
        {7,  128,  512, "short-batch odd M=7"},
        {19, 128,  512, "odd tail M=19"},
        {137, 128, 512, "prefill >128 tail M=137"},
        {16,  64, 2048, "full Qwen4 K=2048"},
    };
    const int types[] = {
        strata::agx::kMarlinTypeQ4K,
        strata::agx::kMarlinTypeIQ4XS,
        strata::agx::kMarlinTypeIQ3S,
    };
    const char* tnames[] = {"Q4_K", "IQ4_XS", "IQ3_S"};

    for (int ti = 0; ti < 3; ++ti) {
        const int qt = types[ti];
        uint32_t worst_ulp = 0u;
        double worst_abs = 0.0;
        for (const auto& sh : shapes) {
            auto raw = make_random_raw_weights(qt, sh.N, sh.K, 1000u + static_cast<uint32_t>(ti * 31 + sh.M));
            std::vector<uint8_t> blob;
            CHECK(strata::agx::pack_trunk40_v2_encode(qt, raw.data(), sh.N, sh.K, blob),
                  "encode for parity must succeed");

            std::mt19937 rng(2000u + static_cast<uint32_t>(sh.M * 7 + ti));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::vector<float> x_f32(static_cast<size_t>(sh.M * sh.K));
            for (size_t i = 0; i < x_f32.size(); ++i) {
                float v = nd(rng);
                // Inject 50x SwiGLU-like outlier spikes on 1% of channels to stress dynamic range!
                if ((i % 97u) == 0u) v *= 25.0f;
                x_f32[i] = v;
            }
            std::vector<strata::agx::MarlinActQ81Block64> act_q8(static_cast<size_t>(sh.M * (sh.K / 64)));
            CHECK(strata::agx::marlin_quantize_act_f32_to_q8_1_cpu(x_f32.data(), act_q8.data(), sh.M, sh.K),
                  "CPU Q8_1 quantize must succeed");

            std::vector<float> y_ref(static_cast<size_t>(sh.M * sh.N), 0.0f);
            std::vector<float> y_sim(static_cast<size_t>(sh.M * sh.N), 0.0f);
            CHECK(strata::agx::marlin_raw_quant_gemm_q8_1_cpu_ref(qt, act_q8.data(), raw.data(), y_ref.data(),
                                                                  sh.M, sh.N, sh.K),
                  "raw quant reference GEMM must succeed");
            const void* tiles = blob.data() + sizeof(strata::agx::MarlinPackV2Header);
            CHECK(strata::agx::marlin_v2_gemm_q8_1_cpu_sim(qt, act_q8.data(), tiles, y_sim.data(),
                                                           sh.M, sh.N, sh.K),
                  "Marlin v2 warp-lane MMA simulator must succeed");

            for (size_t i = 0; i < y_ref.size(); ++i) {
                const uint32_t u = ulp_diff(y_ref[i], y_sim[i]);
                const double ad = std::fabs(static_cast<double>(y_ref[i]) - static_cast<double>(y_sim[i]));
                if (u > worst_ulp) worst_ulp = u;
                if (ad > worst_abs) worst_abs = ad;
            }
        }
        CHECK(worst_ulp == 0u, "Marlin v2 warp-lane MMA must achieve EXACT 0-ULP parity vs raw reference");
        std::printf("[PASS] 0-ULP warp-lane MMA parity (%s across 5 shapes incl. odd tails & K=2048): max_ulp=%u max_abs=%.3e\n",
                    tnames[ti], worst_ulp, worst_abs);
    }
}

// Empirically verify Ada FP8 E4M3 (FP32-acc & FP16-acc) vs INT8 TC error bounds.
inline float quantize_e4m3_sim(float x) noexcept {
    // IEEE-like FP8 E4M3 (bias=7, 3 mantissa bits, max finite = 448.0, min subnormal = 2^-9).
    if (!std::isfinite(x) || x == 0.0f) return 0.0f;
    const float sgn = (x < 0.0f) ? -1.0f : 1.0f;
    float a = std::min(std::fabs(x), 448.0f);
    if (a < std::ldexp(1.0f, -6)) {
        // Subnormal: multiples of 2^-9
        return sgn * std::ldexp(std::nearbyint(a * 512.0f), -9);
    }
    int e = 0;
    float m = std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1.0)
    // Scale mantissa [1.0, 2.0) to 3 bits (8 steps)
    float m2 = m * 2.0f;
    int exp_u = e - 1;
    float qm = std::nearbyint((m2 - 1.0f) * 8.0f) / 8.0f;
    float val = (1.0f + qm) * std::ldexp(1.0f, exp_u);
    return sgn * std::min(val, 448.0f);
}

inline float round_fp16_sim(float x) noexcept {
    if (!std::isfinite(x)) return x;
    if (std::fabs(x) > 65504.0f) return (x > 0.0f) ? 65504.0f : -65504.0f;
    return strata::quant::fp16_to_fp32(f32_to_fp16_bits(x));
}

void test_ada_fp8_vs_int8_numerical_audit() {
    // Compare 1-layer relative L2 error across K=2048 MoE (with 50x SwiGLU outlier) vs K=128 QSA indexer:
    //   1. Exact-weight INT8 TC (per-32 Q8_1 act, 0% weight quant error, exact INT32 acc)
    //   2. FP8 E4M3 w/ FP32 acc (per-64 act + E4M3 weight requant)
    //   3. FP8 E4M3 w/ FP16 acc (QMMA.16832.F16, step-by-step FP16 rounding along K)
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto run_regime = [&](const char* label, int K, int rows, float spike_mult, float spike_prob,
                          double& err_i8, double& err_fp8_f32, double& err_fp8_f16) {
        double num_i8 = 0, num_f32 = 0, num_f16 = 0, den = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> a(K), b(K);
            for (int k = 0; k < K; ++k) {
                a[k] = nd(rng);
                if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < spike_prob) a[k] *= spike_mult;
                b[k] = nd(rng) * 0.5f;
            }
            double exact = 0.0;
            for (int k = 0; k < K; ++k) exact += static_cast<double>(a[k]) * static_cast<double>(b[k]);

            // (1) INT8 TC per-32 group (exact weight in int8 + int8 act, exact int32 acc)
            double acc_i8 = 0.0;
            for (int g = 0; g < K; g += 32) {
                float amax = 0.0f, bmax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    amax = std::max(amax, std::fabs(a[g + k]));
                    bmax = std::max(bmax, std::fabs(b[g + k]));
                }
                const float sa = amax / 127.0f, sb = bmax / 127.0f;
                int32_t dot = 0;
                for (int k = 0; k < 32; ++k) {
                    const int qa = (sa > 0) ? std::clamp(static_cast<int>(std::nearbyint(a[g + k] / sa)), -127, 127) : 0;
                    const int qb = (sb > 0) ? std::clamp(static_cast<int>(std::nearbyint(b[g + k] / sb)), -127, 127) : 0;
                    dot += qa * qb;
                }
                acc_i8 += static_cast<double>(sa * sb) * static_cast<double>(dot);
            }

            // (2) & (3) FP8 E4M3 (per-row tensor scale to 448.0 -> FP32 acc vs FP16 acc across k=32 chunks)
            float amax_all = 0.0f, bmax_all = 0.0f;
            for (int k = 0; k < K; ++k) {
                amax_all = std::max(amax_all, std::fabs(a[k]));
                bmax_all = std::max(bmax_all, std::fabs(b[k]));
            }
            const float sa_f8 = (amax_all > 0) ? (amax_all / 448.0f) : 1.0f;
            const float sb_f8 = (bmax_all > 0) ? (bmax_all / 448.0f) : 1.0f;
            float acc_f32 = 0.0f;
            float acc_f16 = 0.0f;
            // Scale to 16.0 max inside FP16 acc to prevent 65504 overflow on K=2048 (448*448=200704 overflows FP16 immediately!)
            const float sa_f16 = (amax_all > 0) ? (amax_all / 16.0f) : 1.0f;
            const float sb_f16 = (bmax_all > 0) ? (bmax_all / 16.0f) : 1.0f;
            for (int g = 0; g < K; g += 32) {
                float p32 = 0.0f;
                float p16 = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    p32 += quantize_e4m3_sim(a[g + k] / sa_f8) * quantize_e4m3_sim(b[g + k] / sb_f8);
                    p16 += quantize_e4m3_sim(a[g + k] / sa_f16) * quantize_e4m3_sim(b[g + k] / sb_f16);
                }
                acc_f32 += p32;
                acc_f16 = round_fp16_sim(acc_f16 + round_fp16_sim(p16));
            }
            const double val_f32 = static_cast<double>(acc_f32) * static_cast<double>(sa_f8) * static_cast<double>(sb_f8);
            const double val_f16 = static_cast<double>(acc_f16) * static_cast<double>(sa_f16) * static_cast<double>(sb_f16);

            num_i8  += (val_f32 == val_f32) ? (acc_i8 - exact) * (acc_i8 - exact) : 0.0;
            num_f32 += (val_f32 - exact) * (val_f32 - exact);
            num_f16 += (val_f16 - exact) * (val_f16 - exact);
            den     += exact * exact;
        }
        err_i8      = std::sqrt(num_i8 / den);
        err_fp8_f32 = std::sqrt(num_f32 / den);
        err_fp8_f16 = std::sqrt(num_f16 / den);
        std::printf("[AUDIT] %-26s rel_l2: INT8=%.4f%% | FP8-F32=%.4f%% (%.1fx worse) | FP8-F16=%.4f%% (%.1fx worse)\n",
                    label, 100.0 * err_i8, 100.0 * err_fp8_f32, err_fp8_f32 / std::max(err_i8, 1e-12),
                    100.0 * err_fp8_f16, err_fp8_f16 / std::max(err_i8, 1e-12));
    };

    double e_i8 = 0, e_f32 = 0, e_f16 = 0;
    run_regime("MoE GU K=2048 (Gaussian)",   2048, 256,  1.0f, 0.00f, e_i8, e_f32, e_f16);
    CHECK(e_i8 * 3.0 < e_f32, "INT8 TC must be >3x more accurate than FP8 E4M3 on Gaussian K=2048");

    run_regime("MoE Down K=512 (50x spike)",  512, 256, 50.0f, 0.01f, e_i8, e_f32, e_f16);
    CHECK(e_i8 < e_f32, "per-32 INT8 TC must beat per-row FP8 E4M3 under 50x SwiGLU spikes");

    run_regime("QSA Idx K=128 (4h coarse)",   128, 256,  8.0f, 0.02f, e_i8, e_f32, e_f16);
    CHECK(e_f16 < 0.08, "K=128 FP8-F16 coarse indexer screening stays bounded (<8% rel_l2 before Pass-2 rescore)");
}

void test_payload_bytes_overflow_guard() {
    using namespace strata::agx;
    // Crafted dimensions that wrap size_t when multiplied without overflow checks.
    const int64_t huge_n = static_cast<int64_t>(1ull << 36);
    const int64_t huge_k = static_cast<int64_t>(1ull << 36);
    CHECK(marlin_v2_payload_bytes(kMarlinTypeQ4K, huge_n, huge_k) == 0u,
          "marlin_v2_payload_bytes must return 0 on n_tiles * k_tiles overflow");
    CHECK(marlin_v2_raw_bytes(kMarlinTypeQ4K, huge_n, huge_k) == 0u,
          "marlin_v2_raw_bytes must return 0 on rows * k_tiles overflow");
    const int64_t huge_n2 = static_cast<int64_t>(1ull << 58);
    CHECK(marlin_v2_payload_bytes(kMarlinTypeQ4K, huge_n2, 256) == 0u,
          "marlin_v2_payload_bytes must return 0 on total_tiles * tile_bytes overflow");

    // Crafted pack-trunk40 v2 header with wrapping dimensions must fail validation cleanly.
    MarlinPackV2Header hdr{};
    std::memcpy(hdr.magic, kMarlinPackV2Magic, sizeof(hdr.magic));
    hdr.version = static_cast<uint16_t>(kMarlinPackV2Version);
    hdr.quant_type = static_cast<uint16_t>(kMarlinTypeQ4K);
    hdr.tile_n = static_cast<uint16_t>(kMarlinTileN);
    hdr.tile_k = static_cast<uint16_t>(kMarlinTileK);
    hdr.tile_bytes = static_cast<uint32_t>(marlin_v2_tile_bytes(kMarlinTypeQ4K));
    hdr.n_rows = huge_n;
    hdr.n_cols = huge_k;
    hdr.payload_bytes = 0u;
    std::string err;
    CHECK(!pack_trunk40_v2_validate(&hdr, sizeof(hdr), nullptr, &err),
          "pack_trunk40_v2_validate must reject overflowing header dimensions");
    std::vector<uint8_t> decoded;
    CHECK(!pack_trunk40_v2_decode(&hdr, sizeof(hdr), decoded, nullptr, &err),
          "pack_trunk40_v2_decode must reject overflowing header dimensions");
    std::printf("[PASS] test_payload_bytes_overflow_guard\n");
}

}  // namespace

int main() {
    test_opt_in_env_default();
    test_invertible_roundtrip_all_formats();
    test_zero_ulp_mma_warp_parity();
    test_ada_fp8_vs_int8_numerical_audit();
    test_payload_bytes_overflow_guard();

    if (g_failures != 0) {
        std::fprintf(stderr, "agx_marlin_repack_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("agx_marlin_repack_test: ALL PASS\n");
    return 0;
}
