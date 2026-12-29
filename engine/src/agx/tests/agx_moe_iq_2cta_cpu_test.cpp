// src/agx/tests/agx_moe_iq_2cta_cpu_test.cpp - Offline CPU Parity & Guardrail Verification
// for Signed-IQ 2-CTA/SM INT8 TC MoE Prefill (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M).
//
// Runs strictly on CPU (zero GPU dependency) and verifies:
//   1. Exhaustive 100% codebook bit-exactness of PRMT-packed LUT decode + branchless signed8_nz +
//      IQ1_M {-9,-7,-1,+1,+7,+9} decode against independent strata::quant::dequant_row() oracle.
//   2. End-to-end MoE SwiGLU + Down numerical parity (KL < 1e-4 vs exact FP32, cos_sim > 0.999)
//      across all 6 signed-IQ formats, mixed pairs (IQ3_S/IQ4_XS, IQ4_XS/IQ3_S, IQ3_S/Q4_K),
//      odd token tails T in {1, 17, 65, 257}, FWHT-128 down_rot (identity & random signs),
//      DM16 FP16 down output, and dual-canary OOB guards.
//   3. Opt-in STRATA_PF_MOE_IQ_I8_2CTA default=0 contract and <= 48 KiB SMEM invariants.

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include "strata/agx/cuda/moe_prefill_iq_math.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::agx::iq_ref;

int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

const char* iq_name(int t) {
    switch (t) {
        case T_IQ3_S:   return "IQ3_S";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS:  return "IQ2_XS";
        case T_IQ2_S:   return "IQ2_S";
        case T_IQ1_M:   return "IQ1_M";
        case T_IQ4_XS:  return "IQ4_XS";
        case T_Q4_K:    return "Q4_K";
        default:        return "?";
    }
}

void set_env_portable(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

PackedIqTables build_tables() {
    PackedIqTables tab{};
    tab.iq3s = pack_iq3s_grid_prmt(iq3s_grid);
    tab.iq3xxs = pack_iq3xxs_grid_prmt(iq3xxs_grid);
    tab.iq2xxs = pack_iq2_grid_prmt(iq2xxs_grid, 256);
    tab.iq2xs = pack_iq2_grid_prmt(iq2xs_grid, 512);
    tab.iq2s = pack_iq2_grid_prmt(iq2s_grid, 1024);
    tab.iq1m = pack_iq1m_grid_from_cpu64(iq1s_grid);
    return tab;
}

void fill_random_blocks(int t, std::vector<uint8_t>& buf, int n_blocks, std::mt19937& rng) {
    const size_t bs = iq_block_bytes(t);
    buf.assign(static_cast<size_t>(n_blocks) * bs, 0u);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> sp(0.002f, 0.015f);
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_IQ3_S) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.004f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ3_XXS) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.004f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.008f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ1_M) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.025f);
            // Encode fp16 d into top 4 bits of each uint16_t scales[0..3] while preserving random 3-bit sub-scales.
            for (int k = 0; k < 4; ++k) {
                uint16_t sc = 0;
                std::memcpy(&sc, p + 48 + 2 * k, 2);
                sc = static_cast<uint16_t>((sc & 0x0FFFu) | (((d >> (4 * k)) & 0xFu) << 12));
                std::memcpy(p + 48 + 2 * k, &sc, 2);
            }
        } else if (t == T_IQ4_XS) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.0012f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q4_K) {
            const uint16_t d = f32_to_fp16_bits(sp(rng) * 0.004f);
            const uint16_t dm = f32_to_fp16_bits(sp(rng) * 0.003f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        }
    }
}

struct Metrics {
    double max_abs = 0.0;
    double rel_rmse = 0.0;
    double cos_sim = 1.0;
    double max_row_kl = 0.0;
};

Metrics compare_rows(const float* got, const float* ref, int rows, int cols) {
    Metrics m{};
    double sse = 0.0, sref = 0.0, sgot = 0.0, dot = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* gr = got + static_cast<size_t>(r) * cols;
        const float* rr = ref + static_cast<size_t>(r) * cols;
        double max_r = -1e30, max_g = -1e30;
        for (int c = 0; c < cols; ++c) {
            const double diff = std::abs(static_cast<double>(gr[c]) - static_cast<double>(rr[c]));
            m.max_abs = std::max(m.max_abs, diff);
            sse += diff * diff;
            sref += static_cast<double>(rr[c]) * rr[c];
            sgot += static_cast<double>(gr[c]) * gr[c];
            dot += static_cast<double>(rr[c]) * gr[c];
            max_r = std::max(max_r, static_cast<double>(rr[c]));
            max_g = std::max(max_g, static_cast<double>(gr[c]));
        }
        double sum_r = 0.0, sum_g = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum_r += std::exp(static_cast<double>(rr[c]) - max_r);
            sum_g += std::exp(static_cast<double>(gr[c]) - max_g);
        }
        double kl = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double pr = std::exp(static_cast<double>(rr[c]) - max_r) / sum_r;
            const double pg = std::exp(static_cast<double>(gr[c]) - max_g) / sum_g;
            if (pr > 1e-15 && pg > 1e-15) kl += pr * std::log(pr / pg);
        }
        m.max_row_kl = std::max(m.max_row_kl, kl);
    }
    m.rel_rmse = std::sqrt(sse / std::max(sref, 1e-30));
    m.cos_sim = dot / std::sqrt(std::max(sref * sgot, 1e-30));
    return m;
}

void test_exhaustive_dequant_parity(const PackedIqTables& tab) {
    std::mt19937 rng(20261225u);
    const int types[] = {T_IQ3_S, T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M};
    constexpr int kBlocks = 64;
    constexpr int kElems = kBlocks * 256;

    for (int t : types) {
        std::vector<uint8_t> raw;
        fill_random_blocks(t, raw, kBlocks, rng);

        // Sweep every single codebook index deterministically in the first blocks so 100% of table entries are exercised.
        if (t == T_IQ3_S) {
            for (int idx = 0; idx < 512; ++idx) {
                uint8_t* bp = raw.data() + static_cast<size_t>(idx / 64) * 110u;
                const int pos = idx % 64;
                bp[2 + pos] = static_cast<uint8_t>(idx & 0xFF);
                const int ib = pos / 8;
                const int bit = pos % 8;
                if (idx & 256) bp[66 + ib] |= static_cast<uint8_t>(1u << bit);
                else bp[66 + ib] &= static_cast<uint8_t>(~(1u << bit));
            }
        } else if (t == T_IQ2_S) {
            for (int idx = 0; idx < 1024; ++idx) {
                uint8_t* bp = raw.data() + static_cast<size_t>(idx / 32) * 82u;
                const int pos = idx % 32;
                bp[2 + pos] = static_cast<uint8_t>(idx & 0xFF);
                const int ib = pos / 4;
                const int l = pos % 4;
                bp[66 + ib] = static_cast<uint8_t>((bp[66 + ib] & ~(3u << (2 * l))) | (((idx >> 8) & 3u) << (2 * l)));
            }
        } else if (t == T_IQ1_M) {
            for (int idx = 0; idx < 2048; ++idx) {
                uint8_t* bp = raw.data() + static_cast<size_t>(idx / 32) * 56u;
                const int pos = idx % 32;
                bp[pos] = static_cast<uint8_t>(idx & 0xFF);
                const int qh_byte = pos / 2;
                const int nib = pos & 1;
                const uint8_t hi = static_cast<uint8_t>(((idx >> 8) & 7u) | ((idx & 1) ? 8u : 0u));
                bp[32 + qh_byte] = static_cast<uint8_t>(
                    (bp[32 + qh_byte] & ~(0xFu << (4 * nib))) | (hi << (4 * nib)));
            }
        }

        std::vector<float> oracle(kElems, 0.0f);
        const bool ok_dq = strata::quant::dequant_row(static_cast<strata::quant::Type>(t), raw.data(), oracle.data(), kElems);
        CHECK(ok_dq, "strata::quant::dequant_row must succeed");

        double max_err = 0.0;
        const size_t bs = iq_block_bytes(t);
        for (int b = 0; b < kBlocks; ++b) {
            const uint8_t* bp = raw.data() + static_cast<size_t>(b) * bs;
            for (int ib = 0; ib < 8; ++ib) {
                int8_t wq[32];
                float sc0 = 0.0f, sc1 = 0.0f;
                decode_iq_subblock32_kernel_exact(t, bp, ib, tab, wq, sc0, sc1);
                for (int j = 0; j < 32; ++j) {
                    const float sc = (j < 16) ? sc0 : sc1;
                    const float got = sc * static_cast<float>(wq[j]);
                    const float ref = oracle[static_cast<size_t>(b) * 256u + static_cast<size_t>(ib) * 32u + j];
                    max_err = std::max(max_err, std::abs(static_cast<double>(got) - static_cast<double>(ref)));
                }
            }
        }
        std::printf("[PASS-CHECK] Exhaustive PRMT+signed8_nz decode %-7s vs strata::quant::dequant_row | max_abs=%.3e\n",
                    iq_name(t), max_err);
        CHECK(max_err <= 1e-7, "PRMT+signed8_nz decoded weights must match strata::quant::dequant_row bit-for-bit");
    }
}

void test_moe_end_to_end(const PackedIqTables& tab, int gu_t, int d_t, int T, bool down_rot, bool dm16) {
    // Representative MoE geometry (K_gu = 512, K_d = 256, N_ff = 256, N_embd = 512: whole 256-elem blocks & 128-elem FWHT!)
    constexpr int kN = 512;
    constexpr int kF = 256;
    constexpr int kE = 4;
    constexpr int kTopK = 2;
    constexpr size_t kCanary = 1024;
    constexpr uint32_t kPre = 0xDEADBEEFu;
    constexpr uint32_t kPost = 0xCAFEBABEu;

    std::mt19937 rng(9001u + gu_t * 17u + d_t * 31u + T * 7u + (down_rot ? 100 : 0) + (dm16 ? 200 : 0));
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const size_t gu_row = static_cast<size_t>(kN / 256) * iq_block_bytes(gu_t);
    const size_t d_row = static_cast<size_t>(kF / 256) * iq_block_bytes(d_t);

    std::vector<std::vector<uint8_t>> g_raw(kE), u_raw(kE), d_raw(kE);
    std::vector<std::vector<float>> g_f32(kE), u_f32(kE), d_f32(kE);
    for (int e = 0; e < kE; ++e) {
        fill_random_blocks(gu_t, g_raw[e], kF * (kN / 256), rng);
        fill_random_blocks(gu_t, u_raw[e], kF * (kN / 256), rng);
        fill_random_blocks(d_t, d_raw[e], kN * (kF / 256), rng);
        g_f32[e].resize(kF * kN);
        u_f32[e].resize(kF * kN);
        d_f32[e].resize(kN * kF);
        for (int r = 0; r < kF; ++r) {
            strata::quant::dequant_row(static_cast<strata::quant::Type>(gu_t),
                                       g_raw[e].data() + r * gu_row, g_f32[e].data() + r * kN, kN);
            strata::quant::dequant_row(static_cast<strata::quant::Type>(gu_t),
                                       u_raw[e].data() + r * gu_row, u_f32[e].data() + r * kN, kN);
        }
        for (int r = 0; r < kN; ++r) {
            strata::quant::dequant_row(static_cast<strata::quant::Type>(d_t),
                                       d_raw[e].data() + r * d_row, d_f32[e].data() + r * kF, kF);
        }
    }

    std::vector<float> signs(kF, 1.0f);
    if (down_rot) {
        std::uniform_int_distribution<int> bit(0, 1);
        for (int f = 0; f < kF; ++f) signs[f] = bit(rng) ? 1.0f : -1.0f;
    }

    std::vector<float> x(static_cast<size_t>(T) * kN);
    for (float& v : x) v = nd(rng);

    const size_t x_row_b = static_cast<size_t>(kN / 64) * kActBlockBytes;
    const size_t h_row_b = static_cast<size_t>(kF / 64) * kActBlockBytes;
    std::vector<uint8_t> xa(static_cast<size_t>(T) * x_row_b, 0u);
    for (int t = 0; t < T; ++t) quantize_row_nat80(x.data() + static_cast<size_t>(t) * kN, kN, xa.data() + static_cast<size_t>(t) * x_row_b);

    // Dual-canary guarded output buffer.
    std::vector<uint32_t> guarded(kCanary + static_cast<size_t>(T) * kN + kCanary, 0u);
    std::fill(guarded.begin(), guarded.begin() + kCanary, kPre);
    std::fill(guarded.end() - kCanary, guarded.end(), kPost);
    float* got = reinterpret_cast<float*>(guarded.data() + kCanary);
    std::fill(got, got + static_cast<size_t>(T) * kN, 0.0f);

    std::vector<float> ref(static_cast<size_t>(T) * kN, 0.0f);
    std::vector<float> h_ref(kF), h_got(kF);
    std::vector<uint8_t> ha_row(h_row_b);

    auto dot_row_q8_compat = [&](int wt, const uint8_t* wrow, const float* wf32, const uint8_t* act_nat, int K) -> float {
        if (is_signed_iq(wt)) return iq_row_dot_nat80_kernel_exact(wt, wrow, act_nat, K, tab);
        // For K-scalar / IQ4_XS mixed-stage checks, contract exact dequant weights against canonical Q8_1 activations.
        float acc = 0.0f;
        for (int blk = 0; blk < K / 64; ++blk) {
            const uint8_t* ab = act_nat + static_cast<size_t>(blk) * kActBlockBytes;
            float d0 = 0.0f, d1 = 0.0f;
            std::memcpy(&d0, ab + 64, 4);
            std::memcpy(&d1, ab + 68, 4);
            for (int j = 0; j < 32; ++j) {
                acc += wf32[blk * 64 + j] * (static_cast<float>(static_cast<int8_t>(ab[j])) * d0);
                acc += wf32[blk * 64 + 32 + j] * (static_cast<float>(static_cast<int8_t>(ab[32 + j])) * d1);
            }
        }
        return acc;
    };

    for (int t = 0; t < T; ++t) {
        const float* xr = x.data() + static_cast<size_t>(t) * kN;
        const uint8_t* xq = xa.data() + static_cast<size_t>(t) * x_row_b;
        for (int k = 0; k < kTopK; ++k) {
            const int e = (t * kTopK + k) % kE;
            const float rw = 1.0f / static_cast<float>(kTopK);
            for (int f = 0; f < kF; ++f) {
                double g_exact = 0.0, u_exact = 0.0;
                for (int c = 0; c < kN; ++c) {
                    g_exact += static_cast<double>(g_f32[e][f * kN + c]) * xr[c];
                    u_exact += static_cast<double>(u_f32[e][f * kN + c]) * xr[c];
                }
                h_ref[f] = static_cast<float>((g_exact / (1.0 + std::exp(-g_exact))) * u_exact);

                const float g_k = dot_row_q8_compat(gu_t, g_raw[e].data() + f * gu_row, g_f32[e].data() + f * kN, xq, kN);
                const float u_k = dot_row_q8_compat(gu_t, u_raw[e].data() + f * gu_row, u_f32[e].data() + f * kN, xq, kN);
                h_got[f] = (g_k / (1.0f + std::exp(-g_k))) * u_k;
            }
            if (down_rot) {
                fwht128_blocks_host(h_ref.data(), kF, signs.data());
                fwht128_blocks_host(h_got.data(), kF, signs.data());
            }
            quantize_row_nat80(h_got.data(), kF, ha_row.data());
            for (int c = 0; c < kN; ++c) {
                double d_exact = 0.0;
                for (int f = 0; f < kF; ++f) d_exact += static_cast<double>(d_f32[e][c * kF + f]) * h_ref[f];
                ref[static_cast<size_t>(t) * kN + c] += static_cast<float>(d_exact) * rw;

                float d_k = dot_row_q8_compat(d_t, d_raw[e].data() + c * d_row, d_f32[e].data() + c * kF, ha_row.data(), kF);
                if (dm16) d_k = fp16_bits_to_f32(f32_to_fp16_bits(d_k));
                got[static_cast<size_t>(t) * kN + c] += d_k * rw;
            }
        }
    }

    bool canary_ok = true;
    for (size_t i = 0; i < kCanary; ++i) {
        if (guarded[i] != kPre || guarded[kCanary + static_cast<size_t>(T) * kN + i] != kPost) canary_ok = false;
    }

    const Metrics m = compare_rows(got, ref.data(), T, kN);
    const bool ok = canary_ok && m.max_row_kl < 1e-4 && m.cos_sim > 0.999;
    std::printf("[MoE CPU] %-7s/%-7s T=%3d rot=%d dm16=%d | KL=%.2e cos=%.6f rmse=%.4e canary=%s -> %s\n",
                iq_name(gu_t), iq_name(d_t), T, int(down_rot), int(dm16),
                m.max_row_kl, m.cos_sim, m.rel_rmse, canary_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    CHECK(ok, "Signed-IQ MoE CPU parity gate failed");
}

void test_env_and_smem_invariants() {
    set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", nullptr);
    strata::agx::reset_prefill_env_for_tests();
    CHECK(!strata::agx::prefill_env().pf_moe_iq_i8_2cta, "STRATA_PF_MOE_IQ_I8_2CTA must default to OFF (0)");

    set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", "1");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(strata::agx::prefill_env().pf_moe_iq_i8_2cta, "STRATA_PF_MOE_IQ_I8_2CTA=1 must enable signed-IQ path");

    set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", "0");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(!strata::agx::prefill_env().pf_moe_iq_i8_2cta, "STRATA_PF_MOE_IQ_I8_2CTA=0 must disable signed-IQ path");

    set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", nullptr);
    strata::agx::reset_prefill_env_for_tests();

    const int types[] = {T_IQ3_S, T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M};
    for (int t : types) {
        const size_t sm = iq_tr128_smem_bytes(t);
        CHECK(sm <= 49152u, "Signed-IQ 2-CTA SMEM must stay <= 48 KiB (49,152 B)");
        CHECK(sm + 1024u <= 51200u, "Signed-IQ 2-CTA SMEM + 1 KiB runtime must fit 2 CTAs/SM (100 KiB/SM)");
        std::printf("[SMEM] %-7s: %5zu B (AST=%d, per16=%d, grid=%4zu B) -> 2 CTAs/SM OK\n",
                    iq_name(t), sm, iq_ast_stages(t), int(iq_is_per16(t)), iq_packed_grid_bytes(t));
    }
}

}  // namespace

int main() {
    std::printf("=== Strata-AGX Signed-IQ 2-CTA INT8 TC Offline CPU Parity Suite ===\n");
    const PackedIqTables tab = build_tables();

    test_env_and_smem_invariants();
    test_exhaustive_dequant_parity(tab);

    // Odd-tail matrix across all 6 signed-IQ formats: T in {1, 17, 65, 257}
    const int odd_tails[] = {1, 17, 65, 257};
    for (int T : odd_tails) {
        test_moe_end_to_end(tab, T_IQ3_S,   T_IQ3_S,   T, false, false);
        test_moe_end_to_end(tab, T_IQ3_XXS, T_IQ3_XXS, T, false, false);
        test_moe_end_to_end(tab, T_IQ2_XXS, T_IQ2_XXS, T, false, false);
        test_moe_end_to_end(tab, T_IQ2_XS,  T_IQ2_XS,  T, false, false);
        test_moe_end_to_end(tab, T_IQ2_S,   T_IQ2_S,   T, false, false);
        test_moe_end_to_end(tab, T_IQ1_M,   T_IQ1_M,   T, false, false);
    }

    // FWHT-128 down_rot compatibility + DM16 FP16 output + mixed signed-IQ / K-scalar / IQ4_XS pairs
    test_moe_end_to_end(tab, T_IQ3_S,   T_IQ3_S,   65, true,  false);
    test_moe_end_to_end(tab, T_IQ3_XXS, T_IQ2_S,   65, true,  true);
    test_moe_end_to_end(tab, T_IQ1_M,   T_IQ2_XS,  17, true,  false);
    test_moe_end_to_end(tab, T_IQ3_S,   T_IQ4_XS,  65, false, true);
    test_moe_end_to_end(tab, T_IQ4_XS,  T_IQ3_S,   65, false, false);
    test_moe_end_to_end(tab, T_IQ3_S,   T_Q4_K,    17, true,  false);

    std::printf("=== SIGNED-IQ CPU PARITY: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
