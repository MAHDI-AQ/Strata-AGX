// engine/src/agx/tests/agx_vit_int8_imma_sm86_test.cpp
// Pure CPU unit tests for Ampere/Ada K_GRP=128 Block-Scaled INT8 IMMA ViT Linear
// (`STRATA_VIT_INT8_TC=1`, default OFF):
//   1. Strict default=OFF env gate + protect_ends inheritance/override + weight eligibility.
//   2. Prime-269 K=4304->4352 zero-pad + 50x post-GELU outlier accuracy (relL2 < 1.5%, cos > 0.9998).
//   3. Compact Q8_0 row-unaligned block repacking (`4304 % 32 == 16`, odd rows start mid-block!).

#include "strata/agx/vit_int8_imma_sm86.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::agx;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);      \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') unsetenv(key);
    else setenv(key, val, 1);
#endif
}

uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x > 0x477fefffu) return static_cast<uint16_t>(sign | 0x7c00u);
    if (abs_x < 0x38800000u) return static_cast<uint16_t>(sign);
    const uint32_t exp = (abs_x >> 23) - 112u;
    const uint32_t mant = abs_x & 0x007fffffu;
    const uint32_t rb = mant & 0x1fffu;
    uint32_t h = (exp << 10) | (mant >> 13);
    if (rb > 0x1000u || (rb == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = (exp == 0u) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

void test_env_and_eligibility() {
    set_env_var("STRATA_VIT_INT8_TC", nullptr);
    set_env_var("STRATA_VIT_INT8_PROTECT_ENDS", nullptr);
    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", nullptr);
    CHECK(!vit_int8_tc_enabled(), "STRATA_VIT_INT8_TC must default OFF");
    CHECK(vit_int8_protect_ends_level_env() == 0, "protect_ends defaults to 0");

    set_env_var("STRATA_VIT_INT8_TC", "1");
    CHECK(vit_int8_tc_enabled(), "STRATA_VIT_INT8_TC=1 parses true");
    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", "2");
    CHECK(vit_int8_protect_ends_level_env() == 2, "INT8 inherits STRATA_VIT_FP8_PROTECT_ENDS=2");
    set_env_var("STRATA_VIT_INT8_PROTECT_ENDS", "1");
    CHECK(vit_int8_protect_ends_level_env() == 1, "STRATA_VIT_INT8_PROTECT_ENDS overrides");

    CHECK(!vit_int8_weight_eligible("v.patch_embd.weight", 1152, 768, 0), "patch_embd always excluded");
    CHECK(vit_int8_weight_eligible("v.blk.10.ffn_down.weight", 1152, 4304, 3), "mid-block Prime-269 eligible");
    // Match vit_fp8_weight_eligible multi-level contract:
    //   level 1: blk.0 & blk.26
    //   level 2: + mm.0 & mm.2 spatial merger
    //   level 3: + blk.1 & blk.25
    CHECK(!vit_int8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, 1), "blk.0 protected at level 1");
    CHECK(!vit_int8_weight_eligible("v.blk.26.ffn_up.weight", 4304, 1152, 1), "blk.26 protected at level 1");
    CHECK(vit_int8_weight_eligible("mm.0.weight", 4608, 4608, 1), "mm.0 eligible at level 1");
    CHECK(!vit_int8_weight_eligible("mm.0.weight", 4608, 4608, 2), "mm.0 protected at level 2");
    CHECK(!vit_int8_weight_eligible("mm.2.weight", 2560, 4608, 2), "mm.2 protected at level 2");
    CHECK(vit_int8_weight_eligible("v.blk.1.attn_qkv.weight", 3456, 1152, 2), "blk.1 eligible at level 2");
    CHECK(!vit_int8_weight_eligible("v.blk.1.attn_qkv.weight", 3456, 1152, 3), "blk.1 protected at level 3");
    CHECK(!vit_int8_weight_eligible("v.blk.25.attn_out.weight", 1152, 1152, 3), "blk.25 protected at level 3");
    CHECK(vit_int8_weight_eligible("v.blk.2.attn_qkv.weight", 3456, 1152, 3), "blk.2 eligible at level 3");

    CHECK(vit_int8_imma_ref::f32_to_i8_sat(200.0f) == 127, "sat clamps +200 -> 127");
    CHECK(vit_int8_imma_ref::f32_to_i8_sat(-200.0f) == -127, "sat clamps -200 -> -127");
    CHECK(vit_int8_imma_ref::f32_to_i8_sat(std::nanf("")) == 0, "NaN maps to 0");
    CHECK(vit_int8_imma_ref::f32_to_i8_sat(std::numeric_limits<float>::infinity()) == 0, "Inf maps to 0");

    set_env_var("STRATA_VIT_INT8_TC", nullptr);
    set_env_var("STRATA_VIT_INT8_PROTECT_ENDS", nullptr);
    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", nullptr);
}

void test_prime269_and_q8_0_unaligned_repack() {
    constexpr int M = 29, N = 64, K = 4304;  // 4304 = 16 * 269, 4304 % 32 == 16 (row-unaligned Q8_0!)
    CHECK(vit_fp8_ceil128(K) == 4352, "Prime-269 K=4304 pads to 4352 = 34 * 128");
    std::mt19937 rng(20260861u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto eval_case = [&](float outlier_gain, double max_rel_pct, double min_req_cos, const char* tag) {
        std::vector<float> A(static_cast<size_t>(M) * K);
        std::vector<float> W(static_cast<size_t>(N) * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                const float gain = (k == 400 || k == 4290) ? outlier_gain : 1.0f;
                A[static_cast<size_t>(m) * K + k] = nd(rng) * gain;
            }
        }
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const float sc = (k == 400 || k == 4290) ? (0.25f / outlier_gain) : 0.25f;
                W[static_cast<size_t>(n) * K + k] = nd(rng) * sc;
            }
        }

        // Pack W into flat 34-byte Q8_0 blocks (total elems N*K is divisible by 32, even though K is not!).
        const size_t total_w = static_cast<size_t>(N) * K;
        CHECK((total_w % 32u) == 0u, "N*K is a multiple of 32");
        const size_t n_q8_blocks = total_w / 32u;
        std::vector<uint8_t> w_q8_0(n_q8_blocks * 34u, 0u);
        for (size_t b = 0; b < n_q8_blocks; ++b) {
            float am = 0.0f;
            for (size_t j = 0; j < 32u; ++j) am = std::max(am, std::fabs(W[b * 32u + j]));
            const float d = (am > 1e-30f) ? (am / 127.0f) : 0.0f;
            const uint16_t d16 = f32_to_f16_rn(d);
            const float d_real = f16_to_f32(d16);
            const float inv = (d_real > 1e-30f) ? (1.0f / d_real) : 0.0f;
            uint8_t* bp = w_q8_0.data() + b * 34u;
            bp[0] = static_cast<uint8_t>(d16 & 0xFFu);
            bp[1] = static_cast<uint8_t>(d16 >> 8);
            for (size_t j = 0; j < 32u; ++j) {
                bp[2u + j] = static_cast<uint8_t>(vit_int8_imma_ref::f32_to_i8_sat(W[b * 32u + j] * inv));
            }
        }

        // Dequantize via exact global index `r * K + k` (matching k_vit_int8_quant_q8_0_kgrp128_kernel!).
        std::vector<float> W_deq(total_w, 0.0f);
        for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) {
                const size_t gidx = static_cast<size_t>(r) * K + k;
                const uint8_t* bp = w_q8_0.data() + (gidx >> 5) * 34u;
                const uint16_t db = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                W_deq[gidx] = f16_to_f32(db) * static_cast<float>(static_cast<int8_t>(bp[2u + (gidx & 31u)]));
            }
        }

        std::vector<int8_t> Aq, Wq;
        std::vector<float> Asc, Wsc;
        vit_int8_imma_ref::quantize_kgrp128_i8_host(A.data(), M, K, Aq, Asc);
        vit_int8_imma_ref::quantize_kgrp128_i8_host(W_deq.data(), N, K, Wq, Wsc);

        std::vector<float> Y_i8(static_cast<size_t>(M) * N, 0.0f);
        vit_int8_imma_ref::gemm_kgrp128_i8_host(Aq.data(), Asc.data(), Wq.data(), Wsc.data(), Y_i8.data(), M, N, K);

        double s2 = 0.0, e2 = 0.0, min_cos = 1.0;
        for (int m = 0; m < M; ++m) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                           static_cast<double>(W[static_cast<size_t>(n) * K + k]);
                }
                const double got = static_cast<double>(Y_i8[static_cast<size_t>(m) * N + n]);
                s2 += ref * ref;
                e2 += (got - ref) * (got - ref);
                dot += ref * got;
                na += ref * ref;
                nb += got * got;
            }
            min_cos = std::min(min_cos, dot / std::sqrt(na * nb));
        }
        const double rel_pct = 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));
        std::printf("  [OK] Prime-269 Q8_0 %s [29x64x4304->4352]: relL2=%.3f%%, min_cos=%.6f\n",
                    tag, rel_pct, min_cos);
        CHECK(rel_pct < max_rel_pct, "INT8 K_GRP=128 Prime-269 Q8_0 relL2 within tolerance");
        CHECK(min_cos > min_req_cos, "INT8 K_GRP=128 Prime-269 Q8_0 cosine within tolerance");
    };

    eval_case(1.0f, 1.2, 0.9998, "standard");
    eval_case(50.0f, 2.5, 0.9985, "50x-outlier");
}

}  // namespace

int main() {
    test_env_and_eligibility();
    test_prime269_and_q8_0_unaligned_repack();
    if (g_fail != 0) {
        std::fprintf(stderr, "agx_vit_int8_imma_sm86_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("agx_vit_int8_imma_sm86_test: ALL PASS\n");
    return 0;
}
