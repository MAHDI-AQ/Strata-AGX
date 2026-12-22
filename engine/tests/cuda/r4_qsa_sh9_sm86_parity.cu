// engine/tests/cuda/r4_qsa_sh9_sm86_parity.cu - Parity & CUDA-graph capture safety test for:
//   1. qsa_decode_attn 100 KiB SMEM carveout (q4_coalesce, q4_fast, verify_shared; 0-ULP + capture-safe)
//   2. sm_86 gu_nt512() + STRATA_SH9_VEC128=1 unlock + Q3_K(11)/IQ3_XXS(18)/IQ3_S(21) WITH_SH9={true,false}
//      with SWAR negation and kGuTileT=8 across T=1..16 (0-ULP memcmp==0)
//   3. dense_i8_tc_q8_multi_mmvq batched T=8..16 Q8_0 QKV+Z (2-out) & Q+K+V (3-out) fusion (0-ULP + capture-safe)
//   4. nv_default_env(8, 6) omits STRATA_GU_SWIGLU under STRATA_Q4_OPT=1
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/core/geometry.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace {

using namespace strata::kernels;

#define CUDA_CHECK(expr)                                                                             \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,          \
                         cudaGetErrorString(_e));                                                    \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

void set_env_val(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t float_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m = (m | 0x800000u) >> (1 - e);
        uint32_t h = sign | (m >> 13);
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return (uint16_t) h;
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

uint16_t rand_f16(std::mt19937& rng, bool allow_neg, float lo = 0.002f, float hi = 0.025f) {
    std::uniform_real_distribution<float> ud(lo, hi);
    float v = ud(rng);
    if (allow_neg && (rng() & 1u)) v = -v;
    return float_to_f16(v);
}

void fill_quant_bytes(int ty, uint8_t* dst, std::size_t n_elems, std::mt19937& rng) {
    const std::size_t row_b = (std::size_t) iq_row_bytes(ty, (int64_t) n_elems);
    for (std::size_t i = 0; i < row_b; ++i) dst[i] = (uint8_t) (rng() & 0xFFu);
    if (ty == 8) {
        for (std::size_t b = 0; b < n_elems / 32; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 34u, &d, 2);
        }
    } else if (ty == 11) {
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 110u + 108u, &d, 2);
        }
    } else if (ty == 18) {
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 98u, &d, 2);
        }
    } else if (ty == 21) {
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 110u, &d, 2);
        }
    }
}

int test_nv_defaults_sm86() {
    set_env_val("STRATA_SM86_PERF", nullptr);
    const auto t = strata::core::nv_default_env(8, 6, false);
    for (const auto& kv : t) {
        if (kv.first == "STRATA_GU_SWIGLU") {
            std::fprintf(stderr, "[FAIL] nv_default_env(8,6) still injected STRATA_GU_SWIGLU under STRATA_Q4_OPT=1\n");
            return 1;
        }
    }
    std::printf("[PASS] nv_default_env(8, 6): STRATA_GU_SWIGLU omitted under STRATA_Q4_OPT=1\n");
    return 0;
}

int test_sh9_vec128_r4(cudaStream_t s) {
    constexpr int64_t N_EMBD = 2048;
    constexpr int64_t N_FF = 512;
    constexpr int MAX_TOK = 16;
    constexpr int MAX_GROUPS = 2;
    constexpr int MAX_ENTRIES = 24;

    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> h_x((std::size_t) MAX_TOK * N_EMBD);
    for (auto& v : h_x) v = nd(rng);
    float* d_xf = nullptr;
    void* d_xq = nullptr;
    const std::size_t q8_1_tok_bytes = (std::size_t) (N_EMBD / 32) * 36u;
    CUDA_CHECK(cudaMalloc(&d_xf, h_x.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, (std::size_t) MAX_TOK * q8_1_tok_bytes));
    CUDA_CHECK(cudaMemcpy(d_xf, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    quantize_q8_1_rows(d_xf, MAX_TOK, N_EMBD, d_xq, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    const std::size_t sh_gu_bytes = (std::size_t) N_FF * iq_row_bytes(8, N_EMBD);
    const std::size_t sh_dn_bytes = (std::size_t) N_EMBD * iq_row_bytes(8, N_FF);
    std::vector<uint8_t> h_sh_g(sh_gu_bytes), h_sh_u(sh_gu_bytes), h_sh_d(sh_dn_bytes);
    fill_quant_bytes(8, h_sh_g.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, h_sh_u.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, h_sh_d.data(), (std::size_t) N_EMBD * N_FF, rng);
    uint8_t *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sh_g, sh_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_u, sh_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_d, sh_dn_bytes));
    CUDA_CHECK(cudaMemcpy(d_sh_g, h_sh_g.data(), sh_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_u, h_sh_u.data(), sh_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_d, h_sh_d.data(), sh_dn_bytes, cudaMemcpyHostToDevice));

    void* d_scratch = nullptr;
    void* d_sh_hq = nullptr;
    float *d_out = nullptr, *d_sh_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, native_expert_scratch_bytes(MAX_ENTRIES, N_FF)));
    CUDA_CHECK(cudaMalloc(&d_sh_hq, (std::size_t) MAX_TOK * (N_FF / 32) * 36u));
    CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) MAX_ENTRIES * N_EMBD * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_out, (std::size_t) MAX_TOK * N_EMBD * 4));

    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grp_ptr, MAX_GROUPS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_grp_start, (MAX_GROUPS + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, MAX_ENTRIES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, MAX_ENTRIES * sizeof(int32_t)));

    // Verify STRATA_SH9_VEC128=1 alone enables sh9 without needing STRATA_MOE_SH9 / STRATA_IQ3_SH9 / STRATA_GU_NT512.
    set_env_val("STRATA_MOE_SH9", nullptr);
    set_env_val("STRATA_IQ3_SH9", nullptr);
    set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", nullptr);
    set_env_val("STRATA_SH9_IQ3S", nullptr);
    set_env_val("STRATA_EXP_MODE", nullptr);
    set_env_val("STRATA_SH9_VEC128", "1");
    int failures = 0;
    if (!native_expert_sh9_enabled() ||
        !native_expert_sh9_supported(11, 11, N_EMBD, N_FF) ||
        !native_expert_sh9_supported(18, 18, N_EMBD, N_FF) ||
        !native_expert_sh9_supported(21, 21, N_EMBD, N_FF)) {
        std::fprintf(stderr, "[FAIL] STRATA_SH9_VEC128=1 did not auto-unlock Q3_K/IQ3_XXS/IQ3_S sh9 support\n");
        ++failures;
    }

    struct Case { const char* name; int ty; bool iq; int shift; };
    const Case cases[] = {
        {"Q3_K(11)+0", 11, false, 0},
        {"Q3_K(11)+6", 11, false, 6},
        {"IQ3_XXS(18)+2", 18, true, 2},
        {"IQ3_S(21)+14", 21, true, 14},
    };
    const int ntoks[] = {1, 4, 5, 8, 9, 12, 16};
    int checks = 0;

    for (const Case& tc : cases) {
        NativeExpertLayout L = native_expert_layout(tc.ty, tc.ty, N_EMBD, N_FF);
        uint8_t *d_b0 = nullptr, *d_b1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_b0, L.bytes + (std::size_t) tc.shift));
        CUDA_CHECK(cudaMalloc(&d_b1, L.bytes));
        std::vector<uint8_t> hb0(L.bytes), hb1(L.bytes);
        fill_quant_bytes(tc.ty, hb0.data(), (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.ty, hb0.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.ty, hb0.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
        fill_quant_bytes(tc.ty, hb1.data(), (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.ty, hb1.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.ty, hb1.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
        CUDA_CHECK(cudaMemcpy(d_b0 + tc.shift, hb0.data(), L.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b1, hb1.data(), L.bytes, cudaMemcpyHostToDevice));
        const unsigned long long h_ptrs[2] = {
            reinterpret_cast<unsigned long long>(d_b0 + tc.shift),
            reinterpret_cast<unsigned long long>(d_b1),
        };
        CUDA_CHECK(cudaMemcpy(d_grp_ptr, h_ptrs, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));

        native_expert_set_mode(8, 0);
        set_env_val("STRATA_MOE_SH9", "1");
        set_env_val("STRATA_EXP_MODE", "8");
        set_env_val("STRATA_IQ3_SH9", tc.iq ? "1" : "0");
        set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", tc.iq ? "0" : "1");

        // 1) WITH_SH9=true (n=1..16 exercising kGuTileT=8 & SWAR)
        for (int ntok : ntoks) {
            const int g0_n = ntok, g1_n = std::min(ntok, 5), n_ent = g0_n + g1_n;
            const int32_t h_gs[3] = {0, g0_n, n_ent};
            const int32_t h_ng = 2;
            std::vector<int32_t> h_dst(n_ent), h_tok(n_ent);
            for (int e = 0; e < n_ent; ++e) { h_dst[e] = e; h_tok[e] = e % ntok; }
            CUDA_CHECK(cudaMemcpy(d_grp_start, h_gs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<float> out[2], sh_out[2];
            std::vector<uint8_t> sh_hq[2];
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_SH9_VEC128", arm == 0 ? "0" : "1");
                CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_sh_out, 0xff, (std::size_t) ntok * N_EMBD * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_sh_hq, 0xff, (std::size_t) ntok * (N_FF / 32) * 36u, s));
                if (!native_expert_grouped_sh9(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                               2, n_ent, d_xq, d_scratch, d_out,
                                               d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, ntok, s)) {
                    std::fprintf(stderr, "[FAIL] sh9_grouped %s ntok=%d arm=%d returned false\n", tc.name, ntok, arm);
                    ++failures;
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                out[arm].resize((std::size_t) n_ent * N_EMBD);
                sh_out[arm].resize((std::size_t) ntok * N_EMBD);
                sh_hq[arm].resize((std::size_t) ntok * (N_FF / 32) * 36u);
                CUDA_CHECK(cudaMemcpy(out[arm].data(), d_out, out[arm].size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sh_out[arm].data(), d_sh_out, sh_out[arm].size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sh_hq[arm].data(), d_sh_hq, sh_hq[arm].size(), cudaMemcpyDeviceToHost));
            }
            ++checks;
            if (std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) != 0 ||
                std::memcmp(sh_out[0].data(), sh_out[1].data(), sh_out[0].size() * 4) != 0 ||
                std::memcmp(sh_hq[0].data(), sh_hq[1].data(), sh_hq[0].size()) != 0) {
                std::fprintf(stderr, "[FAIL] sh9_vec128(WITH_SH9=true) 0-ULP mismatch %s ntok=%d\n", tc.name, ntok);
                ++failures;
            }
        }

        // 2) WITH_SH9=false (routed-only native_expert_grouped, incl. Q3_K case 11!)
        {
            const int g0_n = 12, g1_n = 5, n_ent = g0_n + g1_n;
            const int32_t h_gs[3] = {0, g0_n, n_ent};
            const int32_t h_ng = 2;
            std::vector<int32_t> h_dst(n_ent), h_tok(n_ent);
            for (int e = 0; e < n_ent; ++e) { h_dst[e] = e; h_tok[e] = e % MAX_TOK; }
            CUDA_CHECK(cudaMemcpy(d_grp_start, h_gs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<float> out[2];
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_SH9_VEC128", arm == 0 ? "0" : "1");
                CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                      2, n_ent, d_xq, d_scratch, d_out, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                out[arm].resize((std::size_t) n_ent * N_EMBD);
                CUDA_CHECK(cudaMemcpy(out[arm].data(), d_out, out[arm].size() * 4, cudaMemcpyDeviceToHost));
            }
            ++checks;
            if (std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) != 0) {
                std::fprintf(stderr, "[FAIL] sh9_vec128(WITH_SH9=false) 0-ULP mismatch %s\n", tc.name);
                ++failures;
            }
        }
        CUDA_CHECK(cudaFree(d_b0));
        CUDA_CHECK(cudaFree(d_b1));
    }

    native_expert_set_mode(-1, 0);
    set_env_val("STRATA_SH9_VEC128", "0");
    CUDA_CHECK(cudaFree(d_xf)); CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_sh_g)); CUDA_CHECK(cudaFree(d_sh_u)); CUDA_CHECK(cudaFree(d_sh_d));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_sh_hq));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_sh_out));
    CUDA_CHECK(cudaFree(d_grp_ptr)); CUDA_CHECK(cudaFree(d_grp_start));
    CUDA_CHECK(cudaFree(d_n_groups)); CUDA_CHECK(cudaFree(d_ent_dst)); CUDA_CHECK(cudaFree(d_ent_tok));

    if (failures == 0) {
        std::printf("[PASS] SH9_VEC128 R4 (%d/%d 0-ULP checks: Q3_K/IQ3_XXS/IQ3_S, WITH_SH9=true/false, SWAR, kGuTileT=8, n=1..16)\n",
                    checks, checks);
    }
    return failures;
}

int test_dense_q8_multi_t8_16(cudaStream_t s) {
    // Enable STRATA_DENSE_I8_TC_FUSE=1 before first query if caller launched with it set.
    constexpr int K = 2048;
    constexpr int MAX_T = 16;
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> hx((std::size_t) MAX_T * K);
    for (float& v : hx) v = nd(rng);
    const std::size_t xbytes = (std::size_t) MAX_T * (std::size_t) native_q8_1_bytes(K, 1);
    float* dx = nullptr;
    uint8_t* dxq = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4));
    CUDA_CHECK(cudaMalloc(&dxq, xbytes));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int t0 = 0; t0 < MAX_T; t0 += 8) {
        native_quantize_q8_1(dx + (std::size_t) t0 * K, dxq + (std::size_t) t0 * native_q8_1_bytes(K, 1), K, 8, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    struct Shape { const char* tag; int n0, n1, n2; };
    const Shape shapes[] = {
        {"GDN_QKVZ", 2048, 1024, 0},
        {"QSA_QKV",  2048, 512,  512},
    };
    const int ts[] = {8, 9, 12, 15, 16};
    int failures = 0, checks = 0;

    for (const Shape& sh : shapes) {
        std::vector<uint8_t> hw0((std::size_t) sh.n0 * (K / 32) * 34u);
        std::vector<uint8_t> hw1((std::size_t) sh.n1 * (K / 32) * 34u);
        std::vector<uint8_t> hw2(sh.n2 ? (std::size_t) sh.n2 * (K / 32) * 34u : 0u);
        fill_quant_bytes(8, hw0.data(), (std::size_t) sh.n0 * K, rng);
        fill_quant_bytes(8, hw1.data(), (std::size_t) sh.n1 * K, rng);
        if (sh.n2) fill_quant_bytes(8, hw2.data(), (std::size_t) sh.n2 * K, rng);

        uint8_t *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr;
        float *dr0 = nullptr, *dr1 = nullptr, *dr2 = nullptr;
        float *dg0 = nullptr, *dg1 = nullptr, *dg2 = nullptr;
        CUDA_CHECK(cudaMalloc(&dw0, hw0.size())); CUDA_CHECK(cudaMalloc(&dw1, hw1.size()));
        if (sh.n2) CUDA_CHECK(cudaMalloc(&dw2, hw2.size()));
        CUDA_CHECK(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
        if (sh.n2) CUDA_CHECK(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&dr0, (std::size_t) MAX_T * sh.n0 * 4));
        CUDA_CHECK(cudaMalloc(&dr1, (std::size_t) MAX_T * sh.n1 * 4));
        CUDA_CHECK(cudaMalloc(&dg0, (std::size_t) MAX_T * sh.n0 * 4));
        CUDA_CHECK(cudaMalloc(&dg1, (std::size_t) MAX_T * sh.n1 * 4));
        if (sh.n2) {
            CUDA_CHECK(cudaMalloc(&dr2, (std::size_t) MAX_T * sh.n2 * 4));
            CUDA_CHECK(cudaMalloc(&dg2, (std::size_t) MAX_T * sh.n2 * 4));
        }

        for (int T : ts) {
            CUDA_CHECK(cudaMemsetAsync(dr0, 0xff, (std::size_t) MAX_T * sh.n0 * 4, s));
            CUDA_CHECK(cudaMemsetAsync(dr1, 0xff, (std::size_t) MAX_T * sh.n1 * 4, s));
            CUDA_CHECK(cudaMemsetAsync(dg0, 0xff, (std::size_t) MAX_T * sh.n0 * 4, s));
            CUDA_CHECK(cudaMemsetAsync(dg1, 0xff, (std::size_t) MAX_T * sh.n1 * 4, s));
            if (sh.n2) {
                CUDA_CHECK(cudaMemsetAsync(dr2, 0xff, (std::size_t) MAX_T * sh.n2 * 4, s));
                CUDA_CHECK(cudaMemsetAsync(dg2, 0xff, (std::size_t) MAX_T * sh.n2 * 4, s));
            }
            if (!dense_i8_tc_mmvq(8, dw0, dxq, dr0, K, sh.n0, T, s) ||
                !dense_i8_tc_mmvq(8, dw1, dxq, dr1, K, sh.n1, T, s) ||
                (sh.n2 && !dense_i8_tc_mmvq(8, dw2, dxq, dr2, K, sh.n2, T, s))) {
                std::fprintf(stderr, "[FAIL] dense_i8_tc_mmvq ref %s T=%d\n", sh.tag, T);
                ++failures;
                continue;
            }
            bool ok = false;
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (T <= 8) {
                const DenseI8TcQ8Out outs[3] = {{dw0, dg0, sh.n0}, {dw1, dg1, sh.n1}, {dw2, dg2, sh.n2}};
                ok = dense_i8_tc_q8_multi_mmvq(dxq, K, T, outs, sh.n2 ? 3 : 2, s);
            } else {
                ok = dense_i8_tc_q8_multi_mmvq(8, dxq, K, T, dw0, dg0, sh.n0, dw1, dg1, sh.n1, dw2, dg2, sh.n2, s);
            }
            CUDA_CHECK(cudaStreamEndCapture(s, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ex, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaGraphExecDestroy(ex));
            CUDA_CHECK(cudaGraphDestroy(gr));
            if (!ok) {
                std::fprintf(stderr, "[FAIL] dense_i8_tc_q8_multi_mmvq %s T=%d returned false\n", sh.tag, T);
                ++failures;
                continue;
            }
            auto cmp = [&](const char* p, const float* d_r, const float* d_g, int n) {
                std::vector<float> hr((std::size_t) T * n), hg((std::size_t) T * n);
                CUDA_CHECK(cudaMemcpy(hr.data(), d_r, hr.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hg.data(), d_g, hg.size() * 4, cudaMemcpyDeviceToHost));
                ++checks;
                if (std::memcmp(hr.data(), hg.data(), hr.size() * 4) != 0) {
                    std::fprintf(stderr, "[FAIL] dense_i8_tc_q8_multi_mmvq 0-ULP %s/%s T=%d\n", sh.tag, p, T);
                    ++failures;
                }
            };
            cmp("y0", dr0, dg0, sh.n0);
            cmp("y1", dr1, dg1, sh.n1);
            if (sh.n2) cmp("y2", dr2, dg2, sh.n2);
        }
        CUDA_CHECK(cudaFree(dw0)); CUDA_CHECK(cudaFree(dw1)); if (dw2) CUDA_CHECK(cudaFree(dw2));
        CUDA_CHECK(cudaFree(dr0)); CUDA_CHECK(cudaFree(dr1)); if (dr2) CUDA_CHECK(cudaFree(dr2));
        CUDA_CHECK(cudaFree(dg0)); CUDA_CHECK(cudaFree(dg1)); if (dg2) CUDA_CHECK(cudaFree(dg2));
    }

    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dxq));
    if (failures == 0) {
        std::printf("[PASS] dense_i8_tc_q8_multi_mmvq T={8,9,12,15,16} (%d/%d 0-ULP + CUDA-graph checks)\n", checks, checks);
    }
    return failures;
}

int test_qsa_carveout_capture(cudaStream_t s) {
    constexpr int64_t NH = strata::core::kCompiledGeometry.n_head;
    constexpr int64_t NKV = strata::core::kCompiledGeometry.n_head_kv;
    constexpr int64_t HD = strata::core::kCompiledGeometry.head_dim;
    constexpr int64_t PAGE = 16;
    constexpr int64_t NPAGES = 16;
    constexpr int64_t CELLS = NPAGES * PAGE;
    constexpr int64_t CAP = 128;
    constexpr int NQ = 2;
    const QsaShapes sh{NH, NKV, HD, PAGE};
    const std::size_t q4_row_bytes = (std::size_t) (HD / 32) * 18u;
    const std::size_t pool_bytes = (std::size_t) (NPAGES * NKV * PAGE) * q4_row_bytes;

    std::mt19937 rng(987654u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> hq((std::size_t) NQ * NH * HD);
    for (float& v : hq) v = nd(rng);
    std::vector<uint8_t> hk(pool_bytes), hv(pool_bytes);
    for (std::size_t r = 0; r < (std::size_t) (NPAGES * NKV * PAGE); ++r) {
        for (std::size_t b = 0; b < (std::size_t) (HD / 32); ++b) {
            uint16_t d = rand_f16(rng, false, 0.004f, 0.02f);
            std::memcpy(hk.data() + r * q4_row_bytes + b * 18u, &d, 2);
            std::memcpy(hv.data() + r * q4_row_bytes + b * 18u, &d, 2);
            for (int j = 2; j < 18; ++j) {
                hk[r * q4_row_bytes + b * 18u + j] = (uint8_t) (rng() & 0xFFu);
                hv[r * q4_row_bytes + b * 18u + j] = (uint8_t) (rng() & 0xFFu);
            }
        }
    }
    std::vector<int32_t> hpt(NPAGES);
    for (int i = 0; i < NPAGES; ++i) hpt[i] = i;
    std::vector<int32_t> hids((std::size_t) NQ * CAP);
    for (int r = 0; r < NQ; ++r)
        for (int j = 0; j < CAP; ++j) hids[(std::size_t) r * CAP + j] = (j * 2 + r) % (int) CELLS;
    std::vector<int32_t> hsteps((std::size_t) NQ * kStepCount, 0);
    for (int r = 0; r < NQ; ++r) {
        hsteps[(std::size_t) r * kStepCount + kStepWidth] = (int) CAP;
        hsteps[(std::size_t) r * kStepCount + kStepPos] = (int) CELLS - 1;
    }

    float *dq = nullptr, *dscr = nullptr, *dref = nullptr, *dgot = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    int32_t *dpt = nullptr, *dids = nullptr, *dsteps = nullptr, *dsh_n = nullptr;
    const std::size_t scr_f = (std::size_t) qsa_decode_attn_scratch_floats(CAP + 16, sh);
    CUDA_CHECK(cudaMalloc(&dq, hq.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, pool_bytes));
    CUDA_CHECK(cudaMalloc(&dv, pool_bytes));
    CUDA_CHECK(cudaMalloc(&dpt, hpt.size() * 4));
    CUDA_CHECK(cudaMalloc(&dids, hids.size() * 4));
    CUDA_CHECK(cudaMalloc(&dsteps, hsteps.size() * 4));
    CUDA_CHECK(cudaMalloc(&dsh_n, 4));
    CUDA_CHECK(cudaMalloc(&dscr, (std::size_t) NQ * scr_f * 4));
    CUDA_CHECK(cudaMalloc(&dref, hq.size() * 4));
    CUDA_CHECK(cudaMalloc(&dgot, hq.size() * 4));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), pool_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, hv.data(), pool_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsteps, hsteps.data(), hsteps.size() * 4, cudaMemcpyHostToDevice));
    const int32_t shared_n = (int32_t) CAP;
    CUDA_CHECK(cudaMemcpy(dsh_n, &shared_n, 4, cudaMemcpyHostToDevice));

    QsaAttnPools pools{};
    pools.k_q4 = dk;
    pools.v_q4 = dv;
    pools.page_table = dpt;
    QsaAttnPoolsRows rows{};
    rows.n = NQ;
    for (int r = 0; r < NQ; ++r) rows.p[r] = pools;

    set_env_val("STRATA_QSA_ATTN_FAST", "2");
    set_env_val("STRATA_QSA_SMEM_CARVEOUT", "1");

    // Reference: COALESCE=0 (q4_fast)
    set_env_val("STRATA_QSA_Q4_COALESCE", "0");
    CUDA_CHECK(cudaMemsetAsync(dscr, 0xff, (std::size_t) NQ * scr_f * 4, s));
    CUDA_CHECK(cudaMemsetAsync(dref, 0xff, hq.size() * 4, s));
    qsa_decode_attn_batch_rows(dq, rows, dids, dsteps, CAP, sh, dscr, dref, NQ, s, false);
    CUDA_CHECK(cudaStreamSynchronize(s));

    // Candidate: COALESCE=1 eager + inside CUDA Graph capture (verifies ScopedCaptureRelaxed carveout init + 0-ULP graph replay!)
    set_env_val("STRATA_QSA_Q4_COALESCE", "1");
    CUDA_CHECK(cudaMemsetAsync(dscr, 0xff, (std::size_t) NQ * scr_f * 4, s));
    CUDA_CHECK(cudaMemsetAsync(dgot, 0xff, hq.size() * 4, s));
    qsa_decode_attn_batch_rows(dq, rows, dids, dsteps, CAP, sh, dscr, dgot, NQ, s, false);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> heager(hq.size());
    CUDA_CHECK(cudaMemcpy(heager.data(), dgot, heager.size() * 4, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemsetAsync(dscr, 0xff, (std::size_t) NQ * scr_f * 4, s));
    CUDA_CHECK(cudaMemsetAsync(dgot, 0xff, hq.size() * 4, s));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    qsa_decode_attn_batch_rows(dq, rows, dids, dsteps, CAP, sh, dscr, dgot, NQ, s, false);
    CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(ex, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaGraphExecDestroy(ex));
    CUDA_CHECK(cudaGraphDestroy(gr));

    std::vector<float> href(hq.size()), hgot(hq.size());
    CUDA_CHECK(cudaMemcpy(href.data(), dref, href.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dgot, hgot.size() * 4, cudaMemcpyDeviceToHost));
    int failures = 0;
    if (std::memcmp(heager.data(), hgot.data(), hgot.size() * 4) != 0) {
        std::fprintf(stderr, "[FAIL] qsa_decode_attn_batch_rows coalesce+carveout graph replay 0-ULP mismatch\n");
        ++failures;
    }
    {
        float max_diff = 0.0f;
        int nonfinite = 0;
        for (std::size_t i = 0; i < hgot.size(); ++i) {
            if (!std::isfinite(hgot[i]) || !std::isfinite(href[i])) { ++nonfinite; continue; }
            max_diff = std::max(max_diff, std::fabs(hgot[i] - href[i]));
        }
        if (nonfinite > 0 || max_diff > 1e-4f) {
            std::fprintf(stderr, "[FAIL] qsa_decode_attn_batch_rows coalesce vs q4_fast nonfinite=%d max_diff=%.3e\n",
                         nonfinite, max_diff);
            ++failures;
        }
    }

    // Verify verify_shared inside CUDA Graph capture (triggers qsa_verify_shared_carveout_once under capture!)
    CUDA_CHECK(cudaMemsetAsync(dscr, 0xff, (std::size_t) NQ * scr_f * 4, s));
    CUDA_CHECK(cudaMemsetAsync(dgot, 0xff, hq.size() * 4, s));
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    const bool vs_ok = qsa_decode_attn_verify_shared(dq, pools, dids, dsh_n, dsteps, CAP, sh, dscr, dgot, NQ, s);
    CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(ex, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaGraphExecDestroy(ex));
    CUDA_CHECK(cudaGraphDestroy(gr));
    if (!vs_ok) {
        std::fprintf(stderr, "[FAIL] qsa_decode_attn_verify_shared returned false\n");
        ++failures;
    } else {
        CUDA_CHECK(cudaMemcpy(hgot.data(), dgot, hgot.size() * 4, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        int nonfinite = 0;
        for (std::size_t i = 0; i < (std::size_t) (NH * HD); ++i) {
            if (!std::isfinite(hgot[i])) { ++nonfinite; continue; }
            max_diff = std::max(max_diff, std::fabs(hgot[i] - href[i]));
        }
        if (nonfinite > 0 || max_diff > 1e-3f) {
            std::fprintf(stderr, "[FAIL] qsa_decode_attn_verify_shared row0 nonfinite=%d max_diff=%.3e\n",
                         nonfinite, max_diff);
            ++failures;
        }
    }

    set_env_val("STRATA_QSA_Q4_COALESCE", "0");
    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv));
    CUDA_CHECK(cudaFree(dpt)); CUDA_CHECK(cudaFree(dids)); CUDA_CHECK(cudaFree(dsteps));
    CUDA_CHECK(cudaFree(dsh_n)); CUDA_CHECK(cudaFree(dscr));
    CUDA_CHECK(cudaFree(dref)); CUDA_CHECK(cudaFree(dgot));
    if (failures == 0) {
        std::printf("[PASS] qsa_decode_attn 100 KiB SMEM carveout: 0-ULP + CUDA-graph capture-safe (q4_coalesce + verify_shared)\n");
    }
    return failures;
}

}  // namespace

int main() {
    set_env_val("STRATA_DENSE_I8_TC_FUSE", "1");
    set_env_val("STRATA_DENSE_I8_TC_MIN_T", "8");
    int fails = 0;
    fails += test_nv_defaults_sm86();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("r4_qsa_sh9_sm86_parity: no CUDA GPU available (skipping GPU checks)\n");
        return fails == 0 ? 77 : 1;
    }
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    fails += test_qsa_carveout_capture(s);
    fails += test_sh9_vec128_r4(s);
    fails += test_dense_q8_multi_t8_16(s);
    CUDA_CHECK(cudaStreamDestroy(s));
    if (fails == 0) std::printf("r4_qsa_sh9_sm86_parity: ALL PASS\n");
    return fails == 0 ? 0 : 1;
}
#else
int main() {
    std::printf("r4_qsa_sh9_sm86_parity: STRATA_Q4_OPT not enabled (skipped)\n");
    return 77;
}
#endif
