// tests/cuda/decode_xray_kernels_parity.cu - Parity and odd-tail gate for opt-in decode kernels:
//   1. STRATA_GR_DOWN_LOWREG=1  (gr_down_q8_lowreg_kernel vs gr_down_q8_fast_kernel, Q8_0, 0-ULP)
//   2. STRATA_GDN_AB_SPLIT_T=1  (gdn_ab_split_t_kernel vs gdn_ab_multi_kernel / wide_kburst, 0-ULP)
//   3. STRATA_MMVQ_IL_V2_EXT=1  (native_mmvq_il_v2 n_in <= 4096 and Q4_K / Q5_K / Q6_K / IQ4_XS)
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

uint16_t float_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint16_t sane_fp16(std::mt19937& rng) {
    const uint32_t r = rng();
    // Normal fp16 in +/- [2^-10, 2^-6) so dot products stay well-scaled and finite.
    return static_cast<uint16_t>(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

struct DiffStats {
    long long bit_diffs = 0;
    long long nonfinite = 0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double max_rel = 0.0;       // max_abs / max(1.0, max_ref) (L-inf IEEE scale)
    double max_elem_rel = 0.0;  // max_i |a_i - b_i| / max(1.0, |a_i|) (matches mmvq_il_parity.cpp)
};

DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats st;
    const std::size_t n = std::min(ref.size(), got.size());
    for (std::size_t i = 0; i < n; ++i) {
        const float a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nonfinite;
            continue;
        }
        st.max_ref = std::max(st.max_ref, std::fabs(static_cast<double>(a)));
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) {
            ++st.bit_diffs;
            const double ae = std::fabs(static_cast<double>(a) - static_cast<double>(b));
            const double denom = std::max(1.0, std::fabs(static_cast<double>(a)));
            st.max_abs = std::max(st.max_abs, ae);
            st.max_elem_rel = std::max(st.max_elem_rel, ae / denom);
        }
    }
    st.max_rel = st.max_abs / std::max(1.0, st.max_ref);
    return st;
}

// -----------------------------------------------------------------------------
// 1. STRATA_GR_DOWN_LOWREG=1 (Q8_0 hyper-connection down kernel, 0-ULP parity)
// -----------------------------------------------------------------------------
int test_gr_down_lowreg(cudaStream_t s, bool sanitizer_mode) {
    constexpr int N = 2048;
    constexpr int HC = 4;
    constexpr int LR = 256;
    constexpr int D = N * HC;
    constexpr int MAX_T = 16;

    if (!fused_gr_supported(N, HC, LR)) {
        std::printf("[SKIP] test_gr_down_lowreg: compiled geometry is not (%d, %d, %d)\n", N, HC, LR);
        return 0;
    }

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> h_wn(D);
    for (auto& v : h_wn) v = 0.5f + 0.25f * nd(rng);
    std::vector<uint16_t> h_wd(static_cast<std::size_t>(LR) * D);
    std::vector<uint16_t> h_wu(static_cast<std::size_t>(D) * LR);
    std::vector<uint16_t> h_wi(static_cast<std::size_t>(HC) * D);
    for (auto& v : h_wd) v = float_to_bf16(nd(rng) * 0.2f);
    for (auto& v : h_wu) v = float_to_bf16(nd(rng) * 0.2f);
    for (auto& v : h_wi) v = float_to_bf16(nd(rng) * 0.2f);

    std::vector<float> h_R(static_cast<std::size_t>(MAX_T) * D);
    std::vector<float> h_bo(static_cast<std::size_t>(MAX_T) * N);
    std::vector<float> h_inj(static_cast<std::size_t>(MAX_T) * HC);
    for (auto& v : h_R) v = nd(rng);
    for (auto& v : h_bo) v = nd(rng) * 0.5f;
    for (auto& v : h_inj) v = nd(rng);

    float *d_wn = nullptr, *d_R = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    float *d_xn = nullptr, *d_lo = nullptr, *d_rs = nullptr, *d_io = nullptr, *d_mix = nullptr;
    uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr;
    uint8_t *d_q8d = nullptr, *d_q8u = nullptr, *d_q8i = nullptr;

    const int64_t nblk_d = static_cast<int64_t>(LR) * (D / 32);
    const int64_t nblk_u = static_cast<int64_t>(D) * (LR / 32);
    const int64_t nblk_i = static_cast<int64_t>(HC) * (D / 32);

    CUDA_CHECK(cudaMalloc(&d_wn, h_wn.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wi, h_wi.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q8d, static_cast<std::size_t>(nblk_d) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8u, static_cast<std::size_t>(nblk_u) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8i, static_cast<std::size_t>(nblk_i) * 34));
    CUDA_CHECK(cudaMalloc(&d_R, h_R.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bo, h_bo.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xn, static_cast<std::size_t>(MAX_T) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_lo, static_cast<std::size_t>(MAX_T) * LR * 4));
    CUDA_CHECK(cudaMalloc(&d_rs, static_cast<std::size_t>(MAX_T) * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_io, static_cast<std::size_t>(MAX_T) * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_mix, static_cast<std::size_t>(MAX_T) * N * 4));

    CUDA_CHECK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));

    fused_gr_quantize_q8_0(d_wd, d_q8d, nblk_d, s);
    fused_gr_quantize_q8_0(d_wu, d_q8u, nblk_u, s);
    fused_gr_quantize_q8_0(d_wi, d_q8i, nblk_i, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    const std::vector<int> ts = sanitizer_mode
        ? std::vector<int>{1, 2, 4, 7, 8, 16}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 16};

    int failures = 0;
    int checks = 0;

    for (int inj_mode = 0; inj_mode < 2; ++inj_mode) {
        // inj_mode 0: BF16 w_inject (default serving), inj_mode 1: Q8_0 q8_inject
        for (int apply_mode = 0; apply_mode < 3; ++apply_mode) {
            if (sanitizer_mode && inj_mode == 1 && apply_mode != 2) continue;
            // apply_mode 0: all false, 1: all true, 2: alternating per token
            for (int T : ts) {
                std::vector<FusedGrArgs> args(T);
                for (int t = 0; t < T; ++t) {
                    args[t].R = d_R + static_cast<std::size_t>(t) * D;
                    args[t].R_out = d_R + static_cast<std::size_t>(t) * D;
                    args[t].apply = (apply_mode == 1) || (apply_mode == 2 && (t & 1) == 1);
                    args[t].bo_prev = d_bo + static_cast<std::size_t>(t) * N;
                    args[t].inj_prev = d_inj + static_cast<std::size_t>(t) * HC;
                    args[t].w_norm = d_wn;
                    args[t].w_down = d_wd;
                    args[t].w_up = d_wu;
                    args[t].w_inject = (inj_mode == 0) ? d_wi : nullptr;
                    args[t].q8_down = d_q8d;
                    args[t].q8_up = d_q8u;
                    args[t].q8_inject = (inj_mode == 1) ? d_q8i : nullptr;
                    args[t].eps = 1e-6f;
                    args[t].lo = d_lo + static_cast<std::size_t>(t) * LR;
                    args[t].rs = d_rs + static_cast<std::size_t>(t) * HC;
                    args[t].inject_out = d_io + static_cast<std::size_t>(t) * HC;
                    args[t].mixed = d_mix + static_cast<std::size_t>(t) * N;
                }

                const std::size_t out_n = static_cast<std::size_t>(T) * (N + HC + D);
                std::vector<float> out[2];
                for (int arm = 0; arm < 2; ++arm) {
                    set_env_val("STRATA_GR_DOWN_LOWREG", arm == 0 ? "0" : "1");
                    CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), static_cast<std::size_t>(T) * D * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemsetAsync(d_mix, 0xff, static_cast<std::size_t>(T) * N * 4, s));
                    CUDA_CHECK(cudaMemsetAsync(d_io, 0xff, static_cast<std::size_t>(T) * HC * 4, s));
                    for (int t0 = 0; t0 < T; t0 += kFusedGrWideT) {
                        const int nt = std::min(kFusedGrWideT, T - t0);
                        fused_gr_read_multi(args.data() + t0, nt, d_xn, s);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    out[arm].resize(out_n);
                    CUDA_CHECK(cudaMemcpy(out[arm].data(), d_mix, static_cast<std::size_t>(T) * N * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out[arm].data() + static_cast<std::size_t>(T) * N, d_io,
                                          static_cast<std::size_t>(T) * HC * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out[arm].data() + static_cast<std::size_t>(T) * (N + HC), d_R,
                                          static_cast<std::size_t>(T) * D * 4, cudaMemcpyDeviceToHost));
                }
                set_env_val("STRATA_GR_DOWN_LOWREG", "0");

                const DiffStats st = compare_f32(out[0], out[1]);
                ++checks;
                if (st.nonfinite != 0 || st.bit_diffs != 0) {
                    std::fprintf(stderr,
                                 "[FAIL] gr_down_lowreg T=%d inj=%s apply=%d: bit_diffs=%lld nonfinite=%lld max_abs=%.3e max_rel=%.3e\n",
                                 T, inj_mode ? "q8" : "bf16", apply_mode, st.bit_diffs, st.nonfinite, st.max_abs, st.max_rel);
                    ++failures;
                }
            }
        }
    }

    CUDA_CHECK(cudaFree(d_wn)); CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wi));
    CUDA_CHECK(cudaFree(d_q8d)); CUDA_CHECK(cudaFree(d_q8u)); CUDA_CHECK(cudaFree(d_q8i));
    CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_bo)); CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_rs));
    CUDA_CHECK(cudaFree(d_io)); CUDA_CHECK(cudaFree(d_mix));

    if (failures == 0) {
        std::printf("[PASS] STRATA_GR_DOWN_LOWREG=1: %d/%d cases bit-exact 0-ULP (memcmp==0, Q8_0 down/up, BF16+Q8 inject, T=1..16)\n",
                    checks, checks);
    }
    return failures;
}

// -----------------------------------------------------------------------------
// 2. STRATA_GDN_AB_SPLIT_T=1 (token-split GDN alpha/beta, 0-ULP parity)
// -----------------------------------------------------------------------------
int test_gdn_ab_split_t(cudaStream_t s, bool sanitizer_mode) {
    struct Shape { int n_embd; int h_v; const char* tag; };
    const std::vector<Shape> shapes = sanitizer_mode
        ? std::vector<Shape>{
              {2048, 32, "q4_lite"},
              {1032, 17, "odd_tail"},
          }
        : std::vector<Shape>{
              {2048, 32, "q4_lite"},
              {2560, 32, "flash_next"},
              {2048, 31, "odd_hv"},
              {1032, 17, "odd_embd_and_hv"},
          };
    const std::vector<int> ts = sanitizer_mode
        ? std::vector<int>{1, 2, 4, 7, 8, 16}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16};

    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    int failures = 0;
    int checks = 0;

    for (const Shape& sh : shapes) {
        const int max_t = 16;
        std::vector<float> h_x(static_cast<std::size_t>(max_t) * sh.n_embd);
        std::vector<uint16_t> h_wa(static_cast<std::size_t>(sh.h_v) * sh.n_embd);
        std::vector<uint16_t> h_wb(static_cast<std::size_t>(sh.h_v) * sh.n_embd);
        std::vector<float> h_dt(sh.h_v), h_sa(sh.h_v);
        for (auto& v : h_x) v = nd(rng);
        for (auto& v : h_wa) v = float_to_bf16(nd(rng) * 0.15f);
        for (auto& v : h_wb) v = float_to_bf16(nd(rng) * 0.15f);
        for (auto& v : h_dt) v = nd(rng);
        for (auto& v : h_sa) v = -std::fabs(nd(rng)) - 0.1f;

        float *d_x = nullptr, *d_dt = nullptr, *d_sa = nullptr, *d_g = nullptr, *d_b = nullptr;
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_wa, h_wa.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_wb, h_wb.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sa, h_sa.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_g, static_cast<std::size_t>(max_t) * sh.h_v * 4));
        CUDA_CHECK(cudaMalloc(&d_b, static_cast<std::size_t>(max_t) * sh.h_v * 4));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sa, h_sa.data(), h_sa.size() * 4, cudaMemcpyHostToDevice));

        for (int T : ts) {
            const std::size_t n_out = static_cast<std::size_t>(T) * sh.h_v;
            std::vector<float> gate[2], beta[2];
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_GDN_AB_SPLIT_T", arm == 0 ? "0" : "1");
                CUDA_CHECK(cudaMemsetAsync(d_g, 0xff, n_out * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_b, 0xff, n_out * 4, s));
                for (int t0 = 0; t0 < T; t0 += kVerifyMaxT) {
                    const int nt = std::min(kVerifyMaxT, T - t0);
                    gdn_ab_multi(d_x + static_cast<std::size_t>(t0) * sh.n_embd, d_wa, d_wb, d_dt, d_sa,
                                 d_g + static_cast<std::size_t>(t0) * sh.h_v,
                                 d_b + static_cast<std::size_t>(t0) * sh.h_v, sh.n_embd, sh.h_v, nt, s);
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                gate[arm].resize(n_out);
                beta[arm].resize(n_out);
                CUDA_CHECK(cudaMemcpy(gate[arm].data(), d_g, n_out * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(beta[arm].data(), d_b, n_out * 4, cudaMemcpyDeviceToHost));
            }
            set_env_val("STRATA_GDN_AB_SPLIT_T", "0");

            const DiffStats sg = compare_f32(gate[0], gate[1]);
            const DiffStats sb = compare_f32(beta[0], beta[1]);
            ++checks;
            if (sg.nonfinite != 0 || sg.bit_diffs != 0 || sb.nonfinite != 0 || sb.bit_diffs != 0) {
                std::fprintf(stderr,
                             "[FAIL] gdn_ab_split_t %s (%dx%d) T=%d: gate_bits=%lld (nf=%lld) beta_bits=%lld (nf=%lld)\n",
                             sh.tag, sh.n_embd, sh.h_v, T, sg.bit_diffs, sg.nonfinite, sb.bit_diffs, sb.nonfinite);
                ++failures;
            }
        }

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wa)); CUDA_CHECK(cudaFree(d_wb));
        CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_sa));
        CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_b));
    }

    if (failures == 0) {
        std::printf("[PASS] STRATA_GDN_AB_SPLIT_T=1: %d/%d cases bit-exact 0-ULP (memcmp==0, T=1..16, canonical + odd tails)\n",
                    checks, checks);
    }
    return failures;
}

// -----------------------------------------------------------------------------
// 3. STRATA_MMVQ_IL_V2_EXT=1 (n_in <= 4096 + Q4_K / Q5_K / Q6_K / IQ4_XS)
// -----------------------------------------------------------------------------
int test_mmvq_il_v2_ext(cudaStream_t s, bool sanitizer_mode) {
    struct Case {
        const char* name;
        int type;
        int n_in;
        int n_out;
        int block_bytes;
        int scale_at[2];
    };
    const std::vector<Case> cases = sanitizer_mode
        ? std::vector<Case>{
              {"Q4_K 2048x2048",     12, 2048, 2048, 144, {0, 2}},
              {"Q4_K 4096x2048",     12, 4096, 2048, 144, {0, 2}},
              {"Q4_K 3840x2051 odd", 12, 3840, 2051, 144, {0, 2}},
              {"Q5_K 4096x2051 odd", 13, 4096, 2051, 176, {0, 2}},
              {"Q6_K 4096x2051 odd", 14, 4096, 2051, 210, {208, -1}},
              {"IQ4_XS 4096x2051",   23, 4096, 2051, 136, {0, -1}},
          }
        : std::vector<Case>{
              {"Q4_K 2048x2048",     12, 2048, 2048, 144, {0, 2}},
              {"Q4_K 4096x2048",     12, 4096, 2048, 144, {0, 2}},
              {"Q4_K 3840x2051 odd", 12, 3840, 2051, 144, {0, 2}},
              {"Q4_K 768x515 odd",   12,  768,  515, 144, {0, 2}},
              {"Q5_K 2048x2048",     13, 2048, 2048, 176, {0, 2}},
              {"Q5_K 4096x2048",     13, 4096, 2048, 176, {0, 2}},
              {"Q5_K 4096x2051 odd", 13, 4096, 2051, 176, {0, 2}},
              {"Q6_K 2048x2048",     14, 2048, 2048, 210, {208, -1}},
              {"Q6_K 4096x2048",     14, 4096, 2048, 210, {208, -1}},
              {"Q6_K 4096x2051 odd", 14, 4096, 2051, 210, {208, -1}},
              {"IQ4_XS 2048x2048",   23, 2048, 2048, 136, {0, -1}},
              {"IQ4_XS 4096x2048",   23, 4096, 2048, 136, {0, -1}},
              {"IQ4_XS 2304x2051",   23, 2304, 2051, 136, {0, -1}},
          };

    const std::vector<int> ts = sanitizer_mode
        ? std::vector<int>{1, 2, 4, 8, 16}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 16};
    const std::vector<int> rs = sanitizer_mode ? std::vector<int>{1, 2} : std::vector<int>{0, 1, 2, 4};
    const std::vector<int> pfs = sanitizer_mode ? std::vector<int>{0, 4} : std::vector<int>{0, 4, 6};

    int failures = 0;
    int checks = 0;
    double worst_rel = 0.0;
    double worst_abs = 0.0;

    set_env_val("STRATA_MMVQ_IL_V2_EXT", "1");
    native_mmvq_il_v2_mode(1);

    for (const Case& c : cases) {
        const std::size_t wbytes = native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
        const std::size_t n_blocks = static_cast<std::size_t>(c.n_out) * static_cast<std::size_t>(c.n_in / 256);
        if (n_blocks * static_cast<std::size_t>(c.block_bytes) != wbytes) {
            std::fprintf(stderr, "[FAIL] %s: weight byte mismatch (%zu vs %zu)\n", c.name,
                         n_blocks * static_cast<std::size_t>(c.block_bytes), wbytes);
            ++failures;
            continue;
        }
        std::mt19937 rng(7700u + static_cast<unsigned>(c.type) * 97u + static_cast<unsigned>(c.n_in) + static_cast<unsigned>(c.n_out));
        std::vector<uint8_t> hw(wbytes);
        for (auto& b : hw) b = static_cast<uint8_t>(rng() & 0xffu);
        for (std::size_t k = 0; k < n_blocks; ++k) {
            for (int at : c.scale_at) {
                if (at >= 0) {
                    const uint16_t h = sane_fp16(rng);
                    std::memcpy(&hw[k * static_cast<std::size_t>(c.block_bytes) + static_cast<std::size_t>(at)], &h, 2);
                }
            }
        }
        void* dw = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, wbytes));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));

        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int T : ts) {
            // T=16 executes as two 8-column slices (matching decode batch slicing for ncols <= 8).
            const int slice_max = (T > 8) ? 8 : T;
            std::vector<float> hx(static_cast<std::size_t>(T) * c.n_in);
            for (auto& v : hx) v = nd(rng);

            float *dx = nullptr, *yref = nullptr, *yv2 = nullptr;
            void *xq = nullptr, *xil = nullptr;
            const std::size_t ybytes = static_cast<std::size_t>(T) * c.n_out * 4;
            CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4));
            CUDA_CHECK(cudaMalloc(&xq, native_q8_1_bytes(c.n_in, slice_max)));
            CUDA_CHECK(cudaMalloc(&xil, native_q8_1_il_bytes(c.n_in, slice_max)));
            CUDA_CHECK(cudaMalloc(&yref, ybytes));
            CUDA_CHECK(cudaMalloc(&yv2, ybytes));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            // Compute baseline reference using native_mmvq slice-by-slice.
            for (int t0 = 0; t0 < T; t0 += slice_max) {
                const int nt = std::min(slice_max, T - t0);
                quantize_q8_1_rows(dx + static_cast<std::size_t>(t0) * c.n_in, nt, c.n_in, xq, s);
                native_mmvq(c.type, dw, xq, yref + static_cast<std::size_t>(t0) * c.n_out, c.n_in, c.n_out, nt, s);
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> href(static_cast<std::size_t>(T) * c.n_out);
            std::vector<float> hv2(href.size());
            CUDA_CHECK(cudaMemcpy(href.data(), yref, ybytes, cudaMemcpyDeviceToHost));

            // When nm <= NV=2 (IQ4_XS with n_in<=2048; Q4_K/Q5_K with n_in<=1024; Q6_K with n_in<=512),
            // NV=2 pairwise reduction performs the exact same additions as NV=1 -> must be 0-ULP bit-exact!
            const int sub = (c.type == 23) ? 4 : (c.type == 14 ? 1 : 2);
            const int bpr = c.n_in / 256;
            const int nm = (bpr + sub - 1) / sub;
            const bool exact_zero_ulp = (nm <= 2);
            std::vector<float> hv2_canonical;
            bool have_canonical = false;

            for (int r : rs) {
                if (T > 4 && r == 4) continue;
                native_mmvq_il_tune(r);
                native_mmvq_il_v2_tune(r);
                for (int pf : pfs) {
                    if (r == 0 && pf != 0) continue;
                    native_mmvq_il_pf(pf);
                    native_mmvq_il_v2_pf(pf);
                    CUDA_CHECK(cudaMemsetAsync(yv2, 0xff, ybytes, s));
                    for (int t0 = 0; t0 < T; t0 += slice_max) {
                        const int nt = std::min(slice_max, T - t0);
                        quantize_q8_1_rows(dx + static_cast<std::size_t>(t0) * c.n_in, nt, c.n_in, xq, s);
                        if (nt >= 2) native_q8_1_interleave(xq, xil, c.n_in, nt, s);
                        native_mmvq_il_v2_dispatch(c.type, dw, xq, xil,
                                                   yv2 + static_cast<std::size_t>(t0) * c.n_out,
                                                   c.n_in, c.n_out, nt, s);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    CUDA_CHECK(cudaMemcpy(hv2.data(), yv2, ybytes, cudaMemcpyDeviceToHost));

                    const DiffStats st = compare_f32(href, hv2);
                    worst_rel = std::max(worst_rel, st.max_rel);
                    worst_abs = std::max(worst_abs, st.max_abs);
                    ++checks;

                    // Verify every explicit v2 variant (r=1,2,4; pf=0,4,6) is 0-ULP bit-identical to each other.
                    long long self_bits = 0;
                    if (r != 0) {
                        if (!have_canonical) {
                            hv2_canonical = hv2;
                            have_canonical = true;
                        } else {
                            self_bits = compare_f32(hv2_canonical, hv2).bit_diffs;
                        }
                    }

                    const bool fail_exact = exact_zero_ulp && (st.bit_diffs != 0);
                    const bool fail_ieee = (st.max_rel >= 1e-6) || (st.max_elem_rel >= 1e-3);
                    if (st.nonfinite != 0 || fail_exact || fail_ieee || self_bits != 0) {
                        std::fprintf(stderr,
                                     "[FAIL] mmvq_il_v2_ext %s T=%d r=%d pf=%d: bit_diffs=%lld self_bits=%lld nonfinite=%lld max_abs=%.3e max_rel=%.3e elem_rel=%.3e\n",
                                     c.name, T, r, pf, st.bit_diffs, self_bits, st.nonfinite, st.max_abs, st.max_rel, st.max_elem_rel);
                        ++failures;
                    }
                }
            }

            CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(xq)); CUDA_CHECK(cudaFree(xil));
            CUDA_CHECK(cudaFree(yref)); CUDA_CHECK(cudaFree(yv2));
        }

        CUDA_CHECK(cudaFree(dw));
    }

    native_mmvq_il_tune(0);
    native_mmvq_il_v2_tune(0);
    native_mmvq_il_pf(-1);
    native_mmvq_il_v2_pf(-1);
    native_mmvq_il_v2_mode(-1);
    set_env_val("STRATA_MMVQ_IL_V2_EXT", "0");

    if (failures == 0) {
        std::printf("[PASS] STRATA_MMVQ_IL_V2_EXT=1: %d/%d cases exact IEEE parity (max_rel=%.3e < 1e-6, max_abs=%.3e, Q4_K/Q5_K/Q6_K/IQ4_XS, n_in=768..4096, odd tails)\n",
                    checks, checks, worst_rel, worst_abs);
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0 || std::strcmp(argv[i], "--quick") == 0) {
            sanitizer_mode = true;
        }
    }
    if (const char* v = std::getenv("STRATA_PARITY_SANITIZER"); v && v[0] == '1') {
        sanitizer_mode = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[SKIP] decode_xray_kernels_parity: no CUDA device visible\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== decode_xray_kernels_parity on %s (sm_%d%d, mode=%s) ===\n",
                prop.name, prop.major, prop.minor, sanitizer_mode ? "sanitizer" : "full");

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    int failures = 0;
    failures += test_gr_down_lowreg(s, sanitizer_mode);
    failures += test_gdn_ab_split_t(s, sanitizer_mode);
    failures += test_mmvq_il_v2_ext(s, sanitizer_mode);

    CUDA_CHECK(cudaStreamDestroy(s));
    if (failures != 0) {
        std::fprintf(stderr, "=== decode_xray_kernels_parity FAILED (%d failures) ===\n", failures);
        return 1;
    }
    std::printf("=== decode_xray_kernels_parity ALL PASS ===\n");
    return 0;
}
