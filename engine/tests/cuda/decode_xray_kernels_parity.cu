// tests/cuda/decode_xray_kernels_parity.cu - Parity and odd-tail gate for opt-in decode kernels:
//   1. STRATA_GR_DOWN_LOWREG=1  (gr_down_q8_lowreg_kernel T=1..8 & gr_down_q8_lowreg_wide_kernel T=9..16 vs baseline, 0-ULP)
//   2. STRATA_GDN_AB_SPLIT_T=1  (gdn_ab_split_t_kernel vs gdn_ab_multi_kernel / wide_kburst, 0-ULP)
//   3. STRATA_MMVQ_IL_V2_EXT=1  (native_mmvq_il_v2 n_in <= 4096 and Q4_K / Q5_K / Q6_K / IQ4_XS)
//   4. STRATA_QSA_Q4_COALESCE=1 (cp.async.cg Q4_0 K/V decode attention across batch_rows/batch/step/slots, 0-ULP)
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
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
    uint8_t *d_q8d = nullptr, *d_q8u = nullptr, *d_q8i = nullptr, *d_q8_mix = nullptr;
    unsigned* d_q8_cnt = nullptr;

    const int64_t nblk_d = static_cast<int64_t>(LR) * (D / 32);
    const int64_t nblk_u = static_cast<int64_t>(D) * (LR / 32);
    const int64_t nblk_i = static_cast<int64_t>(HC) * (D / 32);
    constexpr std::size_t kQ8RowBytes = static_cast<std::size_t>(N / 32) * 36u;

    CUDA_CHECK(cudaMalloc(&d_wn, h_wn.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wi, h_wi.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q8d, static_cast<std::size_t>(nblk_d) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8u, static_cast<std::size_t>(nblk_u) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8i, static_cast<std::size_t>(nblk_i) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8_mix, static_cast<std::size_t>(MAX_T) * kQ8RowBytes));
    CUDA_CHECK(cudaMalloc(&d_q8_cnt, static_cast<std::size_t>(N / 32) * sizeof(unsigned)));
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
        ? std::vector<int>{1, 2, 4, 7, 8, 9, 16}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16};

    int failures = 0;
    int checks = 0;

    for (int inj_mode = 0; inj_mode < 2; ++inj_mode) {
        // inj_mode 0: BF16 w_inject (default serving), inj_mode 1: Q8_0 q8_inject
        for (int apply_mode = 0; apply_mode < 3; ++apply_mode) {
            if (sanitizer_mode && inj_mode == 1 && apply_mode != 2) continue;
            // apply_mode 0: all false, 1: all true, 2: alternating per token
            for (int T : ts) {
                // For T > 8, test both contiguous args (where apply_mode=2 forces lowreg_wide) and
                // permuted-order non-contiguous args (which ALWAYS bypass fused_gr_q8_wide so
                // gr_down_q8_lowreg_wide_kernel is verified across all apply_mode=0,1,2 and RPW=1,2).
                const int n_layouts = (T > kFusedGrMaxT) ? 2 : 1;
                for (int layout = 0; layout < n_layouts; ++layout) {
                    if (sanitizer_mode && layout == 0 && T > kFusedGrMaxT && apply_mode != 2) continue;
                    std::vector<FusedGrArgs> args(T);
                    for (int t = 0; t < T; ++t) {
                        const int src_t = (layout == 1) ? ((t + 1) % T) : t;
                        args[t].R = d_R + static_cast<std::size_t>(src_t) * D;
                        args[t].R_out = d_R + static_cast<std::size_t>(src_t) * D;
                        args[t].apply = (apply_mode == 1) || (apply_mode == 2 && (t & 1) == 1);
                        args[t].bo_prev = d_bo + static_cast<std::size_t>(src_t) * N;
                        args[t].inj_prev = d_inj + static_cast<std::size_t>(src_t) * HC;
                        args[t].w_norm = d_wn;
                        args[t].w_down = d_wd;
                        args[t].w_up = d_wu;
                        args[t].w_inject = (inj_mode == 0) ? d_wi : nullptr;
                        args[t].q8_down = d_q8d;
                        args[t].q8_up = d_q8u;
                        args[t].q8_inject = (inj_mode == 1) ? d_q8i : nullptr;
                        args[t].eps = 1e-6f;
                        args[t].lo = d_lo + static_cast<std::size_t>(src_t) * LR;
                        args[t].rs = d_rs + static_cast<std::size_t>(src_t) * HC;
                        args[t].inject_out = d_io + static_cast<std::size_t>(src_t) * HC;
                        args[t].mixed = d_mix + static_cast<std::size_t>(src_t) * N;
                    }

                    const std::size_t out_n = static_cast<std::size_t>(T) * (N + HC + D);
                    std::vector<float> out_ref;
                    for (int arm = 0; arm < 2; ++arm) {
                        set_env_val("STRATA_GR_DOWN_LOWREG", arm == 0 ? "0" : ((T == 9 && layout == 1) ? "9" : "1"));
                        CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), static_cast<std::size_t>(T) * D * 4, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemsetAsync(d_mix, 0xff, static_cast<std::size_t>(T) * N * 4, s));
                        CUDA_CHECK(cudaMemsetAsync(d_io, 0xff, static_cast<std::size_t>(T) * HC * 4, s));
                        for (int t0 = 0; t0 < T; t0 += kFusedGrWideT) {
                            const int nt = std::min(kFusedGrWideT, T - t0);
                            fused_gr_read_multi(args.data() + t0, nt, d_xn, s);
                        }
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::vector<float> cur(out_n);
                        CUDA_CHECK(cudaMemcpy(cur.data(), d_mix, static_cast<std::size_t>(T) * N * 4, cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(cur.data() + static_cast<std::size_t>(T) * N, d_io,
                                              static_cast<std::size_t>(T) * HC * 4, cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(cur.data() + static_cast<std::size_t>(T) * (N + HC), d_R,
                                              static_cast<std::size_t>(T) * D * 4, cudaMemcpyDeviceToHost));
                        if (arm == 0) {
                            out_ref = std::move(cur);
                        } else {
                            const DiffStats st = compare_f32(out_ref, cur);
                            ++checks;
                            if (st.nonfinite != 0 || st.bit_diffs != 0) {
                                std::fprintf(stderr,
                                             "[FAIL] gr_down_lowreg T=%d inj=%s apply=%d layout=%d: bit_diffs=%lld nonfinite=%lld max_abs=%.3e max_rel=%.3e\n",
                                             T, inj_mode ? "q8" : "bf16", apply_mode, layout,
                                             st.bit_diffs, st.nonfinite, st.max_abs, st.max_rel);
                                ++failures;
                            }
                        }
                    }
                    set_env_val("STRATA_GR_DOWN_LOWREG", "0");
                }
            }
        }
    }

    // Targeted T=9..16 regression gate for P0-1 (disjoint ssg0/ssg1 under gr_mid_q8_tc_q4_fast_kernel via
    // STRATA_HC_Q8_UP_FAST=2) and P1-1 (fused q8_mixed with q8_cnt!=nullptr and q8_cnt==nullptr under
    // STRATA_GR_UP_3CTA=1 + STRATA_QFUSE_HC_LOCAL=1). Note: STRATA_AMPERE_SM86_STAGE is static-const on sm_86
    // and is also exercised automatically when invoked with STRATA_AMPERE_SM86_STAGE=4 on Ampere.
    struct WideUpMode {
        const char* tag;
        const char* up_fast;
        const char* up_3cta;
        bool with_q8_cnt;
        bool expect_q8;
    };
    const std::vector<WideUpMode> wide_up_modes = {
        {"up_tc+q8_cnt",             "0", "0", true,  true},
        {"up_fast2(mid)+q8_cnt",     "2", "0", true,  true},
        {"up_3cta+q8_cnt",           "0", "1", true,  true},
        {"up_3cta+null_cnt_safe_off","0", "1", false, false},
        {"up_tc+null_cnt_safe_off",  "0", "0", false, false},
    };
    const std::vector<int> wide_ts = sanitizer_mode ? std::vector<int>{9, 16} : std::vector<int>{9, 12, 16};
    set_env_val("STRATA_QFUSE_HC_LOCAL", "1");
    for (const WideUpMode& wm : wide_up_modes) {
        set_env_val("STRATA_HC_Q8_UP_FAST", wm.up_fast);
        set_env_val("STRATA_GR_UP_3CTA", wm.up_3cta);
        for (int T : wide_ts) {
            if (T > kFusedGrWideT) continue;
            std::vector<FusedGrArgs> args(T);
            for (int t = 0; t < T; ++t) {
                const int src_t = (t + 1) % T;  // non-contiguous -> bypass fused_gr_q8_wide deterministically
                args[t].R = d_R + static_cast<std::size_t>(src_t) * D;
                args[t].R_out = d_R + static_cast<std::size_t>(src_t) * D;
                args[t].apply = ((t & 1) == 1);
                args[t].bo_prev = d_bo + static_cast<std::size_t>(src_t) * N;
                args[t].inj_prev = d_inj + static_cast<std::size_t>(src_t) * HC;
                args[t].w_norm = d_wn;
                args[t].w_down = d_wd;
                args[t].w_up = d_wu;
                args[t].w_inject = d_wi;
                args[t].q8_down = d_q8d;
                args[t].q8_up = d_q8u;
                args[t].q8_inject = nullptr;
                args[t].eps = 1e-6f;
                args[t].lo = d_lo + static_cast<std::size_t>(src_t) * LR;
                args[t].rs = d_rs + static_cast<std::size_t>(src_t) * HC;
                args[t].inject_out = d_io + static_cast<std::size_t>(src_t) * HC;
                args[t].mixed = d_mix + static_cast<std::size_t>(src_t) * N;
                args[t].q8_mixed = d_q8_mix + static_cast<std::size_t>(src_t) * kQ8RowBytes;
                args[t].q8_cnt = (t == 0 && wm.with_q8_cnt) ? d_q8_cnt : nullptr;
            }
            const std::size_t out_n = static_cast<std::size_t>(T) * (N + HC + D);
            const std::size_t q8_bytes = static_cast<std::size_t>(T) * kQ8RowBytes;
            std::vector<float> out[2];
            std::vector<uint8_t> q8_out[2];
            bool wrote_q8[2] = {false, false};
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_GR_DOWN_LOWREG", arm == 0 ? "0" : "1");
                CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), static_cast<std::size_t>(T) * D * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemsetAsync(d_mix, 0xff, static_cast<std::size_t>(T) * N * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_io, 0xff, static_cast<std::size_t>(T) * HC * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_q8_mix, 0xa5, q8_bytes, s));
                CUDA_CHECK(cudaMemsetAsync(d_q8_cnt, 0, static_cast<std::size_t>(N / 32) * sizeof(unsigned), s));
                if (arm == 0 && !wm.with_q8_cnt && !wm.expect_q8) {
                    // Baseline slice sets q32_no_cnt=true even on up_route=2 (calling gr_q8_tail_n); clear q8_mixed on ref arm
                    std::vector<FusedGrArgs> ref_args = args;
                    for (auto& a : ref_args) a.q8_mixed = nullptr;
                    wrote_q8[arm] = fused_gr_read_multi(ref_args.data(), T, d_xn, s);
                } else {
                    wrote_q8[arm] = fused_gr_read_multi(args.data(), T, d_xn, s);
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                out[arm].resize(out_n);
                q8_out[arm].resize(q8_bytes);
                CUDA_CHECK(cudaMemcpy(out[arm].data(), d_mix, static_cast<std::size_t>(T) * N * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(out[arm].data() + static_cast<std::size_t>(T) * N, d_io,
                                      static_cast<std::size_t>(T) * HC * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(out[arm].data() + static_cast<std::size_t>(T) * (N + HC), d_R,
                                      static_cast<std::size_t>(T) * D * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(q8_out[arm].data(), d_q8_mix, q8_bytes, cudaMemcpyDeviceToHost));
            }
            const DiffStats st = compare_f32(out[0], out[1]);
            long long q8_diffs = 0;
            if (wm.expect_q8) {
                for (std::size_t i = 0; i < q8_bytes; ++i) {
                    if (q8_out[0][i] != q8_out[1][i]) ++q8_diffs;
                }
            }
            ++checks;
            if (st.nonfinite != 0 || st.bit_diffs != 0 || wrote_q8[1] != wm.expect_q8 ||
                (wm.expect_q8 && (!wrote_q8[0] || q8_diffs != 0))) {
                std::fprintf(stderr,
                             "[FAIL] gr_down_lowreg wide %s T=%d: bit_diffs=%lld nonfinite=%lld q8_diffs=%lld wrote=(%d,%d) expect=%d\n",
                             wm.tag, T, st.bit_diffs, st.nonfinite, q8_diffs,
                             wrote_q8[0] ? 1 : 0, wrote_q8[1] ? 1 : 0, wm.expect_q8 ? 1 : 0);
                ++failures;
            }
        }
    }
    set_env_val("STRATA_GR_DOWN_LOWREG", "0");
    set_env_val("STRATA_HC_Q8_UP_FAST", "0");
    set_env_val("STRATA_GR_UP_3CTA", "0");

    CUDA_CHECK(cudaFree(d_wn)); CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wi));
    CUDA_CHECK(cudaFree(d_q8d)); CUDA_CHECK(cudaFree(d_q8u)); CUDA_CHECK(cudaFree(d_q8i));
    CUDA_CHECK(cudaFree(d_q8_mix)); CUDA_CHECK(cudaFree(d_q8_cnt));
    CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_bo)); CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_rs));
    CUDA_CHECK(cudaFree(d_io)); CUDA_CHECK(cudaFree(d_mix));

    if (failures == 0) {
        std::printf("[PASS] STRATA_GR_DOWN_LOWREG=1: %d/%d cases bit-exact 0-ULP (memcmp==0, Q8_0 down/up, BF16+Q8 inject, T=1..16 incl. up_fast2 mid ssg0/ssg1 + up_3cta q8_mixed)\n",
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

// -----------------------------------------------------------------------------
// 4. STRATA_QSA_Q4_COALESCE=1 (cp.async.cg Q4_0 K/V decode attention, 0-ULP)
// -----------------------------------------------------------------------------
int test_qsa_q4_coalesce(cudaStream_t s, bool sanitizer_mode) {
#ifndef STRATA_Q4_OPT
    (void) s;
    (void) sanitizer_mode;
    std::printf("[SKIP] test_qsa_q4_coalesce: requires STRATA_Q4_OPT build\n");
    return 0;
#else
    if (!strata::core::q4_opt_enabled()) {
        std::printf("[SKIP] test_qsa_q4_coalesce: STRATA_Q4_OPT disabled at runtime\n");
        return 0;
    }
    // Set STRATA_QSA_ATTN_FAST=2 before first qsa_decode_attn_* call so 1-stage merge is locked in (exact 0-ULP).
    set_env_val("STRATA_QSA_ATTN_FAST", "2");
    set_env_val("STRATA_QSA_WAVE_ALIGN", "0");

    const QsaShapes sh = qsa_real_shapes();
    const int64_t NH = sh.n_head;
    const int64_t HKV = sh.n_head_kv;
    const int64_t HD = sh.head_dim;
    const int64_t PS = sh.page_size;
    constexpr int64_t kPages = 256;
    const int64_t kCells = kPages * PS;
    const int64_t kMaxQ = kAttnRowsMax;
    const int64_t kMaxCap = 4096;

    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    struct PoolBuf {
        uint8_t* k_raw = nullptr;
        uint8_t* v_raw = nullptr;
        uint8_t* k = nullptr;
        uint8_t* v = nullptr;
        int32_t* table = nullptr;
    };
    auto make_pool = [&](std::size_t byte_shift) -> PoolBuf {
        std::vector<int32_t> tab(static_cast<std::size_t>(kPages));
        for (int64_t i = 0; i < kPages; ++i) tab[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
        std::shuffle(tab.begin(), tab.end(), rng);
        for (int64_t i = 0; i < kPages; ++i) {
            if ((rng() % 29u) == 0u) tab[static_cast<std::size_t>(i)] = -1;
        }
        tab[0] = -1;  // force an unresident page hole in page 0
        const std::size_t rows = static_cast<std::size_t>(kPages * HKV * PS);
        const std::size_t nblk = rows * static_cast<std::size_t>(HD / QK4_0);
        const std::size_t bytes = nblk * sizeof(block_q4_0);
        std::vector<uint8_t> hk(bytes + byte_shift, 0), hv(bytes + byte_shift, 0);
        for (int side = 0; side < 2; ++side) {
            auto& dst = (side == 0) ? hk : hv;
            for (std::size_t i = 0; i < nblk; ++i) {
                block_q4_0 blk{};
                blk.d = static_cast<uint16_t>((13u << 10) | (rng() & 0x3FFu));
                for (auto& q : blk.qs) q = static_cast<uint8_t>(rng() & 0xFFu);
                std::memcpy(dst.data() + byte_shift + i * sizeof(block_q4_0), &blk, sizeof(blk));
            }
        }
        PoolBuf b{};
        CUDA_CHECK(cudaMalloc(&b.table, tab.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.k_raw, hk.size()));
        CUDA_CHECK(cudaMalloc(&b.v_raw, hv.size()));
        CUDA_CHECK(cudaMemcpy(b.table, tab.data(), tab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.k_raw, hk.data(), hk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.v_raw, hv.data(), hv.size(), cudaMemcpyHostToDevice));
        b.k = b.k_raw + byte_shift;
        b.v = b.v_raw + byte_shift;
        return b;
    };
    auto free_pool = [&](PoolBuf& b) {
        CUDA_CHECK(cudaFree(b.table));
        CUDA_CHECK(cudaFree(b.k_raw));
        CUDA_CHECK(cudaFree(b.v_raw));
    };

    const std::size_t scr_floats = static_cast<std::size_t>(qsa_decode_attn_scratch_floats(kMaxCap, sh));
    float *d_q = nullptr, *d_scratch = nullptr, *d_ref = nullptr, *d_got = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<std::size_t>(kMaxQ * NH * HD) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(kMaxQ * kMaxCap) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_steps, static_cast<std::size_t>(kMaxQ * kStepCount) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scr_floats * static_cast<std::size_t>(kMaxQ) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<std::size_t>(kMaxQ * NH * HD) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got, static_cast<std::size_t>(kMaxQ * NH * HD) * sizeof(float)));

    int failures = 0;
    int checks = 0;

    const std::vector<std::size_t> shifts = sanitizer_mode ? std::vector<std::size_t>{0, 2} : std::vector<std::size_t>{0, 2};
    const std::vector<int> row_counts = sanitizer_mode
        ? std::vector<int>{1, std::min(4, kAttnRowsMax), kAttnRowsMax}
        : std::vector<int>{1, 2, 4, 8, kAttnRowsMax};
    const int32_t odd_widths[] = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256, 2051};

    for (std::size_t shift : shifts) {
        // 4a. qsa_decode_attn_batch_rows & qsa_decode_attn_slots across n_q up to kAttnRowsMax (c=16!)
        for (int idx_rc = 0; idx_rc < static_cast<int>(row_counts.size()); ++idx_rc) {
            const int n_q = row_counts[idx_rc];
            if (idx_rc > 0 && n_q == row_counts[idx_rc - 1]) continue;
            if (shift == 2 && n_q > 4) continue;

            // Create 2 distinct pools and assign round-robin to keep memory small even at n_q=16
            const int n_distinct = std::min(n_q, 2);
            std::vector<PoolBuf> pbufs;
            pbufs.reserve(static_cast<std::size_t>(n_distinct));
            for (int p = 0; p < n_distinct; ++p) pbufs.push_back(make_pool((p == 1 && shift == 2) ? 2u : shift));

            QsaAttnPoolsRows rows{};
            QsaAttnSlotPools slots{};
            rows.n = n_q;
            for (int r = 0; r < n_q; ++r) {
                QsaAttnPools pl{};
                pl.k_q4 = pbufs[static_cast<std::size_t>(r % n_distinct)].k;
                pl.v_q4 = pbufs[static_cast<std::size_t>(r % n_distinct)].v;
                pl.page_table = pbufs[static_cast<std::size_t>(r % n_distinct)].table;
                rows.p[r] = pl;
                slots.p[r] = pl;
            }

            std::vector<float> hq(static_cast<std::size_t>(n_q * NH * HD));
            for (auto& v : hq) v = nd(rng);
            CUDA_CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

            for (bool chunk256 : {false, true}) {
                if (chunk256 && (shift == 2 || (sanitizer_mode && n_q != kAttnRowsMax))) continue;
                const int64_t cap = chunk256 ? 4096 : 2051;
                std::vector<int32_t> hid(static_cast<std::size_t>(n_q * cap));
                std::vector<int32_t> hst(static_cast<std::size_t>(n_q * kStepCount), 0);
                for (int r = 0; r < n_q; ++r) {
                    const int32_t w = chunk256
                        ? (r == 0 ? 4096 : (r == 1 ? 257 : (r * 251 + 17) % 4096))
                        : odd_widths[(r + static_cast<int>(shift)) % (sizeof(odd_widths) / sizeof(odd_widths[0]))];
                    for (int64_t j = 0; j < cap; ++j) {
                        // Inject -1 sentinels & an all-hole chunk [64..128) on row 0 to stress hole paths
                        if ((r == 0 && j >= 64 && j < 128) || ((r & 1) == 1 && (j % 19) == 0)) {
                            hid[static_cast<std::size_t>(r * cap + j)] = -1;
                        } else {
                            hid[static_cast<std::size_t>(r * cap + j)] = static_cast<int32_t>(rng() % static_cast<uint32_t>(kCells));
                        }
                    }
                    hst[static_cast<std::size_t>(r * kStepCount + kStepWidth)] = w;
                }
                CUDA_CHECK(cudaMemcpy(d_ids, hid.data(), hid.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_steps, hst.data(), hst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                const std::size_t sb = static_cast<std::size_t>(qsa_decode_attn_scratch_floats(cap, sh)) *
                                       static_cast<std::size_t>(n_q) * sizeof(float);
                std::vector<float> href(static_cast<std::size_t>(n_q * NH * HD));
                std::vector<float> hgot(href.size());

                // Reference: STRATA_QSA_Q4_COALESCE=0 (q4_fast 1-stage merge; for chunk256=false also exact vs chunks_only(0)+merge_only(1))
                set_env_val("STRATA_QSA_Q4_COALESCE", "0");
                CUDA_CHECK(cudaMemsetAsync(d_scratch, 0xff, sb, s));
                CUDA_CHECK(cudaMemsetAsync(d_ref, 0xff, href.size() * sizeof(float), s));
                if (!chunk256) {
                    for (int r = 0; r < n_q; ++r) {
                        qsa_decode_attn_chunks_only(d_q + static_cast<std::size_t>(r * NH * HD), rows.p[r],
                                                    d_ids + static_cast<std::size_t>(r * cap),
                                                    d_steps + static_cast<std::size_t>(r * kStepCount),
                                                    cap, sh, d_scratch + static_cast<std::size_t>(r) * scr_floats, 1, 0, s);
                        qsa_decode_attn_merge_only(d_steps + static_cast<std::size_t>(r * kStepCount),
                                                   cap, sh, d_scratch + static_cast<std::size_t>(r) * scr_floats,
                                                   d_ref + static_cast<std::size_t>(r * NH * HD), 1, 1, s);
                    }
                } else {
                    qsa_decode_attn_batch_rows(d_q, rows, d_ids, d_steps, cap, sh, d_scratch, d_ref, n_q, s, true);
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaMemcpy(href.data(), d_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));

                // Candidate: STRATA_QSA_Q4_COALESCE=1
                set_env_val("STRATA_QSA_Q4_COALESCE", "1");
                CUDA_CHECK(cudaMemsetAsync(d_scratch, 0xff, sb, s));
                CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, hgot.size() * sizeof(float), s));
                qsa_decode_attn_batch_rows(d_q, rows, d_ids, d_steps, cap, sh, d_scratch, d_got, n_q, s, chunk256);
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaMemcpy(hgot.data(), d_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));

                const DiffStats dsr = compare_f32(href, hgot);
                ++checks;
                if (dsr.nonfinite != 0 || dsr.bit_diffs != 0) {
                    std::fprintf(stderr,
                                 "[FAIL] qsa_q4_coalesce batch_rows shift=%zu n_q=%d chunk256=%d: bit_diffs=%lld nonfinite=%lld max_abs=%.3e\n",
                                 shift, n_q, chunk256 ? 1 : 0, dsr.bit_diffs, dsr.nonfinite, dsr.max_abs);
                    ++failures;
                }

                // Also verify qsa_decode_attn_slots for chunk256=false
                if (!chunk256 && n_q <= 8) {
                    CUDA_CHECK(cudaMemsetAsync(d_scratch, 0xff, sb, s));
                    CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, hgot.size() * sizeof(float), s));
                    if (qsa_decode_attn_slots(d_q, slots, d_ids, d_steps, cap, sh, d_scratch, d_got, n_q, s)) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        CUDA_CHECK(cudaMemcpy(hgot.data(), d_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        const DiffStats dss = compare_f32(href, hgot);
                        ++checks;
                        if (dss.nonfinite != 0 || dss.bit_diffs != 0) {
                            std::fprintf(stderr,
                                         "[FAIL] qsa_q4_coalesce slots shift=%zu n_q=%d: bit_diffs=%lld nonfinite=%lld max_abs=%.3e\n",
                                         shift, n_q, dss.bit_diffs, dss.nonfinite, dss.max_abs);
                            ++failures;
                        }
                    }
                }
            }

            // 4b. Verify qsa_decode_attn_step and qsa_decode_attn_batch (rot=false and rot=true) on single shared pool
            if (n_q == 1 || (n_q == 4 && shift == 0)) {
                const int64_t cap = 2051;
                std::vector<int32_t> hid4b(static_cast<std::size_t>(n_q * cap));
                std::vector<int32_t> hst4b(static_cast<std::size_t>(n_q * kStepCount), 0);
                for (int r = 0; r < n_q; ++r) {
                    const int32_t w = (r == 0) ? 2051 : odd_widths[(r * 3 + 5) % (sizeof(odd_widths) / sizeof(odd_widths[0]))];
                    for (int64_t j = 0; j < cap; ++j) {
                        hid4b[static_cast<std::size_t>(r * cap + j)] =
                            ((j % 17) == 0) ? -1 : static_cast<int32_t>(rng() % static_cast<uint32_t>(kCells));
                    }
                    hst4b[static_cast<std::size_t>(r * kStepCount + kStepWidth)] = w;
                }
                CUDA_CHECK(cudaMemcpy(d_ids, hid4b.data(), hid4b.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_steps, hst4b.data(), hst4b.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                const std::size_t sb = static_cast<std::size_t>(qsa_decode_attn_scratch_floats(cap, sh)) *
                                       static_cast<std::size_t>(n_q) * sizeof(float);
                std::vector<float> href(static_cast<std::size_t>(n_q * NH * HD));
                std::vector<float> hgot(href.size());
                for (bool rot : {false, true}) {
                    if (rot && shift == 2) continue;
                    set_env_val("STRATA_QSA_Q4_COALESCE", "0");
                    CUDA_CHECK(cudaMemsetAsync(d_scratch, 0xff, sb, s));
                    CUDA_CHECK(cudaMemsetAsync(d_ref, 0xff, href.size() * sizeof(float), s));
                    if (n_q == 1) {
                        qsa_decode_attn_step(d_q, rows.p[0], d_ids, d_steps, cap, sh, d_scratch, d_ref, s, nullptr, nullptr, rot, rot);
                    } else {
                        qsa_decode_attn_batch(d_q, rows.p[0], d_ids, d_steps, cap, sh, d_scratch, d_ref, n_q, s, nullptr, nullptr, rot, rot);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    CUDA_CHECK(cudaMemcpy(href.data(), d_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    set_env_val("STRATA_QSA_Q4_COALESCE", "1");
                    CUDA_CHECK(cudaMemsetAsync(d_scratch, 0xff, sb, s));
                    CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, hgot.size() * sizeof(float), s));
                    if (n_q == 1) {
                        qsa_decode_attn_step(d_q, rows.p[0], d_ids, d_steps, cap, sh, d_scratch, d_got, s, nullptr, nullptr, rot, rot);
                    } else {
                        qsa_decode_attn_batch(d_q, rows.p[0], d_ids, d_steps, cap, sh, d_scratch, d_got, n_q, s, nullptr, nullptr, rot, rot);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    CUDA_CHECK(cudaMemcpy(hgot.data(), d_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    const DiffStats ds = compare_f32(href, hgot);
                    ++checks;
                    if (ds.nonfinite != 0 || ds.bit_diffs != 0) {
                        std::fprintf(stderr,
                                     "[FAIL] qsa_q4_coalesce %s shift=%zu n_q=%d rot=%d: bit_diffs=%lld nonfinite=%lld max_abs=%.3e\n",
                                     n_q == 1 ? "step" : "batch", shift, n_q, rot ? 1 : 0, ds.bit_diffs, ds.nonfinite, ds.max_abs);
                        ++failures;
                    }
                }
            }

            for (auto& pb : pbufs) free_pool(pb);
        }
    }

    set_env_val("STRATA_QSA_Q4_COALESCE", "0");
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_steps));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_got));

    if (failures == 0) {
        std::printf("[PASS] STRATA_QSA_Q4_COALESCE=1: %d/%d cases bit-exact 0-ULP (memcmp==0, batch_rows/slots/batch/step, n_q=1..%d, chunk64+256, aligned+shift2, -1/page holes, rot=0/1)\n",
                    checks, checks, kAttnRowsMax);
    }
    return failures;
#endif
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
    failures += test_qsa_q4_coalesce(s, sanitizer_mode);

    CUDA_CHECK(cudaStreamDestroy(s));
    if (failures != 0) {
        std::fprintf(stderr, "=== decode_xray_kernels_parity FAILED (%d failures) ===\n", failures);
        return 1;
    }
    std::printf("=== decode_xray_kernels_parity ALL PASS ===\n");
    return 0;
}
