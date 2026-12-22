// engine/tests/cuda/r5_dec_hc_ple_sh9_parity.cu - CUDA parity & graph-capture tests for:
//   (a) Native coalesced SoA128 HC_WIDE_FUSED (T=9,12,16) vs sliced <=8 SoA128 (0-ULP + 3-node graph proof)
//   (b) Batched Stage-0 PLE (T=1,4,8,12,16):
//       - ple_gather_hybrid_vram_uva (hot-VRAM hit + host-UVA miss + OOB, BF16 & Q8_0, 1-node graph)
//       - native_ple_postops_meta_batch (STRATA_QWEN4_PLE_BATCH_GATHER=1, 96..128 -> 1 graph node, 0-ULP vs 8*T meta loop)
//   (c) Mixed (IQ2_S [22], IQ3_XXS [18]) SH9 fusion vs unfused routed + Q8_0 shared reference (0-ULP)
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/artifact/dequant.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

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

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 64u);
    u = (u + ((u >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (u >> 16);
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
    } else if (ty == 22) {
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 82u, &d, 2);
        }
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

// =================================================================================================
// (a) Native coalesced SoA128 HC_WIDE_FUSED (T=9, 12, 16) vs sliced <=8 SoA128
// =================================================================================================
int test_soa128_hc_wide_fused(cudaStream_t s) {
    constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
    constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
    constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
    constexpr int D = N * HC;
    if constexpr (!(N == 2048 && HC == 4 && LR == 256 && kFusedGrWideT >= 16)) {
        std::printf("[SKIP] SoA128 HC_WIDE_FUSED test requires N=2048 HC=4 LR=256 kFusedGrWideT>=16\n");
        return 0;
    }

    int dev = 0, cc_maj = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (cc_maj < 8) {
        std::printf("[SKIP] SoA128 HC_WIDE_FUSED requires sm_80+\n");
        return 0;
    }

    set_env_val("STRATA_HC_Q8_TC", "1");
    set_env_val("STRATA_HC_SOA128", "1");
    set_env_val("STRATA_HC_WIDE_FUSED", "1");

    int failures = 0;
    int checks = 0;
    if (!fused_gr_hc_soa128_enabled()) {
        std::fprintf(stderr, "[FAIL] fused_gr_hc_soa128_enabled() returned false under STRATA_HC_SOA128=1 + STRATA_HC_WIDE_FUSED=1\n");
        return 1;
    }

    constexpr int MAX_T = 16;
    constexpr std::size_t kQ8RowBytes = (std::size_t) (N / 32) * 36u;
    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint16_t> h_down((std::size_t) LR * D), h_up((std::size_t) D * LR), h_inj((std::size_t) HC * D);
    std::vector<float> h_norm(D), h_R((std::size_t) MAX_T * D), h_bo((std::size_t) MAX_T * N), h_ip((std::size_t) MAX_T * HC);
    for (auto& w : h_down) w = float_to_bf16(0.03f * nd(rng));
    for (auto& w : h_up) w = float_to_bf16(0.05f * nd(rng));
    for (auto& w : h_inj) w = float_to_bf16(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (int t = 0; t < MAX_T; ++t) {
        for (int c = 0; c < HC; ++c) {
            const float sc = std::pow(2.5f, (float) c);
            for (int d = 0; d < N; ++d) h_R[((std::size_t) t * HC + c) * N + d] = sc * nd(rng);
            h_ip[(std::size_t) t * HC + c] = 1.5f * nd(rng);
        }
        for (int d = 0; d < N; ++d) h_bo[(std::size_t) t * N + d] = 0.5f * nd(rng);
    }

    uint16_t *d_down_bf = nullptr, *d_up_bf = nullptr, *d_inj_bf = nullptr;
    uint8_t *d_qd = nullptr, *d_qu = nullptr, *d_qi = nullptr;
    float *d_norm = nullptr, *d_R = nullptr, *d_Rout = nullptr, *d_bo = nullptr, *d_ip = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mixed = nullptr, *d_xn = nullptr;
    uint8_t *d_q = nullptr, *d_qref = nullptr;
    unsigned* d_cnt = nullptr;

    const std::size_t qd_bytes = (std::size_t) (LR * D / 32) * 34u;
    const std::size_t qu_bytes = (std::size_t) (D * LR / 32) * 34u;
    const std::size_t qi_bytes = (std::size_t) (HC * D / 32) * 34u;
    CUDA_CHECK(cudaMalloc(&d_down_bf, h_down.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_up_bf, h_up.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_bf, h_inj.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qd, qd_bytes));
    CUDA_CHECK(cudaMalloc(&d_qu, qu_bytes));
    CUDA_CHECK(cudaMalloc(&d_qi, qi_bytes));
    CUDA_CHECK(cudaMalloc(&d_norm, h_norm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_R, h_R.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_Rout, h_R.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bo, h_bo.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ip, h_ip.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_lo, (std::size_t) MAX_T * LR * 4));
    CUDA_CHECK(cudaMalloc(&d_rs, (std::size_t) MAX_T * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_inj_out, (std::size_t) MAX_T * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_mixed, (std::size_t) MAX_T * N * 4));
    CUDA_CHECK(cudaMalloc(&d_xn, (std::size_t) MAX_T * D * 4));
    CUDA_CHECK(cudaMalloc(&d_q, (std::size_t) MAX_T * kQ8RowBytes));
    CUDA_CHECK(cudaMalloc(&d_qref, (std::size_t) MAX_T * kQ8RowBytes));
    CUDA_CHECK(cudaMalloc(&d_cnt, (std::size_t) (N / 32) * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, (std::size_t) (N / 32) * sizeof(unsigned)));

    CUDA_CHECK(cudaMemcpy(d_down_bf, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_bf, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_bf, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice));

    fused_gr_quantize_q8_0(d_down_bf, d_qd, (int64_t) LR * D / 32, s);
    fused_gr_quantize_q8_0(d_up_bf, d_qu, (int64_t) D * LR / 32, s);
    fused_gr_quantize_q8_0(d_inj_bf, d_qi, (int64_t) HC * D / 32, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    if (!fused_gr_hc_soa128_repack_inplace(d_qd, D, LR, false, s) ||
        !fused_gr_hc_soa128_repack_inplace(d_qu, LR, D, true, s)) {
        std::fprintf(stderr, "[FAIL] fused_gr_hc_soa128_repack_inplace failed\n");
        return 1;
    }

    struct Snap {
        std::vector<float> r_out, rs, inj, mixed;
        std::vector<uint8_t> q8;
        std::size_t graph_nodes = 0;
        bool wrote_q8 = false;
    };

    auto run_case = [&](int T, bool apply, int inj_mode, bool want_q8, bool q8_ieee, bool use_ext_cnt, bool wide_fused) -> Snap {
        set_env_val("STRATA_HC_WIDE_FUSED", wide_fused ? "1" : "0");
        std::vector<FusedGrArgs> a((std::size_t) T);
        for (int t = 0; t < T; ++t) {
            a[t].R = d_R + (std::size_t) t * D;
            a[t].R_out = d_Rout + (std::size_t) t * D;
            a[t].apply = apply;
            a[t].bo_prev = d_bo + (std::size_t) t * N;
            a[t].inj_prev = d_ip + (std::size_t) t * HC;
            a[t].w_norm = d_norm;
            a[t].w_down = d_down_bf;
            a[t].w_up = d_up_bf;
            a[t].q8_down = d_qd;
            a[t].q8_up = d_qu;
            a[t].w_inject = (inj_mode == 1) ? d_inj_bf : nullptr;
            a[t].q8_inject = (inj_mode == 2) ? d_qi : nullptr;
            a[t].inject_out = (inj_mode > 0) ? (d_inj_out + (std::size_t) t * HC) : nullptr;
            a[t].eps = 1e-6f;
            a[t].lo = d_lo + (std::size_t) t * LR;
            a[t].rs = d_rs + (std::size_t) t * HC;
            a[t].mixed = d_mixed + (std::size_t) t * N;
            a[t].q8_mixed = want_q8 ? (d_q + (std::size_t) t * kQ8RowBytes) : nullptr;
            a[t].q8_cnt = (want_q8 && use_ext_cnt) ? d_cnt : nullptr;
            a[t].q8_ieee = q8_ieee;
        }
        // Warm up once outside capture so lazy scratch allocation (when use_ext_cnt=false) runs cleanly.
        CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), (std::size_t) T * D * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemsetAsync(d_Rout, 0x3c, (std::size_t) T * D * 4, s));
        CUDA_CHECK(cudaMemsetAsync(d_q, 0x5a, (std::size_t) T * kQ8RowBytes, s));
        (void) fused_gr_read_multi(a.data(), T, d_xn, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), (std::size_t) T * D * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemsetAsync(d_Rout, 0x3c, (std::size_t) T * D * 4, s));
        CUDA_CHECK(cudaMemsetAsync(d_mixed, 0xff, (std::size_t) T * N * 4, s));
        CUDA_CHECK(cudaMemsetAsync(d_q, 0x5a, (std::size_t) T * kQ8RowBytes, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        const bool wrote = fused_gr_read_multi(a.data(), T, d_xn, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &gr));
        std::size_t n_nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &n_nodes));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(ex, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGraphExecDestroy(ex));
        CUDA_CHECK(cudaGraphDestroy(gr));

        Snap out;
        out.graph_nodes = n_nodes;
        out.wrote_q8 = wrote;
        out.r_out.resize((std::size_t) T * D);
        out.rs.resize((std::size_t) T * HC);
        out.mixed.resize((std::size_t) T * N);
        CUDA_CHECK(cudaMemcpy(out.r_out.data(), d_Rout, out.r_out.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.rs.data(), d_rs, out.rs.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.mixed.data(), d_mixed, out.mixed.size() * 4, cudaMemcpyDeviceToHost));
        if (inj_mode > 0) {
            out.inj.resize((std::size_t) T * HC);
            CUDA_CHECK(cudaMemcpy(out.inj.data(), d_inj_out, out.inj.size() * 4, cudaMemcpyDeviceToHost));
        }
        if (want_q8) {
            out.q8.resize((std::size_t) T * kQ8RowBytes);
            CUDA_CHECK(cudaMemcpy(out.q8.data(), d_q, out.q8.size(), cudaMemcpyDeviceToHost));
        }
        return out;
    };

    const int ts[] = {9, 12, 16};
    for (int T : ts) {
        for (int apply = 0; apply < 2; ++apply) {
            for (int inj_mode = 0; inj_mode < 3; ++inj_mode) {
                for (int qmode = 0; qmode < 3; ++qmode) {
                    // qmode: 0=no q8, 1=q8(ieee=0, ext_cnt), 2=q8(ieee=1, ext_cnt)
                    const bool want_q8 = (qmode > 0);
                    const bool q8_ieee = (qmode == 2);
                    // Sliced <=8 SoA128 reference (STRATA_HC_WIDE_FUSED=0)
                    // Note: sliced path requires ext_cnt when want_q8=true; we also test ext_cnt=false separately below.
                    const Snap ref = run_case(T, apply != 0, inj_mode, want_q8, q8_ieee, true, false);
                    const Snap got = run_case(T, apply != 0, inj_mode, want_q8, q8_ieee, true, true);
                    ++checks;
                    const bool r_ok = !apply || (std::memcmp(got.r_out.data(), ref.r_out.data(), ref.r_out.size() * 4) == 0);
                    const bool rs_ok = std::memcmp(got.rs.data(), ref.rs.data(), ref.rs.size() * 4) == 0;
                    const bool inj_ok = (inj_mode == 0) || (std::memcmp(got.inj.data(), ref.inj.data(), ref.inj.size() * 4) == 0);
                    const bool mix_ok = std::memcmp(got.mixed.data(), ref.mixed.data(), ref.mixed.size() * 4) == 0;
                    const bool q8_ok = (!want_q8) || (got.wrote_q8 && std::memcmp(got.q8.data(), ref.q8.data(), ref.q8.size()) == 0);
                    const bool nodes_ok = (got.graph_nodes == 3u && ref.graph_nodes == 4u);
                    if (!r_ok || !rs_ok || !inj_ok || !mix_ok || !q8_ok || !nodes_ok) {
                        std::fprintf(stderr,
                            "[FAIL] SoA128 HC_WIDE_FUSED T=%d apply=%d inj=%d qmode=%d: r=%d rs=%.3e inj=%.3e mix_ok=%d(%.3e) q8=%d nodes=%zu(ref=%zu)\n",
                            T, apply, inj_mode, qmode, (int) r_ok, max_abs_diff(got.rs, ref.rs),
                            max_abs_diff(got.inj, ref.inj), (int) mix_ok, max_abs_diff(got.mixed, ref.mixed),
                            (int) q8_ok, got.graph_nodes, ref.graph_nodes);
                        ++failures;
                    }
                }
            }
        }
        // Also verify null q8_cnt fallback (internal scratch counter) produces 0-ULP q8_mixed vs quantize_q8_1_rows!
        {
            const Snap got = run_case(T, true, 2, true, true, false, true);
            quantize_q8_1_rows(d_mixed, T, N, d_qref, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<uint8_t> hqref((std::size_t) T * kQ8RowBytes);
            CUDA_CHECK(cudaMemcpy(hqref.data(), d_qref, hqref.size(), cudaMemcpyDeviceToHost));
            ++checks;
            if (!got.wrote_q8 || got.graph_nodes != 3u || std::memcmp(got.q8.data(), hqref.data(), hqref.size()) != 0) {
                std::fprintf(stderr, "[FAIL] SoA128 HC_WIDE_FUSED null-q8_cnt T=%d: wrote=%d nodes=%zu q8_diff=1\n",
                             T, (int) got.wrote_q8, got.graph_nodes);
                ++failures;
            }
        }
    }

    // Verify T <= 8 SoA128 fused 2-kernel path (gr_down_q8_soa128 + gr_up_q8_soa4 with inline mid, 2 nodes)
    // matches AoS Q8 reference bit-for-bit across T = {1, 4, 5, 8}!
    {
        uint8_t *d_qd_aos = nullptr, *d_qu_aos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qd_aos, qd_bytes));
        CUDA_CHECK(cudaMalloc(&d_qu_aos, qu_bytes));
        fused_gr_quantize_q8_0(d_down_bf, d_qd_aos, (int64_t) LR * D / 32, s);
        fused_gr_quantize_q8_0(d_up_bf, d_qu_aos, (int64_t) D * LR / 32, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        const int small_ts[] = {1, 4, 5, 8};
        for (int T : small_ts) {
            for (int apply = 0; apply < 2; ++apply) {
                for (int inj_mode = 0; inj_mode < 3; ++inj_mode) {
                    const Snap got = run_case(T, apply != 0, inj_mode, true, true, true, true);
                    std::vector<FusedGrArgs> a_aos((std::size_t) T);
                    for (int t = 0; t < T; ++t) {
                        a_aos[t].R = d_R + (std::size_t) t * D;
                        a_aos[t].R_out = d_Rout + (std::size_t) t * D;
                        a_aos[t].apply = (apply != 0);
                        a_aos[t].bo_prev = d_bo + (std::size_t) t * N;
                        a_aos[t].inj_prev = d_ip + (std::size_t) t * HC;
                        a_aos[t].w_norm = d_norm;
                        a_aos[t].w_down = d_down_bf;
                        a_aos[t].w_up = d_up_bf;
                        a_aos[t].q8_down = d_qd_aos;
                        a_aos[t].q8_up = d_qu_aos;
                        a_aos[t].w_inject = (inj_mode == 1) ? d_inj_bf : nullptr;
                        a_aos[t].q8_inject = (inj_mode == 2) ? d_qi : nullptr;
                        a_aos[t].inject_out = (inj_mode > 0) ? (d_inj_out + (std::size_t) t * HC) : nullptr;
                        a_aos[t].eps = 1e-6f;
                        a_aos[t].lo = d_lo + (std::size_t) t * LR;
                        a_aos[t].rs = d_rs + (std::size_t) t * HC;
                        a_aos[t].mixed = d_mixed + (std::size_t) t * N;
                        a_aos[t].q8_mixed = d_qref + (std::size_t) t * kQ8RowBytes;
                        a_aos[t].q8_cnt = d_cnt;
                        a_aos[t].q8_ieee = true;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), (std::size_t) T * D * 4, cudaMemcpyHostToDevice, s));
                    CUDA_CHECK(cudaMemsetAsync(d_Rout, 0x3c, (std::size_t) T * D * 4, s));
                    CUDA_CHECK(cudaMemsetAsync(d_mixed, 0xff, (std::size_t) T * N * 4, s));
                    CUDA_CHECK(cudaMemsetAsync(d_qref, 0x5a, (std::size_t) T * kQ8RowBytes, s));
                    (void) fused_gr_read_multi(a_aos.data(), T, d_xn, s);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    std::vector<float> ref_r((std::size_t) T * D), ref_rs((std::size_t) T * HC),
                        ref_mix((std::size_t) T * N), ref_inj((std::size_t) T * HC);
                    std::vector<uint8_t> ref_q8((std::size_t) T * kQ8RowBytes);
                    CUDA_CHECK(cudaMemcpy(ref_r.data(), d_Rout, ref_r.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ref_rs.data(), d_rs, ref_rs.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ref_mix.data(), d_mixed, ref_mix.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ref_q8.data(), d_qref, ref_q8.size(), cudaMemcpyDeviceToHost));
                    if (inj_mode > 0) CUDA_CHECK(cudaMemcpy(ref_inj.data(), d_inj_out, ref_inj.size() * 4, cudaMemcpyDeviceToHost));
                    ++checks;
                    const bool r_ok = !apply || (std::memcmp(got.r_out.data(), ref_r.data(), ref_r.size() * 4) == 0);
                    const bool rs_ok = std::memcmp(got.rs.data(), ref_rs.data(), ref_rs.size() * 4) == 0;
                    const bool inj_ok = (inj_mode == 0) || (std::memcmp(got.inj.data(), ref_inj.data(), ref_inj.size() * 4) == 0);
                    const bool mix_ok = std::memcmp(got.mixed.data(), ref_mix.data(), ref_mix.size() * 4) == 0;
                    const bool q8_ok = got.wrote_q8 && (std::memcmp(got.q8.data(), ref_q8.data(), ref_q8.size()) == 0);
                    const bool nodes_ok = (got.graph_nodes == 2u);
                    if (!r_ok || !rs_ok || !inj_ok || !mix_ok || !q8_ok || !nodes_ok) {
                        std::fprintf(stderr,
                            "[FAIL] SoA128 T<=8 2-kernel T=%d apply=%d inj=%d: r=%d rs=%.3e inj=%.3e mix_ok=%d(%.3e) q8=%d nodes=%zu(want=2)\n",
                            T, apply, inj_mode, (int) r_ok, max_abs_diff(got.rs, ref_rs),
                            max_abs_diff(got.inj, ref_inj), (int) mix_ok, max_abs_diff(got.mixed, ref_mix),
                            (int) q8_ok, got.graph_nodes);
                        ++failures;
                    }
                }
            }
        }
        CUDA_CHECK(cudaFree(d_qd_aos));
        CUDA_CHECK(cudaFree(d_qu_aos));
    }

    fused_gr_hc_soa128_unregister(d_qd);
    fused_gr_hc_soa128_unregister(d_qu);
    set_env_val("STRATA_HC_WIDE_FUSED", "0");
    set_env_val("STRATA_HC_SOA128", "0");

    CUDA_CHECK(cudaFree(d_down_bf)); CUDA_CHECK(cudaFree(d_up_bf)); CUDA_CHECK(cudaFree(d_inj_bf));
    CUDA_CHECK(cudaFree(d_qd)); CUDA_CHECK(cudaFree(d_qu)); CUDA_CHECK(cudaFree(d_qi));
    CUDA_CHECK(cudaFree(d_norm)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_Rout));
    CUDA_CHECK(cudaFree(d_bo)); CUDA_CHECK(cudaFree(d_ip)); CUDA_CHECK(cudaFree(d_lo));
    CUDA_CHECK(cudaFree(d_rs)); CUDA_CHECK(cudaFree(d_inj_out)); CUDA_CHECK(cudaFree(d_mixed));
    CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_qref));
    CUDA_CHECK(cudaFree(d_cnt));

    if (failures == 0) {
        std::printf("[PASS] (a) SoA128 HC (T<=8: 2-node, T={9,12,16}: 3-node): %d/%d 0-ULP checks (apply/inj/q8/null-cnt)\n",
                    checks, checks);
    }
    return failures;
}

// =================================================================================================
// (b) Batched Stage-0 PLE (T=1, 4, 8, 12, 16) vs sequential PLE (hot-VRAM hit & UVA miss + meta batch)
// =================================================================================================
int test_batched_stage0_ple(cudaStream_t s) {
    int failures = 0;
    int checks = 0;

    // 1) Opt-in flag default=0 invariance check
    set_env_val("STRATA_QWEN4_PLE_BATCH_GATHER", nullptr);
    ++checks;
    if (strata::core::qwen4_ple_batch_gather_enabled()) {
        std::fprintf(stderr, "[FAIL] STRATA_QWEN4_PLE_BATCH_GATHER unset must default to false\n");
        ++failures;
    }
    set_env_val("STRATA_QWEN4_PLE_BATCH_GATHER", "0");
    ++checks;
    if (strata::core::qwen4_ple_batch_gather_enabled()) {
        std::fprintf(stderr, "[FAIL] STRATA_QWEN4_PLE_BATCH_GATHER=0 must be false\n");
        ++failures;
    }
    set_env_val("STRATA_QWEN4_PLE_BATCH_GATHER", "1");
    ++checks;
    if (!strata::core::qwen4_ple_batch_gather_enabled()) {
        std::fprintf(stderr, "[FAIL] STRATA_QWEN4_PLE_BATCH_GATHER=1 must be true\n");
        ++failures;
    }
    set_env_val("STRATA_QWEN4_PLE_BATCH_GATHER", "0");

    // 2) Hybrid Hot-VRAM + Host-UVA PLE gather across T={1,4,8,12,16} (BF16 & Q8_0)
    const int ts[] = {1, 4, 8, 12, 16};
    for (int f_i = 0; f_i < 2; ++f_i) {
        const PleVramFormat fmt = (f_i == 0) ? PleVramFormat::BF16 : PleVramFormat::Q8_0;
        constexpr uint64_t kNRows = 4096;
        constexpr uint32_t kLog2Sets = 6;
        constexpr uint32_t kNSets = 1u << kLog2Sets;
        const uint32_t rb_host = ple_vram_row_stride_host(fmt);
        const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
        const std::size_t table_bytes = (std::size_t) kNRows * rb_host;
        const std::size_t pool_bytes = (std::size_t) kPleVramWays * kNSets * rb_dev;
        const std::size_t tag_bytes = (std::size_t) kNSets * sizeof(uint32_t);

        uint8_t *h_table = nullptr, *m_table = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**) &h_table, table_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**) &m_table, h_table, 0));
        std::mt19937 rng(fmt == PleVramFormat::BF16 ? 0xB1F16001u : 0x08000002u);
        for (std::size_t i = 0; i < table_bytes; ++i) h_table[i] = (uint8_t) (rng() & 0xFFu);
        if (fmt == PleVramFormat::Q8_0) {
            for (uint64_t r = 0; r < kNRows; ++r) {
                for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                    uint16_t d = rand_f16(rng, true);
                    std::memcpy(h_table + (std::size_t) r * rb_host + (std::size_t) b * 34u, &d, 2);
                }
            }
        }

        uint32_t *d_tag4 = nullptr, *d_miss_head = nullptr, *d_row_ids = nullptr;
        uint8_t *d_pool = nullptr, *d_prom_rows = nullptr;
        uint32_t *d_prom_set = nullptr, *d_prom_tag4 = nullptr;
        uint8_t* d_prom_way = nullptr;
        uint32_t *h_miss_ring = nullptr, *m_miss_ring = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tag4, tag_bytes));
        CUDA_CHECK(cudaMemset(d_tag4, 0xFF, tag_bytes));
        CUDA_CHECK(cudaMalloc(&d_pool, pool_bytes));
        CUDA_CHECK(cudaMemset(d_pool, 0xA5, pool_bytes));
        CUDA_CHECK(cudaMalloc(&d_miss_head, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_miss_head, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaHostAlloc((void**) &h_miss_ring, (std::size_t) kPleVramMissRingCap * 4,
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**) &m_miss_ring, h_miss_ring, 0));
        CUDA_CHECK(cudaMalloc(&d_row_ids, (std::size_t) 16 * PLE_N_HEADS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) 16 * NG_N_EMBD * sizeof(float)));

        // Pre-promote 32 hot rows into VRAM cache so every batch mixes hot-VRAM hits + host-UVA misses + OOB!
        PleVramCacheDir dir;
        dir.init(kLog2Sets, kNRows, kNRows / 2);
        std::vector<uint8_t> h_prom_rows(32u * rb_dev, 0u);
        std::vector<uint32_t> h_prom_set(32u), h_prom_tag4(32u);
        std::vector<uint8_t> h_prom_way(32u);
        uint32_t n_prom = 0;
        for (uint32_t r = 0; r < 32u; ++r) {
            PleVramPromoteItem it{};
            if (dir.consider_miss(r * 3u, it, true)) {
                std::memcpy(h_prom_rows.data() + (std::size_t) n_prom * rb_dev,
                            h_table + (std::size_t) it.row_id * rb_host, rb_host);
                h_prom_set[n_prom] = it.set;
                h_prom_way[n_prom] = it.way;
                h_prom_tag4[n_prom] = it.new_tag4;
                ++n_prom;
            }
        }
        CUDA_CHECK(cudaMalloc(&d_prom_rows, (std::size_t) n_prom * rb_dev));
        CUDA_CHECK(cudaMalloc(&d_prom_set, (std::size_t) n_prom * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_prom_way, (std::size_t) n_prom));
        CUDA_CHECK(cudaMalloc(&d_prom_tag4, (std::size_t) n_prom * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_prom_rows, h_prom_rows.data(), (std::size_t) n_prom * rb_dev, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prom_set, h_prom_set.data(), (std::size_t) n_prom * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prom_way, h_prom_way.data(), (std::size_t) n_prom, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prom_tag4, h_prom_tag4.data(), (std::size_t) n_prom * 4, cudaMemcpyHostToDevice));
        ple_install_promoted(d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4, d_pool, d_tag4, rb_dev, n_prom, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        PleVramCacheDev dev_desc{};
        dev_desc.tag4 = d_tag4;
        dev_desc.vram_pool = d_pool;
        dev_desc.host_uva_ple = m_table;
        dev_desc.miss_ring = m_miss_ring;
        dev_desc.miss_head = d_miss_head;
        dev_desc.set_mask = kNSets - 1u;
        dev_desc.log2_sets = kLog2Sets;
        dev_desc.n_rows = kNRows;
        dev_desc.rb_dev = rb_dev;
        dev_desc.rb_host = rb_host;
        dev_desc.fmt = fmt;

        for (int T : ts) {
            const int64_t n_rows_tot = (int64_t) T * PLE_N_HEADS;
            std::vector<uint32_t> h_ids((std::size_t) n_rows_tot);
            std::vector<float> ref_out((std::size_t) n_rows_tot * PLE_HEAD_DIM);
            for (int64_t i = 0; i < n_rows_tot; ++i) {
                uint32_t rid = 0;
                if ((i % 3) == 0) rid = (uint32_t) ((i % 32) * 3);             // hot-VRAM hit
                else if ((i % 19) == 0) rid = (uint32_t) (kNRows + 7u);        // OOB -> +0.0f
                else rid = (uint32_t) (1024u + (i * 17u) % (kNRows - 1024u));  // host-UVA miss
                h_ids[(std::size_t) i] = rid;
                float* dst = ref_out.data() + (std::size_t) i * PLE_HEAD_DIM;
                if (rid >= kNRows) {
                    std::memset(dst, 0, sizeof(float) * PLE_HEAD_DIM);
                } else if (fmt == PleVramFormat::BF16) {
                    bf16_dequant_row(h_table + (std::size_t) rid * rb_host, dst);
                } else {
                    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                        strata::dequantize_q8_0(h_table + (std::size_t) rid * rb_host + (std::size_t) b * 34u,
                                                dst + (std::size_t) b * 32u);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_row_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out, 0xff, ref_out.size() * 4));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            ple_gather_hybrid_vram_uva(d_row_ids, n_rows_tot, dev_desc, d_out, s);
            CUDA_CHECK(cudaStreamEndCapture(s, &gr));
            std::size_t n_nodes = 0;
            CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &n_nodes));
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ex, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaGraphExecDestroy(ex));
            CUDA_CHECK(cudaGraphDestroy(gr));

            std::vector<float> got_out(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost));
            ++checks;
            if (n_nodes != 1u || std::memcmp(got_out.data(), ref_out.data(), ref_out.size() * 4) != 0) {
                std::fprintf(stderr, "[FAIL] ple_gather_hybrid_vram_uva fmt=%d T=%d: nodes=%zu max_diff=%.3e\n",
                             f_i, T, n_nodes, max_abs_diff(got_out, ref_out));
                ++failures;
            }
        }

        CUDA_CHECK(cudaFree(d_prom_rows)); CUDA_CHECK(cudaFree(d_prom_set));
        CUDA_CHECK(cudaFree(d_prom_way)); CUDA_CHECK(cudaFree(d_prom_tag4));
        CUDA_CHECK(cudaFree(d_tag4)); CUDA_CHECK(cudaFree(d_pool)); CUDA_CHECK(cudaFree(d_miss_head));
        CUDA_CHECK(cudaFree(d_row_ids)); CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFreeHost(h_miss_ring)); CUDA_CHECK(cudaFreeHost(h_table));
    }

    // 3) Single-node native_ple_postops_meta_batch vs sequential 8*T meta loop (T={1,4,8,12,16})
    constexpr int N = NG_N_EMBD;
    constexpr int D = NG_HC_DIM;
    constexpr int HS = NG_HIST * D;
    constexpr int MAX_T = 16;
    constexpr int N_SLOTS = 8;

    std::mt19937 rng(20261222u);
    std::normal_distribution<float> nd(0.0f, 0.6f);

    std::vector<float> h_nk(D), h_nq(D), h_nc(D);
    std::vector<uint16_t> h_conv(4 * D);
    for (auto& v : h_nk) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_nq) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_nc) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_conv) v = rand_f16(rng, true, 0.05f, 0.35f);

    std::vector<float> h_pk((std::size_t) MAX_T * D), h_hd((std::size_t) MAX_T * D), h_val((std::size_t) MAX_T * N);
    for (auto& v : h_pk) v = nd(rng);
    for (auto& v : h_hd) v = nd(rng);
    for (auto& v : h_val) v = nd(rng);

    std::vector<std::vector<float>> h_slot_init(N_SLOTS, std::vector<float>(HS));
    for (int sl = 0; sl < N_SLOTS; ++sl) {
        for (auto& v : h_slot_init[sl]) v = 0.25f * nd(rng);
    }

    float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
    uint16_t* d_conv = nullptr;
    float *d_pk = nullptr, *d_hd = nullptr, *d_val = nullptr, *d_snap = nullptr;
    void* d_scratch = nullptr;
    BatchStepMeta* d_meta = nullptr;
    float* d_slot_bufs[N_SLOTS] = {};
    float** d_slot_table = nullptr;

    CUDA_CHECK(cudaMalloc(&d_nk, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_nq, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_nc, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_conv, (std::size_t) 4 * D * 2));
    CUDA_CHECK(cudaMalloc(&d_pk, h_pk.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hd, h_hd.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_snap, (std::size_t) MAX_T * HS * 4));
    CUDA_CHECK(cudaMalloc(&d_scratch, (std::size_t) ple_block_scratch_bytes() + (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
    CUDA_CHECK(cudaMalloc(&d_slot_table, N_SLOTS * sizeof(float*)));
    for (int sl = 0; sl < N_SLOTS; ++sl) {
        CUDA_CHECK(cudaMalloc(&d_slot_bufs[sl], (std::size_t) HS * 4));
    }
    CUDA_CHECK(cudaMemcpy(d_slot_table, d_slot_bufs, N_SLOTS * sizeof(float*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv.data(), (std::size_t) 4 * D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * 4, cudaMemcpyHostToDevice));

    PleWeights pw{};
    pw.norm_key = d_nk;
    pw.norm_query = d_nq;
    pw.norm_conv = d_nc;
    pw.conv1d_f16 = d_conv;
    float* d_normalized = (float*) ((uint8_t*) d_scratch + ple_block_scratch_bytes());

    for (int T : ts) {
        for (int cfg = 0; cfg < 2; ++cfg) {
            // cfg=0: full active_S=T with snapshots; cfg=1: padded active_S=max(1,T-2) & no snapshots (keep_rows=true)
            const bool keep_rows = (cfg == 1);
            const int active_s = (cfg == 0) ? T : std::max(1, T - 2);
            BatchStepMeta hm{};
            hm.active_S = active_s;
            hm.cap_S = T;
            // Repeat slots (2..3 rows per slot) to exercise in-order history advance across shared slots!
            for (int t = 0; t < T; ++t) {
                hm.row_slot[t] = (t / 2) % N_SLOTS;
            }
            CUDA_CHECK(cudaMemcpy(d_meta, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

            struct PleSnap {
                std::vector<float> hd, snap;
                std::vector<std::vector<float>> hists;
                std::size_t nodes = 0;
            };
            auto run_ple = [&](bool batched) -> PleSnap {
                CUDA_CHECK(cudaMemcpyAsync(d_hd, h_hd.data(), (std::size_t) T * D * 4, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemsetAsync(d_snap, 0x5a, (std::size_t) T * HS * 4, s));
                for (int sl = 0; sl < N_SLOTS; ++sl) {
                    CUDA_CHECK(cudaMemcpyAsync(d_slot_bufs[sl], h_slot_init[sl].data(),
                                               (std::size_t) HS * 4, cudaMemcpyHostToDevice, s));
                }
                CUDA_CHECK(cudaStreamSynchronize(s));

                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                if (batched) {
                    native_ple_postops_meta_batch(d_pk, d_hd, d_val, 0, T, d_meta, d_slot_table, pw,
                                                  keep_rows ? nullptr : d_snap, HS, s);
                } else {
                    for (int t = 0; t < T; ++t) {
                        PleOut po{};
                        po.normalized = d_normalized;
                        po.result = d_hd + (std::size_t) t * D;
                        ple_block_projected_meta(d_pk + (std::size_t) t * D, d_val + (std::size_t) t * N,
                                                 d_hd + (std::size_t) t * D, t, d_meta, d_slot_table,
                                                 pw, po, d_scratch, s);
                        ple_history_advance_meta(t, d_meta, d_slot_table, d_normalized, s);
                        if (!keep_rows) ple_hist_snap_meta(t, d_meta, d_slot_table, d_snap, HS, s);
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(s, &gr));
                std::size_t n_nodes = 0;
                CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &n_nodes));
                CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ex, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaGraphExecDestroy(ex));
                CUDA_CHECK(cudaGraphDestroy(gr));

                PleSnap out;
                out.nodes = n_nodes;
                out.hd.resize((std::size_t) T * D);
                out.snap.resize((std::size_t) T * HS);
                out.hists.resize(N_SLOTS, std::vector<float>(HS));
                CUDA_CHECK(cudaMemcpy(out.hd.data(), d_hd, out.hd.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(out.snap.data(), d_snap, out.snap.size() * 4, cudaMemcpyDeviceToHost));
                for (int sl = 0; sl < N_SLOTS; ++sl) {
                    CUDA_CHECK(cudaMemcpy(out.hists[sl].data(), d_slot_bufs[sl], (std::size_t) HS * 4, cudaMemcpyDeviceToHost));
                }
                return out;
            };

            const PleSnap ref = run_ple(false);
            const PleSnap got = run_ple(true);
            ++checks;
            const std::size_t expect_seq_nodes = (std::size_t) T * (keep_rows ? 7u : 8u);
            const bool hd_ok = std::memcmp(got.hd.data(), ref.hd.data(), ref.hd.size() * 4) == 0;
            const bool snap_ok = keep_rows || (std::memcmp(got.snap.data(), ref.snap.data(), ref.snap.size() * 4) == 0);
            bool hist_ok = true;
            for (int sl = 0; sl < N_SLOTS; ++sl) {
                if (std::memcmp(got.hists[sl].data(), ref.hists[sl].data(), (std::size_t) HS * 4) != 0) {
                    hist_ok = false;
                }
            }
            const bool nodes_ok = (got.nodes == 1u && ref.nodes == expect_seq_nodes);
            if (!hd_ok || !snap_ok || !hist_ok || !nodes_ok) {
                std::fprintf(stderr,
                    "[FAIL] PLE meta_batch T=%d cfg=%d: hd=%.3e snap=%.3e hist_ok=%d nodes=%zu(ref=%zu)\n",
                    T, cfg, max_abs_diff(got.hd, ref.hd), max_abs_diff(got.snap, ref.snap),
                    (int) hist_ok, got.nodes, ref.nodes);
                ++failures;
            }
        }
    }

    for (int sl = 0; sl < N_SLOTS; ++sl) CUDA_CHECK(cudaFree(d_slot_bufs[sl]));
    CUDA_CHECK(cudaFree(d_slot_table));
    CUDA_CHECK(cudaFree(d_meta)); CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_nk)); CUDA_CHECK(cudaFree(d_nq)); CUDA_CHECK(cudaFree(d_nc)); CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_pk)); CUDA_CHECK(cudaFree(d_hd)); CUDA_CHECK(cudaFree(d_val)); CUDA_CHECK(cudaFree(d_snap));

    if (failures == 0) {
        std::printf("[PASS] (b) Batched Stage-0 PLE T={1,4,8,12,16}: %d/%d 0-ULP checks (Hot-VRAM+UVA BF16/Q8_0 + meta_batch 96/128 -> 1 node)\n",
                    checks, checks);
    }
    return failures;
}

// =================================================================================================
// (c) Mixed (IQ2_S [22], IQ3_XXS [18]) SH9 vs unfused routed + Q8_0 shared reference
// =================================================================================================
int test_mixed_iq2s_iq3xxs_sh9(cudaStream_t s) {
    constexpr int64_t N_EMBD = 2048;
    constexpr int64_t N_FF = 512;
    constexpr int MAX_TOK = 16;
    constexpr int MAX_GROUPS = 2;
    constexpr int MAX_ENTRIES = 24;

    int failures = 0;
    int checks = 0;

    // 1) Support predicate matrix for mixed (IQ2_S=22, IQ3_XXS=18) and (18, 22)
    native_expert_set_mode(-1, 0);
    set_env_val("STRATA_EXP_MODE", nullptr);
    set_env_val("STRATA_MOE_SH9", nullptr);
    set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", nullptr);
    set_env_val("STRATA_IQ3_SH9", "0");
    set_env_val("STRATA_SH9_IQ3S", "0");
    set_env_val("STRATA_SH9_VEC128", "0");
    ++checks;
    if (native_expert_sh9_supported(22, 18, N_EMBD, N_FF)) {
        std::fprintf(stderr, "[FAIL] (22, 18) must be disabled when all SH9 opt-ins are off\n");
        ++failures;
    }

    // Live IQ3_XXS config: STRATA_SH9_IQ3S=1 + STRATA_SH9_VEC128=1 (no STRATA_IQ3_SH9, no STRATA_EXP_MODE)
    set_env_val("STRATA_SH9_IQ3S", "1");
    set_env_val("STRATA_SH9_VEC128", "1");
    ++checks;
    if (!native_expert_sh9_supported(22, 18, N_EMBD, N_FF) || !native_expert_sh9_supported(18, 22, N_EMBD, N_FF)) {
        std::fprintf(stderr, "[FAIL] (22, 18)/(18, 22) must be supported under STRATA_SH9_IQ3S=1 + STRATA_SH9_VEC128=1\n");
        ++failures;
    }

    // STRATA_IQ3_SH9=1 alone without STRATA_EXP_MODE
    set_env_val("STRATA_SH9_IQ3S", "0");
    set_env_val("STRATA_SH9_VEC128", "0");
    set_env_val("STRATA_IQ3_SH9", "1");
    ++checks;
    if (!native_expert_sh9_supported(22, 18, N_EMBD, N_FF) || !native_expert_sh9_supported(18, 22, N_EMBD, N_FF)) {
        std::fprintf(stderr, "[FAIL] (22, 18)/(18, 22) must be supported under STRATA_IQ3_SH9=1 without STRATA_EXP_MODE\n");
        ++failures;
    }

    // STRATA_SH9_VEC128=2 alone without STRATA_EXP_MODE
    set_env_val("STRATA_IQ3_SH9", "0");
    set_env_val("STRATA_SH9_VEC128", "2");
    ++checks;
    if (!native_expert_sh9_supported(22, 18, N_EMBD, N_FF)) {
        std::fprintf(stderr, "[FAIL] (22, 18) must be supported under STRATA_SH9_VEC128=2\n");
        ++failures;
    }

    // 2) Exact 0-ULP parity of native_expert_grouped_sh9 (gu=22 IQ2_S, d=18 IQ3_XXS) vs unfused reference
    std::mt19937 rng(20261223u);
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

    const NativeExpertLayout L = native_expert_layout(22, 18, N_EMBD, N_FF);
    const NativeExpertLayout L_q8 = native_expert_layout(8, 8, N_EMBD, N_FF);
    constexpr int kShift = 6;
    uint8_t *d_b0 = nullptr, *d_b1 = nullptr, *d_sh_blob = nullptr;
    CUDA_CHECK(cudaMalloc(&d_b0, L.bytes + kShift));
    CUDA_CHECK(cudaMalloc(&d_b1, L.bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_blob, L_q8.bytes));
    std::vector<uint8_t> hb0(L.bytes), hb1(L.bytes), hsh(L_q8.bytes);
    fill_quant_bytes(22, hb0.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(22, hb0.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(18, hb0.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
    fill_quant_bytes(22, hb1.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(22, hb1.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(18, hb1.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
    fill_quant_bytes(8, hsh.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, hsh.data() + L_q8.up_off, (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, hsh.data() + L_q8.down_off, (std::size_t) N_EMBD * N_FF, rng);
    CUDA_CHECK(cudaMemcpy(d_b0 + kShift, hb0.data(), L.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, hb1.data(), L.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_blob, hsh.data(), L_q8.bytes, cudaMemcpyHostToDevice));

    const uint8_t* d_sh_g = d_sh_blob;
    const uint8_t* d_sh_u = d_sh_blob + L_q8.up_off;
    const uint8_t* d_sh_d = d_sh_blob + L_q8.down_off;

    void *d_scratch = nullptr, *d_sh_hq = nullptr;
    float *d_out = nullptr, *d_sh_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, native_expert_scratch_bytes(MAX_ENTRIES, N_FF)));
    CUDA_CHECK(cudaMalloc(&d_sh_hq, (std::size_t) MAX_TOK * (N_FF / 32) * 36u));
    CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) MAX_ENTRIES * N_EMBD * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_out, (std::size_t) MAX_TOK * N_EMBD * 4));

    unsigned long long *d_grp_ptr = nullptr, *d_sh_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    int32_t *d_sh_gs = nullptr, *d_sh_ng = nullptr, *d_sh_dst = nullptr, *d_sh_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grp_ptr, MAX_GROUPS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sh_grp_ptr, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_grp_start, (MAX_GROUPS + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, MAX_ENTRIES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, MAX_ENTRIES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sh_gs, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sh_ng, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sh_dst, MAX_TOK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sh_tok, MAX_TOK * sizeof(int32_t)));

    const unsigned long long h_ptrs[2] = {
        reinterpret_cast<unsigned long long>(d_b0 + kShift),
        reinterpret_cast<unsigned long long>(d_b1),
    };
    const unsigned long long h_sh_ptr = reinterpret_cast<unsigned long long>(d_sh_blob);
    CUDA_CHECK(cudaMemcpy(d_grp_ptr, h_ptrs, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_grp_ptr, &h_sh_ptr, sizeof(unsigned long long), cudaMemcpyHostToDevice));

    struct Arm { const char* name; const char* iq3; const char* iq3s; const char* vec; };
    const Arm arms[] = {
        {"SH9_IQ3S+VEC128=1", "0", "1", "1"},
        {"IQ3_SH9=1",         "1", "0", "0"},
        {"SH9_VEC128=2",      "0", "0", "2"},
    };
    const int ntoks[] = {1, 4, 8, 12, 16};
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

        const int32_t h_sh_gs[2] = {0, ntok};
        const int32_t h_sh_ng = 1;
        std::vector<int32_t> h_sh_idx(ntok);
        for (int t = 0; t < ntok; ++t) h_sh_idx[t] = t;
        CUDA_CHECK(cudaMemcpy(d_sh_gs, h_sh_gs, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_ng, &h_sh_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_dst, h_sh_idx.data(), ntok * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_tok, h_sh_idx.data(), ntok * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Unfused baseline: routed (22, 18) + separate Q8_0 shared expert via native_expert_grouped (mode 8, no sh9/vec128)
        native_expert_set_mode(8, 0);
        set_env_val("STRATA_IQ3_SH9", "0");
        set_env_val("STRATA_SH9_IQ3S", "0");
        set_env_val("STRATA_SH9_VEC128", "0");
        CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              2, n_ent, d_xq, d_scratch, d_out, s);
        CUDA_CHECK(cudaMemsetAsync(d_sh_out, 0xff, (std::size_t) ntok * N_EMBD * 4, s));
        native_expert_grouped(L_q8, d_sh_grp_ptr, d_sh_gs, d_sh_ng, d_sh_dst, d_sh_tok,
                              1, ntok, d_xq, d_scratch, d_sh_out, s);
        // Canonical SH9 shared-expert 0-ULP reference (same Q8_0 shared weights via established (Q8_0, Q8_0) SH9)
        set_env_val("STRATA_MOE_SH9", "1");
        if (ntok > 8) set_env_val("STRATA_SH9_VEC128", "1");
        CUDA_CHECK(cudaMemsetAsync(d_sh_hq, 0xff, (std::size_t) ntok * (N_FF / 32) * 36u, s));
        std::vector<float> ref_out((std::size_t) n_ent * N_EMBD), ref_sh((std::size_t) ntok * N_EMBD);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemcpy(ref_out.data(), d_out, ref_out.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_sh.data(), d_sh_out, ref_sh.size() * 4, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemsetAsync(d_sh_out, 0xff, (std::size_t) ntok * N_EMBD * 4, s));
        if (!native_expert_grouped_sh9(L_q8, d_sh_grp_ptr, d_sh_gs, d_sh_ng, d_sh_dst, d_sh_tok,
                                       1, ntok, d_xq, d_scratch, d_out,
                                       d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, ntok, s)) {
            std::fprintf(stderr, "[FAIL] canonical (Q8_0, Q8_0) SH9 reference returned false ntok=%d\n", ntok);
            ++failures;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> ref_sh9((std::size_t) ntok * N_EMBD);
        CUDA_CHECK(cudaMemcpy(ref_sh9.data(), d_sh_out, ref_sh9.size() * 4, cudaMemcpyDeviceToHost));
        set_env_val("STRATA_MOE_SH9", nullptr);

        // Reset g_exp_mode to -1 so auto em_ok is genuinely exercised for every arm!
        native_expert_set_mode(-1, 0);
        set_env_val("STRATA_EXP_MODE", nullptr);
        for (const Arm& arm : arms) {
            set_env_val("STRATA_IQ3_SH9", arm.iq3);
            set_env_val("STRATA_SH9_IQ3S", arm.iq3s);
            set_env_val("STRATA_SH9_VEC128", arm.vec);
            CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
            CUDA_CHECK(cudaMemsetAsync(d_sh_out, 0xff, (std::size_t) ntok * N_EMBD * 4, s));
            CUDA_CHECK(cudaMemsetAsync(d_sh_hq, 0xff, (std::size_t) ntok * (N_FF / 32) * 36u, s));
            const bool ok = native_expert_grouped_sh9(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                                      2, n_ent, d_xq, d_scratch, d_out,
                                                      d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, ntok, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> got_out((std::size_t) n_ent * N_EMBD), got_sh((std::size_t) ntok * N_EMBD);
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_sh.data(), d_sh_out, got_sh.size() * 4, cudaMemcpyDeviceToHost));
            ++checks;
            const bool routed_ok = std::memcmp(got_out.data(), ref_out.data(), ref_out.size() * 4) == 0;
            const bool shared_0ulp = std::memcmp(got_sh.data(), ref_sh9.data(), ref_sh9.size() * 4) == 0;
            const float shared_unfused_diff = max_abs_diff(got_sh, ref_sh);
            const bool shared_ok = shared_0ulp && (shared_unfused_diff <= 1e-2f);
            if (!ok || !routed_ok || !shared_ok) {
                std::fprintf(stderr,
                    "[FAIL] mixed (IQ2_S, IQ3_XXS) SH9 %s ntok=%d: ok=%d routed_max=%.3e sh9_0ulp=%d(%.3e) sh_unfused=%.3e\n",
                    arm.name, ntok, (int) ok, max_abs_diff(got_out, ref_out),
                    (int) shared_0ulp, max_abs_diff(got_sh, ref_sh9), shared_unfused_diff);
                ++failures;
            }
        }
        // Also verify routed-only native_expert_grouped on mixed (IQ2_S, IQ3_XXS) under SH9_IQ3S+VEC128=1
        {
            native_expert_set_mode(8, 0);
            set_env_val("STRATA_IQ3_SH9", "0");
            set_env_val("STRATA_SH9_IQ3S", "1");
            set_env_val("STRATA_SH9_VEC128", "1");
            CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  2, n_ent, d_xq, d_scratch, d_out, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> got_routed((std::size_t) n_ent * N_EMBD);
            CUDA_CHECK(cudaMemcpy(got_routed.data(), d_out, got_routed.size() * 4, cudaMemcpyDeviceToHost));
            ++checks;
            if (std::memcmp(got_routed.data(), ref_out.data(), ref_out.size() * 4) != 0) {
                std::fprintf(stderr, "[FAIL] mixed (IQ2_S, IQ3_XXS) routed-only VEC128 ntok=%d: max=%.3e\n",
                             ntok, max_abs_diff(got_routed, ref_out));
                ++failures;
            }
        }
    }

    native_expert_set_mode(-1, 0);
    set_env_val("STRATA_IQ3_SH9", "0");
    set_env_val("STRATA_SH9_IQ3S", "0");
    set_env_val("STRATA_SH9_VEC128", "0");
    CUDA_CHECK(cudaFree(d_xf)); CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_b0)); CUDA_CHECK(cudaFree(d_b1)); CUDA_CHECK(cudaFree(d_sh_blob));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_sh_hq));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_sh_out));
    CUDA_CHECK(cudaFree(d_grp_ptr)); CUDA_CHECK(cudaFree(d_sh_grp_ptr));
    CUDA_CHECK(cudaFree(d_grp_start)); CUDA_CHECK(cudaFree(d_n_groups));
    CUDA_CHECK(cudaFree(d_ent_dst)); CUDA_CHECK(cudaFree(d_ent_tok));
    CUDA_CHECK(cudaFree(d_sh_gs)); CUDA_CHECK(cudaFree(d_sh_ng));
    CUDA_CHECK(cudaFree(d_sh_dst)); CUDA_CHECK(cudaFree(d_sh_tok));

    if (failures == 0) {
        std::printf("[PASS] (c) Mixed (IQ2_S[22], IQ3_XXS[18]) SH9 vs unfused ref: %d/%d 0-ULP checks (T={1,4,8,12,16}, +6 misaligned)\n",
                    checks, checks);
    }
    return failures;
}

}  // namespace
#endif  // STRATA_Q4_OPT

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("[SKIP] r5_dec_hc_ple_sh9_parity requires STRATA_Q4_OPT\n");
    return 77;
#else
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("[SKIP] no CUDA device available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("r5_dec_hc_ple_sh9_parity on %s (sm_%d%d, kFusedGrWideT=%d)\n",
                prop.name, prop.major, prop.minor, strata::kernels::kFusedGrWideT);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    int fails = 0;
    fails += test_soa128_hc_wide_fused(s);
    fails += test_batched_stage0_ple(s);
    fails += test_mixed_iq2s_iq3xxs_sh9(s);

    CUDA_CHECK(cudaStreamDestroy(s));
    if (fails != 0) {
        std::fprintf(stderr, "r5_dec_hc_ple_sh9_parity FAILED (%d failures)\n", fails);
        return 1;
    }
    std::printf("r5_dec_hc_ple_sh9_parity ALL PASS\n");
    return 0;
#endif
}
