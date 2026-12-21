#include "strata/core/emulate.hpp"
// src/prefill/gr_upmix_parity.cu - the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX=1)
// against the default pair (Gemm::bf16 - cuBLAS - writing `gated`, then gr_mix_r), on synthetic inputs of the model's
// shapes (N = 2560, 4 streams, K = 320).  Where cuBLAS's kernel sums K in the fused kernel's order the outputs are the
// same bits (CUDA 13.3 on an RTX 5090 from 33 tokens - the prompt path's default there); elsewhere FP32 rounding: the
// check bounds max |diff| / max |value| of `mixed`, counts the BF16 / FP16 images that differ, and measures both
// against an FP64 reference on sampled tokens (the fused one must be as close to it as cuBLAS).
//   gr_upmix_parity            the checks (T = 1 .. 32768)
//   gr_upmix_parity --bench    and the timings of the pair and the fused kernel at T = 2048 / 8192 / 32768
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/geometry.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
namespace strata::prefill {
bool gr_write_norm_rs_vec128_direct_test(float* R, const float* bo, const void* Dm, const int32_t* slot,
                                         const float* moe_w, const float* shared, const float* sg,
                                         bool fuse_combine, bool dm16, bool fuse_inj,
                                         const float* inj, int64_t inj_ld, const float* w_norm_next,
                                         const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16,
                                         float* inj_next_out, int64_t ldx, int64_t T, bool use_vec128, void* stream);
}  // namespace strata::prefill
#endif

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int HK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int C = strata::core::kCompiledGeometry.ssm_conv_channels;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// FP16 (IEEE binary16) from a float, round to nearest even; values beyond 65504 saturate (the engine's hf_sat)
uint16_t to_f16(float f) {
    f = std::fmin(std::fmax(f, -65504.0f), 65504.0f);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e < -25) return (uint16_t) sign;
    if (e < -14) {   // subnormal
        m |= 0x800000u;
        const int sh = -e - 1;   // 14 .. 24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((uint32_t) (e + 15) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}
float from_f16(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 0x400u), (int) e - 25);
    return (h & 0x8000u) ? -f : f;
}
bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(2);
    return p;
}

struct Inputs {
    int64_t T;
    bool f16;   // lo16 holds FP16 bits (the HIP FP16 prompt path); w_up stays BF16
    std::vector<uint16_t> lo16, wu;
    std::vector<float> R, rs, w;
    uint16_t *d_lo16, *d_wu;
    float *d_R, *d_rs, *d_w;
    Inputs(int64_t t, uint32_t seed, bool as_f16 = false) : T(t), f16(as_f16) {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        lo16.resize((size_t) T * LR);
        for (auto& x : lo16) x = f16 ? to_f16(nd(g) * 0.5f) : to_bf16(nd(g) * 0.5f);   // silu outputs: O(1) and below
        wu.resize((size_t) D * LR);
        for (auto& x : wu) x = to_bf16(nd(g) * 0.12f);              // gated ~ N(0, ~1): sigmoid in its live range
        R.resize((size_t) T * D);
        for (auto& x : R) x = nd(g) * 3.0f;
        rs.resize((size_t) T * HC);
        for (auto& x : rs) x = 0.2f + 0.3f * std::fabs(nd(g));
        w.resize(D);
        for (auto& x : w) x = 1.0f + 0.1f * nd(g);
        d_lo16 = dalloc<uint16_t>(lo16.size());
        d_wu = dalloc<uint16_t>(wu.size());
        d_R = dalloc<float>(R.size());
        d_rs = dalloc<float>(rs.size());
        d_w = dalloc<float>(w.size());
        cudaMemcpy(d_lo16, lo16.data(), lo16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    }
    ~Inputs() { cudaFree(d_lo16); cudaFree(d_wu); cudaFree(d_R); cudaFree(d_rs); cudaFree(d_w); }
};

struct Outputs {
    float* mixed;
    uint16_t *bf, *h;
    explicit Outputs(int64_t T) {
        mixed = dalloc<float>((size_t) T * N);
        bf = dalloc<uint16_t>((size_t) T * N);
        h = dalloc<uint16_t>((size_t) T * N);
    }
    ~Outputs() { cudaFree(mixed); cudaFree(bf); cudaFree(h); }
};

// mixed[t][d] in FP64 from the same BF16 inputs (the exact result both GPU paths round)
double exact_mixed(const Inputs& in, int64_t t, int d) {
    double s = 0.0;
    for (int c = 0; c < HC; ++c) {
        double g = 0.0;
        const int j = c * N + d;
        for (int k = 0; k < LR; ++k)
            g += (double) (in.f16 ? from_f16(in.lo16[(size_t) t * LR + k]) : from_bf16(in.lo16[(size_t) t * LR + k])) *
                 (double) from_bf16(in.wu[(size_t) j * LR + k]);
        const double x = (double) in.R[(size_t) t * D + j] * in.rs[(size_t) t * HC + c] * in.w[j];
        s += x / (1.0 + std::exp(-g));
    }
    return s / HC;
}

// f16 (HIP only): the FP16 prompt path, as Prefill::init sets it up (Gemm::set_f16_io + set_act_f16): lo16 holds FP16 bits, the pair's
// GEMM writes FP16-rounded outputs, gr_upmix runs its FP16 matrix-core variant; the bound against the pair is the FP16 output rounding.
int check(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T, uint32_t seed, bool f16 = false) {
    if (f16) { gm.set_f16_io(true); strata::prefill::set_act_f16(true); }
    struct Reset {
        bool on;
        strata::prefill::Gemm& g;
        ~Reset() { if (on) { g.set_f16_io(false); strata::prefill::set_act_f16(false); } }
    } reset{f16, gm};
    Inputs in(T, seed, f16);
    Outputs ref(T), got(T);
    gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
    strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, ref.mixed, ref.bf, T, st, ref.h);
    if (!strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, got.mixed, got.bf, got.h, T, st)) {
        std::printf("FAIL T=%lld: gr_upmix refused (needs CUDA sm_80+)\n", (long long) T);
        return 1;
    }
    if (!ck(cudaStreamSynchronize(st), "run")) return 1;
    const size_t n = (size_t) T * N;
    std::vector<float> a(n), b(n);
    std::vector<uint16_t> abf(n), bbf(n), ah(n), bh(n);
    cudaMemcpy(a.data(), ref.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), got.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost);
    double md = 0, mv = 0;
    size_t bf_diff = 0, h_diff = 0, bit_diff = 0, nonfinite = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(b[i])) ++nonfinite;
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mv = std::max(mv, (double) std::fabs(a[i]));
        bf_diff += abf[i] != bbf[i];
        h_diff += ah[i] != bh[i];
        bit_diff += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    // FP64 on sampled tokens: each path's max |error| / max |value|
    std::mt19937 g(seed ^ 0x5a5a);
    const int samples = (int) std::min<int64_t>(T, 24);
    double ea = 0, eb = 0, ev = 0;
    for (int i = 0; i < samples; ++i) {
        const int64_t t = T <= 24 ? i : (int64_t) (g() % (uint32_t) T);
        for (int d = 0; d < N; d += 37) {
            const double x = exact_mixed(in, t, d);
            ea = std::max(ea, std::fabs(a[(size_t) t * N + d] - x));
            eb = std::max(eb, std::fabs(b[(size_t) t * N + d] - x));
            ev = std::max(ev, std::fabs(x));
        }
    }
    const double rel = md / std::max(mv, 1e-30);
    const bool bad = nonfinite != 0 || rel > (f16 ? 2e-3 : 1e-5) || eb > 2.0 * ea + 1e-6 * ev;
    std::printf("%s %sT=%-6lld %s mixed max |diff| / max |value| %.2e, BF16 / FP16 images differing %.4f%% / %.4f%%; "
                "vs FP64 (sampled): cuBLAS + mix %.2e, fused %.2e\n", bad ? "FAIL" : "ok  ", f16 ? "FP16 io " : "", (long long) T,
                bit_diff == 0 && bf_diff == 0 && h_diff == 0 ? "bitwise " : "        ", rel,
                100.0 * (double) bf_diff / (double) n, 100.0 * (double) h_diff / (double) n, ea / ev, eb / ev);
    return bad ? 1 : 0;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

#if !defined(__HIPCC__)
float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int check_extra_kernels(strata::prefill::Gemm& gm, cudaStream_t st, int64_t Tmax) {
    int fails = 0;
    // 1. gr_upmix with mixed=nullptr must produce identical mixed16/mixed_h bits as mixed!=nullptr
    for (const int64_t T : {33, 128, 600, 2048}) {
        if (T > Tmax) continue;
        Inputs in(T, 303 + (uint32_t) T);
        Outputs a(T), b(T);
        if (!strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, a.mixed, a.bf, a.h, T, st) ||
            !strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, nullptr, b.bf, b.h, T, st)) {
            std::printf("SKIP upmix_null T=%lld (unsupported)\n", (long long) T);
            continue;
        }
        if (!ck(cudaStreamSynchronize(st), "upmix_null")) return fails + 1;
        std::vector<uint16_t> ab((size_t) T * N), bb((size_t) T * N), ah((size_t) T * N), bh((size_t) T * N);
        cudaMemcpy(ab.data(), a.bf, ab.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(bb.data(), b.bf, bb.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ah.data(), a.h, ah.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(bh.data(), b.h, bh.size() * 2, cudaMemcpyDeviceToHost);
        const bool ok = std::memcmp(ab.data(), bb.data(), ab.size() * 2) == 0 &&
                        std::memcmp(ah.data(), bh.data(), ah.size() * 2) == 0;
        std::printf("%s upmix_null T=%-5lld bitwise %s\n", ok ? "ok  " : "FAIL", (long long) T, ok ? "0.00e+00" : "DIFFERS");
        fails += ok ? 0 : 1;
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    // 1b. gr_upmix_xn16: bit-exact against gr_upmix on BF16-widened inputs (ldx=D and ldx=D+64) + null-mixed identity
    for (const int64_t T : {1, 33, 127, 128, 129, 256, 600, 2048, 4096}) {
        if (T > Tmax) continue;
        Inputs in(T, 404 + (uint32_t) T);
        Outputs ref(T), got(T), got_null(T), got_pad(T);
        std::vector<float> hR((size_t) T * D), hRs((size_t) T * HC), hW((size_t) D);
        cudaMemcpy(hR.data(), in.d_R, hR.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hRs.data(), in.d_rs, hRs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hW.data(), in.d_w, hW.size() * 4, cudaMemcpyDeviceToHost);
        const int64_t ldx_pad = D + 64;
        std::vector<uint16_t> hXn((size_t) T * D), hXnPad((size_t) T * ldx_pad, 0);
        std::vector<float> hRbf((size_t) T * D), hOneRs((size_t) T * HC, 1.0f), hOneW((size_t) D, 1.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int c = 0; c < HC; ++c) {
                const float rs = hRs[(size_t) t * HC + c];
                for (int d = 0; d < N; ++d) {
                    const float x = hR[(size_t) t * D + (size_t) c * N + d] * rs * hW[(size_t) c * N + d];
                    const uint16_t b = to_bf16(x);
                    hXn[(size_t) t * D + (size_t) c * N + d] = b;
                    hXnPad[(size_t) t * ldx_pad + (size_t) c * N + d] = b;
                    const uint32_t u = (uint32_t) b << 16;
                    float xf = 0.0f;
                    std::memcpy(&xf, &u, sizeof(float));
                    hRbf[(size_t) t * D + (size_t) c * N + d] = xf;
                }
            }
        }
        uint16_t* d_xn = dalloc<uint16_t>(hXn.size());
        uint16_t* d_xnp = dalloc<uint16_t>(hXnPad.size());
        float* d_Rbf = dalloc<float>(hRbf.size());
        float* d_oRs = dalloc<float>(hOneRs.size());
        float* d_oW = dalloc<float>(hOneW.size());
        cudaMemcpy(d_xn, hXn.data(), hXn.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_xnp, hXnPad.data(), hXnPad.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Rbf, hRbf.data(), hRbf.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_oRs, hOneRs.data(), hOneRs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_oW, hOneW.data(), hOneW.size() * 4, cudaMemcpyHostToDevice);
        const bool ok_call =
            strata::prefill::gr_upmix(in.d_lo16, in.d_wu, d_Rbf, d_oRs, d_oW, ref.mixed, ref.bf, ref.h, T, st) &&
            strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, D, got.mixed, got.bf, got.h, T, st) &&
            strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, D, nullptr, got_null.bf, got_null.h, T, st) &&
            strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xnp, ldx_pad, got_pad.mixed, got_pad.bf, got_pad.h, T, st);
        if (!ok_call || !ck(cudaStreamSynchronize(st), "upmix_xn16")) {
            std::printf("FAIL upmix_xn16 T=%lld call failed\n", (long long) T);
            ++fails;
        } else {
            std::vector<float> rm((size_t) T * N), gm_v((size_t) T * N), pm((size_t) T * N);
            std::vector<uint16_t> rb((size_t) T * N), gb((size_t) T * N), nb((size_t) T * N), pb((size_t) T * N);
            std::vector<uint16_t> rh((size_t) T * N), gh((size_t) T * N), nh((size_t) T * N), ph((size_t) T * N);
            cudaMemcpy(rm.data(), ref.mixed, rm.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gm_v.data(), got.mixed, gm_v.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(pm.data(), got_pad.mixed, pm.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(rb.data(), ref.bf, rb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gb.data(), got.bf, gb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(nb.data(), got_null.bf, nb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(pb.data(), got_pad.bf, pb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(rh.data(), ref.h, rh.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gh.data(), got.h, gh.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(nh.data(), got_null.h, nh.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ph.data(), got_pad.h, ph.size() * 2, cudaMemcpyDeviceToHost);
            const bool ok =
                std::memcmp(rm.data(), gm_v.data(), rm.size() * 4) == 0 &&
                std::memcmp(rm.data(), pm.data(), rm.size() * 4) == 0 &&
                std::memcmp(rb.data(), gb.data(), rb.size() * 2) == 0 &&
                std::memcmp(rb.data(), nb.data(), rb.size() * 2) == 0 &&
                std::memcmp(rb.data(), pb.data(), rb.size() * 2) == 0 &&
                std::memcmp(rh.data(), gh.data(), rh.size() * 2) == 0 &&
                std::memcmp(rh.data(), nh.data(), rh.size() * 2) == 0 &&
                std::memcmp(rh.data(), ph.data(), rh.size() * 2) == 0;
            std::printf("%s upmix_xn16 T=%-5lld bitwise %s\n", ok ? "ok  " : "FAIL", (long long) T, ok ? "0.00e+00" : "DIFFERS");
            fails += ok ? 0 : 1;
            if (T == 2048) {
                Outputs fp32_ref(T);
                if (strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, fp32_ref.mixed, fp32_ref.bf, fp32_ref.h, T, st)) {
                    cudaStreamSynchronize(st);
                    std::vector<float> fm((size_t) T * N);
                    cudaMemcpy(fm.data(), fp32_ref.mixed, fm.size() * 4, cudaMemcpyDeviceToHost);
                    double e2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < fm.size(); ++i) {
                        const double dd = (double) gm_v[i] - (double) fm[i];
                        e2 += dd * dd;
                        r2 += (double) fm[i] * (double) fm[i];
                    }
                    const double rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
                    const bool ok_rel = rel_rms <= 3e-3;
                    std::printf("%s upmix_xn16_vs_fp32R T=%-5lld rel_rms %.3e (BF16 xn16 rounding)\n",
                                ok_rel ? "ok  " : "FAIL", (long long) T, rel_rms);
                    fails += ok_rel ? 0 : 1;
                }
            }
        }
        cudaFree(d_xn); cudaFree(d_xnp); cudaFree(d_Rbf); cudaFree(d_oRs); cudaFree(d_oW);
    }
    if (std::getenv("STRATA_QWEN4_PF_LM_HC_UPMIX") == nullptr) {
        const int def_mode = strata::prefill::qwen4_pf_lm_hc_upmix_mode();
        const bool ok_def = (def_mode == 0);
        std::printf("%s qwen4_pf_lm_hc_upmix_mode default=%d\n", ok_def ? "ok  " : "FAIL", def_mode);
        fails += ok_def ? 0 : 1;
    }
    if (std::getenv("STRATA_QWEN4_PF_HC_VEC128") == nullptr) {
        const bool ok_def = !strata::core::qwen4_pf_hc_vec128_enabled();
        std::printf("%s qwen4_pf_hc_vec128_enabled default=%d\n", ok_def ? "ok  " : "FAIL", ok_def ? 0 : 1);
        fails += ok_def ? 0 : 1;
    }
    if (std::getenv("STRATA_QWEN4_PF_HC_FP8") == nullptr) {
        const int def_m = strata::core::qwen4_pf_hc_fp8_mode();
        const bool ok_def = (def_m == 0) && !strata::core::qwen4_pf_hc_fp8_enabled(2048);
        std::printf("%s qwen4_pf_hc_fp8_mode default=%d\n", ok_def ? "ok  " : "FAIL", def_m);
        fails += ok_def ? 0 : 1;
    }

    // 1c. Decoupled vec128 HC write + inline xni8 + K_GRP=256 hc_down + per-row hc_up + Gemm HC cache & VRAM guard
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        constexpr int KU_T = strata::core::kCompiledGeometry.n_expert_used;
        std::mt19937 rng_w(20261221u);
        std::normal_distribution<float> nd_w(0.0f, 1.0f);
        std::vector<uint16_t> h_wd((size_t) LR * D), h_wu((size_t) D * LR), h_win((size_t) HC * D);
        for (auto& x : h_wd) x = to_bf16(nd_w(rng_w) * 0.08f);
        for (auto& x : h_wu) x = to_bf16(nd_w(rng_w) * 0.12f);
        for (auto& x : h_win) x = to_bf16(nd_w(rng_w) * 0.08f);
        uint16_t* d_wd = dalloc<uint16_t>(h_wd.size());
        uint16_t* d_wu = dalloc<uint16_t>(h_wu.size());
        uint16_t* d_win = dalloc<uint16_t>(h_win.size());
        cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_win, h_win.data(), h_win.size() * 2, cudaMemcpyHostToDevice);

        // Cache hit/miss + tight-VRAM guard test
        const auto v_wd = gm.hc_i8_cache_bf16(d_wd, d_wd, LR, D, 64);
        const auto v_wd2 = gm.hc_i8_lookup(d_wd, LR, D, 64);
        const auto v_wu = gm.hc_i8_cache_bf16(d_wu, d_wu, D, LR, 0);
        const auto v_wu2 = gm.hc_i8_lookup(d_wu, D, LR, 0);
        const int64_t exp_bytes = (int64_t) LR * D + (D / 64) * (int64_t) LR * 4 + (int64_t) D * LR + (int64_t) D * 4;
        bool cache_ok = v_wd.valid() && v_wd2.w_i8 == v_wd.w_i8 && v_wu.valid() && v_wu2.w_i8 == v_wu.w_i8 &&
                        gm.hc_i8_cache_count() == 2 && gm.hc_i8_cache_bytes() == exp_bytes;
        {
            strata::prefill::Gemm gm_tight;
            std::string terr;
            if (gm_tight.init(st, 1024, terr)) {
                gm_tight.set_hc_i8_min_free_for_test(1ll << 50);
                const auto vt = gm_tight.hc_i8_cache_bf16(d_wd, d_wd, LR, D, 64);
                cache_ok = cache_ok && !vt.valid() && gm_tight.hc_i8_frozen() &&
                           gm_tight.hc_i8_cache_count() == 0 && gm_tight.hc_i8_cache_bytes() == 0;
            } else {
                cache_ok = false;
            }
        }
        std::printf("%s hc_i8_cache + tight_vram_guard count=%zu bytes=%lld\n",
                    cache_ok ? "ok  " : "FAIL", gm.hc_i8_cache_count(), (long long) gm.hc_i8_cache_bytes());
        fails += cache_ok ? 0 : 1;

        for (const int64_t T : {1, 17, 63, 129, 257, 2048, 3584}) {
            if (T > Tmax) continue;
            std::mt19937 rng(5050u + (uint32_t) T);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> hR((size_t) T * D), hBo((size_t) T * N), hInj((size_t) T * HC), hWn(D);
            std::vector<float> hShared((size_t) T * N), hSg((size_t) T), hMw((size_t) T * KU_T);
            const int64_t n_dm = T * KU_T;
            std::vector<int32_t> hSlot((size_t) n_dm);
            std::vector<float> hDm32((size_t) n_dm * N);
            std::vector<uint16_t> hDm16((size_t) n_dm * N);
            for (auto& x : hR) x = nd(rng) * 2.5f;
            for (auto& x : hBo) x = nd(rng) * 1.2f;
            for (auto& x : hInj) x = nd(rng) * 1.5f;
            for (auto& x : hWn) x = 1.0f + 0.1f * nd(rng);
            for (auto& x : hShared) x = nd(rng) * 0.8f;
            for (auto& x : hSg) x = nd(rng);
            for (int64_t i = 0; i < n_dm; ++i) {
                hSlot[(size_t) i] = (int32_t) ((i * 7 + 3) % n_dm);
                hMw[(size_t) i] = 0.05f + 0.1f * std::fabs(nd(rng));
            }
            for (size_t i = 0; i < hDm32.size(); ++i) {
                const float v = nd(rng) * 1.2f;
                hDm32[i] = v;
                hDm16[i] = to_f16(v);
            }

            float* d_R_ref = dalloc<float>(hR.size());
            float* d_R_got = dalloc<float>(hR.size());
            float* d_R_xni8 = dalloc<float>(hR.size());
            uint16_t* d_R16_ref = dalloc<uint16_t>(hR.size());
            uint16_t* d_R16_xni8 = dalloc<uint16_t>(hR.size());
            float* d_bo = dalloc<float>(hBo.size());
            float* d_inj = dalloc<float>(hInj.size());
            float* d_wn = dalloc<float>(hWn.size());
            float* d_shared = dalloc<float>(hShared.size());
            float* d_sg = dalloc<float>(hSg.size());
            float* d_mw = dalloc<float>(hMw.size());
            int32_t* d_slot = dalloc<int32_t>(hSlot.size());
            float* d_dm32 = dalloc<float>(hDm32.size());
            uint16_t* d_dm16 = dalloc<uint16_t>(hDm16.size());
            float* d_rs_ref = dalloc<float>((size_t) T * HC);
            float* d_rs_got = dalloc<float>((size_t) T * HC);
            float* d_rs_xni8 = dalloc<float>((size_t) T * HC);
            float* d_rs_r16 = dalloc<float>((size_t) T * HC);
            uint16_t* d_xn_ref = dalloc<uint16_t>((size_t) T * D);
            uint16_t* d_xn_got = dalloc<uint16_t>((size_t) T * D);
            uint16_t* d_xn_alias = dalloc<uint16_t>((size_t) T * D);
            float* d_inj_ref = dalloc<float>((size_t) T * HC);
            float* d_inj_got = dalloc<float>((size_t) T * HC);
            float* d_inj_xni8 = dalloc<float>((size_t) T * HC);
            float* d_lo_ref = dalloc<float>((size_t) T * LR);
            float* d_lo_scratch = dalloc<float>((size_t) T * LR);
            uint16_t* d_lo16_ref = dalloc<uint16_t>((size_t) T * LR);
            uint16_t* d_lo16_i8 = dalloc<uint16_t>((size_t) T * LR);
            uint16_t* d_lo16_i8_q = dalloc<uint16_t>((size_t) T * LR);
            float* d_gated_ref = dalloc<float>((size_t) T * D);
            Outputs out_ref(T), out_i8(T), out_i8_null(T), out_i8_r16(T);

            cudaMemcpy(d_bo, hBo.data(), hBo.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_inj, hInj.data(), hInj.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_wn, hWn.data(), hWn.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_shared, hShared.data(), hShared.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sg, hSg.data(), hSg.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_mw, hMw.data(), hMw.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_slot, hSlot.data(), hSlot.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_dm32, hDm32.data(), hDm32.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_dm16, hDm16.data(), hDm16.size() * 2, cudaMemcpyHostToDevice);

            const size_t sx_off = ((size_t) T * (size_t) D + 255u) & ~(size_t) 255u;
            int8_t* const d_xn_i8 = reinterpret_cast<int8_t*>(d_xn_alias);
            float* const d_xn_sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_xn_alias) + sx_off);

            auto rel_rms_f = [](const std::vector<float>& a, const std::vector<float>& b, size_t& nans) -> double {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++nans; continue; }
                    const double d = (double) a[i] - (double) b[i];
                    num += d * d;
                    den += (double) b[i] * (double) b[i];
                }
                return std::sqrt(num / std::max(den, 1e-30));
            };

            // (a) Verify vec128 decoupled HC write vs baseline across bo / combine_f32 / combine_f16
            double max_v128_err = 0.0;
            size_t v128_nans = 0;
            for (int mode = 0; mode < 3; ++mode) {
                const bool fc = (mode > 0);
                const bool dm16 = (mode == 2);
                const void* dm_p = dm16 ? (const void*) d_dm16 : (const void*) d_dm32;
                cudaMemcpy(d_R_ref, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_R_got, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                bool ok_c = strata::prefill::gr_write_norm_rs_vec128_direct_test(
                                d_R_ref, d_bo, dm_p, d_slot, d_mw, d_shared, d_sg, fc, dm16, true,
                                d_inj, HC, d_wn, d_win, 1e-6f, d_rs_ref, d_xn_ref, d_inj_ref, D, T, false, st) &&
                            strata::prefill::gr_write_norm_rs_vec128_direct_test(
                                d_R_got, d_bo, dm_p, d_slot, d_mw, d_shared, d_sg, fc, dm16, true,
                                d_inj, HC, d_wn, d_win, 1e-6f, d_rs_got, d_xn_got, d_inj_got, D, T, true, st);
                if (!ok_c || !ck(cudaStreamSynchronize(st), "vec128_parity")) { ++fails; break; }
                std::vector<float> rr(hR.size()), rg(hR.size()), ir((size_t) T * HC), ig((size_t) T * HC);
                cudaMemcpy(rr.data(), d_R_ref, rr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rg.data(), d_R_got, rg.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ig.data(), d_inj_got, ig.size() * 4, cudaMemcpyDeviceToHost);
                max_v128_err = std::max(max_v128_err, rel_rms_f(rg, rr, v128_nans));
                max_v128_err = std::max(max_v128_err, rel_rms_f(ig, ir, v128_nans));

                // (b) Inline xni8 writer (FP32 R + scaled-FP16 R16)
                cudaMemcpy(d_R_xni8, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                strata::prefill::gr_f32_to_r16(d_R_xni8, d_R16_xni8, T * D, st);
                bool ok_x = false, ok_r16 = false;
                if (mode == 0) {
                    ok_x = strata::prefill::gr_write_norm_rs_vec128_inject_xni8(
                        d_R_xni8, d_bo, d_inj, HC, d_wn, d_win, 1e-6f, d_rs_xni8, d_xn_i8, d_xn_sx, d_inj_xni8, T, st);
                    ok_r16 = strata::prefill::gr_write_norm_rs_r16_vec128_inject_xni8(
                        d_R16_xni8, d_bo, d_inj, HC, d_wn, d_win, 1e-6f, d_rs_r16, d_xn_i8, d_xn_sx, d_inj_got, T, st);
                } else if (mode == 1) {
                    ok_x = strata::prefill::gr_combine_f32_write_norm_rs_vec128_inject_xni8(
                        d_R_xni8, d_dm32, d_slot, d_mw, d_shared, d_sg, d_inj, HC, d_wn, d_win, 1e-6f,
                        d_rs_xni8, d_xn_i8, d_xn_sx, d_inj_xni8, T, st);
                    ok_r16 = strata::prefill::gr_combine_f32_write_norm_rs_r16_vec128_inject_xni8(
                        d_R16_xni8, d_dm32, d_slot, d_mw, d_shared, d_sg, d_inj, HC, d_wn, d_win, 1e-6f,
                        d_rs_r16, d_xn_i8, d_xn_sx, d_inj_got, T, st);
                } else {
                    ok_x = strata::prefill::gr_combine_f16_write_norm_rs_vec128_inject_xni8(
                        d_R_xni8, d_dm16, d_slot, d_mw, d_shared, d_sg, d_inj, HC, d_wn, d_win, 1e-6f,
                        d_rs_xni8, d_xn_i8, d_xn_sx, d_inj_xni8, T, st);
                    ok_r16 = strata::prefill::gr_combine_f16_write_norm_rs_r16_vec128_inject_xni8(
                        d_R16_xni8, d_dm16, d_slot, d_mw, d_shared, d_sg, d_inj, HC, d_wn, d_win, 1e-6f,
                        d_rs_r16, d_xn_i8, d_xn_sx, d_inj_got, T, st);
                }
                if (!ok_x || !ok_r16 || !ck(cudaStreamSynchronize(st), "xni8_write")) { ++fails; break; }
                std::vector<float> rx(hR.size()), ix((size_t) T * HC);
                cudaMemcpy(rx.data(), d_R_xni8, rx.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ix.data(), d_inj_xni8, ix.size() * 4, cudaMemcpyDeviceToHost);
                max_v128_err = std::max(max_v128_err, rel_rms_f(rx, rr, v128_nans));
                max_v128_err = std::max(max_v128_err, rel_rms_f(ix, ir, v128_nans));
            }

            // (c) End-to-end hc_down (inline xni8 AND hc_quantize_x_bf16_kgrp64) + hc_up (FP32 R, null mixed, R16)
            cudaMemcpy(d_R_xni8, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
            strata::prefill::gr_write_norm_rs_vec128_inject_xni8(
                d_R_xni8, d_bo, d_inj, HC, d_wn, d_win, 1e-6f, d_rs_xni8, d_xn_i8, d_xn_sx, d_inj_xni8, T, st);
            // Reference BF16 path
            cudaMemcpy(d_R_ref, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
            strata::prefill::gr_write_norm_rs_vec128_direct_test(
                d_R_ref, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, true,
                d_inj, HC, d_wn, d_win, 1e-6f, d_rs_ref, d_xn_ref, d_inj_ref, D, T, true, st);
            gm.bf16(d_xn_ref, d_wd, d_lo_ref, T, LR, D);
            strata::prefill::gr_silu(d_lo_ref, d_lo16_ref, T, st);
            gm.bf16(d_lo16_ref, d_wu, d_gated_ref, T, D, LR);
            strata::prefill::gr_mix_r(d_R_ref, d_rs_ref, d_wn, d_gated_ref, out_ref.mixed, out_ref.bf, T, st, out_ref.h);

            // Fast INT8 hc_down from inline xni8
            bool ok_down = strata::prefill::gr_down_silu_i8_kgrp64(
                d_xn_i8, d_xn_sx, T, v_wd.w_i8, v_wd.scale_w, d_lo16_i8, T, st);
            // Fast INT8 hc_down from BF16 xn16 via Gemm::hc_quantize_x_bf16_kgrp64
            const int8_t* qx = nullptr;
            const float* qsx = nullptr;
            bool ok_down_q = gm.hc_quantize_x_bf16_kgrp64(d_xn_ref, T, D, D, qx, qsx) &&
                             strata::prefill::gr_down_silu_i8_kgrp64(qx, qsx, T, v_wd.w_i8, v_wd.scale_w, d_lo16_i8_q, T, st);
            // Fast INT8 hc_up (FP32 R, null mixed, and scaled-FP16 R16)
            strata::prefill::gr_f32_to_r16(d_R_ref, d_R16_ref, T * D, st);
            bool ok_up =
                strata::prefill::gr_upmix_i8_per_row(d_lo16_ref, d_lo_scratch, v_wu.w_i8, v_wu.scale_w,
                                                     d_R_ref, false, d_rs_ref, d_wn, out_i8.mixed, out_i8.bf, out_i8.h, T, st) &&
                strata::prefill::gr_upmix_i8_per_row(d_lo16_ref, d_lo_scratch, v_wu.w_i8, v_wu.scale_w,
                                                     d_R_ref, false, d_rs_ref, d_wn, nullptr, out_i8_null.bf, out_i8_null.h, T, st) &&
                strata::prefill::gr_upmix_i8_per_row(d_lo16_ref, d_lo_scratch, v_wu.w_i8, v_wu.scale_w,
                                                     d_R16_ref, true, d_rs_ref, d_wn, out_i8_r16.mixed, out_i8_r16.bf, out_i8_r16.h, T, st);
            if (!ok_down || !ok_down_q || !ok_up || !ck(cudaStreamSynchronize(st), "hc_i8_chain")) {
                std::printf("FAIL hc_i8 T=%lld launch failed (down=%d down_q=%d up=%d)\n",
                            (long long) T, (int) ok_down, (int) ok_down_q, (int) ok_up);
                ++fails;
            } else {
                std::vector<uint16_t> lo_r((size_t) T * LR), lo_g((size_t) T * LR), lo_q((size_t) T * LR);
                cudaMemcpy(lo_r.data(), d_lo16_ref, lo_r.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(lo_g.data(), d_lo16_i8, lo_g.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(lo_q.data(), d_lo16_i8_q, lo_q.size() * 2, cudaMemcpyDeviceToHost);
                std::vector<float> fl_r(lo_r.size()), fl_g(lo_g.size()), fl_q(lo_q.size());
                for (size_t i = 0; i < lo_r.size(); ++i) {
                    fl_r[i] = from_bf16(lo_r[i]);
                    fl_g[i] = from_bf16(lo_g[i]);
                    fl_q[i] = from_bf16(lo_q[i]);
                }
                std::vector<float> mr((size_t) T * N), mg((size_t) T * N), mg16((size_t) T * N);
                std::vector<uint16_t> gbf((size_t) T * N), nbf((size_t) T * N), gh((size_t) T * N), nh((size_t) T * N);
                cudaMemcpy(mr.data(), out_ref.mixed, mr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(mg.data(), out_i8.mixed, mg.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(mg16.data(), out_i8_r16.mixed, mg16.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gbf.data(), out_i8.bf, gbf.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(nbf.data(), out_i8_null.bf, nbf.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gh.data(), out_i8.h, gh.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(nh.data(), out_i8_null.h, nh.size() * 2, cudaMemcpyDeviceToHost);
                size_t i8_nans = 0;
                const double rel_down = rel_rms_f(fl_g, fl_r, i8_nans);
                const double rel_down_q = rel_rms_f(fl_q, fl_r, i8_nans);
                const double rel_up = rel_rms_f(mg, mr, i8_nans);
                const double rel_up16 = rel_rms_f(mg16, mr, i8_nans);
                const bool null_eq = (std::memcmp(gbf.data(), nbf.data(), gbf.size() * 2) == 0) &&
                                     (std::memcmp(gh.data(), nh.data(), gh.size() * 2) == 0);
                const bool ok_all = (v128_nans == 0) && (max_v128_err < 1e-5) && (i8_nans == 0) &&
                                    (rel_down < 0.01) && (rel_down_q < 0.01) &&
                                    (rel_up < 0.01) && (rel_up16 < 0.01) && null_eq;
                std::printf("%s hc_i8_kgrp64 T=%-5lld vec128=%.2e down=%.4f down_q=%.4f up=%.4f up_r16=%.4f null_eq=%d nans=%zu\n",
                            ok_all ? "ok  " : "FAIL", (long long) T, max_v128_err,
                            rel_down, rel_down_q, rel_up, rel_up16, (int) null_eq, v128_nans + i8_nans);
                fails += ok_all ? 0 : 1;
            }
            cudaFree(d_R_ref); cudaFree(d_R_got); cudaFree(d_R_xni8);
            cudaFree(d_R16_ref); cudaFree(d_R16_xni8);
            cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_wn);
            cudaFree(d_shared); cudaFree(d_sg); cudaFree(d_mw);
            cudaFree(d_slot); cudaFree(d_dm32); cudaFree(d_dm16);
            cudaFree(d_rs_ref); cudaFree(d_rs_got); cudaFree(d_rs_xni8); cudaFree(d_rs_r16);
            cudaFree(d_xn_ref); cudaFree(d_xn_got); cudaFree(d_xn_alias);
            cudaFree(d_inj_ref); cudaFree(d_inj_got); cudaFree(d_inj_xni8);
            cudaFree(d_lo_ref); cudaFree(d_lo_scratch);
            cudaFree(d_lo16_ref); cudaFree(d_lo16_i8); cudaFree(d_lo16_i8_q); cudaFree(d_gated_ref);
        }
        cudaFree(d_wd); cudaFree(d_wu); cudaFree(d_win);
        // (d) Divergent partial-warp coverage for bf16_per_kgrp64_quantize_i8_kernel:
        // R=3, K=64, ldx=66 puts aligned (can_vec=1), unaligned (can_vec=0), and exited (sg>=3)
        // 8-lane sub-warps in the same 32-lane warp.
        struct DivCfg { int64_t R, K, L; };
        for (const DivCfg cfg : {DivCfg{1, 64, 64}, DivCfg{3, 64, 64}, DivCfg{3, 64, 66}, DivCfg{5, 128, 130}}) {
            const int64_t Rq = cfg.R, Kq = cfg.K, Lq = cfg.L;
            const int64_t n_grp = Kq / 64;
            std::mt19937 gq(777 + (uint32_t) (Rq * 13 + Lq));
            std::normal_distribution<float> ndq(0.0f, 1.5f);
            std::vector<uint16_t> hx((size_t) Rq * (size_t) Lq, 0);
            for (int64_t r = 0; r < Rq; ++r)
                for (int64_t k = 0; k < Kq; ++k) hx[(size_t) r * (size_t) Lq + (size_t) k] = to_bf16(ndq(gq));
            uint16_t* d_xq = dalloc<uint16_t>(hx.size());
            cudaMemcpy(d_xq, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
            const int8_t* qx = nullptr;
            const float* qsx = nullptr;
            bool ok_q = gm.hc_quantize_x_bf16_kgrp64(d_xq, Rq, Kq, Lq, qx, qsx) &&
                        ck(cudaStreamSynchronize(st), "kgrp64_div");
            int q_bad = ok_q ? 0 : 1;
            if (ok_q) {
                std::vector<int8_t> got_q((size_t) Rq * (size_t) Kq);
                std::vector<float> got_s((size_t) Rq * (size_t) n_grp);
                cudaMemcpy(got_q.data(), qx, got_q.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(got_s.data(), qsx, got_s.size() * 4, cudaMemcpyDeviceToHost);
                for (int64_t r = 0; r < Rq; ++r) {
                    for (int64_t g = 0; g < n_grp; ++g) {
                        float gmax = 0.0f;
                        for (int i = 0; i < 64; ++i)
                            gmax = std::max(gmax, std::fabs(from_bf16(hx[(size_t) r * (size_t) Lq + (size_t) g * 64 + i])));
                        const float exp_s = gmax * (1.0f / 127.0f);
                        const float got_sv = got_s[(size_t) g * (size_t) Rq + (size_t) r];
                        if (!std::isfinite(got_sv) || std::fabs(got_sv - exp_s) > 1e-6f * std::max(1.0f, exp_s)) ++q_bad;
                        const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
                        for (int i = 0; i < 64; ++i) {
                            const float xf = from_bf16(hx[(size_t) r * (size_t) Lq + (size_t) g * 64 + i]);
                            const int exp_i = std::max(-127, std::min(127, (int) std::nearbyint(xf * inv)));
                            const int got_i = (int) got_q[(size_t) r * (size_t) Kq + (size_t) g * 64 + i];
                            if (std::abs(got_i - exp_i) > 1) ++q_bad;
                        }
                    }
                }
            }
            std::printf("%s kgrp64_div R=%lld K=%lld ldx=%lld mismatches=%d\n",
                        q_bad == 0 ? "ok  " : "FAIL", (long long) Rq, (long long) Kq, (long long) Lq, q_bad);
            fails += q_bad ? 1 : 0;
            cudaFree(d_xq);
        }
    }
#endif
    // 2. bf16_dot_rows parity vs cuBLAS and FP64
    for (const int64_t T : {1, 7, 33, 513, 2048}) {
        if (T > Tmax) continue;
        std::mt19937 g(707 + (uint32_t) T);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> x((size_t) T * N), w((size_t) N);
        for (auto& v : x) v = to_bf16(nd(g));
        for (auto& v : w) v = to_bf16(nd(g) * 0.25f);
        uint16_t *d_x = dalloc<uint16_t>(x.size()), *d_w = dalloc<uint16_t>(w.size());
        float *d_ref = dalloc<float>((size_t) T), *d_got = dalloc<float>((size_t) T);
        cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        gm.bf16(d_x, d_w, d_ref, T, 1, N);
        if (!strata::prefill::bf16_dot_rows(d_x, d_w, d_got, T, st)) {
            std::printf("FAIL bf16_dot_rows T=%lld refused\n", (long long) T);
            ++fails;
            cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_got);
            continue;
        }
        if (!ck(cudaStreamSynchronize(st), "bf16_dot_rows")) {
            cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_got);
            return fails + 1;
        }
        std::vector<float> a((size_t) T), b((size_t) T);
        cudaMemcpy(a.data(), d_ref, a.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_got, b.size() * 4, cudaMemcpyDeviceToHost);
        double md = 0, mv = 0, ef = 0;
        size_t nonfinite = 0;
        for (int64_t t = 0; t < T; ++t) {
            if (!std::isfinite(b[t])) ++nonfinite;
            md = std::max(md, std::fabs((double) a[t] - b[t]));
            mv = std::max(mv, std::fabs((double) a[t]));
            double acc = 0.0;
            for (int d = 0; d < N; ++d) acc += (double) from_bf16(x[(size_t) t * N + d]) * (double) from_bf16(w[d]);
            ef = std::max(ef, std::fabs((double) b[t] - acc));
        }
        const double rel = md / std::max(mv, 1e-30);
        const bool bad = nonfinite != 0 || rel > 1e-5 || ef / std::max(mv, 1e-30) > 1e-5;
        std::printf("%s bf16_dot_rows T=%-5lld vs cuBLAS %.2e vs FP64 %.2e\n",
                    bad ? "FAIL" : "ok  ", (long long) T, rel, ef / std::max(mv, 1e-30));
        fails += bad ? 1 : 0;
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_got);
    }
    // 3. gdn_conv (gdn_conv_l2_reg_kernel) parity vs exact FP64 CPU conv+SiLU+L2
    for (const int64_t T : {65, 127, 128, 129, 257}) {
        if (T > Tmax) continue;
        std::mt19937 g(909 + (uint32_t) T);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hist((size_t) C * 3), qkv((size_t) T * C), w((size_t) C * 4);
        for (auto& v : hist) v = nd(g);
        for (auto& v : qkv) v = nd(g);
        for (auto& v : w) v = nd(g) * 0.3f;
        float *d_hist = dalloc<float>(hist.size()), *d_qkv = dalloc<float>(qkv.size()),
              *d_w = dalloc<float>(w.size()), *d_h = dalloc<float>((size_t) T * C);
        cudaMemcpy(d_hist, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qkv, qkv.data(), qkv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        const float eps = 1e-6f;
        strata::prefill::gdn_conv(d_hist, d_qkv, d_w, d_h, T, eps, st);
        if (!ck(cudaStreamSynchronize(st), "gdn_conv")) {
            cudaFree(d_hist); cudaFree(d_qkv); cudaFree(d_w); cudaFree(d_h);
            return fails + 1;
        }
        std::vector<float> got_h((size_t) T * C), got_hist(hist.size());
        cudaMemcpy(got_h.data(), d_h, got_h.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_hist.data(), d_hist, got_hist.size() * 4, cudaMemcpyDeviceToHost);
        double md = 0, mv = 0;
        size_t hist_diff = 0, nonfinite = 0;
        for (int c = 0; c < C; ++c)
            for (int k = 0; k < 3; ++k) {
                const int64_t t = T - 3 + k;
                const float exp_v = t >= 0 ? qkv[(size_t) t * C + c] : hist[(size_t) c * 3 + (size_t) (t + 3)];
                if (std::memcmp(&exp_v, &got_hist[(size_t) c * 3 + k], 4) != 0) ++hist_diff;
            }
        for (int64_t t = 0; t < T; ++t) {
            for (int head = 0; head < C / S; ++head) {
                double o[S], ss = 0.0;
                for (int i = 0; i < S; ++i) {
                    const int c = head * S + i;
                    auto inp = [&](int64_t tt) -> double { return tt >= 0 ? qkv[(size_t) tt * C + c] : hist[(size_t) c * 3 + (size_t) (tt + 3)]; };
                    const double s = inp(t - 3) * w[c * 4 + 0] + inp(t - 2) * w[c * 4 + 1] +
                                     inp(t - 1) * w[c * 4 + 2] + inp(t) * w[c * 4 + 3];
                    o[i] = s / (1.0 + std::exp(-s));
                    ss += o[i] * o[i];
                }
                const double rn = head < 2 * HK ? 1.0 / std::sqrt(ss + eps) : 1.0;
                for (int i = 0; i < S; ++i) {
                    const float gv = got_h[(size_t) t * C + head * S + i];
                    if (!std::isfinite(gv)) ++nonfinite;
                    const double ev = o[i] * rn;
                    md = std::max(md, std::fabs((double) gv - ev));
                    mv = std::max(mv, std::fabs(ev));
                }
            }
        }
        const double rel = md / std::max(mv, 1e-30);
        const bool bad = nonfinite != 0 || hist_diff != 0 || rel > 1e-5;
        std::printf("%s gdn_conv T=%-5lld vs FP64 %.2e hist_diff=%zu\n",
                    bad ? "FAIL" : "ok  ", (long long) T, rel, hist_diff);
        fails += bad ? 1 : 0;
        cudaFree(d_hist); cudaFree(d_qkv); cudaFree(d_w); cudaFree(d_h);
    }
    return fails;
}

void bench_extra(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time_med = [&](auto&& fn) -> float {
        std::vector<float> ts;
        for (int i = 0; i < 23; ++i) {
            cudaEventRecord(e0, st);
            fn();
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (i >= 3) ts.push_back(ms);
        }
        return median_ms(ts);
    };
    Inputs in(T, 11);
    Outputs o(T);
    float* d_sg = dalloc<float>((size_t) T);
    uint16_t* d_wgi = dalloc<uint16_t>((size_t) N);
    cudaMemset(d_wgi, 0x3b, (size_t) N * 2);
    const float t_up_full = time_med([&] { strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, o.mixed, o.bf, o.h, T, st); });
    const float t_up_null = time_med([&] { strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, nullptr, o.bf, o.h, T, st); });
    const float t_sg_ref  = time_med([&] { gm.bf16(o.bf, d_wgi, d_sg, T, 1, N); });
    const float t_sg_dot  = time_med([&] { strata::prefill::bf16_dot_rows(o.bf, d_wgi, d_sg, T, st); });
    std::printf("  T=%-6lld upmix: full %.3f / null %.3f ms (%.2fx) | sg: cublas %.3f / dot %.3f ms (%.2fx)\n",
                (long long) T, t_up_full, t_up_null, t_up_full / t_up_null,
                t_sg_ref, t_sg_dot, t_sg_ref / t_sg_dot);
#ifdef STRATA_Q4_OPT
    {
        const int64_t ldx_pad = D + 64;
        uint16_t* d_xn = dalloc<uint16_t>((size_t) T * ldx_pad);
        float* d_bo = dalloc<float>((size_t) T * N);
        float* d_inj = dalloc<float>((size_t) T * HC);
        float* d_inj_next = dalloc<float>((size_t) T * HC);
        uint16_t* d_win = dalloc<uint16_t>((size_t) HC * D);
        float* d_gated = dalloc<float>((size_t) T * D);
        cudaMemset(d_xn, 0x3b, (size_t) T * ldx_pad * 2);
        cudaMemset(d_bo, 0x3c, (size_t) T * N * 4);
        cudaMemset(d_inj, 0x3c, (size_t) T * HC * 4);
        cudaMemset(d_win, 0x3b, (size_t) HC * D * 2);
        const float t_unfused = time_med([&] {
            gm.bf16(in.d_lo16, in.d_wu, d_gated, T, D, LR);
            strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, d_gated, o.mixed, o.bf, T, st, o.h);
        });
        const float t_xn_full = time_med([&] { strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, D, o.mixed, o.bf, o.h, T, st); });
        const float t_xn_null = time_med([&] { strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, D, nullptr, o.bf, o.h, T, st); });
        const float t_xn_pad_null = time_med([&] { strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, ldx_pad, nullptr, o.bf, o.h, T, st); });
        const float t_wn_inj = time_med([&] {
            strata::prefill::gr_write_norm_rs_inject(in.d_R, d_bo, d_inj, HC, in.d_w, d_win, 1e-6f, in.d_rs, d_xn, d_inj_next, T, st, nullptr, ldx_pad, false);
        });
        const float t_chain_unfused = time_med([&] {
            strata::prefill::gr_write_norm_rs_inject(in.d_R, d_bo, d_inj, HC, in.d_w, d_win, 1e-6f, in.d_rs, d_xn, d_inj_next, T, st, nullptr, ldx_pad, false);
            gm.bf16(in.d_lo16, in.d_wu, d_gated, T, D, LR);
            strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, d_gated, o.mixed, o.bf, T, st, o.h);
        });
        const float t_chain_upmix = time_med([&] {
            strata::prefill::gr_write_norm_rs_inject(in.d_R, d_bo, d_inj, HC, in.d_w, d_win, 1e-6f, in.d_rs, d_xn, d_inj_next, T, st, nullptr, ldx_pad, false);
            strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, nullptr, o.bf, o.h, T, st);
        });
        const float t_chain_xn16 = time_med([&] {
            strata::prefill::gr_write_norm_rs_inject(in.d_R, d_bo, d_inj, HC, in.d_w, d_win, 1e-6f, in.d_rs, d_xn, d_inj_next, T, st, nullptr, ldx_pad, false);
            strata::prefill::gr_upmix_xn16(in.d_lo16, in.d_wu, d_xn, ldx_pad, nullptr, o.bf, o.h, T, st);
        });
        std::printf("  T=%-6lld unfused %.3f ms | upmix_xn16: full %.3f (%.2fx vs upmix) / null %.3f (%.2fx vs upmix_null, %.2fx vs unfused) / pad_null %.3f ms\n",
                    (long long) T, t_unfused, t_xn_full, t_up_full / t_xn_full, t_xn_null,
                    t_up_null / t_xn_null, t_unfused / t_xn_null, t_xn_pad_null);
        std::printf("  T=%-6lld wn_inj %.3f ms | chain(wn_inj+read): unfused %.3f / upmix_null %.3f (%.2fx) / xn16_null %.3f ms (%.2fx vs unfused, %.2fx vs upmix)\n",
                    (long long) T, t_wn_inj, t_chain_unfused, t_chain_upmix, t_chain_unfused / t_chain_upmix,
                    t_chain_xn16, t_chain_unfused / t_chain_xn16, t_chain_upmix / t_chain_xn16);
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            uint16_t* d_wd_b = dalloc<uint16_t>((size_t) LR * D);
            float* d_lo_b = dalloc<float>((size_t) T * LR);
            uint16_t* d_lo16_b = dalloc<uint16_t>((size_t) T * LR);
            uint16_t* d_R16_b = dalloc<uint16_t>((size_t) T * D);
            cudaMemset(d_wd_b, 0x3b, (size_t) LR * D * 2);
            strata::prefill::gr_f32_to_r16(in.d_R, d_R16_b, T * D, st);
            const auto b_wd = gm.hc_i8_cache_bf16(d_wd_b, d_wd_b, LR, D, 64);
            const auto b_wu = gm.hc_i8_cache_bf16(in.d_wu, in.d_wu, D, LR, 0);
            if (b_wd.valid() && b_wu.valid()) {
                const size_t sx_off = ((size_t) T * (size_t) D + 255u) & ~(size_t) 255u;
                int8_t* const d_xi8 = reinterpret_cast<int8_t*>(d_xn);
                float* const d_xsx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_xn) + sx_off);
                const float t_dn_bf16 = time_med([&] {
                    gm.bf16(d_xn, d_wd_b, d_lo_b, T, LR, D);
                    strata::prefill::gr_silu(d_lo_b, d_lo16_b, T, st);
                });
                const float t_dn_i8 = time_med([&] {
                    strata::prefill::gr_down_silu_i8_kgrp64(d_xi8, d_xsx, T, b_wd.w_i8, b_wd.scale_w, d_lo16_b, T, st);
                });
                const float t_up_i8_null = time_med([&] {
                    strata::prefill::gr_upmix_i8_per_row(in.d_lo16, d_lo_b, b_wu.w_i8, b_wu.scale_w,
                                                         in.d_R, false, in.d_rs, in.d_w, nullptr, o.bf, o.h, T, st);
                });
                const float t_up_i8_r16_null = time_med([&] {
                    strata::prefill::gr_upmix_i8_per_row(in.d_lo16, d_lo_b, b_wu.w_i8, b_wu.scale_w,
                                                         d_R16_b, true, in.d_rs, in.d_w, nullptr, o.bf, o.h, T, st);
                });
                const float t_wn_xni8 = time_med([&] {
                    strata::prefill::gr_write_norm_rs_vec128_inject_xni8(
                        in.d_R, d_bo, d_inj, HC, in.d_w, d_win, 1e-6f, in.d_rs, d_xi8, d_xsx, d_inj_next, T, st);
                });
                std::printf("  T=%-6lld HC INT8: down_bf16+silu %.3f -> down_i8 %.3f ms (%.2fx) | up_bf16_null %.3f -> up_i8_null %.3f (%.2fx) / r16 %.3f ms (%.2fx) | wn_xni8 %.3f ms\n",
                            (long long) T, t_dn_bf16, t_dn_i8, t_dn_bf16 / t_dn_i8,
                            t_up_null, t_up_i8_null, t_up_null / t_up_i8_null,
                            t_up_i8_r16_null, t_up_null / t_up_i8_r16_null, t_wn_xni8);
            }
            cudaFree(d_wd_b); cudaFree(d_lo_b); cudaFree(d_lo16_b); cudaFree(d_R16_b);
        }
        cudaFree(d_xn); cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_inj_next); cudaFree(d_win); cudaFree(d_gated);
    }
#endif
    cudaFree(d_sg); cudaFree(d_wgi);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}
#endif

void bench(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T) {
    Inputs in(T, 7);
    Outputs o(T);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> tp, tg, tm, tf;
    for (int i = 0; i < 23; ++i) {
        const bool fused_first = i & 1;   // alternate which runs first
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == fused_first) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, o.mixed, o.bf, o.h, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 3) tf.push_back(ms);
            } else {
                cudaEvent_t em;
                cudaEventCreate(&em);
                cudaEventRecord(e0, st);
                gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
                cudaEventRecord(em, st);
                strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, o.mixed, o.bf, T, st, o.h);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msg;
                cudaEventElapsedTime(&ms, e0, e1);
                cudaEventElapsedTime(&msg, e0, em);
                if (i >= 3) { tp.push_back(ms); tg.push_back(msg); tm.push_back(ms - msg); }
                cudaEventDestroy(em);
            }
        }
    }
    const float p = median(tp), f = median(tf);
    // the fused kernel's bytes: R and the outputs (FP32 + 3 x 16-bit), lo16 and w_up once
    const double bytes = (double) T * D * 4 + (double) T * N * (4 + 6) + (double) T * LR * 2 + (double) D * LR * 2;
    std::printf("  T=%-6lld default pair %.3f ms (up GEMM %.3f + gr_mix_r %.3f) | fused %.3f ms: %.2fx  "
                "(fused: %.0f GB/s of its bytes, %.0f TFLOPS of its GEMM)\n", (long long) T, p, median(tg), median(tm),
                f, p / f, bytes / f / 1e6, 2.0 * T * D * LR / f / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    {   // the fused read is sm_80+ (cp.async, BF16 mma): an older card has nothing to compare
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            std::printf("gr_upmix_parity: no CUDA device, skipped\n");
            return 77;
        }
#if defined(__HIPCC__)
        cudaDeviceProp prop;   // HIP: the gfx11 matrix-core kernel (gr_upmix refuses every other architecture)
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
            std::printf("gr_upmix_parity: not a gfx11 device, skipped\n");
            return 77;
        }
#else
        major = strata::cc_major_of(major);
        if (major < 8) { std::printf("gr_upmix_parity: sm_%d0, the fused read needs sm_80+: skipped\n", major); return 77; }
#endif
    }
    bool do_bench = false;
    int64_t Tmax = 32768;   // --max-t N: smaller sizes only (an iGPU that shares its memory: 2,048 tokens need about 0.4 GB)
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        else if (std::string(argv[i]) == "--max-t" && i + 1 < argc) Tmax = std::atoll(argv[++i]);
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gm;
    std::string err;
    if (!gm.init(st, (int64_t) D * LR, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    float* gated = dalloc<float>((size_t) Tmax * D);
    int fails = 0;
    uint32_t seed = 101;
    for (const int64_t T : {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 96, 126, 127, 128, 129, 600, 1000, 2048, 4099, 8192, 32768}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++); }
#if defined(__HIPCC__)
    // the FP16 prompt path (STRATA_HIP_PROMPT_F16=1): the up-mix reads FP16 images (it read them as BF16 before; the FP64 column is the arbiter)
    for (const int64_t T : {33, 128, 600, 2048, 4099, 8192}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++, true); }
#endif
#if !defined(__HIPCC__)
    fails += check_extra_kernels(gm, st, Tmax);
#endif
    if (do_bench) {
        std::printf("--bench: the hyper-connection read's up projection + mix (medians of 20 alternating runs)\n");
        for (const int64_t T : {2048, 8192, 16384}) { if (T <= Tmax) bench(gm, st, gated, T); }
#if !defined(__HIPCC__)
        std::printf("--bench extra (upmix_null / upmix_xn16 / bf16_dot_rows)\n");
        for (const int64_t T : {2048, 4096, 8192}) { if (T <= Tmax) bench_extra(gm, st, T); }
#endif
    }
    cudaFree(gated);
    std::printf("gr_upmix_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
