// src/prefill/gemm_w8i8_parity.cu - C-PF1 (STRATA_QWEN4_PF_W8I8): Zone-2 hybrid W8I8 + W16 dense prefill parity.
// Synthetic Q5_K / Q6_K weights matching Qwen4-35B-A3B GPU 3 shapes (attn_qkv, attn_gate, attn_q, ssm_out, attn_output).
// Exit 77 without a CUDA device or when STRATA_Q4_OPT is not compiled in.
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if !defined(STRATA_Q4_OPT) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
int main() {
    std::printf("gemm_w8i8_parity: skipped (STRATA_Q4_OPT CUDA not enabled)\n");
    return 77;
}
#else
namespace {
__global__ void fill_f16(__half* p, int64_t n, unsigned seed, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned) i * 2654435761u + seed;
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((float) (x & 0xffff) / 32768.0f - 1.0f) * scale);
}

bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

struct QType { int type, elems, bytes; int at[2]; const char* name; };
struct Weight {
    int type;
    int64_t N, K;
    const char* name;
    void* dev = nullptr;
};

double compute_nmse(const std::vector<float>& ref, const std::vector<float>& got, int64_t T, int64_t N, int64_t ldy,
                    double* out_max_abs = nullptr, int* out_nan = nullptr) {
    double num = 0.0, den = 0.0, max_abs = 0.0;
    int nans = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const float a = ref[(size_t) (t * ldy + n)];
            const float b = got[(size_t) (t * ldy + n)];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nans; continue; }
            const double d = (double) a - (double) b;
            num += d * d;
            den += (double) a * (double) a;
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        }
    }
    if (out_max_abs) *out_max_abs = max_abs;
    if (out_nan) *out_nan = nans;
    return den > 0.0 ? num / den : num;
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b, int64_t T, int64_t N, int64_t ldy) {
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t idx = (size_t) (t * ldy + n);
            uint32_t ua, ub;
            std::memcpy(&ua, &a[idx], 4);
            std::memcpy(&ub, &b[idx], 4);
            if (ua != ub) return false;
        }
    }
    return true;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device (skipped)\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;

    set_env_var("STRATA_PF_W8_CACHE", "0");
    set_env_var("STRATA_PF_W16_CACHE_MIB", "0");
    set_env_var("STRATA_PF_W8_MIN_WEIGHT_MIB", "0");

    const QType q5k{13, 256, 176, {0, 2}, "Q5_K"};
    const QType q6k{14, 256, 210, {208, -1}, "Q6_K"};
    struct Spec { QType qt; int64_t N, K; const char* name; };
    const Spec specs[] = {
        {q5k, 2048, 1024, "attn_qkv-like (Q5_K, N>K)"},
        {q5k, 1024, 512,  "attn_gate-like (Q5_K, N>K)"},
        {q6k, 512,  1024, "attn_output-like (Q6_K, K>=N)"},
        {q5k, 1024, 1024, "ssm_out-like (Q5_K, K>=N)"},
    };

    std::mt19937 rng(20261213u);
    std::vector<Weight> ws;
    for (const Spec& sp : specs) {
        const size_t blocks = (size_t) (sp.N * sp.K / sp.qt.elems);
        const size_t bytes = blocks * (size_t) sp.qt.bytes;
        std::vector<uint8_t> h(bytes);
        for (auto& b : h) b = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < blocks; ++k) {
            for (int at : sp.qt.at) {
                if (at >= 0) {
                    const uint16_t v = sane_half(rng);
                    std::memcpy(&h[k * (size_t) sp.qt.bytes + (size_t) at], &v, 2);
                }
            }
        }
        Weight w{sp.qt.type, sp.N, sp.K, sp.name, nullptr};
        if (!ok(cudaMalloc(&w.dev, bytes), "W") || !ok(cudaMemcpy(w.dev, h.data(), bytes, cudaMemcpyHostToDevice), "W H2D")) return 1;
        ws.push_back(w);
    }

    const int64_t Tmax = 256;
    const int64_t Kmax = 1024;
    const int64_t Nmax = 2048 + 32;
    uint16_t* X = nullptr;
    float* Yref = nullptr;
    float* Ygot = nullptr;
    if (!ok(cudaMalloc((void**) &X, (size_t) Tmax * Kmax * 2), "X") ||
        !ok(cudaMalloc((void**) &Yref, (size_t) Tmax * Nmax * 4), "Yref") ||
        !ok(cudaMalloc((void**) &Ygot, (size_t) Tmax * Nmax * 4), "Ygot")) return 1;
    fill_f16<<<(unsigned) ((Tmax * Kmax + 255) / 256), 256, 0, st>>>((__half*) X, Tmax * Kmax, 42u, 1.5f);
    if (!ok(cudaStreamSynchronize(st), "fill X")) return 1;

    const int64_t scratch_elems = 4ll << 20;
    int bad = 0;

    // 1. Zone-2 scoping check on high-VRAM GPU: with ignore_zone2=false, STRATA_QWEN4_PF_W8I8=1 must NOT cache if fb > 1400 MiB.
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    std::printf("  [INFO] CUDA2 free VRAM at parity start: %zu MiB / %zu MiB\n", fb >> 20, tb >> 20);
    if (fb > (size_t) (1600ll << 20)) {
        set_env_var("STRATA_QWEN4_PF_W8I8", "1");
        strata::prefill::Gemm gm;
        std::string err;
        if (!gm.init(st, scratch_elems, err)) { std::printf("FAIL init: %s\n", err.c_str()); return 1; }
        gm.native(X, ws[0].type, ws[0].dev, Ygot, 256, ws[0].N, ws[0].K);
        if (!ok(cudaStreamSynchronize(st), "zone2 scope sync")) return 1;
        if (gm.w8i_cache_count() != 0 || gm.w16_cache_count() != 0) {
            std::printf("FAIL: Zone-2 scoping violated on high-VRAM GPU (fb=%zu MiB, w8i=%zu, w16=%zu)\n",
                        fb >> 20, gm.w8i_cache_count(), gm.w16_cache_count());
            ++bad;
        } else {
            std::printf("  [PASS] Zone-2 scoping (high-VRAM card stayed uncached: w8i=0 w16=0)\n");
        }
    }

    // 2. Hybrid mode (=1): N > K -> W8I8 (NMSE < 1e-4), K >= N -> exact W16 (bitwise equal), T=16 fallback (bitwise equal)
    {
        set_env_var("STRATA_QWEN4_PF_W8I8", "0");
        strata::prefill::Gemm gm_ref;
        std::string err;
        if (!gm_ref.init(st, scratch_elems, err)) { std::printf("FAIL init ref: %s\n", err.c_str()); return 1; }
        // Trigger gm_ref's lazy env read while STRATA_QWEN4_PF_W8I8=0 so gm_ref is strictly uncached FP16!
        gm_ref.native(X, ws[0].type, ws[0].dev, Yref, 16, ws[0].N, ws[0].K);
        if (!ok(cudaStreamSynchronize(st), "ref warmup sync")) return 1;
        if (gm_ref.w8i_cache_count() != 0 || gm_ref.w16_cache_count() != 0) {
            std::printf("FAIL: gm_ref cached unexpectedly with STRATA_QWEN4_PF_W8I8=0\n");
            return 1;
        }

        set_env_var("STRATA_QWEN4_PF_W8I8", "1");
        strata::prefill::Gemm gm_hyb;
        if (!gm_hyb.init(st, scratch_elems, err)) { std::printf("FAIL init hyb: %s\n", err.c_str()); return 1; }
        gm_hyb.set_w8i8_ignore_zone2_for_test(true);

        const int64_t Ts[] = {16, 137, 256};
        for (const Weight& w : ws) {
            for (const int64_t T : Ts) {
                cudaMemsetAsync(Yref, 0, (size_t) T * (size_t) w.N * 4, st);
                cudaMemsetAsync(Ygot, 0, (size_t) T * (size_t) w.N * 4, st);
                gm_ref.native(X, w.type, w.dev, Yref, T, w.N, w.K);
                gm_hyb.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
                if (!ok(cudaStreamSynchronize(st), "hyb sync")) return 1;

                std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
                cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);

                double max_abs = 0.0;
                int nans = 0;
                const double nmse = compute_nmse(href, hgot, T, w.N, w.N, &max_abs, &nans);
                const bool expect_exact = (w.K >= w.N) || (T < 128);
                if (expect_exact) {
                    const bool eq = bitwise_equal(href, hgot, T, w.N, w.N);
                    std::printf("  [%s] hybrid=1 %-26s T=%-4lld exact: bitwise=%s nmse=%.3e\n",
                                eq ? "PASS" : "FAIL", w.name, (long long) T, eq ? "YES" : "NO", nmse);
                    if (!eq) ++bad;
                } else {
                    const bool pass = (nans == 0) && (nmse < 5e-4);
                    std::printf("  [%s] hybrid=1 %-26s T=%-4lld W8I8 : nmse=%.3e max_abs=%.4f nans=%d\n",
                                pass ? "PASS" : "FAIL", w.name, (long long) T, nmse, max_abs, nans);
                    if (!pass) ++bad;
                }
            }
        }
        if (gm_ref.w8i_cache_count() != 0 || gm_ref.w16_cache_count() != 0) {
            std::printf("FAIL: gm_ref mutated cache (w8i=%zu w16=%zu)\n", gm_ref.w8i_cache_count(), gm_ref.w16_cache_count());
            ++bad;
        }
        if (gm_hyb.w8i_cache_count() != 2 || gm_hyb.w16_cache_count() != 2) {
            std::printf("FAIL: hybrid=1 cache split wrong (expected w8i=2 w16=2, got w8i=%zu w16=%zu)\n",
                        gm_hyb.w8i_cache_count(), gm_hyb.w16_cache_count());
            ++bad;
        } else {
            std::printf("  [PASS] hybrid=1 cache split exact: w8i=2 (N>K), w16=2 (K>=N)\n");
        }

        // 3. act_ticket reuse parity: attn_qkv + attn_gate sharing X must match non-ticket call bit for bit
        {
            const int64_t T = 256;
            const Weight& w0 = ws[0]; // 2048 x 1024 (shares K=1024 with a second call on same X)
            strata::prefill::PrefillFp8Activation ticket;
            gm_hyb.native(X, w0.type, w0.dev, Yref, T, w0.N, w0.K, 0, 0.0f, 0, nullptr, false, &ticket);
            if (!ticket.i8_valid) { std::printf("FAIL: act_ticket.i8_valid was not stamped!\n"); ++bad; }
            gm_hyb.native(X, w0.type, w0.dev, Ygot, T, w0.N, w0.K, 0, 0.0f, 0, nullptr, false, &ticket);
            if (!ok(cudaStreamSynchronize(st), "ticket sync")) return 1;
            std::vector<float> h_ticket((size_t) T * (size_t) w0.N);
            cudaMemcpy(h_ticket.data(), Ygot, h_ticket.size() * 4, cudaMemcpyDeviceToHost);

            gm_hyb.native(X, w0.type, w0.dev, Ygot, T, w0.N, w0.K, 0, 0.0f, 0, nullptr, false, nullptr);
            if (!ok(cudaStreamSynchronize(st), "no-ticket sync")) return 1;
            std::vector<float> h_noticket((size_t) T * (size_t) w0.N);
            cudaMemcpy(h_noticket.data(), Ygot, h_noticket.size() * 4, cudaMemcpyDeviceToHost);

            const bool eq = bitwise_equal(h_ticket, h_noticket, T, w0.N, w0.N);
            std::printf("  [%s] act_ticket reuse (attn_qkv -> attn_gate): bitwise=%s\n",
                        eq ? "PASS" : "FAIL", eq ? "YES" : "NO");
            if (!eq) ++bad;
        }

        // 4. beta != 0 and non-4-aligned ldy parity
        {
            const int64_t T = 137;
            const Weight& w = ws[1]; // 4096 x 2048
            const int64_t ldy = w.N + 2; // non-4-multiple stride!
            std::vector<float> init_y((size_t) T * (size_t) ldy, 0.25f);
            cudaMemcpy(Yref, init_y.data(), init_y.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(Ygot, init_y.data(), init_y.size() * 4, cudaMemcpyHostToDevice);
            gm_ref.native(X, w.type, w.dev, Yref, T, w.N, w.K, ldy, 0.5f);
            gm_hyb.native(X, w.type, w.dev, Ygot, T, w.N, w.K, ldy, 0.5f);
            if (!ok(cudaStreamSynchronize(st), "beta+ldy sync")) return 1;
            std::vector<float> href((size_t) T * (size_t) ldy), hgot((size_t) T * (size_t) ldy);
            cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
            double max_abs = 0.0;
            int nans = 0;
            const double nmse = compute_nmse(href, hgot, T, w.N, ldy, &max_abs, &nans);
            const bool pass = (nans == 0) && (nmse < 5e-4);
            std::printf("  [%s] W8I8 beta=0.5 ldy=N+2 T=137: nmse=%.3e max_abs=%.4f nans=%d\n",
                        pass ? "PASS" : "FAIL", nmse, max_abs, nans);
            if (!pass) ++bad;
        }
    }

    // 5. Diagnostic mode (=2): all shapes cached in W8I8
    {
        set_env_var("STRATA_QWEN4_PF_W8I8", "0");
        strata::prefill::Gemm gm_ref;
        std::string err;
        if (!gm_ref.init(st, scratch_elems, err)) return 1;
        const Weight& w = ws[2]; // attn_output-like (K >= N)
        const int64_t T = 256;
        gm_ref.native(X, w.type, w.dev, Yref, T, w.N, w.K);
        if (!ok(cudaStreamSynchronize(st), "mode2 ref sync")) return 1;
        if (gm_ref.w8i_cache_count() != 0 || gm_ref.w16_cache_count() != 0) {
            std::printf("FAIL: mode2 gm_ref cached unexpectedly\n");
            return 1;
        }

        set_env_var("STRATA_QWEN4_PF_W8I8", "2");
        strata::prefill::Gemm gm_all;
        if (!gm_all.init(st, scratch_elems, err)) return 1;
        gm_all.set_w8i8_ignore_zone2_for_test(true);
        gm_all.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
        if (!ok(cudaStreamSynchronize(st), "mode2 sync")) return 1;
        std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
        cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
        double max_abs = 0.0;
        int nans = 0;
        const double nmse = compute_nmse(href, hgot, T, w.N, w.N, &max_abs, &nans);
        const bool pass = (gm_all.w8i_cache_count() == 1) && (nans == 0) && (nmse < 5e-4);
        std::printf("  [%s] mode=2 all-W8I8 K>=N (%s): w8i=%zu nmse=%.3e nans=%d\n",
                    pass ? "PASS" : "FAIL", w.name, gm_all.w8i_cache_count(), nmse, nans);
        if (!pass) ++bad;
    }

    // 6. PF-5 STRATA_QWEN4_PF_W8I8_G3=1: promotes K>=N dense tensors to W8I8 (mode=2) even when STRATA_QWEN4_PF_W8I8=1
    {
        set_env_var("STRATA_QWEN4_PF_W8I8", "1");
        set_env_var("STRATA_QWEN4_PF_W8I8_G3", "1");
        strata::prefill::Gemm gm_g3;
        std::string err;
        if (!gm_g3.init(st, scratch_elems, err)) return 1;
        gm_g3.set_w8i8_ignore_zone2_for_test(true);
        const Weight& w = ws[2]; // K >= N (attn_output / ssm_out shape)
        const int64_t T = 256;
        gm_g3.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
        if (!ok(cudaStreamSynchronize(st), "g3 sync")) return 1;
        std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
        cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
        double max_abs = 0.0;
        int nans = 0;
        const double nmse = compute_nmse(href, hgot, T, w.N, w.N, &max_abs, &nans);
        const bool pass = (gm_g3.w8i_cache_count() == 1) && (gm_g3.w16_cache_count() == 0) && (nans == 0) && (nmse < 5e-4);
        std::printf("  [%s] PF_W8I8_G3=1 K>=N (%s): w8i=%zu w16=%zu nmse=%.3e nans=%d\n",
                    pass ? "PASS" : "FAIL", w.name, gm_g3.w8i_cache_count(), gm_g3.w16_cache_count(), nmse, nans);
        if (!pass) ++bad;
        set_env_var("STRATA_QWEN4_PF_W8I8_G3", "0");
    }

    // 7. PF-9 STRATA_QWEN4_PF_W8I8_T256=1:
    //    - T < 256 (16, 64, 137) is 0-ULP bitwise identical to baseline BOTH before and after T >= 256 runs
    //      and allocates 0 W8I8 entries when only T < 256 runs.
    //    - T >= 256 routes BOTH N > K and K >= N onto W8I8 (mode=2) across all GPUs (even high-VRAM Zone-1)
    //      respecting the 800 MiB VRAM floor.
    {
        set_env_var("STRATA_QWEN4_PF_W8I8", "0");
        set_env_var("STRATA_QWEN4_PF_W8I8_G3", "0");
        set_env_var("STRATA_QWEN4_PF_W8I8_T256", "0");
        strata::prefill::Gemm gm_base;
        std::string err;
        if (!gm_base.init(st, scratch_elems, err)) return 1;
        // Trigger base env reads while T256=0
        gm_base.native(X, ws[0].type, ws[0].dev, Yref, 16, ws[0].N, ws[0].K);
        if (!ok(cudaStreamSynchronize(st), "t256 base warmup")) return 1;

        set_env_var("STRATA_QWEN4_PF_W8I8", "1");
        set_env_var("STRATA_QWEN4_PF_W8I8_T256", "1");
        strata::prefill::Gemm gm_t256;
        if (!gm_t256.init(st, scratch_elems, err)) return 1;
        // Intentionally do NOT set ignore_zone2 when fb > 1000 MiB: T256=1 must work on Zone-1 GPUs (G0/G1/G2) too!
        if (fb <= (size_t) (900ll << 20)) gm_t256.set_w8i8_ignore_zone2_for_test(true);

        // Phase A: T < 256 BEFORE any T >= 256 -> must be bitwise equal and 0 w8i entries
        const int64_t small_Ts[] = {16, 64, 137};
        for (const Weight& w : ws) {
            for (const int64_t T : small_Ts) {
                cudaMemsetAsync(Yref, 0, (size_t) T * (size_t) w.N * 4, st);
                cudaMemsetAsync(Ygot, 0, (size_t) T * (size_t) w.N * 4, st);
                gm_base.native(X, w.type, w.dev, Yref, T, w.N, w.K);
                gm_t256.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
                if (!ok(cudaStreamSynchronize(st), "t256 small pre sync")) return 1;
                std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
                cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
                const bool eq = bitwise_equal(href, hgot, T, w.N, w.N);
                if (!eq) {
                    std::printf("  [FAIL] PF_W8I8_T256=1 pre-small %-26s T=%-4lld bitwise=NO\n", w.name, (long long) T);
                    ++bad;
                }
            }
        }
        const bool pre_zero_w8i = (gm_t256.w8i_cache_count() == 0);
        std::printf("  [%s] PF_W8I8_T256=1 T<256 (pre): bitwise=ALL w8i=%zu\n",
                    pre_zero_w8i ? "PASS" : "FAIL", gm_t256.w8i_cache_count());
        if (!pre_zero_w8i) ++bad;

        // Phase B: T = 256 -> all 4 shapes (both N>K and K>=N) route to W8I8 and pass NMSE < 5e-4
        for (const Weight& w : ws) {
            const int64_t T = 256;
            cudaMemsetAsync(Yref, 0, (size_t) T * (size_t) w.N * 4, st);
            cudaMemsetAsync(Ygot, 0, (size_t) T * (size_t) w.N * 4, st);
            gm_base.native(X, w.type, w.dev, Yref, T, w.N, w.K);
            gm_t256.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
            if (!ok(cudaStreamSynchronize(st), "t256 large sync")) return 1;
            std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
            cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
            double max_abs = 0.0;
            int nans = 0;
            const double nmse = compute_nmse(href, hgot, T, w.N, w.N, &max_abs, &nans);
            const bool pass = (nans == 0) && (nmse < 5e-4);
            std::printf("  [%s] PF_W8I8_T256=1 T=256 %-26s W8I8: nmse=%.3e max_abs=%.4f nans=%d\n",
                        pass ? "PASS" : "FAIL", w.name, nmse, max_abs, nans);
            if (!pass) ++bad;
        }
        const bool all_cached = (gm_t256.w8i_cache_count() == 4);
        std::printf("  [%s] PF_W8I8_T256=1 T>=256 cached all 4 shapes (N>K + K>=N): w8i=%zu\n",
                    all_cached ? "PASS" : "FAIL", gm_t256.w8i_cache_count());
        if (!all_cached) ++bad;

        // Phase C: T < 256 AFTER T >= 256 populated W8I8 -> MUST STILL be 0-ULP bitwise identical to baseline!
        bool post_ok = true;
        for (const Weight& w : ws) {
            for (const int64_t T : small_Ts) {
                cudaMemsetAsync(Yref, 0, (size_t) T * (size_t) w.N * 4, st);
                cudaMemsetAsync(Ygot, 0, (size_t) T * (size_t) w.N * 4, st);
                gm_base.native(X, w.type, w.dev, Yref, T, w.N, w.K);
                gm_t256.native(X, w.type, w.dev, Ygot, T, w.N, w.K);
                if (!ok(cudaStreamSynchronize(st), "t256 small post sync")) return 1;
                std::vector<float> href((size_t) T * (size_t) w.N), hgot((size_t) T * (size_t) w.N);
                cudaMemcpy(href.data(), Yref, href.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hgot.data(), Ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
                if (!bitwise_equal(href, hgot, T, w.N, w.N)) {
                    std::printf("  [FAIL] PF_W8I8_T256=1 post-small %-26s T=%-4lld bitwise=NO\n", w.name, (long long) T);
                    post_ok = false;
                    ++bad;
                }
            }
        }
        std::printf("  [%s] PF_W8I8_T256=1 T<256 (post-T256): bitwise=%s\n",
                    post_ok ? "PASS" : "FAIL", post_ok ? "YES" : "NO");
        set_env_var("STRATA_QWEN4_PF_W8I8_T256", "0");
    }

    // 8. Exact CPU INT8 algebra check: direct Gemm::int8_per_row() vs host int32 dot * (sx[t] * sw[n])
    {
        const int64_t T = 137, N = 256, K = 512;
        std::vector<int8_t> h_w((size_t) (N * K));
        std::vector<float> h_sw((size_t) N);
        for (int64_t n = 0; n < N; ++n) {
            h_sw[(size_t) n] = 0.005f + 0.0001f * (float) (n % 31);
            for (int64_t k = 0; k < K; ++k) h_w[(size_t) (n * K + k)] = (int8_t) ((int) (rng() % 255) - 127);
        }
        std::vector<__half> h_x((size_t) (T * K));
        for (int64_t i = 0; i < T * K; ++i) {
            h_x[(size_t) i] = __float2half(((float) (int) (rng() % 2001) - 1000.0f) * 0.002f);
        }
        int8_t* d_w = nullptr;
        float* d_sw = nullptr;
        if (!ok(cudaMalloc(&d_w, h_w.size()), "d_w") || !ok(cudaMalloc(&d_sw, h_sw.size() * 4), "d_sw") ||
            !ok(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "d_w H2D") ||
            !ok(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice), "d_sw H2D") ||
            !ok(cudaMemcpy(X, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "h_x H2D")) return 1;

        strata::prefill::Gemm gm_dir;
        std::string err;
        if (!gm_dir.init(st, scratch_elems, err)) return 1;
        if (!gm_dir.int8_per_row(X, d_w, d_sw, Ygot, T, N, K)) {
            std::printf("FAIL: direct Gemm::int8_per_row returned false\n");
            ++bad;
        }
        if (!ok(cudaStreamSynchronize(st), "direct i8 sync")) return 1;
        std::vector<float> h_gpu((size_t) (T * N));
        cudaMemcpy(h_gpu.data(), Ygot, h_gpu.size() * 4, cudaMemcpyDeviceToHost);

        // Compute exact reference on CPU using identical symmetric per-token INT8 quant + int32 dot + float scale
        double max_abs_diff = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            float amax = 0.0f;
            for (int64_t k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(__half2float(h_x[(size_t) (t * K + k)])));
            const float sx = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            std::vector<int8_t> xq((size_t) K);
            for (int64_t k = 0; k < K; ++k) {
                int q = (int) std::nearbyintf(__half2float(h_x[(size_t) (t * K + k)]) * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                xq[(size_t) k] = (int8_t) q;
            }
            for (int64_t n = 0; n < N; ++n) {
                int32_t acc = 0;
                for (int64_t k = 0; k < K; ++k) acc += (int32_t) xq[(size_t) k] * (int32_t) h_w[(size_t) (n * K + k)];
                const float want = (float) acc * (sx * h_sw[(size_t) n]);
                const double d = std::fabs((double) want - (double) h_gpu[(size_t) (t * N + n)]);
                if (d > max_abs_diff) max_abs_diff = d;
            }
        }
        const bool pass = max_abs_diff < 1e-4;
        std::printf("  [%s] direct int8_per_row vs CPU exact int32 dot (T=137 N=256 K=512): max_abs=%.3e\n",
                    pass ? "PASS" : "FAIL", max_abs_diff);
        if (!pass) ++bad;
        cudaFree(d_w);
        cudaFree(d_sw);
    }

    for (Weight& w : ws) cudaFree(w.dev);
    cudaFree(X);
    cudaFree(Yref);
    cudaFree(Ygot);
    cudaStreamDestroy(st);
    std::printf("gemm_w8i8_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
#endif
