// src/agx/cuda/agx_bf16_hmma_wide_test.cu
// Real-upstream GPU-vs-GPU parity, odd-tail canary, CUDA Graph replay, and Cold-L2 A/B test
// for `bf16_hmma_wide_agx.cu` (`STRATA_BF16_HMMA_WIDE=1`) against real upstream
// `strata::kernels::bf16_gemv_fp32_mmvf_multi`.

#include "strata/agx/bf16_hmma_wide.hpp"
#include "strata/agx/env.hpp"
#include "strata/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        std::exit(1);
    }
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t f32_to_bf16_rn_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void fill_bf16_weights(std::vector<uint16_t>& w, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = f32_to_bf16_rn_host(nd(rng));
    }
}

void fill_fp32_act(std::vector<float>& x, uint32_t seed, bool exact_bf16, bool adversarial) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.25f);
    for (size_t i = 0; i < x.size(); ++i) {
        float v = nd(rng);
        if (adversarial) {
            if ((i % 29u) == 0u) v = -0.0f;
            else if ((i % 31u) == 0u) v = 0.0f;
            else if ((i % 37u) == 0u) v = ((i & 1u) ? 1.0f : -1.0f) * 1e-4f;
            else if ((i % 41u) == 0u) v = ((i & 1u) ? 1.0f : -1.0f) * 25.0f;
            else if ((i % 43u) == 0u) {
                uint32_t sub = (i & 1u) ? 0x80000047u : 0x00000047u;
                std::memcpy(&v, &sub, 4);
            }
        }
        if (exact_bf16) v = bf16_to_f32_host(f32_to_bf16_rn_host(v));
        x[i] = v;
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rms_rel = 0.0;
};

ErrStats compare_outputs(const std::vector<float>& ref, const std::vector<float>& got,
                         int T, int n_out, int ldy) {
    ErrStats s{};
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_out; ++r) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
            const double a = static_cast<double>(ref[idx]);
            const double b = static_cast<double>(got[idx]);
            if (!std::isfinite(b)) {
                s.max_abs = 1e30;
                s.max_rel = 1e30;
                s.rms_rel = 1e30;
                return s;
            }
            const double e = std::fabs(a - b);
            const double denom = std::max(std::fabs(a), 1.0);
            if (e > s.max_abs) s.max_abs = e;
            if (e / denom > s.max_rel) s.max_rel = e / denom;
            sum_sq_err += e * e;
            sum_sq_ref += a * a;
        }
    }
    s.rms_rel = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : std::sqrt(sum_sq_err);
    return s;
}

// Read-only L2 eviction sweep (zero dirty writeback into DRAM after ev0!).
__global__ void l2_flush_readonly_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* sink) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xFFFFFFFFu && idx == 0) *sink = acc;
}

void flush_l2(const uint4* d_flush, size_t n_u4, uint32_t* d_sink, cudaStream_t st) {
    l2_flush_readonly_kernel<<<256, 256, 0, st>>>(d_flush, n_u4, d_sink);
}

bool run_parity_case(
    const char* label, int n_in, int n_out, int ldx, int ldy, int T,
    bool exact_bf16, bool adversarial, int bn_override,
    double max_rel_limit, cudaStream_t st) {
    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);

    std::vector<float> h_x(static_cast<size_t>(T) * static_cast<size_t>(ldx), 0.0f);
    std::vector<uint16_t> h_w(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0u);
    const size_t y_elems = static_cast<size_t>(T) * static_cast<size_t>(ldy);
    std::vector<float> h_ref(y_elems, 0.0f);
    std::vector<float> h_got(y_elems, 0.0f);

    const uint32_t seed = static_cast<uint32_t>(n_in * 7 + n_out * 13 + T * 31 + bn_override * 5);
    fill_fp32_act(h_x, seed, exact_bf16, adversarial);
    fill_bf16_weights(h_w, seed ^ 0x9E3779B9u);

    float* d_x = nullptr;
    uint16_t* d_w = nullptr;
    float* d_ref = nullptr;
    uint8_t* d_got_raw = nullptr;

    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    check_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)), "malloc d_w");
    check_cuda(cudaMalloc(&d_ref, y_elems * sizeof(float)), "malloc d_ref");
    check_cuda(cudaMalloc(&d_got_raw, y_elems * sizeof(float) + 2u * kCanaryBytes), "malloc d_got");
    float* d_got = reinterpret_cast<float*>(d_got_raw + kCanaryBytes);

    check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "H2D x");
    check_cuda(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D w");
    check_cuda(cudaMemsetAsync(d_ref, 0, y_elems * sizeof(float), st), "zero ref");
    check_cuda(cudaMemsetAsync(d_got, 0, y_elems * sizeof(float), st), "zero got");
    check_cuda(cudaMemcpyAsync(d_got_raw, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, st), "pre canary");
    check_cuda(cudaMemcpyAsync(d_got_raw + kCanaryBytes + y_elems * sizeof(float), h_canary.data(),
                               kCanaryBytes, cudaMemcpyHostToDevice, st), "post canary");

    // Upstream scalar/TC reference (with STRATA_BF16_HMMA_WIDE=0).
    set_env_var("STRATA_BF16_HMMA_WIDE", "0");
    strata::agx::reset_env_for_tests();
    strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, ldx, d_w, d_ref, ldy, n_in, n_out, T, st);

    const bool ok = strata::agx::cuda::bf16_hmma_wide_direct_agx(
        d_x, ldx, d_w, d_got, ldy, n_in, n_out, T, st, bn_override);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s direct returned false (n_in=%d n_out=%d T=%d bn=%d)\n",
                     label, n_in, n_out, T, bn_override);
        ++g_fail;
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_got_raw);
        return false;
    }

    check_cuda(cudaMemcpyAsync(h_ref.data(), d_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ref");
    check_cuda(cudaMemcpyAsync(h_got.data(), d_got, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H got");
    check_cuda(cudaStreamSynchronize(st), "sync parity");

    bool canary_ok = true;
    check_cuda(cudaMemcpy(h_canary_chk.data(), d_got_raw, kCanaryBytes, cudaMemcpyDeviceToHost), "chk pre");
    if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) canary_ok = false;
    check_cuda(cudaMemcpy(h_canary_chk.data(), d_got_raw + kCanaryBytes + y_elems * sizeof(float),
                          kCanaryBytes, cudaMemcpyDeviceToHost), "chk post");
    if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) canary_ok = false;

    const ErrStats es = compare_outputs(h_ref, h_got, T, n_out, ldy);
    const bool pass = canary_ok && (es.max_rel <= max_rel_limit);
    std::printf("[%s] %-22s n_in=%4d n_out=%4d ldx=%4d ldy=%4d T=%2d bn=%2d | max_abs=%.3e max_rel=%.3e rms_rel=%.3e canary=%s\n",
                pass ? "PASS" : "FAIL", label, n_in, n_out, ldx, ldy, T, bn_override,
                es.max_abs, es.max_rel, es.rms_rel, canary_ok ? "OK" : "CORRUPT");
    if (!pass) ++g_fail;

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_ref);
    cudaFree(d_got_raw);
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    bool bench_only = false;
    bool ref_tc = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        if (std::strcmp(argv[i], "--ref-tc") == 0) ref_tc = true;
    }
    if (const char* qs = std::getenv("QUICK_SAN"); qs && qs[0] == '1') run_bench = false;
    // Pin upstream reference to exact FP32-activation scalar mmvf (matching prod STRATA_KQP_CUDA=1)
    // unless --ref-tc is explicitly requested to benchmark against upstream 1-term BF16 TC.
    if (!ref_tc) {
        set_env_var("STRATA_BF16_TC", "0");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] no CUDA device visible\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    int maj = 0, min = 0;
    check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0), "getCC maj");
    check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0), "getCC min");
    const int cc = maj * 10 + min;
    std::printf("[INFO] agx_bf16_hmma_wide_test on sm_%d\n", cc);
    if (cc < 80) {
        std::printf("[SKIP] requires sm_80+\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "streamCreate");

    if (!bench_only) {
    // Suite 1: Exact BF16-originated inputs (Stage-0 PLE key & val) across BN={64, 32, 16} and T=5..32.
    std::printf("\n--- Suite 1: PLE BF16-originated inputs (exact x_lo==0) ---\n");
    for (int T : {5, 8, 9, 16, 17, 18, 24, 32}) {
        run_parity_case("PLE_key_auto", 2048, 8192, 2048, 8192, T, true, false, 0, 1.5e-5, st);
    }
    run_parity_case("PLE_key_bn32", 2048, 8192, 2048, 8192, 18, true, false, 32, 1.5e-5, st);
    run_parity_case("PLE_key_bn16", 2048, 8192, 2048, 8192, 18, true, false, 16, 1.5e-5, st);
    for (int T : {5, 16, 18, 24, 32}) {
        run_parity_case("PLE_val_auto", 2048, 2048, 2048, 2048, T, true, false, 0, 1.5e-5, st);
    }
    run_parity_case("PLE_val_bn64", 2048, 2048, 2048, 2048, 18, true, false, 64, 1.5e-5, st);
    run_parity_case("PLE_val_bn32", 2048, 2048, 2048, 2048, 18, true, false, 32, 1.5e-5, st);

    // Suite 2: Full-FP32 activations (QSA wiq/wik, MoE router, GDN ab) + odd tails + strided + adversarial.
    std::printf("\n--- Suite 2: Full-FP32 QSA/Router/GDN + Odd-Tail + Adversarial ---\n");
    for (int T : {5, 9, 16, 17, 18, 24, 32}) {
        run_parity_case("QSA_wiq_512",   2048, 512, 2048, 512, T, false, true,  0, 2.0e-5, st);
        run_parity_case("Router_256",    2048, 256, 2048, 256, T, false, true,  0, 2.0e-5, st);
        run_parity_case("QSA_wik_128",   2048, 128, 2048, 128, T, false, false, 0, 2.0e-5, st);
        run_parity_case("GDN_ab_32",     2048,  32, 2048,  32, T, false, true,  0, 2.0e-5, st);
    }
    // Odd n_out, non-128-multiple n_in (BK=64 fallback), strided ldx/ldy, k_tiles=1..3.
    run_parity_case("Odd_n17_in64",      64,   17,   68,   23, 18, false, true, 0,  2.0e-5, st);
    run_parity_case("Odd_n33_k192",     192,   33,  200,   41, 17, false, true, 0,  2.0e-5, st);
    run_parity_case("Odd_n65_bn64",     128,   65,  132,   73, 19, false, true, 64, 2.0e-5, st);
    run_parity_case("Odd_n1027_bn32",   256, 1027,  260, 1040, 25, false, true, 32, 2.0e-5, st);
    run_parity_case("Odd_n4113_bn64",  2048, 4113, 2052, 4128, 18, false, false, 0, 2.0e-5, st);

    // Suite 3: Env hook + fallback checks (unaligned pointers, n_tok < 5).
    std::printf("\n--- Suite 3: Hook & Fallback Safety ---\n");
    {
        const int n_in = 2048, n_out = 512, T = 18;
        std::vector<float> h_x(static_cast<size_t>(T) * n_in);
        std::vector<uint16_t> h_w(static_cast<size_t>(n_out) * n_in + 1u);
        fill_fp32_act(h_x, 12345u, false, false);
        fill_bf16_weights(h_w, 67890u);

        float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        uint16_t* d_w = nullptr;
        check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "s3 x");
        check_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)), "s3 w");
        check_cuda(cudaMalloc(&d_y0, static_cast<size_t>(T) * n_out * sizeof(float)), "s3 y0");
        check_cuda(cudaMalloc(&d_y1, static_cast<size_t>(T) * n_out * sizeof(float)), "s3 y1");
        check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "s3 H2D x");
        check_cuda(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "s3 H2D w");

        // Unaligned w (+2B) MUST return false cleanly.
        const bool unaligned_ok = strata::agx::cuda::bf16_hmma_wide_direct_agx(
            d_x, n_in, d_w + 1, d_y1, n_out, n_in, n_out, T, st);
        // n_tok < 5 MUST return false cleanly.
        const bool small_t_ok = strata::agx::cuda::bf16_hmma_wide_direct_agx(
            d_x, n_in, d_w, d_y1, n_out, n_in, n_out, 4, st);

        set_env_var("STRATA_BF16_HMMA_WIDE", "0");
        strata::agx::reset_env_for_tests();
        strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w, d_y0, n_out, n_in, n_out, T, st);

        set_env_var("STRATA_BF16_HMMA_WIDE", "1");
        strata::agx::reset_env_for_tests();
        strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w, d_y1, n_out, n_in, n_out, T, st);

        std::vector<float> h_y0(static_cast<size_t>(T) * n_out);
        std::vector<float> h_y1(static_cast<size_t>(T) * n_out);
        check_cuda(cudaMemcpyAsync(h_y0.data(), d_y0, h_y0.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "s3 D2H 0");
        check_cuda(cudaMemcpyAsync(h_y1.data(), d_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "s3 D2H 1");
        check_cuda(cudaStreamSynchronize(st), "s3 sync");

        const ErrStats es = compare_outputs(h_y0, h_y1, T, n_out, n_out);
        const bool pass = !unaligned_ok && !small_t_ok && es.max_rel <= 2.0e-5;
        std::printf("[%s] hook_and_fallback unaligned=%d smallT=%d max_rel=%.3e\n",
                    pass ? "PASS" : "FAIL", unaligned_ok ? 1 : 0, small_t_ok ? 1 : 0, es.max_rel);
        if (!pass) ++g_fail;

        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y0); cudaFree(d_y1);
    }

    // Suite 4: 8x Mutating CUDA Graph Capture & Replay (0-ULP graph-vs-eager).
    std::printf("\n--- Suite 4: 8x Mutating CUDA Graph Capture & Replay ---\n");
    {
        const int n_in = 2048, n_k = 8192, n_v = 2048, n_q = 512, n_ab = 32, T = 18;
        std::vector<float> h_x(static_cast<size_t>(T) * n_in);
        std::vector<uint16_t> h_wk(static_cast<size_t>(n_k) * n_in);
        std::vector<uint16_t> h_wv(static_cast<size_t>(n_v) * n_in);
        std::vector<uint16_t> h_wq(static_cast<size_t>(n_q) * n_in);
        std::vector<uint16_t> h_wa(static_cast<size_t>(n_ab) * n_in);
        fill_bf16_weights(h_wk, 101u);
        fill_bf16_weights(h_wv, 102u);
        fill_bf16_weights(h_wq, 103u);
        fill_bf16_weights(h_wa, 104u);

        float *d_x = nullptr, *d_yk_g = nullptr, *d_yv_g = nullptr, *d_yq_g = nullptr, *d_ya_g = nullptr;
        float *d_yk_e = nullptr, *d_yv_e = nullptr, *d_yq_e = nullptr, *d_ya_e = nullptr;
        uint16_t *d_wk = nullptr, *d_wv = nullptr, *d_wq = nullptr, *d_wa = nullptr;
        check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "g x");
        check_cuda(cudaMalloc(&d_wk, h_wk.size() * sizeof(uint16_t)), "g wk");
        check_cuda(cudaMalloc(&d_wv, h_wv.size() * sizeof(uint16_t)), "g wv");
        check_cuda(cudaMalloc(&d_wq, h_wq.size() * sizeof(uint16_t)), "g wq");
        check_cuda(cudaMalloc(&d_wa, h_wa.size() * sizeof(uint16_t)), "g wa");
        check_cuda(cudaMalloc(&d_yk_g, static_cast<size_t>(T) * n_k * sizeof(float)), "g ykg");
        check_cuda(cudaMalloc(&d_yv_g, static_cast<size_t>(T) * n_v * sizeof(float)), "g yvg");
        check_cuda(cudaMalloc(&d_yq_g, static_cast<size_t>(T) * n_q * sizeof(float)), "g yqg");
        check_cuda(cudaMalloc(&d_ya_g, static_cast<size_t>(T) * n_ab * sizeof(float)), "g yag");
        check_cuda(cudaMalloc(&d_yk_e, static_cast<size_t>(T) * n_k * sizeof(float)), "g yke");
        check_cuda(cudaMalloc(&d_yv_e, static_cast<size_t>(T) * n_v * sizeof(float)), "g yve");
        check_cuda(cudaMalloc(&d_yq_e, static_cast<size_t>(T) * n_q * sizeof(float)), "g yqe");
        check_cuda(cudaMalloc(&d_ya_e, static_cast<size_t>(T) * n_ab * sizeof(float)), "g yae");

        check_cuda(cudaMemcpyAsync(d_wk, h_wk.data(), h_wk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "g H2D wk");
        check_cuda(cudaMemcpyAsync(d_wv, h_wv.data(), h_wv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "g H2D wv");
        check_cuda(cudaMemcpyAsync(d_wq, h_wq.data(), h_wq.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "g H2D wq");
        check_cuda(cudaMemcpyAsync(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "g H2D wa");
        check_cuda(cudaStreamSynchronize(st), "g pre sync");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "beginCapture");
        bool cap_ok =
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wk, d_yk_g, n_k, n_in, n_k, T, st) &&
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wv, d_yv_g, n_v, n_in, n_v, T, st) &&
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wq, d_yq_g, n_q, n_in, n_q, T, st) &&
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wa, d_ya_g, n_ab, n_in, n_ab, T, st);
        check_cuda(cudaStreamEndCapture(st, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graphInstantiate");

        std::vector<float> hk_g(static_cast<size_t>(T) * n_k), hk_e(static_cast<size_t>(T) * n_k);
        std::vector<float> hv_g(static_cast<size_t>(T) * n_v), hv_e(static_cast<size_t>(T) * n_v);
        std::vector<float> hq_g(static_cast<size_t>(T) * n_q), hq_e(static_cast<size_t>(T) * n_q);
        std::vector<float> ha_g(static_cast<size_t>(T) * n_ab), ha_e(static_cast<size_t>(T) * n_ab);

        bool all_exact = cap_ok;
        for (int rep = 0; rep < 8; ++rep) {
            fill_fp32_act(h_x, 5000u + static_cast<uint32_t>(rep * 97), false, false);
            check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "g H2D x");
            check_cuda(cudaGraphLaunch(exec, st), "graphLaunch");
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wk, d_yk_e, n_k, n_in, n_k, T, st);
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wv, d_yv_e, n_v, n_in, n_v, T, st);
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wq, d_yq_e, n_q, n_in, n_q, T, st);
            strata::agx::cuda::bf16_hmma_wide_direct_agx(d_x, n_in, d_wa, d_ya_e, n_ab, n_in, n_ab, T, st);
            check_cuda(cudaMemcpyAsync(hk_g.data(), d_yk_g, hk_g.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H kg");
            check_cuda(cudaMemcpyAsync(hk_e.data(), d_yk_e, hk_e.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ke");
            check_cuda(cudaMemcpyAsync(hv_g.data(), d_yv_g, hv_g.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H vg");
            check_cuda(cudaMemcpyAsync(hv_e.data(), d_yv_e, hv_e.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ve");
            check_cuda(cudaMemcpyAsync(hq_g.data(), d_yq_g, hq_g.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H qg");
            check_cuda(cudaMemcpyAsync(hq_e.data(), d_yq_e, hq_e.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H qe");
            check_cuda(cudaMemcpyAsync(ha_g.data(), d_ya_g, ha_g.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ag");
            check_cuda(cudaMemcpyAsync(ha_e.data(), d_ya_e, ha_e.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H ae");
            check_cuda(cudaStreamSynchronize(st), "g sync");
            if (std::memcmp(hk_g.data(), hk_e.data(), hk_g.size() * sizeof(float)) != 0 ||
                std::memcmp(hv_g.data(), hv_e.data(), hv_g.size() * sizeof(float)) != 0 ||
                std::memcmp(hq_g.data(), hq_e.data(), hq_g.size() * sizeof(float)) != 0 ||
                std::memcmp(ha_g.data(), ha_e.data(), ha_g.size() * sizeof(float)) != 0) {
                all_exact = false;
            }
        }
        std::printf("[%s] cuda_graph_8x_replay_0ulp (PLE_key+val+QSA_wiq+GDN_ab T=18)\n",
                    all_exact ? "PASS" : "FAIL");
        if (!all_exact) ++g_fail;

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_x); cudaFree(d_wk); cudaFree(d_wv); cudaFree(d_wq); cudaFree(d_wa);
        cudaFree(d_yk_g); cudaFree(d_yv_g); cudaFree(d_yq_g); cudaFree(d_ya_g);
        cudaFree(d_yk_e); cudaFree(d_yv_e); cudaFree(d_yq_e); cudaFree(d_ya_e);
    }
    }  // !bench_only

    // Suite 5: Cold-L2 ABBA Benchmark (96 MiB read-only L2 flush, zero dirty writeback).
    if (run_bench) {
        std::printf("\n--- Suite 5: Cold-L2 ABBA Benchmark (96 MiB read-only L2 flush) ---\n");
        constexpr size_t kFlushBytes = 96ull * 1024ull * 1024ull;
        constexpr size_t kFlushU4 = kFlushBytes / sizeof(uint4);
        uint4* d_flush = nullptr;
        uint32_t* d_sink = nullptr;
        check_cuda(cudaMalloc(&d_flush, kFlushBytes), "malloc flush");
        check_cuda(cudaMalloc(&d_sink, sizeof(uint32_t)), "malloc sink");
        check_cuda(cudaMemsetAsync(d_flush, 0x5A, kFlushBytes, st), "init flush");
        check_cuda(cudaStreamSynchronize(st), "sync flush init");

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        check_cuda(cudaEventCreate(&ev0), "ev0");
        check_cuda(cudaEventCreate(&ev1), "ev1");

        auto bench_shape = [&](const char* name, int n_in, int n_out, int T, int bn_override) {
            float *d_x = nullptr, *d_y = nullptr;
            uint16_t* d_w = nullptr;
            check_cuda(cudaMalloc(&d_x, static_cast<size_t>(T) * n_in * sizeof(float)), "bx");
            check_cuda(cudaMalloc(&d_w, static_cast<size_t>(n_out) * n_in * sizeof(uint16_t)), "bw");
            check_cuda(cudaMalloc(&d_y, static_cast<size_t>(T) * n_out * sizeof(float)), "by");
            check_cuda(cudaMemsetAsync(d_x, 0, static_cast<size_t>(T) * n_in * sizeof(float), st), "zx");
            check_cuda(cudaMemsetAsync(d_w, 0, static_cast<size_t>(n_out) * n_in * sizeof(uint16_t), st), "zw");
            check_cuda(cudaStreamSynchronize(st), "sync shape init");

            constexpr int kReps = 20;
            std::vector<float> t_ref(kReps), t_agx(kReps);
            set_env_var("STRATA_BF16_HMMA_WIDE", "0");
            strata::agx::reset_env_for_tests();

            for (int r = -3; r < kReps; ++r) {
                const bool ab = (r & 1) == 0;
                for (int leg = 0; leg < 2; ++leg) {
                    const bool is_agx = (ab ? (leg == 1) : (leg == 0));
                    flush_l2(d_flush, kFlushU4, d_sink, st);
                    check_cuda(cudaEventRecord(ev0, st), "rec0");
                    if (is_agx) {
                        strata::agx::cuda::bf16_hmma_wide_direct_agx(
                            d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st, bn_override);
                    } else {
                        strata::kernels::bf16_gemv_fp32_mmvf_multi(
                            d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st);
                    }
                    check_cuda(cudaEventRecord(ev1, st), "rec1");
                    check_cuda(cudaEventSynchronize(ev1), "evSync");
                    float ms = 0.0f;
                    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                    if (r >= 0) {
                        if (is_agx) t_agx[r] = ms * 1000.0f;
                        else t_ref[r] = ms * 1000.0f;
                    }
                }
            }
            std::sort(t_ref.begin(), t_ref.end());
            std::sort(t_agx.begin(), t_agx.end());
            const float med_ref = t_ref[kReps / 2];
            const float med_agx = t_agx[kReps / 2];
            const double w_bytes = static_cast<double>(n_out) * static_cast<double>(n_in) * 2.0 +
                                   static_cast<double>(T) * static_cast<double>(n_in + n_out) * 4.0;
            const double bw_agx = (w_bytes / 1e9) / (med_agx * 1e-6);
            const double delta_pct = (med_ref > 0.0f) ? (100.0 * (med_agx - med_ref) / med_ref) : 0.0;
            std::printf("[BENCH] %-18s T=%2d bn=%2d | ref=%6.1f us -> agx=%6.1f us (%+6.1f%%, %6.1f GB/s)\n",
                        name, T, bn_override, med_ref, med_agx, delta_pct, bw_agx);

            cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
        };

        bench_shape("PLE_key_8192", 2048, 8192, 5,  0);
        bench_shape("PLE_key_8192", 2048, 8192, 18, 64);
        bench_shape("PLE_key_8192", 2048, 8192, 18, 32);
        bench_shape("PLE_key_8192", 2048, 8192, 18, 16);
        bench_shape("PLE_key_8192", 2048, 8192, 32, 0);
        bench_shape("PLE_val_2048", 2048, 2048, 18, 64);
        bench_shape("PLE_val_2048", 2048, 2048, 18, 32);
        bench_shape("PLE_val_2048", 2048, 2048, 18, 16);
        bench_shape("QSA_wiq_512",  2048,  512, 18, 0);
        bench_shape("Router_256",   2048,  256, 18, 0);
        bench_shape("QSA_wik_128",  2048,  128, 18, 0);
        bench_shape("GDN_ab_32",    2048,   32, 18, 0);

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_flush);
        cudaFree(d_sink);
    }

    cudaStreamDestroy(st);
    if (g_fail != 0) {
        std::fprintf(stderr, "[SUMMARY] FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("\n[SUMMARY] ALL PASSED\n");
    return 0;
}
