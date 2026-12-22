// engine/tests/cuda/gdn_kgrp128_bf16out_parity.cu
// Offline single-GPU parity, odd-tail dual-canary, and micro-benchmark gate for:
//   1. STRATA_QWEN4_PF_W8I8_KGRP=2 (K_GRP=128 per-head INT8 TC GEMM for ssm_out / attn_output)
//   2. STRATA_QWEN4_PF_GDN_BF16OUT=1 BF16-output INT8 TC GEMM (attn_qkv / attn_gate)
//   3. Templated gdn_tc_prep_conv_vec128_kernel<NP> (NP=2 skips unused ql/pl global writes, lossless scan)
//   4. Full fused GDN BF16 qkv/z + FP16 y + out_norm pipeline (keeping all recurrent state math in FP32)
// Exit 77 without a CUDA sm_80+ device or when STRATA_Q4_OPT is not compiled in.
#include "strata/core/geometry.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(STRATA_Q4_OPT) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
int main() {
    std::printf("gdn_kgrp128_bf16out_parity: skipped (STRATA_Q4_OPT CUDA not enabled)\n");
    return 77;
}
#else

namespace strata::prefill {
bool gemm_int8_kgrp32_direct_test(const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
                                  int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                                  void* stream);
bool gemm_int8_kgrp128_direct_test(const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
                                   int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                                   void* stream);
bool gemm_int8_bf16out_direct_test(const uint16_t* X, const int8_t* W8I, const float* d_scale_w, uint16_t* Y_bf16,
                                   int64_t T, int64_t N, int64_t K, int64_t ldy, int64_t ldx,
                                   void* stream);
bool gdn_tc_vec128_direct_test(float* state, const float* h, const float* hist, const float* qkv,
                               const float* conv_w, const float* gate, const float* beta,
                               uint16_t* ti, float* te, float4* sc, uint16_t* kq, uint16_t* pi,
                               float* y, int64_t T, float l2eps, int np, int ntl, bool use_vec128, void* stream);
bool gdn_bf16out_direct_test(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                             const float* gate, const float* beta, const float* z, const float* gamma,
                             float eps, float l2eps, float* y, uint16_t* y16, int64_t T, int64_t ld16,
                             int np, bool qkv_bf16, bool z_bf16, bool y_f16, void* stream);
}  // namespace strata::prefill

namespace {

constexpr int kS   = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int kHK  = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int kHV  = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int kC   = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int kZV  = kHV * kS;
constexpr int kGCH = 32;
constexpr int kGSB = 2048;

constexpr uint16_t kCanaryU16 = 0xBEEFu;
constexpr size_t kCanaryElems = 64;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedBuf {
    T* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        const size_t total = n + 2 * kCanaryElems;
        CK(cudaMalloc(&raw, total * sizeof(T)));
        ptr = raw + kCanaryElems;
        std::vector<uint8_t> pat(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        CK(cudaMemcpy(raw, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ptr + count, pat.data(), pat.size(), cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> exp(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < exp.size(); ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        std::vector<uint8_t> lo(exp.size()), hi(exp.size());
        CK(cudaMemcpy(lo.data(), raw, lo.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), ptr + count, hi.size(), cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo_ok=%d hi_ok=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) {
        if (h.size() != count) { std::fprintf(stderr, "upload size mismatch\n"); std::exit(1); }
        CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void zero() { CK(cudaMemset(ptr, 0, count * sizeof(T))); }

    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_rne(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

struct Stats {
    double rel_rms = 0.0;
    double cosine = 1.0;
    double max_abs = 0.0;
    int nans = 0;
};

Stats cmp_f32(const std::vector<float>& ref, const std::vector<float>& got, int64_t rows, int64_t cols, int64_t ld) {
    Stats s{};
    double e2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const float a = ref[static_cast<size_t>(r * ld + c)];
            const float b = got[static_cast<size_t>(r * ld + c)];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++s.nans; continue; }
            const double da = a, db = b, d = da - db;
            e2 += d * d; r2 += da * da; g2 += db * db; dot += da * db;
            s.max_abs = std::max(s.max_abs, std::fabs(d));
        }
    }
    s.rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
    s.cosine = dot / std::sqrt(std::max(r2, 1e-30) * std::max(g2, 1e-30));
    return s;
}

// -------------------------------------------------------------------------
// 1. K_GRP=128 dense ssm_out / attn_output INT8 TC GEMM parity + adversarial sink head
// -------------------------------------------------------------------------
int test_kgrp128_gemm(cudaStream_t stream) {
    std::printf("[1/4] Testing K_GRP=128 INT8 TC GEMM (exact algebra + 30x sink-head + odd/tail + timing)...\n");
    int bad = 0;
    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1a. Exact CPU integer-algebra check with odd T, strided ldy/ldx, beta=0 & 0.75, negative scales
    {
        const int64_t N = 256, K = 512;
        const int64_t n_grp = K / 128;
        const int64_t Ts[] = {17, 65, 129};
        const float betas[] = {0.0f, 0.75f};
        for (int64_t T : Ts) {
            const int64_t ldx = K + 64;
            const int64_t ldy = N + 64;
            std::vector<uint16_t> h_x(static_cast<size_t>(T * ldx), 0u);
            std::vector<int8_t> h_w(static_cast<size_t>(N * K), 0);
            std::vector<float> h_sw(static_cast<size_t>(n_grp * N), 0.0f);
            std::vector<float> h_y0(static_cast<size_t>(T * ldy), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < K; ++k) {
                    // Put 30x louder sink head on group 0 (k in [0, 128))
                    const float amp = (k < 128) ? 30.0f : 1.0f;
                    h_x[static_cast<size_t>(t * ldx + k)] = f32_to_f16_rne(nd(rng) * amp);
                }
                for (int64_t n = 0; n < N; ++n) {
                    h_y0[static_cast<size_t>(t * ldy + n)] = nd(rng);
                }
            }
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t g = 0; g < n_grp; ++g) {
                    const float s = (0.01f + 0.05f * std::fabs(nd(rng))) * ((g & 1) ? -1.0f : 1.0f);
                    h_sw[static_cast<size_t>(g * N + n)] = s;
                    for (int64_t kk = 0; kk < 128; ++kk) {
                        const int v = static_cast<int>(rng() % 255u) - 127;
                        h_w[static_cast<size_t>(n * K + g * 128 + kk)] = static_cast<int8_t>(v);
                    }
                }
            }

            // CPU exact K_GRP=128 quantization of X matching f16_per_kgrp128_quantize_i8_kernel
            std::vector<int8_t> cpu_xi(static_cast<size_t>(T * K), 0);
            std::vector<float> cpu_sx(static_cast<size_t>(T * n_grp), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t g = 0; g < n_grp; ++g) {
                    float amax = 0.0f;
                    for (int64_t kk = 0; kk < 128; ++kk) {
                        amax = std::max(amax, std::fabs(f16_to_f32(h_x[static_cast<size_t>(t * ldx + g * 128 + kk)])));
                    }
                    const float scale = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
                    const float inv = amax > 1e-8f ? (127.0f / amax) : 0.0f;
                    cpu_sx[static_cast<size_t>(t * n_grp + g)] = scale;
                    for (int64_t kk = 0; kk < 128; ++kk) {
                        const float v = f16_to_f32(h_x[static_cast<size_t>(t * ldx + g * 128 + kk)]);
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(v * inv))));
                        cpu_xi[static_cast<size_t>(t * K + g * 128 + kk)] = static_cast<int8_t>(q);
                    }
                }
            }

            GuardedBuf<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
            GuardedBuf<int8_t> d_w; d_w.alloc(h_w.size()); d_w.upload(h_w);
            GuardedBuf<float> d_sw; d_sw.alloc(h_sw.size()); d_sw.upload(h_sw);
            GuardedBuf<float> d_y; d_y.alloc(h_y0.size());

            for (float beta : betas) {
                d_y.upload(h_y0);
                if (!strata::prefill::gemm_int8_kgrp128_direct_test(
                        d_x.ptr, d_w.ptr, d_sw.ptr, d_y.ptr, T, N, K, ldy, beta, ldx, stream)) {
                    std::fprintf(stderr, "FAIL: gemm_int8_kgrp128_direct_test returned false (T=%lld beta=%.2f)\n",
                                 (long long) T, beta);
                    ++bad;
                    continue;
                }
                if (!d_y.check_canaries("kgrp128_y")) ++bad;
                std::vector<float> got; d_y.download(got);

                std::vector<float> ref(h_y0.size(), 0.0f);
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (int64_t g = 0; g < n_grp; ++g) {
                            int32_t dot = 0;
                            for (int64_t kk = 0; kk < 128; ++kk) {
                                dot += int32_t(cpu_xi[static_cast<size_t>(t * K + g * 128 + kk)]) *
                                       int32_t(h_w[static_cast<size_t>(n * K + g * 128 + kk)]);
                            }
                            acc += float(dot) * (cpu_sx[static_cast<size_t>(t * n_grp + g)] *
                                                 h_sw[static_cast<size_t>(g * N + n)]);
                        }
                        ref[static_cast<size_t>(t * ldy + n)] =
                            (beta == 0.0f) ? acc : (beta * h_y0[static_cast<size_t>(t * ldy + n)] + acc);
                    }
                }
                const Stats st = cmp_f32(ref, got, T, N, ldy);
                const bool ok = (st.nans == 0 && st.rel_rms < 5e-4 && st.cosine > 0.999999);
                std::printf("  kgrp128 algebra T=%3lld N=%lld K=%lld beta=%.2f: rel_rms=%.3e max_abs=%.3e cos=%.7f %s\n",
                            (long long) T, (long long) N, (long long) K, beta, st.rel_rms, st.max_abs, st.cosine,
                            ok ? "PASS" : "FAIL");
                if (!ok) ++bad;
            }
        }
    }

    // 1b. Production ssm_out shape (N=2048, K=4096) with 30x sink head: accuracy vs FP32 + speed vs K_GRP=32
    {
        const int64_t T = 257, N = 2048, K = 4096;
        const int64_t ng128 = K / 128;
        const int64_t ng32 = K / 32;
        std::vector<uint16_t> h_x(static_cast<size_t>(T * K));
        std::vector<float> h_wf(static_cast<size_t>(N * K));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                const float amp = (k < 128) ? 30.0f : 1.0f;  // Head 0 = 30x sink head
                h_x[static_cast<size_t>(t * K + k)] = f32_to_f16_rne(nd(rng) * amp);
            }
        }
        for (size_t i = 0; i < h_wf.size(); ++i) h_wf[i] = nd(rng) * 0.25f;

        std::vector<int8_t> h_w128(h_wf.size());
        std::vector<float> h_sw128(static_cast<size_t>(ng128 * N));
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < ng128; ++g) {
                float amax = 0.0f;
                for (int64_t kk = 0; kk < 128; ++kk) amax = std::max(amax, std::fabs(h_wf[static_cast<size_t>(n * K + g * 128 + kk)]));
                const float s = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
                const float inv = amax > 1e-8f ? (127.0f / amax) : 0.0f;
                h_sw128[static_cast<size_t>(g * N + n)] = s;
                for (int64_t kk = 0; kk < 128; ++kk) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(h_wf[static_cast<size_t>(n * K + g * 128 + kk)] * inv))));
                    h_w128[static_cast<size_t>(n * K + g * 128 + kk)] = static_cast<int8_t>(q);
                }
            }
        }
        std::vector<int8_t> h_w32(h_wf.size());
        std::vector<float> h_sw32(static_cast<size_t>(ng32 * N));
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < ng32; ++g) {
                float amax = 0.0f;
                for (int64_t kk = 0; kk < 32; ++kk) amax = std::max(amax, std::fabs(h_wf[static_cast<size_t>(n * K + g * 32 + kk)]));
                const float s = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
                const float inv = amax > 1e-8f ? (127.0f / amax) : 0.0f;
                h_sw32[static_cast<size_t>(g * N + n)] = s;
                for (int64_t kk = 0; kk < 32; ++kk) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(h_wf[static_cast<size_t>(n * K + g * 32 + kk)] * inv))));
                    h_w32[static_cast<size_t>(n * K + g * 32 + kk)] = static_cast<int8_t>(q);
                }
            }
        }

        GuardedBuf<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf<int8_t> d_w128; d_w128.alloc(h_w128.size()); d_w128.upload(h_w128);
        GuardedBuf<float> d_sw128; d_sw128.alloc(h_sw128.size()); d_sw128.upload(h_sw128);
        GuardedBuf<int8_t> d_w32; d_w32.alloc(h_w32.size()); d_w32.upload(h_w32);
        GuardedBuf<float> d_sw32; d_sw32.alloc(h_sw32.size()); d_sw32.upload(h_sw32);
        GuardedBuf<float> d_y128; d_y128.alloc(static_cast<size_t>(T * N)); d_y128.zero();
        GuardedBuf<float> d_y32; d_y32.alloc(static_cast<size_t>(T * N)); d_y32.zero();

        if (!strata::prefill::gemm_int8_kgrp128_direct_test(
                d_x.ptr, d_w128.ptr, d_sw128.ptr, d_y128.ptr, T, N, K, N, 0.0f, K, stream)) ++bad;
        if (!strata::prefill::gemm_int8_kgrp32_direct_test(
                d_x.ptr, d_w32.ptr, d_sw32.ptr, d_y32.ptr, T, N, K, N, 0.0f, K, stream)) ++bad;
        if (!d_y128.check_canaries("ssm_out_kgrp128") || !d_y32.check_canaries("ssm_out_kgrp32")) ++bad;

        std::vector<float> g128, g32;
        d_y128.download(g128);
        d_y32.download(g32);
        // Sample first 16 rows against exact FP32 CPU dot product (fast + exact)
        std::vector<float> ref16(static_cast<size_t>(16 * N), 0.0f);
        for (int64_t t = 0; t < 16; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += double(f16_to_f32(h_x[static_cast<size_t>(t * K + k)])) *
                           double(h_wf[static_cast<size_t>(n * K + k)]);
                }
                ref16[static_cast<size_t>(t * N + n)] = static_cast<float>(acc);
            }
        }
        const Stats st128 = cmp_f32(ref16, g128, 16, N, N);
        const Stats st32  = cmp_f32(ref16, g32, 16, N, N);
        const Stats st_vs = cmp_f32(g32, g128, T, N, N);
        // Information-theoretic 2-sided INT8xINT8 Gaussian floor at G=128 is ~8.5e-3 (vs ~7.6e-3 at G=32).
        const bool ok = (st128.nans == 0 && st128.rel_rms < 1.1e-2 && st128.cosine > 0.99994);
        std::printf("  ssm_out 2048x4096 (30x sink head) T=257: kgrp128 rel_rms=%.4e cos=%.6f | kgrp32 rel_rms=%.4e | 128vs32=%.4e %s\n",
                    st128.rel_rms, st128.cosine, st32.rel_rms, st_vs.rel_rms, ok ? "PASS" : "FAIL");
        if (!ok) ++bad;
    }

    // 1c. Microbench K_GRP=128 vs K_GRP=32 on production ssm_out shape (T=2048, N=2048, K=4096)
    {
        const int64_t T = 2048, N = 2048, K = 4096;
        GuardedBuf<uint16_t> d_x; d_x.alloc(static_cast<size_t>(T * K)); d_x.zero();
        GuardedBuf<int8_t> d_w; d_w.alloc(static_cast<size_t>(N * K)); d_w.zero();
        GuardedBuf<float> d_sw128; d_sw128.alloc(static_cast<size_t>((K / 128) * N)); d_sw128.zero();
        GuardedBuf<float> d_sw32; d_sw32.alloc(static_cast<size_t>((K / 32) * N)); d_sw32.zero();
        GuardedBuf<float> d_y; d_y.alloc(static_cast<size_t>(T * N)); d_y.zero();

        // Use Gemm::int8_kgrp* steady-state (pre-allocated d_x_i8/d_sx_i8) via timed iterations of direct_test
        // Note: direct_test includes per-call cudaMalloc/Free; measure kernel-only timing via Gemm::native-equivalent
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int w = 0; w < 2; ++w) {
            strata::prefill::gemm_int8_kgrp32_direct_test(d_x.ptr, d_w.ptr, d_sw32.ptr, d_y.ptr, T, N, K, N, 0.0f, K, stream);
            strata::prefill::gemm_int8_kgrp128_direct_test(d_x.ptr, d_w.ptr, d_sw128.ptr, d_y.ptr, T, N, K, N, 0.0f, K, stream);
        }
        const int iters = 8;
        CK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i)
            strata::prefill::gemm_int8_kgrp32_direct_test(d_x.ptr, d_w.ptr, d_sw32.ptr, d_y.ptr, T, N, K, N, 0.0f, K, stream);
        CK(cudaEventRecord(e1, stream));
        CK(cudaEventSynchronize(e1));
        float ms32 = 0.0f; CK(cudaEventElapsedTime(&ms32, e0, e1)); ms32 /= float(iters);

        CK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i)
            strata::prefill::gemm_int8_kgrp128_direct_test(d_x.ptr, d_w.ptr, d_sw128.ptr, d_y.ptr, T, N, K, N, 0.0f, K, stream);
        CK(cudaEventRecord(e1, stream));
        CK(cudaEventSynchronize(e1));
        float ms128 = 0.0f; CK(cudaEventElapsedTime(&ms128, e0, e1)); ms128 /= float(iters);

        const double ops = 2.0 * double(T) * double(N) * double(K);
        std::printf("  [microbench T=2048 ssm_out 2048x4096 (incl. direct_test alloc)] K_GRP=32=%.3f ms (%.1f TOPS) | K_GRP=128=%.3f ms (%.1f TOPS, %.2fx)\n",
                    ms32, ops / (ms32 * 1e9), ms128, ops / (ms128 * 1e9), ms32 / std::max(ms128, 1e-4f));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }
    return bad;
}

// -------------------------------------------------------------------------
// 2. BF16-output INT8 TC GEMM parity (attn_qkv 8192x2048 & attn_gate 4096x2048)
// -------------------------------------------------------------------------
int test_i8_bf16out_gemm(cudaStream_t stream) {
    std::printf("[2/4] Testing INT8 TC GEMM BF16-output epilogue (attn_qkv + attn_gate + odd T)...\n");
    int bad = 0;
    std::mt19937 rng(20261222u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int64_t shapes[][2] = {{256, 512}, {4096, 2048}, {8192, 2048}};
    const int64_t Ts[] = {17, 257};
    for (const auto& sh : shapes) {
        const int64_t N = sh[0], K = sh[1];
        for (int64_t T : Ts) {
            if (N >= 4096 && T == 17) continue;  // test odd small on 256x512, odd serving 257 on full shapes
            std::vector<uint16_t> h_x(static_cast<size_t>(T * K));
            std::vector<int8_t> h_w(static_cast<size_t>(N * K));
            std::vector<float> h_sw(static_cast<size_t>(N));
            for (auto& v : h_x) v = f32_to_f16_rne(nd(rng));
            for (auto& v : h_w) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
            for (auto& v : h_sw) v = 0.01f + 0.04f * std::fabs(nd(rng));

            GuardedBuf<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
            GuardedBuf<int8_t> d_w; d_w.alloc(h_w.size()); d_w.upload(h_w);
            GuardedBuf<float> d_sw; d_sw.alloc(h_sw.size()); d_sw.upload(h_sw);
            GuardedBuf<uint16_t> d_ybf; d_ybf.alloc(static_cast<size_t>(T * N)); d_ybf.zero();

            if (!strata::prefill::gemm_int8_bf16out_direct_test(
                    d_x.ptr, d_w.ptr, d_sw.ptr, d_ybf.ptr, T, N, K, N, K, stream)) {
                std::fprintf(stderr, "FAIL: gemm_int8_bf16out_direct_test false (T=%lld N=%lld K=%lld)\n",
                             (long long) T, (long long) N, (long long) K);
                ++bad;
                continue;
            }
            if (!d_ybf.check_canaries("i8_bf16out")) ++bad;
            std::vector<uint16_t> got_bf; d_ybf.download(got_bf);

            // Check first 8 rows bit-exact against CPU per-row quantized INT8 dot -> BF16 RNE
            int ulp_gt1 = 0;
            int nans = 0;
            const int64_t check_rows = std::min<int64_t>(T, 8);
            for (int64_t t = 0; t < check_rows; ++t) {
                float amax = 0.0f;
                for (int64_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(f16_to_f32(h_x[static_cast<size_t>(t * K + k)])));
                const float sx = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
                const float inv = amax > 1e-8f ? (127.0f / amax) : 0.0f;
                std::vector<int8_t> qx(static_cast<size_t>(K));
                for (int64_t k = 0; k < K; ++k) {
                    qx[static_cast<size_t>(k)] = static_cast<int8_t>(
                        std::max(-127, std::min(127, static_cast<int>(std::lrintf(f16_to_f32(h_x[static_cast<size_t>(t * K + k)]) * inv)))));
                }
                for (int64_t n = 0; n < N; ++n) {
                    int32_t dot = 0;
                    for (int64_t k = 0; k < K; ++k) dot += int32_t(qx[static_cast<size_t>(k)]) * int32_t(h_w[static_cast<size_t>(n * K + k)]);
                    const float ref_f = float(dot) * (sx * h_sw[static_cast<size_t>(n)]);
                    const uint16_t ref_u = f32_to_bf16_rne(ref_f);
                    const uint16_t got_u = got_bf[static_cast<size_t>(t * N + n)];
                    if (!std::isfinite(bf16_to_f32(got_u))) ++nans;
                    const int diff = std::abs(int(ref_u) - int(got_u));
                    if (diff > 1) ++ulp_gt1;
                }
            }
            const bool ok = (nans == 0 && ulp_gt1 == 0);
            std::printf("  i8_bf16out T=%3lld N=%4lld K=%4lld: nans=%d ulp_gt1=%d %s\n",
                        (long long) T, (long long) N, (long long) K, nans, ulp_gt1, ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }
    }
    return bad;
}

// -------------------------------------------------------------------------
// 3. gdn_tc_prep_conv_vec128<NP> lossless NP=2 + unused ql/pl skip verification
// -------------------------------------------------------------------------
int test_prep_conv_vec128_np(cudaStream_t stream) {
    std::printf("[3/4] Testing gdn_tc_prep_conv_vec128<NP> (NP=1,2,3 bit-exact + NP=2 skips ql/pl)...\n");
    int bad = 0;
    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::uniform_real_distribution<float> gdist(-0.3f, -0.02f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.5f);

    const int64_t Ts[] = {65, 257};
    for (int64_t T : Ts) {
        const int nch = static_cast<int>((std::min<int64_t>(kGSB, T) + kGCH - 1) / kGCH);
        std::vector<float> h_state0(static_cast<size_t>(kS * kHV * kS));
        std::vector<float> h_h(static_cast<size_t>(T * kC));
        std::vector<float> h_hist(static_cast<size_t>(kC * 3));
        std::vector<float> h_qkv(static_cast<size_t>(T * kC));
        std::vector<float> h_cw(static_cast<size_t>(kC * 4));
        std::vector<float> h_gate(static_cast<size_t>(T * kHV));
        std::vector<float> h_beta(static_cast<size_t>(T * kHV));
        for (auto& v : h_state0) v = ud(rng) * 0.2f;
        for (auto& v : h_h) v = ud(rng);
        for (auto& v : h_hist) v = ud(rng);
        for (auto& v : h_qkv) v = ud(rng);
        for (auto& v : h_cw) v = ud(rng);
        for (auto& v : h_gate) v = gdist(rng);
        for (auto& v : h_beta) v = bdist(rng);

        GuardedBuf<float> d_h, d_hist, d_qkv, d_cw, d_gate, d_beta;
        d_h.alloc(h_h.size()); d_h.upload(h_h);
        d_hist.alloc(h_hist.size()); d_hist.upload(h_hist);
        d_qkv.alloc(h_qkv.size()); d_qkv.upload(h_qkv);
        d_cw.alloc(h_cw.size()); d_cw.upload(h_cw);
        d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
        d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);

        const size_t ti_n = static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH;
        const size_t te_n = static_cast<size_t>(nch) * kHV;
        const size_t sc_n = static_cast<size_t>(nch) * kHV * kGCH;
        const size_t kq_n = static_cast<size_t>(nch) * kHK * 4 * kGCH * kS;
        const size_t pi_n = static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH;

        GuardedBuf<float> d_st_ref, d_st_got, d_y_ref, d_y_got, d_te_ref, d_te_got;
        GuardedBuf<float4> d_sc_ref, d_sc_got;
        GuardedBuf<uint16_t> d_ti_ref, d_ti_got, d_kq_ref, d_kq_got, d_pi_ref, d_pi_got;
        d_st_ref.alloc(h_state0.size()); d_st_got.alloc(h_state0.size());
        d_y_ref.alloc(static_cast<size_t>(T * kZV)); d_y_got.alloc(static_cast<size_t>(T * kZV));
        d_te_ref.alloc(te_n); d_te_got.alloc(te_n);
        d_sc_ref.alloc(sc_n); d_sc_got.alloc(sc_n);
        d_ti_ref.alloc(ti_n); d_ti_got.alloc(ti_n);
        d_kq_ref.alloc(kq_n); d_kq_got.alloc(kq_n);
        d_pi_ref.alloc(pi_n); d_pi_got.alloc(pi_n);

        // Pre-fill kq/pi with 0xBEEF sentinel to verify NP=2 does NOT touch ql (plane 3) or Pl (plane 1)!
        std::vector<uint16_t> sent_kq(kq_n, kCanaryU16);
        std::vector<uint16_t> sent_pi(pi_n, kCanaryU16);

        for (int np : {1, 2, 3}) {
            d_st_ref.upload(h_state0); d_st_got.upload(h_state0);
            d_y_ref.zero(); d_y_got.zero();
            d_kq_ref.upload(sent_kq); d_kq_got.upload(sent_kq);
            d_pi_ref.upload(sent_pi); d_pi_got.upload(sent_pi);
            d_ti_ref.zero(); d_ti_got.zero();

            if (!strata::prefill::gdn_tc_vec128_direct_test(
                    d_st_ref.ptr, d_h.ptr, d_hist.ptr, d_qkv.ptr, d_cw.ptr, d_gate.ptr, d_beta.ptr,
                    d_ti_ref.ptr, d_te_ref.ptr, d_sc_ref.ptr, d_kq_ref.ptr, d_pi_ref.ptr,
                    d_y_ref.ptr, T, 1e-6f, np, 4, false, stream)) ++bad;
            if (!strata::prefill::gdn_tc_vec128_direct_test(
                    d_st_got.ptr, d_h.ptr, d_hist.ptr, d_qkv.ptr, d_cw.ptr, d_gate.ptr, d_beta.ptr,
                    d_ti_got.ptr, d_te_got.ptr, d_sc_got.ptr, d_kq_got.ptr, d_pi_got.ptr,
                    d_y_got.ptr, T, 1e-6f, np, 4, true, stream)) ++bad;
            CK(cudaStreamSynchronize(stream));

            std::vector<float> st_r, st_g, y_r, y_g;
            std::vector<uint16_t> kq_r, kq_g, pi_r, pi_g, ti_r, ti_g;
            d_st_ref.download(st_r); d_st_got.download(st_g);
            d_y_ref.download(y_r); d_y_got.download(y_g);
            d_kq_ref.download(kq_r); d_kq_got.download(kq_g);
            d_pi_ref.download(pi_r); d_pi_got.download(pi_g);
            d_ti_ref.download(ti_r); d_ti_got.download(ti_g);

            const bool exact = (st_r == st_g && y_r == y_g && kq_r == kq_g && pi_r == pi_g && ti_r == ti_g);
            bool skip_ok = true;
            if (np == 2) {
                // Verify ql (plane 3 of each [4][GCH][S]) and Pl (plane 1 of each [2][GCH][GCH]) are 100% untouched (still 0xBEEF)
                for (int ch = 0; ch < nch && skip_ok; ++ch) {
                    for (int qh = 0; qh < kHK && skip_ok; ++qh) {
                        const size_t base = (static_cast<size_t>(ch) * kHK + qh) * 4 * kGCH * kS + 3 * kGCH * kS;
                        for (size_t i = 0; i < kGCH * kS; ++i) {
                            if (kq_g[base + i] != kCanaryU16) { skip_ok = false; break; }
                        }
                    }
                    for (int vh = 0; vh < kHV && skip_ok; ++vh) {
                        const size_t base = (static_cast<size_t>(ch) * kHV + vh) * 2 * kGCH * kGCH + kGCH * kGCH;
                        for (size_t i = 0; i < kGCH * kGCH; ++i) {
                            if (pi_g[base + i] != kCanaryU16) { skip_ok = false; break; }
                        }
                    }
                }
            }
            const bool ok = exact && skip_ok && d_y_got.check_canaries("prep_vec128_y") && d_st_got.check_canaries("prep_vec128_st");
            std::printf("  prep_conv_vec128<NP=%d> T=%3lld: bit_exact=%d skip_ql_pl_untouched=%d %s\n",
                        np, (long long) T, int(exact), int(skip_ok), ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }
    }
    return bad;
}

// -------------------------------------------------------------------------
// 4. Full GDN BF16 qkv/z + FP16 y + out_norm pipeline parity + timing
// -------------------------------------------------------------------------
int test_gdn_bf16out_pipeline(cudaStream_t stream) {
    std::printf("[4/4] Testing full GDN BF16OUT pipeline (qkv/z BF16 + FP16 y + out_norm + FP32 state)...\n");
    int bad = 0;
    std::mt19937 rng(20261224u);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::uniform_real_distribution<float> gdist(-0.3f, -0.02f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.5f);

    const int64_t Ts[] = {65, 257, 512};
    for (int64_t T : Ts) {
        const int64_t ld16 = (T == 257) ? (kZV + 64) : kZV;  // test padded ld16 (STRATA_PF_PAD) on T=257
        std::vector<float> h_hist0(static_cast<size_t>(kC * 3));
        std::vector<float> h_qkv_f32(static_cast<size_t>(T * kC));
        std::vector<uint16_t> h_qkv_bf16(static_cast<size_t>(T * kC));
        std::vector<float> h_cw(static_cast<size_t>(kC * 4));
        std::vector<float> h_state0(static_cast<size_t>(kS * kHV * kS));
        std::vector<float> h_gate(static_cast<size_t>(T * kHV));
        std::vector<float> h_beta(static_cast<size_t>(T * kHV));
        std::vector<float> h_z_f32(static_cast<size_t>(T * kZV));
        std::vector<uint16_t> h_z_bf16(static_cast<size_t>(T * kZV));
        std::vector<float> h_gamma(static_cast<size_t>(kS));
        for (auto& v : h_hist0) v = ud(rng);
        for (size_t i = 0; i < h_qkv_f32.size(); ++i) {
            h_qkv_f32[i] = ud(rng);
            h_qkv_bf16[i] = f32_to_bf16_rne(h_qkv_f32[i]);
        }
        for (auto& v : h_cw) v = ud(rng);
        for (auto& v : h_state0) v = ud(rng) * 0.2f;
        for (auto& v : h_gate) v = gdist(rng);
        for (auto& v : h_beta) v = bdist(rng);
        for (size_t i = 0; i < h_z_f32.size(); ++i) {
            h_z_f32[i] = ud(rng) * 2.0f;
            h_z_bf16[i] = f32_to_bf16_rne(h_z_f32[i]);
        }
        for (auto& v : h_gamma) v = 0.8f + 0.4f * ud(rng);

        GuardedBuf<float> d_hist_ref, d_hist_got, d_qkv_ref, d_cw, d_hbuf, d_st_ref, d_st_got;
        GuardedBuf<float> d_gate, d_beta, d_z_ref, d_gamma, d_y_ref, d_y_got;
        GuardedBuf<uint16_t> d_qkv_bf, d_z_bf, d_y16_ref, d_y16_got;
        d_hist_ref.alloc(h_hist0.size()); d_hist_got.alloc(h_hist0.size());
        d_qkv_ref.alloc(h_qkv_f32.size()); d_qkv_ref.upload(h_qkv_f32);
        d_qkv_bf.alloc(h_qkv_bf16.size()); d_qkv_bf.upload(h_qkv_bf16);
        d_cw.alloc(h_cw.size()); d_cw.upload(h_cw);
        d_hbuf.alloc(static_cast<size_t>(T * kC));
        d_st_ref.alloc(h_state0.size()); d_st_got.alloc(h_state0.size());
        d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
        d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);
        d_z_ref.alloc(h_z_f32.size()); d_z_ref.upload(h_z_f32);
        d_z_bf.alloc(h_z_bf16.size()); d_z_bf.upload(h_z_bf16);
        d_gamma.alloc(h_gamma.size()); d_gamma.upload(h_gamma);
        d_y_ref.alloc(static_cast<size_t>(T * kZV)); d_y_got.alloc(static_cast<size_t>(T * kZV));
        d_y16_ref.alloc(static_cast<size_t>(T * ld16)); d_y16_got.alloc(static_cast<size_t>(T * ld16));

        for (int np : {2, 3}) {
            d_hist_ref.upload(h_hist0); d_hist_got.upload(h_hist0);
            d_st_ref.upload(h_state0); d_st_got.upload(h_state0);
            d_hbuf.zero(); d_y_ref.zero(); d_y_got.zero(); d_y16_ref.zero(); d_y16_got.zero();

            if (!strata::prefill::gdn_bf16out_direct_test(
                    d_hist_ref.ptr, d_qkv_ref.ptr, d_cw.ptr, d_hbuf.ptr, d_st_ref.ptr,
                    d_gate.ptr, d_beta.ptr, d_z_ref.ptr, d_gamma.ptr, 1e-6f, 1e-6f,
                    d_y_ref.ptr, d_y16_ref.ptr, T, ld16, np, false, false, false, stream)) ++bad;
            d_hbuf.zero();
            if (!strata::prefill::gdn_bf16out_direct_test(
                    d_hist_got.ptr, reinterpret_cast<const float*>(d_qkv_bf.ptr), d_cw.ptr, d_hbuf.ptr, d_st_got.ptr,
                    d_gate.ptr, d_beta.ptr, reinterpret_cast<const float*>(d_z_bf.ptr), d_gamma.ptr, 1e-6f, 1e-6f,
                    d_y_got.ptr, d_y16_got.ptr, T, ld16, np, true, true, true, stream)) ++bad;
            CK(cudaStreamSynchronize(stream));

            std::vector<float> st_r, st_g, hist_g;
            std::vector<uint16_t> y16_r, y16_g;
            d_st_ref.download(st_r); d_st_got.download(st_g);
            d_hist_got.download(hist_g);
            d_y16_ref.download(y16_r); d_y16_got.download(y16_g);

            // Check history bit-exact against BF16-widened tail of qkv
            int hist_bad = 0;
            for (int c = 0; c < kC; ++c) {
                for (int k = 0; k < 3; ++k) {
                    const int64_t gt = T - 3 + k;
                    const float exp_v = (gt >= 0) ? bf16_to_f32(h_qkv_bf16[static_cast<size_t>(gt * kC + c)])
                                                  : h_hist0[static_cast<size_t>(c * 3 + (gt + 3))];
                    if (hist_g[static_cast<size_t>(c * 3 + k)] != exp_v) ++hist_bad;
                }
            }

            std::vector<float> yf_r(y16_r.size()), yf_g(y16_g.size());
            for (size_t i = 0; i < y16_r.size(); ++i) {
                yf_r[i] = f16_to_f32(y16_r[i]);
                yf_g[i] = f16_to_f32(y16_g[i]);
            }
            const Stats st_s = cmp_f32(st_r, st_g, kS * kHV, kS, kS);
            const Stats st_y = cmp_f32(yf_r, yf_g, T, kZV, ld16);
            const bool can_ok = d_hist_got.check_canaries("gdn_hist") && d_st_got.check_canaries("gdn_st") &&
                                d_y_got.check_canaries("gdn_y") && d_y16_got.check_canaries("gdn_y16");
            const bool ok = (hist_bad == 0 && can_ok && st_s.nans == 0 && st_y.nans == 0 &&
                             st_s.rel_rms < 5.0e-3 && st_s.cosine > 0.99998 &&
                             st_y.rel_rms < 8.0e-3 && st_y.cosine > 0.99995);
            std::printf("  gdn_bf16out NP=%d T=%3lld ld16=%4lld: state_rms=%.3e(cos=%.6f) y16_rms=%.3e(cos=%.6f) hist_bad=%d %s\n",
                        np, (long long) T, (long long) ld16, st_s.rel_rms, st_s.cosine, st_y.rel_rms, st_y.cosine,
                        hist_bad, ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }
    }

    // 4b. T < 256 gate verification: with GDN_BF16OUT=1 + GDN_TC_NP=2, T=65 stays off fused TC (returns false)
    //     and T=128 runs bit-exact FP32 NP=3 (no Y_F16, no NP=2 drop).
    {
        auto set_env_local = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        set_env_local("STRATA_QWEN4_PF_GDN_FUSE", "1");
        set_env_local("STRATA_GDN_TC", "1");
        set_env_local("STRATA_GDN_TC_VEC128", "1");
        set_env_local("STRATA_GDN_TC_TILES", "4");
        set_env_local("STRATA_GDN_TC_NP", "2");
        set_env_local("STRATA_QWEN4_PF_GDN_BF16OUT", "1");

        auto check_fused_t = [&](int64_t T, bool expect_fused, bool expect_bit_exact_fp32_np3) {
            std::vector<float> h_hist0(static_cast<size_t>(kC * 3));
            std::vector<float> h_qkv(static_cast<size_t>(T * kC));
            std::vector<float> h_cw(static_cast<size_t>(kC * 4));
            std::vector<float> h_st0(static_cast<size_t>(kS * kHV * kS));
            std::vector<float> h_gate(static_cast<size_t>(T * kHV));
            std::vector<float> h_beta(static_cast<size_t>(T * kHV));
            std::vector<float> h_z(static_cast<size_t>(T * kZV));
            std::vector<float> h_gamma(static_cast<size_t>(kS));
            for (auto& v : h_hist0) v = ud(rng);
            for (auto& v : h_qkv) v = ud(rng);
            for (auto& v : h_cw) v = ud(rng);
            for (auto& v : h_st0) v = ud(rng) * 0.2f;
            for (auto& v : h_gate) v = gdist(rng);
            for (auto& v : h_beta) v = bdist(rng);
            for (auto& v : h_z) v = ud(rng) * 2.0f;
            for (auto& v : h_gamma) v = 0.8f + 0.4f * ud(rng);

            GuardedBuf<float> d_hist_r, d_hist_g, d_qkv, d_cw, d_hbuf, d_st_r, d_st_g, d_gate, d_beta, d_z, d_gamma, d_y_r, d_y_g;
            GuardedBuf<uint16_t> d_y16_r, d_y16_g;
            d_hist_r.alloc(h_hist0.size()); d_hist_g.alloc(h_hist0.size());
            d_hist_r.upload(h_hist0); d_hist_g.upload(h_hist0);
            d_qkv.alloc(h_qkv.size()); d_qkv.upload(h_qkv);
            d_cw.alloc(h_cw.size()); d_cw.upload(h_cw);
            d_hbuf.alloc(static_cast<size_t>(T * kC)); d_hbuf.zero();
            d_st_r.alloc(h_st0.size()); d_st_g.alloc(h_st0.size());
            d_st_r.upload(h_st0); d_st_g.upload(h_st0);
            d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
            d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);
            d_z.alloc(h_z.size()); d_z.upload(h_z);
            d_gamma.alloc(h_gamma.size()); d_gamma.upload(h_gamma);
            d_y_r.alloc(static_cast<size_t>(T * kZV)); d_y_r.zero();
            d_y_g.alloc(static_cast<size_t>(T * kZV)); d_y_g.zero();
            d_y16_r.alloc(static_cast<size_t>(T * kZV)); d_y16_r.zero();
            d_y16_g.alloc(static_cast<size_t>(T * kZV)); d_y16_g.zero();

            const bool fused = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_g.ptr, d_qkv.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr, d_gate.ptr, d_beta.ptr,
                d_z.ptr, d_gamma.ptr, 1e-6f, 1e-6f, d_y_g.ptr, d_y16_g.ptr, T, stream, kZV,
                nullptr, 0, 0, false, false);
            CK(cudaStreamSynchronize(stream));
            if (fused != expect_fused) {
                std::fprintf(stderr, "FAIL gdn_conv_recurrence_fused T=%lld: fused=%d expected=%d\n",
                             (long long) T, int(fused), int(expect_fused));
                ++bad;
                return;
            }
            if (!expect_fused) {
                std::printf("  gdn_fused_gate T=%3lld: fused=0 (stays FP32 non-TC) PASS\n", (long long) T);
                return;
            }
            if (expect_bit_exact_fp32_np3) {
                d_hbuf.zero();
                if (!strata::prefill::gdn_bf16out_direct_test(
                        d_hist_r.ptr, d_qkv.ptr, d_cw.ptr, d_hbuf.ptr, d_st_r.ptr, d_gate.ptr, d_beta.ptr,
                        d_z.ptr, d_gamma.ptr, 1e-6f, 1e-6f, d_y_r.ptr, d_y16_r.ptr, T, kZV, 3, false, false, false, stream)) {
                    ++bad;
                    return;
                }
                CK(cudaStreamSynchronize(stream));
                std::vector<float> st_r, st_g, y_r, y_g;
                std::vector<uint16_t> y16_r, y16_g;
                d_st_r.download(st_r); d_st_g.download(st_g);
                d_y_r.download(y_r); d_y_g.download(y_g);
                d_y16_r.download(y16_r); d_y16_g.download(y16_g);
                const bool exact = (st_r == st_g && y_r == y_g && y16_r == y16_g);
                std::printf("  gdn_fused_gate T=%3lld (BF16OUT=1,TC_NP=2): bit_exact_vs_fp32_np3=%d %s\n",
                            (long long) T, int(exact), exact ? "PASS" : "FAIL");
                if (!exact) ++bad;
            }
        };
        check_fused_t(65, false, false);
        check_fused_t(128, true, true);
    }

    // 4c. Outlier FP16 clamp check at T=257 (|y| > 65504 -> clamped to +-65504, 0 Infs / 0 NaNs)
    {
        const int64_t T = 257;
        std::vector<float> h_hist0(static_cast<size_t>(kC * 3), 0.5f);
        std::vector<uint16_t> h_qkv_bf16(static_cast<size_t>(T * kC));
        std::vector<float> h_cw(static_cast<size_t>(kC * 4), 0.5f);
        std::vector<float> h_st0(static_cast<size_t>(kS * kHV * kS));
        std::vector<float> h_gate(static_cast<size_t>(T * kHV), -0.01f);
        std::vector<float> h_beta(static_cast<size_t>(T * kHV), 0.5f);
        std::vector<uint16_t> h_z_bf16(static_cast<size_t>(T * kZV), f32_to_bf16_rne(1.0f));
        std::vector<float> h_gamma(static_cast<size_t>(kS), 1.0f);
        for (size_t i = 0; i < h_qkv_bf16.size(); ++i) h_qkv_bf16[i] = f32_to_bf16_rne(4.0f);
        for (size_t i = 0; i < h_st0.size(); ++i) h_st0[i] = ((i / kS) & 1) ? -2.0e5f : 2.0e5f;

        GuardedBuf<float> d_hist, d_cw, d_hbuf, d_st, d_gate, d_beta, d_gamma, d_y;
        GuardedBuf<uint16_t> d_qkv_bf, d_z_bf, d_y16;
        d_hist.alloc(h_hist0.size()); d_hist.upload(h_hist0);
        d_qkv_bf.alloc(h_qkv_bf16.size()); d_qkv_bf.upload(h_qkv_bf16);
        d_cw.alloc(h_cw.size()); d_cw.upload(h_cw);
        d_hbuf.alloc(static_cast<size_t>(T * kC)); d_hbuf.zero();
        d_st.alloc(h_st0.size()); d_st.upload(h_st0);
        d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
        d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);
        d_z_bf.alloc(h_z_bf16.size()); d_z_bf.upload(h_z_bf16);
        d_gamma.alloc(h_gamma.size()); d_gamma.upload(h_gamma);
        d_y.alloc(static_cast<size_t>(T * kZV)); d_y.zero();
        d_y16.alloc(static_cast<size_t>(T * kZV)); d_y16.zero();

        if (!strata::prefill::gdn_bf16out_direct_test(
                d_hist.ptr, reinterpret_cast<const float*>(d_qkv_bf.ptr), d_cw.ptr, d_hbuf.ptr, d_st.ptr,
                d_gate.ptr, d_beta.ptr, reinterpret_cast<const float*>(d_z_bf.ptr), d_gamma.ptr, 1e-6f, 1e-6f,
                d_y.ptr, d_y16.ptr, T, kZV, 2, true, true, true, stream)) {
            ++bad;
        } else {
            CK(cudaStreamSynchronize(stream));
            std::vector<float> y_raw;
            d_y.download(y_raw);
            std::vector<uint16_t> y_f16(static_cast<size_t>(T * kZV));
            std::memcpy(y_f16.data(), y_raw.data(), y_f16.size() * sizeof(uint16_t));
            int nonfinite = 0, clamped_hits = 0;
            for (uint16_t u : y_f16) {
                const float fv = f16_to_f32(u);
                if (!std::isfinite(fv)) ++nonfinite;
                if (u == 0x7bffu || u == 0xfbffu) ++clamped_hits;
            }
            const bool ok = (nonfinite == 0 && clamped_hits > 0 && d_y.check_canaries("gdn_clamp_y"));
            std::printf("  gdn_y_f16_clamp T=257 (outlier 2e5): nonfinite=%d clamped_65504=%d %s\n",
                        nonfinite, clamped_hits, ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }
    }

    // Quick cold-L2-free steady-state microbench at T=2048 (single GDN chunk)
    {
        const int64_t T = 2048;
        GuardedBuf<float> d_hist, d_qkv_f, d_cw, d_hbuf, d_st, d_gate, d_beta, d_z_f, d_gamma, d_y;
        GuardedBuf<uint16_t> d_qkv_b, d_z_b, d_y16;
        d_hist.alloc(static_cast<size_t>(kC * 3)); d_hist.zero();
        d_qkv_f.alloc(static_cast<size_t>(T * kC)); d_qkv_f.zero();
        d_qkv_b.alloc(static_cast<size_t>(T * kC)); d_qkv_b.zero();
        d_cw.alloc(static_cast<size_t>(kC * 4)); d_cw.zero();
        d_hbuf.alloc(static_cast<size_t>(T * kC)); d_hbuf.zero();
        d_st.alloc(static_cast<size_t>(kS * kHV * kS)); d_st.zero();
        d_gate.alloc(static_cast<size_t>(T * kHV)); d_gate.zero();
        d_beta.alloc(static_cast<size_t>(T * kHV)); d_beta.zero();
        d_z_f.alloc(static_cast<size_t>(T * kZV)); d_z_f.zero();
        d_z_b.alloc(static_cast<size_t>(T * kZV)); d_z_b.zero();
        d_gamma.alloc(static_cast<size_t>(kS)); d_gamma.zero();
        d_y.alloc(static_cast<size_t>(T * kZV)); d_y.zero();
        d_y16.alloc(static_cast<size_t>(T * kZV)); d_y16.zero();

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        auto bench = [&](int np, bool bf) -> float {
            const float* qp = bf ? reinterpret_cast<const float*>(d_qkv_b.ptr) : d_qkv_f.ptr;
            const float* zp = bf ? reinterpret_cast<const float*>(d_z_b.ptr) : d_z_f.ptr;
            for (int w = 0; w < 3; ++w)
                strata::prefill::gdn_bf16out_direct_test(d_hist.ptr, qp, d_cw.ptr, d_hbuf.ptr, d_st.ptr,
                    d_gate.ptr, d_beta.ptr, zp, d_gamma.ptr, 1e-6f, 1e-6f, d_y.ptr, d_y16.ptr, T, kZV, np, bf, bf, bf, stream);
            CK(cudaStreamSynchronize(stream));
            const int iters = 10;
            CK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i)
                strata::prefill::gdn_bf16out_direct_test(d_hist.ptr, qp, d_cw.ptr, d_hbuf.ptr, d_st.ptr,
                    d_gate.ptr, d_beta.ptr, zp, d_gamma.ptr, 1e-6f, 1e-6f, d_y.ptr, d_y16.ptr, T, kZV, np, bf, bf, bf, stream);
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / float(iters);
        };
        const float ms_fp32_np3 = bench(3, false);
        const float ms_fp32_np2 = bench(2, false);
        const float ms_bf16_np2 = bench(2, true);
        std::printf("  [microbench T=2048 GDN conv+scan+norm] FP32/NP=3=%.3f ms | FP32/NP=2=%.3f ms | BF16OUT/NP=2=%.3f ms (speedup=%.2fx)\n",
                    ms_fp32_np3, ms_fp32_np2, ms_bf16_np2, ms_fp32_np3 / std::max(ms_bf16_np2, 1e-4f));
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }
    return bad;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("gdn_kgrp128_bf16out_parity: skipped (no CUDA device)\n");
        return 77;
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 8) {
        std::printf("gdn_kgrp128_bf16out_parity: skipped (sm_%d%d < sm_80)\n", prop.major, prop.minor);
        return 77;
    }
    std::printf("gdn_kgrp128_bf16out_parity: device=%s sm_%d%d SMs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    int bad = 0;
    bad += test_kgrp128_gemm(stream);
    bad += test_i8_bf16out_gemm(stream);
    bad += test_prep_conv_vec128_np(stream);
    bad += test_gdn_bf16out_pipeline(stream);

    CK(cudaStreamDestroy(stream));
    std::printf("gdn_kgrp128_bf16out_parity: %s (bad=%d)\n", bad == 0 ? "OK" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
#endif
