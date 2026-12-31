// engine/src/agx/tests/agx_vit_fa2_fp8_gpu_test.cu
// Real-Silicon GPU Verification, Odd-Tail Dual-Canary Guard, Ragged Isolation, Direct-16-bit
// 0-ULP Parity, CUDA-Graph Capture Safety, and Cold-L2 ABBA Benchmark for:
//   A) Direct-FP16/HF/BF16 ViT FA2 (`sm_80+`: sm_86 & sm_89) — 0-ULP vs FP32 + k_cast.
//   B) K_GRP=128 INT8 IMMA ViT Linear (`sm_80+`: 284 TOPS sm_86 fast path, FP16 + unaligned Q8_0)
//   C) Ada sm_89 FP8 E4M3 ViT FA2 (`sm_89+`, clean false fallback verified on sm_86) —
//      Smooth-K + Smooth-V + per-channel [72] V scaling + perm16 V_T + OutHF + Graph capture.

#ifndef STRATA_AGX_VIT_FA2_HD72
#define STRATA_AGX_VIT_FA2_HD72 1
#endif
#ifndef STRATA_AGX_VIT_INT8_IMMA_SM86
#define STRATA_AGX_VIT_INT8_IMMA_SM86 1
#endif
#include "strata/agx/vit_fa2_hd72.hpp"
#include "strata/agx/vit_int8_imma_sm86.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

using namespace strata::agx;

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
        CK(cudaMalloc(&raw, (n + 2 * kCanaryElems) * sizeof(T)));
        ptr = raw + kCanaryElems;
        std::vector<uint8_t> pat(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xC3u : 0x5Au);
        CK(cudaMemcpy(raw, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ptr + count, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> exp(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < exp.size(); ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xC3u : 0x5Au);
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
        CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        CK(cudaMemset(ptr, 0, count * sizeof(T)));
        CK(cudaStreamSynchronize(nullptr));
    }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

uint16_t host_f32_to_f16(float f, bool clamp_hf = true) noexcept {
    if (!std::isfinite(f)) return 0u;
    if (clamp_hf) f = std::max(-65504.0f, std::min(65504.0f, f));
    const __half h = __float2half_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2);
    return u;
}

float host_f16_to_f32(uint16_t u) noexcept {
    __half h{};
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

uint16_t host_f32_to_bf16(float f) noexcept {
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &b, 2);
    return u;
}

__global__ void l2_scrub_vit_kernel(uint4* __restrict__ buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        buf[i] = make_uint4(x, x + 1u, x + 2u, x + 3u);
    }
}

void flush_l2(uint4* d_scrub, size_t n_u4, uint32_t seed, cudaStream_t st) {
    const unsigned blk = static_cast<unsigned>(std::min<size_t>((n_u4 + 255) / 256, 65535));
    l2_scrub_vit_kernel<<<blk, 256, 0, st>>>(d_scrub, n_u4, seed);
}

bool quick_san_enabled() noexcept {
    const char* a = std::getenv("AGX_TEST_QUICK_SAN");
    return (a != nullptr && a[0] != '\0' && a[0] != '0');
}

struct Metrics {
    double max_abs = 0.0;
    double rel_l2_pct = 0.0;
    double min_cos = 1.0;
};

Metrics eval_metrics(const std::vector<float>& ref, const std::vector<float>& got, int rows, int cols) {
    Metrics m{};
    double s2 = 0.0, e2 = 0.0;
    for (int r = 0; r < rows; ++r) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int c = 0; c < cols; ++c) {
            const size_t i = static_cast<size_t>(r) * cols + c;
            const double a = ref[i];
            const double b = got[i];
            const double d = std::fabs(a - b);
            m.max_abs = std::max(m.max_abs, d);
            s2 += a * a;
            e2 += d * d;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        if (na > 1e-20 && nb > 1e-20) {
            m.min_cos = std::min(m.min_cos, dot / std::sqrt(na * nb));
        }
    }
    m.rel_l2_pct = 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));
    return m;
}

bool test_direct_out16_fa2(cudaStream_t st) {
    constexpr int HD = kVitFa2HeadDim;
    const int lengths[] = {1, 17, 63, 65, 129, 257};
    std::mt19937 rng(20261601u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int N : lengths) {
        const int H = 4;
        const int D = H * HD;
        std::vector<uint16_t> hQ(static_cast<size_t>(N) * D), hK(static_cast<size_t>(N) * D), hV(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < hQ.size(); ++i) {
            hQ[i] = host_f32_to_f16(nd(rng) * sc);
            hK[i] = host_f32_to_f16(nd(rng));
            hV[i] = host_f32_to_f16(nd(rng) + 1.5f);
        }
        GuardedBuf<uint16_t> dQ, dK, dV, dOutHF, dOutBF;
        GuardedBuf<float> dOutF32;
        dQ.alloc(hQ.size()); dQ.upload(hQ);
        dK.alloc(hK.size()); dK.upload(hK);
        dV.alloc(hV.size()); dV.upload(hV);
        dOutF32.alloc(hQ.size()); dOutF32.zero();
        dOutHF.alloc(hQ.size()); dOutHF.zero();
        dOutBF.alloc(hQ.size()); dOutBF.zero();

        std::string err;
        if (!vit_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dOutF32.ptr, N, H, D, 1.0f, nullptr, 0, 0, st, err) ||
            !vit_fa2_hd72_forward_f16_out16(dQ.ptr, dK.ptr, dV.ptr, dOutHF.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, err) ||
            !vit_fa2_hd72_forward_f16_out16(dQ.ptr, dK.ptr, dV.ptr, dOutBF.ptr, kVitFa2OutBF16, N, H, D, 1.0f, nullptr, 0, 0, st, err)) {
            std::fprintf(stderr, "FAIL Out16 FA2 launch N=%d: %s\n", N, err.c_str());
            return false;
        }
        CK(cudaStreamSynchronize(st));
        if (!dOutF32.check_canaries("fa2_outf32") || !dOutHF.check_canaries("fa2_outhf") || !dOutBF.check_canaries("fa2_outbf")) {
            return false;
        }

        std::vector<float> hF32;
        std::vector<uint16_t> hHF, hBF;
        dOutF32.download(hF32);
        dOutHF.download(hHF);
        dOutBF.download(hBF);
        for (size_t i = 0; i < hF32.size(); ++i) {
            if (hHF[i] != host_f32_to_f16(hF32[i], true)) {
                std::fprintf(stderr, "FAIL OutHF 0-ULP mismatch at N=%d idx=%zu\n", N, i);
                return false;
            }
            if (hBF[i] != host_f32_to_bf16(hF32[i])) {
                std::fprintf(stderr, "FAIL OutBF16 0-ULP mismatch at N=%d idx=%zu\n", N, i);
                return false;
            }
        }
    }
    std::printf("  [PASS] Direct OutHF & OutBF16 FA2 (N={1..257}): 0-ULP bit-exact + Dual-Canary PASS\n");
    return true;
}

bool test_int8_imma_sm86_gpu(cudaStream_t st, cublasHandle_t blas, uint4* d_scrub, size_t scrub_u4) {
    const bool qsan = quick_san_enabled();
    std::mt19937 rng(20260862u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float alpha = 1.0f, beta = 0.0f;

    struct Shape { const char* name; int M; int N; int K; bool use_q8_0; };
    const Shape shapes[] = {
        {"odd_i8_f16_29x64x4304",    29,   64, 4304, false},
        {"odd_i8_q80_29x64x4304",    29,   64, 4304, true},
        {"tile128_i8_f16_512x1152", 512, 1152, 4304, false},
        {"tile128_i8_q80_512x1152", 512, 1152, 4304, true},
    };

    for (const auto& s : shapes) {
        std::vector<uint16_t> hA(static_cast<size_t>(s.M) * s.K);
        std::vector<uint16_t> hW16(static_cast<size_t>(s.N) * s.K);
        std::vector<float> hWf(hW16.size());
        for (int m = 0; m < s.M; ++m) {
            for (int k = 0; k < s.K; ++k) {
                const float gain = (k == 400 || k == 4290) ? 40.0f : 1.0f;
                hA[static_cast<size_t>(m) * s.K + k] = host_f32_to_f16(nd(rng) * gain);
            }
        }
        for (int n = 0; n < s.N; ++n) {
            for (int k = 0; k < s.K; ++k) {
                const float sc = (k == 400 || k == 4290) ? (0.25f / 40.0f) : 0.25f;
                const float v = nd(rng) * sc;
                hW16[static_cast<size_t>(n) * s.K + k] = host_f32_to_f16(v);
                hWf[static_cast<size_t>(n) * s.K + k]  = host_f16_to_f32(hW16[static_cast<size_t>(n) * s.K + k]);
            }
        }

        GuardedBuf<uint16_t> dA, dW16;
        GuardedBuf<float> dY_ref, dY_i8;
        dA.alloc(hA.size()); dA.upload(hA);
        dW16.alloc(hW16.size()); dW16.upload(hW16);
        dY_ref.alloc(static_cast<size_t>(s.M) * s.N); dY_ref.zero();
        dY_i8.alloc(static_cast<size_t>(s.M) * s.N);  dY_i8.zero();

        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                         dW16.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                         dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL cuBLAS ref on %s\n", s.name);
            return false;
        }

        GuardedBuf<uint8_t> dW_q8;
        const void* w_src = dW16.ptr;
        int w_dtype = kVitInt8SrcF16;
        if (s.use_q8_0) {
            const size_t nb = hWf.size() / 32u;
            std::vector<uint8_t> hQ8(nb * 34u, 0u);
            for (size_t b = 0; b < nb; ++b) {
                float am = 0.0f;
                for (size_t j = 0; j < 32u; ++j) am = std::max(am, std::fabs(hWf[b * 32u + j]));
                const uint16_t d16 = host_f32_to_f16((am > 1e-30f) ? (am / 127.0f) : 0.0f);
                const float dr = host_f16_to_f32(d16);
                const float inv = (dr > 1e-30f) ? (1.0f / dr) : 0.0f;
                uint8_t* bp = hQ8.data() + b * 34u;
                bp[0] = static_cast<uint8_t>(d16 & 0xFFu);
                bp[1] = static_cast<uint8_t>(d16 >> 8);
                for (size_t j = 0; j < 32u; ++j) {
                    bp[2u + j] = static_cast<uint8_t>(vit_int8_imma_ref::f32_to_i8_sat(hWf[b * 32u + j] * inv));
                }
            }
            dW_q8.alloc(hQ8.size());
            dW_q8.upload(hQ8);
            w_src = dW_q8.ptr;
            w_dtype = kVitInt8SrcQ8_0;
        }

        if (!vit_int8_imma_sm86_register_weight(0, w_src, w_src, w_dtype, s.N, s.K, "v.blk.10.ffn_down.weight", st)) {
            std::fprintf(stderr, "FAIL INT8 register_weight on %s\n", s.name);
            return false;
        }
        std::string err;
        if (!vit_int8_imma_sm86_gemm(0, w_src, dA.ptr, kVitInt8SrcF16, s.M, s.N, s.K, dY_i8.ptr, err, st)) {
            std::fprintf(stderr, "FAIL INT8 gemm on %s: %s\n", s.name, err.c_str());
            return false;
        }
        CK(cudaStreamSynchronize(st));
        if (!dA.check_canaries(s.name) || !dY_i8.check_canaries(s.name)) return false;

        std::vector<float> hRef, hGot;
        dY_ref.download(hRef);
        dY_i8.download(hGot);
        const auto met = eval_metrics(hRef, hGot, s.M, s.N);
        std::printf("  [INT8 IMMA] %-24s relL2=%.3f%% min_cos=%.6f\n", s.name, met.rel_l2_pct, met.min_cos);
        if (met.rel_l2_pct > 2.5 || met.min_cos < 0.9985) {
            std::fprintf(stderr, "FAIL INT8 accuracy on %s\n", s.name);
            return false;
        }

        if (!qsan && s.M == 512 && !s.use_q8_0) {
            cudaEvent_t ev0, ev1;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            auto bench = [&](auto fn) {
                std::vector<float> ms;
                for (int it = 0; it < 6; ++it) {
                    flush_l2(d_scrub, scrub_u4, static_cast<uint32_t>(it + 10), st);
                    CK(cudaEventRecord(ev0, st));
                    fn();
                    CK(cudaEventRecord(ev1, st));
                    CK(cudaEventSynchronize(ev1));
                    float t = 0.0f;
                    CK(cudaEventElapsedTime(&t, ev0, ev1));
                    if (it >= 2) ms.push_back(t);
                }
                std::sort(ms.begin(), ms.end());
                return (2.0 * s.M * s.N * s.K) / (static_cast<double>(ms[ms.size() / 2]) * 1e9);
            };
            const double tf_f16 = bench([&] {
                (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                                    dW16.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                                    dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            });
            const double tf_i8 = bench([&] {
                std::string e;
                (void) vit_int8_imma_sm86_gemm(0, w_src, dA.ptr, kVitInt8SrcF16, s.M, s.N, s.K, dY_i8.ptr, e, st);
            });
            std::printf("  [Cold-L2 ABBA] INT8 IMMA 128x128 [512x1152x4304]: FP16=%.1f TF/s -> INT8=%.1f TOPS (%.2fx)\n",
                        tf_f16, tf_i8, tf_i8 / std::max(tf_f16, 1e-6));
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
        }

        // Verify CUDA Graph capture + 3x bitwise-identical replay on Q8_0 Prime-269.
        if (s.use_q8_0 && s.M == 29) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (!vit_int8_imma_sm86_gemm(0, w_src, dA.ptr, kVitInt8SrcF16, s.M, s.N, s.K, dY_i8.ptr, err, st)) {
                std::fprintf(stderr, "FAIL INT8 graph capture: %s\n", err.c_str());
                return false;
            }
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 3; ++rep) {
                dY_i8.zero();
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                std::vector<float> hRep;
                dY_i8.download(hRep);
                if (std::memcmp(hRep.data(), hGot.data(), hRep.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL INT8 graph replay %d mismatch\n", rep);
                    return false;
                }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            std::printf("  [PASS] INT8 IMMA Q8_0 Prime-269 CUDA Graph capture + 3x bitwise replay\n");
        }
    }
    vit_int8_imma_sm86_release_device(0);
    return true;
}

bool test_fp8_fa2_sm89_gpu(int cc, cudaStream_t st, uint4* d_scrub, size_t scrub_u4) {
    constexpr int HD = kVitFa2HeadDim;
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    if (cc < 89) {
        std::string err;
        GuardedBuf<uint16_t> dQ; dQ.alloc(16 * HD);
        GuardedBuf<float> dO; dO.alloc(16 * HD);
        if (vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dQ.ptr, dQ.ptr, dO.ptr, kVitFa2OutF32,
                                         16, 1, HD, 1.0f, nullptr, 0, 0, st, err)) {
            std::fprintf(stderr, "FAIL: vit_fp8_fa2_hd72_forward_f16 must return false on sm_%d\n", cc);
            return false;
        }
        std::printf("  [PASS] FP8 FA2 cleanly declines on sm_%d (%s)\n", cc, err.c_str());
        return true;
    }

    const bool qsan = quick_san_enabled();
    std::mt19937 rng(20268901u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Odd-tail + DC-biased V + outlier K parity (FP32 & Direct OutHF) + Dual-Canary.
    const int lengths[] = {1, 7, 17, 63, 64, 65, 127, 129, 257};
    for (int N : lengths) {
        const int H = (N <= 129) ? 4 : 16;
        const int D = H * HD;
        std::vector<uint16_t> hQ(static_cast<size_t>(N) * D), hK(static_cast<size_t>(N) * D), hV(static_cast<size_t>(N) * D);
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < H; ++h) {
                for (int d = 0; d < HD; ++d) {
                    const size_t i = static_cast<size_t>(t) * D + h * HD + d;
                    const float k_dc = (d == 3 || d == 47) ? 7.5f : 1.2f;
                    const float v_dc = ((d % 7) == 0) ? 3.5f : -1.0f;
                    hQ[i] = host_f32_to_f16(nd(rng) * sc);
                    hK[i] = host_f32_to_f16(nd(rng) + k_dc);
                    hV[i] = host_f32_to_f16(nd(rng) + v_dc);
                }
            }
        }
        GuardedBuf<uint16_t> dQ, dK, dV, dOutHF;
        GuardedBuf<float> dRef, dFp8;
        dQ.alloc(hQ.size()); dQ.upload(hQ);
        dK.alloc(hK.size()); dK.upload(hK);
        dV.alloc(hV.size()); dV.upload(hV);
        dRef.alloc(hQ.size()); dRef.zero();
        dFp8.alloc(hQ.size()); dFp8.zero();
        dOutHF.alloc(hQ.size()); dOutHF.zero();

        std::string err;
        if (!vit_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dRef.ptr, N, H, D, 1.0f, nullptr, 0, 0, st, err) ||
            !vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dFp8.ptr, kVitFa2OutF32, N, H, D, 1.0f, nullptr, 0, 0, st, err) ||
            !vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dOutHF.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, err)) {
            std::fprintf(stderr, "FAIL FP8 FA2 N=%d: %s\n", N, err.c_str());
            return false;
        }
        CK(cudaStreamSynchronize(st));
        if (!dFp8.check_canaries("fp8_fa2_f32") || !dOutHF.check_canaries("fp8_fa2_hf")) return false;

        std::vector<float> hRef, hFp8;
        std::vector<uint16_t> hHF;
        dRef.download(hRef);
        dFp8.download(hFp8);
        dOutHF.download(hHF);
        const auto m = eval_metrics(hRef, hFp8, N, D);
        if (m.min_cos < 0.999) {
            std::fprintf(stderr, "FAIL FP8 FA2 N=%d min_cos=%.6f < 0.999\n", N, m.min_cos);
            return false;
        }
        for (size_t i = 0; i < hFp8.size(); ++i) {
            if (hHF[i] != host_f32_to_f16(hFp8[i], true)) {
                std::fprintf(stderr, "FAIL FP8 FA2 OutHF 0-ULP mismatch at N=%d idx=%zu\n", N, i);
                return false;
            }
        }
        if (N == 257) {
            // CUDA Graph capture + 3x bitwise-identical replay.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (!vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dOutHF.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, err)) {
                std::fprintf(stderr, "FAIL FP8 FA2 graph capture: %s\n", err.c_str());
                return false;
            }
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 3; ++rep) {
                dOutHF.zero();
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> hRep;
                dOutHF.download(hRep);
                if (std::memcmp(hRep.data(), hHF.data(), hRep.size() * sizeof(uint16_t)) != 0) {
                    std::fprintf(stderr, "FAIL FP8 FA2 graph replay %d mismatch\n", rep);
                    return false;
                }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            std::printf("  [PASS] FP8 FA2 odd N={1..257} (min_cos=%.6f, OutHF 0-ULP, Graph capture + 3x replay PASS)\n", m.min_cos);
        }
    }

    // 2. Ragged cu_seqlens + zero cross-window leakage canary.
    {
        const std::vector<int> hCu = {0, 17, 17, 81, 146, 300};
        const int N = hCu.back(), H = 4, D = H * HD;
        std::vector<uint16_t> hQ(static_cast<size_t>(N) * D), hK(static_cast<size_t>(N) * D), hV(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < hQ.size(); ++i) {
            hQ[i] = host_f32_to_f16(nd(rng) * sc);
            hK[i] = host_f32_to_f16(nd(rng) + 1.5f);
            hV[i] = host_f32_to_f16(nd(rng) - 2.0f);
        }
        GuardedBuf<uint16_t> dQ, dK, dV;
        GuardedBuf<int> dCu;
        GuardedBuf<float> dRef, dO1, dO2;
        dQ.alloc(hQ.size()); dQ.upload(hQ);
        dK.alloc(hK.size()); dK.upload(hK);
        dV.alloc(hV.size()); dV.upload(hV);
        dCu.alloc(hCu.size()); dCu.upload(hCu);
        dRef.alloc(hQ.size()); dRef.zero();
        dO1.alloc(hQ.size()); dO1.zero();
        dO2.alloc(hQ.size()); dO2.zero();

        std::string err;
        if (!vit_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dRef.ptr, N, H, D, 1.0f, dCu.ptr, 5, 154, st, err) ||
            !vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dO1.ptr, kVitFa2OutF32, N, H, D, 1.0f, dCu.ptr, 5, 154, st, err)) {
            std::fprintf(stderr, "FAIL ragged FP8 FA2: %s\n", err.c_str());
            return false;
        }
        for (int t = 0; t < 17; ++t) {
            for (int d = 0; d < D; ++d) {
                hK[static_cast<size_t>(t) * D + d] = host_f32_to_f16(15.0f);
                hV[static_cast<size_t>(t) * D + d] = host_f32_to_f16(-18.0f);
            }
        }
        dK.upload(hK);
        dV.upload(hV);
        if (!vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dO2.ptr, kVitFa2OutF32, N, H, D, 1.0f, dCu.ptr, 5, 154, st, err)) {
            std::fprintf(stderr, "FAIL ragged FP8 FA2 mut: %s\n", err.c_str());
            return false;
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> hRef, hO1, hO2;
        dRef.download(hRef); dO1.download(hO1); dO2.download(hO2);
        const auto m = eval_metrics(hRef, hO1, N, D);
        if (m.min_cos < 0.999) {
            std::fprintf(stderr, "FAIL ragged FP8 FA2 min_cos=%.6f\n", m.min_cos);
            return false;
        }
        if (std::memcmp(&hO1[static_cast<size_t>(17) * D], &hO2[static_cast<size_t>(17) * D],
                        static_cast<size_t>(N - 17) * D * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL ragged FP8 FA2 cross-window leakage detected!\n");
            return false;
        }
        std::printf("  [PASS] Ragged cu_seqlens FP8 FA2 (min_cos=%.6f, cross_window_leak=0)\n", m.min_cos);
    }

    // 3. Cold-L2 ABBA benchmark at 1080p (N=8160) & 1440p (N=14400), H=16, HD=72.
    if (!qsan) {
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int N : {8160, 14400}) {
            constexpr int H = 16;
            constexpr int D = H * HD;
            std::vector<uint16_t> hQ(static_cast<size_t>(N) * D, host_f32_to_f16(0.25f * sc));
            std::vector<uint16_t> hK(static_cast<size_t>(N) * D, host_f32_to_f16(0.5f));
            std::vector<uint16_t> hV(static_cast<size_t>(N) * D, host_f32_to_f16(0.75f));
            GuardedBuf<uint16_t> dQ, dK, dV, dOut16;
            dQ.alloc(hQ.size()); dQ.upload(hQ);
            dK.alloc(hK.size()); dK.upload(hK);
            dV.alloc(hV.size()); dV.upload(hV);
            dOut16.alloc(hQ.size()); dOut16.zero();

            auto bench_ms = [&](auto fn) {
                std::vector<float> ms;
                for (int it = 0; it < 6; ++it) {
                    flush_l2(d_scrub, scrub_u4, static_cast<uint32_t>(it + 30), st);
                    CK(cudaEventRecord(ev0, st));
                    fn();
                    CK(cudaEventRecord(ev1, st));
                    CK(cudaEventSynchronize(ev1));
                    float t = 0.0f;
                    CK(cudaEventElapsedTime(&t, ev0, ev1));
                    if (it >= 2) ms.push_back(t);
                }
                std::sort(ms.begin(), ms.end());
                return static_cast<double>(ms[ms.size() / 2]);
            };

            const double ms_fp16_a = bench_ms([&] {
                std::string e;
                (void) vit_fa2_hd72_forward_f16_out16(dQ.ptr, dK.ptr, dV.ptr, dOut16.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, e);
            });
            const double ms_fp8_b = bench_ms([&] {
                std::string e;
                (void) vit_fp8_fa2_hd72_forward_f16(dQ.ptr, dK.ptr, dV.ptr, dOut16.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, e);
            });
            const double ms_fp16_c = bench_ms([&] {
                std::string e;
                (void) vit_fa2_hd72_forward_f16_out16(dQ.ptr, dK.ptr, dV.ptr, dOut16.ptr, kVitFa2OutHF, N, H, D, 1.0f, nullptr, 0, 0, st, e);
            });
            const double ms_fp16 = 0.5 * (ms_fp16_a + ms_fp16_c);
            const double flops = 4.0 * H * HD * static_cast<double>(N) * static_cast<double>(N);
            std::printf("  [Cold-L2 ABBA N=%5d] FP16-FA2-Out16=%.3f ms (%.1f TF/s) -> FP8-FA2-Out16=%.3f ms (%.1f TF/s, %.2fx)\n",
                        N, ms_fp16, flops / (ms_fp16 * 1e9), ms_fp8_b, flops / (ms_fp8_b * 1e9), ms_fp16 / ms_fp8_b);
        }
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
    }

    vit_fp8_fa2_hd72_release_device(0);
    return true;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "agx_vit_fa2_fp8_gpu_test: SKIP (no CUDA device available)\n");
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int cc = prop.major * 10 + prop.minor;
    std::printf("=== Strata-AGX ViT FP8 FA2 + Direct Out16 + sm_86 INT8 IMMA GPU Test (%s, sm_%d) ===\n", prop.name, cc);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 1;
    (void) cublasSetStream(blas, st);

    constexpr size_t kScrubU4 = (size_t(160) << 20) / sizeof(uint4);
    uint4* d_scrub = nullptr;
    CK(cudaMalloc(&d_scrub, kScrubU4 * sizeof(uint4)));

    bool ok = true;
    ok = ok && test_direct_out16_fa2(st);
    ok = ok && test_int8_imma_sm86_gpu(st, blas, d_scrub, kScrubU4);
    ok = ok && test_fp8_fa2_sm89_gpu(cc, st, d_scrub, kScrubU4);

    CK(cudaFree(d_scrub));
    (void) cublasDestroy(blas);
    CK(cudaStreamDestroy(st));
    if (!ok) return 1;
    std::printf("\nALL VIT FP8 FA2 / OUT16 / INT8 IMMA REAL-SILICON GPU TESTS PASS!\n");
    return 0;
}
