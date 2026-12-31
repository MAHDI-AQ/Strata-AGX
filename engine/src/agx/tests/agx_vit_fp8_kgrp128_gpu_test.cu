// src/agx/tests/agx_vit_fp8_kgrp128_gpu_test.cu - Real-Silicon Verification, Exact CPU-vs-GPU
// Parity, Odd-Tail Dual-Canary Guard, CUDA-Graph Capture Safety, Prime-269 (4304->4352) Outlier
// Accuracy, and Cold-L2 ABBA Benchmark for Ada (sm_89) K_GRP=128 Block-Scaled FP8 E4M3 QMMA.

#ifndef STRATA_AGX_VIT_FP8_KGRP128
#define STRATA_AGX_VIT_FP8_KGRP128 1
#endif
#include "strata/agx/vit_fp8_kgrp128.hpp"

#include <cublas_v2.h>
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

uint16_t host_f32_to_f16(float f) noexcept {
    if (!std::isfinite(f)) return 0u;
    f = std::max(-65504.0f, std::min(65504.0f, f));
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
    if (!std::isfinite(f)) return 0u;
    f = std::max(-3.3e38f, std::min(3.3e38f, f));
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float host_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

__global__ void l2_scrub_kgrp_kernel(uint4* __restrict__ buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        buf[i] = make_uint4(x, x + 1u, x + 2u, x + 3u);
    }
}

void flush_l2(uint4* d_scrub, size_t n_u4, uint32_t seed, cudaStream_t st) {
    const unsigned blk = static_cast<unsigned>(std::min<size_t>((n_u4 + 255) / 256, 65535));
    l2_scrub_kgrp_kernel<<<blk, 256, 0, st>>>(d_scrub, n_u4, seed);
}

bool quick_san_enabled() noexcept {
    const char* a = std::getenv("AGX_TEST_QUICK_SAN");
    return (a != nullptr && a[0] != '\0' && a[0] != '0');
}

/// Exact CPU vs GPU K_GRP=128 parity on Prime-269 K=4304->4352 with odd M=29, N=64 (FP16 & BF16)
bool run_exact_cpu_gpu_parity(cudaStream_t st, int src_dtype) {
    const bool is_bf16 = (src_dtype == kVitFp8SrcBF16);
    const char* tag = is_bf16 ? "BF16" : "FP16";
    constexpr int kM = 29, kN = 64, kK = 4304;
    std::mt19937 rng(is_bf16 ? 7712802u : 7712801u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> hA16(static_cast<size_t>(kM) * kK);
    std::vector<uint16_t> hW16(static_cast<size_t>(kN) * kK);
    std::vector<float> hAf(hA16.size()), hWf(hW16.size());
    for (int m = 0; m < kM; ++m) {
        for (int k = 0; k < kK; ++k) {
            const float gain = (k == 400 || k == 4290) ? 50.0f : 1.0f;
            const float v = nd(rng) * gain;
            const uint16_t u = is_bf16 ? host_f32_to_bf16(v) : host_f32_to_f16(v);
            hA16[static_cast<size_t>(m) * kK + k] = u;
            hAf[static_cast<size_t>(m) * kK + k]  = is_bf16 ? host_bf16_to_f32(u) : host_f16_to_f32(u);
        }
    }
    for (size_t i = 0; i < hW16.size(); ++i) {
        const float v = nd(rng) * 0.25f;
        const uint16_t u = is_bf16 ? host_f32_to_bf16(v) : host_f32_to_f16(v);
        hW16[i] = u;
        hWf[i]  = is_bf16 ? host_bf16_to_f32(u) : host_f16_to_f32(u);
    }

    std::vector<uint8_t> Aq, Wq;
    std::vector<float> Asc, Wsc;
    vit_fp8_kgrp128_ref::quantize_kgrp128_host(hAf.data(), kM, kK, Aq, Asc);
    vit_fp8_kgrp128_ref::quantize_kgrp128_host(hWf.data(), kN, kK, Wq, Wsc);
    std::vector<float> hY_cpu(static_cast<size_t>(kM) * kN, 0.0f);
    vit_fp8_kgrp128_ref::gemm_kgrp128_host(Aq.data(), Asc.data(), Wq.data(), Wsc.data(), hY_cpu.data(), kM, kN, kK);

    GuardedBuf<uint16_t> dA; dA.alloc(hA16.size()); dA.upload(hA16);
    GuardedBuf<uint16_t> dW; dW.alloc(hW16.size()); dW.upload(hW16);
    GuardedBuf<float> dY; dY.alloc(hY_cpu.size()); dY.zero();

    if (!vit_fp8_kgrp128_register_weight(0, dW.ptr, dW.ptr, src_dtype, kN, kK, "v.blk.10.ffn_down.weight", st)) {
        std::fprintf(stderr, "FAIL: parity (%s) register_weight\n", tag);
        return false;
    }
    std::string err;
    if (!vit_fp8_kgrp128_gemm(0, dW.ptr, dA.ptr, src_dtype, kM, kN, kK, dY.ptr, err, st)) {
        std::fprintf(stderr, "FAIL: parity (%s) gemm: %s\n", tag, err.c_str());
        return false;
    }
    CK(cudaStreamSynchronize(st));
    if (!dA.check_canaries(is_bf16 ? "cpu_gpu_parity_bf16_dA" : "cpu_gpu_parity_fp16_dA")) return false;
    if (!dW.check_canaries(is_bf16 ? "cpu_gpu_parity_bf16_dW" : "cpu_gpu_parity_fp16_dW")) return false;
    if (!dY.check_canaries(is_bf16 ? "cpu_gpu_parity_bf16_dY" : "cpu_gpu_parity_fp16_dY")) return false;
    std::vector<float> hY_gpu;
    dY.download(hY_gpu);

    double s2 = 0.0, e2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < hY_cpu.size(); ++i) {
        if (!std::isfinite(hY_gpu[i])) {
            std::fprintf(stderr, "FAIL: non-finite GPU output (%s) at %zu\n", tag, i);
            return false;
        }
        s2 += static_cast<double>(hY_cpu[i]) * hY_cpu[i];
        const double d = static_cast<double>(hY_gpu[i]) - hY_cpu[i];
        e2 += d * d;
        max_abs = std::max(max_abs, static_cast<float>(std::fabs(d)));
    }
    const double rel_pct = 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));
    std::printf("  [Parity %s] Odd Prime-269 [29x64x4304->4352] GPU vs CPU ref: relL2=%.5f%% max_abs=%.5g -> %s\n",
                tag, rel_pct, max_abs, (rel_pct < 0.05) ? "PASS" : "FAIL");
    return rel_pct < 0.05;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "agx_vit_fp8_kgrp128_gpu_test: SKIP (no CUDA device available)\n");
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int cc = prop.major * 10 + prop.minor;
    std::printf("=== ViT FP8 K_GRP=128 Block-Scaled QMMA GPU Test (%s, sm_%d) ===\n", prop.name, cc);

    if (cc < 89) {
        std::printf("  sm_%d < 89 -> verifying clean fallback returns false!\n", cc);
        if (vit_fp8_kgrp128_active(0)) {
            std::fprintf(stderr, "FAIL: vit_fp8_kgrp128_active must return false on sm_%d\n", cc);
            return 1;
        }
        std::printf("ALL VIT FP8 K_GRP=128 GPU TESTS PASS (CLEAN sm_%d FALLBACK)!\n", cc);
        return 0;
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 1;
    (void) cublasSetStream(blas, st);

    if (!run_exact_cpu_gpu_parity(st, kVitFp8SrcF16)) return 1;
    if (!run_exact_cpu_gpu_parity(st, kVitFp8SrcBF16)) return 1;

    // 160 MiB Cold-L2 scrub buffer (> 2x AD102 72 MiB L2)
    constexpr size_t kScrubU4 = (size_t(160) << 20) / sizeof(uint4);
    uint4* d_scrub = nullptr;
    CK(cudaMalloc(&d_scrub, kScrubU4 * sizeof(uint4)));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    std::mt19937 rng(202689128u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct Shape {
        const char* name;
        int M;
        int N;
        int K;
        bool post_gelu_outliers;
    };
    const Shape shapes[] = {
        {"1440p_qkv_512",       512,  3456, 1152, false},
        {"1440p_up_2048",       2048, 4304, 1152, false},
        {"1440p_down_2048",     2048, 1152, 4304, true},   // Prime-269 K=4304->4352 + 50x post-GELU spikes.
        {"odd_1337x777_M1029",  1029, 3456, 1152, false},  // Odd M + N=3456
        {"odd_down_M1029_K4304",1029, 1152, 4304, true},   // Simultaneous odd M=1029 AND Prime-269 K=4304.
        {"1080p_merger_M120",   120,  4608, 4608, false},
    };

    const bool qsan = quick_san_enabled();
    const float alpha = 1.0f, beta = 0.0f;

    for (const auto& s : shapes) {
        std::vector<uint16_t> hA(static_cast<size_t>(s.M) * s.K);
        std::vector<uint16_t> hW(static_cast<size_t>(s.N) * s.K);
        for (int m = 0; m < s.M; ++m) {
            for (int k = 0; k < s.K; ++k) {
                const float z = nd(rng);
                const float act = s.post_gelu_outliers ? ((z > 0.0f) ? z : (0.05f * z)) : z;
                const float gain = (s.post_gelu_outliers && (k == 400 || k == 4290)) ? 50.0f : 1.0f;
                hA[static_cast<size_t>(m) * s.K + k] = host_f32_to_f16(act * gain);
            }
        }
        for (int n = 0; n < s.N; ++n) {
            for (int k = 0; k < s.K; ++k) {
                const float w_scale = (s.post_gelu_outliers && (k == 400 || k == 4290)) ? (0.25f / 50.0f) : 0.25f;
                const float w_bias  = s.post_gelu_outliers ? 0.35f : 0.0f;
                hW[static_cast<size_t>(n) * s.K + k] = host_f32_to_f16((nd(rng) + w_bias) * w_scale);
            }
        }

        GuardedBuf<uint16_t> dA; dA.alloc(hA.size()); dA.upload(hA);
        GuardedBuf<uint16_t> dW; dW.alloc(hW.size()); dW.upload(hW);
        GuardedBuf<float> dY_ref;  dY_ref.alloc(static_cast<size_t>(s.M) * s.N);  dY_ref.zero();
        GuardedBuf<float> dY_k128; dY_k128.alloc(static_cast<size_t>(s.M) * s.N); dY_k128.zero();

        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                         dW.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                         dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: cublasGemmEx ref on %s\n", s.name);
            return 1;
        }

        if (!vit_fp8_kgrp128_register_weight(0, dW.ptr, dW.ptr, kVitFp8SrcF16, s.N, s.K, "v.blk.12.ffn_down.weight", st)) {
            std::fprintf(stderr, "FAIL: weight registration on %s\n", s.name);
            return 1;
        }

        std::string err;
        if (!vit_fp8_kgrp128_gemm(0, dW.ptr, dA.ptr, kVitFp8SrcF16, s.M, s.N, s.K, dY_k128.ptr, err, st)) {
            std::fprintf(stderr, "FAIL: Mode 3 K_GRP=128 on %s: %s\n", s.name, err.c_str());
            return 1;
        }
        CK(cudaStreamSynchronize(st));
        if (!dA.check_canaries(s.name)) return 1;
        if (!dW.check_canaries(s.name)) return 1;
        if (!dY_k128.check_canaries(s.name)) return 1;

        std::vector<float> hRef, hK128;
        dY_ref.download(hRef);
        dY_k128.download(hK128);

        double s2 = 0.0, e2 = 0.0;
        for (size_t i = 0; i < hK128.size(); ++i) {
            if (!std::isfinite(hK128[i])) {
                std::fprintf(stderr, "FAIL: non-finite output on %s at %zu\n", s.name, i);
                return 1;
            }
            s2 += static_cast<double>(hRef[i]) * hRef[i];
            const double d = static_cast<double>(hK128[i]) - hRef[i];
            e2 += d * d;
        }
        const double err_k128 = 100.0 * std::sqrt(e2 / std::max(s2, 1e-30));

        // Cold-L2 ABBA benchmark (E2E vs GEMM-only TFLOPS)
        auto bench_cold_tflops = [&](auto fn) -> double {
            const int n_it = qsan ? 1 : 8;
            const int skip = qsan ? 0 : 2;
            std::vector<float> ms_list;
            for (int it = 0; it < n_it; ++it) {
                flush_l2(d_scrub, kScrubU4, static_cast<uint32_t>(it + 1), st);
                CK(cudaEventRecord(ev0, st));
                fn();
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (it >= skip) ms_list.push_back(ms);
            }
            std::sort(ms_list.begin(), ms_list.end());
            const double med_ms = static_cast<double>(ms_list[ms_list.size() / 2]);
            const double flops = 2.0 * static_cast<double>(s.M) * s.N * s.K;
            return flops / (med_ms * 1e9);
        };

        const double tf_hmma_a1 = bench_cold_tflops([&] {
            (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                                dW.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                                dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
        const double tf_k128_e2e = bench_cold_tflops([&] {
            std::string e;
            (void) vit_fp8_kgrp128_gemm(0, dW.ptr, dA.ptr, kVitFp8SrcF16, s.M, s.N, s.K, dY_k128.ptr, e, st);
        });
        const double tf_k128_gemm = bench_cold_tflops([&] {
            std::string e;
            (void) vit_fp8_kgrp128_gemm_only_prequant(0, dW.ptr, s.M, s.N, s.K, dY_k128.ptr, e, st);
        });
        const double tf_hmma_a2 = bench_cold_tflops([&] {
            (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                                dW.ptr, CUDA_R_16F, s.K, dA.ptr, CUDA_R_16F, s.K, &beta,
                                dY_ref.ptr, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
        const double tf_hmma = 0.5 * (tf_hmma_a1 + tf_hmma_a2);

        std::printf("  %-21s [%4dx%4dx%4d->%4d]: relL2 K128=%.2f%% | "
                    "Cold-L2 HMMA=%.1f | K128=%.1f/%.1f TF/s (E2E/GEMM)\n",
                    s.name, s.M, s.N, s.K, vit_fp8_ceil128(s.K), err_k128,
                    tf_hmma, tf_k128_e2e, tf_k128_gemm);

        const double max_tol = s.post_gelu_outliers ? 2.5 : 4.0;
        if (err_k128 > max_tol) {
            std::fprintf(stderr, "FAIL: K_GRP=128 relL2 %.2f%% > %.1f%% on %s\n", err_k128, max_tol, s.name);
            return 1;
        }

        // Verify CUDA-Graph capture + 3x bitwise-identical replay on odd Prime-269 shape.
        if (std::strcmp(s.name, "odd_down_M1029_K4304") == 0) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (!vit_fp8_kgrp128_gemm(0, dW.ptr, dA.ptr, kVitFp8SrcF16, s.M, s.N, s.K, dY_k128.ptr, err, st)) {
                std::fprintf(stderr, "FAIL: K_GRP=128 graph capture failed: %s\n", err.c_str());
                return 1;
            }
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 3; ++rep) {
                dY_k128.zero();
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                std::vector<float> hRep;
                dY_k128.download(hRep);
                if (std::memcmp(hRep.data(), hK128.data(), hRep.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: K_GRP=128 CUDA Graph replay %d differed from eager!\n", rep);
                    return 1;
                }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            std::printf("  CUDA-Graph capture + 3x bitwise-exact replay on odd_down_M1029_K4304: PASS\n");
        }
    }

    const auto st_k = vit_fp8_kgrp128_stats(0);
    std::printf("  K_GRP=128 stats: gemm_calls=%llu fallbacks=%llu weights=%llu fp8_bytes=%llu scale_bytes=%llu\n",
                static_cast<unsigned long long>(st_k.gemm_calls),
                static_cast<unsigned long long>(st_k.fallbacks),
                static_cast<unsigned long long>(st_k.weight_count),
                static_cast<unsigned long long>(st_k.weight_fp8_bytes),
                static_cast<unsigned long long>(st_k.weight_scale_bytes));
    if (st_k.gemm_calls == 0 || st_k.fallbacks != 0) return 1;

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_scrub));
    (void) cublasDestroy(blas);
    CK(cudaStreamDestroy(st));
    vit_fp8_kgrp128_release_device(0);
    std::printf("\nALL VIT FP8 K_GRP=128 REAL-SILICON GPU TESTS PASS!\n");
    return 0;
}
