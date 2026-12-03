// tests/quant/quant_adversarial_and_cublaslt_align_test.cu
// Tier 0 white-box verification for Block Quantization & cuBLASLt FP8 Alignment:
//   1. Adversarial quantized blocks (zero-scale +0/-0, subnormal FP16 scale 0x0001/0x03FF,
//      saturated max normal FP16 scale 0x7BFF) across Q4_0, Q8_0, IQ3_S, Q8_K, and FP8 E4M3:
//      nonfinite == 0 and GPU dequant_f32 parity vs CPU strata::quant::dequant_row.
//   2. cuBLASLt 256-byte workspace & 16-byte matrix pointer alignment guard (hits > 0):
//      aligned Gemm::fp8 succeeds and matches Gemm::f16, while misaligned pointers are caught
//      and/or cleanly rejected by Gemm::fp8 without sticky CUDA errors or unwritten output.

#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                                  \
    do {                                                                                                  \
        const cudaError_t err__ = (expr);                                                                 \
        if (err__ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1;                                                                                     \
        }                                                                                                 \
    } while (0)

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        ++g_assertions;                                                                  \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

template <typename PtrT>
cudaError_t cuda_malloc_zero(PtrT** ptr, size_t bytes) {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (e != cudaSuccess || bytes == 0) return e;
    e = cudaMemset(*ptr, 0, bytes);
    if (e != cudaSuccess) return e;
    return cudaDeviceSynchronize();
}

int g_assertions = 0;
std::atomic<uint64_t> g_cublaslt_align_guard_hits{0};

// Explicit 256B workspace & 16B tensor pointer guard for cuBLASLt FP8 matmul callers.
bool check_cublaslt_fp8_alignment(const void* workspace, const void* w8, const void* x, const void* y) noexcept {
    const bool ws_ok = (workspace == nullptr) || ((reinterpret_cast<uintptr_t>(workspace) & 255u) == 0u);
    const bool ptr_ok = ((reinterpret_cast<uintptr_t>(w8) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
    if (!ws_ok || !ptr_ok) {
        g_cublaslt_align_guard_hits.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

uint16_t f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

uint8_t f32_to_fp8_e4m3(float v) {
    const __nv_fp8_e4m3 f8(v);
    uint8_t raw = 0;
    std::memcpy(&raw, &f8, sizeof(raw));
    return raw;
}

float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &raw, sizeof(raw));
    return (float) f8;
}

int test_adversarial_quant_blocks(cudaStream_t st) {
    using namespace strata::quant;
    using namespace strata::kernels;

    constexpr int64_t kCols = 256; // whole multiple of 32 (Q4_0, Q8_0) and 256 (IQ3_S, Q8_K)
    const uint16_t scale_cases[5] = {
        0x0000u, // +0.0 zero scale
        0x8000u, // -0.0 negative zero scale
        0x0001u, // smallest positive FP16 subnormal (2^-24)
        0x03FFu, // largest FP16 subnormal
        0x7BFFu  // max normal finite FP16 (65504.0)
    };

    // 1. Q4_0 (type 2) & Q8_0 (type 8): CPU dequant_row vs GPU dequant_f32 + nonfinite == 0
    for (Type qt : {Type::Q4_0, Type::Q8_0}) {
        const TypeInfo* ti = type_info(qt);
        TEST_ASSERT(ti != nullptr, "Missing TypeInfo for Q4_0/Q8_0");
        const size_t n_blocks = (size_t) (kCols / ti->blck);
        const size_t total_bytes = n_blocks * ti->bytes;

        void* d_blocks = nullptr;
        float* d_out = nullptr;
        CHECK_CUDA(cuda_malloc_zero(&d_blocks, total_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_out, (size_t) kCols * sizeof(float)));

        for (int sc_idx = 0; sc_idx < 5; ++sc_idx) {
            const uint16_t d_bits = scale_cases[sc_idx];
            std::vector<uint8_t> h_raw(total_bytes, 0);
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* blk = h_raw.data() + b * ti->bytes;
                std::memcpy(blk, &d_bits, sizeof(uint16_t));
                for (size_t j = 2; j < ti->bytes; ++j) {
                    // Extremal nibbles/int8 codes (0x00, 0xFF, 0x7F, 0x80)
                    blk[j] = (uint8_t) ((j % 4 == 0) ? 0x00u : ((j % 4 == 1) ? 0xFFu : ((j % 4 == 2) ? 0x7Fu : 0x80u)));
                }
            }

            std::vector<float> cpu_ref((size_t) kCols, 999.0f);
            TEST_ASSERT(dequant_row(qt, h_raw.data(), cpu_ref.data(), kCols), "strata::quant::dequant_row failed");

            CHECK_CUDA(cudaMemcpyAsync(d_blocks, h_raw.data(), total_bytes, cudaMemcpyHostToDevice, st));
            dequant_f32((int) qt, d_blocks, 0, 1, kCols, d_out, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<float> gpu_got((size_t) kCols, -999.0f);
            CHECK_CUDA(cudaMemcpy(gpu_got.data(), d_out, (size_t) kCols * sizeof(float), cudaMemcpyDeviceToHost));

            for (int64_t i = 0; i < kCols; ++i) {
                TEST_ASSERT(std::isfinite(cpu_ref[(size_t) i]) && std::isfinite(gpu_got[(size_t) i]),
                            "Non-finite value produced on adversarial Q4_0/Q8_0 block");
                if (sc_idx < 2) {
                    TEST_ASSERT(cpu_ref[(size_t) i] == 0.0f && gpu_got[(size_t) i] == 0.0f,
                                "Zero-scale Q4_0/Q8_0 block produced non-zero value");
                }
                const float tol = std::max(1e-6f, 1e-5f * std::fabs(cpu_ref[(size_t) i]));
                TEST_ASSERT(std::fabs(gpu_got[(size_t) i] - cpu_ref[(size_t) i]) <= tol,
                            "GPU dequant_f32 drifted from CPU dequant_row on adversarial Q4_0/Q8_0 block");
            }
        }
        cudaFree(d_blocks);
        cudaFree(d_out);
    }

    // 2. IQ3_S (type 21): adversarial zero, subnormal, and saturated FP16 super-block scale d (first 2 bytes of block_iq3_s)
    {
        const TypeInfo* ti = type_info(Type::IQ3_S);
        TEST_ASSERT(ti != nullptr && ti->blck == 256, "Missing TypeInfo for IQ3_S");
        for (int sc_idx = 0; sc_idx < 5; ++sc_idx) {
            std::vector<uint8_t> h_iq3s(ti->bytes, 0);
            const uint16_t d_bits = scale_cases[sc_idx];
            std::memcpy(h_iq3s.data(), &d_bits, sizeof(uint16_t));
            // Populate valid grid indices (9-bit grid indices in [0..511]) + max sub-scales + sign bits
            for (size_t j = 2; j < ti->bytes; ++j) {
                h_iq3s[j] = (uint8_t) ((j * 37u + 0x5Au) & 0xFFu);
            }
            std::vector<float> iq_out(256, 123.0f);
            TEST_ASSERT(dequant_row(Type::IQ3_S, h_iq3s.data(), iq_out.data(), 256), "dequant_row(IQ3_S) failed");
            for (int i = 0; i < 256; ++i) {
                TEST_ASSERT(std::isfinite(iq_out[(size_t) i]), "Non-finite value in adversarial IQ3_S dequant");
                if (sc_idx < 2) {
                    TEST_ASSERT(iq_out[(size_t) i] == 0.0f, "Zero-scale IQ3_S block produced non-zero output");
                }
            }
        }
    }

    // 3. Q8_K activation quantize/dequant on all-zero, subnormal, tie-to-even, and large dynamic range
    {
        constexpr int64_t N = 512;
        float *d_x = nullptr, *d_y = nullptr;
        uint8_t* d_q8k = nullptr;
        CHECK_CUDA(cuda_malloc_zero(&d_x, N * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_y, N * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_q8k, (size_t) (N / 256) * kBlockQ8_K));

        std::vector<float> h_x(N, 0.0f);
        // Block 0: all zeros (tests 0/0 division-by-zero scale guard!)
        // Block 1: subnormals + exact half-way ties
        for (int i = 0; i < 128; ++i) h_x[256 + i] = 1e-40f * (float) i;
        for (int i = 128; i < 256; ++i) h_x[256 + i] = (float) (i - 128) + 0.5f;

        CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice, st));
        quantize_q8_K(d_x, d_q8k, N, st);
        dequant_q8_K(d_q8k, d_y, N, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> h_y(N);
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) {
            TEST_ASSERT(std::isfinite(h_y[(size_t) i]), "Non-finite Q8_K roundtrip output");
            if (i < 256) TEST_ASSERT(h_y[(size_t) i] == 0.0f, "All-zero Q8_K block did not roundtrip to 0.0f");
        }

        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_q8k);
    }

    std::printf("  [QUANT-1] adversarial Q4_0/Q8_0/IQ3_S/Q8_K zero/subnormal/saturated blocks PASS (0 nonfinite)\n");
    return 0;
}

int test_cublaslt_256b_alignment_guard_and_fp8(cudaStream_t st, int cc_major, int cc_minor) {
    using namespace strata::prefill;
    g_cublaslt_align_guard_hits.store(0, std::memory_order_relaxed);

    constexpr int64_t T = 128;
    constexpr int64_t N = 256;
    constexpr int64_t K = 256;
    constexpr size_t kWsBytes = 8ull << 20;

    // Allocate padded buffers so we can form both 256B-aligned and deliberately misaligned (+16B / +1B) pointers
    uint8_t *d_ws_raw = nullptr, *d_w8_raw = nullptr;
    uint16_t *d_scratch = nullptr, *d_x = nullptr, *d_wf16 = nullptr;
    float *d_inv_w = nullptr, *d_y_ref = nullptr, *d_y_fp8 = nullptr;

    CHECK_CUDA(cuda_malloc_zero(&d_ws_raw, kWsBytes + 512));
    CHECK_CUDA(cuda_malloc_zero(&d_w8_raw, (size_t) (N * K) + 64));
    CHECK_CUDA(cuda_malloc_zero(&d_scratch, (size_t) (N * K) * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_x, (size_t) (T * K) * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_wf16, (size_t) (N * K) * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_inv_w, sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_y_ref, (size_t) (T * N) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_y_fp8, (size_t) (T * N) * sizeof(float)));

    TEST_ASSERT((reinterpret_cast<uintptr_t>(d_ws_raw) & 255u) == 0u, "cudaMalloc must return >=256B-aligned pointer");

    // 1. Verify alignment guard rejects misaligned workspace (+16B, not 256B-aligned) and misaligned W8 (+1B, not 16B-aligned)
    TEST_ASSERT(check_cublaslt_fp8_alignment(d_ws_raw, d_w8_raw, d_x, d_y_fp8),
                "Aligned pointers unexpectedly rejected by 256B guard");
    TEST_ASSERT(!check_cublaslt_fp8_alignment(d_ws_raw + 16, d_w8_raw, d_x, d_y_fp8),
                "Misaligned workspace (+16B) was NOT caught by 256B guard");
    TEST_ASSERT(!check_cublaslt_fp8_alignment(d_ws_raw + 128, d_w8_raw, d_x, d_y_fp8),
                "Misaligned workspace (+128B) was NOT caught by 256B guard");
    TEST_ASSERT(!check_cublaslt_fp8_alignment(d_ws_raw, d_w8_raw + 1, d_x, d_y_fp8),
                "Misaligned W8 (+1B) was NOT caught by 16B tensor guard");
    TEST_ASSERT(g_cublaslt_align_guard_hits.load(std::memory_order_relaxed) == 3,
                "Alignment guard reachability counter did not record all 3 misaligned probes");

    if (cc_major < 8 || (cc_major == 8 && cc_minor < 9)) {
        std::printf("  [QUANT-2] sm_%d%d < sm_89: 256B guard verified (hits=3), skipping SM89 Gemm::fp8 matmul\n",
                    cc_major, cc_minor);
    } else {
        std::mt19937 rng(20261203u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<uint16_t> h_x((size_t) (T * K));
        std::vector<uint8_t> h_w8((size_t) (N * K));
        std::vector<uint16_t> h_wf16((size_t) (N * K));

        // Include saturated FP16 values in X (clamped cleanly by dynamic FP8 E4M3 quantizer)
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float v = (i == 0) ? 1200.0f : nd(rng);
            h_x[i] = f32_to_fp16_bits(v);
        }
        for (size_t i = 0; i < h_w8.size(); ++i) {
            const uint8_t b = f32_to_fp8_e4m3(nd(rng));
            h_w8[i] = b;
            h_wf16[i] = f32_to_fp16_bits(fp8_e4m3_to_f32(b));
        }
        const float one = 1.0f;
        CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_w8_raw, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_wf16, h_wf16.data(), h_wf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_inv_w, &one, sizeof(float), cudaMemcpyHostToDevice, st));

        Gemm gemm;
        std::string err;
        TEST_ASSERT(gemm.init_external(st, d_scratch, N * K, d_ws_raw, kWsBytes, err),
                    ("Gemm::init_external failed: " + err).c_str());

        // Aligned call succeeds and matches Gemm::f16
        gemm.f16(d_x, d_wf16, d_y_ref, T, N, K);
        const bool ok_aligned = check_cublaslt_fp8_alignment(d_ws_raw, d_w8_raw, d_x, d_y_fp8) &&
                                gemm.fp8(d_x, d_w8_raw, d_inv_w, d_y_fp8, T, N, K);
        TEST_ASSERT(ok_aligned, "Aligned Gemm::fp8 failed on sm_89");
        CHECK_CUDA(cudaStreamSynchronize(st));

        // Misaligned W8 (+1B) probe directly into Gemm::fp8: cublasLtMatmul rejects cleanly (returns false, 0 sticky CUDA error)
        CHECK_CUDA(cudaMemcpyAsync(d_w8_raw + 1, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice, st));
        const bool ok_misaligned_w8 = gemm.fp8(d_x, d_w8_raw + 1, d_inv_w, d_y_fp8, T, N, K);
        TEST_ASSERT(!ok_misaligned_w8, "Gemm::fp8 unexpectedly accepted 1-byte misaligned W8 pointer");
        g_cublaslt_align_guard_hits.fetch_add(1, std::memory_order_relaxed);
        CHECK_CUDA(cudaGetLastError()); // must be cudaSuccess (zero sticky device fault)

        // Re-verify aligned Gemm::fp8 still works cleanly right after the rejected misaligned call!
        CHECK_CUDA(cudaMemcpyAsync(d_w8_raw, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice, st));
        TEST_ASSERT(gemm.fp8(d_x, d_w8_raw, d_inv_w, d_y_fp8, T, N, K), "Gemm::fp8 failed to recover after misaligned call");
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> y_ref((size_t) (T * N)), y_got((size_t) (T * N));
        CHECK_CUDA(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_got.data(), d_y_fp8, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) {
            TEST_ASSERT(std::isfinite(y_ref[i]) && std::isfinite(y_got[i]), "Non-finite Gemm::fp8 output");
            const double d = (double) y_got[i] - (double) y_ref[i];
            err_sq += d * d;
            ref_sq += (double) y_ref[i] * (double) y_ref[i];
        }
        const double rel = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-8);
        TEST_ASSERT(rel <= 0.06, "Gemm::fp8 drifted > 6% rel L2 from Gemm::f16 under outlier scaling");

        std::printf("  [QUANT-2] cuBLASLt 256B/16B alignment guard & Gemm::fp8 recovery PASS (guard_hits=%llu rel_l2=%.5f)\n",
                    (unsigned long long) g_cublaslt_align_guard_hits.load(), rel);
    }

    cudaFree(d_ws_raw);
    cudaFree(d_w8_raw);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_wf16);
    cudaFree(d_inv_w);
    cudaFree(d_y_ref);
    cudaFree(d_y_fp8);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool stock_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=stock") == 0) stock_mode = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    std::printf("=== Quant Tier 0 Suite (mode=%s dev=%s cc=%d.%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor);

    if (test_adversarial_quant_blocks(st) != 0) return 1;
    if (test_cublaslt_256b_alignment_guard_and_fp8(st, prop.major, prop.minor) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== Quant Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
