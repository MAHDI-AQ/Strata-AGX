// src/agx/cuda/agx_gdn_inproj_cat2_gpu_test.cu - Strict 0-ULP GPU Parity, Odd-Tail 4 KiB Dual-Canary,
// LoRA / Weight-Epoch Invalidation, CUDA Graph Capture/Replay, and Cold-L2 Microbenchmark Suite for:
//   - `STRATA_PF_GDN_QKVZ_CAT2=1` (`Gemm::native_cat2_split_agx` -> W8A8 FP32, W8A8 BF16, W8I8 K_GRP=32)
//   - `STRATA_PF_GDN_AB_CAT2=1`   (`Gemm::bf16_cat2` -> `try_gemm_bf16_ab_cat2_agx`)
//
// Zero-extra-VRAM & zero-stale-weight verification for sm_89 (4x RTX 4090) and sm_86 (2x RTX 3090).

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/types.hpp"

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
using namespace strata::agx::cuda;
using strata::prefill::Gemm;

constexpr size_t kCanaryBytes = 4096u;
constexpr int kTypeQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
constexpr size_t kQ8_0BlockBytes = 34u;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

void set_env_flag(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
    strata::agx::reset_env_for_tests();
    strata::agx::reset_prefill_env_for_tests();
}

uint16_t host_f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint32_t ulp_dist_f32(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    if (a == b) return 0u;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u) - ia;
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u) - ib;
    const int64_t diff = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<uint32_t>(diff < 0 ? -diff : diff);
}

template <typename T>
struct GuardedBuf4K {
    uint8_t* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        const size_t payload = n * sizeof(T);
        CK(cudaMalloc(&raw, kCanaryBytes + payload + kCanaryBytes));
        ptr = reinterpret_cast<T*>(raw + kCanaryBytes);
        std::vector<uint8_t> pat(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xCAu : 0x5Au);
        CK(cudaMemcpy(raw, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + kCanaryBytes + payload, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    bool check_canaries(const char* tag) const {
        if (!raw) return true;
        const size_t payload = count * sizeof(T);
        std::vector<uint8_t> exp(kCanaryBytes), lo(kCanaryBytes), hi(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xCAu : 0x5Au);
        CK(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + kCanaryBytes + payload, kCanaryBytes, cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo=%d hi=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) {
        // Pageable H2D cudaMemcpy returns as soon as host staging completes, while the device DMA runs
        // asynchronously on default stream 0. Non-blocking test streams (`cudaStreamNonBlocking`) do NOT
        // synchronize with stream 0, so drain stream 0 explicitly before returning.
        CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void fill_byte(uint8_t b) {
        CK(cudaMemset(ptr, b, count * sizeof(T)));
        CK(cudaStreamSynchronize(nullptr));
    }

    void free_buf() {
        if (raw) {
            (void) cudaFree(raw);
            raw = nullptr;
            ptr = nullptr;
            count = 0;
        }
    }

    ~GuardedBuf4K() { free_buf(); }
};

void fill_q8_0_weights(std::vector<uint8_t>& out, int64_t N, int64_t K, uint32_t seed, float scale_mult = 1.0f) {
    const int64_t n_blocks = N * (K / 32);
    out.resize(static_cast<size_t>(n_blocks) * kQ8_0BlockBytes);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.002f, 0.03f);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = out.data() + static_cast<size_t>(b) * kQ8_0BlockBytes;
        const float outlier = ((b % 97) == 0) ? 12.0f : 1.0f;
        const uint16_t dh = host_f32_to_f16(sd(rng) * outlier * scale_mult);
        p[0] = static_cast<uint8_t>(dh & 0xFFu);
        p[1] = static_cast<uint8_t>((dh >> 8) & 0xFFu);
        for (int j = 0; j < 32; ++j) {
            p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        }
    }
}

void fill_f16_activations(std::vector<uint16_t>& out, int64_t T, int64_t K, uint32_t seed) {
    out.resize(static_cast<size_t>(T) * static_cast<size_t>(K));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.75f);
    for (size_t i = 0; i < out.size(); ++i) {
        float v = nd(rng);
        if ((i % 257u) == 0u) v *= 10.0f;
        out[i] = host_f32_to_f16(v);
    }
}

void fill_bf16_matrix(std::vector<uint16_t>& out, int64_t R, int64_t K, uint32_t seed, float sigma = 0.25f) {
    out.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sigma);
    for (size_t i = 0; i < out.size(); ++i) {
        float v = nd(rng);
        if ((i % 193u) == 0u) v = -0.0f;
        else if ((i % 251u) == 0u) v *= 8.0f;
        out[i] = host_f32_to_bf16(v);
    }
}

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

template <typename Fn>
float bench_cold_l2_median_us(const uint4* d_flush, size_t flush_u4, uint32_t* d_sink,
                              cudaStream_t st, int iters, Fn&& fn) {
    // Warmup
    fn();
    CK(cudaStreamSynchronize(st));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<float> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        l2_flush_readonly_kernel<<<256, 256, 0, st>>>(d_flush, flush_u4, d_sink);
        CK(cudaEventRecord(ev0, st));
        fn();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// =================================================================================================
// Suite 1: qkvz_cat2 W8A8 FP32 — Strict 0-ULP memcmp==0 vs separate Gemm::native (cuBLAS + rescale)
// =================================================================================================
bool test_suite1_qkvz_w8a8_f32(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
    set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    pf_gdn_cat2_reset_stats_agx();

    struct Case { int64_t T, N1, N2, K; };
    const Case cases[] = {
        {128,  128,  128,  256},
        {129,  256,  128,  256},
        {137,  256,  256,  512},
        {513, 8192, 4096, 2048},
        {2048,8192, 4096, 2048},
    };
    bool ok = true;
    for (const auto& c : cases) {
        Gemm gm;
        std::string err;
        if (!gm.init(st, 17ll << 20, err)) {
            std::fprintf(stderr, "FAIL Suite 1 Gemm::init: %s\n", err.c_str());
            return false;
        }
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1, h_w2;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(100 + c.T));
        fill_q8_0_weights(h_w1, c.N1, c.K, static_cast<uint32_t>(200 + c.N1));
        fill_q8_0_weights(h_w2, c.N2, c.K, static_cast<uint32_t>(300 + c.N2));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

        GuardedBuf4K<float> d_ref1, d_ref2, d_got1, d_got2;
        d_ref1.alloc(static_cast<size_t>(c.T * c.N1)); d_ref1.fill_byte(0xAA);
        d_ref2.alloc(static_cast<size_t>(c.T * c.N2)); d_ref2.fill_byte(0xBB);
        d_got1.alloc(static_cast<size_t>(c.T * c.N1)); d_got1.fill_byte(0xCC);
        d_got2.alloc(static_cast<size_t>(c.T * c.N2)); d_got2.fill_byte(0xDD);

        // Reference separate projections (populates w8a8_ cache)
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref1.ptr, c.T, c.N1, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref2.ptr, c.T, c.N2, c.K);
        CK(cudaStreamSynchronize(st));

        // Fused qkvz_cat2: 1st call warms lazy CUDA module loading; 2nd call verifies 0 B steady-state VRAM delta.
        gm.invalidate_x_cache();
        const bool ran1 = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr,
            d_got1.ptr, d_got2.ptr, c.T, c.N1, c.N2, c.K, /*out_bf16=*/false);
        CK(cudaStreamSynchronize(st));

        size_t free_before = 0, free_after = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_before, &total_b));
        gm.invalidate_x_cache();
        const bool ran = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr,
            d_got1.ptr, d_got2.ptr, c.T, c.N1, c.N2, c.K, /*out_bf16=*/false);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&free_after, &total_b));

        std::vector<float> r1, r2, g1, g2;
        d_ref1.download(r1); d_ref2.download(r2);
        d_got1.download(g1); d_got2.download(g2);

        const bool eq1 = (std::memcmp(r1.data(), g1.data(), r1.size() * sizeof(float)) == 0);
        const bool eq2 = (std::memcmp(r2.data(), g2.data(), r2.size() * sizeof(float)) == 0);
        const bool can_ok = d_got1.check_canaries("s1_qkv") && d_got2.check_canaries("s1_z");
        const int64_t vram_delta = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
        const bool pass = ran1 && ran && eq1 && eq2 && can_ok && vram_delta == 0;
        std::printf("[Suite 1 W8A8 FP32 T=%lld N1=%lld N2=%lld K=%lld] ran=%d eq1=%d eq2=%d can=%d dVRAM=%lld B -> %s\n",
                    (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.K,
                    int(ran), int(eq1), int(eq2), int(can_ok), (long long) vram_delta, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    const auto stats = pf_gdn_cat2_stats_agx();
    ok &= (stats.qkvz_w8a8_f32_hits == 10u);
    std::printf("[Suite 1 Summary] w8a8_f32_hits=%llu -> %s\n",
                (unsigned long long) stats.qkvz_w8a8_f32_hits, ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 2: qkvz_cat2 W8A8 BF16 — Strict 0-ULP memcmp==0 vs separate native_bf16_out
// =================================================================================================
bool test_suite2_qkvz_w8a8_bf16(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
    set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "1");
    pf_gdn_cat2_reset_stats_agx();

    struct Case { int64_t T, N1, N2, K; };
    const Case cases[] = {
        {129,  256,  128,  256},
        {137, 8192, 4096, 2048},
    };
    bool ok = true;
    for (const auto& c : cases) {
        Gemm gm;
        std::string err;
        if (!gm.init(st, 17ll << 20, err)) {
            std::fprintf(stderr, "FAIL Suite 2 Gemm::init: %s\n", err.c_str());
            return false;
        }
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1, h_w2;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(400 + c.T));
        fill_q8_0_weights(h_w1, c.N1, c.K, static_cast<uint32_t>(500 + c.N1));
        fill_q8_0_weights(h_w2, c.N2, c.K, static_cast<uint32_t>(600 + c.N2));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

        GuardedBuf4K<uint16_t> d_ref1, d_ref2, d_got1, d_got2;
        d_ref1.alloc(static_cast<size_t>(c.T * c.N1)); d_ref1.fill_byte(0xAA);
        d_ref2.alloc(static_cast<size_t>(c.T * c.N2)); d_ref2.fill_byte(0xBB);
        d_got1.alloc(static_cast<size_t>(c.T * c.N1)); d_got1.fill_byte(0xCC);
        d_got2.alloc(static_cast<size_t>(c.T * c.N2)); d_got2.fill_byte(0xDD);

        gm.invalidate_x_cache();
        const bool r1_ok = gm.native_bf16_out(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref1.ptr, c.T, c.N1, c.K);
        const bool r2_ok = gm.native_bf16_out(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref2.ptr, c.T, c.N2, c.K);
        CK(cudaStreamSynchronize(st));

        gm.invalidate_x_cache();
        const bool ran = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr,
            reinterpret_cast<float*>(d_got1.ptr), reinterpret_cast<float*>(d_got2.ptr),
            c.T, c.N1, c.N2, c.K, /*out_bf16=*/true);
        CK(cudaStreamSynchronize(st));

        std::vector<uint16_t> r1, r2, g1, g2;
        d_ref1.download(r1); d_ref2.download(r2);
        d_got1.download(g1); d_got2.download(g2);

        const bool eq1 = (std::memcmp(r1.data(), g1.data(), r1.size() * sizeof(uint16_t)) == 0);
        const bool eq2 = (std::memcmp(r2.data(), g2.data(), r2.size() * sizeof(uint16_t)) == 0);
        const bool can_ok = d_got1.check_canaries("s2_qkv_bf16") && d_got2.check_canaries("s2_z_bf16");
        const bool pass = r1_ok && r2_ok && ran && eq1 && eq2 && can_ok;
        std::printf("[Suite 2 W8A8 BF16 T=%lld N1=%lld N2=%lld K=%lld] ref=(%d,%d) ran=%d eq1=%d eq2=%d can=%d -> %s\n",
                    (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.K,
                    int(r1_ok), int(r2_ok), int(ran), int(eq1), int(eq2), int(can_ok), pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    const auto stats = pf_gdn_cat2_stats_agx();
    ok &= (stats.qkvz_w8a8_bf16_hits == 2u);
    return ok;
}

// =================================================================================================
// Suite 3: qkvz_cat2 W8I8 K_GRP=32 (Ampere sm_86 path) -- Strict 0-ULP memcmp==0 vs separate K_GRP=32
// =================================================================================================
bool test_suite3_qkvz_kgrp32(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP", "32");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "256");
    set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    gemm_w8i8_kgrp_cache_clear_agx();
    pf_gdn_cat2_reset_stats_agx();

    Gemm gm;
    std::string err;
    if (!gm.init(st, 17ll << 20, err)) {
        std::fprintf(stderr, "FAIL Suite 3 Gemm::init: %s\n", err.c_str());
        return false;
    }

    struct Case { int64_t T, N1, N2, K; };
    const Case cases[] = {
        {128,  128,  128,  256},
        {129, 1024, 1024,  256},
        {255,  256,  256,  256},
        {137, 1024, 1024,  512},
        {513, 8192, 4096, 2048},
    };
    bool ok = true;
    for (const auto& c : cases) {
        gemm_w8i8_kgrp_cache_clear_agx();
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1, h_w2;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(700 + c.T));
        fill_q8_0_weights(h_w1, c.N1, c.K, static_cast<uint32_t>(800 + c.N1));
        fill_q8_0_weights(h_w2, c.N2, c.K, static_cast<uint32_t>(900 + c.N2));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

        GuardedBuf4K<float> d_ref1, d_ref2, d_got1, d_got2;
        d_ref1.alloc(static_cast<size_t>(c.T * c.N1)); d_ref1.fill_byte(0xAA);
        d_ref2.alloc(static_cast<size_t>(c.T * c.N2)); d_ref2.fill_byte(0xBB);
        d_got1.alloc(static_cast<size_t>(c.T * c.N1)); d_got1.fill_byte(0xCC);
        d_got2.alloc(static_cast<size_t>(c.T * c.N2)); d_got2.fill_byte(0xDD);

        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref1.ptr, c.T, c.N1, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref2.ptr, c.T, c.N2, c.K);
        CK(cudaStreamSynchronize(st));

        const auto st_before = gemm_w8i8_kgrp_cache_stats_agx(-1);
        gm.invalidate_x_cache();
        const bool ran = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr,
            d_got1.ptr, d_got2.ptr, c.T, c.N1, c.N2, c.K, /*out_bf16=*/false);
        CK(cudaStreamSynchronize(st));
        const auto st_after = gemm_w8i8_kgrp_cache_stats_agx(-1);

        std::vector<float> r1, r2, g1, g2;
        d_ref1.download(r1); d_ref2.download(r2);
        d_got1.download(g1); d_got2.download(g2);

        const bool eq1 = (std::memcmp(r1.data(), g1.data(), r1.size() * sizeof(float)) == 0);
        const bool eq2 = (std::memcmp(r2.data(), g2.data(), r2.size() * sizeof(float)) == 0);
        const bool can_ok = d_got1.check_canaries("s3_kgrp_qkv") && d_got2.check_canaries("s3_kgrp_z");
        const bool zero_extra_cache = (st_after.entries == st_before.entries && st_after.bytes_used == st_before.bytes_used);
        const bool pass = ran && eq1 && eq2 && can_ok && zero_extra_cache;
        std::printf("[Suite 3 K_GRP=32 T=%lld N1=%lld N2=%lld K=%lld] ran=%d eq1=%d eq2=%d can=%d extra_cache=%lld B -> %s\n",
                    (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.K,
                    int(ran), int(eq1), int(eq2), int(can_ok),
                    static_cast<long long>(st_after.bytes_used - st_before.bytes_used),
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    const auto stats = pf_gdn_cat2_stats_agx();
    ok &= (stats.qkvz_kgrp32_hits == 5u);
    gemm_w8i8_kgrp_cache_clear_agx();
    return ok;
}

// =================================================================================================
// Suite 3b: qkvz_cat2 W8I8 K_GRP=32 under exact sm_86 prod env (KGRP=0, SHEXP_IMMA=1, CACHE_MIB=768,
//           W8A8_CACHE=0, SM86_TILE_SPEC=1) at Qwen4 GDN geometry (N1=8192, N2=4096, K=2048)
// =================================================================================================
bool test_suite3b_qkvz_kgrp32_sm86_prod_env(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_CACHE", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_SHEXP_IMMA", "1");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "768");
    set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
    set_env_flag("STRATA_SM86_TILE_SPEC", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    gemm_w8i8_kgrp_cache_clear_agx();
    pf_gdn_cat2_reset_stats_agx();
    pf_gdn_cat2_reset_diagnostics_agx();

    Gemm gm;
    std::string err;
    if (!gm.init(st, 17ll << 20, err)) {
        std::fprintf(stderr, "FAIL Suite 3b Gemm::init: %s\n", err.c_str());
        return false;
    }

    constexpr int64_t N1 = 8192, N2 = 4096, K = 2048;
    const int64_t Ts[] = {128, 129, 513, 2048};
    std::vector<uint8_t> h_w1, h_w2;
    fill_q8_0_weights(h_w1, N1, K, 3101u);
    fill_q8_0_weights(h_w2, N2, K, 3102u);
    GuardedBuf4K<uint8_t> d_w1, d_w2;
    d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
    d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

    bool ok = true;
    for (int64_t T : Ts) {
        std::vector<uint16_t> h_x;
        fill_f16_activations(h_x, T, K, static_cast<uint32_t>(3200 + T));
        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<float> d_ref1, d_ref2, d_got1, d_got2;
        d_ref1.alloc(static_cast<size_t>(T * N1)); d_ref1.fill_byte(0xAA);
        d_ref2.alloc(static_cast<size_t>(T * N2)); d_ref2.fill_byte(0xBB);
        d_got1.alloc(static_cast<size_t>(T * N1)); d_got1.fill_byte(0xCC);
        d_got2.alloc(static_cast<size_t>(T * N2)); d_got2.fill_byte(0xDD);

        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref1.ptr, T, N1, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref2.ptr, T, N2, K);
        CK(cudaStreamSynchronize(st));

        const auto st_before = gemm_w8i8_kgrp_cache_stats_agx(-1);
        gm.invalidate_x_cache();
        const bool ran = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr,
            d_got1.ptr, d_got2.ptr, T, N1, N2, K, /*out_bf16=*/false);
        CK(cudaStreamSynchronize(st));
        const auto st_after = gemm_w8i8_kgrp_cache_stats_agx(-1);

        std::vector<float> r1, r2, g1, g2;
        d_ref1.download(r1); d_ref2.download(r2);
        d_got1.download(g1); d_got2.download(g2);

        const bool eq1 = (std::memcmp(r1.data(), g1.data(), r1.size() * sizeof(float)) == 0);
        const bool eq2 = (std::memcmp(r2.data(), g2.data(), r2.size() * sizeof(float)) == 0);
        const bool can_ok = d_got1.check_canaries("s3b_qkv") && d_got2.check_canaries("s3b_z");
        const bool zero_extra = (st_after.entries == st_before.entries && st_after.bytes_used == st_before.bytes_used);
        const bool pass = ran && eq1 && eq2 && can_ok && zero_extra;
        std::printf("[Suite 3b sm86-ProdEnv K_GRP=32 T=%lld N1=%lld N2=%lld K=%lld] ran=%d eq1=%d eq2=%d can=%d extra_cache=%lld B -> %s\n",
                    (long long) T, (long long) N1, (long long) N2, (long long) K,
                    int(ran), int(eq1), int(eq2), int(can_ok),
                    static_cast<long long>(st_after.bytes_used - st_before.bytes_used),
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    const auto stats = pf_gdn_cat2_stats_agx();
    ok &= (stats.qkvz_kgrp32_hits == 4u);
    std::printf("[Suite 3b Summary] kgrp32_hits=%llu -> %s\n",
                (unsigned long long) stats.qkvz_kgrp32_hits, ok ? "PASS" : "FAIL");
    set_env_flag("STRATA_PF_W8A8_CACHE", nullptr);
    gemm_w8i8_kgrp_cache_clear_agx();
    return ok;
}

// =================================================================================================
// Suite 4: ab_cat2 GPU-Verified Strict 0-ULP cuBLASLt vs BASE 2x Gemm::bf16 (memcmp==0, 0 extra VRAM)
// =================================================================================================
bool test_suite4_ab_cat2(cudaStream_t st) {
    set_env_flag("STRATA_PF_GDN_AB_CAT2", "1");
    pf_gdn_cat2_reset_stats_agx();
    pf_gdn_cat2_reset_diagnostics_agx();

    Gemm gm;
    std::string err;
    if (!gm.init(st, 8ll << 20, err)) {
        std::fprintf(stderr, "FAIL Suite 4 Gemm::init: %s\n", err.c_str());
        return false;
    }

    struct Case { int64_t T, N1, N2, K; bool reverse_w; };
    const Case cases[] = {
        {1,    32, 32, 2048, false},
        {13,   32, 32, 2048, false},
        {17,   32, 32, 2048, false},
        {67,   32, 32, 2048, false},
        {80,   32, 32, 2048, false},
        {137,  32, 32, 2048, false},
        {295,  32, 32, 2048, false},
        {513,  32, 32, 2048, false},
        {545,  32, 32, 2048, false},
        {545,  32, 32, 2048, true},
        {2048, 32, 32, 2048, false},
        {4096, 32, 32, 2048, false},
        {67,   48, 48,  256, false},
    };
    bool ok = true;
    int active_cases = 0;
    for (const auto& c : cases) {
        const int64_t ldy = c.N1 + c.N2;
        std::vector<uint16_t> h_x, h_w1, h_w2;
        fill_bf16_matrix(h_x, c.T, c.K, static_cast<uint32_t>(1100 + c.T + (c.reverse_w ? 17 : 0)));
        fill_bf16_matrix(h_w1, c.N1, c.K, static_cast<uint32_t>(1200 + c.N1));
        fill_bf16_matrix(h_w2, c.N2, c.K, static_cast<uint32_t>(1300 + c.N2));

        GuardedBuf4K<uint16_t> d_x, d_w1, d_w2;
        d_x.alloc(h_x.size()); d_x.upload(h_x);
        if (c.reverse_w) {
            d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);
            d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        } else {
            d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
            d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);
        }

        GuardedBuf4K<float> d_ref_cublas, d_got_cat;
        const size_t y_elems = static_cast<size_t>(c.T * ldy);
        d_ref_cublas.alloc(y_elems); d_ref_cublas.fill_byte(0xBB);
        d_got_cat.alloc(y_elems);    d_got_cat.fill_byte(0xCC);

        // (1) Real upstream BASE `2x Gemm::bf16` reference
        gm.bf16(d_x.ptr, d_w1.ptr, d_ref_cublas.ptr, c.T, c.N1, c.K, ldy);
        gm.bf16(d_x.ptr, d_w2.ptr, d_ref_cublas.ptr + c.N1, c.T, c.N2, c.K, ldy);
        CK(cudaStreamSynchronize(st));

        // (2) Fused Gemm::bf16_cat2: 1st call builds & caches GPU-verified 0-ULP cuBLASLt plan;
        //     2nd call executes cached steady-state plan and verifies 0 B VRAM delta.
        const bool ran1 = gm.bf16_cat2(d_x.ptr, d_w1.ptr, d_w2.ptr, d_got_cat.ptr, c.T, c.N1, c.N2, c.K);
        CK(cudaStreamSynchronize(st));

        size_t free_before = 0, free_after = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_before, &total_b));
        const bool ran = gm.bf16_cat2(d_x.ptr, d_w1.ptr, d_w2.ptr, d_got_cat.ptr, c.T, c.N1, c.N2, c.K);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&free_after, &total_b));

        const int64_t vram_delta = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
        const bool can_ok = d_got_cat.check_canaries("s4_ab_cat2");
        if (ran1 && ran) {
            ++active_cases;
            std::vector<float> r_cublas, g_cat;
            d_ref_cublas.download(r_cublas);
            d_got_cat.download(g_cat);

            size_t cublas_diffs = 0;
            uint32_t max_ulp_cublas = 0;
            double max_abs_cublas = 0.0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (std::memcmp(&r_cublas[i], &g_cat[i], 4) != 0) ++cublas_diffs;
                max_ulp_cublas = std::max(max_ulp_cublas, ulp_dist_f32(r_cublas[i], g_cat[i]));
                max_abs_cublas = std::max(max_abs_cublas, std::fabs(double(r_cublas[i]) - double(g_cat[i])));
            }
            const bool exact_0ulp = (cublas_diffs == 0u && max_ulp_cublas == 0u);
            const bool pass = exact_0ulp && can_ok && vram_delta == 0;
            std::printf("[Suite 4 ab_cat2 T=%lld N1=%lld N2=%lld K=%lld rev=%d] ACTIVE=1 cublas_diffs=%zu max_ulp=%u "
                        "max_cublas=%.3e can=%d dVRAM=%lld B -> %s\n",
                        (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.K, int(c.reverse_w),
                        cublas_diffs, max_ulp_cublas, max_abs_cublas, int(can_ok), (long long) vram_delta,
                        pass ? "PASS" : "FAIL");
            ok &= pass;
        } else {
            // Fail-closed: must be consistent across both calls, 0 VRAM delta, and clean canaries.
            const bool pass = (!ran1 && !ran) && can_ok && vram_delta == 0;
            std::printf("[Suite 4 ab_cat2 T=%lld N1=%lld N2=%lld K=%lld rev=%d] FAIL_CLOSED (ran=%d/%d) "
                        "can=%d dVRAM=%lld B -> %s\n",
                        (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.K, int(c.reverse_w),
                        int(ran1), int(ran), int(can_ok), (long long) vram_delta, pass ? "PASS" : "FAIL");
            ok &= pass;
        }
    }
    const auto stats = pf_gdn_cat2_stats_agx();
    ok &= (active_cases > 0 && stats.ab_cat2_hits > 0u);
    std::printf("[Suite 4 Summary] active_cases=%d/%zu ab_hits=%llu (strided=%llu wcat=%llu) -> %s\n",
                active_cases, sizeof(cases) / sizeof(cases[0]),
                (unsigned long long) stats.ab_cat2_hits,
                (unsigned long long) stats.ab_cat2_strided_hits,
                (unsigned long long) stats.ab_cat2_wcat_hits,
                ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 5: LoRA Weight-Epoch Invalidation (W8A8 + W8I8 K_GRP=32 + Stateless ab_cat2) & Guards
// =================================================================================================
bool test_suite5_lora_epoch_and_guards(cudaStream_t st) {
    bool ok = true;

    // 5a. W8A8 weight-epoch in-place refresh (no stale weights, 0 extra VRAM)
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");

        Gemm gm_cached, gm_fresh;
        std::string err;
        if (!gm_cached.init(st, 8ll << 20, err) || !gm_fresh.init(st, 8ll << 20, err)) {
            std::fprintf(stderr, "FAIL Suite 5a Gemm::init: %s\n", err.c_str());
            return false;
        }
        const int64_t T = 137, N1 = 256, N2 = 128, K = 256;
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1_v1, h_w2_v1, h_w1_v2, h_w2_v2;
        fill_f16_activations(h_x, T, K, 5001u);
        fill_q8_0_weights(h_w1_v1, N1, K, 5002u, 1.0f);
        fill_q8_0_weights(h_w2_v1, N2, K, 5003u, 1.0f);
        fill_q8_0_weights(h_w1_v2, N1, K, 5004u, 1.5f);
        fill_q8_0_weights(h_w2_v2, N2, K, 5005u, 1.5f);

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1_v1.size()); d_w1.upload(h_w1_v1);
        d_w2.alloc(h_w2_v1.size()); d_w2.upload(h_w2_v1);
        GuardedBuf4K<float> d_v1_1, d_v1_2, d_v2_1, d_v2_2, d_ref_1, d_ref_2;
        d_v1_1.alloc(T * N1); d_v1_2.alloc(T * N2);
        d_v2_1.alloc(T * N1); d_v2_2.alloc(T * N2);
        d_ref_1.alloc(T * N1); d_ref_2.alloc(T * N2);

        gm_cached.invalidate_x_cache();
        const bool r_v1 = gm_cached.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_v1_1.ptr, d_v1_2.ptr, T, N1, N2, K, false);
        CK(cudaStreamSynchronize(st));

        size_t free_before = 0, free_after = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_before, &total_b));

        // Simulate in-place LoRA scale swap on GPU + weight epoch bump
        d_w1.upload(h_w1_v2);
        d_w2.upload(h_w2_v2);
        bump_w8i8_kgrp_weight_epoch();

        gm_cached.invalidate_x_cache();
        const bool r_v2 = gm_cached.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_v2_1.ptr, d_v2_2.ptr, T, N1, N2, K, false);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&free_after, &total_b));

        // Independent fresh reference on mutated weights
        gm_fresh.invalidate_x_cache();
        gm_fresh.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref_1.ptr, T, N1, K);
        gm_fresh.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref_2.ptr, T, N2, K);
        CK(cudaStreamSynchronize(st));

        std::vector<float> v1_1, v1_2, v2_1, v2_2, ref1, ref2;
        d_v1_1.download(v1_1); d_v1_2.download(v1_2);
        d_v2_1.download(v2_1); d_v2_2.download(v2_2);
        d_ref_1.download(ref1); d_ref_2.download(ref2);

        const bool changed = (std::memcmp(v1_1.data(), v2_1.data(), v1_1.size() * 4) != 0) &&
                             (std::memcmp(v1_2.data(), v2_2.data(), v1_2.size() * 4) != 0);
        const bool exact_v2 = (std::memcmp(v2_1.data(), ref1.data(), ref1.size() * 4) == 0) &&
                              (std::memcmp(v2_2.data(), ref2.data(), ref2.size() * 4) == 0);
        const int64_t dvram = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
        const bool pass = r_v1 && r_v2 && changed && exact_v2 && dvram == 0;
        std::printf("[Suite 5a W8A8 Epoch Invalidation] changed=%d exact_v2=%d dVRAM=%lld B -> %s\n",
                    int(changed), int(exact_v2), (long long) dvram, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 5b. W8I8 K_GRP=32 weight-epoch in-place refresh (no stale weights, 0 extra cache bytes)
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "128");
        set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        gemm_w8i8_kgrp_cache_clear_agx();

        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) {
            std::fprintf(stderr, "FAIL Suite 5b Gemm::init: %s\n", err.c_str());
            return false;
        }
        const int64_t T = 129, N1 = 256, N2 = 256, K = 256;
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1_v1, h_w2_v1, h_w1_v2, h_w2_v2;
        fill_f16_activations(h_x, T, K, 5101u);
        fill_q8_0_weights(h_w1_v1, N1, K, 5102u, 1.0f);
        fill_q8_0_weights(h_w2_v1, N2, K, 5103u, 1.0f);
        fill_q8_0_weights(h_w1_v2, N1, K, 5104u, 1.5f);
        fill_q8_0_weights(h_w2_v2, N2, K, 5105u, 1.5f);

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1_v1.size()); d_w1.upload(h_w1_v1);
        d_w2.alloc(h_w2_v1.size()); d_w2.upload(h_w2_v1);
        GuardedBuf4K<float> d_v1_1, d_v1_2, d_v2_1, d_v2_2, d_ref_1, d_ref_2;
        d_v1_1.alloc(T * N1); d_v1_2.alloc(T * N2);
        d_v2_1.alloc(T * N1); d_v2_2.alloc(T * N2);
        d_ref_1.alloc(T * N1); d_ref_2.alloc(T * N2);

        gm.invalidate_x_cache();
        const bool r_v1 = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_v1_1.ptr, d_v1_2.ptr, T, N1, N2, K, false);
        CK(cudaStreamSynchronize(st));
        const auto st_before = gemm_w8i8_kgrp_cache_stats_agx(-1);

        d_w1.upload(h_w1_v2);
        d_w2.upload(h_w2_v2);
        bump_w8i8_kgrp_weight_epoch();

        gm.invalidate_x_cache();
        const bool r_v2 = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_v2_1.ptr, d_v2_2.ptr, T, N1, N2, K, false);
        CK(cudaStreamSynchronize(st));
        const auto st_after = gemm_w8i8_kgrp_cache_stats_agx(-1);

        // Fresh uncached reference after clearing cache
        gemm_w8i8_kgrp_cache_clear_agx();
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, d_ref_1.ptr, T, N1, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, d_ref_2.ptr, T, N2, K);
        CK(cudaStreamSynchronize(st));

        std::vector<float> v1_1, v1_2, v2_1, v2_2, ref1, ref2;
        d_v1_1.download(v1_1); d_v1_2.download(v1_2);
        d_v2_1.download(v2_1); d_v2_2.download(v2_2);
        d_ref_1.download(ref1); d_ref_2.download(ref2);

        const bool changed = (std::memcmp(v1_1.data(), v2_1.data(), v1_1.size() * 4) != 0) &&
                             (std::memcmp(v1_2.data(), v2_2.data(), v1_2.size() * 4) != 0);
        const bool exact_v2 = (std::memcmp(v2_1.data(), ref1.data(), ref1.size() * 4) == 0) &&
                              (std::memcmp(v2_2.data(), ref2.data(), ref2.size() * 4) == 0);
        const bool zero_extra = (st_before.entries == st_after.entries && st_before.bytes_used == st_after.bytes_used);
        const bool pass = r_v1 && r_v2 && changed && exact_v2 && zero_extra;
        std::printf("[Suite 5b K_GRP=32 Epoch Invalidation] changed=%d exact_v2=%d zero_extra=%d -> %s\n",
                    int(changed), int(exact_v2), int(zero_extra), pass ? "PASS" : "FAIL");
        gemm_w8i8_kgrp_cache_clear_agx();
        ok &= pass;
    }

    // 5c. ab_cat2 stateless live-weight mutation check (0-ULP vs BASE 2x Gemm::bf16)
    {
        set_env_flag("STRATA_PF_GDN_AB_CAT2", "1");
        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;
        const int64_t T = 545, HV = 32, K = 2048;
        std::vector<uint16_t> h_x, h_wa1, h_wb1, h_wa2, h_wb2;
        fill_bf16_matrix(h_x, T, K, 5201u);
        fill_bf16_matrix(h_wa1, HV, K, 5202u);
        fill_bf16_matrix(h_wb1, HV, K, 5203u);
        fill_bf16_matrix(h_wa2, HV, K, 5204u);
        fill_bf16_matrix(h_wb2, HV, K, 5205u);

        GuardedBuf4K<uint16_t> d_x, d_wa, d_wb;
        d_x.alloc(h_x.size()); d_x.upload(h_x);
        d_wa.alloc(h_wa1.size()); d_wa.upload(h_wa1);
        d_wb.alloc(h_wb1.size()); d_wb.upload(h_wb1);
        GuardedBuf4K<float> d_v1, d_v2, d_ref;
        d_v1.alloc(T * 2 * HV); d_v1.fill_byte(0xAA);
        d_v2.alloc(T * 2 * HV); d_v2.fill_byte(0xBB);
        d_ref.alloc(T * 2 * HV); d_ref.fill_byte(0xCC);

        const bool r1 = gm.bf16_cat2(d_x.ptr, d_wa.ptr, d_wb.ptr, d_v1.ptr, T, HV, HV, K);
        if (!r1) {
            gm.bf16(d_x.ptr, d_wa.ptr, d_v1.ptr, T, HV, K, 2 * HV);
            gm.bf16(d_x.ptr, d_wb.ptr, d_v1.ptr + HV, T, HV, K, 2 * HV);
        }
        CK(cudaStreamSynchronize(st));

        // Mutate wa/wb in-place (simulating static LoRA BF16 swap; upload drains stream 0 like lora_agx.cpp)
        d_wa.upload(h_wa2);
        d_wb.upload(h_wb2);
        const bool r2 = gm.bf16_cat2(d_x.ptr, d_wa.ptr, d_wb.ptr, d_v2.ptr, T, HV, HV, K);
        if (!r2) {
            gm.bf16(d_x.ptr, d_wa.ptr, d_v2.ptr, T, HV, K, 2 * HV);
            gm.bf16(d_x.ptr, d_wb.ptr, d_v2.ptr + HV, T, HV, K, 2 * HV);
        }
        gm.bf16(d_x.ptr, d_wa.ptr, d_ref.ptr, T, HV, K, 2 * HV);
        gm.bf16(d_x.ptr, d_wb.ptr, d_ref.ptr + HV, T, HV, K, 2 * HV);
        CK(cudaStreamSynchronize(st));

        std::vector<float> v1, v2, ref;
        d_v1.download(v1); d_v2.download(v2); d_ref.download(ref);
        const bool changed = (std::memcmp(v1.data(), v2.data(), v1.size() * 4) != 0);
        const bool exact_v2 = (std::memcmp(v2.data(), ref.data(), ref.size() * 4) == 0);
        size_t diffs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::memcmp(&v2[i], &ref[i], 4) != 0) ++diffs;
        }
        const bool can_ok = d_v2.check_canaries("s5c_ab_v2") && d_ref.check_canaries("s5c_ab_ref");
        const bool pass = (r1 == r2) && changed && exact_v2 && can_ok;
        std::printf("[Suite 5c ab_cat2 Stateless Live-Weight T=%lld] cat2=(%d,%d) changed=%d exact_0ulp=%d diffs=%zu can=%d -> %s\n",
                    (long long) T, int(r1), int(r2), int(changed), int(exact_v2), diffs, int(can_ok),
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 5d. Host eligibility gates, default-OFF checks, and active=0 diagnostic reason verification
    {
        int dummy1 = 1, dummy2 = 2;
        pf_gdn_cat2_reset_diagnostics_agx();
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", nullptr);
        set_env_flag("STRATA_PF_GDN_AB_CAT2", nullptr);
        const bool off_qkvz = !prefill_gdn_qkvz_cat2_eligible_agx(2048, 8192, 4096, 2048, false, false, false, &dummy1, &dummy2);
        const bool off_ab = !prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, false, false, false, &dummy1, &dummy2, false, false);
        const bool silent_when_off =
            (std::strcmp(pf_gdn_qkvz_cat2_last_bypass_reason_agx(), "") == 0) &&
            (std::strcmp(pf_gdn_ab_cat2_last_bypass_reason_agx(), "") == 0);

        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
        set_env_flag("STRATA_PF_GDN_AB_CAT2", "1");
        // Verify Qwen4 GDN channel dim C=8192 (`ssm_conv_channels`) stays eligible for T>=128 independent of chunk size.
        const bool on_qkvz = prefill_gdn_qkvz_cat2_eligible_agx(128, 8192, 4096, 2048, false, false, false, &dummy1, &dummy2);
        const bool on_ab = prefill_gdn_ab_cat2_eligible_agx(545, 32, 2048, false, false, false, &dummy1, &dummy2, false, false);

        bool diag_ok = true;
        auto chk_qkvz = [&](bool res, const char* exp) {
            diag_ok &= (!res && std::strcmp(pf_gdn_qkvz_cat2_last_bypass_reason_agx(), exp) == 0);
        };
        auto chk_ab = [&](bool res, const char* exp) {
            diag_ok &= (!res && std::strcmp(pf_gdn_ab_cat2_last_bypass_reason_agx(), exp) == 0);
        };
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(2048, 8192, 4096, 2048, true, false, false, &dummy1, &dummy2), "f16_io");
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(2048, 8192, 4096, 2048, false, true, false, &dummy1, &dummy2), "kva_state_only");
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(2048, 8192, 4096, 2048, false, false, true, &dummy1, &dummy2), "loop_on");
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(127, 8192, 4096, 2048, false, false, false, &dummy1, &dummy2), "T_lt_128");
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(2048, 8192, 4096, 2048, false, false, false, nullptr, &dummy2), "null_native_weights");
        chk_qkvz(prefill_gdn_qkvz_cat2_eligible_agx(2048, 8190, 4096, 2048, false, false, false, &dummy1, &dummy2), "unaligned_dims");

        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, true, false, false, &dummy1, &dummy2, false, false), "f16_io");
        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, false, true, false, &dummy1, &dummy2, false, false), "mixed_bf_lo");
        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, false, false, true, &dummy1, &dummy2, false, false), "loop_on");
        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, false, false, false, nullptr, &dummy2, false, false), "null_weights");
        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 32, 2048, false, false, false, &dummy1, &dummy2, true, false), "q8_scale_weights");
        chk_ab(prefill_gdn_ab_cat2_eligible_agx(2048, 30, 2048, false, false, false, &dummy1, &dummy2, false, false), "unaligned_dims");

        const bool pass = off_qkvz && off_ab && silent_when_off && on_qkvz && on_ab && diag_ok;
        std::printf("[Suite 5d Eligibility, Default-OFF & Bypass Diagnostics] silent=%d diag=%d -> %s\n",
                    int(silent_when_off), int(diag_ok), pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    return ok;
}

// =================================================================================================
// Suite 6: CUDA Graph Capture & Replay (W8A8 FP32 + K_GRP=32 + ab_cat2)
// =================================================================================================
bool test_suite6_cuda_graph_replay(cudaStream_t st) {
    bool ok = true;
    const int64_t T = 137, N1 = 256, N2 = 128, K = 256, HV = 32;

    // 6a. W8A8 FP32 + ab_cat2 inside one captured graph
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
        set_env_flag("STRATA_PF_GDN_AB_CAT2", "1");

        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;

        std::vector<uint16_t> h_xh, h_xbf, h_wa, h_wb;
        std::vector<uint8_t> h_w1, h_w2;
        fill_f16_activations(h_xh, T, K, 6001u);
        fill_bf16_matrix(h_xbf, T, K, 6002u);
        fill_q8_0_weights(h_w1, N1, K, 6003u);
        fill_q8_0_weights(h_w2, N2, K, 6004u);
        fill_bf16_matrix(h_wa, HV, K, 6005u);
        fill_bf16_matrix(h_wb, HV, K, 6006u);

        GuardedBuf4K<uint16_t> d_xh, d_xbf, d_wa, d_wb;
        d_xh.alloc(h_xh.size()); d_xh.upload(h_xh);
        d_xbf.alloc(h_xbf.size()); d_xbf.upload(h_xbf);
        d_wa.alloc(h_wa.size()); d_wa.upload(h_wa);
        d_wb.alloc(h_wb.size()); d_wb.upload(h_wb);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

        GuardedBuf4K<float> d_e1, d_e2, d_eab, d_g1, d_g2, d_gab;
        d_e1.alloc(T * N1); d_e2.alloc(T * N2); d_eab.alloc(T * 2 * HV);
        d_g1.alloc(T * N1); d_g2.alloc(T * N2); d_gab.alloc(T * 2 * HV);

        // Warm eager run (populates w8a8_ weights + w8a8_x_buf_ + ab_cat2 cuBLASLt plan)
        gm.invalidate_x_cache();
        const bool e_qkvz = gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_e1.ptr, d_e2.ptr, T, N1, N2, K, false);
        const bool e_ab = gm.bf16_cat2(d_xbf.ptr, d_wa.ptr, d_wb.ptr, d_eab.ptr, T, HV, HV, K);
        if (!e_ab) {
            gm.bf16(d_xbf.ptr, d_wa.ptr, d_eab.ptr, T, HV, K, 2 * HV);
            gm.bf16(d_xbf.ptr, d_wb.ptr, d_eab.ptr + HV, T, HV, K, 2 * HV);
        }
        CK(cudaStreamSynchronize(st));

        // Capture
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        gm.invalidate_x_cache();
        const bool c_qkvz = gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_g1.ptr, d_g2.ptr, T, N1, N2, K, false);
        const bool c_ab = gm.bf16_cat2(d_xbf.ptr, d_wa.ptr, d_wb.ptr, d_gab.ptr, T, HV, HV, K);
        if (!c_ab) {
            gm.bf16(d_xbf.ptr, d_wa.ptr, d_gab.ptr, T, HV, K, 2 * HV);
            gm.bf16(d_xbf.ptr, d_wb.ptr, d_gab.ptr + HV, T, HV, K, 2 * HV);
        }
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay twice
        d_g1.fill_byte(0x55); d_g2.fill_byte(0x55); d_gab.fill_byte(0x55);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::vector<float> e1, e2, eab, g1, g2, gab;
        d_e1.download(e1); d_e2.download(e2); d_eab.download(eab);
        d_g1.download(g1); d_g2.download(g2); d_gab.download(gab);
        const bool eq = (std::memcmp(e1.data(), g1.data(), e1.size() * 4) == 0) &&
                        (std::memcmp(e2.data(), g2.data(), e2.size() * 4) == 0) &&
                        (std::memcmp(eab.data(), gab.data(), eab.size() * 4) == 0);
        const bool pass = e_qkvz && c_qkvz && (e_ab == c_ab) && eq;
        std::printf("[Suite 6a CUDA Graph Capture/Replay W8A8+AB] eager=(%d,%d) cap=(%d,%d) eq=%d -> %s\n",
                    int(e_qkvz), int(e_ab), int(c_qkvz), int(c_ab), int(eq), pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 6b. W8I8 K_GRP=32 inside a captured graph (Ampere sm_86 path)
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "128");
        set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
        gemm_w8i8_kgrp_cache_clear_agx();

        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;

        std::vector<uint16_t> h_xh;
        std::vector<uint8_t> h_w1, h_w2;
        fill_f16_activations(h_xh, T, K, 6101u);
        fill_q8_0_weights(h_w1, 256, K, 6102u);
        fill_q8_0_weights(h_w2, 256, K, 6103u);

        GuardedBuf4K<uint16_t> d_xh; d_xh.alloc(h_xh.size()); d_xh.upload(h_xh);
        GuardedBuf4K<uint8_t> d_w1, d_w2;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);

        GuardedBuf4K<float> d_e1, d_e2, d_g1, d_g2;
        d_e1.alloc(T * 256); d_e2.alloc(T * 256);
        d_g1.alloc(T * 256); d_g2.alloc(T * 256);

        // Warm eager run (populates K_GRP=32 weight cache + x_buf)
        gm.invalidate_x_cache();
        const bool e_ok = gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_e1.ptr, d_e2.ptr, T, 256, 256, K, false);
        CK(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        gm.invalidate_x_cache();
        const bool c_ok = gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_g1.ptr, d_g2.ptr, T, 256, 256, K, false);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        d_g1.fill_byte(0x55); d_g2.fill_byte(0x55);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::vector<float> e1, e2, g1, g2;
        d_e1.download(e1); d_e2.download(e2);
        d_g1.download(g1); d_g2.download(g2);
        const bool eq = (std::memcmp(e1.data(), g1.data(), e1.size() * 4) == 0) &&
                        (std::memcmp(e2.data(), g2.data(), e2.size() * 4) == 0);
        const bool pass = e_ok && c_ok && eq;
        std::printf("[Suite 6b CUDA Graph Capture/Replay K_GRP=32] eager=%d cap=%d eq=%d -> %s\n",
                    int(e_ok), int(c_ok), int(eq), pass ? "PASS" : "FAIL");
        gemm_w8i8_kgrp_cache_clear_agx();
        ok &= pass;
    }
    return ok;
}

// =================================================================================================
// Suite 7: Cold-L2 A/B Microbenchmark at Qwen4 Geometry (T=2048, C=8192, ZV=4096, HV=32, K=2048)
// =================================================================================================
void run_suite7_cold_l2_bench(cudaStream_t st) {
    constexpr int64_t T = 2048, C = 8192, ZV = 4096, HV = 32, K = 2048;
    constexpr size_t kFlushBytes = 96ull << 20;
    const size_t flush_u4 = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMemset(d_flush, 0x3C, kFlushBytes));

    std::vector<uint16_t> h_xh, h_xbf, h_wa, h_wb;
    std::vector<uint8_t> h_wqkv, h_wg;
    fill_f16_activations(h_xh, T, K, 7001u);
    fill_bf16_matrix(h_xbf, T, K, 7002u);
    fill_q8_0_weights(h_wqkv, C, K, 7003u);
    fill_q8_0_weights(h_wg, ZV, K, 7004u);
    fill_bf16_matrix(h_wa, HV, K, 7005u);
    fill_bf16_matrix(h_wb, HV, K, 7006u);

    GuardedBuf4K<uint16_t> d_xh, d_xbf, d_wa, d_wb;
    d_xh.alloc(h_xh.size()); d_xh.upload(h_xh);
    d_xbf.alloc(h_xbf.size()); d_xbf.upload(h_xbf);
    d_wa.alloc(h_wa.size()); d_wa.upload(h_wa);
    d_wb.alloc(h_wb.size()); d_wb.upload(h_wb);
    GuardedBuf4K<uint8_t> d_wqkv, d_wg;
    d_wqkv.alloc(h_wqkv.size()); d_wqkv.upload(h_wqkv);
    d_wg.alloc(h_wg.size()); d_wg.upload(h_wg);
    GuardedBuf4K<float> d_qkv, d_z, d_ab;
    d_qkv.alloc(T * C); d_z.alloc(T * ZV); d_ab.alloc(T * 2 * HV);

    // 7a. W8A8 FP32 separate vs qkvz_cat2
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
        Gemm gm;
        std::string err;
        if (gm.init(st, 17ll << 20, err)) {
            const float sep_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                gm.native(d_xh.ptr, kTypeQ8_0, d_wqkv.ptr, d_qkv.ptr, T, C, K);
                gm.native(d_xh.ptr, kTypeQ8_0, d_wg.ptr, d_z.ptr, T, ZV, K);
            });
            const float cat_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                (void) gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_wqkv.ptr, kTypeQ8_0, d_wg.ptr, d_qkv.ptr, d_z.ptr, T, C, ZV, K, false);
            });
            std::printf("[Bench Cold-L2 T=2048 W8A8 FP32 qkv+z] sep=%.1f us  cat2=%.1f us  delta=%.1f us (%.2fx)\n",
                        sep_us, cat_us, sep_us - cat_us, sep_us / std::max(cat_us, 1e-3f));
        }
    }

    // 7b. W8I8 K_GRP=32 separate vs qkvz_cat2
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "256");
        set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        gemm_w8i8_kgrp_cache_clear_agx();
        Gemm gm;
        std::string err;
        if (gm.init(st, 17ll << 20, err)) {
            const float sep_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                gm.native(d_xh.ptr, kTypeQ8_0, d_wqkv.ptr, d_qkv.ptr, T, C, K);
                gm.native(d_xh.ptr, kTypeQ8_0, d_wg.ptr, d_z.ptr, T, ZV, K);
            });
            const float cat_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                (void) gm.native_cat2_split_agx(d_xh.ptr, kTypeQ8_0, d_wqkv.ptr, kTypeQ8_0, d_wg.ptr, d_qkv.ptr, d_z.ptr, T, C, ZV, K, false);
            });
            std::printf("[Bench Cold-L2 T=2048 K_GRP=32 qkv+z]  sep=%.1f us  cat2=%.1f us  delta=%.1f us (%.2fx)\n",
                        sep_us, cat_us, sep_us - cat_us, sep_us / std::max(cat_us, 1e-3f));
        }
        gemm_w8i8_kgrp_cache_clear_agx();
    }

    // 7c. ab_cat2 BF16 separate cuBLAS vs fused 0-ULP cuBLASLt bf16_cat2
    {
        set_env_flag("STRATA_PF_GDN_AB_CAT2", "1");
        Gemm gm;
        std::string err;
        if (gm.init(st, 8ll << 20, err)) {
            const float sep_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.bf16(d_xbf.ptr, d_wa.ptr, d_ab.ptr, T, HV, K, 2 * HV);
                gm.bf16(d_xbf.ptr, d_wb.ptr, d_ab.ptr + HV, T, HV, K, 2 * HV);
            });
            const float cat_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                if (!gm.bf16_cat2(d_xbf.ptr, d_wa.ptr, d_wb.ptr, d_ab.ptr, T, HV, HV, K)) {
                    gm.bf16(d_xbf.ptr, d_wa.ptr, d_ab.ptr, T, HV, K, 2 * HV);
                    gm.bf16(d_xbf.ptr, d_wb.ptr, d_ab.ptr + HV, T, HV, K, 2 * HV);
                }
            });
            std::printf("[Bench Cold-L2 T=2048 ab_cat2 a+b]     sep=%.1f us  cat2=%.1f us  delta=%.1f us (%.2fx)\n",
                        sep_us, cat_us, sep_us - cat_us, sep_us / std::max(cat_us, 1e-3f));
        }
    }

    CK(cudaFree(d_flush));
    CK(cudaFree(d_sink));
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== agx_gdn_inproj_cat2_gpu_test on GPU%d (%s, sm_%d%d, %d SMs) ===\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    bool all_ok = true;
    all_ok &= test_suite1_qkvz_w8a8_f32(st);
    all_ok &= test_suite2_qkvz_w8a8_bf16(st);
    all_ok &= test_suite3_qkvz_kgrp32(st);
    all_ok &= test_suite3b_qkvz_kgrp32_sm86_prod_env(st);
    all_ok &= test_suite4_ab_cat2(st);
    all_ok &= test_suite5_lora_epoch_and_guards(st);
    all_ok &= test_suite6_cuda_graph_replay(st);
    if (run_bench && all_ok) {
        run_suite7_cold_l2_bench(st);
    }

    CK(cudaStreamDestroy(st));
    std::printf("=== RESULT: %s ===\n", all_ok ? "ALL SUITES PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
