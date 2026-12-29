// src/agx/cuda/agx_fused_w8a8_cat3_gpu_test.cu - Strict 0-ULP GPU Parity, Odd-Tail 4 KiB Dual-Canary,
// Alignment/Scalar Fallback, T<128 Bypass & Prewarm Guard, LoRA Weight-Epoch Invalidation,
// CUDA Graph Capture/Replay, and Cold-L2 Microbenchmark Suite for:
//   - `STRATA_PF_W8A8_FUSED=1`          (universal fused-epilogue 0-ULP W8A8 IMMA.16832 + STG.128)
//   - `STRATA_PF_GDN_QKVZ_CAT2=1`       (STG.128 half-pass sync, T>=128, QKVZ_BF16=0)
//   - `STRATA_PF_QSA_QKV_CAT3=1`        (QSA wk 512 + wv 512 + wq 8192 = 9216 W8A8 Cat3, T>=128)
//   - `STRATA_PF_QSA_QKV_CAT3_KGRP32=1` (companion sm_86 K_GRP=32 QSA Cat3 mixed N=512+512+8192, T>=128)

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/types.hpp"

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

#define CK_CUBLAS(expr)                                                                                \
    do {                                                                                               \
        cublasStatus_t _s = (expr);                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                             \
            std::fprintf(stderr, "FAIL cuBLAS %s:%d: status=%d\n", __FILE__, __LINE__, int(_s));       \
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

__global__ void ref_i8_perrow_f32_kernel(
    const int8_t* __restrict__ X, const float* __restrict__ x_sc,
    const int8_t* __restrict__ W, const float* __restrict__ w_sc,
    float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (r >= T || c >= N) return;
    const int8_t* xr = X + r * K;
    const int8_t* wr = W + c * K;
    int32_t acc = 0;
    for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
    }
    Y[r * ldy + c] = __fmul_rn(__fmul_rn(__int2float_rn(acc), w_sc[c]), x_sc[r]);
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
// Suite 1: Universal Fused W8A8 (`STRATA_PF_W8A8_FUSED=1`) — Strict 0-ULP memcmp==0 vs cuBLAS+rescale
//          Covers ALL shapes (512, 2048, 4096, 8192, 9216) and odd T (128, 129, 255, 513, 2048),
//          plus uncached fallback parity (`STRATA_PF_W8A8_CACHE=0`).
// =================================================================================================
bool test_suite1_universal_fused_w8a8(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8A8_CACHE", nullptr);
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    pf_fused_w8a8_reset_stats_agx();
    pf_fused_w8a8_reset_diagnostics_agx();

    struct Case { int64_t T, N, K; bool uncached; };
    const Case cases[] = {
        {128,   512, 2048, false},
        {129,   512, 2048, false},
        {255,  2048, 4096, false},
        {513,  4096, 2048, false},
        {513,  8192, 2048, false},
        {129,  9216, 2048, false},
        {2048, 2048, 4096, false},
        {2048, 8192, 2048, false},
        {255,  2048,  512, false},
        {129,  4096, 2048, true},   // uncached fallback 0-ULP parity
    };

    bool ok = true;
    uint64_t expected_hits = 0;
    for (const auto& c : cases) {
        set_env_flag("STRATA_PF_W8A8_CACHE", c.uncached ? "0" : nullptr);
        Gemm gm;
        std::string err;
        if (!gm.init(st, 17ll << 20, err)) {
            std::fprintf(stderr, "FAIL Suite 1 Gemm::init: %s\n", err.c_str());
            return false;
        }
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(1000 + c.T + c.N));
        fill_q8_0_weights(h_w, c.N, c.K, static_cast<uint32_t>(2000 + c.N + c.K));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w; d_w.alloc(h_w.size()); d_w.upload(h_w);
        GuardedBuf4K<float> d_ref, d_got;
        d_ref.alloc(static_cast<size_t>(c.T * c.N)); d_ref.fill_byte(0xAA);
        d_got.alloc(static_cast<size_t>(c.T * c.N)); d_got.fill_byte(0xBB);

        // Reference: cuBLAS + w8a8_rescale_i32_to_f32_kernel (`STRATA_PF_W8A8_FUSED=0`)
        set_env_flag("STRATA_PF_W8A8_FUSED", "0");
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w.ptr, d_ref.ptr, c.T, c.N, c.K);
        CK(cudaStreamSynchronize(st));

        // Fused W8A8 (`STRATA_PF_W8A8_FUSED=1`): warm + measure steady-state 0 B VRAM delta
        set_env_flag("STRATA_PF_W8A8_FUSED", "1");
        const uint64_t h0 = pf_fused_w8a8_stats_agx().w8a8_f32_fused_hits;
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w.ptr, d_got.ptr, c.T, c.N, c.K);
        CK(cudaStreamSynchronize(st));
        const uint64_t h1 = pf_fused_w8a8_stats_agx().w8a8_f32_fused_hits;

        size_t free_b0 = 0, free_b1 = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b0, &total_b));
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w.ptr, d_got.ptr, c.T, c.N, c.K);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&free_b1, &total_b));
        const uint64_t h2 = pf_fused_w8a8_stats_agx().w8a8_f32_fused_hits;

        std::vector<float> ref, got;
        d_ref.download(ref); d_got.download(got);
        const bool eq = (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
        const bool can_ok = d_got.check_canaries("s1_w8a8_fused");
        const bool hit_ok = (h1 > h0) && (h2 > h1);
        const int64_t dvram = static_cast<int64_t>(free_b0) - static_cast<int64_t>(free_b1);
        const bool pass = eq && can_ok && hit_ok && dvram == 0;
        expected_hits += (h2 - h0);
        std::printf("[Suite 1 Fused W8A8 T=%lld N=%lld K=%lld uncached=%d] eq=%d hit=%llu can=%d dVRAM=%lld B -> %s\n",
                    (long long) c.T, (long long) c.N, (long long) c.K, int(c.uncached),
                    int(eq), (unsigned long long) (h2 - h0), int(can_ok), (long long) dvram,
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    set_env_flag("STRATA_PF_W8A8_CACHE", nullptr);
    ok &= (pf_fused_w8a8_stats_agx().w8a8_f32_fused_hits == expected_hits && expected_hits > 0);
    return ok;
}

// =================================================================================================
// Suite 2: T < 128 Bypass + Boot Prewarm + Zero Small-T Alloc Guard (Kills C1 Stall)
// =================================================================================================
bool test_suite2_small_t_bypass_and_prewarm(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8A8_CACHE", nullptr);
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
    set_env_flag("STRATA_PF_W8A8_FUSED", "1");
    set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "0");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    pf_fused_w8a8_reset_stats_agx();
    pf_gdn_cat2_reset_stats_agx();
    pf_fused_w8a8_reset_diagnostics_agx();
    pf_gdn_cat2_reset_diagnostics_agx();

    Gemm gm;
    std::string err;
    if (!gm.init(st, 17ll << 20, err)) return false;

    constexpr int64_t N1 = 512, N2 = 512, N3 = 2048, K = 2048;
    std::vector<uint8_t> h_w1, h_w2, h_w3;
    fill_q8_0_weights(h_w1, N1, K, 2101u);
    fill_q8_0_weights(h_w2, N2, K, 2102u);
    fill_q8_0_weights(h_w3, N3, K, 2103u);
    GuardedBuf4K<uint8_t> d_w1, d_w2, d_w3;
    d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
    d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);
    d_w3.alloc(h_w3.size()); d_w3.upload(h_w3);

    // Boot prewarm must cache all 3 weights up front under reserve >= 600 MiB.
    const int pw_types[3] = {kTypeQ8_0, kTypeQ8_0, kTypeQ8_0};
    const void* pw_ptrs[3] = {d_w1.ptr, d_w2.ptr, d_w3.ptr};
    const int64_t pw_ns[3] = {N1, N2, N3};
    const int64_t pw_ks[3] = {K, K, K};
    const size_t warmed = gm.prewarm_w8a8_weights_agx(pw_types, pw_ptrs, pw_ns, pw_ks, 3);

    bool ok = (warmed == 3u);
    const int64_t small_ts[] = {16, 58, 64, 127};
    for (int64_t T : small_ts) {
        std::vector<uint16_t> h_x;
        fill_f16_activations(h_x, T, K, static_cast<uint32_t>(2200 + T));
        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<float> d_y1, d_y2, d_y3, d_ref;
        d_y1.alloc(T * N1); d_y2.alloc(T * N2); d_y3.alloc(T * N3); d_ref.alloc(T * N3);

        // Warm baseline cublas once on T=16 before checking 0 B VRAM delta on small-T requests.
        set_env_flag("STRATA_PF_W8A8_FUSED", "0");
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w3.ptr, d_ref.ptr, T, N3, K);
        CK(cudaStreamSynchronize(st));

        set_env_flag("STRATA_PF_W8A8_FUSED", "1");
        size_t free_b0 = 0, free_b1 = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b0, &total_b));

        const bool cat2_ran = gm.native_cat2_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, d_y1.ptr, d_y2.ptr, T, N1, N2, K, false);
        const bool cat3_ran = gm.native_cat3_split_agx(
            d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
            d_y1.ptr, d_y2.ptr, d_y3.ptr, T, N1, N2, N3, K);
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w3.ptr, d_y3.ptr, T, N3, K);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&free_b1, &total_b));

        std::vector<float> ref, got;
        d_ref.download(ref); d_y3.download(got);
        const bool eq = (std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0);
        const int64_t dvram = static_cast<int64_t>(free_b0) - static_cast<int64_t>(free_b1);
        const bool pass = !cat2_ran && !cat3_ran && eq && dvram == 0;
        std::printf("[Suite 2 T<128 Bypass T=%lld] cat2=%d cat3=%d eq=%d dVRAM=%lld B -> %s\n",
                    (long long) T, int(cat2_ran), int(cat3_ran), int(eq), (long long) dvram,
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    const auto fs = pf_fused_w8a8_stats_agx();
    const auto cs = pf_gdn_cat2_stats_agx();
    const bool zero_hits = (fs.w8a8_f32_fused_hits == 0 && fs.qsa_cat3_w8a8_hits == 0 &&
                            cs.qkvz_w8a8_f32_hits == 0);
    const bool diag_ok = (std::strcmp(pf_w8a8_fused_last_bypass_reason_agx(), "T_lt_128") == 0) &&
                         (std::strcmp(pf_qsa_qkv_cat3_last_bypass_reason_agx(), "T_lt_128") == 0) &&
                         (std::strcmp(pf_gdn_qkvz_cat2_last_bypass_reason_agx(), "T_lt_128") == 0);
    ok &= zero_hits && diag_ok;
    std::printf("[Suite 2 Summary] warmed=%zu zero_hits=%d diag_T_lt_128=%d -> %s\n",
                warmed, int(zero_hits), int(diag_ok), ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 3: STG.128 Alignment Guard, Two-Half-Pass Sync & Unaligned Y/ldy/N Scalar Fallback
// =================================================================================================
bool test_suite3_stg128_alignment_and_scalar_fallback(cudaStream_t st) {
    struct Case { int64_t T, N, K, ldy; int y_off_floats; const char* tag; };
    const Case cases[] = {
        {257,  256, 256,  256, 0, "aligned_64x64_stg128"},
        {513,  512, 256,  528, 0, "aligned_padded_ldy"},
        {513, 4096, 256, 4096, 0, "aligned_128x128_two_halfpass"},
        {513, 4096, 256, 4112, 0, "aligned_128x128_padded_ldy"},
        {257,  512, 256,  512, 1, "unaligned_Y_ptr_plus1"},
        {257,  256, 256,  257, 0, "unaligned_odd_ldy_plus1"},
        {257,  256, 256,  258, 0, "unaligned_ldy_mod4_eq2"},
        {257,  130, 256,  132, 0, "unaligned_N_mod4_eq2"},
        {257,  514, 256,  516, 0, "unaligned_N514_scalar"},
        {513, 4096, 256, 4097, 0, "wide_128x128_odd_ldy_scalar"},
        {513, 4096, 256, 4096, 1, "wide_128x128_unaligned_Y_scalar"},
    };

    bool ok = true;
    for (const auto& c : cases) {
        std::mt19937 rng(static_cast<uint32_t>(3000 + c.N + c.ldy + c.y_off_floats));
        std::uniform_int_distribution<int> id(-127, 127);
        std::uniform_real_distribution<float> sd(0.001f, 0.05f);

        std::vector<int8_t> h_x(static_cast<size_t>(c.T * c.K));
        std::vector<int8_t> h_w(static_cast<size_t>(c.N * c.K));
        std::vector<float> h_xs(static_cast<size_t>(c.T));
        std::vector<float> h_ws(static_cast<size_t>(c.N));
        for (auto& v : h_x) v = static_cast<int8_t>(id(rng));
        for (auto& v : h_w) v = static_cast<int8_t>(id(rng));
        for (auto& v : h_xs) v = sd(rng);
        for (auto& v : h_ws) v = sd(rng);

        GuardedBuf4K<int8_t> d_x, d_w;
        GuardedBuf4K<float> d_xs, d_ws;
        d_x.alloc(h_x.size()); d_x.upload(h_x);
        d_w.alloc(h_w.size()); d_w.upload(h_w);
        d_xs.alloc(h_xs.size()); d_xs.upload(h_xs);
        d_ws.alloc(h_ws.size()); d_ws.upload(h_ws);

        const size_t out_elems = static_cast<size_t>(c.T * c.ldy) + static_cast<size_t>(c.y_off_floats);
        GuardedBuf4K<float> d_ref, d_got;
        d_ref.alloc(out_elems); d_ref.fill_byte(0x5A);
        d_got.alloc(out_elems); d_got.fill_byte(0x5A);

        const dim3 blk(16, 16);
        const dim3 grd(static_cast<unsigned>((c.N + 15) / 16), static_cast<unsigned>((c.T + 15) / 16));
        ref_i8_perrow_f32_kernel<<<grd, blk, 0, st>>>(
            d_x.ptr, d_xs.ptr, d_w.ptr, d_ws.ptr, d_ref.ptr + c.y_off_floats, c.T, c.N, c.K, c.ldy);
        CK(cudaGetLastError());

        const bool ran = try_gemm_w8a8_f32_fused_agx(
            d_x.ptr, d_xs.ptr, d_w.ptr, d_ws.ptr, d_got.ptr + c.y_off_floats, c.T, c.N, c.K, c.ldy, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> ref, got;
        d_ref.download(ref); d_got.download(got);
        const bool eq = (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
        const bool can_ok = d_got.check_canaries(c.tag);
        const bool pass = ran && eq && can_ok;
        std::printf("[Suite 3 %s T=%lld N=%lld ldy=%lld off=%d] ran=%d eq=%d can=%d -> %s\n",
                    c.tag, (long long) c.T, (long long) c.N, (long long) c.ldy, c.y_off_floats,
                    int(ran), int(eq), int(can_ok), pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    return ok;
}

// =================================================================================================
// Suite 4: QSA QKV-Cat3 (`wk 512 + wv 512 + wq 8192`) on W8A8 (`STRATA_PF_QSA_QKV_CAT3=1`)
//          Strict 0-ULP memcmp==0 vs 3x Gemm::native, weight-epoch refresh, & host eligibility gates
// =================================================================================================
bool test_suite4_qsa_cat3_w8a8(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8A8_CACHE", nullptr);
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
    set_env_flag("STRATA_PF_W8A8_FUSED", "0");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "0");
    set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
    pf_fused_w8a8_reset_stats_agx();
    pf_fused_w8a8_reset_diagnostics_agx();

    struct Case { int64_t T, N1, N2, N3, K; };
    const Case cases[] = {
        {128,  512, 512, 8192, 2048},
        {129,  512, 512, 8192, 2048},
        {255,   64,  64,  256,  256},  // exercises 64x64 Cat3 path
        {513,  512, 512, 8192, 2048},
        {2048, 512, 512, 8192, 2048},
    };
    bool ok = true;
    for (const auto& c : cases) {
        Gemm gm;
        std::string err;
        if (!gm.init(st, 17ll << 20, err)) return false;

        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_wk, h_wv, h_wq;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(4000 + c.T));
        fill_q8_0_weights(h_wk, c.N1, c.K, static_cast<uint32_t>(4100 + c.N1));
        fill_q8_0_weights(h_wv, c.N2, c.K, static_cast<uint32_t>(4200 + c.N2));
        fill_q8_0_weights(h_wq, c.N3, c.K, static_cast<uint32_t>(4300 + c.N3));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_wk, d_wv, d_wq;
        d_wk.alloc(h_wk.size()); d_wk.upload(h_wk);
        d_wv.alloc(h_wv.size()); d_wv.upload(h_wv);
        d_wq.alloc(h_wq.size()); d_wq.upload(h_wq);

        GuardedBuf4K<float> r_k, r_v, r_q, g_k, g_v, g_q;
        r_k.alloc(c.T * c.N1); r_v.alloc(c.T * c.N2); r_q.alloc(c.T * c.N3);
        g_k.alloc(c.T * c.N1); g_v.alloc(c.T * c.N2); g_q.alloc(c.T * c.N3);
        g_k.fill_byte(0xAA); g_v.fill_byte(0xBB); g_q.fill_byte(0xCC);

        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_wk.ptr, r_k.ptr, c.T, c.N1, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_wv.ptr, r_v.ptr, c.T, c.N2, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_wq.ptr, r_q.ptr, c.T, c.N3, c.K);
        CK(cudaStreamSynchronize(st));

        gm.invalidate_x_cache();
        const bool ran1 = gm.native_cat3_split_agx(
            d_x.ptr, kTypeQ8_0, d_wk.ptr, kTypeQ8_0, d_wv.ptr, kTypeQ8_0, d_wq.ptr,
            g_k.ptr, g_v.ptr, g_q.ptr, c.T, c.N1, c.N2, c.N3, c.K);
        CK(cudaStreamSynchronize(st));

        size_t fb0 = 0, fb1 = 0, tb = 0;
        CK(cudaMemGetInfo(&fb0, &tb));
        gm.invalidate_x_cache();
        const bool ran2 = gm.native_cat3_split_agx(
            d_x.ptr, kTypeQ8_0, d_wk.ptr, kTypeQ8_0, d_wv.ptr, kTypeQ8_0, d_wq.ptr,
            g_k.ptr, g_v.ptr, g_q.ptr, c.T, c.N1, c.N2, c.N3, c.K);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemGetInfo(&fb1, &tb));

        std::vector<float> rk, rv, rq, gk, gv, gq;
        r_k.download(rk); r_v.download(rv); r_q.download(rq);
        g_k.download(gk); g_v.download(gv); g_q.download(gq);

        const bool eq = (std::memcmp(rk.data(), gk.data(), rk.size() * 4) == 0) &&
                        (std::memcmp(rv.data(), gv.data(), rv.size() * 4) == 0) &&
                        (std::memcmp(rq.data(), gq.data(), rq.size() * 4) == 0);
        const bool can = g_k.check_canaries("s4_k") && g_v.check_canaries("s4_v") && g_q.check_canaries("s4_q");
        const int64_t dvram = static_cast<int64_t>(fb0) - static_cast<int64_t>(fb1);
        const bool pass = ran1 && ran2 && eq && can && dvram == 0;
        std::printf("[Suite 4 QSA Cat3 W8A8 T=%lld N=(%lld,%lld,%lld) K=%lld] ran=%d eq=%d can=%d dVRAM=%lld B -> %s\n",
                    (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.N3, (long long) c.K,
                    int(ran2), int(eq), int(can), (long long) dvram, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // Host eligibility guards (default-OFF, kva_state_only, prune_all && l==39, loop_on, T<128)
    {
        int d1 = 1, d2 = 2, d3 = 3;
        pf_fused_w8a8_reset_diagnostics_agx();
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", nullptr);
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", nullptr);
        const bool off_ok = !prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, false, false, false, false, &d1, &d2, &d3) &&
                            (std::strcmp(pf_qsa_qkv_cat3_last_bypass_reason_agx(), "") == 0);
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
        const bool on_ok = prefill_qsa_qkv_cat3_eligible_agx(128, 512, 8192, 2048, false, false, false, false, false, &d1, &d2, &d3);
        bool g_ok = true;
        auto chk = [&](bool res, const char* exp) {
            g_ok &= (!res && std::strcmp(pf_qsa_qkv_cat3_last_bypass_reason_agx(), exp) == 0);
        };
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, true, false, false, false, false, &d1, &d2, &d3), "f16_io");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, true, false, false, false, &d1, &d2, &d3), "kva_state_only");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, false, true, false, false, &d1, &d2, &d3), "skip_q_l39");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, false, false, true, false, &d1, &d2, &d3), "loop_on");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, false, false, false, true, &d1, &d2, &d3), "kv_cat_done");
        chk(prefill_qsa_qkv_cat3_eligible_agx(127, 512, 8192, 2048, false, false, false, false, false, &d1, &d2, &d3), "T_lt_128");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 512, 8192, 2048, false, false, false, false, false, &d1, nullptr, &d3), "null_native_weights");
        chk(prefill_qsa_qkv_cat3_eligible_agx(2048, 510, 8192, 2048, false, false, false, false, false, &d1, &d2, &d3), "unaligned_dims");
        const bool pass = off_ok && on_ok && g_ok;
        std::printf("[Suite 4b QSA Cat3 Eligibility Guards] off=%d on=%d guards=%d -> %s\n",
                    int(off_ok), int(on_ok), int(g_ok), pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    const auto fs = pf_fused_w8a8_stats_agx();
    ok &= (fs.qsa_cat3_w8a8_hits == 10u && fs.qsa_cat3_kgrp32_hits == 0u);
    return ok;
}

// =================================================================================================
// Suite 5: Companion sm_86 K_GRP=32 QSA QKV-Cat3 (`STRATA_PF_QSA_QKV_CAT3_KGRP32=1`)
//          Mixed N=512 (k64x64) + N=512 (k64x64) + N=8192 (k64x128) -> STRICT 0-ULP memcmp==0
//          plus flag isolation & LoRA weight-epoch invalidation!
// =================================================================================================
bool test_suite5_qsa_cat3_kgrp32(cudaStream_t st) {
    set_env_flag("STRATA_PF_GEMM_W8A8", "0");
    set_env_flag("STRATA_PF_W8I8_KGRP", "32");
    set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "256");
    set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
    set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3", "0");
    set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "1");
    gemm_w8i8_kgrp_cache_clear_agx();
    pf_fused_w8a8_reset_stats_agx();

    struct Case { int64_t T, N1, N2, N3, K; bool tile_spec; };
    const Case cases[] = {
        {128,  512, 512, 8192, 2048, false},
        {129,  512, 512, 8192, 2048, true},
        {255,  256, 256,  512,  512, true},
        {255,   64,  64, 1024,  256, false},
        {513,  512, 512, 8192, 2048, true},
        {2048, 512, 512, 8192, 2048, true},
    };

    bool ok = true;
    for (const auto& c : cases) {
        set_env_flag("STRATA_SM86_TILE_SPEC", c.tile_spec ? "1" : "0");
        gemm_w8i8_kgrp_cache_clear_agx();
        Gemm gm;
        std::string err;
        if (!gm.init(st, 17ll << 20, err)) return false;

        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_wk, h_wv, h_wq;
        fill_f16_activations(h_x, c.T, c.K, static_cast<uint32_t>(5000 + c.T));
        fill_q8_0_weights(h_wk, c.N1, c.K, static_cast<uint32_t>(5100 + c.N1));
        fill_q8_0_weights(h_wv, c.N2, c.K, static_cast<uint32_t>(5200 + c.N2));
        fill_q8_0_weights(h_wq, c.N3, c.K, static_cast<uint32_t>(5300 + c.N3));

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_wk, d_wv, d_wq;
        d_wk.alloc(h_wk.size()); d_wk.upload(h_wk);
        d_wv.alloc(h_wv.size()); d_wv.upload(h_wv);
        d_wq.alloc(h_wq.size()); d_wq.upload(h_wq);

        GuardedBuf4K<float> r_k, r_v, r_q, g_k, g_v, g_q;
        r_k.alloc(c.T * c.N1); r_v.alloc(c.T * c.N2); r_q.alloc(c.T * c.N3);
        g_k.alloc(c.T * c.N1); g_v.alloc(c.T * c.N2); g_q.alloc(c.T * c.N3);
        g_k.fill_byte(0xAA); g_v.fill_byte(0xBB); g_q.fill_byte(0xCC);

        // Separate K_GRP=32 calls (k64x64 for N=512 + k64x128 for N=8192!)
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_wk.ptr, r_k.ptr, c.T, c.N1, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_wv.ptr, r_v.ptr, c.T, c.N2, c.K);
        gm.native(d_x.ptr, kTypeQ8_0, d_wq.ptr, r_q.ptr, c.T, c.N3, c.K);
        CK(cudaStreamSynchronize(st));

        const auto cs0 = gemm_w8i8_kgrp_cache_stats_agx(-1);
        gm.invalidate_x_cache();
        const bool ran = gm.native_cat3_split_agx(
            d_x.ptr, kTypeQ8_0, d_wk.ptr, kTypeQ8_0, d_wv.ptr, kTypeQ8_0, d_wq.ptr,
            g_k.ptr, g_v.ptr, g_q.ptr, c.T, c.N1, c.N2, c.N3, c.K);
        CK(cudaStreamSynchronize(st));
        const auto cs1 = gemm_w8i8_kgrp_cache_stats_agx(-1);

        std::vector<float> rk, rv, rq, gk, gv, gq;
        r_k.download(rk); r_v.download(rv); r_q.download(rq);
        g_k.download(gk); g_v.download(gv); g_q.download(gq);

        const bool eq = (std::memcmp(rk.data(), gk.data(), rk.size() * 4) == 0) &&
                        (std::memcmp(rv.data(), gv.data(), rv.size() * 4) == 0) &&
                        (std::memcmp(rq.data(), gq.data(), rq.size() * 4) == 0);
        const bool can = g_k.check_canaries("s5_k") && g_v.check_canaries("s5_v") && g_q.check_canaries("s5_q");
        const bool zero_extra = (cs1.entries == cs0.entries && cs1.bytes_used == cs0.bytes_used);
        const bool pass = ran && eq && can && zero_extra;
        std::printf("[Suite 5 K_GRP=32 Cat3 T=%lld N=(%lld,%lld,%lld) spec=%d] ran=%d eq=%d can=%d extra=%lld B -> %s\n",
                    (long long) c.T, (long long) c.N1, (long long) c.N2, (long long) c.N3, int(c.tile_spec),
                    int(ran), int(eq), int(can), static_cast<long long>(cs1.bytes_used - cs0.bytes_used),
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // Separate flag isolation check: STRATA_PF_QSA_QKV_CAT3_KGRP32=0 must decline K_GRP=32 Cat3
    {
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "0");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;
        GuardedBuf4K<uint16_t> d_x; d_x.alloc(128 * 256); d_x.fill_byte(0);
        GuardedBuf4K<uint8_t> d_w; d_w.alloc(128 * (256 / 32) * kQ8_0BlockBytes); d_w.fill_byte(0);
        GuardedBuf4K<float> d_y; d_y.alloc(128 * 128);
        const bool declined = !gm.native_cat3_split_agx(
            d_x.ptr, kTypeQ8_0, d_w.ptr, kTypeQ8_0, d_w.ptr, kTypeQ8_0, d_w.ptr,
            d_y.ptr, d_y.ptr, d_y.ptr, 128, 128, 128, 128, 256);
        std::printf("[Suite 5b K_GRP=32 Separate Flag Isolation] declined_when_flag_off=%d -> %s\n",
                    int(declined), declined ? "PASS" : "FAIL");
        ok &= declined;
    }

    // Weight-epoch invalidation on K_GRP=32 Cat3
    {
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "0");
        gemm_w8i8_kgrp_cache_clear_agx();
        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;
        const int64_t T = 129, N1 = 128, N2 = 128, N3 = 1024, K = 256;
        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1a, h_w2a, h_w3a, h_w1b, h_w2b, h_w3b;
        fill_f16_activations(h_x, T, K, 5501u);
        fill_q8_0_weights(h_w1a, N1, K, 5502u, 1.0f);
        fill_q8_0_weights(h_w2a, N2, K, 5503u, 1.0f);
        fill_q8_0_weights(h_w3a, N3, K, 5504u, 1.0f);
        fill_q8_0_weights(h_w1b, N1, K, 5505u, 1.5f);
        fill_q8_0_weights(h_w2b, N2, K, 5506u, 1.5f);
        fill_q8_0_weights(h_w3b, N3, K, 5507u, 1.5f);

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2, d_w3;
        d_w1.alloc(h_w1a.size()); d_w1.upload(h_w1a);
        d_w2.alloc(h_w2a.size()); d_w2.upload(h_w2a);
        d_w3.alloc(h_w3a.size()); d_w3.upload(h_w3a);
        GuardedBuf4K<float> v1k, v1v, v1q, v2k, v2v, v2q, rk, rv, rq;
        v1k.alloc(T * N1); v1v.alloc(T * N2); v1q.alloc(T * N3);
        v2k.alloc(T * N1); v2v.alloc(T * N2); v2q.alloc(T * N3);
        rk.alloc(T * N1); rv.alloc(T * N2); rq.alloc(T * N3);

        gm.invalidate_x_cache();
        const bool r1 = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                 v1k.ptr, v1v.ptr, v1q.ptr, T, N1, N2, N3, K);
        CK(cudaStreamSynchronize(st));
        const auto s0 = gemm_w8i8_kgrp_cache_stats_agx(-1);

        d_w1.upload(h_w1b); d_w2.upload(h_w2b); d_w3.upload(h_w3b);
        bump_w8i8_kgrp_weight_epoch();
        gm.invalidate_x_cache();
        const bool r2 = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                 v2k.ptr, v2v.ptr, v2q.ptr, T, N1, N2, N3, K);
        CK(cudaStreamSynchronize(st));
        const auto s1 = gemm_w8i8_kgrp_cache_stats_agx(-1);

        gemm_w8i8_kgrp_cache_clear_agx();
        gm.invalidate_x_cache();
        gm.native(d_x.ptr, kTypeQ8_0, d_w1.ptr, rk.ptr, T, N1, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w2.ptr, rv.ptr, T, N2, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w3.ptr, rq.ptr, T, N3, K);
        CK(cudaStreamSynchronize(st));

        std::vector<float> a1, a2, a3, b1, b2, b3, c1, c2, c3;
        v1k.download(a1); v1v.download(a2); v1q.download(a3);
        v2k.download(b1); v2v.download(b2); v2q.download(b3);
        rk.download(c1); rv.download(c2); rq.download(c3);
        const bool chg = (std::memcmp(a1.data(), b1.data(), a1.size() * 4) != 0) &&
                         (std::memcmp(a2.data(), b2.data(), a2.size() * 4) != 0) &&
                         (std::memcmp(a3.data(), b3.data(), a3.size() * 4) != 0);
        const bool eq2 = (std::memcmp(b1.data(), c1.data(), c1.size() * 4) == 0) &&
                         (std::memcmp(b2.data(), c2.data(), c2.size() * 4) == 0) &&
                         (std::memcmp(b3.data(), c3.data(), c3.size() * 4) == 0);
        const bool zex = (s0.entries == s1.entries && s0.bytes_used == s1.bytes_used);
        const bool pass = r1 && r2 && chg && eq2 && zex;
        std::printf("[Suite 5c K_GRP=32 Cat3 Epoch Invalidation] chg=%d eq=%d zero_extra=%d -> %s\n",
                    int(chg), int(eq2), int(zex), pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    const auto fs = pf_fused_w8a8_stats_agx();
    ok &= (fs.qsa_cat3_kgrp32_hits == 8u && fs.qsa_cat3_w8a8_hits == 0u);
    gemm_w8i8_kgrp_cache_clear_agx();
    return ok;
}

// =================================================================================================
// Suite 6: CUDA Graph Capture & Replay (Fused W8A8 + QSA Cat3 W8A8 + QSA Cat3 K_GRP=32)
// =================================================================================================
bool test_suite6_cuda_graph_capture(cudaStream_t st) {
    bool ok = true;
    const int64_t T = 129, N1 = 128, N2 = 128, N3 = 1024, K = 256;

    // 6a. Universal Fused W8A8 + QSA Cat3 W8A8
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
        set_env_flag("STRATA_PF_W8A8_FUSED", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "0");

        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;

        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1, h_w2, h_w3;
        fill_f16_activations(h_x, T, K, 6001u);
        fill_q8_0_weights(h_w1, N1, K, 6002u);
        fill_q8_0_weights(h_w2, N2, K, 6003u);
        fill_q8_0_weights(h_w3, N3, K, 6004u);

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2, d_w3;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);
        d_w3.alloc(h_w3.size()); d_w3.upload(h_w3);

        GuardedBuf4K<float> e1, e2, e3, es, g1, g2, g3, gs;
        e1.alloc(T * N1); e2.alloc(T * N2); e3.alloc(T * N3); es.alloc(T * N3);
        g1.alloc(T * N1); g2.alloc(T * N2); g3.alloc(T * N3); gs.alloc(T * N3);

        // Eager warm
        gm.invalidate_x_cache();
        const bool e_c3 = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                   e1.ptr, e2.ptr, e3.ptr, T, N1, N2, N3, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w3.ptr, es.ptr, T, N3, K);
        CK(cudaStreamSynchronize(st));

        // Capture
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        gm.invalidate_x_cache();
        const bool c_c3 = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                   g1.ptr, g2.ptr, g3.ptr, T, N1, N2, N3, K);
        gm.native(d_x.ptr, kTypeQ8_0, d_w3.ptr, gs.ptr, T, N3, K);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        g1.fill_byte(0x55); g2.fill_byte(0x55); g3.fill_byte(0x55); gs.fill_byte(0x55);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::vector<float> he1, he2, he3, hes, hg1, hg2, hg3, hgs;
        e1.download(he1); e2.download(he2); e3.download(he3); es.download(hes);
        g1.download(hg1); g2.download(hg2); g3.download(hg3); gs.download(hgs);
        const bool eq = (std::memcmp(he1.data(), hg1.data(), he1.size() * 4) == 0) &&
                        (std::memcmp(he2.data(), hg2.data(), he2.size() * 4) == 0) &&
                        (std::memcmp(he3.data(), hg3.data(), he3.size() * 4) == 0) &&
                        (std::memcmp(hes.data(), hgs.data(), hes.size() * 4) == 0);
        const bool pass = e_c3 && c_c3 && eq;
        std::printf("[Suite 6a CUDA Graph W8A8 Fused+Cat3] eager=%d cap=%d eq=%d -> %s\n",
                    int(e_c3), int(c_c3), int(eq), pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 6b. QSA Cat3 K_GRP=32
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "128");
        set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "0");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "1");
        gemm_w8i8_kgrp_cache_clear_agx();

        Gemm gm;
        std::string err;
        if (!gm.init(st, 8ll << 20, err)) return false;

        std::vector<uint16_t> h_x;
        std::vector<uint8_t> h_w1, h_w2, h_w3;
        fill_f16_activations(h_x, T, K, 6101u);
        fill_q8_0_weights(h_w1, N1, K, 6102u);
        fill_q8_0_weights(h_w2, N2, K, 6103u);
        fill_q8_0_weights(h_w3, N3, K, 6104u);

        GuardedBuf4K<uint16_t> d_x; d_x.alloc(h_x.size()); d_x.upload(h_x);
        GuardedBuf4K<uint8_t> d_w1, d_w2, d_w3;
        d_w1.alloc(h_w1.size()); d_w1.upload(h_w1);
        d_w2.alloc(h_w2.size()); d_w2.upload(h_w2);
        d_w3.alloc(h_w3.size()); d_w3.upload(h_w3);

        GuardedBuf4K<float> e1, e2, e3, g1, g2, g3;
        e1.alloc(T * N1); e2.alloc(T * N2); e3.alloc(T * N3);
        g1.alloc(T * N1); g2.alloc(T * N2); g3.alloc(T * N3);

        gm.invalidate_x_cache();
        const bool e_ok = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                   e1.ptr, e2.ptr, e3.ptr, T, N1, N2, N3, K);
        CK(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        gm.invalidate_x_cache();
        const bool c_ok = gm.native_cat3_split_agx(d_x.ptr, kTypeQ8_0, d_w1.ptr, kTypeQ8_0, d_w2.ptr, kTypeQ8_0, d_w3.ptr,
                                                   g1.ptr, g2.ptr, g3.ptr, T, N1, N2, N3, K);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        g1.fill_byte(0x55); g2.fill_byte(0x55); g3.fill_byte(0x55);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::vector<float> he1, he2, he3, hg1, hg2, hg3;
        e1.download(he1); e2.download(he2); e3.download(he3);
        g1.download(hg1); g2.download(hg2); g3.download(hg3);
        const bool eq = (std::memcmp(he1.data(), hg1.data(), he1.size() * 4) == 0) &&
                        (std::memcmp(he2.data(), hg2.data(), he2.size() * 4) == 0) &&
                        (std::memcmp(he3.data(), hg3.data(), he3.size() * 4) == 0);
        const bool pass = e_ok && c_ok && eq;
        std::printf("[Suite 6b CUDA Graph K_GRP=32 Cat3] eager=%d cap=%d eq=%d -> %s\n",
                    int(e_ok), int(c_ok), int(eq), pass ? "PASS" : "FAIL");
        gemm_w8i8_kgrp_cache_clear_agx();
        ok &= pass;
    }
    return ok;
}

// =================================================================================================
// Suite 7: Cold-L2 Microbenchmark (us) at Qwen4 Geometry (T=2048)
// =================================================================================================
void run_suite7_cold_l2_bench(cudaStream_t st) {
    constexpr int64_t T = 2048, K = 2048, K4 = 4096;
    constexpr size_t kFlushBytes = 96ull << 20;
    const size_t flush_u4 = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMemset(d_flush, 0x3C, kFlushBytes));

    std::vector<uint16_t> h_x2, h_x4;
    std::vector<uint8_t> h_w8k, h_w4k, h_wo, h_wk, h_wv;
    fill_f16_activations(h_x2, T, K, 7001u);
    fill_f16_activations(h_x4, T, K4, 7002u);
    fill_q8_0_weights(h_w8k, 8192, K, 7003u);
    fill_q8_0_weights(h_w4k, 4096, K, 7004u);
    fill_q8_0_weights(h_wo, 2048, K4, 7005u);
    fill_q8_0_weights(h_wk, 512, K, 7006u);
    fill_q8_0_weights(h_wv, 512, K, 7007u);

    GuardedBuf4K<uint16_t> d_x2, d_x4;
    d_x2.alloc(h_x2.size()); d_x2.upload(h_x2);
    d_x4.alloc(h_x4.size()); d_x4.upload(h_x4);
    GuardedBuf4K<uint8_t> d_w8k, d_w4k, d_wo, d_wk, d_wv;
    d_w8k.alloc(h_w8k.size()); d_w8k.upload(h_w8k);
    d_w4k.alloc(h_w4k.size()); d_w4k.upload(h_w4k);
    d_wo.alloc(h_wo.size()); d_wo.upload(h_wo);
    d_wk.alloc(h_wk.size()); d_wk.upload(h_wk);
    d_wv.alloc(h_wv.size()); d_wv.upload(h_wv);

    GuardedBuf4K<float> d_y8k, d_y4k, d_yo, d_yk, d_yv;
    d_y8k.alloc(T * 8192); d_y4k.alloc(T * 4096); d_yo.alloc(T * 2048);
    d_yk.alloc(T * 512); d_yv.alloc(T * 512);

    // 7a. Universal Fused W8A8 vs cuBLAS+rescale (single dense projections + GDN Cat2 + QSA Cat3)
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "0");
        set_env_flag("STRATA_PF_GDN_QKVZ_BF16", "0");
        set_env_flag("STRATA_PF_GDN_QKVZ_CAT2", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "0");

        Gemm gm;
        std::string err;
        if (gm.init(st, 17ll << 20, err)) {
            auto bench_pair = [&](const char* label, int64_t N, int64_t Ki,
                                  const uint16_t* dx, const uint8_t* dw, float* dy) {
                set_env_flag("STRATA_PF_W8A8_FUSED", "0");
                const float base_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                    gm.invalidate_x_cache();
                    gm.native(dx, kTypeQ8_0, dw, dy, T, N, Ki);
                });
                set_env_flag("STRATA_PF_W8A8_FUSED", "1");
                const float fused_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                    gm.invalidate_x_cache();
                    gm.native(dx, kTypeQ8_0, dw, dy, T, N, Ki);
                });
                std::printf("[Bench Cold-L2 T=2048 W8A8 %-16s] cublas+resc=%.1f us  fused=%.1f us  delta=%.1f us (%.2fx)\n",
                            label, base_us, fused_us, base_us - fused_us, base_us / std::max(fused_us, 1e-3f));
            };
            bench_pair("N=8192 K=2048", 8192, K, d_x2.ptr, d_w8k.ptr, d_y8k.ptr);
            bench_pair("N=4096 K=2048", 4096, K, d_x2.ptr, d_w4k.ptr, d_y4k.ptr);
            bench_pair("N=2048 K=4096", 2048, K4, d_x4.ptr, d_wo.ptr, d_yo.ptr);
            bench_pair("N=512  K=2048", 512, K, d_x2.ptr, d_wk.ptr, d_yk.ptr);

            // GDN QKVZ-Cat2 (8192 + 4096, QKVZ_BF16=0)
            set_env_flag("STRATA_PF_W8A8_FUSED", "0");
            const float gdn_sep = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                gm.native(d_x2.ptr, kTypeQ8_0, d_w8k.ptr, d_y8k.ptr, T, 8192, K);
                gm.native(d_x2.ptr, kTypeQ8_0, d_w4k.ptr, d_y4k.ptr, T, 4096, K);
            });
            const float gdn_cat = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                (void) gm.native_cat2_split_agx(d_x2.ptr, kTypeQ8_0, d_w8k.ptr, kTypeQ8_0, d_w4k.ptr,
                                                d_y8k.ptr, d_y4k.ptr, T, 8192, 4096, K, false);
            });
            std::printf("[Bench Cold-L2 T=2048 W8A8 GDN QKVZ-Cat2   ] sep=%.1f us  cat2_stg128=%.1f us  delta=%.1f us (%.2fx)\n",
                        gdn_sep, gdn_cat, gdn_sep - gdn_cat, gdn_sep / std::max(gdn_cat, 1e-3f));

            // QSA QKV-Cat3 (512 + 512 + 8192 = 9216)
            const float qsa_sep = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                gm.native(d_x2.ptr, kTypeQ8_0, d_wk.ptr, d_yk.ptr, T, 512, K);
                gm.native(d_x2.ptr, kTypeQ8_0, d_wv.ptr, d_yv.ptr, T, 512, K);
                gm.native(d_x2.ptr, kTypeQ8_0, d_w8k.ptr, d_y8k.ptr, T, 8192, K);
            });
            const float qsa_cat = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                (void) gm.native_cat3_split_agx(d_x2.ptr, kTypeQ8_0, d_wk.ptr, kTypeQ8_0, d_wv.ptr, kTypeQ8_0, d_w8k.ptr,
                                                d_yk.ptr, d_yv.ptr, d_y8k.ptr, T, 512, 512, 8192, K);
            });
            std::printf("[Bench Cold-L2 T=2048 W8A8 QSA QKV-Cat3    ] sep=%.1f us  cat3_stg128=%.1f us  delta=%.1f us (%.2fx)\n",
                        qsa_sep, qsa_cat, qsa_sep - qsa_cat, qsa_sep / std::max(qsa_cat, 1e-3f));
        }
    }

    // 7b. K_GRP=32 QSA QKV-Cat3 (512 + 512 + 8192)
    {
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        set_env_flag("STRATA_PF_W8I8_KGRP_CACHE_MIB", "256");
        set_env_flag("STRATA_PF_W8I8_KGRP_RESERVE_MIB", "600");
        set_env_flag("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        set_env_flag("STRATA_SM86_TILE_SPEC", "1");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3", "0");
        set_env_flag("STRATA_PF_QSA_QKV_CAT3_KGRP32", "1");
        gemm_w8i8_kgrp_cache_clear_agx();
        Gemm gm;
        std::string err;
        if (gm.init(st, 17ll << 20, err)) {
            const float sep_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                gm.native(d_x2.ptr, kTypeQ8_0, d_wk.ptr, d_yk.ptr, T, 512, K);
                gm.native(d_x2.ptr, kTypeQ8_0, d_wv.ptr, d_yv.ptr, T, 512, K);
                gm.native(d_x2.ptr, kTypeQ8_0, d_w8k.ptr, d_y8k.ptr, T, 8192, K);
            });
            const float cat_us = bench_cold_l2_median_us(d_flush, flush_u4, d_sink, st, 9, [&] {
                gm.invalidate_x_cache();
                (void) gm.native_cat3_split_agx(d_x2.ptr, kTypeQ8_0, d_wk.ptr, kTypeQ8_0, d_wv.ptr, kTypeQ8_0, d_w8k.ptr,
                                                d_yk.ptr, d_yv.ptr, d_y8k.ptr, T, 512, 512, 8192, K);
            });
            std::printf("[Bench Cold-L2 T=2048 KGRP32 QSA QKV-Cat3  ] sep=%.1f us  cat3=%.1f us  delta=%.1f us (%.2fx)\n",
                        sep_us, cat_us, sep_us - cat_us, sep_us / std::max(cat_us, 1e-3f));
        }
        gemm_w8i8_kgrp_cache_clear_agx();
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
    std::printf("=== agx_fused_w8a8_cat3_gpu_test on GPU%d (%s, sm_%d%d, %d SMs) ===\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    bool all_ok = true;
    all_ok &= test_suite1_universal_fused_w8a8(st);
    all_ok &= test_suite2_small_t_bypass_and_prewarm(st);
    all_ok &= test_suite3_stg128_alignment_and_scalar_fallback(st);
    all_ok &= test_suite4_qsa_cat3_w8a8(st);
    all_ok &= test_suite5_qsa_cat3_kgrp32(st);
    all_ok &= test_suite6_cuda_graph_capture(st);
    if (run_bench && all_ok) {
        run_suite7_cold_l2_bench(st);
    }

    CK(cudaStreamDestroy(st));
    std::printf("=== RESULT: %s ===\n", all_ok ? "ALL SUITES PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
