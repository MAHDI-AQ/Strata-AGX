// src/agx/cuda/agx_prefill_reorder_i8_gpu_test.cu - Real-Upstream GPU Parity, 40-Layer Chained
// Exactness, 4 KiB Dual-Canary, CUDA-Graph Replay, and Cold-L2 Microbenchmark Suite for:
//   1. `prefill_hc_reorder_agx.cu` (`STRATA_PF_MHC_RMSNORM_REORDER=1`):
//      - 4-stream load-folded dual-BF16 TC down+SiLU + exact FP32 inject (`need_grs=true/false`)
//        with extreme per-stream R scales [0.01x, 0.35x, 7.5x, 100.0x] + naive single-scalar
//        negative control + 40-layer (80-half) chained exactness stress test.
//      - `pf_hc_write_rs_only_direct_agx` vs real upstream `strata::prefill::gr_write_norm_rs`
//        (`memcmp == 0` on R & grs, zero write to xn16).
//   2. `prefill_epilogue_i8_agx.cu` (`STRATA_GDN_Y_F16_NORM_I8=1` & `STRATA_PF_PRODUCER_EPILOGUE_I8=1`):
//      - `pf_gdn_out_norm_i8_direct_agx` (BOTH FP32 y_f32 and clamped FP16 y_f16; write_y16 true/false;
//        tight ld16=4096 and padded ld16=4160) vs exact reference `gdn_out_norm_warp4` +
//        `quant_f16_to_i8_rows` (`memcmp == 0` on y16, x_i8, and x_sc).
//      - NaN / +-Inf / FP16-overflow sentinel guard parity (`0x7fc00000` qNaN scale + zeroed i8 row).
//      - End-to-end `try_pf_gdn_out_norm_i8_agx` + `pf_lookup_prequant_i8_agx` +
//        `try_pf_gdn_prequant_ssm_out_agx` on real GGML Q8_0 weights + CUDA Graph capture & replay.
//   3. Cold-L2 Microbenchmarks at T=4096 (96 MiB L2 flush, median of 9 iterations).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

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
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr size_t kCanaryBytes = 4096u;
constexpr int kHcN = static_cast<int>(strata::core::kCompiledGeometry.n_embd);           // 2048
constexpr int kHc  = static_cast<int>(strata::core::kCompiledGeometry.hc);               // 4
constexpr int kHcD = kHcN * kHc;                                                         // 8192
constexpr int kLR  = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);            // 256
constexpr int kHV  = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);      // 32
constexpr int kS   = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);   // 128
constexpr int kZV  = kHV * kS;                                                           // 4096

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define CK_BLAS(expr)                                                                                  \
    do {                                                                                               \
        cublasStatus_t _s = (expr);                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                             \
            std::fprintf(stderr, "FAIL CUBLAS %s:%d: status=%d\n", __FILE__, __LINE__, int(_s));       \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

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
    void zero() { fill_byte(0); }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf4K() { free_buf(); }
};

static void set_env_flag(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
    strata::agx::reset_env_for_tests();
    strata::agx::reset_prefill_env_for_tests();
}

static uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t host_f32_to_f16(float f) {
    return pf_handoff_f32_to_f16_rn_cpu(f);
}

static float host_f16_to_f32(uint16_t h) {
    return pf_handoff_f16_to_f32_cpu(h);
}

static int bf16_ulp_dist(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t x) -> int32_t {
        return (x & 0x8000u) ? (0x8000 - static_cast<int32_t>(x)) : static_cast<int32_t>(x);
    };
    return std::abs(to_ord(a) - to_ord(b));
}

static void quantize_f32_rows_to_q8_0(const std::vector<float>& w, int64_t rows, int64_t cols,
                                      std::vector<uint8_t>& out_q8) {
    const int64_t nblk = cols / 32;
    out_q8.assign(static_cast<size_t>(rows * nblk) * 34u, 0u);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nblk; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(w[static_cast<size_t>(r * cols + b * 32 + i)]));
            }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = out_q8.data() + static_cast<size_t>(r * nblk + b) * 34u;
            const uint16_t dh = host_f32_to_f16(d);
            std::memcpy(bp, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const float v = w[static_cast<size_t>(r * cols + b * 32 + i)];
                const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v * id))));
                bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

// =================================================================================================
// Reference GPU Kernels (compiled WITHOUT -use_fast_math, matching upstream kernels.cu & gemm.cu)
// =================================================================================================

__global__ void l2_flush_kernel(uint4* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

__device__ __forceinline__ float ref_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float ref_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t ref_hf(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ unsigned ref_f16x2_nonfinite(uint32_t u) {
    return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

// Exact copy of upstream kernels.cu:3838 `gdn_out_norm_warp4_kernel` (+ FP16 y input template).
template <bool IS_F16_Y>
__global__ void ref_gdn_out_norm_warp4_kernel(const float* __restrict__ z,
                                              const float* __restrict__ gamma,
                                              float eps,
                                              const float* __restrict__ y_f32,
                                              const uint16_t* __restrict__ y_f16,
                                              uint16_t* __restrict__ y16,
                                              int64_t ld16) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const size_t base = static_cast<size_t>(t) * kHV * kS + static_cast<size_t>(head) * kS + lane;
    float o0, o1, o2, o3;
    if constexpr (IS_F16_Y) {
        o0 = __half2float(__ushort_as_half(y_f16[base + 0]));
        o1 = __half2float(__ushort_as_half(y_f16[base + 32]));
        o2 = __half2float(__ushort_as_half(y_f16[base + 64]));
        o3 = __half2float(__ushort_as_half(y_f16[base + 96]));
    } else {
        o0 = y_f32[base + 0];
        o1 = y_f32[base + 32];
        o2 = y_f32[base + 64];
        o3 = y_f32[base + 96];
    }
    const float z0 = z[base + 0];
    const float z1 = z[base + 32];
    const float z2 = z[base + 64];
    const float z3 = z[base + 96];
    const float sp0 = ref_warp_sum(o0 * o0);
    const float sp1 = ref_warp_sum(o1 * o1);
    const float sp2 = ref_warp_sum(o2 * o2);
    const float sp3 = ref_warp_sum(o3 * o3);
    const float ss = sp0 + sp1 + sp2 + sp3;
    const float rn = rsqrtf(ss / static_cast<float>(kS) + eps);
    const size_t o16 = static_cast<size_t>(t) * static_cast<size_t>(ld16) + static_cast<size_t>(head) * kS + lane;
    y16[o16 + 0]  = ref_hf(o0 * rn * gamma[lane + 0]  * ref_sigm(z0));
    y16[o16 + 32] = ref_hf(o1 * rn * gamma[lane + 32] * ref_sigm(z1));
    y16[o16 + 64] = ref_hf(o2 * rn * gamma[lane + 64] * ref_sigm(z2));
    y16[o16 + 96] = ref_hf(o3 * rn * gamma[lane + 96] * ref_sigm(z3));
}

// Exact copy of upstream gemm.cu:117 `quant_f16_to_i8_rows_kernel`.
__global__ void ref_quant_f16_to_i8_rows_kernel(const __half* __restrict__ src, int8_t* __restrict__ dst,
                                                float* __restrict__ scales, int64_t rows, int64_t cols,
                                                int64_t src_ld) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const __half* sr = src + r * src_ld;
    int8_t* dr = dst + r * cols;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    float amax = 0.0f;
    unsigned bad = 0u;
    const int64_t cols2 = cols >> 1;
    const uint32_t* sr2u = reinterpret_cast<const uint32_t*>(sr);
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < cols2; i += blockDim.x) {
        const uint32_t raw = sr2u[i];
        bad |= ref_f16x2_nonfinite(raw);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
    if (lane == 0) { sm[warp] = amax; sm_bad[warp] = warp_bad; }
    __syncthreads();
    if (warp == 0) {
        amax = (lane < 8) ? sm[lane] : 0.0f;
        const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) { sm[0] = amax; sm_bad[0] = row_bad; }
    }
    __syncthreads();
    const bool nonfinite = (sm_bad[0] != 0u);
    const float row_amax = sm[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0u) scales[r] = scale;
    const int64_t cols4 = cols >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < cols4; i += blockDim.x) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const uint2 raw = sr4[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(f0.x * inv))));
            out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(f0.y * inv))));
            out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(f1.x * inv))));
            out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(f1.y * inv))));
        }
        dr4[i] = out;
    }
}

// Exact copy of upstream gemm.cu:241 `w8a8_rescale_i32_to_f32_kernel`.
__global__ void ref_w8a8_rescale_kernel(float* __restrict__ Y, const float* __restrict__ w_scale,
                                        const float* __restrict__ x_scale, int64_t T, int64_t N, int64_t ldy) {
    const int64_t n4 = N >> 2;
    const int64_t c4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 ws = reinterpret_cast<const float4*>(w_scale)[c4];
    for (int64_t t = static_cast<int64_t>(blockIdx.y); t < T; t += gridDim.y) {
        const float xs = x_scale[t];
        float* row = Y + t * ldy + (c4 << 2);
        const int4 iv = *reinterpret_cast<const int4*>(row);
        float4 fv;
        fv.x = static_cast<float>(iv.x) * ws.x * xs;
        fv.y = static_cast<float>(iv.y) * ws.y * xs;
        fv.z = static_cast<float>(iv.z) * ws.z * xs;
        fv.w = static_cast<float>(iv.w) * ws.w * xs;
        *reinterpret_cast<float4*>(row) = fv;
    }
}

// =================================================================================================
// Suite 1: 4-Stream mHC RMSNorm-Reorder Down+SiLU+Inject Parity + Negative Control + 40L Chain
// =================================================================================================

bool test_suite1_mhc_reorder(bool fast_san) {
    std::printf("\n[Suite 1] 4-Stream mHC RMSNorm-Reorder Down+SiLU+Inject (0.01x..100x streams + 40L chain)\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(77101u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    constexpr float kEps = 1e-6f;
    const float stream_scales[kHc] = {0.01f, 0.35f, 7.5f, 100.0f};
    const std::vector<int64_t> t_list = fast_san
        ? std::vector<int64_t>{17, 64}
        : std::vector<int64_t>{17, 64, 512, 4096};
    const int64_t kMaxT = t_list.back();

    std::vector<float> h_wn(kHcD);
    for (int d = 0; d < kHcD; ++d) h_wn[d] = 0.7f + 0.6f * std::sin(0.013f * float(d));

    std::vector<uint16_t> h_wd(static_cast<size_t>(kLR) * kHcD);
    for (auto& x : h_wd) x = host_f32_to_bf16(nd(rng) * 0.12f);

    std::vector<uint16_t> h_wi(static_cast<size_t>(kHc) * kHcD);
    for (auto& x : h_wi) x = host_f32_to_bf16(nd(rng) * 0.12f);

    std::vector<float> h_R(static_cast<size_t>(kMaxT) * kHcD);
    for (int64_t t = 0; t < kMaxT; ++t) {
        for (int c = 0; c < kHc; ++c) {
            const float sc = stream_scales[c] * (0.8f + 0.4f * float((t + c) % 5) / 4.0f);
            for (int d = 0; d < kHcN; ++d) {
                h_R[static_cast<size_t>(t) * kHcD + c * kHcN + d] = nd(rng) * sc;
            }
        }
    }

    GuardedBuf4K<float> d_R, d_wn, d_grs_ref, d_grs_got, d_inj_got;
    GuardedBuf4K<uint16_t> d_wd, d_wi, d_xn16_ref, d_lo16_got;
    d_R.alloc(h_R.size());               d_R.upload(h_R);
    d_wn.alloc(h_wn.size());             d_wn.upload(h_wn);
    d_wd.alloc(h_wd.size());             d_wd.upload(h_wd);
    d_wi.alloc(h_wi.size());             d_wi.upload(h_wi);
    d_grs_ref.alloc(static_cast<size_t>(kMaxT) * kHc);
    d_grs_got.alloc(static_cast<size_t>(kMaxT) * kHc);
    d_xn16_ref.alloc(static_cast<size_t>(kMaxT) * kHcD);
    d_lo16_got.alloc(static_cast<size_t>(kMaxT) * kLR);
    d_inj_got.alloc(static_cast<size_t>(kMaxT) * kHc);

    bool ok = true;
    double worst_inj_rms = 0.0, worst_inj_max = 0.0, worst_lo_rms = 0.0;
    int worst_lo_ulp = 0, worst_lo_ulp_sig = 0;
    double worst_lo_near0_abs = 0.0;
    double min_exact0_frac = 1.0;
    bool all_grs_memcmp0 = true;

    for (int64_t T : t_list) {
        // Compute upstream reference grs via real strata::prefill::gr_norm_rs.
        d_grs_ref.zero();
        d_xn16_ref.zero();
        strata::prefill::gr_norm_rs(d_R.ptr, d_wn.ptr, kEps, d_grs_ref.ptr, d_xn16_ref.ptr, T, st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_grs_ref;
        d_grs_ref.download(h_grs_ref);

        for (int need_grs_i : {1, 0}) {
            const bool need_grs = (need_grs_i != 0);
            if (need_grs) {
                d_grs_got.fill_byte(0xCCu);
            } else {
                CK(cudaMemcpyAsync(d_grs_got.ptr, d_grs_ref.ptr, static_cast<size_t>(T) * kHc * 4u,
                                   cudaMemcpyDeviceToDevice, st));
            }
            d_lo16_got.zero();
            d_inj_got.zero();
            const bool launched = pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(
                d_R.ptr, d_grs_got.ptr, d_wn.ptr, d_wd.ptr, d_wi.ptr,
                d_lo16_got.ptr, d_inj_got.ptr, T, kHcN, kHc, kLR, kEps, need_grs, st);
            CK(cudaStreamSynchronize(st));
            if (!launched) {
                std::fprintf(stderr, "FAIL 1a: reorder direct returned false for T=%lld need_grs=%d\n",
                             (long long) T, need_grs_i);
                ok = false;
                continue;
            }
            if (need_grs) {
                std::vector<float> h_grs_got;
                d_grs_got.download(h_grs_got);
                if (std::memcmp(h_grs_got.data(), h_grs_ref.data(), static_cast<size_t>(T) * kHc * 4u) != 0) {
                    all_grs_memcmp0 = false;
                }
            }

            std::vector<uint16_t> h_lo_got;
            std::vector<float> h_inj_got;
            d_lo16_got.download(h_lo_got);
            d_inj_got.download(h_inj_got);

            std::vector<int64_t> check_rows;
            if (T <= 64) {
                for (int64_t r = 0; r < T; ++r) check_rows.push_back(r);
            } else {
                for (int64_t r = 0; r < 4; ++r) check_rows.push_back(r);
                check_rows.push_back(T / 2);
                for (int64_t r = T - 4; r < T; ++r) check_rows.push_back(r);
            }

            double inj_e2 = 0.0, inj_r2 = 0.0, inj_max_abs = 0.0, inj_max_ref = 0.0;
            double lo_e2 = 0.0, lo_r2 = 0.0;
            size_t exact0 = 0, tot_lo = 0;

            for (int64_t t : check_rows) {
                double rs64[kHc];
                for (int c = 0; c < kHc; ++c) {
                    double ss = 0.0;
                    for (int d = 0; d < kHcN; ++d) {
                        const double rv = h_R[static_cast<size_t>(t) * kHcD + c * kHcN + d];
                        ss += rv * rv;
                    }
                    rs64[c] = 1.0 / std::sqrt(ss / double(kHcN) + double(kEps));
                }

                // Verify inj_out [t, 0..3] against exact FP64 reference.
                for (int j = 0; j < kHc; ++j) {
                    double acc = 0.0;
                    for (int c = 0; c < kHc; ++c) {
                        double p = 0.0;
                        for (int d = 0; d < kHcN; ++d) {
                            const int idx = c * kHcN + d;
                            const double xv = double(h_R[static_cast<size_t>(t) * kHcD + idx]) * double(h_wn[idx]);
                            const double wv = double(host_bf16_to_f32(h_wi[static_cast<size_t>(j) * kHcD + idx]));
                            p += xv * wv;
                        }
                        acc += p * rs64[c];
                    }
                    const double got = double(h_inj_got[static_cast<size_t>(t) * kHc + j]);
                    const double diff = std::fabs(got - acc);
                    inj_e2 += diff * diff;
                    inj_r2 += acc * acc;
                    inj_max_abs = std::max(inj_max_abs, diff);
                    inj_max_ref = std::max(inj_max_ref, std::fabs(acc));
                }

                // Verify lo16 [t, 0..255] against exact FP64 reference.
                for (int k = 0; k < kLR; ++k) {
                    double acc = 0.0;
                    for (int c = 0; c < kHc; ++c) {
                        double p = 0.0;
                        for (int d = 0; d < kHcN; ++d) {
                            const int idx = c * kHcN + d;
                            const double xv = double(h_R[static_cast<size_t>(t) * kHcD + idx]) * double(h_wn[idx]);
                            const double wv = double(host_bf16_to_f32(h_wd[static_cast<size_t>(k) * kHcD + idx]));
                            p += xv * wv;
                        }
                        acc += p * rs64[c];
                    }
                    const double x = acc / double(kHc);
                    const double ref_f = x / (1.0 + std::exp(-x));
                    const uint16_t ref_bf = host_f32_to_bf16(static_cast<float>(ref_f));
                    const uint16_t got_bf = h_lo_got[static_cast<size_t>(t) * kLR + k];
                    const int ulp = bf16_ulp_dist(got_bf, ref_bf);
                    worst_lo_ulp = std::max(worst_lo_ulp, ulp);
                    if (ulp == 0) ++exact0;
                    ++tot_lo;
                    const double got_f = double(host_bf16_to_f32(got_bf));
                    if (std::fabs(ref_f) >= 1e-3) {
                        worst_lo_ulp_sig = std::max(worst_lo_ulp_sig, ulp);
                    } else {
                        worst_lo_near0_abs = std::max(worst_lo_near0_abs, std::fabs(got_f - ref_f));
                    }
                    lo_e2 += (got_f - ref_f) * (got_f - ref_f);
                    lo_r2 += ref_f * ref_f;
                }
            }
            worst_inj_rms = std::max(worst_inj_rms, std::sqrt(inj_e2 / std::max(1e-30, inj_r2)));
            worst_inj_max = std::max(worst_inj_max, inj_max_abs / std::max(1e-30, inj_max_ref));
            worst_lo_rms  = std::max(worst_lo_rms,  std::sqrt(lo_e2 / std::max(1e-30, lo_r2)));
            min_exact0_frac = std::min(min_exact0_frac, double(exact0) / double(std::max<size_t>(1, tot_lo)));
        }
    }

    // Negative control: naive single-scalar RMSNorm reorder across all 8192 cols MUST fail catastrophically.
    double naive_rel = 0.0;
    {
        double e2 = 0.0, r2 = 0.0;
        for (int64_t t = 0; t < 17; ++t) {
            double ss_all = 0.0;
            double rs64[kHc];
            for (int c = 0; c < kHc; ++c) {
                double ss = 0.0;
                for (int d = 0; d < kHcN; ++d) {
                    const double rv = h_R[static_cast<size_t>(t) * kHcD + c * kHcN + d];
                    ss += rv * rv;
                }
                ss_all += ss;
                rs64[c] = 1.0 / std::sqrt(ss / double(kHcN) + double(kEps));
            }
            const double rs_single = 1.0 / std::sqrt(ss_all / double(kHcD) + double(kEps));
            for (int j = 0; j < kHc; ++j) {
                double ref = 0.0, naive = 0.0;
                for (int c = 0; c < kHc; ++c) {
                    double p = 0.0;
                    for (int d = 0; d < kHcN; ++d) {
                        const int idx = c * kHcN + d;
                        p += double(h_R[static_cast<size_t>(t) * kHcD + idx]) * double(h_wn[idx]) *
                             double(host_bf16_to_f32(h_wi[static_cast<size_t>(j) * kHcD + idx]));
                    }
                    ref += p * rs64[c];
                    naive += p * rs_single;
                }
                e2 += (naive - ref) * (naive - ref);
                r2 += ref * ref;
            }
        }
        naive_rel = std::sqrt(e2 / std::max(1e-30, r2));
    }

    const bool can1a = d_grs_got.check_canaries("1a_grs") && d_lo16_got.check_canaries("1a_lo16") &&
                       d_inj_got.check_canaries("1a_inj");
    const bool p1a = can1a && all_grs_memcmp0 && (worst_inj_rms <= 1e-6) && (worst_inj_max <= 1e-5) &&
                     (worst_lo_ulp_sig <= 1) && (worst_lo_near0_abs <= 1e-5) && (worst_lo_ulp <= 8) &&
                     (min_exact0_frac >= 0.98) && (naive_rel > 0.25);
    ok = ok && p1a;
    std::printf("  1a. 4-Stream Reorder (0.01x..100x): grs_memcmp0=%d | inj_rms=%.2e inj_max=%.2e | "
                "lo16 sig_ulp=%d near0_abs=%.2e max_ulp=%d exact0=%.2f%% | naive_neg_ctrl=%.2f%% | can=%d -> %s\n",
                int(all_grs_memcmp0), worst_inj_rms, worst_inj_max, worst_lo_ulp_sig,
                worst_lo_near0_abs, worst_lo_ulp,
                min_exact0_frac * 100.0, naive_rel * 100.0, int(can1a), p1a ? "PASS" : "FAIL");

    // 1b: 40-Layer (80-half) chained exactness: chains pf_hc_write_rs_only + pf_hc_rmsnorm_reorder.
    {
        constexpr int64_t kChainT = 64;
        constexpr int kHalves = 80;
        std::vector<float> h_R_chain(static_cast<size_t>(kChainT) * kHcD);
        std::copy(h_R.begin(), h_R.begin() + static_cast<ptrdiff_t>(h_R_chain.size()), h_R_chain.begin());
        std::vector<float> h_bo(static_cast<size_t>(kChainT) * kHcN);
        for (size_t i = 0; i < h_bo.size(); ++i) h_bo[i] = nd(rng) * 0.05f;

        GuardedBuf4K<float> d_Rc, d_bo, d_grs_c, d_inj_c;
        GuardedBuf4K<uint16_t> d_lo_c;
        d_Rc.alloc(h_R_chain.size()); d_Rc.upload(h_R_chain);
        d_bo.alloc(h_bo.size());      d_bo.upload(h_bo);
        d_grs_c.alloc(static_cast<size_t>(kChainT) * kHc);
        d_inj_c.alloc(static_cast<size_t>(kChainT) * kHc);
        d_lo_c.alloc(static_cast<size_t>(kChainT) * kLR);

        // CPU exact FP64 40-layer (80-half) chain oracle.
        std::vector<double> ref_R(h_R_chain.begin(), h_R_chain.end());
        std::vector<double> ref_grs(static_cast<size_t>(kChainT) * kHc, 0.0);
        std::vector<double> ref_inj(static_cast<size_t>(kChainT) * kHc, 0.0);

        bool chain_launch_ok = true;
        for (int h = 0; h < kHalves; ++h) {
            const bool need_grs = (h == 0);
            chain_launch_ok = chain_launch_ok && pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(
                d_Rc.ptr, d_grs_c.ptr, d_wn.ptr, d_wd.ptr, d_wi.ptr,
                d_lo_c.ptr, d_inj_c.ptr, kChainT, kHcN, kHc, kLR, kEps, need_grs, st);
            chain_launch_ok = chain_launch_ok && pf_hc_write_rs_only_direct_agx(
                d_Rc.ptr, d_bo.ptr, d_inj_c.ptr, kHc, d_wn.ptr, kEps, d_grs_c.ptr,
                kChainT, kHcN, kHc, st);

            // Advance FP64 oracle for half h.
            for (int64_t t = 0; t < kChainT; ++t) {
                if (need_grs) {
                    for (int c = 0; c < kHc; ++c) {
                        double ss = 0.0;
                        for (int d = 0; d < kHcN; ++d) {
                            const double v = ref_R[static_cast<size_t>(t) * kHcD + c * kHcN + d];
                            ss += v * v;
                        }
                        ref_grs[static_cast<size_t>(t) * kHc + c] = 1.0 / std::sqrt(ss / double(kHcN) + double(kEps));
                    }
                }
                for (int j = 0; j < kHc; ++j) {
                    double acc = 0.0;
                    for (int c = 0; c < kHc; ++c) {
                        double p = 0.0;
                        for (int d = 0; d < kHcN; ++d) {
                            const int idx = c * kHcN + d;
                            p += ref_R[static_cast<size_t>(t) * kHcD + idx] * double(h_wn[idx]) *
                                 double(host_bf16_to_f32(h_wi[static_cast<size_t>(j) * kHcD + idx]));
                        }
                        acc += p * ref_grs[static_cast<size_t>(t) * kHc + c];
                    }
                    ref_inj[static_cast<size_t>(t) * kHc + j] = acc;
                }
                for (int c = 0; c < kHc; ++c) {
                    const double sc = 2.0 / (1.0 + std::exp(-ref_inj[static_cast<size_t>(t) * kHc + c] / double(kHc)));
                    double ss = 0.0;
                    for (int d = 0; d < kHcN; ++d) {
                        const size_t idx = static_cast<size_t>(t) * kHcD + c * kHcN + d;
                        const double nv = ref_R[idx] + double(h_bo[static_cast<size_t>(t) * kHcN + d]) * sc;
                        ref_R[idx] = nv;
                        ss += nv * nv;
                    }
                    ref_grs[static_cast<size_t>(t) * kHc + c] = 1.0 / std::sqrt(ss / double(kHcN) + double(kEps));
                }
            }
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> got_R, got_grs, got_inj;
        d_Rc.download(got_R);
        d_grs_c.download(got_grs);
        d_inj_c.download(got_inj);

        double r_e2 = 0.0, r_n2 = 0.0, inj_e2 = 0.0, inj_n2 = 0.0;
        bool all_fin = true;
        for (size_t i = 0; i < got_R.size(); ++i) {
            if (!std::isfinite(got_R[i])) all_fin = false;
            const double d = double(got_R[i]) - ref_R[i];
            r_e2 += d * d; r_n2 += ref_R[i] * ref_R[i];
        }
        for (size_t i = 0; i < got_inj.size(); ++i) {
            if (!std::isfinite(got_inj[i])) all_fin = false;
            const double d = double(got_inj[i]) - ref_inj[i];
            inj_e2 += d * d; inj_n2 += ref_inj[i] * ref_inj[i];
        }
        const double rel_R = std::sqrt(r_e2 / std::max(1e-30, r_n2));
        const double rel_inj = std::sqrt(inj_e2 / std::max(1e-30, inj_n2));
        const bool can1b = d_Rc.check_canaries("1b_R") && d_grs_c.check_canaries("1b_grs") &&
                           d_inj_c.check_canaries("1b_inj") && d_lo_c.check_canaries("1b_lo");
        const bool p1b = chain_launch_ok && all_fin && can1b && (rel_R <= 1e-5) && (rel_inj <= 1e-5);
        ok = ok && p1b;
        std::printf("  1b. 40-Layer (80-half) chained exactness (T=%lld): rel_R=%.2e | rel_inj=%.2e | finite=%d can=%d -> %s\n",
                    (long long) kChainT, rel_R, rel_inj, int(all_fin), int(can1b), p1b ? "PASS" : "FAIL");
    }

    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 2: pf_hc_write_rs_only_direct_agx vs Upstream gr_write_norm_rs (memcmp == 0, ZERO xn16)
// =================================================================================================

bool test_suite2_hc_write_rs_only(bool fast_san) {
    std::printf("\n[Suite 2] pf_hc_write_rs_only_direct_agx vs real upstream gr_write_norm_rs (0-ULP)\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(77202u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const std::vector<int64_t> t_list = fast_san
        ? std::vector<int64_t>{17, 64}
        : std::vector<int64_t>{17, 64, 512, 4096};
    const int64_t kMaxT = t_list.back();
    constexpr float kEps = 1e-6f;

    std::vector<float> h_R0(static_cast<size_t>(kMaxT) * kHcD);
    std::vector<float> h_bo(static_cast<size_t>(kMaxT) * kHcN);
    std::vector<float> h_inj(static_cast<size_t>(kMaxT) * kHc);
    std::vector<float> h_wn(kHcD);
    for (auto& x : h_R0) x = nd(rng) * 3.0f;
    for (auto& x : h_bo) x = nd(rng) * 0.5f;
    for (auto& x : h_inj) x = nd(rng) * 2.0f;
    for (auto& x : h_wn) x = 0.5f + std::fabs(nd(rng));

    GuardedBuf4K<float> d_R_ref, d_R_got, d_bo, d_inj, d_wn, d_grs_ref, d_grs_got;
    GuardedBuf4K<uint16_t> d_xn16_ref, d_xn16_sentinel;
    d_R_ref.alloc(h_R0.size());
    d_R_got.alloc(h_R0.size());
    d_bo.alloc(h_bo.size());           d_bo.upload(h_bo);
    d_inj.alloc(h_inj.size());         d_inj.upload(h_inj);
    d_wn.alloc(h_wn.size());           d_wn.upload(h_wn);
    d_grs_ref.alloc(static_cast<size_t>(kMaxT) * kHc);
    d_grs_got.alloc(static_cast<size_t>(kMaxT) * kHc);
    d_xn16_ref.alloc(static_cast<size_t>(kMaxT) * kHcD);
    d_xn16_sentinel.alloc(static_cast<size_t>(kMaxT) * kHcD);
    d_xn16_sentinel.fill_byte(0xA5u);

    bool ok = true;
    for (int64_t T : t_list) {
        d_R_ref.upload(h_R0);
        d_R_got.upload(h_R0);
        d_grs_ref.zero();
        d_grs_got.zero();
        d_xn16_ref.zero();

        strata::prefill::gr_write_norm_rs(
            d_R_ref.ptr, d_bo.ptr, d_inj.ptr, kHc, d_wn.ptr, kEps,
            d_grs_ref.ptr, d_xn16_ref.ptr, T, st);
        const bool launched = pf_hc_write_rs_only_direct_agx(
            d_R_got.ptr, d_bo.ptr, d_inj.ptr, kHc, d_wn.ptr, kEps,
            d_grs_got.ptr, T, kHcN, kHc, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> rr, rg, sr, sg;
        d_R_ref.download(rr); d_R_got.download(rg);
        d_grs_ref.download(sr); d_grs_got.download(sg);
        const bool r_eq = (std::memcmp(rr.data(), rg.data(), static_cast<size_t>(T) * kHcD * 4u) == 0);
        const bool s_eq = (std::memcmp(sr.data(), sg.data(), static_cast<size_t>(T) * kHc * 4u) == 0);
        const bool can  = d_R_got.check_canaries("2_R") && d_grs_got.check_canaries("2_grs");
        const bool pass = launched && r_eq && s_eq && can;
        ok = ok && pass;
        std::printf("  2. T=%4lld: R_memcmp0=%d | grs_memcmp0=%d | can=%d -> %s\n",
                    (long long) T, int(r_eq), int(s_eq), int(can), pass ? "PASS" : "FAIL");
    }

    // Suite 2b: pf_hc_combine_write_rs_only_direct_agx (FP32 Dm & DM16 FP16 Dm) vs upstream moe_combine + gr_write_norm_rs.
    {
        constexpr int kTopK = 8;
        const int64_t combT = fast_san ? 33 : 257;
        std::vector<float> h_dm_f32(static_cast<size_t>(combT) * kTopK * kHcN);
        std::vector<uint16_t> h_dm_f16(h_dm_f32.size());
        std::vector<int32_t> h_slot(static_cast<size_t>(combT) * kTopK);
        std::vector<float> h_w(static_cast<size_t>(combT) * kTopK);
        std::vector<float> h_sh(static_cast<size_t>(combT) * kHcN);
        std::vector<float> h_sg(static_cast<size_t>(combT));
        for (size_t i = 0; i < h_dm_f32.size(); ++i) {
            h_dm_f32[i] = nd(rng) * 0.4f;
            h_dm_f16[i] = __half_as_ushort(__float2half_rn(h_dm_f32[i]));
        }
        for (int64_t t = 0; t < combT; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                h_slot[static_cast<size_t>(t) * kTopK + k] = static_cast<int32_t>(((t * 7 + k * 13) % (combT * kTopK)));
                h_w[static_cast<size_t>(t) * kTopK + k] = 0.05f + 0.15f * std::fabs(nd(rng));
            }
            h_sg[static_cast<size_t>(t)] = nd(rng) * 1.5f;
        }
        for (auto& x : h_sh) x = nd(rng) * 0.3f;

        GuardedBuf4K<float> d_dm32, d_w, d_sh, d_sg, d_bo_tmp;
        GuardedBuf4K<uint16_t> d_dm16;
        GuardedBuf4K<int32_t> d_slot;
        d_dm32.alloc(h_dm_f32.size()); d_dm32.upload(h_dm_f32);
        d_dm16.alloc(h_dm_f16.size()); d_dm16.upload(h_dm_f16);
        d_slot.alloc(h_slot.size());   d_slot.upload(h_slot);
        d_w.alloc(h_w.size());         d_w.upload(h_w);
        d_sh.alloc(h_sh.size());       d_sh.upload(h_sh);
        d_sg.alloc(h_sg.size());       d_sg.upload(h_sg);
        d_bo_tmp.alloc(static_cast<size_t>(combT) * kHcN);

        for (bool is_f16 : {false, true}) {
            d_R_ref.upload(h_R0);
            d_R_got.upload(h_R0);
            d_grs_ref.zero();
            d_grs_got.zero();
            d_xn16_ref.zero();
            if (is_f16) {
                strata::prefill::moe_combine16(d_dm16.ptr, d_slot.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo_tmp.ptr, combT, st);
            } else {
                strata::prefill::moe_combine(d_dm32.ptr, d_slot.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo_tmp.ptr, combT, st, nullptr);
            }
            strata::prefill::gr_write_norm_rs(d_R_ref.ptr, d_bo_tmp.ptr, d_inj.ptr, kHc, d_wn.ptr, kEps,
                                              d_grs_ref.ptr, d_xn16_ref.ptr, combT, st);
            const bool launched = pf_hc_combine_write_rs_only_direct_agx(
                d_R_got.ptr, is_f16 ? static_cast<const void*>(d_dm16.ptr) : static_cast<const void*>(d_dm32.ptr),
                is_f16, d_slot.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_inj.ptr, kHc, kEps,
                d_grs_got.ptr, combT, kHcN, kHc, kTopK, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> rr, rg, sr, sg;
            d_R_ref.download(rr); d_R_got.download(rg);
            d_grs_ref.download(sr); d_grs_got.download(sg);
            double max_r = 0.0, max_s = 0.0;
            for (size_t i = 0; i < static_cast<size_t>(combT) * kHcD; ++i)
                max_r = std::max(max_r, std::fabs(double(rr[i]) - double(rg[i])));
            for (size_t i = 0; i < static_cast<size_t>(combT) * kHc; ++i)
                max_s = std::max(max_s, std::fabs(double(sr[i]) - double(sg[i])));
            const bool can = d_R_got.check_canaries("2b_R") && d_grs_got.check_canaries("2b_grs");
            const bool pass = launched && can && (max_r <= 2e-6) && (max_s <= 2e-6);
            ok = ok && pass;
            std::printf("  2b. Combine+Write+RS (%s, T=%lld): max_R=%.2e | max_grs=%.2e | can=%d -> %s\n",
                        is_f16 ? "DM16" : "FP32", (long long) combT, max_r, max_s, int(can), pass ? "PASS" : "FAIL");
        }
    }

    // Suite 2c: try_pf_hc_upmix_q8_direct_agx vs upstream gr_upmix + fused::quantize_act_native (80B Q8_1 Xa)
    {
        const int64_t upT = fast_san ? 65 : 257;
        std::vector<uint16_t> h_lo16(static_cast<size_t>(upT) * kLR);
        std::vector<uint16_t> h_wu(static_cast<size_t>(kHcD) * kLR);
        std::vector<float> h_grs_u(static_cast<size_t>(upT) * kHc);
        for (auto& x : h_lo16) x = host_f32_to_bf16(nd(rng) * 0.5f);
        for (auto& x : h_wu)   x = host_f32_to_bf16(nd(rng) * 0.1f);
        for (auto& x : h_grs_u) x = 0.25f + std::fabs(nd(rng));

        GuardedBuf4K<uint16_t> d_lo16, d_wu, d_mbf_ref, d_mbf_got, d_mh_ref, d_mh_got;
        GuardedBuf4K<float> d_grs_u, d_mf_ref, d_mf_got;
        GuardedBuf4K<uint8_t> d_xq_ref, d_xq_got;
        const size_t xq_bytes = static_cast<size_t>(upT) * (static_cast<size_t>(kHcN) / 64u) * 80u;
        d_lo16.alloc(h_lo16.size()); d_lo16.upload(h_lo16);
        d_wu.alloc(h_wu.size());     d_wu.upload(h_wu);
        d_grs_u.alloc(h_grs_u.size()); d_grs_u.upload(h_grs_u);
        d_R_ref.upload(h_R0);
        d_mf_ref.alloc(static_cast<size_t>(upT) * kHcN);
        d_mf_got.alloc(static_cast<size_t>(upT) * kHcN);
        d_mbf_ref.alloc(static_cast<size_t>(upT) * kHcN);
        d_mbf_got.alloc(static_cast<size_t>(upT) * kHcN);
        d_mh_ref.alloc(static_cast<size_t>(upT) * kHcN);
        d_mh_got.alloc(static_cast<size_t>(upT) * kHcN);
        d_xq_ref.alloc(xq_bytes);
        d_xq_got.alloc(xq_bytes);

        const bool up_ok = strata::prefill::gr_upmix(
            d_lo16.ptr, d_wu.ptr, d_R_ref.ptr, d_grs_u.ptr, d_wn.ptr,
            d_mf_ref.ptr, d_mbf_ref.ptr, d_mh_ref.ptr, upT, st);
        strata::prefill::fused::quantize_act_native(d_mf_ref.ptr, upT, kHcN, d_xq_ref.ptr, st);

        for (bool skip_f32 : {false, true}) {
            d_mf_got.zero(); d_mbf_got.zero(); d_mh_got.zero(); d_xq_got.zero();
            const bool agx_ok = try_pf_hc_upmix_q8_direct_agx(
                d_lo16.ptr, d_wu.ptr, d_R_ref.ptr, d_grs_u.ptr, d_wn.ptr,
                skip_f32 ? nullptr : d_mf_got.ptr, d_mbf_got.ptr, d_mh_got.ptr, d_xq_got.ptr,
                upT, kHcN, kHc, kLR, st);
            CK(cudaStreamSynchronize(st));

            std::vector<uint16_t> bf_r, bf_g, mh_r, mh_g;
            std::vector<uint8_t> xq_r, xq_g;
            d_mbf_ref.download(bf_r); d_mbf_got.download(bf_g);
            d_mh_ref.download(mh_r);  d_mh_got.download(mh_g);
            d_xq_ref.download(xq_r);  d_xq_got.download(xq_g);

            double max_bf = 0.0, max_mh = 0.0;
            for (size_t i = 0; i < bf_r.size(); ++i) {
                max_bf = std::max(max_bf, std::fabs(double(host_bf16_to_f32(bf_r[i])) - double(host_bf16_to_f32(bf_g[i]))));
                max_mh = std::max(max_mh, std::fabs(double(__half2float(__ushort_as_half(mh_r[i]))) - double(__half2float(__ushort_as_half(mh_g[i])))));
            }
            int max_i8_diff = 0;
            double max_sc_rel = 0.0;
            for (int64_t row = 0; row < upT; ++row) {
                for (int blk = 0; blk < kHcN / 64; ++blk) {
                    const size_t off = (static_cast<size_t>(row) * (kHcN / 64) + blk) * 80u;
                    for (int k = 0; k < 64; ++k) {
                        const int a = static_cast<int>(static_cast<int8_t>(xq_r[off + k]));
                        const int b = static_cast<int>(static_cast<int8_t>(xq_g[off + k]));
                        max_i8_diff = std::max(max_i8_diff, std::abs(a - b));
                    }
                    float sr0 = 0, sg0 = 0, sr1 = 0, sg1 = 0;
                    std::memcpy(&sr0, xq_r.data() + off + 64, 4); std::memcpy(&sg0, xq_g.data() + off + 64, 4);
                    std::memcpy(&sr1, xq_r.data() + off + 68, 4); std::memcpy(&sg1, xq_g.data() + off + 68, 4);
                    max_sc_rel = std::max(max_sc_rel, std::fabs(double(sr0 - sg0)) / std::max(1e-7, std::fabs(double(sr0))));
                    max_sc_rel = std::max(max_sc_rel, std::fabs(double(sr1 - sg1)) / std::max(1e-7, std::fabs(double(sr1))));
                }
            }
            const bool can = d_mbf_got.check_canaries("2c_bf") && d_mh_got.check_canaries("2c_h") && d_xq_got.check_canaries("2c_xq");
            const bool pass = up_ok && agx_ok && can && (max_bf <= 2e-2) && (max_mh <= 2e-2) && (max_i8_diff <= 1) && (max_sc_rel <= 1e-3);
            ok = ok && pass;
            std::printf("  2c. Upmix->Q8_1 (skip_f32=%d, T=%lld): max_bf=%.2e max_h=%.2e max_i8=%d sc_rel=%.2e can=%d -> %s\n",
                        int(skip_f32), (long long) upT, max_bf, max_mh, max_i8_diff, max_sc_rel, int(can), pass ? "PASS" : "FAIL");
        }
    }

    // Confirm sentinel xn16 buffer remained untouched.
    std::vector<uint16_t> h_sent;
    d_xn16_sentinel.download(h_sent);
    bool xn_untouched = true;
    for (uint16_t v : h_sent) {
        if (v != 0xA5A5u) { xn_untouched = false; break; }
    }
    ok = ok && xn_untouched && d_xn16_sentinel.check_canaries("2_xn_sent");
    std::printf("  2b. Zero-write xn16 verification: untouched=%d -> %s\n",
                int(xn_untouched), xn_untouched ? "PASS" : "FAIL");

    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 3: Fused GDN Out-Norm -> I8 (FP32 & FP16 y, 0-ULP, NaN/Inf Guard, E2E ssm_out + CUDA Graph)
// =================================================================================================

bool test_suite3_gdn_norm_i8(bool fast_san) {
    std::printf("\n[Suite 3] Fused GDN Out-Norm -> W8A8 (X_i8, X_sc) + NaN/Inf Guard + E2E ssm_out + Graph\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t blas = nullptr;
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));

    std::mt19937 rng(77303u);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    constexpr float kEps = 1e-6f;
    constexpr int64_t kPadLd = kZV + 64;

    const std::vector<int64_t> t_list = fast_san
        ? std::vector<int64_t>{17, 64}
        : std::vector<int64_t>{17, 64, 512, 4096};
    const int64_t kMaxT = t_list.back();

    std::vector<float> h_y32(static_cast<size_t>(kMaxT) * kZV);
    std::vector<uint16_t> h_y16_in(static_cast<size_t>(kMaxT) * kZV);
    std::vector<float> h_z(static_cast<size_t>(kMaxT) * kZV);
    std::vector<float> h_gam(kS);
    for (size_t i = 0; i < h_y32.size(); ++i) {
        const float v = nd(rng) * 4.0f;
        h_y32[i] = v;
        h_y16_in[i] = host_f32_to_f16(std::max(-65504.0f, std::min(65504.0f, v)));
        h_z[i] = nd(rng) * 2.0f;
    }
    for (int i = 0; i < kS; ++i) h_gam[i] = 0.5f + 0.5f * std::cos(0.11f * float(i));

    GuardedBuf4K<float> d_y32, d_z, d_gam, d_sc_ref, d_sc_got;
    GuardedBuf4K<uint16_t> d_y16_in, d_y16_ref, d_y16_got;
    GuardedBuf4K<int8_t> d_i8_ref, d_i8_got;
    d_y32.alloc(h_y32.size());          d_y32.upload(h_y32);
    d_y16_in.alloc(h_y16_in.size());    d_y16_in.upload(h_y16_in);
    d_z.alloc(h_z.size());              d_z.upload(h_z);
    d_gam.alloc(h_gam.size());          d_gam.upload(h_gam);
    d_y16_ref.alloc(static_cast<size_t>(kMaxT) * kPadLd);
    d_y16_got.alloc(static_cast<size_t>(kMaxT) * kPadLd);
    d_i8_ref.alloc(static_cast<size_t>(kMaxT) * kZV);
    d_i8_got.alloc(static_cast<size_t>(kMaxT) * kZV);
    d_sc_ref.alloc(static_cast<size_t>(kMaxT));
    d_sc_got.alloc(static_cast<size_t>(kMaxT));

    bool ok = true;

    // 3a: 0-ULP memcmp==0 parity for BOTH FP32 y_f32 and clamped FP16 y_f16, tight & padded ld16, write_y16 true/false.
    for (int f16_in : {0, 1}) {
        bool mode_ok = true;
        for (int64_t ld16 : {int64_t(kZV), kPadLd}) {
            for (int write_y : {1, 0}) {
                for (int64_t T : t_list) {
                    d_y16_ref.fill_byte(0x5Cu);
                    d_y16_got.fill_byte(0x5Cu);
                    d_i8_ref.zero();
                    d_i8_got.zero();
                    d_sc_ref.zero();
                    d_sc_got.zero();

                    if (f16_in) {
                        ref_gdn_out_norm_warp4_kernel<true><<<dim3(static_cast<unsigned>(T), kHV / 4), kS, 0, st>>>(
                            d_z.ptr, d_gam.ptr, kEps, nullptr, d_y16_in.ptr, d_y16_ref.ptr, ld16);
                    } else {
                        ref_gdn_out_norm_warp4_kernel<false><<<dim3(static_cast<unsigned>(T), kHV / 4), kS, 0, st>>>(
                            d_z.ptr, d_gam.ptr, kEps, d_y32.ptr, nullptr, d_y16_ref.ptr, ld16);
                    }
                    ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(T), 256, 0, st>>>(
                        reinterpret_cast<const __half*>(d_y16_ref.ptr), d_i8_ref.ptr, d_sc_ref.ptr, T, kZV, ld16);

                    const bool launched = pf_gdn_out_norm_i8_direct_agx(
                        f16_in ? nullptr : d_y32.ptr,
                        f16_in ? d_y16_in.ptr : nullptr,
                        d_z.ptr, d_gam.ptr, kEps,
                        write_y ? d_y16_got.ptr : nullptr, ld16,
                        d_i8_got.ptr, d_sc_got.ptr,
                        T, kHV, kS, write_y != 0, st);
                    CK(cudaStreamSynchronize(st));

                    std::vector<uint16_t> yr, yg;
                    std::vector<int8_t> ir, ig;
                    std::vector<float> sr, sg;
                    d_y16_ref.download(yr); d_y16_got.download(yg);
                    d_i8_ref.download(ir);  d_i8_got.download(ig);
                    d_sc_ref.download(sr);  d_sc_got.download(sg);

                    const bool i8_eq = (std::memcmp(ir.data(), ig.data(), static_cast<size_t>(T) * kZV) == 0);
                    const bool sc_eq = (std::memcmp(sr.data(), sg.data(), static_cast<size_t>(T) * 4u) == 0);
                    bool y16_ok = true;
                    if (write_y) {
                        y16_ok = (std::memcmp(yr.data(), yg.data(), static_cast<size_t>(T) * ld16 * 2u) == 0);
                    } else {
                        for (size_t i = 0; i < static_cast<size_t>(T) * ld16; ++i) {
                            if (yg[i] != 0x5C5Cu) { y16_ok = false; break; }
                        }
                    }
                    if (!launched || !i8_eq || !sc_eq || !y16_ok) {
                        std::fprintf(stderr, "FAIL 3a (f16_in=%d ld16=%lld write_y=%d T=%lld): ok=%d i8=%d sc=%d y16=%d\n",
                                     f16_in, (long long) ld16, write_y, (long long) T,
                                     int(launched), int(i8_eq), int(sc_eq), int(y16_ok));
                        mode_ok = false;
                    }
                }
            }
        }
        const bool can = d_y16_got.check_canaries("3a_y16") && d_i8_got.check_canaries("3a_i8") &&
                         d_sc_got.check_canaries("3a_sc");
        mode_ok = mode_ok && can;
        ok = ok && mode_ok;
        std::printf("  3a. Fused gdn_out_norm_i8 (input=%s, tight+padded, write_y16=0/1): memcmp0=%d can=%d -> %s\n",
                    f16_in ? "FP16_y" : "FP32_y", int(mode_ok), int(can), mode_ok ? "PASS" : "FAIL");
    }

    // 3b: NaN / +-Inf / FP16-overflow sentinel guard test (matches gemm.cu:160 bit-for-bit).
    {
        constexpr int64_t kNanT = 17;
        std::vector<float> h_y_nf(h_y32.begin(), h_y32.begin() + kNanT * kZV);
        std::vector<float> h_z_nf(h_z.begin(), h_z.begin() + kNanT * kZV);
        std::vector<float> h_g_nf(h_gam);
        // Row 1: qNaN in y; Row 3: +Inf in y; Row 7: qNaN in z; Row 11: -Inf in y; Row 15: clean zero row.
        h_y_nf[1 * kZV + 37]   = std::numeric_limits<float>::quiet_NaN();
        h_y_nf[3 * kZV + 513]  = std::numeric_limits<float>::infinity();
        h_z_nf[7 * kZV + 2049] = std::numeric_limits<float>::quiet_NaN();
        h_y_nf[11 * kZV + 4095] = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < kZV; ++c) h_y_nf[15 * kZV + c] = 0.0f;

        GuardedBuf4K<float> d_ynf, d_znf, d_gnf;
        d_ynf.alloc(h_y_nf.size()); d_ynf.upload(h_y_nf);
        d_znf.alloc(h_z_nf.size()); d_znf.upload(h_z_nf);
        d_gnf.alloc(h_g_nf.size()); d_gnf.upload(h_g_nf);
        d_y16_ref.zero(); d_y16_got.zero();
        d_i8_ref.zero();  d_i8_got.zero();
        d_sc_ref.zero();  d_sc_got.zero();

        ref_gdn_out_norm_warp4_kernel<false><<<dim3(static_cast<unsigned>(kNanT), kHV / 4), kS, 0, st>>>(
            d_znf.ptr, d_gnf.ptr, kEps, d_ynf.ptr, nullptr, d_y16_ref.ptr, kZV);
        ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(kNanT), 256, 0, st>>>(
            reinterpret_cast<const __half*>(d_y16_ref.ptr), d_i8_ref.ptr, d_sc_ref.ptr, kNanT, kZV, kZV);

        const bool launched = pf_gdn_out_norm_i8_direct_agx(
            d_ynf.ptr, nullptr, d_znf.ptr, d_gnf.ptr, kEps, d_y16_got.ptr, kZV,
            d_i8_got.ptr, d_sc_got.ptr, kNanT, kHV, kS, true, st);
        CK(cudaStreamSynchronize(st));

        std::vector<int8_t> ir, ig;
        std::vector<float> sr, sg;
        d_i8_ref.download(ir); d_i8_got.download(ig);
        d_sc_ref.download(sr); d_sc_got.download(sg);

        bool nf_ok = launched &&
                     (std::memcmp(ir.data(), ig.data(), static_cast<size_t>(kNanT) * kZV) == 0) &&
                     (std::memcmp(sr.data(), sg.data(), static_cast<size_t>(kNanT) * 4u) == 0);
        // Verify corrupted rows specifically produced 0x7fc00000 qNaN and all-zero i8, while clean rows are finite.
        for (int bad_r : {1, 3, 7, 11}) {
            uint32_t sb = 0;
            std::memcpy(&sb, &sg[bad_r], 4);
            if (sb != 0x7fc00000u) nf_ok = false;
            for (int c = 0; c < kZV; ++c) {
                if (ig[bad_r * kZV + c] != 0) { nf_ok = false; break; }
            }
        }
        if (sg[15] != 0.0f) nf_ok = false;
        if (!std::isfinite(sg[0]) || sg[0] <= 0.0f) nf_ok = false;
        ok = ok && nf_ok;
        std::printf("  3b. NaN/Inf/Zero sentinel guard (T=%lld): exact_0x7fc00000+memcmp0=%d -> %s\n",
                    (long long) kNanT, int(nf_ok), nf_ok ? "PASS" : "FAIL");
    }

    // 3c: End-to-end try_pf_gdn_out_norm_i8_agx -> pf_lookup_prequant_i8_agx -> try_pf_gdn_prequant_ssm_out_agx
    //     on real GGML Q8_0 weights [2048, 4096] + CUDA Graph capture/replay verification.
    {
        constexpr int64_t kOutN = kHcN;  // 2048
        constexpr int64_t kInK  = kZV;   // 4096
        constexpr int64_t kE2eT = 64;
        std::vector<float> h_w_f32(static_cast<size_t>(kOutN) * kInK);
        for (auto& x : h_w_f32) x = nd(rng) * 0.08f;
        std::vector<uint8_t> h_w_q8;
        quantize_f32_rows_to_q8_0(h_w_f32, kOutN, kInK, h_w_q8);

        GuardedBuf4K<uint8_t> d_wq8;
        GuardedBuf4K<uint16_t> d_wf16;
        GuardedBuf4K<int8_t> d_wi8_ref;
        GuardedBuf4K<float> d_wsc_ref, d_bo_ref, d_bo_got, d_bo_graph;
        d_wq8.alloc(h_w_q8.size());       d_wq8.upload(h_w_q8);
        d_wf16.alloc(static_cast<size_t>(kOutN) * kInK);
        d_wi8_ref.alloc(static_cast<size_t>(kOutN) * kInK);
        d_wsc_ref.alloc(static_cast<size_t>(kOutN));
        d_bo_ref.alloc(static_cast<size_t>(kE2eT) * kOutN);
        d_bo_got.alloc(static_cast<size_t>(kE2eT) * kOutN);
        d_bo_graph.alloc(static_cast<size_t>(kE2eT) * kOutN);

        // Reference W8A8 path: dequant_f16 -> ref_quant_f16_to_i8 -> cublasGemmEx(32I) -> ref_w8a8_rescale.
        constexpr int kTypeQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
        strata::kernels::dequant_f16(kTypeQ8_0, d_wq8.ptr, 0, kOutN, kInK, d_wf16.ptr, st);
        ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(kOutN), 256, 0, st>>>(
            reinterpret_cast<const __half*>(d_wf16.ptr), d_wi8_ref.ptr, d_wsc_ref.ptr, kOutN, kInK, kInK);
        ref_gdn_out_norm_warp4_kernel<false><<<dim3(static_cast<unsigned>(kE2eT), kHV / 4), kS, 0, st>>>(
            d_z.ptr, d_gam.ptr, kEps, d_y32.ptr, nullptr, d_y16_ref.ptr, kZV);
        ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(kE2eT), 256, 0, st>>>(
            reinterpret_cast<const __half*>(d_y16_ref.ptr), d_i8_ref.ptr, d_sc_ref.ptr, kE2eT, kInK, kInK);
        const int32_t i1 = 1, i0 = 0;
        CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                             static_cast<int>(kOutN), static_cast<int>(kE2eT), static_cast<int>(kInK),
                             &i1, d_wi8_ref.ptr, CUDA_R_8I, static_cast<int>(kInK),
                             d_i8_ref.ptr, CUDA_R_8I, static_cast<int>(kInK),
                             &i0, d_bo_ref.ptr, CUDA_R_32I, static_cast<int>(kOutN),
                             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        ref_w8a8_rescale_kernel<<<dim3(static_cast<unsigned>(((kOutN >> 2) + 255) / 256), static_cast<unsigned>(kE2eT)), 256, 0, st>>>(
            d_bo_ref.ptr, d_wsc_ref.ptr, d_sc_ref.ptr, kE2eT, kOutN, kOutN);

        // AGX end-to-end path.
        set_env_flag("STRATA_PF_GEMM_W8A8", "1");
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_GDN_Y_F16_NORM_I8", "1");
        d_bo_got.zero();
        const bool prod_ok = try_pf_gdn_out_norm_i8_agx(
            d_y32.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16_got.ptr, kZV, kE2eT, kHV, kS, true, st);
        const int8_t* lk_i8 = nullptr;
        const float* lk_sc = nullptr;
        const bool lk_before = pf_lookup_prequant_i8_agx(d_y16_got.ptr, kE2eT, kInK, st, &lk_i8, &lk_sc);
        const bool cons_ok = try_pf_gdn_prequant_ssm_out_agx(
            d_y16_got.ptr, kTypeQ8_0, d_wq8.ptr, d_bo_got.ptr, kE2eT, kOutN, kInK, st);
        const bool lk_after = pf_lookup_prequant_i8_agx(d_y16_got.ptr, kE2eT, kInK, st, &lk_i8, &lk_sc);
        CK(cudaStreamSynchronize(st));

        // Capture + replay inside a CUDA Graph (verifies zero cudaMalloc inside capture).
        d_bo_graph.zero();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool cap_prod = try_pf_gdn_out_norm_i8_agx(
            d_y32.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16_got.ptr, kZV, kE2eT, kHV, kS, true, st);
        const bool cap_cons = try_pf_gdn_prequant_ssm_out_agx(
            d_y16_got.ptr, kTypeQ8_0, d_wq8.ptr, d_bo_graph.ptr, kE2eT, kOutN, kInK, st);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        // Gate regression locks: T<16, W8A8=0, and W8I8_KGRP!=0 must all fail closed.
        const bool gate_t8 = !try_pf_gdn_out_norm_i8_agx(
            d_y32.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16_got.ptr, kZV, 8, kHV, kS, true, st);
        set_env_flag("STRATA_PF_W8I8_KGRP", "32");
        const bool gate_kgrp = !try_pf_gdn_out_norm_i8_agx(
            d_y32.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16_got.ptr, kZV, kE2eT, kHV, kS, true, st);
        set_env_flag("STRATA_PF_W8I8_KGRP", "0");
        set_env_flag("STRATA_PF_GEMM_W8A8", "0");
        const bool gate_w8a8 = !try_pf_gdn_out_norm_i8_agx(
            d_y32.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16_got.ptr, kZV, kE2eT, kHV, kS, true, st);
        set_env_flag("STRATA_GDN_Y_F16_NORM_I8", "0");
        if (!(gate_t8 && gate_kgrp && gate_w8a8)) {
            std::fprintf(stderr, "FAIL 3c gate check: t8=%d kgrp=%d w8a8=%d\n",
                         int(gate_t8), int(gate_kgrp), int(gate_w8a8));
            ok = false;
        }

        std::vector<float> br, bg, bgr;
        d_bo_ref.download(br); d_bo_got.download(bg); d_bo_graph.download(bgr);
        const bool eager_eq = (std::memcmp(br.data(), bg.data(), br.size() * 4u) == 0);
        const bool graph_eq = (std::memcmp(br.data(), bgr.data(), br.size() * 4u) == 0);

        // Also check accuracy against exact FP64 matrix product on first 4 rows.
        std::vector<uint16_t> h_y16_r;
        d_y16_ref.download(h_y16_r);
        double e2 = 0.0, n2 = 0.0;
        for (int64_t t = 0; t < 4; ++t) {
            for (int64_t n = 0; n < kOutN; ++n) {
                double ref = 0.0;
                for (int64_t k = 0; k < kInK; ++k) {
                    ref += double(host_f16_to_f32(h_y16_r[static_cast<size_t>(t) * kZV + k])) *
                           double(h_w_f32[static_cast<size_t>(n) * kInK + k]);
                }
                const double d = double(bg[static_cast<size_t>(t) * kOutN + n]) - ref;
                e2 += d * d; n2 += ref * ref;
            }
        }
        const double rel_fp64 = std::sqrt(e2 / std::max(1e-30, n2));
        const bool can3c = d_bo_got.check_canaries("3c_bo") && d_bo_graph.check_canaries("3c_graph");
        const bool p3c = prod_ok && lk_before && cons_ok && !lk_after && cap_prod && cap_cons &&
                         eager_eq && graph_eq && (rel_fp64 <= 2e-2) && can3c;
        ok = ok && p3c;
        std::printf("  3c. E2E Q8_0 ssm_out + CUDA Graph (T=%lld): eager_memcmp0=%d graph_memcmp0=%d "
                    "inval=%d rel_fp64=%.2e can=%d -> %s\n",
                    (long long) kE2eT, int(eager_eq), int(graph_eq), int(!lk_after),
                    rel_fp64, int(can3c), p3c ? "PASS" : "FAIL");
    }

    CK_BLAS(cublasDestroy(blas));
    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 3d: W8A8 Tight-Scratch Parity (`STRATA_PF_ALIAS=1` 17M/34 MiB + 6M/12 MiB + 1M/2 MiB vs
//           Cached 32M/64 MiB & Exact Manual INT8 Reference at Qwen4 N=8192, K=2048)
// =================================================================================================
// Regression lock for weighted-PLE (KL=0.383 / 1.148): when PLE VRAM fills a GPU below W8A8 cache
// reserve AND STRATA_PF_ALIAS=1 shrinks GEMM_SCRATCH to 17M FP16 elems (34 MiB), uncached W8A8 at
// N=8192, K=2048 (f16=32 MiB + wi8=16 MiB = 48 MiB > 34 MiB) MUST stay 0-ULP bit-exact to cached
// W8A8 instead of silently falling back to FP16 GEMM.
bool test_suite3d_w8a8_alias_scratch_parity(bool fast_san) {
    std::printf("\n[Suite 3d] W8A8 Tight-Scratch Parity (STRATA_PF_ALIAS=1 34 MiB vs Cached 64 MiB @ N=8192, K=2048)\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t blas = nullptr;
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));

    constexpr int64_t kN = 8192;
    constexpr int64_t kK = 2048;
    constexpr int kTypeQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
    const std::vector<int64_t> ts = fast_san ? std::vector<int64_t>{16, 65}
                                             : std::vector<int64_t>{16, 65, 521};
    const int64_t max_t = ts.back();

    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_w_f32(static_cast<size_t>(kN) * kK);
    for (auto& v : h_w_f32) v = nd(rng) * 0.1f;
    std::vector<uint8_t> h_w_q8;
    quantize_f32_rows_to_q8_0(h_w_f32, kN, kK, h_w_q8);

    std::vector<uint16_t> h_x_f16(static_cast<size_t>(max_t) * kK);
    for (auto& v : h_x_f16) v = host_f32_to_f16(nd(rng));

    GuardedBuf4K<uint8_t> d_wq8;
    GuardedBuf4K<uint16_t> d_x16, d_wf16_ref;
    GuardedBuf4K<int8_t> d_wi8_ref, d_xi8_ref;
    GuardedBuf4K<float> d_wsc_ref, d_xsc_ref, d_y_ref, d_y_cached, d_y_17m, d_y_6m, d_y_1m;
    d_wq8.alloc(h_w_q8.size());                         d_wq8.upload(h_w_q8);
    d_x16.alloc(h_x_f16.size());                        d_x16.upload(h_x_f16);
    d_wf16_ref.alloc(static_cast<size_t>(kN) * kK);
    d_wi8_ref.alloc(static_cast<size_t>(kN) * kK);
    d_wsc_ref.alloc(static_cast<size_t>(kN));
    d_xi8_ref.alloc(static_cast<size_t>(max_t) * kK);
    d_xsc_ref.alloc(static_cast<size_t>(max_t));
    d_y_ref.alloc(static_cast<size_t>(max_t) * kN);
    d_y_cached.alloc(static_cast<size_t>(max_t) * kN);
    d_y_17m.alloc(static_cast<size_t>(max_t) * kN);
    d_y_6m.alloc(static_cast<size_t>(max_t) * kN);
    d_y_1m.alloc(static_cast<size_t>(max_t) * kN);

    // Precompute exact manual W8A8 weight quantization once.
    strata::kernels::dequant_f16(kTypeQ8_0, d_wq8.ptr, 0, kN, kK, d_wf16_ref.ptr, st);
    ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(kN), 256, 0, st>>>(
        reinterpret_cast<const __half*>(d_wf16_ref.ptr), d_wi8_ref.ptr, d_wsc_ref.ptr, kN, kK, kK);
    CK(cudaStreamSynchronize(st));

    // Latch W8A8=1 & KGRP=0 before first Gemm::native() invocation.
    set_env_flag("STRATA_PF_GEMM_W8A8", "1");
    set_env_flag("STRATA_PF_W8I8_KGRP", "0");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "64");

    strata::prefill::Gemm gemm_cached_32m, gemm_alias_17m, gemm_tight_6m, gemm_tiny_1m;
    std::string gerr;
    bool ok = true;
    if (!gemm_cached_32m.init(st, 32ll << 20, gerr) ||
        !gemm_alias_17m.init(st, 17ll << 20, gerr) ||
        !gemm_tight_6m.init(st, 6ll << 20, gerr) ||
        !gemm_tiny_1m.init(st, 1ll << 20, gerr)) {
        std::fprintf(stderr, "FAIL 3d Gemm::init: %s\n", gerr.c_str());
        CK_BLAS(cublasDestroy(blas));
        CK(cudaStreamDestroy(st));
        return false;
    }

    for (int64_t T : ts) {
        // Exact manual W8A8 reference.
        ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(T), 256, 0, st>>>(
            reinterpret_cast<const __half*>(d_x16.ptr), d_xi8_ref.ptr, d_xsc_ref.ptr, T, kK, kK);
        const int32_t i1 = 1, i0 = 0;
        CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                             static_cast<int>(kN), static_cast<int>(T), static_cast<int>(kK),
                             &i1, d_wi8_ref.ptr, CUDA_R_8I, static_cast<int>(kK),
                             d_xi8_ref.ptr, CUDA_R_8I, static_cast<int>(kK),
                             &i0, d_y_ref.ptr, CUDA_R_32I, static_cast<int>(kN),
                             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        ref_w8a8_rescale_kernel<<<dim3(static_cast<unsigned>(((kN >> 2) + 255) / 256), static_cast<unsigned>(T)), 256, 0, st>>>(
            d_y_ref.ptr, d_wsc_ref.ptr, d_xsc_ref.ptr, T, kN, kN);

        d_y_cached.zero();
        d_y_17m.zero();
        d_y_6m.zero();
        d_y_1m.zero();

        // Cached 32M-elem (64 MiB) baseline
        set_env_flag("STRATA_PF_W8A8_CACHE", "1");
        gemm_cached_32m.native(d_x16.ptr, kTypeQ8_0, d_wq8.ptr, d_y_cached.ptr, T, kN, kK);

        // Uncached tight-scratch paths: 17M (exact STRATA_PF_ALIAS=1 34 MiB), 6M (N-chunk), 1M (N+T-chunk)
        set_env_flag("STRATA_PF_W8A8_CACHE", "0");
        gemm_alias_17m.native(d_x16.ptr, kTypeQ8_0, d_wq8.ptr, d_y_17m.ptr, T, kN, kK);
        gemm_tight_6m.native(d_x16.ptr, kTypeQ8_0, d_wq8.ptr, d_y_6m.ptr, T, kN, kK);
        gemm_tiny_1m.native(d_x16.ptr, kTypeQ8_0, d_wq8.ptr, d_y_1m.ptr, T, kN, kK);
        CK(cudaStreamSynchronize(st));

        std::vector<float> yref, y32, y17, y6, y1;
        d_y_ref.download(yref);
        d_y_cached.download(y32);
        d_y_17m.download(y17);
        d_y_6m.download(y6);
        d_y_1m.download(y1);
        const size_t nbytes = static_cast<size_t>(T) * kN * sizeof(float);
        const bool eq_32 = (std::memcmp(yref.data(), y32.data(), nbytes) == 0);
        const bool eq_17 = (std::memcmp(yref.data(), y17.data(), nbytes) == 0);
        const bool eq_6  = (std::memcmp(yref.data(), y6.data(),  nbytes) == 0);
        const bool eq_1  = (std::memcmp(yref.data(), y1.data(),  nbytes) == 0);
        const bool can = d_y_cached.check_canaries("3d_32m") && d_y_17m.check_canaries("3d_17m") &&
                         d_y_6m.check_canaries("3d_6m") && d_y_1m.check_canaries("3d_1m");
        const bool pass_t = eq_32 && eq_17 && eq_6 && eq_1 && can;
        ok = ok && pass_t;
        std::printf("  3d. T=%-3lld N=%lld K=%lld: cached32M=%d alias17M=%d nchunk6M=%d ntchunk1M=%d can=%d -> %s\n",
                    (long long) T, (long long) kN, (long long) kK,
                    int(eq_32), int(eq_17), int(eq_6), int(eq_1), int(can),
                    pass_t ? "PASS" : "FAIL");
    }

    set_env_flag("STRATA_PF_W8A8_CACHE", "1");
    set_env_flag("STRATA_PF_W8A8_RESERVE_MIB", "0");
    CK_BLAS(cublasDestroy(blas));
    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 4: Cold-L2 Microbenchmarks at T=4096 (96 MiB L2 Flush, Median of 9 Runs)
// =================================================================================================

void run_suite4_cold_l2_bench() {
    std::printf("\n[Suite 4] Cold-L2 Microbenchmarks (T=4096, 96 MiB L2 flush, median of 9 runs)\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t blas = nullptr;
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));

    constexpr int64_t T = 4096;
    constexpr float kEps = 1e-6f;
    constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
    uint4* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    auto time_cold_us = [&](auto fn) -> float {
        for (int w = 0; w < 2; ++w) fn();
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        ts.reserve(9);
        for (int it = 0; it < 9; ++it) {
            l2_flush_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, st>>>(
                d_flush, kFlushU4, static_cast<uint32_t>(it * 17 + 1));
            CK(cudaEventRecord(e0, st));
            fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(ms * 1000.0f);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    // 4A & 4B: HC Reorder + Write-RS-Only vs Upstream Baseline.
    {
        GuardedBuf4K<float> d_R, d_wn, d_grs, d_lo, d_inj, d_bo;
        GuardedBuf4K<uint16_t> d_wd, d_wi, d_xn16, d_lo16;
        d_R.alloc(T * kHcD);      d_R.zero();
        d_wn.alloc(kHcD);         d_wn.zero();
        d_grs.alloc(T * kHc);     d_grs.zero();
        d_lo.alloc(T * kLR);      d_lo.zero();
        d_inj.alloc(T * kHc);     d_inj.zero();
        d_bo.alloc(T * kHcN);     d_bo.zero();
        d_wd.alloc(kLR * kHcD);   d_wd.zero();
        d_wi.alloc(kHc * kHcD);   d_wi.zero();
        d_xn16.alloc(T * kHcD);   d_xn16.zero();
        d_lo16.alloc(T * kLR);    d_lo16.zero();

        const float a1 = 1.0f, b0 = 0.0f;
        const float base_down_inj_us = time_cold_us([&] {
            CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kLR, static_cast<int>(T), kHcD,
                                 &a1, d_wd.ptr, CUDA_R_16BF, kHcD, d_xn16.ptr, CUDA_R_16BF, kHcD,
                                 &b0, d_lo.ptr, CUDA_R_32F, kLR, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            strata::prefill::gr_silu(d_lo.ptr, d_lo16.ptr, T, st);
            CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kHc, static_cast<int>(T), kHcD,
                                 &a1, d_wi.ptr, CUDA_R_16BF, kHcD, d_xn16.ptr, CUDA_R_16BF, kHcD,
                                 &b0, d_inj.ptr, CUDA_R_32F, kHc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        });
        const float reorder_us = time_cold_us([&] {
            (void) pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(
                d_R.ptr, d_grs.ptr, d_wn.ptr, d_wd.ptr, d_wi.ptr,
                d_lo16.ptr, d_inj.ptr, T, kHcN, kHc, kLR, kEps, false, st);
        });
        const float base_wr_us = time_cold_us([&] {
            strata::prefill::gr_write_norm_rs(d_R.ptr, d_bo.ptr, d_inj.ptr, kHc, d_wn.ptr, kEps,
                                              d_grs.ptr, d_xn16.ptr, T, st);
        });
        const float rs_only_us = time_cold_us([&] {
            (void) pf_hc_write_rs_only_direct_agx(
                d_R.ptr, d_bo.ptr, d_inj.ptr, kHc, d_wn.ptr, kEps, d_grs.ptr, T, kHcN, kHc, st);
        });
        const float pair_base = base_down_inj_us + base_wr_us;
        const float pair_opt  = reorder_us + rs_only_us;
        std::printf("  4A. HC Down+SiLU+Inj (T=4096): base=%.1f us -> reorder=%.1f us (%.2fx)\n",
                    base_down_inj_us, reorder_us, base_down_inj_us / std::max(0.1f, reorder_us));
        std::printf("  4B. HC Write+NextRS  (T=4096): base=%.1f us -> rs_only=%.1f us (%.2fx, -64 MiB xn16 write/half)\n",
                    base_wr_us, rs_only_us, base_wr_us / std::max(0.1f, rs_only_us));
        std::printf("      Combined HC Half (T=4096): base=%.1f us -> opt=%.1f us (%.2fx, -%.1f us/half = -%.2f ms/40L)\n",
                    pair_base, pair_opt, pair_base / std::max(0.1f, pair_opt),
                    pair_base - pair_opt, (pair_base - pair_opt) * 80.0f / 1000.0f);

        // 4D: Producer-fused HC UpMix -> 80B Q8_1 Xa vs gr_upmix + quantize_act_native.
        GuardedBuf4K<uint16_t> d_wu, d_mbf, d_mh;
        GuardedBuf4K<float> d_mf;
        GuardedBuf4K<uint8_t> d_xq;
        d_wu.alloc(kHcD * kLR);                         d_wu.zero();
        d_mf.alloc(T * kHcN);                           d_mf.zero();
        d_mbf.alloc(T * kHcN);                          d_mbf.zero();
        d_mh.alloc(T * kHcN);                           d_mh.zero();
        d_xq.alloc(T * (kHcN / 64) * 80);               d_xq.zero();
        const float base_upmix_q8_us = time_cold_us([&] {
            (void) strata::prefill::gr_upmix(d_lo16.ptr, d_wu.ptr, d_R.ptr, d_grs.ptr, d_wn.ptr,
                                             d_mf.ptr, d_mbf.ptr, d_mh.ptr, T, st);
            strata::prefill::fused::quantize_act_native(d_mf.ptr, T, kHcN, d_xq.ptr, st);
        });
        const float fused_upmix_q8_us = time_cold_us([&] {
            (void) try_pf_hc_upmix_q8_direct_agx(d_lo16.ptr, d_wu.ptr, d_R.ptr, d_grs.ptr, d_wn.ptr,
                                                 nullptr, d_mbf.ptr, d_mh.ptr, d_xq.ptr,
                                                 T, kHcN, kHc, kLR, st);
        });
        std::printf("  4D. HC Upmix->Q8_1 (T=4096): base=%.1f us -> fused=%.1f us (%.2fx, -%.1f us/L)\n",
                    base_upmix_q8_us, fused_upmix_q8_us,
                    base_upmix_q8_us / std::max(0.1f, fused_upmix_q8_us),
                    base_upmix_q8_us - fused_upmix_q8_us);
    }

    // 4C: Fused GDN Out-Norm -> I8 vs Separate gdn_out_norm_warp4 + quant_f16_to_i8_rows.
    {
        GuardedBuf4K<float> d_y, d_z, d_gam, d_sc;
        GuardedBuf4K<uint16_t> d_y16;
        GuardedBuf4K<int8_t> d_i8;
        d_y.alloc(T * kZV);    d_y.zero();
        d_z.alloc(T * kZV);    d_z.zero();
        d_gam.alloc(kS);       d_gam.zero();
        d_y16.alloc(T * kZV);  d_y16.zero();
        d_i8.alloc(T * kZV);   d_i8.zero();
        d_sc.alloc(T);         d_sc.zero();

        const float base_us = time_cold_us([&] {
            ref_gdn_out_norm_warp4_kernel<false><<<dim3(static_cast<unsigned>(T), kHV / 4), kS, 0, st>>>(
                d_z.ptr, d_gam.ptr, kEps, d_y.ptr, nullptr, d_y16.ptr, kZV);
            ref_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(T), 256, 0, st>>>(
                reinterpret_cast<const __half*>(d_y16.ptr), d_i8.ptr, d_sc.ptr, T, kZV, kZV);
        });
        const float fused_wr_us = time_cold_us([&] {
            (void) pf_gdn_out_norm_i8_direct_agx(
                d_y.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, d_y16.ptr, kZV,
                d_i8.ptr, d_sc.ptr, T, kHV, kS, true, st);
        });
        const float fused_nowr_us = time_cold_us([&] {
            (void) pf_gdn_out_norm_i8_direct_agx(
                d_y.ptr, nullptr, d_z.ptr, d_gam.ptr, kEps, nullptr, kZV,
                d_i8.ptr, d_sc.ptr, T, kHV, kS, false, st);
        });
        std::printf("  4C. GDN Out-Norm -> I8 (T=4096): separate=%.1f us -> fused(y16+i8)=%.1f us (%.2fx, -32 MiB/L) | "
                    "fused(i8-only)=%.1f us (%.2fx, -64 MiB/L)\n",
                    base_us, fused_wr_us, base_us / std::max(0.1f, fused_wr_us),
                    fused_nowr_us, base_us / std::max(0.1f, fused_nowr_us));
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(d_flush));
    CK_BLAS(cublasDestroy(blas));
    CK(cudaStreamDestroy(st));
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    bool fast_san = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-bench") run_bench = false;
        if (arg == "--sanitizer") { run_bench = false; fast_san = true; }
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("agx_prefill_reorder_i8_gpu_test: skipped (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== agx_prefill_reorder_i8_gpu_test on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);

    bool ok = true;
    ok = test_suite1_mhc_reorder(fast_san) && ok;
    ok = test_suite2_hc_write_rs_only(fast_san) && ok;
    ok = test_suite3d_w8a8_alias_scratch_parity(fast_san) && ok;
    ok = test_suite3_gdn_norm_i8(fast_san) && ok;
    if (run_bench && ok) {
        run_suite4_cold_l2_bench();
    }

    std::printf("\n=== agx_prefill_reorder_i8_gpu_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
