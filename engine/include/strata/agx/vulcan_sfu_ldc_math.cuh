#pragma once
// include/strata/agx/vulcan_sfu_ldc_math.cuh - SFU Base-2 MUFU.EX2, Audited MUFU.TANH,
// and Zero-FP64 device math primitives + SM datapath CUDA dispatch declarations.
//
// Design invariants:
//   - Compiled WITHOUT -use_fast_math: explicit inline PTX emits exact 1-instruction
//     MUFU.EX2 (`ex2.approx.ftz.f32`), MUFU.RCP (`rcp.approx.ftz.f32`), and sm_75+
//     MUFU.TANH (`tanh.approx.f32`) with ZERO per-element FMUL log2(e), ZERO libm
//     expf/tanhf CALLs, and ZERO 1/64-rate FP64 (DMUL/DADD/DFMA) on consumer GeForce.
//   - MUFU.TANH precision contract (PTX ISA 8.x):
//       * tanh.approx.f32 max abs error = 2^-11 (4.883e-4).
//       * sigmoid_tanh(x) = fmaf(0.5f, tanh_approx(0.5f * x), 0.5f) max abs error = 2^-12 (2.441e-4).
//       * NEVER use MUFU.TANH in GDN recurrent decays, QSA softmax, routers, or samplers.
//       * Use vulcan_sigmoid_ex2_rcp / vulcan_silu_ex2_rcp (<= 7.5e-7 exact) for all
//         FP32-consumed gates; restrict MUFU.TANH strictly to audited KL-gated Q8_1/FP16
//         non-recurrent epilogues.

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

// Exact IEEE-754 single-precision base-2 conversion constants (zero FP64 promotion).
inline constexpr float kVulcanLog2E          = 1.4426950408889634f;   // 0x3fb8aa3b
inline constexpr float kVulcanNegLog2E       = -1.4426950408889634f;  // 0xbfb8aa3b
inline constexpr float kVulcanLn2            = 0.6931471805599453f;   // 0x3f317218
inline constexpr float kVulcanScaleLog2Hd256 = 0.0901684389f;         // kVulcanLog2E / sqrt(256) = 0x3db8aa3b
inline constexpr float kVulcanScaleLog2Hd128 = 0.12751743495f;        // kVulcanLog2E / sqrt(128)

// Analytical PTX ISA error ceilings used by CPU & GPU verification gates.
struct VulcanSfuErrorBounds {
    static constexpr float kEx2MaxRelErr          = 2.3841858e-7f;   // 2^-22
    static constexpr float kRcpMaxRelErr          = 1.1920929e-7f;   // 2^-23
    static constexpr float kSigmoidEx2MaxAbsErr   = 1.0e-6f;         // empirical <= 7.5e-7
    static constexpr float kTanhApproxMaxAbsErr   = 4.8828125e-4f;   // 2^-11
    static constexpr float kSigmoidTanhMaxAbsErr  = 2.44140625e-4f;  // 2^-12
};

#if defined(__CUDACC__)

// Single-instruction hardware SFU base-2 exponential (`MUFU.EX2`).
// Caller MUST pre-multiply loop-invariant scale/decay by kVulcanLog2E outside inner loops.
__device__ __forceinline__ float vulcan_ex2_ftz(float x) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

// Single-instruction hardware SFU reciprocal (`MUFU.RCP`).
__device__ __forceinline__ float vulcan_rcp_ftz(float x) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

// Single-instruction hardware SFU approximate hyperbolic tangent (`MUFU.TANH`, sm_75+).
// Bounded abs error <= 2^-11; saturates cleanly to +/-1.0f at |x| >= 9.011f.
__device__ __forceinline__ float vulcan_tanh_approx(float x) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

// Single-instruction hardware SFU base-2 logarithm (`MUFU.LG2`).
__device__ __forceinline__ float vulcan_lg2_ftz(float x) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return log2f(x);
#endif
}

// Pure-SFU softplus in FP32 with ZERO libm `log1pf`/`expf` CALL and ZERO FP64:
//   softplus(x) = max(x, 0) + log1p(exp(-|x|))
//   |x| > 16  -> max(x, 0)                     (error <= 1.13e-7)
//   e < 1e-3  -> max(x, 0) + e*(1 - 0.5*e)     (error <= 3.3e-10)
//   otherwise -> max(x, 0) + lg2(1 + e) * ln2  (error <= 1.65e-7, 100% SFU!)
__device__ __forceinline__ float vulcan_softplus_sfu(float x) noexcept {
    const float ax = fabsf(x);
    const float base = fmaxf(x, 0.0f);
    if (ax > 16.0f) return base;
    const float e = vulcan_ex2_ftz(ax * kVulcanNegLog2E);
    if (e < 1.0e-3f) return fmaf(e, fmaf(-0.5f, e, 1.0f), base);
    return fmaf(vulcan_lg2_ftz(1.0f + e), kVulcanLn2, base);
}

// Exact-grade SFU sigmoid: 1 / (1 + 2^(-x * log2(e))). 4 SASS ops, <= 7.5e-7 abs err.
__device__ __forceinline__ float vulcan_sigmoid_ex2_rcp(float x) noexcept {
    return vulcan_rcp_ftz(1.0f + vulcan_ex2_ftz(x * kVulcanNegLog2E));
}

// Exact-grade SFU SiLU: x * sigmoid_ex2_rcp(x).
__device__ __forceinline__ float vulcan_silu_ex2_rcp(float x) noexcept {
    return x * vulcan_sigmoid_ex2_rcp(x);
}

// Audited KL-gated Q8_1/FP16-epilogue-ONLY sigmoid via 1-SFU-op MUFU.TANH (<= 2^-12 abs err).
__device__ __forceinline__ float vulcan_sigmoid_tanh_epilogue(float x) noexcept {
    return fmaf(0.5f, vulcan_tanh_approx(0.5f * x), 0.5f);
}

// Audited KL-gated Q8_1/FP16-epilogue-ONLY SiLU via 1-SFU-op MUFU.TANH.
__device__ __forceinline__ float vulcan_silu_tanh_epilogue(float x) noexcept {
    return x * vulcan_sigmoid_tanh_epilogue(x);
}

// Exact compensated TwoSum in pure FP32 (zero FP64 DMUL/DADD) for base-2 GDN prefix scan.
__device__ __forceinline__ void vulcan_twosum_f32(float a, float b, float& s, float& e) noexcept {
    s = __fadd_rn(a, b);
    const float v = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
}

__device__ __forceinline__ float vulcan_dd_sub_f32(float ah, float al, float bh, float bl) noexcept {
    float s, e;
    vulcan_twosum_f32(ah, -bh, s, e);
    return __fadd_rn(s, __fadd_rn(e, __fsub_rn(al, bl)));
}

#endif  // __CUDACC__

// =================================================================================================
// Host-Callable CUDA Dispatch Declarations (implemented in src/agx/cuda/vulcan_sfu_ldc_agx.cu)
// =================================================================================================
namespace cuda {

/// Opt-in Base-2 MUFU.EX2 QSA decode online-softmax kernel (kv_fmt: 0=FP32, 1=FP16, 2=Q4_0, 3=K8V4).
/// Pre-multiplies 1/sqrt(head_dim) * log2(e) ONCE on host; inner loop emits raw MUFU.EX2.
bool vulcan_qsa_decode_ex2_agx(const float* q, const void* k_cache, const void* v_cache,
                               const int32_t* topk_idx, const int32_t* slot_table,
                               float* out, int batch, int n_heads, int n_kv_heads,
                               int head_dim, int topk, int kv_fmt, void* stream) noexcept;

/// Opt-in Base-2 MUFU.EX2 GDN chunk decay + ULDC per-layer ssm_a_log2e + compensated TwoSum.
/// Computes chunk-local decay matrix P_out[n_chunks, hv, 64, 64] = exp(cumsum(g)[t] - cumsum(g)[i])
/// (t >= i) and end-of-chunk state decay end_decay[n_chunks, hv] = exp(sum(g)) using MUFU.EX2,
/// plus optional output gate y_out = o_in * sigmoid_ex2_rcp(z_in).
bool vulcan_gdn_chunk_decay_ex2_agx(int layer, const float* alpha_plus_dt, const float* ssm_a_fallback,
                                    const float* qk_gram, float* p_out, float* end_decay_out,
                                    const float* o_in, const float* z_in, float* y_out,
                                    int n_chunks, int chunk_len, int hv, int head_dim,
                                    bool use_const_ldc_a, void* stream) noexcept;

/// Opt-in SwiGLU epilogue (gate * sigmoid(gate) * up): use_tanh=false uses exact EX2+RCP (<=7.5e-7);
/// use_tanh=true uses audited 1-SFU-op MUFU.TANH (for Q8_1/FP16 epilogue evaluation).
bool vulcan_swiglu_epilogue_agx(const float* gate, const float* up, float* out,
                                int64_t n_elems, bool use_tanh, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
