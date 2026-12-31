#pragma once
// include/strata/agx/gdn_tc_fp16_cross.hpp - 2x-Rate FP16-Accumulated Cross-Terms with Per-k16
// FP32 Fold (`STRATA_GDN_TC_FP16_CROSS=1`) and Pure-SFU Base-2 MUFU.EX2 / MUFU.RCP GDN Gates &
// Prep (`STRATA_GDN_TC_BASE2_EX2=1`), both strictly opt-in (default=0).
//
// Mathematical overflow-freedom guarantee for split-FP16 products `A * B = (ah + al) * (bh + bl)`:
//   - Every dynamically scaled GDN operand satisfies `|hi| < 2^15 = 32768` (`e = 14 - exp(max)`),
//     hence `|lo| <= 0.5 * ULP_f16(hi) <= 2^3 = 8.0`.
//   - Pre-scaling `lo` by exact IEEE power-of-2 `2^-10 = 1/1024` yields:
//       |al_s * bh| <= (8 * 2^-10) * 32768 = 256.0 per element.
//   - Summing BOTH cross terms `al_s * bh + ah * bl_s` over ONE `m16n8k16` (`k = 16`) step inside
//     zero-initialized FP16 accumulators `d16[2]` satisfies:
//       |d16| <= 2 * 16 * 256.0 = 8,192.0 <= 16,384.0 << 65,504.0 (0 FP16 overflow).
//   - `d16[2]` is MANDATORILY folded into FP32 `c[0..3]` scaled by `2^+10 = 1024.0f` AFTER EVERY
//     SINGLE `k16` STEP, while `ah * bh` remains in exact FP32 accumulation (`HMMA.16816.F32`).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace strata::agx {

inline constexpr int   kGdnCrossLoShift       = 10;
inline constexpr float kGdnCrossLoScale       = 0.0009765625f;         // 2^-10 = 1 / 1024
inline constexpr float kGdnCrossFoldScale     = 1024.0f;               // 2^+10
inline constexpr float kGdnCrossMaxStepBound  = 16384.0f;              // Hard per-k16 safety ceiling (< 65504)
inline constexpr float kGdnFp16MaxFinite      = 65504.0f;
inline constexpr float kGdnLog2E              = 1.4426950408889634f;   // log2(e)
inline constexpr float kGdnLn2                = 0.6931471805599453f;   // ln(2)

// ---- Pure Host-Testable IEEE-754 FP16 & GDN Math Reference Helpers ----

inline uint16_t gdn_host_f32_to_f16_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u >= 0x7f800000u) {
        if (abs_u > 0x7f800000u) {
            // Preserve quiet NaN.
            return static_cast<uint16_t>(sign | 0x7e00u | ((u >> 13) & 0x01ffu) | 1u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_u >= 0x47800000u) {
        // Overflow to +/- Inf (round-to-nearest-even >= 65520 -> Inf).
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or zero in FP16.
        if (abs_u < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp_unbiased = (abs_u >> 23);
        const uint32_t shift = 113u - exp_unbiased;
        const uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
        const uint32_t half_bit = (shift > 0u) ? (1u << (shift + 12u)) : 0u;
        const uint32_t lsb = (mant >> (shift + 13u)) & 1u;
        const uint32_t round_mask = (1u << (shift + 13u)) - 1u;
        const uint32_t rem = mant & round_mask;
        uint32_t sub = mant >> (shift + 13u);
        if (rem > half_bit || (rem == half_bit && lsb != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    // Normal FP16 with round-to-nearest-even (handles mantissa carry into exponent and overflow to Inf).
    const uint32_t mant = abs_u & 0x007fffffu;
    const uint32_t round_bias = 0x00000fffu + ((mant >> 13) & 1u);
    const uint32_t combined = ((abs_u - 0x38000000u) + round_bias) >> 13;
    return static_cast<uint16_t>(sign | combined);
}

inline float gdn_host_f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                --e;
            }
            f &= 0x03ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float gdn_host_f16_round(float x) noexcept {
    return gdn_host_f16_bits_to_f32(gdn_host_f32_to_f16_bits(x));
}

inline float gdn_host_pow2(int e) noexcept {
    const int32_t bits = (e + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline int gdn_host_scale_exp(float max_abs) noexcept {
    if (max_abs <= 0.0f) return 0;
    int32_t bits = 0;
    std::memcpy(&bits, &max_abs, sizeof(bits));
    const int e = 14 - ((bits >> 23) - 127);
    return std::clamp(e, -40, 40);
}

inline float gdn_host_fp16_cross_step_bound(float max_abs_a_scaled, float max_abs_b_scaled) noexcept {
    // Worst-case |lo| <= 0.5 * ULP_f16(max_abs_scaled) where ULP_f16(x) <= max_abs * 2^-10.
    const float max_al = 0.5f * max_abs_a_scaled * 0.0009765625f;
    const float max_bl = 0.5f * max_abs_b_scaled * 0.0009765625f;
    const float term1 = 16.0f * (max_al * kGdnCrossLoScale) * max_abs_b_scaled;
    const float term2 = 16.0f * max_abs_a_scaled * (max_bl * kGdnCrossLoScale);
    return term1 + term2;
}

inline float gdn_host_softplus_sfu_ref(float v) noexcept {
    if (v > 20.0f) return v;
    if (v < -16.0f) return std::exp2(v * kGdnLog2E);
    return std::log2(1.0f + std::exp2(v * kGdnLog2E)) * kGdnLn2;
}

inline float gdn_host_sigmoid_sfu_ref(float x) noexcept {
    return 1.0f / (1.0f + std::exp2(-x * kGdnLog2E));
}

/// Exact CPU model of split-FP16 matmul with 2^-10 pre-scaled FP16-acc cross terms folded into
/// FP32 after every single `k16` step (C[M, N] = A[M, K] * B[K, N]).
inline void gdn_host_matmul_fp16_cross_ref(const float* A,
                                           const float* B,
                                           int M,
                                           int N,
                                           int K,
                                           float sA,
                                           float sB,
                                           float* out,
                                           float* max_abs_d16_out) noexcept {
    float max_d16 = 0.0f;
    const float inv_scale = 1.0f / (sA * sB);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += 16) {
                const int k1 = std::min(k0 + 16, K);
                float d16_1 = 0.0f;
                float d16_2 = 0.0f;
                float hh    = 0.0f;
                for (int k = k0; k < k1; ++k) {
                    const float ax = A[static_cast<size_t>(m) * K + k] * sA;
                    const float bx = B[static_cast<size_t>(k) * N + n] * sB;
                    const float ah = gdn_host_f16_round(ax);
                    const float al_s = gdn_host_f16_round((ax - ah) * kGdnCrossLoScale);
                    const float bh = gdn_host_f16_round(bx);
                    const float bl_s = gdn_host_f16_round((bx - bh) * kGdnCrossLoScale);
                    d16_1 += al_s * bh;
                    d16_2 += ah * bl_s;
                    hh    += ah * bh;
                }
                // Model two sequential HMMA.16816.F16 passes sharing FP16 accumulator d16, then
                // mandatory immediate per-k16 fold into FP32 acc.
                const float d16_after_1 = gdn_host_f16_round(d16_1);
                const float d16_after_2 = gdn_host_f16_round(d16_after_1 + d16_2);
                const float ad = std::fabs(d16_after_2);
                if (ad > max_d16) max_d16 = ad;
                acc = std::fma(d16_after_2, kGdnCrossFoldScale, acc);
                acc += hh;
            }
            out[static_cast<size_t>(m) * N + n] = acc * inv_scale;
        }
    }
    if (max_abs_d16_out != nullptr) {
        *max_abs_d16_out = max_d16;
    }
}

// ---- Device Inline PTX Primitives (sm_80+, 0 FP64, 0 B ptxas reg-spills) ----
#if defined(__CUDACC__)

__device__ __forceinline__ float gdn_tc_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gdn_tc_lg2_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gdn_tc_rcp_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gdn_tc_softplus_base2_sfu(float v) {
    if (v > 20.0f) return v;
    const float e = gdn_tc_ex2_ftz(v * kGdnLog2E);
    if (v < -16.0f) return e;
    return gdn_tc_lg2_ftz(1.0f + e) * kGdnLn2;
}

__device__ __forceinline__ float gdn_tc_sigmoid_base2_sfu(float x) {
    return gdn_tc_rcp_ftz(1.0f + gdn_tc_ex2_ftz(-x * kGdnLog2E));
}

__device__ __forceinline__ uint32_t gdn_tc_scale_lo_h2(uint32_t packed_h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union { __half2 h; uint32_t u; } in_v, sc_v, out_v;
    in_v.u = packed_h2;
    sc_v.h = __float2half2_rn(kGdnCrossLoScale);
    out_v.h = __hmul2(in_v.h, sc_v.h);
    return out_v.u;
#else
    (void) packed_h2;
    return 0u;
#endif
}

__device__ __forceinline__ void gdn_tc_split_f16x2_lo_scaled(
    float x0, float x1, uint32_t& hi, uint32_t& lo_scaled) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn((x0 - r.x) * kGdnCrossLoScale, (x1 - r.y) * kGdnCrossLoScale);
    lo_scaled = cv.u;
}

__device__ __forceinline__ void gdn_tc_mma_f32_acc_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void gdn_tc_mma_f16_acc_m16n8k16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void gdn_tc_fold_fp16_cross(float (&c)[4], const uint32_t (&d)[2]) {
    union { __half2 h; uint32_t u; } v0, v1;
    v0.u = d[0];
    v1.u = d[1];
    const float2 f01 = __half22float2(v0.h);
    const float2 f23 = __half22float2(v1.h);
    c[0] = fmaf(f01.x, kGdnCrossFoldScale, c[0]);
    c[1] = fmaf(f01.y, kGdnCrossFoldScale, c[1]);
    c[2] = fmaf(f23.x, kGdnCrossFoldScale, c[2]);
    c[3] = fmaf(f23.y, kGdnCrossFoldScale, c[3]);
}

/// 3-pass split product with 2^-10 pre-scaled FP16-acc cross terms (`al*bh + ah*bl`) and
/// immediate per-k16 FP32 fold, keeping `ah*bh` in exact FP32 accumulation.
__device__ __forceinline__ void gdn_tc_mma3_fp16_cross_prescaled_a(
    float (&c)[4],
    const uint32_t (&ah)[4],
    const uint32_t (&al_s)[4],
    uint32_t bh0,
    uint32_t bh1,
    uint32_t bl0,
    uint32_t bl1) {
    uint32_t d16[2] = {0u, 0u};
    const uint32_t bl_s0 = gdn_tc_scale_lo_h2(bl0);
    const uint32_t bl_s1 = gdn_tc_scale_lo_h2(bl1);
    gdn_tc_mma_f16_acc_m16n8k16(d16, al_s, bh0, bh1);
    gdn_tc_mma_f16_acc_m16n8k16(d16, ah, bl_s0, bl_s1);
    gdn_tc_fold_fp16_cross(c, d16);
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bh0, bh1);
}

/// Transposed-order 3-pass split product where `bl_s0/bl_s1` are ALREADY pre-scaled by 2^-10
/// via `gdn_tc_split_f16x2_lo_scaled`, avoiding redundant HMUL2 on B.
__device__ __forceinline__ void gdn_tc_mma3_fp16_cross_t_prescaled_b(
    float (&c)[4],
    const uint32_t (&ah)[4],
    const uint32_t (&al)[4],
    uint32_t bh0,
    uint32_t bh1,
    uint32_t bl_s0,
    uint32_t bl_s1) {
    uint32_t d16[2] = {0u, 0u};
    const uint32_t al_s[4] = {
        gdn_tc_scale_lo_h2(al[0]),
        gdn_tc_scale_lo_h2(al[1]),
        gdn_tc_scale_lo_h2(al[2]),
        gdn_tc_scale_lo_h2(al[3]),
    };
    gdn_tc_mma_f16_acc_m16n8k16(d16, ah, bl_s0, bl_s1);
    gdn_tc_mma_f16_acc_m16n8k16(d16, al_s, bh0, bh1);
    gdn_tc_fold_fp16_cross(c, d16);
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bh0, bh1);
}

#endif  // __CUDACC__

namespace cuda {

/// Opt-in (`STRATA_GDN_TC_BASE2_EX2=1`) pure-SFU GDN gate + sigmoid kernel preserving exact
/// base-e `gate` ABI across all downstream consumers (zero libm `log1pf` / `expf` calls).
bool try_gdn_gates4_base2_sfu_agx(const float* ab,
                                  const float* dt,
                                  const float* ssm_a,
                                  float* gate,
                                  float* beta,
                                  int64_t T,
                                  void* stream) noexcept;

/// Opt-in (`STRATA_GDN_TC_BASE2_EX2=1` and/or `STRATA_GDN_TC_FP16_CROSS=1`) GDN TC prep kernel
/// supporting both standalone `h` and fused Q/K conv (`fqk_qkv != nullptr`), `np in {1, 2, 3}`.
bool try_gdn_tc_prep_agx(const float* h,
                         const float* gate,
                         const float* beta,
                         uint16_t* ti,
                         float* te,
                         void* sc,
                         uint16_t* kq,
                         uint16_t* pi,
                         int64_t t0,
                         int nch,
                         int64_t T,
                         int np,
                         const float* fqk_qkv,
                         const float* fqk_conv_w,
                         const float* fqk_hist,
                         float fqk_l2eps,
                         void* stream) noexcept;

/// Opt-in (`STRATA_GDN_TC_FP16_CROSS=1`, `np in {2, 3}`, `cc >= 89`) 8-col/warp split GDN TC scan kernel
/// using 2x-rate FP16-acc cross terms with mandatory per-k16 FP32 fold.
bool try_gdn_tc_scan_8c_cross_agx(float* state,
                                  const float* h,
                                  const uint16_t* ti,
                                  const float* te,
                                  const void* sc,
                                  const uint16_t* kq,
                                  const uint16_t* pi,
                                  float* oc_out,
                                  int64_t t0,
                                  int nch,
                                  int64_t T,
                                  int np,
                                  void* stream,
                                  int ntl = 4) noexcept;

/// Opt-in (`STRATA_GDN_TC_FP16_CROSS=1` + `STRATA_GDN_TC_TILES4_FUSE_NORM=1`, `np in {2, 3}`, `cc >= 89`)
/// deadlock-free last-tile-wins fused-norm GDN TC scan with 2x-rate FP16-acc cross terms.
bool try_gdn_tc_scan_8c_cross_fused_norm_agx(float* state,
                                             const float* h,
                                             const uint16_t* ti,
                                             const float* te,
                                             const void* sc,
                                             const uint16_t* kq,
                                             const uint16_t* pi,
                                             float* y_l2_scratch,
                                             const float* z,
                                             const float* gamma,
                                             float eps,
                                             uint16_t* y16,
                                             int64_t ld16,
                                             bool out_bf16,
                                             int64_t t0,
                                             int nch,
                                             int64_t T,
                                             int np,
                                             void* stream,
                                             int ntl = 4) noexcept;

/// Explicit test harnesses (bypassing env flags so GPU parity & ABBA tests can compare FP32-acc
/// reference vs FP16-cross + Base-2 SFU head-to-head in one binary).
bool run_gdn_gates4_agx_for_test(const float* ab,
                                 const float* dt,
                                 const float* ssm_a,
                                 float* gate,
                                 float* beta,
                                 int64_t T,
                                 bool use_sfu,
                                 bool pre_scale_log2,
                                 void* stream) noexcept;

bool run_gdn_tc_prep_agx_for_test(const float* h,
                                  const float* gate,
                                  const float* beta,
                                  uint16_t* ti,
                                  float* te,
                                  void* sc,
                                  uint16_t* kq,
                                  uint16_t* pi,
                                  int64_t t0,
                                  int nch,
                                  int64_t T,
                                  int np,
                                  bool base2_ex2,
                                  bool fp16_cross,
                                  void* stream) noexcept;

bool run_gdn_tc_scan_8c_agx_for_test(float* state,
                                     const float* h,
                                     const uint16_t* ti,
                                     const float* te,
                                     const void* sc,
                                     const uint16_t* kq,
                                     const uint16_t* pi,
                                     float* oc_out,
                                     int64_t t0,
                                     int nch,
                                     int64_t T,
                                     int np,
                                     bool fp16_cross,
                                     void* stream) noexcept;

bool run_gdn_tc_scan_8c_fused_norm_agx_for_test(float* state,
                                                const float* h,
                                                const uint16_t* ti,
                                                const float* te,
                                                const void* sc,
                                                const uint16_t* kq,
                                                const uint16_t* pi,
                                                float* y_l2_scratch,
                                                const float* z,
                                                const float* gamma,
                                                float eps,
                                                uint16_t* y16,
                                                int64_t ld16,
                                                bool out_bf16,
                                                bool base2_sigm,
                                                int64_t t0,
                                                int nch,
                                                int64_t T,
                                                int np,
                                                void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
