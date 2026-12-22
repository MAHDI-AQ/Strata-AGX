// src/agx/cuda/moe_w64_tc_agx.cu - Strata-AGX -rdc=false sidecar for:
//   1. STRATA_QWEN4_MOE_W64_TC (Q2_K/Q3_K/Q2_0/Q4_K/Q5_K/Q6_K W64 Tensor Core MoE decode)
//   2. STRATA_SH9_VEC128 / STRATA_SH9_IQ3S / STRATA_QWEN4_DECODE_MOE_KSCALAR (B-14)
//   3. STRATA_QWEN4_MOE_NC8 (NC=8 grouped MoE decode kernels for n_embd==2048, n_ff==512)
//
// Leaves upstream moe_tc_kq_w64.cuh and moe_sh9_q4.cuh 100% untouched.
// Every path is #ifdef STRATA_AGX_EXT and runtime default=0 (flash_next 0-symbol diff).
#include "strata/agx/dispatch_moe_iq_agx.hpp"

#ifdef STRATA_AGX_EXT
#if !defined(__HIPCC__)

#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-common-tq.h"
#include "tq_lut_i8.cuh"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

#ifndef STRATA_IQ_W32
#define STRATA_IQ_W32 0
#endif
#ifndef STRATA_EXP_LAYOUTS
#define STRATA_EXP_LAYOUTS 1
#endif

using strata::kernels::NativeExpertLayout;
using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;
using strata::kernels::pdl_launch_ok;

namespace {

constexpr int GU_ROWS = 8;
constexpr int LDS_RB = 64;
constexpr int LDS_NT = 4;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static bool g_stage_grid = true;
static bool stage_tables_on() { return true; }
static bool tq_stage_on() { return false; }
static bool tq_sub8_on() { return false; }
template<int TY> static inline bool split_off() { return false; }

static bool sh9_dev_cc_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> ok[64]{};
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int maj = 0, mnr = 0;
        const bool good = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          (maj > 7 || (maj == 7 && mnr >= 5));
        if (!good) (void) cudaGetLastError();
        v = good ? 1 : -1;
        ok[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static bool iq3_sh9_nt512_ok(bool) { return sh9_dev_cc_ok(); }

// ---- Minimal extracted device helpers from 977aa8f6c:iq_kernels.cu ----
// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
// STRATA_HIP_WAVE32_KERNELS (CMake option, OFF by default): the wave32 HIP rewrites of the IQ2/IQ3 decode (sign
// negation, 24-bit scale multiplies, no staged sign-mask tables), the DPP reductions and the LDS-only barriers.
// OFF (the default, and every CUDA / gfx906 build) compiles upstream's code everywhere STRATA_IQ_W32 is tested.
// RDNA2 (gfx1030 / gfx1031 / gfx1032, the rx6000 package) takes the variants by default in its DEVICE code: on an RX 6700 XT (gfx1031,
// Qwen4-35B-A3B GSQ-RCO-IQ2_S) the greedy tokens are identical and decode is 1.0-1.4 % faster (6 interleaved pairs, MTP and plain; the
// same on top of the gfx103x STRATA_RDNA2_PERF default: MTP +1.4 %, plain +0.7-0.9 %).  Only the
// device pass sees these macros; every use of STRATA_IQ_W32 is inside device code (codebook staging, sign math, scale multiplies; the DPP and
// LDS-barrier parts are gfx11/gfx12 only and stay behind the CMake option).  -DSTRATA_HIP_WAVE32_GFX103=OFF keeps upstream's code there.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    ((defined(STRATA_HIP_WAVE32_KERNELS) && STRATA_HIP_WAVE32_KERNELS) || \
     (!(defined(STRATA_HIP_WAVE32_GFX103_OFF) && STRATA_HIP_WAVE32_GFX103_OFF) && \
      (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))))
#define STRATA_IQ_W32 1
#else
#define STRATA_IQ_W32 0
#endif
#if STRATA_IQ_W32
// Carry-free branchless sign negation for the IQ2/IQ3 codebooks on wave32 HIP (where __vcmpne4/__vsub4
// expand to ~15 SWAR VALU ops each). Every byte in iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, and
// iq3s_grid is strictly in [0x01..0x3e] (never 0x00), so two's-complement negation (b ^ 0xff) + 1 = 256 - b
// never carries into the next byte. Using v_perm_b32 avoids LLVM folding (t << 8) - t into quarter-rate v_mul_lo_u32.
__device__ __forceinline__ int iq_sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, t);
    return (int) ((g ^ m) + t);
}
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    const uint32_t sv = v & 0x7Fu;
    return sv | ((__popc(sv) & 1u) << 7);
}
// Exact signed 24-bit multiply (1-cycle v_mul_i32_i24 on RDNA vs 4-cycle v_mul_lo_u32) for IQ2/IQ3
// sub-block scale multiplies where |sumi| <= 32 * 62 * 127 = 251,968 < 2^23 and 0 <= ls <= 31.
__device__ __forceinline__ int iq_mul24(int a, int b) { return __mul24(a, b); }
#else
__device__ __forceinline__ int iq_mul24(int a, int b) { return a * b; }
#endif
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    // AMD: llama.cpp's HIP lookup (vecdotq.cuh) - v_perm_b32 takes 3-bit byte indices, so the low and high halves
    // of the table are looked up and the index MSB picks between them: 4 perms per 8 values.
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}
// Warp-uniform fast 32-bit load when 4B-aligned, 2B-safe fallback on 2-byte-shifted mixed blobs.
__device__ __forceinline__ int ld_i32_b2_or_b4(const void* p, int i) {
    return (((uintptr_t) p & 3u) == 0u) ? get_int_b4(p, i) : get_int_b2(p, i);
}
// Q2_K (ggml type 10, 84 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 4-bit scale & min).
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* b = (const block_q2_K*) vbq + kbx;
    const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
    const uint8_t* q = b->qs + 32 * n;
    const int* u = (const int*) bq8_1[iqs].qs;
    int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = (ld_i32_b2_or_b4(q, k) >> shift) & 0x03030303;
        const int q1 = (ld_i32_b2_or_b4(q, k + 4) >> shift) & 0x03030303;
        sumi0 = STRATA_DP4A(q0, u[k], sumi0);
        sumu0 = STRATA_DP4A(0x01010101, u[k], sumu0);
        sumi1 = STRATA_DP4A(q1, u[k + 4], sumi1);
        sumu1 = STRATA_DP4A(0x01010101, u[k + 4], sumu1);
    }
    const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
    const int sumi = sumi0 * (int) (sc0 & 0x0F) + sumi1 * (int) (sc1 & 0x0F);
    const int sumu = sumu0 * (int) (sc0 >> 4) + sumu1 * (int) (sc1 >> 4);
    const float2 dm = __half22float2(b->dm);
    const float d8 = __low2float(bq8_1[iqs].ds);
    return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
}
// Q3_K (ggml type 11, 110 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 6-bit signed scales).
__device__ __forceinline__ int iq_agx_iq_agx_q3_k_scale_at(const uint8_t* __restrict__ scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* b = (const block_q3_K*) vbq + kbx;
    const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
    const uint8_t* q = b->qs + 32 * n;
    const int* u = (const int*) bq8_1[iqs].qs;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t ql0 = ((uint32_t) get_int_b2(q, k) >> shift) & 0x03030303u;
        const uint32_t hm0 = ((uint32_t) get_int_b2(b->hmask, k) >> iqs) & 0x01010101u;
        const int w0 = __vsub4((int) (ql0 | (hm0 << 2)), 0x04040404);
        sumi0 = STRATA_DP4A(w0, u[k], sumi0);
        const uint32_t ql1 = ((uint32_t) get_int_b2(q, k + 4) >> shift) & 0x03030303u;
        const uint32_t hm1 = ((uint32_t) get_int_b2(b->hmask, k + 4) >> iqs) & 0x01010101u;
        const int w1 = __vsub4((int) (ql1 | (hm1 << 2)), 0x04040404);
        sumi1 = STRATA_DP4A(w1, u[k + 4], sumi1);
    }
    const int s0 = iq_agx_q3_k_scale_at(b->scales, 2 * iqs + 0);
    const int s1 = iq_agx_q3_k_scale_at(b->scales, 2 * iqs + 1);
    return __half2float(b->d) * __low2float(bq8_1[iqs].ds) * (float) (sumi0 * s0 + sumi1 * s1);
}
// Unaligned-safe FP32 load for NVFP4 expert tail scales {s_gate, s_up, s_down, 0} on mixed (gu_type, d_type) blobs.
__device__ __forceinline__ float ld_f32_u(const uint8_t* p) {
    if (((uintptr_t) p & 3u) == 0u) return *(const float*) p;
    const uint32_t v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    return __uint_as_float(v);
}
__device__ __forceinline__ float ld_tail_f32(const uint8_t* blob, size_t tail_off, int idx) {
    return ld_f32_u(blob + tail_off + (size_t) idx * 4u);
}
// NVFP4 (ModelOpt): 64 values = 4 sub-blocks of 16, one UE4M3 scale each, E2M1 codes split-half like Q4_0.
// kvalues_fp4 holds the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12), so the scale is halved here - exactly
// ggml's ggml_cuda_ue4m3_to_fp32, decoded in software so the GPU and ggml-cpu agree bit for bit (NaN -> 0).
__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    // The same value as ldexpf(1 + man/8, exp - 7) * 0.5 (ldexpf(man, -9) * 0.5 for exp 0), built from its bits: every
    // such value is exact in FP32, so this is equal for all 256 inputs - without the ldexpf and the branches it cost
    // in the decode experts' inner loop.  Normal: 2^(exp-8) * (1 + man/8) = exponent field exp + 119, mantissa man<<20.
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<10> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<11> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
// APR trellis types: 8 lanes of 4 steps per 128-value block, iqs = 4 * lane
template<> struct Fmt<144> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<144>(v, y, kbx, iqs); } };
template<> struct Fmt<145> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<145>(v, y, kbx, iqs); } };
template<> struct Fmt<146> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<146>(v, y, kbx, iqs); } };
// Gyro-L pair trellis: 8 lanes of 8 steps (16 values) per 128-value block
#define STRATA_TQP_FMT(T) template<> struct Fmt<T> { static constexpr int qk = 128, ipb = 8, step = 4; \
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tqp_q8_1<T>(v, y, kbx, iqs); } };
STRATA_TQP_FMT(147)
STRATA_TQP_FMT(148)
STRATA_TQP_FMT(149)
#undef STRATA_TQP_FMT

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each CUDA architecture of the build, hence two lists rather than one.
#ifdef STRATA_Q6K_EXPERTS   // opt-in build (-DSTRATA_Q6K_EXPERTS=ON): one more instance per kernel, loaded at start
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(147) X(148) X(149)
#else
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(147) X(148) X(149)
#endif
// Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row); Flash-Next's FF 640 never selects them
// Q4_K / IQ3_XXS / IQ3_S / Q3_K / Q2_K as well: Unsloth UD-* and heretic down experts
#ifdef STRATA_Q6K_EXPERTS
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(10) X(11) X(12) X(2) X(3) X(8) X(13) X(14) X(40) X(144) X(146) X(147) X(148) X(149)
#else
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(10) X(11) X(12) X(2) X(3) X(8) X(13) X(40) X(144) X(146) X(147) X(148) X(149)
#endif
#define STRATA_MMVQ_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(146) X(147) X(148) X(149)
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 2, step = 4;     // NVFP4: 2 calls of 32 values
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };

// STRATA_HIP_WAVE32_KERNELS only: DPP row_xmask / permlanex16 butterflies on gfx11/115x/12 (OFF: upstream's shuffles).
#if STRATA_IQ_W32 && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_IQ_W32_DPP 1
#else
#define STRATA_IQ_W32_DPP 0
#endif
__device__ __forceinline__ float warp_sum(float v) {
#if STRATA_IQ_W32_DPP
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#if STRATA_IQ_W32_DPP
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

template<int W>
__device__ __forceinline__ float subwarp_sum(float v) {
#if STRATA_IQ_W32_DPP
    if constexpr (W >= 16) v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    if constexpr (W >= 8)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    if constexpr (W >= 4)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    if constexpr (W >= 2)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it; STRATA_OLD_IQ_MMVQ=1 keeps the old kernels).
template<int TY> struct Split;
// Formats with a Split below take the decode-once kernels; the others (Q4_K, Q5_K, Q5_1, Q8_0: UD-Q4_K_XL) the
// per-entry ones, which call Fmt<TY>::dot per column exactly as before #242 (the launchers test kSplit at compile
// time, so the multi kernels are never instantiated for a type without a Split).
template<int TY> inline constexpr bool kSplit = false;
// The K-quant / Q8_0 / Q5_1 formats (UD-Q4_K_XL) have Split traits (SplitK below), but their decode-once multi kernels
// run only with STRATA_KQ_SPLIT=1 until the A/B on the measured cards decides (bitwise the old kernels either way).
template<int TY> inline constexpr bool kq_type = (TY == 12 || TY == 13 || TY == 8);   // not Q5_1: its Split apply is not bitwise the old dot (FMA contraction), see notes-151-amd
inline int kq_split_env() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_KQ_SPLIT");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '1' ? 1 : 0;
    }();
    return env;
}
template<int TY> inline bool split_off() {
    if constexpr (!kq_type<TY>) {
        return false;
    } else {
        const int env = kq_split_env();
        if (env >= 0) return env == 0;
        return !strata::core::rdna23_active();
    }
}
template<int TY> inline constexpr bool kTqType = (TY == 144 || TY == 145 || TY == 146);
// the trellis types stage their int8 codebook (4 KB) too, but only where it pays: tq_stage_on() below (compute capability 6.0)
template<int TY> inline constexpr bool kStageIqGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29 || kTqType<TY>);

// LDS-only barrier (#3259, bsorensen110): the staging barriers of the grid / activation tables need the shared-memory stores to be
// visible, not a global-memory fence; on gfx12 __syncthreads() is s_wait_loadcnt_dscnt 0; s_barrier; global_inv scope:SCOPE_SE.
__device__ __forceinline__ void iq_sync_lds() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif STRATA_IQ_W32 && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__))
    strata::kernels::hip_unsloth::hip_lds_barrier();
#else
    __syncthreads();   // every other target keeps the full barrier (the other HIP targets were not run for this change)
#endif
}
// the staging barriers of native_down_lds_kernel / native_gu_fused_kernel: iq_sync_lds under STRATA_HIP_WAVE32_KERNELS,
// upstream's __syncthreads() otherwise
__device__ __forceinline__ void iq_sync_lds_w32() {
#if STRATA_IQ_W32
    iq_sync_lds();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int iq2_swar_neg(uint32_t g, uint32_t nib) {
#if STRATA_IQ_W32
    return iq_sign_negate4(g, nib);
#else
    // All iq2*_grid bytes are in {8, 25, 43} (>= 1), so (g ^ m) + b negates 1-bit masked bytes with no carry.
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int) ((g ^ m) + b);
#endif
}

#ifdef STRATA_AGX_EXT
// Adapted from Niko1221/Strata PR #9875 (MIT License).
// Every iq3xxs_grid (>= 4) and iq3s_grid (>= 1, odd) byte is nonzero, so (g ^ m) + b negates 1-bit masked bytes with no carry.
__device__ __forceinline__ int iq3_swar_neg(uint32_t g, uint32_t nib) {
#if STRATA_IQ_W32
    return iq_sign_negate4(g, nib);
#else
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int) ((g ^ m) + b);
#endif
}
#endif

template<> inline constexpr bool kSplit<16> = true;
template<> struct Split<16> {   // IQ2_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
        const uint2* grid_lut = STAGE_GRID ? nullptr : (const uint2*) iq2xxs_grid;
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t idx = aux8[k0 / 2];
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            uint32_t gx, gy;
            if constexpr (STAGE_GRID) {
                gx = s_grid[idx];
                gy = s_grid[256 + idx];
            } else {
                const uint2 grid_pos = grid_lut[idx];
                gx = grid_pos.x;
                gy = grid_pos.y;
            }
            r.g[k0 + 0] = iq2_swar_neg(gx, s);
            r.g[k0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.ls = aux32 >> 27 | 1;
        r.dw = __half2float(bq2->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = iq_mul24(sumi, r.ls) / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    // `apply` with the q8_1 block already in registers: u = its 8 words, d8 = __low2float(ds).  Same operations in
    // the same order (the EXPDEC kernels, see expdec below).
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], u[j], sumi);
        sumi = iq_mul24(sumi, r.ls) / 8;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (iq_mul24(sumi0, r.ls0) + iq_mul24(sumi1, r.ls1) + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(r.g[j], u[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(r.g[j], u[j], sumi1);
        const int sumi = (iq_mul24(sumi0, r.ls0) + iq_mul24(sumi1, r.ls1) + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<17> = true;
template<> struct Split<17> : SplitLs2 {   // IQ2_XS
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*) &q2_packed;
        const uint2* grid_lut = STAGE_GRID ? nullptr : (const uint2*) iq2xs_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = q2[l0 / 2] & 0x1FFu;
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            uint32_t gx, gy;
            if constexpr (STAGE_GRID) {
                gx = s_grid[idx];
                gy = s_grid[512 + idx];
            } else {
                const uint2 grid_pos = grid_lut[idx];
                gx = grid_pos.x;
                gy = grid_pos.y;
            }
            r.g[l0 + 0] = iq2_swar_neg(gx, s);
            r.g[l0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<22> = true;
template<> struct Split<22> : SplitLs2 {   // IQ2_S
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        const uint2* grid_lut = STAGE_GRID ? nullptr : (const uint2*) iq2s_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = qs[l0 / 2] | ((qh << (8 - l0)) & 0x300);
            const uint32_t sb = signs_packed_8[l0 / 2];
            uint32_t gx, gy;
            if constexpr (STAGE_GRID) {
                gx = s_grid[idx];
                gy = s_grid[1024 + idx];
            } else {
                const uint2 grid_pos = grid_lut[idx];
                gx = grid_pos.x;
                gy = grid_pos.y;
            }
            r.g[l0 + 0] = iq2_swar_neg(gx, sb);
            r.g[l0 + 1] = iq2_swar_neg(gy, sb >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3xxs_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(grid[q3[l0 + 0]], grid[q3[l0 + 1]]);
#if STRATA_IQ_W32
            const uint32_t s8 = iq_ksigns8(aux32 >> (7 * l0 / 2));
            r.g[l0 + 0] = iq_sign_negate4((uint32_t) grid_pos.x, s8);
            r.g[l0 + 1] = iq_sign_negate4((uint32_t) grid_pos.y, s8 >> 4);
#else
#if defined(STRATA_AGX_EXT) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
            // Bit-exact SWAR negation (Niko1221/Strata PR #9875): skips sign-mask LDS lookups and __vcmpne4/__vsub4 on sm_86 without regressing sm_89 spills.
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, s);
            r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, s >> 4);
#else
            if constexpr (STAGE_GRID) {
                // The staged tables hold one mask per 7-bit sign field; bit 7 of the field is the next group's
                // first sign, which unpack_ksigns cancels, so masking it off is the same value.
                const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7f;
                const uint32_t ml = s_grid[256 + v], mh = s_grid[384 + v];
                r.g[l0 + 0] = (int) ((grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) ((grid_pos.y ^ mh) + (mh & 0x01010101u));
            } else {
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
#endif
#endif
        }
        r.ls = aux32 >> 28;
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (iq_mul24(r.ls, sumi) + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], u[j], sumi);
        sumi = (iq_mul24(r.ls, sumi) + sumi / 2) / 2;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<21> = true;
template<> struct Split<21> {   // IQ3_S
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3s_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
#if STRATA_IQ_W32
            r.g[l0 + 0] = iq_sign_negate4((uint32_t) grid_pos.x, signs_packed_8[l0 / 2]);
            r.g[l0 + 1] = iq_sign_negate4((uint32_t) grid_pos.y, signs_packed_8[l0 / 2] >> 4);
#else
#if defined(STRATA_AGX_EXT) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
            // Bit-exact SWAR negation (Niko1221/Strata PR #9875): every iq3s_grid byte is odd (sm_86 only; avoids sm_89 stack spill regression).
            const uint32_t sb = signs_packed_8[l0 / 2];
            r.g[l0 + 0] = iq3_swar_neg((uint32_t) grid_pos.x, sb);
            r.g[l0 + 1] = iq3_swar_neg((uint32_t) grid_pos.y, sb >> 4);
#else
            if constexpr (STAGE_GRID) {
                // The staged tables hold the byte masks of a sign byte's bits 0-3 and 4-7; every iq3s_grid byte is
                // odd, so (g ^ mask) + (mask & 0x01010101) negates the masked bytes with no carry into the next.
                const uint32_t ml = s_grid[512 + signs_packed_8[l0 / 2]], mh = s_grid[768 + signs_packed_8[l0 / 2]];
                r.g[l0 + 0] = (int) (((uint32_t) grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) (((uint32_t) grid_pos.y ^ mh) + (mh & 0x01010101u));
            } else {
                const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
#endif
#endif
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = iq_mul24(sumi, r.ls);
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], u[j], sumi);
        sumi = iq_mul24(sumi, r.ls);
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<19> = true;
template<> struct Split<19> {   // IQ1_S
    struct W { int g[8]; float delta; int sc; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const uint16_t qh = bq1->qh[iqs];
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = grid_lut[qs[l0 / 2] | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        r.delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        r.sc = 2 * ((qh >> 12) & 0x07) + 1;
        r.dw = __half2float(bq1->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
        int sumy = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = STRATA_DP4A(r.g[l0 + 0], u0, sumi);
            sumi = STRATA_DP4A(r.g[l0 + 1], u1, sumi);
            sumy = STRATA_DP4A(u0, 0x01010101, sumy);
            sumy = STRATA_DP4A(u1, 0x01010101, sumy);
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * r.sc * (sumi + r.delta * sumy);
    }
};
template<> inline constexpr bool kSplit<29> = true;
template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = grid_lut[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        r.dw = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = STRATA_DP4A(u0, 0x01010101, sumy);
            sumy = STRATA_DP4A(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = STRATA_DP4A(r.v[l].x, q8[l + 0], sumi);
            sumi = STRATA_DP4A(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
    // `apply` with the block's words in registers: p0 = words iqs, iqs + 1; p1 = words iqs + 4, iqs + 5; d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, int2 p0, int2 p1, float d8) {
        int sumi = 0;
        sumi = STRATA_DP4A(r.v[0].x, p0.x, sumi);
        sumi = STRATA_DP4A(r.v[0].y, p1.x, sumi);
        sumi = STRATA_DP4A(r.v[1].x, p0.y, sumi);
        sumi = STRATA_DP4A(r.v[1].y, p1.y, sumi);
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<42> = true;
template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = STRATA_DP4A(u, r.qx[j], sumi);
            sumi = STRATA_DP4A(v, r.qy[j], sumi);
        }
        const float d8 = __low2float(bq8_1_chunk->ds);
        return r.d2 * d8 * sumi;
    }
    // `apply` with the q8_1 block (2 kbx + iqs) in registers: u = its 8 words, d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(u[j * 2 + 0], r.qx[j], sumi);
            sumi = STRATA_DP4A(u[j * 2 + 1], r.qy[j], sumi);
        }
        return r.d2 * d8 * sumi;
    }
};
template<int TY> struct S27;
template<> struct S27<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<13> {   // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*) (b->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> bq8_offset;
        r.vh[1] = qh[4] >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<7> {   // Q5_1
    struct W { int vl[VDR_Q5_1]; int qh; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) r.vl[i] = get_int_b4(b->qs, iqs + i);
        r.qh = get_int_b4(b->qh, 0);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = r.vl[i];
            const int vh = r.qh >> (4 * (iqs + i));
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            sumi = STRATA_DP4A(vi0, u0, sumi);
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            sumi = STRATA_DP4A(vi1, u1, sumi);
            sumu = STRATA_DP4A(0x01010101, u1, STRATA_DP4A(0x01010101, u0, sumu));
        }
        const float2 dm5 = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1->ds);
        return sumi * (dm5.x * d8) + sumu * (dm5.y * d8);
    }
};
template<> struct S27<8> {   // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2(b->qs, iqs + i);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = STRATA_DP4A(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * ((float) sumi);
    }
};
// K-quants and Q5_1 / Q8_0 (UD-Q4_K_XL): the S27 load / apply (below the same file used them first for the V2K
// grouped kernels) as Split traits, so the generic multi-column kernels decode a weight once per call for these
// formats too.  Bitwise the old per-column Fmt<TY>::dot (the S27 apply is that dot's own expression; iq_multi_parity).
// STRATA_OLD_IQ_MMVQ=1 keeps the old kernels; STRATA_KQ_SPLIT=0 keeps them for these four formats only.
template<int TY> struct SplitK : S27<TY> {
    template<bool STAGE_GRID = false>
    __device__ static typename S27<TY>::W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return S27<TY>::load(vbq, kbx, iqs);
    }
};
template<> inline constexpr bool kSplit<12> = true;
template<> inline constexpr bool kSplit<13> = true;
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<12> : SplitK<12> {};
template<> struct Split<13> : SplitK<13> {};
template<> struct Split<8> : SplitK<8> {};
template<> inline constexpr bool kSplit<10> = true;
template<> struct Split<10> {   // Q2_K: exact same operations & order as vec_dot_q2_K_q8_1
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.q[k] = (ld_i32_b2_or_b4(q, k) >> shift) & 0x03030303;
        const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
        r.s0 = (int) (sc0 & 0x0F); r.m0 = (int) (sc0 >> 4);
        r.s1 = (int) (sc1 & 0x0F); r.m1 = (int) (sc1 >> 4);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.q[k], u[k], sumi0);
            sumu0 = STRATA_DP4A(0x01010101, u[k], sumu0);
            sumi1 = STRATA_DP4A(r.q[k + 4], u[k + 4], sumi1);
            sumu1 = STRATA_DP4A(0x01010101, u[k + 4], sumu1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = sumu0 * r.m0 + sumu1 * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
    }
};
template<> inline constexpr bool kSplit<11> = true;
template<> struct Split<11> {   // Q3_K: exact same operations & order as vec_dot_q3_K_q8_1
    struct W { int w[8]; int s0, s1; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = (const block_q3_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = ((uint32_t) get_int_b2(q, k) >> shift) & 0x03030303u;
            const uint32_t hm = ((uint32_t) get_int_b2(b->hmask, k) >> iqs) & 0x01010101u;
            r.w[k] = __vsub4((int) (ql | (hm << 2)), 0x04040404);
        }
        r.s0 = iq_agx_q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = iq_agx_q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.w[k], u[k], sumi0);
            sumi1 = STRATA_DP4A(r.w[k + 4], u[k + 4], sumi1);
        }
        return r.d * __low2float(bq8_1[iqs].ds) * (float) (sumi0 * r.s0 + sumi1 * r.s1);
    }
};
template<> inline constexpr bool kSplit<14> = true;
template<> struct Split<14> {   // Q6_K: exact same operations & order as vec_dot_q6_K_q8_1
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (STRATA_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call
    struct W { int2 v0[2], v1[2]; float sc[2]; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            r.v0[i] = get_int_from_table_16(ld_i32_b2_or_b4(bq4->qs, iqs0), kvalues_fp4);
            r.v1[i] = get_int_from_table_16(ld_i32_b2_or_b4(bq4->qs, iqs1), kvalues_fp4);
            r.sc[i] = ue4m3_to_f32_half(bq4->d[is]);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        float sum = 0.0f;                              // the same operations, in the same order, as the dot
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bq8 = bq8_1 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = STRATA_DP4A(r.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
            sumi = STRATA_DP4A(r.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
            sumi = STRATA_DP4A(r.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
            sumi = STRATA_DP4A(r.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
            sum += r.sc[i] * __low2float(bq8->ds) * (float) sumi;
        }
        return sum;
    }
};
// APR trellis types: the lane's 16 decoded codebook values (tq_load / tq_apply above)
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<int TY> struct SplitTq {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // STAGE_GRID: the codebook in shared memory (s_grid, see stage_iq_grid)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        return tq_load<TY, STAGE_GRID>(vbq, kbx, iqs, (const uint16_t*) s_grid);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
// Gyro-L TQP (147-149): the pair layout needs tq_load_tqp, not tq_load, so its split is its own trait.
// Until this existed the launchers took the per-entry mmvq/native kernels for TQP, and row_dot_multi's
// callers re-decoded the lane once per activation.
template<int TY> struct SplitTqp {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // (no grid table to stage: the codebook is read where it is)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return tq_load_tqp<TY>(vbq, kbx, iqs);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> struct Split<147> : SplitTqp<147> {};
template<> struct Split<148> : SplitTqp<148> {};
template<> struct Split<149> : SplitTqp<149> {};

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
}
// codebooks (the default kernels through stage_iq_grid, the STRATA_EXPDEC window kernels through EdGrid) fills them too.
__device__ __forceinline__ void stage_iq3xxs_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = (uint32_t) u | ((__popc((uint32_t) u) & 1u) << 7);   // 8th sign = parity of the 7
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xffu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[256 + u] = ml;
        s_buf[384 + u] = mh;
    }
}
__device__ __forceinline__ void stage_iq3s_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 256; u += nthreads) {
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= (((uint32_t) u >> i) & 1u) * (0xffu << (8 * i));
            mh |= (((uint32_t) u >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[512 + u] = ml;
        s_buf[768 + u] = mh;
    }
}

template<int N>
__device__ __forceinline__ void stage_iq2_split(uint32_t* s_buf, const uint64_t* src, int tid, int nthreads) {
    // Split 64-bit codebook entries into grid_lo[0..N-1] and grid_hi[N..2*N-1] so LDS.32 lookups have zero LDS.64 2-way bank conflicts.
    const uint2* src2 = (const uint2*) src;
    for (int i = tid; i < N; i += nthreads) {
        const uint2 v = src2[i];
        s_buf[i] = v.x;
        s_buf[N + i] = v.y;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
__device__ __forceinline__ const uint32_t* stage_iq_grid(uint32_t* s_buf, int tid, int nthreads) {
    if constexpr (!STAGE_GRID) {
        return nullptr;
    } else if constexpr (TY == 16) {
        stage_iq2_split<256>(s_buf, iq2xxs_grid, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 17) {
        stage_iq2_split<512>(s_buf, iq2xs_grid, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(s_buf, iq2s_grid, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 19 || TY == 29) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 18) {
        // 256 codebook words, then two 128-word tables of the per-byte sign masks (signs 0-3, signs 4-7).  A
        // mask depends only on the 7 bits it is unpacked from, and iq3xxs_grid's bytes are all >= 4, so the
        // consumer applies it as (g ^ mask) + (mask & 0x01010101): a negate per set byte, with no carry into
        // the next.  One pass per block replaces the per-lookup unpack_ksigns / __vcmpne4 / __vsub4 chain.
        // Ported from shinbunbun/llama-cpp-p100-patches (MIT), patches 29 `mmvq-iq3xxs-grid-smem` and 30
        // `mmvq-ksigns-smem`, measured there on a Tesla P100 (sm_60).
        for (int i = tid; i < 256; i += nthreads) s_buf[i] = iq3xxs_grid[i];
#if !STRATA_IQ_W32
        stage_iq3xxs_masks(s_buf, tid, nthreads);
#endif
        iq_sync_lds();
        return s_buf;
    } else if constexpr (kTqType<TY>) {
        // the trellis types' int8 codebook: 2048 u16 (4 KB), read by 8 random lookups per 16 weights
        const uint32_t* src = (const uint32_t*) tq_lut_i8;
        for (int i = tid; i < 1024; i += nthreads) s_buf[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 21) {
        // 512 codebook words, then (outside wave32 HIP) two 256-word tables: the byte masks of a sign byte's bits 0-3 and of its bits
        // 4-7 (IQ3_S stores one sign byte per 8 values).  As for IQ3_XXS, one pass per block replaces the
        // per-lookup __vcmpne4 / __vsub4 chain, and the codebook reads leave global memory.
        for (int i = tid; i < 512; i += nthreads) s_buf[i] = iq3s_grid[i];
#if !STRATA_IQ_W32
        stage_iq3s_masks(s_buf, tid, nthreads);
#endif
        iq_sync_lds();
        return s_buf;
    } else {
        return nullptr;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
#if STRATA_IQ_W32
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 19 || TY == 22 || TY == 29) ? 2048 : (TY == 17 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 21) ? 512 : (TY == 18) ? 256 : 4;
#else
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 19 || TY == 22 || TY == 29) ? 2048 : (TY == 17 || TY == 21 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 18) ? 512 : 4;
#endif
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does, but nvcc
// with MSVC as host does not take it.  Same layout either way.  #5795 / #5518: the int4 staging arrays of the expdec kernels
// take the same form (ROCm 6.4 and Fedora's ROCm stopped there).
#if defined(__HIPCC__)
#define STRATA_SHARED_ALIGN16(T, name, ...) __shared__ T name[__VA_ARGS__] __attribute__((aligned(16)))
#else
#define STRATA_SHARED_ALIGN16(T, name, ...) __shared__ alignas(16) T name[__VA_ARGS__]
#endif
#define STRATA_SHARED_ALIGN16_U32(name, ...) STRATA_SHARED_ALIGN16(uint32_t, name, __VA_ARGS__)
template<int TY, int NC, bool STAGE_GRID = kStageIqGrid<TY>, bool EXACT_N = false>

// ---- NC=8 grouped MoE kernels (977aa8f6c:iq_kernels.cu) ----
template<int TG, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void __launch_bounds__(256) native_gu_multi_nc8_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    constexpr int kNc = 8;
    constexpr int kXb = 64;
    STRATA_SHARED_ALIGN16_U32(s_x_buf, kNc * kXb * 9);
    const block_q8_1* s_x = reinterpret_cast<const block_q8_1*>(s_x_buf);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * GU_ROWS + warp;
    const bool valid_row = row < 2 * (int) L.n_ff;
    const bool is_up = row >= (int) L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) (valid_row ? r : 0) * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk);
    float* dst = is_up ? up : gate;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
        for (int e = e0; e < e1; e += kNc) {
            const int n = min(kNc, e1 - e);
            iq_sync_lds();
            for (int i = 0; i < n; ++i) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + i] * kXb);
                uint32_t* d = s_x_buf + i * (kXb * 9);
                for (int j = threadIdx.x; j < kXb * 9; j += 256) d[j] = src[j];
            }
            iq_sync_lds();
            if (valid_row) {
                auto run_nc = [&](auto nc_tag, auto exact_tag) {
                    constexpr int NC = decltype(nc_tag)::value;
                    constexpr bool EXACT = decltype(exact_tag)::value;
                    int off[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) off[c] = (EXACT ? c : min(c, n - 1)) * kXb;
                    float s[NC];
                    row_dot_multi<TG, NC, EXACT, STAGE_GRID>(wr, s_x, off, n, nb, lane, s, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if ((EXACT || c < n) && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c] * sc;
                    }
                };
                if (n == 1) run_nc(std::integral_constant<int, 1>{}, std::true_type{});
                else if (n == 2) run_nc(std::integral_constant<int, 2>{}, std::true_type{});
                else if (n <= 4) run_nc(std::integral_constant<int, 4>{}, std::false_type{});
                else run_nc(std::integral_constant<int, 8>{}, std::false_type{});
            }
        }
    }
}

template<int TD, bool STAGE_TQ = false>
__global__ void __launch_bounds__(256) native_down_multi_nc8_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L,
    float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_TQ>::value);
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_TQ>(s_grid_buf, threadIdx.x, 256);
    constexpr int kNc = 8;
    constexpr int kHb = 16;
    STRATA_SHARED_ALIGN16_U32(s_hq_buf, kNc * kHb * 9);
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    const bool valid_r = (r < (int) L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk);
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
        for (int e = e0; e < e1; e += kNc) {
            const int n = min(kNc, e1 - e);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * kHb);
            const int words = n * (kHb * 9);
            iq_sync_lds();
            for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
            iq_sync_lds();
            if (valid_r) {
                auto run_nc = [&](auto nc_tag, auto exact_tag) {
                    constexpr int NC = decltype(nc_tag)::value;
                    constexpr bool EXACT = decltype(exact_tag)::value;
                    int off[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) off[c] = (EXACT ? c : min(c, n - 1)) * kHb;
                    float s[NC];
                    row_dot_multi<TD, NC, EXACT, STAGE_TQ>(wr, s_hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if ((EXACT || c < n) && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                    }
                };
                if (n == 1) run_nc(std::integral_constant<int, 1>{}, std::true_type{});
                else if (n == 2) run_nc(std::integral_constant<int, 2>{}, std::true_type{});
                else if (n <= 4) run_nc(std::integral_constant<int, 4>{}, std::false_type{});
                else run_nc(std::integral_constant<int, 8>{}, std::false_type{});
            }
        }
    }
}
#endif
#ifdef STRATA_AGX_EXT
template<int TG>
void launch_gu_nc8(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                   float* gate, float* up) {
    if constexpr (!kSplit<TG>) return;
    else if (split_off<TG>()) return;
    else if constexpr (kStageIqGrid<TG>) {
        const bool stage = g_stage_grid && !((TG == 18 || TG == 21) && !stage_tables_on()) && !(kTqType<TG> && !tq_stage_on());
        if (stage) native_gu_multi_nc8_kernel<TG, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_nc8_kernel<TG, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        native_gu_multi_nc8_kernel<TG, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}

template<int TD>
void launch_down_nc8(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                     float* out) {
    if constexpr (!kSplit<TD>) return;
    else if (split_off<TD>()) return;
    else if constexpr (kTqType<TD>) {
        if (tq_stage_on() || tq_sub8_on()) native_down_multi_nc8_kernel<TD, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_multi_nc8_kernel<TD, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        native_down_multi_nc8_kernel<TD, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}

}  // namespace

// ---- SH9 VEC128 / IQ3S / KSCALAR kernels (977aa8f6c:moe_sh9_q4.cuh) ----
#include "strata/agx/cuda/moe_sh9_q4_agx.cuh"

// ---- W64 Tensor Core MoE kernels (977aa8f6c:moe_tc_kq_w64.cuh) ----
namespace w64_tc_impl {

constexpr int kW64TcBN = 16;
constexpr int kW64TcQ2K = 10;
constexpr int kW64TcQ3K = 11;
constexpr int kW64TcQ4K = 12;
constexpr int kW64TcQ5K = 13;
constexpr int kW64TcQ6K = 14;
constexpr int kW64TcQ2_0 = 42;

__device__ __forceinline__ float w64_tc_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t w64_tc_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ void w64_tc_decode_k4_sc(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

__device__ __forceinline__ void w64_tc_decode_q3k_scales(const uint8_t* sc_p,
                                                         uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t a0 = w64_tc_smem_ld32_b2(sc_p + 0);
    const uint32_t a1 = w64_tc_smem_ld32_b2(sc_p + 4);
    const uint32_t tmp = w64_tc_smem_ld32_b2(sc_p + 8);
    s0 = __vsub4((a0 & kmask2) | (((tmp >> 0) & kmask1) << 4), 0x20202020u);
    s1 = __vsub4((a1 & kmask2) | (((tmp >> 2) & kmask1) << 4), 0x20202020u);
    s2 = __vsub4(((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4), 0x20202020u);
    s3 = __vsub4(((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4), 0x20202020u);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void w64_tc_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void w64_tc_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_bytes() {
    if constexpr (GTYPE == kW64TcQ2K) return 84;
    else if constexpr (GTYPE == kW64TcQ3K) return 110;
    else if constexpr (GTYPE == kW64TcQ2_0) return 72;   // 4 x 18 B block_q2_0 = 256 weights
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else return 210;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_stride() {
    if constexpr (GTYPE == kW64TcQ2K) return 96;        // 6 x 16 B aligned slab covering 4-byte-aligned 84 B Q2_K
    else if constexpr (GTYPE == kW64TcQ3K) return 128;  // 8 x 16 B aligned slab covering 2-byte-aligned 110 B Q3_K
    else if constexpr (GTYPE == kW64TcQ2_0) return 96;  // 6 x 16 B aligned slab covering 2-byte-aligned 72 B (4 x Q2_0)
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else return 224;   // 14 x 16 B aligned cp.async.cg slab covering any 2-byte-aligned 210 B Q6_K superblock
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool w64_tc_unaligned_sb() {
    return GTYPE == kW64TcQ2K || GTYPE == kW64TcQ3K || GTYPE == kW64TcQ2_0 || GTYPE == kW64TcQ6K;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_mod16() {
    return w64_tc_sb_bytes<GTYPE>() & 15;
}

// Stage 0: 1-CTA O(1) deterministic tile & compact cold-group descriptor builder (0 atomics, 0 extra VRAM).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
// When `total_ncold_` and `cold_grp_idx_` are non-null (hot/cold modes), also emits compact cold group
// indices [0..total_ncold_[0]) for groups with 0 < cnt < min_cnt.
__global__ void __launch_bounds__(512) moe_tc_kq_build_tiles_kernel(
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    int32_t* total_ntiles_,
    uint32_t* tile_desc_,
    int32_t* total_ncold_,
    int32_t* cold_grp_idx_,
    int max_groups,
    int max_tiles,
    int min_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    int32_t* STRATA_PDL_RESTRICT total_ntiles = total_ntiles_;
    uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    int32_t* STRATA_PDL_RESTRICT total_ncold = total_ncold_;
    int32_t* STRATA_PDL_RESTRICT cold_grp_idx = cold_grp_idx_;

    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_cold_sum[16];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    if (ng > max_groups) ng = max_groups;
    if (ng > 512) ng = 512;

    int r0 = 0, cnt = 0, nt = 0, is_cold = 0;
    if (tid < ng) {
        r0 = grp_start[tid];
        const int r1 = grp_start[tid + 1];
        cnt = (r1 > r0) ? (r1 - r0) : 0;
        if (cnt >= min_cnt) {
            nt = (cnt + kW64TcBN - 1) / kW64TcBN;
        } else if (cnt > 0) {
            is_cold = 1;
        }
    }

    int val = nt;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        if (lane >= s) val += y;
    }
    if (lane == 31) s_warp_sum[warp] = val;

    int cval = is_cold;
    if (cold_grp_idx != nullptr) {
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, cval, s);
            if (lane >= s) cval += y;
        }
        if (lane == 31) s_cold_sum[warp] = cval;
    }
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            if (lane >= s) wv += y;
        }
        if (lane < 16) s_warp_sum[lane] = wv;

        if (cold_grp_idx != nullptr) {
            int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                if (lane >= s) cw += y;
            }
            if (lane < 16) s_cold_sum[lane] = cw;
        }
    }
    __syncthreads();

    const int base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl = base + val - nt;
    if (tid == 511) {
        const int tot = base + val;
        total_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
        if (total_ncold != nullptr) {
            const int cbase = (warp > 0) ? s_cold_sum[warp - 1] : 0;
            total_ncold[0] = (cold_grp_idx != nullptr) ? (cbase + cval) : 0;
        }
    }
    if (tid < ng) {
        for (int lt = 0; lt < nt; ++lt) {
            const int dst_t = excl + lt;
            if (dst_t < max_tiles) {
                const int rs = r0 + lt * kW64TcBN;
                const int rc = min(kW64TcBN, cnt - lt * kW64TcBN);
                tile_desc[dst_t] = ((uint32_t) tid << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold != 0) {
            const int cbase = (warp > 0) ? s_cold_sum[warp - 1] : 0;
            const int dst_c = cbase + cval - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = tid;
        }
    }
#else
    (void) grp_start_; (void) n_groups_; (void) total_ntiles_; (void) tile_desc_;
    (void) total_ncold_; (void) cold_grp_idx_; (void) max_groups; (void) max_tiles; (void) min_cnt;
    __trap();
#endif
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// Uses 0-bank-conflict XOR-swizzled s_xq32 + transposed half2 s_dx[8][16] + transposed float2 s_xs[8*16].
// Exact 0-ULP FMA accumulation order vs base Swap-AB INT8 TC spec.
template <int GTYPE>
__device__ __forceinline__ void w64_tc_mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (*s_dx)[kW64TcBN], const float* s_xs,
    int g, int tig, int r_cnt,
    float (&acc)[2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool has_nt1 = (r_cnt > 8);
    if constexpr (GTYPE == kW64TcQ4K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ5K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ6K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = w64_tc_smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = w64_tc_smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = w64_tc_smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = w64_tc_smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int b32 = 4 * n + qid;
                    const int sub = 2 * b32 + half16;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2K) {
        // Q2_K (84 B / 256): scales[16], qs[64], half2 dm.
        // Fold 4-bit scale s in [0..15] directly into 2-bit weight q in [0..3]: q*s in [0..45] <= 127
        // fits signed int8 with zero carry across bytes via single IMUL -> full mma.m16n8k32 throughput!
        // Exact 16-element min epilogue uses s_xs[16 * kW64TcBN] (P0-1 16-vs-32 granularity guard).
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0 + 80);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1 + 80);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0;
        const uint8_t* sc1_p = blk1;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t sc0_lo = sc0_p[2 * b + 0], sc0_hi = sc0_p[2 * b + 1];
                const uint8_t sc1_lo = sc1_p[2 * b + 0], sc1_hi = sc1_p[2 * b + 1];
                const uint32_t s0_lo = (uint32_t) (sc0_lo & 0x0Fu), s0_hi = (uint32_t) (sc0_hi & 0x0Fu);
                const uint32_t s1_lo = (uint32_t) (sc1_lo & 0x0Fu), s1_hi = (uint32_t) (sc1_hi & 0x0Fu);
                const float ms0_lo = m0_all * (float) (sc0_lo >> 4), ms0_hi = m0_all * (float) (sc0_hi >> 4);
                const float ms1_lo = m1_all * (float) (sc1_lo >> 4), ms1_hi = m1_all * (float) (sc1_hi >> 4);

                const uint32_t a0 = ((raw0_lo >> shift) & 0x03030303u) * s0_lo;
                const uint32_t a2 = ((raw0_hi >> shift) & 0x03030303u) * s0_hi;
                const uint32_t a1 = ((raw1_lo >> shift) & 0x03030303u) * s1_lo;
                const uint32_t a3 = ((raw1_hi >> shift) & 0x03030303u) * s1_hi;
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs_lo = *reinterpret_cast<const float2*>(&s_xs[(2 * b + 0) * kW64TcBN + t0]);
                    const float2 xs_hi = *reinterpret_cast<const float2*>(&s_xs[(2 * b + 1) * kW64TcBN + t0]);
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], fmaf(-ms0_lo, xs_lo.x, fmaf(-ms0_hi, xs_hi.x, acc[0][0])));
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], fmaf(-ms0_lo, xs_lo.y, fmaf(-ms0_hi, xs_hi.y, acc[0][1])));
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], fmaf(-ms1_lo, xs_lo.x, fmaf(-ms1_hi, xs_hi.x, acc[0][2])));
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], fmaf(-ms1_lo, xs_lo.y, fmaf(-ms1_hi, xs_hi.y, acc[0][3])));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs_lo = *reinterpret_cast<const float2*>(&s_xs[(2 * b + 0) * kW64TcBN + t0]);
                    const float2 xs_hi = *reinterpret_cast<const float2*>(&s_xs[(2 * b + 1) * kW64TcBN + t0]);
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], fmaf(-ms0_lo, xs_lo.x, fmaf(-ms0_hi, xs_hi.x, acc[1][0])));
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], fmaf(-ms0_lo, xs_lo.y, fmaf(-ms0_hi, xs_hi.y, acc[1][1])));
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], fmaf(-ms1_lo, xs_lo.x, fmaf(-ms1_hi, xs_hi.x, acc[1][2])));
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], fmaf(-ms1_lo, xs_lo.y, fmaf(-ms1_hi, xs_hi.y, acc[1][3])));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ3K) {
        // Q3_K (110 B / 256): hmask[32], qs[64], scales[12], half d. 2-byte aligned in SMEM!
        // Uses mma.m16n8k16 per 16-element sub-block so q in [-4..+3] * s in [-32..+31] never overflows s8 (+128).
        // Scalar register unpacking for scales guarantees zero LMEM stack spills.
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 108);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 108);
        uint32_t sc0_0, sc0_1, sc0_2, sc0_3;
        uint32_t sc1_0, sc1_1, sc1_2, sc1_3;
        w64_tc_decode_q3k_scales(blk0 + 96, sc0_0, sc0_1, sc0_2, sc0_3);
        w64_tc_decode_q3k_scales(blk1 + 96, sc1_0, sc1_1, sc1_2, sc1_3);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t sc0_lo = (n == 0) ? sc0_0 : sc0_2;
            const uint32_t sc0_hi = (n == 0) ? sc0_1 : sc0_3;
            const uint32_t sc1_lo = (n == 0) ? sc1_0 : sc1_2;
            const uint32_t sc1_hi = (n == 0) ? sc1_1 : sc1_3;
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t hm0 = w64_tc_smem_ld32_b2(blk0 + l0 + tig * 4);
                const uint32_t hm1 = w64_tc_smem_ld32_b2(blk1 + l0 + tig * 4);
                const uint32_t qs0 = w64_tc_smem_ld32_b2(blk0 + 32 + 32 * n + l0 + tig * 4);
                const uint32_t qs1 = w64_tc_smem_ld32_b2(blk1 + 32 + 32 * n + l0 + tig * 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int b32 = 4 * n + j;
                    const uint32_t sc0_w = (j < 2) ? sc0_lo : sc0_hi;
                    const uint32_t sc1_w = (j < 2) ? sc1_lo : sc1_hi;
                    const int s_sh = (((j & 1) << 1) | half16) * 8;
                    const float dw0 = d0_all * (float) (int) (int8_t) ((sc0_w >> s_sh) & 0xFFu);
                    const float dw1 = d1_all * (float) (int) (int8_t) ((sc1_w >> s_sh) & 0xFFu);

                    const uint32_t a0 = __vsub4(((qs0 >> (2 * j)) & 0x03030303u) | (((hm0 >> b32) & 0x01010101u) << 2), 0x04040404u);
                    const uint32_t a1 = __vsub4(((qs1 >> (2 * j)) & 0x03030303u) | (((hm1 >> b32) & 0x01010101u) << 2), 0x04040404u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2_0) {
        // PrismML Q2_0 (4 x 18 B = 72 B / 256): exact (q - 1) * d in {-1, 0, +1, +2} decoded directly
        // into signed int8 via __byte_perm(0x020100FF) -> mma.m16n8k32 with zero s_xs overhead!
#pragma unroll 1
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint8_t* b0_p = blk0 + q4 * 18;
            const uint8_t* b1_p = blk1 + q4 * 18;
            const float d0_val = w64_tc_smem_fp16_b2(b0_p);
            const float d1_val = w64_tc_smem_fp16_b2(b1_p);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int b = 2 * q4 + h;
                const uint8_t* qs0 = b0_p + 2 + h * 8;
                const uint8_t* qs1 = b1_p + 2 + h * 8;
                const uint32_t p0 = (uint32_t) qs0[tig] | ((uint32_t) qs0[4 + tig] << 8);
                const uint32_t p1 = (uint32_t) qs1[tig] | ((uint32_t) qs1[4 + tig] << 8);
                const uint32_t qe0 = __byte_perm(0x020100FFu, 0x020100FFu, p0);
                const uint32_t qo0 = __byte_perm(0x020100FFu, 0x020100FFu, p0 >> 2);
                const uint32_t a0 = __byte_perm(qe0, qo0, 0x5140u);
                const uint32_t a2 = __byte_perm(qe0, qo0, 0x7362u);
                const uint32_t qe1 = __byte_perm(0x020100FFu, 0x020100FFu, p1);
                const uint32_t qo1 = __byte_perm(0x020100FFu, 0x020100FFu, p1 >> 2);
                const uint32_t a1 = __byte_perm(qe1, qo1, 0x5140u);
                const uint32_t a3 = __byte_perm(qe1, qo1, 0x7362u);
                const int bs = b ^ g;

                {
                    const uint32_t bx0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t bx1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, bx0, bx1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[0][0] = fmaf(d0_val * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_val * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_val * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_val * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t bx0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t bx1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, bx0, bx1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[1][0] = fmaf(d0_val * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_val * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_val * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_val * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xs;
    (void) g; (void) tig; (void) r_cnt; (void) acc;
#endif
}

// 128-bit L2-coherent cp.async.cg weight stager for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_cpasync_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;   // 9 (Q4_K), 11 (Q5_K), 14 (Q6_K)
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;          // 0..7
    const int hl = tid & 15;          // 0..15
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            if constexpr (w64_tc_unaligned_sb<GTYPE>()) {
                const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base0; (void) w_base1; (void) row_bytes; (void) kb; (void) tid;
    (void) blob_lo; (void) blob_hi;
#endif
}

template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_edge_fixup(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) sr * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
// Double-buffers weights via cp.async.cg for Q4_K/Q5_K (23.4/27.5 KiB SMEM); single-buffers Q6_K (18.8 KiB SMEM).
template <int TG>
__global__ void __launch_bounds__(128, (TG == kW64TcQ6K || TG == kW64TcQ3K || TG == kW64TcQ2K || TG == kW64TcQ2_0) ? 4 : 3) moe_tc_kq_gu_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr int WBUFS = (TG == kW64TcQ6K || TG == kW64TcQ3K) ? 1 : 2;
    constexpr bool kNeedXs = (TG == kW64TcQ4K || TG == kW64TcQ5K);
    constexpr bool kNeedXs16 = (TG == kW64TcQ2K);
    constexpr int kXsFloats = kNeedXs16 ? (16 * kW64TcBN) : (kNeedXs ? (8 * kW64TcBN) : 1);

    __shared__ union {
        alignas(16) uint8_t sw[WBUFS][64 * SB_S];
        struct {
            float gate[kW64TcBN][32];
            float up[kW64TcBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kXsFloats];
    __shared__ int32_t s_tok[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);   // n_ff / 32
    const int n_sb = (int) (L.n_embd >> 8);    // n_embd / 256
    const int nb_x = (int) (L.n_embd >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        if constexpr (WBUFS == 2) {
            w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, 0, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = w64_tc_unaligned_sb<TG>() ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = w64_tc_unaligned_sb<TG>() ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = w64_tc_unaligned_sb<TG>() &&
                                   ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_gate) + (size_t) 32 * row_bytes + 16u > blob_hi) ||
                                    (reinterpret_cast<uintptr_t>(w_up) + (size_t) 32 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int cur = (WBUFS == 2) ? (kb & 1) : 0;
            if constexpr (WBUFS == 1) {
                w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load <=16 tokens x 8 Q8_1 blocks into XOR-swizzled s_xq4 + half2 s_dx + s_xs (1 thread = 1 Q8_1 block!)
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int bs = b8 ^ (tk & 7);
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const __half dh = __low2half(xb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs16) {
                    int qsum_lo = __dp4a(0x01010101, (int) w0, 0);
                    qsum_lo = __dp4a(0x01010101, (int) w1, qsum_lo);
                    qsum_lo = __dp4a(0x01010101, (int) w2, qsum_lo);
                    qsum_lo = __dp4a(0x01010101, (int) w3, qsum_lo);
                    int qsum_hi = __dp4a(0x01010101, (int) w4, 0);
                    qsum_hi = __dp4a(0x01010101, (int) w5, qsum_hi);
                    qsum_hi = __dp4a(0x01010101, (int) w6, qsum_hi);
                    qsum_hi = __dp4a(0x01010101, (int) w7, qsum_hi);
                    const float df = __half2float(dh);
                    s_xs[(2 * b8 + 0) * kW64TcBN + tk] = df * (float) qsum_lo;
                    s_xs[(2 * b8 + 1) * kW64TcBN + tk] = df * (float) qsum_hi;
                } else if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs16) {
                    s_xs[(2 * b8 + 0) * kW64TcBN + tk] = 0.0f;
                    s_xs[(2 * b8 + 1) * kW64TcBN + tk] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[b8 * kW64TcBN + tk] = 0.0f;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (w64_tc_unaligned_sb<TG>()) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if constexpr (WBUFS == 2) {
                if (kb + 1 < n_sb) {
                    w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kb + 1, tid, blob_lo, blob_hi);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = w64_tc_unaligned_sb<TG>() ? ((off0_base + kb * w64_tc_sb_mod16<TG>()) & 15) : 0;
            const int o1 = w64_tc_unaligned_sb<TG>() ? ((off1_base + kb * w64_tc_sb_mod16<TG>()) & 15) : 0;
            w64_tc_mma_sb<TG>(u.sw[cur] + (size_t) wr0 * SB_S + o0, u.sw[cur] + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Write 32 gate + 32 up rows into union-shared u.epi (u.sw is dead after K loop)
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0][0]; dst_mat[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[0][1]; dst_mat[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { dst_mat[8 + t0][lr0] = acc[1][0]; dst_mat[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { dst_mat[8 + t1][lr0] = acc[1][1]; dst_mat[8 + t1][lr1] = acc[1][3]; }
        }
        __syncthreads();

        // Fused SwiGLU + Q8_1 quantization via shared q8_1_store (#606 finite guard, exact ds.y = sum(hv)):
        // 1 warp = 32 lanes = 1 exact block_q8_1!
        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Stage 2: Lock-free Swap-AB INT8 TC Down projection (64 output rows x <=16 tokens per tile, 128 threads/CTA).
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kNeedXs = (TD == kW64TcQ4K || TD == kW64TcQ5K);
    constexpr bool kNeedXs16 = (TD == kW64TcQ2K);
    constexpr int kXsFloats = kNeedXs16 ? (16 * kW64TcBN) : (kNeedXs ? (8 * kW64TcBN) : 1);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        alignas(16) float sout[kW64TcBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kXsFloats];
    __shared__ int32_t s_dst[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (L.n_ff >> 8);        // n_ff / 256
    const int nb_h = (int) (L.n_ff >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = w64_tc_unaligned_sb<TD>() ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = w64_tc_unaligned_sb<TD>() ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = w64_tc_unaligned_sb<TD>() &&
                                   ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            w64_tc_cpasync_w64<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int tk = tid >> 3;
            const int b8 = tid & 7;
            const int bs = b8 ^ (tk & 7);
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const __half dh = __low2half(hb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs16) {
                    int qsum_lo = __dp4a(0x01010101, (int) w0, 0);
                    qsum_lo = __dp4a(0x01010101, (int) w1, qsum_lo);
                    qsum_lo = __dp4a(0x01010101, (int) w2, qsum_lo);
                    qsum_lo = __dp4a(0x01010101, (int) w3, qsum_lo);
                    int qsum_hi = __dp4a(0x01010101, (int) w4, 0);
                    qsum_hi = __dp4a(0x01010101, (int) w5, qsum_hi);
                    qsum_hi = __dp4a(0x01010101, (int) w6, qsum_hi);
                    qsum_hi = __dp4a(0x01010101, (int) w7, qsum_hi);
                    const float df = __half2float(dh);
                    s_xs[(2 * b8 + 0) * kW64TcBN + tk] = df * (float) qsum_lo;
                    s_xs[(2 * b8 + 1) * kW64TcBN + tk] = df * (float) qsum_hi;
                } else if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs16) {
                    s_xs[(2 * b8 + 0) * kW64TcBN + tk] = 0.0f;
                    s_xs[(2 * b8 + 1) * kW64TcBN + tk] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[b8 * kW64TcBN + tk] = 0.0f;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (w64_tc_unaligned_sb<TD>()) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            const int o0 = w64_tc_unaligned_sb<TD>() ? ((off0_base + kb * w64_tc_sb_mod16<TD>()) & 15) : 0;
            const int o1 = w64_tc_unaligned_sb<TD>() ? ((off1_base + kb * w64_tc_sb_mod16<TD>()) & 15) : 0;
            w64_tc_mma_sb<TD>(u.sw + (size_t) wr0 * SB_S + o0, u.sw + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue (lock-free, 0 atomicAdd)
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0][0]; u.sout[t0][wr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[0][1]; u.sout[t1][wr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][wr0] = acc[1][0]; u.sout[8 + t0][wr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][wr0] = acc[1][1]; u.sout[8 + t1][wr1] = acc[1][3]; }
        }
        __syncthreads();

        // 16 float4s per row (64 floats), 128 threads write 8 rows per pass
        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

static int moe_qwen4_w64_tc_env() {
    return strata::agx::decode_env::moe_w64_tc() ? 1 : 0;
}

static bool moe_w64_tc_type_ok(int t, bool kscalar_ok) noexcept {
    return t == kW64TcQ4K || t == kW64TcQ5K
#ifdef STRATA_Q6K_EXPERTS
           || t == kW64TcQ6K
#endif
           || (kscalar_ok && (t == kW64TcQ2K || t == kW64TcQ3K || t == kW64TcQ2_0));
}

static int moe_w64_tc_mode(int& sm_cnt_out, bool exp_mode_default_ok) {
    const char* e = std::getenv("STRATA_MOE_W64_TC");
    const int q4_want = moe_qwen4_w64_tc_env();
    int want = -1;
    if (e != nullptr && e[0] != 0) {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (q4_want > 0) {
        want = q4_want;
    } else if (!exp_mode_default_ok) {
        return 0;   // Non-default explicit STRATA_EXP_MODE (!= 8) disables auto-dispatch
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64];   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    static std::atomic<int> sm_cache[64];
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int maj = 0, mnr = 0, sms = 0;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok_bin = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            strata::cc_major_of(maj) >= 8 && sms > 0 &&
                            cudaFuncGetAttributes(&fa0, moe_tc_kq_gu_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                            cudaFuncGetAttributes(&fa1, moe_tc_kq_down_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok_bin) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            sm_cache[dev].store(sms, std::memory_order_relaxed);
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    sm_cnt_out = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm_cnt_out <= 0) sm_cnt_out = 1;
    if (want > 0) return want;
#ifdef STRATA_RTX30_CUDA
    // Default mode 1 on desktop sm_120 (#8211 opt-in) or sm_86 under STRATA_RTX30_Q4=1 fast mode
    // (measured -17.1% at T=64 on RTX 3090 vs base, rel_rms <= 1e-4; never enabled in _EXACT=1):
    // 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid).
    if (c == 2) return 1;
    if (c == 1 && false &&
        false) {
        return 1;
    }
    return 0;
#else  // not STRATA_RTX30_CUDA: the base text
    // Default mode 1 on desktop sm_120 (#8211 opt-in): 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid),
    // eliminating all cold DP4A launches and 8,192-16,384 mostly-empty cold CTAs at T>=32!
    return c == 2 ? 1 : 0;
#endif  // STRATA_RTX30_CUDA
}

// Returns:
//   0 = skipped (caller runs standard mode-8 for all experts)
//   1 = ALL experts GU+Down complete in TC (caller returns immediately)
//   2 = ALL experts GU complete in TC, Down delegated to mode-8 (mode=3/4 Q6_K Down)
//   3 = HOT experts (cnt > 8) GU+Down complete in TC; caller runs compact cold-only (cnt <= 8) mode-8 GU+Down (mode=5/6/7)
//   4 = HOT experts (cnt > 8) GU complete in TC; caller runs compact cold-only mode-8 GU + full mode-8 Q6_K Down (mode=7 Q6_K)
static int launch_moe_w64_tc_kq(
    const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch, float* out,
    bool hot_cold_ok, cudaStream_t s,
    const int32_t** cold_count_out = nullptr, const int32_t** cold_idx_out = nullptr) {
    const bool q4_opt_tc = (moe_qwen4_w64_tc_env() > 0);
    const int64_t cap_floor = q4_opt_tc ? 128 : 256;
    if (cap_entries < cap_floor || cap_entries > 4096 || cap_groups <= 0 || cap_groups > 512) return 0;
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_embd % 256) != 0 || (L.n_ff % 256) != 0) return 0;
    if ((L.up_off & 15u) != 0 || (L.down_off & 15u) != 0) return 0;
    if (!moe_w64_tc_type_ok(L.gu_type, q4_opt_tc) || !moe_w64_tc_type_ok(L.d_type, q4_opt_tc)) return 0;
    int sm_cnt = 1;
    // STRATA_SM120_PERF=1 sets STRATA_EXP_MODE=8 at startup; allow default auto-dispatch when 8 == 8!
    const int mode = moe_w64_tc_mode(sm_cnt, 8 == 8);
    (void) sm_cnt;
    if (mode <= 0) return 0;
    // mode=1/2: 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid) at T>=32/48 (or T>=16 under STRATA_QWEN4_MOE_W64_TC);
    // mode=3/4: all-TC GU + hybQ6 Down at T>=32/48;
    // mode=5/6: Hot/Cold cnt>8 disjoint split (hot TC + compact cold-group descriptor DP4A) at T>=32/48 (or T>=16 under STRATA_QWEN4_MOE_W64_TC);
    // mode=7:   Hot/Cold cnt>8 disjoint split at T>=32 with hybQ6 (Q6_K Down stays full mode-8).
    const bool hot_only = (mode >= 5);
    if (hot_only && !hot_cold_ok) return 0;
    const int min_ent = q4_opt_tc ? ((mode == 2 || mode == 4 || mode == 6) ? 384 : 128)
                                  : ((mode == 2 || mode == 4 || mode == 6) ? 384 : 256);
    if (cap_entries < min_ent) return 0;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    // For hot_only (cnt >= 9, BN = 16): ceil(cnt / 16) <= cnt / 8 for every integer cnt >= 9.
    const int min_cnt = hot_only ? 9 : 1;
    const int max_tiles = hot_only ? (int) ((cap_entries + 7) / 8) : (int) cap_entries;
    const size_t desc_bytes = ((size_t) max_tiles * sizeof(uint32_t) + 15u) & ~(size_t) 15u;
    const size_t cold_bytes = hot_only ? ((size_t) cap_groups * sizeof(int32_t)) : 0u;
    if (16u + desc_bytes + cold_bytes > 3u * fa) return 0;

    int32_t* total_ntiles = reinterpret_cast<int32_t*>(scratch);
    int32_t* total_ncold = hot_only ? (total_ntiles + 1) : nullptr;
    uint32_t* tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 16u);
    int32_t* cold_grp_idx = hot_only ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + 16u + desc_bytes) : nullptr;
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3u * fa);

    if (cold_count_out != nullptr) *cold_count_out = total_ncold;
    if (cold_idx_out != nullptr) *cold_idx_out = cold_grp_idx;

    // CUDA-Graph-safe compact persistent grid.y (bounded <= 256 for All-TC, <= 64 for Hot-Only):
    // handles any total_ntiles up to max_tiles via grid-strided loop while slashing empty CTAs!
    const int grid_y = hot_only ? (max_tiles < 64 ? max_tiles : 64)
                                : (max_tiles < 256 ? max_tiles : 256);
    const dim3 grid_gu((unsigned) (L.n_ff >> 5), (unsigned) grid_y);
    const dim3 grid_dn((unsigned) (L.n_embd >> 6), (unsigned) grid_y);

    launch_pdl(moe_tc_kq_build_tiles_kernel, dim3(1), dim3(512), 0, s,
               grp_start, n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx,
               (int) cap_groups, max_tiles, min_cnt);

    switch (L.gu_type) {
        case kW64TcQ2K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
        case kW64TcQ3K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ3K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
        case kW64TcQ2_0:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2_0>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
        case kW64TcQ4K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
        case kW64TcQ5K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
#ifdef STRATA_Q6K_EXPERTS
        case kW64TcQ6K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
#endif
        default: return 0;
    }

    if ((mode == 3 || mode == 4 || mode == 7) && L.d_type == kW64TcQ6K) return hot_only ? 4 : 2;

    switch (L.d_type) {
        case kW64TcQ2K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
        case kW64TcQ3K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ3K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
        case kW64TcQ2_0:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2_0>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
        case kW64TcQ4K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
        case kW64TcQ5K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
#ifdef STRATA_Q6K_EXPERTS
        case kW64TcQ6K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
#endif
        default: return 0;
    }
    return hot_only ? 3 : 1;
}

}  // namespace w64_tc_impl

namespace strata::agx::moe_iq {

bool moe_w64_tc_agx_enabled() noexcept {
    return strata::agx::decode_env::moe_w64_tc();
}

bool moe_w64_tc_agx_qwen4_ok(int64_t n_embd) noexcept {
    return moe_w64_tc_agx_enabled() && n_embd <= 4096 && (n_embd % 256) == 0;
}

int moe_w64_tc_agx_try_launch(
    const NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries,
    const void* x_q8_1, void* scratch, float* out,
    bool hot_cold_ok, void* stream,
    const int32_t** cold_count_out, const int32_t** cold_idx_out) {
    if (!moe_w64_tc_agx_enabled()) return 0;
    return w64_tc_impl::launch_moe_w64_tc_kq(
        L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
        cap_groups, cap_entries,
        reinterpret_cast<const block_q8_1*>(x_q8_1), scratch, out,
        hot_cold_ok, static_cast<cudaStream_t>(stream),
        cold_count_out, cold_idx_out);
}

bool moe_sh9_agx_iq3s_enabled() noexcept {
    return strata::agx::decode_env::sh9_iq3s();
}

bool moe_sh9_agx_kscalar_enabled() noexcept {
    return strata::agx::decode_env::decode_moe_kscalar();
}

bool moe_sh9_agx_kscalar_type_ok(int ty) noexcept {
    return strata::agx::moe_sh9_impl::moe_sh9_kscalar_type_ok(ty);
}

int moe_sh9_agx_vec128_mode() noexcept {
    return strata::agx::moe_sh9_impl::moe_sh9_vec128_mode();
}

bool moe_sh9_agx_vec128_type_ok(int ty, int mode) noexcept {
    return strata::agx::moe_sh9_impl::moe_sh9_vec128_type_ok(ty, mode);
}

bool moe_sh9_agx_any_enabled() noexcept {
    return moe_sh9_agx_iq3s_enabled() || moe_sh9_agx_kscalar_enabled() || moe_sh9_agx_vec128_mode() > 0;
}

bool moe_sh9_agx_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                           int exp_mode_val, bool auto_em, bool iq3_sh9_on, bool base_ok) noexcept {
    if (!moe_sh9_agx_any_enabled()) return false;
    if (n_embd != 2048 || n_ff != 512 || !sh9_dev_cc_ok()) return false;
    const bool iq3s = moe_sh9_agx_iq3s_enabled();
    const bool ksc = moe_sh9_agx_kscalar_enabled();
    const int vm = moe_sh9_agx_vec128_mode();
    const bool gu_vec = vm > 0 && moe_sh9_agx_vec128_type_ok(gu_type, vm);
    const bool dn_vec = vm > 0 && moe_sh9_agx_vec128_type_ok(d_type, vm);
    const bool gu_base = strata::agx::moe_sh9_impl::moe_sh9_type_ok(gu_type, iq3s) ||
                         (ksc && moe_sh9_agx_kscalar_type_ok(gu_type)) || gu_vec;
    const bool dn_base = strata::agx::moe_sh9_impl::moe_sh9_type_ok(d_type, iq3s) ||
                         (ksc && moe_sh9_agx_kscalar_type_ok(d_type)) || dn_vec;
    const bool gu_iq = iq3_sh9_on && strata::agx::moe_sh9_impl::moe_sh9_iq_type_ok(gu_type);
    const bool dn_iq = iq3_sh9_on && strata::agx::moe_sh9_impl::moe_sh9_iq_type_ok(d_type);
    const bool types_ok = iq3_sh9_on
        ? ((gu_base || gu_iq) && (dn_base || dn_iq) && (base_ok || iq3s || ksc || gu_vec || dn_vec || gu_iq || dn_iq))
        : (gu_base && dn_base);
    const bool gu_em_auto = (!iq3_sh9_on && iq3s && (gu_type == 21 || gu_type == 22)) ||
                            (ksc && moe_sh9_agx_kscalar_type_ok(gu_type)) || gu_vec || gu_iq;
    const bool dn_em_auto = (!iq3_sh9_on && iq3s && (d_type == 21 || d_type == 22)) ||
                            (ksc && moe_sh9_agx_kscalar_type_ok(d_type)) || dn_vec || dn_iq;
    const bool em_ok = exp_mode_val == 8 || (auto_em && gu_em_auto && dn_em_auto);
    return types_ok && em_ok && iq3_sh9_nt512_ok(iq3_sh9_on || vm > 0);
}

bool moe_sh9_agx_try_grouped(
    const NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries,
    const void* x_q8_1, void* hq_v, float* out,
    const void* sh_gate, const void* sh_up, const void* sh_down,
    void* sh_hq_v, float* sh_out, int sh_ntok, void* stream) {
    if (!moe_sh9_agx_any_enabled()) return false;
    if (L.n_embd != 2048 || L.n_ff != 512 || L.had_block != 0 || L.tail_off != 0 ||
        cap_groups <= 0 || cap_entries <= 0 || sh_ntok < 1 || sh_ntok > 16 ||
        !sh_gate || !sh_up || !sh_down || !sh_hq_v || !sh_out || !sh9_dev_cc_ok()) {
        return false;
    }
    using namespace strata::agx::moe_sh9_impl;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* X = reinterpret_cast<const block_q8_1*>(x_q8_1);
    auto* hq = reinterpret_cast<block_q8_1*>(hq_v);
    const auto* sh_g = reinterpret_cast<const uint8_t*>(sh_gate);
    const auto* sh_u = reinterpret_cast<const uint8_t*>(sh_up);
    const auto* sh_d = reinterpret_cast<const uint8_t*>(sh_down);
    auto* sh_hq = reinterpret_cast<block_q8_1*>(sh_hq_v);
    const dim3 gl_gu((unsigned) (L.n_ff / 32), (unsigned) (cap_groups + 1));
    const size_t sh_gu = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
    const bool iq_en = strata::agx::decode_env::iq3_sh9();
    switch (L.gu_type) {
        case 8:  sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<8>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 10: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<10>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 11: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<11>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 12: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<12>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 13: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<13>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<14>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
#endif
        case 18: sh9_dispatch_gu_pdl(native_gu_fused_iq_sh9_kernel<18, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 21:
            if (iq_en) sh9_dispatch_gu_pdl(native_gu_fused_iq_sh9_kernel<21, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
            else sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<21>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
            break;
        case 22:
            if (iq_en) sh9_dispatch_gu_pdl(native_gu_fused_iq_sh9_kernel<22, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
            else sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<22>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok);
            break;
        case 23: sh9_dispatch_gu_pdl(native_gu_fused_iq_sh9_kernel<23, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 42: sh9_dispatch_gu_pdl(native_gu_fused_sh9_kernel<42>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        default: return false;
    }
    const dim3 gl_dn((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) (cap_groups + 1));
    const size_t sh_dn = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
    switch (L.d_type) {
        case 8:  sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<8>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 10: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<10>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 11: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<11>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 12: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<12>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 13: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<13>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<14>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
#endif
        case 18: sh9_dispatch_dn_pdl(native_down_lds_iq_sh9_kernel<18, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 21:
            if (iq_en) sh9_dispatch_dn_pdl(native_down_lds_iq_sh9_kernel<21, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
            else sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<21>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
            break;
        case 22:
            if (iq_en) sh9_dispatch_dn_pdl(native_down_lds_iq_sh9_kernel<22, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
            else sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<22>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok);
            break;
        case 23: sh9_dispatch_dn_pdl(native_down_lds_iq_sh9_kernel<23, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        case 42: sh9_dispatch_dn_pdl(native_down_lds_sh9_kernel<42>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_sh9_agx_try_routed_gu(
    const NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_tok, int64_t cap_groups,
    const void* x_q8_1, void* hq_v, void* stream) {
    if (moe_sh9_agx_vec128_mode() <= 0 || L.n_embd != 2048 || L.n_ff != 512 || L.tail_off != 0 || !sh9_dev_cc_ok()) {
        return false;
    }
    using namespace strata::agx::moe_sh9_impl;
    if (!moe_sh9_vec128_type_ok(L.gu_type, moe_sh9_vec128_mode())) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 gl_gu((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
    const size_t sh_gu = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
    Sh9GuKernelFn fn = nullptr;
    switch (L.gu_type) {
        case 11: fn = native_gu_fused_sh9_vec128_kernel<11, false>; break;
        case 18: fn = native_gu_fused_sh9_vec128_kernel<18, false>; break;
        case 21: fn = native_gu_fused_sh9_vec128_kernel<21, false>; break;
        case 22: fn = native_gu_fused_sh9_vec128_kernel<22, false>; break;
        case 23: fn = native_gu_fused_sh9_vec128_kernel<23, false>; break;
        default: return false;
    }
    sh9_vec128_gu_carveout_once();
    sh9_launch_pdl_raw(fn, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok,
                       reinterpret_cast<const block_q8_1*>(x_q8_1), L, reinterpret_cast<block_q8_1*>(hq_v),
                       (const uint8_t*) nullptr, (const uint8_t*) nullptr, (block_q8_1*) nullptr, 0);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_sh9_agx_try_routed_down(
    const NativeExpertLayout& L,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, int64_t cap_groups,
    const void* hq_v, float* out, void* stream) {
    if (moe_sh9_agx_vec128_mode() <= 0 || L.n_embd != 2048 || L.n_ff != 512 || L.tail_off != 0 || !sh9_dev_cc_ok()) {
        return false;
    }
    using namespace strata::agx::moe_sh9_impl;
    if (!moe_sh9_vec128_type_ok(L.d_type, moe_sh9_vec128_mode())) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 gl_dn((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
    const size_t sh_dn = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
    Sh9DnKernelFn fn = nullptr;
    switch (L.d_type) {
        case 11: fn = native_down_lds_sh9_vec128_kernel<11, false>; break;
        case 18: fn = native_down_lds_sh9_vec128_kernel<18, false>; break;
        case 21: fn = native_down_lds_sh9_vec128_kernel<21, false>; break;
        case 22: fn = native_down_lds_sh9_vec128_kernel<22, false>; break;
        case 23: fn = native_down_lds_sh9_vec128_kernel<23, false>; break;
        default: return false;
    }
    sh9_launch_pdl_raw(fn, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst,
                       reinterpret_cast<const block_q8_1*>(hq_v), L, out,
                       (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_nc8_agx_try_gu(
    const NativeExpertLayout& L,
    unsigned gy, int64_t cap_groups,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_tok, const void* x_q8_1,
    float* gate, float* up, void* stream) {
    if (!strata::agx::decode_env::moe_nc8() || strata::agx::decode_env::moe_nc8_down_only()) return false;
    if (L.had_block != 0 || L.n_embd != 2048 || L.n_ff != 512) return false;
    const dim3 ggu(gy, (unsigned) cap_groups);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* X = reinterpret_cast<const block_q8_1*>(x_q8_1);
    switch (L.gu_type) {
        case 8:  launch_gu_nc8<8>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 10: launch_gu_nc8<10>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 11: launch_gu_nc8<11>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 12: launch_gu_nc8<12>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 13: launch_gu_nc8<13>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: launch_gu_nc8<14>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
#endif
        case 18: launch_gu_nc8<18>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: launch_gu_nc8<21>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 22: launch_gu_nc8<22>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 23: launch_gu_nc8<23>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 42: launch_gu_nc8<42>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_nc8_agx_try_down(
    const NativeExpertLayout& L,
    unsigned gd, int64_t cap_groups,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* ent_dst, const void* hq_v, float* out, void* stream) {
    if (!strata::agx::decode_env::moe_nc8() && !strata::agx::decode_env::moe_nc8_down_only()) return false;
    if (L.had_block != 0 || L.n_embd != 2048 || L.n_ff != 512) return false;
    const dim3 gd3(gd, (unsigned) cap_groups);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* hq = reinterpret_cast<const block_q8_1*>(hq_v);
    switch (L.d_type) {
        case 8:  launch_down_nc8<8>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 10: launch_down_nc8<10>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 11: launch_down_nc8<11>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 12: launch_down_nc8<12>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 13: launch_down_nc8<13>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: launch_down_nc8<14>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#endif
        case 18: launch_down_nc8<18>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: launch_down_nc8<21>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: launch_down_nc8<22>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 23: launch_down_nc8<23>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 42: launch_down_nc8<42>(gd3, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::moe_iq

#endif  // !__HIPCC__
#endif  // STRATA_AGX_EXT
