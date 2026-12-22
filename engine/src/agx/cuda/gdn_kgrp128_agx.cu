// engine/src/agx/cuda/gdn_kgrp128_agx.cu - Lane A GDN TC vec128, NP<3 skip & BF16OUT sidecar.
//
// Standalone -rdc=false CUDA sidecar TU (0 new __global__ kernels in upstream kernels.cu / gdn_tc.cuh).
// Transplants verified kernels from Strata-AGX main (977aa8f6c):
//   - gdn_tc_prep_conv_vec128_kernel<NP, QKV_BF16> (__launch_bounds__(256, 2), 0 spills)
//   - gdn_tc_scan_8c_vec128_kernel<NTL, NP, Y_F16> (NP<3 skip + NaN-preserving [-65504, 65504] FP16 clamp)
//   - gdn_conv_v_kernel<QKV_BF16> + gdn_conv_hist_bf16_kernel + gdn_conv_hist_kernel
//   - gdn_out_norm_vec4_kernel<Y_F16, Z_BF16> + gdn_out_norm_typed_fallback_kernel
//
// Mandatory precision clamp: T < 256 strictly forces eff_np = 3 and want_y_f16 = false (0-ULP / KL=0.0).
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff).

#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/gdn_probe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::agx::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int HK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int HV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int VPK = HV / HK;
constexpr int GCH = 32;
constexpr int GSB = 32;
constexpr int GTP = GCH + 1;
constexpr int CONVW_V_TOK = 16;
constexpr int GDN_NORM_MT = 4;
constexpr int kGdnTcMin = 64;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ void gdn_cp16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
#else
    (void) smem; (void) gmem;
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void gdn_cp_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GDN_TC_SM80 1
#else
#define STRATA_GDN_TC_SM80 0   // device code for older cards: the wrappers trap (gdn_rec_tc never launches there)
#endif

constexpr int GTC_KP = S + 8;     // f16 k / q rows: a 272-B stride puts the 8 rows of a ldmatrix 8x8 on 8 distinct 16-B lanes
constexpr size_t kTcPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_AGX_GDN_CP_ASYNC 0
#else
#define STRATA_AGX_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_AGX_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
constexpr int GTC_VP = S + 4;     // f32 v rows: lane (gid, tig) reads word 264 tig + gid, 32 distinct banks
constexpr int GTC_PP = GCH + 8;   // f16 T / P rows: an 80-B stride, 8 rows on distinct 16-B lanes
constexpr int GTC_CW = S / 16;    // consumer warps a block: 16 value columns each
// dynamic shared memory a block, two buffers each: k / q hi / lo, v, (z), T hi / lo, P hi / lo, the token scalars
// (beta, exp(gamma), exp(gL - gamma), gamma) as float4, (the norm's o^2 partials), T's scale 2^-et: 124,944 B
// without the fused norm, 160,784 with it (the 166,912 opt-in of GA100)
template <bool NORM>
constexpr size_t kTcScanSmem = 2 * (4 * GCH * GTC_KP * 2 + GCH * GTC_VP * 4 + (NORM ? GCH * GTC_VP * 4 : 0) +
                                    4 * GCH * GTC_PP * 2 + GCH * 16 + (NORM ? GCH * GTC_CW * 4 : 0)) + 16;
static_assert(kTcScanSmem<false> == 124944 && kTcScanSmem<true> == 160784, "gdn_tc.cuh: the shared-memory plan");
// SPLIT (the 99-KB cards: sm_86 / sm_89 / sm_120): only k / q hi / lo and the token scalars stay double-buffered; v, T and P
// (one buffer) are staged for the next chunk after this chunk's last read of them, so that load overlaps the state update:
// 97,808 B against the 101,376 B opt-in of those cards (the full plan needs 124,944)
constexpr size_t kTcScanSmemSplit = 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + 16;
static_assert(kTcScanSmemSplit == 97808, "gdn_tc.cuh: the split shared-memory plan");
// + the fused output norm's partial sums of squares [GTC_CW warps][GCH tokens] (SPLIT only): 98,832 B
constexpr size_t kTcScanSmemSplitNorm = kTcScanSmemSplit + GTC_CW * GCH * 4;
static_assert(kTcScanSmemSplitNorm == 98832, "gdn_tc.cuh: the split + norm shared-memory plan");
// 8-column-per-warp transposed split plan (16 warps a head, NTL tiles of GTC_CW8 / NTL warps): at NTL = 4, 4 x HV blocks
// of 4 warps (128 threads, 32 columns a block) fill all 4 SM sub-partitions on 128 SMs (512 active TC pipes vs 256 for
// NTL = 2 or 2-warp NTL = 4).  v only stages S / NTL columns (+ 8 float pad for 16-B cp.async and 0-conflict LDS.64),
// plus 2 x 3 x (GTC_CW8 / NTL) floats for lockstep warp-pair max reduction (identical es / ey / ed to 16-col warps).
constexpr int GTC_CW8 = S / 8;
template <int NTL>
constexpr int kGtcVp8 = S / NTL + 8;
template <int NTL>
constexpr size_t kTcScan8cSmemSplit =
    2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * kGtcVp8<NTL> * 4 + 4 * GCH * GTC_PP * 2 + 16 + 2 * 3 * (GTC_CW8 / NTL) * 4;
static_assert(kTcScan8cSmemSplit<4> == 86128, "gdn_tc.cuh: the 8c split shared-memory plan");
// Compact NP=1 SMEM plan: omits unused kl/ql/tl/pl and warp-pair max scratch (46,096 B at NTL=4, 44,048 B at NTL=8 ->
// 2 blocks/SM fit inside 99 KiB on sm_120, allowing 256 CTAs at NTL=8 to execute in a single wave across all 170 SMs).
template <int NTL, int NP>
constexpr size_t kTcScan8cSmem =
    (NP == 1)
        ? (2 * (2 * GCH * GTC_KP * 2 + GCH * 16) + GCH * kGtcVp8<NTL> * 4 + 2 * GCH * GTC_PP * 2 + 16)
        : kTcScan8cSmemSplit<NTL>;
static_assert(kTcScan8cSmem<4, 1> == 46096 && kTcScan8cSmem<8, 1> == 44048, "gdn_tc.cuh: compact NP=1 8c SMEM plan");
// the prep's scratch for a super-block (gdn_tc_scratch, one a device, 60.3 MB): the T images x 2^et as
// [chunk][vh][2: hi, lo][GCH][GCH] f16 and their scales 2^-et as [chunk][vh], the token scalars as float4
// [chunk][vh][GCH], the k and q images x 2^8 as [chunk][qh][4: k hi, k lo, q hi, q lo][GCH][S] and the P images x 2^8
// as [chunk][vh][2: hi, lo][GCH][GCH] - every row a multiple of 16 B, so the scan stages all of it by cp.async
constexpr int GTC_NB = GSB / GCH;
struct GtcScratch {
    uint16_t* ti;
    float* te;
    float4* sc;
    uint16_t* kq;
    uint16_t* pi;
};
constexpr size_t kTcTiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2, kTcTeBytes = (size_t) GTC_NB * HV * 4,
                 kTcScBytes = (size_t) GTC_NB * HV * GCH * 16, kTcKqBytes = (size_t) GTC_NB * HK * 4 * GCH * S * 2,
                 kTcPiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2;
// the frozen total is Flash-Next's (HK 16, HV 48); any other shape is sized by the formulas above
static_assert(HV != 48 || HK != 16 || kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes == 60305408, "gdn_tc.cuh: the scratch plan");
// allocated on first use and kept, as gdn_chunk_scratch (kernels.cu); ti == nullptr when the card had no room
GtcScratch gdn_tc_scratch() {
    static unsigned char* bufs[64] = {};
    GtcScratch r = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
    if (bufs[dev] == nullptr && cudaMalloc((void**) &bufs[dev], kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes) != cudaSuccess) {
        cudaGetLastError();
        bufs[dev] = nullptr;
        return r;
    }
    unsigned char* p = bufs[dev];
    r.ti = reinterpret_cast<uint16_t*>(p);
    r.te = reinterpret_cast<float*>(p + kTcTiBytes);
    r.sc = reinterpret_cast<float4*>(p + kTcTiBytes + kTcTeBytes);
    r.kq = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes);
    r.pi = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes);
    return r;
}

// the warp's largest of non-negative floats: their bits order as unsigned integers, so one redux.sync (sm_80).  Under
// the full mask: __activemask() does not reconverge the warp (CUDA guide), and the first call of the scan follows a
// lane-divergent branch (the L2 prefetch of tokens past the end, in the chunk two before the end whenever
// 0 < T - f_t0 < 32), so with it the lanes could reduce under a partial mask and disagree on es.  The harness build
// happened to close that branch (BSYNC) before the REDUX.MAX; the engine's build is a separate compile that nothing
// checks.  The kernel has no early return, so the full mask costs no reconvergence code.
__device__ __forceinline__ float gtc_warp_max(float v) {
#if STRATA_GDN_TC_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ float gtc_pow2(int e) { return __int_as_float((e + 127) << 23); }   // 2^e, |e| < 127
// the power of two that puts m = max |x| >= 0 in [2^14, 2^15): f16 hi never overflows (65504) and the low part of
// every entry within 2^-17 of the max stays normal; clamped so that the compensating powers stay far from f32's range
__device__ __forceinline__ int gtc_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}


// ---- the tensor-core wrappers (PTX ISA "Matrix Fragments": lane = 4 gid + tig)
//   m16n8k16 f16: A a0 = (row gid, cols 2tig, 2tig+1) a1 = (gid+8, ..) a2 = (gid, 2tig+8..) a3 = (gid+8, 2tig+8..);
//                 B b0 = (k 2tig, 2tig+1; n gid) b1 = (k 2tig+8..; n gid); C/D c0 = (gid, 2tig) c1 = (gid, 2tig+1)
//                 c2 = (gid+8, 2tig) c3 = (gid+8, 2tig+1) - so two adjacent C tiles ARE the next product's A fragment
//   ldmatrix m8n8.x4.b16: lanes 8m..8m+7 give the row addresses of matrix m; a lane gets (row gid, cols 2tig, 2tig+1)
//                 of each matrix (the lower column in the low half), or with .trans (rows 2tig, 2tig+1; col gid)
__device__ __forceinline__ void gtc_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if STRATA_GDN_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
#if STRATA_GDN_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if STRATA_GDN_TC_SM80
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1; __trap();
#endif
}
// the three passes of a split product, small terms first (as qsa_select.cu): lo.hi, hi.lo, hi.hi
__device__ __forceinline__ void gtc_mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                             uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
__device__ __forceinline__ uint32_t gtc_movm_trans(uint32_t x) {
#if STRATA_GDN_TC_SM80
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}
// transposed pass order matching gtc_mma3_f16 bit-for-bit: B_lo.A_hi (= S_lo.K_hi), B_hi.A_lo (= S_hi.K_lo), B_hi.A_hi (= S_hi.K_hi)
__device__ __forceinline__ void gtc_mma3_f16_t(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                               uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
// NP (experiment, STRATA_GDN_TC split kernels only): 3 = every product on the three passes above (the default); 2 = only the products
// that reach the OUTPUT alone (q.S and D.P) on one pass, the state's products (k.S, Y.T, the update) on three; 1 = every product on one pass
// (hi.hi, plain f16 operands as the gfx11 WMMA path).  A single-pass product does not read its B operand's lo image.
template <int NP>
__device__ __forceinline__ void gtc_mmaN(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                         uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    if constexpr (NP == 3) {
        gtc_mma_f16(c, al, bh0, bh1);
        gtc_mma_f16(c, ah, bl0, bl1);
    } else if constexpr (NP == 2) {
        gtc_mma_f16(c, al, bh0, bh1);
    }
    gtc_mma_f16(c, ah, bh0, bh1);
}
// x0, x1 -> packed f16 hi (x0 in the low half) and lo = f16(x - hi): x - hi is exact in f32 (hi carries x's exponent)
__device__ __forceinline__ void gtc_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}
// four consecutive elements of an f16 hi-only row from a float4 x scale (for NP == 1)
__device__ __forceinline__ void gtc_hi_store4(uint16_t* hi, float4 v, float scale) {
    const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
    const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
    *reinterpret_cast<uint2*>(hi) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                               *reinterpret_cast<const uint32_t*>(&h1));
}
// four consecutive elements of an f16 hi / lo row from a float4 x scale (an 8-byte store each)
__device__ __forceinline__ void gtc_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gtc_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    gtc_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}
// a float4 from shared memory the compiler does not keep: the per-token scalars are read in three phases of a chunk,
// a component each, and kept across them they cost 24 registers a thread
__device__ __forceinline__ float4 gtc_lds128(const float4* p) {
    float4 v;
#if STRATA_GDN_TC_SM80
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}
// ---- the products of a chunk, a warp each (the self-test of gdn_rec_parity --selftest-frag runs them one by one)
// X^T = S^T K^T and QS^T = S^T Q^T: A = the state fragments x sA (= 2^es) split in f16 hi / lo just in time per k16-step
// (tiles 2kk and 2kk + 1 of S^T are that step's A fragment), B = the f16 hi / lo images of k and q ([GCH][GTC_KP] in
// shared memory, rows = tokens) by ldmatrix: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's
// row is token 8 n-tile + (lane & 7).  The accumulators come out as 2^(8 + es) times the products.  2 x 96 mma.
template <int NPK = 3, int NPQ = 3>
__device__ __forceinline__ void gtc_prod_state(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                               const uint16_t* qh, const uint16_t* ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(s[2 * kk][0] * sA, s[2 * kk][1] * sA, ah[0], al[0]);
        gtc_split_f16x2(s[2 * kk][2] * sA, s[2 * kk][3] * sA, ah[1], al[1]);
        gtc_split_f16x2(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        gtc_split_f16x2(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * GTC_KP + 16 * kk;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4(bh, kh + o);
            if constexpr (NPK == 3) gtc_ldsm_x4(bl, kl + o);
            gtc_mmaN<NPK>(xt[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPK>(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            gtc_ldsm_x4(bh, qh + o);
            if constexpr (NPQ == 3) gtc_ldsm_x4(bl, ql + o);
            gtc_mmaN<NPQ>(qs[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPQ>(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}


__device__ __forceinline__ float4 gtc_load_qkv4_bf16(const uint16_t* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    auto u16_to_f32 = [](uint32_t u16) -> float {
        return __uint_as_float(u16 << 16);
    };
    return make_float4(u16_to_f32(v.x & 0xFFFFu), u16_to_f32(v.x >> 16),
                       u16_to_f32(v.y & 0xFFFFu), u16_to_f32(v.y >> 16));
}
// STRATA_QWEN4_PF_GDN_FUSE=1 (opt-in, default 0):
// Fused conv4 + SiLU + L2 norm for Q and K directly into gdn_tc_prep_kernel's SMEM + kq images:
// - Eliminates all Q/K writes to hbuf in gdn_conv_w and all Q/K reads from hbuf in gdn_tc_prep (-32 KB/tok DRAM)
// - Exact same lane layout (4 channels/lane) and warp_sum/fmaf/rsqrtf reduction order as gdn_conv_w_kernel (0-ULP)
// - Computes FP16 hi/lo split once per float4 and writes both SMEM im and global kq (halves split work)
// - Templated on <NP_PREP, QKV_BF16>: skips unused ql/pl (NP=2) and kl/tl (NP=1) writes; reads BF16 qkv when QKV_BF16=true.

// Opt-in STRATA_GDN_TC_VEC128=1 vectorized prep_conv kernel (default=0, sm_80+):
//   - Vectorizes kq global writes (STG.64 -> STG.128 via LDS.128 from SMEM im).
//   - Stages 8-row hi/lo tiles of P and T in the unused gsm gap (between sa and skk, 0 extra SMEM)
//     to replace 128 scalar STG.U16 writes with 16 coalesced LDS.128 + STG.128 writes.
//   - Templated on <NP_PREP, QKV_BF16>: NP_PREP=2 skips unused ql/pl global writes; NP_PREP=1 skips all lo writes + 1-pass Gram.
//   - Preserves bit-exact FP32/FP16 arithmetic against gdn_tc_prep_conv_kernel<NP_PREP, QKV_BF16> (0-ULP, STK == 0).
template <int NP_PREP = 3, bool QKV_BF16 = false>
__global__ void __launch_bounds__(256, 2) gdn_tc_prep_conv_vec128_kernel(const float* __restrict__ hist,
                                                                      const float* __restrict__ qkv,
                                                                      const float* __restrict__ conv_w,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      uint16_t* __restrict__ ti, float* __restrict__ te,
                                                                      float4* __restrict__ sc, uint16_t* __restrict__ kq,
                                                                      uint16_t* __restrict__ pi, int64_t t0, int64_t T,
                                                                      float l2eps) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [VPK][GCH][GTP]  A, then T below the diagonal

    constexpr size_t kSaEndF = ((size_t) VPK * GCH * GTP + 3u) & ~size_t{3u};
    constexpr size_t kWbufU16PerWarp = 2u * 8u * (size_t) GCH;   // 1,024 B/warp (hi[8][32] + lo[8][32])
    static_assert(kSaEndF * sizeof(float) + (size_t) (2 * VPK) * kWbufU16PerWarp * sizeof(uint16_t) <=
                      (size_t) 4 * GCH * GTC_KP * sizeof(uint16_t),
                  "gdn_tc_prep_conv_vec128_kernel: staging buffer must fit before skk");

    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        const int64_t tb = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - tb);
        const int is_k = warp >> 2;
        const int lt0 = (warp & 3) * 8;
        const int r = lane * 4;
        const int c0 = (is_k ? (HK + qh) : qh) * S + r;
        uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
        const int im_plane = is_k ? 0 : 2;
        uint16_t* im_hi_base = im + im_plane * GCH * GTC_KP;
        uint16_t* im_lo_base = im + (im_plane + 1) * GCH * GTC_KP;
        uint16_t* gl_hi_base = img + im_plane * GCH * S;
        uint16_t* gl_lo_base = img + (im_plane + 1) * GCH * S;
        const bool write_gl_lo = (NP_PREP == 3) || (NP_PREP == 2 && is_k != 0);
        if (lt0 >= n) {
            const int r_pair = lane >> 4;
            const int q16 = lane & 15;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int dt2 = 0; dt2 < 8; dt2 += 2) {
                const int lt = lt0 + dt2 + r_pair;
                reinterpret_cast<uint4*>(im_hi_base + lt * GTC_KP)[q16] = z4;
                if constexpr (NP_PREP >= 2) reinterpret_cast<uint4*>(im_lo_base + lt * GTC_KP)[q16] = z4;
                reinterpret_cast<uint4*>(gl_hi_base + lt * S)[q16] = z4;
                if (write_gl_lo) reinterpret_cast<uint4*>(gl_lo_base + lt * S)[q16] = z4;
            }
        } else {
            float wr[4][4];
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const float4 w4 = *reinterpret_cast<const float4*>(conv_w + (c0 + ii) * 4);
                wr[ii][0] = w4.x; wr[ii][1] = w4.y; wr[ii][2] = w4.z; wr[ii][3] = w4.w;
            }
            const uint16_t* qkv_bf = reinterpret_cast<const uint16_t*>(qkv);
            auto load_in = [&](int64_t gt) -> float4 {
                if (gt >= 0) {
                    if constexpr (QKV_BF16) return gtc_load_qkv4_bf16(qkv_bf + gt * C + c0);
                    else return *reinterpret_cast<const float4*>(qkv + gt * C + c0);
                }
                return make_float4(hist[(c0 + 0) * 3 + (int) (gt + 3)], hist[(c0 + 1) * 3 + (int) (gt + 3)],
                                   hist[(c0 + 2) * 3 + (int) (gt + 3)], hist[(c0 + 3) * 3 + (int) (gt + 3)]);
            };
            float4 p0 = load_in(tb + lt0 - 3);
            float4 p1 = load_in(tb + lt0 - 2);
            float4 p2 = load_in(tb + lt0 - 1);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int lt = lt0 + dt;
                uint2 hi2 = make_uint2(0u, 0u), lo2 = make_uint2(0u, 0u);
                if (lt < n) {
                    const float4 x = QKV_BF16 ? gtc_load_qkv4_bf16(qkv_bf + (tb + lt) * C + c0)
                                              : *reinterpret_cast<const float4*>(qkv + (tb + lt) * C + c0);
                    const float xv[4] = {x.x, x.y, x.z, x.w};
                    const float a0[4] = {p0.x, p0.y, p0.z, p0.w};
                    const float a1[4] = {p1.x, p1.y, p1.z, p1.w};
                    const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
                    float o[4];
                    float sq = 0.0f;
#pragma unroll
                    for (int ii = 0; ii < 4; ++ii) {
                        const float sv = a0[ii] * wr[ii][0] + a1[ii] * wr[ii][1] + a2[ii] * wr[ii][2] + xv[ii] * wr[ii][3];
                        o[ii] = sv / (1.0f + __expf(-sv));
                        sq = fmaf(o[ii], o[ii], sq);
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
                    const float rn = rsqrtf(sq + l2eps);
                    const float s256 = 256.0f;
                    if constexpr (NP_PREP == 1) {
                        const __half2 h0 = __floats2half2_rn((o[0] * rn) * s256, (o[1] * rn) * s256);
                        const __half2 h1 = __floats2half2_rn((o[2] * rn) * s256, (o[3] * rn) * s256);
                        hi2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                         *reinterpret_cast<const uint32_t*>(&h1));
                    } else {
                        uint32_t h0, l0, h1, l1;
                        gtc_split_f16x2((o[0] * rn) * s256, (o[1] * rn) * s256, h0, l0);
                        gtc_split_f16x2((o[2] * rn) * s256, (o[3] * rn) * s256, h1, l1);
                        hi2 = make_uint2(h0, h1);
                        lo2 = make_uint2(l0, l1);
                    }
                    p0 = p1; p1 = p2; p2 = x;
                }
                *reinterpret_cast<uint2*>(im_hi_base + lt * GTC_KP + r) = hi2;
                if constexpr (NP_PREP >= 2) *reinterpret_cast<uint2*>(im_lo_base + lt * GTC_KP + r) = lo2;
            }
            __syncwarp();
            // Flush 8 rows of hi/lo to global kq using 16-byte LDS.128 -> STG.128.
            const int r_pair = lane >> 4;
            const int q16 = lane & 15;
#pragma unroll
            for (int dt2 = 0; dt2 < 8; dt2 += 2) {
                const int lt = lt0 + dt2 + r_pair;
                const uint4 hv = reinterpret_cast<const uint4*>(im_hi_base + lt * GTC_KP)[q16];
                reinterpret_cast<uint4*>(gl_hi_base + lt * S)[q16] = hv;
                if (write_gl_lo) {
                    const uint4 lv = reinterpret_cast<const uint4*>(im_lo_base + lt * GTC_KP)[q16];
                    reinterpret_cast<uint4*>(gl_lo_base + lt * S)[q16] = lv;
                }
            }
        }
    }
    __syncthreads();
    {
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], bh[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            if constexpr (NP_PREP == 1) {
                gtc_mma_f16(c[0], ah, bh[0], bh[1]);
                gtc_mma_f16(c[1], ah, bh[2], bh[3]);
            } else {
                uint32_t al[4], bl[4];
                gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
                gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
                gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), ii = 16 * np + 8 * jj + 2 * tig + (q & 1);
                g[t * GTP + ii] = ii <= t ? c[jj][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const float b = i < n ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV + vh] : 0.0f;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    uint16_t* w_hi = reinterpret_cast<uint16_t*>(gsm + kSaEndF) + (size_t) warp * kWbufU16PerWarp;
    uint16_t* w_lo = w_hi + 8 * GCH;
    const int sr = lane >> 2;
    const int sq4 = lane & 3;
    if (warp >= VPK) {
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int tb8 = 0; tb8 < GCH; tb8 += 8) {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int t = tb8 + rr;
                const float gt = __shfl_sync(0xffffffffu, gam, t);
                const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
                const __half hi = __float2half_rn(p);
                w_hi[rr * GCH + i] = __half_as_ushort(hi);
                if constexpr (NP_PREP == 3) {
                    w_lo[rr * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
                }
            }
            __syncwarp();
            const uint4 vh4 = reinterpret_cast<const uint4*>(w_hi + sr * GCH)[sq4];
            reinterpret_cast<uint4*>(Ph + (tb8 + sr) * GCH)[sq4] = vh4;
            if constexpr (NP_PREP == 3) {
                const uint4 vl4 = reinterpret_cast<const uint4*>(w_lo + sr * GCH)[sq4];
                reinterpret_cast<uint4*>(Pl + (tb8 + sr) * GCH)[sq4] = vl4;
            }
            __syncwarp();
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int tb8 = 0; tb8 < GCH; tb8 += 8) {
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int t = tb8 + rr;
            const float x = tv[t] * sT;
            const __half hi = __float2half_rn(x);
            w_hi[rr * GCH + i] = __half_as_ushort(hi);
            if constexpr (NP_PREP >= 2) {
                w_lo[rr * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
            }
        }
        __syncwarp();
        const uint4 vh4 = reinterpret_cast<const uint4*>(w_hi + sr * GCH)[sq4];
        reinterpret_cast<uint4*>(Th + (tb8 + sr) * GCH)[sq4] = vh4;
        if constexpr (NP_PREP >= 2) {
            const uint4 vl4 = reinterpret_cast<const uint4*>(w_lo + sr * GCH)[sq4];
            reinterpret_cast<uint4*>(Tl + (tb8 + sr) * GCH)[sq4] = vl4;
        }
        __syncwarp();
    }
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
}

template <int NP_X = 3, int NP_Q = 3>
__device__ __forceinline__ void gtc_prod_state_8c(const float (&s)[8][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                                  const uint16_t* qh, const uint16_t* ql, float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * GTC_KP + 16 * kk;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, kh + o);
            if constexpr (NP_X == 3) {
                gtc_ldsm_x4(al, kl + o);
                gtc_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(x[mt], ah, bh0, bh1);
            }
            gtc_ldsm_x4(ah, qh + o);
            if constexpr (NP_Q == 3) {
                gtc_ldsm_x4(al, ql + o);
                gtc_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(qs[mt], ah, bh0, bh1);
            }
        }
    }
}
template <bool SKIP, int NP_P = 3>
__device__ __forceinline__ void gtc_prod_dt_8c(const float (&dt)[2][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                               float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_P == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_P == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * GTC_PP + 16 * ks;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, ph + o);
            if constexpr (NP_P == 3) {
                gtc_ldsm_x4(al, pl + o);
                gtc_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(ot[mt], ah, bh0, bh1);
            }
        }
    }
}
template <int NP_S = 3>
__device__ __forceinline__ void gtc_update_state_8c(float (&s)[8][4], const float (&dd)[2][4], const uint16_t* kh,
                                                    const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_S == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_S == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < S / 16; ++mt) {
            const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4_trans(ah, kh + o);
            if constexpr (NP_S == 3) {
                gtc_ldsm_x4_trans(al, kl + o);
                gtc_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(s[mt], ah, bh0, bh1);
            }
        }
    }
}

template <int NTL = 4, int NP = 3, bool Y_F16 = false>
__global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, (NP == 1 && NTL >= 8) ? 2 : 1)
gdn_tc_scan_8c_vec128_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                             const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                             const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    static_assert(GTC_CW8 % NTL == 0, "gdn_tc_scan_8c_vec128_kernel: tiles of whole warps");
    constexpr int NW = GTC_CW8 / NTL;
    static_assert(NW >= 2 && (NW % 2) == 0, "gdn_tc_scan_8c_vec128_kernel: paired warps for 16-column scale parity");
    constexpr int NT = NW * 32;
    constexpr int VP = kGtcVp8<NTL>;
    static_assert((4 * GCH * S / 8) % NT == 0 && (GCH * (S / NTL) / 4) % NT == 0 && (2 * GCH * GCH / 8) % NT == 0,
                  "gdn_tc_scan_8c_vec128_kernel: even cp.async staging");
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][GCH][GTC_KP]
    uint16_t* kl = (NP == 1) ? nullptr : (kh + 2 * GCH * GTC_KP);
    uint16_t* qh = (NP == 1) ? (kh + 2 * GCH * GTC_KP) : (kl + 2 * GCH * GTC_KP);
    uint16_t* ql = (NP == 1) ? nullptr : (qh + 2 * GCH * GTC_KP);
    float* sv = reinterpret_cast<float*>((NP == 1 ? qh : ql) + 2 * GCH * GTC_KP);   // [GCH][VP]  v (single-buffered, SPLIT)
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + GCH * VP);          // [GCH][GTC_PP]
    uint16_t* tl = (NP == 1) ? nullptr : (th + GCH * GTC_PP);
    uint16_t* ph = (NP == 1) ? (th + GCH * GTC_PP) : (tl + GCH * GTC_PP);
    uint16_t* pl = (NP == 1) ? nullptr : (ph + GCH * GTC_PP);
    float4* sc = reinterpret_cast<float4*>((NP == 1 ? ph : pl) + GCH * GTC_PP);     // [2][GCH]
    float* ste = reinterpret_cast<float*>(sc + 2 * GCH);                // [2] (+ 2 pad floats for 16-B align)
    float* smax = (NP == 1) ? nullptr : (ste + 4);                      // [2][3][NW]  warp-pair max scratch (es, ey, ed)
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const bool odd_t = (tig & 1) != 0;
    const size_t rs = (size_t) HV * S;
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
            constexpr int kPerImg = GCH * S / 8 / NT;
            constexpr int kRowStep = NT / (S / 8);
            const int m_t0 = tid / (S / 8), m_r = (tid % (S / 8)) * 8;
            if constexpr (NP == 1) {
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = (im == 0 ? kh : qh) + b * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) (im * 2) * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            } else {
                int n_im = 4;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    if constexpr (NP == 2) { if (im == 3) continue; }
                    uint16_t* dst_im = kh + (im * 2 + b) * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), c4 = p % (S / NTL / 4);
                const int r = c4 * 4;
                const int dst_r = (NTL == 4) ? ((c4 ^ (((t >> 3) & 1) << 2)) * 4) : r;
                float* dst = sv + t * VP + dst_r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if constexpr (NP == 1) {
#pragma unroll
                for (int m = 0; m < GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, t = pc / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = (((int64_t) ch * HV + vh) * 2 * GCH + t) * GCH + i;
                    const int dst = t * GTC_PP + i;
                    gdn_cp16(reinterpret_cast<float*>(th + dst), reinterpret_cast<const float*>(tig_ + src));
                    gdn_cp16(reinterpret_cast<float*>(ph + dst), reinterpret_cast<const float*>(pig + src));
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                    const int dst = t * GTC_PP + i;
                    if (im == 0 || NP >= 2) gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                    if (im == 0 || NP == 3) gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
                }
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 8 * warp;
    const int ca = cb + c0;
    const size_t col_vec_off = (size_t) vh * S + (size_t) ca + (size_t) (4 * (tig >> 1));
    // Prologue: 8 coalesced LDG.128 per lane + 2-lane warp shuffle (replaces 32 scalar LDG.32).
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const size_t r_row = (size_t) (16 * kk + gid + (odd_t ? 8 : 0));
        const float4 v4 = *reinterpret_cast<const float4*>(state + r_row * rs + col_vec_off);
        const float send_a = odd_t ? v4.x : v4.z;
        const float send_b = odd_t ? v4.y : v4.w;
        const float recv_a = __shfl_xor_sync(0xffffffffu, send_a, 1);
        const float recv_b = __shfl_xor_sync(0xffffffffu, send_b, 1);
        s[kk][0] = odd_t ? recv_a : v4.x;
        s[kk][1] = odd_t ? recv_b : v4.y;
        s[kk][2] = odd_t ? v4.z : recv_a;
        s[kk][3] = odd_t ? v4.w : recv_b;
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        auto pair_max = [&](int slot, float wmax) {
            if constexpr (NP == 1) {
                (void) slot;
                return wmax;
            } else {
                float* row = smax + (b * 3 + slot) * NW;
                if (lane == 0) row[warp] = wmax;
                __syncthreads();
                return fmaxf(row[warp & ~1], row[warp | 1]);
            }
        };
        gdn_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * GCH * GTC_KP);
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = (NP == 1) ? nullptr : (ql + b * GCH * GTC_KP);
        const float4* bsc = sc + b * GCH;
        // (a) X = K . S and QS = Q . S
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = gtc_scale_exp(pair_max(0, gtc_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);
        // (b) Y = beta_i (V - e'_i X), 0-conflict LDS.128 on XOR-swizzled sv[GCH][VP] for NTL == 4
        const float eS = gtc_pow2(-(8 + es));
        float y[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gtc_lds128(bsc + t0_), s1 = gtc_lds128(bsc + t1_);
            float2 v0, v1;
            if constexpr (NTL == 4) {
                const int tr = odd_t ? t1_ : t0_;
                const int c4_swz = (2 * warp + (tig >> 1)) ^ (((tr >> 3) & 1) << 2);
                const float4 v4 = *reinterpret_cast<const float4*>(sv + tr * VP + (c4_swz << 2));
                const float sa_v = odd_t ? v4.x : v4.z;
                const float sb_v = odd_t ? v4.y : v4.w;
                const float ra_v = __shfl_xor_sync(0xffffffffu, sa_v, 1);
                const float rb_v = __shfl_xor_sync(0xffffffffu, sb_v, 1);
                v0 = odd_t ? make_float2(ra_v, rb_v) : make_float2(v4.x, v4.y);
                v1 = odd_t ? make_float2(v4.z, v4.w) : make_float2(ra_v, rb_v);
            } else {
                v0 = *reinterpret_cast<const float2*>(sv + t0_ * VP + c0 + 2 * tig);
                v1 = *reinterpret_cast<const float2*>(sv + t1_ * VP + c0 + 2 * tig);
            }
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            y[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            y[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            y[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            y[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }
        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        const int ey = gtc_scale_exp(pair_max(1, gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        gtc_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;
        // (d) o = e_t QS + P . D, coalesced STG.128 stores (2 STG.128 per warp via 2-lane shuffle)
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(pair_max(2, gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gtc_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, ph, pl, o);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float r0a = (o[mt][0] * sOi) * out_scale;
            const float r0b = (o[mt][1] * sOi) * out_scale;
            const float r1a = (o[mt][2] * sOi) * out_scale;
            const float r1b = (o[mt][3] * sOi) * out_scale;
            const float send_a = odd_t ? r0a : r1a;
            const float send_b = odd_t ? r0b : r1b;
            const float recv_a = __shfl_xor_sync(0xffffffffu, send_a, 1);
            const float recv_b = __shfl_xor_sync(0xffffffffu, send_b, 1);
            const float4 v4 = odd_t ? make_float4(recv_a, recv_b, r1a, r1b)
                                    : make_float4(r0a, r0b, recv_a, recv_b);
            const int tw = 16 * mt + gid + (odd_t ? 8 : 0);
            if (tw < n) {
                if constexpr (Y_F16) {
                    const float cx = (v4.x > 65504.0f) ? 65504.0f : ((v4.x < -65504.0f) ? -65504.0f : v4.x);
                    const float cy = (v4.y > 65504.0f) ? 65504.0f : ((v4.y < -65504.0f) ? -65504.0f : v4.y);
                    const float cz = (v4.z > 65504.0f) ? 65504.0f : ((v4.z < -65504.0f) ? -65504.0f : v4.z);
                    const float cw = (v4.w > 65504.0f) ? 65504.0f : ((v4.w < -65504.0f) ? -65504.0f : v4.w);
                    const __half2 h01 = __floats2half2_rn(cx, cy);
                    const __half2 h23 = __floats2half2_rn(cz, cw);
                    uint16_t* const oc16 = reinterpret_cast<uint16_t*>(oc_out);
                    *reinterpret_cast<uint2*>(oc16 + (c_t0 + tw) * rs + col_vec_off) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                   *reinterpret_cast<const uint32_t*>(&h23));
                } else {
                    *reinterpret_cast<float4*>(oc_out + (c_t0 + tw) * rs + col_vec_off) = v4;
                }
            }
        }
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);
        // (e) S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = gtc_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gtc_update_state_8c<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }
    // Epilogue: 8 coalesced STG.128 per lane via 2-lane warp shuffle (replaces 32 scalar STG.32).
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const float send_a = odd_t ? s[kk][0] : s[kk][2];
        const float send_b = odd_t ? s[kk][1] : s[kk][3];
        const float recv_a = __shfl_xor_sync(0xffffffffu, send_a, 1);
        const float recv_b = __shfl_xor_sync(0xffffffffu, send_b, 1);
        const float4 v4 = odd_t ? make_float4(recv_a, recv_b, s[kk][2], s[kk][3])
                                : make_float4(s[kk][0], s[kk][1], recv_a, recv_b);
        const size_t r_row = (size_t) (16 * kk + gid + (odd_t ? 8 : 0));
        *reinterpret_cast<float4*>(state + r_row * rs + col_vec_off) = v4;
    }
}

template <bool QKV_BF16 = false>
__global__ void __launch_bounds__(128) gdn_conv_v_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t by = (int64_t) blockIdx.y;
    const int64_t tb = (by * 4 + warp) * CONVW_V_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_V_TOK < T ? tb + CONVW_V_TOK : T;
    const int c0 = (2 * HK + (int) blockIdx.x) * 128 + lane * 4;
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 w4 = *reinterpret_cast<const float4*>(w + (c0 + i) * 4);
        wr[i][0] = w4.x; wr[i][1] = w4.y; wr[i][2] = w4.z; wr[i][3] = w4.w;
    }
    const uint16_t* qkv_bf = reinterpret_cast<const uint16_t*>(qkv);
    auto load_qkv4 = [&](int64_t t) -> float4 {
        if constexpr (QKV_BF16) {
            const uint2 v = *reinterpret_cast<const uint2*>(qkv_bf + t * C + c0);
            return make_float4(__uint_as_float((v.x & 0xFFFFu) << 16), __uint_as_float((v.x >> 16) << 16),
                               __uint_as_float((v.y & 0xFFFFu) << 16), __uint_as_float((v.y >> 16) << 16));
        } else {
            return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        }
    };
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return load_qkv4(t);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    float4 p0 = input(tb - 3), p1 = input(tb - 2), p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = load_qkv4(t);
        const float s0 = p0.x * wr[0][0] + p1.x * wr[0][1] + p2.x * wr[0][2] + x.x * wr[0][3];
        const float s1 = p0.y * wr[1][0] + p1.y * wr[1][1] + p2.y * wr[1][2] + x.y * wr[1][3];
        const float s2 = p0.z * wr[2][0] + p1.z * wr[2][1] + p2.z * wr[2][2] + x.z * wr[2][3];
        const float s3 = p0.w * wr[3][0] + p1.w * wr[3][1] + p2.w * wr[3][2] + x.w * wr[3][3];
        *reinterpret_cast<float4*>(h + t * C + c0) = make_float4(
            s0 / (1.0f + __expf(-s0)), s1 / (1.0f + __expf(-s1)),
            s2 / (1.0f + __expf(-s2)), s3 / (1.0f + __expf(-s3)));
        p0 = p1; p1 = p2; p2 = x;
    }
}
__global__ void gdn_conv_hist_bf16_kernel(float* __restrict__ hist, const uint16_t* __restrict__ qkv_bf, int64_t T, int64_t qkv_ld = C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? __uint_as_float(static_cast<uint32_t>(qkv_bf[t * qkv_ld + c]) << 16) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T, int64_t qkv_ld = C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * qkv_ld + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

template <bool Y_F16 = false, bool Z_BF16 = false>
__global__ void __launch_bounds__(S) gdn_out_norm_vec4_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                              float eps, const float* __restrict__ y,
                                                              uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    static_assert(S == 128 && (HV % 4) == 0, "gdn_out_norm_vec4_kernel: S=128 and HV%4==0");
    const int64_t t0 = (int64_t) blockIdx.x * GDN_NORM_MT;
    const int head = (int) blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const float4 gm = reinterpret_cast<const float4*>(gamma)[lane];
    const int64_t te = t0 + GDN_NORM_MT < T ? t0 + GDN_NORM_MT : T;
    const uint16_t* const y_f16_p = reinterpret_cast<const uint16_t*>(y);
    const uint16_t* const z_bf_p = reinterpret_cast<const uint16_t*>(z);
    for (int64_t t = t0; t < te; ++t) {
        const size_t base = (size_t) t * HV * S + (size_t) head * S + (size_t) lane * 4;
        float4 ov;
        if constexpr (Y_F16) {
            const uint2 v = *reinterpret_cast<const uint2*>(y_f16_p + base);
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            ov = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
            ov = *reinterpret_cast<const float4*>(y + base);
        }
        float4 zv;
        if constexpr (Z_BF16) {
            const uint2 v = *reinterpret_cast<const uint2*>(z_bf_p + base);
            zv = make_float4(__uint_as_float((v.x & 0xFFFFu) << 16), __uint_as_float((v.x >> 16) << 16),
                             __uint_as_float((v.y & 0xFFFFu) << 16), __uint_as_float((v.y >> 16) << 16));
        } else {
            zv = *reinterpret_cast<const float4*>(z + base);
        }
        // Exact 0-ULP bitwise match to gdn_out_norm_warp4_kernel's 4-quarter warp_sum order:
        // lane l holds [4l..4l+3]; quarter q = l>>3 reduces across l^4, l^2, l^1 (strides 16, 8, 4), then (x+z)+(y+w) (strides 2, 1).
        float s0 = ov.x * ov.x, s1 = ov.y * ov.y, s2 = ov.z * ov.z, s3 = ov.w * ov.w;
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, m);
            s1 += __shfl_xor_sync(0xffffffffu, s1, m);
            s2 += __shfl_xor_sync(0xffffffffu, s2, m);
            s3 += __shfl_xor_sync(0xffffffffu, s3, m);
        }
        const float sp = (s0 + s2) + (s1 + s3);
        const float ss = __shfl_sync(0xffffffffu, sp, 0) + __shfl_sync(0xffffffffu, sp, 8) +
                         __shfl_sync(0xffffffffu, sp, 16) + __shfl_sync(0xffffffffu, sp, 24);
        const float rn = rsqrtf(ss / (float) S + eps);
        const float r0 = ov.x * rn * gm.x * sigm(zv.x);
        const float r1 = ov.y * rn * gm.y * sigm(zv.y);
        const float r2 = ov.z * rn * gm.z * sigm(zv.z);
        const float r3 = ov.w * rn * gm.w * sigm(zv.w);
        const __half2 h01 = __floats2half2_rn(r0, r1);
        const __half2 h23 = __floats2half2_rn(r2, r3);
        const size_t o16 = (size_t) t * ld16 + (size_t) head * S + (size_t) lane * 4;
        *reinterpret_cast<uint2*>(y16 + o16) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                          *reinterpret_cast<const uint32_t*>(&h23));
    }
}
template <bool Y_F16, bool Z_BF16>
__global__ void gdn_out_norm_typed_fallback_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                   float eps, const float* __restrict__ y,
                                                   uint16_t* __restrict__ y16, int64_t ld16) {
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y;
    const int c = threadIdx.x;
    const size_t base = (size_t) t * HV * S + (size_t) head * S + (size_t) c;
    const float ov = Y_F16 ? __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(y)[base])) : y[base];
    const float zv = Z_BF16 ? __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(z)[base]) << 16) : z[base];
    __shared__ float part[4];
    const float sq = warp_sum(ov * ov);
    if ((c & 31) == 0) part[c >> 5] = sq;
    __syncthreads();
    const float ss = (part[0] + part[1]) + (part[2] + part[3]);
    const float rn = rsqrtf(ss / (float) S + eps);
    y16[(size_t) t * ld16 + (size_t) head * S + (size_t) c] = __half_as_ushort(__float2half_rn(ov * rn * gamma[c] * sigm(zv)));
}
static inline void launch_gdn_out_norm_q4(const float* z, const float* gamma, float eps, const float* y,
                                          uint16_t* y16, int64_t T, int64_t ld16, cudaStream_t cs,
                                          bool y_f16 = false, bool z_bf16 = false) {
    const uintptr_t y_mask = y_f16 ? 7u : 15u;
    const uintptr_t z_mask = z_bf16 ? 7u : 15u;
    const bool aligned = (((uintptr_t) y & y_mask) == 0) && (((uintptr_t) z & z_mask) == 0) &&
                         (((uintptr_t) gamma & 15u) == 0) && (((uintptr_t) y16 & 7u) == 0) && ((ld16 & 3) == 0);
    if (aligned) {
        const unsigned gx = (unsigned) ((T + GDN_NORM_MT - 1) / GDN_NORM_MT);
        if (y_f16 && z_bf16) gdn_out_norm_vec4_kernel<true, true><<<dim3(gx, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16, T, ld16);
        else if (y_f16) gdn_out_norm_vec4_kernel<true, false><<<dim3(gx, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16, T, ld16);
        else if (z_bf16) gdn_out_norm_vec4_kernel<false, true><<<dim3(gx, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16, T, ld16);
        else gdn_out_norm_vec4_kernel<false, false><<<dim3(gx, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16, T, ld16);
    } else if (y_f16 || z_bf16) {
        if (y_f16 && z_bf16) gdn_out_norm_typed_fallback_kernel<true, true><<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, ld16);
        else if (y_f16) gdn_out_norm_typed_fallback_kernel<true, false><<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, ld16);
        else gdn_out_norm_typed_fallback_kernel<false, true><<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, ld16);
    } else {
        gdn_out_norm_typed_fallback_kernel<false, false><<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, ld16);
    }
}


struct GdnTcScratchAgx {
    uint16_t* ti = nullptr;
    float* te = nullptr;
    float4* sc = nullptr;
    uint16_t* kq = nullptr;
    uint16_t* pi = nullptr;
    int chunks = 0;
    size_t cap_bytes = 0;
    int dev = -1;
};

static GdnTcScratchAgx& gdn_tc_scratch_agx(int dev, int chunks_need) {
    static GdnTcScratchAgx s_sc[64]{};
    static std::atomic<int> s_lock[64]{};
    GdnTcScratchAgx& sc = s_sc[dev];
    if (sc.chunks >= chunks_need && sc.ti != nullptr) return sc;
    int expected = 0;
    while (!s_lock[dev].compare_exchange_weak(expected, 1, std::memory_order_acquire)) expected = 0;
    if (sc.chunks < chunks_need || sc.ti == nullptr) {
        const int nch = std::max(chunks_need, 64);
        const size_t ti_b = (size_t) nch * HV * 2 * GCH * GCH * 2;
        const size_t te_b = (size_t) nch * HV * 4;
        const size_t sc_b = (size_t) nch * HV * GCH * 16;
        const size_t kq_b = (size_t) nch * HK * 4 * GCH * S * 2;
        const size_t pi_b = (size_t) nch * HV * 2 * GCH * GCH * 2;
        auto a256 = [](size_t x) { return (x + 255u) & ~size_t{255u}; };
        const size_t off_te = a256(ti_b);
        const size_t off_sc = a256(off_te + te_b);
        const size_t off_kq = a256(off_sc + sc_b);
        const size_t off_pi = a256(off_kq + kq_b);
        const size_t total = a256(off_pi + pi_b);
        if (sc.ti != nullptr) { (void) cudaFree(sc.ti); sc.ti = nullptr; }
        uint8_t* raw = nullptr;
        if (cudaMalloc(&raw, total) == cudaSuccess) {
            sc.ti = reinterpret_cast<uint16_t*>(raw);
            sc.te = reinterpret_cast<float*>(raw + off_te);
            sc.sc = reinterpret_cast<float4*>(raw + off_sc);
            sc.kq = reinterpret_cast<uint16_t*>(raw + off_kq);
            sc.pi = reinterpret_cast<uint16_t*>(raw + off_pi);
            sc.chunks = nch;
            sc.cap_bytes = total;
            sc.dev = dev;
        } else {
            (void) cudaGetLastError();
            sc.chunks = 0;
        }
    }
    s_lock[dev].store(0, std::memory_order_release);
    return sc;
}

template <int NTL, int NP, bool Y_F16>
static bool ensure_scan_attr(int dev) {
    static std::atomic<uint64_t> done_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : 0ull;
    if (bit != 0ull && (done_mask.load(std::memory_order_acquire) & bit) != 0ull) return true;
    constexpr size_t sm = kTcScan8cSmemSplit<NTL>;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, gdn_tc_scan_8c_vec128_kernel<NTL, NP, Y_F16>) != cudaSuccess ||
        fa.binaryVersion < 80 || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    if (sm > 49152u) {
        if (cudaFuncSetAttribute(gdn_tc_scan_8c_vec128_kernel<NTL, NP, Y_F16>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    (void) cudaFuncSetAttribute(gdn_tc_scan_8c_vec128_kernel<NTL, NP, Y_F16>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (bit != 0ull) done_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

template <int NP, bool QKV_BF16>
static bool ensure_prep_attr(int dev) {
    static std::atomic<uint64_t> done_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : 0ull;
    if (bit != 0ull && (done_mask.load(std::memory_order_acquire) & bit) != 0ull) return true;
    constexpr size_t sm = kTcPrepSmem;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, gdn_tc_prep_conv_vec128_kernel<NP, QKV_BF16>) != cudaSuccess ||
        fa.binaryVersion < 80 || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    if (sm > 49152u) {
        if (cudaFuncSetAttribute(gdn_tc_prep_conv_vec128_kernel<NP, QKV_BF16>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (bit != 0ull) done_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

static bool gdn_device_ok_agx(int& out_dev, int& out_sms) noexcept {
    int dev = -1, major = 0, sms = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (strata::cc_major_of(major) < 8) return false;
    if (!flags().gdn_tc_any_sms && sms < HV) return false;
    if ((size_t) strata::smem_optin_of(smem) < kTcScan8cSmemSplit<4>) return false;
    out_dev = dev;
    out_sms = sms;
    return true;
}

}  // namespace

bool gdn_conv_recurrence_fused_bf16_ready(const void* qkv, const void* conv_w, const void* hbuf,
                                          const void* state, const void* y, int64_t T) noexcept {
    if (!gdn_bf16out_effective(T) || !qkv || !conv_w || !hbuf || !state || !y || qkv == hbuf) return false;
    if (strata::prefill::gdn_probe_get() != nullptr) return false;
    if ((((uintptr_t) qkv | (uintptr_t) conv_w | (uintptr_t) hbuf | (uintptr_t) state | (uintptr_t) y) & 15u) != 0)
        return false;
    int dev = -1, sms = 0;
    if (!gdn_device_ok_agx(dev, sms)) return false;
    (void) sms;
    const int n_batch = (int) ((T + GCH - 1) / GCH);
    const int cap_ch = std::min(std::max(n_batch, 1), 64);
    if (gdn_tc_scratch_agx(dev, cap_ch).ti == nullptr) return false;
    return ensure_prep_attr<3, true>(dev) && ensure_scan_attr<4, 3, true>(dev);
}

bool try_gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w,
                                   float* hbuf, float* state, const float* gate, const float* beta,
                                   const float* z, const float* gamma, float eps, float l2eps,
                                   float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16,
                                   bool* out_bf16, int64_t qkv_ld, int64_t z_ld,
                                   bool qkv_bf16, bool z_bf16) {
    const auto& fl = flags();
    if (!fl.gdn_fuse && !fl.gdn_bf16out && !fl.gdn_tc_vec128 && fl.gdn_tc_np == 3) return false;
    if (out_bf16) *out_bf16 = false;
    if ((qkv_ld > 0 && qkv_ld != C) || (z_ld > 0 && z_ld != (int64_t) HV * S)) return false;
    if (T < kGdnTcMin || !history || !qkv || !conv_w || !hbuf || !state || !gate || !beta || !y || qkv == hbuf)
        return false;
    if (strata::prefill::gdn_probe_get() != nullptr) return false;
    // Mandatory T >= 256 precision clamp: T < 256 stays bit-exact FP32 NP=3!
    const int eff_np = gdn_tc_np_effective(T);
    const bool want_y_f16 = gdn_bf16out_effective(T) && z != nullptr && gamma != nullptr && y16 != nullptr;
    // If neither BF16 inputs nor vec128 nor NP<3 nor want_y_f16 is active, let upstream run.
    if (!qkv_bf16 && !z_bf16 && !want_y_f16 && !fl.gdn_tc_vec128 && eff_np == 3) return false;
    if ((qkv_bf16 || z_bf16) && T < 256) return false;

    int dev = -1, sms = 0;
    if (!gdn_device_ok_agx(dev, sms)) return false;
    (void) sms;

    const int n_batch = (int) ((T + GCH - 1) / GCH);
    const int cap_ch = std::min(n_batch, 64);
    GdnTcScratchAgx& sc = gdn_tc_scratch_agx(dev, cap_ch);
    if (sc.ti == nullptr) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t eff_ld16 = ld16 > 0 ? ld16 : (int64_t) HV * S;

    // Select launch attributes for chosen <NP, QKV_BF16, Y_F16>.
    auto launch_prep = [&](int64_t t0, int nch) -> bool {
        const dim3 grid((unsigned) nch, (unsigned) HK);
        if (qkv_bf16) {
            if (eff_np == 1) {
                if (!ensure_prep_attr<1, true>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<1, true><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            } else if (eff_np == 2) {
                if (!ensure_prep_attr<2, true>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<2, true><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            } else {
                if (!ensure_prep_attr<3, true>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<3, true><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            }
        } else {
            if (eff_np == 1) {
                if (!ensure_prep_attr<1, false>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<1, false><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            } else if (eff_np == 2) {
                if (!ensure_prep_attr<2, false>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<2, false><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            } else {
                if (!ensure_prep_attr<3, false>(dev)) return false;
                gdn_tc_prep_conv_vec128_kernel<3, false><<<grid, 256, kTcPrepSmem, cs>>>(
                    history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, l2eps);
            }
        }
        return true;
    };

    auto launch_scan = [&](int64_t t0, int nch) -> bool {
        constexpr int NTL = 4;
        constexpr int NW = GTC_CW8 / NTL;
        constexpr size_t sm = kTcScan8cSmemSplit<NTL>;
        if (want_y_f16) {
            if (eff_np == 1) {
                if (!ensure_scan_attr<NTL, 1, true>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 1, true><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            } else if (eff_np == 2) {
                if (!ensure_scan_attr<NTL, 2, true>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 2, true><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            } else {
                if (!ensure_scan_attr<NTL, 3, true>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 3, true><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            }
        } else {
            if (eff_np == 1) {
                if (!ensure_scan_attr<NTL, 1, false>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 1, false><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            } else if (eff_np == 2) {
                if (!ensure_scan_attr<NTL, 2, false>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 2, false><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            } else {
                if (!ensure_scan_attr<NTL, 3, false>(dev)) return false;
                gdn_tc_scan_8c_vec128_kernel<NTL, 3, false><<<(unsigned)(HV * NTL), NW * 32, sm, cs>>>(
                    state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            }
        }
        return true;
    };

    // 1. V-only conv4 + SiLU (value heads into hbuf; Q/K skipped)
    const unsigned gy = (unsigned) ((T + 4 * CONVW_V_TOK - 1) / (4 * CONVW_V_TOK));
    if (qkv_bf16) gdn_conv_v_kernel<true><<<dim3(HV, gy), 128, 0, cs>>>(history, qkv, conv_w, hbuf, T);
    else gdn_conv_v_kernel<false><<<dim3(HV, gy), 128, 0, cs>>>(history, qkv, conv_w, hbuf, T);

    // 2. Chunked fused Q/K prep_conv_vec128<NP, QKV_BF16> + scan_8c_vec128<4, NP, Y_F16>
    for (int64_t t0 = 0; t0 < T; t0 += (int64_t) cap_ch * GCH) {
        const int nch = (int) std::min<int64_t>(cap_ch, (T - t0 + GCH - 1) / GCH);
        if (!launch_prep(t0, nch) || !launch_scan(t0, nch)) {
            return false;
        }
    }

    // 3. Update conv history for all C channels (after all t0==0 reads of history finished)
    if (qkv_bf16) gdn_conv_hist_bf16_kernel<<<C / 128, 128, 0, cs>>>(history, reinterpret_cast<const uint16_t*>(qkv), T);
    else gdn_conv_hist_kernel<<<C / 128, 128, 0, cs>>>(history, qkv, T);

    // 4. Vectorized output norm
    if (z != nullptr && gamma != nullptr && y16 != nullptr) {
        launch_gdn_out_norm_q4(z, gamma, eps, y, y16, T, eff_ld16, cs, want_y_f16, z_bf16);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT && !HIP
