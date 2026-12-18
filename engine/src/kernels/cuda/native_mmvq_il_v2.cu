#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/core/dispatch_stats.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif
#if !defined(__HIPCC__)
#include "q8_1_il.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {

#if !defined(__HIPCC__)

namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARP = 32;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
#ifdef STRATA_Q4_OPT
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
#endif
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __align__(4) int8_t iq4nl_values_v2[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values_v2);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
#ifdef STRATA_Q4_OPT
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
#endif

__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                            const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_b2(const void* p, int i32) {
    const auto* x = static_cast<const uint16_t*>(p) + 2 * i32;
    return ldg_nc_u16(x) | (ldg_nc_u16(x + 1) << 16);
}
__device__ __forceinline__ const void* madw(const void* base, int k, int stride) {
    const void* r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));
    return r;
}
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }
constexpr int kI2fMagic = 0x4B400000;
__device__ __forceinline__ int sub32_bytes(int x) { return (x + 0x60606060) ^ 0x80808080; }
__device__ __forceinline__ float q6_q8_dot_fast(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub32_bytes(vil | vih);
        sumf += d8[i] * i2f_small(STRATA_DP4A(vi, u[i], 0) * scs[i] + kI2fMagic);
    }
    return d * sumf;
}

struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
};

struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh, sc0, sc1; float d; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = w->d;
        return r;
    }
};

struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
};

struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
    struct RP { const uint8_t *qs, *sl, *blk; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        return {b + 8 + 4 * iqs, b + 4 + iqs / 8, b};
    }
    struct WR { int q[4]; int sl, sh, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sl, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* qs = reinterpret_cast<const int*>(rp.qs + dv * S);
        WR r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = ldg_nc_s32(qs + j);
        r.sl = ldg_nc_u8(rp.sl + dv * S);
        r.sh = ldg_nc_u16(rp.blk + dv * S + 2);
        r.d = ldg_nc_u16(rp.blk + dv * S);
        return r;
    }
    __device__ static int xb(int) { return 0; }
    __device__ static int xp(int) { return 0; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& rr, const X& x, const int*, const float*, int kby, int iqs, float (&out)[NC]) {
        F::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(rr.q[j]);
        r.ls = ((rr.sl >> (iqs & 0x04)) & 0x0f) | (((rr.sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half((unsigned short) rr.d));
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            const int b = kby + iqs / 4;
            int u0[4][NC], u1[4][NC];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x.u(b, j, u0[j]);
                x.u(b, j + 4, u1[j]);
            }
            float d8[NC];
            x.scales(b, d8);
            const float fls = float(r.ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                    sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
                }
                const float fsumi = i2f_small(sumi + kI2fMagic) * fls;
                const float d = r.dw * d8[c];
                out[c] = d * fsumi;
            }
        }
    }
};

#ifdef STRATA_Q4_OPT
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
};

struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    struct RP { const uint8_t *qs, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sc, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.v[0] = ldg_nc_s32(ql);
        r.v[1] = ldg_nc_s32(ql + 4);
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm4f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1][c], STRATA_DP4A(v0i, u[2 * i][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1][c], STRATA_DP4A(0x01010101, u[2 * i][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
#endif
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    struct RP { const uint8_t *qs, *qh, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 16 + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* qh = reinterpret_cast<const int*>(rp.qh + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.vl[0] = ldg_nc_s32(ql);
        r.vl[1] = ldg_nc_s32(ql + 4);
        r.vh[0] = ldg_nc_s32(qh) >> r.bq8_offset;
        r.vh[1] = ldg_nc_s32(qh + 4) >> r.bq8_offset;
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                    const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                    const int v0i = vl0i | vh0i;
                    const int v1i = vl1i | vh1i;
                    const int dot1 = STRATA_DP4A(v0i, u[2 * i][c], STRATA_DP4A(v1i, u[2 * i + 1][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i][c], STRATA_DP4A(0x01010101, u[2 * i + 1][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};

struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_sc(r.vl, r.vh, uc, r.sc0, r.sc1, r.d, dc);
        }
    }
    struct RP { const uint8_t *ql, *qh, *sc, *d; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        return {b + 4 * iqs, b + 128 + 4 * (8 * (iqs / 16) + iqs % 8), b + 192 + scale_offset, b + 208};
    }
    struct WR { int vl, vh, sc0, sc1, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.ql, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.d, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        WR r;
        r.vl = ldg_nc_b2(rp.ql + dv * S, 0);
        r.vh = ldg_nc_b2(rp.qh + dv * S, 0);
        r.sc0 = ldg_nc_s8(rp.sc + dv * S);
        r.sc1 = ldg_nc_s8(rp.sc + dv * S + 4);
        r.d = ldg_nc_u16(rp.d + dv * S);
        return r;
    }
    __device__ static int xb(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    __device__ static int xp(int iqs) { return iqs % 8; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        const int vh = r.vh >> (2 * ((iqs % 16) / 8));
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.qat(qb + 2 * i * X::QB, u[i]);
            x.dat(db + 2 * i * X::DB, d8[i]);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = FAST ? q6_q8_dot_fast(r.vl, vh, uc, r.sc0, r.sc1, d, dc) : q6_q8_dot_sc(r.vl, vh, uc, r.sc0, r.sc1, d, dc);
        }
    }
};

template <typename I, int NC, int R, int DB, int MINB, bool FAST, int NV = 2>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_pf_v2_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                            const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    using WR = typename I::WR;
    constexpr int SUB = WARP / F::T;
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    using X = std::remove_const_t<decltype(x)>;
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int sub = lane / F::T;
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        typename I::RP wr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) wr[i] = I::rowptrs(w + std::size_t(min(row0 + i, n_out - 1)) * bpr, kqs);
        float acc[NV][R][NC];
#pragma unroll
        for (int v = 0; v < NV; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        const int m_full = bpr / SUB;
        auto load_group = [&](int m0, bool clamp, WR (&wv)[NV][R]) {
            if (!clamp) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const typename I::RP p0 = I::at(wr[i], SUB * m0 + sub);
#pragma unroll
                    for (int v = 0; v < NV; ++v) wv[v][i] = I::loadr(p0, v * SUB);
                }
            } else {
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const int kbx = min(SUB * (m0 + v) + sub, bpr - 1);
#pragma unroll
                    for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(I::at(wr[i], kbx), 0);
                }
            }
        };
        const int* xq0 = x.qbase(I::xb(kqs) + sub * F::KBY, I::xp(kqs));
        const float* xd0 = x.dbase(I::xb(kqs) + sub * F::KBY);
        auto dot_group = [&](int m0, bool pred, const WR (&wv)[NV][R]) {
            const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
            const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int kbx = SUB * (m0 + v) + sub;
                if (!pred || kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        };
        int m0 = 0;
        if constexpr (DB == 0) {
            for (; m0 + NV <= m_full; m0 += NV) {
                WR wv[NV][R];
                load_group(m0, false, wv);
                dot_group(m0, false, wv);
            }
        }
        if (m0 < nm) {
            WR wv[NV][R];
            load_group(m0, true, wv);
            dot_group(m0, true, wv);
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
#pragma unroll
                for (int v = 1; v < NV; ++v) s += acc[v][i][c];
                s = warp_sum(s);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

template <typename I, int NC, int R, int NOUT = NC, int MINB = 4, int NV = 2>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_v2_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float acc[NV][R][NC];
#pragma unroll
        for (int v = 0; v < NV; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        for (int m0 = 0; m0 < nm; m0 += NV) {
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int kbx = SUB * (m0 + v) + lane / F::T;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);
                        const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                        float o[NC];
                        I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
#pragma unroll
                for (int v = 1; v < NV; ++v) s += acc[v][i][c];
                s = warp_sum(s);
                if (c < NOUT && lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

template <typename I, int NC, int R>
constexpr int v2_minb() {
    if constexpr (std::is_same_v<I, IlQ6K>) {
        if constexpr (R == 1 && (NC <= 2 || NC == 4 || NC == 5 || NC == 6 || NC == 8)) return 6;
        if constexpr (R == 2 && (NC == 1 || NC == 2 || NC == 4 || NC == 5)) return 6;
        if constexpr (R == 2 && (NC == 3 || NC == 6)) return 5;
        return 4;
    } else if constexpr (std::is_same_v<I, IlQ5K>) {
        if constexpr (R == 1 && NC <= 4) return 5;
        if constexpr (R == 2 && NC <= 2) return 5;
        return 4;
#ifdef STRATA_Q4_OPT
    } else if constexpr (std::is_same_v<I, IlQ4K>) {
        if constexpr (R == 1 && NC <= 4) return 5;
        if constexpr (R == 2 && NC <= 2) return 5;
        return 4;
#endif
    } else {
        if constexpr (R == 1 && NC <= 3) return 5;
        if constexpr (R == 2 && NC == 7) return 3;
        return 4;
    }
}

template <typename I, int NC, int R, int NOUT>
constexpr bool v2_has_pf() {
    if constexpr (NOUT != NC) return false;
    if constexpr (std::is_same_v<I, IlQ6K>) return R == 1 || (R == 2 && NC <= 6);
    if constexpr (std::is_same_v<I, IlQ5K>) return (R == 1 && NC != 7) || (R == 2 && NC <= 4);
#ifdef STRATA_Q4_OPT
    if constexpr (std::is_same_v<I, IlQ4K>) return (R == 1 && NC != 7) || (R == 2 && NC <= 4);
#endif
    return (R == 1 && NC != 7) || (R == 2 && NC <= 6);
}

template <typename I, int NC, int R, int NOUT = NC>
void launch_il_v2_one(unsigned blocks, const typename I::F::Block* w, const int* xq, const float* xd, float* y,
                      int n_in, int n_out, cudaStream_t s, int pf) {
    if constexpr (v2_has_pf<I, NC, R, NOUT>()) {
        if (pf == 6) { native_mmvq_il_pf_v2_kernel<I, NC, R, 0, 4, false, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return; }
        if (pf == 3 || pf == 4) { native_mmvq_il_pf_v2_kernel<I, NC, R, 0, 4, true, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return; }
    }
    constexpr int MINB = v2_minb<I, NC, R>();
    native_mmvq_il_v2_kernel<I, NC, R, NOUT, MINB, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out);
}

template <typename I, int R>
void launch_il_v2(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                  cudaStream_t s, int pf, int pad) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {
        launch_il_v2_one<I, 1, R>(blocks, w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out, s, pf);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define STRATA_IL_V2_CASE(N) case N: launch_il_v2_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_V2_CASE(2) STRATA_IL_V2_CASE(3) STRATA_IL_V2_CASE(4)
#undef STRATA_IL_V2_CASE
#define STRATA_IL_V2_CASE(N) case N: if constexpr (R <= 2) launch_il_v2_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_V2_CASE(6) STRATA_IL_V2_CASE(7) STRATA_IL_V2_CASE(8)
#undef STRATA_IL_V2_CASE
    case 5:
        if constexpr (R <= 2) {
            if constexpr (std::is_same_v<I, IlIQ4XS>) {
                if ((pad & 1) != 0) { launch_il_v2_one<I, 6, R, 5>(blocks, w, xq, xd, y, n_in, n_out, s, 0); break; }
            }
            launch_il_v2_one<I, 5, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf);
        }
        break;
    default: throw std::invalid_argument("native_mmvq_il_v2 requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_v2_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                       cudaStream_t s, int pf, int pf_rows, bool tuned, int pad) {
    if (!tuned && pf_rows != 0) r = pf_rows;
    if (ncols > 4 && r == 4) r = 2;
    switch (r) {
    case 1: launch_il_v2<I, 1>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    case 4: launch_il_v2<I, 4>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    default: launch_il_v2<I, 2>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    }
}

struct IlPfV2 { int type; uint8_t v[3][5]; };
struct IlPf58V2 { int type; uint8_t v[4][5]; };
constexpr IlPfV2 kIlPfV2_89[] = {
    {23, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},
    {13, {{0x00, 0x00, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x02}}},
    {14, {{0x41, 0x31, 0x00, 0x00, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x31}}},
#ifdef STRATA_Q4_OPT
    {12, {{0x00, 0x01, 0x00, 0x02, 0x02}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},
#endif
};
constexpr IlPf58V2 kIlPf58V2_89[] = {
    {23, {{0x00, 0x02, 0x02, 0x01, 0x32}, {0x00, 0x02, 0x02, 0x01, 0x02}, {0x00, 0x01, 0x02, 0x01, 0x02}, {0x00, 0x41, 0x01, 0x01, 0x01}}},
    {13, {{0x00, 0x01, 0x01, 0x01, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x01, 0x02}}},
    {14, {{0x00, 0x00, 0x41, 0x31, 0x42}, {0x00, 0x01, 0x41, 0x42, 0x32}, {0x00, 0x00, 0x31, 0x42, 0x01}, {0x00, 0x41, 0x02, 0x01, 0x31}}},
#ifdef STRATA_Q4_OPT
    {12, {{0x00, 0x41, 0x01, 0x01, 0x01}, {0x00, 0x41, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x41, 0x02, 0x02, 0x02}}},
#endif
};

int il_v2_cc() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = maj * 10 + mnr;
        cudaGetLastError();
    }
    return cc[dev];
}

int g_il_v2_mode = -1;
int g_il_v2_tune_rows = 0;
int g_il_v2_pf = -1;

bool il_v2_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMVQ_IL_V2");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
#ifdef STRATA_Q4_OPT
bool il_v2_env_not_zero() {
    const char* v = std::getenv("STRATA_MMVQ_IL_V2");
    return v == nullptr || !(v[0] == '0' && v[1] == '\0');
}
#endif

int il_v2_pf_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_MMVQ_IL_PF"); return v ? std::atoi(v) : -1; }();
    return env;
}

bool il_v2_89_wide_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMVQ_IL_89_WIDE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

int il_v2_pad() {
    static const int v = [] { const char* e = std::getenv("STRATA_IL_PAD"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

int il_v2_pf_for(int cc, int type, int ncols, int n_out, int* rows) {
    *rows = 0;
    if (g_il_v2_pf >= 0) return g_il_v2_pf;
    const int env = il_v2_pf_env();
    if (env < 0) return 0;
    if (env != 1) return env;
    if (cc != 89 || ncols < 2 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        for (const IlPfV2& t : kIlPfV2_89) {
            if (t.type == type) {
                const int code = t.v[ncols - 2][cls];
                *rows = code & 15;
                return code >> 4;
            }
        }
    } else if (il_v2_89_wide_on()) {
        for (const IlPf58V2& t : kIlPf58V2_89) {
            if (t.type == type) {
                const int code = t.v[ncols - 5][cls];
                *rows = code & 15;
                return code >> 4;
            }
        }
    }
    return 0;
}

}  // namespace

void native_mmvq_il_v2_mode(int mode) { g_il_v2_mode = mode; }
void native_mmvq_il_v2_tune(int rows) { g_il_v2_tune_rows = rows; }
void native_mmvq_il_v2_pf(int pf) { g_il_v2_pf = pf; }

bool native_mmvq_il_v2_enabled() {
    return g_il_v2_mode >= 0 ? (g_il_v2_mode != 0) : il_v2_env_on();
}

void native_mmvq_il_v2_dispatch(int type, const void* weights, const void* x_q8_1, const void* x_il,
                                float* y, int n_in, int n_out, int ncols, void* stream) {
#ifdef STRATA_Q4_OPT
    const bool ext = strata::core::mmvq_il_v2_ext_enabled();
    const bool v2_on = ext
        ? (g_il_v2_mode >= 0 ? (g_il_v2_mode != 0) : il_v2_env_not_zero())
        : native_mmvq_il_v2_enabled();
    const int max_n_in = ext ? 4096 : 2048;
    const bool type_ok = (type == 23 || type == 13 || type == 14 || (ext && type == 12));
    if (!v2_on || n_in <= 0 || n_in > max_n_in || (n_in % QK) != 0 ||
        !type_ok || !native_mmvq_il_supported(type, ncols, n_out)) {
        native_mmvq_il(type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream);
        return;
    }
#else
    if (!native_mmvq_il_v2_enabled() || n_in <= 0 || n_in > 2048 || (n_in % QK) != 0 ||
        (type != 23 && type != 13 && type != 14) || !native_mmvq_il_supported(type, ncols, n_out)) {
        native_mmvq_il(type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream);
        return;
    }
#endif
    const int cc = il_v2_cc();
    const int r = g_il_v2_tune_rows ? g_il_v2_tune_rows : native_mmvq_il_rows_for(cc, type, ncols, n_out);
    if (r == 0) {
        native_mmvq_il(type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream);
        return;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 10 + r, type, n_in, n_out, ncols);
    if (!weights) throw std::invalid_argument("native MMVQ requires a non-null weights pointer");
    if (ncols == 1) x_il = x_q8_1;
    if (!x_il || !y) throw std::invalid_argument("native MMVQ requires non-null activation and output pointers");
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
    int pf_rows = 0;
    const int pf = il_v2_pf_for(cc, type, ncols, n_out, &pf_rows);
    const auto s = static_cast<cudaStream_t>(stream);
    const int pad = il_v2_pad();
    switch (type) {
    case 23: launch_il_v2_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
    case 13: launch_il_v2_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
    case 14: launch_il_v2_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
#ifdef STRATA_Q4_OPT
    case 12: launch_il_v2_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
#endif
    }
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ v2 launch: ") + cudaGetErrorString(err));
    }
}

#else

void native_mmvq_il_v2_mode(int) {}
void native_mmvq_il_v2_tune(int) {}
void native_mmvq_il_v2_pf(int) {}
bool native_mmvq_il_v2_enabled() { return false; }
void native_mmvq_il_v2_dispatch(int type, const void* weights, const void* x_q8_1, const void* x_il,
                                float* y, int n_in, int n_out, int ncols, void* stream) {
    native_mmvq_il(type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream);
}

#endif  // !__HIPCC__

}  // namespace strata::kernels
