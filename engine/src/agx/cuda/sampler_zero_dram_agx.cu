// src/agx/cuda/sampler_zero_dram_agx.cu - Lane B Zero-DRAM Split-Head BM=64 Top-64 & DIST_TOPK sidecar (B-08).
// Standalone -rdc=false CUDA TU compiled strictly under STRATA_AGX_EXT (q4_lite only).
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/cuda/topk64_types.hpp"
#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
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
__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}
__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kSplitPerLane = 32;

__device__ __forceinline__ double gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

enum class SampledPath { Split, OneBlock, Old };
inline bool s_env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}
inline bool gumbel_env() {
    static const bool on = s_env_flag("STRATA_SPEC_GUMBEL");
    return on;
}
inline SampledPath sampled_path() {
    static const SampledPath path = s_env_flag("STRATA_OLD_SAMPLER")         ? SampledPath::Old
                                    : s_env_flag("STRATA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                                             : SampledPath::Split;
    return path;
}

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

inline bool dense_i8_tc_supported() {
#if !defined(__HIPCC__)
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = major >= 8;
    cached = ok ? 1 : 0;
    return ok;
#else
    return false;
#endif
}

constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
#if defined(__CUDA_ARCH__)
    const uint32_t q_even = q4_bytes;
    const uint32_t q_odd = q4_bytes >> 4;
    const uint32_t el = __byte_perm(kIq4NlW0, kIq4NlW1, q_even & 0x07070707u);
    const uint32_t ol = __byte_perm(kIq4NlW0, kIq4NlW1, q_odd  & 0x07070707u);
    const uint32_t eh = __byte_perm(kIq4NlW2, kIq4NlW3, q_even & 0x07070707u);
    const uint32_t oh = __byte_perm(kIq4NlW2, kIq4NlW3, q_odd  & 0x07070707u);
    return make_uint2(
        __byte_perm(el, eh, 0x3210u | ((q_even & 0x08080808u) >> 1)),
        __byte_perm(ol, oh, 0x3210u | ((q_odd  & 0x08080808u) >> 1)));
#else
    (void) q4_bytes;
    return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Evaluate Q6_K superblock rows (lr0, lr1) across n in [n_lo .. n_hi) with 4x qh/ql reuse per n.
template <int NTILES>
__device__ __forceinline__ void eval_q6k_smem_nrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int n_lo, int n_hi, int g, int tig, float (&acc)[NTILES][4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll 1
    for (int n = n_lo; n < n_hi; ++n) {
#pragma unroll 1
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int b = 4 * n + qid;
                const int sub = 2 * b + half16;
                const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = __half2float(s_dx[t0 * 8 + b]);
                    const float dx1 = __half2float(s_dx[t1 * 8 + b]);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
    }
}

// Single sub-block b in 0..7 evaluator for KW=8 warps.
template <int NTILES>
__device__ __forceinline__ void eval_q6k_smem_one_b(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int b, int g, int tig, float (&acc)[NTILES][4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
    const int n = b >> 2;
    const int qid = b & 3;
    const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);

#pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        const int l0 = half16 * 16;
        const int sub = 2 * b + half16;
        const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
        const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
        const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
        const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
        const uint32_t src0 = v0 ? smem_ld32_b2(blk0 + ql_off + l0 + tig * 4) : 0u;
        const uint32_t src1 = v1 ? smem_ld32_b2(blk1 + ql_off + l0 + tig * 4) : 0u;
        const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
        const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
        const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = tok_base + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k16(d, a0, a1, b0);
            const int t0 = tok_base + nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            const float dx0 = __half2float(s_dx[t0 * 8 + b]);
            const float dx1 = __half2float(s_dx[t1 * 8 + b]);
            acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
        }
    }
}

// Stage BN*8 Q81Blocks (single K=256 chunk) from L2-resident xq into compact s_xq[BN*256] + s_dx[BN*8] (no /18 div!).
template <int BN>
__device__ __forceinline__ void load_q81_chunk_to_smem(
    const Q81Block* __restrict__ xq, int8_t* s_xq, __half* s_dx,
    int64_t n0, int64_t T, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        const int64_t t_glob = n0 + tk;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
        if (t_glob < T) {
            const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (k_blk0 + b)];
            s_dx[idx] = __low2half(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
        } else {
            s_dx[idx] = __ushort_as_half(0u);
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#endif  // !__HIPCC__ && __CUDA_ARCH__ >= 800

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Stage BN*8 Q81Blocks (K=256 chunk) from L2-resident xq into compact s_xq + s_dx + s_xs (for Q5_K min terms).
template <int BN>
__device__ __forceinline__ void load_q81_chunk_to_smem_xs(
    const Q81Block* __restrict__ xq, int8_t* s_xq, float* s_dx, float* s_xs,
    int T, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
        if (tk < T) {
            const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (k_blk0 + b)];
            const float dx = __low2float(blk.ds);
            s_dx[idx] = dx;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
            const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
            int qsum = __dp4a(0x01010101, (int) x0, 0);
            qsum = __dp4a(0x01010101, (int) x1, qsum);
            qsum = __dp4a(0x01010101, (int) x2, qsum);
            qsum = __dp4a(0x01010101, (int) x3, qsum);
            qsum = __dp4a(0x01010101, (int) x4, qsum);
            qsum = __dp4a(0x01010101, (int) x5, qsum);
            qsum = __dp4a(0x01010101, (int) x6, qsum);
            qsum = __dp4a(0x01010101, (int) x7, qsum);
            s_xs[idx] = dx * (float) qsum;
            d4[0] = make_uint4(x0, x1, x2, x3);
            d4[1] = make_uint4(x4, x5, x6, x7);
        } else {
            s_dx[idx] = 0.0f;
            s_xs[idx] = 0.0f;
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Evaluate Q5_K superblock rows (blk0, blk1) across pair index j in [j_lo .. j_hi) (each j covers sub-blocks 2*j, 2*j+1).
__device__ __forceinline__ void eval_q5k_smem_jrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const float* s_dx, const float* s_xs,
    int tok_base, int j_lo, int j_hi, int g, int tig, float (&acc)[4]) {
    const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
    const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
    const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
    const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
    const uint8_t* sc0_p = blk0 + 4;
    const uint8_t* sc1_p = blk1 + 4;
    const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
    const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
    const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
    const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
    const uint8_t* qs0_p = blk0 + 48;
    const uint8_t* qs1_p = blk1 + 48;
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int j = j_lo; j < j_hi; ++j) {
        const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int b = 2 * j + hi;
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
            if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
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

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

            acc[0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[0]));
            acc[1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[1]));
            acc[2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[2]));
            acc[3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[3]));
        }
    }
}

// Evaluate IQ4_XS superblock rows (blk0, blk1; 8B-aligned in SMEM) across sub-blocks b in [b_lo .. b_hi).
__device__ __forceinline__ void eval_iq4xs_smem_brange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx,
    int tok_base, int b_lo, int b_hi, int g, int tig, float (&acc)[4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
    const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
    const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
    const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
    const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int b = b_lo; b < b_hi; ++b) {
        const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
        const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
        const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
        const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

        const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
        const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
        const uint2 w0_lh = iq4nl_lut8(raw0);
        const uint2 w1_lh = iq4nl_lut8(raw1);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

        const float dx0 = __half2float(s_dx[t0 * 8 + b]);
        const float dx1 = __half2float(s_dx[t1 * 8 + b]);
        acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
        acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
        acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
    }
}

#endif  // !__HIPCC__ && __CUDA_ARCH__ >= 800


static constexpr uint32_t kFullMask = 0xFFFFFFFFu;
static constexpr uint64_t kSpecCtrAccept = 0ull;

__device__ int sampled_probs_warp(const float* sel_logit, int k, const SamplerParams& p, double* ex) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        __syncwarp();
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    return n_keep;
}
static constexpr uint64_t kSpecCtrResid = 1ull;
static constexpr int kSpecQEntries = 1024;
static constexpr int kSpecQStride = 2 + 2 * kSpecQEntries;
static constexpr int kProposalSamplerErrorToken = -1;


__device__ __forceinline__ uint32_t philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                     uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    // 24 bits of mantissa, so the value is uniform in [0,1) with no rounding to 1.0
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

constexpr int kSelMax = 64;               // the widest top_k list, `sampler_kernel`'s KMAX

__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__device__ __forceinline__ void warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, bv, off);
        const int oi = __shfl_xor_sync(kFullMask, bi, off);
        take_first(bv, bi, ov, oi);
    }
}

template <bool kProb = false>
__device__ void sampled_tail_warp(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, float* prob_out = nullptr,
                                  const int32_t* __restrict__ sub_to_id = nullptr,
                                  const uint64_t* __restrict__ counters_d = nullptr,
                                  float* max_prob_out = nullptr) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.01f ? (1.0f / p.temperature) : 100.0f;

    // Load up to 2 candidates per lane into registers
    const float l0 = (lane < k) ? sel_logit[lane] : -1e30f;
    const float l1 = (lane + 32 < k) ? sel_logit[lane + 32] : -1e30f;
    const int id0 = (lane < k) ? sel_ids[lane] : 0;
    const int id1 = (lane + 32 < k) ? sel_ids[lane + 32] : 0;

    // 1. Warp-parallel Maximum Logit Reduction
    float my_max = fmaxf(l0, l1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFFu, my_max, mask));
    }

    // Condition 3 sentinel guard: NaN / -inf
    if (my_max <= -1e20f || !isfinite(my_max)) {
        if (lane == 0) {
            const int pi = (k > 0) ? (k - 1) : 0;
            out[t] = sel_ids[pi];
            if constexpr (kProb) {
                if (prob_out != nullptr) *prob_out = 1.0f;
                if (max_prob_out != nullptr) *max_prob_out = 1.0f;
            }
        }
        return;
    }

    // 2. Softmax Exponentials and Normalization (FP32)
    const float e0 = (lane < k) ? expf(l0 - my_max) : 0.0f;
    const float e1 = (lane + 32 < k) ? expf(l1 - my_max) : 0.0f;
    float my_sum = e0 + e1;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        my_sum += __shfl_xor_sync(0xFFFFFFFFu, my_sum, mask);
    }
    const float inv_sum = (my_sum > 0.0f) ? (1.0f / my_sum) : 0.0f;
    const float p0 = e0 * inv_sum;
    const float p1 = e1 * inv_sum;

    // 3. Top-P Cumulative Distribution Scan
    int n_keep = k;
    if (p.top_p < 1.0f) {
        float scan0 = p0;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float val = __shfl_up_sync(0xFFFFFFFFu, scan0, offset);
            if (lane >= offset) scan0 += val;
        }

        const float total0 = __shfl_sync(0xFFFFFFFFu, scan0, 31);
        float scan1 = p1;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float val = __shfl_up_sync(0xFFFFFFFFu, scan1, offset);
            if (lane >= offset) scan1 += val;
        }
        scan1 += total0;

        const bool over0 = (lane < k) && (scan0 >= p.top_p);
        const bool over1 = (lane + 32 < k) && (scan1 >= p.top_p);
        const unsigned mask0 = __ballot_sync(0xFFFFFFFFu, over0);
        const unsigned mask1 = __ballot_sync(0xFFFFFFFFu, over1);

        int cut = k;
        if (mask0 != 0) cut = __ffs(mask0);
        else if (mask1 != 0) cut = 32 + __ffs(mask1);
        if (cut < p.min_keep) cut = (p.min_keep < k) ? p.min_keep : k;
        n_keep = cut;
    }

    // 4. Min-P Truncation in Logit Space
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        const bool drop0 = (lane < n_keep) && (l0 < thresh);
        const bool drop1 = (lane + 32 < n_keep) && (l1 < thresh);
        const unsigned dmask0 = __ballot_sync(0xFFFFFFFFu, drop0);
        const unsigned dmask1 = __ballot_sync(0xFFFFFFFFu, drop1);
        if (dmask0 != 0) n_keep = __ffs(dmask0) - 1;
        else if (dmask1 != 0) n_keep = 32 + __ffs(dmask1) - 1;
    }

    // 5. Temperature Scaling & Final Selection
    const float sl0 = (lane < n_keep) ? (l0 * inv_t) : -1e30f;
    const float sl1 = (lane + 32 < n_keep) ? (l1 * inv_t) : -1e30f;
    float s_max = fmaxf(sl0, sl1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, mask));
    }

    float sp0 = 0.0f, sp1 = 0.0f;
    if (inv_t > 20.0f) {
        const double de0 = (lane < n_keep) ? exp((double) sl0 - (double) s_max) : 0.0;
        const double de1 = (lane + 32 < n_keep) ? exp((double) sl1 - (double) s_max) : 0.0;
        double d_sum = de0 + de1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, mask);
        }
        const double d_inv = (d_sum > 0.0) ? (1.0 / d_sum) : 0.0;
        sp0 = (float) (de0 * d_inv);
        sp1 = (float) (de1 * d_inv);
    } else {
        const float se0 = (lane < n_keep) ? expf(sl0 - s_max) : 0.0f;
        const float se1 = (lane + 32 < n_keep) ? expf(sl1 - s_max) : 0.0f;
        float s_sum = se0 + se1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            s_sum += __shfl_xor_sync(0xFFFFFFFFu, s_sum, mask);
        }
        const float s_inv = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
        sp0 = se0 * s_inv;
        sp1 = se1 * s_inv;
    }

    const uint64_t ctr = counters_d != nullptr ? counters_d[t] : p.counter + (uint64_t) t;
    if (p.gumbel) {
        const int id_t0 = (sub_to_id != nullptr && lane < n_keep) ? sub_to_id[id0] : id0;
        const int id_t1 = (sub_to_id != nullptr && lane + 32 < n_keep) ? sub_to_id[id1] : id1;
        const float r0 = (lane < n_keep) ? (sp0 / gumbel_exp(p.seed, ctr, (uint32_t) id_t0)) : -1.0f;
        const float r1 = (lane + 32 < n_keep) ? (sp1 / gumbel_exp(p.seed, ctr, (uint32_t) id_t1)) : -1.0f;
        float best_r = fmaxf(r0, r1);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            best_r = fmaxf(best_r, __shfl_xor_sync(0xFFFFFFFFu, best_r, mask));
        }
        const bool win0 = (lane < n_keep) && (r0 == best_r);
        const bool win1 = (lane + 32 < n_keep) && (r1 == best_r);
        const unsigned wmask0 = __ballot_sync(0xFFFFFFFFu, win0);
        const unsigned wmask1 = __ballot_sync(0xFFFFFFFFu, win1);
        int win = 0;
        if (wmask0 != 0) win = __ffs(wmask0) - 1;
        else if (wmask1 != 0) win = 32 + __ffs(wmask1) - 1;
        if constexpr (kProb) {
            if (max_prob_out != nullptr && lane == 0) *max_prob_out = (n_keep > 0) ? (float) sp0 : 1.0f;
        }
        if (lane == (win & 31)) {
            const int s = (win < 32) ? id0 : id1;
            out[t] = s;
            if constexpr (kProb) {
                if (prob_out != nullptr) *prob_out = (n_keep > 0) ? (float)((win < 32) ? sp0 : sp1) : 1.0f;
            }
        }
        return;
    }

    float qscan0 = sp0;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float val = __shfl_up_sync(0xFFFFFFFFu, qscan0, offset);
        if (lane >= offset) qscan0 += val;
    }
    const float qtotal0 = __shfl_sync(0xFFFFFFFFu, qscan0, 31);
    float qscan1 = sp1;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float val = __shfl_up_sync(0xFFFFFFFFu, qscan1, offset);
        if (lane >= offset) qscan1 += val;
    }
    qscan1 += qtotal0;

    const float u = philox_uniform(p.seed, ctr);
    const bool pick0 = (lane < n_keep) && (qscan0 > u);
    const bool pick1 = (lane + 32 < n_keep) && (qscan1 > u);
    const unsigned pmask0 = __ballot_sync(0xFFFFFFFFu, pick0);
    const unsigned pmask1 = __ballot_sync(0xFFFFFFFFu, pick1);

    int win = 0;
    if (pmask0 != 0) win = __ffs(pmask0) - 1;
    else if (pmask1 != 0) win = 32 + __ffs(pmask1) - 1;
    else win = (n_keep > 0) ? (n_keep - 1) : 0;

    if constexpr (kProb) {
        if (max_prob_out != nullptr && lane == 0) *max_prob_out = (n_keep > 0) ? (float) sp0 : 1.0f;
    }
    if (lane == (win & 31)) {
        const int s = (win < 32) ? id0 : id1;
        out[t] = s;
        if constexpr (kProb) {
            if (prob_out != nullptr) {
                *prob_out = (n_keep > 0) ? (float)((win < 32) ? sp0 : sp1) : 1.0f;
            }
        }
    }
}

constexpr int kSplitWarpSpan = 32 * kSplitPerLane;              // 1,024 logits per warp
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;   // 4,096 logits per block
constexpr int kSplitMaxBlocks = 64;                             // lists the merge holds: n_vocab <= 262,144
constexpr int kSplitMaxRows = 64;                               // rows per split launch (the scratch's bound)

/// Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and
/// padded with sentinels - into their first `k`: `sink(i, value, id)` runs in every lane for i = 0..k-1 with the
/// same pair.  Lane owns lists `lane` and `lane + 32`; a round takes the first of all heads and advances the list
/// it came from.  An id is in one list at most (the lists cover disjoint logits), so exactly one head matches.
template <typename Sink>
__device__ __forceinline__ void warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                 Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

static int2* split_scratch(void* stream, size_t entries) {
    (void) stream;
    static thread_local int2* buf = nullptr;
    static thread_local size_t cap = 0;
    if (entries <= cap) return buf;
    if (buf != nullptr) (void) cudaFree(buf);
    buf = nullptr; cap = 0;
    if (cudaMalloc(&buf, entries * sizeof(int2)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    cap = entries;
    return buf;
}

}  // namespace

#include "strata/agx/cuda/dense_bm64_topk64.cuh"

static_assert(kDistSplitBlockSpan == kSplitBlockSpan, "kDistSplitBlockSpan mismatch");
static_assert(kDistSplitMaxBlocks == kSplitMaxBlocks, "kDistSplitMaxBlocks mismatch");
static_assert(kDistSplitMaxK == kSelMax, "kDistSplitMaxK mismatch");
static_assert(kDistSplitMaxRows == kSplitMaxRows, "kDistSplitMaxRows mismatch");
#if !defined(__HIPCC__)
namespace {

/// Distributed split-head Stage 1: runs locally on each split-head GPU over its contiguous half of
/// the vocabulary [vocab_offset, vocab_offset + half_rows) and emits exact global token IDs + FP32
/// logit bits into `cand` ([n_rows, n_blocks_half, k_stride]). Supports greedy (k=1) and sampled
/// (k <= 64) rows with optional per-row repeat/freq/presence penalties; 0 spills on sm_86 & sm_89.
__global__ void __launch_bounds__(kSplitWarps * 32)
sampler_dist_split_part_slots_kernel(const float* __restrict__ logits_half, int half_rows, int vocab_offset,
                                     int full_n_vocab, const SamplerSlotRow* __restrict__ rows, int k_stride,
                                     int n_blocks_half, int2* __restrict__ cand) {
    const int t = (int) blockIdx.y;
    const SamplerSlotRow row = rows[t];
    const SamplerParams p = row.params;
    const bool is_greedy = p.greedy || p.temperature <= 0.0f;
    const int k = is_greedy ? 1 : sampled_k(p.top_k, full_n_vocab);
    const float* l = logits_half + (size_t) row.logits_row * (size_t) half_rows;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo_local = (int) blockIdx.x * kSplitBlockSpan;
    const int blo_global = vocab_offset + blo_local;

    const int* hrow = row.history;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < row.history_len ? p.penalty_last_n : row.history_len;
        if (hlen < 0) hlen = 0;
        hrow += row.history_len - hlen;
    }
    __shared__ unsigned int bits[kSplitBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSplitBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        const int hi_global = vocab_offset + half_rows;
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= blo_global && h < hi_global && (h - blo_global) < kSplitBlockSpan)
                atomicOr(&bits[(h - blo_global) >> 5], 1u << ((h - blo_global) & 31));
        }
        __syncthreads();
    }

    const int lo_local = blo_local + warp * kSplitWarpSpan;
    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v_local = lo_local + 32 * j + lane;
        s[j] = v_local < half_rows ? l[v_local] : __int_as_float(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v_local = lo_local + 32 * j + lane;
            const int b = v_local - blo_local;
            if (v_local < half_rows && (bits[b >> 5] & (1u << (b & 31))))
                s[j] = apply_penalties(s[j], history_count(hrow, hlen, vocab_offset + v_local), p);
        }
    }

    __shared__ int2 wl[kSplitWarps][kSelMax];
    float prev_v = __int_as_float(0x7f800000);
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = full_n_vocab, i1 = full_n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int vl0 = lo_local + 32 * j + lane;
            const int v0 = vocab_offset + vl0;
            const int v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= full_n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(full_n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * (size_t) n_blocks_half + (size_t) blockIdx.x) * (size_t) k_stride;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, full_n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
        for (int r = k + lane; r < k_stride; r += 32) dst[r] = make_int2(full_n_vocab, (int) 0xff800000u);
    }
}

/// Distributed split-head Stage 2: merges nb0 + nb1 <= 64 block candidate lists per row on the
/// merge GPU and executes the exact same tail (greedy or sampled_tail_warp) at 0-ULP parity.
__global__ void __launch_bounds__(32)
sampler_dist_split_merge_slots_kernel(const int2* __restrict__ cand0, int nb0,
                                      const int2* __restrict__ cand1, int nb1,
                                      int k_stride, int full_n_vocab,
                                      const SamplerSlotRow* __restrict__ rows, int gumbel,
                                      int* __restrict__ out, int2* __restrict__ merged_topk_out) {
    const int t = (int) blockIdx.x, lane = (int) threadIdx.x;
    const SamplerSlotRow row = rows[t];
    SamplerParams p = row.params;
    const bool is_greedy = p.greedy || p.temperature <= 0.0f;
    p.gumbel = p.gumbel || (gumbel != 0);
    const int k = is_greedy ? 1 : sampled_k(p.top_k, full_n_vocab);
    const int n_blocks_tot = nb0 + nb1;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    const int n0 = nb0 * k_stride;
    const int n1 = nb1 * k_stride;
    const int2* s0 = cand0 + (size_t) t * (size_t) n0;
    for (int e = lane; e < n0; e += 32) lists[e] = s0[e];
    if (nb1 > 0 && cand1 != nullptr) {
        const int2* s1 = cand1 + (size_t) t * (size_t) n1;
        for (int e = lane; e < n1; e += 32) lists[n0 + e] = s1[e];
    }
    __syncwarp();
    warp_merge_lists(lists, n_blocks_tot, k_stride, k, full_n_vocab, [&](int i, float v, int id) {
        if (lane == 0) {
            const int clean_id = id < full_n_vocab ? id : 0;
            sel_ids[i] = clean_id;
            sel_logit[i] = v;
            if (merged_topk_out != nullptr) {
                merged_topk_out[(size_t) t * (size_t) k_stride + (size_t) i] =
                    make_int2(clean_id, __float_as_int(v));
            }
        }
    });
    __syncwarp();
    if (merged_topk_out != nullptr) {
        for (int r = k + lane; r < k_stride; r += 32) {
            merged_topk_out[(size_t) t * (size_t) k_stride + (size_t) r] =
                make_int2(full_n_vocab, (int) 0xff800000u);
        }
    }
    if (is_greedy) {
        if (lane == 0) out[row.out_idx] = sel_ids[0];
        return;
    }
    sampled_tail_warp(sel_ids, sel_logit, k, p, 0, out + row.out_idx);
}

/// Distributed split-head Stage 2 for speculative verification (0-ULP match with spec_verify_merge_kernel).
template <bool Augmented>
__global__ void __launch_bounds__(32)
sampler_dist_split_merge_spec_kernel(const int2* __restrict__ cand0, int nb0,
                                     const int2* __restrict__ cand1, int nb1,
                                     int k_stride, int full_n_vocab, const SamplerParams p, int k, int T,
                                     const int32_t* __restrict__ dtok, const int32_t* __restrict__ qbuf, int n_q,
                                     int* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int n_blocks_tot = nb0 + nb1;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ double rw[kSelMax];
    const int n0 = nb0 * k_stride;
    const int n1 = nb1 * k_stride;
    const int2* s0 = cand0 + (size_t) t * (size_t) n0;
    for (int e = lane; e < n0; e += 32) lists[e] = s0[e];
    if (nb1 > 0 && cand1 != nullptr) {
        const int2* s1 = cand1 + (size_t) t * (size_t) n1;
        for (int e = lane; e < n1; e += 32) lists[n0 + e] = s1[e];
    }
    __syncwarp();
    warp_merge_lists(lists, n_blocks_tot, k_stride, k, full_n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < full_n_vocab ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    const int n_keep = sampled_probs_warp(sel_logit, k, p, ex);
    const uint64_t pos = p.counter + (uint64_t) t;
    const int d = t < T - 1 ? dtok[t] : -1;
    const bool has_q = t < n_q;
    const int32_t* qid = has_q ? qbuf + (size_t) t * strata::core::kSpecQStride : nullptr;
    const float* qpr = has_q ? (const float*) (qid + strata::core::kSpecQEntries) : nullptr;
    const auto kind = strata::core::proposal::rowkind(t, T, n_q);
    int dec = 0, point = 1;
    if (lane == 0 && d >= 0) {
        double pd = 0.0;
        for (int i = 0; i < n_keep; ++i)
            if (sel_ids[i] == d) { pd = ex[i]; break; }
        double qd = -1.0;
        if (has_q)
            for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i)
                if (qid[i] == d) { qd = (double) qpr[i]; break; }
        point = qd > 0.0 ? 0 : 1;
        const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
        dec = (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) ? 1 : 2;
        if constexpr (Augmented) {
            if (has_q && (!(qd > 0.0) || !isfinite(qd))) dec = 3;
        }
    }
    if constexpr (Augmented) {
        if (lane == 0 && kind == strata::core::proposal::RowKind::MuOffer && (d < 0 || d >= full_n_vocab)) dec = 3;
        if (lane == 0 && kind == strata::core::proposal::RowKind::NullTail) {
            dec = 2; point = 0;
        }
    }
    dec = __shfl_sync(kFullMask, dec, 0);
    point = __shfl_sync(kFullMask, point, 0);
    if (dec == 2) {
        for (int i = lane; i < n_keep; i += 32) {
            double wi;
            if (point) {
                wi = sel_ids[i] == d ? 0.0 : ex[i];
            } else {
                double qi = 0.0;
                for (int j = 0; j < strata::core::kSpecQEntries && qid[j] >= 0; ++j)
                    if (qid[j] == sel_ids[i]) { qi = (double) qpr[j]; break; }
                wi = ex[i] - qi;
                if (wi < 0.0) wi = 0.0;
            }
            rw[i] = wi;
        }
        __syncwarp();
    }
    if (lane == 0) {
        int tok;
        if (dec == 3) {
            tok = strata::core::proposal::kProposalSamplerErrorToken;
        } else if (dec == 0) {
            const float u = philox_uniform(p.seed, pos);
            double cum = 0.0;
            tok = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok = sel_ids[i]; break; }
            }
        } else if (dec == 1) {
            tok = d;
        } else {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += rw[i];
            if (!(sum > 0.0)) {
                if constexpr (Augmented) {
                    tok = kind == strata::core::proposal::RowKind::NullTail
                        ? strata::core::proposal::kProposalSamplerErrorToken : d;
                } else {
                    tok = d;
                }
            } else {
                const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrResid);
                double cum = 0.0;
                int last = -1;
                tok = sel_ids[0];
                bool done = false;
                for (int i = 0; i < n_keep; ++i) {
                    if (!(rw[i] > 0.0)) continue;
                    last = i;
                    cum += rw[i] / sum;
                    if ((double) u < cum) { tok = sel_ids[i]; done = true; break; }
                }
                if (!done && last >= 0) tok = sel_ids[last];
            }
        }
        out[t] = tok;
    }
}

}  // namespace

bool sampler_dist_split_supported_agx(int split_rows0, int split_rows1, const SamplerSlotRow* rows, int n_rows,
                                 int& nb0_out, int& nb1_out, int& k_stride_out, void* stream) {
    nb0_out = 0;
    nb1_out = 0;
    k_stride_out = 0;
    if (split_rows0 <= 0 || split_rows1 <= 0 || rows == nullptr || n_rows < 1 || n_rows > kSplitMaxRows)
        return false;
    if (sampled_path() != SampledPath::Split || stream_capturing(stream)) return false;
    const int nb0 = (split_rows0 + kSplitBlockSpan - 1) / kSplitBlockSpan;
    const int nb1 = (split_rows1 + kSplitBlockSpan - 1) / kSplitBlockSpan;
    if (nb0 <= 0 || nb1 <= 0 || nb0 + nb1 > kSplitMaxBlocks) return false;
    const int full_n_vocab = split_rows0 + split_rows1;
    int k_stride = 0;
    for (int i = 0; i < n_rows; ++i) {
        const auto& r = rows[i];
        if (r.logits_row < 0 || r.out_idx < 0) return false;
        if (r.params.logit_bias != nullptr) return false;
        const bool is_greedy = r.params.greedy || r.params.temperature <= 0.0f;
        if (!is_greedy && r.params.top_k > kSelMax) return false;
        if (r.params.penalty_last_n > 0 && (r.history == nullptr || r.history_len <= 0)) return false;
        const int kr = is_greedy ? 1 : sampled_k(r.params.top_k, full_n_vocab);
        if (kr > k_stride) k_stride = kr;
    }
    if (k_stride <= 0 || k_stride > kSelMax) return false;
    nb0_out = nb0;
    nb1_out = nb1;
    k_stride_out = k_stride;
    return true;
}

bool sampler_dist_split_part_slots_agx(const float* logits_half, int half_rows, int vocab_offset, int full_n_vocab,
                                  const SamplerSlotRow* rows_dev, int n_rows, int k_stride, int nb_half,
                                  void* cand_half, void* stream) {
    if (!logits_half || !rows_dev || !cand_half || half_rows <= 0 || vocab_offset < 0 ||
        vocab_offset + half_rows > full_n_vocab || n_rows < 1 || n_rows > kSplitMaxRows ||
        k_stride < 1 || k_stride > kSelMax || nb_half < 1 || nb_half > kSplitMaxBlocks)
        return false;
    sampler_dist_split_part_slots_kernel<<<dim3((unsigned) nb_half, (unsigned) n_rows), kSplitWarps * 32, 0,
                                           (cudaStream_t) stream>>>(
        logits_half, half_rows, vocab_offset, full_n_vocab, rows_dev, k_stride, nb_half,
        static_cast<int2*>(cand_half));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_dist_split_part_slots launch: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool sampler_dist_split_merge_slots_agx(const void* cand0, int nb0, const void* cand1, int nb1, int k_stride,
                                   int full_n_vocab, const SamplerSlotRow* rows_dev, int n_rows, int* out,
                                   void* stream, void* merged_topk_out) {
    if (!cand0 || !rows_dev || !out || nb0 < 1 || nb1 < 0 || nb0 + nb1 > kSplitMaxBlocks ||
        (nb1 > 0 && !cand1) || k_stride < 1 || k_stride > kSelMax || full_n_vocab <= 0 ||
        n_rows < 1 || n_rows > kSplitMaxRows)
        return false;
    sampler_dist_split_merge_slots_kernel<<<(unsigned) n_rows, 32, 0, (cudaStream_t) stream>>>(
        static_cast<const int2*>(cand0), nb0, static_cast<const int2*>(cand1), nb1,
        k_stride, full_n_vocab, rows_dev, gumbel_env() ? 1 : 0, out,
        static_cast<int2*>(merged_topk_out));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_dist_split_merge_slots launch: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool sampler_dist_split_merge_spec_agx(const void* cand0, int nb0, const void* cand1, int nb1, int k_stride,
                                  int full_n_vocab, const SamplerParams& p, int n_tokens,
                                  const int32_t* dtok, const int32_t* qbuf, int n_q, bool augmented,
                                  int* out, void* stream) {
    if (!cand0 || !out || nb0 < 1 || nb1 < 0 || nb0 + nb1 > kSplitMaxBlocks || (nb1 > 0 && !cand1) ||
        k_stride < 1 || k_stride > kSelMax || full_n_vocab <= 0 || n_tokens < 1 || n_tokens > kSplitMaxRows ||
        p.greedy || p.temperature <= 0.0f)
        return false;
    if (augmented && (n_q < 0 || n_q > n_tokens || (n_q > 0 && qbuf == nullptr) || (n_tokens > 1 && dtok == nullptr)))
        return false;
    const int k = sampled_k(p.top_k, full_n_vocab);
    if (k > k_stride) return false;
    if (augmented) {
        sampler_dist_split_merge_spec_kernel<true><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            static_cast<const int2*>(cand0), nb0, static_cast<const int2*>(cand1), nb1,
            k_stride, full_n_vocab, p, k, n_tokens, dtok, qbuf, n_q, out);
    } else {
        sampler_dist_split_merge_spec_kernel<false><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            static_cast<const int2*>(cand0), nb0, static_cast<const int2*>(cand1), nb1,
            k_stride, full_n_vocab, p, k, n_tokens, dtok, qbuf, n_q, out);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if (!augmented) std::fprintf(stderr, "sample_dist_split_merge_spec launch: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool sampler_full_topk_slots_for_test_agx(const float* logits_full, int full_n_vocab, const SamplerSlotRow* rows_host,
                                     int n_rows, int k_stride, int* out, void* merged_topk_out, void* stream) {
    if (!logits_full || !rows_host || !out || full_n_vocab <= 0 || n_rows < 1 || n_rows > kSplitMaxRows ||
        k_stride < 1 || k_stride > kSelMax || stream_capturing(stream))
        return false;
    const int n_blocks = (full_n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    if (n_blocks < 1 || n_blocks > kSplitMaxBlocks) return false;
    const size_t entries = (size_t) n_rows * (size_t) n_blocks * (size_t) k_stride;
    const size_t meta_entries = ((size_t) n_rows * sizeof(SamplerSlotRow) + sizeof(int2) - 1) / sizeof(int2);
    int2* scratch = split_scratch(stream, entries + meta_entries);
    if (!scratch) return false;
    auto* rows_dev = reinterpret_cast<SamplerSlotRow*>(scratch + entries);
    if (cudaMemcpyAsync(rows_dev, rows_host, (size_t) n_rows * sizeof(SamplerSlotRow), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess)
        return false;
    if (!sampler_dist_split_part_slots_agx(logits_full, full_n_vocab, 0, full_n_vocab, rows_dev, n_rows, k_stride,
                                      n_blocks, scratch, stream))
        return false;
    return sampler_dist_split_merge_slots_agx(scratch, n_blocks, nullptr, 0, k_stride, full_n_vocab, rows_dev, n_rows,
                                         out, stream, merged_topk_out);
}
#else
bool sampler_dist_split_supported_agx(int, int, const SamplerSlotRow*, int, int& nb0_out, int& nb1_out, int& k_stride_out, void*) {
    nb0_out = nb1_out = k_stride_out = 0;
    return false;
}
bool sampler_dist_split_part_slots_agx(const float*, int, int, int, const SamplerSlotRow*, int, int, int, void*, void*) {
    return false;
}
bool sampler_dist_split_merge_slots_agx(const void*, int, const void*, int, int, int, const SamplerSlotRow*, int, int*, void*, void*) {
    return false;
}
bool sampler_dist_split_merge_spec_agx(const void*, int, const void*, int, int, int, const SamplerParams&, int,
                                  const int32_t*, const int32_t*, int, bool, int*, void*) {
    return false;
}
bool sampler_full_topk_slots_for_test_agx(const float*, int, const SamplerSlotRow*, int, int, int*, void*, void*) {
    return false;
}
#endif

}  // namespace strata::kernels

namespace strata::agx::decode {

bool sampler_dist_split_supported_agx(int split_rows0, int split_rows1,
                                      const strata::kernels::SamplerSlotRow* rows, int n_rows,
                                      int& nb0_out, int& nb1_out, int& k_stride_out, void* stream) {
    return strata::kernels::sampler_dist_split_supported_agx(
        split_rows0, split_rows1, rows, n_rows, nb0_out, nb1_out, k_stride_out, stream);
}
bool sampler_dist_split_part_slots_agx(const float* logits_half, int half_rows, int vocab_offset,
                                       int full_n_vocab,
                                       const strata::kernels::SamplerSlotRow* rows_dev, int n_rows,
                                       int k_stride, int nb_half, void* cand_half, void* stream) {
    return strata::kernels::sampler_dist_split_part_slots_agx(
        logits_half, half_rows, vocab_offset, full_n_vocab, rows_dev, n_rows, k_stride, nb_half, cand_half, stream);
}
bool sampler_dist_split_merge_slots_agx(const void* cand0, int nb0, const void* cand1, int nb1,
                                        int k_stride, int full_n_vocab,
                                        const strata::kernels::SamplerSlotRow* rows_dev,
                                        int n_rows, int* out, void* stream,
                                        void* merged_topk_out) {
    return strata::kernels::sampler_dist_split_merge_slots_agx(
        cand0, nb0, cand1, nb1, k_stride, full_n_vocab, rows_dev, n_rows, out, stream, merged_topk_out);
}
bool sampler_dist_split_merge_spec_agx(const void* cand0, int nb0, const void* cand1, int nb1,
                                       int k_stride, int full_n_vocab,
                                       const strata::kernels::SamplerParams& p, int n_tokens,
                                       const int32_t* dtok, const int32_t* qbuf, int n_q,
                                       bool augmented, int* out, void* stream) {
    return strata::kernels::sampler_dist_split_merge_spec_agx(
        cand0, nb0, cand1, nb1, k_stride, full_n_vocab, p, n_tokens, dtok, qbuf, n_q, augmented, out, stream);
}
bool sampler_full_topk_slots_for_test_agx(const float* logits_full, int full_n_vocab,
                                          const strata::kernels::SamplerSlotRow* rows_host,
                                          int n_rows, int k_stride, int* out,
                                          void* merged_topk_out, void* stream) {
    return strata::kernels::sampler_full_topk_slots_for_test_agx(
        logits_full, full_n_vocab, rows_host, n_rows, k_stride, out, merged_topk_out, stream);
}
bool dense_bm64_topk64_prepare_agx(int ggml_type, int n_in, int half_rows, int max_t) {
    return strata::kernels::dense_bm64_topk64_prepare_agx(ggml_type, n_in, half_rows, max_t);
}
bool dense_bm64_topk64_ready_agx(int ggml_type, int n_in, int half_rows, int T) {
    return strata::kernels::dense_bm64_topk64_ready_agx(ggml_type, n_in, half_rows, T);
}
bool dense_bm64_topk64_mmvq_agx(int ggml_type, const void* w, const void* xq, void* cand_half,
                                uint32_t* nf_half, int n_in, int half_rows, int vocab_offset,
                                int T, int k_stride, void* stream, int full_n_vocab,
                                const strata::kernels::Topk64PenaltyTable* pen_table,
                                int pen_row_offset) {
    return strata::kernels::dense_bm64_topk64_mmvq_agx(
        ggml_type, w, xq, cand_half, nf_half, n_in, half_rows, vocab_offset, T, k_stride, stream,
        full_n_vocab, pen_table, pen_row_offset);
}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
