// src/agx/cuda/qsa_decode_attn_agx.cu - Strata-AGX Q4_0 QSA Decode Attention sidecar (-rdc=false).
//
// Ports opt-in AGX Q4_0 decode attention kernels from main (977aa8f6c):
//   - SMEM carveout (STRATA_QSA_SMEM_CARVEOUT)
//   - Coalesced Q4_0 chunk kernels (STRATA_QSA_Q4_COALESCE)
//   - Fast Q4_0 chunk kernels with 0-spill launch bounds (STRATA_QSA_ATTN_FAST, B-04)
//   - Split-head, nosplit min chunks, wave align, merge split min, MTP chunk256
//   - Indirect BatchStepMeta, PairChainCtrl (normal + clamped), QuadChainCtrl
//   - Optional fused FWHT256 + gate epilogue (rot_q / rot_out)
//
// Every path is opt-in (default 0) and compiled only when STRATA_AGX_EXT is defined.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_qsa_agx.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn_agx: G must be 4, 8, 12, or 16");
static_assert(HD == strata::core::kCompiledGeometry.head_dim, "qsa_decode_attn_agx: head_dim mismatch");
constexpr int CHUNK = 64;
constexpr int CHUNK_MTP256 = 256;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int kMergeU = 16;
constexpr int kMergeFastSplits = 16;
constexpr int kMergeFastU1 = 8;

template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
    (void) DPP;
    return __shfl_xor_sync(0xffffffffu, v, M);
}

template <bool DPP, int P_SZ> __device__ __forceinline__ float reduce12(const float (&part)[P_SZ], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        const float p_lo = part[i];
        const float p_hi = (i + 8 < P_SZ) ? part[i + 8] : 0.0f;
        r8[i] = (hi ? p_hi : p_lo) + shfl_x<DPP, 16>(hi ? p_lo : p_hi);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; };
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x) {
#if defined(STRATA_KV_FP8)
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, memory::KvFormat::Fp16};
#else
    QsaAttnPools p{};
#endif
    p.page_table = x.pages;
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}

inline int agx_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

inline bool agx_merge_v2_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : 1;
    }();
    return env != 0;
}


__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp); uniform per launch
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
// One int8-layout code as a float (before the scale): an INT8 code, or an E4M3 byte under --kv fp8 (builds without STRATA_KV_FP8: the plain cast)
#if defined(STRATA_KV_FP8)
#define Q8_CODE(p, c) (qsa_pools_fp8(p) ? kv_fp8_to_f32((uint8_t) (c)) : (float) (c))
#else
#define Q8_CODE(p, c) ((float) (c))
#endif
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false, bool SPLIT_HEAD = false, bool ROT = false, int CHUNK_SZ = CHUNK>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    constexpr int G_ACT = SPLIT_HEAD ? (G / 2) : G;
    const int kvh = SPLIT_HEAD ? (blockIdx.y / 2) : blockIdx.y;
    const int sub_head = SPLIT_HEAD ? (blockIdx.y % 2) : 0;
    const int head_offset = sub_head * G_ACT;

    __shared__ __align__(16) float sq[G_ACT][HD];
    __shared__ float sp[G_ACT][CHUNK_SZ];
    __shared__ long long srow[CHUNK_SZ];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_SZ;
    const int n_here = min(CHUNK_SZ, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G_ACT) {
            part_m[slot * G + head_offset + t] = -FLT_MAX;
            part_l[slot * G + head_offset + t] = 0.0f;
        }
        return;
    }
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    static_assert(!LANE_CELL || !SPLIT_HEAD, "lane_cell scoring requires unsplit heads");
    const float* q_sub = q + ((size_t) (kvh * G + head_offset)) * HD;
    if constexpr (ROT) {
        for (int h_rot = warp; h_rot < G_ACT; h_rot += WARPS) {
            const float* q_head = q_sub + (size_t) h_rot * HD;
            float reg[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) reg[i] = q_head[i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
            for (int h = 1; h < 32; h *= 2) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = reg[j];
                    const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
                    reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
                }
            }
#pragma unroll
            for (int h = 32; h < 256; h *= 2) {
                const int step_fwht = h / 32;
#pragma unroll
                for (int j = 0; j < 8; j += 2 * step_fwht) {
#pragma unroll
                    for (int k = 0; k < step_fwht; ++k) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step_fwht];
                        reg[j + k] = x + y;
                        reg[j + k + step_fwht] = x - y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
                sq[h_rot][sd] = reg[i];
            }
        }
    } else {
        for (int i = t; i < G_ACT * HD; i += THREADS) {
            const int d = i % HD;
            const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
            sq[i / HD][sd] = q_sub[i];
        }
    }
    for (int idx = t; idx < CHUNK_SZ; idx += THREADS) {
        long long r = -1;
        if (idx < n_here) {
            const int cell = ids[c0 + idx];
            if (cell >= 0) {
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[idx] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL && CHUNK_SZ == CHUNK) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float tree[HPT][5];
            float res[HPT];
#pragma unroll
            for (int idx = 0; idx < 32; ++idx) {
                const int l = (int) (__brev((unsigned) idx) >> 27);
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float cur = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    int m = idx;
                    bool stored = false;
#pragma unroll
                    for (int bit = 0; bit < 5; ++bit) {
                        if (!stored) {
                            if ((m & 1) == 0) {
                                tree[j][bit] = cur;
                                stored = true;
                            } else {
                                cur = tree[j][bit] + cur;
                                m >>= 1;
                            }
                        }
                    }
                    if (idx == 31) res[j] = cur;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
                sp[h0 + j][c] = res[j] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < (CHUNK_SZ == CHUNK ? CHUNK : n_here); c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G_ACT) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
            float k8[8];
            load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                part[h] = s;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = reduce12_gfx906(part, lane);
            const int head = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
            float k8[8];
            load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
            for (int h = 0; h < G_ACT; ++h) {
                const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G_ACT; h += WARPS) {
        if constexpr (CHUNK_SZ == 64) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            sp[h][lane] = ea;
            sp[h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        } else {
            float m_loc = -FLT_MAX;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                if (c < n_here && srow[c] >= 0) m_loc = fmaxf(m_loc, sp[h][c]);
            }
            const float m = warp_max(m_loc);
            float l_loc = 0.0f;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                const float e = (c < n_here && srow[c] >= 0 && !(m == -FLT_MAX)) ? __expf(sp[h][c] - m) : 0.0f;
                sp[h][c] = e;
                l_loc += e;
            }
            const float l = warp_sum(l_loc);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        }
    }
    __syncthreads();
    // values: thread t owns dimension t for all G_ACT heads.
    float acc[G_ACT];
#pragma unroll
    for (int h = 0; h < G_ACT; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G_ACT; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G_ACT; ++h)
        part_acc[((size_t) slot * G + head_offset + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false, bool SPLIT_HEAD = false, bool ROT = false, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12, SPLIT_HEAD, ROT, CHUNK_SZ>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride,
                                                                  const BatchStepMeta* __restrict__ meta = nullptr,
                                                                  const SlotQsaPtrs* __restrict__ slot_qsa = nullptr,
                                                                  const PairChainCtrl* __restrict__ pair_ctrl = nullptr
#ifdef STRATA_AGX_EXT
                                                                  , const QuadChainCtrl* __restrict__ quad_ctrl = nullptr
#endif
                                                                  ) {
    if (meta != nullptr && (int) blockIdx.z >= meta->active_S) return;
#ifdef STRATA_AGX_EXT
    const QsaAttnPools p = quad_ctrl != nullptr ? quad_ctrl->st_pools[blockIdx.z]
                           : (pair_ctrl != nullptr ? (blockIdx.z == 0 ? pair_ctrl->st0_pools : pair_ctrl->st1_pools)
                           : (meta != nullptr ? slot_qsa[meta->row_slot[blockIdx.z]].attn_pools : rows.p[blockIdx.z]));
#else
    const QsaAttnPools p = pair_ctrl != nullptr ? (blockIdx.z == 0 ? pair_ctrl->st0_pools : pair_ctrl->st1_pools)
                           : (meta != nullptr ? slot_qsa[meta->row_slot[blockIdx.z]].attn_pools : rows.p[blockIdx.z]);
#endif
    attn_chunk_body<KV_MODE, false, false, false, false, false, CHUNK_SZ>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                          part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}


// ---- STRATA_QSA_ATTN_FAST (SM89 coalesced Q4_0 chunk + 2-stage merge) ----
__device__ __forceinline__ uint32_t qsa_shf_r16(uint32_t lo, uint32_t hi) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, 16);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

// Load one 144-byte Q4_0 head row into 36 uint32_t words in SMEM using aligned vectorized __ldg loads
// (handles 16B, 4B, and odd 2B offsets without scalar LDG.U8).
__device__ __forceinline__ void load_q4_row_smem36(const uint8_t* __restrict__ row_ptr, uint32_t* dst36, int lane) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    if ((addr & 15u) == 0u) {
        if (lane < 9) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
            reinterpret_cast<uint4*>(dst36)[lane] = v;
        }
    } else if ((addr & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr);
        dst36[lane] = __ldg(p32 + lane);
        if (lane < 4) dst36[32 + lane] = __ldg(p32 + 32 + lane);
    } else if ((addr & 1u) == 0u) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(row_ptr);
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + 2);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst36);
        if (lane == 0) dst16[0] = __ldg(p16);
        if (lane == 1) dst16[71] = __ldg(p16 + 71);
        const uint32_t mid = __ldg(p32 + lane);
        dst16[1 + 2 * lane] = (uint16_t) (mid & 0xFFFFu);
        dst16[1 + 2 * lane + 1] = (uint16_t) (mid >> 16);
        if (lane < 3) {
            const uint32_t tail = __ldg(p32 + 32 + lane);
            dst16[65 + 2 * lane] = (uint16_t) (tail & 0xFFFFu);
            dst16[65 + 2 * lane + 1] = (uint16_t) (tail >> 16);
        }
    } else {
        uint8_t* dst8 = reinterpret_cast<uint8_t*>(dst36);
        for (int i = lane; i < 144; i += 32) dst8[i] = __ldg(row_ptr + i);
    }
}

__device__ __forceinline__ void load8_q4_smem(const uint32_t* sk, int lane, float* out) {
    const int kp = lane >> 3;
    const int sub = lane & 7;
    const int base_w = kp * 9;
    const bool odd_blk = (sub & 4) != 0;
    const bool hi_nib = (sub & 2) != 0;
    const bool hi_half = (sub & 1) != 0;
    uint16_t d_bits;
    uint32_t wa, wb;
    if (!odd_blk) {
        const uint32_t w0 = sk[base_w + 0];
        d_bits = (uint16_t) (w0 & 0xFFFFu);
        if (!hi_half) {
            const uint32_t w1 = sk[base_w + 1];
            const uint32_t w2 = sk[base_w + 2];
            wa = qsa_shf_r16(w0, w1);
            wb = qsa_shf_r16(w1, w2);
        } else {
            const uint32_t w2 = sk[base_w + 2];
            const uint32_t w3 = sk[base_w + 3];
            const uint32_t w4 = sk[base_w + 4];
            wa = qsa_shf_r16(w2, w3);
            wb = qsa_shf_r16(w3, w4);
        }
    } else {
        d_bits = (uint16_t) (sk[base_w + 4] >> 16);
        if (!hi_half) {
            wa = sk[base_w + 5];
            wb = sk[base_w + 6];
        } else {
            wa = sk[base_w + 7];
            wb = sk[base_w + 8];
        }
    }
    const float d = __half2float(__ushort_as_half(d_bits));
    const int sh = hi_nib ? 4 : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = (int) ((wa >> (k * 8 + sh)) & 0xFu) - 8;
        const int q1 = (int) ((wb >> (k * 8 + sh)) & 0xFu) - 8;
        out[k] = (float) q0 * d;
        out[k + 4] = (float) q1 * d;
    }
}

template <int GG>
__device__ __forceinline__ void fold_cell_fast(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 w0 = *reinterpret_cast<const float4*>(&w[0]);
        acc[0] = fmaf(w0.x, v, acc[0]);
        acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);
        acc[3] = fmaf(w0.w, v, acc[3]);
        const float4 w1 = *reinterpret_cast<const float4*>(&w[4]);
        acc[4] = fmaf(w1.x, v, acc[4]);
        acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);
        acc[7] = fmaf(w1.w, v, acc[7]);
        const float4 w2 = *reinterpret_cast<const float4*>(&w[8]);
        acc[8] = fmaf(w2.x, v, acc[8]);
        acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]);
        acc[11] = fmaf(w2.w, v, acc[11]);
    } else if constexpr (GG == 6) {
        const float4 w0 = *reinterpret_cast<const float4*>(&w[0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&w[4]);
        acc[0] = fmaf(w0.x, v, acc[0]);
        acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);
        acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);
        acc[5] = fmaf(w1.y, v, acc[5]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}

template <bool SPLIT_HEAD, bool ROT, bool WAVE_ALIGN = false, int CHUNK_SZ = CHUNK, typename PoolSrc>
__device__ __forceinline__ void attn_chunk_q4_fast_body(
    const float* __restrict__ q_base, PoolSrc pool_src, const int32_t* __restrict__ ids_base,
    const int32_t* __restrict__ step_base, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc_base, float* __restrict__ part_m_base, float* __restrict__ part_l_base,
    int n_chunks, int cap, long long scratch_stride) {
    constexpr int G_ACT = SPLIT_HEAD ? (G / 2) : G;
    constexpr int SPT_STRIDE = (G_ACT + 3) & ~3;

    union SharedMem {
        struct {
            __align__(16) float sq[G_ACT][HD];
            __align__(16) uint32_t sk[WARPS][4][36];
        } score;
        struct {
            __align__(16) float spt[CHUNK_SZ][SPT_STRIDE];
            __align__(16) uint32_t sv[8][36];
        } val;
    };
    __shared__ SharedMem sm;
    __shared__ float sp[G_ACT][CHUNK_SZ];
    __shared__ long long srow[CHUNK_SZ];

    {
    const float* q = q_base + (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    const int32_t* ids = ids_base + (size_t) blockIdx.z * (size_t) cap;
    const int32_t* step = step_base + (size_t) blockIdx.z * kStepCount;
    float* part_acc = part_acc_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* part_m = part_m_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* part_l = part_l_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    const QsaAttnPools p = pool_src();
    const int kvh = SPLIT_HEAD ? (blockIdx.y / 2) : blockIdx.y;
    const int sub_head = SPLIT_HEAD ? (blockIdx.y % 2) : 0;
    const int head_offset = sub_head * G_ACT;
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_SZ;
    const int n_here = min(CHUNK_SZ, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G_ACT) {
            part_m[slot * G + head_offset + t] = -FLT_MAX;
            part_l[slot * G + head_offset + t] = 0.0f;
        }
        if constexpr (!WAVE_ALIGN) return;
    } else {
    const float* q_sub = q + ((size_t) (kvh * G + head_offset)) * HD;
    if constexpr (ROT) {
        for (int h_rot = warp; h_rot < G_ACT; h_rot += WARPS) {
            const float* q_head = q_sub + (size_t) h_rot * HD;
            float reg[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) reg[i] = q_head[i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
            for (int h = 1; h < 32; h *= 2) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = reg[j];
                    const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
                    reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
                }
            }
#pragma unroll
            for (int h = 32; h < 256; h *= 2) {
                const int step_fwht = h / 32;
#pragma unroll
                for (int j = 0; j < 8; j += 2 * step_fwht) {
#pragma unroll
                    for (int k = 0; k < step_fwht; ++k) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step_fwht];
                        reg[j + k] = x + y;
                        reg[j + k + step_fwht] = x - y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                const int sd = d ^ ((d >> 3) & 4);
                sm.score.sq[h_rot][sd] = reg[i];
            }
        }
    } else {
        for (int i = t; i < G_ACT * HD; i += THREADS) {
            const int d = i % HD;
            const int sd = d ^ ((d >> 3) & 4);
            sm.score.sq[i / HD][sd] = __ldg(&q_sub[i]);
        }
    }
    for (int idx = t; idx < CHUNK_SZ; idx += THREADS) {
        long long r = -1;
        if (idx < n_here) {
            const int cell = __ldg(&ids[c0 + idx]);
            if (cell >= 0) {
                const long long page = (long long) __ldg(&p.page_table[cell / page_size]);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[idx] = r;
    }
    __syncthreads();

    // Score phase: 8 cells per warp in two 4-cell coalesced batches + reduce12 + bank-conflict-free swizzled sq
    const int hd = head_of_lane(lane);
    const bool k_aligned16 = ((reinterpret_cast<uintptr_t>(p.k_q4) & 15u) == 0u);
    auto score_q_head = [&](int h, const float (&k8)[8]) __attribute__((always_inline)) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sm.score.sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sm.score.sq[h][lane * 8 + (qflip ^ 4)]);
        return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
               k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
    };
    const int n_score_batches = (CHUNK_SZ == 64) ? 2 : ((n_here + 31) >> 5);
    for (int b_idx = 0; b_idx < n_score_batches; ++b_idx) {
        const int base_c = b_idx * 32 + warp;
        const bool all_ok = (srow[base_c + 0] >= 0) && (srow[base_c + 8] >= 0) &&
                            (srow[base_c + 16] >= 0) && (srow[base_c + 24] >= 0);
        unsigned valid_mask = 0u;
        if (all_ok) {
            if (k_aligned16) {
                const int j_a = lane / 9;
                const int w4_a = lane % 9;
                const long long r_a = srow[base_c + j_a * 8];
                const uint4 va = __ldg(reinterpret_cast<const uint4*>(p.k_q4 + r_a * 144) + w4_a);
                uint4 vb{};
                if (lane < 4) vb = __ldg(reinterpret_cast<const uint4*>(p.k_q4 + srow[base_c + 24] * 144) + (5 + lane));
                uint4* sk4 = reinterpret_cast<uint4*>(&sm.score.sk[warp][0][0]);
                sk4[lane] = va;
                if (lane < 4) sk4[32 + lane] = vb;
            } else {
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    load_q4_row_smem36(p.k_q4 + srow[base_c + j * 8] * 144, sm.score.sk[warp][j], lane);
                }
            }
            valid_mask = 0xFu;
        } else {
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int c = base_c + j * 8;
                const long long rc = srow[c];
                if (rc >= 0) {
                    load_q4_row_smem36(p.k_q4 + rc * 144, sm.score.sk[warp][j], lane);
                    valid_mask |= (1u << j);
                } else if (lane < G_ACT) {
                    sp[lane][c] = -FLT_MAX;
                }
            }
        }
        __syncwarp();
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            if ((valid_mask & (1u << j)) == 0u) continue;
            float k8[8];
            load8_q4_smem(sm.score.sk[warp][j], lane, k8);
            float part[16];
            if constexpr (G_ACT == 12) {
#pragma unroll
                for (int hb = 0; hb < 12; hb += 2) {
                    if (hb > 0) __syncwarp();
                    part[hb + 0] = score_q_head(hb + 0, k8);
                    part[hb + 1] = score_q_head(hb + 1, k8);
                }
#ifdef STRATA_AGX_EXT
            } else if constexpr (G_ACT == 8) {
#pragma unroll
                for (int hb = 0; hb < 8; hb += 2) {
                    if (hb > 0) __syncwarp();
                    part[hb + 0] = score_q_head(hb + 0, k8);
                    part[hb + 1] = score_q_head(hb + 1, k8);
                }
#endif
            } else {
#pragma unroll
                for (int h = 0; h < G_ACT; ++h) part[h] = score_q_head(h, k8);
            }
#pragma unroll
            for (int h = G_ACT; h < 16; ++h) part[h] = 0.0f;
            const float sj = reduce12<false>(part, lane);
            if ((lane & 1) == 0 && hd < G_ACT) sp[hd][base_c + j * 8] = sj * scale;
        }
        if (b_idx + 1 < n_score_batches) __syncwarp();
    }
    __syncthreads();

    // Softmax phase: writes cell-major probabilities into sm.val.spt (leaving sq/sk dead)
    for (int h = warp; h < G_ACT; h += WARPS) {
        if constexpr (CHUNK_SZ == 64) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            sm.val.spt[lane][h] = ea;
            sm.val.spt[lane + 32][h] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        } else {
            float m_loc = -FLT_MAX;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                if (c < n_here && srow[c] >= 0) m_loc = fmaxf(m_loc, sp[h][c]);
            }
            const float m = warp_max(m_loc);
            float l_loc = 0.0f;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                const float e = (c < n_here && srow[c] >= 0 && !(m == -FLT_MAX)) ? __expf(sp[h][c] - m) : 0.0f;
                sm.val.spt[c][h] = e;
                l_loc += e;
            }
            const float l = warp_sum(l_loc);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        }
    }
    __syncthreads();

    // Value phase: 8 cells in flight per batch + register prefetch of next 8 cells, zero bank conflicts
    float acc[G_ACT];
#pragma unroll
    for (int h = 0; h < G_ACT; ++h) acc[h] = 0.0f;

    const int b_v = t >> 5;
    const int rem_v = t & 31;
    const int kp_v = b_v >> 1;
    const int odd_v = b_v & 1;
    const int base_wv = kp_v * 9;
    const int d_word_idx = base_wv + (odd_v ? 4 : 0);
    const int d_shift = odd_v ? 16 : 0;
    const int byte_off = (odd_v ? 20 : 2) + (rem_v & 15);
    const int q_word_idx = base_wv + (byte_off >> 2);
    const int q_shift = (byte_off & 3) * 8 + (rem_v >= 16 ? 4 : 0);

    if ((reinterpret_cast<uintptr_t>(p.v_q4) & 15u) == 0u) {
        if (warp < n_here && srow[warp] >= 0 && lane < 9) {
            const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(p.v_q4 + srow[warp] * 144) + lane);
            reinterpret_cast<uint4*>(&sm.val.sv[warp][0])[lane] = v4;
        }
        __syncthreads();
        for (int c_beg = 0; c_beg < n_here; c_beg += 8) {
            uint4 nxt_v4{};
            const int c_nxt = c_beg + 8 + warp;
            const bool has_nxt = (c_nxt < n_here) && (srow[c_nxt] >= 0) && (lane < 9);
            if (has_nxt) {
                nxt_v4 = __ldg(reinterpret_cast<const uint4*>(p.v_q4 + srow[c_nxt] * 144) + lane);
            }
            if (c_beg + 8 <= n_here &&
                (srow[c_beg] | srow[c_beg + 1] | srow[c_beg + 2] | srow[c_beg + 3] |
                 srow[c_beg + 4] | srow[c_beg + 5] | srow[c_beg + 6] | srow[c_beg + 7]) >= 0) {
#pragma unroll 2
                for (int k = 0; k < 8; ++k) {
                    const uint32_t* sv = sm.val.sv[k];
                    const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                    const float dd = __half2float(__ushort_as_half(d_bits));
                    const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                    fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
                }
            } else {
                const int klim = min(8, n_here - c_beg);
#pragma unroll 1
                for (int k = 0; k < klim; ++k) {
                    if (srow[c_beg + k] < 0) continue;
                    const uint32_t* sv = sm.val.sv[k];
                    const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                    const float dd = __half2float(__ushort_as_half(d_bits));
                    const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                    fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
                }
            }
            if (c_beg + 8 < n_here) {
                __syncthreads();
                if (has_nxt) {
                    reinterpret_cast<uint4*>(&sm.val.sv[warp][0])[lane] = nxt_v4;
                }
                __syncthreads();
            }
        }
    } else {
        for (int c_beg = 0; c_beg < n_here; c_beg += 8) {
            const int c_cur = c_beg + warp;
            if (c_cur < n_here && srow[c_cur] >= 0) {
                load_q4_row_smem36(p.v_q4 + srow[c_cur] * 144, sm.val.sv[warp], lane);
            }
            __syncthreads();
            const int klim = min(8, n_here - c_beg);
#pragma unroll 1
            for (int k = 0; k < klim; ++k) {
                if (srow[c_beg + k] < 0) continue;
                const uint32_t* sv = sm.val.sv[k];
                const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                const float dd = __half2float(__ushort_as_half(d_bits));
                const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
            }
            if (c_beg + 8 < n_here) __syncthreads();
        }
    }

#pragma unroll
    for (int h = 0; h < G_ACT; ++h)
        part_acc[((size_t) slot * G + head_offset + h) * HD + t] = acc[h];
    }
    }
    if constexpr (WAVE_ALIGN && CHUNK_SZ == CHUNK) {
        if ((int) blockIdx.x + (int) gridDim.x < n_chunks) {
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int kvh = SPLIT_HEAD ? (blockIdx.y / 2) : blockIdx.y;
        const int sub_head = SPLIT_HEAD ? (blockIdx.y % 2) : 0;
        const int head_offset = sub_head * G_ACT;
        const int n_ids = __ldg(step_base + (size_t) blockIdx.z * kStepCount + kStepWidth);
        const float* q_sub = q_base + (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD + ((size_t) (kvh * G + head_offset)) * HD;
        const int32_t* ids = ids_base + (size_t) blockIdx.z * (size_t) cap;
        float* part_acc = part_acc_base + (size_t) blockIdx.z * (size_t) scratch_stride;
        float* part_m = part_m_base + (size_t) blockIdx.z * (size_t) scratch_stride;
        float* part_l = part_l_base + (size_t) blockIdx.z * (size_t) scratch_stride;
        const QsaAttnPools p = pool_src();
        for (int tc = (int) blockIdx.x + (int) gridDim.x; tc < n_chunks; tc += (int) gridDim.x) {
            __syncthreads();
            const int tc0 = tc * CHUNK;
            const int t_here = min(CHUNK, n_ids - tc0);
            const int t_slot = kvh * n_chunks + tc;
            if (t_here <= 0) {
                if (t < G_ACT) {
                    part_m[t_slot * G + head_offset + t] = -FLT_MAX;
                    part_l[t_slot * G + head_offset + t] = 0.0f;
                }
                continue;
            }
            if (t < t_here) {
                long long r = -1;
                const int cell = __ldg(&ids[tc0 + t]);
                if (cell >= 0) {
                    const long long page = (long long) __ldg(&p.page_table[cell / page_size]);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                srow[t] = r;
            }
            __syncthreads();
            const int blk_t = t >> 5, rem_t = t & 31;
            const int blk_byte = blk_t * 18 + 2 + (rem_t & 15);
            const int nib_sh = (rem_t >= 16) ? 4 : 0;
            const int d_byte = blk_t * 18;
            float* sm_q = &sm.score.sq[0][0];
            float* sm_red = &sm.score.sq[1][0];
            for (int h = 0; h < G_ACT; ++h) {
                float qt = __ldg(&q_sub[(size_t) h * HD + t]);
                if constexpr (ROT) {
                    sm_q[t] = qt;
                    __syncthreads();
                    if (warp == 0) {
                        float reg[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) reg[i] = sm_q[i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
                        for (int b = 1; b < 32; b <<= 1) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float val = reg[j];
                                const float val2 = __shfl_xor_sync(0xffffffffu, val, b, 32);
                                reg[j] = (lane & b) == 0 ? val + val2 : val2 - val;
                            }
                        }
#pragma unroll
                        for (int b = 32; b < 256; b <<= 1) {
                            const int stp = b / 32;
#pragma unroll
                            for (int j = 0; j < 8; j += 2 * stp) {
#pragma unroll
                                for (int k = 0; k < stp; ++k) {
                                    const float x = reg[j + k];
                                    const float y = reg[j + k + stp];
                                    reg[j + k] = x + y;
                                    reg[j + k + stp] = x - y;
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) sm_q[i * 32 + lane] = reg[i];
                    }
                    __syncthreads();
                    qt = sm_q[t];
                }
                float m_h = -FLT_MAX;
                for (int c = 0; c < t_here; ++c) {
                    const long long r = srow[c];
                    float kv = 0.0f;
                    if (r >= 0) {
                        const uint8_t* kp = p.k_q4 + r * 144;
                        const float d_k = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(kp + d_byte)));
                        const int qn = (int) ((kp[blk_byte] >> nib_sh) & 0xFu) - 8;
                        kv = (float) qn * d_k;
                    }
                    const float s_val = warp_sum(qt * kv);
                    if (lane == 0) sm_red[warp] = s_val;
                    __syncthreads();
                    if (t == 0) {
                        float tot = 0.0f;
                        for (int w = 0; w < WARPS; ++w) tot += sm_red[w];
                        const float sc = tot * scale;
                        sp[h][c] = sc;
                        if (sc > m_h) m_h = sc;
                    }
                    __syncthreads();
                }
                if (t == 0) sm_red[8] = m_h;
                __syncthreads();
                m_h = sm_red[8];
                if (t < t_here) {
                    sp[h][t] = (srow[t] >= 0) ? __expf(sp[h][t] - m_h) : 0.0f;
                }
                __syncthreads();
                float l_h = 0.0f;
                float acc_h = 0.0f;
                for (int c = 0; c < t_here; ++c) {
                    const float p_c = sp[h][c];
                    if (t == 0) l_h += p_c;
                    const long long r = srow[c];
                    if (r >= 0) {
                        const uint8_t* vp = p.v_q4 + r * 144;
                        const float d_v = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vp + d_byte)));
                        const int qn = (int) ((vp[blk_byte] >> nib_sh) & 0xFu) - 8;
                        acc_h = fmaf(p_c, (float) qn * d_v, acc_h);
                    }
                }
                if (t == 0) {
                    part_m[t_slot * G + head_offset + h] = m_h;
                    part_l[t_slot * G + head_offset + h] = l_h;
                }
                part_acc[((size_t) t_slot * G + head_offset + h) * HD + t] = acc_h;
                __syncthreads();
            }
        }
        }
    }
}

template <bool SPLIT_HEAD, bool ROT, bool WAVE_ALIGN = false, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS, (CHUNK_SZ > CHUNK ? 2 : 4)) attn_chunk_q4_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools { return p; };
    attn_chunk_q4_fast_body<SPLIT_HEAD, ROT, WAVE_ALIGN, CHUNK_SZ>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                                   part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <bool SPLIT_HEAD, bool WAVE_ALIGN = false>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_slots_q4_fast_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools { return unpack_attn_slot<2>(ps.p[blockIdx.z]); };
    attn_chunk_q4_fast_body<SPLIT_HEAD, false, WAVE_ALIGN>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                           part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <bool SPLIT_HEAD, bool WAVE_ALIGN = false, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS, (CHUNK_SZ > CHUNK ? 2 : 4)) attn_chunk_rows_q4_fast_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnPoolsRows rows, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride,
    const BatchStepMeta* __restrict__ meta = nullptr, const SlotQsaPtrs* __restrict__ slot_qsa = nullptr,
    const PairChainCtrl* __restrict__ pair_ctrl = nullptr
#ifdef STRATA_AGX_EXT
    , const QuadChainCtrl* __restrict__ quad_ctrl = nullptr
#endif
    ) {
    if (meta != nullptr && (int) blockIdx.z >= meta->active_S) return;
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools {
#ifdef STRATA_AGX_EXT
        if (quad_ctrl != nullptr) return quad_ctrl->st_pools[blockIdx.z];
#endif
        return pair_ctrl != nullptr ? (blockIdx.z == 0 ? pair_ctrl->st0_pools : pair_ctrl->st1_pools)
                                    : (meta != nullptr ? slot_qsa[meta->row_slot[blockIdx.z]].attn_pools : rows.p[blockIdx.z]);
    };
    attn_chunk_q4_fast_body<SPLIT_HEAD, false, WAVE_ALIGN, CHUNK_SZ>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                                     part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}


#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
// Opt-in STRATA_QSA_Q4_COALESCE=1 (default 0, CUDA sm_80+):
//   - Vectorized float4 (LDG.128) swizzled query staging (4x fewer LDG/STS instructions)
//   - Power-of-2 shift/mask page-table walk (eliminates ~20-ins software integer division per cell)
//   - Double-buffered cp.async.cg (LDGSTS) Q4_0 K-score pipeline (overlaps b_idx+1 DRAM fetches with b_idx scoring, 0 prefetch regs)
//   - Branch-reduced load8_q4_smem_opt (eliminates inner hi_half 4-way branch divergence)
//   - 3-stage ring-buffered cp.async.cg Q4_0 V-accumulation pipeline (halves __syncthreads() barriers, 2 batches in flight, 0 prefetch regs)
//   - SMEM <= 19,968 B (+1 KiB rsv = 21.0 KiB -> 4 CTAs/SM = 66.7% occ on sm_89 & sm_86 at G=8, CHUNK=64), 0-ULP bitwise exact!
__device__ __forceinline__ void qsa_cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(smem) = __ldg(reinterpret_cast<const uint4*>(gmem));
#endif
}
__device__ __forceinline__ void qsa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void qsa_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void qsa_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void load8_q4_smem_opt(const uint32_t* sk, int lane, float* out) {
    const int kp = lane >> 3;
    const int sub = lane & 7;
    const int base_w = kp * 9;
    const int odd_blk = (sub >> 2) & 1;
    const int hi_nib = (sub >> 1) & 1;
    const int hi_half = sub & 1;
    const uint32_t d_word = sk[base_w + (odd_blk << 2)];
    const uint16_t d_bits = (uint16_t) (odd_blk ? (d_word >> 16) : (d_word & 0xFFFFu));
    uint32_t wa, wb;
    if (!odd_blk) {
        const int w_idx = base_w + (hi_half << 1);
        const uint32_t w0 = sk[w_idx + 0];
        const uint32_t w1 = sk[w_idx + 1];
        const uint32_t w2 = sk[w_idx + 2];
        wa = qsa_shf_r16(w0, w1);
        wb = qsa_shf_r16(w1, w2);
    } else {
        const int w_idx = base_w + 5 + (hi_half << 1);
        wa = sk[w_idx + 0];
        wb = sk[w_idx + 1];
    }
    const float d = __half2float(__ushort_as_half(d_bits));
    const int sh = hi_nib << 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = (int) ((wa >> (k * 8 + sh)) & 0xFu) - 8;
        const int q1 = (int) ((wb >> (k * 8 + sh)) & 0xFu) - 8;
        out[k] = (float) q0 * d;
        out[k + 4] = (float) q1 * d;
    }
}

template <bool SPLIT_HEAD, bool ROT, int CHUNK_SZ = CHUNK, typename PoolSrc>
__device__ __forceinline__ void attn_chunk_q4_coalesce_body(
    const float* __restrict__ q_base, PoolSrc pool_src, const int32_t* __restrict__ ids_base,
    const int32_t* __restrict__ step_base, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc_base, float* __restrict__ part_m_base, float* __restrict__ part_l_base,
    int n_chunks, int cap, long long scratch_stride) {
    constexpr int G_ACT = SPLIT_HEAD ? (G / 2) : G;
    constexpr int SPT_STRIDE = (G_ACT + 3) & ~3;
    constexpr int kSkBufs = (G_ACT <= 8) ? 2 : 1;

    union SharedMem {
        struct {
            __align__(16) float sq[G_ACT][HD];
            __align__(16) uint32_t sk[kSkBufs][WARPS][4][36];
        } score;
        struct {
            __align__(16) float spt[CHUNK_SZ][SPT_STRIDE];
            __align__(16) uint32_t sv[3][8][36];
        } val;
    };
    __shared__ SharedMem sm;
    __shared__ float sp[G_ACT][CHUNK_SZ];
    __shared__ long long srow[CHUNK_SZ];

    const float* q = q_base + (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    const int32_t* ids = ids_base + (size_t) blockIdx.z * (size_t) cap;
    const int32_t* step = step_base + (size_t) blockIdx.z * kStepCount;
    float* part_acc = part_acc_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* part_m = part_m_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* part_l = part_l_base + (size_t) blockIdx.z * (size_t) scratch_stride;
    const QsaAttnPools p = pool_src();
    const int kvh = SPLIT_HEAD ? (blockIdx.y / 2) : blockIdx.y;
    const int sub_head = SPLIT_HEAD ? (blockIdx.y % 2) : 0;
    const int head_offset = sub_head * G_ACT;
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_SZ;
    const int n_here = min(CHUNK_SZ, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G_ACT) {
            part_m[slot * G + head_offset + t] = -FLT_MAX;
            part_l[slot * G + head_offset + t] = 0.0f;
        }
        return;
    }

    const float* q_sub = q + ((size_t) (kvh * G + head_offset)) * HD;
    if constexpr (ROT) {
        for (int h_rot = warp; h_rot < G_ACT; h_rot += WARPS) {
            const float* q_head = q_sub + (size_t) h_rot * HD;
            float reg[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) reg[i] = q_head[i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
            for (int h = 1; h < 32; h *= 2) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = reg[j];
                    const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
                    reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
                }
            }
#pragma unroll
            for (int h = 32; h < 256; h *= 2) {
                const int step_fwht = h / 32;
#pragma unroll
                for (int j = 0; j < 8; j += 2 * step_fwht) {
#pragma unroll
                    for (int k = 0; k < step_fwht; ++k) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step_fwht];
                        reg[j + k] = x + y;
                        reg[j + k + step_fwht] = x - y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                const int sd = d ^ ((d >> 3) & 4);
                sm.score.sq[h_rot][sd] = reg[i];
            }
        }
    } else if ((reinterpret_cast<uintptr_t>(q_sub) & 15u) == 0u) {
        const float4* q4 = reinterpret_cast<const float4*>(q_sub);
        constexpr int N_Q4 = (G_ACT * HD) / 4;
        for (int i = t; i < N_Q4; i += THREADS) {
            const int h = i >> 6;
            const int d = (i & 63) << 2;
            const int sd = d ^ ((d >> 3) & 4);
            *reinterpret_cast<float4*>(&sm.score.sq[h][sd]) = __ldg(q4 + i);
        }
    } else {
        for (int i = t; i < G_ACT * HD; i += THREADS) {
            const int d = i % HD;
            const int sd = d ^ ((d >> 3) & 4);
            sm.score.sq[i / HD][sd] = __ldg(&q_sub[i]);
        }
    }

    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    for (int idx = t; idx < CHUNK_SZ; idx += THREADS) {
        long long r = -1;
        if (idx < n_here) {
            const int cell = __ldg(&ids[c0 + idx]);
            if (cell >= 0) {
                const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
                const int pg_rem = ps_pow2 ? (cell & ps_mask) : (cell % page_size);
                const long long page = (long long) __ldg(&p.page_table[pg_idx]);
                if (page >= 0) r = (page * n_kv_heads + kvh) * (long long) page_size + (long long) pg_rem;
            }
        }
        srow[idx] = r;
    }
    __syncthreads();

    // Score phase: double-buffered cp.async.cg Q4_0 K-row staging overlapped with scoring (0 prefetch regs).
    const int hd = head_of_lane(lane);
    const bool k_aligned16 = ((reinterpret_cast<uintptr_t>(p.k_q4) & 15u) == 0u);
    auto score_q_head = [&](int h, const float (&k8)[8]) __attribute__((always_inline)) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sm.score.sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sm.score.sq[h][lane * 8 + (qflip ^ 4)]);
        return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
               k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
    };
    auto score_4cells = [&](int buf_idx, int base_c, unsigned valid_mask) __attribute__((always_inline)) {
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            if ((valid_mask & (1u << j)) == 0u) continue;
            float k8[8];
            load8_q4_smem_opt(sm.score.sk[buf_idx][warp][j], lane, k8);
            float part[16];
            if constexpr (G_ACT == 12) {
#pragma unroll
                for (int hb = 0; hb < 12; hb += 2) {
                    if (hb > 0) __syncwarp();
                    part[hb + 0] = score_q_head(hb + 0, k8);
                    part[hb + 1] = score_q_head(hb + 1, k8);
                }
            } else if constexpr (G_ACT == 8) {
#pragma unroll
                for (int hb = 0; hb < 8; hb += 2) {
                    if (hb > 0) __syncwarp();
                    part[hb + 0] = score_q_head(hb + 0, k8);
                    part[hb + 1] = score_q_head(hb + 1, k8);
                }
            } else {
#pragma unroll
                for (int h = 0; h < G_ACT; ++h) part[h] = score_q_head(h, k8);
            }
#pragma unroll
            for (int h = G_ACT; h < 16; ++h) part[h] = 0.0f;
            const float sj = reduce12<false>(part, lane);
            if ((lane & 1) == 0 && hd < G_ACT) sp[hd][base_c + j * 8] = sj * scale;
        }
    };

    const int n_score_batches = (CHUNK_SZ == 64) ? 2 : ((n_here + 31) >> 5);
    if (k_aligned16 && kSkBufs == 2) {
        auto stage_k_async = [&](int buf_idx, int bi) __attribute__((always_inline)) -> unsigned {
            const int base_c = bi * 32 + warp;
            const long long r0 = srow[base_c + 0];
            const long long r1 = srow[base_c + 8];
            const long long r2 = srow[base_c + 16];
            const long long r3 = srow[base_c + 24];
            if ((r0 | r1 | r2 | r3) >= 0) {
                const int j_a = lane / 9;
                const int w4_a = lane % 9;
                const long long r_a = (j_a == 0) ? r0 : (j_a == 1) ? r1 : (j_a == 2) ? r2 : r3;
                uint4* sk4 = reinterpret_cast<uint4*>(&sm.score.sk[buf_idx][warp][0][0]);
                qsa_cp_async16(sk4 + lane, p.k_q4 + r_a * 144 + w4_a * 16);
                if (lane < 4) qsa_cp_async16(sk4 + 32 + lane, p.k_q4 + r3 * 144 + (5 + lane) * 16);
                qsa_cp_async_commit();
                return 0xFu;
            }
            unsigned vm = 0u;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int c = base_c + j * 8;
                const long long rc = srow[c];
                if (rc >= 0) {
                    if (lane < 9) qsa_cp_async16(&sm.score.sk[buf_idx][warp][j][lane * 4], p.k_q4 + rc * 144 + lane * 16);
                    vm |= (1u << j);
                } else if (lane < G_ACT) {
                    sp[lane][c] = -FLT_MAX;
                }
            }
            qsa_cp_async_commit();
            return vm;
        };

        unsigned cur_vm = stage_k_async(0, 0);
        for (int b_idx = 0; b_idx < n_score_batches; ++b_idx) {
            const int cur = b_idx & 1;
            const bool has_next = (b_idx + 1) < n_score_batches;
            unsigned nxt_vm = 0u;
            if (has_next) nxt_vm = stage_k_async(cur ^ 1, b_idx + 1);
            if (has_next) qsa_cp_async_wait1();
            else qsa_cp_async_wait0();
            __syncwarp();
            score_4cells(cur, b_idx * 32 + warp, cur_vm);
            if (has_next) __syncwarp();
            cur_vm = nxt_vm;
        }
    } else {
        for (int b_idx = 0; b_idx < n_score_batches; ++b_idx) {
            const int base_c = b_idx * 32 + warp;
            unsigned valid_mask = 0u;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int c = base_c + j * 8;
                const long long rc = srow[c];
                if (rc >= 0) {
                    load_q4_row_smem36(p.k_q4 + rc * 144, sm.score.sk[0][warp][j], lane);
                    valid_mask |= (1u << j);
                } else if (lane < G_ACT) {
                    sp[lane][c] = -FLT_MAX;
                }
            }
            __syncwarp();
            score_4cells(0, base_c, valid_mask);
            if (b_idx + 1 < n_score_batches) __syncwarp();
        }
    }
    __syncthreads();

    // Softmax phase: writes cell-major probabilities into sm.val.spt (leaving sq/sk dead)
    for (int h = warp; h < G_ACT; h += WARPS) {
        if constexpr (CHUNK_SZ == 64) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            sm.val.spt[lane][h] = ea;
            sm.val.spt[lane + 32][h] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        } else {
            float m_loc = -FLT_MAX;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                if (c < n_here && srow[c] >= 0) m_loc = fmaxf(m_loc, sp[h][c]);
            }
            const float m = warp_max(m_loc);
            float l_loc = 0.0f;
#pragma unroll
            for (int k = 0; k < CHUNK_SZ / 32; ++k) {
                const int c = lane + 32 * k;
                const float e = (c < n_here && srow[c] >= 0 && !(m == -FLT_MAX)) ? __expf(sp[h][c] - m) : 0.0f;
                sm.val.spt[c][h] = e;
                l_loc += e;
            }
            const float l = warp_sum(l_loc);
            if (lane == 0) {
                part_m[slot * G + head_offset + h] = m;
                part_l[slot * G + head_offset + h] = l;
            }
        }
    }
    __syncthreads();

    // Value phase: 3-stage ring-buffered cp.async.cg (2 batches in flight, 1 __syncthreads() per 8 cells, 0 prefetch regs)
    float acc[G_ACT];
#pragma unroll
    for (int h = 0; h < G_ACT; ++h) acc[h] = 0.0f;

    const int b_v = t >> 5;
    const int rem_v = t & 31;
    const int kp_v = b_v >> 1;
    const int odd_v = b_v & 1;
    const int base_wv = kp_v * 9;
    const int d_word_idx = base_wv + (odd_v ? 4 : 0);
    const int d_shift = odd_v ? 16 : 0;
    const int byte_off = (odd_v ? 20 : 2) + (rem_v & 15);
    const int q_word_idx = base_wv + (byte_off >> 2);
    const int q_shift = (byte_off & 3) * 8 + (rem_v >= 16 ? 4 : 0);

    if ((reinterpret_cast<uintptr_t>(p.v_q4) & 15u) == 0u) {
        auto stage_v_async = [&](int slot_idx, int cb) __attribute__((always_inline)) {
            const int c_row = cb + warp;
            if (c_row < n_here && srow[c_row] >= 0 && lane < 9) {
                qsa_cp_async16(&sm.val.sv[slot_idx][warp][lane * 4], p.v_q4 + srow[c_row] * 144 + lane * 16);
            }
            qsa_cp_async_commit();
        };

        stage_v_async(0, 0);
        if (8 < n_here) {
            stage_v_async(1, 8);
            qsa_cp_async_wait1();
        } else {
            qsa_cp_async_wait0();
        }
        __syncthreads();

        int v_buf = 0;
        for (int c_beg = 0; c_beg < n_here; c_beg += 8) {
            const bool has_nxt = (c_beg + 8) < n_here;
            const bool has_nxt2 = (c_beg + 16) < n_here;
            if (has_nxt2) {
                const int nxt2_buf = (v_buf == 0) ? 2 : (v_buf == 1 ? 0 : 1);
                stage_v_async(nxt2_buf, c_beg + 16);
            }
            if (c_beg + 8 <= n_here &&
                (srow[c_beg] | srow[c_beg + 1] | srow[c_beg + 2] | srow[c_beg + 3] |
                 srow[c_beg + 4] | srow[c_beg + 5] | srow[c_beg + 6] | srow[c_beg + 7]) >= 0) {
#pragma unroll 2
                for (int k = 0; k < 8; ++k) {
                    const uint32_t* sv = sm.val.sv[v_buf][k];
                    const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                    const float dd = __half2float(__ushort_as_half(d_bits));
                    const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                    fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
                }
            } else {
                const int klim = min(8, n_here - c_beg);
#pragma unroll 1
                for (int k = 0; k < klim; ++k) {
                    if (srow[c_beg + k] < 0) continue;
                    const uint32_t* sv = sm.val.sv[v_buf][k];
                    const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                    const float dd = __half2float(__ushort_as_half(d_bits));
                    const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                    fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
                }
            }
            if (has_nxt) {
                if (has_nxt2) qsa_cp_async_wait1();
                else qsa_cp_async_wait0();
                __syncthreads();
                v_buf = (v_buf == 2) ? 0 : (v_buf + 1);
            }
        }
    } else {
        for (int c_beg = 0; c_beg < n_here; c_beg += 8) {
            const int c_cur = c_beg + warp;
            if (c_cur < n_here && srow[c_cur] >= 0) {
                load_q4_row_smem36(p.v_q4 + srow[c_cur] * 144, sm.val.sv[0][warp], lane);
            }
            __syncthreads();
            const int klim = min(8, n_here - c_beg);
#pragma unroll 1
            for (int k = 0; k < klim; ++k) {
                if (srow[c_beg + k] < 0) continue;
                const uint32_t* sv = sm.val.sv[0][k];
                const uint16_t d_bits = (uint16_t) ((sv[d_word_idx] >> d_shift) & 0xFFFFu);
                const float dd = __half2float(__ushort_as_half(d_bits));
                const int nibble = (int) ((sv[q_word_idx] >> q_shift) & 0xFu) - 8;
                fold_cell_fast<G_ACT>(acc, sm.val.spt[c_beg + k], (float) nibble * dd);
            }
            if (c_beg + 8 < n_here) __syncthreads();
        }
    }

#pragma unroll
    for (int h = 0; h < G_ACT; ++h)
        part_acc[((size_t) slot * G + head_offset + h) * HD + t] = acc[h];
}

template <bool SPLIT_HEAD, bool ROT, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS, (CHUNK_SZ > CHUNK ? 2 : 4)) attn_chunk_q4_coalesce_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools { return p; };
    attn_chunk_q4_coalesce_body<SPLIT_HEAD, ROT, CHUNK_SZ>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                           part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <bool SPLIT_HEAD>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_slots_q4_coalesce_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools { return unpack_attn_slot<2>(ps.p[blockIdx.z]); };
    attn_chunk_q4_coalesce_body<SPLIT_HEAD, false, CHUNK>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                          part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <bool SPLIT_HEAD, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(THREADS, (CHUNK_SZ > CHUNK ? 2 : 4)) attn_chunk_rows_q4_coalesce_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnPoolsRows rows, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride,
    const BatchStepMeta* __restrict__ meta = nullptr, const SlotQsaPtrs* __restrict__ slot_qsa = nullptr,
    const PairChainCtrl* __restrict__ pair_ctrl = nullptr, const QuadChainCtrl* __restrict__ quad_ctrl = nullptr) {
    if (meta != nullptr && (int) blockIdx.z >= meta->active_S) return;
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools {
        if (quad_ctrl != nullptr) return quad_ctrl->st_pools[blockIdx.z];
        return pair_ctrl != nullptr ? (blockIdx.z == 0 ? pair_ctrl->st0_pools : pair_ctrl->st1_pools)
                                    : (meta != nullptr ? slot_qsa[meta->row_slot[blockIdx.z]].attn_pools : rows.p[blockIdx.z]);
    };
    attn_chunk_q4_coalesce_body<SPLIT_HEAD, false, CHUNK_SZ>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                             part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

inline bool qsa_smem_carveout_enabled() {
    if (!true) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_SMEM_CARVEOUT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

template <typename KernelFn>
inline void qsa_set_max_shared_carveout(KernelFn fn) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

inline void qsa_q4_coalesce_carveout_init_locked() {
    if (!qsa_smem_carveout_enabled()) return;
    // 100 KiB SMEM carveout on sm_86/sm_89: 19,968 B x 4 = 79,872 B <= 100 KiB (2 -> 4 CTAs/SM),
    // 14,848 B x 4 = 59,392 B (3 -> 4 CTAs/SM), 27,648 B x 3 = 82,944 B (1 -> 3 CTAs/SM); 0-ULP bit-exact.
    qsa_set_max_shared_carveout(attn_chunk_q4_coalesce_kernel<false, true, CHUNK_MTP256>);
    qsa_set_max_shared_carveout(attn_chunk_q4_coalesce_kernel<false, false, CHUNK_MTP256>);
    qsa_set_max_shared_carveout(attn_chunk_q4_coalesce_kernel<false, false>);
    qsa_set_max_shared_carveout(attn_chunk_q4_coalesce_kernel<true, true>);
    qsa_set_max_shared_carveout(attn_chunk_q4_coalesce_kernel<true, false>);
    qsa_set_max_shared_carveout(attn_chunk_slots_q4_coalesce_kernel<true>);
    qsa_set_max_shared_carveout(attn_chunk_slots_q4_coalesce_kernel<false>);
    qsa_set_max_shared_carveout(attn_chunk_rows_q4_coalesce_kernel<false, CHUNK_MTP256>);
    qsa_set_max_shared_carveout(attn_chunk_rows_q4_coalesce_kernel<true>);
    qsa_set_max_shared_carveout(attn_chunk_rows_q4_coalesce_kernel<false>);
}

inline void qsa_q4_fast_carveout_once() {
    if (!qsa_smem_carveout_enabled()) return;
    static std::atomic<int> done[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (done[dev].load(std::memory_order_acquire) != 0) return;
    strata::core::ScopedCaptureRelaxed capture_guard;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<false, true, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<false, false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<false, false, true>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<false, false>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<true, true, true>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<true, false, true>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<true, true>);
        qsa_set_max_shared_carveout(attn_chunk_q4_fast_kernel<true, false>);
        qsa_set_max_shared_carveout(attn_chunk_slots_q4_fast_kernel<true, true>);
        qsa_set_max_shared_carveout(attn_chunk_slots_q4_fast_kernel<true>);
        qsa_set_max_shared_carveout(attn_chunk_slots_q4_fast_kernel<false, true>);
        qsa_set_max_shared_carveout(attn_chunk_slots_q4_fast_kernel<false>);
        qsa_set_max_shared_carveout(attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_rows_q4_fast_kernel<true, true>);
        qsa_set_max_shared_carveout(attn_chunk_rows_q4_fast_kernel<true>);
        qsa_set_max_shared_carveout(attn_chunk_rows_q4_fast_kernel<false, true>);
        qsa_set_max_shared_carveout(attn_chunk_rows_q4_fast_kernel<false>);
        // Also 18,432 B CHUNK_MTP256 chunk kernels (2 -> 5 CTAs/SM on sm_86/sm_89).
        qsa_set_max_shared_carveout(attn_chunk_rows_kernel<0, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_rows_kernel<1, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_rows_kernel<2, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_rows_kernel<3, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<0, false, false, false, false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<1, false, false, false, false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<2, false, false, false, false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<3, false, false, false, false, false, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<0, false, false, false, false, true, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<1, false, false, false, false, true, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<2, false, false, false, false, true, CHUNK_MTP256>);
        qsa_set_max_shared_carveout(attn_chunk_kernel<3, false, false, false, false, true, CHUNK_MTP256>);
    } else {
        (void) cudaGetLastError();
    }
    done[dev].store(1, std::memory_order_release);
}

inline bool qsa_q4_coalesce_sm80_ok() {
    static std::atomic<int> bin_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = bin_ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, attn_chunk_rows_q4_coalesce_kernel<false, CHUNK>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (ok) {
            qsa_q4_coalesce_carveout_init_locked();
        } else {
            (void) cudaGetLastError();
        }
        cur = ok ? 1 : -1;
        bin_ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

inline bool qsa_q4_coalesce_enabled() {
    if (!true) return false;
    const char* v = std::getenv("STRATA_QSA_Q4_COALESCE");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    return qsa_q4_coalesce_sm80_ok();
}
#endif

__device__ __forceinline__ void fwht256_warp_inplace(float* smem, int lane) {
    constexpr float scale = 1.0f / 16.0f;
    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = smem[i * 32 + lane] * scale;

#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int h = 32; h < 256; h *= 2) {
        const int step = h / 32;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) smem[i * 32 + lane] = reg[i];
}

__device__ __forceinline__ void merge_epilogue_fwht_gate(
    float acc, float L, int h, int n_head, int z, int d,
    float* __restrict__ attn, const float* __restrict__ q_full,
    float* __restrict__ attn_gated, bool rot) {

    __shared__ float sm_attn[HD];

    if (rot) {
        sm_attn[d] = L > 0.0f ? acc / L : 0.0f;
        __syncthreads();

        if (d < 32) {
            fwht256_warp_inplace(sm_attn, d);
        }
        __syncthreads();

        const float out_val = sm_attn[d];
        if (attn != nullptr) {
            attn[(size_t) h * HD + d] = out_val;
        }
        if (attn_gated != nullptr && q_full != nullptr) {
            const size_t q_idx = ((size_t) z * n_head + h) * 2 * HD + HD + d;
            const float raw = q_full[q_idx];
            const float sigmoid = 1.0f / (1.0f + expf(-raw));
            attn_gated[((size_t) z * n_head + h) * HD + d] = out_val * sigmoid;
        }
    } else {
        const float out_val = L > 0.0f ? acc / L : 0.0f;
        if (attn != nullptr) {
            attn[(size_t) h * HD + d] = out_val;
        }
        if (attn_gated != nullptr && q_full != nullptr) {
            const size_t q_idx = ((size_t) z * n_head + h) * 2 * HD + HD + d;
            const float raw = q_full[q_idx];
            const float sigmoid = 1.0f / (1.0f + expf(-raw));
            attn_gated[((size_t) z * n_head + h) * HD + d] = out_val * sigmoid;
        }
    }
}
__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0,
                                                        const float* __restrict__ q_full = nullptr,
                                                        float* __restrict__ attn_gated = nullptr,
                                                        bool rot = false) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    merge_epilogue_fwht_gate(acc, L, h, gridDim.x, blockIdx.y, d, attn, q_full, attn_gated, rot);
}


// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                const float* __restrict__ pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* __restrict__ part_acc,
                                                           const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, int n_chunks,
                                                           const int32_t* __restrict__ steps,
                                                           float* __restrict__ attn, long long scratch_stride = 0,
                                                           const float* __restrict__ q_full = nullptr,
                                                           float* __restrict__ attn_gated = nullptr,
                                                           bool rot = false) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK_SZ + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    merge_epilogue_fwht_gate(acc, L, h, gridDim.x, blockIdx.y, d, attn, q_full, attn_gated, rot);
}

template <int S_MAX, int U, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(HD) attn_merge_v2_split1_kernel(
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, const int32_t* __restrict__ steps, long long scratch_stride,
    const BatchStepMeta* __restrict__ meta = nullptr) {
    if (meta != nullptr && (int) blockIdx.y >= meta->active_S) return;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK_SZ + 1) : 0;
    const int split_chunks = n_act > 0 ? max(1, (n_act + S_MAX - 1) / S_MAX) : 1;
    const int s = blockIdx.z;
    const int c_beg = s * split_chunks;
    if (c_beg >= n_act) return;
    const int c_end = min(n_act, c_beg + split_chunks);
    const int len = c_end - c_beg;

    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    float* pm_all = part_m + base;
    float* pl_all = part_l + base;
    float* pa_all = part_acc + base * HD + (size_t) d;

    const float* pm = pm_all + (size_t) c_beg * G;
    const float* pl = pl_all + (size_t) c_beg * G;
    const float* pa = pa_all + (size_t) c_beg * G * HD;

    const int n_full = len - len % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, len, M);
    if (n_full < len) merge_max_block<U, true>(pm, n_full, len, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, len, M, L, acc);
    if (n_full < len) merge_sum_block<U, true>(pm, pl, pa, n_full, len, M, L, acc);

    __syncthreads();
    if (d == 0) {
        pm_all[(size_t) c_beg * G] = M;
        pl_all[(size_t) c_beg * G] = L;
    }
    pa_all[(size_t) c_beg * G * HD] = acc;
}

template <int S_MAX, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(HD, 4) attn_merge_v2_split2_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_chunks, const int32_t* __restrict__ steps, float* __restrict__ attn, long long scratch_stride,
    const float* __restrict__ q_full = nullptr, float* __restrict__ attn_gated = nullptr, bool rot = false,
    const BatchStepMeta* __restrict__ meta = nullptr) {
    if (meta != nullptr && (int) blockIdx.y >= meta->active_S) return;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn     += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK_SZ + 1) : 0;
    const int split_chunks = n_act > 0 ? max(1, (n_act + S_MAX - 1) / S_MAX) : 1;

    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;

    float M = -FLT_MAX;
#pragma unroll 1
    for (int s0 = 0; s0 < S_MAX; s0 += 4) {
        float mm[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c_beg = (s0 + u) * split_chunks;
            mm[u] = (c_beg < n_act) ? pm[(size_t) c_beg * G] : -FLT_MAX;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) M = fmaxf(M, mm[u]);
    }
    float L = 0.0f, acc = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < S_MAX; s0 += 4) {
        float mm[4], ll[4], aa[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c_beg = (s0 + u) * split_chunks;
            const bool in = (c_beg < n_act);
            mm[u] = in ? pm[(size_t) c_beg * G] : -FLT_MAX;
            ll[u] = in ? pl[(size_t) c_beg * G] : 0.0f;
            aa[u] = in ? pa[(size_t) c_beg * G * HD] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float w = __expf(mm[u] - M);
            const float L_next = fmaf(ll[u], w, L);
            const float acc_next = fmaf(aa[u], w, acc);
            const bool live = !(mm[u] == -FLT_MAX);
            L = live ? L_next : L;
            acc = live ? acc_next : acc;
        }
    }
    merge_epilogue_fwht_gate(acc, L, h, gridDim.x, blockIdx.y, d, attn, q_full, attn_gated, rot);
}


}  // namespace

int qsa_attn_fast_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_FAST");
        if (!v || !*v) return 0;
        const int m = std::atoi(v);
        return (m == 1 || m == 2) ? m : (m != 0 ? 1 : 0);
    }();
    if (mode > 0) qsa_q4_fast_carveout_once();
    return mode;
}

int qsa_merge_split_min() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_QSA_MERGE_SPLIT_MIN");
        if (s == nullptr || *s == '\0') return 64;
        const int parsed = std::atoi(s);
        return parsed > 0 ? (parsed < 16 ? 16 : parsed) : 64;
    }();
    return v;
}

bool qsa_wave_align() {
    return strata::agx::decode_env::qsa_wave_align();
}

bool mtp_attn_chunk256_on(int64_t cap) {
    return strata::agx::decode_env::mtp_attn_chunk256() && cap >= 4096;
}

namespace {

int agx_nosplit_min_chunks() {
    return strata::agx::decode_env::attn_nosplit_min_chunks();
}

bool agx_split_head_optin() {
    const char* e = std::getenv("STRATA_ATTN_SPLIT_HEAD");
    if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
    return agx_nosplit_min_chunks() > 0 || qsa_attn_fast_mode() > 0;
}

bool agx_any_decode_flag_on() {
    return strata::agx::decode_env::qsa_smem_carveout() ||
           strata::agx::decode_env::qsa_q4_coalesce() ||
           strata::agx::decode_env::qsa_attn_fast() ||
           strata::agx::decode_env::attn_nosplit_min_chunks() > 0 ||
           strata::agx::decode_env::attn_split_head() ||
           strata::agx::decode_env::mtp_attn_chunk256() ||
           strata::agx::decode_env::qsa_merge_split_min() > 0 ||
           strata::agx::decode_env::qsa_wave_align();
}

void launch_merge_agx(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                      const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q,
                      cudaStream_t st, const float* q_full = nullptr, float* attn_gated = nullptr,
                      bool rot_out = false, bool chunk256 = false) {
    if (v2) {
        if (chunk256)
            attn_merge_v2_kernel<kMergeU, CHUNK_MTP256><<<dim3(n_head, n_q), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
        else
            attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
    } else {
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride,
                                                            q_full, attn_gated, rot_out);
    }
}

void launch_merge_mut_agx(int v2, float* part_acc, float* part_m, float* part_l, int n_chunks,
                          const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q,
                          cudaStream_t st, const float* q_full = nullptr, float* attn_gated = nullptr,
                          bool rot_out = false, bool chunk256 = false) {
    static const bool merge_v2_explicit_zero = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' && std::atoi(v) == 0;
    }();
    const int split_min = qsa_merge_split_min();
    const bool use_split = (qsa_attn_fast_mode() == 1) && (v2 != 0 || !merge_v2_explicit_zero) &&
                           ((unsigned long long) n_q * (unsigned long long) n_head < 64ull) && (n_chunks >= split_min);
    if (use_split) {
        if (chunk256) {
            if (n_chunks < 128) {
                constexpr int kSmallSplits = 8;
                attn_merge_v2_split1_kernel<kSmallSplits, kMergeFastU1, CHUNK_MTP256><<<dim3(n_head, n_q, kSmallSplits), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, steps, stride);
                attn_merge_v2_split2_kernel<kSmallSplits, CHUNK_MTP256><<<dim3(n_head, n_q), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
            } else {
                attn_merge_v2_split1_kernel<kMergeFastSplits, kMergeFastU1, CHUNK_MTP256><<<dim3(n_head, n_q, kMergeFastSplits), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, steps, stride);
                attn_merge_v2_split2_kernel<kMergeFastSplits, CHUNK_MTP256><<<dim3(n_head, n_q), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
            }
        } else if (n_chunks < 128) {
            constexpr int kSmallSplits = 8;
            attn_merge_v2_split1_kernel<kSmallSplits, kMergeFastU1><<<dim3(n_head, n_q, kSmallSplits), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, stride);
            attn_merge_v2_split2_kernel<kSmallSplits><<<dim3(n_head, n_q), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
        } else {
            attn_merge_v2_split1_kernel<kMergeFastSplits, kMergeFastU1><<<dim3(n_head, n_q, kMergeFastSplits), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, stride);
            attn_merge_v2_split2_kernel<kMergeFastSplits><<<dim3(n_head, n_q), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, q_full, attn_gated, rot_out);
        }
        return;
    }
    launch_merge_agx(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, n_head, n_q, st,
                     q_full, attn_gated, rot_out, chunk256);
}

bool launch_step_fast_or_rot(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* step,
                             int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                             const float* q_full, float* attn_gated, bool rot_q, bool rot_out) {
    if (s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    const int kv_mode = agx_kv_mode(p);
    const int fast_mode = qsa_attn_fast_mode();
    if (kv_mode != 2 && !rot_q && !rot_out && !qsa_smem_carveout_enabled()) return false;
    if (kv_mode == 2 && fast_mode == 0 && !rot_q && !rot_out) return false;

    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = part_acc + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const auto st = static_cast<cudaStream_t>(stream);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);

    if (kv_mode == 2 && fast_mode > 0) {
        const int nosplit_min = agx_nosplit_min_chunks();
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        if (!rot_q && nosplit_min > 0 && n_chunks >= nosplit_min) {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv, 1u);
            if (wave_align)
                attn_chunk_q4_fast_kernel<false, false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (qsa_q4_coalesce_enabled())
                attn_chunk_q4_coalesce_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_q4_fast_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (agx_split_head_optin()) {
            const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), 1u);
            if (wave_align) {
                if (rot_q)
                    attn_chunk_q4_fast_kernel<true, true, true><<<grid_split, THREADS, 0, st>>>(
                        q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_q4_fast_kernel<true, false, true><<<grid_split, THREADS, 0, st>>>(
                        q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (qsa_q4_coalesce_enabled()) {
                if (rot_q)
                    attn_chunk_q4_coalesce_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                        q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_q4_coalesce_kernel<true, false><<<grid_split, THREADS, 0, st>>>(
                        q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (rot_q) {
                attn_chunk_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else {
                attn_chunk_q4_fast_kernel<true, false><<<grid_split, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            }
        } else {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv, 1u);
            if (rot_q)
                attn_chunk_q4_fast_kernel<false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (qsa_q4_coalesce_enabled())
                attn_chunk_q4_coalesce_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_q4_fast_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else if (kv_mode == 2) {
        const bool use_sh = agx_split_head_optin();
        const dim3 grid((unsigned) n_chunks, (unsigned) (use_sh ? s.n_head_kv * 2 : s.n_head_kv), 1u);
        if (use_sh) {
            if (rot_q)
                attn_chunk_kernel<2, false, false, false, true, true><<<grid, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<2, false, false, false, true, false><<<grid, THREADS, 0, st>>>(
                    q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (rot_q) {
            attn_chunk_kernel<2, false, false, false, false, true><<<grid, THREADS, 0, st>>>(
                q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            attn_chunk_kernel<2, false, false, false, false, false><<<grid, THREADS, 0, st>>>(
                q, p, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else {
        return false;
    }

    launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, step, attn, stride,
                         (unsigned) s.n_head, 1u, st, q_full, attn_gated, rot_out, false);
    return true;
}

bool launch_batch_fast_or_c256(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                               const float* q_full, float* attn_gated, bool rot_q, bool rot_out, bool chunk256) {
    if (n_q <= 0 || s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    const int kv_mode = agx_kv_mode(p);
    const bool use_c256 = chunk256 && cap >= 4096;
    const int fast_mode = qsa_attn_fast_mode();
    if (!use_c256 && !rot_q && !rot_out && !(kv_mode == 2 && fast_mode > 0)) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const float scale = 1.0f / sqrtf((float) HD);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const int n_chunks = use_c256 ? (int) ((cap + CHUNK_MTP256 - 1) / CHUNK_MTP256) : (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = part_acc + (size_t) ((cap + CHUNK - 1) / CHUNK) * s.n_head * HD;
    float* part_l = part_m + (size_t) ((cap + CHUNK - 1) / CHUNK) * s.n_head;

    if (use_c256) {
        qsa_q4_fast_carveout_once();
        const dim3 grid256((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (kv_mode == 2 && fast_mode > 0) {
            if (qsa_q4_coalesce_enabled()) {
                if (rot_q)
                    attn_chunk_q4_coalesce_kernel<false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                        q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_q4_coalesce_kernel<false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                        q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (rot_q) {
                attn_chunk_q4_fast_kernel<false, true, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else {
                attn_chunk_q4_fast_kernel<false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            }
        } else if (kv_mode == 2) {
            if (rot_q)
                attn_chunk_kernel<2, false, false, false, false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<2, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 3) {
            attn_chunk_kernel<3, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 1) {
            attn_chunk_kernel<1, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            attn_chunk_kernel<0, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
        launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, steps, attn, stride,
                             (unsigned) s.n_head, (unsigned) n_q, st, q_full, attn_gated, rot_out, true);
        return true;
    }

    if (n_q == 1) {
        return launch_step_fast_or_rot(q, p, ids, steps, cap, s, scratch, attn, stream, q_full, attn_gated, rot_q, rot_out);
    }

    if (kv_mode == 2 && fast_mode > 0) {
        const int nosplit_min = agx_nosplit_min_chunks();
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        const bool use_sh = agx_split_head_optin() && (rot_q || nosplit_min <= 0 || n_chunks < nosplit_min);
        const dim3 grid(gx, (unsigned) (use_sh ? s.n_head_kv * 2 : s.n_head_kv), (unsigned) n_q);
        if (use_sh) {
            if (wave_align) {
                if (rot_q) attn_chunk_q4_fast_kernel<true, true, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else attn_chunk_q4_fast_kernel<true, false, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (qsa_q4_coalesce_enabled()) {
                if (rot_q) attn_chunk_q4_coalesce_kernel<true, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else attn_chunk_q4_coalesce_kernel<true, false><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (rot_q) {
                attn_chunk_q4_fast_kernel<true, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else {
                attn_chunk_q4_fast_kernel<true, false><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            }
        } else {
            if (wave_align) {
                if (rot_q) attn_chunk_q4_fast_kernel<false, true, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else attn_chunk_q4_fast_kernel<false, false, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (qsa_q4_coalesce_enabled()) {
                if (rot_q) attn_chunk_q4_coalesce_kernel<false, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else attn_chunk_q4_coalesce_kernel<false, false><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (rot_q) {
                attn_chunk_q4_fast_kernel<false, true><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else {
                attn_chunk_q4_fast_kernel<false, false><<<grid, THREADS, 0, st>>>(q, p, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            }
        }
        launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, steps, attn, stride,
                             (unsigned) s.n_head, (unsigned) n_q, st, q_full, attn_gated, rot_out, false);
        return true;
    }
    return false;
}

}  // namespace

void qsa_decode_attn_step_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                              int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                              const float* q_full, float* attn_gated, bool rot_q, bool rot_out) {
    if (!launch_step_fast_or_rot(q, pools, ids, step, cap, s, scratch, attn, stream, q_full, attn_gated, rot_q, rot_out)) {
        qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream);
    }
}

void qsa_decode_attn_batch_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                               const float* q_full, float* attn_gated, bool rot_q, bool rot_out, bool chunk256) {
    if (!launch_batch_fast_or_c256(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, rot_q, rot_out, chunk256)) {
        qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
    }
}


template <int U = kMergeU>
__global__ void __launch_bounds__(HD) attn_merge_v2_meta_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_chunks, const int32_t* __restrict__ steps, float* __restrict__ attn, long long scratch_stride,
    const BatchStepMeta* __restrict__ meta) {
    if (meta != nullptr && (int) blockIdx.y >= meta->active_S) return;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    merge_epilogue_fwht_gate(acc, L, h, gridDim.x, blockIdx.y, d, attn, nullptr, nullptr, false);
}

void qsa_decode_attn_batch_meta(const float* q, const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                                const int32_t* ids, const int32_t* steps, int64_t cap, int kv_mode, const QsaShapes& s,
                                float* scratch, float* attn, int64_t cap_S, void* stream) {
    if (cap_S <= 0 || !meta || !slot_qsa) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_meta: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) cap_S);
    cudaStream_t st = (cudaStream_t) stream;
    QsaAttnPoolsRows dummy_rows{};
#define STRATA_ATTN_META(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, dummy_rows, ids, steps, \
        (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, \
        meta, slot_qsa, nullptr)
    if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        if ((long long) n_chunks * s.n_head_kv * cap_S < 128) {
            const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), (unsigned) cap_S);
            if (wave_align)
                attn_chunk_rows_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
            else if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
#endif
            else
                attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
        } else {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv, (unsigned) cap_S);
            if (wave_align)
                attn_chunk_rows_q4_fast_kernel<false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
            else if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
#endif
            else
                attn_chunk_rows_q4_fast_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, meta, slot_qsa, nullptr);
        }
    } else if (kv_mode == 3) STRATA_ATTN_META(3);
    else if (kv_mode == 2) STRATA_ATTN_META(2);
    else if (kv_mode == 1) STRATA_ATTN_META(1);
    else STRATA_ATTN_META(0);
#undef STRATA_ATTN_META
    if ((qsa_attn_fast_mode() == 1) && ((unsigned long long) cap_S * (unsigned long long) s.n_head < 64ull) &&
        (n_chunks >= qsa_merge_split_min())) {
        if (n_chunks < 48) {
            constexpr int kSmallSplits = 8;
            attn_merge_v2_split1_kernel<kSmallSplits, kMergeFastU1><<<dim3((unsigned) s.n_head, (unsigned) cap_S, kSmallSplits), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, stride, meta);
            attn_merge_v2_split2_kernel<kSmallSplits><<<dim3((unsigned) s.n_head, (unsigned) cap_S), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, nullptr, nullptr, false, meta);
        } else {
            attn_merge_v2_split1_kernel<kMergeFastSplits, kMergeFastU1><<<dim3((unsigned) s.n_head, (unsigned) cap_S, kMergeFastSplits), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, stride, meta);
            attn_merge_v2_split2_kernel<kMergeFastSplits><<<dim3((unsigned) s.n_head, (unsigned) cap_S), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, attn, stride, nullptr, nullptr, false, meta);
        }
    } else {
        attn_merge_v2_meta_kernel<<<dim3((unsigned) s.n_head, (unsigned) cap_S), HD, 0, st>>>(
            part_acc, part_m, part_l, n_chunks, steps, attn, stride, meta);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_meta: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_pair_ctrl(const float* q, const PairChainCtrl* ctrl, const int32_t* ids, const int32_t* steps,
                               int64_t cap, int kv_mode, const QsaShapes& s, float* scratch, float* attn, void* stream,
                               bool chunk256) {
    if (!ctrl) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_pair_ctrl: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const bool use_c256 = chunk256 && cap >= 4096;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((cap + csz - 1) / csz);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 2u);
    cudaStream_t st = (cudaStream_t) stream;
    QsaAttnPoolsRows dummy_rows{};
    if (use_c256) {
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
        qsa_q4_fast_carveout_once();
#endif
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
            if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
            else
#endif
            attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
        } else if (kv_mode == 3) {
            attn_chunk_rows_kernel<3, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
        } else if (kv_mode == 2) {
            attn_chunk_rows_kernel<2, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
        } else if (kv_mode == 1) {
            attn_chunk_rows_kernel<1, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
        } else {
            attn_chunk_rows_kernel<0, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
        }
    } else {
#define STRATA_ATTN_PCTRL(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, dummy_rows, ids, steps, \
        (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, \
        nullptr, nullptr, ctrl)
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
            const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
            if ((long long) n_chunks * s.n_head_kv * 2 < 128) {
                const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), 2u);
                if (wave_align)
                    attn_chunk_rows_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
                else if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<true><<<grid_split, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
#endif
                else
                    attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
            } else {
                const dim3 grid_ns(gx, (unsigned) s.n_head_kv, 2u);
                if (wave_align)
                    attn_chunk_rows_q4_fast_kernel<false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
                else if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
#endif
                else
                    attn_chunk_rows_q4_fast_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl);
            }
        } else if (kv_mode == 3) STRATA_ATTN_PCTRL(3);
        else if (kv_mode == 2) STRATA_ATTN_PCTRL(2);
        else if (kv_mode == 1) STRATA_ATTN_PCTRL(1);
        else STRATA_ATTN_PCTRL(0);
#undef STRATA_ATTN_PCTRL
    }
    launch_merge_mut_agx((agx_merge_v2_on() ? 1 : 0), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     2u, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_pair_ctrl: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#ifdef STRATA_AGX_EXT
uint64_t qsa_decode_attn_quad_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks_64 = (std::min<int64_t>(cap, 4096) + CHUNK - 1) / CHUNK;
    const int64_t chunks_256 = (cap + CHUNK_MTP256 - 1) / CHUNK_MTP256;
    const int64_t chunks = std::max(chunks_64, chunks_256);
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_pair_ctrl_clamped(const float* q, const PairChainCtrl* ctrl, const int32_t* ids,
                                       const int32_t* steps, int64_t cap, int64_t active_cap, int kv_mode,
                                       const QsaShapes& s, float* scratch, float* attn, void* stream,
                                       bool chunk256) {
    if (!ctrl) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_pair_ctrl_clamped: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int64_t eff_cap = (active_cap > 0 && active_cap < cap) ? active_cap : cap;
    const bool use_c256 = chunk256 && eff_cap > 4096;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((eff_cap + csz - 1) / csz);
    const long long stride = (long long) ((uint64_t) n_chunks * (uint64_t) s.n_head * (HD + 2) + 64);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 2u);
    cudaStream_t st = (cudaStream_t) stream;
    QsaAttnPoolsRows dummy_rows{};
    if (use_c256) {
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
        qsa_q4_fast_carveout_once();
#endif
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
#if !defined(__HIPCC__)
            if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
            else
#endif
            attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
        } else if (kv_mode == 3) {
            attn_chunk_rows_kernel<3, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
        } else if (kv_mode == 2) {
            attn_chunk_rows_kernel<2, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
        } else if (kv_mode == 1) {
            attn_chunk_rows_kernel<1, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
        } else {
            attn_chunk_rows_kernel<0, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
        }
    } else {
#define STRATA_ATTN_PCTRL_CL(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, dummy_rows, ids, steps, \
        (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, \
        nullptr, nullptr, ctrl, nullptr)
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            if ((long long) n_chunks * s.n_head_kv * 2 < 128) {
                const dim3 grid_split((unsigned) n_chunks, (unsigned) (s.n_head_kv * 2), 2u);
#if !defined(__HIPCC__)
                if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<true><<<grid_split, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
                else
#endif
                attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
            } else {
#if !defined(__HIPCC__)
                if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<false><<<grid, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
                else
#endif
                attn_chunk_rows_q4_fast_kernel<false><<<grid, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
            }
        } else if (kv_mode == 3) STRATA_ATTN_PCTRL_CL(3);
        else if (kv_mode == 2) STRATA_ATTN_PCTRL_CL(2);
        else if (kv_mode == 1) STRATA_ATTN_PCTRL_CL(1);
        else STRATA_ATTN_PCTRL_CL(0);
#undef STRATA_ATTN_PCTRL_CL
    }
    launch_merge_mut_agx((agx_merge_v2_on() ? 1 : 0), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     2u, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_pair_ctrl_clamped: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_quad_ctrl(const float* q, const QuadChainCtrl* ctrl, const int32_t* ids, const int32_t* steps,
                               int64_t cap, int64_t active_cap, int kv_mode, const QsaShapes& s, float* scratch,
                               float* attn, int n_slots, void* stream, bool chunk256) {
    if (!ctrl || n_slots < 1 || n_slots > 4) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_quad_ctrl: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int64_t eff_cap = (active_cap > 0 && active_cap < cap) ? active_cap : cap;
    const bool use_c256 = chunk256 && eff_cap > 4096;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((eff_cap + csz - 1) / csz);
    const long long stride = (long long) ((uint64_t) n_chunks * (uint64_t) s.n_head * (HD + 2) + 64);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_slots);
    cudaStream_t st = (cudaStream_t) stream;
    QsaAttnPoolsRows dummy_rows{};
    if (use_c256) {
#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__)
        qsa_q4_fast_carveout_once();
#endif
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
#if !defined(__HIPCC__)
            if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
            else
#endif
            attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
        } else if (kv_mode == 3) {
            attn_chunk_rows_kernel<3, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
        } else if (kv_mode == 2) {
            attn_chunk_rows_kernel<2, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
        } else if (kv_mode == 1) {
            attn_chunk_rows_kernel<1, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
        } else {
            attn_chunk_rows_kernel<0, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
        }
    } else {
#define STRATA_ATTN_QCTRL(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, dummy_rows, ids, steps, \
        (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, \
        nullptr, nullptr, nullptr, ctrl)
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            if ((long long) n_chunks * s.n_head_kv * n_slots < 128) {
                const dim3 grid_split((unsigned) n_chunks, (unsigned) (s.n_head_kv * 2), (unsigned) n_slots);
#if !defined(__HIPCC__)
                if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<true><<<grid_split, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
                else
#endif
                attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
            } else {
#if !defined(__HIPCC__)
                if (qsa_q4_coalesce_enabled())
                    attn_chunk_rows_q4_coalesce_kernel<false><<<grid, THREADS, 0, st>>>(
                        q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
                else
#endif
                attn_chunk_rows_q4_fast_kernel<false><<<grid, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
            }
        } else if (kv_mode == 3) STRATA_ATTN_QCTRL(3);
        else if (kv_mode == 2) STRATA_ATTN_QCTRL(2);
        else if (kv_mode == 1) STRATA_ATTN_QCTRL(1);
        else STRATA_ATTN_QCTRL(0);
#undef STRATA_ATTN_QCTRL
    }
    launch_merge_mut_agx((agx_merge_v2_on() ? 1 : 0), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     (unsigned) n_slots, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_quad_ctrl: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
#endif



}  // namespace strata::kernels

namespace strata::agx {

bool qsa_decode_attn_try_step(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* step, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                              float* attn, void* stream) {
    if (!kernels::agx_any_decode_flag_on()) return false;
    return kernels::launch_step_fast_or_rot(q, pools, ids, step, cap, s, scratch, attn, stream, nullptr, nullptr, false, false);
}

bool qsa_decode_attn_try_batch(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                               float* attn, int64_t n_q, void* stream) {
    if (!kernels::agx_any_decode_flag_on()) return false;
    const bool c256 = kernels::mtp_attn_chunk256_on(cap);
    return kernels::launch_batch_fast_or_c256(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, nullptr, nullptr, false, false, c256);
}

bool qsa_decode_attn_try_slots(const float* q, const kernels::QsaAttnSlotPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                               float* attn, int64_t n_q, void* stream) {
    using namespace kernels;
    if (!agx_any_decode_flag_on() || n_q <= 0 || n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    const int kv_mode = agx_kv_mode(pools.p[0]);
    if (kv_mode != 2 || qsa_attn_fast_mode() <= 0) return false;
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table || agx_kv_mode(pools.p[z]) != 2) return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = part_acc + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        compact.p[z].k = pools.p[z].k_q4;
        compact.p[z].v = pools.p[z].v_q4;
        compact.p[z].pages = pools.p[z].page_table;
    }
    const int nosplit_min = agx_nosplit_min_chunks();
    const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
    const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
    if (agx_split_head_optin() && (nosplit_min <= 0 || n_chunks < nosplit_min)) {
        const dim3 grid(gx, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
        if (wave_align)
            attn_chunk_slots_q4_fast_kernel<true, true><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (qsa_q4_coalesce_enabled())
            attn_chunk_slots_q4_coalesce_kernel<true><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_slots_q4_fast_kernel<true><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else {
        const dim3 grid(gx, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (wave_align)
            attn_chunk_slots_q4_fast_kernel<false, true><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (qsa_q4_coalesce_enabled())
            attn_chunk_slots_q4_coalesce_kernel<false><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_slots_q4_fast_kernel<false><<<grid, THREADS, 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    }
    launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
    return true;
}

bool qsa_decode_attn_try_batch_rows(const float* q, const kernels::QsaAttnPoolsRows& rows, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                                    float* attn, int64_t n_q, void* stream) {
    using namespace kernels;
    if (!agx_any_decode_flag_on() || n_q <= 0 || n_q > kAttnRowsMax || rows.n < n_q) return false;
    if (s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    const int kv_mode = agx_kv_mode(rows.p[0]);
    const bool use_c256 = mtp_attn_chunk256_on(cap);
    if (!use_c256 && (kv_mode != 2 || qsa_attn_fast_mode() <= 0)) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    const float scale = 1.0f / sqrtf((float) HD);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const int n_chunks = use_c256 ? (int) ((cap + CHUNK_MTP256 - 1) / CHUNK_MTP256) : (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = part_acc + (size_t) ((cap + CHUNK - 1) / CHUNK) * s.n_head * HD;
    float* part_l = part_m + (size_t) ((cap + CHUNK - 1) / CHUNK) * s.n_head;
    if (use_c256) {
        qsa_q4_fast_carveout_once();
        const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            if (qsa_q4_coalesce_enabled())
                attn_chunk_rows_q4_coalesce_kernel<false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 3) attn_chunk_rows_kernel<3, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 2) attn_chunk_rows_kernel<2, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 1) attn_chunk_rows_kernel<1, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else attn_chunk_rows_kernel<0, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st, nullptr, nullptr, false, true);
        return true;
    }
    const int nosplit_min = agx_nosplit_min_chunks();
    const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
    const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
    if (agx_split_head_optin() && (nosplit_min <= 0 || n_chunks < nosplit_min)) {
        const dim3 grid(gx, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
        if (wave_align)
            attn_chunk_rows_q4_fast_kernel<true, true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (qsa_q4_coalesce_enabled())
            attn_chunk_rows_q4_coalesce_kernel<true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_rows_q4_fast_kernel<true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else {
        const dim3 grid(gx, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (wave_align)
            attn_chunk_rows_q4_fast_kernel<false, true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (qsa_q4_coalesce_enabled())
            attn_chunk_rows_q4_coalesce_kernel<false><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_rows_q4_fast_kernel<false><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    }
    launch_merge_mut_agx(agx_merge_v2_on() ? 1 : 0, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
    return true;
}

}  // namespace strata::agx

#endif  // STRATA_AGX_EXT
