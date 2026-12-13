// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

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
constexpr int CHUNK_MTP256 = 256;

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false, bool SPLIT_HEAD = false, bool ROT = false, int CHUNK_SZ = CHUNK>
__device__ __forceinline__ void attn_chunk_body(const float* STRATA_PDL_RESTRICT_SM90 q, QsaAttnPools p,
                                                const int32_t* STRATA_PDL_RESTRICT_SM90 ids, const int32_t* STRATA_PDL_RESTRICT_SM90 step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* STRATA_PDL_RESTRICT_SM90 part_acc, float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                float* STRATA_PDL_RESTRICT_SM90 part_l, int n_chunks, int cap,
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

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , false
#endif
    };
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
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
#ifdef STRATA_Q4_OPT
                                                                  , const QuadChainCtrl* __restrict__ quad_ctrl = nullptr
#endif
                                                                  ) {
    if (meta != nullptr && (int) blockIdx.z >= meta->active_S) return;
#ifdef STRATA_Q4_OPT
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

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* q_, QsaAttnPools p,
                                                                   const int32_t* ids_,
                                                                   const int32_t* step_, int n_kv_heads,
                                                                   int page_size, float scale, float* part_acc_,
                                                                   float* part_m_, float* part_l_,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            if (cell >= 0) {
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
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

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return Q8_CODE(p, p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            if (cell >= 0) {
                const long long page = (long long) p.page_table[cell / page_size];
                // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
                // (score -FLT_MAX, weight 0) instead of being read from before the pool.
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnLegacySlots ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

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
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_q4_fast_kernel(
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
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_rows_q4_fast_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride,
    const BatchStepMeta* __restrict__ meta = nullptr, const SlotQsaPtrs* __restrict__ slot_qsa = nullptr,
    const PairChainCtrl* __restrict__ pair_ctrl = nullptr
#ifdef STRATA_Q4_OPT
    , const QuadChainCtrl* __restrict__ quad_ctrl = nullptr
#endif
    ) {
    if (meta != nullptr && (int) blockIdx.z >= meta->active_S) return;
    auto src = [&]() __attribute__((always_inline)) -> QsaAttnPools {
#ifdef STRATA_Q4_OPT
        if (quad_ctrl != nullptr) return quad_ctrl->st_pools[blockIdx.z];
#endif
        return pair_ctrl != nullptr ? (blockIdx.z == 0 ? pair_ctrl->st0_pools : pair_ctrl->st1_pools)
                                    : (meta != nullptr ? slot_qsa[meta->row_slot[blockIdx.z]].attn_pools : rows.p[blockIdx.z]);
    };
    attn_chunk_q4_fast_body<SPLIT_HEAD, false, WAVE_ALIGN, CHUNK_SZ>(q, src, ids, step, n_kv_heads, page_size, scale,
                                                                     part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}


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
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_PDL_RESTRICT_SM90 pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* STRATA_PDL_RESTRICT_SM90 pm, const float* STRATA_PDL_RESTRICT_SM90 pl,
                                                const float* STRATA_PDL_RESTRICT_SM90 pa, int c0, int n_act, float M, float& L,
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

constexpr int kMergeFastSplits = 16;
constexpr int kMergeFastU1 = 8;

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

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Cache per device ordinal lock-free so
// layer-split stage switches on a host thread never re-query hipGetDeviceProperties.
bool query_swizzle_gfx906_device() {
    constexpr int kMaxDevs = 64;
    static std::atomic<int> state[kMaxDevs]{};   // 0 = uninit, 1 = initing, 2 = ready
    static hipDeviceProp_t props[kMaxDevs];
    static bool supported[kMaxDevs]{};
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= kMaxDevs) {
        (void) hipGetLastError();
        return false;
    }
    int st = state[device].load(std::memory_order_acquire);
    if (st != 2) {
        int expected = 0;
        if (state[device].compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
                (void) hipGetLastError();
                state[device].store(0, std::memory_order_release);
                return false;
            }
            props[device] = prop;
            supported[device] = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
            state[device].store(2, std::memory_order_release);
        } else {
            while ((st = state[device].load(std::memory_order_acquire)) == 1) {
                std::this_thread::yield();
            }
            if (st != 2) return false;
        }
    }
    return supported[device];
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && (strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) || (maj == 8 && mnr == 9)) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    static const bool env_daily = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (env_daily) return true;
    return false;   // Ada SM89 defaults to 128-SM split-head attn_chunk_kernel
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        return w != nullptr && w[0] == '1' && w[1] == '\0';
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

int attn_nosplit_min_chunks() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_ATTN_NOSPLIT_MIN_CHUNKS");
        return (s != nullptr && s[0] != '\0') ? std::atoi(s) : 0;
    }();
    return v;
}

// Opt-in SM89 Q4_0 decode attention + 2-stage merge lever (default 0 = byte-identical fallback).
//   0: off (default)
//   1: fast coalesced Q4_0 chunk kernels + 2-stage split attn_merge_v2 when n_q * n_head < 64 && n_chunks >= 64
//   2: fast coalesced Q4_0 chunk kernels only (1-stage merge)
int qsa_attn_fast_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_FAST");
        if (!v || !*v) return 0;
        const int m = std::atoi(v);
        return (m == 1 || m == 2) ? m : (m != 0 ? 1 : 0);
    }();
    return mode;
}

bool attn_split_head_optin() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ATTN_SPLIT_HEAD");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0 ? 1 : 0;
        return -1;
    }();
    if (v >= 0) return v != 0;
    return attn_nosplit_min_chunks() > 0 || qsa_attn_fast_mode() > 0;
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st,
                  const float* q_full = nullptr, float* attn_gated = nullptr, bool rot_out = false,
                  bool chunk256 = false) {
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
    static const bool v = [] {
        const char* s = std::getenv("STRATA_QSA_WAVE_ALIGN");
        return s != nullptr && s[0] == '1' && s[1] == '\0';
    }();
    return v;
}

void launch_merge_mut(int v2, float* part_acc, float* part_m, float* part_l, int n_chunks,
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
            if (n_chunks < 48) {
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
        } else if (n_chunks < 48) {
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
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, n_head, n_q, st,
                 q_full, attn_gated, rot_out, chunk256);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel,
                         bool rot_q = false, bool chunk256 = false) {
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const bool use_c256 = chunk256 && cap >= 4096 && kernel < 0;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((cap + csz - 1) / csz);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    if (use_c256) {
        const dim3 grid256((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            if (rot_q)
                attn_chunk_q4_fast_kernel<false, true, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_q4_fast_kernel<false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (rot_q) {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<0, false, false, false, false, true, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<0, false, false, false, false, false, CHUNK_MTP256><<<grid256, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = (kernel < 0 ? pre75_attn() : kernel == 1) && !rot_q;
#else
    const bool pre = false;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn() && !rot_q;
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
    const dim3 grid_orig((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    if (use_query_swizzle) {
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            attn_chunk_kernel<1, false, true, true><<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            attn_chunk_kernel<1, false, true><<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on() && !rot_q)
        attn_chunk_q8_v3_kernel<<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                              scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kernel < 0 && kv_mode == 2 && qsa_attn_fast_mode() > 0) {
        const int nosplit_min = attn_nosplit_min_chunks();
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        if (!rot_q && nosplit_min > 0 && n_chunks >= nosplit_min) {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv, (unsigned) n_q);
            if (wave_align)
                attn_chunk_q4_fast_kernel<false, false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_q4_fast_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
            if (wave_align) {
                if (rot_q)
                    attn_chunk_q4_fast_kernel<true, true, true><<<grid_split, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_q4_fast_kernel<true, false, true><<<grid_split, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else if (rot_q)
                attn_chunk_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_q4_fast_kernel<true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else if (pre) {
        if (kv_mode == 3)
            STRATA_ATTN_CHUNK_SEL(3, true)<<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                          n_chunks, (int) cap, stride);
        else if (kv_mode == 2)
            STRATA_ATTN_CHUNK_SEL(2, true)<<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                          n_chunks, (int) cap, stride);
        else if (kv_mode == 1)
            STRATA_ATTN_CHUNK_SEL(1, true)<<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                          n_chunks, (int) cap, stride);
        else
            STRATA_ATTN_CHUNK_SEL(0, true)<<<grid_orig, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                          n_chunks, (int) cap, stride);
    } else {
        const int nosplit_min = attn_nosplit_min_chunks();
        const bool use_split_head = attn_split_head_optin() && (rot_q || nosplit_min <= 0 || n_chunks < nosplit_min);
        if (!use_split_head) {
            if (rot_q) {
                if (kv_mode == 3)
                    attn_chunk_kernel<3, false, false, false, false, true><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else if (kv_mode == 2)
                    attn_chunk_kernel<2, false, false, false, false, true><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else if (kv_mode == 1)
                    attn_chunk_kernel<1, false, false, false, false, true><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else
                    attn_chunk_kernel<0, false, false, false, false, true><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
            } else {
                if (kv_mode == 3)
                    attn_chunk_kernel<3, false, false, false, false, false><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else if (kv_mode == 2)
                    attn_chunk_kernel<2, false, false, false, false, false><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else if (kv_mode == 1)
                    attn_chunk_kernel<1, false, false, false, false, false><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
                else
                    attn_chunk_kernel<0, false, false, false, false, false><<<grid_orig, THREADS, 0, st>>>(
                        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, (int) cap, stride);
            }
        } else {
        const dim3 grid_split((unsigned) n_chunks, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
        if (rot_q) {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<0, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
        } else {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
            else
                attn_chunk_kernel<0, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, (int) cap, stride);
        }
        }
    }
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st,
                        const float* q_full = nullptr, float* attn_gated = nullptr, bool rot_out = false) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st,
                 q_full, attn_gated, rot_out);
}

void launch_merge_batch_mut(const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn,
                            int64_t n_q, int v2, cudaStream_t st,
                            const float* q_full = nullptr, float* attn_gated = nullptr, bool rot_out = false,
                            bool chunk256 = false) {
    const bool use_c256 = chunk256 && cap >= 4096;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((cap + csz - 1) / csz);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge_mut(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st,
                     q_full, attn_gated, rot_out, use_c256);
}

}  // namespace

bool mtp_attn_chunk256_on(int64_t cap) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_ATTN_CHUNK256");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && cap >= 4096;
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           const float* q_full, float* attn_gated, bool rot_q, bool rot_out, bool chunk256) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1, rot_q, chunk256);
    launch_merge_batch_mut(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st, q_full, attn_gated, rot_out, chunk256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64"); return v && v[0] == '1' && v[1] == '\0';
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    const bool need_compact = use64 || (!lane_cell && kv_mode == 2 && qsa_attn_fast_mode() > 0);
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) legacy.p[z] = p;
        if (need_compact) {
            auto& d = compact.p[z];
            d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
            d.v = kv_mode == 0 ? (const void*)p.v_pool : kv_mode == 1 ? (const void*)p.v_q : (const void*)p.v_q4;
            d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
        }
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_ATTN_SLOTS(M, LC) attn_chunk_slots_kernel<M, LC><<<grid, THREADS, 0, st>>>(q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
        else STRATA_ATTN_SLOTS(0, true);
    } else if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        if ((long long) n_chunks * s.n_head_kv * n_q < 128) {
            const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
            if (wave_align)
                attn_chunk_slots_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                    q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_slots_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv, (unsigned) n_q);
            if (wave_align)
                attn_chunk_slots_q4_fast_kernel<false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                attn_chunk_slots_q4_fast_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                    q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else {
        if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
        else STRATA_ATTN_SLOTS(0, false);
    }
#undef STRATA_ATTN_SLOTS
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                bool chunk256) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const bool use_c256 = chunk256 && cap >= 4096;
    const int csz = use_c256 ? CHUNK_MTP256 : CHUNK;
    const int n_chunks = (int) ((cap + csz - 1) / csz);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = !use_c256 && lane_cell_rows;
#if defined(STRATA_ATTN_PRE75_BUILT)
    per_row = per_row || (!use_c256 && pre75_attn());
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream, nullptr, nullptr, false, false, use_c256);
        return;
    }
    if (use_c256) {
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            attn_chunk_rows_q4_fast_kernel<false, false, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 3) {
            attn_chunk_rows_kernel<3, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 2) {
            attn_chunk_rows_kernel<2, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else if (kv_mode == 1) {
            attn_chunk_rows_kernel<1, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else {
            attn_chunk_rows_kernel<0, CHUNK_MTP256><<<grid, THREADS, 0, st>>>(
                q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else {
#define STRATA_ATTN_ROWS(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
            const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
            const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
            if ((long long) n_chunks * s.n_head_kv * n_q < 128) {
                const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2), (unsigned) n_q);
                if (wave_align)
                    attn_chunk_rows_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                        q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                        q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            } else {
                const dim3 grid_ns(gx, (unsigned) s.n_head_kv, (unsigned) n_q);
                if (wave_align)
                    attn_chunk_rows_q4_fast_kernel<false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
                else
                    attn_chunk_rows_q4_fast_kernel<false><<<grid_ns, THREADS, 0, st>>>(
                        q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            }
        } else if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     (unsigned) n_q, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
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
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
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
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     2u, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_pair_ctrl: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#ifdef STRATA_Q4_OPT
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
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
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
                attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, ctrl, nullptr);
            } else {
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
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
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
        if (kv_mode == 2 && qsa_attn_fast_mode() > 0) {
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
                attn_chunk_rows_q4_fast_kernel<true><<<grid_split, THREADS, 0, st>>>(
                    q, dummy_rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr, nullptr, ctrl);
            } else {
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
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     (unsigned) n_slots, st, nullptr, nullptr, false, use_c256);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_quad_ctrl: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
#endif

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                          const float* q_full, float* attn_gated, bool rot_q, bool rot_out) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = pre75_attn() && !rot_q;
#else
    const bool pre = false;
#endif

    if (!pre && kv_mode == 2 && qsa_attn_fast_mode() > 0) {
        const int nosplit_min = attn_nosplit_min_chunks();
        const bool wave_align = qsa_wave_align() && (n_chunks > 32) && ((n_chunks % 32) == 1);
        const unsigned gx = wave_align ? 32u : (unsigned) n_chunks;
        if (!rot_q && nosplit_min > 0 && n_chunks >= nosplit_min) {
            const dim3 grid_ns(gx, (unsigned) s.n_head_kv);
            if (wave_align)
                attn_chunk_q4_fast_kernel<false, false, true><<<grid_ns, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, 0, 0);
            else
                attn_chunk_q4_fast_kernel<false, false><<<grid_ns, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, 0, 0);
        } else {
            const dim3 grid_split(gx, (unsigned) (s.n_head_kv * 2));
            if (wave_align) {
                if (rot_q)
                    attn_chunk_q4_fast_kernel<true, true, true><<<grid_split, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, 0, 0);
                else
                    attn_chunk_q4_fast_kernel<true, false, true><<<grid_split, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                        part_acc, part_m, part_l, n_chunks, 0, 0);
            } else if (rot_q)
                attn_chunk_q4_fast_kernel<true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, 0, 0);
            else
                attn_chunk_q4_fast_kernel<true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale,
                    part_acc, part_m, part_l, n_chunks, 0, 0);
        }
    } else if (!pre) {
        const int nosplit_min = attn_nosplit_min_chunks();
        const bool use_split_head = attn_split_head_optin() && (rot_q || nosplit_min <= 0 || n_chunks < nosplit_min);
        if (!use_split_head) {
            const dim3 grid_ns((unsigned) n_chunks, (unsigned) s.n_head_kv);
            if (rot_q) {
                if (kv_mode == 3)
                    attn_chunk_kernel<3, false, false, false, false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else if (kv_mode == 2)
                    attn_chunk_kernel<2, false, false, false, false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else if (kv_mode == 1)
                    attn_chunk_kernel<1, false, false, false, false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else
                    attn_chunk_kernel<0, false, false, false, false, true><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
            } else {
                if (kv_mode == 3)
                    attn_chunk_kernel<3, false, false, false, false, false><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else if (kv_mode == 2)
                    attn_chunk_kernel<2, false, false, false, false, false><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else if (kv_mode == 1)
                    attn_chunk_kernel<1, false, false, false, false, false><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
                else
                    attn_chunk_kernel<0, false, false, false, false, false><<<grid_ns, THREADS, 0, st>>>(
                        q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                        n_chunks, 0, 0);
            }
        } else {
        const dim3 grid_split((unsigned) n_chunks, (unsigned) (s.n_head_kv * 2));
        if (rot_q) {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else
                attn_chunk_kernel<0, false, false, false, true, true><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
        } else {
            if (kv_mode == 3)
                attn_chunk_kernel<3, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else if (kv_mode == 2)
                attn_chunk_kernel<2, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else if (kv_mode == 1)
                attn_chunk_kernel<1, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
            else
                attn_chunk_kernel<0, false, false, false, true, false><<<grid_split, THREADS, 0, st>>>(
                    q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                    n_chunks, 0, 0);
        }
        }
    } else {
        const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
        if (kv_mode == 3)
            STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                            scale, part_acc, part_m, part_l, n_chunks, 0, 0);
        else if (kv_mode == 2)
            STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                            scale, part_acc, part_m, part_l, n_chunks, 0, 0);
        else if (kv_mode == 1)
            STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                            scale, part_acc, part_m, part_l, n_chunks, 0, 0);
        else
            STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                            scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    }
    launch_merge_mut(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st,
                     q_full, attn_gated, rot_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_exact_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    constexpr int kCacheChunks = (G <= 8) ? 8 : 1;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp_buf[kCacheChunks][G][CHUNK];
    __shared__ long long srow_buf[kCacheChunks][CHUNK];
    __shared__ float sm_buf[kCacheChunks][G];
    __shared__ float sM[G];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) sM[t] = -FLT_MAX;
    __syncthreads();

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);
    const bool cached_scores = (n_act <= kCacheChunks);

    auto load_chunk_rows_and_scores = [&](int slot, int c0, int n_here) {
        long long* srow = srow_buf[slot];
        float (*sp)[CHUNK] = sp_buf[slot];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
    };

    if (cached_scores) {
        for (int ci = 0; ci < n_act; ++ci) {
            const int c0 = ci * CHUNK;
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(ci, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[ci][h][lane], b = sp_buf[ci][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) {
                    sm_buf[ci][h] = m;
                    sM[h] = fmaxf(sM[h], m);
                }
            }
            __syncthreads();
        }
    } else {
        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(0, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[0][h][lane], b = sp_buf[0][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) sM[h] = fmaxf(sM[h], m);
            }
            __syncthreads();
        }
    }

    float L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { L[h] = 0.0f; out_acc[h] = 0.0f; }

    for (int ci = 0; ci < n_act; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = cached_scores ? ci : 0;
        if (!cached_scores) load_chunk_rows_and_scores(0, c0, n_here);
        const long long* srow = srow_buf[slot];
        const float (*sp)[CHUNK] = sp_buf[slot];
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = cached_scores ? sm_buf[ci][h] : warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                sm_c[h] = m;
                sl_c[h] = l;
            }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float w = __expf(mc - sM[h]);
                L[h] = fmaf(sl_c[h], w, L[h]);
                out_acc[h] = fmaf(chunk_acc[h], w, out_acc[h]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ int2 sq_i8[G][32];
    __shared__ float sq_sc[G][4];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    if constexpr (KV_MODE == 1) {
        auto pack4 = [](float a, float b, float c, float d, float inv) -> int {
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(a * inv);
            const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(b * inv);
            const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(c * inv);
            const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(d * inv);
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int h = warp; h < G; h += WARPS) {
            const float* qh = q + (size_t) (kvh * G + h) * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                             fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
            mx = fmaxf(mx, shfl_x<true, 4>(mx));
            mx = fmaxf(mx, shfl_x<true, 2>(mx));
            mx = fmaxf(mx, shfl_x<true, 1>(mx));
            const float qsc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            sq_i8[h][lane] = make_int2(pack4(qa.x, qa.y, qa.z, qa.w, inv), pack4(qb.x, qb.y, qb.z, qb.w, inv));
            if ((lane & 7) == 0) sq_sc[h][lane >> 3] = qsc;
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    __syncthreads();

    float M[G], L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { M[h] = -FLT_MAX; L[h] = 0.0f; out_acc[h] = 0.0f; }

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);

    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float pp[NC][16];
                if constexpr (KV_MODE == 1) {
                    int2 kq[NC];
                    float ksc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long row = srow[cc[j]];
                        kq[j] = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        ksc[j] = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const int2 qq = sq_i8[h][lane];
                        const float qsc = sq_sc[h][lane >> 3];
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            int idot = STRATA_DP4A(kq[j].x, qq.x, 0);
                            idot = STRATA_DP4A(kq[j].y, qq.y, idot);
                            pp[j][h] = (float) idot * (ksc[j] * qsc);
                        }
                    }
                } else {
                    float kk[NC][8];
#pragma unroll
                    for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                       kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float part[16];
                    if constexpr (KV_MODE == 1) {
                        const long long row = srow[c];
                        const int2 kq = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int2 qq = sq_i8[h][lane];
                            int idot = STRATA_DP4A(kq.x, qq.x, 0);
                            idot = STRATA_DP4A(kq.y, qq.y, idot);
                            part[h] = (float) idot * (ksc * sq_sc[h][lane >> 3]);
                        }
                    } else {
                        float k8[8];
                        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { sm_c[h] = m; sl_c[h] = l; }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float Mold = M[h];
                const float Mnew = fmaxf(Mold, mc);
                const float alpha = (Mold == -FLT_MAX) ? 0.0f : __expf(Mold - Mnew);
                const float beta = __expf(mc - Mnew);
                M[h] = Mnew;
                L[h] = fmaf(sl_c[h], beta, L[h] * alpha);
                out_acc[h] = fmaf(chunk_acc[h], beta, out_acc[h] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

}  // namespace
#endif

bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q < 16 || !strata::core::rdna23_rx6700xt() || qsa_pools_fp8(pools) ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !pools.page_table || !attn)
        return false;
    const int kv_mode = pools.k_q != nullptr ? 1 : 0;
    if (kv_mode == 1 && (!pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (strata::core::rdna23_exact()) {
        if (kv_mode == 1)
            attn_prompt_rx6700_exact_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_exact_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
    } else {
        if (kv_mode == 1)
            attn_prompt_rx6700_fast_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_fast_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rx6700_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
