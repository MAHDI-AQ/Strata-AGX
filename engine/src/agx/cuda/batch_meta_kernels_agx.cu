// src/agx/cuda/batch_meta_kernels_agx.cu - Standalone sidecar TU for the 6 *_meta CUDA kernels
// required by STRATA_GRAPH_KEY_COLLAPSE=1 (batch_meta_collapsed_).
//
// Compiled strictly under STRATA_AGX_EXT (-rdc=false, 0 new __global__ in upstream .cu/.cuh).
// Ports:
//   1. kv_append_q4_meta                        (from 4be7c9604:engine/src/kernels/cuda/kv_q4.cu)
//   2. kv_append_q8_meta                        (from 4be7c9604:engine/src/kernels/cuda/kv_q8.cu)
//   3. kv_stream_resolve_meta                   (from 4be7c9604:engine/src/kernels/cuda/kv_stream.cu)
//   4. native_qsa_indexer_append_meta           (from 4be7c9604:engine/src/kernels/cuda/native_qsa_indexer.cu)
//   5. native_qsa_indexer_append_steps_layers_meta (from 4be7c9604:engine/src/kernels/cuda/native_qsa_indexer.cu)
//   6. ple_block_projected_meta                 (thin wrapper over strata::agx::decode::ple_postops_meta)
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/ple_vram_cache.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace strata::agx::decode {
namespace {

using strata::kernels::BatchCommitMeta;
using strata::kernels::BatchStepMeta;
using strata::kernels::KV_Q8_GROUP;
using strata::kernels::KvHostPools;
using strata::kernels::KvStreamMap;
using strata::kernels::QK4_0;
using strata::kernels::QsaAttnPools;
using strata::kernels::QsaIndexerLayers;
using strata::kernels::QsaShapes;
using strata::kernels::RopeKernelArgs;
using strata::kernels::RopeScaling;
using strata::kernels::RopeTab;
using strata::kernels::SlotQsaPtrs;
using strata::kernels::block_q4_0;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::kernels::kKvCtlInts;
using strata::kernels::kKvHybrid;
using strata::kernels::kKvInt8;
using strata::kernels::kKvQ4;
using strata::kernels::kStepPos;
using strata::kernels::kStepWidth;
using strata::kernels::kStepCount;
using strata::kernels::kv_q4_bytes_per_head;
using strata::kernels::mrope_pos;
using strata::kernels::mrope_table;
using strata::kernels::rope_scaling_invalid;
using strata::kernels::rope_tab_cs;
using strata::kernels::rope_table_for;

void ck_meta(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata-agx batch_meta_kernels: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void need_256_q4(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "strata-agx %s: head_dim=%lld n_head_kv=%lld page_size=%lld invalid\n",
                     what, (long long) s.head_dim, (long long) s.n_head_kv, (long long) s.page_size);
        std::exit(1);
    }
}

void validate_q8(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "strata-agx %s: head_dim %lld must be a multiple of %d\n",
                     what, (long long) s.head_dim, KV_Q8_GROUP);
        std::exit(1);
    }
}

// ============================================================================
// 1. kv_append_q4_meta
// ============================================================================
__device__ __forceinline__ uint16_t q4_group_meta(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store_meta(uint8_t* pool, long long row, int b, int lane,
                                              uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

__global__ void kv_append_q4_meta_kernel(const BatchStepMeta* __restrict__ meta,
                                         const SlotQsaPtrs* __restrict__ slot_qsa,
                                         const int32_t* __restrict__ step, int step_stride,
                                         int planes, int v_only,
                                         const float* __restrict__ kcur, const float* __restrict__ vcur,
                                         int kv_heads, int head_dim, int page_size) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    if (step_idx >= meta->active_S) return;
    const int slot = meta->row_slot[step_idx];
    if (slot < 0) return;
    const bool is_v = v_only ? true : ((blockIdx.z % (unsigned) planes) == 1u);
    const SlotQsaPtrs& sq = slot_qsa[slot];
    const QsaAttnPools& p = sq.attn_pools;
    const KvHostPools& host = sq.host;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group_meta(x, t, byte);
    const long long page = (long long) p.page_table[pos / page_size];
    if (page >= 0) {
        q4_store_meta(const_cast<uint8_t*>(is_v ? p.v_q4 : p.k_q4),
                      (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    }
    uint8_t* hdst = is_v ? host.v_q4 : host.k_q4;
    if (hdst != nullptr) {
        q4_store_meta(hdst, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size),
                      b, t, d, byte);
    }
}

// ============================================================================
// 2. kv_append_q8_meta
// ============================================================================
__global__ void kv_append_q8_meta_kernel(const BatchStepMeta* __restrict__ meta,
                                         const SlotQsaPtrs* __restrict__ slot_qsa,
                                         const int32_t* __restrict__ step,
                                         const float* __restrict__ kcur, const float* __restrict__ vcur,
                                         int kv_heads, int head_dim, int page_size,
                                         int step_stride, int cur_stride, int k_only) {
    const int j = k_only ? (int) blockIdx.z : ((int) blockIdx.z >> 1);
    if (j >= meta->active_S) return;
    const int slot = meta->row_slot[j];
    if (slot < 0) return;
    const SlotQsaPtrs& sq = slot_qsa[slot];
    const QsaAttnPools& p = sq.attn_pools;
    const KvHostPools& host = sq.host;
    step += (size_t) j * step_stride;
    kcur += (size_t) j * cur_stride;
    vcur += (size_t) j * cur_stride;
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = k_only ? false : ((blockIdx.z & 1) == 1);
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) p.page_table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        const_cast<int8_t*>(is_v ? p.v_q : p.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) const_cast<uint16_t*>(is_v ? p.v_scale : p.k_scale)[row * groups + g] = sbits;
    }
    int8_t* hq = is_v ? host.v_q : host.k_q;
    uint16_t* hs = is_v ? host.v_scale : host.k_scale;
    if (hq != nullptr && hs != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        hq[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) hs[row * groups + g] = sbits;
    }
}

// ============================================================================
// 3. kv_stream_resolve_meta
// ============================================================================
constexpr int RT_META = 1024;

__device__ __forceinline__ void copy_run_meta(
    const uint8_t* src_base, uint8_t* dst_base, int len, long long b, long long sl) {
    const uint4* src = reinterpret_cast<const uint4*>(src_base + b * len);
    uint4* dst = reinterpret_cast<uint4*>(dst_base + sl * len);
    const int n16 = len / 16;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ int block_scan_meta(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_body_meta(KvStreamMap m, const int32_t* __restrict__ ids,
                                                  const int32_t* __restrict__ steps, int n_q,
                                                  int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT_META) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT_META) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan_meta(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT_META;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT_META) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__device__ __forceinline__ bool host_present_meta(const KvHostPools& h) {
    return h.k_pool != nullptr || h.k_q != nullptr || h.k_q4 != nullptr;
}

__global__ void __launch_bounds__(RT_META) resolve_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int page_size) {
    const int r = (int) blockIdx.x;
    if (r >= meta->n_runs) return;
    const int slot = meta->run_slot[r];
    if (slot < 0) return;
    const SlotQsaPtrs& sq = slot_qsa[slot];
    if (sq.kv_mode != 1 || !host_present_meta(sq.host) || sq.map.n_slots < RT_META) return;
    const int first = meta->run_first[r];
    resolve_body_meta(sq.map, ids + (long long) first * cap,
                      steps + (long long) first * kStepCount,
                      meta->run_ntok[r], cap, page_size);
}

__global__ void copy_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    int fmt, QsaShapes s) {
    const int r = (int) blockIdx.y;
    if (r >= meta->n_runs) return;
    const int slot = meta->run_slot[r];
    if (slot < 0) return;
    const SlotQsaPtrs& sq = slot_qsa[slot];
    if (sq.kv_mode != 1 || !host_present_meta(sq.host)) return;
    const int need = sq.map.ctl[2];
    if (need <= 0) return;
    const int rows = (int) (s.n_head_kv * s.page_size);
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = sq.map.miss_block[k], sl = sq.map.miss_slot[k];
        if (fmt == kKvHybrid) {
            const int codes = rows * (int) s.head_dim;
            const int scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
            const int v = rows * (int) ((s.head_dim / QK4_0) * sizeof(block_q4_0));
            copy_run_meta((const uint8_t*) sq.host.k_q, (uint8_t*) sq.attn_pools.k_q, codes, b, sl);
            copy_run_meta((const uint8_t*) sq.host.k_scale, (uint8_t*) sq.attn_pools.k_scale, scales, b, sl);
            copy_run_meta((const uint8_t*) sq.host.v_q4, (uint8_t*) sq.attn_pools.v_q4, v, b, sl);
        } else if (fmt == kKvQ4) {
            const int bytes = rows * (int) ((s.head_dim / QK4_0) * sizeof(block_q4_0));
            copy_run_meta((const uint8_t*) sq.host.k_q4, (uint8_t*) sq.attn_pools.k_q4, bytes, b, sl);
            copy_run_meta((const uint8_t*) sq.host.v_q4, (uint8_t*) sq.attn_pools.v_q4, bytes, b, sl);
        } else if (fmt == kKvInt8) {
            const int codes = rows * (int) s.head_dim;
            const int scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
            copy_run_meta((const uint8_t*) sq.host.k_q, (uint8_t*) sq.attn_pools.k_q, codes, b, sl);
            copy_run_meta((const uint8_t*) sq.host.v_q, (uint8_t*) sq.attn_pools.v_q, codes, b, sl);
            copy_run_meta((const uint8_t*) sq.host.k_scale, (uint8_t*) sq.attn_pools.k_scale, scales, b, sl);
            copy_run_meta((const uint8_t*) sq.host.v_scale, (uint8_t*) sq.attn_pools.v_scale, scales, b, sl);
        } else {
            const int bytes = rows * (int) s.head_dim * 2;
            copy_run_meta((const uint8_t*) sq.host.k_pool, (uint8_t*) sq.attn_pools.k_pool, bytes, b, sl);
            copy_run_meta((const uint8_t*) sq.host.v_pool, (uint8_t*) sq.attn_pools.v_pool, bytes, b, sl);
        }
    }
}

// ============================================================================
// 4 & 5. native_qsa_indexer_append_meta + append_steps_layers_meta
// ============================================================================
constexpr int IDX_D = 128, IDX_R = 4, IDX_ROT = 64, IDX_THREADS = 256;

__device__ __forceinline__ float idx_warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ uint8_t idx_f32_to_e4m3_satfinite(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(h & 0xffu);
#else
    const uint32_t bits = __float_as_uint(v);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    if (abs_bits < 0x3c800000u) {
        const uint32_t q = static_cast<uint32_t>(rintf(fabsf(v) * 512.0f));
        return static_cast<uint8_t>(sign | (q > 8u ? 8u : q));
    }
    const uint32_t rounded = abs_bits + 0x7ffffu + ((abs_bits >> 20) & 1u);
    const uint32_t e4 = (rounded >> 23) - 120u;
    const uint32_t m3 = (rounded >> 20) & 0x7u;
    uint32_t code = (e4 << 3) | m3;
    if (code > 0x7eu) code = 0x7eu;
    return static_cast<uint8_t>(sign | code);
#endif
}

// Register-only Cody-Waite sincosf avoiding libdevice Payne-Hanek __local_depot[28] stack frame.
__device__ __forceinline__ void idx_sincosf_nostack(float x, float& s_out, float& c_out) {
    if (!isfinite(x)) {
        const float qnan = __int_as_float(0x7fc00000);
        s_out = qnan;
        c_out = qnan;
        return;
    }
    constexpr double kInvPio2 = 0.63661977236758134308;
    constexpr double kPio2Hi  = 1.57079632679489655800;
    constexpr double kPio2Lo  = 6.12323399573676603587e-17;
    const double xd = static_cast<double>(x);
    const double qd = rint(xd * kInvPio2);
    const float r = static_cast<float>(fma(-qd, kPio2Lo, fma(-qd, kPio2Hi, xd)));
    const int q = static_cast<int>(static_cast<long long>(qd) & 3LL);
    const float r2 = r * r;
    const float sr = fmaf(r * r2, fmaf(r2, fmaf(r2, -1.9515295891e-4f, 8.3321608736e-3f), -1.6666654611e-1f), r);
    const float cr = fmaf(r2, fmaf(r2, fmaf(r2, fmaf(r2, 2.443315711809948e-5f, -1.388731625493765e-3f), 4.166664568298827e-2f), -0.5f), 1.0f);
    const float sb = (q & 1) ? cr : sr;
    const float cb = (q & 1) ? sr : cr;
    s_out = (q & 2) ? -sb : sb;
    c_out = ((q + 1) & 2) ? -cb : cb;
}

__device__ __forceinline__ void idx_rope_scaled_angle_meta(
    float theta_extrap, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float mscale_in, int pair, float& cos_out, float& sin_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mag = mscale_in;
    if (ext_factor != 0.0f) {
        const float mix = strata::kernels::yarn::ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
        mag = mag * (1.0f + 0.1f * logf(1.0f / freq_scale));
    }
    float sv, cv;
    idx_sincosf_nostack(theta, sv, cv);
    cos_out = cv * mag;
    sin_out = sv * mag;
}

template <bool FP16, bool FP8>
__device__ __forceinline__ void idx_store_pooled(float* p, std::size_t idx, float v) {
    if constexpr (FP8) reinterpret_cast<uint8_t*>(p)[idx] = idx_f32_to_e4m3_satfinite(v);
    else if constexpr (FP16) reinterpret_cast<__half*>(p)[idx] = __float2half_rn(v);
    else p[idx] = v;
}

template <bool TAB, bool FP16, bool FP8, bool DEFER_POOLED>
__device__ __forceinline__ void idx_append_body_meta(
    const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
    int pos_stride, int n_steps, int pos_base,
    const float* __restrict__ gamma, float epsilon,
    float* __restrict__ tail, float* __restrict__ dead,
    float* __restrict__ pooled, int32_t* __restrict__ block_pos,
    int max_cells, float theta_scale, float freq_scale, float corr_low,
    float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, const RopeTab& rt,
    const int32_t* __restrict__ page_table) {
    __shared__ float values[IDX_D];
    __shared__ float partials[32];
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * IDX_D;
            const int slot = pos % IDX_R;
            float incoming = 0.0f;
            if (d < IDX_D) {
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < IDX_R - 1) tail[slot * IDX_D + d] = incoming;
            }
            if (pos == 0 || (!DEFER_POOLED && slot == IDX_R - 1)) {
                float mean = 0.0f;
                if (d < IDX_D) {
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < IDX_R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == IDX_R - 1 ? incoming : tail[j * IDX_D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f);
                }
                float square_sum = 0.0f;
                if (d < IDX_D) square_sum += mean * mean;
                square_sum = idx_warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < IDX_THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = idx_warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / IDX_D + epsilon);
                if (d < IDX_D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                if (d < IDX_D) {
                    const int b = pos / IDX_R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + IDX_R * b;
                    float y = values[d];
                    if (d < IDX_ROT) {
                        const int pair = d % (IDX_ROT / 2);
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            idx_rope_scaled_angle_meta(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + IDX_ROT / 2];
                        y = d < IDX_ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    if constexpr (DEFER_POOLED) {
                        // Speculative causality: never mutate FP8 idx_pooled for uncommitted draft rows.
                        if (pos == 0) dead[d] = y;
                    } else if (page_table != nullptr) {
                        const int phys_b = page_table[b];
                        if (phys_b >= 0) idx_store_pooled<FP16, FP8>(pooled, std::size_t(phys_b) * IDX_D + d, y);
                        if (pos == 0) dead[d] = y;
                    } else {
                        idx_store_pooled<FP16, FP8>(pooled, std::size_t(b) * IDX_D + d, y);
                        if (pos == 0) dead[d] = y;
                        else idx_store_pooled<FP16, FP8>(pooled, std::size_t(b + 1) * IDX_D + d, dead[d]);
                    }
                    if constexpr (!DEFER_POOLED) {
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
                }
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}

template <bool TAB, bool FP16, bool FP8, bool DEFER_POOLED>
__global__ void __launch_bounds__(IDX_THREADS, 6) append_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ raw, const int32_t* __restrict__ step_base, int step_stride,
    const float* __restrict__ gamma, float epsilon, float theta_scale, float freq_scale,
    float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, RopeTab rt) {
    const int r = blockIdx.x;
    if (r >= meta->n_runs) return;
    const int slot = meta->run_slot[r];
    if (slot < 0) return;
    const int first = meta->run_first[r];
    const int n_steps = meta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa[slot];
    idx_append_body_meta<TAB, FP16, FP8, DEFER_POOLED>(
        raw + (std::size_t) first * IDX_D,
        step_base + (std::size_t) first * step_stride + kStepPos,
        step_stride, n_steps, 0, gamma, epsilon,
        sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
        sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale,
        corr_low, corr_high, ext_factor, mscale, mtab, rt,
        sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr);
}

template <bool TAB, bool FP16, bool FP8>
__global__ void __launch_bounds__(IDX_THREADS, 6) append_layers_meta_kernel(
    const BatchCommitMeta* __restrict__ cmeta, const SlotQsaPtrs* __restrict__ slot_qsa_table,
    int n_slots, const float* __restrict__ dc_idx, long long qsa0, long long dc_rows,
    const int32_t* __restrict__ commitd_base, long long CB,
    const float* const* __restrict__ gammas_dev, float epsilon,
    float theta_scale, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int r = blockIdx.y;
    if (r >= cmeta->n_runs) return;
    const int local_qi = blockIdx.x;
    const int slot = cmeta->run_slot[r];
    if (slot < 0 || slot >= n_slots) return;
    const int first = cmeta->run_first[r];
    const int n_steps = cmeta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa_table[(std::size_t) local_qi * n_slots + slot];
    if (sq.tail_snap != nullptr) {
        for (int j = threadIdx.x; j < (IDX_R - 1) * IDX_D; j += blockDim.x)
            sq.idx_tail[j] = sq.tail_snap[j];
        __syncthreads();
    }
    const long long raw_row = (qsa0 + local_qi) * dc_rows + cmeta->hbase + first;
    const int32_t* pos_dev = commitd_base + (std::size_t) slot * CB + 2;
    idx_append_body_meta<TAB, FP16, FP8, false>(
        dc_idx + (std::size_t) raw_row * IDX_D, pos_dev, 1, n_steps, 0,
        gammas_dev[local_qi], epsilon,
        sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
        sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale,
        corr_low, corr_high, ext_factor, mscale, mtab, rt,
        sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr);
}

}  // namespace

// ============================================================================
// Public Launchers (strata::agx::decode)
// ============================================================================
void kv_append_q4_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                       const int32_t* step, int step_stride, int cap_S, bool v_only,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (cap_S < 1 || !meta || !slot_qsa) return;
    need_256_q4(s, "kv_append_q4_meta");
    const int planes = v_only ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0),
                    (unsigned) (cap_S * planes));
    kv_append_q4_meta_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        meta, slot_qsa, step, step_stride, planes, v_only ? 1 : 0, kcur, vcur,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    ck_meta("kv_append_q4_meta launch");
}

void kv_append_q8_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                       const int32_t* step, int step_stride,
                       const float* kcur, const float* vcur, int cur_stride, int cap_S,
                       bool k_only, const QsaShapes& s, void* stream) {
    validate_q8(s, "kv_append_q8_meta");
    if (cap_S < 1 || !meta || !slot_qsa) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP),
                    (unsigned) (k_only ? cap_S : 2 * cap_S));
    kv_append_q8_meta_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        meta, slot_qsa, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, step_stride, cur_stride, k_only ? 1 : 0);
    ck_meta("kv_append_q8_meta launch");
}

void kv_stream_resolve_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                            const int32_t* ids, const int32_t* steps, int cap_runs,
                            int fmt, int64_t cap, const QsaShapes& s, void* stream) {
    if (cap_runs <= 0 || !meta || !slot_qsa || !ids || !steps) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_meta: scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    resolve_meta_kernel<<<(unsigned) cap_runs, RT_META, 0, (cudaStream_t) stream>>>(
        meta, slot_qsa, ids, steps, (int) cap, (int) s.page_size);
    ck_meta("resolve_meta");
    static const bool wide = [] {
        const char* v = std::getenv("STRATA_KV_STREAM_WIDE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    copy_meta_kernel<<<dim3(32, (unsigned) cap_runs), wide ? 256 : 128, 0, (cudaStream_t) stream>>>(
        meta, slot_qsa, fmt, s);
    ck_meta("copy_meta");
}

void native_qsa_indexer_append_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                                    const float* raw, const int32_t* step_base, int step_stride,
                                    const float* gamma, float epsilon, const QsaShapes& s,
                                    bool pooled_fp16, int64_t max_cells_ref,
                                    const RopeScaling& scaling, int cap_runs, void* stream,
                                    bool pooled_fp8, bool defer_pooled) {
    if (cap_runs <= 0 || !meta || !slot_qsa) return;
    if (!stream || s.idx_dim != IDX_D || s.idx_block != IDX_R || s.n_rot != IDX_ROT ||
        max_cells_ref < 1 || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native_qsa_indexer_append_meta: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / IDX_ROT);
    const RopeKernelArgs k = scaling.kernel_args(IDX_ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_tab, auto tag_fp16, auto tag_fp8, auto tag_defer) {
        append_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value,
                           decltype(tag_fp8)::value, decltype(tag_defer)::value>
            <<<cap_runs, IDX_THREADS, 0, st>>>(
                meta, slot_qsa, raw, step_base, step_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp8 && defer_pooled) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (pooled_fp8) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (pooled_fp16) launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        if (pooled_fp8 && defer_pooled) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (pooled_fp8) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (pooled_fp16) launch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_steps_layers_meta(
    const BatchCommitMeta* cmeta, const SlotQsaPtrs* slot_qsa_table, int n_slots,
    const float* dc_idx, int64_t qsa0, int64_t dc_rows,
    const int32_t* commitd_base, int64_t CB,
    const float* const* gammas_dev, int n_layers, float epsilon,
    const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
    const RopeScaling& scaling, int cap_runs, void* stream, bool pooled_fp8) {
    if (n_layers <= 0 || cap_runs <= 0 || !cmeta || !slot_qsa_table || !gammas_dev) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != IDX_D || s.idx_block != IDX_R ||
        s.n_rot != IDX_ROT || max_cells_ref < 1 || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native_qsa_indexer_append_steps_layers_meta: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / IDX_ROT);
    const RopeKernelArgs k = scaling.kernel_args(IDX_ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_tab, auto tag_fp16, auto tag_fp8) {
        append_layers_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value,
                                  decltype(tag_fp8)::value>
            <<<dim3((unsigned) n_layers, (unsigned) cap_runs), IDX_THREADS, 0, st>>>(
                cmeta, slot_qsa_table, n_slots, dc_idx, (long long) qsa0, (long long) dc_rows,
                commitd_base, (long long) CB, gammas_dev, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp8) launch(std::true_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::true_type{}, std::true_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (pooled_fp8) launch(std::false_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::false_type{}, std::true_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
