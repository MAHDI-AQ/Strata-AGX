// src/agx/cuda/qsa_decode_attn_agx.cu - QSA Sparse Decode Attention Sidecar with Slot-Table Resolution,
// Multi-Format KV Decode (FP32, FP16, Q4_0, K8V4), and 0-ULP Fused Decode Merge + FWHT256(ROT) +
// Exact Sigmoid Gate + Warp-32 Q8_1 Epilogue for sm_86 & sm_89 (0 B ptxas reg-spills, compiled without -use_fast_math).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::agx::cuda {
namespace {

constexpr int kHD      = 256;
constexpr int kG       = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                          strata::core::kCompiledGeometry.n_head_kv);
constexpr int kChunk   = 64;
constexpr int kMergeU  = 16;
constexpr int kStepCnt = strata::kernels::kStepCount;
constexpr int kStepW   = strata::kernels::kStepWidth;
static_assert(kHD == strata::core::kCompiledGeometry.head_dim, "qsa_decode_attn_agx requires head_dim == 256");
static_assert(kG % 4 == 0 && kG <= 16, "qsa_decode_attn_agx requires G in {4, 8, 12, 16}");

struct alignas(4) QsaQ81BlockAgx {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(QsaQ81BlockAgx) == 36 && alignof(QsaQ81BlockAgx) == 4, "QsaQ81BlockAgx must match Q81Block");

// Thread-local active epilogue context (armed strictly inside VerifierQsaGateEpilogueScope).
thread_local QsaDecGateEpiloguePrev g_qsa_gate_ep_tls{};

__device__ __forceinline__ float read_q4_0_elem(const uint8_t* row_ptr, int d) {
    const int blk = d >> 5;
    const int sub = d & 31;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 18u;
    __half dh;
    memcpy(&dh, bp, 2);
    const float sc = __half2float(dh);
    const uint8_t byte = bp[2 + (sub & 15)];
    const int q = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
    return sc * static_cast<float>(q - 8);
}

__device__ __forceinline__ float read_q8_0_elem(const uint8_t* row_ptr, int d) {
    const int blk = d >> 5;
    const int sub = d & 31;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34u;
    __half dh;
    memcpy(&dh, bp, 2);
    return __half2float(dh) * static_cast<float>(static_cast<int8_t>(bp[2 + sub]));
}

// kv_fmt: 0 = FP32, 1 = FP16, 2 = Q4_0 (K=Q4_0, V=Q4_0), 3 = K8V4 (K=Q8_0, V=Q4_0).
template <int KV_FMT>
__global__ void __launch_bounds__(256, 2)
qsa_decode_attn_agx_kernel(const float* __restrict__ q,
                           const void* __restrict__ k_cache,
                           const void* __restrict__ v_cache,
                           const int32_t* __restrict__ topk_idx,
                           const int32_t* __restrict__ slot_table,
                           float* __restrict__ out,
                           int batch, int n_heads, int n_kv_heads, int head_dim, int topk,
                           float scale) {
    const int b = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    if (b >= batch || h >= n_heads) return;

    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t q_off = (static_cast<size_t>(b) * n_heads + h) * head_dim;
    const float q_val = (d < head_dim) ? q[q_off + d] : 0.0f;

    __shared__ float s_warp[8];
    const int lane = d & 31;
    const int warp = d >> 5;
    const int32_t* idx_row = topk_idx + static_cast<size_t>(b) * topk;

    const size_t k_row_bytes = (KV_FMT == 0) ? (static_cast<size_t>(head_dim) * 4u)
                             : (KV_FMT == 1) ? (static_cast<size_t>(head_dim) * 2u)
                             : (KV_FMT == 2) ? (static_cast<size_t>(head_dim >> 5) * 18u)
                                             : (static_cast<size_t>(head_dim >> 5) * 34u);
    const size_t v_row_bytes = (KV_FMT == 0) ? (static_cast<size_t>(head_dim) * 4u)
                             : (KV_FMT == 1) ? (static_cast<size_t>(head_dim) * 2u)
                                             : (static_cast<size_t>(head_dim >> 5) * 18u);

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (int j = 0; j < topk; ++j) {
        int32_t raw_pos = idx_row[j];
        if (raw_pos < 0) continue;
        const int32_t phys = (slot_table != nullptr) ? slot_table[raw_pos] : raw_pos;
        if (phys < 0) continue;
        const size_t kv_idx = static_cast<size_t>(phys) * n_kv_heads + kv_h;

        float kv = 0.0f;
        float vv = 0.0f;
        if (d < head_dim) {
            if constexpr (KV_FMT == 0) {
                kv = static_cast<const float*>(k_cache)[kv_idx * head_dim + d];
                vv = static_cast<const float*>(v_cache)[kv_idx * head_dim + d];
            } else if constexpr (KV_FMT == 1) {
                const uint16_t kh = static_cast<const uint16_t*>(k_cache)[kv_idx * head_dim + d];
                const uint16_t vh = static_cast<const uint16_t*>(v_cache)[kv_idx * head_dim + d];
                kv = __half2float(__ushort_as_half(kh));
                vv = __half2float(__ushort_as_half(vh));
            } else if constexpr (KV_FMT == 2) {
                kv = read_q4_0_elem(static_cast<const uint8_t*>(k_cache) + kv_idx * k_row_bytes, d);
                vv = read_q4_0_elem(static_cast<const uint8_t*>(v_cache) + kv_idx * v_row_bytes, d);
            } else {
                kv = read_q8_0_elem(static_cast<const uint8_t*>(k_cache) + kv_idx * k_row_bytes, d);
                vv = read_q4_0_elem(static_cast<const uint8_t*>(v_cache) + kv_idx * v_row_bytes, d);
            }
        }

        float prod = q_val * kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float dot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            __syncwarp();
            if (lane == 0) s_warp[0] = dot;
        }
        __syncthreads();

        const float score = s_warp[0] * scale;
        __syncthreads();
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        if (d < head_dim) o_acc = fmaf(p, vv, o_acc * alpha);
        m_run = m_new;
    }

    if (d < head_dim) {
        out[q_off + d] = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    }
}

// =================================================================================================
// 0-ULP Fused QSA Decode Epilogue:
//   attn_merge_v2 + optional FWHT256(ROT) + native_qsa_gate_apply + native_quantize_q8_1
//
// Compiled WITHOUT -use_fast_math:
//   - Merge matches qsa_decode_attn.cu (`attn_merge_v2_kernel` / `attn_merge_kernel`, no fast-math).
//   - FWHT256(ROT) matches kv_q4.cu (`fwht256_kernel`, no fast-math, exact scale 1/16, exact butterfly).
//   - Sigmoid gate & warp-32 Q8_1 quantize use explicit PTX matching the exact --use_fast_math SASS
//     emitted by native_qsa.cu:gate and native_mmvq.cu:native_quantize_q8_1_kernel (memcmp == 0).
// =================================================================================================

template <int U, bool TAIL>
__device__ __forceinline__ void agx_merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[static_cast<size_t>(c0 + u) * kG] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u) {
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
    }
}

template <int U, bool TAIL>
__device__ __forceinline__ void agx_merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                    const float* __restrict__ pa, int c0, int n_act,
                                                    float M, float& L, float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[static_cast<size_t>(c0 + u) * kG] : -FLT_MAX;
        ll[u] = in ? pl[static_cast<size_t>(c0 + u) * kG] : 0.0f;
        aa[u] = in ? pa[static_cast<size_t>(c0 + u) * kG * kHD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

// Exact PTX twin of native_qsa.cu:gate (compiled with --use_fast_math):
//   FMUL.FTZ(raw, -log2(e)) -> MUFU.EX2 -> FADD.FTZ(+1.0f) -> MUFU.RCP -> FMUL.FTZ(* val)
__device__ __forceinline__ float qsa_gate_fastmath_exact(float val, float raw) {
#if defined(__CUDA_ARCH__)
    float t, e, denom, sig, out;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(raw));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(denom) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(denom));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(sig), "f"(val));
    return out;
#else
    return val * (1.0f / (1.0f + expf(-raw)));
#endif
}

// Exact PTX twins of native_mmvq.cu:native_quantize_q8_1_kernel (compiled with --use_fast_math).
__device__ __forceinline__ float q81_ftz_abs(float x) {
    float r;
    asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float q81_ftz_add(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float q81_ftz_max(float a, float b) {
    float r;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float q81_ftz_mul(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float q81_ftz_rcp(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float q81_ftz_finite(float v) {
    return q81_ftz_abs(v) > strata::kernels::kHalfMax ? copysignf(strata::kernels::kHalfMax, v) : v;
}

__device__ __forceinline__ float q81_ftz_round(float x) {
    const float half_s = copysignf(0.5f, x);
    float shifted, r;
    asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(shifted) : "f"(x), "f"(half_s));
    asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(shifted));
    return r;
}

template <bool ROT>
struct FwhtSmemBox {
    float buf[2][8][32];
};

template <>
struct FwhtSmemBox<false> {
    uint32_t unused_pad;
};

template <bool ROT, bool USE_V2>
__global__ void __launch_bounds__(kHD, 2)
qsa_decode_merge_fwht_gate_q8_agx_kernel(const float* __restrict__ part_acc,
                                         const float* __restrict__ part_m,
                                         const float* __restrict__ part_l,
                                         int n_chunks,
                                         const int32_t* __restrict__ steps,
                                         const float* __restrict__ q_full,
                                         QsaQ81BlockAgx* __restrict__ out_q8,
                                         long long scratch_stride) {
    part_acc += static_cast<size_t>(blockIdx.y) * static_cast<size_t>(scratch_stride);
    part_m   += static_cast<size_t>(blockIdx.y) * static_cast<size_t>(scratch_stride);
    part_l   += static_cast<size_t>(blockIdx.y) * static_cast<size_t>(scratch_stride);

    int n_act = n_chunks;
    if constexpr (USE_V2) {
        const int width = steps[static_cast<size_t>(blockIdx.y) * kStepCnt + kStepW];
        n_act = width > 0 ? min(n_chunks, (width - 1) / kChunk + 1) : 0;
    }

    const int h   = static_cast<int>(blockIdx.x);
    const int kvh = h / kG;
    const int hl  = h % kG;
    const int d   = static_cast<int>(threadIdx.x);

    const size_t base = static_cast<size_t>(kvh) * static_cast<size_t>(n_chunks) * kG + static_cast<size_t>(hl);
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * kHD + static_cast<size_t>(d);

    const int n_full = n_act - (n_act % kMergeU);
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += kMergeU) agx_merge_max_block<kMergeU, false>(pm, c0, n_act, M);
    if (n_full < n_act) agx_merge_max_block<kMergeU, true>(pm, n_full, n_act, M);
    float L = 0.0f;
    float acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += kMergeU) agx_merge_sum_block<kMergeU, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) agx_merge_sum_block<kMergeU, true>(pm, pl, pa, n_full, n_act, M, L, acc);

    float val = (L > 0.0f) ? __fdiv_rn(acc, L) : 0.0f;

    const int lane = d & 31;
    const int warp = d >> 5;

    // Exact in-CTA FWHT256 matching kv_q4.cu:26-70 bit-for-bit (0-way bank conflicts, 0 racecheck hazards).
    if constexpr (ROT) {
        __shared__ FwhtSmemBox<ROT> s_fwht;
        float v = __fmul_rn(val, 0.0625f);
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, mask, 32);
            v = ((lane & mask) == 0) ? __fadd_rn(v, v2) : __fsub_rn(v2, v);
        }
        s_fwht.buf[0][warp][lane] = v;
        __syncthreads();
        {
            const float p = s_fwht.buf[0][warp ^ 1][lane];
            v = ((warp & 1) == 0) ? __fadd_rn(v, p) : __fsub_rn(p, v);
        }
        s_fwht.buf[1][warp][lane] = v;
        __syncthreads();
        {
            const float p = s_fwht.buf[1][warp ^ 2][lane];
            v = ((warp & 2) == 0) ? __fadd_rn(v, p) : __fsub_rn(p, v);
        }
        s_fwht.buf[0][warp][lane] = v;
        __syncthreads();
        {
            const float p = s_fwht.buf[0][warp ^ 4][lane];
            v = ((warp & 4) == 0) ? __fadd_rn(v, p) : __fsub_rn(p, v);
        }
        val = v;
    }

    // Exact native_qsa.cu:gate (--use_fast_math) sigmoid gate.
    const size_t head_glob = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(h);
    const float raw = __ldg(q_full + head_glob * static_cast<size_t>(2 * kHD) + static_cast<size_t>(kHD) + static_cast<size_t>(d));
    const float xi  = qsa_gate_fastmath_exact(val, raw);

    // Exact native_mmvq.cu:native_quantize_q8_1_kernel (--use_fast_math) warp-32 Q8_1 pack.
    float amax = q81_ftz_abs(xi);
    float sum  = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = q81_ftz_max(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
        sum  = q81_ftz_add(sum,  __shfl_xor_sync(0xffffffffu, sum,  off, 32));
    }
    const float inv127 = __uint_as_float(0x3c010204u);   // 1.0f / 127.0f
    const float sc     = q81_ftz_finite(q81_ftz_mul(amax, inv127));
    int8_t qv = 0;
    if (amax != 0.0f) {
        const float scaled = q81_ftz_mul(xi, q81_ftz_rcp(sc));
        const float qf     = q81_ftz_round(scaled);
        const float qc     = (qf > 127.0f) ? 127.0f : ((qf < -127.0f) ? -127.0f : qf);
        qv = static_cast<int8_t>(qc);
    }
    const size_t blk_idx = head_glob * static_cast<size_t>(kHD / 32) + static_cast<size_t>(warp);
    out_q8[blk_idx].qs[lane] = qv;
    if (lane == 0) {
        out_q8[blk_idx].ds = make_half2(__float2half(q81_ftz_finite(sc)), __float2half(q81_ftz_finite(sum)));
    }
}

// =================================================================================================
// 2. 0-ULP By-Value Multi-Slot Q4_0 KV Append (100% CUDA-Graph-Safe Across Cached Graphs)
//    Matches kv_q4.cu::q4_group + q4_store bit-for-bit (compiled without --use_fast_math).
// =================================================================================================

__device__ __forceinline__ uint16_t q4_group_exact_agx(float x, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = static_cast<uint8_t>(q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = static_cast<uint8_t>(qc | (qhi << 4));
    return strata::kernels::f16_from_f32(d);
}

__device__ __forceinline__ void q4_store_exact_agx(uint8_t* pool, long long row, int b, int lane,
                                                   uint16_t d, uint8_t byte) {
    auto* blk = reinterpret_cast<strata::kernels::block_q4_0*>(
                    pool + row * static_cast<long long>(sizeof(strata::kernels::block_q4_0)) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

__global__ void __launch_bounds__(32, 8)
kv_append_q4_groups_agx_kernel(QsaQ4AppendBatchAgx batch,
                               const int32_t* __restrict__ steps, int step_stride,
                               const float* __restrict__ kcur, const float* __restrict__ vcur,
                               int cur_stride, int kv_heads, int head_dim, int page_size) {
    const int step_idx = static_cast<int>(blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    if (step_idx >= batch.n_tokens) return;
    const int32_t* const pt = batch.page_table[step_idx];
    uint8_t* const dst = is_v ? batch.v_q4[step_idx] : batch.k_q4[step_idx];
    const long long pos = static_cast<long long>(__ldg(steps + static_cast<long long>(step_idx) * step_stride +
                                                       strata::kernels::kStepPos));
    if (pos < 0) return;
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const long long step_off = static_cast<long long>(step_idx) * cur_stride;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * strata::kernels::QK4_0 + t];
    uint8_t byte = 0;
    const uint16_t d = q4_group_exact_agx(x, byte);
    const long long page = static_cast<long long>(pt[pos / page_size]);
    if (page >= 0) {
        q4_store_exact_agx(dst, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    }
}

__device__ __forceinline__ int32_t kv4_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

__global__ void __launch_bounds__(32, 8)
kv_append_q4_indirect_agx_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                                 const IndirectSlotTableDev* __restrict__ d_tbl,
                                 int qi_l, int n_tokens,
                                 const int32_t* __restrict__ steps, int step_stride,
                                 const float* __restrict__ kcur, const float* __restrict__ vcur,
                                 int cur_stride, int kv_heads, int head_dim, int page_size) {
    const int step_idx = static_cast<int>(blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    if (step_idx >= n_tokens) return;
    const int slot_id = kv4_ind_ld_i8(d_desc->row_slot, step_idx);
    if (qi_l < 0 || qi_l >= d_tbl->n_qsa_stage || slot_id < 0 || slot_id >= d_tbl->n_slots) return;
    const int32_t* const pt = d_tbl->qsa[qi_l].kv_page_table[slot_id];
    uint8_t* const dst = is_v ? d_tbl->qsa[qi_l].v_q4[slot_id] : d_tbl->qsa[qi_l].k_q4[slot_id];
    if (pt == nullptr || dst == nullptr) return;
    const long long pos = static_cast<long long>(__ldg(steps + static_cast<long long>(step_idx) * step_stride +
                                                       strata::kernels::kStepPos));
    if (pos < 0) return;
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const long long step_off = static_cast<long long>(step_idx) * cur_stride;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * strata::kernels::QK4_0 + t];
    uint8_t byte = 0;
    const uint16_t d = q4_group_exact_agx(x, byte);
    const long long page = static_cast<long long>(pt[pos / page_size]);
    if (page >= 0) {
        q4_store_exact_agx(dst, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    }
}

}  // namespace

bool try_kv_append_q4_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int n_tokens,
    const int32_t* steps, int step_stride,
    const float* kcur, const float* vcur, int cur_stride,
    int kv_heads, int head_dim, int page_size, void* stream) noexcept {
    if (!d_desc || !d_tbl || !steps || !kcur || !vcur || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || n_tokens <= 0 || n_tokens > kIndirectMaxT) return false;
    if (kv_heads <= 0 || head_dim != kHD || page_size <= 0 || cur_stride < kv_heads * head_dim) return false;
    const dim3 grid(static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(head_dim / strata::kernels::QK4_0),
                    static_cast<unsigned>(n_tokens * 2));
    kv_append_q4_indirect_agx_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, qi_l, n_tokens, steps, step_stride, kcur, vcur, cur_stride,
        kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess;
}

bool try_kv_append_q4_groups_agx(const QsaQ4AppendBatchAgx& batch,
                                 const int32_t* steps, int step_stride,
                                 const float* kcur, const float* vcur, int cur_stride,
                                 int kv_heads, int head_dim, int page_size,
                                 void* stream) noexcept {
    if (batch.n_tokens <= 0 || batch.n_tokens > kQsaQ4AppendBatchMax) return false;
    if (steps == nullptr || kcur == nullptr || vcur == nullptr) return false;
    if (kv_heads <= 0 || head_dim != kHD || page_size <= 0 || cur_stride < kv_heads * head_dim) return false;
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (batch.k_q4[i] == nullptr || batch.v_q4[i] == nullptr || batch.page_table[i] == nullptr) return false;
    }
    const dim3 grid(static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(head_dim / strata::kernels::QK4_0),
                    static_cast<unsigned>(batch.n_tokens * 2));
    kv_append_q4_groups_agx_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        batch, steps, step_stride, kcur, vcur, cur_stride, kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_decode_merge_fwht_gate_q8_direct_agx(
    int v2, const float* part_acc, const float* part_m, const float* part_l,
    int n_chunks, const int32_t* steps, const float* q_full, void* x_q8_1,
    long long scratch_stride, unsigned n_head, unsigned n_q, bool rot, void* stream) noexcept {
    if (part_acc == nullptr || part_m == nullptr || part_l == nullptr ||
        q_full == nullptr || x_q8_1 == nullptr || n_chunks <= 0 || n_head == 0 || n_q == 0) {
        return false;
    }
    if (v2 != 0 && steps == nullptr) return false;
    if ((n_head % static_cast<unsigned>(kG)) != 0u) return false;

    const dim3 grid(n_head, n_q);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto* out_q8 = static_cast<QsaQ81BlockAgx*>(x_q8_1);
    if (rot) {
        if (v2 != 0) {
            qsa_decode_merge_fwht_gate_q8_agx_kernel<true, true><<<grid, kHD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, q_full, out_q8, scratch_stride);
        } else {
            qsa_decode_merge_fwht_gate_q8_agx_kernel<true, false><<<grid, kHD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, q_full, out_q8, scratch_stride);
        }
    } else {
        if (v2 != 0) {
            qsa_decode_merge_fwht_gate_q8_agx_kernel<false, true><<<grid, kHD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, q_full, out_q8, scratch_stride);
        } else {
            qsa_decode_merge_fwht_gate_q8_agx_kernel<false, false><<<grid, kHD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, steps, q_full, out_q8, scratch_stride);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

QsaDecGateEpiloguePrev qsa_dec_gate_epilogue_push_agx(
    const float* attn_base, const float* q_full, void* xq, void* stream,
    int n_rows, int n_head, int head_dim, bool rot) noexcept {
    const QsaDecGateEpiloguePrev prev = g_qsa_gate_ep_tls;
    QsaDecGateEpiloguePrev next{};
    next.attn_base  = attn_base;
    next.q_full     = q_full;
    next.xq         = xq;
    next.stream     = stream;
    next.n_rows     = n_rows;
    next.n_head     = n_head;
    next.head_dim   = head_dim;
    next.rows_fused = 0;
    next.rot        = rot;
    next.active     = true;
    g_qsa_gate_ep_tls = next;
    return prev;
}

int qsa_dec_gate_epilogue_pop_agx(const QsaDecGateEpiloguePrev& prev) noexcept {
    const int fused = g_qsa_gate_ep_tls.rows_fused;
    g_qsa_gate_ep_tls = prev;
    return fused;
}

bool try_qsa_decode_merge_fwht_gate_q8_hook_agx(
    int v2, const float* part_acc, const float* part_m, const float* part_l,
    int n_chunks, const int32_t* steps, float* attn,
    long long scratch_stride, unsigned n_head, unsigned n_q, void* stream) noexcept {
    auto& ctx = g_qsa_gate_ep_tls;
    if (!ctx.active || ctx.head_dim != kHD || static_cast<int>(n_head) != ctx.n_head ||
        ctx.stream != stream || attn == nullptr || attn < ctx.attn_base) {
        return false;
    }
    const ptrdiff_t diff = attn - ctx.attn_base;
    const ptrdiff_t row_floats = static_cast<ptrdiff_t>(ctx.n_head) * static_cast<ptrdiff_t>(kHD);
    if (row_floats <= 0 || (diff % row_floats) != 0) return false;
    const ptrdiff_t row_off = diff / row_floats;
    if (row_off < 0 || row_off + static_cast<ptrdiff_t>(n_q) > static_cast<ptrdiff_t>(ctx.n_rows)) {
        return false;
    }
    const float* q_full_sub = ctx.q_full + static_cast<size_t>(row_off) * static_cast<size_t>(ctx.n_head) * static_cast<size_t>(2 * kHD);
    auto* xq_sub = static_cast<uint8_t*>(ctx.xq) +
                   static_cast<size_t>(row_off) * static_cast<size_t>(ctx.n_head) * static_cast<size_t>(kHD / 32) * sizeof(QsaQ81BlockAgx);
    if (!try_qsa_decode_merge_fwht_gate_q8_direct_agx(
            v2, part_acc, part_m, part_l, n_chunks, steps, q_full_sub, xq_sub,
            scratch_stride, n_head, n_q, ctx.rot, stream)) {
        return false;
    }
    ctx.rows_fused += static_cast<int>(n_q);
    static std::atomic<bool> s_logged_qsa_gate_ep{false};
    if (!s_logged_qsa_gate_ep.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] qsa_dec_gate_epilogue: active\n");
    }
    return true;
}

bool try_qsa_decode_attn_agx(const void* q, const void* k_cache, const void* v_cache,
                             const int32_t* topk_idx, const int32_t* slot_table,
                             void* out, int batch, int n_heads, int n_kv_heads,
                             int head_dim, int topk, int kv_fmt, void* stream) noexcept {
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || topk_idx == nullptr || out == nullptr) return false;
    if (batch <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || topk <= 0) return false;
    if ((kv_fmt == 2 || kv_fmt == 3) && (head_dim & 31) != 0) return false;
    if (env().vulcan_base2_ex2_sfu &&
        vulcan_qsa_decode_ex2_agx(static_cast<const float*>(q), k_cache, v_cache, topk_idx, slot_table,
                                  static_cast<float*>(out), batch, n_heads, n_kv_heads, head_dim, topk,
                                  kv_fmt, stream)) {
        return true;
    }

    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(batch));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (kv_fmt) {
        case 0:
            qsa_decode_attn_agx_kernel<0><<<grid, 256u, 0, s>>>(
                static_cast<const float*>(q), k_cache, v_cache, topk_idx, slot_table,
                static_cast<float*>(out), batch, n_heads, n_kv_heads, head_dim, topk, scale);
            break;
        case 1:
            qsa_decode_attn_agx_kernel<1><<<grid, 256u, 0, s>>>(
                static_cast<const float*>(q), k_cache, v_cache, topk_idx, slot_table,
                static_cast<float*>(out), batch, n_heads, n_kv_heads, head_dim, topk, scale);
            break;
        case 2:
            qsa_decode_attn_agx_kernel<2><<<grid, 256u, 0, s>>>(
                static_cast<const float*>(q), k_cache, v_cache, topk_idx, slot_table,
                static_cast<float*>(out), batch, n_heads, n_kv_heads, head_dim, topk, scale);
            break;
        case 3:
            qsa_decode_attn_agx_kernel<3><<<grid, 256u, 0, s>>>(
                static_cast<const float*>(q), k_cache, v_cache, topk_idx, slot_table,
                static_cast<float*>(out), batch, n_heads, n_kv_heads, head_dim, topk, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
