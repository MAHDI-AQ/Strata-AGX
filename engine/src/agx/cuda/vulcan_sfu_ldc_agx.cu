// src/agx/cuda/vulcan_sfu_ldc_agx.cu - SM datapath CUDA sidecar kernels (sm_86/sm_89):
//   1. STRATA_VULCAN_TRIPLE_PIPE=1: Intra-quadrant triple-pipe overlap (LOP3+PRMT || IMMA.16832 || cp.async.cg)
//      for IQ4_XS (136 B, unaligned-safe) and Q4_K (144 B), Design A (4 CTAs/SM, 2-stage sw[2])
//      and Design B (3 CTAs/SM, 3-stage sw[3], wait_group 1). 0-ULP FP parity applies strictly to this GEMM path.
//   2. STRATA_BASE2_EX2_SFU=1: Base-2 MUFU.EX2 (`ex2.approx.ftz.f32`) hoisted QSA decode / GDN chunk decay
//      and MUFU.TANH (`tanh.approx.f32`) SwiGLU epilogue (bounded-ULP SFU approx, not 0-ULP; zero FP64).
//   3. STRATA_CONST_LDC_LUT=1: Warp-uniform __constant__ ULDC/LDC LUT broadcasts uploaded outside graph capture.
//   4. STRATA_VULCAN_L2_PERSIST=1: Cold-L2 ABBA microbenchmark helpers.
// Compiled into `strata_kernels` without `-use_fast_math` (explicit inline PTX); 0 B ptxas reg-spills.

#include "strata/agx/env.hpp"
#include "strata/agx/vulcan_sfu_ldc_const_lut.cuh"
#include "strata/agx/vulcan_sfu_ldc_l2_policy.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/agx/vulcan_sfu_ldc_triple_pipe.cuh"
#include "strata/core/on_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace strata::agx {

// =================================================================================================
// Target 3: Warp-Uniform __constant__ Bank (~9.2 KiB << 64 KiB; non-const -> real ULDC/LDC)
// =================================================================================================
__constant__ uint32_t c_vulcan_iq4nl_pack[4] = {
    0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u
};

// Loop-uniform Q4_K nibble masks indexed by b = 0..7 (even b -> low nibble, odd b -> high nibble).
__constant__ uint32_t c_vulcan_q4k_nib_masks[8] = {
    0x0F0F0F0Fu, 0xF0F0F0F0u, 0x0F0F0F0Fu, 0xF0F0F0F0u,
    0x0F0F0F0Fu, 0xF0F0F0F0u, 0x0F0F0F0Fu, 0xF0F0F0F0u
};

// Runtime-uploaded warp-uniform RoPE tables (compensated FP32 turns = eff / (2*pi) -> ZERO FP64).
__constant__ float   c_vulcan_rope_turns_hi[kVulcanConstMaxRopePairs];
__constant__ float   c_vulcan_rope_turns_lo[kVulcanConstMaxRopePairs];
__constant__ int32_t c_vulcan_mrope_sector[kVulcanConstMaxRopePairs];
__constant__ float   c_vulcan_rope_mscale[1];

// Runtime-uploaded warp-uniform GDN per-layer constants (4 KiB + 4 KiB = 8 KiB).
__constant__ float   c_vulcan_gdn_a_log2e[kVulcanConstMaxGdnLayers * kVulcanConstMaxGdnHeads];
__constant__ float   c_vulcan_gdn_dt_bias[kVulcanConstMaxGdnLayers * kVulcanConstMaxGdnHeads];

namespace {

// Per-device upload tracking (strictly outside CUDA Graph capture).
struct VulcanConstDevTracker {
    std::mutex mu;
    uint64_t   rope_sig[kVulcanConstMaxDevices] = {};
    uint64_t   gdn_sig[kVulcanConstMaxDevices][kVulcanConstMaxGdnLayers] = {};
    std::atomic<bool> rope_ready[kVulcanConstMaxDevices];
    std::atomic<bool> gdn_ready[kVulcanConstMaxDevices][kVulcanConstMaxGdnLayers];

    VulcanConstDevTracker() noexcept {
        for (int d = 0; d < kVulcanConstMaxDevices; ++d) {
            rope_ready[d].store(false, std::memory_order_relaxed);
            for (int l = 0; l < kVulcanConstMaxGdnLayers; ++l) {
                gdn_ready[d][l].store(false, std::memory_order_relaxed);
            }
        }
    }
};

VulcanConstDevTracker& const_tracker() noexcept {
    static VulcanConstDevTracker tr;
    return tr;
}

uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

uint64_t rope_cfg_signature(const VulcanRopeConstConfig& cfg) noexcept {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_bytes(&cfg.n_rot, sizeof(cfg.n_rot), h);
    h = fnv1a_bytes(&cfg.freq_base, sizeof(cfg.freq_base), h);
    h = fnv1a_bytes(&cfg.freq_scale, sizeof(cfg.freq_scale), h);
    h = fnv1a_bytes(&cfg.ext_factor, sizeof(cfg.ext_factor), h);
    h = fnv1a_bytes(&cfg.corr_low, sizeof(cfg.corr_low), h);
    h = fnv1a_bytes(&cfg.corr_high, sizeof(cfg.corr_high), h);
    h = fnv1a_bytes(&cfg.mscale, sizeof(cfg.mscale), h);
    return h;
}

bool stream_capturing_check(void* stream) noexcept {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on error
    }
    return st != cudaStreamCaptureStatusNone;
}

// =================================================================================================
// Target 2 Kernels: Base-2 MUFU.EX2 QSA Decode, GDN Chunk Decay, & Audited MUFU.TANH SwiGLU
// =================================================================================================

__device__ __forceinline__ float v_read_q4_0_elem(const uint8_t* row_ptr, int d) noexcept {
    const int blk = d >> 5;
    const int sub = d & 31;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 18u;
    uint16_t bits;
    memcpy(&bits, bp, 2);
    const float sc = __half2float(__ushort_as_half(bits));
    const uint8_t byte = bp[2 + (sub & 15)];
    const int q = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
    return sc * static_cast<float>(q - 8);
}

__device__ __forceinline__ float v_read_q8_0_elem(const uint8_t* row_ptr, int d) noexcept {
    const int blk = d >> 5;
    const int sub = d & 31;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34u;
    uint16_t bits;
    memcpy(&bits, bp, 2);
    return __half2float(__ushort_as_half(bits)) * static_cast<float>(static_cast<int8_t>(bp[2 + sub]));
}

// kv_fmt: 0=FP32, 1=FP16, 2=Q4_0, 3=K8V4.
// `scale_log2 = kVulcanLog2E / sqrtf(head_dim)` pre-multiplied ONCE on host -> ZERO inner FMUL log2(e),
// ZERO libm expf CALL, raw 1-instruction MUFU.EX2 (`ex2.approx.ftz.f32`), ZERO FP64.
template <int KV_FMT>
__global__ void __launch_bounds__(256, 2)
vulcan_qsa_decode_ex2_kernel(const float* __restrict__ q,
                             const void* __restrict__ k_cache,
                             const void* __restrict__ v_cache,
                             const int32_t* __restrict__ topk_idx,
                             const int32_t* __restrict__ slot_table,
                             float* __restrict__ out,
                             int batch, int n_heads, int n_kv_heads, int head_dim, int topk,
                             float scale_log2) {
    const int b = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || h >= n_heads) return;

    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t q_off = (static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(head_dim);
    const float q_val = (d < head_dim) ? q[q_off + d] : 0.0f;

    __shared__ float s_warp[8];
    __shared__ float s_dot;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int32_t* idx_row = topk_idx + static_cast<size_t>(b) * static_cast<size_t>(topk);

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

#pragma unroll 1
    for (int j = 0; j < topk; ++j) {
        const int32_t raw_pos = idx_row[j];
        if (raw_pos < 0) continue;
        const int32_t phys = (slot_table != nullptr) ? slot_table[raw_pos] : raw_pos;
        if (phys < 0) continue;
        const size_t kv_idx = static_cast<size_t>(phys) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h);

        float kv = 0.0f;
        float vv = 0.0f;
        if (d < head_dim) {
            if constexpr (KV_FMT == 0) {
                kv = static_cast<const float*>(k_cache)[kv_idx * static_cast<size_t>(head_dim) + d];
                vv = static_cast<const float*>(v_cache)[kv_idx * static_cast<size_t>(head_dim) + d];
            } else if constexpr (KV_FMT == 1) {
                const uint16_t kh = static_cast<const uint16_t*>(k_cache)[kv_idx * static_cast<size_t>(head_dim) + d];
                const uint16_t vh = static_cast<const uint16_t*>(v_cache)[kv_idx * static_cast<size_t>(head_dim) + d];
                kv = __half2float(__ushort_as_half(kh));
                vv = __half2float(__ushort_as_half(vh));
            } else if constexpr (KV_FMT == 2) {
                kv = v_read_q4_0_elem(static_cast<const uint8_t*>(k_cache) + kv_idx * k_row_bytes, d);
                vv = v_read_q4_0_elem(static_cast<const uint8_t*>(v_cache) + kv_idx * v_row_bytes, d);
            } else {
                kv = v_read_q8_0_elem(static_cast<const uint8_t*>(k_cache) + kv_idx * k_row_bytes, d);
                vv = v_read_q4_0_elem(static_cast<const uint8_t*>(v_cache) + kv_idx * v_row_bytes, d);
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
            if (lane == 0) s_dot = dot;
        }
        __syncthreads();

        const float score_log2 = s_dot * scale_log2;
        __syncthreads();  // Prevent j+1 s_warp/s_dot overwrite before warps 1..7 finish reading s_dot (racecheck=0).
        const float m_new = fmaxf(m_run, score_log2);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : vulcan_ex2_ftz(m_run - m_new);
        const float p = vulcan_ex2_ftz(score_log2 - m_new);
        l_run = fmaf(l_run, alpha, p);
        if (d < head_dim) o_acc = fmaf(p, vv, o_acc * alpha);
        m_run = m_new;
    }

    if (d < head_dim) {
        out[q_off + d] = (l_run > 0.0f) ? (o_acc * vulcan_rcp_ftz(l_run)) : 0.0f;
    }
}

// Base-2 MUFU.EX2 GDN 64x64 chunk decay + warp-uniform ULDC c_vulcan_gdn_a_log2e[layer*H + vh]
// + pure-SFU softplus (`MUFU.EX2` + `MUFU.LG2`, ZERO libm `log1pf`/`expf` CALL)
// + pure-FP32 compensated TwoSum prefix scan + optional EX2+RCP output gate.
// Each CTA owns one chunk and iterates warp-uniformly over `vh = 0..hv-1` with a dedicated
// uniform index `c_idx` so ptxas emits 100% 1-cycle `ULDC UR*, c[0x3][UR*]` (`0` divergent `LDC[R*]`).
template <bool USE_CONST_LDC>
__global__ void __launch_bounds__(256, 2)
vulcan_gdn_chunk_decay_ex2_kernel(int layer,
                                  const float* __restrict__ alpha_plus_dt,
                                  const float* __restrict__ ssm_a_fallback,
                                  const float* __restrict__ qk_gram,
                                  float* __restrict__ p_out,
                                  float* __restrict__ end_decay_out,
                                  const float* __restrict__ o_in,
                                  const float* __restrict__ z_in,
                                  float* __restrict__ y_out,
                                  int chunk_len, int hv, int head_dim) {
    constexpr int kCH = 64;
    __shared__ float s_g_log2[kCH];
    __shared__ float s_gam_hi[kCH];
    __shared__ float s_gam_lo[kCH];

    const int ch  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int layer_base = layer * kVulcanConstMaxGdnHeads;
#pragma unroll 1
    for (int vh = 0; vh < hv; ++vh) {
        // Warp-uniform constant-cache broadcast consumed unconditionally across all threads
        // (only the STS is predicated by tid < kCH) -> ptxas emits 1-cycle `ULDC UR*, c[0x3][UR*]`.
        const float a_log2e = USE_CONST_LDC
            ? c_vulcan_gdn_a_log2e[layer_base + vh]
            : (ssm_a_fallback[vh] * kVulcanLog2E);
        float sp = 0.0f;
        if (tid < chunk_len) {
            const float ad = alpha_plus_dt[(static_cast<size_t>(ch) * kCH + static_cast<size_t>(tid)) *
                                           static_cast<size_t>(hv) + static_cast<size_t>(vh)];
            sp = vulcan_softplus_sfu(ad);
        }
        const float g2 = sp * a_log2e;
        if (tid < kCH) {
            s_g_log2[tid] = g2;
        }
        __syncthreads();

        // Pure-FP32 compensated TwoSum inclusive prefix sum in base-2 units (zero FP64 DMUL/DADD).
        if (tid == 0) {
            float hi = 0.0f;
            float lo = 0.0f;
#pragma unroll 1
            for (int t = 0; t < kCH; ++t) {
                if (t < chunk_len) {
                    float s, e;
                    vulcan_twosum_f32(hi, s_g_log2[t], s, e);
                    hi = s;
                    lo = __fadd_rn(lo, e);
                }
                s_gam_hi[t] = hi;
                s_gam_lo[t] = lo;
            }
            if (end_decay_out != nullptr) {
                const int last = (chunk_len > 0) ? (chunk_len - 1) : 0;
                end_decay_out[static_cast<size_t>(ch) * static_cast<size_t>(hv) + static_cast<size_t>(vh)] =
                    vulcan_ex2_ftz(__fadd_rn(s_gam_hi[last], s_gam_lo[last]));
            }
        }
        __syncthreads();

        // 64x64 lower-triangular chunk decay matrix: 16 elements/thread, 1 raw MUFU.EX2 per element.
        const size_t mat_base = (static_cast<size_t>(ch) * static_cast<size_t>(hv) + static_cast<size_t>(vh)) *
                                static_cast<size_t>(kCH * kCH);
#pragma unroll 1
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            const int t = idx >> 6;
            const int i = idx & 63;
            float pv = 0.0f;
            if (t < chunk_len && i <= t) {
                const float dg_log2 = vulcan_dd_sub_f32(s_gam_hi[t], s_gam_lo[t], s_gam_hi[i], s_gam_lo[i]);
                const float g_val = (qk_gram != nullptr) ? qk_gram[mat_base + idx] : 1.0f;
                pv = vulcan_ex2_ftz(dg_log2) * g_val;
            }
            p_out[mat_base + idx] = pv;
        }

        // Optional output gate y = o * sigmoid_ex2_rcp(z) (<= 7.5e-7 exact, zero expf CALL).
        if (o_in != nullptr && z_in != nullptr && y_out != nullptr && head_dim > 0) {
            const int total_o = chunk_len * head_dim;
            const size_t o_base = (static_cast<size_t>(ch) * static_cast<size_t>(hv) + static_cast<size_t>(vh)) *
                                  static_cast<size_t>(kCH) * static_cast<size_t>(head_dim);
#pragma unroll 1
            for (int idx = tid; idx < total_o; idx += 256) {
                y_out[o_base + idx] = o_in[o_base + idx] * vulcan_sigmoid_ex2_rcp(z_in[o_base + idx]);
            }
        }
        __syncthreads();
    }
}

template <bool USE_TANH>
__global__ void __launch_bounds__(256, 4)
vulcan_swiglu_epilogue_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              int64_t n_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + static_cast<int64_t>(threadIdx.x);
    if (i >= n_elems) return;
    const float g = gate[i];
    const float u = up[i];
    if constexpr (USE_TANH) {
        out[i] = vulcan_silu_tanh_epilogue(g) * u;
    } else {
        out[i] = vulcan_silu_ex2_rcp(g) * u;
    }
}

// =================================================================================================
// Target 3 Kernels: Warp-Uniform __constant__ ULDC Batched RoPE & IQ4_NL ULDC+PRMT Verifier
// =================================================================================================

// Maps `lane = row % 32` (`r = blockIdx.x * 128 + threadIdx.x`) and loops `#pragma unroll 1`
// over warp-uniform `pair = 0..half-1`. Every active lane in a warp reads the EXACT SAME
// `pair` from `__constant__` -> 1-cycle `ULDC` broadcast, ZERO divergent `LDC[R*]`, ZERO
// device `powf`, ZERO FP64 `DMUL`/`DADD`, and < 1e-6 accuracy up to pos = 262,144 via exact
// pure-FP32 TwoProd turn-space range reduction.
__global__ void __launch_bounds__(128, 4)
vulcan_rope_batched_ldc_kernel(const float* __restrict__ x,
                               float* __restrict__ out,
                               int64_t rows, int head_dim, int n_rot,
                               const int32_t* __restrict__ pos,
                               const int32_t* __restrict__ mtab) {
    constexpr float kTwoPiF = 6.2831853071795865f;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * 128ll + static_cast<int64_t>(threadIdx.x);
    if (r >= rows) return;

    const float* xr = x + r * static_cast<int64_t>(head_dim);
    float* orow = out + r * static_cast<int64_t>(head_dim);
    const int half = n_rot >> 1;
    const int32_t base_pos = pos[r];
    const float mscale = c_vulcan_rope_mscale[0];

    if (xr != orow) {
#pragma unroll 1
        for (int d = n_rot; d < head_dim; ++d) {
            orow[d] = xr[d];
        }
    }

#pragma unroll 1
    for (int pair = 0; pair < half; ++pair) {
        // 100% WARP-UNIFORM reads from __constant__ (all 32 lanes have identical `pair` -> ULDC).
        const float t_hi = c_vulcan_rope_turns_hi[pair];
        const float t_lo = c_vulcan_rope_turns_lo[pair];
        const int32_t p_val = (mtab != nullptr)
            ? mtab[static_cast<size_t>(base_pos) * 3u + static_cast<size_t>(c_vulcan_mrope_sector[pair])]
            : base_pos;

        // Exact pure-FP32 TwoProd range reduction mod 1 turn (zero FP64 DMUL/DADD).
        const float pos_f = static_cast<float>(p_val);
        const float p_hi  = __fmul_rn(pos_f, t_hi);
        const float p_err = __fmaf_rn(pos_f, t_hi, -p_hi);
        const float frac  = __fadd_rn(__fsub_rn(p_hi, rintf(p_hi)), __fmaf_rn(pos_f, t_lo, p_err));
        const float ang   = frac * kTwoPiF;

        float s, c;
        __sincosf(ang, &s, &c);
        c *= mscale;
        s *= mscale;

        const float a = xr[pair];
        const float b = xr[pair + half];
        orow[pair]        = fmaf(a, c, -(b * s));
        orow[pair + half] = fmaf(a, s, b * c);
    }
}

__global__ void __launch_bounds__(256, 4)
vulcan_iq4nl_uldc_prmt_verify_kernel(const uint32_t* __restrict__ in_q4,
                                     uint32_t* __restrict__ out_lo,
                                     uint32_t* __restrict__ out_hi,
                                     int n_words) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_words) return;
    // Warp-uniform broadcast of the 4 packed IQ4_NL codebook words via ULDC (0 divergent LDC).
    const uint32_t kv0 = c_vulcan_iq4nl_pack[0];
    const uint32_t kv1 = c_vulcan_iq4nl_pack[1];
    const uint32_t kv2 = c_vulcan_iq4nl_pack[2];
    const uint32_t kv3 = c_vulcan_iq4nl_pack[3];
    const int2 unpacked = vulcan_iq4nl_unpack_8_ur(in_q4[idx], kv0, kv1, kv2, kv3);
    out_lo[idx] = static_cast<uint32_t>(unpacked.x);
    out_hi[idx] = static_cast<uint32_t>(unpacked.y);
#else
    (void) in_q4; (void) out_lo; (void) out_hi; (void) n_words;
#endif
}

// =================================================================================================
// Target 1 Kernels: Intra-Quadrant Triple-Pipe SASS Overlap (`LOP3+PRMT || IMMA || LDGSTS`)
//   - Design A: 4 CTAs/SM, 2-stage `sw[2]`, fine-grained 1/8-slice `LDGSTS` inside `IMMA` shadow.
//   - Design B: 3 CTAs/SM, 3-stage circular ring `sw[3]`, `cp.async.wait_group 1` + 1/8-slice `LDGSTS`.
//   - Baseline: Unpipelined reference matching `moe_decode_short_mma_agx.cu:eval_sb_m16n8k32` (0-ULP).
// =================================================================================================

template <int GTYPE>
__device__ __forceinline__ constexpr int v_sb_bytes() {
    return (GTYPE == kVulcanTypeIQ4XS) ? 136 : 144;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int v_sb_stride() {
    return (GTYPE == kVulcanTypeIQ4XS) ? 160 : 144;  // 160 B = 10x16 B covers 136 B + up to 15 B alignment offset
}

template <int GTYPE>
__device__ __forceinline__ constexpr int v_sb_segs() {
    return (GTYPE == kVulcanTypeIQ4XS) ? 10 : 9;
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool v_sb_unaligned() {
    return (GTYPE == kVulcanTypeIQ4XS);
}

__device__ __forceinline__ float v_smem_ld_fp16_b2(const uint8_t* p) noexcept {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t v_smem_ld32_b2(const uint8_t* p) noexcept {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

__device__ __forceinline__ void v_decode_q4k_sc_mn(const uint8_t* sc, int b, float& s_out, float& m_out) noexcept {
    uint32_t s, m;
    if (b < 4) {
        s = sc[b] & 63u;
        m = sc[b + 4] & 63u;
    } else {
        s = (sc[b + 4] & 0x0Fu) | ((sc[b - 4] >> 6) << 4);
        m = (sc[b + 4] >> 4) | ((sc[b] >> 6) << 4);
    }
    s_out = static_cast<float>(s);
    m_out = static_cast<float>(m);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Issue half-slab (HALF=0 -> gate rows 0..31, HALF=1 -> up rows 32..63) of 16B-aligned
// `cp.async.cg` with ZERO runtime `row_in_cta < 32` branching and full compile-time unrolling.
template <int GTYPE, int HALF>
__device__ __forceinline__ void vulcan_cpasync_w64_half(uint8_t* sw,
                                                        const uint8_t* w_half,
                                                        size_t row_bytes, int kb, int tid,
                                                        uintptr_t blob_lo, uintptr_t blob_hi) noexcept {
    constexpr int SB_B = v_sb_bytes<GTYPE>();
    constexpr int SB_S = v_sb_stride<GTYPE>();
    constexpr int kSegs = v_sb_segs<GTYPE>();
    constexpr bool kUnaligned = v_sb_unaligned<GTYPE>();

    const int sr0 = tid >> 4;   // 0..7
    const int seg = tid & 15;   // 0..kSegs-1 active
    if (seg >= kSegs) return;

    const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
    const size_t k_off = static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
    const size_t seg_off = static_cast<size_t>(seg) * 16u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int local_row = p * 8 + sr0;        // 0..31 within gate or up
        const int row_in_cta = HALF * 32 + local_row;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(w_half + static_cast<size_t>(local_row) * row_bytes) + k_off;
        const unsigned sm = static_cast<unsigned>(
            __cvta_generic_to_shared(sw + static_cast<size_t>(row_in_cta) * SB_S + seg_off));
        const uintptr_t addr = (kUnaligned ? (raw & ~uintptr_t(15)) : raw) + seg_off;
        const bool full16    = (addr >= blob_lo) && (addr + 16u <= blob_hi);
        const uintptr_t src  = full16 ? addr : safe16;
        const int z          = full16 ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
}

template <int GTYPE>
__device__ __forceinline__ void vulcan_cpasync_w64_full(uint8_t* sw,
                                                        const uint8_t* w_gate,
                                                        const uint8_t* w_up,
                                                        size_t row_bytes, int kb, int tid,
                                                        uintptr_t blob_lo, uintptr_t blob_hi) noexcept {
    vulcan_cpasync_w64_half<GTYPE, 0>(sw, w_gate, row_bytes, kb, tid, blob_lo, blob_hi);
    vulcan_cpasync_w64_half<GTYPE, 1>(sw, w_up,   row_bytes, kb, tid, blob_lo, blob_hi);
}

template <int GTYPE>
__device__ __forceinline__ void vulcan_edge_fixup_w64(uint8_t* sw,
                                                      const uint8_t* w_gate,
                                                      const uint8_t* w_up,
                                                      size_t row_bytes, int kb, int tid,
                                                      uintptr_t blob_lo, uintptr_t blob_hi) noexcept {
    constexpr int SB_B = v_sb_bytes<GTYPE>();
    constexpr int SB_S = v_sb_stride<GTYPE>();
    constexpr int kSegs = v_sb_segs<GTYPE>();
    const int sr0 = tid >> 4;
    const int seg = tid & 15;
    if (seg >= kSegs) return;
    const size_t k_off = static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
#pragma unroll 1
    for (int p = 0; p < 8; ++p) {
        const int row_in_cta = p * 8 + sr0;
        const uint8_t* base_p = (row_in_cta < 32)
            ? (w_gate + static_cast<size_t>(row_in_cta) * row_bytes)
            : (w_up + static_cast<size_t>(row_in_cta - 32) * row_bytes);
        const uintptr_t raw    = reinterpret_cast<uintptr_t>(base_p) + k_off;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr   = base16 + static_cast<size_t>(seg) * 16u;
        if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
            uintptr_t lo = (addr > raw) ? addr : raw;
            if (lo < blob_lo) lo = blob_lo;
            uintptr_t hi = (addr + 16u < raw + static_cast<size_t>(SB_B)) ? (addr + 16u)
                                                                          : (raw + static_cast<size_t>(SB_B));
            if (hi > blob_hi) hi = blob_hi;
            uint8_t* dst = sw + static_cast<size_t>(row_in_cta) * SB_S;
            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                dst[static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
            }
        }
    }
}

// Triple-Pipe Inner Sub-Block Evaluator (`b = 0..7`) — Iter-2 Zero-Branch / Max-Latency-Hide Schedule:
//   [1] Pipe 2 (LDGSTS): Half-0 (gate) fires BEFORE b=0; Half-1 (up) + commit_group fires inside IMMA(0)
//       shadow -> ZERO runtime row/slice branches AND ~180+ cycles of DRAM hide across IMMA(1..7)
//   [2] Pipe 1 (TC) || Pipe 3 (INT32 ALU + FP32 scale pre-mul): while IMMA(b) runs in TC (~24 cyc),
//       INT32 ALU unpacks k+1 nibbles (`LOP3+PRMT` via uniform `c[0x3][0x0..0xc]` / `c[0x3][0x10..0x14]`)
//       + scales AND FP32 pipe pre-multiplies `ws_cur * dx01` so FMA drain clears scoreboard with 0 stall.
//   [3] ZERO divergent `LDC[R*]`, ZERO `:: "memory"` fence clobber, 0-ULP bit-exact vs baseline.
template <int GTYPE>
__device__ __forceinline__ void vulcan_eval_sb_triple_pipe(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32,
    const __half (&s_dx)[8][kVulcanTripleBN],
    const __half (&s_xs)[8][kVulcanTripleBN],
    uint8_t* sw_prefetch, const uint8_t* w_gate, const uint8_t* w_up,
    size_t gu_row_bytes, int prefetch_kb, int nb256,
    int tid, int g, int tig, uintptr_t blob_lo, uintptr_t blob_hi,
    float (&acc)[4]) noexcept {
    const int t0 = 2 * tig;
    const bool do_pf = (prefetch_kb < nb256);

    // Start Half-0 (gate) LDGSTS immediately so DRAM latency begins hiding before b=0 IMMA.
    if (do_pf) {
        vulcan_cpasync_w64_half<GTYPE, 0>(sw_prefetch, w_gate, gu_row_bytes, prefetch_kb, tid, blob_lo, blob_hi);
    }

    if constexpr (GTYPE == kVulcanTypeIQ4XS) {
        (void) s_xs;
        const uint32_t kv0 = c_vulcan_iq4nl_pack[0];
        const uint32_t kv1 = c_vulcan_iq4nl_pack[1];
        const uint32_t kv2 = c_vulcan_iq4nl_pack[2];
        const uint32_t kv3 = c_vulcan_iq4nl_pack[3];

        const float d0_all = v_smem_ld_fp16_b2(blk0);
        const float d1_all = v_smem_ld_fp16_b2(blk1);
        const uint32_t sh0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk0 + 2));
        const uint32_t sh1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk1 + 2));
        const uint32_t sl0 = v_smem_ld32_b2(blk0 + 4);
        const uint32_t sl1 = v_smem_ld32_b2(blk1 + 4);

        // Prologue (b = 0)
        const uint32_t raw0_0 = v_smem_ld32_b2(blk0 + 8 + tig * 4);
        const uint32_t raw1_0 = v_smem_ld32_b2(blk1 + 8 + tig * 4);
        const int2 v0_0 = vulcan_iq4nl_unpack_8_ur(raw0_0, kv0, kv1, kv2, kv3);
        const int2 v1_0 = vulcan_iq4nl_unpack_8_ur(raw1_0, kv0, kv1, kv2, kv3);
        uint32_t a0_cur = static_cast<uint32_t>(v0_0.x);
        uint32_t a1_cur = static_cast<uint32_t>(v1_0.x);
        uint32_t a2_cur = static_cast<uint32_t>(v0_0.y);
        uint32_t a3_cur = static_cast<uint32_t>(v1_0.y);
        float ws0_cur = d0_all * static_cast<float>(vulcan_iq4xs_scale6(sl0, sh0, 0));
        float ws1_cur = d1_all * static_cast<float>(vulcan_iq4xs_scale6(sl1, sh1, 0));
        uint32_t b0_cur = s_xq32[(g * 16 + g) * 4 + tig];
        uint32_t b1_cur = s_xq32[(g * 16 + 8 + g) * 4 + tig];

        // Step b = 0: overlap Half-1 (up) LDGSTS + commit_group + b=1 LOP3+PRMT strictly inside IMMA(0) shadow.
        {
            int32_t d0[4];
            vulcan_mma_s8_s8_m16n8k32(d0, a0_cur, a1_cur, a2_cur, a3_cur, b0_cur, b1_cur);

            if (do_pf) {
                vulcan_cpasync_w64_half<kVulcanTypeIQ4XS, 1>(
                    sw_prefetch, w_up, gu_row_bytes, prefetch_kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            const uint32_t raw0_1 = v_smem_ld32_b2(blk0 + 8 + 16 + tig * 4);
            const uint32_t raw1_1 = v_smem_ld32_b2(blk1 + 8 + 16 + tig * 4);
            const uint32_t b0_nxt = s_xq32[(g * 16 + (1 ^ g)) * 4 + tig];
            const uint32_t b1_nxt = s_xq32[(g * 16 + 8 + (1 ^ g)) * 4 + tig];
            const int2 v0_1 = vulcan_iq4nl_unpack_8_ur(raw0_1, kv0, kv1, kv2, kv3);
            const int2 v1_1 = vulcan_iq4nl_unpack_8_ur(raw1_1, kv0, kv1, kv2, kv3);
            uint32_t a0_nxt = static_cast<uint32_t>(v0_1.x), a1_nxt = static_cast<uint32_t>(v1_1.x);
            uint32_t a2_nxt = static_cast<uint32_t>(v0_1.y), a3_nxt = static_cast<uint32_t>(v1_1.y);
            const float ws0_nxt = d0_all * static_cast<float>(vulcan_iq4xs_scale6(sl0, sh0, 1));
            const float ws1_nxt = d1_all * static_cast<float>(vulcan_iq4xs_scale6(sl1, sh1, 1));
            const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[0][t0]));
            const float s0x = ws0_cur * dx0.x, s0y = ws0_cur * dx0.y;
            const float s1x = ws1_cur * dx0.x, s1y = ws1_cur * dx0.y;
            vulcan_pipe_fence_u32x4(a0_nxt, a1_nxt, a2_nxt, a3_nxt);

            acc[0] = fmaf(s0x, static_cast<float>(d0[0]), acc[0]);
            acc[1] = fmaf(s0y, static_cast<float>(d0[1]), acc[1]);
            acc[2] = fmaf(s1x, static_cast<float>(d0[2]), acc[2]);
            acc[3] = fmaf(s1y, static_cast<float>(d0[3]), acc[3]);

            a0_cur = a0_nxt; a1_cur = a1_nxt; a2_cur = a2_nxt; a3_cur = a3_nxt;
            b0_cur = b0_nxt; b1_cur = b1_nxt;
            ws0_cur = ws0_nxt; ws1_cur = ws1_nxt;
        }

        // Mainloop b = 1..6: pure zero-branch TC || INT32 ALU (LOP3+PRMT) || background LDGSTS overlap.
#pragma unroll 1
        for (int b = 1; b < 7; ++b) {
            int32_t d_cur[4];
            vulcan_mma_s8_s8_m16n8k32(d_cur, a0_cur, a1_cur, a2_cur, a3_cur, b0_cur, b1_cur);

            const int bn = b + 1;
            const uint32_t raw0_n = v_smem_ld32_b2(blk0 + 8 + 16 * bn + tig * 4);
            const uint32_t raw1_n = v_smem_ld32_b2(blk1 + 8 + 16 * bn + tig * 4);
            const int bsn = bn ^ g;
            const uint32_t b0_nxt = s_xq32[(g * 16 + bsn) * 4 + tig];
            const uint32_t b1_nxt = s_xq32[(g * 16 + 8 + bsn) * 4 + tig];

            const int2 v0_n = vulcan_iq4nl_unpack_8_ur(raw0_n, kv0, kv1, kv2, kv3);
            const int2 v1_n = vulcan_iq4nl_unpack_8_ur(raw1_n, kv0, kv1, kv2, kv3);
            uint32_t a0_nxt = static_cast<uint32_t>(v0_n.x), a1_nxt = static_cast<uint32_t>(v1_n.x);
            uint32_t a2_nxt = static_cast<uint32_t>(v0_n.y), a3_nxt = static_cast<uint32_t>(v1_n.y);
            const float ws0_nxt = d0_all * static_cast<float>(vulcan_iq4xs_scale6(sl0, sh0, bn));
            const float ws1_nxt = d1_all * static_cast<float>(vulcan_iq4xs_scale6(sl1, sh1, bn));
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            const float s0x = ws0_cur * dx01.x, s0y = ws0_cur * dx01.y;
            const float s1x = ws1_cur * dx01.x, s1y = ws1_cur * dx01.y;
            vulcan_pipe_fence_u32x4(a0_nxt, a1_nxt, a2_nxt, a3_nxt);

            acc[0] = fmaf(s0x, static_cast<float>(d_cur[0]), acc[0]);
            acc[1] = fmaf(s0y, static_cast<float>(d_cur[1]), acc[1]);
            acc[2] = fmaf(s1x, static_cast<float>(d_cur[2]), acc[2]);
            acc[3] = fmaf(s1y, static_cast<float>(d_cur[3]), acc[3]);

            a0_cur = a0_nxt; a1_cur = a1_nxt; a2_cur = a2_nxt; a3_cur = a3_nxt;
            b0_cur = b0_nxt; b1_cur = b1_nxt;
            ws0_cur = ws0_nxt; ws1_cur = ws1_nxt;
        }

        // Epilogue (b = 7)
        int32_t d_last[4];
        vulcan_mma_s8_s8_m16n8k32(d_last, a0_cur, a1_cur, a2_cur, a3_cur, b0_cur, b1_cur);
        const float2 dx7 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[7][t0]));
        const float s0x = ws0_cur * dx7.x, s0y = ws0_cur * dx7.y;
        const float s1x = ws1_cur * dx7.x, s1y = ws1_cur * dx7.y;
        acc[0] = fmaf(s0x, static_cast<float>(d_last[0]), acc[0]);
        acc[1] = fmaf(s0y, static_cast<float>(d_last[1]), acc[1]);
        acc[2] = fmaf(s1x, static_cast<float>(d_last[2]), acc[2]);
        acc[3] = fmaf(s1y, static_cast<float>(d_last[3]), acc[3]);
    } else {
        // Q4_K (144 B): branchless compile-time split (j=0 peeled w/ Half-1 LDGSTS, j=1 low-scale,
        // j=2..3 high-scale) -> ZERO runtime `j==0` or `b<4` branches, ZERO hoisted `SEL`s,
        // compact register footprint (<= 80 regs), and fused `c[0x3][0x10/0x14]` (`DIV_LDC = 0`).
        const __half2 dm0 = *reinterpret_cast<const __half2*>(blk0);
        const __half2 dm1 = *reinterpret_cast<const __half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const float d0_hi = d0_all * 0.0625f;
        const float d1_hi = d1_all * 0.0625f;
        const uint8_t* sc0 = blk0 + 4;
        const uint8_t* sc1 = blk1 + 4;
        const uint8_t* qs0 = blk0 + 16;
        const uint8_t* qs1 = blk1 + 16;

        auto sc_lo4 = [](const uint8_t* sc, int b, float& s_o, float& m_o) {
            s_o = static_cast<float>(sc[b] & 63u);
            m_o = static_cast<float>(sc[b + 4] & 63u);
        };
        auto sc_hi4 = [](const uint8_t* sc, int b, float& s_o, float& m_o) {
            const uint32_t s8 = sc[b + 4];
            s_o = static_cast<float>(vulcan_lop3_or_and(s8 & 0x0Fu, static_cast<uint32_t>(sc[b - 4]) >> 2, 0x30u));
            m_o = static_cast<float>(vulcan_lop3_or_and(s8 >> 4,    static_cast<uint32_t>(sc[b])     >> 2, 0x30u));
        };

        const uint32_t m_lo = c_vulcan_q4k_nib_masks[0];
        const uint32_t m_hi = c_vulcan_q4k_nib_masks[1];

        // Prologue (j = 0, b = 0)
        uint32_t r0_lo = *reinterpret_cast<const uint32_t*>(qs0 + tig * 4);
        uint32_t r0_hi = *reinterpret_cast<const uint32_t*>(qs0 + 16 + tig * 4);
        uint32_t r1_lo = *reinterpret_cast<const uint32_t*>(qs1 + tig * 4);
        uint32_t r1_hi = *reinterpret_cast<const uint32_t*>(qs1 + 16 + tig * 4);
        uint32_t a0_cur = vulcan_lop3_and(r0_lo, m_lo);
        uint32_t a2_cur = vulcan_lop3_and(r0_hi, m_lo);
        uint32_t a1_cur = vulcan_lop3_and(r1_lo, m_lo);
        uint32_t a3_cur = vulcan_lop3_and(r1_hi, m_lo);
        float s0_c, mn0_c, s1_c, mn1_c;
        sc_lo4(sc0, 0, s0_c, mn0_c);
        sc_lo4(sc1, 0, s1_c, mn1_c);
        float ds0_cur = d0_all * s0_c, ms0_cur = m0_all * mn0_c;
        float ds1_cur = d1_all * s1_c, ms1_cur = m1_all * mn1_c;
        uint32_t b0_cur = s_xq32[(g * 16 + g) * 4 + tig];
        uint32_t b1_cur = s_xq32[(g * 16 + 8 + g) * 4 + tig];

        auto step_j = [&](int j, bool fire_pf, bool cur_hi4, bool next_hi4, bool has_next) {
            const int b_lo = 2 * j;
            const int b_hi = b_lo + 1;

            // Half 0 (even sub-block b_lo): IMMA || Half-1 LDGSTS(j==0 only) || unpack hi=1
            int32_t d_ev[4];
            vulcan_mma_u8_s8_m16n8k32(d_ev, a0_cur, a1_cur, a2_cur, a3_cur, b0_cur, b1_cur);

            if (fire_pf && do_pf) {
                vulcan_cpasync_w64_half<kVulcanTypeQ4K, 1>(
                    sw_prefetch, w_up, gu_row_bytes, prefetch_kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            uint32_t a0_hi = vulcan_lop3_and(r0_lo, m_hi);
            uint32_t a2_hi = vulcan_lop3_and(r0_hi, m_hi);
            uint32_t a1_hi = vulcan_lop3_and(r1_lo, m_hi);
            uint32_t a3_hi = vulcan_lop3_and(r1_hi, m_hi);
            const int bs_hi = b_hi ^ g;
            const uint32_t b0_hi = s_xq32[(g * 16 + bs_hi) * 4 + tig];
            const uint32_t b1_hi = s_xq32[(g * 16 + 8 + bs_hi) * 4 + tig];
            float s0_h, mn0_h, s1_h, mn1_h;
            if (cur_hi4) { sc_hi4(sc0, b_hi, s0_h, mn0_h); sc_hi4(sc1, b_hi, s1_h, mn1_h); }
            else         { sc_lo4(sc0, b_hi, s0_h, mn0_h); sc_lo4(sc1, b_hi, s1_h, mn1_h); }
            const float ds0_hi = d0_hi * s0_h, ms0_hi = m0_all * mn0_h;
            const float ds1_hi = d1_hi * s1_h, ms1_hi = m1_all * mn1_h;
            const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b_lo][t0]));
            const float2 xs0 = __half22float2(*reinterpret_cast<const __half2*>(&s_xs[b_lo][t0]));
            const float k0x = ds0_cur * dx0.x, k0y = ds0_cur * dx0.y;
            const float k1x = ds1_cur * dx0.x, k1y = ds1_cur * dx0.y;
            const float n0x = -(ms0_cur * xs0.x), n0y = -(ms0_cur * xs0.y);
            const float n1x = -(ms1_cur * xs0.x), n1y = -(ms1_cur * xs0.y);
            vulcan_pipe_fence_u32x4(a0_hi, a1_hi, a2_hi, a3_hi);

            acc[0] += fmaf(k0x, static_cast<float>(d_ev[0]), n0x);
            acc[1] += fmaf(k0y, static_cast<float>(d_ev[1]), n0y);
            acc[2] += fmaf(k1x, static_cast<float>(d_ev[2]), n1x);
            acc[3] += fmaf(k1y, static_cast<float>(d_ev[3]), n1y);

            // Half 1 (odd sub-block b_hi): IMMA || prefetch+unpack next j+1 hi=0
            int32_t d_od[4];
            vulcan_mma_u8_s8_m16n8k32(d_od, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);

            if (has_next) {
                const int jn = j + 1;
                const int bn = 2 * jn;
                r0_lo = *reinterpret_cast<const uint32_t*>(qs0 + 32 * jn + tig * 4);
                r0_hi = *reinterpret_cast<const uint32_t*>(qs0 + 32 * jn + 16 + tig * 4);
                r1_lo = *reinterpret_cast<const uint32_t*>(qs1 + 32 * jn + tig * 4);
                r1_hi = *reinterpret_cast<const uint32_t*>(qs1 + 32 * jn + 16 + tig * 4);
                a0_cur = vulcan_lop3_and(r0_lo, m_lo);
                a2_cur = vulcan_lop3_and(r0_hi, m_lo);
                a1_cur = vulcan_lop3_and(r1_lo, m_lo);
                a3_cur = vulcan_lop3_and(r1_hi, m_lo);
                const int bs_n = bn ^ g;
                b0_cur = s_xq32[(g * 16 + bs_n) * 4 + tig];
                b1_cur = s_xq32[(g * 16 + 8 + bs_n) * 4 + tig];
                if (next_hi4) { sc_hi4(sc0, bn, s0_c, mn0_c); sc_hi4(sc1, bn, s1_c, mn1_c); }
                else          { sc_lo4(sc0, bn, s0_c, mn0_c); sc_lo4(sc1, bn, s1_c, mn1_c); }
                ds0_cur = d0_all * s0_c; ms0_cur = m0_all * mn0_c;
                ds1_cur = d1_all * s1_c; ms1_cur = m1_all * mn1_c;
                vulcan_pipe_fence_u32x4(a0_cur, a1_cur, a2_cur, a3_cur);
            }
            const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b_hi][t0]));
            const float2 xs1 = __half22float2(*reinterpret_cast<const __half2*>(&s_xs[b_hi][t0]));
            const float q0x = ds0_hi * dx1.x, q0y = ds0_hi * dx1.y;
            const float q1x = ds1_hi * dx1.x, q1y = ds1_hi * dx1.y;
            const float m0x = -(ms0_hi * xs1.x), m0y = -(ms0_hi * xs1.y);
            const float m1x = -(ms1_hi * xs1.x), m1y = -(ms1_hi * xs1.y);

            acc[0] += fmaf(q0x, static_cast<float>(d_od[0]), m0x);
            acc[1] += fmaf(q0y, static_cast<float>(d_od[1]), m0y);
            acc[2] += fmaf(q1x, static_cast<float>(d_od[2]), m1x);
            acc[3] += fmaf(q1y, static_cast<float>(d_od[3]), m1y);
        };

        // Peeled j=0 (fires Half-1 LDGSTS inside IMMA(0) shadow) -> j=1 (lo4) -> j=2..3 (hi4)
        step_j(0, true,  false, false, true);
        step_j(1, false, false, true,  true);
#pragma unroll 1
        for (int j = 2; j < 4; ++j) {
            step_j(j, false, true, true, (j == 2));
        }
    }
}

// Reference unpipelined evaluator matching `moe_decode_short_mma_agx.cu:eval_sb_m16n8k32` verbatim
// for exact 0-ULP GPU-vs-GPU verification and apples-to-apples ncu pipe-overlap comparison.
template <int GTYPE>
__device__ __forceinline__ void vulcan_eval_sb_baseline(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32,
    const __half (&s_dx)[8][kVulcanTripleBN],
    const __half (&s_xs)[8][kVulcanTripleBN],
    int g, int tig, float (&acc)[4]) noexcept {
    const int t0 = 2 * tig;
    if constexpr (GTYPE == kVulcanTypeIQ4XS) {
        (void) s_xs;
        constexpr uint32_t kKv0 = 0xBFAD9881u;
        constexpr uint32_t kKv1 = 0xF6EADDCFu;
        constexpr uint32_t kKv2 = 0x26190D01u;
        constexpr uint32_t kKv3 = 0x71594535u;
        const float d0_all = v_smem_ld_fp16_b2(blk0);
        const float d1_all = v_smem_ld_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
            const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
            const uint32_t raw0 = v_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
            const uint32_t raw1 = v_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
            const int2 v0 = vulcan_iq4nl_unpack_8_ur(raw0, kKv0, kKv1, kKv2, kKv3);
            const int2 v1 = vulcan_iq4nl_unpack_8_ur(raw1, kKv0, kKv1, kKv2, kKv3);
            const int bs = b ^ g;
            const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
            const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
            int32_t d[4];
            vulcan_mma_s8_s8_m16n8k32(d, static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                                      static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y), b0, b1);
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            const float w0_s = d0_all * static_cast<float>(ls0);
            const float w1_s = d1_all * static_cast<float>(ls1);
            acc[0] = fmaf(w0_s * dx01.x, static_cast<float>(d[0]), acc[0]);
            acc[1] = fmaf(w0_s * dx01.y, static_cast<float>(d[1]), acc[1]);
            acc[2] = fmaf(w1_s * dx01.x, static_cast<float>(d[2]), acc[2]);
            acc[3] = fmaf(w1_s * dx01.y, static_cast<float>(d[3]), acc[3]);
        }
    } else {
        const __half2 dm0 = *reinterpret_cast<const __half2*>(blk0);
        const __half2 dm1 = *reinterpret_cast<const __half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const float d0_hi = d0_all * 0.0625f;
        const float d1_hi = d1_all * 0.0625f;
        const uint8_t* sc0 = blk0 + 4;
        const uint8_t* sc1 = blk1 + 4;
        const uint8_t* qs0 = blk0 + 16;
        const uint8_t* qs1 = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t r0_lo = *reinterpret_cast<const uint32_t*>(qs0 + 32 * j + tig * 4);
            const uint32_t r0_hi = *reinterpret_cast<const uint32_t*>(qs0 + 32 * j + 16 + tig * 4);
            const uint32_t r1_lo = *reinterpret_cast<const uint32_t*>(qs1 + 32 * j + tig * 4);
            const uint32_t r1_hi = *reinterpret_cast<const uint32_t*>(qs1 + 32 * j + 16 + tig * 4);
#pragma unroll 1
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                v_decode_q4k_sc_mn(sc0, b, s0, mn0);
                v_decode_q4k_sc_mn(sc1, b, s1, mn1);
                const uint32_t nib_mask = (hi == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                const uint32_t a0 = r0_lo & nib_mask;
                const uint32_t a2 = r0_hi & nib_mask;
                const uint32_t a1 = r1_lo & nib_mask;
                const uint32_t a3 = r1_hi & nib_mask;
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4];
                vulcan_mma_u8_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                const float2 xs01 = __half22float2(*reinterpret_cast<const __half2*>(&s_xs[b][t0]));
                const float ds0 = (hi == 0 ? d0_all : d0_hi) * s0, ms0 = m0_all * mn0;
                const float ds1 = (hi == 0 ? d1_all : d1_hi) * s1, ms1 = m1_all * mn1;
                acc[0] += fmaf(ds0 * dx01.x, static_cast<float>(d[0]), -(ms0 * xs01.x));
                acc[1] += fmaf(ds0 * dx01.y, static_cast<float>(d[1]), -(ms0 * xs01.y));
                acc[2] += fmaf(ds1 * dx01.x, static_cast<float>(d[2]), -(ms1 * xs01.x));
                acc[3] += fmaf(ds1 * dx01.y, static_cast<float>(d[3]), -(ms1 * xs01.y));
            }
        }
    }
}

__device__ __forceinline__ void vulcan_stage_q81_act(
    int tid, int kb, int nb_x,
    const VulcanQ81Block* __restrict__ X,
    const int32_t (&s_tok)[kVulcanTripleBN],
    uint4 (&s_xq4)[kVulcanTripleBN * 16],
    __half (&s_dx)[8][kVulcanTripleBN],
    __half (&s_xs)[8][kVulcanTripleBN],
    bool need_xs) noexcept {
    if (tid < 64) {
        const int tk = tid >> 3;  // 0..7
        const int b8 = tid & 7;   // 0..7
        const int bs = b8 ^ (tk & 7);
        const int tok = s_tok[tk];
        if (tok >= 0) {
            const VulcanQ81Block* xb = X + static_cast<size_t>(tok) * static_cast<size_t>(nb_x) + kb * 8 + b8;
            s_dx[b8][tk] = __ushort_as_half(xb->d_bits);
            if (need_xs) s_xs[b8][tk] = __ushort_as_half(xb->s_bits);
            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
            s_xq4[tk * 16 + bs]     = make_uint4(sq[0], sq[1], sq[2], sq[3]);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
        } else {
            s_dx[b8][tk] = __ushort_as_half(0u);
            if (need_xs) s_xs[b8][tk] = __ushort_as_half(0u);
            s_xq4[tk * 16 + bs]     = make_uint4(0u, 0u, 0u, 0u);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Unified Gate+Up kernel parameterized by (TG, STAGES, PIPELINED):
//   - STAGES=2, PIPELINED=false -> Baseline (4 CTAs/SM, unpipelined burst cp.async + immediate FMA)
//   - STAGES=2, PIPELINED=true  -> Design A (4 CTAs/SM, 2-stage sw[2], 1/8-slice LDGSTS inside IMMA)
//   - STAGES=3, PIPELINED=true  -> Design B (3 CTAs/SM, 3-stage ring sw[3], wait_group 1 + 1/8-slice LDGSTS)
template <int TG, int STAGES, bool PIPELINED>
__global__ void __launch_bounds__(128, (STAGES == 3) ? 3 : 4)
vulcan_triple_pipe_gu_kernel(const uint8_t* __restrict__ w_blob,
                             size_t blob_bytes, size_t gu_row_bytes, size_t up_off,
                             const VulcanQ81Block* __restrict__ X,
                             const int32_t* __restrict__ ent_tok,
                             int r_cnt, int n_embd, int n_ff,
                             float* __restrict__ out_gate,
                             float* __restrict__ out_up) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = v_sb_bytes<TG>();
    constexpr int SB_S = v_sb_stride<TG>();
    constexpr bool kUnaligned = v_sb_unaligned<TG>();
    constexpr bool kNeedXs = (TG == kVulcanTypeQ4K);

    __shared__ alignas(16) uint8_t s_sw[STAGES][64 * SB_S];
    __shared__ alignas(16) uint4   s_xq4[kVulcanTripleBN * 16];
    __shared__ alignas(16) __half  s_dx[8][kVulcanTripleBN];
    __shared__ alignas(16) __half  s_xs[8][kVulcanTripleBN];
    __shared__ int32_t             s_tok[kVulcanTripleBN];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int m0 = static_cast<int>(blockIdx.x) * 32;
    if (m0 >= n_ff) return;

    if (tid < kVulcanTripleBN) {
        s_tok[tid] = (tid < r_cnt) ? ent_tok[tid] : -1;
    }
    __syncthreads();

    const int nb256 = n_embd >> 8;
    const int nb_x  = n_embd >> 5;
    const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(w_blob);
    const uintptr_t blob_hi = blob_lo + blob_bytes;
    const uint8_t* const w_gate = w_blob + static_cast<size_t>(m0) * gu_row_bytes;
    const uint8_t* const w_up   = w_blob + up_off + static_cast<size_t>(m0) * gu_row_bytes;

    const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
    const int my_r0 = (warp & 1) * 16 + g;
    const int my_r1 = my_r0 + 8;
    const int off0_base = kUnaligned ? static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * gu_row_bytes) & 15u) : 0;
    const int off1_base = kUnaligned ? static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * gu_row_bytes) & 15u) : 0;
    constexpr size_t kEdgePad = static_cast<size_t>(SB_S - SB_B + 16);
    const bool tile_has_edge = kUnaligned &&
        ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
         (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
         (reinterpret_cast<uintptr_t>(w_gate) + static_cast<size_t>(32) * gu_row_bytes + kEdgePad > blob_hi) ||
         (reinterpret_cast<uintptr_t>(w_up) + static_cast<size_t>(32) * gu_row_bytes + kEdgePad > blob_hi));

    // Prologue: pre-fill initial cp.async ring stages.
    vulcan_cpasync_w64_full<TG>(s_sw[0], w_gate, w_up, gu_row_bytes, 0, tid, blob_lo, blob_hi);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr (STAGES == 3) {
        if (1 < nb256) {
            vulcan_cpasync_w64_full<TG>(s_sw[1], w_gate, w_up, gu_row_bytes, 1, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }

    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int cur_slot = 0;
#pragma unroll 1
    for (int kb = 0; kb < nb256; ++kb) {
        vulcan_stage_q81_act(tid, kb, nb_x, X, s_tok, s_xq4, s_dx, s_xs, kNeedXs);

        if constexpr (STAGES == 3) {
            if (kb + 1 < nb256) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }

        if constexpr (kUnaligned) {
            if (__builtin_expect(tile_has_edge && (kb == 0 || kb == nb256 - 1), 0)) {
                vulcan_edge_fixup_w64<TG>(s_sw[cur_slot], w_gate, w_up, gu_row_bytes, kb, tid, blob_lo, blob_hi);
            }
        }
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
        const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
        const uint8_t* blk0 = s_sw[cur_slot] + static_cast<size_t>(wr0) * SB_S + o0;
        const uint8_t* blk1 = s_sw[cur_slot] + static_cast<size_t>(wr1) * SB_S + o1;

        if constexpr (!PIPELINED) {
            if (kb + 1 < nb256) {
                vulcan_cpasync_w64_full<TG>(s_sw[cur_slot ^ 1], w_gate, w_up, gu_row_bytes, kb + 1, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            vulcan_eval_sb_baseline<TG>(blk0, blk1, s_xq32, s_dx, s_xs, g, tig, acc);
        } else {
            const int pf_kb   = kb + (STAGES - 1);
            const int pf_slot = (STAGES == 3) ? ((cur_slot == 0) ? 2 : (cur_slot - 1)) : (cur_slot ^ 1);
            vulcan_eval_sb_triple_pipe<TG>(
                blk0, blk1, s_xq32, s_dx, s_xs,
                s_sw[pf_slot], w_gate, w_up, gu_row_bytes, pf_kb, nb256,
                tid, g, tig, blob_lo, blob_hi, acc);
        }
        __syncthreads();
        if constexpr (STAGES == 3) {
            cur_slot = (cur_slot == 2) ? 0 : (cur_slot + 1);
        } else {
            cur_slot ^= 1;
        }
    }

    const bool is_up = (warp >= 2);
    const int row0 = m0 + (warp & 1) * 16 + g;
    const int row1 = row0 + 8;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    float* const dst = is_up ? out_up : out_gate;
    if (t0 < r_cnt) {
        if (row0 < n_ff) dst[static_cast<size_t>(t0) * static_cast<size_t>(n_ff) + row0] = acc[0];
        if (row1 < n_ff) dst[static_cast<size_t>(t0) * static_cast<size_t>(n_ff) + row1] = acc[2];
    }
    if (t1 < r_cnt) {
        if (row0 < n_ff) dst[static_cast<size_t>(t1) * static_cast<size_t>(n_ff) + row0] = acc[1];
        if (row1 < n_ff) dst[static_cast<size_t>(t1) * static_cast<size_t>(n_ff) + row1] = acc[3];
    }
#else
    (void) w_blob; (void) blob_bytes; (void) gu_row_bytes; (void) up_off;
    (void) X; (void) ent_tok; (void) r_cnt; (void) n_embd; (void) n_ff;
    (void) out_gate; (void) out_up;
#endif
}

// =================================================================================================
// Target 4 Kernels: Cold-L2 ABBA Benchmark (Murmur3 fill, >2x L2 scrub, hot+flood checksum)
// =================================================================================================

__device__ __forceinline__ uint32_t v_murmur_fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__global__ void __launch_bounds__(256, 4)
vulcan_l2_murmur_fill_kernel(uint32_t* __restrict__ buf, size_t n_u32, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         i < n_u32; i += stride) {
        buf[i] = v_murmur_fmix32(static_cast<uint32_t>(i) ^ seed);
    }
}

__global__ void __launch_bounds__(256, 4)
vulcan_l2_scrub_kernel(uint32_t* __restrict__ scrub_buf, size_t n_u32, uint64_t* __restrict__ sink) {
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    uint64_t acc = 0ull;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         i < n_u32; i += stride) {
        const uint32_t v = scrub_buf[i] + 1u;
        scrub_buf[i] = v;
        acc += static_cast<uint64_t>(v);
    }
    if (sink != nullptr && threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(sink), static_cast<unsigned long long>(acc));
    }
}

// Vectorized 128-bit streaming read of a single buffer accumulating a non-cancelling weighted
// uint64_t atomicAdd checksum (NO XOR cancellation).
__global__ void __launch_bounds__(256, 4)
vulcan_l2_read_vec4_kernel(const uint4* __restrict__ buf, size_t n_u4,
                           uint32_t pass_salt, uint64_t* __restrict__ checksum_out) {
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    uint64_t local = 0ull;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         i < n_u4; i += stride) {
        const uint4 v = buf[i];
        const uint64_t w = static_cast<uint64_t>((static_cast<uint32_t>(i) + pass_salt) | 1u);
        local += (static_cast<uint64_t>(v.x) + static_cast<uint64_t>(v.y) +
                  static_cast<uint64_t>(v.z) + static_cast<uint64_t>(v.w)) * w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xFFFFFFFFu, local, off);
    }
    if ((threadIdx.x & 31) == 0 && checksum_out != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(checksum_out), static_cast<unsigned long long>(local));
    }
}

}  // namespace

// =================================================================================================
// Host Dispatch Implementations
// =================================================================================================
namespace cuda {

bool vulcan_const_upload_rope_agx(int device, const VulcanRopeConstConfig& cfg, void* stream) noexcept {
    if (device < 0 || device >= kVulcanConstMaxDevices) return false;
    if (cfg.n_rot <= 0 || (cfg.n_rot & 1) != 0 || cfg.n_rot > 2 * kVulcanConstMaxRopePairs) return false;

    auto& tr = const_tracker();
    const uint64_t sig = rope_cfg_signature(cfg);
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        if (tr.rope_ready[device].load(std::memory_order_acquire) && tr.rope_sig[device] == sig) {
            return true;
        }
        if (stream_capturing_check(stream)) {
            return false;  // STRICT: never call cudaMemcpyToSymbol inside CUDA Graph capture.
        }

        const strata::core::OnDevice on(device);
        float inv_hi[kVulcanConstMaxRopePairs];
        float inv_lo[kVulcanConstMaxRopePairs];
        float yarn_ramp[kVulcanConstMaxRopePairs];
        int32_t sector[kVulcanConstMaxRopePairs];
        vulcan_compute_rope_const_tables(cfg, inv_hi, inv_lo, yarn_ramp, sector);

        // Compute compensated turn-space multipliers: eff / (2*pi) in host FP64 -> split (hi, lo) FP32.
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        float turns_hi[kVulcanConstMaxRopePairs] = {};
        float turns_lo[kVulcanConstMaxRopePairs] = {};
        const int half = cfg.n_rot >> 1;
        const double span = (cfg.corr_high > cfg.corr_low) ? (cfg.corr_high - cfg.corr_low) : 1.0e-3;
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(cfg.freq_base, -2.0 * static_cast<double>(i) / static_cast<double>(cfg.n_rot));
            double ramp = 0.0;
            if (cfg.ext_factor != 0.0) {
                double y = (static_cast<double>(i) - cfg.corr_low) / span;
                if (y < 0.0) y = 0.0;
                if (y > 1.0) y = 1.0;
                ramp = (1.0 - y) * cfg.ext_factor;
            }
            const double eff = (cfg.ext_factor != 0.0)
                ? (inv * (cfg.freq_scale * (1.0 - ramp) + ramp))
                : (inv * cfg.freq_scale);
            const double turns = eff * kInvTwoPi;
            const float th = static_cast<float>(turns);
            const float tl = static_cast<float>(turns - static_cast<double>(th));
            turns_hi[i] = th;
            turns_lo[i] = tl;
        }
        const float ms = static_cast<float>(cfg.mscale);

        cudaError_t e = cudaMemcpyToSymbol(c_vulcan_rope_turns_hi, turns_hi, sizeof(turns_hi));
        if (e == cudaSuccess) e = cudaMemcpyToSymbol(c_vulcan_rope_turns_lo, turns_lo, sizeof(turns_lo));
        if (e == cudaSuccess) e = cudaMemcpyToSymbol(c_vulcan_mrope_sector, sector, sizeof(sector));
        if (e == cudaSuccess) e = cudaMemcpyToSymbol(c_vulcan_rope_mscale, &ms, sizeof(ms));
        // Fence legacy stream 0 so <=64 KiB H2D symbol uploads are visible to cudaStreamNonBlocking callers.
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        tr.rope_sig[device] = sig;
        tr.rope_ready[device].store(true, std::memory_order_release);
        return true;
    }
}

bool vulcan_const_upload_gdn_layer_agx(int device, int layer, const float* ssm_a_host,
                                       const float* dt_bias_host, int hv, void* stream) noexcept {
    if (device < 0 || device >= kVulcanConstMaxDevices) return false;
    if (layer < 0 || layer >= kVulcanConstMaxGdnLayers) return false;
    if (ssm_a_host == nullptr || hv <= 0 || hv > kVulcanConstMaxGdnHeads) return false;

    float a_log2e[kVulcanConstMaxGdnHeads] = {};
    float dt_b[kVulcanConstMaxGdnHeads] = {};
    for (int h = 0; h < hv; ++h) {
        a_log2e[h] = ssm_a_host[h] * kVulcanLog2E;
        dt_b[h] = (dt_bias_host != nullptr) ? dt_bias_host[h] : 0.0f;
    }
    uint64_t sig = fnv1a_bytes(a_log2e, sizeof(a_log2e));
    sig = fnv1a_bytes(dt_b, sizeof(dt_b), sig);

    auto& tr = const_tracker();
    std::lock_guard<std::mutex> lk(tr.mu);
    if (tr.gdn_ready[device][layer].load(std::memory_order_acquire) && tr.gdn_sig[device][layer] == sig) {
        return true;
    }
    if (stream_capturing_check(stream)) {
        return false;  // STRICT: never call cudaMemcpyToSymbol inside CUDA Graph capture.
    }

    const strata::core::OnDevice on(device);
    const size_t off_bytes = static_cast<size_t>(layer) * static_cast<size_t>(kVulcanConstMaxGdnHeads) * sizeof(float);
    cudaError_t e = cudaMemcpyToSymbol(c_vulcan_gdn_a_log2e, a_log2e, sizeof(a_log2e), off_bytes);
    if (e == cudaSuccess) {
        e = cudaMemcpyToSymbol(c_vulcan_gdn_dt_bias, dt_b, sizeof(dt_b), off_bytes);
    }
    // Fence legacy stream 0 so <=64 KiB H2D symbol uploads are visible to cudaStreamNonBlocking callers.
    if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    tr.gdn_sig[device][layer] = sig;
    tr.gdn_ready[device][layer].store(true, std::memory_order_release);
    return true;
}

bool vulcan_const_rope_ready_agx(int device) noexcept {
    if (device < 0 || device >= kVulcanConstMaxDevices) return false;
    return const_tracker().rope_ready[device].load(std::memory_order_acquire);
}

bool vulcan_const_gdn_layer_ready_agx(int device, int layer) noexcept {
    if (device < 0 || device >= kVulcanConstMaxDevices || layer < 0 || layer >= kVulcanConstMaxGdnLayers) return false;
    return const_tracker().gdn_ready[device][layer].load(std::memory_order_acquire);
}

void vulcan_const_reset_state_for_tests_agx() noexcept {
    auto& tr = const_tracker();
    std::lock_guard<std::mutex> lk(tr.mu);
    for (int d = 0; d < kVulcanConstMaxDevices; ++d) {
        tr.rope_sig[d] = 0ull;
        tr.rope_ready[d].store(false, std::memory_order_release);
        for (int l = 0; l < kVulcanConstMaxGdnLayers; ++l) {
            tr.gdn_sig[d][l] = 0ull;
            tr.gdn_ready[d][l].store(false, std::memory_order_release);
        }
    }
}

bool vulcan_rope_batched_ldc_agx(const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                                 const int32_t* pos_dev, const int32_t* mtab_dev,
                                 const VulcanRopeConstConfig& cfg, void* stream) noexcept {
    if (x == nullptr || out == nullptr || pos_dev == nullptr || rows <= 0 || head_dim <= 0) return false;
    if (n_rot <= 0 || (n_rot & 1) != 0 || n_rot > head_dim || n_rot > 2 * kVulcanConstMaxRopePairs) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kVulcanConstMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }
    if (!vulcan_const_upload_rope_agx(dev, cfg, stream)) {
        return false;  // Fails closed cleanly if uninitialized during CUDA Graph capture.
    }

    const unsigned grid = static_cast<unsigned>((rows + 127ll) / 128ll);
    vulcan_rope_batched_ldc_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        x, out, rows, head_dim, n_rot, pos_dev, mtab_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return false;
    return true;
}

bool try_vulcan_rope_apply_agx(const float* x, float* out, int rows, int head_dim, int n_rot,
                               double freq_base, double freq_scale, double ext_factor,
                               double corr_low, double corr_high, double mscale,
                               const int32_t* pos_dev, const int32_t* mtab_dev,
                               void* stream) noexcept {
    if (!env().vulcan_const_ldc_lut || rows < 16) return false;
    VulcanRopeConstConfig cfg{};
    cfg.n_rot      = n_rot;
    cfg.freq_base  = freq_base;
    cfg.freq_scale = freq_scale;
    cfg.ext_factor = ext_factor;
    cfg.corr_low   = corr_low;
    cfg.corr_high  = corr_high;
    cfg.mscale     = mscale;
    return vulcan_rope_batched_ldc_agx(x, out, static_cast<int64_t>(rows), head_dim, n_rot,
                                       pos_dev, mtab_dev, cfg, stream);
}

bool vulcan_iq4nl_uldc_prmt_verify_agx(const uint32_t* in_q4, uint32_t* out_lo, uint32_t* out_hi,
                                       int n_words, void* stream) noexcept {
    if (in_q4 == nullptr || out_lo == nullptr || out_hi == nullptr || n_words <= 0) return false;
    const unsigned grid = static_cast<unsigned>((n_words + 255) / 256);
    vulcan_iq4nl_uldc_prmt_verify_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        in_q4, out_lo, out_hi, n_words);
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_qsa_decode_ex2_agx(const float* q, const void* k_cache, const void* v_cache,
                               const int32_t* topk_idx, const int32_t* slot_table,
                               float* out, int batch, int n_heads, int n_kv_heads,
                               int head_dim, int topk, int kv_fmt, void* stream) noexcept {
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || topk_idx == nullptr || out == nullptr) return false;
    if (batch <= 0 || batch > 65535 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || topk <= 0) return false;
    if ((kv_fmt == 2 || kv_fmt == 3) && (head_dim & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(topk_idx) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 3u) != 0u ||
        (slot_table != nullptr && (reinterpret_cast<uintptr_t>(slot_table) & 3u) != 0u)) {
        return false;
    }
    if (kv_fmt == 0 && (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 3u) != 0u)) {
        return false;
    }
    if (kv_fmt == 1 && (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 1u) != 0u)) {
        return false;
    }

    const float scale_log2 = kVulcanLog2E / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(batch));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (kv_fmt) {
        case 0:
            vulcan_qsa_decode_ex2_kernel<0><<<grid, 256u, 0, s>>>(
                q, k_cache, v_cache, topk_idx, slot_table, out, batch, n_heads, n_kv_heads, head_dim, topk, scale_log2);
            break;
        case 1:
            vulcan_qsa_decode_ex2_kernel<1><<<grid, 256u, 0, s>>>(
                q, k_cache, v_cache, topk_idx, slot_table, out, batch, n_heads, n_kv_heads, head_dim, topk, scale_log2);
            break;
        case 2:
            vulcan_qsa_decode_ex2_kernel<2><<<grid, 256u, 0, s>>>(
                q, k_cache, v_cache, topk_idx, slot_table, out, batch, n_heads, n_kv_heads, head_dim, topk, scale_log2);
            break;
        case 3:
            vulcan_qsa_decode_ex2_kernel<3><<<grid, 256u, 0, s>>>(
                q, k_cache, v_cache, topk_idx, slot_table, out, batch, n_heads, n_kv_heads, head_dim, topk, scale_log2);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_gdn_chunk_decay_ex2_agx(int layer, const float* alpha_plus_dt, const float* ssm_a_fallback,
                                    const float* qk_gram, float* p_out, float* end_decay_out,
                                    const float* o_in, const float* z_in, float* y_out,
                                    int n_chunks, int chunk_len, int hv, int head_dim,
                                    bool use_const_ldc_a, void* stream) noexcept {
    if (alpha_plus_dt == nullptr || p_out == nullptr || n_chunks <= 0 ||
        chunk_len <= 0 || chunk_len > 64 || hv <= 0 || head_dim < 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(alpha_plus_dt) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(p_out) & 3u) != 0u ||
        (qk_gram != nullptr && (reinterpret_cast<uintptr_t>(qk_gram) & 3u) != 0u) ||
        (end_decay_out != nullptr && (reinterpret_cast<uintptr_t>(end_decay_out) & 3u) != 0u) ||
        (o_in != nullptr && (reinterpret_cast<uintptr_t>(o_in) & 3u) != 0u) ||
        (z_in != nullptr && (reinterpret_cast<uintptr_t>(z_in) & 3u) != 0u) ||
        (y_out != nullptr && (reinterpret_cast<uintptr_t>(y_out) & 3u) != 0u)) {
        return false;
    }
    if (use_const_ldc_a) {
        if (layer < 0 || layer >= kVulcanConstMaxGdnLayers || hv > kVulcanConstMaxGdnHeads) return false;
    } else if (ssm_a_fallback == nullptr || (reinterpret_cast<uintptr_t>(ssm_a_fallback) & 3u) != 0u) {
        return false;
    }

    const dim3 grid(static_cast<unsigned>(n_chunks), 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (use_const_ldc_a) {
        vulcan_gdn_chunk_decay_ex2_kernel<true><<<grid, 256u, 0, s>>>(
            layer, alpha_plus_dt, ssm_a_fallback, qk_gram, p_out, end_decay_out,
            o_in, z_in, y_out, chunk_len, hv, head_dim);
    } else {
        vulcan_gdn_chunk_decay_ex2_kernel<false><<<grid, 256u, 0, s>>>(
            layer, alpha_plus_dt, ssm_a_fallback, qk_gram, p_out, end_decay_out,
            o_in, z_in, y_out, chunk_len, hv, head_dim);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_swiglu_epilogue_agx(const float* gate, const float* up, float* out,
                                int64_t n_elems, bool use_tanh, void* stream) noexcept {
    if (gate == nullptr || up == nullptr || out == nullptr || n_elems <= 0) return false;
    const unsigned grid = static_cast<unsigned>((n_elems + 255ll) / 256ll);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (use_tanh) {
        vulcan_swiglu_epilogue_kernel<true><<<grid, 256u, 0, s>>>(gate, up, out, n_elems);
    } else {
        vulcan_swiglu_epilogue_kernel<false><<<grid, 256u, 0, s>>>(gate, up, out, n_elems);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_triple_pipe_gu_agx(int ggml_type, VulcanTriplePipeVariant variant,
                               const uint8_t* w_blob, size_t blob_bytes,
                               size_t gu_row_bytes, size_t up_off,
                               const VulcanQ81Block* x_q8, const int32_t* ent_tok,
                               int r_cnt, int n_embd, int n_ff,
                               float* out_gate, float* out_up,
                               void* stream) noexcept {
    if (w_blob == nullptr || x_q8 == nullptr || ent_tok == nullptr || out_gate == nullptr || out_up == nullptr) {
        return false;
    }
    if (r_cnt <= 0 || r_cnt > kVulcanTripleBN || n_embd <= 0 || (n_embd & 255) != 0 || n_ff <= 0) {
        return false;
    }
    if (blob_bytes == 0u || gu_row_bytes == 0u || up_off >= blob_bytes ||
        blob_bytes - up_off < static_cast<size_t>(n_ff) * gu_row_bytes ||
        up_off < static_cast<size_t>(n_ff) * gu_row_bytes) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_q8) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(ent_tok) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_gate) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_up) & 3u) != 0u) {
        return false;
    }
    if (ggml_type != kVulcanTypeIQ4XS && ggml_type != kVulcanTypeQ4K) return false;

    const unsigned m_tiles = static_cast<unsigned>((n_ff + 31) / 32);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (ggml_type == kVulcanTypeIQ4XS) {
        switch (variant) {
            case VulcanTriplePipeVariant::kBaselineUnpipelined:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeIQ4XS, 2, false><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            case VulcanTriplePipeVariant::kDesignA_4Cta_2Stage:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeIQ4XS, 2, true><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            case VulcanTriplePipeVariant::kDesignB_3Cta_3Stage:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeIQ4XS, 3, true><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            default:
                return false;
        }
    } else {
        switch (variant) {
            case VulcanTriplePipeVariant::kBaselineUnpipelined:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeQ4K, 2, false><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            case VulcanTriplePipeVariant::kDesignA_4Cta_2Stage:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeQ4K, 2, true><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            case VulcanTriplePipeVariant::kDesignB_3Cta_3Stage:
                vulcan_triple_pipe_gu_kernel<kVulcanTypeQ4K, 3, true><<<m_tiles, 128u, 0, s>>>(
                    w_blob, blob_bytes, gu_row_bytes, up_off, x_q8, ent_tok, r_cnt, n_embd, n_ff, out_gate, out_up);
                break;
            default:
                return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_l2_murmur_fill_agx(uint32_t* buf, size_t n_u32, uint32_t seed, void* stream) noexcept {
    if (buf == nullptr || n_u32 == 0u) return false;
    const unsigned grid = static_cast<unsigned>(std::min<size_t>((n_u32 + 255u) / 256u, 2048u));
    vulcan_l2_murmur_fill_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(buf, n_u32, seed);
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_l2_scrub_agx(uint32_t* scrub_buf, size_t n_u32, uint64_t* sink, void* stream) noexcept {
    if (scrub_buf == nullptr || n_u32 == 0u) return false;
    const unsigned grid = static_cast<unsigned>(std::min<size_t>((n_u32 + 255u) / 256u, 2048u));
    vulcan_l2_scrub_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(scrub_buf, n_u32, sink);
    return cudaGetLastError() == cudaSuccess;
}

bool vulcan_l2_hot_read_interleaved_agx(const uint32_t* hot_buf, size_t hot_u32,
                                        const uint32_t* flood_buf, size_t flood_u32,
                                        int hot_passes, uint64_t* checksum_out, void* stream) noexcept {
    if (hot_buf == nullptr || flood_buf == nullptr || hot_u32 < 4u || flood_u32 < 4u || hot_passes <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(hot_buf) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(flood_buf) & 15u) != 0u) {
        return false;
    }
    const size_t hot_u4   = hot_u32 >> 2;
    const size_t flood_u4 = flood_u32 >> 2;
    const unsigned g_hot   = static_cast<unsigned>(std::min<size_t>((hot_u4 + 255u) / 256u, 1024u));
    const unsigned g_flood = static_cast<unsigned>(std::min<size_t>((flood_u4 + 255u) / 256u, 1024u));
    const cudaStream_t s   = static_cast<cudaStream_t>(stream);

    // Warm hot_buf once, then interleave streaming flood_buf (> L2) with hot_buf reads.
    // Without L2 persistence, flood_buf evicts hot_buf from L2 before every pass;
    // with Vulcan L2 persistence armed on hot_buf, hot_buf stays resident in the persisting partition.
    vulcan_l2_read_vec4_kernel<<<g_hot, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(hot_buf), hot_u4, 1u, checksum_out);
    for (int p = 0; p < hot_passes; ++p) {
        vulcan_l2_read_vec4_kernel<<<g_flood, 256u, 0, s>>>(
            reinterpret_cast<const uint4*>(flood_buf), flood_u4, static_cast<uint32_t>(100 + p), checksum_out);
        vulcan_l2_read_vec4_kernel<<<g_hot, 256u, 0, s>>>(
            reinterpret_cast<const uint4*>(hot_buf), hot_u4, static_cast<uint32_t>(200 + p), checksum_out);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda
}  // namespace strata::agx
