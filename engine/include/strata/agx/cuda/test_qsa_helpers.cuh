// include/strata/agx/cuda/test_qsa_helpers.cuh - Test-only CUDA reference kernels for QSA parity audit.
// Moved out of engine/tests/test_qsa_sm89_attention_audit.cu so engine/tests/ keeps 0 __global__ outside agx/.
#pragma once

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

namespace {

constexpr int HD = 256;
constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

// Warp reductions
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

// In-register Walsh-Hadamard Transform 256 (scale = 1/16)
__device__ __forceinline__ void fwht256_in_reg(float* reg, int lane, float scale = 1.0f / 16.0f) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = 8;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] *= scale;

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Reference Unpartitioned Chunk Kernel: Grid (n_chunks, 2, n_q), G = 12 heads
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS)
attn_chunk_kernel_ref(const float* __restrict__ q,
                      strata::kernels::QsaAttnPools p,
                      const int32_t* __restrict__ ids,
                      const int32_t* __restrict__ step,
                      int n_kv_heads,
                      int page_size,
                      float scale,
                      float* __restrict__ part_acc,
                      float* __restrict__ part_m,
                      float* __restrict__ part_l,
                      int n_chunks,
                      int cap,
                      long long scratch_stride) {
    constexpr int G = 12;
    const int q_idx = blockIdx.z;
    q += (size_t) q_idx * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) q_idx * (size_t) cap;
    step += (size_t) q_idx * strata::kernels::kStepCount;
    part_acc += (size_t) q_idx * (size_t) scratch_stride;
    part_m += (size_t) q_idx * (size_t) scratch_stride;
    part_l += (size_t) q_idx * (size_t) scratch_stride;

    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(step + strata::kernels::kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;

    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }

    // Load query
    for (int i = t; i < G * HD; i += THREADS) {
        sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }

    // Lookup row per cell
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

    // Scores
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        // Load K row: 8 values for lane
        float k8[8];
        const uint16_t* base_k = p.k_pool + srow[c] * HD + lane * 8;
        const uint4 raw_k = *reinterpret_cast<const uint4*>(base_k);
        const __half2* h2_k = reinterpret_cast<const __half2*>(&raw_k);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2_k[j]);
            k8[j * 2] = f.x;
            k8[j * 2 + 1] = f.y;
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Softmax per head
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = m;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    // Values accumulation
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        const float v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }

#pragma unroll
    for (int h = 0; h < G; ++h) {
        part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
    }
}

// -----------------------------------------------------------------------------
// Split-Head Optimized Chunk Kernel: Grid (n_chunks, 4, n_q), G_split = 6 heads
// Optional: In-Register FWHT Prologue
// -----------------------------------------------------------------------------
template <bool FUSED_FWHT_PROLOG = false>
__global__ void __launch_bounds__(THREADS)
attn_chunk_kernel_split(const float* __restrict__ q,
                        strata::kernels::QsaAttnPools p,
                        const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ step,
                        int n_kv_heads,
                        int page_size,
                        float scale,
                        float* __restrict__ part_acc,
                        float* __restrict__ part_m,
                        float* __restrict__ part_l,
                        int n_chunks,
                        int cap,
                        long long scratch_stride) {
    constexpr int G_TOTAL = 12;
    constexpr int G = 6;  // 6 heads per block

    const int q_idx = blockIdx.z;
    q += (size_t) q_idx * (size_t) (n_kv_heads * G_TOTAL) * HD;
    ids += (size_t) q_idx * (size_t) cap;
    step += (size_t) q_idx * strata::kernels::kStepCount;
    part_acc += (size_t) q_idx * (size_t) scratch_stride;
    part_m += (size_t) q_idx * (size_t) scratch_stride;
    part_l += (size_t) q_idx * (size_t) scratch_stride;

    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(step + strata::kernels::kStepWidth);
    const int chunk = blockIdx.x;
    const int y = blockIdx.y;
    const int kvh = y / 2;
    const int sub_h = y % 2;
    const int h_base = sub_h * G;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;

    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G_TOTAL + h_base + t] = -FLT_MAX;
            part_l[slot * G_TOTAL + h_base + t] = 0.0f;
        }
        return;
    }

    if constexpr (FUSED_FWHT_PROLOG) {
        // Warp w loads head w (w in 0..5), transforms in registers, writes to sq
        if (warp < G) {
            float reg[8];
            const size_t q_offset = ((size_t) (kvh * G_TOTAL + h_base + warp)) * HD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                reg[i] = q[q_offset + i * 32 + lane];
            }
            fwht256_in_reg(reg, lane, 1.0f / 16.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sq[warp][i * 32 + lane] = reg[i];
            }
        }
    } else {
        // Direct query load for 6 heads
        for (int i = t; i < G * HD; i += THREADS) {
            const int h = i / HD;
            const int d = i % HD;
            sq[h][d] = q[(size_t) (kvh * G_TOTAL + h_base + h) * HD + d];
        }
    }

    // Lookup row per cell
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

    // Scores
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        const uint16_t* base_k = p.k_pool + srow[c] * HD + lane * 8;
        const uint4 raw_k = *reinterpret_cast<const uint4*>(base_k);
        const __half2* h2_k = reinterpret_cast<const __half2*>(&raw_k);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2_k[j]);
            k8[j * 2] = f.x;
            k8[j * 2 + 1] = f.y;
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Softmax per head
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * G_TOTAL + h_base + h] = m;
            part_l[slot * G_TOTAL + h_base + h] = l;
        }
    }
    __syncthreads();

    // Values accumulation
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        const float v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }

#pragma unroll
    for (int h = 0; h < G; ++h) {
        part_acc[((size_t) slot * G_TOTAL + h_base + h) * HD + t] = acc[h];
    }
}

// -----------------------------------------------------------------------------
// Reference Merge Kernel: merges chunks across blocks
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(HD)
attn_merge_kernel_ref(const float* __restrict__ part_acc,
                      const float* __restrict__ part_m,
                      const float* __restrict__ part_l,
                      int n_chunks,
                      float* __restrict__ attn,
                      long long stride) {
    const int head = blockIdx.x;
    const int q = blockIdx.y;
    const int t = threadIdx.x;
    const int n_head = gridDim.x;

    part_acc += (size_t) q * (size_t) stride;
    part_m += (size_t) q * (size_t) stride;
    part_l += (size_t) q * (size_t) stride;
    attn += (size_t) q * (size_t) n_head * HD;

    // 1. Find global max m across n_chunks
    float m_global = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = part_m[(size_t) c * n_head + head];
        if (mc > m_global) m_global = mc;
    }

    // 2. Sum rescaled l
    float l_global = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = part_m[(size_t) c * n_head + head];
        const float lc = part_l[(size_t) c * n_head + head];
        if (lc > 0.0f) l_global += lc * __expf(mc - m_global);
    }

    // 3. Rescale & sum acc
    float acc_global = 0.0f;
    const float inv_l = l_global > 0.0f ? 1.0f / l_global : 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = part_m[(size_t) c * n_head + head];
        const float lc = part_l[(size_t) c * n_head + head];
        if (lc > 0.0f) {
            const float rescale = __expf(mc - m_global) * inv_l;
            acc_global = fmaf(part_acc[((size_t) c * n_head + head) * HD + t], rescale, acc_global);
        }
    }

    attn[(size_t) head * HD + t] = acc_global;
}

// -----------------------------------------------------------------------------
// Fused Merge Epilogue Kernel:
// Inverse FWHT 256 + Sigmoid Gating with q_full in-register/smem
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(HD)
attn_merge_kernel_fused_epilogue(const float* __restrict__ part_acc,
                                 const float* __restrict__ part_m,
                                 const float* __restrict__ part_l,
                                 int n_chunks,
                                 const float* __restrict__ q_full,
                                 float* __restrict__ output,
                                 long long stride) {
    const int head = blockIdx.x;
    const int q = blockIdx.y;
    const int t = threadIdx.x;
    const int n_head = gridDim.x;

    part_acc += (size_t) q * (size_t) stride;
    part_m += (size_t) q * (size_t) stride;
    part_l += (size_t) q * (size_t) stride;
    output += (size_t) q * (size_t) n_head * HD;
    q_full += (size_t) q * (size_t) n_head * (2 * HD);

    __shared__ float s_m[64];
    __shared__ float s_l[64];
    __shared__ float s_out[HD];

    // Load m and l into shared memory collaboratively
    if (t < n_chunks) {
        s_m[t] = part_m[(size_t) t * n_head + head];
        s_l[t] = part_l[(size_t) t * n_head + head];
    }
    __syncthreads();

    // 1. Find global max m across n_chunks
    float m_global = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = s_m[c];
        if (mc > m_global) m_global = mc;
    }

    // 2. Sum rescaled l
    float l_global = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = s_m[c];
        const float lc = s_l[c];
        if (lc > 0.0f) l_global += lc * __expf(mc - m_global);
    }

    // 3. Rescale & sum acc
    float acc_global = 0.0f;
    const float inv_l = l_global > 0.0f ? 1.0f / l_global : 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = s_m[c];
        const float lc = s_l[c];
        if (lc > 0.0f) {
            const float rescale = __expf(mc - m_global) * inv_l;
            acc_global = fmaf(part_acc[((size_t) c * n_head + head) * HD + t], rescale, acc_global);
        }
    }

    // Scale by 1/16 for FWHT
    s_out[t] = acc_global * (1.0f / 16.0f);
    __syncthreads();

    // 4. Parallel 256-thread In-Smem FWHT (all 8 stages parallel across all 256 threads)
#pragma unroll
    for (int h = 1; h < 256; h *= 2) {
        const float val = s_out[t];
        const float val_pair = s_out[t ^ h];
        __syncthreads();
        s_out[t] = (t & h) == 0 ? (val + val_pair) : (val_pair - val);
        __syncthreads();
    }

    // 5. Sigmoid gate application
    const float raw_gate = q_full[head * (2 * HD) + HD + t];
    const float sigmoid = 1.0f / (1.0f + expf(-raw_gate));
    output[(size_t) head * HD + t] = s_out[t] * sigmoid;
}

// Global helper kernels for isolated Condition 2 testing
__global__ void isolated_fwht_prolog_kernel(const float* in, float* out, int total_heads) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= total_heads) return;
    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = in[head * HD + i * 32 + lane];
    fwht256_in_reg(reg, lane, 1.0f / 16.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[head * HD + i * 32 + lane] = reg[i];
}

__global__ void isolated_fused_epilogue_kernel(const float* attn, const float* q_full, float* out, int total_heads) {
    const int head = blockIdx.x;
    const int t = threadIdx.x;
    if (head >= total_heads) return;
    __shared__ float s[HD];
    s[t] = attn[head * HD + t];
    __syncthreads();

    const int lane = t & 31, warp = t >> 5;
    if (warp == 0) {
        float reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) reg[i] = s[i * 32 + lane];
        fwht256_in_reg(reg, lane, 1.0f / 16.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i * 32 + lane] = reg[i];
    }
    __syncthreads();

    const float raw_gate = q_full[head * (2 * HD) + HD + t];
    const float sig = 1.0f / (1.0f + expf(-raw_gate));
    out[head * HD + t] = s[t] * sig;
}

} // namespace
