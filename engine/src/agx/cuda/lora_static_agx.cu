// src/agx/cuda/lora_static_agx.cu - Lane B 310/310 Zero-Tax Static LoRA sidecar (A-16).
// Standalone -rdc=false CUDA TU compiled strictly under STRATA_AGX_EXT (q4_lite only).
// Includes:
//   - In-place GPU static Q8_0 (incl. packed copy) & pure-BF16 LoRA merge kernels
//   - Boot-time premerged tracking & stage-sharded BF16 online LoRA kernels (r=8/16/32 + MMA)
//   - GDN V-head permutation helper: t = (v % R) * HK + v / R (fixes #9310 / persano GDN layout)
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/core/boot_weight_crc.hpp"
#include "strata/agx/core/peft_lora_loader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kMaxRank = 128;

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
    return __bfloat1622float2(b);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

static peft_lora::PeftLoraBundle g_host_lora_bundle;
static bool g_host_bundle_loaded = false;
static bool g_has_single_pass_lora = false;
static int64_t g_lora_n_layers = 0;
static std::mutex g_premerged_mu;
static std::set<std::tuple<int, int64_t, int>> g_premerged_keys;
static std::map<std::tuple<int, int64_t, int>, std::vector<const void*>> g_premerged_ptrs;

static int device_cc_for(int dev) {
    static int cached[64];
    static bool init = false;
    if (!init) {
        std::fill(cached, cached + 64, -1);
        init = true;
    }
    if (dev < 0 || dev >= 64) return 0;
    if (cached[dev] >= 0) return cached[dev];
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    cached[dev] = major * 10 + minor;
    return cached[dev];
}

__device__ __forceinline__ void bf16_add_inplace(uint16_t* dst, float delta) {
    const uint32_t cur_bits = static_cast<uint32_t>(*dst) << 16;
    const float cur = __uint_as_float(cur_bits);
    const __nv_bfloat16 out = __float2bfloat16_rn(cur + delta);
    *dst = __bfloat16_as_ushort(out);
}

// Exact GDN grouped V-head permutation fix for PEFT LoRAs on Qwen4 linear_attn projections:
// maps canonical row/head index v in [0, HV) -> interleaved head index t = (v % R) * HK + v / R,
// where R = HV / HK (e.g. R = 2 for HV = 32, HK = 16). Safe no-op if HV <= HK or HV % HK != 0.
inline void lora_permute_gdn_v_heads_rows(float* mat, int n_rows, int n_cols, int hv, int hk) {
    if (mat == nullptr || hv <= hk || hk <= 0 || (hv % hk) != 0 || (n_rows % hv) != 0) return;
    const int r = hv / hk;
    const int head_rows = n_rows / hv;
    const size_t row_floats = static_cast<size_t>(n_cols);
    std::vector<float> tmp(static_cast<size_t>(n_rows) * row_floats);
    for (int v = 0; v < hv; ++v) {
        const int t = (v % r) * hk + (v / r);
        const float* src = mat + static_cast<size_t>(v * head_rows) * row_floats;
        float* dst = tmp.data() + static_cast<size_t>(t * head_rows) * row_floats;
        std::memcpy(dst, src, static_cast<size_t>(head_rows) * row_floats * sizeof(float));
    }
    std::memcpy(mat, tmp.data(), tmp.size() * sizeof(float));
}

// Static In-Place Post-Load GPU Q8_0 Merge Kernel:
//   W_new[o, k] = W_old[o, k] + sum_r B_eff[o, r] * A[r, k]  (in FP32)
//   Recomputes fresh block scale d' = amax(|W_new|) / 127.0f per 32-element Q8_0 block (fresh per-block scale rule).
//   When bf16_src != nullptr (attn_k / attn_v served as Q8_0 from BF16, #4741), reads exact BF16 directly before
//   quantizing once to Q8_0 (zero double-quant) and updates bf16_mut if provided.
//   When pk_qs_mut != nullptr && pk_d_mut != nullptr (STRATA_Q8_PACKED=1 separate copy), updates the split packed
//   qs/d planes bit-identically alongside the GGUF blocks in the same launch.
// Launch: grid(out_dim), block(256)  (8 warps/CTA, 1 warp per 32-elem Q8_0 block)
__global__ void lora_static_merge_q8_kernel(uint8_t* __restrict__ q8_data,
                                            int8_t* pk_qs_mut,
                                            __half* pk_d_mut,
                                            uint16_t* bf16_mut,
                                            const uint16_t* bf16_src,
                                            const float* __restrict__ a,
                                            const float* __restrict__ b_eff,
                                            int in_dim, int out_dim, int rank) {
    const int o = blockIdx.x;
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_b[kMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[(size_t) o * (size_t) rank + (size_t) r];
    }
    __syncthreads();

    const int n_blocks = in_dim >> 5;
    uint8_t* row_q8 = q8_data + (size_t) o * (size_t) n_blocks * 34u;
    for (int b = warp; b < n_blocks; b += 8) {
        const int k = (b << 5) + lane;
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
        }
        uint8_t* blk = row_q8 + (size_t) b * 34u;
        float w0 = 0.0f;
        if (bf16_src != nullptr) {
            const uint32_t u = (uint32_t) bf16_src[(size_t) o * (size_t) in_dim + (size_t) k] << 16;
            w0 = __uint_as_float(u);
        } else {
            float d0 = 0.0f;
            if (lane == 0) {
                __half dh;
                memcpy(&dh, blk, 2);
                d0 = __half2float(dh);
            }
            d0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
            const int8_t q0 = static_cast<int8_t>(blk[2 + lane]);
            w0 = d0 * static_cast<float>(q0);
        }
        float w_new = w0 + delta;
        if (!isfinite(w_new)) w_new = 0.0f;

        float amax = fabsf(w_new);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d_new = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half d_h = __float2half_rn(d_new);
        const float d_stored = __half2float(d_h);
        const float id = (d_stored > 0.0f) ? (1.0f / d_stored) : 0.0f;
        int qi = __float2int_rn(w_new * id);
        if (qi > 127) qi = 127;
        else if (qi < -127) qi = -127;
        blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        if (lane == 0) memcpy(blk, &d_h, 2);

        if (pk_qs_mut != nullptr && pk_d_mut != nullptr) {
            pk_qs_mut[(size_t) o * (size_t) in_dim + (size_t) k] = static_cast<int8_t>(qi);
            if (lane == 0) pk_d_mut[(size_t) o * (size_t) n_blocks + (size_t) b] = d_h;
        }

        if (bf16_mut != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16_rn(w_new);
            uint16_t bits = 0;
            memcpy(&bits, &bv, 2);
            bf16_mut[(size_t) o * (size_t) in_dim + (size_t) k] = bits;
        }
    }
}

// Static In-Place Post-Load GPU BF16 Merge Kernel (ssm_alpha, ssm_beta, ffn_gate_inp):
//   W_bf16[o, k] = bf16_rn(fp32(W_bf16[o, k]) + sum_r B_eff[o, r] * A[r, k])
// Launch: grid(out_dim), block(256)
__global__ void lora_static_merge_bf16_kernel(uint16_t* __restrict__ bf16_data,
                                              const float* __restrict__ a,
                                              const float* __restrict__ b_eff,
                                              int in_dim, int out_dim, int rank) {
    const int o = blockIdx.x;
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    __shared__ float s_b[kMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[(size_t) o * (size_t) rank + (size_t) r];
    }
    __syncthreads();
    uint16_t* row = bf16_data + (size_t) o * (size_t) in_dim;
    for (int k = tid; k < in_dim; k += 256) {
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
        }
        const uint32_t u = (uint32_t) row[k] << 16;
        float w_new = __uint_as_float(u) + delta;
        if (!isfinite(w_new)) w_new = 0.0f;
        const __nv_bfloat16 bv = __float2bfloat16_rn(w_new);
        uint16_t bits = 0;
        memcpy(&bits, &bv, 2);
        row[k] = bits;
    }
}


__global__ void bf16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                        int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    const uint32_t u = (uint32_t) src[(size_t) r * (size_t) src_ld + (size_t) c] << 16;
    dst[idx] = __uint_as_float(u);
}

__global__ void lora_proj_a_bf16_kernel(const uint16_t* __restrict__ x_bf16, int x_ld, const float* __restrict__ a,
                                        float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_bf16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const uint32_t u = (uint32_t) xr[k] << 16;
        sum += __uint_as_float(u) * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

enum class LoraActKind : int { kF32 = 0, kF16 = 1, kBF16 = 2 };

struct LoraGroupA {
    const __nv_bfloat16 *a0, *a1, *a2;
    float *tmp0, *tmp1, *tmp2;
    int rank0, rank1, rank2;
    int r_off1, r_off2, r_total;
    int tile_off1, tile_off2, tile_total;
    int n_hooks;
};

struct LoraGroupB {
    const __nv_bfloat16 *b0, *b1, *b2;
    const float *tmp0, *tmp1, *tmp2;
    float *y0, *y1, *y2;
    int y_ld0, y_ld1, y_ld2;
    int out0, out1, out2;
    int rank0, rank1, rank2;
    int block_off1, block_off2, block_total;
    int n_hooks;
};

// Fused-Group A projection for M <= 64 (decode c=1..16 and short prefill):
//   Computes Tmp_h[t, r] = sum_k X[t, k] * A_h[r, k] across 1..3 hooks sharing X, reading A via 128-bit LDG.128
//   once across all M_UNROLL tokens in registers (0 local spills).
// Launch: grid(grp.r_off[n_hooks], ceil(n_tok / M_UNROLL)), block(256)
template <LoraActKind Act, int M_UNROLL>
__global__ void lora_a_bf16_small_m_kernel(const void* __restrict__ x_void, int x_ld,
                                           LoraGroupA grp, int in_dim, int n_tok) {
    const int g_r = blockIdx.x;
    const __nv_bfloat16* a_mat = grp.a0;
    float* tmp_out = grp.tmp0;
    int rank_h = grp.rank0;
    int r = g_r;
    if (grp.n_hooks > 1 && g_r >= grp.r_off1) {
        if (grp.n_hooks > 2 && g_r >= grp.r_off2) {
            a_mat = grp.a2; tmp_out = grp.tmp2; rank_h = grp.rank2; r = g_r - grp.r_off2;
        } else {
            a_mat = grp.a1; tmp_out = grp.tmp1; rank_h = grp.rank1; r = g_r - grp.r_off1;
        }
    }
    if (r >= rank_h) return;

    const int m0 = blockIdx.y * M_UNROLL;
    const int m_rem = n_tok - m0;
    if (m_rem <= 0) return;

    const __nv_bfloat16* ar = a_mat + (size_t) r * (size_t) in_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc[M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) acc[t] = 0.0f;

    const bool a_vec_ok = (((uintptr_t) ar & 15u) == 0u) && ((in_dim & 7) == 0);
    if (a_vec_ok) {
        const bool x_vec_ok = (Act == LoraActKind::kF32)
            ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
            : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));
        for (int k = tid * 8; k < in_dim; k += 256 * 8) {
            const uint4 av = *reinterpret_cast<const uint4*>(ar + k);
            const float2 a01 = bf16x2_u32_to_f32x2(av.x);
            const float2 a23 = bf16x2_u32_to_f32x2(av.y);
            const float2 a45 = bf16x2_u32_to_f32x2(av.z);
            const float2 a67 = bf16x2_u32_to_f32x2(av.w);

            #pragma unroll
            for (int t = 0; t < M_UNROLL; ++t) {
                if (t < m_rem) {
                    const int tm = m0 + t;
                    if constexpr (Act == LoraActKind::kF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                            __half2 h0, h1, h2, h3;
                            memcpy(&h0, &xv.x, 4); memcpy(&h1, &xv.y, 4);
                            memcpy(&h2, &xv.z, 4); memcpy(&h3, &xv.w, 4);
                            const float2 x01 = __half22float2(h0);
                            const float2 x23 = __half22float2(h1);
                            const float2 x45 = __half22float2(h2);
                            const float2 x67 = __half22float2(h3);
                            acc[t] = fmaf(x01.x, a01.x, fmaf(x01.y, a01.y,
                                     fmaf(x23.x, a23.x, fmaf(x23.y, a23.y,
                                     fmaf(x45.x, a45.x, fmaf(x45.y, a45.y,
                                     fmaf(x67.x, a67.x, fmaf(x67.y, a67.y, acc[t]))))))));
                        } else {
                            acc[t] = fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 0)), a01.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 1)), a01.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 2)), a23.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 3)), a23.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 4)), a45.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 5)), a45.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 6)), a67.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 7)), a67.y, acc[t]))))))));
                        }
                    } else if constexpr (Act == LoraActKind::kBF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                            const float2 x01 = bf16x2_u32_to_f32x2(xv.x);
                            const float2 x23 = bf16x2_u32_to_f32x2(xv.y);
                            const float2 x45 = bf16x2_u32_to_f32x2(xv.z);
                            const float2 x67 = bf16x2_u32_to_f32x2(xv.w);
                            acc[t] = fmaf(x01.x, a01.x, fmaf(x01.y, a01.y,
                                     fmaf(x23.x, a23.x, fmaf(x23.y, a23.y,
                                     fmaf(x45.x, a45.x, fmaf(x45.y, a45.y,
                                     fmaf(x67.x, a67.x, fmaf(x67.y, a67.y, acc[t]))))))));
                        } else {
                            auto rd_bf = [&](int off) -> float {
                                return __uint_as_float((uint32_t) xr[off] << 16);
                            };
                            acc[t] = fmaf(rd_bf(0), a01.x, fmaf(rd_bf(1), a01.y,
                                     fmaf(rd_bf(2), a23.x, fmaf(rd_bf(3), a23.y,
                                     fmaf(rd_bf(4), a45.x, fmaf(rd_bf(5), a45.y,
                                     fmaf(rd_bf(6), a67.x, fmaf(rd_bf(7), a67.y, acc[t]))))))));
                        }
                    } else {
                        const float* xr = static_cast<const float*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const float4 x0 = *reinterpret_cast<const float4*>(xr);
                            const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                            acc[t] = fmaf(x0.x, a01.x, fmaf(x0.y, a01.y,
                                     fmaf(x0.z, a23.x, fmaf(x0.w, a23.y,
                                     fmaf(x1.x, a45.x, fmaf(x1.y, a45.y,
                                     fmaf(x1.z, a67.x, fmaf(x1.w, a67.y, acc[t]))))))));
                        } else {
                            acc[t] = fmaf(xr[0], a01.x, fmaf(xr[1], a01.y,
                                     fmaf(xr[2], a23.x, fmaf(xr[3], a23.y,
                                     fmaf(xr[4], a45.x, fmaf(xr[5], a45.y,
                                     fmaf(xr[6], a67.x, fmaf(xr[7], a67.y, acc[t]))))))));
                        }
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < in_dim; k += 256) {
            const float av = __bfloat162float(ar[k]);
            #pragma unroll
            for (int t = 0; t < M_UNROLL; ++t) {
                if (t < m_rem) {
                    const int tm = m0 + t;
                    if constexpr (Act == LoraActKind::kF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(__half2float(*reinterpret_cast<const __half*>(xr + k)), av, acc[t]);
                    } else if constexpr (Act == LoraActKind::kBF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(__uint_as_float((uint32_t) xr[k] << 16), av, acc[t]);
                    } else {
                        const float* xr = static_cast<const float*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(xr[k], av, acc[t]);
                    }
                }
            }
        }
    }

    __shared__ float smem[8][M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        const float ws = warp_sum_f(acc[t]);
        if (lane == 0) smem[warp][t] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < M_UNROLL; ++t) {
            if (t < m_rem) {
                const float v = (lane < 8) ? smem[lane][t] : 0.0f;
                const float tot = warp_sum_f(v);
                if (lane == 0) tmp_out[(size_t) (m0 + t) * (size_t) rank_h + (size_t) r] = tot;
            }
        }
    }
}

template <LoraActKind Act>
__device__ __forceinline__ void load_x8_to_bf16x2(const void* x_void, int x_ld, int gm, int gk,
                                                  int in_dim, bool x_vec_ok,
                                                  uint32_t& xv0, uint32_t& xv1, uint32_t& xv2, uint32_t& xv3) {
    if constexpr (Act == LoraActKind::kF16) {
        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xr);
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &raw.x, 4); memcpy(&h1, &raw.y, 4);
            memcpy(&h2, &raw.z, 4); memcpy(&h3, &raw.w, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            xv0 = f32x2_to_bf16x2_u32(f0.x, f0.y);
            xv1 = f32x2_to_bf16x2_u32(f1.x, f1.y);
            xv2 = f32x2_to_bf16x2_u32(f2.x, f2.y);
            xv3 = f32x2_to_bf16x2_u32(f3.x, f3.y);
        } else {
            auto rd = [&](int off) -> float {
                return (gk + off < in_dim) ? __half2float(*reinterpret_cast<const __half*>(xr + off)) : 0.0f;
            };
            xv0 = f32x2_to_bf16x2_u32(rd(0), rd(1));
            xv1 = f32x2_to_bf16x2_u32(rd(2), rd(3));
            xv2 = f32x2_to_bf16x2_u32(rd(4), rd(5));
            xv3 = f32x2_to_bf16x2_u32(rd(6), rd(7));
        }
    } else if constexpr (Act == LoraActKind::kBF16) {
        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xr);
            xv0 = raw.x; xv1 = raw.y; xv2 = raw.z; xv3 = raw.w;
        } else {
            auto pack2 = [&](int off) -> uint32_t {
                const uint32_t lo = (gk + off < in_dim) ? (uint32_t) xr[off] : 0u;
                const uint32_t hi = (gk + off + 1 < in_dim) ? (uint32_t) xr[off + 1] : 0u;
                return lo | (hi << 16);
            };
            xv0 = pack2(0); xv1 = pack2(2); xv2 = pack2(4); xv3 = pack2(6);
        }
    } else {
        const float* xr = static_cast<const float*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const float4 f0 = *reinterpret_cast<const float4*>(xr);
            const float4 f1 = *reinterpret_cast<const float4*>(xr + 4);
            xv0 = f32x2_to_bf16x2_u32(f0.x, f0.y);
            xv1 = f32x2_to_bf16x2_u32(f0.z, f0.w);
            xv2 = f32x2_to_bf16x2_u32(f1.x, f1.y);
            xv3 = f32x2_to_bf16x2_u32(f1.z, f1.w);
        } else {
            auto rd = [&](int off) -> float { return (gk + off < in_dim) ? xr[off] : 0.0f; };
            xv0 = f32x2_to_bf16x2_u32(rd(0), rd(1));
            xv1 = f32x2_to_bf16x2_u32(rd(2), rd(3));
            xv2 = f32x2_to_bf16x2_u32(rd(4), rd(5));
            xv3 = f32x2_to_bf16x2_u32(rd(6), rd(7));
        }
    }
}

// Fused-Group A projection for M > 64 using native sm_80+ Tensor Core mma.m16n8k16.f32.bf16.bf16.f32:
//   Tile: BM=16 tokens, BN=16 ranks, BK=64 (4 warps = 128 threads: 2 along N x 2 splitting K -> 0 atomics).
//   Stride-36 uint32 SMEM -> 0 bank conflicts on mma fragment reads.
// Launch: grid(grp.tile_off[n_hooks], (n_tok + 15) / 16), block(128)
template <LoraActKind Act>
__global__ void lora_a_bf16_mma_kernel(const void* __restrict__ x_void, int x_ld,
                                       LoraGroupA grp, int in_dim, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* a_mat = grp.a0;
    float* tmp_out = grp.tmp0;
    int rank_h = grp.rank0;
    int r_base = bx * 16;
    if (grp.n_hooks > 1 && bx >= grp.tile_off1) {
        if (grp.n_hooks > 2 && bx >= grp.tile_off2) {
            a_mat = grp.a2; tmp_out = grp.tmp2; rank_h = grp.rank2; r_base = (bx - grp.tile_off2) * 16;
        } else {
            a_mat = grp.a1; tmp_out = grp.tmp1; rank_h = grp.rank1; r_base = (bx - grp.tile_off1) * 16;
        }
    }
    const int m_base = blockIdx.y * 16;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_n = warp & 1;
    const int warp_k = warp >> 1;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 16 rows x 64 bf16 (32 uint32), stride 36 uint32 -> 4*g + t mod 32 = 32 distinct banks (0 conflicts)
    __shared__ uint32_t s_x[16][36];
    __shared__ uint32_t s_a[16][36];
    __shared__ float s_red[16][16];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_row = tid >> 3;     // 0..15
    const int ld_col8 = tid & 7;     // 0..7 (8 elems = 4 uint32 per thread)
    const int gm = m_base + ld_row;
    const int gr = r_base + ld_row;
    const bool m_ok = (gm < n_tok);
    const bool r_ok = (gr < rank_h);
    const bool a_vec_ok = (((uintptr_t) a_mat & 15u) == 0u) && ((in_dim & 7) == 0);
    const bool x_vec_ok = (Act == LoraActKind::kF32)
        ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
        : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        const int gk = k0 + ld_col8 * 8;
        // Load s_x[ld_row][ld_col8*4 + 0..3]
        uint32_t xv0 = 0u, xv1 = 0u, xv2 = 0u, xv3 = 0u;
        if (m_ok && gk < in_dim) {
            load_x8_to_bf16x2<Act>(x_void, x_ld, gm, gk, in_dim, x_vec_ok, xv0, xv1, xv2, xv3);
        }
        s_x[ld_row][ld_col8 * 4 + 0] = xv0;
        s_x[ld_row][ld_col8 * 4 + 1] = xv1;
        s_x[ld_row][ld_col8 * 4 + 2] = xv2;
        s_x[ld_row][ld_col8 * 4 + 3] = xv3;

        // Load s_a[ld_row][ld_col8*4 + 0..3]
        uint32_t av0 = 0u, av1 = 0u, av2 = 0u, av3 = 0u;
        if (r_ok && gk < in_dim) {
            const __nv_bfloat16* ar = a_mat + (size_t) gr * (size_t) in_dim + gk;
            if (a_vec_ok && gk + 7 < in_dim) {
                const uint4 raw = *reinterpret_cast<const uint4*>(ar);
                av0 = raw.x; av1 = raw.y; av2 = raw.z; av3 = raw.w;
            } else {
                auto rd_a = [&](int off) -> float {
                    return (gk + off < in_dim) ? __bfloat162float(ar[off]) : 0.0f;
                };
                av0 = f32x2_to_bf16x2_u32(rd_a(0), rd_a(1));
                av1 = f32x2_to_bf16x2_u32(rd_a(2), rd_a(3));
                av2 = f32x2_to_bf16x2_u32(rd_a(4), rd_a(5));
                av3 = f32x2_to_bf16x2_u32(rd_a(6), rd_a(7));
            }
        }
        s_a[ld_row][ld_col8 * 4 + 0] = av0;
        s_a[ld_row][ld_col8 * 4 + 1] = av1;
        s_a[ld_row][ld_col8 * 4 + 2] = av2;
        s_a[ld_row][ld_col8 * 4 + 3] = av3;

        __syncthreads();

        const int k_half = warp_k * 16;  // 0 or 16 uint32 (= 0 or 32 bf16)
        const int n_row = warp_n * 8 + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = k_half + ks * 8;
            const uint32_t a0 = s_x[g][ko + t];
            const uint32_t a1 = s_x[g + 8][ko + t];
            const uint32_t a2 = s_x[g][ko + t + 4];
            const uint32_t a3 = s_x[g + 8][ko + t + 4];
            const uint32_t b0 = s_a[n_row][ko + t];
            const uint32_t b1 = s_a[n_row][ko + t + 4];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        __syncthreads();
    }

    const int nc0 = warp_n * 8 + t * 2;
    if (warp_k == 1) {
        s_red[g][nc0]         = d0;
        s_red[g][nc0 + 1]     = d1;
        s_red[g + 8][nc0]     = d2;
        s_red[g + 8][nc0 + 1] = d3;
    }
    __syncthreads();
    if (warp_k == 0) {
        d0 += s_red[g][nc0];
        d1 += s_red[g][nc0 + 1];
        d2 += s_red[g + 8][nc0];
        d3 += s_red[g + 8][nc0 + 1];
        const int c0 = r_base + nc0;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        if (r0 < n_tok) {
            if (c0 < rank_h)     tmp_out[(size_t) r0 * (size_t) rank_h + (size_t) c0]     = d0;
            if (c0 + 1 < rank_h) tmp_out[(size_t) r0 * (size_t) rank_h + (size_t) c0 + 1] = d1;
        }
        if (r1 < n_tok) {
            if (c0 < rank_h)     tmp_out[(size_t) r1 * (size_t) rank_h + (size_t) c0]     = d2;
            if (c0 + 1 < rank_h) tmp_out[(size_t) r1 * (size_t) rank_h + (size_t) c0 + 1] = d3;
        }
    }
#else
    (void) x_void; (void) x_ld; (void) grp; (void) in_dim; (void) n_tok;
#endif
}

// 2-Warp Dedicated r=8 A-Projection MMA Kernel (M > 64, all_r8, sm_80+):
//   Tile: BM=16 tokens, BN=8 ranks (exact match for r=8 -> 0% wasted warps, 2x higher SM occupancy vs BN=16),
//   BK=64 (2 warps = 64 threads splitting K=64 -> 0 atomics, 3.9 KiB SMEM, 0 local spills).
// Launch: grid(grp.n_hooks, (n_tok + 15) / 16), block(64)
template <LoraActKind Act>
__global__ void lora_a_bf16_mma_r8_kernel(const void* __restrict__ x_void, int x_ld,
                                          LoraGroupA grp, int in_dim, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* a_mat = (bx == 0) ? grp.a0 : ((bx == 1) ? grp.a1 : grp.a2);
    float* tmp_out = (bx == 0) ? grp.tmp0 : ((bx == 1) ? grp.tmp1 : grp.tmp2);
    const int m_base = blockIdx.y * 16;

    const int tid = threadIdx.x;     // 0..63
    const int lane = tid & 31;
    const int warp = tid >> 5;       // 0 or 1 (splits BK=64 into [0..31] and [32..63])
    const int g = lane >> 2;         // 0..7
    const int t = lane & 3;          // 0..3

    __shared__ uint32_t s_x[16][36];
    __shared__ uint32_t s_a[8][36];
    __shared__ float s_red[16][8];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_row0 = tid >> 3;    // 0..7
    const int ld_col8 = tid & 7;     // 0..7 (8 elems = 4 uint32 per thread)
    const bool a_vec_ok = (((uintptr_t) a_mat & 15u) == 0u) && ((in_dim & 7) == 0);
    const bool x_vec_ok = (Act == LoraActKind::kF32)
        ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
        : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        const int gk = k0 + ld_col8 * 8;
        // Load s_x[0..15][0..31] in 2 passes of 8 rows across 64 threads
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lrow = ld_row0 + (p << 3);
            const int gm = m_base + lrow;
            uint32_t xv0 = 0u, xv1 = 0u, xv2 = 0u, xv3 = 0u;
            if (gm < n_tok && gk < in_dim) {
                load_x8_to_bf16x2<Act>(x_void, x_ld, gm, gk, in_dim, x_vec_ok, xv0, xv1, xv2, xv3);
            }
            s_x[lrow][ld_col8 * 4 + 0] = xv0;
            s_x[lrow][ld_col8 * 4 + 1] = xv1;
            s_x[lrow][ld_col8 * 4 + 2] = xv2;
            s_x[lrow][ld_col8 * 4 + 3] = xv3;
        }

        // Load s_a[0..7][0..31]: exact 1:1 mapping (64 threads = 8 rows x 8 chunks of 8 bf16)
        uint32_t av0 = 0u, av1 = 0u, av2 = 0u, av3 = 0u;
        if (gk < in_dim) {
            const __nv_bfloat16* ar = a_mat + (size_t) ld_row0 * (size_t) in_dim + gk;
            if (a_vec_ok && gk + 7 < in_dim) {
                const uint4 raw = *reinterpret_cast<const uint4*>(ar);
                av0 = raw.x; av1 = raw.y; av2 = raw.z; av3 = raw.w;
            } else {
                auto rd_a = [&](int off) -> float {
                    return (gk + off < in_dim) ? __bfloat162float(ar[off]) : 0.0f;
                };
                av0 = f32x2_to_bf16x2_u32(rd_a(0), rd_a(1));
                av1 = f32x2_to_bf16x2_u32(rd_a(2), rd_a(3));
                av2 = f32x2_to_bf16x2_u32(rd_a(4), rd_a(5));
                av3 = f32x2_to_bf16x2_u32(rd_a(6), rd_a(7));
            }
        }
        s_a[ld_row0][ld_col8 * 4 + 0] = av0;
        s_a[ld_row0][ld_col8 * 4 + 1] = av1;
        s_a[ld_row0][ld_col8 * 4 + 2] = av2;
        s_a[ld_row0][ld_col8 * 4 + 3] = av3;

        __syncthreads();

        const int k_half = warp * 16;  // 0 or 16 uint32 (= 0 or 32 bf16)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = k_half + ks * 8;
            const uint32_t a0 = s_x[g][ko + t];
            const uint32_t a1 = s_x[g + 8][ko + t];
            const uint32_t a2 = s_x[g][ko + t + 4];
            const uint32_t a3 = s_x[g + 8][ko + t + 4];
            const uint32_t b0 = s_a[g][ko + t];
            const uint32_t b1 = s_a[g][ko + t + 4];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        __syncthreads();
    }

    const int nc0 = t * 2;  // 0, 2, 4, 6
    if (warp == 1) {
        s_red[g][nc0]         = d0;
        s_red[g][nc0 + 1]     = d1;
        s_red[g + 8][nc0]     = d2;
        s_red[g + 8][nc0 + 1] = d3;
    }
    __syncthreads();
    if (warp == 0) {
        d0 += s_red[g][nc0];
        d1 += s_red[g][nc0 + 1];
        d2 += s_red[g + 8][nc0];
        d3 += s_red[g + 8][nc0 + 1];
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        if (r0 < n_tok) {
            tmp_out[(size_t) r0 * 8u + (size_t) nc0]     = d0;
            tmp_out[(size_t) r0 * 8u + (size_t) nc0 + 1] = d1;
        }
        if (r1 < n_tok) {
            tmp_out[(size_t) r1 * 8u + (size_t) nc0]     = d2;
            tmp_out[(size_t) r1 * 8u + (size_t) nc0 + 1] = d3;
        }
    }
#else
    (void) x_void; (void) x_ld; (void) grp; (void) in_dim; (void) n_tok;
#endif
}

// Fast Register-Only BF16 B Kernel for rank == 8 (ALL token counts M = 1..256: decode c=1..16 AND prefill!):
//   1 row of untransposed BF16 B[out_dim][8] = exactly 16 B (1x uint4 LDG.128 per thread!).
//   1 thread = 1 output row -> 100% coalesced 512 B/warp, ZERO warp shuffles, ZERO SMEM for B,
//   ZERO acc[] register array (accumulates & stores per token while reusing the 8 B weights M_UNROLL times!).
//   ~28 registers/thread -> 0 local spills, 100% SM occupancy on both sm_89 and sm_86.
// Launch: grid(g256.block_total, ceil(n_tok / M_UNROLL)), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r8_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 256;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 256;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 256;
        }
    }

    const int m0 = blockIdx.y * M_UNROLL;
    const int m_rem = n_tok - m0;
    if (m_rem <= 0) return;

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_tmp[M_UNROLL][8];
    const int m_tile = (m_rem < M_UNROLL) ? m_rem : M_UNROLL;
    const int n_load = m_tile * 8;
    const float* tmp_base = tmp_h + (size_t) m0 * 8u;
    for (int i = tid; i < n_load; i += 256) {
        s_tmp[i >> 3][i & 7] = tmp_base[i];
    }
    __syncthreads();

    const int o = o_base + tid;
    if (o >= out_dim) return;

    const uint4 b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 8u);
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        if (t < m_tile) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][0]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][4]);
            const float acc = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                              fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                              fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                              fmaf(t1.z, b67.x, t1.w * b67.y)))))));
            if constexpr (Y_BF16) {
                uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                bf16_add_inplace(&yb[(size_t) (m0 + t) * (size_t) y_ld + (size_t) o], acc);
            } else {
                y_h[(size_t) (m0 + t) * (size_t) y_ld + (size_t) o] += acc;
            }
        }
    }
}

// Fast Register-Only BF16 B Kernel for rank == 16, M <= 8 (decode c=1..8):
//   1 row of untransposed BF16 B[out_dim][16] = 32 B (2x uint4 -> 2 lanes/row, 128 output rows/CTA).
//   1x LDG.128 per lane (512 B coalesced/warp) + 1x uniform __shfl_xor_sync(..., 1), ZERO acc[] array -> 0 spills.
// Launch: grid(g128.block_total), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r16_small_m_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 128;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 128;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 128;
        }
    }

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_tmp[M_UNROLL][16];
    for (int i = tid; i < n_tok * 16; i += 256) {
        s_tmp[i >> 4][i & 15] = tmp_h[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 1;   // 0..15
    const int k_half = lane & 1;         // 0 or 1 -> 8 bf16 = 16 B
    const int k_base = k_half << 3;      // 0 or 8
    const int o = o_base + (warp << 4) + row_in_warp;

    uint4 b_raw = {0u, 0u, 0u, 0u};
    if (o < out_dim) {
        b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 16u + (size_t) k_base);
    }
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        float acc = 0.0f;
        if (t < n_tok) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base + 4]);
            acc = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                  fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                  fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                  fmaf(t1.z, b67.x, t1.w * b67.y)))))));
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (t < n_tok && k_half == 0 && o < out_dim) {
            if constexpr (Y_BF16) {
                uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                bf16_add_inplace(&yb[(size_t) t * (size_t) y_ld + (size_t) o], acc);
            } else {
                y_h[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
            }
        }
    }
}

// Fast BF16 B kernel (M <= 8, rank == 32):
//   UNTRANSPOSED bf16 B[out_dim][32] (64 B/row): 4 lanes/row (row = lane >> 2, k = lane & 3),
//   issuing 1x LDG.128 at lane*16 bytes = 512 B 100% coalesced per warp + 2x __shfl_xor_sync.
//   Supports 1..3 fused output hooks in ONE launch; all M_UNROLL accumulators in pure registers (0 spills).
// Launch: grid(grp.block_off[n_hooks]), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r32_small_m_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }

    const int tid = threadIdx.x;
    __shared__ float s_tmp[M_UNROLL][32];
    for (int i = tid; i < n_tok * 32; i += 256) {
        s_tmp[i >> 5][i & 31] = tmp_h[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 2;   // 0..7
    const int k_quarter = lane & 3;      // 0..3 -> 8 bf16 = 16 B
    const int k_base = k_quarter << 3;   // 0, 8, 16, 24
    const int o = o_base + (warp << 3) + row_in_warp;

    uint4 b_raw = {0u, 0u, 0u, 0u};
    if (o < out_dim) {
        b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 32u + (size_t) k_base);
    }
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    float acc[M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        if (t < n_tok) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base + 4]);
            acc[t] = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                     fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                     fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                     fmaf(t1.z, b67.x, t1.w * b67.y)))))));
        } else {
            acc[t] = 0.0f;
        }
    }
    // Uniform warp-wide quarter-warp reduction (all 32 lanes participate -> 0 divergence!)
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 2);
    }
    if (k_quarter == 0 && o < out_dim) {
        #pragma unroll
        for (int t = 0; t < M_UNROLL; ++t) {
            if (t < n_tok) {
                if constexpr (Y_BF16) {
                    uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                    bf16_add_inplace(&yb[(size_t) t * (size_t) y_ld + (size_t) o], acc[t]);
                } else {
                    y_h[(size_t) t * (size_t) y_ld + (size_t) o] += acc[t];
                }
            }
        }
    }
}

// Fast BF16 B MMA kernel (M >= 9, rank % 16 == 0, sm_80+):
//   Native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 directly on UNTRANSPOSED bf16 B[out_dim][rank]!
//   Tile: BM=32 tokens (2 MMA M-tiles/warp for 2x weight reuse), BN=64 out_dim (8 warps x 8 cols), BK=16.
//   Stride-12 uint32 SMEM -> 0 bank conflicts on all MMA fragment reads.
// Launch: grid(grp.block_off[n_hooks], (n_tok + 31) / 32), block(256)
template <bool Y_BF16 = false>
__global__ void lora_b_bf16_mma_add_kernel(LoraGroupB grp, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int rank = grp.rank0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2; rank = grp.rank2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1; rank = grp.rank1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }
    const int m_base = blockIdx.y * 32;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ uint32_t s_tmp[32][12];
    __shared__ uint32_t s_b[64][12];

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int tm = tid >> 3;           // 0..31 (32 rows of s_tmp)
    const int tk = tid & 7;            // 0..7  (8 uint32 = 16 bf16)
    const int br = tid >> 2;           // 0..63 (64 rows of s_b)
    const int bk = (tid & 3) * 2;      // 0, 2, 4, 6 (2 uint32 = 4 bf16 = 8 B)

    for (int k0 = 0; k0 < rank; k0 += 16) {
        if (m_base + tm < n_tok) {
            const float2 v = *reinterpret_cast<const float2*>(tmp_h + (size_t) (m_base + tm) * (size_t) rank + k0 + tk * 2);
            s_tmp[tm][tk] = f32x2_to_bf16x2_u32(v.x, v.y);
        } else {
            s_tmp[tm][tk] = 0u;
        }
        if (o_base + br < out_dim) {
            const uint2 v = *reinterpret_cast<const uint2*>(b_mat + (size_t) (o_base + br) * (size_t) rank + k0 + bk * 2);
            s_b[br][bk]     = v.x;
            s_b[br][bk + 1] = v.y;
        } else {
            s_b[br][bk]     = 0u;
            s_b[br][bk + 1] = 0u;
        }
        __syncthreads();

        const uint32_t b0 = s_b[warp * 8 + g][t];
        const uint32_t b1 = s_b[warp * 8 + g][t + 4];
        // Tile 0: m_base + [0..15]
        {
            const uint32_t a0 = s_tmp[g][t];
            const uint32_t a1 = s_tmp[g + 8][t];
            const uint32_t a2 = s_tmp[g][t + 4];
            const uint32_t a3 = s_tmp[g + 8][t + 4];
            mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0, b1);
        }
        // Tile 1: m_base + [16..31]
        {
            const uint32_t a0 = s_tmp[16 + g][t];
            const uint32_t a1 = s_tmp[24 + g][t];
            const uint32_t a2 = s_tmp[16 + g][t + 4];
            const uint32_t a3 = s_tmp[24 + g][t + 4];
            mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int o0 = o_base + warp * 8 + t * 2;
    const bool o0_ok = (o0 < out_dim);
    const bool o1_ok = (o0 + 1 < out_dim);
    const int r0 = m_base + g;
    const int r1 = m_base + g + 8;
    const int r2 = m_base + 16 + g;
    const int r3 = m_base + 24 + g;
    if constexpr (Y_BF16) {
        uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
        auto add_bf16_pair = [&](int row, float v0, float v1) {
            if (row < n_tok) {
                uint16_t* const p = yb + (size_t) row * (size_t) y_ld + (size_t) o0;
                if (o0_ok && o1_ok && (((uintptr_t) p) & 3u) == 0u) {
                    const float2 cur = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(p));
                    *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2_u32(cur.x + v0, cur.y + v1);
                } else {
                    if (o0_ok) bf16_add_inplace(p, v0);
                    if (o1_ok) bf16_add_inplace(p + 1, v1);
                }
            }
        };
        add_bf16_pair(r0, d0_0, d0_1);
        add_bf16_pair(r1, d0_2, d0_3);
        add_bf16_pair(r2, d1_0, d1_1);
        add_bf16_pair(r3, d1_2, d1_3);
    } else {
        if (r0 < n_tok) {
            if (o0_ok) y_h[(size_t) r0 * (size_t) y_ld + (size_t) o0]     += d0_0;
            if (o1_ok) y_h[(size_t) r0 * (size_t) y_ld + (size_t) o0 + 1] += d0_1;
        }
        if (r1 < n_tok) {
            if (o0_ok) y_h[(size_t) r1 * (size_t) y_ld + (size_t) o0]     += d0_2;
            if (o1_ok) y_h[(size_t) r1 * (size_t) y_ld + (size_t) o0 + 1] += d0_3;
        }
        if (r2 < n_tok) {
            if (o0_ok) y_h[(size_t) r2 * (size_t) y_ld + (size_t) o0]     += d1_0;
            if (o1_ok) y_h[(size_t) r2 * (size_t) y_ld + (size_t) o0 + 1] += d1_1;
        }
        if (r3 < n_tok) {
            if (o0_ok) y_h[(size_t) r3 * (size_t) y_ld + (size_t) o0]     += d1_2;
            if (o1_ok) y_h[(size_t) r3 * (size_t) y_ld + (size_t) o0 + 1] += d1_3;
        }
    }
#else
    (void) grp; (void) n_tok;
#endif
}

// Generic BF16 B fallback (arbitrary rank != 32 at M <= 8, rank % 16 != 0, or < sm_80)
// Launch: grid(grp.block_off[n_hooks], n_tok), block(256)
template <bool Y_BF16 = false>
__global__ void lora_b_bf16_generic_add_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int rank = grp.rank0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2; rank = grp.rank2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1; rank = grp.rank1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }
    const float* tr = tmp_h + (size_t) tok * (size_t) rank;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 2;
    const int k_quarter = lane & 3;
    const int o = o_base + (warp << 3) + row_in_warp;

    float acc = 0.0f;
    if (o < out_dim) {
        const __nv_bfloat16* br = b_mat + (size_t) o * (size_t) rank;
        for (int r = k_quarter; r < rank; r += 4) {
            acc = fmaf(tr[r], __bfloat162float(br[r]), acc);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k_quarter == 0 && o < out_dim) {
        if constexpr (Y_BF16) {
            uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
            bf16_add_inplace(&yb[(size_t) tok * (size_t) y_ld + (size_t) o], acc);
        } else {
            y_h[(size_t) tok * (size_t) y_ld + (size_t) o] += acc;
        }
    }
}

template <LoraActKind Act>
static void launch_lora_a_bf16_group(const void* x, int x_ld, const LoraGroupA& grp, int in_dim,
                                     int n_tok, int dev, cudaStream_t cs) {
    if (grp.n_hooks <= 0 || n_tok <= 0) return;
    if (n_tok <= 1) {
        lora_a_bf16_small_m_kernel<Act, 1><<<dim3((unsigned) grp.r_total, 1u), 256, 0, cs>>>(
            x, x_ld, grp, in_dim, n_tok);
    } else if (n_tok <= 4) {
        lora_a_bf16_small_m_kernel<Act, 4><<<dim3((unsigned) grp.r_total, 1u), 256, 0, cs>>>(
            x, x_ld, grp, in_dim, n_tok);
    } else if (n_tok <= 64 || device_cc_for(dev) < 80 || in_dim < 16) {
        const dim3 grid((unsigned) grp.r_total, (unsigned) ((n_tok + 7) / 8));
        lora_a_bf16_small_m_kernel<Act, 8><<<grid, 256, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
    } else {
        const bool all_r8 = (grp.rank0 == 8) &&
                            (grp.n_hooks < 2 || grp.rank1 == 8) &&
                            (grp.n_hooks < 3 || grp.rank2 == 8);
        if (all_r8) {
            const dim3 grid((unsigned) grp.n_hooks, (unsigned) ((n_tok + 15) / 16));
            lora_a_bf16_mma_r8_kernel<Act><<<grid, 64, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
        } else {
            const dim3 grid((unsigned) grp.tile_total, (unsigned) ((n_tok + 15) / 16));
            lora_a_bf16_mma_kernel<Act><<<grid, 128, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
        }
    }
}

template <bool Y_BF16 = false>
static void launch_lora_b_bf16_group(const LoraGroupB& grp, int n_tok, int dev, cudaStream_t cs) {
    if (grp.n_hooks <= 0 || n_tok <= 0) return;
    bool all_r8  = (grp.rank0 == 8);
    bool all_r16 = (grp.rank0 == 16);
    bool all_r32 = (grp.rank0 == 32);
    bool all_r_mult16 = ((grp.rank0 & 15) == 0);
    if (grp.n_hooks > 1) {
        if (grp.rank1 != 8)  all_r8  = false;
        if (grp.rank1 != 16) all_r16 = false;
        if (grp.rank1 != 32) all_r32 = false;
        if ((grp.rank1 & 15) != 0) all_r_mult16 = false;
    }
    if (grp.n_hooks > 2) {
        if (grp.rank2 != 8)  all_r8  = false;
        if (grp.rank2 != 16) all_r16 = false;
        if (grp.rank2 != 32) all_r32 = false;
        if ((grp.rank2 & 15) != 0) all_r_mult16 = false;
    }
    if (all_r8) {
        LoraGroupB g256 = grp;
        g256.block_off1 = (grp.out0 + 255) / 256;
        g256.block_off2 = g256.block_off1 + (grp.n_hooks > 1 ? (grp.out1 + 255) / 256 : 0);
        g256.block_total = g256.block_off2 + (grp.n_hooks > 2 ? (grp.out2 + 255) / 256 : 0);
        if (n_tok <= 1) {
            lora_b_bf16_r8_kernel<1, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r8_kernel<4, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else if (n_tok <= 8) {
            lora_b_bf16_r8_kernel<8, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else {
            const dim3 grid((unsigned) g256.block_total, (unsigned) ((n_tok + 15) / 16));
            lora_b_bf16_r8_kernel<16, Y_BF16><<<grid, 256, 0, cs>>>(g256, n_tok);
        }
    } else if (n_tok <= 8 && all_r16) {
        LoraGroupB g128 = grp;
        g128.block_off1 = (grp.out0 + 127) / 128;
        g128.block_off2 = g128.block_off1 + (grp.n_hooks > 1 ? (grp.out1 + 127) / 128 : 0);
        g128.block_total = g128.block_off2 + (grp.n_hooks > 2 ? (grp.out2 + 127) / 128 : 0);
        if (n_tok <= 1) {
            lora_b_bf16_r16_small_m_kernel<1, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r16_small_m_kernel<4, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        } else {
            lora_b_bf16_r16_small_m_kernel<8, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        }
    } else if (n_tok <= 8 && all_r32) {
        if (n_tok <= 1) {
            lora_b_bf16_r32_small_m_kernel<1, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r32_small_m_kernel<4, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        } else {
            lora_b_bf16_r32_small_m_kernel<8, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        }
    } else if (n_tok >= 9 && all_r_mult16 && device_cc_for(dev) >= 80) {
        const dim3 grid((unsigned) grp.block_total, (unsigned) ((n_tok + 31) / 32));
        lora_b_bf16_mma_add_kernel<Y_BF16><<<grid, 256, 0, cs>>>(grp, n_tok);
    } else {
        const dim3 grid((unsigned) grp.block_total, (unsigned) n_tok);
        lora_b_bf16_generic_add_kernel<Y_BF16><<<grid, 256, 0, cs>>>(grp, n_tok);
    }
}


struct StageLoraState {
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
    size_t merged_count = 0;
    size_t online_count = 0;
    bool prepared = false;
    std::vector<uint8_t> merged_mask;        // [n_layers * LoopTarget::kCount]: 0=unmerged, 1=gpu-merged, 2=premerged
    std::vector<const void*> merged_ptrs;
    std::vector<const void*> premerged_ptrs;
    std::vector<uint8_t> prepared_layers;    // [n_layers]: 1 if stage prepare finished for layer
    std::map<std::pair<int64_t, int>, bool> online_hooks;
};

static std::mutex g_stage_mu;
static std::map<int, StageLoraState> g_stage_states;

static void clear_premerged_dev_locked(int dev) {
    for (auto it = g_premerged_keys.begin(); it != g_premerged_keys.end(); ) {
        if (std::get<0>(*it) == dev) it = g_premerged_keys.erase(it);
        else ++it;
    }
    for (auto it = g_premerged_ptrs.begin(); it != g_premerged_ptrs.end(); ) {
        if (std::get<0>(it->first) == dev) it = g_premerged_ptrs.erase(it);
        else ++it;
    }
    auto sit = g_stage_states.find(dev);
    if (sit != g_stage_states.end()) {
        auto& st = sit->second;
        bool any_cleared = false;
        for (uint8_t& flag : st.merged_mask) {
            if (flag == 2u) {
                flag = 0u;
                any_cleared = true;
            }
        }
        if (!st.premerged_ptrs.empty()) {
            for (const void* p : st.premerged_ptrs) {
                st.merged_ptrs.erase(std::remove(st.merged_ptrs.begin(), st.merged_ptrs.end(), p), st.merged_ptrs.end());
            }
            st.premerged_ptrs.clear();
            any_cleared = true;
        }
        if (any_cleared) {
            st.prepared_layers.clear();
            st.prepared = false;
        }
    }
}

static bool is_premerged_dev(int dev, int64_t layer, int tgt) {
    std::lock_guard<std::mutex> lk(g_premerged_mu);
    return g_premerged_keys.count(std::make_tuple(dev, layer, tgt)) != 0;
}

}  // namespace
}  // namespace strata::kernels

namespace strata::agx::decode {

bool lora_load_agx(const std::string& spec, const strata::kernels::LoraGeometrySpec& geo,
                   std::string& summary, std::string& err) {
    namespace pl = strata::kernels::peft_lora;
    std::string path;
    float user_scale = 1.0f;
    if (!pl::parse_lora_spec(spec, path, user_scale, err)) return false;
    pl::PeftLoraBundle bundle;
    if (!pl::load_peft_lora_host(path, user_scale, geo.n_layers, strata::kernels::kMaxRank, bundle, err, &geo)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
        strata::kernels::g_host_lora_bundle = std::move(bundle);
        strata::kernels::g_host_bundle_loaded = true;
        strata::kernels::g_has_single_pass_lora = true;
        strata::kernels::g_lora_n_layers = geo.n_layers;
        strata::kernels::g_premerged_keys.clear();
        strata::kernels::g_premerged_ptrs.clear();
        strata::kernels::g_stage_states.clear();
    }
    const auto& b = strata::kernels::g_host_lora_bundle;
    const int hooks = static_cast<int>(b.matrices.size());
    char buf[384];
    if (b.skipped_tensors > 0) {
        std::snprintf(buf, sizeof buf,
                      "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora skipped=%d (%s)",
                      hooks, b.config_r, b.config_alpha, user_scale, b.skipped_tensors, b.first_skipped.c_str());
    } else {
        std::snprintf(buf, sizeof buf,
                      "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora",
                      hooks, b.config_r, b.config_alpha, user_scale);
    }
    summary = buf;
    return true;
}

bool lora_has_single_pass_agx() noexcept {
    return strata::kernels::g_has_single_pass_lora && strata::kernels::g_host_bundle_loaded;
}

int64_t lora_n_layers_agx() noexcept {
    return strata::kernels::g_lora_n_layers;
}

bool lora_static_merge_promote_q8_on() {
    return strata::agx::decode_env::lora_static_merge_promote_q8();
}

bool lora_static_merge_q8_on() {
    return strata::agx::decode_env::lora_static_merge_q8();
}

bool lora_fast_bf16_on() {
    return strata::agx::decode_env::lora_fast_bf16();
}

bool lora_host_matrix_view(int64_t layer, strata::kernels::LoopTarget target, int in_dim,
                           int out_dim, const float** a_out, const float** b_eff_out,
                           int* rank_out) {
    if (!strata::kernels::g_host_bundle_loaded || !strata::kernels::g_has_single_pass_lora) return false;
    if (layer < 0 || layer >= strata::kernels::g_lora_n_layers || in_dim <= 0 || out_dim <= 0) return false;
    const int tgt = static_cast<int>(target);
    for (const auto& m : strata::kernels::g_host_lora_bundle.matrices) {
        if (m.layer == layer && static_cast<int>(m.target) == tgt &&
            m.in_dim == in_dim && m.out_dim == out_dim &&
            m.rank > 0 && m.rank <= strata::kernels::kMaxRank &&
            m.a.size() == static_cast<size_t>(m.rank) * static_cast<size_t>(m.in_dim) &&
            m.b_eff.size() == static_cast<size_t>(m.out_dim) * static_cast<size_t>(m.rank)) {
            if (a_out != nullptr) *a_out = m.a.data();
            if (b_eff_out != nullptr) *b_eff_out = m.b_eff.data();
            if (rank_out != nullptr) *rank_out = m.rank;
            return true;
        }
    }
    return false;
}

void lora_mark_premerged(int dev, int64_t layer, strata::kernels::LoopTarget target,
                         const void* dev_ptr) {
    if (dev < 0 || dev >= 64 || !strata::kernels::g_has_single_pass_lora) return;
    if (layer < 0 || layer >= strata::kernels::g_lora_n_layers) return;
    const int ti = static_cast<int>(target);
    const size_t n_tgt = static_cast<size_t>(strata::kernels::LoopTarget::kCount);
    if (ti < 0 || ti >= static_cast<int>(n_tgt)) return;
    std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
    const auto key = std::make_tuple(dev, layer, ti);
    strata::kernels::g_premerged_keys.insert(key);
    if (dev_ptr != nullptr) strata::kernels::g_premerged_ptrs[key].push_back(dev_ptr);
    auto& st = strata::kernels::g_stage_states[dev];
    const size_t total_slots = static_cast<size_t>(strata::kernels::g_lora_n_layers) * n_tgt;
    if (st.merged_mask.size() < total_slots) st.merged_mask.resize(total_slots, 0u);
    st.merged_mask[static_cast<size_t>(layer) * n_tgt + static_cast<size_t>(ti)] = 2u;
    if (dev_ptr != nullptr) {
        if (std::find(st.merged_ptrs.begin(), st.merged_ptrs.end(), dev_ptr) == st.merged_ptrs.end()) {
            st.merged_ptrs.push_back(dev_ptr);
        }
        if (std::find(st.premerged_ptrs.begin(), st.premerged_ptrs.end(), dev_ptr) == st.premerged_ptrs.end()) {
            st.premerged_ptrs.push_back(dev_ptr);
        }
    }
}

void lora_clear_premerged_device(int dev) {
    std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
    strata::kernels::clear_premerged_dev_locked(dev);
}

void lora_static_merge_q8_launch(uint8_t* q8_data, const uint16_t* bf16_src,
                                 uint16_t* bf16_mut, const float* a, const float* b_eff,
                                 int in_dim, int out_dim, int rank, void* stream) {
    if (q8_data == nullptr || a == nullptr || b_eff == nullptr || in_dim <= 0 || out_dim <= 0 || rank <= 0) return;
    strata::kernels::lora_static_merge_q8_kernel<<<static_cast<unsigned>(out_dim), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q8_data, nullptr, nullptr, bf16_mut, bf16_src, a, b_eff, in_dim, out_dim, rank);
}

void lora_static_merge_bf16_launch(uint16_t* bf16_data, const float* a, const float* b_eff,
                                   int in_dim, int out_dim, int rank, void* stream) {
    if (bf16_data == nullptr || a == nullptr || b_eff == nullptr || in_dim <= 0 || out_dim <= 0 || rank <= 0) return;
    strata::kernels::lora_static_merge_bf16_kernel<<<static_cast<unsigned>(out_dim), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        bf16_data, a, b_eff, in_dim, out_dim, rank);
}

bool lora_prepare_stage_agx(int64_t layer_lo, int64_t layer_hi,
                            const strata::kernels::LoraWeightTargetDesc* targets,
                            size_t n_targets, std::string& err) {
    if (!strata::kernels::g_has_single_pass_lora || !strata::kernels::g_host_bundle_loaded) return true;
    const bool do_merge = lora_static_merge_q8_on();
    const bool do_bf16 = lora_fast_bf16_on();
    if (!do_merge && !do_bf16) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora_prepare_stage_agx: cudaGetDevice failed";
        return false;
    }
    const int64_t lo = std::max<int64_t>(0, layer_lo);
    const int64_t hi = (layer_hi < 0)
                           ? strata::kernels::g_lora_n_layers
                           : std::min<int64_t>(strata::kernels::g_lora_n_layers, layer_hi);
    if (lo >= hi) return true;
    const size_t n_tgt = static_cast<size_t>(strata::kernels::LoopTarget::kCount);
    const size_t total_slots = static_cast<size_t>(strata::kernels::g_lora_n_layers) * n_tgt;

    struct MergeItem {
        size_t idx = 0;
        const strata::kernels::peft_lora::PeftLoraMatrix* m = nullptr;
        strata::kernels::LoraWeightTargetDesc td{};
        bool is_bf16_only = false;
        int8_t* pk_qs_mut = nullptr;
        __half* pk_d_mut = nullptr;
    };
    std::vector<MergeItem> merge_items;
    int newly_merged_q8 = 0;
    int newly_merged_bf16 = 0;
    int dual_packed = 0;
    int skipped_packed = 0;
    int premerged_q8 = 0;

    {
        std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
        auto& st = strata::kernels::g_stage_states[dev];
        bool all_prepared = st.prepared && st.prepared_layers.size() >= static_cast<size_t>(hi);
        if (all_prepared) {
            for (int64_t l = lo; l < hi; ++l) {
                if (st.prepared_layers[static_cast<size_t>(l)] == 0u) {
                    all_prepared = false;
                    break;
                }
            }
        }
        if (all_prepared) return true;
        if (st.merged_mask.size() < total_slots) st.merged_mask.resize(total_slots, 0u);
        for (int64_t l = lo; l < hi; ++l) {
            for (size_t ti = 0; ti < n_tgt; ++ti) {
                if (st.merged_mask[static_cast<size_t>(l) * n_tgt + ti] == 2u) ++premerged_q8;
            }
        }

        if (do_merge && targets != nullptr && n_targets > 0) {
            std::vector<const strata::kernels::peft_lora::PeftLoraMatrix*> bmap(total_slots, nullptr);
            for (const auto& m : strata::kernels::g_host_lora_bundle.matrices) {
                if (m.layer >= lo && m.layer < hi) {
                    const size_t idx = static_cast<size_t>(m.layer) * n_tgt + static_cast<size_t>(m.target);
                    if (idx < bmap.size()) bmap[idx] = &m;
                }
            }
            std::vector<const void*> batch_ptrs;
            std::vector<uint8_t> batch_idx_seen(total_slots, 0u);
            auto ptr_already_seen = [&](const void* p) -> bool {
                if (p == nullptr) return false;
                for (const void* s : st.merged_ptrs) if (s == p) return true;
                for (const void* s : batch_ptrs) if (s == p) return true;
                return false;
            };
            for (size_t i = 0; i < n_targets; ++i) {
                const auto& td = targets[i];
                if (td.layer < lo || td.layer >= hi) continue;
                const bool is_bf16_only = (td.native_q8_data == nullptr && td.bf16_mut_data != nullptr);
                if (!is_bf16_only && td.native_q8_data == nullptr) continue;
                if (td.in_dim <= 0 || td.out_dim <= 0) continue;
                if (!is_bf16_only && (td.in_dim & 31) != 0) continue;
                const size_t idx = static_cast<size_t>(td.layer) * n_tgt + static_cast<size_t>(td.target);
                if (idx >= total_slots || bmap[idx] == nullptr) continue;
                if (st.merged_mask[idx] != 0u || batch_idx_seen[idx] != 0u) continue;
                const void* key_ptr = is_bf16_only ? td.bf16_mut_data : td.native_q8_data;
                if (ptr_already_seen(key_ptr)) continue;
                if (!is_bf16_only && td.bf16_mut_data != nullptr && ptr_already_seen(td.bf16_mut_data)) continue;
                const auto& m = *bmap[idx];
                if (m.in_dim != td.in_dim || m.out_dim != td.out_dim || m.rank <= 0 || m.rank > strata::kernels::kMaxRank) continue;

                int8_t* pk_qs_mut = nullptr;
                __half* pk_d_mut = nullptr;
                if (is_bf16_only) {
                    const uint64_t expected_bf16_bytes = static_cast<uint64_t>(m.out_dim) * static_cast<uint64_t>(m.in_dim) * sizeof(uint16_t);
                    if (td.native_bytes != 0 && td.native_bytes != expected_bf16_bytes) continue;
                } else {
                    const uint64_t expected_q8_bytes = static_cast<uint64_t>(m.out_dim) * (static_cast<uint64_t>(m.in_dim) / 32u) * 34u;
                    if (td.native_bytes != expected_q8_bytes) continue;
                    const int8_t* pk_qs = nullptr;
                    const void* pk_d = nullptr;
                    int pk_in = 0, pk_out = 0;
                    if (strata::kernels::native_q8_0_packed_lookup(td.native_q8_data, &pk_qs, &pk_d, &pk_in, &pk_out)) {
                        if ((const void*) pk_qs == td.native_q8_data || pk_qs == nullptr || pk_d == nullptr ||
                            pk_in != td.in_dim || pk_out != td.out_dim || ptr_already_seen(pk_qs)) {
                            ++skipped_packed;
                            continue;
                        }
                        pk_qs_mut = const_cast<int8_t*>(pk_qs);
                        pk_d_mut = const_cast<__half*>(static_cast<const __half*>(pk_d));
                    }
                }
                batch_idx_seen[idx] = 1u;
                batch_ptrs.push_back(key_ptr);
                if (!is_bf16_only && td.bf16_mut_data != nullptr) batch_ptrs.push_back(td.bf16_mut_data);
                if (pk_qs_mut != nullptr) batch_ptrs.push_back(pk_qs_mut);
                merge_items.push_back(MergeItem{idx, &m, td, is_bf16_only, pk_qs_mut, pk_d_mut});
            }
        }
    }

    if (!merge_items.empty()) {
        std::vector<strata::core::BootCrcDeviceRange> crc_ranges;
        if (strata::core::boot_weight_crc_enabled()) {
            crc_ranges.reserve(merge_items.size() * 3);
            for (const auto& it : merge_items) {
                if (!it.is_bf16_only) {
                    crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.td.native_q8_data, it.td.native_bytes});
                    if (it.pk_qs_mut != nullptr) {
                        crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.pk_qs_mut, it.td.native_bytes});
                    }
                }
                if (it.td.bf16_mut_data != nullptr) {
                    const uint64_t bf16_bytes = static_cast<uint64_t>(it.m->out_dim) * static_cast<uint64_t>(it.m->in_dim) * sizeof(uint16_t);
                    crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.td.bf16_mut_data, bf16_bytes});
                }
            }
            if (!strata::core::boot_crc_verify_device_ranges(dev, crc_ranges.data(), crc_ranges.size(), err)) {
                return false;
            }
        }
        float* d_a_tmp = nullptr;
        float* d_b_tmp = nullptr;
        size_t a_cap = 0, b_cap = 0;
        auto cleanup_tmps = [&]() {
            if (d_a_tmp) { (void) cudaFree(d_a_tmp); d_a_tmp = nullptr; }
            if (d_b_tmp) { (void) cudaFree(d_b_tmp); d_b_tmp = nullptr; }
        };
        for (const auto& it : merge_items) {
            const auto& m = *it.m;
            const auto& td = it.td;
            const size_t a_bytes = m.a.size() * sizeof(float);
            const size_t b_bytes = m.b_eff.size() * sizeof(float);
            if (a_bytes > a_cap) {
                if (d_a_tmp) (void) cudaFree(d_a_tmp);
                d_a_tmp = nullptr;
                if (cudaMalloc(&d_a_tmp, a_bytes) != cudaSuccess) {
                    cleanup_tmps();
                    err = "lora_prepare_stage_agx: cudaMalloc failed for merge A scratch";
                    return false;
                }
                a_cap = a_bytes;
            }
            if (b_bytes > b_cap) {
                if (d_b_tmp) (void) cudaFree(d_b_tmp);
                d_b_tmp = nullptr;
                if (cudaMalloc(&d_b_tmp, b_bytes) != cudaSuccess) {
                    cleanup_tmps();
                    err = "lora_prepare_stage_agx: cudaMalloc failed for merge B scratch";
                    return false;
                }
                b_cap = b_bytes;
            }
            if (cudaMemcpy(d_a_tmp, m.a.data(), a_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_b_tmp, m.b_eff.data(), b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup_tmps();
                err = "lora_prepare_stage_agx: cudaMemcpy failed for static merge";
                return false;
            }
            if (it.is_bf16_only) {
                strata::kernels::lora_static_merge_bf16_kernel<<<static_cast<unsigned>(m.out_dim), 256, 0, nullptr>>>(
                    static_cast<uint16_t*>(td.bf16_mut_data), d_a_tmp, d_b_tmp, m.in_dim, m.out_dim, m.rank);
            } else {
                strata::kernels::lora_static_merge_q8_kernel<<<static_cast<unsigned>(m.out_dim), 256, 0, nullptr>>>(
                    static_cast<uint8_t*>(td.native_q8_data), it.pk_qs_mut, it.pk_d_mut,
                    static_cast<uint16_t*>(td.bf16_mut_data), static_cast<const uint16_t*>(td.bf16_data),
                    d_a_tmp, d_b_tmp, m.in_dim, m.out_dim, m.rank);
            }
            const cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                cleanup_tmps();
                err = std::string("lora_prepare_stage_agx: merge kernel launch failed: ") + cudaGetErrorString(ke);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
                auto& st = strata::kernels::g_stage_states[dev];
                if (st.merged_mask.size() <= it.idx) st.merged_mask.resize(total_slots, 0u);
                st.merged_mask[it.idx] = 1u;
                if (it.is_bf16_only) {
                    st.merged_ptrs.push_back(td.bf16_mut_data);
                } else {
                    st.merged_ptrs.push_back(td.native_q8_data);
                    if (td.bf16_mut_data != nullptr) st.merged_ptrs.push_back(td.bf16_mut_data);
                    if (it.pk_qs_mut != nullptr) st.merged_ptrs.push_back(it.pk_qs_mut);
                }
            }
            if (it.is_bf16_only) {
                ++newly_merged_bf16;
            } else {
                if (it.pk_qs_mut != nullptr) ++dual_packed;
                ++newly_merged_q8;
            }
        }
        const cudaError_t sync_e = cudaDeviceSynchronize();
        cleanup_tmps();
        if (sync_e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("lora_prepare_stage_agx: merge sync failed: ") + cudaGetErrorString(sync_e);
            return false;
        }
        if (strata::core::boot_weight_crc_enabled() && !crc_ranges.empty()) {
            if (!strata::core::boot_crc_refresh_device_ranges(dev, crc_ranges.data(), crc_ranges.size(), err)) {
                return false;
            }
        }
    }

    int stage_premerged = 0, stage_q8 = 0, stage_bf16 = 0, online_hooks = 0;
    {
        std::lock_guard<std::mutex> lk(strata::kernels::g_premerged_mu);
        auto& st = strata::kernels::g_stage_states[dev];
        st.layer_lo = lo;
        st.layer_hi = hi;
        if (st.prepared_layers.size() < static_cast<size_t>(strata::kernels::g_lora_n_layers)) {
            st.prepared_layers.resize(static_cast<size_t>(strata::kernels::g_lora_n_layers), 0u);
        }
        for (int64_t l = lo; l < hi; ++l) st.prepared_layers[static_cast<size_t>(l)] = 1u;
        st.merged_count = static_cast<size_t>(premerged_q8 + newly_merged_q8 + newly_merged_bf16);
        st.online_count = 0;
        st.prepared = true;
        stage_premerged = premerged_q8;
        stage_q8 = newly_merged_q8;
        stage_bf16 = newly_merged_bf16;
    }
    std::fprintf(stderr,
                 "strata lora: CUDA%d stage [%lld, %lld): premerged_q8=%d static_merged_q8=%d static_merged_bf16=%d "
                 "(dual_packed=%d skipped_packed=%d) online_hooks=%d (f32, 0.00 MiB VRAM)\n",
                 dev, (long long) lo, (long long) hi, stage_premerged, stage_q8, stage_bf16,
                 dual_packed, skipped_packed, online_hooks);
    return true;
}

bool lora_stage_has_online_hooks(int64_t layer_lo, int64_t layer_hi) {
    (void) layer_lo; (void) layer_hi;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    std::lock_guard<std::mutex> lk(strata::kernels::g_stage_mu);
    auto it = strata::kernels::g_stage_states.find(dev);
    return it != strata::kernels::g_stage_states.end() && it->second.online_count > 0;
}

bool lora_any_online_hooks() {
    std::lock_guard<std::mutex> lk(strata::kernels::g_stage_mu);
    for (const auto& kv : strata::kernels::g_stage_states) {
        if (kv.second.online_count > 0) return true;
    }
    return false;
}

bool try_lora_add_agx(const float*, int, float*, int, int, int64_t, strata::kernels::LoopTarget, int, void*) {
    return false;  // Static-merged weights have 0 online tax; online hooks fall through when inactive.
}
void lora_add_bf16_agx(const uint16_t*, int, float*, int, int, int64_t, strata::kernels::LoopTarget, int, void*) {}
void lora_add_pair_agx(const float*, int, float*, int, float*, int, int, int64_t, strata::kernels::LoopTarget, strata::kernels::LoopTarget, int, void*) {}
void lora_add_pair_f16_agx(const uint16_t*, int, float*, int, float*, int, int, int64_t, strata::kernels::LoopTarget, strata::kernels::LoopTarget, int, void*) {}
bool lora_a_pair_precompute_agx(const float*, int, int, int64_t, strata::kernels::LoopTarget, strata::kernels::LoopTarget, int, void*) { return false; }
void lora_b_from_tmp_agx(float*, int, int, int64_t, strata::kernels::LoopTarget, int, int, void*) {}
void lora_add_bf16_out_agx(const float*, int, uint16_t*, int, int, int64_t, strata::kernels::LoopTarget, int, void*) {}
void lora_add_pair_bf16_out_agx(const float*, int, uint16_t*, int, uint16_t*, int, int, int64_t, strata::kernels::LoopTarget, strata::kernels::LoopTarget, int, void*) {}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
