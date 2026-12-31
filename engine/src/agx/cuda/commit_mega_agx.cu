// src/agx/cuda/commit_mega_agx.cu - Single-launch per-GPU stage commit mega-kernel
// (`STRATA_FUSE_COMMIT_MEGA=1`, default 0; 0-ULP FP parity across all 5 commit ranges).
// Compiled without `-use_fast_math`; 32 threads/CTA (`__launch_bounds__(32, 16)`), 0 B SMEM,
// 0 B ptxas local-memory register spills on sm_86/sm_89, CUDA-Graph capture-safe.
// Fuses commit_src mirror (Range A), QSA indexer append (Range D), GDN conv commit (Range B),
// PLE history copy (Range E), and GDN state-only recurrence commit with streaming loads/stores (Range C).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

static_assert(sizeof(CommitMegaParamAgx) + 64 <= 4096,
              "CommitMegaParamAgx + extra args must fit 4096-byte CUDA constant param bank");
static_assert(kMropeSlotStride == 8, "M-RoPE slot record indexing assumes kMropeSlotStride == 8");

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
#define STRATA_CM_GRID_CONST __grid_constant__
#else
#define STRATA_CM_GRID_CONST
#endif

constexpr int kGdnS   = 128;
constexpr int kGdnRg  = 4;
constexpr int kGdnRpg = kGdnS / kGdnRg;  // 32
constexpr int kQsaD   = 128;
constexpr int kQsaR   = 4;
constexpr int kQsaRot = 64;

__device__ __forceinline__ int32_t cm_ld_cv_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__)
    int32_t v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *static_cast<const volatile int32_t*>(ptr);
#endif
}

__device__ __forceinline__ int32_t cm_ld_cg_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float cm_ld_cs_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void cm_st_cs_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float4 cm_ld_cs_v4(const float4* ptr) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void cm_st_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float cm_dot4_fma(float4 s, float4 x) {
    float acc = fmaf(s.x, x.x, 0.0f);
    acc = fmaf(s.y, x.y, acc);
    acc = fmaf(s.z, x.z, acc);
    acc = fmaf(s.w, x.w, acc);
    return acc;
}

// Fast-math PTX twins matching native_qsa_indexer.cu (compiled with --use_fast_math) to 0-ULP.
__device__ __forceinline__ float cm_mul_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a * b;
#endif
}

__device__ __forceinline__ float cm_add_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a + b;
#endif
}

__device__ __forceinline__ float cm_rsqrt_ftz(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ float cm_warp_sum_ftz(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = cm_add_ftz(x, __shfl_xor_sync(0xffffffffu, x, off));
    }
    return x;
}

__device__ __forceinline__ float cm_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ float cm_rcp_ftz(float a) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
#else
    return 1.0f / a;
#endif
}

__device__ __forceinline__ void cm_rope_scaled_angle_fm(
    float theta_extrap, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float attn_factor, int pair, float& cos_out, float& sin_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mag = attn_factor;
    if (ext_factor != 0.0f) {
        const float span = corr_high - corr_low;
        const float denom = span > 0.001f ? span : 0.001f;
        const float y = cm_div_ftz(static_cast<float>(pair) - corr_low, denom);
        const float c = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
        const float mix = (1.0f - c) * ext_factor;
        theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
        mag = mag * (1.0f + 0.1f * __logf(cm_rcp_ftz(freq_scale)));
    }
    cos_out = __cosf(theta) * mag;
    sin_out = __sinf(theta) * mag;
}

// Single-launch 1D heterogeneous stage commit kernel (32 threads = 1 warp/CTA, 0 SMEM, 0 __syncthreads).
template <bool GDN_TRANSPOSED>
__global__ void __launch_bounds__(32, 16)
commit_mega_stage_kernel(const STRATA_CM_GRID_CONST CommitMegaParamAgx p,
                         float theta_scale, const int32_t* __restrict__ mtab,
                         uint32_t off_d, uint32_t off_b, uint32_t off_e, uint32_t off_c) {
    const uint32_t bid  = blockIdx.x;
    const int      lane = static_cast<int>(threadIdx.x);  // 0..31

    // ---- Range A: Mirror mapped commit_src -> device commit_dst ----
    if (bid < off_d) {
        const CommitMegaRunDesc& rd = p.runs[bid];
        int32_t* dst = rd.commit_dst;
        const int32_t* src = rd.commit_src;
        for (int64_t i = lane; i < p.commit_stride; i += 32) {
            dst[i] = cm_ld_cv_i32(src + i);
        }
        return;
    }

    // ---- Range D: QSA indexer tail restore + multi-step append (1 warp, 0 SMEM, 0-ULP) ----
    if (bid < off_b) {
        const CommitMegaQsaEntry& e = p.qsa[bid - off_d];
        const CommitMegaRunDesc& rd = p.runs[e.run_idx];

        if (e.tail_src != nullptr && e.tail_src != e.tail) {
            for (int j = lane; j < (kQsaR - 1) * kQsaD; j += 32) {
                e.tail[j] = e.tail_src[j];
            }
            __syncwarp();
        }

        const float* gamma = p.qsa_wikn[e.qsa_layer];
        const float* raw_base = p.idx_raw_base +
            (static_cast<size_t>(e.qsa_layer) * static_cast<size_t>(p.qsa_layer_rows) +
             static_cast<size_t>(rd.first)) * kQsaD;
        const int32_t* pos_ptr = rd.commit_src + 2;
        const int max_cells = e.max_cells;
        const int n_steps   = rd.ntok;
        const int pair      = lane;  // ROT/2 == 32 == warp width.
        const float pair_pow = __powf(theta_scale, static_cast<float>(pair));

        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            int pos = -1;
            if (lane == 0) pos = cm_ld_cv_i32(pos_ptr + step_idx);
            pos = __shfl_sync(0xffffffffu, pos, 0);

            if (pos >= 0 && pos < max_cells) {
                const float* raw_step = raw_base + static_cast<size_t>(step_idx) * kQsaD;
                const int slot = pos & (kQsaR - 1);
                float inc[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int d = w * 32 + lane;
                    const float v = __half2float(__float2half_rn(raw_step[d]));
                    inc[w] = v;
                    if (slot < kQsaR - 1) {
                        e.tail[slot * kQsaD + d] = v;
                    }
                }

                if (pos == 0 || slot == kQsaR - 1) {
                    float mean_v[4];
                    float psum[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int d = w * 32 + lane;
                        const float incoming = inc[w];
                        float sum = (pos == 0) ? incoming : e.tail[d];
#pragma unroll
                        for (int j = 1; j < kQsaR; ++j) {
                            sum = __fadd_rn(sum, (pos == 0 || j == kQsaR - 1) ? incoming : e.tail[j * kQsaD + d]);
                        }
                        const float m = __fmaf_rn(0.25f, sum, 0.0f);
                        mean_v[w] = m;
                        psum[w] = cm_warp_sum_ftz(cm_mul_ftz(m, m));
                    }

                    // Exact match to native_qsa_indexer.cu 2-pass XOR warp_sum: ((p0 + p2) + (p1 + p3)).
                    const float square_sum = cm_add_ftz(cm_add_ftz(psum[0], psum[2]),
                                                        cm_add_ftz(psum[1], psum[3]));
                    const float scale = cm_rsqrt_ftz(square_sum / static_cast<float>(kQsaD) + p.eps);

                    float val[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int d = w * 32 + lane;
                        val[w] = scale * mean_v[w] * gamma[d];
                    }

                    const int b = pos >> 2;
                    const int rope_pos = (pos == 0) ? 0 : (kQsaR * b);
                    const int rot_p = (pos == 0) ? 0 : strata::kernels::mrope_pos(mtab, rope_pos, pair);
                    const float theta_extrap = static_cast<float>(rot_p) * pair_pow;
                    float cs_c, cs_s;
                    cm_rope_scaled_angle_fm(theta_extrap, p.rope_freq_scale, p.rope_corr_low, p.rope_corr_high,
                                            p.rope_ext_factor, p.rope_attn_factor, pair, cs_c, cs_s);

                    float a = val[0];
                    float z = val[1];
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
                    asm volatile("mov.f32 %0, %1;" : "=f"(a) : "f"(a));
                    asm volatile("mov.f32 %0, %1;" : "=f"(z) : "f"(z));
#endif
                    float zs = z * cs_s;
                    float zc = z * cs_c;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
                    asm volatile("mov.f32 %0, %1;" : "=f"(zs) : "f"(zs));
                    asm volatile("mov.f32 %0, %1;" : "=f"(zc) : "f"(zc));
#endif
                    float y_out[4];
                    y_out[0] = fmaf(a, cs_c, -zs);
                    y_out[1] = fmaf(a, cs_s, zc);
                    y_out[2] = val[2];
                    y_out[3] = val[3];

                    if (e.page_table != nullptr) {
                        const int phys_b = e.page_table[b];
                        if (phys_b >= 0 && (e.total_pages <= 0 || phys_b < e.total_pages)) {
#pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                e.pooled[static_cast<size_t>(phys_b) * kQsaD + (w * 32 + lane)] = y_out[w];
                            }
                        }
                        if (pos == 0) {
#pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                e.dead[w * 32 + lane] = y_out[w];
                            }
                        }
                    } else {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const int d = w * 32 + lane;
                            e.pooled[static_cast<size_t>(b) * kQsaD + d] = y_out[w];
                            if (pos == 0) {
                                e.dead[d] = y_out[w];
                            } else {
                                e.pooled[static_cast<size_t>(b + 1) * kQsaD + d] = e.dead[d];
                            }
                        }
                    }
                    if (lane == 0 && pos != 0) *e.block_pos = rope_pos;
                }
            }
            if (n_steps > 1) __syncwarp();
        }
        return;
    }

    // ---- Range B: GDN conv history commit (d_conv = 4, bit-identical to gdn_conv_commit) ----
    if (bid < off_e) {
        const uint32_t idx_b = bid - off_b;
        const uint32_t n_runs_u = static_cast<uint32_t>(p.n_runs);
        const uint32_t gl = idx_b / n_runs_u;
        const uint32_t ri = idx_b - gl * n_runs_u;
        const CommitMegaRunDesc& rd = p.runs[ri];

        int keep = 0;
        if (lane == 0) keep = cm_ld_cv_i32(rd.commit_src);
        keep = __shfl_sync(0xffffffffu, keep, 0);
        if (keep <= 0) return;

        const int C = p.conv_channels;
        float* hist = rd.gdn_state_base + static_cast<size_t>(gl) * p.gdn_floats + p.gdn_conv_off;
        const float* qkv = p.qkv_base +
            (static_cast<size_t>(gl) * static_cast<size_t>(p.gdn_layer_rows) +
             static_cast<size_t>(rd.first)) * static_cast<size_t>(C);

        for (int c = lane; c < C; c += 32) {
            float seq[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int src = keep + j;
                seq[j] = (src < 3) ? hist[c * 3 + src] : qkv[static_cast<size_t>(src - 3) * C + c];
            }
            hist[c * 3]     = seq[0];
            hist[c * 3 + 1] = seq[1];
            hist[c * 3 + 2] = seq[2];
        }
        return;
    }

    // ---- Range E: PLE history copy_indexed using idx = commit_src[1] ----
    if (bid < off_c) {
        const uint32_t ri = bid - off_e;
        const CommitMegaRunDesc& rd = p.runs[ri];
        int idx = -1;
        if (lane == 0) idx = cm_ld_cv_i32(rd.commit_src + 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        if (idx < 0) return;

        const int64_t hs = p.ple_hist_floats;
        const float* src = p.ple_hist_src + static_cast<size_t>(rd.ple_row_off + idx) * static_cast<size_t>(hs);
        float* dst = rd.ple_hist_dst;
        for (int64_t i = lane; i < hs; i += 32) {
            dst[i] = src[i];
        }
        return;
    }

    // ---- Range C: GDN state commit (DeltaLog 4-byte ring-pointer commit OR dense state-only recurrence) ----
    {
        if (p.gdn_deltalog_mode == 1) {
            if (lane == 0) {
                const uint32_t idx_c = bid - off_c;
                const uint32_t n_runs_u = static_cast<uint32_t>(p.n_runs);
                const uint32_t gl = idx_c / n_runs_u;
                const uint32_t ri = idx_c - gl * n_runs_u;
                const CommitMegaRunDesc& rd = p.runs[ri];
                int32_t keep = cm_ld_cv_i32(rd.commit_src);
                auto* ring = static_cast<GdnDeltaLogLayerL8*>(rd.gdn_deltalog_ring_base) + gl;
                const int32_t max_t = ring->pending_T;
                if (keep < 0) keep = 0;
                if (keep > max_t) keep = max_t;
                int32_t next_h = ring->pending_base + keep;
                if (next_h > p.gdn_deltalog_ring_m) next_h = p.gdn_deltalog_ring_m;
                ring->head_len = next_h;
            }
            return;
        }
        uint32_t rem = bid - off_c;
        const int cg = static_cast<int>(rem & 15u);
        rem >>= 4;
        const uint32_t hv_u = static_cast<uint32_t>(p.h_v);
        const int head = static_cast<int>(rem % hv_u);
        rem /= hv_u;
        const uint32_t n_runs_u = static_cast<uint32_t>(p.n_runs);
        const uint32_t ri = rem % n_runs_u;
        const uint32_t gl = rem / n_runs_u;

        const CommitMegaRunDesc& rd = p.runs[ri];
        int keep = 0;
        if (lane == 0) keep = cm_ld_cv_i32(rd.commit_src);
        keep = __shfl_sync(0xffffffffu, keep, 0);
        if (keep <= 0) return;

        const int h_k       = p.h_k;
        const int h_v       = p.h_v;
        const int C         = p.conv_channels;
        const int qh        = STRATA_GDN_QH(head, h_k, h_v);
        const int qk        = kGdnS * h_k;

        float* state = rd.gdn_state_base + static_cast<size_t>(gl) * p.gdn_floats;

        const size_t row0_off = static_cast<size_t>(gl) * static_cast<size_t>(p.gdn_layer_rows) +
                                static_cast<size_t>(rd.first);
        const float* hbuf   = p.h_base + row0_off * static_cast<size_t>(C);
        const float* gate_g = p.gate_base + row0_off * static_cast<size_t>(h_v);
        const float* beta_g = p.beta_base + row0_off * static_cast<size_t>(h_v);

        if constexpr (GDN_TRANSPOSED) {
            // FP32 transposed S[hv][dv][dk]: 1 warp owns 8 dv rows (cg*8..cg*8+7), each lane owns 4 contiguous dk floats.
            const int dv_base = cg * 8;
            float4* const rows_base = reinterpret_cast<float4*>(
                state + (static_cast<size_t>(head) * kGdnS + static_cast<size_t>(dv_base)) * kGdnS);
            float4 s4[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s4[j] = cm_ld_cs_v4(rows_base + j * (kGdnS / 4) + lane);
            }

            for (int t = 0; t < keep; ++t) {
                float g = 0.0f;
                float b = 0.0f;
                if (lane == 0) {
                    g = __expf(gate_g[static_cast<size_t>(t) * h_v + head]);
                    b = beta_g[static_cast<size_t>(t) * h_v + head];
                }
                g = __shfl_sync(0xffffffffu, g, 0);
                b = __shfl_sync(0xffffffffu, b, 0);

                const float* ht = hbuf + static_cast<size_t>(t) * C;
                const float4 k4 = __ldg(reinterpret_cast<const float4*>(ht + qk + qh * kGdnS) + lane);
                const float* v_base = ht + 2 * qk + head * kGdnS + dv_base;

#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float kv = cm_dot4_fma(s4[j], k4);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, off));
                    }
                    const float v_val = __ldg(v_base + j);
                    const float delta = (v_val - g * kv) * b;
                    s4[j].x = fmaf(g, s4[j].x, k4.x * delta);
                    s4[j].y = fmaf(g, s4[j].y, k4.y * delta);
                    s4[j].z = fmaf(g, s4[j].z, k4.z * delta);
                    s4[j].w = fmaf(g, s4[j].w, k4.w * delta);
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                cm_st_cs_v4(rows_base + j * (kGdnS / 4) + lane, s4[j]);
            }
            return;
        }

        const int col_local = lane & 7;
        const int rg        = lane >> 3;
        const int col       = cg * 8 + col_local;
        float* base  = state + (static_cast<size_t>(rg * kGdnRpg) * h_v + head) * kGdnS + col;
        const size_t row_stride = static_cast<size_t>(h_v) * kGdnS;

        float s[kGdnRpg];
#pragma unroll
        for (int r = 0; r < kGdnRpg; ++r) {
            s[r] = cm_ld_cs_f32(base + static_cast<size_t>(r) * row_stride);
        }

        for (int t = 0; t < keep; ++t) {
            float g = 0.0f;
            float b = 0.0f;
            if (lane == 0) {
                g = __expf(gate_g[static_cast<size_t>(t) * h_v + head]);
                b = beta_g[static_cast<size_t>(t) * h_v + head];
            }
            g = __shfl_sync(0xffffffffu, g, 0);
            b = __shfl_sync(0xffffffffu, b, 0);

            const float* ht   = hbuf + static_cast<size_t>(t) * C;
            const float* k_rg = ht + qk + qh * kGdnS + rg * kGdnRpg;

            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < kGdnRpg; ++r) {
                kv = fmaf(s[r], __ldg(k_rg + r), kv);
            }

            // Strict left-to-right cross-RG sum matching red_kv[0]+red_kv[1]+red_kv[2]+red_kv[3].
            const float k0 = __shfl_sync(0xffffffffu, kv, col_local);
            const float k1 = __shfl_sync(0xffffffffu, kv, col_local + 8);
            const float k2 = __shfl_sync(0xffffffffu, kv, col_local + 16);
            const float k3 = __shfl_sync(0xffffffffu, kv, col_local + 24);
            const float kv_col = ((k0 + k1) + k2) + k3;

            const float v_val = __ldg(ht + 2 * qk + head * kGdnS + col);
            const float delta = (v_val - g * kv_col) * b;

#pragma unroll
            for (int r = 0; r < kGdnRpg; ++r) {
                s[r] = fmaf(g, s[r], __ldg(k_rg + r) * delta);
            }
        }

#pragma unroll
        for (int r = 0; r < kGdnRpg; ++r) {
            cm_st_cs_f32(base + static_cast<size_t>(r) * row_stride, s[r]);
        }
    }
}

__device__ __forceinline__ int32_t cm_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t cm_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

// Exact 1-warp FP32 QSA indexer append helper (shared by Site #7 indirect window append & Site #13 indirect commit).
__device__ __forceinline__ void cm_qsa_append_warp(
    float* __restrict__ tail,
    float* __restrict__ dead,
    float* __restrict__ pooled,
    int32_t* __restrict__ block_pos,
    const int32_t* __restrict__ page_table,
    int32_t total_pages,
    int32_t max_cells,
    const float* __restrict__ gamma,
    const float* __restrict__ raw_base,
    const int32_t* __restrict__ pos_ptr,
    int pos_stride,
    int n_steps,
    float eps,
    float theta_scale,
    float rope_freq_scale,
    float rope_corr_low,
    float rope_corr_high,
    float rope_ext_factor,
    float rope_attn_factor,
    const int32_t* __restrict__ mtab,
    bool cv_pos,
    const int32_t* __restrict__ mrope_delta_ptr = nullptr) {
    const int lane = static_cast<int>(threadIdx.x);
    const int pair = lane;
    const float pair_pow = __powf(theta_scale, static_cast<float>(pair));

    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        int pos = -1;
        if (lane == 0) {
            const int32_t* pp = pos_ptr + static_cast<size_t>(step_idx) * static_cast<size_t>(pos_stride);
            pos = cv_pos ? cm_ld_cv_i32(pp) : *pp;
        }
        pos = __shfl_sync(0xffffffffu, pos, 0);

        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw_base + static_cast<size_t>(step_idx) * kQsaD;
            const int slot = pos & (kQsaR - 1);
            float inc[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int d = w * 32 + lane;
                const float v = __half2float(__float2half_rn(raw_step[d]));
                inc[w] = v;
                if (slot < kQsaR - 1) {
                    tail[slot * kQsaD + d] = v;
                }
            }

            if (pos == 0 || slot == kQsaR - 1) {
                float mean_v[4];
                float psum[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int d = w * 32 + lane;
                    const float incoming = inc[w];
                    float sum = (pos == 0) ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < kQsaR; ++j) {
                        sum = __fadd_rn(sum, (pos == 0 || j == kQsaR - 1) ? incoming : tail[j * kQsaD + d]);
                    }
                    const float m = __fmaf_rn(0.25f, sum, 0.0f);
                    mean_v[w] = m;
                    psum[w] = cm_warp_sum_ftz(cm_mul_ftz(m, m));
                }

                const float square_sum = cm_add_ftz(cm_add_ftz(psum[0], psum[2]),
                                                    cm_add_ftz(psum[1], psum[3]));
                const float scale = cm_rsqrt_ftz(square_sum / static_cast<float>(kQsaD) + eps);

                float val[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int d = w * 32 + lane;
                    val[w] = scale * mean_v[w] * gamma[d];
                }

                const int b = pos >> 2;
                const int block_cell = kQsaR * b;
                int rot_p = 0;
                if (pos != 0) {
                    if (mtab != nullptr) {
                        rot_p = strata::kernels::mrope_pos(mtab, block_cell, pair);
                    } else if (mrope_delta_ptr != nullptr) {
                        int md = 0;
                        int bc = -1;
                        if (lane == 0) {
                            md = cm_ld_cg_s32(mrope_delta_ptr);
                            bc = cm_ld_cg_s32(mrope_delta_ptr + 1);
                        }
                        md = __shfl_sync(0xffffffffu, md, 0);
                        bc = __shfl_sync(0xffffffffu, bc, 0);
                        if (bc >= 0 && block_cell == bc) {
                            int b_axis = 0;
                            if (lane < 3) b_axis = cm_ld_cg_s32(mrope_delta_ptr + 2 + lane);
                            rot_p = __shfl_sync(0xffffffffu, b_axis, pair % 3);
                        } else {
                            rot_p = block_cell + md;
                        }
                    } else {
                        rot_p = block_cell;
                    }
                }
                const float theta_extrap = static_cast<float>(rot_p) * pair_pow;
                float cs_c, cs_s;
                cm_rope_scaled_angle_fm(theta_extrap, rope_freq_scale, rope_corr_low, rope_corr_high,
                                        rope_ext_factor, rope_attn_factor, pair, cs_c, cs_s);

                float a = val[0];
                float z = val[1];
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
                asm volatile("mov.f32 %0, %1;" : "=f"(a) : "f"(a));
                asm volatile("mov.f32 %0, %1;" : "=f"(z) : "f"(z));
#endif
                float zs = z * cs_s;
                float zc = z * cs_c;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
                asm volatile("mov.f32 %0, %1;" : "=f"(zs) : "f"(zs));
                asm volatile("mov.f32 %0, %1;" : "=f"(zc) : "f"(zc));
#endif
                float y_out[4];
                y_out[0] = fmaf(a, cs_c, -zs);
                y_out[1] = fmaf(a, cs_s, zc);
                y_out[2] = val[2];
                y_out[3] = val[3];

                if (page_table != nullptr) {
                    const int phys_b = page_table[b];
                    if (phys_b >= 0 && (total_pages <= 0 || phys_b < total_pages)) {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            pooled[static_cast<size_t>(phys_b) * kQsaD + (w * 32 + lane)] = y_out[w];
                        }
                    }
                    if (pos == 0) {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            dead[w * 32 + lane] = y_out[w];
                        }
                    }
                } else {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int d = w * 32 + lane;
                        pooled[static_cast<size_t>(b) * kQsaD + d] = y_out[w];
                        if (pos == 0) {
                            dead[d] = y_out[w];
                        } else {
                            pooled[static_cast<size_t>(b + 1) * kQsaD + d] = dead[d];
                        }
                    }
                }
                if (lane == 0 && pos != 0) *block_pos = block_cell;
            }
        }
        if (n_steps > 1) __syncwarp();
    }
}

// Site #7 (paged & unpaged FP32 exact): indirect QSA indexer append in record_window.
__global__ void __launch_bounds__(32, 16)
qsa_indexer_append_fp32_indirect_kernel(
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int qi_l,
    const float* __restrict__ raw,
    const int32_t* __restrict__ pos,
    int pos_stride,
    const float* __restrict__ gamma,
    float eps,
    float theta_scale,
    float rope_freq_scale,
    float rope_corr_low,
    float rope_corr_high,
    float rope_ext_factor,
    float rope_attn_factor,
    const int32_t* __restrict__ mtab,
    const int32_t* __restrict__ mdelta_base) {
    const int ri = static_cast<int>(blockIdx.x);
    if (ri >= cm_ind_ld_i32(&d_desc->n_runs)) return;
    const int b     = cm_ind_ld_i8(d_desc->run_slot, ri);
    const int first = cm_ind_ld_i8(d_desc->run_first, ri);
    const int ntok  = cm_ind_ld_i8(d_desc->run_ntok, ri);
    if (qi_l < 0 || qi_l >= d_tbl->n_qsa_stage || b < 0 || b >= d_tbl->n_slots || first < 0 || ntok <= 0) return;
    const auto& ql = d_tbl->qsa[qi_l];
    float* tail = ql.idx_tail[b];
    float* dead = ql.idx_dead[b];
    float* pooled = ql.idx_pooled[b];
    int32_t* block_pos = ql.idx_block_pos[b];
    if (!tail || !dead || !pooled || !block_pos) return;
    const int32_t* mdelta_ptr =
        (mdelta_base != nullptr && b < kMropeMaxSlots)
            ? (mdelta_base + (static_cast<size_t>(b) << 3))
            : nullptr;
    cm_qsa_append_warp(tail, dead, pooled, block_pos, ql.page_table[b], ql.total_pages[b],
                       ql.max_cells[b], gamma, raw + static_cast<size_t>(first) * kQsaD,
                       pos + static_cast<size_t>(first) * static_cast<size_t>(pos_stride),
                       pos_stride, ntok, eps, theta_scale, rope_freq_scale, rope_corr_low,
                       rope_corr_high, rope_ext_factor, rope_attn_factor, mtab, false, mdelta_ptr);
}

// Sites #13 & #14: indirect deferred stage commit mega-kernel reading IndirectSlotMapDesc[g][buf]
// from device VRAM via cached __ldg and resolving gdn_deltalog_ring[b] / gdn_state_base[b] / qsa / ple dynamically.
template <bool GDN_TRANSPOSED>
__global__ void __launch_bounds__(32, 16)
commit_mega_indirect_kernel(const STRATA_CM_GRID_CONST IndirectCommitMegaParamAgx p,
                            const IndirectSlotMapDesc* __restrict__ d_desc,
                            const IndirectSlotTableDev* __restrict__ d_tbl,
                            float theta_scale, const int32_t* __restrict__ mtab,
                            const int32_t* __restrict__ mdelta_base,
                            uint32_t off_d, uint32_t off_b, uint32_t off_e, uint32_t off_c) {
    const uint32_t bid  = blockIdx.x;
    const int      lane = static_cast<int>(threadIdx.x);
    const int n_runs = cm_ind_ld_i32(&d_desc->n_runs);
    const uint32_t max_runs_u = static_cast<uint32_t>(p.max_runs);

    // ---- Range A: Mirror mapped commit_src[b] -> device commit_dst[b] ----
    if (bid < off_d) {
        const int ri = static_cast<int>(bid);
        if (ri >= n_runs) return;
        const int b = cm_ind_ld_i8(d_desc->run_slot, ri);
        if (b < 0 || b >= d_tbl->n_slots) return;
        int32_t* dst = p.commit_dst_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
        const int32_t* src = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
        for (int64_t i = lane; i < p.commit_stride; i += 32) {
            dst[i] = cm_ld_cv_i32(src + i);
        }
        return;
    }

    // ---- Range D: FP32 QSA indexer tail restore + multi-step append ----
    if (bid < off_b) {
        const uint32_t idx_d = bid - off_d;
        const uint32_t ql = idx_d / max_runs_u;
        const int ri = static_cast<int>(idx_d - ql * max_runs_u);
        if (ri >= n_runs || static_cast<int>(ql) >= p.n_qsa || static_cast<int>(ql) >= d_tbl->n_qsa_stage) return;
        const int b     = cm_ind_ld_i8(d_desc->run_slot, ri);
        const int first = cm_ind_ld_i8(d_desc->run_first, ri);
        const int ntok  = cm_ind_ld_i8(d_desc->run_ntok, ri);
        if (b < 0 || b >= d_tbl->n_slots || first < 0 || ntok <= 0 ||
            static_cast<int64_t>(2 + ntok) > p.commit_stride) return;

        const auto& qs = d_tbl->qsa[ql];
        float* tail = qs.idx_tail[b];
        float* dead = qs.idx_dead[b];
        float* pooled = qs.idx_pooled[b];
        int32_t* block_pos = qs.idx_block_pos[b];
        if (!tail || !dead || !pooled || !block_pos) return;

        if (p.tail_snap_b != nullptr) {
            const size_t ts = static_cast<size_t>((kQsaR - 1) * kQsaD);
            const float* tail_src = p.tail_snap_b +
                (static_cast<size_t>(b) * static_cast<size_t>(p.nQ_b) + static_cast<size_t>(ql)) * ts;
            if (tail_src != tail) {
                for (int j = lane; j < (kQsaR - 1) * kQsaD; j += 32) tail[j] = tail_src[j];
                __syncwarp();
            }
        }

        const float* raw_base = p.idx_raw_base +
            (static_cast<size_t>(ql) * static_cast<size_t>(p.qsa_layer_rows) +
             static_cast<size_t>(first)) * kQsaD;
        const int32_t* pos_ptr = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride) + 2;
        const int32_t* mdelta_ptr =
            (mdelta_base != nullptr && b < kMropeMaxSlots)
                ? (mdelta_base + (static_cast<size_t>(b) << 3))
                : nullptr;
        cm_qsa_append_warp(tail, dead, pooled, block_pos, qs.page_table[b], qs.total_pages[b],
                           qs.max_cells[b], p.qsa_wikn[ql], raw_base, pos_ptr, 1, ntok,
                           p.eps, theta_scale, p.rope_freq_scale, p.rope_corr_low, p.rope_corr_high,
                           p.rope_ext_factor, p.rope_attn_factor, mtab, true, mdelta_ptr);
        return;
    }

    // ---- Range B: GDN conv history commit (d_conv = 4) ----
    if (bid < off_e) {
        const uint32_t idx_b = bid - off_b;
        const uint32_t gl = idx_b / max_runs_u;
        const int ri = static_cast<int>(idx_b - gl * max_runs_u);
        if (ri >= n_runs) return;
        const int b     = cm_ind_ld_i8(d_desc->run_slot, ri);
        const int first = cm_ind_ld_i8(d_desc->run_first, ri);
        if (b < 0 || b >= d_tbl->n_slots || first < 0 || d_tbl->gdn_state_base[b] == nullptr) return;

        const int32_t* commit_src = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
        int keep = 0;
        if (lane == 0) keep = cm_ld_cv_i32(commit_src);
        keep = __shfl_sync(0xffffffffu, keep, 0);
        if (keep <= 0) return;

        const int C = p.conv_channels;
        float* hist = d_tbl->gdn_state_base[b] + static_cast<size_t>(gl) * p.gdn_floats + p.gdn_conv_off;
        const float* qkv = p.qkv_base +
            (static_cast<size_t>(gl) * static_cast<size_t>(p.gdn_layer_rows) +
             static_cast<size_t>(first)) * static_cast<size_t>(C);

        for (int c = lane; c < C; c += 32) {
            float seq[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int src = keep + j;
                seq[j] = (src < 3) ? hist[c * 3 + src] : qkv[static_cast<size_t>(src - 3) * C + c];
            }
            hist[c * 3]     = seq[0];
            hist[c * 3 + 1] = seq[1];
            hist[c * 3 + 2] = seq[2];
        }
        return;
    }

    // ---- Range E: Direct PLE history copy_indexed (skipped when PLE rewind runs separately) ----
    if (bid < off_c) {
        const int ri = static_cast<int>(bid - off_e);
        if (ri >= n_runs) return;
        const int b     = cm_ind_ld_i8(d_desc->run_slot, ri);
        const int first = cm_ind_ld_i8(d_desc->run_first, ri);
        if (b < 0 || b >= d_tbl->n_slots || first < 0 || d_tbl->ple_hist[b] == nullptr) return;
        const int32_t* commit_src = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
        int idx = -1;
        if (lane == 0) idx = cm_ld_cv_i32(commit_src + 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        if (idx < 0) return;

        const int64_t hs = p.ple_hist_floats;
        const float* src = p.ple_hist_src + static_cast<size_t>(p.hbase + first + idx) * static_cast<size_t>(hs);
        float* dst = d_tbl->ple_hist[b];
        for (int64_t i = lane; i < hs; i += 32) dst[i] = src[i];
        return;
    }

    // ---- Range C: GDN state commit (Site #14: dynamic DeltaLog Split-4 ring_base OR dense state commit) ----
    if (p.gdn_deltalog_mode == 1) {
        if (lane == 0) {
            const uint32_t idx_c = bid - off_c;
            const uint32_t gl = idx_c / max_runs_u;
            const int ri = static_cast<int>(idx_c - gl * max_runs_u);
            if (ri >= n_runs) return;
            const int b = cm_ind_ld_i8(d_desc->run_slot, ri);
            if (b < 0 || b >= d_tbl->n_slots || d_tbl->gdn_deltalog_ring[b] == nullptr) return;
            const int32_t* commit_src = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
            int32_t keep = cm_ld_cv_i32(commit_src);
            auto* ring = static_cast<GdnDeltaLogLayerL8*>(d_tbl->gdn_deltalog_ring[b]) + gl;
            const int32_t max_t = ring->pending_T;
            if (keep < 0) keep = 0;
            if (keep > max_t) keep = max_t;
            int32_t next_h = ring->pending_base + keep;
            if (next_h > p.gdn_deltalog_ring_m) next_h = p.gdn_deltalog_ring_m;
            ring->head_len = next_h;
        }
        return;
    }

    uint32_t rem = bid - off_c;
    const int cg = static_cast<int>(rem & 15u);
    rem >>= 4;
    const uint32_t hv_u = static_cast<uint32_t>(p.h_v);
    const int head = static_cast<int>(rem % hv_u);
    rem /= hv_u;
    const int ri = static_cast<int>(rem % max_runs_u);
    const uint32_t gl = rem / max_runs_u;
    if (ri >= n_runs) return;

    const int b     = cm_ind_ld_i8(d_desc->run_slot, ri);
    const int first = cm_ind_ld_i8(d_desc->run_first, ri);
    if (b < 0 || b >= d_tbl->n_slots || first < 0 || d_tbl->gdn_state_base[b] == nullptr) return;

    const int32_t* commit_src = p.commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(p.commit_stride);
    int keep = 0;
    if (lane == 0) keep = cm_ld_cv_i32(commit_src);
    keep = __shfl_sync(0xffffffffu, keep, 0);
    if (keep <= 0) return;

    const int h_k = p.h_k;
    const int h_v = p.h_v;
    const int C   = p.conv_channels;
    const int qh  = STRATA_GDN_QH(head, h_k, h_v);
    const int qk  = kGdnS * h_k;

    float* state = d_tbl->gdn_state_base[b] + static_cast<size_t>(gl) * p.gdn_floats;
    const size_t row0_off = static_cast<size_t>(gl) * static_cast<size_t>(p.gdn_layer_rows) +
                            static_cast<size_t>(first);
    const float* hbuf   = p.h_base + row0_off * static_cast<size_t>(C);
    const float* gate_g = p.gate_base + row0_off * static_cast<size_t>(h_v);
    const float* beta_g = p.beta_base + row0_off * static_cast<size_t>(h_v);

    if constexpr (GDN_TRANSPOSED) {
        const int dv_base = cg * 8;
        if ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u) {
            float4* const rows_base = reinterpret_cast<float4*>(
                state + (static_cast<size_t>(head) * kGdnS + static_cast<size_t>(dv_base)) * kGdnS);
            float4 s4[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) s4[j] = cm_ld_cs_v4(rows_base + j * (kGdnS / 4) + lane);
            for (int t = 0; t < keep; ++t) {
                float g = 0.0f, bv = 0.0f;
                if (lane == 0) {
                    g = __expf(gate_g[static_cast<size_t>(t) * h_v + head]);
                    bv = beta_g[static_cast<size_t>(t) * h_v + head];
                }
                g = __shfl_sync(0xffffffffu, g, 0);
                bv = __shfl_sync(0xffffffffu, bv, 0);
                const float* ht = hbuf + static_cast<size_t>(t) * C;
                const float4 k4 = __ldg(reinterpret_cast<const float4*>(ht + qk + qh * kGdnS) + lane);
                const float* v_base = ht + 2 * qk + head * kGdnS + dv_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float kv = cm_dot4_fma(s4[j], k4);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, off));
                    const float delta = (__ldg(v_base + j) - g * kv) * bv;
                    s4[j].x = fmaf(g, s4[j].x, k4.x * delta);
                    s4[j].y = fmaf(g, s4[j].y, k4.y * delta);
                    s4[j].z = fmaf(g, s4[j].z, k4.z * delta);
                    s4[j].w = fmaf(g, s4[j].w, k4.w * delta);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) cm_st_cs_v4(rows_base + j * (kGdnS / 4) + lane, s4[j]);
        } else {
            // Scalar fallback for misaligned transposed per-slot state (outer j loop preserves low register count).
            const int k0 = lane * 4;
            for (int j = 0; j < 8; ++j) {
                float* const row_ptr = state +
                    (static_cast<size_t>(head) * kGdnS + static_cast<size_t>(dv_base + j)) * kGdnS + k0;
                float4 s_j = make_float4(cm_ld_cs_f32(row_ptr + 0), cm_ld_cs_f32(row_ptr + 1),
                                         cm_ld_cs_f32(row_ptr + 2), cm_ld_cs_f32(row_ptr + 3));
                for (int t = 0; t < keep; ++t) {
                    float g = 0.0f, bv = 0.0f;
                    if (lane == 0) {
                        g = __expf(gate_g[static_cast<size_t>(t) * h_v + head]);
                        bv = beta_g[static_cast<size_t>(t) * h_v + head];
                    }
                    g = __shfl_sync(0xffffffffu, g, 0);
                    bv = __shfl_sync(0xffffffffu, bv, 0);
                    const float* ht = hbuf + static_cast<size_t>(t) * C;
                    const float* k_ptr = ht + qk + qh * kGdnS + k0;
                    const float4 k4 = make_float4(__ldg(k_ptr + 0), __ldg(k_ptr + 1),
                                                  __ldg(k_ptr + 2), __ldg(k_ptr + 3));
                    float kv = cm_dot4_fma(s_j, k4);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, off));
                    const float delta = (__ldg(ht + 2 * qk + head * kGdnS + dv_base + j) - g * kv) * bv;
                    s_j.x = fmaf(g, s_j.x, k4.x * delta);
                    s_j.y = fmaf(g, s_j.y, k4.y * delta);
                    s_j.z = fmaf(g, s_j.z, k4.z * delta);
                    s_j.w = fmaf(g, s_j.w, k4.w * delta);
                }
                cm_st_cs_f32(row_ptr + 0, s_j.x);
                cm_st_cs_f32(row_ptr + 1, s_j.y);
                cm_st_cs_f32(row_ptr + 2, s_j.z);
                cm_st_cs_f32(row_ptr + 3, s_j.w);
            }
        }
        return;
    }

    const int col_local = lane & 7;
    const int rg        = lane >> 3;
    const int col       = cg * 8 + col_local;
    float* base = state + (static_cast<size_t>(rg * kGdnRpg) * h_v + head) * kGdnS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kGdnS;

    float s[kGdnRpg];
#pragma unroll
    for (int r = 0; r < kGdnRpg; ++r) s[r] = cm_ld_cs_f32(base + static_cast<size_t>(r) * row_stride);

    for (int t = 0; t < keep; ++t) {
        float g = 0.0f, bv = 0.0f;
        if (lane == 0) {
            g = __expf(gate_g[static_cast<size_t>(t) * h_v + head]);
            bv = beta_g[static_cast<size_t>(t) * h_v + head];
        }
        g = __shfl_sync(0xffffffffu, g, 0);
        bv = __shfl_sync(0xffffffffu, bv, 0);
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        const float* k_rg = ht + qk + qh * kGdnS + rg * kGdnRpg;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kGdnRpg; ++r) kv = fmaf(s[r], __ldg(k_rg + r), kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, col_local);
        const float k1 = __shfl_sync(0xffffffffu, kv, col_local + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, col_local + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, col_local + 24);
        const float kv_col = ((k0 + k1) + k2) + k3;
        const float delta = (__ldg(ht + 2 * qk + head * kGdnS + col) - g * kv_col) * bv;
#pragma unroll
        for (int r = 0; r < kGdnRpg; ++r) s[r] = fmaf(g, s[r], __ldg(k_rg + r) * delta);
    }

#pragma unroll
    for (int r = 0; r < kGdnRpg; ++r) cm_st_cs_f32(base + static_cast<size_t>(r) * row_stride, s[r]);
}

bool validate_commit_mega_param(const CommitMegaParamAgx& p, void* stream) noexcept {
    if (stream == nullptr) return false;
    if (p.n_runs <= 0 || p.n_runs > kCommitMegaMaxRuns) return false;
    if (p.n_gdn < 0 || p.n_qsa < 0 || p.n_qsa > kCommitMegaMaxQsaLayers) return false;
    if (p.n_qsa_entries < 0 || p.n_qsa_entries > kCommitMegaMaxQsaEntries) return false;
    if (p.n_gdn == 0 && p.n_qsa_entries == 0 && p.has_ple == 0 && p.mirror_commit == 0) return false;
    if (p.commit_stride < 2) return false;

    for (int r = 0; r < p.n_runs; ++r) {
        const auto& rd = p.runs[r];
        if (rd.commit_src == nullptr) return false;
        if (p.mirror_commit && (rd.commit_dst == nullptr || rd.commit_dst == rd.commit_src)) return false;
        if (rd.first < 0 || rd.ntok <= 0) return false;
        if (static_cast<int64_t>(2 + rd.ntok) > p.commit_stride) return false;
        if (p.n_gdn > 0 && rd.gdn_state_base == nullptr) return false;
        if (p.has_ple && (rd.ple_hist_dst == nullptr || rd.ple_row_off < 0)) return false;
    }

    if (p.n_gdn > 0) {
        if (p.gdn_deltalog_mode < 0 || p.gdn_deltalog_mode > 1) return false;
        if (p.gdn_deltalog_mode == 1) {
            if (p.gdn_deltalog_ring_m != kGdnDeltaLogM) return false;
            for (int r = 0; r < p.n_runs; ++r) {
                if (p.runs[r].gdn_deltalog_ring_base == nullptr) return false;
                if (p.runs[r].ntok > p.gdn_deltalog_ring_m) return false;
                for (int prev = 0; prev < r; ++prev) {
                    if (p.runs[prev].gdn_deltalog_ring_base == p.runs[r].gdn_deltalog_ring_base) return false;
                }
            }
        }
        if (p.qkv_base == nullptr || p.h_base == nullptr || p.gate_base == nullptr || p.beta_base == nullptr) {
            return false;
        }
        if (p.conv_channels <= 0 || p.h_k <= 0 || p.h_v <= 0 || (p.h_v % p.h_k) != 0) return false;
        if (p.gdn_layer_rows <= 0) return false;
        if (p.conv_channels < kGdnS * (2 * p.h_k + p.h_v)) return false;
        const uint64_t state_floats = static_cast<uint64_t>(kGdnS) * static_cast<uint64_t>(p.h_v) *
                                      static_cast<uint64_t>(kGdnS);
        if (p.gdn_conv_off < state_floats) return false;
        if (p.n_gdn > 1 && p.gdn_floats < p.gdn_conv_off + static_cast<uint64_t>(p.conv_channels) * 3ull) {
            return false;
        }
    }

    if (p.n_qsa_entries > 0) {
        if (p.n_qsa <= 0 || p.idx_raw_base == nullptr || p.qsa_layer_rows <= 0) return false;
        if (p.idx_block != kQsaR || p.idx_key_dim != kQsaD || p.idx_rot_dim != kQsaRot) return false;
        if (!std::isfinite(p.eps) || p.eps <= 0.0f) return false;
        if (!std::isfinite(p.rope_freq_base) || p.rope_freq_base <= 1.0f) return false;
        if (!std::isfinite(p.rope_freq_scale) || p.rope_freq_scale <= 0.0f) return false;
        if (!std::isfinite(p.rope_attn_factor) || p.rope_attn_factor <= 0.0f) return false;
        if (!std::isfinite(p.rope_ext_factor) || p.rope_ext_factor < 0.0f) return false;
        if (!std::isfinite(p.rope_corr_low) || !std::isfinite(p.rope_corr_high)) return false;
        for (int ql = 0; ql < p.n_qsa; ++ql) {
            if (p.qsa_wikn[ql] == nullptr) return false;
        }
        for (int ei = 0; ei < p.n_qsa_entries; ++ei) {
            const auto& e = p.qsa[ei];
            if (e.qsa_layer < 0 || e.qsa_layer >= p.n_qsa || e.run_idx < 0 || e.run_idx >= p.n_runs) return false;
            if (e.tail == nullptr || e.dead == nullptr || e.pooled == nullptr || e.block_pos == nullptr) return false;
            if (e.max_cells < 1) return false;
            if (e.tail == e.dead || e.tail == e.pooled || e.dead == e.pooled) return false;
        }
    }

    if (p.has_ple) {
        if (p.ple_hist_src == nullptr || p.ple_hist_floats <= 0) return false;
    }

    return true;
}

}  // namespace

bool commit_mega_stage_direct_agx(const CommitMegaParamAgx& param, void* stream) noexcept {
    if (!validate_commit_mega_param(param, stream)) return false;

    const uint64_t n_a = param.mirror_commit ? static_cast<uint64_t>(param.n_runs) : 0ull;
    const uint64_t n_d = static_cast<uint64_t>(param.n_qsa_entries);
    const uint64_t n_b = static_cast<uint64_t>(param.n_gdn) * static_cast<uint64_t>(param.n_runs);
    const uint64_t n_e = param.has_ple ? static_cast<uint64_t>(param.n_runs) : 0ull;
    const uint64_t n_c = (param.gdn_deltalog_mode == 1)
                             ? n_b
                             : (n_b * static_cast<uint64_t>(param.h_v) * 16ull);

    const uint64_t off_d = n_a;
    const uint64_t off_b = off_d + n_d;
    const uint64_t off_e = off_b + n_b;
    const uint64_t off_c = off_e + n_e;
    const uint64_t total = off_c + n_c;
    if (total == 0ull || total > 0x7FFFFFFFull) return false;

    const float theta_scale = (param.n_qsa_entries > 0)
        ? std::pow(param.rope_freq_base, -2.0f / static_cast<float>(kQsaRot))
        : 1.0f;
    const int32_t* mtab = (param.n_qsa_entries > 0) ? strata::kernels::mrope_table() : nullptr;

    const bool gdn_tr = (param.n_gdn > 0) && (param.gdn_deltalog_mode == 0) && gdn_state_transposed_enabled_agx();
    if (gdn_tr) {
        if ((reinterpret_cast<uintptr_t>(param.h_base) & 15u) != 0u ||
            (param.conv_channels & 3) != 0 || (param.gdn_floats & 3u) != 0u) {
            return false;
        }
        for (int r = 0; r < param.n_runs; ++r) {
            if ((reinterpret_cast<uintptr_t>(param.runs[r].gdn_state_base) & 15u) != 0u) return false;
        }
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (gdn_tr) {
        commit_mega_stage_kernel<true><<<static_cast<unsigned>(total), 32u, 0, st>>>(
            param, theta_scale, mtab,
            static_cast<uint32_t>(off_d),
            static_cast<uint32_t>(off_b),
            static_cast<uint32_t>(off_e),
            static_cast<uint32_t>(off_c));
    } else {
        commit_mega_stage_kernel<false><<<static_cast<unsigned>(total), 32u, 0, st>>>(
            param, theta_scale, mtab,
            static_cast<uint32_t>(off_d),
            static_cast<uint32_t>(off_b),
            static_cast<uint32_t>(off_e),
            static_cast<uint32_t>(off_c));
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_indexer_append_fp32_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int max_runs,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept {
    if (!d_desc || !d_tbl || !raw || !pos || !gamma || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || max_runs <= 0 || max_runs > kIndirectMaxRuns) return false;
    if (s.idx_dim != kQsaD || s.idx_block != kQsaR || s.n_rot != kQsaRot) return false;
    const float theta_scale = std::pow(static_cast<float>(scaling.freq_base), -2.0f / static_cast<float>(kQsaRot));
    const auto rka = scaling.kernel_args(kQsaRot);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int32_t* mdelta_base = (mtab == nullptr && env().mrope_decoupled_prefill)
                                     ? mrope_decoupled_delta_base_dev_ptr_agx() : nullptr;
    qsa_indexer_append_fp32_indirect_kernel<<<static_cast<unsigned>(max_runs), 32u, 0,
                                              static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
        rka.freq_scale, rka.corr_low, rka.corr_high, rka.ext_factor, rka.attn_factor, mtab, mdelta_base);
    return cudaGetLastError() == cudaSuccess;
}

bool try_commit_mega_indirect_agx(
    const IndirectCommitMegaParamAgx& param,
    const IndirectSlotMapDesc* d_desc,
    const IndirectSlotTableDev* d_tbl,
    void* stream) noexcept {
    if (!d_desc || !d_tbl || !stream) return false;
    if (param.max_runs <= 0 || param.max_runs > kIndirectMaxRuns) return false;
    if (param.n_gdn < 0 || param.n_qsa < 0 || param.n_qsa > kIndirectCommitMaxQsa) return false;
    if (param.n_gdn == 0 && param.n_qsa == 0 && param.has_ple == 0 && param.mirror_commit == 0) return false;
    if (param.commit_stride < 3 || param.commit_src_base == nullptr) return false;
    if (param.mirror_commit && (param.commit_dst_base == nullptr || param.commit_dst_base == param.commit_src_base)) {
        return false;
    }
    if (param.n_gdn > 0) {
        if (param.gdn_deltalog_mode < 0 || param.gdn_deltalog_mode > 1) return false;
        if (param.gdn_deltalog_mode == 1 && param.gdn_deltalog_ring_m != kGdnDeltaLogM) return false;
        if (!param.qkv_base || !param.h_base || !param.gate_base || !param.beta_base) return false;
        if (param.conv_channels <= 0 || param.h_k <= 0 || param.h_v <= 0 || (param.h_v % param.h_k) != 0) return false;
        if (param.gdn_layer_rows <= 0) return false;
        if (param.conv_channels < kGdnS * (2 * param.h_k + param.h_v)) return false;
        const uint64_t state_floats = static_cast<uint64_t>(kGdnS) * static_cast<uint64_t>(param.h_v) *
                                      static_cast<uint64_t>(kGdnS);
        if (param.gdn_conv_off < state_floats) return false;
        if (param.n_gdn > 1 && param.gdn_floats < param.gdn_conv_off + static_cast<uint64_t>(param.conv_channels) * 3ull) {
            return false;
        }
    }
    if (param.n_qsa > 0) {
        if (!param.idx_raw_base || param.qsa_layer_rows <= 0 || param.nQ_b <= 0) return false;
        if (param.idx_block != kQsaR || param.idx_key_dim != kQsaD || param.idx_rot_dim != kQsaRot) return false;
        if (!std::isfinite(param.eps) || param.eps <= 0.0f) return false;
        if (!std::isfinite(param.rope_freq_base) || param.rope_freq_base <= 1.0f) return false;
        if (!std::isfinite(param.rope_freq_scale) || param.rope_freq_scale <= 0.0f) return false;
        if (!std::isfinite(param.rope_attn_factor) || param.rope_attn_factor <= 0.0f) return false;
        if (!std::isfinite(param.rope_ext_factor) || param.rope_ext_factor < 0.0f) return false;
        if (!std::isfinite(param.rope_corr_low) || !std::isfinite(param.rope_corr_high)) return false;
        for (int ql = 0; ql < param.n_qsa; ++ql) {
            if (param.qsa_wikn[ql] == nullptr) return false;
        }
    }
    if (param.has_ple && (!param.ple_hist_src || param.ple_hist_floats <= 0)) return false;

    const uint64_t mr  = static_cast<uint64_t>(param.max_runs);
    const uint64_t n_a = param.mirror_commit ? mr : 0ull;
    const uint64_t n_d = static_cast<uint64_t>(param.n_qsa) * mr;
    const uint64_t n_b = static_cast<uint64_t>(param.n_gdn) * mr;
    const uint64_t n_e = param.has_ple ? mr : 0ull;
    const uint64_t n_c = (param.gdn_deltalog_mode == 1)
                             ? n_b
                             : (n_b * static_cast<uint64_t>(param.h_v) * 16ull);
    const uint64_t off_d = n_a;
    const uint64_t off_b = off_d + n_d;
    const uint64_t off_e = off_b + n_b;
    const uint64_t off_c = off_e + n_e;
    const uint64_t total = off_c + n_c;
    if (total == 0ull || total > 0x7FFFFFFFull) return false;

    const float theta_scale = (param.n_qsa > 0)
        ? std::pow(param.rope_freq_base, -2.0f / static_cast<float>(kQsaRot))
        : 1.0f;
    const int32_t* mtab = (param.n_qsa > 0) ? strata::kernels::mrope_table() : nullptr;
    const int32_t* mdelta_base = (param.n_qsa > 0 && mtab == nullptr && env().mrope_decoupled_prefill)
                                     ? mrope_decoupled_delta_base_dev_ptr_agx() : nullptr;
    const bool gdn_tr = (param.n_gdn > 0) && (param.gdn_deltalog_mode == 0) && gdn_state_transposed_enabled_agx();
    if (gdn_tr) {
        if ((reinterpret_cast<uintptr_t>(param.h_base) & 15u) != 0u ||
            (param.conv_channels & 3) != 0 || (param.gdn_floats & 3u) != 0u) {
            return false;
        }
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (gdn_tr) {
        commit_mega_indirect_kernel<true><<<static_cast<unsigned>(total), 32u, 0, st>>>(
            param, d_desc, d_tbl, theta_scale, mtab, mdelta_base,
            static_cast<uint32_t>(off_d), static_cast<uint32_t>(off_b),
            static_cast<uint32_t>(off_e), static_cast<uint32_t>(off_c));
    } else {
        commit_mega_indirect_kernel<false><<<static_cast<unsigned>(total), 32u, 0, st>>>(
            param, d_desc, d_tbl, theta_scale, mtab, mdelta_base,
            static_cast<uint32_t>(off_d), static_cast<uint32_t>(off_b),
            static_cast<uint32_t>(off_e), static_cast<uint32_t>(off_c));
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_commit_mega_stage_agx(const CommitMegaParamAgx& param, void* stream) noexcept {
    if (!env().fuse_commit_mega) return false;
    if (param.n_qsa_entries > 0) {
        if (env().vulcan_qsa_coarse_s4 > 0) return false;
        if (strata::kernels::e12_decode::e12_decode_enabled()) return false;
        if (strata::kernels::rope_table_opted_in()) return false;
        bool any_unpaged = false;
        for (int i = 0; i < param.n_qsa_entries; ++i) {
            if (param.qsa[i].page_table == nullptr) {
                any_unpaged = true;
                break;
            }
        }
        // Paged/shared-KV pools store plain FP32 idx_pooled without shadow hooks; decoupled M-RoPE
        // requires the split path on both paged and unpaged pools.
        if (env().mrope_decoupled_prefill ||
            (any_unpaged && (env().qsa_indexer_tc > 0 || env().qsa_indexer_tc_zeroshadow > 0))) {
            return false;
        }
    }
    const bool ok = commit_mega_stage_direct_agx(param, stream);
    if (ok) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] commit_mega_kernel: active (runs=%d, gdn=%d, qsa=%d, ple=%d)\n",
                         param.n_runs, param.n_gdn, param.n_qsa, param.has_ple);
        }
    }
    return ok;
}

}  // namespace strata::agx::cuda
