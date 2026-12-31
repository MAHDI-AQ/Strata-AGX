// src/agx/cuda/gdn_groups_w64_agx.cu - Zero-barrier 512*G-CTA grouped GDN decode recurrence
// with explicit st.global.cs.f32 (STG.E.EF) commit writeback and 128-thread grouped output norm + Q8_1.
//
// Strictly opt-in via STRATA_GDN_GROUPS_W64_CS=1 (default 0 -> byte-identical upstream path).
// Compiles WITHOUT -use_fast_math (matching verify_kernels.cu) and defines STRATA_Q81_FASTMATH_DIV=1
// before q8_1_finite.hpp so every output float, committed state float, and 36-byte Q8_1 block matches
// upstream gdn_step_norm_groups / gdn_step_norm_groups_q8 with 0-ULP (memcmp == 0).

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

constexpr int kS = 128;
static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_groups_w64_agx is compiled for core/geometry.hpp");
constexpr int kRG = 4;
constexpr int kRPG = kS / kRG;  // 32
constexpr int kCols8 = 8;

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_GDN_GRID_CONST const __grid_constant__
#else
#define STRATA_AGX_GDN_GRID_CONST const
#endif

struct GdnQ81Agx {
    half2  ds;
    int8_t qs[32];
};
static_assert(sizeof(GdnQ81Agx) == 36, "GdnQ81Agx must match 36-byte block_q8_1");

__device__ __forceinline__ float gdn_ld_global_cs_f32(const float* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void gdn_st_global_cs_f32(float* p, float v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void gdn_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}

__device__ __forceinline__ void gdn_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdn_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ int32_t gdn_w64_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t gdn_w64_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

// Pass 1: 512*groups.n CTAs (WARPS=1, 0 __syncthreads(), 0 B ptxas reg-spills on sm_86/sm_89).
// - CH=1: single-token fast path (1 KiB SMEM if OUT, 512 B if !OUT).
// - CH=4: double-buffered cp.async.cg 4-token pipeline (8 KiB SMEM if OUT, 4 KiB if !OUT).
// - RO_STATE=true (verify): __ldg state loads (stays warm in L2 for imminent commit), no state write.
// - RO_STATE=false (commit): ld.global.cs.f32 loads + st.global.cs.f32 (STG.E.EF) writeback.
// - When OUT=true, writes unnormalized oc directly into y[] (zero extra VRAM, 100% graph-safe).
template <int WARPS, int CH, bool OUT, bool RO_STATE, bool INDIRECT = false>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 16 : 8)
gdn_groups_w64_agx_kernel(STRATA_AGX_GDN_GRID_CONST strata::kernels::GdnGroups grp,
                          const IndirectSlotMapDesc* __restrict__ d_desc,
                          const IndirectSlotTableDev* __restrict__ d_tbl,
                          int gdn_local_idx, uint64_t gdn_floats,
                          const int32_t* __restrict__ one_keep_dev,
                          const float* __restrict__ h, int C,
                          const float* __restrict__ gate, const float* __restrict__ beta,
                          float* __restrict__ y, int h_k, int h_v) {
    static_assert(WARPS == 1, "WARPS must be 1 for zero-barrier single-warp CTA schedule");
    static_assert(CH == 1 || CH == 4, "CH must be 1 or 4");
    constexpr int kBufs = (CH == 1) ? 1 : 2;
    __shared__ __align__(16) float sk[kBufs][CH][kS];
    __shared__ __align__(16) float sq[OUT ? kBufs : 1][OUT ? CH : 1][OUT ? kS : 1];

    const uint32_t head = blockIdx.x;
    const uint32_t gi   = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lc   = lane & 7u;
    const uint32_t rg   = lane >> 3;
    const uint32_t col  = (blockIdx.y * static_cast<uint32_t>(WARPS) + warp) * kCols8 + lc;

    int T = 0;
    const int32_t* keep_ptr = nullptr;
    size_t f = 0;
    float* __restrict__ state_g = nullptr;
    if constexpr (INDIRECT) {
        if (static_cast<int>(gi) >= gdn_w64_ind_ld_i32(&d_desc->n_runs)) return;
        const int b = gdn_w64_ind_ld_i8(d_desc->run_slot, static_cast<int>(gi));
        if (b < 0 || b >= d_tbl->n_slots || d_tbl->gdn_state_base[b] == nullptr) return;
        T = gdn_w64_ind_ld_i8(d_desc->run_ntok, static_cast<int>(gi));
        f = static_cast<size_t>(gdn_w64_ind_ld_i8(d_desc->run_first, static_cast<int>(gi)));
        state_g = d_tbl->gdn_state_base[b] + static_cast<size_t>(gdn_local_idx) * static_cast<size_t>(gdn_floats);
        keep_ptr = RO_STATE ? nullptr : one_keep_dev;
    } else {
        T = grp.ntok[gi];
        keep_ptr = grp.keep[gi];
        f = static_cast<size_t>(grp.first[gi]);
        state_g = grp.state[gi];
    }
    const int n = RO_STATE ? T : (keep_ptr ? *keep_ptr : T);
    if (n <= 0) return;

    const uint32_t u_hv   = static_cast<uint32_t>(h_v);
    const uint32_t u_C    = static_cast<uint32_t>(C);
    const uint32_t u_qh   = static_cast<uint32_t>(STRATA_GDN_QH(static_cast<int>(head), h_k, h_v));
    const uint32_t u_qk   = static_cast<uint32_t>(kS * h_k);
    const uint32_t u_vdim = u_hv << 7;
    const uint32_t u_rstr = u_vdim;

    const float* __restrict__ hbuf_g = h    + f * static_cast<size_t>(C);
    const float* __restrict__ gate_g = gate + f * static_cast<size_t>(h_v);
    const float* __restrict__ beta_g = beta + f * static_cast<size_t>(h_v);
    float* __restrict__ y_g          = OUT ? (y + f * static_cast<size_t>(u_vdim)) : nullptr;

    const uint32_t init_off = ((rg * kRPG) * u_hv + head) * kS + col;
    float s[kRPG];
    {
        const float* p_src = state_g + init_off;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = RO_STATE ? __ldg(p_src) : gdn_ld_global_cs_f32(p_src);
            p_src += u_rstr;
        }
    }

    // Warp-hoisted __expf(gate) & beta for tokens [0..31]: bit-exact MUFU.EX2, 32x fewer SFU ops.
    float g_lane = 0.0f;
    float b_lane = 0.0f;
    if (static_cast<int>(lane) < n) {
        const uint32_t gb_idx = lane * u_hv + head;
        g_lane = __expf(gate_g[gb_idx]);
        b_lane = beta_g[gb_idx];
    }

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const uint32_t v_base  = 2u * u_qk + head * kS + col;
    const uint32_t k_off   = u_qk + u_qh * kS;
    const uint32_t q_off   = u_qh * kS;

    auto step_token = [&](int buf, int dt, int tt) {
        const uint32_t lidx = static_cast<uint32_t>(tt) & 31u;
        if (tt > 0 && lidx == 0u) {
            const int lt = tt + static_cast<int>(lane);
            if (lt < n) {
                const uint32_t gb_idx = static_cast<uint32_t>(lt) * u_hv + head;
                g_lane = __expf(gate_g[gb_idx]);
                b_lane = beta_g[gb_idx];
            }
        }
        const float g  = __shfl_sync(0xffffffffu, g_lane, lidx);
        const float b  = __shfl_sync(0xffffffffu, b_lane, lidx);
        const float vv = hbuf_g[static_cast<uint32_t>(tt) * u_C + v_base];
        const float* k_ptr = &sk[buf][dt][rg * kRPG];
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kRPG / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
            kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
            kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
            kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
        }
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0u);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8u);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16u);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24u);
        const float kv_col = ((k0 + k1) + k2) + k3;  // strict left-to-right (0-ULP)
        const float delta = (vv - g * kv_col) * b;

        if constexpr (OUT) {
            const float* q_ptr = &sq[buf][dt][rg * kRPG];
            float o = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < kRPG / 4; ++r4) {
                const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                o = fmaf(s[r4 * 4 + 3], qv4.w, o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0u);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8u);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16u);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24u);
            if (rg == 0u) {
                y_g[static_cast<uint32_t>(tt) * u_vdim + head * kS + col] =
                    (((o0 + o1) + o2) + o3) * inv_sqrt_s;
            }
        } else {
#pragma unroll
            for (int r4 = 0; r4 < kRPG / 4; ++r4) {
                const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
            }
        }
    };

    if constexpr (CH == 1) {
        for (int tt = 0; tt < n; ++tt) {
            const float* ht = hbuf_g + static_cast<uint32_t>(tt) * u_C;
            *reinterpret_cast<float4*>(&sk[0][0][lane * 4u]) =
                *reinterpret_cast<const float4*>(ht + k_off + lane * 4u);
            if constexpr (OUT) {
                *reinterpret_cast<float4*>(&sq[0][0][lane * 4u]) =
                    *reinterpret_cast<const float4*>(ht + q_off + lane * 4u);
            }
            __syncwarp();
            step_token(0, 0, tt);
            __syncwarp();
        }
    } else {
        auto stage_chunk = [&](int buf, int t0) {
            constexpr uint32_t kStep = static_cast<uint32_t>(WARPS * 32);
#pragma unroll
            for (uint32_t idx = tid; idx < static_cast<uint32_t>(CH * 32); idx += kStep) {
                const uint32_t dt = idx >> 5;
                const uint32_t v4 = idx & 31u;
                const int tt = t0 + static_cast<int>(dt);
                if (tt < n) {
                    const float* ht = hbuf_g + static_cast<uint32_t>(tt) * u_C;
                    gdn_cp_async16(&sk[buf][dt][v4 * 4u], ht + k_off + v4 * 4u);
                    if constexpr (OUT) {
                        gdn_cp_async16(&sq[buf][dt][v4 * 4u], ht + q_off + v4 * 4u);
                    }
                }
            }
            gdn_cp_commit();
        };

        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < n; t0 += CH) {
            const int nxt = cur ^ 1;
            if (t0 + CH < n) {
                stage_chunk(nxt, t0 + CH);
                gdn_cp_wait<1>();
            } else {
                gdn_cp_wait<0>();
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();
            const int c_len = (n - t0 < CH) ? (n - t0) : CH;
            for (int dt = 0; dt < c_len; ++dt) {
                step_token(cur, dt, t0 + dt);
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();
            cur = nxt;
        }
    }

    if constexpr (!RO_STATE) {
        if (keep_ptr != nullptr) {
            float* p_dst = state_g + init_off;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                gdn_st_global_cs_f32(p_dst, s[r]);
                p_dst += u_rstr;
            }
        }
    }
}

// Pass 2: 128-thread (4-warp, 0 idle warps) grouped output RMSNorm + sigmoid(z) + optional Q8_1.
// Grid: (h_v, max_ntok, groups.n). Skipped completely when commit && state_only.
template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(kS, 8)
gdn_groups_out_norm_q8_agx_kernel(STRATA_AGX_GDN_GRID_CONST strata::kernels::GdnGroups grp,
                                  const float* __restrict__ z, const float* __restrict__ gamma,
                                  float eps, float* __restrict__ y, int h_v,
                                  GdnQ81Agx* __restrict__ xq) {
    __shared__ float wsum[4];
    const uint32_t head = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t gi   = blockIdx.z;
    const uint32_t col  = threadIdx.x;

    const int T = grp.ntok[gi];
    const int n = ALL_OUT ? T : (grp.keep[gi] ? *grp.keep[gi] : T);
    if (static_cast<int>(t) >= n) return;

    const size_t f        = static_cast<size_t>(grp.first[gi]);
    const uint32_t u_vdim = static_cast<uint32_t>(h_v) << 7;
    const uint32_t elem   = t * u_vdim + head * kS + col;
    float* __restrict__ y_g       = y + f * static_cast<size_t>(u_vdim);
    const float* __restrict__ z_g = z + f * static_cast<size_t>(u_vdim);

    const float oc = y_g[elem];
    float sq_part = __fmul_rn(oc, oc);
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) {
        sq_part = __fadd_rn(sq_part, __shfl_xor_sync(0xffffffffu, sq_part, o2));
    }
    if ((col & 31u) == 0u) wsum[col >> 5] = sq_part;
    __syncthreads();

    const float ss = ((wsum[0] + wsum[1]) + wsum[2]) + wsum[3];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    const float zz = z_g[elem];
    float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    y_g[elem] = yv;

    if constexpr (Q) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        asm volatile("" : "+f"(yv));
#endif
        GdnQ81Agx* __restrict__ xq_g = xq + f * static_cast<size_t>(u_vdim >> 5);
        float amax = fabsf(yv);
        float sum  = yv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        }
        const float d   = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t qv = strata::kernels::q8_1_quant(yv, d, amax);
        xq_g[elem >> 5].qs[col & 31u] = qv;
        if ((col & 31u) == 0u) {
            xq_g[elem >> 5].ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
}

// Linear Pass 2 for indirect GDN: normalizes all [0..n_tok) rows directly (0 wasted CTAs).
template <bool Q>
__global__ void __launch_bounds__(kS, 8)
gdn_linear_out_norm_q8_agx_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                  float eps, float* __restrict__ y, int h_v,
                                  GdnQ81Agx* __restrict__ xq) {
    __shared__ float wsum[4];
    const uint32_t head = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t col  = threadIdx.x;

    const uint32_t u_vdim = static_cast<uint32_t>(h_v) << 7;
    const uint32_t elem   = t * u_vdim + head * kS + col;

    const float oc = y[elem];
    float sq_part = __fmul_rn(oc, oc);
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) {
        sq_part = __fadd_rn(sq_part, __shfl_xor_sync(0xffffffffu, sq_part, o2));
    }
    if ((col & 31u) == 0u) wsum[col >> 5] = sq_part;
    __syncthreads();

    const float ss = ((wsum[0] + wsum[1]) + wsum[2]) + wsum[3];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    const float zz = z[elem];
    float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    y[elem] = yv;

    if constexpr (Q) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        asm volatile("" : "+f"(yv));
#endif
        float amax = fabsf(yv);
        float sum  = yv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        }
        const float d   = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t qv = strata::kernels::q8_1_quant(yv, d, amax);
        xq[elem >> 5].qs[col & 31u] = qv;
        if ((col & 31u) == 0u) {
            xq[elem >> 5].ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
}

}  // namespace

bool try_gdn_groups_w64_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* h, int conv_channels, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool commit, const int32_t* one_keep_dev,
    void* xq_out, void* stream) noexcept {
    if (!d_desc || !d_tbl || !h || !gate || !beta || !z || !gamma || !y || !stream) return false;
    if (gdn_local_idx < 0 || n_tok <= 0 || n_tok > kIndirectMaxT) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || conv_channels < 2 * kS * h_k + kS * h_v) return false;
    if ((reinterpret_cast<uintptr_t>(h) & 15u) != 0u || (conv_channels & 3) != 0) return false;
    if (commit && one_keep_dev == nullptr) return false;

    strata::kernels::GdnGroups empty_grp{};
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(h_v),
                     static_cast<unsigned>(kS / kCols8),
                     static_cast<unsigned>(n_tok));
    if (!commit) {
        gdn_groups_w64_agx_kernel<1, 4, true, true, true><<<grid1, 32u, 0, st>>>(
            empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats, nullptr,
            h, conv_channels, gate, beta, y, h_k, h_v);
    } else {
        gdn_groups_w64_agx_kernel<1, 1, true, false, true><<<grid1, 32u, 0, st>>>(
            empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats, one_keep_dev,
            h, conv_channels, gate, beta, y, h_k, h_v);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(n_tok), 1u);
    auto* xq = static_cast<GdnQ81Agx*>(xq_out);
    if (xq != nullptr) {
        gdn_linear_out_norm_q8_agx_kernel<true><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
            z, gamma, eps, y, h_v, xq);
    } else {
        gdn_linear_out_norm_q8_agx_kernel<false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
            z, gamma, eps, y, h_v, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_step_norm_groups_w64_cs_direct_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                            int conv_channels, const float* gate, const float* beta,
                                            const float* z, const float* gamma, float eps, float* y,
                                            int h_k, int h_v, bool commit, void* stream,
                                            bool state_only, void* xq_out) noexcept {
    if (groups.n < 1 || groups.n > strata::kernels::kGdnGroupsMax) return false;
    if (h == nullptr || gate == nullptr || beta == nullptr) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) return false;
    if (conv_channels < 2 * kS * h_k + kS * h_v) return false;

    // 16-byte alignment required for float4 / cp.async.cg 128-bit staging of k and q rows.
    if ((reinterpret_cast<uintptr_t>(h) & 15u) != 0u || (conv_channels & 3) != 0) return false;

    const bool want_out = !(commit && state_only);
    const bool want_q8  = want_out && !state_only && (xq_out != nullptr);
    if (want_out && (z == nullptr || gamma == nullptr || y == nullptr)) return false;

    int max_ntok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (groups.state[i] == nullptr || groups.first[i] < 0) return false;
        if (groups.ntok[i] < 1 || groups.ntok[i] > strata::kernels::kVerifyMaxT) return false;
        if (commit && groups.keep[i] == nullptr) return false;
        if (groups.ntok[i] > max_ntok) max_ntok = groups.ntok[i];
    }
    if (max_ntok <= 0) return false;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(h_v),
                     static_cast<unsigned>(kS / kCols8),
                     static_cast<unsigned>(groups.n));
    constexpr unsigned kBlock1 = 32u;

    if (!commit) {
        if (max_ntok == 1) {
            gdn_groups_w64_agx_kernel<1, 1, true, true><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        } else {
            gdn_groups_w64_agx_kernel<1, 4, true, true><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        }
    } else if (state_only) {
        if (max_ntok == 1) {
            gdn_groups_w64_agx_kernel<1, 1, false, false><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        } else {
            gdn_groups_w64_agx_kernel<1, 4, false, false><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        }
    } else {
        if (max_ntok == 1) {
            gdn_groups_w64_agx_kernel<1, 1, true, false><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        } else {
            gdn_groups_w64_agx_kernel<1, 4, true, false><<<grid1, kBlock1, 0, st>>>(
                groups, nullptr, nullptr, 0, 0ull, nullptr, h, conv_channels, gate, beta, y, h_k, h_v);
        }
    }

    if (want_out) {
        const dim3 grid2(static_cast<unsigned>(h_v),
                         static_cast<unsigned>(max_ntok),
                         static_cast<unsigned>(groups.n));
        auto* xq = static_cast<GdnQ81Agx*>(xq_out);
        if (!commit) {
            if (want_q8) {
                gdn_groups_out_norm_q8_agx_kernel<true, true><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, xq);
            } else {
                gdn_groups_out_norm_q8_agx_kernel<true, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, nullptr);
            }
        } else {
            if (want_q8) {
                gdn_groups_out_norm_q8_agx_kernel<false, true><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, xq);
            } else {
                gdn_groups_out_norm_q8_agx_kernel<false, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, nullptr);
            }
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

bool try_gdn_step_norm_groups_w64_cs_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                         int conv_channels, const float* gate, const float* beta,
                                         const float* z, const float* gamma, float eps, float* y,
                                         int h_k, int h_v, bool commit, void* stream,
                                         bool state_only, void* xq_out) noexcept {
    if (!env().gdn_groups_w64_cs) return false;
    const bool ok = gdn_step_norm_groups_w64_cs_direct_agx(
        groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, state_only, xq_out);
    if (ok) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] gdn_groups_w64_cs: active (groups=%d, commit=%d, state_only=%d, q8=%d)\n",
                         groups.n, commit ? 1 : 0, state_only ? 1 : 0, xq_out != nullptr ? 1 : 0);
        }
    }
    return ok;
}

}  // namespace strata::agx::cuda
