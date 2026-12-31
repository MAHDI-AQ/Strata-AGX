// src/agx/cuda/dec_p2p_direct_agx.cu - Overlapped 0-ULP FP32 Direct BAR1-P2P Decode Handoff.
//
// Dedicated sidecar TU registered in `_strata_agx_cuda_kernels_fastmath` (`--extended-lambda;-use_fast_math`),
// matching upstream `src/kernels/cuda/native_moe.cu`'s exact nvcc fast-math compilation flags so the fused
// `bo_` BAR1-P2P epilogue store achieves literal 0-ULP (`memcmp == 0`) bitwise parity against upstream
// `native_moe_combine_multi`, `native_moe_combine_multi_hits_gated`, and `native_moe_combine_multi_hits_added`
// across all normal, subnormal, and negative-zero inputs.
//
// Zero ptxas reg-spills across sm_86 and sm_89.
//   1. `dec_p2p_push_r_inj_agx_kernel`: <=8 CTAs x 256 thr side-stream 128-bit `st.global.cs.v4.u32` push
//      of `R_` (80%) + `inj2_` (0.04%) overlapped with layer `le_-1` MoE GEMV (keeps 120+ SMs free for GEMV),
//      ending with `fence.acq_rel.sys; __syncthreads();` so all writing lanes fence BAR1 stores at system scope.
//   2. `dec_p2p_combine_epilogue_*_kernel`: 1D-grid exact `combine_k_vec4` / `combine_k10_vec4_hits` writing
//      `bo_` (20%) directly into peer BAR1 VRAM via 128-bit `st.global.cs.v4.u32` (+ optional local `bo_`
//      mirror for VRAM integrity canary), followed by `bar1_multi_cta_publish_gen` (overlapped split) or
//      `fence.acq_rel.sys` (non-overlapped split).
//   3. `dec_p2p_unpack_fp32_agx_kernel`: single coalesced local-D2D 128-bit unpack of `[R_][bo_][inj2_]`
//      (replacing 3x `copy_from_mapped` graph nodes; supports optional local-VRAM acquire wait + post-wake reset).

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

constexpr int kDecP2pKU = strata::core::kCompiledGeometry.n_expert_used;
static_assert(kDecP2pKU >= 1 && kDecP2pKU <= 16, "dec_p2p_direct: top-k must be 1..16");

__device__ __forceinline__ void dec_p2p_fence_sys() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint4 dec_p2p_pack_f4(float4 v) {
    return make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                      __float_as_uint(v.z), __float_as_uint(v.w));
}

// Coherent L2 / L1::no_allocate loads on mutable graph & peer-written BAR1 buffers (ZERO LDG.*CONSTANT).
__device__ __forceinline__ uint4 dec_p2p_ld_na_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 dec_p2p_ld_cg_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float dec_p2p_ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v = 0.0f;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t dec_p2p_ld_cg_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// 1. Overlapped side-stream push of R_ (80%) + inj2_ (0.04%) via posted 128-bit BAR1-P2P stores.
// Capped at <= 8 CTAs x 256 threads so 120+ SMs remain free for concurrent MoE GEMV on cs_.
__global__ void __launch_bounds__(256, 4) dec_p2p_push_r_inj_agx_kernel(
    float* __restrict__ peer_r_dst,
    float* __restrict__ peer_inj_dst,
    const float* src_r,
    const float* src_inj,
    int64_t r_n4,
    int64_t inj_floats) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* r_s4 = reinterpret_cast<const uint4*>(src_r);
    uint4* __restrict__ r_d4 = reinterpret_cast<uint4*>(peer_r_dst);
    for (int64_t i = tid; i < r_n4; i += stride) {
        const uint4 v = dec_p2p_ld_na_u4(r_s4 + i);
        bar1_st_global_cs_v4_u32(r_d4 + i, v);
    }
    if ((inj_floats & 3ll) == 0ll &&
        ((reinterpret_cast<uintptr_t>(src_inj) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer_inj_dst) & 15u) == 0u)) {
        const int64_t inj_n4 = inj_floats >> 2;
        const uint4* i_s4 = reinterpret_cast<const uint4*>(src_inj);
        uint4* __restrict__ i_d4 = reinterpret_cast<uint4*>(peer_inj_dst);
        for (int64_t i = tid; i < inj_n4; i += stride) {
            const uint4 v = dec_p2p_ld_na_u4(i_s4 + i);
            bar1_st_global_cs_v4_u32(i_d4 + i, v);
        }
    } else {
        for (int64_t i = tid; i < inj_floats; i += stride) {
            peer_inj_dst[i] = dec_p2p_ld_cg_f32(src_inj + i);
        }
    }
    // All writing lanes must fence their posted BAR1 MWr stores at system scope BEFORE __syncthreads().
    dec_p2p_fence_sys();
    __syncthreads();
}

// 2a. Fused 0-ULP FP32 combine_k_vec4<ZADD, GATED> + direct 128-bit BAR1-P2P bo_ store + publish.
// Uses a 1D grid (`gridDim.x = n_tok * n_x_blocks`) so `bar1_multi_cta_publish_gen` counts EVERY CTA.
template <bool ZADD, bool GATED>
__global__ void __launch_bounds__(256, 4) dec_p2p_combine_epilogue_vec4_kernel(
    const float4* parts4_,
    const float* weights_,
    const float4* shared4_,
    float4* __restrict__ peer_bo4_,
    float4* __restrict__ local_bo4_opt_,
    int64_t n4,
    int n_x_blocks,
    const float* sg_,
    uint32_t* local_cta_ctr,
    uint32_t* peer_flag_out,
    uint32_t publish_gen,
    const uint32_t* drop) {
    const int64_t tk = static_cast<int64_t>(blockIdx.x) / static_cast<int64_t>(n_x_blocks);
    const int64_t bx = static_cast<int64_t>(blockIdx.x) - tk * static_cast<int64_t>(n_x_blocks);
    const int64_t c4 = bx * static_cast<int64_t>(blockDim.x) + threadIdx.x;

    if (c4 < n4) {
        const float4* parts4 = parts4_ + tk * kDecP2pKU * n4;
        const float* weights = weights_ + tk * kDecP2pKU;
        const float4* shared4 = shared4_ ? (shared4_ + tk * n4) : nullptr;

        const float w0 = dec_p2p_ld_cg_f32(weights);
        float4 p0 = dec_p2p_ld_cg_f4(parts4 + c4);
        if constexpr (ZADD) {
            p0.x = 0.0f + p0.x;
            p0.y = 0.0f + p0.y;
            p0.z = 0.0f + p0.z;
            p0.w = 0.0f + p0.w;
        }
        float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
        for (int expert = 1; expert < kDecP2pKU; ++expert) {
            const float w = dec_p2p_ld_cg_f32(weights + expert);
            float4 p = dec_p2p_ld_cg_f4(parts4 + static_cast<int64_t>(expert) * n4 + c4);
            if constexpr (ZADD) {
                p.x = 0.0f + p.x;
                p.y = 0.0f + p.y;
                p.z = 0.0f + p.z;
                p.w = 0.0f + p.w;
            }
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
        if constexpr (GATED) {
            const float g = __fdividef(1.0f, 1.0f + __expf(-dec_p2p_ld_cg_f32(sg_ + tk)));
            const float4 sh = dec_p2p_ld_cg_f4(shared4 + c4);
            sum.x += __fmul_rn(sh.x, g);
            sum.y += __fmul_rn(sh.y, g);
            sum.z += __fmul_rn(sh.z, g);
            sum.w += __fmul_rn(sh.w, g);
        } else if (shared4 != nullptr) {
            const float4 sh = dec_p2p_ld_cg_f4(shared4 + c4);
            sum.x += sh.x;
            sum.y += sh.y;
            sum.z += sh.z;
            sum.w += sh.w;
        }
        bar1_st_global_cs_v4_u32(peer_bo4_ + tk * n4 + c4, dec_p2p_pack_f4(sum));
        if (local_bo4_opt_ != nullptr) {
            local_bo4_opt_[tk * n4 + c4] = sum;
        }
    }

    if (peer_flag_out != nullptr && local_cta_ctr != nullptr) {
        bar1_multi_cta_publish_gen(local_cta_ctr, peer_flag_out, publish_gen, drop);
    } else {
        dec_p2p_fence_sys();
        __syncthreads();
    }
}

// 2b. Fused 0-ULP FP32 combine_k10_vec4_hits + direct 128-bit BAR1-P2P bo_ store + publish.
__global__ void __launch_bounds__(256, 4) dec_p2p_combine_epilogue_hits_kernel(
    const float4* parts4_,
    const float4* hits4_,
    const int32_t* dst_,
    const int32_t* count_,
    const float* weights_,
    const float4* shared4_,
    float4* __restrict__ peer_bo4_,
    float4* __restrict__ local_bo4_opt_,
    int64_t n4,
    int n_x_blocks,
    uint32_t* local_cta_ctr,
    uint32_t* peer_flag_out,
    uint32_t publish_gen,
    const uint32_t* drop) {
    const int64_t tk = static_cast<int64_t>(blockIdx.x) / static_cast<int64_t>(n_x_blocks);
    const int64_t bx = static_cast<int64_t>(blockIdx.x) - tk * static_cast<int64_t>(n_x_blocks);
    __shared__ int hit_mask;
    if (threadIdx.x == 0u) hit_mask = 0;
    __syncthreads();
    const int nh = dec_p2p_ld_cg_i32(count_);
    for (int h = static_cast<int>(threadIdx.x); h < nh; h += static_cast<int>(blockDim.x)) {
        const int r = dec_p2p_ld_cg_i32(dst_ + h);
        if (r >= 0 && r / kDecP2pKU == static_cast<int>(tk)) atomicOr(&hit_mask, 1 << (r % kDecP2pKU));
    }
    __syncthreads();
    const int mask = hit_mask;
    const int64_t c4 = bx * static_cast<int64_t>(blockDim.x) + threadIdx.x;

    if (c4 < n4) {
        const float4* parts4 = parts4_ + tk * kDecP2pKU * n4;
        const float4* hits4 = hits4_ + tk * kDecP2pKU * n4;
        const float* weights = weights_ + tk * kDecP2pKU;
        const float4* shared4 = shared4_ ? (shared4_ + tk * n4) : nullptr;

        const float w0 = dec_p2p_ld_cg_f32(weights);
        float4 p0;
        if (mask & 1) {
            const float4 hh = dec_p2p_ld_cg_f4(hits4 + c4);
            p0 = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
        } else {
            p0 = dec_p2p_ld_cg_f4(parts4 + c4);
        }
        float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
        for (int expert = 1; expert < kDecP2pKU; ++expert) {
            const float w = dec_p2p_ld_cg_f32(weights + expert);
            float4 p;
            if ((mask >> expert) & 1) {
                const float4 hh = dec_p2p_ld_cg_f4(hits4 + static_cast<int64_t>(expert) * n4 + c4);
                p = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
            } else {
                p = dec_p2p_ld_cg_f4(parts4 + static_cast<int64_t>(expert) * n4 + c4);
            }
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
        if (shared4 != nullptr) {
            const float4 sh = dec_p2p_ld_cg_f4(shared4 + c4);
            sum.x += sh.x;
            sum.y += sh.y;
            sum.z += sh.z;
            sum.w += sh.w;
        }
        bar1_st_global_cs_v4_u32(peer_bo4_ + tk * n4 + c4, dec_p2p_pack_f4(sum));
        if (local_bo4_opt_ != nullptr) {
            local_bo4_opt_[tk * n4 + c4] = sum;
        }
    }

    if (peer_flag_out != nullptr && local_cta_ctr != nullptr) {
        bar1_multi_cta_publish_gen(local_cta_ctr, peer_flag_out, publish_gen, drop);
    } else {
        dec_p2p_fence_sys();
        __syncthreads();
    }
}

// 3a. Shared coherent unpack body (ZERO LDG.*CONSTANT on peer-written RX landing buffer).
__device__ __forceinline__ void dec_p2p_unpack_body(
    const float* local_hin,
    float* __restrict__ R_dst,
    float* __restrict__ bo_dst,
    float* __restrict__ inj2_dst,
    int64_t r_n4,
    int64_t bo_n4,
    int64_t inj_floats) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(local_hin);
    uint4* __restrict__ r4 = reinterpret_cast<uint4*>(R_dst);
    uint4* __restrict__ b4 = reinterpret_cast<uint4*>(bo_dst);

    const int64_t rb_n4 = r_n4 + bo_n4;
    for (int64_t i = tid; i < rb_n4; i += stride) {
        const uint4 v = dec_p2p_ld_na_u4(src4 + i);
        if (i < r_n4) {
            r4[i] = v;
        } else {
            b4[i - r_n4] = v;
        }
    }
    const float* inj_src = local_hin + rb_n4 * 4ll;
    if ((inj_floats & 3ll) == 0ll &&
        ((reinterpret_cast<uintptr_t>(inj_src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(inj2_dst) & 15u) == 0u)) {
        const int64_t inj_n4 = inj_floats >> 2;
        const uint4* is4 = reinterpret_cast<const uint4*>(inj_src);
        uint4* __restrict__ id4 = reinterpret_cast<uint4*>(inj2_dst);
        for (int64_t i = tid; i < inj_n4; i += stride) {
            id4[i] = dec_p2p_ld_na_u4(is4 + i);
        }
    } else {
        for (int64_t i = tid; i < inj_floats; i += stride) {
            inj2_dst[i] = dec_p2p_ld_cg_f32(inj_src + i);
        }
    }
}

// 3b. Fused 1-kernel doorbell wait + unpack + optional post-wake reset (eliminates -2.2..-2.5 us
//     inter-kernel grid drain).
//     - Single-CTA (`gridDim.x == 1`): tid 0 polls `ld.relaxed.sys` + single `fence.acq_rel.sys`,
//       resets `local_sem = 0` immediately on wake, then all 512 threads unpack via `LDG.E.NA.128`.
//     - Multi-CTA (`gridDim.x > 1`): every CTA polls `bar1_sem_wait_local_u32` (zero premature reset),
//       unpacks at full 64-CTA DRAM bandwidth, then final CTA resets `local_sem = 0` if `reset_after`.
__global__ void __launch_bounds__(512, 2) dec_p2p_wait_unpack_1cta_agx_kernel(
    uint32_t* local_sem,
    uint32_t target_gen,
    bool reset_after,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns,
    const float* local_hin,
    float* __restrict__ R_dst,
    float* __restrict__ bo_dst,
    float* __restrict__ inj2_dst,
    int64_t r_n4,
    int64_t bo_n4,
    int64_t inj_floats) {
    __shared__ int s_ok;
    if (threadIdx.x == 0u) {
        const bool ok = bar1_sem_wait_local_u32(local_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (ok && reset_after) {
            bar1_st_release_sys_u32(local_sem, 0u);
        }
        s_ok = ok ? 1 : 0;
    }
    __syncthreads();
    if (s_ok == 0) return;
    dec_p2p_unpack_body(local_hin, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
}

__global__ void __launch_bounds__(256, 4) dec_p2p_wait_unpack_multi_agx_kernel(
    uint32_t* local_sem,
    uint32_t target_gen,
    bool reset_after,
    uint32_t* unpack_sem_ctr,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns,
    const float* local_hin,
    float* __restrict__ R_dst,
    float* __restrict__ bo_dst,
    float* __restrict__ inj2_dst,
    int64_t r_n4,
    int64_t bo_n4,
    int64_t inj_floats) {
    __shared__ int s_ok;
    if (threadIdx.x == 0u) {
        const bool ok = bar1_sem_wait_local_u32(local_sem, target_gen, d_abort, d_fault, timeout_ns);
        s_ok = ok ? 1 : 0;
    }
    __syncthreads();
    if (s_ok != 0) {
        dec_p2p_unpack_body(local_hin, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
    }
    if (reset_after && unpack_sem_ctr != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            constexpr uint32_t kTimeoutBit = 0x80000000u;
            if (s_ok == 0) {
                atomicOr(unpack_sem_ctr, kTimeoutBit);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(unpack_sem_ctr) : "memory");
#else
            const uint32_t prev = atomicAdd(unpack_sem_ctr, 1u);
#endif
            if ((prev & ~kTimeoutBit) == gridDim.x - 1u) {
                atomicExch(unpack_sem_ctr, 0u);
                if ((prev & kTimeoutBit) == 0u) {
                    bar1_st_release_sys_u32(local_sem, 0u);
                }
            }
        }
    }
}

// 3c. Fallback standalone wait+reset (only when multi-CTA reset is requested with null unpack_sem_ctr)
//     and plain coalesced unpack (when local_sem_wait_opt == nullptr).
__global__ void __launch_bounds__(32) dec_p2p_wait_reset_sem_agx_kernel(
    uint32_t* local_sem,
    uint32_t target_gen,
    bool reset_after,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const bool ok = bar1_sem_wait_local_u32(local_sem, target_gen, d_abort, d_fault, timeout_ns);
    if (ok && reset_after) {
        bar1_st_release_sys_u32(local_sem, 0u);
    }
}

__global__ void __launch_bounds__(256, 4) dec_p2p_unpack_fp32_agx_kernel(
    const float* local_hin,
    float* __restrict__ R_dst,
    float* __restrict__ bo_dst,
    float* __restrict__ inj2_dst,
    int64_t r_n4,
    int64_t bo_n4,
    int64_t inj_floats) {
    dec_p2p_unpack_body(local_hin, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
}

}  // namespace

bool try_dec_p2p_push_r_inj_agx(float* peer_hout_base, int T_win, int tb, int n_tok,
                                int64_t N, int64_t HC, const float* R_tb, const float* inj2_tb,
                                void* p2p_stream) noexcept {
    if (peer_hout_base == nullptr || R_tb == nullptr || inj2_tb == nullptr || p2p_stream == nullptr) return false;
    if (T_win <= 0 || tb < 0 || n_tok <= 0 || tb + n_tok > T_win || N <= 0 || HC <= 0 || (N & 3ll) != 0ll) return false;

    float* peer_r_dst = peer_hout_base + static_cast<size_t>(tb) * static_cast<size_t>(HC) * static_cast<size_t>(N);
    float* peer_inj_dst = peer_hout_base + static_cast<size_t>(T_win) * static_cast<size_t>(HC + 1ll) * static_cast<size_t>(N) +
                          static_cast<size_t>(tb) * static_cast<size_t>(HC);
    if (((reinterpret_cast<uintptr_t>(peer_r_dst) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(R_tb) & 15u) != 0u)) {
        return false;
    }

    const int64_t r_n4 = (static_cast<int64_t>(n_tok) * HC * N) >> 2;
    const int64_t inj_floats = static_cast<int64_t>(n_tok) * HC;
    // Cap side-stream push to <= 8 CTAs so remaining SMs stay free for concurrent MoE GEMV.
    const int64_t need_blocks = (r_n4 + 255ll) / 256ll;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1ll, std::min<int64_t>(need_blocks, 8ll)));
    dec_p2p_push_r_inj_agx_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(p2p_stream)>>>(
        peer_r_dst, peer_inj_dst, R_tb, inj2_tb, r_n4, inj_floats);
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        static std::atomic<bool> s_logged_dec_p2p{false};
        if (!s_logged_dec_p2p.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] dec_p2p_direct: active\n");
        }
    }
    return err == cudaSuccess;
}

bool try_dec_p2p_combine_epilogue_agx(const DecP2pCombineArgs& a) noexcept {
    if (a.parts == nullptr || a.weights == nullptr || a.peer_bo_out == nullptr || a.stream == nullptr) return false;
    if (a.n_embd <= 0 || (a.n_embd & 3ll) != 0ll || a.k != kDecP2pKU || a.n_tok <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(a.parts) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(a.peer_bo_out) & 15u) != 0u)) {
        return false;
    }
    if (a.shared != nullptr && (reinterpret_cast<uintptr_t>(a.shared) & 15u) != 0u) return false;
    if (a.local_bo_opt != nullptr && (reinterpret_cast<uintptr_t>(a.local_bo_opt) & 15u) != 0u) return false;

    const int64_t n4 = a.n_embd >> 2;
    const int n_x_blocks = static_cast<int>((n4 + 255ll) / 256ll);
    const unsigned total_blocks = static_cast<unsigned>(a.n_tok * n_x_blocks);
    cudaStream_t cs = static_cast<cudaStream_t>(a.stream);
    const uint32_t* drop_u32 = reinterpret_cast<const uint32_t*>(const_cast<const uint32_t*>(a.drop));

    // Exact upstream precedence (verify.cpp:5504): check `a.gated` BEFORE `a.hits_in_combine`!
    if (a.gated) {
        if (a.shared == nullptr || a.shared_gate == nullptr) return false;
        if (a.zadd) {
            dec_p2p_combine_epilogue_vec4_kernel<true, true><<<total_blocks, 256u, 0, cs>>>(
                reinterpret_cast<const float4*>(a.parts), a.weights,
                reinterpret_cast<const float4*>(a.shared),
                reinterpret_cast<float4*>(a.peer_bo_out),
                reinterpret_cast<float4*>(a.local_bo_opt),
                n4, n_x_blocks, a.shared_gate, a.local_cta_ctr, a.peer_flag_out, a.publish_gen, drop_u32);
        } else {
            dec_p2p_combine_epilogue_vec4_kernel<false, true><<<total_blocks, 256u, 0, cs>>>(
                reinterpret_cast<const float4*>(a.parts), a.weights,
                reinterpret_cast<const float4*>(a.shared),
                reinterpret_cast<float4*>(a.peer_bo_out),
                reinterpret_cast<float4*>(a.local_bo_opt),
                n4, n_x_blocks, a.shared_gate, a.local_cta_ctr, a.peer_flag_out, a.publish_gen, drop_u32);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (a.hits_in_combine) {
        if (a.hits == nullptr || a.hit_dst == nullptr || a.hit_count == nullptr || a.shared == nullptr) return false;
        if ((reinterpret_cast<uintptr_t>(a.hits) & 15u) != 0u) return false;
        dec_p2p_combine_epilogue_hits_kernel<<<total_blocks, 256u, 0, cs>>>(
            reinterpret_cast<const float4*>(a.parts),
            reinterpret_cast<const float4*>(a.hits),
            a.hit_dst, a.hit_count, a.weights,
            reinterpret_cast<const float4*>(a.shared),
            reinterpret_cast<float4*>(a.peer_bo_out),
            reinterpret_cast<float4*>(a.local_bo_opt),
            n4, n_x_blocks, a.local_cta_ctr, a.peer_flag_out, a.publish_gen, drop_u32);
        return cudaGetLastError() == cudaSuccess;
    }

    if (a.zadd) {
        dec_p2p_combine_epilogue_vec4_kernel<true, false><<<total_blocks, 256u, 0, cs>>>(
            reinterpret_cast<const float4*>(a.parts), a.weights,
            reinterpret_cast<const float4*>(a.shared),
            reinterpret_cast<float4*>(a.peer_bo_out),
            reinterpret_cast<float4*>(a.local_bo_opt),
            n4, n_x_blocks, nullptr, a.local_cta_ctr, a.peer_flag_out, a.publish_gen, drop_u32);
    } else {
        dec_p2p_combine_epilogue_vec4_kernel<false, false><<<total_blocks, 256u, 0, cs>>>(
            reinterpret_cast<const float4*>(a.parts), a.weights,
            reinterpret_cast<const float4*>(a.shared),
            reinterpret_cast<float4*>(a.peer_bo_out),
            reinterpret_cast<float4*>(a.local_bo_opt),
            n4, n_x_blocks, nullptr, a.local_cta_ctr, a.peer_flag_out, a.publish_gen, drop_u32);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_dec_p2p_unpack_fp32_agx(const float* local_hin_base, int T_win, int64_t N, int64_t HC,
                                 float* R_dst, float* bo_dst, float* inj2_dst,
                                 uint32_t* local_sem_wait_opt, uint32_t target_gen, bool reset_sem_after,
                                 const uint32_t* d_abort_opt, uint32_t* d_fault_opt,
                                 uint64_t timeout_ns, void* stream,
                                 uint32_t* unpack_sem_ctr_opt) noexcept {
    if (local_hin_base == nullptr || R_dst == nullptr || bo_dst == nullptr || inj2_dst == nullptr || stream == nullptr) {
        return false;
    }
    if (T_win <= 0 || N <= 0 || HC <= 0 || (N & 3ll) != 0ll) return false;
    if (((reinterpret_cast<uintptr_t>(local_hin_base) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(R_dst) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bo_dst) & 15u) != 0u)) {
        return false;
    }

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t r_n4 = (static_cast<int64_t>(T_win) * HC * N) >> 2;
    const int64_t bo_n4 = (static_cast<int64_t>(T_win) * N) >> 2;
    const int64_t inj_floats = static_cast<int64_t>(T_win) * HC;
    const int64_t total_n4 = r_n4 + bo_n4;
    const unsigned blocks = static_cast<unsigned>(
        std::max<int64_t>(1ll, std::min<int64_t>((total_n4 + 255ll) / 256ll, 64ll)));

    if (local_sem_wait_opt != nullptr) {
        // Local-VRAM multi-CTA guard: NEVER spin 64 CTAs against host-mapped memory (avoids 64x PCIe read storm).
        bool sem_is_local_vram = false;
        {
            ScopedCaptureRelaxed relax;
            int cur_dev = -1;
            cudaPointerAttributes attr{};
            if (cudaGetDevice(&cur_dev) == cudaSuccess &&
                cudaPointerGetAttributes(&attr, local_sem_wait_opt) == cudaSuccess &&
                attr.type == cudaMemoryTypeDevice && attr.device == cur_dev) {
                sem_is_local_vram = true;
            } else {
                (void) cudaGetLastError();
            }
        }
        // Fused 1-kernel doorbell wait + unpack:
        //   - Multi-CTA 1-K doorbell ONLY when semaphore is in local VRAM and (!reset_sem_after or unpack_sem_ctr_opt != nullptr).
        //   - Compact payloads (<= 240 KiB, T<=6): 1-CTA 512T 1-K doorbell (1 thread polls; safe for host-mapped & local VRAM).
        //   - Otherwise: safe 1-thread wait_reset + 64-CTA unpack.
        if (sem_is_local_vram && (!reset_sem_after || unpack_sem_ctr_opt != nullptr)) {
            dec_p2p_wait_unpack_multi_agx_kernel<<<blocks, 256u, 0, cs>>>(
                local_sem_wait_opt, target_gen, reset_sem_after, unpack_sem_ctr_opt,
                d_abort_opt, d_fault_opt, timeout_ns,
                local_hin_base, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
            return cudaGetLastError() == cudaSuccess;
        }
        if (total_n4 <= 15360ll) {
            dec_p2p_wait_unpack_1cta_agx_kernel<<<1u, 512u, 0, cs>>>(
                local_sem_wait_opt, target_gen, reset_sem_after,
                d_abort_opt, d_fault_opt, timeout_ns,
                local_hin_base, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
            return cudaGetLastError() == cudaSuccess;
        }
        dec_p2p_wait_reset_sem_agx_kernel<<<1u, 32u, 0, cs>>>(
            local_sem_wait_opt, target_gen, reset_sem_after, d_abort_opt, d_fault_opt, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    dec_p2p_unpack_fp32_agx_kernel<<<blocks, 256u, 0, cs>>>(
        local_hin_base, R_dst, bo_dst, inj2_dst, r_n4, bo_n4, inj_floats);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
