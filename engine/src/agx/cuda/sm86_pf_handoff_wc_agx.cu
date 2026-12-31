// src/agx/cuda/sm86_pf_handoff_wc_agx.cu - Double-buffered pinned/WC Zero-D2D & Pipelined-DMA
// streaming prefill handoff kernels and channel implementation (`STRATA_SM86_PF_HANDOFF_WC`, default 0).
//
// Design & SASS Invariants (0 B ptxas reg-spills, 100% occupancy on sm_86 & sm_89):
//   - Zero-D2D FP32 (`sm86_pf_handoff_send_fp32_agx` / `sm86_pf_handoff_recv_fp32_agx`):
//       Exact 0-ULP bit-for-bit transfer (`memcmp == 0`) using 128-bit streaming posted stores
//       (`STG.E.EF.128`) and coherent `LDG.E.NA.128 desc[UR*]` (`CONSTANT=0`) with exact 32-bit
//       coherent tails for arbitrary odd `T * D` shapes.
//   - Zero-D2D / Pipelined pow2-FP16 (`sm86_pf_handoff_pack_send_pow2_fp16_agx` /
//     `sm86_pf_handoff_recv_unpack_pow2_fp16_agx`):
//       Bit-exact match vs `pf_handoff_pack_pow2_fp16_cpu` / `pf_handoff_unpack_pow2_fp16_cpu`
//       (2x wire reduction for PCIe Gen4 x4) across arbitrary `T`, `D` (`2048`, `8192`, odd tails),
//       emitting `STG.E.EF.128` and coherent `LDG.E.NA.128 desc[UR*]` (`CONSTANT=0`).
//   - Lock-Free Per-Slice Release/Acquire Synchronization:
//       1-thread `sm86_pf_handoff_sem_wait_agx_kernel` (zero SM starvation / zero multi-CTA PCIe
//       poll storm) polling separate non-WC coherent control page with `ld.acquire.sys.global.u32`,
//       `abort_flag` escape, and bounded `%globaltimer` watchdog + exponential `nanosleep`.
//
// Compiled into strata_kernels WITHOUT -use_fast_math (exact IEEE FP32/FP16 semantics).

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/sm86_l2_evict.cuh"
#include "strata/agx/sm86_pf_handoff_wc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::agx {
namespace cuda {
namespace {

__device__ __forceinline__ uint16_t sm86_ldg_u16_ef_coherent(const uint16_t* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v = 0u;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v)
                 : "l"(ptr), "l"(policy)
                 : "memory");
    return v;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ void sm86_stg_u16_cs(uint16_t* ptr, uint16_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(ptr), "h"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void sm86_pf_compute_pow2_scale(float amax, float& scale, float& inv_scale) {
    if (!isfinite(amax) || amax == 0.0f || (amax >= 1.0f && amax <= 32768.0f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    const uint32_t bits = __float_as_uint(amax);
    const int e = static_cast<int>((bits >> 23) & 0xffu) - 127;
    int k = e - 14;
    if (k < -120) k = -120;
    if (k > 120) k = 120;
    scale = __uint_as_float(static_cast<uint32_t>(k + 127) << 23);
    inv_scale = __uint_as_float(static_cast<uint32_t>(-k + 127) << 23);
}

__device__ __forceinline__ uint16_t sm86_pf_pack1_fp16(float v, float inv_s) {
    const __half h = __float2half_rn(v * inv_s);
    uint16_t u = 0u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float sm86_pf_unpack1_fp16(uint16_t u, float sc) {
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h) * sc;
}

__device__ __forceinline__ uint2 sm86_pf_pack4_fp16(float4 v, float inv_s) {
    const __half2 h0 = __float22half2_rn(make_float2(v.x * inv_s, v.y * inv_s));
    const __half2 h1 = __float22half2_rn(make_float2(v.z * inv_s, v.w * inv_s));
    uint2 out;
    memcpy(&out.x, &h0, sizeof(out.x));
    memcpy(&out.y, &h1, sizeof(out.y));
    return out;
}

__device__ __forceinline__ float4 sm86_pf_unpack4_fp16(uint2 p, float sc) {
    __half2 h0, h1;
    memcpy(&h0, &p.x, sizeof(h0));
    memcpy(&h1, &p.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
}

// 1-thread coherent acquire semaphore wait (separate non-WC control page, zero SM starvation).
__global__ void __launch_bounds__(32)
sm86_pf_handoff_sem_wait_agx_kernel(const uint32_t* sem_ptr, uint32_t target_gen,
                                    const uint32_t* d_abort, uint32_t* d_fault, uint64_t timeout_ns) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        (void) bar1_sem_wait_local_u32(sem_ptr, target_gen, d_abort, d_fault, timeout_ns);
    }
}

// Single-warp reverse credit release for all active slices of a completed sub-chunked receive.
__global__ void __launch_bounds__(32)
sm86_pf_handoff_release_free_all_agx_kernel(uint32_t* slice_free_base,
                                            int active_slices,
                                            uint32_t free_gen,
                                            const uint32_t* d_abort,
                                            const uint32_t* d_fault) {
    const int p = static_cast<int>(threadIdx.x);
    if (p >= active_slices) return;
    if ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
        (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) {
        return;
    }
    bar1_st_release_sys_u32(slice_free_base + p, free_gen);
}

// Abort/fault-safe multi-CTA local arrival + single system release publish.
// Every CTA participates in updating/resetting local_counter even if abort/fault flips mid-launch.
__device__ __forceinline__ void sm86_multi_cta_publish_abort_safe(
    uint32_t* local_counter,
    uint32_t* peer_flag_ptr,
    uint32_t gen,
    const uint32_t* d_abort,
    const uint32_t* d_fault,
    uint32_t s_aborted) {
    if (gridDim.x == 1u) {
        if (s_aborted == 0u) {
            bar1_fence_acq_rel_sys();
        }
        __syncthreads();
        if (threadIdx.x == 0u && s_aborted == 0u) {
            const uint32_t ab_v = (d_abort != nullptr) ? bar1_ld_acquire_sys_u32(d_abort) : 0u;
            const uint32_t ft_v = (d_fault != nullptr) ? bar1_ld_acquire_sys_u32(d_fault) : 0u;
            if (ab_v == 0u && ft_v == 0u) {
                bar1_st_release_sys_u32(peer_flag_ptr, gen);
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (s_aborted == 0u) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (s_aborted != 0u) {
            atomicOr(local_counter, 0x80000000u);
        }
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(local_counter)
                     : "memory");
        if ((prev & 0x7FFFFFFFu) == gridDim.x - 1u) {
            atomicExch(local_counter, 0u);
            if (s_aborted == 0u && (prev & 0x80000000u) == 0u) {
                const uint32_t ab_v = (d_abort != nullptr) ? bar1_ld_acquire_sys_u32(d_abort) : 0u;
                const uint32_t ft_v = (d_fault != nullptr) ? bar1_ld_acquire_sys_u32(d_fault) : 0u;
                if (ab_v == 0u && ft_v == 0u) {
                    bar1_st_release_sys_u32(peer_flag_ptr, gen);
                }
            }
        }
    }
#else
    if (s_aborted == 0u) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (s_aborted != 0u) {
            atomicOr(local_counter, 0x80000000u);
        }
        const uint32_t prev = atomicAdd(local_counter, 1u);
        if ((prev & 0x7FFFFFFFu) == gridDim.x - 1u) {
            __threadfence_system();
            atomicExch(local_counter, 0u);
            if (s_aborted == 0u && (prev & 0x80000000u) == 0u) {
                const uint32_t ab_v = (d_abort != nullptr) ? bar1_ld_acquire_sys_u32(d_abort) : 0u;
                const uint32_t ft_v = (d_fault != nullptr) ? bar1_ld_acquire_sys_u32(d_fault) : 0u;
                if (ab_v == 0u && ft_v == 0u) {
                    bar1_st_release_sys_u32(peer_flag_ptr, gen);
                }
            }
        }
    }
#endif
}

// 1. Exact 0-ULP FP32 Send (`STG.E.EF.128` -> mapped host buffer + multi-CTA system release).
__global__ void __launch_bounds__(256)
sm86_pf_handoff_send_fp32_agx_kernel(const float* src_fp32,
                                     float* dst_mapped,
                                     int64_t n_floats,
                                     uint32_t* local_cta_ctr,
                                     uint32_t* slice_ready_sem,
                                     uint32_t gen,
                                     const uint32_t* d_abort,
                                     const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const uint64_t ef_pol = sm86_l2_evict_first_policy();
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(src_fp32) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_mapped) & 15u) == 0u);
        if (aligned16) {
            const int64_t n4 = n_floats >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_fp32);
            uint4* d4 = reinterpret_cast<uint4*>(dst_mapped);
            for (int64_t i = gid; i < n4; i += stride) {
                const uint4 v = sm86_ldg_v4_ef_coherent(s4 + i, ef_pol);
                sm86_stg_v4_cs(d4 + i, v);
            }
            const int64_t tail0 = n4 << 2;
            if (gid < n_floats - tail0) {
                const uint32_t v = sm86_ldg_u32_ef_coherent(
                    reinterpret_cast<const uint32_t*>(src_fp32) + tail0 + gid, ef_pol);
                sm86_stg_u32_cs(reinterpret_cast<uint32_t*>(dst_mapped) + tail0 + gid, v);
            }
        } else {
            const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_fp32);
            uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_mapped);
            for (int64_t i = gid; i < n_floats; i += stride) {
                sm86_stg_u32_cs(d1 + i, sm86_ldg_u32_ef_coherent(s1 + i, ef_pol));
            }
        }
    }

    if (slice_ready_sem != nullptr) {
        sm86_multi_cta_publish_abort_safe(local_cta_ctr, slice_ready_sem, gen, d_abort, d_fault, s_aborted);
    }
}

// 2. Exact 0-ULP FP32 Recv (`LDG.E.NA.128 desc[UR*]`, `CONSTANT=0` + reverse `slice_free` release).
__global__ void __launch_bounds__(256)
sm86_pf_handoff_recv_fp32_agx_kernel(const float* src_mapped,
                                     float* dst_fp32,
                                     int64_t n_floats,
                                     uint32_t* local_cta_ctr,
                                     uint32_t* slice_free_sem,
                                     uint32_t free_gen,
                                     const uint32_t* d_abort,
                                     const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const uint64_t ef_pol = sm86_l2_evict_first_policy();
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(src_mapped) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_fp32) & 15u) == 0u);
        if (aligned16) {
            const int64_t n4 = n_floats >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_mapped);
            uint4* d4 = reinterpret_cast<uint4*>(dst_fp32);
            for (int64_t i = gid; i < n4; i += stride) {
                const uint4 v = sm86_ldg_v4_ef_coherent(s4 + i, ef_pol);
                sm86_stg_v4_cs(d4 + i, v);
            }
            const int64_t tail0 = n4 << 2;
            if (gid < n_floats - tail0) {
                const uint32_t v = sm86_ldg_u32_ef_coherent(
                    reinterpret_cast<const uint32_t*>(src_mapped) + tail0 + gid, ef_pol);
                sm86_stg_u32_cs(reinterpret_cast<uint32_t*>(dst_fp32) + tail0 + gid, v);
            }
        } else {
            const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_mapped);
            uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_fp32);
            for (int64_t i = gid; i < n_floats; i += stride) {
                sm86_stg_u32_cs(d1 + i, sm86_ldg_u32_ef_coherent(s1 + i, ef_pol));
            }
        }
    }

    if (slice_free_sem != nullptr) {
        sm86_multi_cta_publish_abort_safe(local_cta_ctr, slice_free_sem, free_gen, d_abort, d_fault, s_aborted);
    }
}

// 3. Per-Stream Exact Pow2-FP16 Pack + Send (`STG.E.EF.128` -> mapped host / staging + release).
__global__ void __launch_bounds__(256)
sm86_pf_handoff_pack_send_pow2_fp16_agx_kernel(const float* src_fp32,
                                               uint8_t* dst_mapped,
                                               int64_t T,
                                               PfHandoffPow2Layout lay,
                                               uint32_t* local_cta_ctr,
                                               uint32_t* slice_ready_sem,
                                               uint32_t gen,
                                               const uint32_t* d_abort,
                                               const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    __shared__ float s_wmax[8];
    __shared__ float s_inv_s;
    const uint32_t tid_b = threadIdx.x;
    if (tid_b == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
        const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;
        const uint32_t lane = tid_b & 31u;
        const uint32_t warp = tid_b >> 5;
        const uint64_t ef_pol = sm86_l2_evict_first_policy();

        for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const float* src_g = src_fp32 + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);
        uint8_t* rp = dst_mapped + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        uint16_t* dst16_g = reinterpret_cast<uint16_t*>(rp) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst16_g) & 15u) == 0u);
        const bool can_vec8 = ((glen & 7ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst16_g) & 15u) == 0u);

        float a = 0.0f;
        float4 reg0{}, reg1{};
        if (fast_2048) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_g);
            const uint4 u0 = sm86_ldg_v4_ef_coherent(s4 + tid_b * 2u, ef_pol);
            const uint4 u1 = sm86_ldg_v4_ef_coherent(s4 + tid_b * 2u + 1u, ef_pol);
            reg0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
            reg1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
            a = fmaxf(fmaxf(fabsf(reg0.x), fabsf(reg0.y)), fmaxf(fabsf(reg0.z), fabsf(reg0.w)));
            a = fmaxf(a, fmaxf(fmaxf(fabsf(reg1.x), fabsf(reg1.y)), fmaxf(fabsf(reg1.z), fabsf(reg1.w))));
        } else if (can_vec8) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const uint4* s4 = reinterpret_cast<const uint4*>(src_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                const uint4 u = sm86_ldg_v4_ef_coherent(s4 + i, ef_pol);
                a = fmaxf(a, fmaxf(fmaxf(fabsf(__uint_as_float(u.x)), fabsf(__uint_as_float(u.y))),
                                   fmaxf(fabsf(__uint_as_float(u.z)), fabsf(__uint_as_float(u.w)))));
            }
        } else {
            const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_g);
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                const float fv = __uint_as_float(sm86_ldg_u32_ef_coherent(s1 + i, ef_pol));
                a = fmaxf(a, fabsf(fv));
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0u) s_wmax[warp] = a;
        __syncthreads();
        if (warp == 0u) {
            float b = (lane < 8u) ? s_wmax[lane] : 0.0f;
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 4));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 2));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 1));
            if (lane == 0u) {
                float sc = 1.0f, inv_sc = 1.0f;
                sm86_pf_compute_pow2_scale(b, sc, inv_sc);
                sm86_stg_u32_cs(reinterpret_cast<uint32_t*>(rp + lay.sc_off) + g, __float_as_uint(sc));
                s_inv_s = inv_sc;
            }
        }
        __syncthreads();
        const float inv_s = s_inv_s;

        if (fast_2048) {
            const uint2 p0 = sm86_pf_pack4_fp16(reg0, inv_s);
            const uint2 p1 = sm86_pf_pack4_fp16(reg1, inv_s);
            sm86_stg_v4_cs(reinterpret_cast<uint4*>(dst16_g) + tid_b, make_uint4(p0.x, p0.y, p1.x, p1.y));
        } else if (can_vec8) {
            const uint32_t n8 = static_cast<uint32_t>(glen >> 3);
            const uint4* s4 = reinterpret_cast<const uint4*>(src_g);
            uint4* d4 = reinterpret_cast<uint4*>(dst16_g);
            for (uint32_t i = tid_b; i < n8; i += 256u) {
                const uint4 u0 = sm86_ldg_v4_ef_coherent(s4 + i * 2u, ef_pol);
                const uint4 u1 = sm86_ldg_v4_ef_coherent(s4 + i * 2u + 1u, ef_pol);
                const float4 f0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
                const float4 f1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
                const uint2 p0 = sm86_pf_pack4_fp16(f0, inv_s);
                const uint2 p1 = sm86_pf_pack4_fp16(f1, inv_s);
                sm86_stg_v4_cs(d4 + i, make_uint4(p0.x, p0.y, p1.x, p1.y));
            }
        } else {
            const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_g);
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                const float fv = __uint_as_float(sm86_ldg_u32_ef_coherent(s1 + i, ef_pol));
                sm86_stg_u16_cs(dst16_g + i, sm86_pf_pack1_fp16(fv, inv_s));
            }
        }
        __syncthreads();
        }
    }

    if (slice_ready_sem != nullptr) {
        sm86_multi_cta_publish_abort_safe(local_cta_ctr, slice_ready_sem, gen, d_abort, d_fault, s_aborted);
    }
}

// 4. Per-Stream Exact Pow2-FP16 Recv + Unpack (`LDG.E.NA.128 desc[UR*]`, `CONSTANT=0` + reverse credit).
__global__ void __launch_bounds__(256)
sm86_pf_handoff_recv_unpack_pow2_fp16_agx_kernel(const uint8_t* src_mapped,
                                                 float* dst_fp32,
                                                 int64_t T,
                                                 PfHandoffPow2Layout lay,
                                                 uint32_t* local_cta_ctr,
                                                 uint32_t* slice_free_sem,
                                                 uint32_t free_gen,
                                                 const uint32_t* d_abort,
                                                 const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    __shared__ float s_sc;
    const uint32_t tid_b = threadIdx.x;
    if (tid_b == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
        const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;
        const uint64_t ef_pol = sm86_l2_evict_first_policy();

        for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const uint8_t* rp = src_mapped + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        if (tid_b == 0u) {
            const uint32_t sc_u = sm86_ldg_u32_ef_coherent(
                reinterpret_cast<const uint32_t*>(rp + lay.sc_off) + g, ef_pol);
            s_sc = __uint_as_float(sc_u);
        }
        __syncthreads();
        const float sc = s_sc;

        const uint16_t* src16_g = reinterpret_cast<const uint16_t*>(rp) + static_cast<size_t>(c0);
        float* dst_g = dst_fp32 + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src16_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);
        const bool can_vec8 = ((glen & 7ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src16_g) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);

        if (fast_2048) {
            const uint4 p = sm86_ldg_v4_ef_coherent(reinterpret_cast<const uint4*>(src16_g) + tid_b, ef_pol);
            const float4 f0 = sm86_pf_unpack4_fp16(make_uint2(p.x, p.y), sc);
            const float4 f1 = sm86_pf_unpack4_fp16(make_uint2(p.z, p.w), sc);
            uint4* d4 = reinterpret_cast<uint4*>(dst_g);
            sm86_stg_v4_cs(d4 + tid_b * 2u,
                           make_uint4(__float_as_uint(f0.x), __float_as_uint(f0.y), __float_as_uint(f0.z), __float_as_uint(f0.w)));
            sm86_stg_v4_cs(d4 + tid_b * 2u + 1u,
                           make_uint4(__float_as_uint(f1.x), __float_as_uint(f1.y), __float_as_uint(f1.z), __float_as_uint(f1.w)));
        } else if (can_vec8) {
            const uint32_t n8 = static_cast<uint32_t>(glen >> 3);
            const uint4* s4 = reinterpret_cast<const uint4*>(src16_g);
            uint4* d4 = reinterpret_cast<uint4*>(dst_g);
            for (uint32_t i = tid_b; i < n8; i += 256u) {
                const uint4 p = sm86_ldg_v4_ef_coherent(s4 + i, ef_pol);
                const float4 f0 = sm86_pf_unpack4_fp16(make_uint2(p.x, p.y), sc);
                const float4 f1 = sm86_pf_unpack4_fp16(make_uint2(p.z, p.w), sc);
                sm86_stg_v4_cs(d4 + i * 2u,
                               make_uint4(__float_as_uint(f0.x), __float_as_uint(f0.y), __float_as_uint(f0.z), __float_as_uint(f0.w)));
                sm86_stg_v4_cs(d4 + i * 2u + 1u,
                               make_uint4(__float_as_uint(f1.x), __float_as_uint(f1.y), __float_as_uint(f1.z), __float_as_uint(f1.w)));
            }
        } else {
            uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_g);
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                const uint16_t h = sm86_ldg_u16_ef_coherent(src16_g + i, ef_pol);
                sm86_stg_u32_cs(d1 + i, __float_as_uint(sm86_pf_unpack1_fp16(h, sc)));
            }
        }
        __syncthreads();
        }
    }

    if (slice_free_sem != nullptr) {
        sm86_multi_cta_publish_abort_safe(local_cta_ctr, slice_free_sem, free_gen, d_abort, d_fault, s_aborted);
    }
}

inline unsigned choose_grid_blocks(int64_t work_items, unsigned max_blocks) noexcept {
    if (work_items <= 0) return 1u;
    const uint64_t needed = (static_cast<uint64_t>(work_items) + 255ull) / 256ull;
    return static_cast<unsigned>(std::max<uint64_t>(1ull, std::min<uint64_t>(needed, static_cast<uint64_t>(max_blocks))));
}

inline void host_atomic_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#elif defined(_MSC_VER)
    _InterlockedExchange(reinterpret_cast<long*>(ptr), static_cast<long>(val));
#else
    std::atomic_thread_fence(std::memory_order_release);
    *ptr = val;
#endif
}

inline uint32_t host_atomic_load_acquire_u32(const uint32_t* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(
        _InterlockedOr(const_cast<long*>(reinterpret_cast<const long*>(ptr)), 0));
#else
    const uint32_t v = *ptr;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#endif
}

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedCudaDevice(int target) noexcept {
        if (target >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) {
                switched = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    ~ScopedCudaDevice() noexcept {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};

}  // namespace

bool sm86_pf_handoff_send_fp32_agx(const float* src_fp32, float* dst_mapped,
                                   int64_t n_floats, uint32_t* local_cta_ctr,
                                   uint32_t* slice_ready_sem, uint32_t gen,
                                   const uint32_t* wait_free_sem, uint32_t wait_free_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept {
    if (n_floats <= 0) return true;
    if (src_fp32 == nullptr || dst_mapped == nullptr) return false;
    if (slice_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (wait_free_sem != nullptr && wait_free_gen != 0u) {
        sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
            wait_free_sem, wait_free_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const unsigned blocks = choose_grid_blocks((n_floats + 3ll) >> 2, 64u);
    sm86_pf_handoff_send_fp32_agx_kernel<<<blocks, 256u, 0, cs>>>(
        src_fp32, dst_mapped, n_floats, local_cta_ctr, slice_ready_sem, gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

bool sm86_pf_handoff_recv_fp32_agx(const uint32_t* slice_ready_sem, uint32_t target_gen,
                                   const float* src_mapped, float* dst_fp32,
                                   int64_t n_floats, uint32_t* local_cta_ctr,
                                   uint32_t* slice_free_sem, uint32_t free_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept {
    if (n_floats <= 0) return true;
    if (src_mapped == nullptr || dst_fp32 == nullptr) return false;
    if (slice_free_sem != nullptr && local_cta_ctr == nullptr) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (slice_ready_sem != nullptr && target_gen != 0u) {
        sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
            slice_ready_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const unsigned blocks = choose_grid_blocks((n_floats + 3ll) >> 2, 64u);
    sm86_pf_handoff_recv_fp32_agx_kernel<<<blocks, 256u, 0, cs>>>(
        src_mapped, dst_fp32, n_floats, local_cta_ctr, slice_free_sem, free_gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

bool sm86_pf_handoff_pack_send_pow2_fp16_agx(const float* src_fp32, uint8_t* dst_mapped,
                                             int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                             uint32_t* slice_ready_sem, uint32_t gen,
                                             const uint32_t* wait_free_sem, uint32_t wait_free_gen,
                                             const uint32_t* d_abort, uint32_t* d_fault,
                                             uint64_t timeout_ns, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_fp32 == nullptr || dst_mapped == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(dst_mapped) & 15u) != 0u) return false;
    if (slice_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (wait_free_sem != nullptr && wait_free_gen != 0u) {
        sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
            wait_free_sem, wait_free_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1ull, std::min<uint64_t>(total_vecs, 64ull)));
    sm86_pf_handoff_pack_send_pow2_fp16_agx_kernel<<<blocks, 256u, 0, cs>>>(
        src_fp32, dst_mapped, T, lay, local_cta_ctr, slice_ready_sem, gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

bool sm86_pf_handoff_recv_unpack_pow2_fp16_agx(const uint32_t* slice_ready_sem, uint32_t target_gen,
                                               const uint8_t* src_mapped, float* dst_fp32,
                                               int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                               uint32_t* slice_free_sem, uint32_t free_gen,
                                               const uint32_t* d_abort, uint32_t* d_fault,
                                               uint64_t timeout_ns, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_mapped == nullptr || dst_fp32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(src_mapped) & 15u) != 0u) return false;
    if (slice_free_sem != nullptr && local_cta_ctr == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (slice_ready_sem != nullptr && target_gen != 0u) {
        sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
            slice_ready_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1ull, std::min<uint64_t>(total_vecs, 64ull)));
    sm86_pf_handoff_recv_unpack_pow2_fp16_agx_kernel<<<blocks, 256u, 0, cs>>>(
        src_mapped, dst_fp32, T, lay, local_cta_ctr, slice_free_sem, free_gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

// =================================================================================================
// Sm86PfHandoffWcChannel implementation
// =================================================================================================

Sm86PfHandoffWcChannel::~Sm86PfHandoffWcChannel() noexcept {
    destroy();
}

bool Sm86PfHandoffWcChannel::init(const Sm86PfHandoffConfig& cfg) noexcept {
    destroy();
    if (cfg.mode == Sm86PfHandoffWcMode::kOff || cfg.max_rows <= 0 || cfg.dim <= 0) {
        return false;
    }
    cfg_ = cfg;
    cfg_.n_slices = sm86_pf_handoff_clamp_slices(cfg.n_slices);
    if (cfg_.timeout_ns == 0ull) cfg_.timeout_ns = kSm86PfHandoffDefToNs;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    prod_dev_ = (cfg_.prod_dev >= 0) ? cfg_.prod_dev : cur_dev;
    cons_dev_ = (cfg_.cons_dev >= 0) ? cfg_.cons_dev : prod_dev_;

    const size_t row_b = sm86_pf_handoff_row_bytes(cfg_.mode, cfg_.dim);
    if (row_b == 0u) return false;
    slot_bytes_ = (static_cast<size_t>(cfg_.max_rows) * row_b + 4095u) & ~size_t(4095u);

    const unsigned payload_flags =
        cudaHostAllocMapped | cudaHostAllocPortable |
        (cfg_.use_wc_host ? cudaHostAllocWriteCombined : 0u);

    // 1. Reuse borrowed pinned host payload slots (upstream m.hand[0..1], +0 MiB cudaHostAlloc) when
    //    supplied and large enough; otherwise allocate two double-buffered pinned host payload slots.
    const bool borrow_payload =
        (cfg_.ext_payload[0] != nullptr && cfg_.ext_payload[1] != nullptr &&
         cfg_.ext_payload_bytes >= slot_bytes_ && !cfg_.use_wc_host);
    owns_payload_ = !borrow_payload;
    for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
        if (borrow_payload) {
            h_payload_[s] = cfg_.ext_payload[s];
        } else if (cudaHostAlloc(&h_payload_[s], slot_bytes_, payload_flags) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
    }

    // 2. Allocate SEPARATE non-WC coherent pinned control page (NEVER WriteCombined)
    void* ctrl_raw = nullptr;
    if (cudaHostAlloc(&ctrl_raw, sizeof(Sm86PfHandoffCtrlPage),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        destroy();
        return false;
    }
    h_ctrl_ = static_cast<Sm86PfHandoffCtrlPage*>(ctrl_raw);
    std::memset(h_ctrl_, 0, sizeof(Sm86PfHandoffCtrlPage));

    // 3. Query per-device mapped pointers, create completion events, and allocate local CTA counters
    const size_t ctr_bytes = static_cast<size_t>(kSm86PfHandoffMaxSlots * kSm86PfHandoffMaxSlices) * sizeof(uint32_t);
    const int64_t max_slice_rows = (cfg_.max_rows + cfg_.n_slices - 1) / cfg_.n_slices;
    const bool need_pow2_stage =
        (cfg_.transport == Sm86PfHandoffTransport::kPipelinedDma) &&
        (cfg_.mode == Sm86PfHandoffWcMode::kPow2Fp16);
    slice_stage_bytes_ = need_pow2_stage
                             ? ((static_cast<size_t>(max_slice_rows) * row_b + 255u) & ~size_t(255u))
                             : 0u;

    {
        cuda::ScopedCudaDevice sd(prod_dev_);
        void* ctrl_dev_p = nullptr;
        if (cudaHostGetDevicePointer(&ctrl_dev_p, h_ctrl_, 0u) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        d_ctrl_prod_ = static_cast<Sm86PfHandoffCtrlPage*>(ctrl_dev_p);
        if (cfg_.transport == Sm86PfHandoffTransport::kZeroD2dKernel) {
            for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
                if (cudaHostGetDevicePointer(&d_payload_prod_[s], h_payload_[s], 0u) != cudaSuccess) {
                    (void) cudaGetLastError();
                    destroy();
                    return false;
                }
            }
        }
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        prod_done_ev_ = ev;
        prod_ev_armed_ = false;
        if (cudaMalloc(&d_prod_ctrs_, ctr_bytes) != cudaSuccess ||
            cudaMemset(d_prod_ctrs_, 0, ctr_bytes) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        if (slice_stage_bytes_ > 0u) {
            if (cudaMalloc(&d_prod_stage_, 2u * slice_stage_bytes_) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
        }
    }
    {
        cuda::ScopedCudaDevice sd(cons_dev_);
        void* ctrl_dev_c = nullptr;
        if (cudaHostGetDevicePointer(&ctrl_dev_c, h_ctrl_, 0u) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        d_ctrl_cons_ = static_cast<Sm86PfHandoffCtrlPage*>(ctrl_dev_c);
        if (cfg_.transport == Sm86PfHandoffTransport::kZeroD2dKernel) {
            for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
                if (cudaHostGetDevicePointer(&d_payload_cons_[s], h_payload_[s], 0u) != cudaSuccess) {
                    (void) cudaGetLastError();
                    destroy();
                    return false;
                }
            }
        }
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        cons_done_ev_ = ev;
        cons_ev_armed_ = false;
        if (cudaMalloc(&d_cons_ctrs_, ctr_bytes) != cudaSuccess ||
            cudaMemset(d_cons_ctrs_, 0, ctr_bytes) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        if (slice_stage_bytes_ > 0u) {
            if (cudaMalloc(&d_cons_stage_, 2u * slice_stage_bytes_) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
        }
    }

    tracker_.reset();
    initialized_ = true;
    return true;
}

void Sm86PfHandoffWcChannel::reset() noexcept {
    if (!initialized_) return;
    if (h_ctrl_ != nullptr) {
        std::memset(h_ctrl_, 0, sizeof(Sm86PfHandoffCtrlPage));
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const size_t ctr_bytes = static_cast<size_t>(kSm86PfHandoffMaxSlots * kSm86PfHandoffMaxSlices) * sizeof(uint32_t);
    if (d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        (void) cudaMemset(d_prod_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
    if (d_cons_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(cons_dev_);
        (void) cudaMemset(d_cons_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
    tracker_.reset();
}

void Sm86PfHandoffWcChannel::signal_abort() noexcept {
    if (h_ctrl_ == nullptr) return;
    cuda::host_atomic_store_release_u32(&h_ctrl_->abort_flag, 1u);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

uint32_t Sm86PfHandoffWcChannel::fault_flag() const noexcept {
    if (h_ctrl_ == nullptr) return 0u;
    return cuda::host_atomic_load_acquire_u32(&h_ctrl_->fault_flag);
}

void Sm86PfHandoffWcChannel::clear_abort_and_fault() noexcept {
    if (h_ctrl_ != nullptr) {
        cuda::host_atomic_store_release_u32(&h_ctrl_->abort_flag, 0u);
        cuda::host_atomic_store_release_u32(&h_ctrl_->fault_flag, 0u);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const size_t ctr_bytes = static_cast<size_t>(kSm86PfHandoffMaxSlots * kSm86PfHandoffMaxSlices) * sizeof(uint32_t);
    if (d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        (void) cudaMemset(d_prod_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
    if (d_cons_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(cons_dev_);
        (void) cudaMemset(d_cons_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
}

void Sm86PfHandoffWcChannel::destroy() noexcept {
    // 1. Arm abort_flag FIRST so any waiting GPU semaphore kernel exits cleanly.
    signal_abort();
    initialized_ = false;

    // 2. Synchronize channel-owned completion events BEFORE freeing ANY device or mapped host buffer
    //    (prevents GPU MMU page faults / Xid 31 on mid-flight destroy without stalling unrelated streams).
    if (prod_done_ev_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        if (prod_ev_armed_) {
            (void) cudaEventSynchronize(static_cast<cudaEvent_t>(prod_done_ev_));
            prod_ev_armed_ = false;
        }
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(prod_done_ev_));
        prod_done_ev_ = nullptr;
    }
    if (cons_done_ev_ != nullptr) {
        cuda::ScopedCudaDevice sd(cons_dev_);
        if (cons_ev_armed_) {
            (void) cudaEventSynchronize(static_cast<cudaEvent_t>(cons_done_ev_));
            cons_ev_armed_ = false;
        }
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(cons_done_ev_));
        cons_done_ev_ = nullptr;
    }

    // 3. Now safe to free device and pinned host buffers.
    if (d_cons_stage_ != nullptr || d_cons_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(cons_dev_);
        if (d_cons_stage_ != nullptr) { (void) cudaFree(d_cons_stage_); d_cons_stage_ = nullptr; }
        if (d_cons_ctrs_ != nullptr) { (void) cudaFree(d_cons_ctrs_); d_cons_ctrs_ = nullptr; }
    }
    if (d_prod_stage_ != nullptr || d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        if (d_prod_stage_ != nullptr) { (void) cudaFree(d_prod_stage_); d_prod_stage_ = nullptr; }
        if (d_prod_ctrs_ != nullptr) { (void) cudaFree(d_prod_ctrs_); d_prod_ctrs_ = nullptr; }
    }
    if (h_ctrl_ != nullptr) {
        (void) cudaFreeHost(h_ctrl_);
        h_ctrl_ = nullptr;
        d_ctrl_prod_ = nullptr;
        d_ctrl_cons_ = nullptr;
    }
    for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
        if (h_payload_[s] != nullptr) {
            if (owns_payload_) {
                (void) cudaFreeHost(h_payload_[s]);
            }
            h_payload_[s] = nullptr;
            d_payload_prod_[s] = nullptr;
            d_payload_cons_[s] = nullptr;
        }
    }
    owns_payload_ = true;
    slot_bytes_ = 0u;
    slice_stage_bytes_ = 0u;
    tracker_.reset();
    (void) cudaGetLastError();
}

uint32_t* Sm86PfHandoffWcChannel::dev_slice_ready_ptr(int slot, int slice, bool for_consumer) const noexcept {
    Sm86PfHandoffCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    if (dc == nullptr || slot < 0 || slot >= kSm86PfHandoffMaxSlots ||
        slice < 0 || slice >= kSm86PfHandoffMaxSlices) {
        return nullptr;
    }
    return &dc->slice_ready[slot][slice];
}

uint32_t* Sm86PfHandoffWcChannel::dev_slice_free_ptr(int slot, int slice, bool for_consumer) const noexcept {
    Sm86PfHandoffCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    if (dc == nullptr || slot < 0 || slot >= kSm86PfHandoffMaxSlots ||
        slice < 0 || slice >= kSm86PfHandoffMaxSlices) {
        return nullptr;
    }
    return &dc->slice_free[slot][slice];
}

uint32_t* Sm86PfHandoffWcChannel::dev_abort_ptr(bool for_consumer) const noexcept {
    Sm86PfHandoffCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    return (dc != nullptr) ? &dc->abort_flag : nullptr;
}

uint32_t* Sm86PfHandoffWcChannel::dev_fault_ptr(bool for_consumer) const noexcept {
    Sm86PfHandoffCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    return (dc != nullptr) ? &dc->fault_flag : nullptr;
}

bool Sm86PfHandoffWcChannel::enqueue_send(const float* src_fp32, int64_t T, void* prod_stream,
                                          int& slot_out, uint32_t& gen_out) noexcept {
    if (!initialized_ || src_fp32 == nullptr || T <= 0 || T > cfg_.max_rows) return false;
    cuda::ScopedCudaDevice sd(prod_dev_);
    const int active_slices = static_cast<int>(std::min<int64_t>(T, static_cast<int64_t>(cfg_.n_slices)));
    const auto prev_tracker = tracker_;
    const auto ticket = tracker_.acquire_send(active_slices);
    slot_out = ticket.slot;
    gen_out = ticket.gen;

    const size_t row_b = sm86_pf_handoff_row_bytes(cfg_.mode, cfg_.dim);
    cudaStream_t cs = static_cast<cudaStream_t>(prod_stream);
    bool ok = true;
    int fail_p = -1;

    for (int p = 0; p < active_slices; ++p) {
        int64_t r0 = 0, nr = 0;
        sm86_pf_handoff_slice_bounds(T, cfg_.n_slices, p, r0, nr);
        if (nr <= 0) continue;

        uint32_t* ctr = d_prod_ctrs_ + ticket.slot * kSm86PfHandoffMaxSlices + p;
        uint32_t* ready_sem = dev_slice_ready_ptr(ticket.slot, p, false);
        const uint32_t wfg = ticket.wait_free_gen[p];
        const uint32_t* free_sem = (wfg != 0u) ? dev_slice_free_ptr(ticket.slot, p, false) : nullptr;
        uint32_t* abort_p = dev_abort_ptr(false);
        uint32_t* fault_p = dev_fault_ptr(false);

        const float* src_p = src_fp32 + static_cast<size_t>(r0) * static_cast<size_t>(cfg_.dim);
        const size_t host_byte_off = static_cast<size_t>(r0) * row_b;

        if (cfg_.transport == Sm86PfHandoffTransport::kPipelinedDma) {
            if (free_sem != nullptr) {
                cuda::sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
                    free_sem, wfg, abort_p, fault_p, cfg_.timeout_ns);
                if (cudaGetLastError() != cudaSuccess) { ok = false; fail_p = p; break; }
            }
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                const size_t n_bytes = static_cast<size_t>(nr) * static_cast<size_t>(cfg_.dim) * sizeof(float);
                if (cudaMemcpyAsync(static_cast<uint8_t*>(h_payload_[ticket.slot]) + host_byte_off,
                                    src_p, n_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    fail_p = p;
                    break;
                }
            } else {
                uint8_t* stage = d_prod_stage_ + static_cast<size_t>(p & 1) * slice_stage_bytes_;
                if (!cuda::sm86_pf_handoff_pack_send_pow2_fp16_agx(
                        src_p, stage, nr, cfg_.dim, nullptr, nullptr, 0u,
                        nullptr, 0u, abort_p, fault_p, cfg_.timeout_ns, prod_stream)) {
                    ok = false;
                    fail_p = p;
                    break;
                }
                const size_t n_bytes = static_cast<size_t>(nr) * row_b;
                if (cudaMemcpyAsync(static_cast<uint8_t*>(h_payload_[ticket.slot]) + host_byte_off,
                                    stage, n_bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    fail_p = p;
                    break;
                }
            }
            cuda::sm86_pf_handoff_send_fp32_agx_kernel<<<1u, 1u, 0, cs>>>(
                src_p, static_cast<float*>(d_payload_prod_[ticket.slot]), 0ll,
                ctr, ready_sem, ticket.gen, abort_p, fault_p);
            if (cudaGetLastError() != cudaSuccess) { ok = false; fail_p = p; break; }
        } else {
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                float* dst_p = reinterpret_cast<float*>(
                    static_cast<uint8_t*>(d_payload_prod_[ticket.slot]) + host_byte_off);
                if (!cuda::sm86_pf_handoff_send_fp32_agx(
                        src_p, dst_p, nr * cfg_.dim, ctr, ready_sem, ticket.gen,
                        free_sem, wfg, abort_p, fault_p, cfg_.timeout_ns, prod_stream)) {
                    ok = false;
                    fail_p = p;
                    break;
                }
            } else {
                uint8_t* dst_p = static_cast<uint8_t*>(d_payload_prod_[ticket.slot]) + host_byte_off;
                if (!cuda::sm86_pf_handoff_pack_send_pow2_fp16_agx(
                        src_p, dst_p, nr, cfg_.dim, ctr, ready_sem, ticket.gen,
                        free_sem, wfg, abort_p, fault_p, cfg_.timeout_ns, prod_stream)) {
                    ok = false;
                    fail_p = p;
                    break;
                }
            }
        }
    }

    if (!ok) {
        if (fail_p == 0) {
            tracker_ = prev_tracker;
        } else {
            signal_abort();
        }
    }

    if (prod_done_ev_ != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(prod_done_ev_), cs) == cudaSuccess) {
            prod_ev_armed_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return ok;
}

bool Sm86PfHandoffWcChannel::enqueue_recv(float* dst_fp32, int64_t T, int slot, uint32_t gen,
                                          void* cons_stream, bool signal_free) noexcept {
    if (!initialized_ || dst_fp32 == nullptr || T <= 0 || T > cfg_.max_rows ||
        slot < 0 || slot >= kSm86PfHandoffMaxSlots || gen == 0u) {
        return false;
    }
    cuda::ScopedCudaDevice sd(cons_dev_);

    const size_t row_b = sm86_pf_handoff_row_bytes(cfg_.mode, cfg_.dim);
    cudaStream_t cs = static_cast<cudaStream_t>(cons_stream);
    bool ok = true;

    for (int p = 0; p < cfg_.n_slices; ++p) {
        int64_t r0 = 0, nr = 0;
        sm86_pf_handoff_slice_bounds(T, cfg_.n_slices, p, r0, nr);
        if (nr <= 0) continue;

        uint32_t* ctr = d_cons_ctrs_ + slot * kSm86PfHandoffMaxSlices + p;
        const uint32_t* ready_sem = dev_slice_ready_ptr(slot, p, true);
        uint32_t* free_sem = signal_free ? dev_slice_free_ptr(slot, p, true) : nullptr;
        uint32_t* abort_p = dev_abort_ptr(true);
        uint32_t* fault_p = dev_fault_ptr(true);

        float* dst_p = dst_fp32 + static_cast<size_t>(r0) * static_cast<size_t>(cfg_.dim);
        const size_t host_byte_off = static_cast<size_t>(r0) * row_b;

        if (cfg_.transport == Sm86PfHandoffTransport::kPipelinedDma) {
            cuda::sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
                ready_sem, gen, abort_p, fault_p, cfg_.timeout_ns);
            if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                const size_t n_bytes = static_cast<size_t>(nr) * static_cast<size_t>(cfg_.dim) * sizeof(float);
                if (cudaMemcpyAsync(dst_p,
                                    static_cast<const uint8_t*>(h_payload_[slot]) + host_byte_off,
                                    n_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    break;
                }
                if (free_sem != nullptr) {
                    cuda::sm86_pf_handoff_recv_fp32_agx_kernel<<<1u, 1u, 0, cs>>>(
                        static_cast<const float*>(d_payload_cons_[slot]), dst_p, 0ll,
                        ctr, free_sem, gen, abort_p, fault_p);
                    if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
                }
            } else {
                uint8_t* stage = d_cons_stage_ + static_cast<size_t>(p & 1) * slice_stage_bytes_;
                const size_t n_bytes = static_cast<size_t>(nr) * row_b;
                if (cudaMemcpyAsync(stage,
                                    static_cast<const uint8_t*>(h_payload_[slot]) + host_byte_off,
                                    n_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    break;
                }
                if (!cuda::sm86_pf_handoff_recv_unpack_pow2_fp16_agx(
                        nullptr, 0u, stage, dst_p, nr, cfg_.dim,
                        ctr, free_sem, gen, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            }
        } else {
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                const float* src_p = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(d_payload_cons_[slot]) + host_byte_off);
                if (!cuda::sm86_pf_handoff_recv_fp32_agx(
                        ready_sem, gen, src_p, dst_p, nr * cfg_.dim,
                        ctr, free_sem, gen, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            } else {
                const uint8_t* src_p = static_cast<const uint8_t*>(d_payload_cons_[slot]) + host_byte_off;
                if (!cuda::sm86_pf_handoff_recv_unpack_pow2_fp16_agx(
                        ready_sem, gen, src_p, dst_p, nr, cfg_.dim,
                        ctr, free_sem, gen, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            }
        }
    }

    if (cons_done_ev_ != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(cons_done_ev_), cs) == cudaSuccess) {
            cons_ev_armed_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return ok;
}

bool Sm86PfHandoffWcChannel::enqueue_recv_slice(float* dst_fp32, int64_t c0, int64_t T_sub, int64_t T_total,
                                                int slot, uint32_t gen, void* cons_stream,
                                                bool is_last_slice) noexcept {
    if (!initialized_ || dst_fp32 == nullptr || c0 < 0 || T_sub <= 0 || T_total <= 0 ||
        c0 + T_sub > T_total || T_total > cfg_.max_rows ||
        slot < 0 || slot >= kSm86PfHandoffMaxSlots || gen == 0u) {
        return false;
    }
    if (c0 == 0 && T_sub == T_total && is_last_slice) {
        return enqueue_recv(dst_fp32, T_total, slot, gen, cons_stream, true);
    }

    cuda::ScopedCudaDevice sd(cons_dev_);
    const size_t row_b = sm86_pf_handoff_row_bytes(cfg_.mode, cfg_.dim);
    cudaStream_t cs = static_cast<cudaStream_t>(cons_stream);
    const int active_slices = static_cast<int>(std::min<int64_t>(T_total, static_cast<int64_t>(cfg_.n_slices)));
    uint32_t* abort_p = dev_abort_ptr(true);
    uint32_t* fault_p = dev_fault_ptr(true);

    uint32_t waited_mask = 0u;
    bool ok = true;

    for (int p = 0; p < active_slices; ++p) {
        int64_t r0 = 0, nr = 0;
        sm86_pf_handoff_slice_bounds(T_total, cfg_.n_slices, p, r0, nr);
        if (nr <= 0) continue;

        const int64_t ov0 = std::max<int64_t>(c0, r0);
        const int64_t ov1 = std::min<int64_t>(c0 + T_sub, r0 + nr);
        if (ov1 <= ov0) continue;

        const int64_t ov_nr = ov1 - ov0;
        const uint32_t* ready_sem = dev_slice_ready_ptr(slot, p, true);
        float* dst_p = dst_fp32 + static_cast<size_t>(ov0 - c0) * static_cast<size_t>(cfg_.dim);
        const size_t host_byte_off = static_cast<size_t>(ov0) * row_b;

        if (cfg_.transport == Sm86PfHandoffTransport::kPipelinedDma) {
            cuda::sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
                ready_sem, gen, abort_p, fault_p, cfg_.timeout_ns);
            if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                const size_t n_bytes = static_cast<size_t>(ov_nr) * static_cast<size_t>(cfg_.dim) * sizeof(float);
                if (cudaMemcpyAsync(dst_p,
                                    static_cast<const uint8_t*>(h_payload_[slot]) + host_byte_off,
                                    n_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    break;
                }
            } else {
                uint8_t* stage = d_cons_stage_ + static_cast<size_t>(p & 1) * slice_stage_bytes_;
                const size_t n_bytes = static_cast<size_t>(ov_nr) * row_b;
                if (cudaMemcpyAsync(stage,
                                    static_cast<const uint8_t*>(h_payload_[slot]) + host_byte_off,
                                    n_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    break;
                }
                if (!cuda::sm86_pf_handoff_recv_unpack_pow2_fp16_agx(
                        nullptr, 0u, stage, dst_p, ov_nr, cfg_.dim,
                        nullptr, nullptr, 0u, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            }
        } else {
            if (cfg_.mode == Sm86PfHandoffWcMode::kExactFp32) {
                const float* src_p = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(d_payload_cons_[slot]) + host_byte_off);
                if (!cuda::sm86_pf_handoff_recv_fp32_agx(
                        ready_sem, gen, src_p, dst_p, ov_nr * cfg_.dim,
                        nullptr, nullptr, 0u, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            } else {
                const uint8_t* src_p = static_cast<const uint8_t*>(d_payload_cons_[slot]) + host_byte_off;
                if (!cuda::sm86_pf_handoff_recv_unpack_pow2_fp16_agx(
                        ready_sem, gen, src_p, dst_p, ov_nr, cfg_.dim,
                        nullptr, nullptr, 0u, abort_p, fault_p, cfg_.timeout_ns, cons_stream)) {
                    ok = false;
                    break;
                }
            }
        }
        waited_mask |= (1u << p);
    }

    if (ok && is_last_slice) {
        // Ensure all active slices of `T_total` have completed producer writes before releasing
        // reverse `slice_free` credit for every active slice (prevents early overwrite & slot deadlock).
        for (int p = 0; p < active_slices; ++p) {
            if ((waited_mask & (1u << p)) != 0u) continue;
            cuda::sm86_pf_handoff_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
                dev_slice_ready_ptr(slot, p, true), gen, abort_p, fault_p, cfg_.timeout_ns);
            if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
        }
        if (ok) {
            cuda::sm86_pf_handoff_release_free_all_agx_kernel<<<1u, 32u, 0, cs>>>(
                dev_slice_free_ptr(slot, 0, true), active_slices, gen, abort_p, fault_p);
            if (cudaGetLastError() != cudaSuccess) ok = false;
        }
    }

    if (cons_done_ev_ != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(cons_done_ev_), cs) == cudaSuccess) {
            cons_ev_armed_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return ok;
}

}  // namespace strata::agx
