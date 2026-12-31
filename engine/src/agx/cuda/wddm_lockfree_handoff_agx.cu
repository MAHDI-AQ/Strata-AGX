// src/agx/cuda/wddm_lockfree_handoff_agx.cu - Single-CTA lock-free WDDM decode handoff kernels
// and double-buffered ping-pong channel (`STRATA_SM86_WDDM_LOCKFREE_DEC=1`, default 0).
// Compiled without `-use_fast_math` (0-ULP FP32 parity, 0 B ptxas reg-spills on sm_86/sm_89,
// `LDG.*CONSTANT == 0`, CUDA-Graph safe): single-CTA `ld.acquire.sys` wait+unpack with `%globaltimer`
// watchdog and multi-CTA streaming WC pack+`st.release.sys` publish.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/sm86_l2_evict.cuh"
#include "strata/agx/wddm_lockfree_handoff.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace strata::agx {
namespace cuda {
namespace {

__device__ __forceinline__ uint32_t wddm_ld_acquire_sys_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr)
                 : "memory");
    return v;
#else
    const uint32_t v = atomicAdd(const_cast<uint32_t*>(ptr), 0u);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void wddm_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val)
                 : "memory");
#else
    __threadfence_system();
    atomicExch(ptr, val);
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint64_t wddm_globaltimer_ns() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void wddm_nanosleep(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void) ns;
#endif
}

__device__ __forceinline__ bool wddm_dev_gen_ge(uint32_t obs, uint32_t target) {
    if (target == 0u) return true;
    if (obs == 0u) return false;
    return static_cast<int32_t>(obs - target) >= 0;
}

// Single-thread coherent system-acquire wait with bounded `%globaltimer` watchdog,
// exponential `nanosleep` (`64 -> 128 -> 256` ns), and optional `abort_flag` escape.
// Returns `true` iff `target_val` was reached; `false` on abort or watchdog timeout.
__device__ __forceinline__ bool wddm_wait_flag_u32(
    const uint32_t* flag,
    uint32_t target_val,
    const uint32_t* abort_ptr,
    uint32_t* err_out,
    uint64_t timeout_ns) {
    if (flag == nullptr || target_val == 0u) return true;

    uint32_t obs = wddm_ld_acquire_sys_u32(flag);
    if (wddm_dev_gen_ge(obs, target_val)) {
        return true;
    }

    const uint64_t t0 = (timeout_ns > 0ull) ? wddm_globaltimer_ns() : 0ull;
    uint32_t sleep_ns = 64u;

    for (;;) {
        if (abort_ptr != nullptr && wddm_ld_acquire_sys_u32(abort_ptr) != 0u) {
            return false;
        }
        if (timeout_ns > 0ull) {
            const uint64_t now = wddm_globaltimer_ns();
            if ((now - t0) > timeout_ns) {
                if (err_out != nullptr) {
                    wddm_st_release_sys_u32(err_out, 1u);
                }
                return false;
            }
        }
        wddm_nanosleep(sleep_ns);
        if (sleep_ns < 256u) {
            sleep_ns <<= 1;  // 64 -> 128 -> 256 ns
        }
        obs = wddm_ld_acquire_sys_u32(flag);
        if (wddm_dev_gen_ge(obs, target_val)) {
            return true;
        }
    }
}

// 4x-unrolled ILP coherent 128-bit unpack (`LDG.E.NA.128`, coherent non-restrict loads, CONSTANT == 0).
// Across 512 threads (16 warps), keeps 4 * 512 * 16 B = 32 KiB simultaneously in flight per iteration.
__device__ __forceinline__ void wddm_unpack_slice_ilp4(
    uint32_t* dst,
    const uint32_t* src,
    int64_t count,
    uint32_t tid,
    uint64_t ef_pol) {
    if (count <= 0) return;
    constexpr int64_t kThreads = 512;
    constexpr int64_t kUnrollStep = 4 * kThreads;  // 2048 uint4 = 32 KiB per wave

    const bool vec4_ok =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);

    if (vec4_ok) {
        const int64_t n4 = count >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);

        int64_t base = 0;
        for (; base + kUnrollStep <= n4; base += kUnrollStep) {
            const int64_t i0 = base + static_cast<int64_t>(tid);
            const int64_t i1 = i0 + kThreads;
            const int64_t i2 = i1 + kThreads;
            const int64_t i3 = i2 + kThreads;
            const uint4 v0 = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i0, ef_pol);
            const uint4 v1 = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i1, ef_pol);
            const uint4 v2 = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i2, ef_pol);
            const uint4 v3 = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i3, ef_pol);
            dst4[i0] = v0;
            dst4[i1] = v1;
            dst4[i2] = v2;
            dst4[i3] = v3;
        }
        for (int64_t i = base + static_cast<int64_t>(tid); i < n4; i += kThreads) {
            dst4[i] = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i, ef_pol);
        }
        const int64_t tail0 = n4 << 2;
        if (static_cast<int64_t>(tid) < count - tail0) {
            dst[tail0 + tid] = strata::agx::sm86_ldg_u32_ef_coherent(src + tail0 + tid, ef_pol);
        }
    } else {
        for (int64_t i = static_cast<int64_t>(tid); i < count; i += kThreads) {
            dst[i] = strata::agx::sm86_ldg_u32_ef_coherent(src + i, ef_pol);
        }
    }
}

// Coalesced 128-bit streaming pack (`LDG.E.NA.128` + `STG.E.CS.128`, coherent non-restrict loads).
__device__ __forceinline__ void wddm_pack_slice_stg_cs(
    uint32_t* dst,
    const uint32_t* src,
    int64_t count,
    int64_t gid,
    int64_t stride,
    uint64_t ef_pol) {
    if (count <= 0) return;
    const bool vec4_ok =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (vec4_ok) {
        const int64_t n4 = count >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = gid; i < n4; i += stride) {
            const uint4 v = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i, ef_pol);
            strata::agx::sm86_stg_v4_cs(dst4 + i, v);
        }
        const int64_t tail0 = n4 << 2;
        if (gid < count - tail0) {
            strata::agx::sm86_stg_u32_cs(
                dst + tail0 + gid,
                strata::agx::sm86_ldg_u32_ef_coherent(src + tail0 + gid, ef_pol));
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            strata::agx::sm86_stg_u32_cs(
                dst + i,
                strata::agx::sm86_ldg_u32_ef_coherent(src + i, ef_pol));
        }
    }
}

// 1-thread coherent wait kernel used by WddmLockfreeDecodeChannel::enqueue_send for reverse free credit.
__global__ void __launch_bounds__(32)
wddm_lockfree_sem_wait_agx_kernel(
    const uint32_t* flag,
    uint32_t target_val,
    const uint32_t* abort_ptr,
    uint32_t* err_out,
    uint64_t timeout_ns) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        (void) wddm_wait_flag_u32(flag, target_val, abort_ptr, err_out, timeout_ns);
    }
}

// Single-CTA (`<<<1, 512>>>`) fused wait + 4x-ILP coherent unpack (`LDG.*CONSTANT == 0`, 0 B ptxas reg-spills).
// 100% standard CUDA-Graph node (no cooperative grid sync, no multi-CTA PCIe poll storm).
__global__ void __launch_bounds__(512)
wddm_lockfree_wait_unpack_fp32_agx_kernel(
    const uint32_t* flag,
    uint32_t target_val,
    const uint32_t* abort_ptr,
    uint32_t* err_out,
    uint64_t timeout_ns,
    const uint32_t* hin,
    int64_t na,
    int64_t nb,
    int64_t nc,
    uint32_t* R,
    uint32_t* bo,
    uint32_t* inj2,
    uint32_t* free_flag,
    uint32_t free_val) {
    __shared__ uint32_t s_skip;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const bool ok = wddm_wait_flag_u32(flag, target_val, abort_ptr, err_out, timeout_ns);
        s_skip = ok ? 0u : 1u;
    }
    __syncthreads();
    if (s_skip != 0u) return;

    const uint64_t ef_pol = strata::agx::sm86_l2_evict_first_policy();
    wddm_unpack_slice_ilp4(R, hin, na, tid, ef_pol);
    wddm_unpack_slice_ilp4(bo, hin + na, nb, tid, ef_pol);
    wddm_unpack_slice_ilp4(inj2, hin + na + nb, nc, tid, ef_pol);

    if (free_flag != nullptr && free_val != 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
        __threadfence_system();
#endif
        __syncthreads();
        if (tid == 0u) {
            if (abort_ptr == nullptr || wddm_ld_acquire_sys_u32(abort_ptr) == 0u) {
                wddm_st_release_sys_u32(free_flag, free_val);
            }
        }
    }
}

// Multi-CTA coalesced pack + system-scope release publish (`LDG.*CONSTANT == 0`, 0 B ptxas reg-spills).
__global__ void __launch_bounds__(256)
wddm_lockfree_pack_publish_fp32_agx_kernel(
    uint32_t* hout,
    const uint32_t* R, int64_t na,
    const uint32_t* bo, int64_t nb,
    const uint32_t* inj2, int64_t nc,
    uint32_t* counter,
    uint32_t* flag,
    uint32_t publish_val,
    const uint32_t* drop,
    const uint32_t* abort_ptr,
    const uint32_t* fault_ptr) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = ((abort_ptr != nullptr && wddm_ld_acquire_sys_u32(abort_ptr) != 0u) ||
                     (fault_ptr != nullptr && wddm_ld_acquire_sys_u32(fault_ptr) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const uint64_t ef_pol = strata::agx::sm86_l2_evict_first_policy();
        wddm_pack_slice_stg_cs(hout, R, na, gid, stride, ef_pol);
        wddm_pack_slice_stg_cs(hout + na, bo, nb, gid, stride, ef_pol);
        wddm_pack_slice_stg_cs(hout + na + nb, inj2, nc, gid, stride, ef_pol);

        // All writing lanes must fence their streaming payload stores at system scope BEFORE __syncthreads()
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
        __threadfence_system();
#endif
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if (gridDim.x == 1u) {
            if (s_aborted == 0u) {
                const uint32_t drop_v = (drop != nullptr) ? wddm_ld_acquire_sys_u32(drop) : 0u;
                const uint32_t ab_v = (abort_ptr != nullptr) ? wddm_ld_acquire_sys_u32(abort_ptr) : 0u;
                const uint32_t ft_v = (fault_ptr != nullptr) ? wddm_ld_acquire_sys_u32(fault_ptr) : 0u;
                if (drop_v == 0u && ab_v == 0u && ft_v == 0u) {
                    wddm_st_release_sys_u32(flag, publish_val);
                }
            }
        } else {
            if (s_aborted != 0u) {
                atomicOr(counter, 0x80000000u);
            }
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev)
                         : "l"(counter)
                         : "memory");
            if ((prev & 0x7FFFFFFFu) == gridDim.x - 1u) {
                atomicExch(counter, 0u);
                if (s_aborted == 0u && (prev & 0x80000000u) == 0u) {
                    const uint32_t drop_v = (drop != nullptr) ? wddm_ld_acquire_sys_u32(drop) : 0u;
                    const uint32_t ab_v = (abort_ptr != nullptr) ? wddm_ld_acquire_sys_u32(abort_ptr) : 0u;
                    const uint32_t ft_v = (fault_ptr != nullptr) ? wddm_ld_acquire_sys_u32(fault_ptr) : 0u;
                    if (drop_v == 0u && ab_v == 0u && ft_v == 0u) {
                        wddm_st_release_sys_u32(flag, publish_val);
                    }
                }
            }
        }
#else
        if (gridDim.x > 1u && s_aborted != 0u) {
            atomicOr(counter, 0x80000000u);
        }
        const uint32_t prev = (gridDim.x == 1u) ? 0u : atomicAdd(counter, 1u);
        if ((prev & 0x7FFFFFFFu) == gridDim.x - 1u) {
            if (gridDim.x > 1u) {
                atomicExch(counter, 0u);
            }
            if (s_aborted == 0u && (prev & 0x80000000u) == 0u) {
                const uint32_t drop_v = (drop != nullptr) ? wddm_ld_acquire_sys_u32(drop) : 0u;
                const uint32_t ab_v = (abort_ptr != nullptr) ? wddm_ld_acquire_sys_u32(abort_ptr) : 0u;
                const uint32_t ft_v = (fault_ptr != nullptr) ? wddm_ld_acquire_sys_u32(fault_ptr) : 0u;
                if (drop_v == 0u && ab_v == 0u && ft_v == 0u) {
                    wddm_st_release_sys_u32(flag, publish_val);
                }
            }
        }
#endif
    }
}

// Note: `hb_floats` is the per-row handoff stride `Verifier::handoff_floats(g) >= (HC + 1) * N + HC`.
inline bool wddm_fp32_args_valid(
    const void* hand, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    const void* R, const void* bo, const void* inj2,
    int64_t& na, int64_t& nb, int64_t& nc) noexcept {
    if (hand == nullptr || R == nullptr || bo == nullptr || inj2 == nullptr ||
        n_rows <= 0 || N <= 0 || HC <= 0 || hb_floats <= 0) {
        return false;
    }
    if (HC > (INT64_MAX - 1ll) || (HC + 1ll) > (INT64_MAX - HC) / N) return false;
    const int64_t min_hb = (HC + 1ll) * N + HC;
    if (hb_floats < min_hb) return false;
    const int64_t rows64 = static_cast<int64_t>(n_rows);
    if (rows64 > INT64_MAX / min_hb) return false;
    na = rows64 * HC * N;
    nb = rows64 * N;
    nc = rows64 * HC;
    return true;
}

inline unsigned wddm_pack_blocks(int64_t na, int64_t nb, int64_t nc) noexcept {
    const int64_t max_slice = std::max(na, std::max(nb, nc));
    const int64_t n4 = (max_slice + 3ll) >> 2;
    const int64_t nb256 = (n4 + 255ll) / 256ll;
    return static_cast<unsigned>(std::max<int64_t>(1ll, std::min<int64_t>(nb256, 64ll)));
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

bool try_wddm_lockfree_wait_unpack_fp32_agx(
    const uint32_t* flag, uint32_t target_val, uint32_t* err_out, uint64_t timeout_ns,
    const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    float* R, float* bo, float* inj2, void* stream) noexcept {
    if (flag == nullptr) return false;
    int64_t na = 0, nb = 0, nc = 0;
    if (!wddm_fp32_args_valid(hin, hb_floats, n_rows, N, HC, R, bo, inj2, na, nb, nc)) {
        return false;
    }
    wddm_lockfree_wait_unpack_fp32_agx_kernel<<<1u, 512u, 0, static_cast<cudaStream_t>(stream)>>>(
        flag, target_val, nullptr, err_out, timeout_ns,
        static_cast<const uint32_t*>(hin), na, nb, nc,
        reinterpret_cast<uint32_t*>(R),
        reinterpret_cast<uint32_t*>(bo),
        reinterpret_cast<uint32_t*>(inj2),
        nullptr, 0u);
    return cudaGetLastError() == cudaSuccess;
}

bool try_wddm_lockfree_pack_publish_fp32_agx(
    void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    const float* R, const float* bo, const float* inj2,
    uint32_t* counter, uint32_t* flag, uint32_t publish_val,
    const volatile uint32_t* drop, void* stream) noexcept {
    if (counter == nullptr || flag == nullptr) return false;
    int64_t na = 0, nb = 0, nc = 0;
    if (!wddm_fp32_args_valid(hout, hb_floats, n_rows, N, HC, R, bo, inj2, na, nb, nc)) {
        return false;
    }
    const unsigned blocks = wddm_pack_blocks(na, nb, nc);
    wddm_lockfree_pack_publish_fp32_agx_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint32_t*>(hout),
        reinterpret_cast<const uint32_t*>(R), na,
        reinterpret_cast<const uint32_t*>(bo), nb,
        reinterpret_cast<const uint32_t*>(inj2), nc,
        counter, flag, publish_val,
        const_cast<const uint32_t*>(drop),
        nullptr, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

// =================================================================================================
// WddmLockfreeDecodeChannel implementation
// =================================================================================================

WddmLockfreeDecodeChannel::~WddmLockfreeDecodeChannel() noexcept {
    destroy();
}

bool WddmLockfreeDecodeChannel::init(const WddmLockfreeConfig& cfg) noexcept {
    destroy();
    if (cfg.max_rows <= 0 || cfg.n_embd <= 0 || cfg.hc <= 0) {
        return false;
    }
    cfg_ = cfg;
    if (cfg_.timeout_ns == 0ull) cfg_.timeout_ns = kWddmLockfreeDefTimeoutNs;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    prod_dev_ = (cfg_.prod_dev >= 0) ? cfg_.prod_dev : cur_dev;
    cons_dev_ = (cfg_.cons_dev >= 0) ? cfg_.cons_dev : prod_dev_;

    // Clamp default 5000 ms watchdog to 1200 ms on WDDM/TDR devices (<= 0.60 * 2000 ms TdrDelay;
    // NEVER 250 ms) while preserving explicit caller overrides.
    if (cfg_.timeout_ns == kWddmLockfreeDefTimeoutNs) {
        const DevicePolicy pol = device_policy_agx(cons_dev_);
        if (pol.spin_wait_timeout_ms > 0) {
            const uint64_t cap_ns = static_cast<uint64_t>(pol.spin_wait_timeout_ms) * 1000000ull;
            if (cfg_.timeout_ns > cap_ns) cfg_.timeout_ns = cap_ns;
        }
    }

    hb_floats_ = (cfg_.hc + 1ll) * cfg_.n_embd + cfg_.hc;
    const size_t raw_bytes = static_cast<size_t>(cfg_.max_rows) * static_cast<size_t>(hb_floats_) * sizeof(float);
    slot_bytes_ = (raw_bytes + 4095u) & ~size_t(4095u);

    const unsigned payload_flags =
        cudaHostAllocMapped | cudaHostAllocPortable |
        (cfg_.use_wc_host ? cudaHostAllocWriteCombined : 0u);

    // 1. Allocate two double-buffered pinned host payload slots.
    for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
        if (cudaHostAlloc(&h_payload_[s], slot_bytes_, payload_flags) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
    }

    // 2. Allocate SEPARATE non-WC coherent pinned control page (NEVER WriteCombined).
    void* ctrl_raw = nullptr;
    if (cudaHostAlloc(&ctrl_raw, sizeof(WddmLockfreeCtrlPage),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        destroy();
        return false;
    }
    h_ctrl_ = static_cast<WddmLockfreeCtrlPage*>(ctrl_raw);
    std::memset(h_ctrl_, 0, sizeof(WddmLockfreeCtrlPage));

    // 3. Map pointers on producer & consumer devices, create completion events, init CTA counters.
    const size_t ctr_bytes = static_cast<size_t>(kWddmLockfreeMaxSlots) * sizeof(uint32_t);
    {
        cuda::ScopedCudaDevice sd(prod_dev_);
        void* ctrl_dev_p = nullptr;
        if (cudaHostGetDevicePointer(&ctrl_dev_p, h_ctrl_, 0u) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        d_ctrl_prod_ = static_cast<WddmLockfreeCtrlPage*>(ctrl_dev_p);
        for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
            if (cudaHostGetDevicePointer(&d_payload_prod_[s], h_payload_[s], 0u) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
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
    }
    {
        cuda::ScopedCudaDevice sd(cons_dev_);
        void* ctrl_dev_c = nullptr;
        if (cudaHostGetDevicePointer(&ctrl_dev_c, h_ctrl_, 0u) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        d_ctrl_cons_ = static_cast<WddmLockfreeCtrlPage*>(ctrl_dev_c);
        for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
            if (cudaHostGetDevicePointer(&d_payload_cons_[s], h_payload_[s], 0u) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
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
    }

    tracker_.reset();
    initialized_ = true;
    return true;
}

void WddmLockfreeDecodeChannel::reset() noexcept {
    if (!initialized_) return;
    if (h_ctrl_ != nullptr) {
        std::memset(h_ctrl_, 0, sizeof(WddmLockfreeCtrlPage));
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const size_t ctr_bytes = static_cast<size_t>(kWddmLockfreeMaxSlots) * sizeof(uint32_t);
    if (d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        (void) cudaMemset(d_prod_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
    tracker_.reset();
}

void WddmLockfreeDecodeChannel::signal_abort() noexcept {
    if (h_ctrl_ == nullptr) return;
    wddm_lockfree_host_store_release_u32(&h_ctrl_->abort_flag, 1u);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

uint32_t WddmLockfreeDecodeChannel::fault_flag() const noexcept {
    if (h_ctrl_ == nullptr) return 0u;
    return wddm_lockfree_host_load_acquire_u32(&h_ctrl_->fault_flag);
}

void WddmLockfreeDecodeChannel::clear_abort_and_fault() noexcept {
    if (h_ctrl_ != nullptr) {
        wddm_lockfree_host_store_release_u32(&h_ctrl_->abort_flag, 0u);
        wddm_lockfree_host_store_release_u32(&h_ctrl_->fault_flag, 0u);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const size_t ctr_bytes = static_cast<size_t>(kWddmLockfreeMaxSlots) * sizeof(uint32_t);
    if (d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        (void) cudaMemset(d_prod_ctrs_, 0, ctr_bytes);
        (void) cudaStreamSynchronize(nullptr);
    }
}

void WddmLockfreeDecodeChannel::destroy() noexcept {
    // 1. Arm abort_flag FIRST so any waiting GPU kernel exits cleanly without resetting the GPU.
    signal_abort();
    initialized_ = false;

    // 2. Synchronize channel-owned completion events BEFORE freeing ANY device or mapped host buffer.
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
    if (d_prod_ctrs_ != nullptr) {
        cuda::ScopedCudaDevice sd(prod_dev_);
        (void) cudaFree(d_prod_ctrs_);
        d_prod_ctrs_ = nullptr;
    }
    if (h_ctrl_ != nullptr) {
        (void) cudaFreeHost(h_ctrl_);
        h_ctrl_ = nullptr;
        d_ctrl_prod_ = nullptr;
        d_ctrl_cons_ = nullptr;
    }
    for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
        if (h_payload_[s] != nullptr) {
            (void) cudaFreeHost(h_payload_[s]);
            h_payload_[s] = nullptr;
            d_payload_prod_[s] = nullptr;
            d_payload_cons_[s] = nullptr;
        }
    }
    slot_bytes_ = 0u;
    hb_floats_ = 0;
    tracker_.reset();
    (void) cudaGetLastError();
}

void* WddmLockfreeDecodeChannel::dev_payload_ptr(int slot, bool for_consumer) const noexcept {
    if (slot < 0 || slot >= kWddmLockfreeMaxSlots) return nullptr;
    return for_consumer ? d_payload_cons_[slot] : d_payload_prod_[slot];
}

uint32_t* WddmLockfreeDecodeChannel::dev_ready_ptr(int slot, bool for_consumer) const noexcept {
    WddmLockfreeCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    if (dc == nullptr || slot < 0 || slot >= kWddmLockfreeMaxSlots) return nullptr;
    return &dc->ready_gen[slot];
}

uint32_t* WddmLockfreeDecodeChannel::dev_free_ptr(int slot, bool for_consumer) const noexcept {
    WddmLockfreeCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    if (dc == nullptr || slot < 0 || slot >= kWddmLockfreeMaxSlots) return nullptr;
    return &dc->free_gen[slot];
}

uint32_t* WddmLockfreeDecodeChannel::dev_abort_ptr(bool for_consumer) const noexcept {
    WddmLockfreeCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    return (dc != nullptr) ? &dc->abort_flag : nullptr;
}

uint32_t* WddmLockfreeDecodeChannel::dev_fault_ptr(bool for_consumer) const noexcept {
    WddmLockfreeCtrlPage* dc = for_consumer ? d_ctrl_cons_ : d_ctrl_prod_;
    return (dc != nullptr) ? &dc->fault_flag : nullptr;
}

bool WddmLockfreeDecodeChannel::enqueue_send(
    const float* R, const float* bo, const float* inj2,
    int n_rows, void* prod_stream,
    int& slot_out, uint32_t& gen_out,
    const volatile uint32_t* drop) noexcept {
    if (!initialized_ || R == nullptr || bo == nullptr || inj2 == nullptr ||
        n_rows <= 0 || n_rows > cfg_.max_rows) {
        return false;
    }
    cuda::ScopedCudaDevice sd(prod_dev_);
    const auto ticket = tracker_.acquire_send();
    slot_out = ticket.slot;
    gen_out = ticket.gen;

    cudaStream_t cs = static_cast<cudaStream_t>(prod_stream);
    uint32_t* abort_p = dev_abort_ptr(false);
    uint32_t* fault_p = dev_fault_ptr(false);
    bool ok = true;

    if (ticket.wait_free_gen != 0u) {
        cuda::wddm_lockfree_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(
            dev_free_ptr(ticket.slot, false), ticket.wait_free_gen,
            abort_p, fault_p, cfg_.timeout_ns);
        if (cudaGetLastError() != cudaSuccess) ok = false;
    }
    if (ok) {
        const int64_t na = static_cast<int64_t>(n_rows) * cfg_.hc * cfg_.n_embd;
        const int64_t nb = static_cast<int64_t>(n_rows) * cfg_.n_embd;
        const int64_t nc = static_cast<int64_t>(n_rows) * cfg_.hc;
        const unsigned blocks = cuda::wddm_pack_blocks(na, nb, nc);
        cuda::wddm_lockfree_pack_publish_fp32_agx_kernel<<<blocks, 256u, 0, cs>>>(
            static_cast<uint32_t*>(d_payload_prod_[ticket.slot]),
            reinterpret_cast<const uint32_t*>(R), na,
            reinterpret_cast<const uint32_t*>(bo), nb,
            reinterpret_cast<const uint32_t*>(inj2), nc,
            d_prod_ctrs_ + ticket.slot,
            dev_ready_ptr(ticket.slot, false),
            ticket.gen,
            const_cast<const uint32_t*>(drop),
            abort_p, fault_p);
        if (cudaGetLastError() != cudaSuccess) ok = false;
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

bool WddmLockfreeDecodeChannel::enqueue_recv(
    float* R, float* bo, float* inj2,
    int n_rows, int slot, uint32_t gen,
    void* cons_stream, bool signal_free) noexcept {
    if (!initialized_ || R == nullptr || bo == nullptr || inj2 == nullptr ||
        n_rows <= 0 || n_rows > cfg_.max_rows ||
        slot < 0 || slot >= kWddmLockfreeMaxSlots || gen == 0u) {
        return false;
    }
    cuda::ScopedCudaDevice sd(cons_dev_);
    cudaStream_t cs = static_cast<cudaStream_t>(cons_stream);
    const int64_t na = static_cast<int64_t>(n_rows) * cfg_.hc * cfg_.n_embd;
    const int64_t nb = static_cast<int64_t>(n_rows) * cfg_.n_embd;
    const int64_t nc = static_cast<int64_t>(n_rows) * cfg_.hc;

    cuda::wddm_lockfree_wait_unpack_fp32_agx_kernel<<<1u, 512u, 0, cs>>>(
        dev_ready_ptr(slot, true), gen,
        dev_abort_ptr(true), dev_fault_ptr(true), cfg_.timeout_ns,
        static_cast<const uint32_t*>(d_payload_cons_[slot]), na, nb, nc,
        reinterpret_cast<uint32_t*>(R),
        reinterpret_cast<uint32_t*>(bo),
        reinterpret_cast<uint32_t*>(inj2),
        signal_free ? dev_free_ptr(slot, true) : nullptr,
        signal_free ? gen : 0u);
    const bool ok = (cudaGetLastError() == cudaSuccess);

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
