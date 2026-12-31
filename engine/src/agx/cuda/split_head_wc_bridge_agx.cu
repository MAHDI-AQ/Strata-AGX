// src/agx/cuda/split_head_wc_bridge_agx.cu - Fenced Write-Combined Host Payload Bridge &
// Mandatory 1-Shot Coalesced VRAM Pull for Non-P2P Multi-Shard LM-Head Peers
// (`STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1`, default 0).
//
// Strict PTX coherency contract (sm_80+, 0 B ptxas reg-spills, LDG.*CONSTANT == 0):
//   1. TX (`split_head_wc_push_u4_kernel`): streams 128-bit `st.global.cs.v4.u32` (`STG.E.EF.128`)
//      into Write-Combined host memory, executes `__threadfence_system()` on all writing lanes
//      BEFORE `__syncthreads()`, bumps in-graph device-resident monotonic `*d_tx_epoch`, and
//      publishes via `st.release.sys.global.u32` to separate coherent (NON-WC) 64B-padded flag(s).
//   2. RX (`split_head_wc_wait_and_pull_u4_kernel`): bumps in-graph `*d_rx_epoch`, runs bounded
//      relaxed-poll-single-acquire on coherent `m_flag` (with `%globaltimer` watchdog + `m_abort_flag`),
//      then performs ONE coalesced 128-bit pull via `ld.global.cv.v4.u32` (`LDG.E.128.STRONG.SYS` —
//      bypassing BOTH L1 & L2 so CUDA Graph replays never read stale lines) and writes into local
//      VRAM via cache-allocating `st.global.v4.u32` (`STG.E.128`, NOT `.cs`!) so downstream
//      multi-CTA kernels hit L2-hot local VRAM and never suffer multi-CTA WC read cliffs.

#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

__global__ void __launch_bounds__(128, 4)
split_head_wc_push_u4_kernel(const void* d_src, void* m_wc_dst, int n_vec4,
                             uint32_t* d_tx_epoch,
                             uint32_t* m_flag0, uint32_t* m_flag1, uint32_t* m_flag2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint4* src4 = static_cast<const uint4*>(d_src);
    uint4* dst4 = static_cast<uint4*>(m_wc_dst);
    for (int i = static_cast<int>(threadIdx.x); i < n_vec4; i += static_cast<int>(blockDim.x)) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src4 + i));
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
    // All writing lanes must fence their WC payload stores at system scope BEFORE __syncthreads()
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t ep = (*d_tx_epoch) + 1u;
        if (ep == 0u) ep = 1u;
        *d_tx_epoch = ep;
        if (m_flag0 != nullptr) {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(m_flag0), "r"(ep) : "memory");
        }
        if (m_flag1 != nullptr) {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(m_flag1), "r"(ep) : "memory");
        }
        if (m_flag2 != nullptr) {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(m_flag2), "r"(ep) : "memory");
        }
    }
#else
    (void) d_src; (void) m_wc_dst; (void) n_vec4; (void) d_tx_epoch;
    (void) m_flag0; (void) m_flag1; (void) m_flag2;
#endif
}

__global__ void __launch_bounds__(256, 4)
split_head_wc_wait_and_pull_u4_kernel(void* m_wc_src, void* d_dst, int n_vec4,
                                      uint32_t* d_rx_epoch, const uint32_t* m_flag,
                                      const uint32_t* m_abort_flag, uint32_t* m_fault_flag,
                                      uint64_t timeout_ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint32_t s_fault;
    if (threadIdx.x == 0) {
        s_fault = 0u;
        uint32_t want = (*d_rx_epoch) + 1u;
        if (want == 0u) want = 1u;
        *d_rx_epoch = want;
        uint64_t t0 = 0ull;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        uint32_t spins = 0u;
        while (true) {
            uint32_t cur = 0u;
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(m_flag) : "memory");
            if (static_cast<int32_t>(cur - want) >= 0) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(m_flag) : "memory");
                if (cur != want) { /* monotonic >= want */ }
                break;
            }
            if ((spins & 63u) == 0u) {
                if (m_abort_flag != nullptr) {
                    uint32_t ab = 0u;
                    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(ab) : "l"(m_abort_flag) : "memory");
                    if (ab != 0u) {
                        s_fault = 1u;
                        break;
                    }
                }
                if (timeout_ns > 0ull) {
                    uint64_t now = 0ull;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                    if ((now - t0) >= timeout_ns) {
                        s_fault = 1u;
                        if (m_fault_flag != nullptr) {
                            asm volatile("st.release.sys.global.u32 [%0], %1;"
                                         :: "l"(m_fault_flag), "r"(1u)
                                         : "memory");
                        }
                        break;
                    }
                }
            }
            ++spins;
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    if (s_fault != 0u) return;

    // Mandatory 1-shot coalesced VRAM pull: ld.global.cv.v4.u32 bypasses L1 & L2 on peer-written WC
    // host memory; st.global.v4.u32 allocates into local L2 so downstream multi-CTA kernels stay hot.
    uint4* src4 = static_cast<uint4*>(m_wc_src);
    uint4* dst4 = static_cast<uint4*>(d_dst);
    for (int i = static_cast<int>(threadIdx.x); i < n_vec4; i += static_cast<int>(blockDim.x)) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src4 + i)
                     : "memory");
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
#else
    (void) m_wc_src; (void) d_dst; (void) n_vec4; (void) d_rx_epoch;
    (void) m_flag; (void) m_abort_flag; (void) m_fault_flag; (void) timeout_ns;
#endif
}

}  // namespace

bool split_head_wc_push_u4_agx(const void* d_src, void* m_wc_dst, size_t bytes,
                               uint32_t* d_tx_epoch,
                               uint32_t* m_flag0, uint32_t* m_flag1, uint32_t* m_flag2,
                               void* stream) noexcept {
    if (d_src == nullptr || m_wc_dst == nullptr || d_tx_epoch == nullptr ||
        bytes == 0u || (bytes & 15u) != 0u || (bytes >> 4) > static_cast<size_t>(INT32_MAX)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_src) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(m_wc_dst) & 15u) != 0u) {
        return false;
    }
    const int n_vec4 = static_cast<int>(bytes >> 4);
    split_head_wc_push_u4_kernel<<<1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, m_wc_dst, n_vec4, d_tx_epoch, m_flag0, m_flag1, m_flag2);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_wc_wait_and_pull_u4_agx(void* m_wc_src, void* d_dst, size_t bytes,
                                        uint32_t* d_rx_epoch, const uint32_t* m_flag,
                                        const uint32_t* m_abort_flag, uint32_t* m_fault_flag,
                                        uint64_t timeout_ns, void* stream) noexcept {
    if (m_wc_src == nullptr || d_dst == nullptr || d_rx_epoch == nullptr || m_flag == nullptr ||
        bytes == 0u || (bytes & 15u) != 0u || (bytes >> 4) > static_cast<size_t>(INT32_MAX)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(m_wc_src) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_dst) & 15u) != 0u) {
        return false;
    }
    const int n_vec4 = static_cast<int>(bytes >> 4);
    split_head_wc_wait_and_pull_u4_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        m_wc_src, d_dst, n_vec4, d_rx_epoch, m_flag, m_abort_flag, m_fault_flag, timeout_ns);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
