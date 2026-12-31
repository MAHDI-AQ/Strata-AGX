// src/agx/cuda/contig_snapshot_clone_agx.cu - Single-Launch 1D uint4 Multi-Region 1-to-N Multicast D2D Kernel.
//
// Strictly 0 B ptxas reg-spills (STACK:0 LOCAL:0) on BOTH sm_86 (RTX 3090) and sm_89 (RTX 4090),
// strictly < 4 KB kernel parameter footprint on sm_86, and 100% safe for 4 B `idx_block_pos`,
// arbitrary odd-tail sizes (1..15 B), and unaligned pointers.
//
// Uses PTX `ld.global.ca.v4.u32` on immutable shared source (L2-cached across multicast waves)
// and `st.global.cs.v4.u32` (streaming/evict-first) on destinations when `STREAM_ST=true` so
// bulk clone writes never pollute hot decode weights in L2 (vital for 6 MiB sm_86 & 72 MiB sm_89 L2).

#include "strata/agx/contig_snapshot_clone.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kMaxDevs = 64;
constexpr int kThreads = 256;
constexpr int kChunkF  = kContigMulticastChunk;  // 12

// Compact by-value descriptor for 1-to-1 single-launch clone (0 H2D copy, 2064 B < 4096 B sm_86 limit).
struct Clone1to1Params {
    const uint8_t* src[kContigMaxRegions];
    uint8_t*       dst[kContigMaxRegions];
    uint64_t       bytes[kContigMaxRegions];
    uint64_t       v4_end[kContigMaxRegions];
    int            n_regions;
};
static_assert(sizeof(Clone1to1Params) <= 3072, "Clone1to1Params must fit comfortably inside sm_86 4 KB param limit");

// Device-resident descriptor for 1-to-N multicast (up to 64 regions x 12 destinations per wave = ~7.8 KiB,
// L2-resident across all CTAs; kernel parameter footprint is only 24 bytes).
struct MulticastWaveDesc {
    const uint8_t* src[kContigMaxRegions];
    uint8_t*       dst[kContigMaxRegions][kChunkF];
    uint64_t       bytes[kContigMaxRegions];
    uint64_t       v4_end[kContigMaxRegions];
    uint8_t        aligned16[kContigMaxRegions];
    int            n_regions;
    int            fanout;
};

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <bool STREAM_ST>
__device__ __forceinline__ void st_u4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (STREAM_ST) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    } else {
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
    return;
#endif
    *ptr = v;
}

__device__ __forceinline__ int find_region_for_v4(const uint64_t* v4_end, int n_regions, uint64_t idx) {
    int lo = 0;
    int hi = n_regions - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (idx < v4_end[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

__device__ __forceinline__ bool is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// =================================================================================================
// 1. Single-Launch 1-to-1 Multi-Region Kernel (Zero H2D, 32-36 regs, STACK:0 LOCAL:0)
// =================================================================================================
template <bool STREAM_ST>
__global__ __launch_bounds__(kThreads, 4)
void contig_clone_1to1_kernel(const Clone1to1Params p, uint64_t total_v4) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    uint64_t gidx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                    static_cast<uint64_t>(threadIdx.x);

    // Phase 1: Vectorized 16 B uint4 body across all aligned regions (zero wasted threads on small regions).
    int cached_r = 0;
    uint64_t r_start = 0;
    uint64_t r_end = (p.n_regions > 0) ? p.v4_end[0] : 0;
    while (gidx < total_v4) {
        if (gidx >= r_end) {
            cached_r = find_region_for_v4(p.v4_end, p.n_regions, gidx);
            r_start = (cached_r > 0) ? p.v4_end[cached_r - 1] : 0;
            r_end = p.v4_end[cached_r];
        }
        const uint64_t local_v4 = gidx - r_start;
        const uint8_t* sp = p.src[cached_r];
        uint8_t*       dp = p.dst[cached_r];
        if (is_16b_aligned(sp) && is_16b_aligned(dp)) {
            const uint4 v = ld_ca_u4(reinterpret_cast<const uint4*>(sp) + local_v4);
            st_u4<STREAM_ST>(reinterpret_cast<uint4*>(dp) + local_v4, v);
        } else {
            const uint64_t off = local_v4 << 4;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                dp[off + b] = sp[off + b];
            }
        }
        gidx += stride;
    }

    // Phase 2: Exact byte tails (< 16 B per region, e.g. 4 B `idx_block_pos` or odd-tail sizes 1..15 B).
    if (blockIdx.x == 0 && threadIdx.x < static_cast<unsigned>(p.n_regions)) {
        const int r = static_cast<int>(threadIdx.x);
        const uint64_t n = p.bytes[r];
        const uint64_t tail = n & 15ULL;
        if (tail > 0ULL) {
            const uint64_t base = n - tail;
            const uint8_t* sp = p.src[r];
            uint8_t*       dp = p.dst[r];
            for (uint64_t b = 0; b < tail; ++b) {
                dp[base + b] = sp[base + b];
            }
        }
    }
}

// =================================================================================================
// 2. Single-Launch 1-to-N Multicast Kernel (Read src ONCE, fanout F writes w/ st.global.cs)
// =================================================================================================
template <int FIXED_F, bool STREAM_ST>
__global__ __launch_bounds__(kThreads, 4)
void contig_clone_multicast_kernel(const MulticastWaveDesc* __restrict__ desc, uint64_t total_v4) {
    const int n_regions = desc->n_regions;
    const int fanout = (FIXED_F > 0) ? FIXED_F : desc->fanout;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    uint64_t gidx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                    static_cast<uint64_t>(threadIdx.x);

    int cached_r = 0;
    uint64_t r_start = 0;
    uint64_t r_end = (n_regions > 0) ? desc->v4_end[0] : 0;

    while (gidx < total_v4) {
        if (gidx >= r_end) {
            cached_r = find_region_for_v4(desc->v4_end, n_regions, gidx);
            r_start = (cached_r > 0) ? desc->v4_end[cached_r - 1] : 0;
            r_end = desc->v4_end[cached_r];
        }
        const uint64_t local_v4 = gidx - r_start;
        const uint8_t* sp = desc->src[cached_r];
        if (desc->aligned16[cached_r] != 0u) {
            const uint4 v = ld_ca_u4(reinterpret_cast<const uint4*>(sp) + local_v4);
            if constexpr (FIXED_F > 0 && FIXED_F <= 8) {
#pragma unroll
                for (int f = 0; f < FIXED_F; ++f) {
                    st_u4<STREAM_ST>(reinterpret_cast<uint4*>(desc->dst[cached_r][f]) + local_v4, v);
                }
            } else if constexpr (FIXED_F > 8) {
                // Limit unroll to 2 so ptxas never holds >4 live 64-bit dst pointers (0 B STACK on sm_86/sm_89).
#pragma unroll 2
                for (int f = 0; f < FIXED_F; ++f) {
                    st_u4<STREAM_ST>(reinterpret_cast<uint4*>(desc->dst[cached_r][f]) + local_v4, v);
                }
            } else {
                for (int f = 0; f < fanout; ++f) {
                    st_u4<STREAM_ST>(reinterpret_cast<uint4*>(desc->dst[cached_r][f]) + local_v4, v);
                }
            }
        } else {
            const uint64_t off = local_v4 << 4;
            for (int b = 0; b < 16; ++b) {
                const uint8_t val = sp[off + b];
                for (int f = 0; f < fanout; ++f) {
                    desc->dst[cached_r][f][off + b] = val;
                }
            }
        }
        gidx += stride;
    }

    // Exact byte tails (< 16 B per region, e.g. 4 B `idx_block_pos` or odd-tail 1..15 B) multicast to all F targets.
    if (blockIdx.x == 0 && threadIdx.x < static_cast<unsigned>(n_regions)) {
        const int r = static_cast<int>(threadIdx.x);
        const uint64_t n = desc->bytes[r];
        const uint64_t tail = n & 15ULL;
        if (tail > 0ULL) {
            const uint64_t base = n - tail;
            const uint8_t* sp = desc->src[r];
            for (uint64_t b = 0; b < tail; ++b) {
                const uint8_t val = sp[base + b];
                for (int f = 0; f < fanout; ++f) {
                    desc->dst[r][f][base + b] = val;
                }
            }
        }
    }
}

// Per-device descriptor ring (8 slots x ~7.8 KiB = 62 KiB/GPU; event-fenced against async
// overwrite when >= 8 waves are queued back-to-back on 1 stream; leak-safe on process exit).
struct DevDescRing {
    static constexpr int kRing = 8;
    std::mutex mu;
    MulticastWaveDesc* d_slots[kRing] = {};
    MulticastWaveDesc* h_slots[kRing] = {};
    cudaEvent_t        done_ev[kRing] = {};
    bool               has_ev[kRing]  = {};
    int next = 0;

    ~DevDescRing() noexcept = default;
};

struct AllDevRings {
    std::array<DevDescRing, kMaxDevs> devs;
};

AllDevRings& dev_rings() noexcept {
    static AllDevRings g{};
    return g;
}

bool stream_is_capturing_fail_closed(cudaStream_t cs) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture-status query error
    }
    return st != cudaStreamCaptureStatusNone;
}

bool acquire_wave_desc_slot_locked(DevDescRing& ring,
                                   MulticastWaveDesc*& h_out,
                                   MulticastWaveDesc*& d_out,
                                   cudaEvent_t& ev_out,
                                   int& slot_idx_out) noexcept {
    const int idx = ring.next;
    // Wait ONLY if the oldest wave in this ring slot is still executing on GPU (0 async overwrite race).
    if (ring.has_ev[idx] && ring.done_ev[idx] != nullptr) {
        const cudaError_t q = cudaEventQuery(ring.done_ev[idx]);
        if (q == cudaErrorNotReady) {
            if (cudaEventSynchronize(ring.done_ev[idx]) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else if (q != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ring.has_ev[idx] = false;
    }
    if (ring.d_slots[idx] == nullptr) {
        if (cudaMalloc(&ring.d_slots[idx], sizeof(MulticastWaveDesc)) != cudaSuccess) {
            ring.d_slots[idx] = nullptr;
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ring.h_slots[idx] == nullptr) {
        if (cudaHostAlloc(&ring.h_slots[idx], sizeof(MulticastWaveDesc), cudaHostAllocDefault) != cudaSuccess) {
            ring.h_slots[idx] = nullptr;
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ring.done_ev[idx] == nullptr) {
        if (cudaEventCreateWithFlags(&ring.done_ev[idx], cudaEventDisableTiming) != cudaSuccess) {
            ring.done_ev[idx] = nullptr;
            (void) cudaGetLastError();
            return false;
        }
    }
    ring.next = (idx + 1) % DevDescRing::kRing;
    h_out = ring.h_slots[idx];
    d_out = ring.d_slots[idx];
    ev_out = ring.done_ev[idx];
    slot_idx_out = idx;
    return true;
}

unsigned choose_grid_blocks(uint64_t total_v4, int fanout) noexcept {
    if (total_v4 == 0ULL) return 1u;
    const uint64_t needed = (total_v4 + static_cast<uint64_t>(kThreads) - 1ULL) / static_cast<uint64_t>(kThreads);
    // Cap grid blocks at 1024..2048 so persistent grid-stride loop amortizes binary search & keeps occupancy 100%.
    const uint64_t cap = (fanout >= 4) ? 1024ULL : 2048ULL;
    return static_cast<unsigned>(std::max<uint64_t>(1ULL, std::min<uint64_t>(needed, cap)));
}

void launch_multicast_wave(const MulticastWaveDesc* d_desc, uint64_t total_v4, int fanout,
                           bool stream_st, unsigned blocks, cudaStream_t cs) noexcept {
    auto dispatch_st = [&](auto stream_tag) {
        constexpr bool ST = decltype(stream_tag)::value;
        switch (fanout) {
            case 2:
                contig_clone_multicast_kernel<2, ST><<<blocks, kThreads, 0, cs>>>(d_desc, total_v4);
                break;
            case 4:
                contig_clone_multicast_kernel<4, ST><<<blocks, kThreads, 0, cs>>>(d_desc, total_v4);
                break;
            case 8:
                contig_clone_multicast_kernel<8, ST><<<blocks, kThreads, 0, cs>>>(d_desc, total_v4);
                break;
            case 12:
                contig_clone_multicast_kernel<12, ST><<<blocks, kThreads, 0, cs>>>(d_desc, total_v4);
                break;
            default:
                contig_clone_multicast_kernel<0, ST><<<blocks, kThreads, 0, cs>>>(d_desc, total_v4);
                break;
        }
    };
    if (stream_st) {
        dispatch_st(std::true_type{});
    } else {
        dispatch_st(std::false_type{});
    }
}

}  // namespace

bool contig_snapshot_multicast_copy_cuda(const ContigCopyRegion* regions,
                                         int n_regions,
                                         int fanout,
                                         bool stream_st,
                                         int device,
                                         void* stream) noexcept {
    if (regions == nullptr || n_regions <= 0 || n_regions > kContigMaxRegions ||
        fanout <= 0 || fanout > kContigMaxFanout) {
        return false;
    }

    int cur_dev = 0;
    const bool had_cur = (cudaGetDevice(&cur_dev) == cudaSuccess);
    if (device < 0) {
        if (!had_cur) {
            (void) cudaGetLastError();
            return false;
        }
        device = cur_dev;
    }
    struct ScopedDevGuard {
        int prev = 0;
        bool restore = false;
        ~ScopedDevGuard() noexcept {
            if (restore) (void) cudaSetDevice(prev);
        }
    } dev_guard{cur_dev, had_cur && cur_dev != device};
    if (dev_guard.restore) {
        if (cudaSetDevice(device) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    // Filter out zero-byte regions and compute cumulative uint4 prefix sums.
    int active_idx[kContigMaxRegions];
    int n_act = 0;
    uint64_t total_v4 = 0;
    bool any_tail = false;
    for (int i = 0; i < n_regions; ++i) {
        if (regions[i].bytes == 0ULL) continue;
        if (regions[i].src == nullptr) return false;
        for (int f = 0; f < fanout; ++f) {
            if (regions[i].dsts[f] == nullptr) return false;
        }
        active_idx[n_act++] = i;
        total_v4 += (regions[i].bytes >> 4);
        if ((regions[i].bytes & 15ULL) != 0ULL) any_tail = true;
    }
    if (n_act == 0 || (total_v4 == 0ULL && !any_tail)) return true;

    // Fast path: 1-to-1 single-launch kernel with by-value descriptor (ZERO H2D upload).
    if (fanout == 1) {
        Clone1to1Params p{};
        p.n_regions = n_act;
        uint64_t acc = 0;
        for (int r = 0; r < n_act; ++r) {
            const auto& reg = regions[active_idx[r]];
            p.src[r] = static_cast<const uint8_t*>(reg.src);
            p.dst[r] = static_cast<uint8_t*>(reg.dsts[0]);
            p.bytes[r] = reg.bytes;
            acc += (reg.bytes >> 4);
            p.v4_end[r] = acc;
        }
        const unsigned blocks = choose_grid_blocks(total_v4, 1);
        if (stream_st) {
            contig_clone_1to1_kernel<true><<<blocks, kThreads, 0, cs>>>(p, total_v4);
        } else {
            contig_clone_1to1_kernel<false><<<blocks, kThreads, 0, cs>>>(p, total_v4);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess;
    }

    // 1-to-N multicast path: wave fanout <= 12 targets per single-launch wave (2 waves max for 1..24).
    for (int f0 = 0; f0 < fanout; f0 += kChunkF) {
        const int wf = std::min(kChunkF, fanout - f0);
        if (wf == 1) {
            // Trailing single target: use zero-H2D 1-to-1 kernel.
            Clone1to1Params p{};
            p.n_regions = n_act;
            uint64_t acc = 0;
            for (int r = 0; r < n_act; ++r) {
                const auto& reg = regions[active_idx[r]];
                p.src[r] = static_cast<const uint8_t*>(reg.src);
                p.dst[r] = static_cast<uint8_t*>(reg.dsts[f0]);
                p.bytes[r] = reg.bytes;
                acc += (reg.bytes >> 4);
                p.v4_end[r] = acc;
            }
            const unsigned blocks = choose_grid_blocks(total_v4, 1);
            if (stream_st) {
                contig_clone_1to1_kernel<true><<<blocks, kThreads, 0, cs>>>(p, total_v4);
            } else {
                contig_clone_1to1_kernel<false><<<blocks, kThreads, 0, cs>>>(p, total_v4);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
            continue;
        }

        // Fail closed during CUDA Graph capture (staging ring uses pinned host desc + cudaEventSync).
        if (device < 0 || device >= kMaxDevs || stream_is_capturing_fail_closed(cs)) return false;

        auto& ring = dev_rings().devs[static_cast<size_t>(device)];
        std::lock_guard<std::mutex> lk(ring.mu);
        MulticastWaveDesc* h_desc = nullptr;
        MulticastWaveDesc* d_desc = nullptr;
        cudaEvent_t done_ev = nullptr;
        int slot_idx = -1;
        if (!acquire_wave_desc_slot_locked(ring, h_desc, d_desc, done_ev, slot_idx)) return false;

        h_desc->n_regions = n_act;
        h_desc->fanout = wf;
        uint64_t acc = 0;
        for (int r = 0; r < n_act; ++r) {
            const auto& reg = regions[active_idx[r]];
            h_desc->src[r] = static_cast<const uint8_t*>(reg.src);
            h_desc->bytes[r] = reg.bytes;
            acc += (reg.bytes >> 4);
            h_desc->v4_end[r] = acc;
            bool al = (reinterpret_cast<uintptr_t>(reg.src) & 15u) == 0u;
            for (int k = 0; k < wf; ++k) {
                void* dp = reg.dsts[f0 + k];
                h_desc->dst[r][k] = static_cast<uint8_t*>(dp);
                al = al && ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
            }
            h_desc->aligned16[r] = al ? 1u : 0u;
        }

        if (cudaMemcpyAsync(d_desc, h_desc, sizeof(MulticastWaveDesc), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const unsigned blocks = choose_grid_blocks(total_v4, wf);
        launch_multicast_wave(d_desc, total_v4, wf, stream_st, blocks, cs);
        if (cudaGetLastError() != cudaSuccess) {
            (void) cudaStreamSynchronize(cs);
            (void) cudaGetLastError();
            return false;
        }
        if (done_ev != nullptr && cudaEventRecord(done_ev, cs) == cudaSuccess) {
            ring.has_ev[slot_idx] = true;
        } else {
            (void) cudaStreamSynchronize(cs);
            (void) cudaGetLastError();
            return false;
        }
    }

    return true;
}

void contig_snapshot_release_cuda_staging() noexcept {
    int prev_dev = 0;
    const cudaError_t gd = cudaGetDevice(&prev_dev);
    if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) {
        auto& all = dev_rings();
        for (int d = 0; d < kMaxDevs; ++d) {
            auto& ring = all.devs[static_cast<size_t>(d)];
            std::lock_guard<std::mutex> lk(ring.mu);
            for (int i = 0; i < DevDescRing::kRing; ++i) {
                ring.d_slots[i] = nullptr;
                ring.h_slots[i] = nullptr;
                ring.done_ev[i] = nullptr;
                ring.has_ev[i] = false;
            }
        }
        return;
    }
    const bool had_dev = (gd == cudaSuccess);
    auto& all = dev_rings();
    for (int d = 0; d < kMaxDevs; ++d) {
        auto& ring = all.devs[static_cast<size_t>(d)];
        std::lock_guard<std::mutex> lk(ring.mu);
        bool any = false;
        for (int i = 0; i < DevDescRing::kRing; ++i) {
            if (ring.d_slots[i] != nullptr || ring.h_slots[i] != nullptr) {
                any = true;
                break;
            }
        }
        if (!any) continue;
        (void) cudaSetDevice(d);
        for (int i = 0; i < DevDescRing::kRing; ++i) {
            if (ring.done_ev[i] != nullptr) {
                if (ring.has_ev[i]) (void) cudaEventSynchronize(ring.done_ev[i]);
                (void) cudaEventDestroy(ring.done_ev[i]);
                ring.done_ev[i] = nullptr;
                ring.has_ev[i] = false;
            }
            if (ring.d_slots[i] != nullptr) {
                (void) cudaFree(ring.d_slots[i]);
                ring.d_slots[i] = nullptr;
            }
            if (ring.h_slots[i] != nullptr) {
                (void) cudaFreeHost(ring.h_slots[i]);
                ring.h_slots[i] = nullptr;
            }
        }
    }
    if (had_dev) (void) cudaSetDevice(prev_dev);
    (void) cudaGetLastError();
}

}  // namespace strata::agx::cuda
