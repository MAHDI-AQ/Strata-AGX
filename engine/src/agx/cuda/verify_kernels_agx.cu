// src/agx/cuda/verify_kernels_agx.cu - Lane B consolidated decode/verify/PLE/handoff/CRC sidecar TU.
// Standalone -rdc=false CUDA TU compiled strictly under STRATA_AGX_EXT (q4_lite only).
// Contains:
//   - A-17: STRATA_BOOT_WEIGHT_CRC 256-lane SplitMix64 kernel & 4-GPU verifier
//   - A-15: PLE history/snap meta + O(1) bijective 4-way Hot VRAM + UVA cache kernels
//   - C-03: 24-CTA coalesced PLE postops kernel (strictly sm_89+ gated; forced off on sm_86!)
//   - B-05b: Exact FP64 full-256 warp router (KL=0.0, 0 spills, 0 SMEM)
//   - B-09: Pow2-scaled FP16/BF16/Q8_0 inter-stage decode handoff + PP4 fused handoff
//   - B-13: GDN ping-pong / T2-skip sync, ingraph_zero_ranges, shared_kv_zero_pages, meta copy kernels
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/boot_weight_crc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

static inline void tls_cuda_dev_invalidate() noexcept {}
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef STRATA_PDL_RESTRICT
#define STRATA_PDL_RESTRICT __restrict__
#endif

// =========================================================================
// 1. A-17: Boot Weight Integrity CRC (STRATA_BOOT_WEIGHT_CRC=1)
// =========================================================================
// src/core/boot_weight_crc.cu - Phase B0: opt-in 4-GPU boot VRAM weight CRC verification.



namespace strata::core {
namespace {

struct BootCrcDevDesc {
    const uint8_t* ptr;
    uint64_t bytes;
};

__device__ __forceinline__ uint64_t rotl64_dev(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

__device__ __forceinline__ uint64_t splitmix64_mix_dev(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void boot_crc_verify_kernel(const BootCrcDevDesc* __restrict__ descs, uint64_t* __restrict__ out) {
    __shared__ uint64_t s[256];
    const int tid = (int) threadIdx.x;
    const BootCrcDevDesc d = descs[blockIdx.x];
    const uint8_t* p = d.ptr;
    const uint64_t bytes = d.bytes;

    uint64_t acc = 0x9e3779b97f4a7c15ULL ^ (uint64_t) tid ^ (bytes * 0xbf58476d1ce4e5b9ULL);
    const uint64_t full_words = bytes / 8;
    if ((((uintptr_t) p) & 7u) == 0) {
        const uint64_t* pw = reinterpret_cast<const uint64_t*>(p);
        for (uint64_t idx = (uint64_t) tid; idx < full_words; idx += 256) {
            acc = splitmix64_mix_dev(acc ^ pw[idx]);
        }
    } else {
        for (uint64_t idx = (uint64_t) tid; idx < full_words; idx += 256) {
            const uint8_t* bp = p + idx * 8;
            uint64_t w = 0;
            for (int b = 0; b < 8; ++b) w |= ((uint64_t) bp[b]) << (8 * b);
            acc = splitmix64_mix_dev(acc ^ w);
        }
    }

    const unsigned n_tail = (unsigned) (bytes & 7u);
    if (tid == 0 && n_tail != 0) {
        const uint8_t* tp = p + full_words * 8;
        uint64_t tail_word = 0;
        for (unsigned b = 0; b < n_tail; ++b) {
            tail_word |= ((uint64_t) tp[b]) << (8u * b);
        }
        acc = splitmix64_mix_dev(acc ^ (tail_word | ((uint64_t) n_tail << 56)));
    }

    s[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s[tid] = splitmix64_mix_dev(s[tid] ^ rotl64_dev(s[tid + stride], 17));
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

BootCrcTable& global_table() {
    static BootCrcTable tbl;
    return tbl;
}

#if defined(STRATA_AGX_EXT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
bool boot_crc_hash_device_entries(int dev, const std::vector<BootCrcEntry>& matched,
                                  std::vector<uint64_t>& h_got, std::string& err) {
    h_got.clear();
    if (matched.empty()) return true;
    if (dev < 0) {
        err = "boot_weight_crc: invalid CUDA device index (" + std::to_string(dev) + ")";
        return false;
    }
    tls_cuda_dev_invalidate();
    const OnDevice on_dev(dev);
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) {
        (void) cudaGetLastError();
        err = "boot_weight_crc: cannot select CUDA" + std::to_string(dev);
        return false;
    }
    if (const cudaError_t sync_st = cudaDeviceSynchronize(); sync_st != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " device sync: " + cudaGetErrorString(sync_st);
        return false;
    }

    const size_t n = matched.size();
    std::vector<BootCrcDevDesc> h_descs(n);
    h_got.assign(n, 0);
    for (size_t k = 0; k < n; ++k) {
        h_descs[k].ptr = static_cast<const uint8_t*>(matched[k].dev_ptr);
        h_descs[k].bytes = matched[k].bytes;
    }

    cudaStream_t stream = nullptr;
    void* dev_buf = nullptr;
    auto cleanup = [&]() {
        if (dev_buf) (void) cudaFree(dev_buf);
        if (stream) (void) cudaStreamDestroy(stream);
    };

    cudaError_t st = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (st != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " stream create: " + cudaGetErrorString(st);
        cleanup();
        return false;
    }

    const size_t desc_bytes = n * sizeof(BootCrcDevDesc);
    const size_t out_bytes = n * sizeof(uint64_t);
    st = cudaMalloc(&dev_buf, desc_bytes + out_bytes);
    if (st != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " alloc failed: " + cudaGetErrorString(st);
        cleanup();
        return false;
    }
    auto* d_descs = static_cast<BootCrcDevDesc*>(dev_buf);
    auto* d_out = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(dev_buf) + desc_bytes);

    st = cudaMemcpyAsync(d_descs, h_descs.data(), desc_bytes, cudaMemcpyHostToDevice, stream);
    if (st == cudaSuccess) {
        boot_crc_verify_kernel<<<(unsigned) n, 256, 0, stream>>>(d_descs, d_out);
        st = cudaPeekAtLastError();
    }
    if (st == cudaSuccess) {
        st = cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, stream);
    }
    if (st == cudaSuccess) {
        st = cudaStreamSynchronize(stream);
    }
    cleanup();

    if (st != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " hash failed: " + cudaGetErrorString(st);
        return false;
    }
    return true;
}
#endif

}  // namespace

bool boot_weight_crc_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_BOOT_WEIGHT_CRC");
        return v != nullptr && v[0] != '0' && v[0] != '\0';
    }();
    return on;
}

void boot_crc_record(int dev, const char* kind, const char* tag, const void* dev_ptr, uint64_t bytes, const void* host_ptr) {
    global_table().record(dev, kind, tag, dev_ptr, bytes, host_ptr);
}

void boot_crc_clear_holder(int dev, const char* kind) {
    global_table().clear_holder(dev, kind);
}

void boot_crc_clear_all() {
    global_table().clear_all();
}

size_t boot_crc_region_count() {
    return global_table().size();
}

bool boot_weight_crc_verify_all(std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<BootCrcEntry> entries = global_table().snapshot();
    if (entries.empty()) {
        std::fprintf(stderr, "strata generate: STRATA_BOOT_WEIGHT_CRC=1 PASS 0/0 GPUs 0.00 GiB (0 slices, 0.0 ms) verified\n");
        return true;
    }

    std::map<int, std::vector<size_t>> by_dev;
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        by_dev[entries[i].dev].push_back(i);
        total_bytes += entries[i].bytes;
    }

    struct DevResult {
        int dev = -1;
        bool ok = true;
        std::string err;
    };
    std::vector<DevResult> results(by_dev.size());
    std::vector<std::thread> threads;
    threads.reserve(by_dev.size());

    size_t slot_i = 0;
    for (const auto& kv : by_dev) {
        const int dev = kv.first;
        const std::vector<size_t>* idxs_ptr = &kv.second;
        DevResult* res_ptr = &results[slot_i++];
        res_ptr->dev = dev;
        threads.emplace_back([&entries, dev, idxs_ptr, res_ptr]() {
            const std::vector<size_t>& idxs = *idxs_ptr;
            DevResult& res = *res_ptr;
            if (dev < 0) {
                res.ok = false;
                res.err = "boot_weight_crc: invalid CUDA device index (" + std::to_string(dev) + ")";
                return;
            }
#ifdef STRATA_AGX_EXT
            tls_cuda_dev_invalidate();
#endif
            const OnDevice on_dev(dev);
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) {
                (void) cudaGetLastError();
                res.ok = false;
                res.err = "boot_weight_crc: cannot select CUDA" + std::to_string(dev);
                return;
            }
#ifdef STRATA_AGX_EXT
            // Drain all prior H2D copies and in-place weight repack kernels across default and
            // non-blocking streams before hashing on a fresh cudaStreamNonBlocking stream.
            if (const cudaError_t sync_st = cudaDeviceSynchronize(); sync_st != cudaSuccess) {
                (void) cudaGetLastError();
                res.ok = false;
                res.err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " device sync: " + cudaGetErrorString(sync_st);
                return;
            }
#endif

            const size_t n = idxs.size();
            std::vector<BootCrcDevDesc> h_descs(n);
            std::vector<uint64_t> h_got(n, 0);
            for (size_t k = 0; k < n; ++k) {
                const BootCrcEntry& e = entries[idxs[k]];
                h_descs[k].ptr = static_cast<const uint8_t*>(e.dev_ptr);
                h_descs[k].bytes = e.bytes;
            }

            cudaStream_t stream = nullptr;
            void* dev_buf = nullptr;
            auto cleanup = [&]() {
                if (dev_buf) (void) cudaFree(dev_buf);
                if (stream) (void) cudaStreamDestroy(stream);
            };

            cudaError_t st = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (st != cudaSuccess) {
                (void) cudaGetLastError();
                res.ok = false;
                res.err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " stream create: " + cudaGetErrorString(st);
                cleanup();
                return;
            }

            const size_t desc_bytes = n * sizeof(BootCrcDevDesc);
            const size_t out_bytes = n * sizeof(uint64_t);
            st = cudaMalloc(&dev_buf, desc_bytes + out_bytes);
            if (st != cudaSuccess) {
                (void) cudaGetLastError();
                res.ok = false;
                res.err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " alloc failed: " + cudaGetErrorString(st);
                cleanup();
                return;
            }
            auto* d_descs = static_cast<BootCrcDevDesc*>(dev_buf);
            auto* d_out = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(dev_buf) + desc_bytes);

            st = cudaMemcpyAsync(d_descs, h_descs.data(), desc_bytes, cudaMemcpyHostToDevice, stream);
            if (st == cudaSuccess) {
                boot_crc_verify_kernel<<<(unsigned) n, 256, 0, stream>>>(d_descs, d_out);
                st = cudaPeekAtLastError();
            }
            if (st == cudaSuccess) {
                st = cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, stream);
            }
            if (st == cudaSuccess) {
                st = cudaStreamSynchronize(stream);
            }
            cleanup();

            if (st != cudaSuccess) {
                (void) cudaGetLastError();
                res.ok = false;
                res.err = std::string("boot_weight_crc: CUDA") + std::to_string(dev) + " verify failed: " + cudaGetErrorString(st);
                return;
            }

            for (size_t k = 0; k < n; ++k) {
                const BootCrcEntry& e = entries[idxs[k]];
                if (h_got[k] != e.expected) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "(CUDA%d %s:%s bytes=%" PRIu64 " expected=0x%016" PRIx64 " got=0x%016" PRIx64 ")",
                                  e.dev, e.kind, e.tag, e.bytes, e.expected, h_got[k]);
                    if (res.ok) {
                        res.ok = false;
                        res.err = std::string("boot_weight_crc MISMATCH ") + buf;
                    }
                    std::fprintf(stderr, "strata generate: STRATA_BOOT_WEIGHT_CRC=1 FAIL %s\n", buf);
                }
            }
        });
    }

    for (auto& t : threads) t.join();

    for (const DevResult& r : results) {
        if (!r.ok) {
            err = r.err;
            return false;
        }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "strata generate: STRATA_BOOT_WEIGHT_CRC=1 PASS %zu/%zu GPUs %.2f GiB (%zu slices, %.1f ms) verified\n",
                 by_dev.size(), by_dev.size(), (double) total_bytes / 1073741824.0, entries.size(), elapsed_ms);
    return true;
}

#if defined(STRATA_AGX_EXT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
bool boot_crc_verify_device_ranges(int dev, const BootCrcDeviceRange* ranges, size_t n_ranges, std::string& err) {
    const std::vector<BootCrcEntry> matched = global_table().matching_entries(dev, ranges, n_ranges);
    if (matched.empty()) return true;
    std::vector<uint64_t> h_got;
    if (!boot_crc_hash_device_entries(dev, matched, h_got, err)) return false;
    for (size_t k = 0; k < matched.size(); ++k) {
        const BootCrcEntry& e = matched[k];
        if (h_got[k] != e.expected) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "(pre-merge CUDA%d %s:%s bytes=%" PRIu64 " expected=0x%016" PRIx64 " got=0x%016" PRIx64 ")",
                          e.dev, e.kind, e.tag, e.bytes, e.expected, h_got[k]);
            err = std::string("boot_weight_crc MISMATCH ") + buf;
            std::fprintf(stderr, "strata generate: STRATA_BOOT_WEIGHT_CRC=1 FAIL %s\n", buf);
            return false;
        }
    }
    return true;
}

bool boot_crc_refresh_device_ranges(int dev, const BootCrcDeviceRange* ranges, size_t n_ranges, std::string& err) {
    std::vector<BootCrcEntry> matched = global_table().matching_entries(dev, ranges, n_ranges);
    if (matched.empty()) return true;
    std::vector<uint64_t> h_got;
    if (!boot_crc_hash_device_entries(dev, matched, h_got, err)) return false;
    for (size_t k = 0; k < matched.size(); ++k) {
        matched[k].expected = h_got[k];
    }
    global_table().update_expected_by_key(dev, matched);
    return true;
}
#endif

}  // namespace strata::core

// =========================================================================
// 2. A-15 & C-03: PLE Meta, Hot VRAM Cache & 24-CTA Fast Postops (sm_89+!)
// =========================================================================
namespace strata::kernels {
namespace {

constexpr int kPleN = strata::core::kCompiledGeometry.n_embd;
constexpr int kPleH = strata::core::kCompiledGeometry.hc;
constexpr int kPleD = kPleN * kPleH;
constexpr int kPleHist = NG_HIST;
constexpr int N = kPleN;
constexpr int H = kPleH;
constexpr int D = kPleD;
constexpr int HISTORY = kPleHist;
constexpr int THREADS = 256;

__device__ __forceinline__ float norm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    return norm_warp_sum(v);
}

__global__ void ple_gate_agx_kernel(const float* key, const float* query, float* gate, float scale) {
    const int h = blockIdx.x, t = threadIdx.x;
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = t + j * 512;
        sums[j] += (d < N) ? __fmul_rn(key[h * N + d], query[h * N + d]) : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    sum = warp_sum(sum);
    __shared__ float ws[16];
    if ((t & 31) == 0) ws[t >> 5] = sum;
    __syncthreads();
    if (t < 32) {
        float s = (t < 16) ? ws[t] : 0.0f;
        s = warp_sum(s);
        if (t == 0) {
            const float sc = __fmaf_rn(scale, s, 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            const float sgn = float((sc > 0.0f) - (sc < 0.0f));
            gate[h] = 1.0f / (1.0f + expf(-__fmul_rn(sgn, mag)));
        }
    }
}

__global__ void ple_broadcast_agx_kernel(const float* val, const float* gate, float* gated) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    gated[c] = __fmul_rn(val[c % N], gate[c / N]);
}

__global__ void history_advance_meta_kernel(int row_t, const BatchStepMeta* __restrict__ meta,
                                            float* const* __restrict__ slot_hists,
                                            const float* __restrict__ normalized) {
    if (row_t >= meta->active_S) return;
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= NG_HC_DIM) return;
    float* column = slot_hists[meta->row_slot[row_t]] + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

__global__ void hist_snap_meta_kernel(int row_t, const BatchStepMeta* __restrict__ meta,
                                      float* const* __restrict__ slot_hists, float* __restrict__ hist_snap,
                                      long long hs) {
    if (row_t >= meta->active_S) return;
    const float* src = slot_hists[meta->row_slot[row_t]];
    float* dst = hist_snap + (long long) row_t * hs;
    const long long n4 = hs / 4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        d4[i] = s4[i];
}

template <int FMT>
__launch_bounds__(256, 4)
__global__ void ple_gather_hybrid_vram_uva_kernel(
    const uint32_t* __restrict__ row_ids,
    int64_t n_total_rows,
    PleVramCacheDev c,
    float* __restrict__ out_fp32) {
    const int64_t warp_global = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_total_rows) return;

    const uint32_t r = row_ids[warp_global];
    float* dst = out_fp32 + (size_t) warp_global * (size_t) PLE_HEAD_DIM;
    if ((uint64_t) r >= c.n_rows) {
        // Out-of-range row -> exact +0.0f parity with gather_batch / gather_raw_*
        #pragma unroll
        for (int i = lane; i < PLE_HEAD_DIM / 4; i += 32) {
            reinterpret_cast<float4*>(dst)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    // O(1) 4-way L2-resident quotient-tag lookup on lane 0 (~1-4 ns; borrow-free 4-byte SWAR match)
    uintptr_t src_addr = 0;
    if (lane == 0) {
        const uint32_t set = r & c.set_mask;
        const uint32_t tag = (r >> c.log2_sets) & 0xFFu;
        const uint32_t t4  = __ldg(c.tag4 + set);
        const uint32_t x   = t4 ^ (tag * 0x01010101u);
        const uint32_t nz  = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
        const uint32_t eq  = ~nz & 0x80808080u;
        if (eq != 0u) {
            const uint32_t way = (uint32_t) (__ffs((int) eq) - 1) >> 3;
            const size_t slot  = ((size_t) set << 2) | (size_t) way;
            src_addr = reinterpret_cast<uintptr_t>(c.vram_pool + slot * (size_t) c.rb_dev);
        } else {
            // Zero-extra-latency miss path: direct UVA pointer into pinned host RAM table.
            src_addr = reinterpret_cast<uintptr_t>(c.host_uva_ple + (size_t) r * (size_t) c.rb_host);
            if (c.miss_head != nullptr && c.miss_ring != nullptr) {
                // Local GPU-VRAM atomicAdd (zero PCIe AtomicOps!) + plain posted ring write.
                const uint32_t pos = atomicAdd(c.miss_head, 1u) & (kPleVramMissRingCap - 1u);
                c.miss_ring[pos] = r;
            }
        }
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, (uint32_t) (src_addr & 0xFFFFFFFFull), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, (uint32_t) (src_addr >> 32), 0);
    const uint8_t* src = reinterpret_cast<const uint8_t*>(((uintptr_t) hi << 32) | (uintptr_t) lo);

    if constexpr (FMT == 0) {
        // BF16: 32 lanes x 8 B (uint2) = 256 B coalesced read; bitwise identical to bf16_dequant_row.
        #pragma unroll
        for (int i = lane; i < PLE_HEAD_DIM / 4; i += 32) {
            const uint2 v = reinterpret_cast<const uint2*>(src)[i];
            const float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
            const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
            reinterpret_cast<float4*>(dst)[i] = make_float4(f0, f1, f2, f3);
        }
    } else {
        // Q8_0: (PLE_HEAD_DIM/32) blocks x 34 B; bitwise identical to strata::dequantize_q8_0 / ple_q8_0_dequant.
        #pragma unroll
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            const uint8_t* blk = src + b * 34;
            unsigned int d_bits = 0u;
            if (lane == 0) {
                d_bits = (unsigned int) blk[0] | ((unsigned int) blk[1] << 8);
            }
            const unsigned int d_shfl = __shfl_sync(0xFFFFFFFFu, d_bits, 0);
            const float d = __half2float(__ushort_as_half((unsigned short) d_shfl));
            const int8_t q = (int8_t) blk[2 + lane];
            dst[b * 32 + lane] = (float) q * d;
        }
    }
}

// Stream-ordered inter-batch promotion install (runs strictly outside graph capture on the caller stream).
// Every item in [0, count) has a distinct `set`, so parallel warps never race on `d_tag4[set]`.
__launch_bounds__(256, 4)
__global__ void ple_install_promoted_kernel(
    const uint8_t* __restrict__ prom_rows,
    const uint32_t* __restrict__ prom_set,
    const uint8_t* __restrict__ prom_way,
    const uint32_t* __restrict__ prom_tag4,
    uint8_t* __restrict__ vram_pool,
    uint32_t* __restrict__ tag4,
    uint32_t rb_dev,
    uint32_t count) {
    const uint32_t idx = ((uint32_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (idx >= count) return;

    const uint32_t set = prom_set[idx];
    const uint32_t way = (uint32_t) prom_way[idx] & 3u;
    const size_t slot = ((size_t) set << 2) | (size_t) way;
    const uint32_t n_u4 = rb_dev >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(prom_rows + (size_t) idx * (size_t) rb_dev);
    uint4* d4 = reinterpret_cast<uint4*>(vram_pool + slot * (size_t) rb_dev);
    for (uint32_t i = lane; i < n_u4; i += 32u) d4[i] = s4[i];
    __syncwarp();
    if (lane == 0u) tag4[set] = prom_tag4[idx];
}

__global__ void conv_residual_meta_kernel(const BatchStepMeta* __restrict__ meta, float* const* __restrict__ slot_hists,
                                          int row_t, const float* __restrict__ normalized,
                                          const uint16_t* __restrict__ weights, const float* __restrict__ hidden,
                                          const float* __restrict__ gated, float* __restrict__ conv,
                                          float* __restrict__ result) {
    if (row_t >= meta->active_S) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const float* history = slot_hists[meta->row_slot[row_t]];
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}

__global__ void __launch_bounds__(1024, 1) ple_postops_meta_batch_kernel(
    const float* __restrict__ projected_key,
    float* __restrict__ hidden,
    const float* __restrict__ value,
    int row_t0,
    int n_rows,
    const BatchStepMeta* __restrict__ meta,
    float* const* __restrict__ slot_hists,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    long long hs,
    int n_cols,
    float epsilon,
    float gate_scale) {
    static_assert(N >= 1024 && N <= 4096, "ple_postops_meta_batch_kernel requires 1024 <= N <= 4096");
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_sums[32];
    __shared__ float s_prod[N];
    __shared__ float s_gate;

    const float* gn_k = w_norm_key + (size_t) h * N;
    const float* gn_q = w_norm_query + (size_t) h * N;
    const float* gn_c = w_norm_conv + (size_t) h * N;
    const int active_s = meta->active_S;

    for (int ti = 0; ti < n_rows; ++ti) {
        const int row_t = row_t0 + ti;
        if (row_t >= active_s) break;

        const int slot = meta->row_slot[row_t];
        float* slot_hist = slot_hists[slot];
        const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
        float* hd = hidden + (size_t) ti * D + (size_t) h * N;
        const float* val = value + (size_t) ti * N;

        // 1. Key weighted RMS norm (exact weighted_rms_norm<1024> order) -> s_prod[col]
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = pk[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_k = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            s_prod[col] = scale_k * pk[col] * gn_k[col];
        }
        __syncthreads();

        // 2. Query (hidden) weighted RMS norm -> materialized __fmul_rn(key, query) in s_prod[col]
        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = hd[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_q = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            const float qn = scale_q * hd[col] * gn_q[col];
            s_prod[col] = __fmul_rn(s_prod[col], qn);
        }
        __syncthreads();

        // 3. Gate reduction (exact 512-thread gate_kernel sums[8] reduction order)
        if (tid < 512) {
            float sums[8] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = (d < N) ? s_prod[d] : 0.0f;
                sums[j] += p;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = warp_sum(sum);
            if (lane == 0) s_sums[warp] = sum;
        }
        __syncthreads();
        if (tid < 32) {
            float sum = (lane < 16) ? s_sums[lane] : 0.0f;
            sum = warp_sum(sum);
            if (tid == 0) {
                const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
                s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
            }
        }
        __syncthreads();
        const float gate_v = s_gate;

        // 4. Broadcast value * gate + conv-input weighted RMS norm
        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float gv = __fmul_rn(val[col], gate_v);
            partial += gv * gv;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_c = rsqrtf(partial / n_cols + epsilon);

        // 5. Dilated causal conv + SiLU + residual + in-place history shift + optional snapshot
        for (int col = tid; col < n_cols; col += 1024) {
            const int c = h * N + col;
            const float gv = __fmul_rn(val[col], gate_v);
            const float norm_v = scale_c * gv * gn_c[col];
            float* hcol = slot_hist + (size_t) c * HISTORY;
            const uint16_t* cw = w_conv1d_f16 + (size_t) c * 4;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x = (k == 3) ? norm_v : hcol[3 * k];
                const float wk = __half2float(__ushort_as_half(cw[k]));
                const float term = __fmul_rn(x, wk);
                sum = (k == 0) ? term : __fadd_rn(sum, term);
            }
            const float activation = sum / (1.0f + expf(-sum));
            hd[col] = __fadd_rn(hd[col], __fadd_rn(gv, activation));
            if (hist_snap != nullptr) {
                float* dst = hist_snap + (size_t) row_t * (size_t) hs + (size_t) c * HISTORY;
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) {
                    const float hv = hcol[r + 1];
                    hcol[r] = hv;
                    dst[r] = hv;
                }
                hcol[HISTORY - 1] = norm_v;
                dst[HISTORY - 1] = norm_v;
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[HISTORY - 1] = norm_v;
            }
        }
        if (ti + 1 < n_rows) __syncthreads();
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
// STRATA_QWEN4_PLE_POSTOPS_FAST=1: H x max_runs parallel CTAs (24 active CTAs at BG=4 / 6 runs,
// up to 48 at 12 runs) with bank-conflict-free coalesced SMEM staging for HISTORY=9 shifts and
// register-resident history across each slot's contiguous run, preserving 0-ULP bitwise identity
// with ple_postops_meta_batch_kernel (including exact fallback when meta->n_runs <= 0).
__global__ void __launch_bounds__(1024, 1) ple_postops_meta_batch_fast_kernel(
    const float* __restrict__ projected_key,
    float* __restrict__ hidden,
    const float* __restrict__ value,
    int row_t0,
    int n_rows,
    const BatchStepMeta* __restrict__ meta,
    float* const* __restrict__ slot_hists,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    long long hs,
    int n_cols,
    float epsilon,
    float gate_scale) {
    static_assert(N >= 1024 && N <= 4096, "ple_postops_meta_batch_fast_kernel requires 1024 <= N <= 4096");
    const int h = (int) blockIdx.x;
    const int ri = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int active_s = meta->active_S;
    const int n_runs = meta->n_runs;

    int lo = 0;
    int hi = 0;
    bool seq_fallback = false;
    if (n_runs > 0) {
        if (ri >= n_runs) return;
        const int r_first = meta->run_first[ri];
        const int r_end_raw = r_first + meta->run_ntok[ri];
        const int r_end = r_end_raw < active_s ? r_end_raw : active_s;
        lo = r_first > row_t0 ? r_first : row_t0;
        hi = r_end < (row_t0 + n_rows) ? r_end : (row_t0 + n_rows);
        if (lo >= hi) return;
    } else {
        if (ri > 0) return;
        lo = row_t0;
        hi = (row_t0 + n_rows) < active_s ? (row_t0 + n_rows) : active_s;
        if (lo >= hi) return;
        seq_fallback = true;
    }

    __shared__ float s_sums[32];
    __shared__ float s_prod[N];
    __shared__ float s_gate;
    constexpr int kHistTileElems = (N == 2048) ? (1024 * HISTORY) : 1;
    __shared__ float s_hist_tile[kHistTileElems];

    const float* gn_k = w_norm_key + (size_t) h * N;
    const float* gn_q = w_norm_query + (size_t) h * N;
    const float* gn_c = w_norm_conv + (size_t) h * N;

    if constexpr (N == 2048) {
    if (!seq_fallback && n_cols == 2048) {
        const int slot = meta->run_slot[ri];
        float* const slot_hist = slot_hists[slot];
        float* const hist_h0 = slot_hist + (size_t) h * (size_t) N * (size_t) HISTORY;
        float* const hist_h1 = hist_h0 + (size_t) 1024 * (size_t) HISTORY;

        // 100% coalesced load of [0..1023] x 9 and [1024..2047] x 9 into register-resident scalars.
        // Bank = (tid * 9 + r) % 32 -> gcd(9, 32) == 1 -> zero SMEM bank conflicts.
#pragma unroll
        for (int p = 0; p < HISTORY; ++p) {
            const int idx = p * 1024 + tid;
            s_hist_tile[idx] = hist_h0[idx];
        }
        __syncthreads();
        float h0_0 = s_hist_tile[tid * HISTORY + 0];
        float h0_1 = s_hist_tile[tid * HISTORY + 1];
        float h0_2 = s_hist_tile[tid * HISTORY + 2];
        float h0_3 = s_hist_tile[tid * HISTORY + 3];
        float h0_4 = s_hist_tile[tid * HISTORY + 4];
        float h0_5 = s_hist_tile[tid * HISTORY + 5];
        float h0_6 = s_hist_tile[tid * HISTORY + 6];
        float h0_7 = s_hist_tile[tid * HISTORY + 7];
        float h0_8 = s_hist_tile[tid * HISTORY + 8];
        __syncthreads();

#pragma unroll
        for (int p = 0; p < HISTORY; ++p) {
            const int idx = p * 1024 + tid;
            s_hist_tile[idx] = hist_h1[idx];
        }
        __syncthreads();
        float h1_0 = s_hist_tile[tid * HISTORY + 0];
        float h1_1 = s_hist_tile[tid * HISTORY + 1];
        float h1_2 = s_hist_tile[tid * HISTORY + 2];
        float h1_3 = s_hist_tile[tid * HISTORY + 3];
        float h1_4 = s_hist_tile[tid * HISTORY + 4];
        float h1_5 = s_hist_tile[tid * HISTORY + 5];
        float h1_6 = s_hist_tile[tid * HISTORY + 6];
        float h1_7 = s_hist_tile[tid * HISTORY + 7];
        float h1_8 = s_hist_tile[tid * HISTORY + 8];
        __syncthreads();

        for (int row_t = lo; row_t < hi; ++row_t) {
            const int ti = row_t - row_t0;
            const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
            float* hd = hidden + (size_t) ti * D + (size_t) h * N;
            const float* val = value + (size_t) ti * N;

            // 1. Key weighted RMS norm (exact weighted_rms_norm<1024> order)
            const float pk0 = pk[tid];
            const float pk1 = pk[tid + 1024];
            float partial = 0.0f;
            partial += pk0 * pk0;
            partial += pk1 * pk1;
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_k = rsqrtf(partial / 2048 + epsilon);
            s_prod[tid] = scale_k * pk0 * gn_k[tid];
            s_prod[tid + 1024] = scale_k * pk1 * gn_k[tid + 1024];
            __syncthreads();

            // 2. Query (hidden) weighted RMS norm -> materialized __fmul_rn(key, query)
            const float hd0 = hd[tid];
            const float hd1 = hd[tid + 1024];
            partial = 0.0f;
            partial += hd0 * hd0;
            partial += hd1 * hd1;
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_q = rsqrtf(partial / 2048 + epsilon);
            s_prod[tid] = __fmul_rn(s_prod[tid], scale_q * hd0 * gn_q[tid]);
            s_prod[tid + 1024] = __fmul_rn(s_prod[tid + 1024], scale_q * hd1 * gn_q[tid + 1024]);
            __syncthreads();

            // 3. Gate reduction (exact 512-thread gate_kernel sums[8] reduction order)
            if (tid < 512) {
                float sums[8] = {};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = tid + j * 512;
                    const float p = (d < N) ? s_prod[d] : 0.0f;
                    sums[j] += p;
                }
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += sums[j];
                sum = warp_sum(sum);
                if (lane == 0) s_sums[warp] = sum;
            }
            __syncthreads();
            if (tid < 32) {
                float sum = (lane < 16) ? s_sums[lane] : 0.0f;
                sum = warp_sum(sum);
                if (tid == 0) {
                    const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                    const float sign = float((s > 0.0f) - (s < 0.0f));
                    s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
                }
            }
            __syncthreads();
            const float gate_v = s_gate;

            // 4. Broadcast value * gate + conv-input weighted RMS norm
            const float gv0 = __fmul_rn(val[tid], gate_v);
            const float gv1 = __fmul_rn(val[tid + 1024], gate_v);
            partial = 0.0f;
            partial += gv0 * gv0;
            partial += gv1 * gv1;
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_c = rsqrtf(partial / 2048 + epsilon);

            // 5a. Col 0 = tid: dilated causal conv + SiLU + residual + register history shift
            {
                const int c0 = h * N + tid;
                const float norm_v0 = scale_c * gv0 * gn_c[tid];
                const uint2 cw0 = *reinterpret_cast<const uint2*>(w_conv1d_f16 + (size_t) c0 * 4);
                float sum0 = __fmul_rn(h0_0, __half2float(__ushort_as_half((uint16_t) (cw0.x & 0xFFFFu))));
                sum0 = __fadd_rn(sum0, __fmul_rn(h0_3, __half2float(__ushort_as_half((uint16_t) (cw0.x >> 16)))));
                sum0 = __fadd_rn(sum0, __fmul_rn(h0_6, __half2float(__ushort_as_half((uint16_t) (cw0.y & 0xFFFFu)))));
                sum0 = __fadd_rn(sum0, __fmul_rn(norm_v0, __half2float(__ushort_as_half((uint16_t) (cw0.y >> 16)))));
                const float act0 = sum0 / (1.0f + expf(-sum0));
                hd[tid] = __fadd_rn(hd0, __fadd_rn(gv0, act0));
                h0_0 = h0_1; h0_1 = h0_2; h0_2 = h0_3; h0_3 = h0_4;
                h0_4 = h0_5; h0_5 = h0_6; h0_6 = h0_7; h0_7 = h0_8;
                h0_8 = norm_v0;
            }
            // 5b. Col 1 = tid + 1024: dilated causal conv + SiLU + residual + register history shift
            {
                const int c1 = h * N + tid + 1024;
                const float norm_v1 = scale_c * gv1 * gn_c[tid + 1024];
                const uint2 cw1 = *reinterpret_cast<const uint2*>(w_conv1d_f16 + (size_t) c1 * 4);
                float sum1 = __fmul_rn(h1_0, __half2float(__ushort_as_half((uint16_t) (cw1.x & 0xFFFFu))));
                sum1 = __fadd_rn(sum1, __fmul_rn(h1_3, __half2float(__ushort_as_half((uint16_t) (cw1.x >> 16)))));
                sum1 = __fadd_rn(sum1, __fmul_rn(h1_6, __half2float(__ushort_as_half((uint16_t) (cw1.y & 0xFFFFu)))));
                sum1 = __fadd_rn(sum1, __fmul_rn(norm_v1, __half2float(__ushort_as_half((uint16_t) (cw1.y >> 16)))));
                const float act1 = sum1 / (1.0f + expf(-sum1));
                hd[tid + 1024] = __fadd_rn(hd1, __fadd_rn(gv1, act1));
                h1_0 = h1_1; h1_1 = h1_2; h1_2 = h1_3; h1_3 = h1_4;
                h1_4 = h1_5; h1_5 = h1_6; h1_6 = h1_7; h1_7 = h1_8;
                h1_8 = norm_v1;
            }

            const bool is_last = (row_t + 1 == hi);
            if (hist_snap != nullptr || is_last) {
                float* dst0 = hist_snap != nullptr
                    ? (hist_snap + (size_t) row_t * (size_t) hs + (size_t) h * (size_t) N * (size_t) HISTORY)
                    : nullptr;
                float* dst1 = dst0 != nullptr ? (dst0 + (size_t) 1024 * (size_t) HISTORY) : nullptr;

                s_hist_tile[tid * HISTORY + 0] = h0_0;
                s_hist_tile[tid * HISTORY + 1] = h0_1;
                s_hist_tile[tid * HISTORY + 2] = h0_2;
                s_hist_tile[tid * HISTORY + 3] = h0_3;
                s_hist_tile[tid * HISTORY + 4] = h0_4;
                s_hist_tile[tid * HISTORY + 5] = h0_5;
                s_hist_tile[tid * HISTORY + 6] = h0_6;
                s_hist_tile[tid * HISTORY + 7] = h0_7;
                s_hist_tile[tid * HISTORY + 8] = h0_8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < HISTORY; ++p) {
                    const int idx = p * 1024 + tid;
                    const float hv = s_hist_tile[idx];
                    if (is_last) hist_h0[idx] = hv;
                    if (dst0 != nullptr) dst0[idx] = hv;
                }
                __syncthreads();

                s_hist_tile[tid * HISTORY + 0] = h1_0;
                s_hist_tile[tid * HISTORY + 1] = h1_1;
                s_hist_tile[tid * HISTORY + 2] = h1_2;
                s_hist_tile[tid * HISTORY + 3] = h1_3;
                s_hist_tile[tid * HISTORY + 4] = h1_4;
                s_hist_tile[tid * HISTORY + 5] = h1_5;
                s_hist_tile[tid * HISTORY + 6] = h1_6;
                s_hist_tile[tid * HISTORY + 7] = h1_7;
                s_hist_tile[tid * HISTORY + 8] = h1_8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < HISTORY; ++p) {
                    const int idx = p * 1024 + tid;
                    const float hv = s_hist_tile[idx];
                    if (is_last) hist_h1[idx] = hv;
                    if (dst1 != nullptr) dst1[idx] = hv;
                }
                if (!is_last) __syncthreads();
            } else {
                __syncthreads();
            }
        }
        return;
    }
    }

    // General geometry or meta->n_runs == 0 fallback (exact 0-ULP semantics).
    for (int row_t = lo; row_t < hi; ++row_t) {
        const int ti = row_t - row_t0;
        const int slot = seq_fallback ? meta->row_slot[row_t] : meta->run_slot[ri];
        float* slot_hist = slot_hists[slot];
        const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
        float* hd = hidden + (size_t) ti * D + (size_t) h * N;
        const float* val = value + (size_t) ti * N;

        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = pk[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_k = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            s_prod[col] = scale_k * pk[col] * gn_k[col];
        }
        __syncthreads();

        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = hd[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_q = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            const float qn = scale_q * hd[col] * gn_q[col];
            s_prod[col] = __fmul_rn(s_prod[col], qn);
        }
        __syncthreads();

        if (tid < 512) {
            float sums[8] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = (d < N) ? s_prod[d] : 0.0f;
                sums[j] += p;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = warp_sum(sum);
            if (lane == 0) s_sums[warp] = sum;
        }
        __syncthreads();
        if (tid < 32) {
            float sum = (lane < 16) ? s_sums[lane] : 0.0f;
            sum = warp_sum(sum);
            if (tid == 0) {
                const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
                s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
            }
        }
        __syncthreads();
        const float gate_v = s_gate;

        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float gv = __fmul_rn(val[col], gate_v);
            partial += gv * gv;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_c = rsqrtf(partial / n_cols + epsilon);

        for (int col = tid; col < n_cols; col += 1024) {
            const int c = h * N + col;
            const float gv = __fmul_rn(val[col], gate_v);
            const float norm_v = scale_c * gv * gn_c[col];
            float* hcol = slot_hist + (size_t) c * HISTORY;
            const uint16_t* cw = w_conv1d_f16 + (size_t) c * 4;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x = (k == 3) ? norm_v : hcol[3 * k];
                const float wk = __half2float(__ushort_as_half(cw[k]));
                const float term = __fmul_rn(x, wk);
                sum = (k == 0) ? term : __fadd_rn(sum, term);
            }
            const float activation = sum / (1.0f + expf(-sum));
            hd[col] = __fadd_rn(hd[col], __fadd_rn(gv, activation));
            if (hist_snap != nullptr) {
                float* dst = hist_snap + (size_t) row_t * (size_t) hs + (size_t) c * HISTORY;
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) {
                    const float hv = hcol[r + 1];
                    hcol[r] = hv;
                    dst[r] = hv;
                }
                hcol[HISTORY - 1] = norm_v;
                dst[HISTORY - 1] = norm_v;
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[HISTORY - 1] = norm_v;
            }
        }
        if (row_t + 1 < hi) __syncthreads();
    }
}
#endif

}  // namespace

void ple_gather_hybrid_vram_uva(const uint32_t* row_ids, int64_t n_total_rows,
                                const PleVramCacheDev& cache, float* out_fp32, void* stream) {
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr ||
        cache.tag4 == nullptr || cache.vram_pool == nullptr || cache.host_uva_ple == nullptr) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n_total_rows + 7) / 8);
    if (cache.fmt == PleVramFormat::BF16) {
        ple_gather_hybrid_vram_uva_kernel<0><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            row_ids, n_total_rows, cache, out_fp32);
    } else {
        ple_gather_hybrid_vram_uva_kernel<1><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            row_ids, n_total_rows, cache, out_fp32);
    }
}

void ple_install_promoted(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                          const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                          uint8_t* d_vram_pool, uint32_t* d_tag4,
                          uint32_t rb_dev, uint32_t count, void* stream) {
    if (count == 0u || d_prom_rows == nullptr || d_prom_set == nullptr || d_prom_way == nullptr ||
        d_prom_tag4 == nullptr || d_vram_pool == nullptr || d_tag4 == nullptr) {
        return;
    }
    const unsigned blocks = (count + 7u) / 8u;
    ple_install_promoted_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4, d_vram_pool, d_tag4, rb_dev, count);
}

}  // namespace strata::kernels

// =========================================================================
// 3. B-05b Exact FP64 Warp Router, B-09 Compressed Handoff & B-13 Meta/GDN
// =========================================================================
namespace strata::agx::decode {
namespace {

__device__ __forceinline__ double q4_shfl_double_lane(double v, int src_lane) {
#if defined(__HIPCC__)
    uint64_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    const uint32_t lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(bits & 0xffffffffull), src_lane, 32);
    const uint32_t hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(bits >> 32), src_lane, 32);
    const uint64_t out = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    double res = 0.0;
    __builtin_memcpy(&res, &out, sizeof(res));
    return res;
#else
    const int lo = __shfl_sync(0xffffffffu, __double2loint(v), src_lane, 32);
    const int hi = __shfl_sync(0xffffffffu, __double2hiint(v), src_lane, 32);
    return __hiloint2double(hi, lo);
#endif
}

template <bool CG>
__device__ __forceinline__ int32_t topk_256x8_warp_exact_fp64(const float* STRATA_PDL_RESTRICT logits,
                                                              int32_t* STRATA_PDL_RESTRICT ids,
                                                              float* STRATA_PDL_RESTRICT weights,
                                                              int lane) {
    // Pass 1: exact order-independent warp-wide max over all 256 logits (no local-array dynamic indexing).
    float mx = -INFINITY;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        float v;
        if constexpr (CG) v = __ldcg(logits + lane + i * 32);
        else v = logits[lane + i * 32];
        const float clean = __isnanf(v) ? -3.402823466e+38f : v;
        mx = fmaxf(mx, clean);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask, 32));
    }

    // Pass 2: compute exp((double)l[e] - (double)mx) ONCE per element (1 loop body -> 0 spills)
    // and keep all 8 scalar doubles in registers until converted to probabilities.
    double ex0 = 0.0, ex1 = 0.0, ex2 = 0.0, ex3 = 0.0;
    double ex4 = 0.0, ex5 = 0.0, ex6 = 0.0, ex7 = 0.0;
    double part = 0.0;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        float v;
        if constexpr (CG) v = __ldcg(logits + lane + i * 32);
        else v = logits[lane + i * 32];
        const float clean = __isnanf(v) ? -3.402823466e+38f : v;
        const double ex_i = exp((double) clean - (double) mx);
        part += ex_i;
        if (i == 0) ex0 = ex_i;
        else if (i == 1) ex1 = ex_i;
        else if (i == 2) ex2 = ex_i;
        else if (i == 3) ex3 = ex_i;
        else if (i == 4) ex4 = ex_i;
        else if (i == 5) ex5 = ex_i;
        else if (i == 6) ex6 = ex_i;
        else ex7 = ex_i;
    }

    // Fast monotone-bracket check matching router_top10_fast_kernel: 5 warp shuffles prove
    // inv == (float)(1.0 / sum_ascending) bit-for-bit on >99.9% of rows.
    double tot = part;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, mask, 32);
    }
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        // Rare (<0.1%) fallback: exact ascending e = 0..255 FP64 sum on lane 0.
        double sum = 0.0;
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const double ex_i = (i == 0) ? ex0 : (i == 1) ? ex1 : (i == 2) ? ex2
                              : (i == 3) ? ex3 : (i == 4) ? ex4 : (i == 5) ? ex5
                              : (i == 6) ? ex6 : ex7;
#pragma unroll 1
            for (int src = 0; src < 32; ++src) {
                const double lane_ex = q4_shfl_double_lane(ex_i, src);
                if (lane == 0) sum += lane_ex;
            }
        }
        inv = __shfl_sync(0xffffffffu, (lane == 0) ? (float) (1.0 / sum) : 0.0f, 0, 32);
    }

    // Exact router_top10.cu:128 expression: (float)(s_ex[e] * inv) with inv as float promoted to double.
    float values[8];
    values[0] = (float) (ex0 * inv);
    values[1] = (float) (ex1 * inv);
    values[2] = (float) (ex2 * inv);
    values[3] = (float) (ex3 * inv);
    values[4] = (float) (ex4 * inv);
    values[5] = (float) (ex5 * inv);
    values[6] = (float) (ex6 * inv);
    values[7] = (float) (ex7 * inv);

    float sel_p = 0.0f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_p = best; sel_eid = expert; }
    }

    // Exact FP64 rank-ordered renorm matching router_top10.cu:182-186.
    double s = 0.0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s += (double) __shfl_sync(0xffffffffu, sel_p, r, 32);
    }
    const double sc = fmax(s, 6.103515625e-05);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = (float) ((double) sel_p / sc);
    }
    return sel_eid;
}

__global__ void __launch_bounds__(32) route_fp64_256x8_t1_agx_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    topk_256x8_warp_exact_fp64<false>(logits, ids, weights, threadIdx.x);
}

__global__ void __launch_bounds__(256) route_fp64_256x8_multi_agx_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ d_active_S, int row_off) {
    const int tk = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
    if (tk >= n_tok) return;
    if (d_active_S != nullptr && (row_off + tk) >= *d_active_S) {
        if (threadIdx.x < 8) {
            ids[static_cast<size_t>(tk) * 8 + threadIdx.x] = -1;
            weights[static_cast<size_t>(tk) * 8 + threadIdx.x] = 0.0f;
        }
        return;
    }
    topk_256x8_warp_exact_fp64<true>(
        logits + static_cast<size_t>(tk) * 256u,
        ids + static_cast<size_t>(tk) * 8u,
        weights + static_cast<size_t>(tk) * 8u,
        threadIdx.x);
}

using strata::kernels::BatchStepMeta;
using strata::kernels::BatchCommitMeta;
using strata::kernels::SlotGdnPtrs;
using strata::kernels::SlotQsaPtrs;
using strata::kernels::InGraphZeroDesc;
using strata::kernels::InGraphZeroRange;

__global__ void __launch_bounds__(256) k_gdn_t2_copy_if_odd(
    float* __restrict__ state, const float* __restrict__ state_alt, const int32_t* __restrict__ parity, size_t n) {
    if (!parity || (*parity & 1) == 0) return;
    const size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        *reinterpret_cast<float4*>(state + i) = *reinterpret_cast<const float4*>(state_alt + i);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) state[k] = state_alt[k];
    }
}

__global__ void __launch_bounds__(256) k_gdn_t2_copy_if_odd_layers(
    float* __restrict__ state, size_t state_stride, const float* __restrict__ state_alt,
    size_t ssm_elems, const int32_t* __restrict__ parity) {
    const size_t layer = blockIdx.y;
    if (!parity || (parity[layer] & 1) == 0) return;
    float* dst = state + layer * state_stride;
    const float* src = state_alt + layer * ssm_elems;
    const size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < ssm_elems) {
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    } else {
        for (size_t k = i; k < ssm_elems && k < i + 4; ++k) dst[k] = src[k];
    }
}

__global__ void __launch_bounds__(256) k_gdn_t2_active_copy_layers(
    const float* __restrict__ src_gdn_state, const float* __restrict__ src_gdn_state_alt,
    const float* __restrict__ src_gdn_conv_alt, const int32_t* __restrict__ parity,
    float* __restrict__ dst_f32_gdn_state, size_t ssm_elems, size_t conv_elems, size_t layer_stride_floats) {
    const size_t layer = blockIdx.y;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layer_stride_floats) return;
    float* dst_row = dst_f32_gdn_state + layer * layer_stride_floats;
    const int par = (parity != nullptr) ? (parity[layer] & 1) : 0;
    if (i < ssm_elems) {
        const float* src_s = (par && src_gdn_state_alt != nullptr)
                                 ? (src_gdn_state_alt + layer * ssm_elems)
                                 : (src_gdn_state + layer * layer_stride_floats);
        dst_row[i] = src_s[i];
    } else {
        const size_t ci = i - ssm_elems;
        if (par && src_gdn_conv_alt != nullptr && ci < conv_elems) {
            dst_row[i] = src_gdn_conv_alt[layer * conv_elems + ci];
        } else {
            dst_row[i] = src_gdn_state[layer * layer_stride_floats + i];
        }
    }
}

__global__ void __launch_bounds__(256) k_ingraph_zero_ranges_u4(
    const InGraphZeroDesc* __restrict__ desc, uint32_t* __restrict__ epoch_done) {
    if (desc == nullptr) return;
    const uint32_t n = desc->n_ranges;
    if (n == 0u) return;
    const uint32_t ep = desc->epoch;
    if (epoch_done != nullptr && ep != 0u && *epoch_done == ep) return;
    const uint32_t tid = (uint32_t) threadIdx.x;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t lim = n <= (uint32_t) strata::kernels::kInGraphZeroMaxRanges ? n : (uint32_t) strata::kernels::kInGraphZeroMaxRanges;
    for (uint32_t r = 0u; r < lim; ++r) {
        const uint64_t addr = desc->ranges[r].ptr;
        const uint32_t len = desc->ranges[r].bytes;
        if (addr == 0ull || len == 0u) continue;
        uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(addr));
        if (((addr | (uint64_t) len) & 15ull) == 0ull) {
            const uint32_t n16 = len >> 4;
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (uint32_t i = tid; i < n16; i += 256u) dst4[i] = z4;
        } else {
            const uint32_t head = (uint32_t) ((16ull - (addr & 15ull)) & 15ull);
            const uint32_t head_clamped = head < len ? head : len;
            for (uint32_t i = tid; i < head_clamped; i += 256u) dst[i] = 0u;
            const uint32_t rem = len - head_clamped;
            const uint32_t n16 = rem >> 4;
            uint4* dst4 = reinterpret_cast<uint4*>(dst + head_clamped);
            for (uint32_t i = tid; i < n16; i += 256u) dst4[i] = z4;
            const uint32_t tail_off = head_clamped + (n16 << 4);
            for (uint32_t i = tail_off + tid; i < len; i += 256u) dst[i] = 0u;
        }
    }
    __syncthreads();
    if (tid == 0u && epoch_done != nullptr && ep != 0u) *epoch_done = ep;
}

__global__ void __launch_bounds__(128) shared_kv_zero_pages_kernel(
    const uint64_t* __restrict__ plane_bases,
    const uint32_t* __restrict__ plane_pbytes,
    uint32_t n_planes_grid,
    uint32_t n_runs,
    int32_t r0p, int32_t r0c, int32_t r1p, int32_t r1c,
    int32_t r2p, int32_t r2c, int32_t r3p, int32_t r3c,
    int32_t r4p, int32_t r4c, int32_t r5p, int32_t r5c,
    int32_t r6p, int32_t r6c, int32_t r7p, int32_t r7c,
    uint32_t n_pt,
    int32_t* pt0, int32_t pv0, int32_t* pt1, int32_t pv1,
    int32_t* pt2, int32_t pv2, int32_t* pt3, int32_t pv3,
    int32_t* pt4, int32_t pv4, int32_t* pt5, int32_t pv5,
    int32_t* pt6, int32_t pv6, int32_t* pt7, int32_t pv7) {
    const uint32_t py = (uint32_t) blockIdx.y;
    const uint32_t rx = (uint32_t) blockIdx.x;
    if (py == n_planes_grid) {
        if (rx == 0u && threadIdx.x == 0u) {
            if (n_pt > 0u && pt0 != nullptr) *pt0 = pv0;
            if (n_pt > 1u && pt1 != nullptr) *pt1 = pv1;
            if (n_pt > 2u && pt2 != nullptr) *pt2 = pv2;
            if (n_pt > 3u && pt3 != nullptr) *pt3 = pv3;
            if (n_pt > 4u && pt4 != nullptr) *pt4 = pv4;
            if (n_pt > 5u && pt5 != nullptr) *pt5 = pv5;
            if (n_pt > 6u && pt6 != nullptr) *pt6 = pv6;
            if (n_pt > 7u && pt7 != nullptr) *pt7 = pv7;
        }
        return;
    }
    if (py > n_planes_grid || rx >= n_runs || plane_bases == nullptr || plane_pbytes == nullptr) return;
    int32_t phys = -1;
    int32_t cnt = 0;
    switch (rx) {
        case 0u: phys = r0p; cnt = r0c; break;
        case 1u: phys = r1p; cnt = r1c; break;
        case 2u: phys = r2p; cnt = r2c; break;
        case 3u: phys = r3p; cnt = r3c; break;
        case 4u: phys = r4p; cnt = r4c; break;
        case 5u: phys = r5p; cnt = r5c; break;
        case 6u: phys = r6p; cnt = r6c; break;
        case 7u: phys = r7p; cnt = r7c; break;
        default: return;
    }
    if (phys < 0 || cnt <= 0) return;
    const uint64_t base = plane_bases[py];
    const uint32_t pb = plane_pbytes[py];
    if (base == 0ull || pb == 0u) return;
    const uint64_t addr = base + (uint64_t) (uint32_t) phys * (uint64_t) pb;
    const uint64_t len = (uint64_t) (uint32_t) cnt * (uint64_t) pb;
    const uint32_t tid = (uint32_t) threadIdx.x;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(addr));
    if (((addr | len) & 15ull) == 0ull) {
        const uint64_t n16 = len >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = (uint64_t) tid; i < n16; i += 128ull) dst4[i] = z4;
    } else {
        const uint32_t head = (uint32_t) ((16ull - (addr & 15ull)) & 15ull);
        const uint64_t head_clamped = (uint64_t) head < len ? (uint64_t) head : len;
        for (uint64_t i = (uint64_t) tid; i < head_clamped; i += 128ull) dst[i] = 0u;
        const uint64_t rem = len - head_clamped;
        const uint64_t n16 = rem >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst + head_clamped);
        for (uint64_t i = (uint64_t) tid; i < n16; i += 128ull) dst4[i] = z4;
        const uint64_t tail_off = head_clamped + (n16 << 4);
        for (uint64_t i = tail_off + (uint64_t) tid; i < len; i += 128ull) dst[i] = 0u;
    }
}

__global__ void dc_save_rows_meta_kernel(const BatchStepMeta* __restrict__ meta,
                                         float* __restrict__ dc_qkv, float* __restrict__ dc_h,
                                         float* __restrict__ dc_gate, float* __restrict__ dc_beta,
                                         float* __restrict__ dc_idx, float* __restrict__ dc_hist,
                                         const float* __restrict__ qkv_L, const float* __restrict__ h_L,
                                         const float* __restrict__ gate_L, const float* __restrict__ beta_L,
                                         const float* __restrict__ idx_L, const float* __restrict__ hist_snap,
                                         long long R, long long gdn0, long long nG_stage, long long qsa0,
                                         long long nQ_stage, long long C, long long HV, long long ID, long long HS,
                                         long long MT, int ple) {
    const int act = meta->active_S;
    if (act <= 0) return;
    const long long hb = meta->hbase;
    const long long qkv_w = act * C;
    const long long gb_w = act * HV;
    const long long idx_w = act * ID;
#ifdef STRATA_Q4_OPT
    const long long total_gdn = meta->gdn_all_pingpong ? 0ll : (nG_stage * (2 * qkv_w + 2 * gb_w));
#else
    const long long total_gdn = nG_stage * (2 * qkv_w + 2 * gb_w);
#endif
    const long long total_qsa = nQ_stage * idx_w;
    const long long total_ple = ple ? (act * HS) : 0;
    const long long total = total_gdn + total_qsa + total_ple;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        if (i < total_gdn) {
            const long long per_g = 2 * qkv_w + 2 * gb_w;
            const long long lgi = i / per_g;
            const long long gi = gdn0 + lgi;
            long long rem = i - lgi * per_g;
            if (rem < qkv_w) {
                dc_qkv[(gi * R + hb) * C + rem] = qkv_L[gi * MT * C + rem];
            } else if ((rem -= qkv_w) < qkv_w) {
                dc_h[(gi * R + hb) * C + rem] = h_L[gi * MT * C + rem];
            } else if ((rem -= qkv_w) < gb_w) {
                dc_gate[(gi * R + hb) * HV + rem] = gate_L[gi * MT * HV + rem];
            } else {
                rem -= gb_w;
                dc_beta[(gi * R + hb) * HV + rem] = beta_L[gi * MT * HV + rem];
            }
        } else if (i < total_gdn + total_qsa) {
            const long long qi_rem = i - total_gdn;
            const long long lqi = qi_rem / idx_w;
            const long long qi = qsa0 + lqi;
            const long long off = qi_rem - lqi * idx_w;
            dc_idx[(qi * R + hb) * ID + off] = idx_L[qi * MT * ID + off];
        } else {
            const long long off = i - total_gdn - total_qsa;
            dc_hist[hb * HS + off] = hist_snap[off];
        }
    }
}

__global__ void copy_tail_snaps_meta_kernel(const BatchStepMeta* __restrict__ meta,
                                            const SlotQsaPtrs* __restrict__ slot_qsa,
                                            float* __restrict__ tail_snap_b, long long nQall, long long qi,
                                            long long ts_floats) {
    const int row = blockIdx.x;
    if (row >= meta->active_S || !meta->row_is_run_head[row]) return;
    const int slot = meta->row_slot[row];
    const float4* src = reinterpret_cast<const float4*>(slot_qsa[slot].idx_tail);
    float4* dst = reinterpret_cast<float4*>(tail_snap_b + ((size_t) slot * nQall + qi) * ts_floats);
    const long long n4 = ts_floats / 4;
    for (long long i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

__global__ void copy_indexed_ple_meta_kernel(float* const* __restrict__ slot_ple_hist,
                                             const float* __restrict__ dc_hist, long long hs,
                                             const int32_t* __restrict__ commitd_base, long long CB,
                                             const BatchCommitMeta* __restrict__ cmeta) {
    const int r = blockIdx.y;
    if (r >= cmeta->n_runs) return;
    const int slot = cmeta->run_slot[r];
    const int idx = commitd_base[(size_t) slot * CB + 1];
    if (idx < 0) return;
    const int first = cmeta->run_first[r];
    const float4* src = reinterpret_cast<const float4*>(dc_hist + ((size_t) cmeta->hbase + first + idx) * hs);
    float4* dst = reinterpret_cast<float4*>(slot_ple_hist[slot]);
    const long long n4 = hs / 4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += (long long) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void copy_mapped_handoff_meta_kernel(float* dst_base, const float* src_base, long long hb_stride,
                                                long long sub_off, long long row_elems,
                                                const BatchStepMeta* __restrict__ meta, int dst_at_hbase) {
    const long long n4 = ((long long) meta->active_S * row_elems) / 4;
    const long long off = (long long) meta->hbase * hb_stride + sub_off;
    float4* dst = reinterpret_cast<float4*>(dst_at_hbase ? (dst_base + off) : dst_base);
    const float4* src = reinterpret_cast<const float4*>(dst_at_hbase ? src_base : (src_base + off));
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// Registered slot table for GDN ping-pong (B-13)
struct GdnPpSlot {
    const float* state_alt_base = nullptr;
    float* conv_alt_base = nullptr;
    int64_t n_layers = 0;
    int64_t ssm_elems = 0;
    int64_t conv_elems = 0;
    uint8_t* host_cur_buf = nullptr;
};
static std::mutex g_gdn_pp_mu;
static std::vector<GdnPpSlot> g_gdn_pp_slots;

// TLS state for fused handoff boundary reset
static thread_local bool g_tls_handoff_pending = false;

}  // namespace

// ---- Dispatchers ----
void ple_postops_meta(const float* projected_key, const float* hidden, const float* value,
                      int row_t, const strata::kernels::BatchStepMeta* meta, float* const* slot_hists,
                      const strata::kernels::PleWeights& w,
                      const strata::kernels::NativePlePostopsBuffers& b, void* stream) {
    if (!stream || !meta || !slot_hists) return;
    constexpr int N = strata::kernels::NG_N_EMBD;
    constexpr int H = strata::kernels::NG_HC;
    constexpr int D = strata::kernels::NG_HC_DIM;
    constexpr float NG_RMS_EPS = strata::kernels::NG_RMS_EPS;
    strata::kernels::native_gr_rms_norm_weighted(projected_key, w.norm_key, b.key, N, H, NG_RMS_EPS, stream);
    strata::kernels::native_gr_rms_norm_weighted(hidden, w.norm_query, b.query, N, H, NG_RMS_EPS, stream);
    auto st = static_cast<cudaStream_t>(stream);
    strata::kernels::ple_gate_agx_kernel<<<H, 512, 0, st>>>(b.key, b.query, b.gate, 1.0f / std::sqrt(float(N)));
    strata::kernels::ple_broadcast_agx_kernel<<<D / 256, 256, 0, st>>>(value, b.gate, b.gated);
    strata::kernels::native_gr_rms_norm_weighted(b.gated, w.norm_conv, b.normalized, N, H, NG_RMS_EPS, stream);
    strata::kernels::conv_residual_meta_kernel<<<D / 256, 256, 0, st>>>(
        meta, slot_hists, row_t, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
}

bool try_ple_postops_meta_batch(const float* projected_key, float* hidden, const float* value,
                                int row_t0, int n_rows, const strata::kernels::BatchStepMeta* meta,
                                float* const* slot_hists, const strata::kernels::PleWeights& w,
                                float* hist_snap, int64_t hs, void* stream) {
    if (!stream || n_rows <= 0 || row_t0 < 0 || !projected_key || !hidden || !value || !meta || !slot_hists ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16) return false;
    constexpr int N = strata::kernels::NG_N_EMBD;
    constexpr int H = strata::kernels::NG_HC;
    constexpr int D = strata::kernels::NG_HC_DIM;
    constexpr int HISTORY = strata::kernels::PLE_CONV_KERNEL - 1;
    constexpr float NG_RMS_EPS = strata::kernels::NG_RMS_EPS;
    if (hist_snap != nullptr && hs != static_cast<int64_t>(HISTORY) * D) return false;
    auto st = static_cast<cudaStream_t>(stream);
    // C-03: 24-CTA coalesced PLE postops strictly sm_89+ gated (regresses sm_86!)
    if (strata::agx::decode_env::ple_postops_fast()) {
        const int max_runs = (row_t0 == 0 && n_rows < strata::kernels::kBatchMaxRuns)
                                 ? n_rows : strata::kernels::kBatchMaxRuns;
        const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(max_runs), 1u);
        strata::kernels::ple_postops_meta_batch_fast_kernel<<<grid, 1024, 0, st>>>(
            projected_key, hidden, value, row_t0, n_rows, meta, slot_hists,
            w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
            hist_snap, static_cast<long long>(hs), N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
        return cudaGetLastError() == cudaSuccess;
    }
    strata::kernels::ple_postops_meta_batch_kernel<<<static_cast<unsigned>(H), 1024, 0, st>>>(
        projected_key, hidden, value, row_t0, n_rows, meta, slot_hists,
        w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
        hist_snap, static_cast<long long>(hs), N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
    return cudaGetLastError() == cudaSuccess;
}

void ple_history_advance_meta(int row_t, const strata::kernels::BatchStepMeta* meta,
                              float* const* slot_hists, const float* normalized, void* stream) {
    if (!meta || !slot_hists || !normalized) return;
    constexpr int NG_HC_DIM = strata::kernels::NG_HC_DIM;
    constexpr int THREADS = 256;
    strata::kernels::history_advance_meta_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(
        row_t, meta, slot_hists, normalized);
}

void ple_hist_snap_meta(int row_t, const strata::kernels::BatchStepMeta* meta,
                        float* const* slot_hists, float* hist_snap, int64_t hs, void* stream) {
    if (!meta || !slot_hists || !hist_snap || (hs & 3) != 0) return;
    const int blocks = static_cast<int>(std::min<int64_t>(64, std::max<int64_t>(1, ((hs / 4) + 255) / 256)));
    strata::kernels::hist_snap_meta_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        row_t, meta, slot_hists, hist_snap, static_cast<long long>(hs));
}

void ple_gather_hybrid_vram_uva_raw(const uint32_t* row_ids, int64_t n_total_rows,
                                    const uint32_t* tag4, const uint8_t* vram_pool,
                                    const uint8_t* host_uva_ple, uint32_t* miss_ring,
                                    uint32_t* miss_head, uint32_t set_mask, uint32_t log2_sets,
                                    uint64_t n_rows, uint32_t rb_dev, uint32_t rb_host,
                                    int fmt_id, float* out_fp32, void* stream) {
    strata::kernels::PleVramCacheDev desc{};
    desc.tag4 = tag4; desc.vram_pool = vram_pool; desc.host_uva_ple = host_uva_ple;
    desc.miss_ring = miss_ring; desc.miss_head = miss_head; desc.set_mask = set_mask;
    desc.log2_sets = log2_sets; desc.n_rows = n_rows; desc.rb_dev = rb_dev;
    desc.rb_host = rb_host;
    desc.fmt = (fmt_id == 0) ? strata::kernels::PleVramFormat::BF16 : strata::kernels::PleVramFormat::Q8_0;
    strata::kernels::ple_gather_hybrid_vram_uva(row_ids, n_total_rows, desc, out_fp32, stream);
}

void ple_install_promoted_raw(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                              const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                              uint8_t* d_vram_pool, uint32_t* d_tag4,
                              uint32_t rb_dev, uint32_t count, void* stream) {
    strata::kernels::ple_install_promoted(d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4,
                                          d_vram_pool, d_tag4, rb_dev, count, stream);
}

bool try_route_and_plan_256x8_fp64(const float* logits, int32_t* ids, float* weights, int n_tok,
                                   const int32_t* res_layer, const uint8_t* cache_base,
                                   const unsigned long long* slot_off, long long blob,
                                   int32_t* plan, long long capx, void* stream,
                                   uint32_t* plan_err, const int32_t* d_active_S, int row_off) {
    if (!strata::agx::decode_env::exact_fp64_warp_router()) return false;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob; (void) plan; (void) capx; (void) plan_err;
    if (!logits || !ids || !weights || n_tok <= 0) return false;
    auto st = static_cast<cudaStream_t>(stream);
    if (n_tok == 1 && d_active_S == nullptr) {
        route_fp64_256x8_t1_agx_kernel<<<1, 32, 0, st>>>(logits, ids, weights);
    } else {
        const unsigned gy = static_cast<unsigned>((n_tok + 7) / 8);
        route_fp64_256x8_multi_agx_kernel<<<gy, dim3(32, n_tok < 8 ? n_tok : 8), 0, st>>>(
            logits, ids, weights, n_tok, d_active_S, row_off);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_resident_plan_fast_agx(const int32_t*, int, int, const int32_t*, int, const uint8_t*,
                                const unsigned long long*, long long, int32_t*, long long,
                                uint32_t*, uint32_t, uint32_t*, int, void*) {
    return false;  // Delegates cleanly to upstream v0.2.37 resident_plan when STRATA_RESIDENT_PLAN_FAST=0
}

void gdn_conv_l2_meta_agx(const strata::kernels::BatchStepMeta*, const strata::kernels::SlotGdnPtrs*,
                          const float*, const float*, float*, int, int, float, bool, int, int, void*, int) {}
void gdn_step_norm_meta_agx(const strata::kernels::BatchStepMeta*, const strata::kernels::SlotGdnPtrs*,
                            const float*, int, const float*, const float*, const float*, const float*,
                            float, float*, int, int, const int32_t*, int, void*, void*, int, int) {}
bool gdn_commit_layers_meta_agx(const strata::kernels::BatchCommitMeta*, const strata::kernels::SlotGdnPtrs*,
                                int, int64_t, int64_t, int64_t, const float*, const float*, const float*,
                                const float*, const int32_t*, int64_t, int, int, int, int, int, void*, int) {
    return false;
}
bool try_gdn_ab_occ16_agx(const float*, int, const float*, const float*, int, int, float*, float*, void*) {
    return false;
}

void ingraph_zero_ranges_agx(const strata::kernels::InGraphZeroDesc* d_desc,
                             uint32_t* d_epoch_done, void* stream) {
    if (!d_desc) return;
    k_ingraph_zero_ranges_u4<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_desc, d_epoch_done);
}

void gdn_state_t2_sync_to_primary_agx(float* state, const float* state_alt, int32_t* parity,
                                      int64_t ssm_elems, void* stream) {
    if (!state || !state_alt || !parity || ssm_elems <= 0) return;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(256, (ssm_elems + 255) / 256));
    k_gdn_t2_copy_if_odd<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        state, state_alt, parity, ssm_elems);
}

void gdn_state_t2_sync_to_primary_layers_agx(float* state, int64_t state_stride,
                                             const float* state_alt, int64_t ssm_elems,
                                             int32_t* parity, int64_t n_layers, void* stream) {
    if (!state || !state_alt || !parity || ssm_elems <= 0 || n_layers <= 0) return;
    const unsigned bx = static_cast<unsigned>(std::min<int64_t>(128, (ssm_elems + 255) / 256));
    k_gdn_t2_copy_if_odd_layers<<<dim3(bx, static_cast<unsigned>(n_layers)), 256, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        state, state_stride, state_alt, ssm_elems, parity);
}

void gdn_state_t2_active_copy_agx(const float* src_gdn_state, const float* src_gdn_state_alt,
                                  const int32_t* parity, float* dst_f32_gdn_state,
                                  int64_t n_layers, int64_t ssm_elems,
                                  int64_t layer_stride_floats, void* stream) {
    if (!src_gdn_state || !src_gdn_state_alt || !parity || !dst_f32_gdn_state || n_layers <= 0) return;
    const unsigned bx = static_cast<unsigned>(std::min<int64_t>(128, (layer_stride_floats + 255) / 256));
    k_gdn_t2_active_copy_layers<<<dim3(bx, static_cast<unsigned>(n_layers)), 256, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        src_gdn_state, src_gdn_state_alt, nullptr, parity, dst_f32_gdn_state,
        static_cast<size_t>(ssm_elems), 0u, static_cast<size_t>(layer_stride_floats));
}

static __device__ uint32_t g_dec_handoff_pack_counters[64];

static __device__ __forceinline__ float4 dh_unpack4_fp16(uint2 p, float scale) {
    __half2 h01, h23;
    memcpy(&h01, &p.x, sizeof(h01));
    memcpy(&h23, &p.y, sizeof(h23));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(f01.x * scale, f01.y * scale, f23.x * scale, f23.y * scale);
}

static __device__ __forceinline__ uint2 dh_pack4_fp16(float4 v, float inv_s) {
    const __half2 h01 = __float22half2_rn(make_float2(v.x * inv_s, v.y * inv_s));
    const __half2 h23 = __float22half2_rn(make_float2(v.z * inv_s, v.w * inv_s));
    uint32_t u01 = 0, u23 = 0;
    memcpy(&u01, &h01, sizeof(u01));
    memcpy(&u23, &h23, sizeof(u23));
    return make_uint2(u01, u23);
}

static __device__ __forceinline__ void dh_compute_pow2_scale(float amax, float& scale, float& inv_scale) {
    if (!isfinite(amax) || amax == 0.0f || (amax >= 1.0f && amax <= 32768.0f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    const int e = (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127;
    int k = e - 14;
    if (k < -120) k = -120;
    if (k > 120) k = 120;
    scale = __uint_as_float((uint32_t) (k + 127) << 23);
    inv_scale = __uint_as_float((uint32_t) (-k + 127) << 23);
}

void gdn_pingpong_register_slot_agx(const float* state_alt_base, float* conv_alt_base,
                                    int64_t n_layers, int64_t ssm_elems, int64_t conv_elems,
                                    uint8_t* host_cur_buf) {
    std::lock_guard<std::mutex> lk(g_gdn_pp_mu);
    for (auto& e : g_gdn_pp_slots) {
        if (e.state_alt_base == state_alt_base) {
            e.conv_alt_base = conv_alt_base; e.n_layers = n_layers;
            e.ssm_elems = ssm_elems; e.conv_elems = conv_elems; e.host_cur_buf = host_cur_buf;
            return;
        }
    }
    g_gdn_pp_slots.push_back(GdnPpSlot{state_alt_base, conv_alt_base, n_layers, ssm_elems, conv_elems, host_cur_buf});
}

void gdn_pingpong_unregister_slot_agx(const float* state_alt_base) {
    std::lock_guard<std::mutex> lk(g_gdn_pp_mu);
    g_gdn_pp_slots.erase(
        std::remove_if(g_gdn_pp_slots.begin(), g_gdn_pp_slots.end(),
                       [&](const GdnPpSlot& e) { return e.state_alt_base == state_alt_base; }),
        g_gdn_pp_slots.end());
}

void copy_mapped_handoff_meta_agx(float* dst, const float* src, int64_t hb_stride, int64_t sub_off,
                                  int64_t row_elems, const strata::kernels::BatchStepMeta* meta,
                                  bool dst_at_hbase, void* stream) {
    if (!dst || !src || !meta || row_elems <= 0) return;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(128, (row_elems + 255) / 256));
    copy_mapped_handoff_meta_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, static_cast<long long>(hb_stride), static_cast<long long>(sub_off),
        static_cast<long long>(row_elems), meta, dst_at_hbase);
}

void reset_tls_handoff_state_agx() { g_tls_handoff_pending = false; }

void dc_save_rows_meta_agx(const strata::kernels::BatchStepMeta* meta, float* dc_qkv, float* dc_h,
                           float* dc_gate, float* dc_beta, float* dc_idx, float* dc_hist,
                           const float* qkv_L, const float* h_L, const float* gate_L,
                           const float* beta_L, const float* idx_L, const float* hist_snap,
                           int64_t R, int64_t gdn0, int64_t nG_stage, int64_t qsa0,
                           int64_t nQ_stage, int64_t C, int64_t HV, int64_t ID, int64_t HS,
                           int64_t MT, bool ple, void* stream) {
    if (!meta) return;
    dc_save_rows_meta_kernel<<<dim3(16, 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        meta, dc_qkv, dc_h, dc_gate, dc_beta, dc_idx, dc_hist,
        qkv_L, h_L, gate_L, beta_L, idx_L, hist_snap,
        R, gdn0, nG_stage, qsa0, nQ_stage, C, HV, ID, HS, MT, ple);
}

void copy_tail_snaps_meta_agx(const strata::kernels::BatchStepMeta* meta,
                              const strata::kernels::SlotQsaPtrs* slot_qsa, float* tail_snap_b,
                              int64_t nQall, int64_t qi, int64_t ts_floats, int cap_S,
                              void* stream) {
    if (!meta || !slot_qsa || !tail_snap_b || cap_S <= 0) return;
    const unsigned bx = static_cast<unsigned>(std::min<int64_t>(64, (ts_floats + 255) / 256));
    copy_tail_snaps_meta_kernel<<<dim3(bx, static_cast<unsigned>(cap_S)), 256, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        meta, slot_qsa, tail_snap_b, nQall, qi, ts_floats);
}

void copy_indexed_ple_meta_agx(float* const* slot_ple_hist, const float* dc_hist, int64_t hs,
                               const int32_t* commitd_base, int64_t CB,
                               const strata::kernels::BatchCommitMeta* cmeta, int cap_runs,
                               void* stream) {
    if (!slot_ple_hist || !dc_hist || !commitd_base || !cmeta || cap_runs <= 0) return;
    const unsigned bx = static_cast<unsigned>(std::min<int64_t>(64, (hs + 255) / 256));
    copy_indexed_ple_meta_kernel<<<dim3(bx, static_cast<unsigned>(cap_runs)), 256, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        slot_ple_hist, dc_hist, hs, commitd_base, CB, cmeta);
}

void mtp_select_wide_ctrl_agx(const float*, int64_t, const int32_t*, float*, int32_t*,
                              const strata::kernels::MtpWideSelectCtrl*, int, int, void*, const float*) {}
void mtp_gather_R_meta_agx(float*, float*, const strata::kernels::MtpBatchMeta*, int, int, int64_t, void*) {}

// Pow2-scaled FP16/BF16/Q8_0 decode handoff kernels & launchers (B-09)
namespace {
struct DecHandoffLayout {
    int64_t n_embd = 0, r_elems = 0, bo_elems = 0, inj_elems = 0;
    int64_t r_sc_off = 0, bo_off = 0, bo_sc_off = 0, inj_off = 0, row_bytes = 0;
};
inline DecHandoffLayout dec_handoff_layout(int64_t N, int64_t HC, int mode) noexcept {
    auto a16 = [](int64_t v) noexcept -> int64_t { return (v + 15ll) & ~15ll; };
    DecHandoffLayout l{};
    l.n_embd = N; l.r_elems = HC * N; l.bo_elems = N; l.inj_elems = HC;
    if (mode == 2) {
        l.r_sc_off = a16(l.r_elems);
        l.bo_off = a16(l.r_sc_off + (l.r_elems / 32ll) * 4ll);
        l.bo_sc_off = a16(l.bo_off + l.bo_elems);
        l.inj_off = a16(l.bo_sc_off + (l.bo_elems / 32ll) * 4ll);
        l.row_bytes = a16(l.inj_off + l.inj_elems * 4ll);
    } else {
        l.bo_off = a16(l.r_elems * 2ll);
        l.inj_off = a16(l.bo_off + l.bo_elems * 2ll);
        l.r_sc_off = a16(l.inj_off + l.inj_elems * 4ll);
        l.row_bytes = a16(l.r_sc_off + (HC + 1ll) * 4ll);
    }
    return l;
}
inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "agx verify_kernels: %s: %s\n", what, cudaGetErrorString(e));
    }
}
// For N=2048 (n4=512, 256 threads/CTA), each thread holds its 2x float4 in 8 registers for a single global read.
__device__ __forceinline__ void dh_bf16_pack_rows(
    uint8_t* dst_base, const float* __restrict__ R, const float* __restrict__ bo,
    const float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    __shared__ float s_wmax[8];
    __shared__ float s_inv_s;
    const uint32_t hc = (uint32_t) lay.inj_elems;
    const uint32_t n_vecs_per_row = hc + 1u;
    const uint32_t total_vecs = (uint32_t) active_rows * n_vecs_per_row;
    const uint32_t n4 = (uint32_t) (lay.n_embd >> 2);
    const uint32_t tid_b = threadIdx.x;
    const uint32_t lane = tid_b & 31u;
    const uint32_t warp = tid_b >> 5;
    const float4* R4 = reinterpret_cast<const float4*>(R);
    const float4* B4 = reinterpret_cast<const float4*>(bo);

    for (uint32_t v_idx = blockIdx.x; v_idx < total_vecs; v_idx += gridDim.x) {
        const uint32_t row = v_idx / n_vecs_per_row;
        const uint32_t vs = v_idx - row * n_vecs_per_row;
        uint8_t* rp = dst_base + (size_t) row * (size_t) lay.row_bytes;
        const float4* src4 = (vs < hc) ? (R4 + ((size_t) row * hc + vs) * n4) : (B4 + (size_t) row * n4);
        uint2* dst2 = (vs < hc) ? (reinterpret_cast<uint2*>(rp) + (size_t) vs * n4)
                                : reinterpret_cast<uint2*>(rp + lay.bo_off);

        float a = 0.0f;
        float4 reg0{}, reg1{};
        if (n4 == 512u) {
            reg0 = src4[tid_b];
            reg1 = src4[tid_b + 256u];
            a = fmaxf(fmaxf(fabsf(reg0.x), fabsf(reg0.y)), fmaxf(fabsf(reg0.z), fabsf(reg0.w)));
            a = fmaxf(a, fmaxf(fmaxf(fabsf(reg1.x), fabsf(reg1.y)), fmaxf(fabsf(reg1.z), fabsf(reg1.w))));
        } else {
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                const float4 v = src4[i];
                a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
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
                dh_compute_pow2_scale(b, sc, inv_sc);
                reinterpret_cast<float*>(rp + lay.r_sc_off)[vs] = sc;
                s_inv_s = inv_sc;
            }
        }
        __syncthreads();
        const float inv_s = s_inv_s;
        if (n4 == 512u) {
            dst2[tid_b] = dh_pack4_fp16(reg0, inv_s);
            dst2[tid_b + 256u] = dh_pack4_fp16(reg1, inv_s);
        } else {
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                dst2[i] = dh_pack4_fp16(src4[i], inv_s);
            }
        }
        __syncthreads();
    }
    const uint32_t tid = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = (uint32_t) gridDim.x * blockDim.x;
    const uint32_t total_inj = (uint32_t) active_rows * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        reinterpret_cast<float*>(dst_base + (size_t) row * (size_t) lay.row_bytes + lay.inj_off)[c] = inj2[j];
    }
}

__device__ __forceinline__ void dh_bf16_unpack_rows(
    const uint8_t* src_base, float* __restrict__ R, float* __restrict__ bo,
    float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    const uint32_t n4 = (uint32_t) (lay.n_embd >> 2);
    const uint32_t r4 = (uint32_t) (lay.r_elems >> 2);
    const uint32_t bo4 = (uint32_t) (lay.bo_elems >> 2);
    const uint32_t rb4 = r4 + bo4;
    const uint32_t total_rb4 = (uint32_t) active_rows * rb4;
    const uint32_t hc = (uint32_t) lay.inj_elems;
    const uint32_t tid = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = (uint32_t) gridDim.x * blockDim.x;
    float4* R4 = reinterpret_cast<float4*>(R);
    float4* B4 = reinterpret_cast<float4*>(bo);
    for (uint32_t idx = tid; idx < total_rb4; idx += stride) {
        const uint32_t row = idx / rb4;
        const uint32_t loc = idx - row * rb4;
        const uint8_t* rp = src_base + (size_t) row * (size_t) lay.row_bytes;
        const float* sc = reinterpret_cast<const float*>(rp + lay.r_sc_off);
        if (loc < r4) {
            const uint32_t vs = loc / n4;
            R4[(size_t) row * r4 + loc] = dh_unpack4_fp16(reinterpret_cast<const uint2*>(rp)[loc], sc[vs]);
        } else {
            const uint32_t b4 = loc - r4;
            B4[(size_t) row * bo4 + b4] = dh_unpack4_fp16(reinterpret_cast<const uint2*>(rp + lay.bo_off)[b4], sc[hc]);
        }
    }
    const uint32_t total_inj = (uint32_t) active_rows * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        inj2[j] = reinterpret_cast<const float*>(src_base + (size_t) row * (size_t) lay.row_bytes + lay.inj_off)[c];
    }
}

__device__ __forceinline__ void dh_q8_pack_rows(
    uint8_t* dst_base, const float* __restrict__ R, const float* __restrict__ bo,
    const float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    const uint32_t r_blks = (uint32_t) (lay.r_elems >> 5);
    const uint32_t bo_blks = (uint32_t) (lay.bo_elems >> 5);
    const uint32_t rb_blks = r_blks + bo_blks;
    const uint32_t total_blks = (uint32_t) active_rows * rb_blks;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_g = ((uint32_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t n_warps = ((uint32_t) gridDim.x * blockDim.x) >> 5;
    for (uint32_t b = warp_g; b < total_blks; b += n_warps) {
        const uint32_t row = b / rb_blks;
        const uint32_t lb = b - row * rb_blks;
        uint8_t* rp = dst_base + (size_t) row * (size_t) lay.row_bytes;
        const float* src_blk;
        uint32_t* qs_dst;
        float* sc_dst;
        if (lb < r_blks) {
            src_blk = R + ((size_t) row * r_blks + lb) * 32u;
            qs_dst = reinterpret_cast<uint32_t*>(rp) + lb * 8u;
            sc_dst = reinterpret_cast<float*>(rp + lay.r_sc_off) + lb;
        } else {
            const uint32_t bb = lb - r_blks;
            src_blk = bo + ((size_t) row * bo_blks + bb) * 32u;
            qs_dst = reinterpret_cast<uint32_t*>(rp + lay.bo_off) + bb * 8u;
            sc_dst = reinterpret_cast<float*>(rp + lay.bo_sc_off) + bb;
        }
        const float v = src_blk[lane];
        float a = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        const float d = isfinite(a) ? (a * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
        if ((lane & 3u) == 0u) {
            qs_dst[lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0u) *sc_dst = d;
    }
    const uint32_t tid = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = (uint32_t) gridDim.x * blockDim.x;
    const uint32_t hc = (uint32_t) lay.inj_elems;
    const uint32_t total_inj = (uint32_t) active_rows * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        reinterpret_cast<float*>(dst_base + (size_t) row * (size_t) lay.row_bytes + lay.inj_off)[c] = inj2[j];
    }
}

__device__ __forceinline__ void dh_q8_unpack_rows(
    const uint8_t* src_base, float* __restrict__ R, float* __restrict__ bo,
    float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    const uint32_t r4 = (uint32_t) (lay.r_elems >> 2);
    const uint32_t bo4 = (uint32_t) (lay.bo_elems >> 2);
    const uint32_t rb4 = r4 + bo4;
    const uint32_t total_rb4 = (uint32_t) active_rows * rb4;
    const uint32_t tid = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = (uint32_t) gridDim.x * blockDim.x;
    float4* R4 = reinterpret_cast<float4*>(R);
    float4* B4 = reinterpret_cast<float4*>(bo);
    for (uint32_t idx = tid; idx < total_rb4; idx += stride) {
        const uint32_t row = idx / rb4;
        const uint32_t loc = idx - row * rb4;
        const uint8_t* rp = src_base + (size_t) row * (size_t) lay.row_bytes;
        uint32_t packed;
        float d;
        if (loc < r4) {
            packed = reinterpret_cast<const uint32_t*>(rp)[loc];
            d = reinterpret_cast<const float*>(rp + lay.r_sc_off)[loc >> 3];
            R4[(size_t) row * r4 + loc] = make_float4(
                d * (float) (int8_t) (packed & 0xffu),
                d * (float) (int8_t) ((packed >> 8) & 0xffu),
                d * (float) (int8_t) ((packed >> 16) & 0xffu),
                d * (float) (int8_t) ((packed >> 24) & 0xffu));
        } else {
            const uint32_t b4 = loc - r4;
            packed = reinterpret_cast<const uint32_t*>(rp + lay.bo_off)[b4];
            d = reinterpret_cast<const float*>(rp + lay.bo_sc_off)[b4 >> 3];
            B4[(size_t) row * bo4 + b4] = make_float4(
                d * (float) (int8_t) (packed & 0xffu),
                d * (float) (int8_t) ((packed >> 8) & 0xffu),
                d * (float) (int8_t) ((packed >> 16) & 0xffu),
                d * (float) (int8_t) ((packed >> 24) & 0xffu));
        }
    }
    const uint32_t hc = (uint32_t) lay.inj_elems;
    const uint32_t total_inj = (uint32_t) active_rows * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        inj2[j] = reinterpret_cast<const float*>(src_base + (size_t) row * (size_t) lay.row_bytes + lay.inj_off)[c];
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) handoff_pack_compressed_kernel(
    uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows, DecHandoffLayout lay,
    const float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj2,
    const BatchStepMeta* __restrict__ meta, uint32_t* d_seq, uint32_t counter_slot) {
    const int64_t r0 = meta != nullptr ? (int64_t) meta->hbase : hrow0;
    const int active = meta != nullptr ? meta->active_S : n_rows;
    if (active > 0) {
        uint8_t* dst = hand_base + (size_t) r0 * (size_t) hb_bytes;
        if constexpr (MODE == 2) dh_q8_pack_rows(dst, R, bo, inj2, active, lay);
        else dh_bf16_pack_rows(dst, R, bo, inj2, active, lay);
    }
    if (d_seq != nullptr) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t* ctr = &g_dec_handoff_pack_counters[counter_slot & 63u];
            if (atomicAdd(ctr, 1u) == gridDim.x - 1u) {
                atomicExch(ctr, 0u);
                __threadfence_system();
                *(volatile uint32_t*) d_seq = *(volatile uint32_t*) d_seq + 1u;
                __threadfence_system();
            }
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) handoff_unpack_compressed_kernel(
    const uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows, DecHandoffLayout lay,
    float* __restrict__ R, float* __restrict__ bo, float* __restrict__ inj2,
    const BatchStepMeta* __restrict__ meta) {
    const int64_t r0 = meta != nullptr ? (int64_t) meta->hbase : hrow0;
    const int active = meta != nullptr ? meta->active_S : n_rows;
    if (active <= 0) return;
    const uint8_t* src = hand_base + (size_t) r0 * (size_t) hb_bytes;
    if constexpr (MODE == 2) dh_q8_unpack_rows(src, R, bo, inj2, active, lay);
    else dh_bf16_unpack_rows(src, R, bo, inj2, active, lay);
}

template <int MODE>
__global__ void __launch_bounds__(256) handoff_publish_compressed_kernel(
    uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows, DecHandoffLayout lay,
    const float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj2,
    uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop) {
    if (n_rows > 0) {
        uint8_t* dst = hand_base + (size_t) hrow0 * (size_t) hb_bytes;
        if constexpr (MODE == 2) dh_q8_pack_rows(dst, R, bo, inj2, n_rows, lay);
        else dh_bf16_pack_rows(dst, R, bo, inj2, n_rows, lay);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1u) {
            atomicExch(counter, 0u);
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) handoff_publish_u64_compressed_kernel(
    uint8_t* dst0, uint8_t* dst1, int64_t hb_bytes, int64_t hrow0, int n_rows, DecHandoffLayout lay,
    const float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj2,
    uint32_t* counter, uint64_t* flag, const volatile uint64_t* pub_seq, const volatile uint32_t* drop) {
    const uint64_t seq = *pub_seq;
    if (n_rows > 0) {
        uint8_t* dst = ((seq & 1ull) ? dst1 : dst0) + (size_t) hrow0 * (size_t) hb_bytes;
        if constexpr (MODE == 2) dh_q8_pack_rows(dst, R, bo, inj2, n_rows, lay);
        else dh_bf16_pack_rows(dst, R, bo, inj2, n_rows, lay);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1u) {
            atomicExch(counter, 0u);
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {
                *(volatile uint64_t*) flag = seq;
                __threadfence_system();
            }
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) handoff_consume_u64_compressed_kernel(
    const uint8_t* src0, const uint8_t* src1, int64_t hb_bytes, int64_t hrow0, int n_rows, DecHandoffLayout lay,
    float* __restrict__ R, float* __restrict__ bo, float* __restrict__ inj2,
    const volatile uint64_t* wait_seq) {
    if (n_rows <= 0) return;
    const uint64_t seq = *wait_seq;
    const uint8_t* src = ((seq & 1ull) ? src1 : src0) + (size_t) hrow0 * (size_t) hb_bytes;
    if constexpr (MODE == 2) dh_q8_unpack_rows(src, R, bo, inj2, n_rows, lay);
    else dh_bf16_unpack_rows(src, R, bo, inj2, n_rows, lay);
}
}  // namespace

void handoff_pack_compressed_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows, int64_t N, int64_t HC,
                             int mode, const float* R, const float* bo, const float* inj2,
                             const BatchStepMeta* meta, uint32_t* d_seq, void* stream) {
    if (!hand_base || !R || !bo || !inj2 || N <= 0 || (N & 31) != 0 || HC <= 0 || (mode != 1 && mode != 2)) {
        std::fprintf(stderr, "handoff_pack_compressed: invalid arguments\n");
        std::exit(1);
    }
    const DecHandoffLayout lay = dec_handoff_layout(N, HC, mode);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        std::fprintf(stderr, "handoff_pack_compressed: layout overflow or alignment error\n");
        std::exit(1);
    }
    const uint32_t slot = d_seq ? (uint32_t) ((((uintptr_t) d_seq >> 2) ^ ((uintptr_t) d_seq >> 12)) & 63u) : 0u;
    constexpr int kBlocks = 64;
    if (mode == 2) {
        handoff_pack_compressed_kernel<2><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, meta, d_seq, slot);
    } else {
        handoff_pack_compressed_kernel<1><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, meta, d_seq, slot);
    }
    check("handoff_pack_compressed");
}

void handoff_unpack_compressed_agx(const void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows, int64_t N,
                               int64_t HC, int mode, float* R, float* bo, float* inj2,
                               const BatchStepMeta* meta, void* stream) {
    if (!hand_base || !R || !bo || !inj2 || N <= 0 || (N & 31) != 0 || HC <= 0 || (mode != 1 && mode != 2)) {
        std::fprintf(stderr, "handoff_unpack_compressed: invalid arguments\n");
        std::exit(1);
    }
    const DecHandoffLayout lay = dec_handoff_layout(N, HC, mode);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        std::fprintf(stderr, "handoff_unpack_compressed: layout overflow or alignment error\n");
        std::exit(1);
    }
    constexpr int kBlocks = 64;
    if (mode == 2) {
        handoff_unpack_compressed_kernel<2><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, meta);
    } else {
        handoff_unpack_compressed_kernel<1><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, meta);
    }
    check("handoff_unpack_compressed");
}

void handoff_publish_compressed_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows, int64_t N, int64_t HC,
                                int mode, const float* R, const float* bo, const float* inj2,
                                uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    if (!hand_base || !R || !bo || !inj2 || !counter || !flag || N <= 0 || (N & 31) != 0 || HC <= 0 ||
        (mode != 1 && mode != 2)) {
        std::fprintf(stderr, "handoff_publish_compressed: invalid arguments\n");
        std::exit(1);
    }
    const DecHandoffLayout lay = dec_handoff_layout(N, HC, mode);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        std::fprintf(stderr, "handoff_publish_compressed: layout overflow or alignment error\n");
        std::exit(1);
    }
    constexpr int kBlocks = 64;
    if (mode == 2) {
        handoff_publish_compressed_kernel<2><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, counter, flag, drop);
    } else {
        handoff_publish_compressed_kernel<1><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, counter, flag, drop);
    }
    check("handoff_publish_compressed");
}

void handoff_publish_u64_compressed_agx(void* dst0, void* dst1, int64_t hb_floats, int64_t hrow0, int n_rows, int64_t N,
                                    int64_t HC, int mode, const float* R, const float* bo, const float* inj2,
                                    uint32_t* counter, uint64_t* flag, const uint64_t* pub_seq, void* stream,
                                    const uint32_t* drop) {
    if (!dst0 || !dst1 || !R || !bo || !inj2 || !counter || !flag || !pub_seq || N <= 0 || (N & 31) != 0 || HC <= 0 ||
        (mode != 1 && mode != 2)) {
        std::fprintf(stderr, "handoff_publish_u64_compressed: invalid arguments\n");
        std::exit(1);
    }
    const DecHandoffLayout lay = dec_handoff_layout(N, HC, mode);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        std::fprintf(stderr, "handoff_publish_u64_compressed: layout overflow or alignment error\n");
        std::exit(1);
    }
    constexpr int kBlocks = 64;
    if (mode == 2) {
        handoff_publish_u64_compressed_kernel<2><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(dst0), static_cast<uint8_t*>(dst1), hb_bytes, hrow0, n_rows, lay,
            R, bo, inj2, counter, flag, pub_seq, drop);
    } else {
        handoff_publish_u64_compressed_kernel<1><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<uint8_t*>(dst0), static_cast<uint8_t*>(dst1), hb_bytes, hrow0, n_rows, lay,
            R, bo, inj2, counter, flag, pub_seq, drop);
    }
    check("handoff_publish_u64_compressed");
}

void handoff_consume_u64_compressed_agx(const void* src0, const void* src1, int64_t hb_floats, int64_t hrow0, int n_rows,
                                    int64_t N, int64_t HC, int mode, float* R, float* bo, float* inj2,
                                    const uint64_t* wait_seq, void* stream) {
    if (!src0 || !src1 || !R || !bo || !inj2 || !wait_seq || N <= 0 || (N & 31) != 0 || HC <= 0 ||
        (mode != 1 && mode != 2)) {
        std::fprintf(stderr, "handoff_consume_u64_compressed: invalid arguments\n");
        std::exit(1);
    }
    const DecHandoffLayout lay = dec_handoff_layout(N, HC, mode);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        std::fprintf(stderr, "handoff_consume_u64_compressed: layout overflow or alignment error\n");
        std::exit(1);
    }
    constexpr int kBlocks = 64;
    if (mode == 2) {
        handoff_consume_u64_compressed_kernel<2><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(src0), static_cast<const uint8_t*>(src1), hb_bytes, hrow0, n_rows, lay,
            R, bo, inj2, wait_seq);
    } else {
        handoff_consume_u64_compressed_kernel<1><<<kBlocks, 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(src0), static_cast<const uint8_t*>(src1), hb_bytes, hrow0, n_rows, lay,
            R, bo, inj2, wait_seq);
    }
    check("handoff_consume_u64_compressed");
}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
