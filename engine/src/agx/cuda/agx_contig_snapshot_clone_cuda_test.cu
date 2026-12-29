// src/agx/cuda/agx_contig_snapshot_clone_cuda_test.cu - Single-GPU CUDA parity, odd-tail dual-canary,
// immutability, latency/GB/s benchmark, and 0-ULP decoupled M-RoPE verification.
//
// Safe for single-GPU execution on RTX 4090 / RTX 3090 (peak VRAM <= 750 MiB, clean stream teardown).

#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CUDA_CHECK(expr)                                                                       \
    do {                                                                                       \
        const cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n",                                \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                 \
            ++g_failures;                                                                      \
            return;                                                                            \
        }                                                                                      \
    } while (0)

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

// =================================================================================================
// Suite 1: Odd-Tail & Unaligned Pointer Dual-Canary Diff-Test (1->1, 1->4, 1->12, 1->23)
// =================================================================================================
void test_odd_tail_dual_canary(int dev, cudaStream_t stream) {
    constexpr size_t kCanaryBytes = 4096;
    constexpr uint8_t kCanaryByte = 0xA5;
    const uint64_t sizes[] = {
        1, 3, 4, 7, 15, 16, 17, 31,
        144,          // WS-12 v2 INT8 1 row
        144 * 37,     // WS-12 v2 INT8 odd row count
        512,          // idx_dead
        1536,         // idx_tail
        4099,         // odd 4KB+3
        65541,        // 64KB+5
    };
    const int n_regs = static_cast<int>(sizeof(sizes) / sizeof(sizes[0]));
    const size_t align_offsets[] = {0, 1, 4, 7, 12};

    for (bool stream_st : {false, true}) {
        for (int fanout : {1, 4, 12, 23}) {
            for (size_t unalign_off : align_offsets) {
                // Only run full unaligned sweep for fanout 1 & 15 (keeps sanitizer fast!).
                if (unalign_off != 0 && fanout != 1 && fanout != 12) continue;

                std::vector<std::vector<uint8_t>> h_src(static_cast<size_t>(n_regs));
                std::vector<uint8_t*> d_src(static_cast<size_t>(n_regs), nullptr);
                std::vector<std::vector<uint8_t*>> d_dst_raw(static_cast<size_t>(n_regs),
                                                             std::vector<uint8_t*>(static_cast<size_t>(fanout), nullptr));

                std::vector<strata::agx::ContigCopyRegion> regs(static_cast<size_t>(n_regs));
                for (int r = 0; r < n_regs; ++r) {
                    const size_t n = static_cast<size_t>(sizes[r]);
                    h_src[static_cast<size_t>(r)].resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        h_src[static_cast<size_t>(r)][i] = static_cast<uint8_t>((r * 37 + i * 13 + fanout * 5 + 11) & 0xFF);
                    }
                    CUDA_CHECK(cudaMalloc(&d_src[static_cast<size_t>(r)], n + unalign_off));
                    CUDA_CHECK(cudaMemcpyAsync(d_src[static_cast<size_t>(r)] + unalign_off,
                                               h_src[static_cast<size_t>(r)].data(),
                                               n, cudaMemcpyHostToDevice, stream));
                    regs[static_cast<size_t>(r)].src = d_src[static_cast<size_t>(r)] + unalign_off;
                    regs[static_cast<size_t>(r)].bytes = sizes[r];

                    const size_t total_dst = kCanaryBytes + unalign_off + n + kCanaryBytes;
                    for (int f = 0; f < fanout; ++f) {
                        CUDA_CHECK(cudaMalloc(&d_dst_raw[static_cast<size_t>(r)][static_cast<size_t>(f)], total_dst));
                        CUDA_CHECK(cudaMemsetAsync(d_dst_raw[static_cast<size_t>(r)][static_cast<size_t>(f)],
                                                   kCanaryByte, total_dst, stream));
                        regs[static_cast<size_t>(r)].dsts[f] =
                            d_dst_raw[static_cast<size_t>(r)][static_cast<size_t>(f)] + kCanaryBytes + unalign_off;
                    }
                }

                const bool ok = strata::agx::cuda::contig_snapshot_multicast_copy_cuda(
                    regs.data(), n_regs, fanout, stream_st, dev, stream);
                EXPECT_TRUE(ok);
                CUDA_CHECK(cudaStreamSynchronize(stream));

                int mismatches = 0;
                int canary_corrupt = 0;
                for (int r = 0; r < n_regs; ++r) {
                    const size_t n = static_cast<size_t>(sizes[r]);
                    const size_t total_dst = kCanaryBytes + unalign_off + n + kCanaryBytes;
                    std::vector<uint8_t> h_got(total_dst);
                    for (int f = 0; f < fanout; ++f) {
                        CUDA_CHECK(cudaMemcpy(h_got.data(),
                                              d_dst_raw[static_cast<size_t>(r)][static_cast<size_t>(f)],
                                              total_dst, cudaMemcpyDeviceToHost));
                        // Leading canary + offset padding.
                        for (size_t i = 0; i < kCanaryBytes + unalign_off; ++i) {
                            if (h_got[i] != kCanaryByte) ++canary_corrupt;
                        }
                        // Exact payload memcmp == 0!
                        if (std::memcmp(h_got.data() + kCanaryBytes + unalign_off,
                                        h_src[static_cast<size_t>(r)].data(), n) != 0) {
                            ++mismatches;
                        }
                        // Trailing canary.
                        for (size_t i = kCanaryBytes + unalign_off + n; i < total_dst; ++i) {
                            if (h_got[i] != kCanaryByte) ++canary_corrupt;
                        }
                    }
                }
                EXPECT_TRUE(mismatches == 0);
                EXPECT_TRUE(canary_corrupt == 0);

                for (int r = 0; r < n_regs; ++r) {
                    for (int f = 0; f < fanout; ++f) (void) cudaFree(d_dst_raw[static_cast<size_t>(r)][static_cast<size_t>(f)]);
                    (void) cudaFree(d_src[static_cast<size_t>(r)]);
                }
            }
        }
    }
    std::printf("  [OK] Suite 1: Odd-tail + unaligned dual-canary (1..65541 B, fanout 1/4/12/23, std+cs) -> 0 mismatches, 0 canary corruption\n");
}

// =================================================================================================
// Suite 1b: Async Descriptor-Ring Wrap-Around Stress Test (#666 Finding #1)
//   Fire 12 (> kRing=8) back-to-back async 1->12 multicast waves with 12 completely distinct
//   source & destination buffer sets on ONE stream and ZERO intermediate cudaStreamSynchronize,
//   then sync once and assert memcmp == 0 across all 144 destinations!
// =================================================================================================
void test_async_ring_wraparound_12waves(int dev, cudaStream_t stream) {
    constexpr int kWaves = 12;
    constexpr int kFanout = 12;
    constexpr int kRegs = 4;
    const uint64_t sizes[kRegs] = {144ULL * 19ULL, 4099ULL, 16384ULL, 512ULL};

    std::vector<std::vector<std::vector<uint8_t>>> h_src(kWaves, std::vector<std::vector<uint8_t>>(kRegs));
    std::vector<std::vector<uint8_t*>> d_src(kWaves, std::vector<uint8_t*>(kRegs, nullptr));
    std::vector<std::vector<std::vector<uint8_t*>>> d_dst(
        kWaves, std::vector<std::vector<uint8_t*>>(kRegs, std::vector<uint8_t*>(kFanout, nullptr)));
    std::vector<std::vector<strata::agx::ContigCopyRegion>> wave_regs(
        kWaves, std::vector<strata::agx::ContigCopyRegion>(kRegs));

    for (int w = 0; w < kWaves; ++w) {
        for (int r = 0; r < kRegs; ++r) {
            const size_t n = static_cast<size_t>(sizes[r]);
            h_src[w][r].resize(n);
            for (size_t i = 0; i < n; ++i) {
                h_src[w][r][i] = static_cast<uint8_t>(((w + 1) * 53u + (r + 1) * 19u + i * 7u) & 0xFFu);
            }
            CUDA_CHECK(cudaMalloc(&d_src[w][r], n));
            CUDA_CHECK(cudaMemcpyAsync(d_src[w][r], h_src[w][r].data(), n, cudaMemcpyHostToDevice, stream));
            wave_regs[w][r].src = d_src[w][r];
            wave_regs[w][r].bytes = sizes[r];
            for (int f = 0; f < kFanout; ++f) {
                CUDA_CHECK(cudaMalloc(&d_dst[w][r][f], n));
                CUDA_CHECK(cudaMemsetAsync(d_dst[w][r][f], 0xCC, n, stream));
                wave_regs[w][r].dsts[f] = d_dst[w][r][f];
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Fire ALL 12 waves back-to-back asynchronously with ZERO intermediate stream sync!
    for (int w = 0; w < kWaves; ++w) {
        const bool ok = strata::agx::cuda::contig_snapshot_multicast_copy_cuda(
            wave_regs[w].data(), kRegs, kFanout, /*use_streaming_store=*/(w & 1) != 0, dev, stream);
        EXPECT_TRUE(ok);
    }
    // Single sync after all 12 async waves have completed.
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int mismatches = 0;
    for (int w = 0; w < kWaves; ++w) {
        for (int r = 0; r < kRegs; ++r) {
            const size_t n = static_cast<size_t>(sizes[r]);
            std::vector<uint8_t> h_got(n);
            for (int f = 0; f < kFanout; ++f) {
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst[w][r][f], n, cudaMemcpyDeviceToHost));
                if (std::memcmp(h_got.data(), h_src[w][r].data(), n) != 0) ++mismatches;
            }
        }
    }
    EXPECT_TRUE(mismatches == 0);

    for (int w = 0; w < kWaves; ++w) {
        for (int r = 0; r < kRegs; ++r) {
            for (int f = 0; f < kFanout; ++f) (void) cudaFree(d_dst[w][r][f]);
            (void) cudaFree(d_src[w][r]);
        }
    }
    std::printf("  [OK] Suite 1b: 12 back-to-back async 1->12 waves (> kRing=8, 0 mid-syncs) -> 0 mismatches across 144 dsts!\n");
}

// =================================================================================================
// Suite 2: Realistic Stage-2 Layout (3 QSA Q4_0 + WS-12 v2 144B + 9 GDN + ple + 4B block_pos),
//          Parent/Sibling Immutability, & Multicast Latency/GB/s Benchmark (<= 700 MiB VRAM!)
// =================================================================================================
void test_stage2_multicast_immutability_and_bench(int dev, cudaStream_t stream, bool quick) {
    // Stage-2 (12 layers = 3 QSA + 9 GDN) at 4K prefix:
    //   9 GDN states: ~19.7 MiB
    //   ple_hist: 4096 B
    //   3 QSA layers @ 4096 cells:
    //     k_q4 (2 * 144 B/cell * 4096 = 1,179,648 B)
    //     v_q4 (1,179,648 B)
    //     idx_pooled WS-12 v2 INT8 (1025 * 144 B = 147,600 B)
    //     idx_tail (1536 B), idx_dead (512 B), idx_block_pos (4 B)
    //   Total per slot @ 4K = ~26.7 MiB -> 1 src + 23 dsts = 24 * 26.7 MiB = ~640 MiB <= 750 MiB!
    const int64_t prefix = 4096;
    const uint64_t gdn_bytes = 9ULL * (2129920ULL + 98304ULL);  // 20,054,016 B (~19.1 MiB)
    const uint64_t ple_bytes = 4096ULL;
    const uint64_t kv_bytes  = static_cast<uint64_t>(prefix) * 2ULL * 144ULL;  // 1,179,648 B
    const uint64_t idx_bytes = static_cast<uint64_t>(prefix / 4 + 1) * 144ULL; // 147,600 B
    const uint64_t tail_bytes = 3ULL * 128ULL * 4ULL;
    const uint64_t dead_bytes = 128ULL * 4ULL;
    const uint64_t bpos_bytes = 4ULL;

    std::vector<uint64_t> reg_sizes;
    reg_sizes.push_back(gdn_bytes);
    reg_sizes.push_back(ple_bytes);
    for (int l = 0; l < 3; ++l) {
        reg_sizes.push_back(kv_bytes);
        reg_sizes.push_back(kv_bytes);
        reg_sizes.push_back(idx_bytes);
        reg_sizes.push_back(tail_bytes);
        reg_sizes.push_back(dead_bytes);
        reg_sizes.push_back(bpos_bytes);
    }
    const int n_regs = static_cast<int>(reg_sizes.size());  // 20 regions

    strata::agx::ContigSlabLayout lay{};
    EXPECT_TRUE(strata::agx::contig_compute_slab_layout(reg_sizes.data(), n_regs, lay));
    const int max_fanout = quick ? 12 : 23;

    // Allocate 1 immutable parent slab + max_fanout child slabs.
    void* d_parent = nullptr;
    CUDA_CHECK(cudaMalloc(&d_parent, static_cast<size_t>(lay.total_bytes)));
    std::vector<uint8_t> h_parent(static_cast<size_t>(lay.total_bytes));
    for (size_t i = 0; i < h_parent.size(); ++i) {
        h_parent[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_parent, h_parent.data(), h_parent.size(), cudaMemcpyHostToDevice, stream));

    std::vector<void*> d_children(static_cast<size_t>(max_fanout), nullptr);
    for (int f = 0; f < max_fanout; ++f) {
        CUDA_CHECK(cudaMalloc(&d_children[static_cast<size_t>(f)], static_cast<size_t>(lay.total_bytes)));
        CUDA_CHECK(cudaMemsetAsync(d_children[static_cast<size_t>(f)], 0xEE, static_cast<size_t>(lay.total_bytes), stream));
    }

    uint64_t payload_bytes = 0;
    for (uint64_t s : reg_sizes) payload_bytes += s;

    std::vector<int> fanouts = quick ? std::vector<int>{1, 4, 12} : std::vector<int>{1, 4, 12, 23};
    for (int fanout : fanouts) {
        std::vector<strata::agx::ContigCopyRegion> regs(static_cast<size_t>(n_regs));
        for (int r = 0; r < n_regs; ++r) {
            regs[static_cast<size_t>(r)].src = static_cast<const uint8_t*>(d_parent) + lay.offsets[r];
            regs[static_cast<size_t>(r)].bytes = lay.sizes[r];
            for (int f = 0; f < fanout; ++f) {
                regs[static_cast<size_t>(r)].dsts[f] = static_cast<uint8_t*>(d_children[static_cast<size_t>(f)]) + lay.offsets[r];
            }
        }
        for (bool stream_st : {false, true}) {
            // Warmup + correctness check on first run.
            EXPECT_TRUE(strata::agx::cuda::contig_snapshot_multicast_copy_cuda(
                regs.data(), n_regs, fanout, stream_st, dev, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (stream_st && fanout == fanouts.back()) {
                // Verify memcmp == 0 across ALL children & ALL regions!
                std::vector<uint8_t> h_child(static_cast<size_t>(lay.total_bytes));
                for (int f = 0; f < fanout; ++f) {
                    CUDA_CHECK(cudaMemcpy(h_child.data(), d_children[static_cast<size_t>(f)],
                                          h_child.size(), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < n_regs; ++r) {
                        const int cmp = std::memcmp(h_child.data() + lay.offsets[r],
                                                    h_parent.data() + lay.offsets[r],
                                                    static_cast<size_t>(lay.sizes[r]));
                        EXPECT_TRUE(cmp == 0);
                    }
                }
                // Mutate ALL children -> verify immutable parent is untouched (`memcmp == 0`)!
                for (int f = 0; f < fanout; ++f) {
                    CUDA_CHECK(cudaMemsetAsync(d_children[static_cast<size_t>(f)], 0x33 + f,
                                               static_cast<size_t>(lay.total_bytes), stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint8_t> h_parent_after(h_parent.size());
                CUDA_CHECK(cudaMemcpy(h_parent_after.data(), d_parent, h_parent.size(), cudaMemcpyDeviceToHost));
                EXPECT_TRUE(std::memcmp(h_parent_after.data(), h_parent.data(), h_parent.size()) == 0);
            }

            // Timing benchmark (skip long loops in --quick sanitizer mode).
            if (!quick) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                CUDA_CHECK(cudaEventCreate(&ev0));
                CUDA_CHECK(cudaEventCreate(&ev1));
                constexpr int kIters = 20;
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int it = 0; it < kIters; ++it) {
                    EXPECT_TRUE(strata::agx::cuda::contig_snapshot_multicast_copy_cuda(
                        regs.data(), n_regs, fanout, stream_st, dev, stream));
                }
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
                const double logical_bytes = static_cast<double>(payload_bytes) * static_cast<double>(fanout) * 2.0;
                const double dram_bytes = static_cast<double>(payload_bytes) * static_cast<double>(fanout + 1);
                const double gbps_logical = (logical_bytes / (us * 1e-6)) / 1e9;
                const double gbps_dram    = (dram_bytes / (us * 1e-6)) / 1e9;
                std::printf("  [BENCH] Stage2-4K 1->%2d (%s): %.1f us | logical=%.1f GB/s | dram=%.1f GB/s (%.2f MiB/slot)\n",
                            fanout, stream_st ? "st.cs" : "std  ", us, gbps_logical, gbps_dram,
                            static_cast<double>(payload_bytes) / 1048576.0);
                (void) cudaEventDestroy(ev0);
                (void) cudaEventDestroy(ev1);
            }
        }
    }

    for (void* p : d_children) (void) cudaFree(p);
    (void) cudaFree(d_parent);
    std::printf("  [OK] Suite 2: Stage-2 20-region layout (3 QSA Q4_0 + WS-12 v2 144B + 9 GDN + 4B block_pos) memcmp==0 & immutability PASS\n");
}

// =================================================================================================
// Suite 3: 0-ULP GPU Bit-Exact Proof for STRATA_MROPE_DECOUPLED_PREFILL=1
//   (a) Q/K RoPE (native_rope_apply) at post-image decode cells vs full d_mrope table
//   (b) QSA Indexer k_idx (WS-12 v2 INT8 144B AND FP32 512B) vs full d_mrope table
// =================================================================================================
void test_mrope_decoupled_0ulp_gpu(int dev, cudaStream_t stream, bool quick) {
    constexpr int64_t kMaxCells = 2048;
    constexpr int64_t kPromptN  = 1000;  // 10 text + 920 image_pad (40x23) + 70 text -> delta = -880
    constexpr int32_t kDelta    = -880;
    constexpr int kDecodeSteps  = 16;    // cells 1000..1015 -> completes 4 QSA blocks (250..253)!

    // Build full host M-RoPE table.
    std::vector<int32_t> h_mrope(static_cast<size_t>(kMaxCells) * 3u, 0);
    auto put = [&](int64_t c, int32_t t, int32_t h, int32_t w) {
        h_mrope[static_cast<size_t>(c) * 3u + 0u] = t;
        h_mrope[static_cast<size_t>(c) * 3u + 1u] = h;
        h_mrope[static_cast<size_t>(c) * 3u + 2u] = w;
    };
    int32_t p = 0;
    for (int64_t c = 0; c < 10; ++c) { put(c, p, p, p); ++p; }
    for (int64_t j = 0; j < 920; ++j) { put(10 + j, p, p + static_cast<int32_t>(j / 40), p + static_cast<int32_t>(j % 40)); }
    p += 40;
    for (int64_t c = 930; c < kMaxCells; ++c) { put(c, p, p, p); ++p; }
    EXPECT_TRUE(h_mrope[static_cast<size_t>(kPromptN) * 3u] == static_cast<int32_t>(kPromptN + kDelta));

    int32_t* d_mrope_full = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mrope_full, h_mrope.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_mrope_full, h_mrope.data(), h_mrope.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    // ---- (a) QSA Indexer k_idx 0-ULP parity (BOTH WS-12 v2 INT8 and FP32!) ----
    constexpr int kD = 128, kR = 4, kRot = 64;
    constexpr int64_t kPooledRows = kMaxCells / kR + 1;
    strata::kernels::QsaShapes shapes{};
    shapes.idx_dim = kD;
    shapes.idx_block = kR;
    shapes.n_rot = kRot;
    strata::kernels::RopeScaling scaling{};
    scaling.freq_base = 10000000.0;

    std::vector<float> h_raw(static_cast<size_t>(kDecodeSteps) * kD);
    std::vector<float> h_gamma(kD);
    std::vector<float> h_dead(kD);
    std::vector<int32_t> h_pos(kDecodeSteps);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.3f;
    for (int i = 0; i < kD; ++i) {
        h_gamma[static_cast<size_t>(i)] = 0.8f + 0.01f * static_cast<float>(i);
        h_dead[static_cast<size_t>(i)]  = std::cos(static_cast<float>(i) * 0.23f);
    }
    for (int s = 0; s < kDecodeSteps; ++s) h_pos[static_cast<size_t>(s)] = static_cast<int32_t>(kPromptN + s);

    float *d_raw = nullptr, *d_gamma = nullptr;
    int32_t* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    for (int zs_mode : {0, 1}) {
        const size_t row_bytes = (zs_mode == 1) ? 144u : (kD * sizeof(float));
        const size_t pooled_bytes = static_cast<size_t>(kPooledRows) * row_bytes;
        float *d_tail_ref = nullptr, *d_dead_ref = nullptr, *d_pool_ref = nullptr;
        float *d_tail_dec = nullptr, *d_dead_dec = nullptr, *d_pool_dec = nullptr;
        int32_t *d_bpos_ref = nullptr, *d_bpos_dec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tail_ref, (kR - 1) * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dead_ref, kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pool_ref, pooled_bytes));
        CUDA_CHECK(cudaMalloc(&d_bpos_ref, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tail_dec, (kR - 1) * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dead_dec, kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pool_dec, pooled_bytes));
        CUDA_CHECK(cudaMalloc(&d_bpos_dec, sizeof(int32_t)));

        CUDA_CHECK(cudaMemsetAsync(d_tail_ref, 0, (kR - 1) * kD * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pool_ref, 0, pooled_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_bpos_ref, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dead_ref, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaMemsetAsync(d_tail_dec, 0, (kR - 1) * kD * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pool_dec, 0, pooled_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_bpos_dec, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dead_dec, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));

        strata::kernels::QsaIndexerBuffers bref{d_tail_ref, d_dead_ref, d_pool_ref, d_bpos_ref};
        strata::kernels::QsaIndexerBuffers bdec{d_tail_dec, d_dead_dec, d_pool_dec, d_bpos_dec};

        if (zs_mode == 1) {
            set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "1");
            strata::agx::reset_env_for_tests();
            strata::agx::cuda::qsa_zs_register_inplace(d_pool_ref, kPooledRows, dev, 1);
            strata::agx::cuda::qsa_zs_register_inplace(d_pool_dec, kPooledRows, dev, 1);
        } else {
            set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "0");
            strata::agx::reset_env_for_tests();
        }

        // Reference run: global d_mrope_full, STRATA_MROPE_DECOUPLED_PREFILL=0.
        set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
        strata::agx::reset_env_for_tests();
        strata::kernels::mrope_table_set(d_mrope_full);
        strata::kernels::native_qsa_indexer_append_steps(
            d_raw, d_pos, 1, kDecodeSteps, 0, d_gamma, 1e-6f, bref, shapes, kMaxCells, scaling, stream);

        // Decoupled run: global mrope_table=nullptr, STRATA_MROPE_DECOUPLED_PREFILL=1, slot delta = -880!
        strata::kernels::mrope_table_set(nullptr);
        set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
        strata::agx::reset_env_for_tests();
        strata::agx::mrope_decoupled_register_pooled_slot_agx(d_pool_dec, 5, dev);
        strata::agx::mrope_decoupled_set_slot_delta_agx(5, kDelta);
        strata::kernels::native_qsa_indexer_append_steps(
            d_raw, d_pos, 1, kDecodeSteps, 0, d_gamma, 1e-6f, bdec, shapes, kMaxCells, scaling, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Compare ENTIRE pooled buffer + block_pos bit-for-bit (`memcmp == 0`)!
        std::vector<uint8_t> h_pool_ref(pooled_bytes), h_pool_dec(pooled_bytes);
        int32_t bpos_ref = -1, bpos_dec = -1;
        CUDA_CHECK(cudaMemcpy(h_pool_ref.data(), d_pool_ref, pooled_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pool_dec.data(), d_pool_dec, pooled_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bpos_ref, d_bpos_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bpos_dec, d_bpos_dec, sizeof(int32_t), cudaMemcpyDeviceToHost));

        EXPECT_TRUE(std::memcmp(h_pool_ref.data(), h_pool_dec.data(), pooled_bytes) == 0);
        EXPECT_TRUE(bpos_ref == bpos_dec);
        EXPECT_TRUE(bpos_dec == 1012);  // last completed block cell = 4 * 253 = 1012 (NOT 1012 - 880!)

        // ---- (a2) !strict_ok 3D boundary-block 0-ULP parity (cell 931 completes block 232 starting at 3D cell 928!) ----
        constexpr int32_t kBoundaryCell = 928;
        constexpr int32_t kBoundaryStart = 931;  // 1 text token after <|image_pad|> -> completes block 232 + 233..235
        std::vector<int32_t> h_pos_bnd(kDecodeSteps);
        for (int s = 0; s < kDecodeSteps; ++s) h_pos_bnd[static_cast<size_t>(s)] = kBoundaryStart + s;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_bnd.data(), h_pos_bnd.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_tail_ref, 0, (kR - 1) * kD * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pool_ref, 0, pooled_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_bpos_ref, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_tail_dec, 0, (kR - 1) * kD * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pool_dec, 0, pooled_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_bpos_dec, 0, sizeof(int32_t), stream));

        set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
        strata::agx::reset_env_for_tests();
        strata::kernels::mrope_table_set(d_mrope_full);
        strata::kernels::native_qsa_indexer_append_steps(
            d_raw, d_pos, 1, kDecodeSteps, 0, d_gamma, 1e-6f, bref, shapes, kMaxCells, scaling, stream);

        strata::kernels::mrope_table_set(nullptr);
        set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
        strata::agx::reset_env_for_tests();
        strata::agx::mrope_decoupled_set_slot_delta_agx(5, kDelta);
        strata::agx::mrope_decoupled_set_slot_boundary_agx(
            5, kBoundaryCell,
            h_mrope[static_cast<size_t>(kBoundaryCell) * 3u + 0u],
            h_mrope[static_cast<size_t>(kBoundaryCell) * 3u + 1u],
            h_mrope[static_cast<size_t>(kBoundaryCell) * 3u + 2u]);
        strata::kernels::native_qsa_indexer_append_steps(
            d_raw, d_pos, 1, kDecodeSteps, 0, d_gamma, 1e-6f, bdec, shapes, kMaxCells, scaling, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpy(h_pool_ref.data(), d_pool_ref, pooled_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pool_dec.data(), d_pool_dec, pooled_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bpos_ref, d_bpos_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bpos_dec, d_bpos_dec, sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(std::memcmp(h_pool_ref.data(), h_pool_dec.data(), pooled_bytes) == 0);
        EXPECT_TRUE(bpos_ref == bpos_dec);
        strata::agx::mrope_decoupled_set_slot_boundary_agx(5, -1, 0, 0, 0);
        // Restore d_pos for next zs_mode iteration.
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        strata::agx::mrope_decoupled_unregister_pooled_agx(d_pool_dec);
        if (zs_mode == 1) {
            strata::agx::cuda::qsa_zs_unregister_inplace(d_pool_ref);
            strata::agx::cuda::qsa_zs_unregister_inplace(d_pool_dec);
        }
        (void) cudaFree(d_tail_ref); (void) cudaFree(d_dead_ref); (void) cudaFree(d_pool_ref); (void) cudaFree(d_bpos_ref);
        (void) cudaFree(d_tail_dec); (void) cudaFree(d_dead_dec); (void) cudaFree(d_pool_dec); (void) cudaFree(d_bpos_dec);
    }

    // ---- (b) Q/K RoPE 0-ULP parity (native_rope_f32_head_positions) ----
    constexpr int kHeadDim = 256, kNHead = 16;
    const size_t q_elems = static_cast<size_t>(kDecodeSteps) * kNHead * kHeadDim;
    std::vector<float> h_q(q_elems);
    for (size_t i = 0; i < q_elems; ++i) h_q[i] = std::cos(static_cast<float>(i) * 0.07f);
    std::vector<int32_t> h_pos_cell(static_cast<size_t>(kDecodeSteps) * kNHead);
    std::vector<int32_t> h_pos_dec(static_cast<size_t>(kDecodeSteps) * kNHead);
    for (int s = 0; s < kDecodeSteps; ++s) {
        for (int h = 0; h < kNHead; ++h) {
            h_pos_cell[static_cast<size_t>(s) * kNHead + h] = static_cast<int32_t>(kPromptN + s);
            h_pos_dec[static_cast<size_t>(s) * kNHead + h]  = static_cast<int32_t>(kPromptN + s + kDelta);
        }
    }
    float *d_q_ref = nullptr, *d_q_dec = nullptr;
    int32_t *d_pcell = nullptr, *d_pdec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_ref, q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_dec, q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pcell, h_pos_cell.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pdec, h_pos_dec.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_q_ref, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_q_dec, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pcell, h_pos_cell.data(), h_pos_cell.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pdec, h_pos_dec.data(), h_pos_dec.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // Reference: full d_mrope_full table + cell indices.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
    strata::agx::reset_env_for_tests();
    strata::kernels::mrope_table_set(d_mrope_full);
    strata::kernels::native_rope_apply(d_q_ref, d_q_ref, kDecodeSteps * kNHead, kHeadDim, kRot, scaling, d_pcell, stream);

    // Decoupled: mrope_table == nullptr + (cell + delta) positions!
    strata::kernels::mrope_table_set(nullptr);
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
    strata::agx::reset_env_for_tests();
    strata::kernels::native_rope_apply(d_q_dec, d_q_dec, kDecodeSteps * kNHead, kHeadDim, kRot, scaling, d_pdec, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_q_ref(q_elems), h_q_dec(q_elems);
    CUDA_CHECK(cudaMemcpy(h_q_ref.data(), d_q_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_q_dec.data(), d_q_dec, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::memcmp(h_q_ref.data(), h_q_dec.data(), q_elems * sizeof(float)) == 0);

    // ---- (c) Boundary-Block 3D M-RoPE 0-ULP parity (`1` trailing text token after <|image_pad|>) ----
    // Prompt ends at cell 931 (last image_pad = 929 -> trailing boundary block starts at cell 928,
    // which has 3D t=10, h=32, w=38!). Decode steps [931..946] complete boundary block b=232 at pos=931
    // AND post-image blocks b=233..236 using mtab==nullptr + mapped boundary 3D record (0 graph recapture!).
    {
        constexpr int64_t kBndPromptN = 931;
        constexpr int32_t kBndCell = 928;
        constexpr int kBndSteps = 16;
        std::vector<int32_t> h_bpos(kBndSteps);
        for (int s = 0; s < kBndSteps; ++s) h_bpos[static_cast<size_t>(s)] = static_cast<int32_t>(kBndPromptN + s);
        int32_t* d_bpos_arr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bpos_arr, h_bpos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_bpos_arr, h_bpos.data(), h_bpos.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        const int32_t bt = h_mrope[static_cast<size_t>(kBndCell) * 3u + 0u];
        const int32_t bh = h_mrope[static_cast<size_t>(kBndCell) * 3u + 1u];
        const int32_t bw = h_mrope[static_cast<size_t>(kBndCell) * 3u + 2u];
        EXPECT_TRUE(bt != bh && bh != bw);  // genuinely 3D image coordinate!

        for (int zs_mode : {0, 1}) {
            const size_t row_bytes = (zs_mode == 1) ? 144u : (kD * sizeof(float));
            const size_t pooled_bytes = static_cast<size_t>(kPooledRows) * row_bytes;
            float *d_tr = nullptr, *d_dr = nullptr, *d_pr = nullptr;
            float *d_td = nullptr, *d_dd = nullptr, *d_pd = nullptr;
            int32_t *d_br = nullptr, *d_bd = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tr, (kR - 1) * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dr, kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pr, pooled_bytes));
            CUDA_CHECK(cudaMalloc(&d_br, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_td, (kR - 1) * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dd, kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pd, pooled_bytes));
            CUDA_CHECK(cudaMalloc(&d_bd, sizeof(int32_t)));
            // Seed identical pre-existing tail[0..2] (from prefill cells 928, 929, 930)!
            CUDA_CHECK(cudaMemcpyAsync(d_tr, d_raw, (kR - 1) * kD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_td, d_raw, (kR - 1) * kD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_pr, 0, pooled_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_pd, 0, pooled_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_br, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_bd, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemcpyAsync(d_dr, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_dd, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));

            strata::kernels::QsaIndexerBuffers bref{d_tr, d_dr, d_pr, d_br};
            strata::kernels::QsaIndexerBuffers bdec{d_td, d_dd, d_pd, d_bd};
            if (zs_mode == 1) {
                set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "1");
                strata::agx::reset_env_for_tests();
                strata::agx::cuda::qsa_zs_register_inplace(d_pr, kPooledRows, dev, 1);
                strata::agx::cuda::qsa_zs_register_inplace(d_pd, kPooledRows, dev, 1);
            } else {
                set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "0");
                strata::agx::reset_env_for_tests();
            }

            set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
            strata::agx::reset_env_for_tests();
            strata::kernels::mrope_table_set(d_mrope_full);
            strata::kernels::native_qsa_indexer_append_steps(
                d_raw, d_bpos_arr, 1, kBndSteps, 0, d_gamma, 1e-6f, bref, shapes, kMaxCells, scaling, stream);

            strata::kernels::mrope_table_set(nullptr);
            set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
            strata::agx::reset_env_for_tests();
            strata::agx::mrope_decoupled_register_pooled_slot_agx(d_pd, 6, dev);
            strata::agx::mrope_decoupled_set_slot_delta_agx(6, kDelta);
            strata::agx::mrope_decoupled_set_slot_boundary_agx(6, kBndCell, bt, bh, bw);
            strata::kernels::native_qsa_indexer_append_steps(
                d_raw, d_bpos_arr, 1, kBndSteps, 0, d_gamma, 1e-6f, bdec, shapes, kMaxCells, scaling, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> hpr(pooled_bytes), hpd(pooled_bytes);
            CUDA_CHECK(cudaMemcpy(hpr.data(), d_pr, pooled_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hpd.data(), d_pd, pooled_bytes, cudaMemcpyDeviceToHost));
            EXPECT_TRUE(std::memcmp(hpr.data(), hpd.data(), pooled_bytes) == 0);

            strata::agx::mrope_decoupled_unregister_pooled_agx(d_pd);
            if (zs_mode == 1) {
                strata::agx::cuda::qsa_zs_unregister_inplace(d_pr);
                strata::agx::cuda::qsa_zs_unregister_inplace(d_pd);
            }
            (void) cudaFree(d_tr); (void) cudaFree(d_dr); (void) cudaFree(d_pr); (void) cudaFree(d_br);
            (void) cudaFree(d_td); (void) cudaFree(d_dd); (void) cudaFree(d_pd); (void) cudaFree(d_bd);
        }
        (void) cudaFree(d_bpos_arr);
    }

    // ---- (d) 20-Iter Pre-Captured CUDA Graph Multi-Replay with Local-VRAM Slot Deltas & Boundaries ----
    // Captures ONE graph with mtab == nullptr reading per-device local-VRAM `d_dev_slot_deltas[dev]`,
    // then replays 20 times toggling `delta: 0 -> -142 -> 0 -> -85` and `boundary_cell: -1 -> 8 -> -1`,
    // proving 0-ULP `memcmp == 0` coherence on EVERY replay without recapturing the graph!
    {
        constexpr int kGSteps = 12;  // positions 8..19 -> blocks b=2 (cell 8), b=3 (cell 12), b=4 (cell 16)
        constexpr int kGSlot  = 7;
        std::vector<int32_t> h_gpos(kGSteps);
        for (int s = 0; s < kGSteps; ++s) h_gpos[static_cast<size_t>(s)] = 8 + s;
        int32_t* d_gpos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gpos, h_gpos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_gpos, h_gpos.data(), h_gpos.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        const size_t row_bytes = 144u;  // WS-12 v2 INT8
        const size_t pooled_bytes = static_cast<size_t>(kPooledRows) * row_bytes;
        float *d_tr = nullptr, *d_dr = nullptr, *d_pr = nullptr;
        float *d_td = nullptr, *d_dd = nullptr, *d_pd = nullptr;
        int32_t *d_br = nullptr, *d_bd = nullptr;
        int32_t *d_mt_iter = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tr, (kR - 1) * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dr, kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pr, pooled_bytes));
        CUDA_CHECK(cudaMalloc(&d_br, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_td, (kR - 1) * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dd, kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pd, pooled_bytes));
        CUDA_CHECK(cudaMalloc(&d_bd, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mt_iter, h_mrope.size() * sizeof(int32_t)));

        set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "1");
        set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
        strata::agx::reset_env_for_tests();
        strata::agx::cuda::qsa_zs_register_inplace(d_pr, kPooledRows, dev, 1);
        strata::agx::cuda::qsa_zs_register_inplace(d_pd, kPooledRows, dev, 1);
        strata::agx::mrope_decoupled_register_pooled_slot_agx(d_pd, kGSlot, dev);
        strata::agx::mrope_decoupled_set_slot_delta_agx(kGSlot, 0);

        strata::kernels::QsaIndexerBuffers bref{d_tr, d_dr, d_pr, d_br};
        strata::kernels::QsaIndexerBuffers bdec{d_td, d_dd, d_pd, d_bd};

        // Capture ONE reusable CUDA Graph for `bdec` with `mtab == nullptr` under Global mode!
        strata::kernels::mrope_table_set(nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t cap_g = nullptr;
        cudaGraphExec_t cap_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        strata::kernels::native_qsa_indexer_append_steps(
            d_raw, d_gpos, 1, kGSteps, 0, d_gamma, 1e-6f, bdec, shapes, kMaxCells, scaling, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &cap_g));
        CUDA_CHECK(cudaGraphInstantiate(&cap_exec, cap_g, nullptr, nullptr, 0));

        const int32_t deltas[4]  = {0, -142, 0, -85};
        const int32_t bcells[4]  = {-1, 8, -1, 8};
        const int32_t b3d[4][3]  = {{0, 0, 0}, {5, 19, 27}, {0, 0, 0}, {11, 41, 13}};
        std::vector<int32_t> h_mt_iter(h_mrope.size(), 0);
        std::vector<uint8_t> hpr(pooled_bytes), hpd(pooled_bytes);

        const int n_replays = quick ? 4 : 20;
        for (int it = 0; it < n_replays; ++it) {
            const int pat = it & 3;
            const int32_t cur_delta = deltas[pat];
            const int32_t cur_bcell = bcells[pat];
            for (int64_t c = 0; c < kMaxCells; ++c) {
                const int32_t v = static_cast<int32_t>(c + cur_delta);
                h_mt_iter[static_cast<size_t>(c) * 3u + 0u] = v;
                h_mt_iter[static_cast<size_t>(c) * 3u + 1u] = v;
                h_mt_iter[static_cast<size_t>(c) * 3u + 2u] = v;
            }
            if (cur_bcell >= 0) {
                h_mt_iter[static_cast<size_t>(cur_bcell) * 3u + 0u] = b3d[pat][0];
                h_mt_iter[static_cast<size_t>(cur_bcell) * 3u + 1u] = b3d[pat][1];
                h_mt_iter[static_cast<size_t>(cur_bcell) * 3u + 2u] = b3d[pat][2];
            }

            CUDA_CHECK(cudaMemsetAsync(d_tr, 0, (kR - 1) * kD * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_td, 0, (kR - 1) * kD * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_pr, 0, pooled_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_pd, 0, pooled_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_br, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_bd, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemcpyAsync(d_dr, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_dd, h_dead.data(), kD * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_mt_iter, h_mt_iter.data(), h_mt_iter.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));

            // Reference with explicit global table for this iteration's (delta, boundary):
            set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
            strata::agx::reset_env_for_tests();
            strata::kernels::mrope_table_set(d_mt_iter);
            strata::kernels::native_qsa_indexer_append_steps(
                d_raw, d_gpos, 1, kGSteps, 0, d_gamma, 1e-6f, bref, shapes, kMaxCells, scaling, stream);

            // Replay SAME pre-captured graph after updating per-device local-VRAM slot record!
            strata::kernels::mrope_table_set(nullptr);
            set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
            strata::agx::reset_env_for_tests();
            strata::agx::mrope_decoupled_set_slot_delta_agx(kGSlot, cur_delta);
            strata::agx::mrope_decoupled_set_slot_boundary_agx(
                kGSlot, cur_bcell, b3d[pat][0], b3d[pat][1], b3d[pat][2]);
            CUDA_CHECK(cudaGraphLaunch(cap_exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            CUDA_CHECK(cudaMemcpy(hpr.data(), d_pr, pooled_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hpd.data(), d_pd, pooled_bytes, cudaMemcpyDeviceToHost));
            EXPECT_TRUE(std::memcmp(hpr.data(), hpd.data(), pooled_bytes) == 0);
        }

        (void) cudaGraphExecDestroy(cap_exec);
        (void) cudaGraphDestroy(cap_g);
        strata::agx::mrope_decoupled_unregister_pooled_agx(d_pd);
        strata::agx::cuda::qsa_zs_unregister_inplace(d_pr);
        strata::agx::cuda::qsa_zs_unregister_inplace(d_pd);
        (void) cudaFree(d_tr); (void) cudaFree(d_dr); (void) cudaFree(d_pr); (void) cudaFree(d_br);
        (void) cudaFree(d_td); (void) cudaFree(d_dd); (void) cudaFree(d_pd); (void) cudaFree(d_bd);
        (void) cudaFree(d_mt_iter); (void) cudaFree(d_gpos);
    }

    // Reset global env cleanly.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
    set_env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "0");
    strata::agx::reset_env_for_tests();
    strata::kernels::mrope_table_set(nullptr);

    (void) cudaFree(d_q_ref); (void) cudaFree(d_q_dec); (void) cudaFree(d_pcell); (void) cudaFree(d_pdec);
    (void) cudaFree(d_raw); (void) cudaFree(d_gamma); (void) cudaFree(d_pos); (void) cudaFree(d_mrope_full);
    std::printf("  [OK] Suite 3: STRATA_MROPE_DECOUPLED_PREFILL=1 0-ULP memcmp==0 on BOTH Q/K RoPE & QSA k_idx (FP32 + WS-12 v2 INT8)!\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: no CUDA device available\n");
        return 1;
    }
    cudaDeviceProp prop{};
    (void) cudaGetDeviceProperties(&prop, dev);
    std::printf("agx_contig_snapshot_clone_cuda_test: device=%d (%s, sm_%d%d, quick=%d)\n",
                dev, prop.name, prop.major, prop.minor, quick ? 1 : 0);

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamCreateWithFlags failed\n");
        return 1;
    }

    test_odd_tail_dual_canary(dev, stream);
    test_async_ring_wraparound_12waves(dev, stream);
    test_stage2_multicast_immutability_and_bench(dev, stream, quick);
    test_mrope_decoupled_0ulp_gpu(dev, stream, quick);

    (void) cudaStreamSynchronize(stream);
    strata::agx::cuda::contig_snapshot_release_cuda_staging();
    (void) cudaStreamDestroy(stream);

    if (g_failures == 0) {
        std::printf("PASS: agx_contig_snapshot_clone_cuda_test (all 4 GPU suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: agx_contig_snapshot_clone_cuda_test (%d failures)\n", g_failures);
    return 1;
}
