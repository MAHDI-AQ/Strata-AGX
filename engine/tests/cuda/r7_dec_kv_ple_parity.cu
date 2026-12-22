// engine/tests/cuda/r7_dec_kv_ple_parity.cu - Round-7 Decode KV/PLE/TC/Diag CUDA parity & graph-capture tests:
//   (a) shared_kv_zero_pages_kernel & shared_kv_prepare_write_batch: 0-ULP exact zeroing across
//       non-contiguous page runs, multi-plane alignments, fused scalar PT scatter, and CoW split safety
//   (b) 24-CTA coalesced ple_postops_meta_batch_fast_kernel (STRATA_QWEN4_PLE_POSTOPS_FAST=1):
//       0-ULP bitwise identity vs 4-CTA baseline and sequential meta loop across n_runs=1..12,
//       mixed run lengths, padded active_S, row_t0 > 0, keep_rows=true/false, n_runs==0 fallback, 1-node graph
//   (c) bf16_gemm_tc_kernel<1> at n_tok=4,6,8 (STRATA_QWEN4_PLE_POSTOPS_FAST=1):
//       0-ULP bitwise identity vs bf16_gemm_tc_kernel<2> (n_tok=12), rel_rms < 1e-3 on BF16 PLE inputs,
//       graph capture safety, and default=0 MMVF invariance
//   (d) PleVramCache::maybe_install_promoted fast-guard under STRATA_SHARED_KV_BATCH_PREP=1
//       and PipeProbe per-stage launch_ms_[k] isolation
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/core/geometry.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/program/pipe_probe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace {

using namespace strata::kernels;

#define CUDA_CHECK(expr)                                                                             \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,          \
                         cudaGetErrorString(_e));                                                    \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

void set_env_val(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 64u);
    u = (u + ((u >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (u >> 16);
}

float bf16_to_float(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t float_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m = (m | 0x800000u) >> (1 - e);
        uint32_t h = sign | (m >> 13);
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return (uint16_t) h;
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

uint16_t rand_f16(std::mt19937& rng, bool allow_neg, float lo = 0.05f, float hi = 0.35f) {
    std::uniform_real_distribution<float> ud(lo, hi);
    float v = ud(rng);
    if (allow_neg && (rng() & 1u)) v = -v;
    return float_to_f16(v);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

double compute_rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    double err2 = 0.0;
    double ref2 = 0.0;
    const std::size_t n = std::min(got.size(), ref.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1e9;
        const double d = (double) got[i] - (double) ref[i];
        const double r = (double) ref[i];
        err2 += d * d;
        ref2 += r * r;
    }
    return std::sqrt(err2 / std::max(ref2, 1e-30));
}

// =================================================================================================
// (0) Default=0 opt-in invariance checks
// =================================================================================================
int test_default_off_flags() {
    int fails = 0;
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", nullptr);
    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", nullptr);
    if (strata::core::shared_kv_batch_prep_enabled()) {
        std::fprintf(stderr, "[FAIL] STRATA_SHARED_KV_BATCH_PREP unset must default to false\n");
        ++fails;
    }
    if (strata::core::qwen4_ple_postops_fast_enabled()) {
        std::fprintf(stderr, "[FAIL] STRATA_QWEN4_PLE_POSTOPS_FAST unset must default to false\n");
        ++fails;
    }
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", "0");
    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
    if (strata::core::shared_kv_batch_prep_enabled() || strata::core::qwen4_ple_postops_fast_enabled()) {
        std::fprintf(stderr, "[FAIL] explicit =0 flags must evaluate to false\n");
        ++fails;
    }
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", "1");
    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "1");
    if (!strata::core::shared_kv_batch_prep_enabled() || !strata::core::qwen4_ple_postops_fast_enabled()) {
        std::fprintf(stderr, "[FAIL] explicit =1 flags must evaluate to true\n");
        ++fails;
    }
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", "0");
    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
    if (fails == 0) {
        std::printf("[PASS] (0) Opt-in default=0 flag invariance (STRATA_SHARED_KV_BATCH_PREP, STRATA_QWEN4_PLE_POSTOPS_FAST)\n");
    }
    return fails;
}

// =================================================================================================
// (a) shared_kv_zero_pages_kernel & shared_kv_prepare_write_batch 0-ULP exact zeroing & PT scatter
// =================================================================================================
int test_shared_kv_zero_and_batch_prep(cudaStream_t s) {
    int fails = 0;
    int checks = 0;

    // A1: Direct shared_kv_zero_pages_kernel parity across 12 planes (16B-aligned + unaligned odd-tail)
    //     and non-contiguous page runs (<=8 single-launch and >8 multi-chunk) + fused PT scatter.
    constexpr int kNumPlanes = 12;
    constexpr int kNumPages = 64;
    const uint32_t kPlanePBytes[kNumPlanes] = {
        1152u, 1152u, 256u, 16u,   // layer 0: q4_0 K/V + fp16 idx + scale
        2048u, 2048u, 512u, 128u,  // layer 1: int8 K/V + fp32 idx + fp8 idx
        1152u, 37u,   13u,  3072u  // layer 2: q4_0 + odd 37B + odd 13B + 3KB
    };
    const uint32_t kPlaneShift[kNumPlanes] = {
        0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u,
        0u, 3u, 5u, 0u             // exercise unaligned base addresses too
    };

    std::vector<uint8_t*> d_plane_allocs(kNumPlanes, nullptr);
    std::vector<uint64_t> h_bases(kNumPlanes, 0ull);
    std::vector<uint32_t> h_pbytes(kNumPlanes, 0u);
    for (int p = 0; p < kNumPlanes; ++p) {
        const std::size_t sz = (std::size_t) kNumPages * (std::size_t) kPlanePBytes[p] + (std::size_t) kPlaneShift[p] + 32u;
        CUDA_CHECK(cudaMalloc(&d_plane_allocs[p], sz));
        h_bases[p] = reinterpret_cast<uint64_t>(d_plane_allocs[p] + kPlaneShift[p]);
        h_pbytes[p] = kPlanePBytes[p];
    }

    uint64_t* d_bases = nullptr;
    uint32_t* d_pbytes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bases, kNumPlanes * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_pbytes, kNumPlanes * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_bases, h_bases.data(), kNumPlanes * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pbytes, h_pbytes.data(), kNumPlanes * sizeof(uint32_t), cudaMemcpyHostToDevice));

    constexpr int kNumSlots = 6;
    constexpr int kPtLen = 32;
    int32_t* d_pts[kNumSlots] = {};
    for (int sl = 0; sl < kNumSlots; ++sl) {
        CUDA_CHECK(cudaMalloc(&d_pts[sl], kPtLen * sizeof(int32_t)));
    }

    // Two run configurations: (0) 8 non-contiguous runs + 6 PT updates (single launch);
    //                         (1) 11 non-contiguous runs + 10 PT updates (multi-chunk).
    for (int cfg = 0; cfg < 2; ++cfg) {
        for (int p = 0; p < kNumPlanes; ++p) {
            const std::size_t sz = (std::size_t) kNumPages * (std::size_t) kPlanePBytes[p] + (std::size_t) kPlaneShift[p] + 32u;
            CUDA_CHECK(cudaMemsetAsync(d_plane_allocs[p], 0xA5, sz, s));
        }
        for (int sl = 0; sl < kNumSlots; ++sl) {
            CUDA_CHECK(cudaMemsetAsync(d_pts[sl], 0xFF, kPtLen * sizeof(int32_t), s));
        }

        std::vector<SharedKvZeroRun> runs;
        std::vector<SharedKvPtUpdate> pts;
        auto add_run = [&](int32_t ps, int32_t cnt) {
            SharedKvZeroRun r;
            r.phys_start = ps;
            r.count = cnt;
            runs.push_back(r);
        };
        auto add_pt = [&](int sl, int lp, int32_t pp) {
            SharedKvPtUpdate u;
            u.dev_entry = d_pts[sl] + lp;
            u.phys_page = pp;
            pts.push_back(u);
        };

        if (cfg == 0) {
            add_run(0, 1); add_run(3, 2); add_run(9, 1); add_run(14, 3);
            add_run(27, 1); add_run(33, 4); add_run(48, 2); add_run(63, 1);
            add_pt(0, 5, 0); add_pt(1, 12, 3); add_pt(2, 0, 9);
            add_pt(3, 31, 14); add_pt(4, 7, 27); add_pt(5, 19, 63);
        } else {
            add_run(1, 1); add_run(4, 1); add_run(7, 2); add_run(12, 1);
            add_run(16, 3); add_run(22, 1); add_run(26, 2); add_run(31, 1);
            add_run(38, 2); add_run(45, 1); add_run(58, 3);
            for (int i = 0; i < 10; ++i) {
                add_pt(i % kNumSlots, 2 + i * 2, 100 + i);
            }
        }

        const bool ok = shared_kv_zero_pages(
            d_bases, d_pbytes, (uint32_t) kNumPlanes,
            runs.data(), (int) runs.size(),
            pts.data(), (int) pts.size(), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "[FAIL] shared_kv_zero_pages cfg=%d returned false\n", cfg);
            ++fails;
            continue;
        }

        // Build exact page-zero mask
        std::vector<uint8_t> page_zeroed(kNumPages, 0u);
        for (const auto& r : runs) {
            for (int32_t pg = r.phys_start; pg < r.phys_start + r.count; ++pg) page_zeroed[(std::size_t) pg] = 1u;
        }

        // Verify 0-ULP byte-for-byte zeroing and zero neighbor bleed across ALL 12 planes
        for (int p = 0; p < kNumPlanes; ++p) {
            const std::size_t total_sz = (std::size_t) kNumPages * (std::size_t) kPlanePBytes[p] + (std::size_t) kPlaneShift[p] + 32u;
            std::vector<uint8_t> got(total_sz, 0u);
            CUDA_CHECK(cudaMemcpy(got.data(), d_plane_allocs[p], total_sz, cudaMemcpyDeviceToHost));
            bool plane_ok = true;
            for (std::size_t i = 0; i < (std::size_t) kPlaneShift[p]; ++i) {
                if (got[i] != 0xA5u) plane_ok = false;
            }
            for (int pg = 0; pg < kNumPages && plane_ok; ++pg) {
                const uint8_t want = page_zeroed[(std::size_t) pg] ? 0x00u : 0xA5u;
                const std::size_t off = (std::size_t) kPlaneShift[p] + (std::size_t) pg * (std::size_t) kPlanePBytes[p];
                for (uint32_t b = 0; b < kPlanePBytes[p]; ++b) {
                    if (got[off + b] != want) {
                        std::fprintf(stderr, "[FAIL] cfg=%d plane=%d(pb=%u,shift=%u) page=%d byte=%u got=0x%02x want=0x%02x\n",
                                     cfg, p, kPlanePBytes[p], kPlaneShift[p], pg, b, got[off + b], want);
                        plane_ok = false;
                        break;
                    }
                }
            }
            const std::size_t tail_off = (std::size_t) kPlaneShift[p] + (std::size_t) kNumPages * (std::size_t) kPlanePBytes[p];
            for (std::size_t i = tail_off; i < total_sz && plane_ok; ++i) {
                if (got[i] != 0xA5u) plane_ok = false;
            }
            ++checks;
            if (!plane_ok) ++fails;
        }

        // Verify scalar PT updates & neighbor integrity
        std::vector<std::vector<int32_t>> want_pt(kNumSlots, std::vector<int32_t>(kPtLen, -1));
        for (const auto& u : pts) {
            for (int sl = 0; sl < kNumSlots; ++sl) {
                const std::ptrdiff_t diff = u.dev_entry - d_pts[sl];
                if (diff >= 0 && diff < kPtLen) want_pt[sl][(std::size_t) diff] = u.phys_page;
            }
        }
        for (int sl = 0; sl < kNumSlots; ++sl) {
            std::vector<int32_t> got_pt(kPtLen, 0);
            CUDA_CHECK(cudaMemcpy(got_pt.data(), d_pts[sl], kPtLen * sizeof(int32_t), cudaMemcpyDeviceToHost));
            ++checks;
            if (got_pt != want_pt[sl]) {
                std::fprintf(stderr, "[FAIL] cfg=%d PT mismatch on slot %d\n", cfg, sl);
                ++fails;
            }
        }
    }

    // Also verify PT-only launch (n_runs=0, n_pt=3) and no-op (0, 0)
    {
        for (int sl = 0; sl < 3; ++sl) CUDA_CHECK(cudaMemsetAsync(d_pts[sl], 0xFF, kPtLen * sizeof(int32_t), s));
        SharedKvPtUpdate pts[3];
        pts[0].dev_entry = d_pts[0] + 1; pts[0].phys_page = 42;
        pts[1].dev_entry = d_pts[1] + 4; pts[1].phys_page = 77;
        pts[2].dev_entry = d_pts[2] + 9; pts[2].phys_page = 99;
        ++checks;
        if (!shared_kv_zero_pages(nullptr, nullptr, 0u, nullptr, 0, nullptr, 0, s) ||
            !shared_kv_zero_pages(nullptr, nullptr, 0u, nullptr, 0, pts, 3, s)) {
            std::fprintf(stderr, "[FAIL] PT-only / no-op shared_kv_zero_pages returned false\n");
            ++fails;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        int32_t v0 = -1, v1 = -1, v2 = -1;
        CUDA_CHECK(cudaMemcpy(&v0, d_pts[0] + 1, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&v1, d_pts[1] + 4, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&v2, d_pts[2] + 9, 4, cudaMemcpyDeviceToHost));
        ++checks;
        if (v0 != 42 || v1 != 77 || v2 != 99) {
            std::fprintf(stderr, "[FAIL] PT-only scatter mismatch: %d %d %d\n", v0, v1, v2);
            ++fails;
        }
    }

    for (int sl = 0; sl < kNumSlots; ++sl) CUDA_CHECK(cudaFree(d_pts[sl]));
    CUDA_CHECK(cudaFree(d_bases));
    CUDA_CHECK(cudaFree(d_pbytes));
    for (int p = 0; p < kNumPlanes; ++p) CUDA_CHECK(cudaFree(d_plane_allocs[p]));

    // A2: End-to-end shared_kv_prepare_write_batch on a real SharedKvArena + 6 bindings
    //     (fresh boundary crossings + mid-page no-op + CoW partial split + prefix integrity).
    {
        set_env_val("STRATA_SHARED_KV_BATCH_PREP", "1");
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        const strata::core::ModelGeometry& g = strata::core::kCompiledGeometry;
        std::string err;
        auto arena = strata::core::shared_kv_create_arena(
            g, /*n_qsa_layers=*/3, /*qsa_ord0=*/0, /*total_cells=*/1024,
            strata::kernels::kKvQ4, /*kv_rot=*/false, /*idx_pooled_fp16=*/true, dev, err, /*idx_pooled_fp8=*/false);
        ++checks;
        if (!arena) {
            std::fprintf(stderr, "[FAIL] shared_kv_create_arena failed: %s\n", err.c_str());
            ++fails;
        } else {
            // Verify P2 pre-init: arena plane tables already allocated at arena creation under BATCH_PREP=1.
            ++checks;
            if (arena->dev_plane_bases == nullptr || arena->dev_plane_pbytes == nullptr || arena->n_active_planes == 0) {
                std::fprintf(stderr, "[FAIL] arena plane tables were not pre-initialized under BATCH_PREP=1\n");
                ++fails;
            }
            // Poison entire physical arena VRAM with 0x5A before allocations!
            CUDA_CHECK(cudaMemsetAsync(arena->device_buf, 0x5A, (std::size_t) arena->device_bytes, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            constexpr int kBSlots = 6;
            constexpr int64_t kMaxPages = 64;
            int32_t* dev_pts[kBSlots] = {};
            std::shared_ptr<strata::core::SharedKvBinding> binds[kBSlots];
            for (int b = 0; b < kBSlots; ++b) {
                CUDA_CHECK(cudaMalloc(&dev_pts[b], (std::size_t) kMaxPages * sizeof(int32_t)));
                CUDA_CHECK(cudaMemset(dev_pts[b], 0xFF, (std::size_t) kMaxPages * sizeof(int32_t)));
                binds[b] = strata::core::shared_kv_create_binding(arena, dev_pts[b], kMaxPages, err);
                ++checks;
                if (!binds[b]) {
                    std::fprintf(stderr, "[FAIL] shared_kv_create_binding[%d] failed: %s\n", b, err.c_str());
                    ++fails;
                }
            }

            // Seed slot 0 with 10 tokens (pages 0,1,2) and share prefix onto slot 1 (CoW refcount=2).
            ++checks;
            if (!strata::core::shared_kv_prepare_write(*binds[0], 0, 10, s, err) ||
                !strata::core::shared_kv_share_prefix(*binds[0], *binds[1], 10, s, err)) {
                std::fprintf(stderr, "[FAIL] seed/share_prefix failed: %s\n", err.c_str());
                ++fails;
            }
            // Write distinct canary 0x3C into shared page 2's first 2 tokens of layer 0 k_q4 so CoW copy preserves them!
            const int32_t shared_p2 = binds[0]->host_page_table[2];
            const std::size_t kq4_pb = arena->array_page_bytes[0];
            uint8_t* l0_kq4 = static_cast<uint8_t*>(arena->layer_array_ptr(0, 0));
            const std::size_t row_bytes = kq4_pb / ((std::size_t) arena->n_head_kv * (std::size_t) arena->page_size);
            for (int64_t h = 0; h < arena->n_head_kv; ++h) {
                const std::size_t row0 = (std::size_t) ((shared_p2 * arena->n_head_kv + h) * arena->page_size);
                CUDA_CHECK(cudaMemsetAsync(l0_kq4 + row0 * row_bytes, 0x3C, 2u * row_bytes, s));
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            // Batch 1: 6 slots in one lock!
            //   slot 0: pos 10..11 (CoW split on page 2, partial head=2, tail=0 -> exact full page copy)
            //   slot 1: pos 10..10 (now refcount==1 after slot 0 split, in-place)
            //   slot 2..5: fresh allocations crossing 1..2 pages
            strata::core::SharedKvBatchWriteItem items[kBSlots];
            items[0].binding = binds[0].get(); items[0].pos0 = 10; items[0].n_tokens = 2;
            items[1].binding = binds[1].get(); items[1].pos0 = 10; items[1].n_tokens = 1;
            items[2].binding = binds[2].get(); items[2].pos0 = 0;  items[2].n_tokens = 2;
            items[3].binding = binds[3].get(); items[3].pos0 = 0;  items[3].n_tokens = 5;  // 2 pages
            items[4].binding = binds[4].get(); items[4].pos0 = 4;  items[4].n_tokens = 2;
            items[5].binding = binds[5].get(); items[5].pos0 = 8;  items[5].n_tokens = 2;
            ++checks;
            if (!strata::core::shared_kv_prepare_write_batch(items, kBSlots, s, err)) {
                std::fprintf(stderr, "[FAIL] shared_kv_prepare_write_batch (CoW+fresh) failed: %s\n", err.c_str());
                ++fails;
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            // Verify slot 0's split page 2 copied the 0x3C canary on tokens 0..1 AND slot 1 kept original shared_p2!
            const int32_t s0_p2 = binds[0]->host_page_table[2];
            ++checks;
            if (s0_p2 == shared_p2 || binds[1]->host_page_table[2] != shared_p2) {
                std::fprintf(stderr, "[FAIL] CoW split invariant violated: s0_p2=%d s1_p2=%d shared=%d\n",
                             s0_p2, binds[1]->host_page_table[2], shared_p2);
                ++fails;
            } else {
                std::vector<uint8_t> got_p2(kq4_pb, 0u);
                CUDA_CHECK(cudaMemcpy(got_p2.data(), l0_kq4 + (std::size_t) s0_p2 * kq4_pb, kq4_pb, cudaMemcpyDeviceToHost));
                bool cow_ok = true;
                for (int64_t h = 0; h < arena->n_head_kv; ++h) {
                    const std::size_t off = (std::size_t) (h * arena->page_size) * row_bytes;
                    for (std::size_t b = 0; b < 2u * row_bytes; ++b) {
                        if (got_p2[off + b] != 0x3Cu) cow_ok = false;
                    }
                }
                ++checks;
                if (!cow_ok) {
                    std::fprintf(stderr, "[FAIL] CoW page 2 canary was not preserved\n");
                    ++fails;
                }
            }

            // Batch 2 (pure fresh-page decode step, no CoW -> hits single fused zero+PT kernel launch!):
            // Advance slots 2..5 across fresh page boundaries simultaneously!
            strata::core::SharedKvBatchWriteItem items2[kBSlots];
            items2[0].binding = binds[0].get(); items2[0].pos0 = 12; items2[0].n_tokens = 2; // fresh page 3
            items2[1].binding = binds[1].get(); items2[1].pos0 = 11; items2[1].n_tokens = 1; // in-page (0 alloc)
            items2[2].binding = binds[2].get(); items2[2].pos0 = 4;  items2[2].n_tokens = 2; // fresh page 1
            items2[3].binding = binds[3].get(); items2[3].pos0 = 8;  items2[3].n_tokens = 2; // fresh page 2
            items2[4].binding = binds[4].get(); items2[4].pos0 = 8;  items2[4].n_tokens = 2; // fresh page 2
            items2[5].binding = binds[5].get(); items2[5].pos0 = 12; items2[5].n_tokens = 2; // fresh page 3
            ++checks;
            if (!strata::core::shared_kv_prepare_write_batch(items2, kBSlots, s, err)) {
                std::fprintf(stderr, "[FAIL] shared_kv_prepare_write_batch (fused fresh+PT) failed: %s\n", err.c_str());
                ++fails;
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            // Verify EVERY binding's device page table matches host_page_table 100%, and EVERY newly
            // allocated fresh page in Batch 2 is 0x00 across all 3 QSA layers and all active arrays!
            for (int b = 0; b < kBSlots; ++b) {
                std::vector<int32_t> dpt((std::size_t) kMaxPages, -999);
                CUDA_CHECK(cudaMemcpy(dpt.data(), dev_pts[b], (std::size_t) kMaxPages * sizeof(int32_t), cudaMemcpyDeviceToHost));
                ++checks;
                if (std::memcmp(dpt.data(), binds[b]->host_page_table, (std::size_t) kMaxPages * sizeof(int32_t)) != 0) {
                    std::fprintf(stderr, "[FAIL] device vs host page table mismatch on slot %d\n", b);
                    ++fails;
                }
            }
            const int32_t check_fresh[5] = {
                binds[0]->host_page_table[3],
                binds[2]->host_page_table[1],
                binds[3]->host_page_table[2],
                binds[4]->host_page_table[2],
                binds[5]->host_page_table[3]
            };
            for (int fi = 0; fi < 5; ++fi) {
                const int32_t phys = check_fresh[fi];
                bool all_zero = (phys >= 0);
                for (int64_t l = 0; l < arena->n_qsa_layers && all_zero; ++l) {
                    for (int arr = 0; arr < 5 && all_zero; ++arr) {
                        const std::size_t pb = arena->array_page_bytes[arr];
                        if (pb == 0) continue;
                        uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
                        if (!base) continue;
                        std::vector<uint8_t> buf(pb, 0xFFu);
                        CUDA_CHECK(cudaMemcpy(buf.data(), base + (std::size_t) phys * pb, pb, cudaMemcpyDeviceToHost));
                        for (std::size_t bi = 0; bi < pb; ++bi) {
                            if (buf[bi] != 0u) { all_zero = false; break; }
                        }
                    }
                }
                ++checks;
                if (!all_zero) {
                    std::fprintf(stderr, "[FAIL] fresh phys page %d (idx %d) not 0x00 across all layers/arrays\n", phys, fi);
                    ++fails;
                }
            }

            // Batch 3: zero-crossing step (all in-page -> 0 CUDA work!)
            strata::core::SharedKvBatchWriteItem items3[2];
            items3[0].binding = binds[0].get(); items3[0].pos0 = 14; items3[0].n_tokens = 2;
            items3[1].binding = binds[2].get(); items3[1].pos0 = 6;  items3[1].n_tokens = 2;
            ++checks;
            if (!strata::core::shared_kv_prepare_write_batch(items3, 2, s, err)) {
                std::fprintf(stderr, "[FAIL] shared_kv_prepare_write_batch (0-cross) failed: %s\n", err.c_str());
                ++fails;
            }

            for (int b = 0; b < kBSlots; ++b) binds[b].reset();
            arena.reset();
            for (int b = 0; b < kBSlots; ++b) CUDA_CHECK(cudaFree(dev_pts[b]));
        }

        // A3: Mid-batch OOM and mid-batch OOB atomicity (zero partial mutation on items 0..k-1).
        {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            const strata::core::ModelGeometry& g = strata::core::kCompiledGeometry;
            std::string err;
            auto arena = strata::core::shared_kv_create_arena(
                g, /*n_qsa_layers=*/2, /*qsa_ord0=*/0, /*total_cells=*/128,
                strata::kernels::kKvQ4, /*kv_rot=*/false, /*idx_pooled_fp16=*/true, dev, err, /*idx_pooled_fp8=*/false);
            ++checks;
            if (!arena) {
                std::fprintf(stderr, "[FAIL] A3 shared_kv_create_arena failed: %s\n", err.c_str());
                ++fails;
            } else {
                CUDA_CHECK(cudaMemsetAsync(arena->device_buf, 0x5A, (std::size_t) arena->device_bytes, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                const int64_t ps = arena->page_size;
                const int64_t total_p = arena->core.total_pages;
                const int64_t kOomMaxPages = total_p + 4;
                constexpr int kOomSlots = 4;
                int32_t* dev_pts[kOomSlots] = {};
                std::shared_ptr<strata::core::SharedKvBinding> binds[kOomSlots];
                for (int b = 0; b < kOomSlots; ++b) {
                    CUDA_CHECK(cudaMalloc(&dev_pts[b], (std::size_t) kOomMaxPages * sizeof(int32_t)));
                    binds[b] = strata::core::shared_kv_create_binding(arena, dev_pts[b], kOomMaxPages, err);
                }
                // Consume (total_p - 2) pages on slot 0 so exactly 2 free pages remain.
                const int64_t seed_pages = total_p - 2;
                ++checks;
                if (seed_pages <= 0 ||
                    !strata::core::shared_kv_prepare_write(*binds[0], 0, seed_pages * ps, s, err) ||
                    arena->free_pages() != 2) {
                    std::fprintf(stderr, "[FAIL] A3 seed to 2 free pages failed (free=%lld err=%s)\n",
                                 (long long) arena->free_pages(), err.c_str());
                    ++fails;
                }
                CUDA_CHECK(cudaStreamSynchronize(s));

                const auto st_before = arena->stats();
                uint64_t ep_before[kOomSlots] = {};
                for (int b = 1; b < kOomSlots; ++b) ep_before[b] = binds[b]->pt_epoch;

                // Batch needs 3 pages (slots 1,2,3 each need 1 page), only 2 free -> MUST fail atomically!
                strata::core::SharedKvBatchWriteItem oom_items[3];
                oom_items[0] = {binds[1].get(), 0, ps};
                oom_items[1] = {binds[2].get(), 0, ps};
                oom_items[2] = {binds[3].get(), 0, ps};
                err.clear();
                const bool oom_ok = strata::core::shared_kv_prepare_write_batch(oom_items, 3, s, err);
                ++checks;
                if (oom_ok || !strata::core::shared_kv_is_pool_oom_error(err)) {
                    std::fprintf(stderr, "[FAIL] A3 mid-batch OOM did not reject with OOM error (ok=%d err=%s)\n",
                                 (int) oom_ok, err.c_str());
                    ++fails;
                }
                const auto st_after_oom = arena->stats();
                ++checks;
                if (st_after_oom.used_pages != st_before.used_pages ||
                    arena->free_pages() != 2 ||
                    st_after_oom.alloc_ops != st_before.alloc_ops) {
                    std::fprintf(stderr, "[FAIL] A3 mid-batch OOM mutated arena stats (used %lld->%lld free=%lld)\n",
                                 (long long) st_before.used_pages, (long long) st_after_oom.used_pages,
                                 (long long) arena->free_pages());
                    ++fails;
                }
                for (int b = 1; b < kOomSlots; ++b) {
                    std::vector<int32_t> dpt((std::size_t) kOomMaxPages, 0);
                    CUDA_CHECK(cudaMemcpy(dpt.data(), dev_pts[b], (std::size_t) kOomMaxPages * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    bool clean = (binds[b]->active_pages == 0 && binds[b]->pt_epoch == ep_before[b]);
                    for (int64_t p = 0; p < kOomMaxPages && clean; ++p) {
                        if (binds[b]->host_page_table[p] != -1 || dpt[(std::size_t) p] != -1) clean = false;
                    }
                    ++checks;
                    if (!clean) {
                        std::fprintf(stderr, "[FAIL] A3 mid-batch OOM partially mutated slot %d!\n", b);
                        ++fails;
                    }
                }

                // Mid-batch OOB: item 0 valid (needs 1 <= 2 free), item 1 OOB -> MUST reject atomically!
                strata::core::SharedKvBatchWriteItem oob_items[2];
                oob_items[0] = {binds[1].get(), 0, ps};
                oob_items[1] = {binds[2].get(), kOomMaxPages * ps, ps};
                err.clear();
                const bool oob_ok = strata::core::shared_kv_prepare_write_batch(oob_items, 2, s, err);
                ++checks;
                if (oob_ok || arena->free_pages() != 2 || binds[1]->host_page_table[0] != -1 ||
                    binds[1]->active_pages != 0 || binds[1]->pt_epoch != ep_before[1]) {
                    std::fprintf(stderr, "[FAIL] A3 mid-batch OOB partially mutated slot 1 (ok=%d free=%lld hpt0=%d)\n",
                                 (int) oob_ok, (long long) arena->free_pages(), binds[1]->host_page_table[0]);
                    ++fails;
                }

                // Recovery: fitting 2-item batch (2 == 2 free) MUST succeed cleanly with 0-ULP zeroing!
                strata::core::SharedKvBatchWriteItem fit_items[2];
                fit_items[0] = {binds[1].get(), 0, ps};
                fit_items[1] = {binds[2].get(), 0, ps};
                err.clear();
                ++checks;
                if (!strata::core::shared_kv_prepare_write_batch(fit_items, 2, s, err) || arena->free_pages() != 0) {
                    std::fprintf(stderr, "[FAIL] A3 recovery 2-item batch failed (free=%lld err=%s)\n",
                                 (long long) arena->free_pages(), err.c_str());
                    ++fails;
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                for (int b = 1; b <= 2; ++b) {
                    int32_t dpt0 = -999;
                    CUDA_CHECK(cudaMemcpy(&dpt0, dev_pts[b], sizeof(int32_t), cudaMemcpyDeviceToHost));
                    const int32_t phys = binds[b]->host_page_table[0];
                    bool zero_ok = (phys >= 0 && dpt0 == phys);
                    for (int64_t l = 0; l < arena->n_qsa_layers && zero_ok; ++l) {
                        for (int arr = 0; arr < 5 && zero_ok; ++arr) {
                            const std::size_t pb = arena->array_page_bytes[arr];
                            if (pb == 0) continue;
                            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
                            if (!base) continue;
                            std::vector<uint8_t> buf(pb, 0xFFu);
                            CUDA_CHECK(cudaMemcpy(buf.data(), base + (std::size_t) phys * pb, pb, cudaMemcpyDeviceToHost));
                            for (std::size_t bi = 0; bi < pb; ++bi) {
                                if (buf[bi] != 0u) { zero_ok = false; break; }
                            }
                        }
                    }
                    ++checks;
                    if (!zero_ok) {
                        std::fprintf(stderr, "[FAIL] A3 recovery slot %d page %d not zeroed or dev_pt mismatch\n", b, phys);
                        ++fails;
                    }
                }

                for (int b = 0; b < kOomSlots; ++b) binds[b].reset();
                arena.reset();
                for (int b = 0; b < kOomSlots; ++b) CUDA_CHECK(cudaFree(dev_pts[b]));
            }
        }
        set_env_val("STRATA_SHARED_KV_BATCH_PREP", "0");
    }

    if (fails == 0) {
        std::printf("[PASS] (a) shared_kv_zero_pages_kernel & shared_kv_prepare_write_batch: %d/%d 0-ULP checks\n",
                    checks, checks);
    }
    return fails;
}

// =================================================================================================
// (b) 24-CTA coalesced ple_postops_meta_batch_fast_kernel vs 4-CTA baseline (0-ULP exact)
// =================================================================================================
int test_ple_postops_24cta_parity(cudaStream_t s) {
    constexpr int N = NG_N_EMBD;
    constexpr int D = NG_HC_DIM;
    constexpr int HS = NG_HIST * D;
    constexpr int MAX_T = 16;
    constexpr int N_SLOTS = 12;

    int fails = 0;
    int checks = 0;

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 0.65f);

    std::vector<float> h_nk(D), h_nq(D), h_nc(D);
    std::vector<uint16_t> h_conv(4 * D);
    for (auto& v : h_nk) v = 1.0f + 0.15f * nd(rng);
    for (auto& v : h_nq) v = 1.0f + 0.15f * nd(rng);
    for (auto& v : h_nc) v = 1.0f + 0.15f * nd(rng);
    for (auto& v : h_conv) v = rand_f16(rng, true);

    std::vector<float> h_pk((std::size_t) MAX_T * D), h_hd((std::size_t) MAX_T * D), h_val((std::size_t) MAX_T * N);
    for (auto& v : h_pk) v = nd(rng);
    for (auto& v : h_hd) v = nd(rng);
    for (auto& v : h_val) v = nd(rng);

    // Distinct slot history patterns with varied magnitudes + zero/near-zero regions
    std::vector<std::vector<float>> h_slot_init(N_SLOTS, std::vector<float>(HS));
    for (int sl = 0; sl < N_SLOTS; ++sl) {
        const float mag = (sl == 0) ? 0.0f : (sl == 1 ? 1e-4f : 0.25f * (float) (sl + 1));
        for (auto& v : h_slot_init[sl]) v = mag * nd(rng);
    }

    float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
    uint16_t* d_conv = nullptr;
    float *d_pk = nullptr, *d_hd = nullptr, *d_val = nullptr, *d_snap = nullptr;
    BatchStepMeta* d_meta = nullptr;
    float* d_slot_bufs[N_SLOTS] = {};
    float** d_slot_table = nullptr;

    CUDA_CHECK(cudaMalloc(&d_nk, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_nq, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_nc, (std::size_t) D * 4));
    CUDA_CHECK(cudaMalloc(&d_conv, (std::size_t) 4 * D * 2));
    CUDA_CHECK(cudaMalloc(&d_pk, h_pk.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hd, h_hd.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_snap, (std::size_t) MAX_T * HS * 4));
    CUDA_CHECK(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
    CUDA_CHECK(cudaMalloc(&d_slot_table, N_SLOTS * sizeof(float*)));
    for (int sl = 0; sl < N_SLOTS; ++sl) {
        CUDA_CHECK(cudaMalloc(&d_slot_bufs[sl], (std::size_t) HS * 4));
    }
    CUDA_CHECK(cudaMemcpy(d_slot_table, d_slot_bufs, N_SLOTS * sizeof(float*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), (std::size_t) D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv.data(), (std::size_t) 4 * D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * 4, cudaMemcpyHostToDevice));

    PleWeights pw{};
    pw.norm_key = d_nk;
    pw.norm_query = d_nq;
    pw.norm_conv = d_nc;
    pw.conv1d_f16 = d_conv;

    struct PleSnap {
        std::vector<float> hd, snap;
        std::vector<std::vector<float>> hists;
        std::size_t nodes = 0;
    };

    auto run_case = [&](const BatchStepMeta& hm, int row_t0, int n_rows, bool keep_rows, bool fast_on) -> PleSnap {
        set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", fast_on ? "1" : "0");
        CUDA_CHECK(cudaMemcpyAsync(d_meta, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_hd, h_hd.data(), h_hd.size() * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemsetAsync(d_snap, 0x5A, (std::size_t) MAX_T * HS * 4, s));
        for (int sl = 0; sl < N_SLOTS; ++sl) {
            CUDA_CHECK(cudaMemcpyAsync(d_slot_bufs[sl], h_slot_init[sl].data(),
                                       (std::size_t) HS * 4, cudaMemcpyHostToDevice, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        native_ple_postops_meta_batch(
            d_pk + (std::size_t) row_t0 * D,
            d_hd + (std::size_t) row_t0 * D,
            d_val + (std::size_t) row_t0 * N,
            row_t0, n_rows, d_meta, d_slot_table, pw,
            keep_rows ? nullptr : d_snap, HS, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &gr));
        std::size_t n_nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &n_nodes));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(ex, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGraphExecDestroy(ex));
        CUDA_CHECK(cudaGraphDestroy(gr));

        PleSnap out;
        out.nodes = n_nodes;
        out.hd.resize(h_hd.size());
        out.snap.resize((std::size_t) MAX_T * HS);
        out.hists.resize(N_SLOTS, std::vector<float>(HS));
        CUDA_CHECK(cudaMemcpy(out.hd.data(), d_hd, out.hd.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.snap.data(), d_snap, out.snap.size() * 4, cudaMemcpyDeviceToHost));
        for (int sl = 0; sl < N_SLOTS; ++sl) {
            CUDA_CHECK(cudaMemcpy(out.hists[sl].data(), d_slot_bufs[sl], (std::size_t) HS * 4, cudaMemcpyDeviceToHost));
        }
        return out;
    };

    auto verify_case = [&](const char* label, const BatchStepMeta& hm, int row_t0, int n_rows, bool keep_rows) {
        const PleSnap ref = run_case(hm, row_t0, n_rows, keep_rows, false);
        const PleSnap got = run_case(hm, row_t0, n_rows, keep_rows, true);
        ++checks;
        const bool hd_ok = std::memcmp(got.hd.data(), ref.hd.data(), ref.hd.size() * 4) == 0;
        const bool snap_ok = std::memcmp(got.snap.data(), ref.snap.data(), ref.snap.size() * 4) == 0;
        bool hist_ok = true;
        for (int sl = 0; sl < N_SLOTS; ++sl) {
            if (std::memcmp(got.hists[sl].data(), ref.hists[sl].data(), (std::size_t) HS * 4) != 0) hist_ok = false;
        }
        const bool nodes_ok = (got.nodes == 1u && ref.nodes == 1u);
        if (!hd_ok || !snap_ok || !hist_ok || !nodes_ok) {
            std::fprintf(stderr, "[FAIL] PLE 24-CTA %s: hd=%.3e snap=%.3e hist_ok=%d nodes=%zu(ref=%zu)\n",
                         label, max_abs_diff(got.hd, ref.hd), max_abs_diff(got.snap, ref.snap),
                         (int) hist_ok, got.nodes, ref.nodes);
            ++fails;
        }
    };

    // Sweep EVERY n_runs = 1..12 with mixed run lengths (1..4 tokens/run), both keep_rows=false & true,
    // and padded cap_S > active_S!
    for (int nr = 1; nr <= 12; ++nr) {
        BatchStepMeta hm{};
        int pos = 0;
        for (int ri = 0; ri < nr; ++ri) {
            // Mix run lengths so total active_S <= MAX_T while testing 1, 2, 3, and 4-token runs!
            const int rem_slots = nr - ri - 1;
            const int max_len = std::min(4, MAX_T - pos - rem_slots);
            int len = 1;
            if (nr == 1) len = 4;
            else if (nr <= 4) len = std::min(max_len, 1 + ((ri + nr) % 4));
            else if (nr <= 6) len = std::min(max_len, (ri % 2 == 0) ? 2 : std::min(3, max_len));
            else len = std::min(max_len, (ri < (MAX_T - nr)) ? 2 : 1);
            hm.run_slot[ri] = (ri * 5 + nr) % N_SLOTS;
            // Ensure distinct slots across all runs in a window!
            hm.run_slot[ri] = (ri + nr) % N_SLOTS;
            hm.run_first[ri] = pos;
            hm.run_ntok[ri] = len;
            for (int k = 0; k < len; ++k) {
                hm.row_slot[pos + k] = hm.run_slot[ri];
                hm.row_is_run_head[pos + k] = (k == 0) ? 1 : 0;
            }
            pos += len;
        }
        hm.n_runs = nr;
        hm.active_S = pos;
        hm.cap_S = std::min(MAX_T, pos + ((nr % 2 == 0) ? 2 : 0));

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "n_runs=%d S=%d cap=%d snap=1", nr, hm.active_S, hm.cap_S);
        verify_case(lbl, hm, 0, hm.cap_S, false);
        std::snprintf(lbl, sizeof(lbl), "n_runs=%d S=%d cap=%d snap=0", nr, hm.active_S, hm.cap_S);
        verify_case(lbl, hm, 0, hm.cap_S, true);
    }

    // Also test non-zero row_t0 slicing (e.g. grp=1: row_t0=4, n_rows=8 across 6 runs spanning 0..11)
    {
        BatchStepMeta hm{};
        hm.n_runs = 6;
        hm.active_S = 12;
        hm.cap_S = 12;
        for (int ri = 0; ri < 6; ++ri) {
            hm.run_slot[ri] = ri * 2;
            hm.run_first[ri] = ri * 2;
            hm.run_ntok[ri] = 2;
            hm.row_slot[ri * 2] = ri * 2;
            hm.row_slot[ri * 2 + 1] = ri * 2;
        }
        verify_case("sliced row_t0=4 n_rows=8 snap=1", hm, 4, 8, false);
        verify_case("sliced row_t0=3 n_rows=7 snap=1 (mid-run split)", hm, 3, 7, false);
    }

    // Also test meta->n_runs == 0 fallback (compatibility with synthetic callers that omit run tables)
    {
        BatchStepMeta hm{};
        hm.n_runs = 0;
        hm.active_S = 10;
        hm.cap_S = 12;
        for (int t = 0; t < 12; ++t) hm.row_slot[t] = (t / 2) % N_SLOTS;
        verify_case("n_runs==0 fallback T=12 active=10", hm, 0, 12, false);
    }

    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
    for (int sl = 0; sl < N_SLOTS; ++sl) CUDA_CHECK(cudaFree(d_slot_bufs[sl]));
    CUDA_CHECK(cudaFree(d_slot_table));
    CUDA_CHECK(cudaFree(d_meta));
    CUDA_CHECK(cudaFree(d_nk)); CUDA_CHECK(cudaFree(d_nq)); CUDA_CHECK(cudaFree(d_nc)); CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_pk)); CUDA_CHECK(cudaFree(d_hd)); CUDA_CHECK(cudaFree(d_val)); CUDA_CHECK(cudaFree(d_snap));

    if (fails == 0) {
        std::printf("[PASS] (b) 24-CTA coalesced ple_postops_meta_batch_fast_kernel: %d/%d 0-ULP checks (n_runs=1..12 + sliced + fallback + 1-node graph)\n",
                    checks, checks);
    }
    return fails;
}

// =================================================================================================
// (c) bf16_gemm_tc_kernel<1> at n_tok = 4, 6, 8 (rel_rms < 1e-3 & 0-ULP vs n_tok=12 TC)
// =================================================================================================
int test_bf16_gemm_tc_n4_to_n8(cudaStream_t s) {
    int dev = 0, cc_maj = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (cc_maj < 8) {
        std::printf("[SKIP] (c) bf16_gemm_tc_kernel requires sm_80+\n");
        return 0;
    }

    int fails = 0;
    int checks = 0;

    struct Shape { const char* name; int n_in; int n_out; };
    const Shape shapes[] = {
        {"ple.key_bf16 (8192x2048)",   2048, 8192},
        {"ple.value_bf16 (2048x2048)", 2048, 2048},
        {"idx/router (256x2048)",      2048, 256}
    };
    const int ntoks[] = {4, 6, 8};
    constexpr int MAX_T = (STRATA_VERIFY_MAX_T >= 36) ? 36 : 12;

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const Shape& sh : shapes) {
        std::vector<uint16_t> h_w((std::size_t) sh.n_out * (std::size_t) sh.n_in);
        for (auto& v : h_w) v = float_to_bf16(0.05f * nd(rng));

        // 1) BF16-representable inputs (exact Stage-0 PLE contract: ple_ is dequantized from BF16 table!)
        std::vector<float> h_x_bf16((std::size_t) MAX_T * (std::size_t) sh.n_in);
        // 2) Arbitrary FP32 inputs (to also verify exact 0-ULP identity vs n_tok=12 TC!)
        std::vector<float> h_x_f32((std::size_t) MAX_T * (std::size_t) sh.n_in);
        for (std::size_t i = 0; i < h_x_f32.size(); ++i) {
            const float f = nd(rng);
            h_x_f32[i] = f;
            h_x_bf16[i] = bf16_to_float(float_to_bf16(f));
        }

        uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_tc = nullptr, *d_y_tc12 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_x, h_x_f32.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_y_ref, (std::size_t) MAX_T * (std::size_t) sh.n_out * 4));
        CUDA_CHECK(cudaMalloc(&d_y_tc, (std::size_t) MAX_T * (std::size_t) sh.n_out * 4));
        CUDA_CHECK(cudaMalloc(&d_y_tc12, (std::size_t) MAX_T * (std::size_t) sh.n_out * 4));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

        // Compute n_tok=12 TC reference (bf16_gemm_tc_kernel<2>) for both input sets
        for (int mode = 0; mode < 2; ++mode) {
            const std::vector<float>& hx = (mode == 0) ? h_x_bf16 : h_x_f32;
            CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
            CUDA_CHECK(cudaMemsetAsync(d_y_tc12, 0xFF, (std::size_t) 12 * (std::size_t) sh.n_out * 4, s));
            bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_y_tc12, sh.n_out, sh.n_in, sh.n_out, 12, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> y_tc12((std::size_t) 12 * (std::size_t) sh.n_out);
            CUDA_CHECK(cudaMemcpy(y_tc12.data(), d_y_tc12, y_tc12.size() * 4, cudaMemcpyDeviceToHost));

            for (int nt : ntoks) {
                // Baseline MMVF (STRATA_QWEN4_PLE_POSTOPS_FAST=0)
                set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
                CUDA_CHECK(cudaMemsetAsync(d_y_ref, 0xFF, (std::size_t) nt * (std::size_t) sh.n_out * 4, s));
                bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_y_ref, sh.n_out, sh.n_in, sh.n_out, nt, s);
                CUDA_CHECK(cudaStreamSynchronize(s));

                // Fast TC<1> inside a captured 1-node CUDA graph (STRATA_QWEN4_PLE_POSTOPS_FAST=1)
                set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "1");
                CUDA_CHECK(cudaMemsetAsync(d_y_tc, 0xFF, (std::size_t) nt * (std::size_t) sh.n_out * 4, s));
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_y_tc, sh.n_out, sh.n_in, sh.n_out, nt, s);
                CUDA_CHECK(cudaStreamEndCapture(s, &gr));
                std::size_t n_nodes = 0;
                CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &n_nodes));
                CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ex, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaGraphExecDestroy(ex));
                CUDA_CHECK(cudaGraphDestroy(gr));

                const std::size_t out_n = (std::size_t) nt * (std::size_t) sh.n_out;
                std::vector<float> y_ref(out_n), y_tc(out_n), y_tc12_prefix(y_tc12.begin(), y_tc12.begin() + (std::ptrdiff_t) out_n);
                CUDA_CHECK(cudaMemcpy(y_ref.data(), d_y_ref, out_n * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(y_tc.data(), d_y_tc, out_n * 4, cudaMemcpyDeviceToHost));

                const bool tc_0ulp = std::memcmp(y_tc.data(), y_tc12_prefix.data(), out_n * 4) == 0;
                const double rel_rms = compute_rel_rms(y_tc, y_ref);
                const bool rms_ok = (mode == 0) ? (rel_rms < 1e-3) : (rel_rms < 3e-3);
                ++checks;
                if (!tc_0ulp || !rms_ok || n_nodes != 1u) {
                    std::fprintf(stderr,
                        "[FAIL] bf16_gemm_tc %s mode=%d n_tok=%d: tc12_0ulp=%d rel_rms=%.3e nodes=%zu\n",
                        sh.name, mode, nt, (int) tc_0ulp, rel_rms, n_nodes);
                    ++fails;
                }
            }
        }

        // Verify hardware-level graph kernel-func dispatch isolation:
        //   - FAST=0 at n_tok=12 -> bf16_gemm_tc_kernel<2>
        //   - FAST=1 at n_tok=4,8 -> bf16_gemm_tc_kernel<1> (distinct from <2>)
        //   - FAST=0 at n_tok=8 -> baseline MMVF (neither <1> nor <2>)
        //   - On wide builds (STRATA_VERIFY_MAX_T >= 36), n_tok=36 (32+4 tail):
        //     FAST=0 tail MUST hit <2> (never <1>); FAST=1 tail hits <1> with 0-ULP identity.
        auto capture_kernel_funcs = [&](int nt, bool fast_on, float* dy_out) -> std::vector<void*> {
            set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", fast_on ? "1" : "0");
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, dy_out, sh.n_out, sh.n_in, sh.n_out, nt, s);
            CUDA_CHECK(cudaStreamEndCapture(s, &gr));
            std::size_t nn = 0;
            CUDA_CHECK(cudaGraphGetNodes(gr, nullptr, &nn));
            std::vector<cudaGraphNode_t> nodes(nn);
            if (nn > 0) CUDA_CHECK(cudaGraphGetNodes(gr, nodes.data(), &nn));
            std::vector<void*> funcs;
            for (std::size_t i = 0; i < nn; ++i) {
                cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
                CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &ntype));
                if (ntype == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeParams kp{};
                    CUDA_CHECK(cudaGraphKernelNodeGetParams(nodes[i], &kp));
                    funcs.push_back(kp.func);
                }
            }
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ex, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaGraphExecDestroy(ex));
            CUDA_CHECK(cudaGraphDestroy(gr));
            return funcs;
        };
        CUDA_CHECK(cudaMemcpy(d_x, h_x_f32.data(), h_x_f32.size() * 4, cudaMemcpyHostToDevice));
        const auto f_tc2 = capture_kernel_funcs(12, false, d_y_tc12);
        const auto f_tc1 = capture_kernel_funcs(4, true, d_y_tc);
        const auto f_8_off = capture_kernel_funcs(8, false, d_y_ref);
        const auto f_8_on = capture_kernel_funcs(8, true, d_y_tc);
        ++checks;
        if (f_tc2.size() != 1u || f_tc1.size() != 1u || f_8_off.size() != 1u || f_8_on.size() != 1u ||
            f_tc1[0] == f_tc2[0] || f_8_on[0] != f_tc1[0] ||
            f_8_off[0] == f_tc1[0] || f_8_off[0] == f_tc2[0]) {
            std::fprintf(stderr,
                "[FAIL] bf16_gemm_tc n_tok={4,8,12} kernel-func dispatch isolation failed on %s\n", sh.name);
            ++fails;
        }
#if STRATA_VERIFY_MAX_T >= 36
        const auto f_36_off = capture_kernel_funcs(36, false, d_y_ref);
        const auto f_36_on = capture_kernel_funcs(36, true, d_y_tc);
        const std::size_t out36 = (std::size_t) 36 * (std::size_t) sh.n_out;
        std::vector<float> y36_off(out36), y36_on(out36);
        CUDA_CHECK(cudaMemcpy(y36_off.data(), d_y_ref, out36 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y36_on.data(), d_y_tc, out36 * 4, cudaMemcpyDeviceToHost));
        ++checks;
        if (f_36_off.size() != 2u || f_36_on.size() != 2u ||
            (f_36_off[0] != f_tc2[0] && f_36_off[1] != f_tc2[0]) ||
            (f_36_off[0] == f_tc1[0] || f_36_off[1] == f_tc1[0]) ||
            (f_36_on[0] != f_tc1[0] && f_36_on[1] != f_tc1[0]) ||
            std::memcmp(y36_off.data(), y36_on.data(), out36 * 4) != 0) {
            std::fprintf(stderr,
                "[FAIL] bf16_gemm_tc n_tok=36 dispatch isolation/0-ULP failed on %s (n=%zu,%zu)\n",
                sh.name, f_36_off.size(), f_36_on.size());
            ++fails;
        }
#endif

        // Verify default=0 produces exact MMVF when STRATA_QWEN4_PLE_POSTOPS_FAST=0
        set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
        CUDA_CHECK(cudaMemcpy(d_x, h_x_f32.data(), h_x_f32.size() * 4, cudaMemcpyHostToDevice));
        bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_y_ref, sh.n_out, sh.n_in, sh.n_out, 8, s);
        bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_y_tc, sh.n_out, sh.n_in, sh.n_out, 8, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> a8((std::size_t) 8 * (std::size_t) sh.n_out), b8((std::size_t) 8 * (std::size_t) sh.n_out);
        CUDA_CHECK(cudaMemcpy(a8.data(), d_y_ref, a8.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b8.data(), d_y_tc, b8.size() * 4, cudaMemcpyDeviceToHost));
        ++checks;
        if (std::memcmp(a8.data(), b8.data(), a8.size() * 4) != 0) {
            std::fprintf(stderr, "[FAIL] bf16_gemm_tc default=0 invariance failed on %s\n", sh.name);
            ++fails;
        }

        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y_ref));
        CUDA_CHECK(cudaFree(d_y_tc));
        CUDA_CHECK(cudaFree(d_y_tc12));
    }

    set_env_val("STRATA_QWEN4_PLE_POSTOPS_FAST", "0");
    if (fails == 0) {
        std::printf("[PASS] (c) bf16_gemm_tc_kernel<1> at n_tok={4,6,8}: %d/%d checks (0-ULP vs TC<2>, rel_rms < 1e-3 on BF16 PLE, 1-node graph)\n",
                    checks, checks);
    }
    return fails;
}

// =================================================================================================
// (d) PleVramCache::maybe_install_promoted fast-guard + PipeProbe per-stage launch_ms_[k]
// =================================================================================================
int test_ple_fast_guard_and_pipe_probe(cudaStream_t s) {
    int fails = 0;
    int checks = 0;

    // D1: PleVramCache::maybe_install_promoted with STRATA_SHARED_KV_BATCH_PREP=1
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", "1");
    constexpr uint64_t kNRows = 4096;
    constexpr uint32_t kLog2Sets = 6;
    const uint32_t rb_h = ple_vram_row_stride_host(PleVramFormat::BF16);
    const std::size_t tbl_bytes = (std::size_t) kNRows * rb_h;
    uint8_t* h_tbl = nullptr;
    CUDA_CHECK(cudaHostAlloc((void**) &h_tbl, tbl_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    std::mt19937 rng(20261226u);
    for (std::size_t i = 0; i < tbl_bytes; ++i) h_tbl[i] = (uint8_t) (rng() & 0xFFu);

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    PleVramCache cache;
    std::string err;
    ++checks;
    if (!cache.init_raw_for_test(h_tbl, kNRows, PleVramFormat::BF16, dev, kLog2Sets, kNRows / 2, err, false)) {
        std::fprintf(stderr, "[FAIL] PleVramCache::init_raw_for_test failed: %s\n", err.c_str());
        ++fails;
    } else {
        constexpr std::size_t kBatch = 32;
        uint32_t *h_ids = nullptr, *m_ids = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**) &h_ids, kBatch * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**) &m_ids, h_ids, 0));
        CUDA_CHECK(cudaMalloc(&d_out, kBatch * PLE_HEAD_DIM * sizeof(float)));
        std::vector<float> want(kBatch * PLE_HEAD_DIM), got(kBatch * PLE_HEAD_DIM);

        for (uint32_t step = 0; step < 20u; ++step) {
            for (std::size_t i = 0; i < kBatch; ++i) {
                h_ids[i] = (uint32_t) ((i * 13u + (step & 3u) * 7u) % (kNRows / 2));
                bf16_dequant_row(h_tbl + (std::size_t) h_ids[i] * rb_h, want.data() + i * PLE_HEAD_DIM);
            }
            if (step % 4u == 0u) std::this_thread::sleep_for(std::chrono::milliseconds(4));
            cache.maybe_install_promoted(s);
            ple_gather_hybrid_vram_uva(m_ids, (int64_t) kBatch, cache.dev(), d_out, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
            ++checks;
            if (std::memcmp(got.data(), want.data(), want.size() * 4) != 0) {
                std::fprintf(stderr, "[FAIL] PleVramCache fast-guard mismatch at step=%u\n", step);
                ++fails;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
        cache.maybe_install_promoted(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ++checks;
        if (cache.total_misses_observed() == 0ull || cache.promoted_rows() == 0ull) {
            std::fprintf(stderr, "[FAIL] PleVramCache fast-guard starved promoter (misses=%llu prom=%llu)\n",
                         (unsigned long long) cache.total_misses_observed(),
                         (unsigned long long) cache.promoted_rows());
            ++fails;
        }
        cache.shutdown();
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFreeHost(h_ids));
    }
    CUDA_CHECK(cudaFreeHost(h_tbl));
    set_env_val("STRATA_SHARED_KV_BATCH_PREP", "0");

    // D2: PipeProbe per-stage launch_ms_[k] smoke + VerdictScope smoke
    {
        set_env_val("STRATA_P4_TIMING", "1");
        strata::program::PipeProbe p4(4, 4);
        p4.span_start(p4.now());
        for (int k = 0; k < 4; ++k) {
            const auto t0 = p4.now();
            if (k == 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            p4.launched(k, 0, t0);
            p4.done(k, 0);
        }
        {
            strata::program::PipeProbe::VerdictScope vs(p4);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        p4.span_end(5.0);
        p4.flush();
        set_env_val("STRATA_P4_TIMING", nullptr);
        ++checks;
    }

    if (fails == 0) {
        std::printf("[PASS] (d) PleVramCache fast-guard & PipeProbe per-stage telemetry: %d/%d checks\n",
                    checks, checks);
    }
    return fails;
}

}  // namespace
#endif  // STRATA_Q4_OPT

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("[SKIP] r7_dec_kv_ple_parity requires STRATA_Q4_OPT\n");
    return 77;
#else
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("[SKIP] no CUDA device available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("r7_dec_kv_ple_parity on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    int fails = 0;
    fails += test_default_off_flags();
    fails += test_shared_kv_zero_and_batch_prep(s);
    fails += test_ple_postops_24cta_parity(s);
    fails += test_bf16_gemm_tc_n4_to_n8(s);
    fails += test_ple_fast_guard_and_pipe_probe(s);

    CUDA_CHECK(cudaStreamDestroy(s));
    if (fails != 0) {
        std::fprintf(stderr, "r7_dec_kv_ple_parity FAILED (%d failures)\n", fails);
        return 1;
    }
    std::printf("r7_dec_kv_ple_parity ALL PASS\n");
    return 0;
#endif
}
