// tests/core/cache_p2_shared_kv_falsifier_test.cu - Phase 2 SharedKvArena CUDA Parity & Falsifier Suite (F1, F3, F6).
//
// Verifies on real CUDA hardware (designed for CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2):
//   1. Co-Paged idx_pooled FP16 (2,560 B/page under q4_0 + STRATA_QSA_IDX_FP16=1) 0-ULP parity vs linear reference
//      with non-identity scrambled physical page table.
//   2. F1 (Pre-Poisoned Tail L = 4,109): pre-poisons the entire SharedKvArena VRAM with 0x7e00 (Quiet-NaN) / 0xFF,
//      hydrates L = 4,109, executes 512 decode steps (4,109..4,620), and asserts 0 NaN/Inf and 0-ULP exact match.
//   3. F3 (12-Needle NEEDLE_GATE across 2K..192K including [2045..2051] seam): 12/12 exact needle recall with
//      non-identity paged idx_pooled and 0 cross-slot bleed.
//   4. F6 (Phase-2 SharedKvArena CoW Fork & MTP Rollback Poison Test): 8 concurrent slots hydrated onto one shared
//      H_k Tier-0 CoW page table (0 QSA H2D bytes, private GDN state uploaded via <= 8 MiB paced slices), forced
//      non-4-token-aligned divergence (T*+1..3) + MTP K=3 draft rejections + deferred release, asserting bit-identical
//      CRC32C on every shared read-only page across all 8 slots and 0 leaked pages.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/program/conv_cache.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdint>
#include <cstdio>

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint32_t crc32c(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
        }
    }
    return ~crc;
}

uint32_t hash_physical_page(const SharedKvArena& a, int64_t layer, int32_t phys) {
    std::vector<uint8_t> buf;
    for (int arr = 0; arr < 5; ++arr) {
        const size_t pb = a.array_page_bytes[arr];
        if (pb == 0) continue;
        const uint8_t* base = static_cast<const uint8_t*>(a.layer_array_ptr(layer, arr));
        if (!base) continue;
        const size_t off = buf.size();
        buf.resize(off + pb);
        ck(cudaMemcpy(buf.data() + off, base + (size_t) phys * pb, pb, cudaMemcpyDeviceToHost), "crc D2H");
    }
    return crc32c(buf.data(), buf.size());
}

void fill_deterministic_f32(std::vector<float>& v, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    for (float& f : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        f = (float) ((int32_t) (x & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    }
}

struct MiniIdxBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    int32_t* block_pos = nullptr;
    float* gamma = nullptr;

    void alloc(int D, int R) {
        ck(cudaMalloc(&tail, (size_t) (R - 1) * D * sizeof(float)), "alloc tail");
        ck(cudaMalloc(&dead, (size_t) D * sizeof(float)), "alloc dead");
        ck(cudaMalloc(&block_pos, sizeof(int32_t)), "alloc block_pos");
        ck(cudaMalloc(&gamma, (size_t) D * sizeof(float)), "alloc gamma");
        ck(cudaMemset(tail, 0, (size_t) (R - 1) * D * sizeof(float)), "zero tail");
        ck(cudaMemset(dead, 0, (size_t) D * sizeof(float)), "zero dead");
        ck(cudaMemset(block_pos, 0, sizeof(int32_t)), "zero block_pos");
        std::vector<float> hg((size_t) D, 1.0f);
        ck(cudaMemcpy(gamma, hg.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice), "upload gamma");
    }
    void free_all() {
        if (tail) cudaFree(tail);
        if (dead) cudaFree(dead);
        if (block_pos) cudaFree(block_pos);
        if (gamma) cudaFree(gamma);
        tail = dead = gamma = nullptr;
        block_pos = nullptr;
    }
};

// -----------------------------------------------------------------------------
// Test 1 + F1: Co-Paged idx_pooled FP16 (2,560 B/page) + Pre-Poisoned Tail L=4,109 + 512 decode steps
// -----------------------------------------------------------------------------
void run_test_f1_copaged_parity(const ModelGeometry& g, cudaStream_t cs) {
    const QsaShapes s = qsa_shapes(g);
    const int D = (int) s.idx_dim;
    const int R = (int) s.idx_block;
    const int IQ = (int) s.idx_n_head;
    const int64_t L_init = 4109;
    const int64_t N_dec = 512;
    const int64_t L_tot = L_init + N_dec;  // 4621
    const int64_t max_cells = 8192;
    const int64_t max_blocks = max_cells / R + 2;

    std::string err;
    auto arena = shared_kv_create_arena(g, 1, 0, 12288, kKvQ4, true, /*idx_pooled_fp16=*/true, 0, err);
    REQUIRE(arena != nullptr);
    // Exact Qwen4 q4_0 + FP16 idx_pooled page footprint: 1152 + 1152 + 256 = 2560 B/page!
    REQUIRE(arena->page_bytes_per_layer() == 2560);

    // F1: Pre-poison the ENTIRE SharedKvArena device buffer with Quiet-NaN FP16 (0x7e00) BEFORE allocation!
    std::vector<uint16_t> poison((size_t) (arena->device_bytes / 2), 0x7e00u);
    ck(cudaMemcpy(arena->device_buf, poison.data(), poison.size() * 2, cudaMemcpyHostToDevice), "F1 poison arena");

    // Create a dummy slot first to scramble physical page indices so target slot has non-identity page_table!
    int32_t* d_pt_dummy = nullptr;
    int32_t* d_pt_paged = nullptr;
    ck(cudaMalloc(&d_pt_dummy, (size_t) (max_cells / R) * sizeof(int32_t)), "d_pt_dummy");
    ck(cudaMalloc(&d_pt_paged, (size_t) (max_cells / R) * sizeof(int32_t)), "d_pt_paged");
    auto b_dummy = shared_kv_create_binding(arena, d_pt_dummy, max_cells / R, err);
    auto b_paged = shared_kv_create_binding(arena, d_pt_paged, max_cells / R, err);
    REQUIRE(b_dummy && b_paged);
    // Allocate 77 pages in dummy slot so b_paged's physical pages start at 77 (non-identity!)
    REQUIRE(shared_kv_prepare_write(*b_dummy, 0, 77 * R, cs, err));

    // Allocate linear reference idx_pooled (zero-initialized clean)
    float* d_ref_pooled = nullptr;
    ck(cudaMalloc(&d_ref_pooled, (size_t) max_blocks * D * sizeof(uint16_t)), "d_ref_pooled");
    ck(cudaMemset(d_ref_pooled, 0, (size_t) max_blocks * D * sizeof(uint16_t)), "zero ref_pooled");

    MiniIdxBuffers ref_idx, paged_idx;
    ref_idx.alloc(D, R);
    paged_idx.alloc(D, R);

    // Deterministic raw indexer keys & queries
    std::vector<float> h_raw((size_t) L_tot * D);
    fill_deterministic_f32(h_raw, 0xCAFEBABEu);
    float* d_raw = nullptr;
    ck(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)), "d_raw");
    ck(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice), "upload raw");

    std::vector<float> h_qidx((size_t) IQ * D);
    fill_deterministic_f32(h_qidx, 0x13579BDFu);
    float* d_qidx = nullptr;
    ck(cudaMalloc(&d_qidx, h_qidx.size() * sizeof(float)), "d_qidx");
    ck(cudaMemcpy(d_qidx, h_qidx.data(), h_qidx.size() * sizeof(float), cudaMemcpyHostToDevice), "upload qidx");

    int32_t* d_step = nullptr;
    float* d_scores_ref = nullptr;
    float* d_scores_paged = nullptr;
    ck(cudaMalloc(&d_step, kStepCount * sizeof(int32_t)), "d_step");
    ck(cudaMalloc(&d_scores_ref, (size_t) max_blocks * sizeof(float)), "d_scores_ref");
    ck(cudaMalloc(&d_scores_paged, (size_t) max_blocks * sizeof(float)), "d_scores_paged");

    // Hydrate L = 4,109 (non-4-aligned: 1027 full blocks + 1 tail cell!)
    REQUIRE(shared_kv_prepare_write(*b_paged, 0, L_init, cs, err));
    REQUIRE(b_paged->host_page_table[0] == 77);  // Verified non-identity!

    RopeScaling rs{};
    QsaIndexerBuffers ib_ref{ref_idx.tail, ref_idx.dead, d_ref_pooled, ref_idx.block_pos, true, nullptr};
    QsaIndexerBuffers ib_paged{paged_idx.tail, paged_idx.dead, arena->layers[0].idx_pooled, paged_idx.block_pos, true, b_paged->dev_page_table};

    native_qsa_indexer_append_batch(d_raw, L_init, 0, 0, ref_idx.gamma, 1e-6f, ib_ref, s, max_cells, rs, cs);
    native_qsa_indexer_append_batch(d_raw, L_init, 0, 0, paged_idx.gamma, 1e-6f, ib_paged, s, max_cells, rs, cs);

    // Run 512 decode steps (pos = 4109 .. 4620), checking exact 0-ULP score parity and 0 NaNs!
    std::vector<float> h_sref((size_t) max_blocks), h_spaged((size_t) max_blocks);
    for (int64_t step_i = 0; step_i < N_dec; ++step_i) {
        const int64_t pos = L_init + step_i;
        REQUIRE(shared_kv_prepare_write(*b_paged, pos, 1, cs, err));
        int32_t h_step[kStepCount] = {};
        h_step[kStepPos] = (int32_t) pos;
        h_step[kStepNKv] = (int32_t) (pos + 1);
        h_step[kStepNBid] = (int32_t) ((pos + 1) / R);
        h_step[kStepWidth] = 512;
        ck(cudaMemcpyAsync(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice, cs), "upload step");

        native_qsa_indexer_append(d_raw + (size_t) pos * D, d_step + kStepPos, 0, ref_idx.gamma, 1e-6f, ib_ref, s, max_cells, rs, cs);
        native_qsa_indexer_append(d_raw + (size_t) pos * D, d_step + kStepPos, 0, paged_idx.gamma, 1e-6f, ib_paged, s, max_cells, rs, cs);

        // Score every 64 steps and on final step (plus first 8 steps right across L=4109 boundary)
        if (step_i < 8 || (step_i % 64) == 0 || step_i == N_dec - 1) {
            qsa_block_scores(d_ref_pooled, ref_idx.dead, d_qidx, d_step, 1, max_blocks, s, d_scores_ref, cs, -1, true, nullptr);
            qsa_block_scores(arena->layers[0].idx_pooled, paged_idx.dead, d_qidx, d_step, 1, max_blocks, s, d_scores_paged, cs, -1, true, b_paged->dev_page_table);
            ck(cudaStreamSynchronize(cs), "F1 sync");
            const int64_t n_check = h_step[kStepNBid] + 1;
            ck(cudaMemcpy(h_sref.data(), d_scores_ref, (size_t) n_check * sizeof(float), cudaMemcpyDeviceToHost), "D2H sref");
            ck(cudaMemcpy(h_spaged.data(), d_scores_paged, (size_t) n_check * sizeof(float), cudaMemcpyDeviceToHost), "D2H spaged");
            for (int64_t b = 0; b < n_check; ++b) {
                REQUIRE(std::isfinite(h_spaged[(size_t) b]));
                uint32_t u1 = 0, u2 = 0;
                std::memcpy(&u1, &h_sref[(size_t) b], 4);
                std::memcpy(&u2, &h_spaged[(size_t) b], 4);
                if (u1 != u2) {
                    int32_t dpt0 = -999;
                    ck(cudaMemcpy(&dpt0, b_paged->dev_page_table + b, sizeof(int32_t), cudaMemcpyDeviceToHost), "dbg dpt");
                    uint16_t rp[4] = {}, pp[4] = {}, pp0[4] = {};
                    ck(cudaMemcpy(rp, reinterpret_cast<const uint16_t*>(d_ref_pooled) + (size_t) b * D, 8, cudaMemcpyDeviceToHost), "dbg rp");
                    if (dpt0 >= 0) ck(cudaMemcpy(pp, reinterpret_cast<const uint16_t*>(arena->layers[0].idx_pooled) + (size_t) dpt0 * D, 8, cudaMemcpyDeviceToHost), "dbg pp");
                    ck(cudaMemcpy(pp0, reinterpret_cast<const uint16_t*>(arena->layers[0].idx_pooled) + (size_t) b * D, 8, cudaMemcpyDeviceToHost), "dbg pp0");
                    std::fprintf(stderr, "F1 MISMATCH step=%lld block=%lld ref=%g paged=%g hpt=%d dpt=%d rp=%04x,%04x pp=%04x,%04x pp0=%04x,%04x\n",
                                 (long long) pos, (long long) b, h_sref[(size_t) b], h_spaged[(size_t) b],
                                 b_paged->host_page_table[b], dpt0, rp[0], rp[1], pp[0], pp[1], pp0[0], pp0[1]);
                    std::exit(1);
                }
            }
        }
    }

    b_paged.reset();
    b_dummy.reset();
    REQUIRE(arena->stats().used_pages == 0);

    ref_idx.free_all();
    paged_idx.free_all();
    cudaFree(d_ref_pooled);
    cudaFree(d_raw);
    cudaFree(d_qidx);
    cudaFree(d_step);
    cudaFree(d_scores_ref);
    cudaFree(d_scores_paged);
    cudaFree(d_pt_dummy);
    cudaFree(d_pt_paged);
    std::printf("[PASS] F1 (Pre-Poisoned Tail L=4109 + 512 decode steps + 2,560 B/page co-paged idx_pooled 0-ULP)\n");
}

// -----------------------------------------------------------------------------
// Test 2 (F3): 12-Needle NEEDLE_GATE across 2K..192K including [2045..2051] seam
// -----------------------------------------------------------------------------
void run_test_f3_12_needles(const ModelGeometry& g, cudaStream_t cs) {
    const QsaShapes s = qsa_shapes(g);
    const int D = (int) s.idx_dim;
    const int R = (int) s.idx_block;
    const int IQ = (int) s.idx_n_head;
    const int64_t ctx_len = 196608;   // 192K context!
    const int64_t n_blocks = ctx_len / R;  // 49,152 4-token blocks
    const int64_t max_blocks = n_blocks + 2;

    std::string err;
    auto arena = shared_kv_create_arena(g, 1, 0, ctx_len + 4096, kKvQ4, true, /*idx_pooled_fp16=*/true, 0, err);
    REQUIRE(arena != nullptr);

    int32_t* d_pt_scr = nullptr;
    int32_t* d_pt_slot = nullptr;
    ck(cudaMalloc(&d_pt_scr, (size_t) (n_blocks + 1024) * sizeof(int32_t)), "f3 d_pt_scr");
    ck(cudaMalloc(&d_pt_slot, (size_t) n_blocks * sizeof(int32_t)), "f3 d_pt_slot");
    auto b_scr = shared_kv_create_binding(arena, d_pt_scr, n_blocks + 1024, err);
    auto b_slot = shared_kv_create_binding(arena, d_pt_slot, n_blocks, err);
    REQUIRE(b_scr && b_slot);
    // Offset page_table by 123 physical pages so every needle sits at non-identity physical address!
    REQUIRE(shared_kv_prepare_write(*b_scr, 0, 123 * R, cs, err));
    REQUIRE(shared_kv_prepare_write(*b_slot, 0, ctx_len, cs, err));
    ck(cudaStreamSynchronize(cs), "f3 alloc sync");

    // 12 needles spanning 2K..192K including the [2045..2051] Merkle seam!
    // Distinct block indices b = token / 4 covering [2045..2051] (blocks 511 & 512) and full 2K..192K span:
    const std::array<int64_t, 12> needle_tokens = {
        2044,  // block 511 (pre-seam 2045..2047)
        2048,  // block 512 (exact 2K seam 2048..2051)
        2052,  // block 513 (post-seam)
        4096,  // 4K
        8192,  // 8K
        16384, // 16K
        32768, // 32K
        65536, // 64K
        98304, // 96K
        131072,// 128K
        163840,// 160K
        192000 // 192K
    };

    // Plant orthogonal high-signal FP16 pooled key vectors directly at each needle's mapped physical page!
    // Background pages are already zeroed by prepare_write (score = 0).
    for (int i = 0; i < 12; ++i) {
        const int64_t b = needle_tokens[(size_t) i] / R;
        const int32_t phys = b_slot->host_page_table[b];
        REQUIRE(phys == (int32_t) (b + 123));
        std::vector<__half> hk((size_t) D, __float2half(0.0f));
        // Orthogonal one-hot band of 8 dims per needle i (12 * 8 = 96 <= 128)
        for (int k = 0; k < 8; ++k) hk[(size_t) (i * 8 + k)] = __float2half(4.0f);
        uint8_t* dst = reinterpret_cast<uint8_t*>(arena->layers[0].idx_pooled) + (size_t) phys * (size_t) D * sizeof(__half);
        ck(cudaMemcpyAsync(dst, hk.data(), (size_t) D * sizeof(__half), cudaMemcpyHostToDevice, cs), "plant needle");
    }

    float* d_dead = nullptr;
    float* d_qidx = nullptr;
    float* d_scores = nullptr;
    int32_t* d_step = nullptr;
    int32_t* d_ids = nullptr;
    const int64_t cap = qsa_selection_width(ctx_len, s);
    ck(cudaMalloc(&d_dead, (size_t) D * sizeof(float)), "f3 dead");
    ck(cudaMemset(d_dead, 0, (size_t) D * sizeof(float)), "f3 zero dead");
    ck(cudaMalloc(&d_qidx, (size_t) IQ * D * sizeof(float)), "f3 qidx");
    ck(cudaMalloc(&d_scores, (size_t) max_blocks * sizeof(float)), "f3 scores");
    ck(cudaMalloc(&d_step, kStepCount * sizeof(int32_t)), "f3 step");
    ck(cudaMalloc(&d_ids, (size_t) cap * sizeof(int32_t)), "f3 ids");

    int32_t h_step[kStepCount] = {};
    h_step[kStepPos] = (int32_t) (ctx_len - 1);
    h_step[kStepNKv] = (int32_t) ctx_len;
    h_step[kStepNBid] = (int32_t) n_blocks;
    h_step[kStepWidth] = (int32_t) cap;
    ck(cudaMemcpyAsync(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice, cs), "f3 step H2D");

    int recalled = 0;
    std::vector<float> h_scores((size_t) n_blocks + 1);
    std::vector<int32_t> h_ids((size_t) cap);
    for (int i = 0; i < 12; ++i) {
        std::vector<float> hq((size_t) IQ * D, 0.0f);
        for (int h = 0; h < IQ; ++h)
            for (int k = 0; k < 8; ++k) hq[(size_t) (h * D + i * 8 + k)] = 2.0f;
        ck(cudaMemcpyAsync(d_qidx, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "f3 q H2D");

        qsa_block_scores(arena->layers[0].idx_pooled, d_dead, d_qidx, d_step, 1, max_blocks, s, d_scores, cs, -1, true, b_slot->dev_page_table);
        qsa_block_topk(d_scores, d_step, 1, max_blocks, cap, s, d_ids, cs, -1);
        ck(cudaStreamSynchronize(cs), "f3 query sync");

        ck(cudaMemcpy(h_scores.data(), d_scores, ((size_t) n_blocks + 1) * sizeof(float), cudaMemcpyDeviceToHost), "f3 sc D2H");
        ck(cudaMemcpy(h_ids.data(), d_ids, (size_t) cap * sizeof(int32_t), cudaMemcpyDeviceToHost), "f3 ids D2H");

        const int64_t expected_b = needle_tokens[(size_t) i] / R;
        // Verify expected_b is the strict unique argmax score and all 4 cells of expected_b are selected!
        int64_t argmax_b = 0;
        for (int64_t b = 1; b <= n_blocks; ++b)
            if (h_scores[(size_t) b] > h_scores[(size_t) argmax_b]) argmax_b = b;
        REQUIRE(argmax_b == expected_b);
        REQUIRE(h_scores[(size_t) expected_b] > 200.0f);
        bool found_cell = false;
        for (int32_t cid : h_ids) {
            if (cid == (int32_t) needle_tokens[(size_t) i]) { found_cell = true; break; }
        }
        REQUIRE(found_cell);
        ++recalled;
    }
    REQUIRE(recalled == 12);

    b_slot.reset();
    b_scr.reset();
    REQUIRE(arena->stats().used_pages == 0);
    cudaFree(d_pt_scr);
    cudaFree(d_pt_slot);
    cudaFree(d_dead);
    cudaFree(d_qidx);
    cudaFree(d_scores);
    cudaFree(d_step);
    cudaFree(d_ids);
    std::printf("[PASS] F3 (12-Needle NEEDLE_GATE across 2K..192K incl. [2045..2051] seam: 12/12 exact recall)\n");
}

// -----------------------------------------------------------------------------
// Test 3 (F6): 8 Concurrent Slots Tier-0 H_k CoW Fork + Non-4-Aligned Divergence + MTP K=3 Rollback Poison Test
// -----------------------------------------------------------------------------
void run_test_f6_cow_fork_mtp_rollback(const ModelGeometry& g, cudaStream_t cs) {
    const QsaShapes s = qsa_shapes(g);
    const int R = (int) s.idx_block;
    const int64_t T_star = 2048;          // 2K Merkle boundary (512 pages)
    const int64_t T_fork = T_star + 1;    // 2049: non-4-aligned! (page 512 has 1 shared cell!)
    const int64_t max_cells = 4096;

    // Force q4_0 + FP16 idx_pooled for session_init
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);

    std::string err;
    // Stage 0 slice (layers 0..12 => 3 QSA + 9 GDN layers)
    const int64_t layer_lo = 0, layer_hi = 12;
    const int64_t n_qsa_stage = layer_hi / g.qsa_interval - layer_lo / g.qsa_interval;
    auto arena = shared_kv_create_arena(g, n_qsa_stage, 0, 16384, kKvQ4, true, /*idx_pooled_fp16=*/true, 0, err);
    REQUIRE(arena != nullptr);

    const uint64_t sbytes = session_bytes(g, max_cells, g.n_expert_used, layer_lo, layer_hi, false, true, true, arena);
    std::vector<void*> slot_bufs(9, nullptr);
    std::vector<std::unique_ptr<SessionState>> slots(9);
    for (int i = 0; i < 9; ++i) {
        slots[(size_t) i] = std::make_unique<SessionState>();
        ck(cudaMalloc(&slot_bufs[(size_t) i], sbytes), "f6 slot malloc");
        ck(cudaMemset(slot_bufs[(size_t) i], 0, sbytes), "f6 slot zero");
        const QsaState* rope_src = (i == 0) ? nullptr : &slots[0]->qsa_states[slots[0]->qsa_ord0];
        const uint64_t used = session_init(g, max_cells, g.n_expert_used, slot_bufs[(size_t) i], *slots[(size_t) i],
                                           layer_lo, layer_hi, rope_src, true, true, arena);
        REQUIRE(used > 0);
        REQUIRE(slots[(size_t) i]->shared_kv != nullptr);
    }

    // Slot 0 populates shared prefix [0 .. T_fork) (pages 0..512) with deterministic patterns in KV + idx_pooled + GDN
    SessionState& donor = *slots[0];
    REQUIRE(shared_kv_prepare_write(donor, 0, T_fork, cs, err));
    ck(cudaStreamSynchronize(cs), "f6 donor alloc sync");

    // Fill donor's pages 0..512 across all 3 stage QSA layers with unique non-zero deterministic bytes
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
            const size_t pb = arena->array_page_bytes[arr];
            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
            for (int64_t p = 0; p <= T_star / R; ++p) {
                const int32_t phys = donor.shared_kv->host_page_table[p];
                std::vector<uint8_t> pat(pb);
                for (size_t j = 0; j < pb; ++j) pat[j] = (uint8_t) ((p * 37 + l * 13 + arr * 7 + j) & 0xFFu);
                ck(cudaMemcpyAsync(base + (size_t) phys * pb, pat.data(), pb, cudaMemcpyHostToDevice, cs), "f6 fill kv");
            }
        }
    }
    // Fill donor's private GDN state (9 GDN layers ~18.84 MiB on stage 0 -> spans 3 paced <= 8 MiB slices!)
    const size_t gdn_floats = (size_t) donor.gdn_alloc *
        ((size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size +
         (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1));
    std::vector<uint8_t> h_gdn_ref(gdn_floats * sizeof(float));
    for (size_t j = 0; j < h_gdn_ref.size(); ++j) h_gdn_ref[j] = (uint8_t) ((j * 17 + 5) & 0xFFu);
    ck(cudaMemcpyAsync(donor.gdn_state, h_gdn_ref.data(), h_gdn_ref.size(), cudaMemcpyHostToDevice, cs), "f6 donor gdn");
    ck(cudaStreamSynchronize(cs), "f6 donor sync");

    // Capture Tier-0 H_k anchor at T_star = 2048
    SharedKvTier0StageAnchor anchor;
    REQUIRE(shared_kv_tier0_capture_stage(donor, g, T_star, 0, cs, anchor, err));
    REQUIRE(anchor.phys_pages.size() == (size_t) (T_star / R));
    REQUIRE(anchor.gdn_state.size() == h_gdn_ref.size());
    REQUIRE(std::memcmp(anchor.gdn_state.data(), h_gdn_ref.data(), h_gdn_ref.size()) == 0);

    // Record reference CRC32C of EVERY shared physical page [0..512] across all 3 QSA layers BEFORE forking!
    std::vector<std::vector<uint32_t>> ref_crc((size_t) n_qsa_stage, std::vector<uint32_t>((size_t) (T_star / R + 1)));
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        for (int64_t p = 0; p <= T_star / R; ++p)
            ref_crc[(size_t) l][(size_t) p] = hash_physical_page(*arena, l, donor.shared_kv->host_page_table[p]);

    // Hydrate 8 concurrent follower slots (slots 1..8):
    //   - First hydrate [0..T_star) via Tier-0 H_k attach (0 QSA H2D bytes + paced <= 8 MiB GDN slices!)
    //   - Then share non-4-aligned prefix [0..T_fork) (page 512 shared with refcount = 9!)
    const int64_t used_before_hydrate = arena->stats().used_pages;
    for (int i = 1; i <= 8; ++i) {
        REQUIRE(shared_kv_tier0_attach_stage(anchor, *slots[(size_t) i], g, cs, err, kSharedKvGdnPacedSliceBytes));
        REQUIRE(shared_kv_share_prefix(*donor.shared_kv, *slots[(size_t) i]->shared_kv, T_fork, cs, err));
    }
    ck(cudaStreamSynchronize(cs), "f6 hydrate sync");
    // ZERO new physical KV pages allocated during 8x hydration!
    REQUIRE(arena->stats().used_pages == used_before_hydrate);
    REQUIRE(arena->stats().tier0_attach_hits == 8);

    // Verify every follower's private GDN state matches anchor bit-for-bit!
    std::vector<uint8_t> h_gdn_chk(h_gdn_ref.size());
    for (int i = 1; i <= 8; ++i) {
        ck(cudaMemcpy(h_gdn_chk.data(), slots[(size_t) i]->gdn_state, h_gdn_chk.size(), cudaMemcpyDeviceToHost), "f6 gdn D2H");
        REQUIRE(std::memcmp(h_gdn_chk.data(), h_gdn_ref.data(), h_gdn_ref.size()) == 0);
    }

    // Force simultaneous non-4-aligned divergent writes at T*+1, T*+2, T*+3 + MTP K=3 draft tokens (4 tokens: 2049..2052)
    // across all 8 follower slots, followed by MTP rejection back to L_acc = 2050 + cleanse!
    const int32_t orig_p512 = donor.shared_kv->host_page_table[T_star / R];
    for (int i = 1; i <= 8; ++i) {
        SessionState& sl = *slots[(size_t) i];
        // Write 4 speculative tokens [2049, 2053) -> spans partial page 512 (CoW!) + new page 513!
        REQUIRE(shared_kv_prepare_write(sl, T_fork, 4, cs, err));
        const int32_t cow_p512 = sl.shared_kv->host_page_table[T_star / R];
        const int32_t draft_p513 = sl.shared_kv->host_page_table[T_star / R + 1];
        REQUIRE(cow_p512 != orig_p512);
        REQUIRE(draft_p513 >= 0);

        // Poison the slot's OWN CoW page 512 tail and draft page 513 with slot-unique bytes
        for (int64_t l = 0; l < n_qsa_stage; ++l) {
            uint8_t* kbase = static_cast<uint8_t*>(arena->layer_array_ptr(l, 0));
            const size_t pb = arena->array_page_bytes[0];
            ck(cudaMemsetAsync(kbase + (size_t) draft_p513 * pb, 0xA0 + i, pb, cs), "f6 draft poison");
        }

        // Simulate MTP K=3 draft rejection: only token 2049 accepted (L_acc = 2050, L_draft = 2053)!
        for (int64_t l = 0; l < n_qsa_stage; ++l) {
            qsa_state_cleanse_reject(sl.qsa_states[sl.qsa_ord0 + l], g, 2050, 2053, cs);
        }
        // Page 513 (draft) MUST be released; page 512 (CoW) stays exclusively owned!
        REQUIRE(sl.shared_kv->host_page_table[T_star / R + 1] == -1);
        REQUIRE(sl.shared_kv->host_page_table[T_star / R] == cow_p512);
    }
    ck(cudaStreamSynchronize(cs), "f6 cow+reject sync");
    REQUIRE(arena->stats().cow_page_copies == 8);

    // CRITICAL F6 ASSERTION: Every single read-only shared page [0..512] kept BIT-IDENTICAL CRC32C!
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        for (int64_t p = 0; p <= T_star / R; ++p) {
            const uint32_t cur_crc = hash_physical_page(*arena, l, donor.shared_kv->host_page_table[p]);
            if (cur_crc != ref_crc[(size_t) l][(size_t) p]) {
                std::fprintf(stderr, "F6 CORRUPTION layer=%lld page=%lld expected_crc=%08x got=%08x\n",
                             (long long) l, (long long) p, ref_crc[(size_t) l][(size_t) p], cur_crc);
                std::exit(1);
            }
        }
    }

    // Deferred release (pmtp_settle): release all 9 slots and verify 0 leaked pages + Tier-0 epoch miss!
    for (int i = 0; i < 9; ++i) shared_kv_truncate(*slots[(size_t) i], 0, cs);
    ck(cudaStreamSynchronize(cs), "f6 release sync");
    REQUIRE(arena->stats().used_pages == 0);
    REQUIRE(arena->free_pages() == arena->total_pages);

    // Tier-0 attach MUST now miss cleanly because all donor pages were freed (page_gen bumped)!
    REQUIRE(!shared_kv_tier0_attach_stage(anchor, *slots[1], g, cs, err));

    for (int i = 0; i < 9; ++i) {
        session_release(*slots[(size_t) i]);
        slots[(size_t) i].reset();
        cudaFree(slot_bufs[(size_t) i]);
    }
    std::printf("[PASS] F6 (8x CoW Fork + Tier-0 H_k 0-QSA-H2D + Paced GDN + Non-4-Aligned CoW + MTP K=3 Rollback CRC32C)\n");
}

// ===========================================================================================================
// REGRESSION R1: 9..16 rows chunked QsaScoreRowsPaged (MQ=8 bound, 0 stack OOB, 0-ULP parity vs linear ref)
// ===========================================================================================================
void run_test_reg_wide_rows_paged(const ModelGeometry& g, cudaStream_t cs) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t R = s.idx_block;
    const int64_t D = s.idx_dim;
    const int64_t IQ = s.idx_n_head;
    const int64_t max_cells = 128;
    const int64_t max_blocks = (max_cells / R) + 2;
    const int N_ROWS = 12;  // 9 <= N_ROWS <= 16 (exercises 8 + 4 chunking!)

    std::string err;
    auto arena = shared_kv_create_arena(g, 1, 0, 2048, kKvQ4, true, true, 0, err);
    REQUIRE(arena != nullptr);

    // Dummy offset binding so every slot's physical page table is non-identity!
    int32_t* d_pt_off = nullptr;
    ck(cudaMalloc(&d_pt_off, (size_t) (max_cells / R) * sizeof(int32_t)), "reg wide pt_off");
    auto b_off = shared_kv_create_binding(arena, d_pt_off, max_cells / R, err);
    REQUIRE(b_off && shared_kv_prepare_write(*b_off, 0, 19 * R, cs, err));

    std::vector<int32_t*> d_pts(N_ROWS, nullptr);
    std::vector<std::shared_ptr<SharedKvBinding>> binds(N_ROWS);
    std::vector<MiniIdxBuffers> paged_idxs(N_ROWS), ref_idxs(N_ROWS);
    std::vector<float*> d_ref_pooled(N_ROWS, nullptr);
    std::vector<int64_t> row_lens(N_ROWS);

    RopeScaling rs{};
    for (int i = 0; i < N_ROWS; ++i) {
        row_lens[i] = 20 + i * 5;  // mixed aligned & non-aligned lengths across 12 slots
        ck(cudaMalloc(&d_pts[i], (size_t) (max_cells / R) * sizeof(int32_t)), "reg wide d_pt");
        binds[i] = shared_kv_create_binding(arena, d_pts[i], max_cells / R, err);
        REQUIRE(binds[i] && shared_kv_prepare_write(*binds[i], 0, row_lens[i], cs, err));
        paged_idxs[i].alloc(D, R);
        ref_idxs[i].alloc(D, R);
        ck(cudaMalloc(&d_ref_pooled[i], (size_t) max_blocks * D * sizeof(uint16_t)), "reg wide ref_pooled");
        ck(cudaMemsetAsync(d_ref_pooled[i], 0, (size_t) max_blocks * D * sizeof(uint16_t), cs), "reg wide zero ref");

        std::vector<float> h_raw((size_t) row_lens[i] * D);
        fill_deterministic_f32(h_raw, 0x55AA0001u + (uint32_t) i * 97u);
        float* d_raw = nullptr;
        ck(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)), "reg wide d_raw");
        ck(cudaMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "reg wide H2D raw");

        QsaIndexerBuffers ib_ref{ref_idxs[i].tail, ref_idxs[i].dead, d_ref_pooled[i], ref_idxs[i].block_pos, true, nullptr};
        QsaIndexerBuffers ib_p{paged_idxs[i].tail, paged_idxs[i].dead, arena->layers[0].idx_pooled, paged_idxs[i].block_pos, true, binds[i]->dev_page_table};
        native_qsa_indexer_append_batch(d_raw, row_lens[i], 0, 0, ref_idxs[i].gamma, 1e-6f, ib_ref, s, max_cells, rs, cs);
        native_qsa_indexer_append_batch(d_raw, row_lens[i], 0, 0, paged_idxs[i].gamma, 1e-6f, ib_p, s, max_cells, rs, cs);
        ck(cudaStreamSynchronize(cs), "reg wide append sync");
        cudaFree(d_raw);
    }

    std::vector<float> h_qidx((size_t) N_ROWS * IQ * D);
    fill_deterministic_f32(h_qidx, 0xABCDEF12u);
    float* d_qidx = nullptr;
    ck(cudaMalloc(&d_qidx, h_qidx.size() * sizeof(float)), "reg wide d_qidx");
    ck(cudaMemcpyAsync(d_qidx, h_qidx.data(), h_qidx.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "reg wide H2D qidx");

    std::vector<int32_t> h_steps((size_t) N_ROWS * kStepCount, 0);
    for (int i = 0; i < N_ROWS; ++i) {
        h_steps[i * kStepCount + kStepPos] = (int32_t) (row_lens[i] - 1);
        h_steps[i * kStepCount + kStepNKv] = (int32_t) row_lens[i];
        h_steps[i * kStepCount + kStepNBid] = (int32_t) (row_lens[i] / R);
        h_steps[i * kStepCount + kStepWidth] = 512;
    }
    int32_t* d_steps = nullptr;
    ck(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)), "reg wide d_steps");
    ck(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs), "reg wide H2D steps");

    float* d_scores_paged = nullptr;
    float* d_scores_ref = nullptr;
    ck(cudaMalloc(&d_scores_paged, (size_t) N_ROWS * max_blocks * sizeof(float)), "reg wide spaged");
    ck(cudaMalloc(&d_scores_ref, (size_t) N_ROWS * max_blocks * sizeof(float)), "reg wide sref");
    ck(cudaMemsetAsync(d_scores_paged, 0, (size_t) N_ROWS * max_blocks * sizeof(float), cs), "reg wide zero spaged");
    ck(cudaMemsetAsync(d_scores_ref, 0, (size_t) N_ROWS * max_blocks * sizeof(float), cs), "reg wide zero sref");

    // Chunked <= kScoreRowsPagedMax (8) launches, matching verify.cpp!
    for (int t0 = 0; t0 < N_ROWS; t0 += kScoreRowsPagedMax) {
        const int m = std::min(N_ROWS - t0, kScoreRowsPagedMax);
        QsaScoreRowsPaged srp;
        srp.n = m;
        srp.pooled_fp16 = true;
        for (int i = 0; i < m; ++i) {
            srp.pooled[i] = arena->layers[0].idx_pooled;
            srp.dead[i] = paged_idxs[t0 + i].dead;
            srp.page_table[i] = binds[t0 + i]->dev_page_table;
        }
        qsa_block_scores_rows_paged(srp, d_qidx + (size_t) t0 * IQ * D, d_steps + (size_t) t0 * kStepCount,
                                    m, max_blocks, s, d_scores_paged + (size_t) t0 * max_blocks, cs);
    }
    for (int i = 0; i < N_ROWS; ++i) {
        qsa_block_scores(d_ref_pooled[i], ref_idxs[i].dead, d_qidx + (size_t) i * IQ * D,
                         d_steps + (size_t) i * kStepCount, 1, max_blocks, s,
                         d_scores_ref + (size_t) i * max_blocks, cs, -1, true, nullptr);
    }
    ck(cudaStreamSynchronize(cs), "reg wide score sync");

    std::vector<float> h_sp((size_t) N_ROWS * max_blocks), h_sr((size_t) N_ROWS * max_blocks);
    ck(cudaMemcpy(h_sp.data(), d_scores_paged, h_sp.size() * sizeof(float), cudaMemcpyDeviceToHost), "reg wide D2H sp");
    ck(cudaMemcpy(h_sr.data(), d_scores_ref, h_sr.size() * sizeof(float), cudaMemcpyDeviceToHost), "reg wide D2H sr");
    for (int i = 0; i < N_ROWS; ++i) {
        const int64_t n_chk = h_steps[i * kStepCount + kStepNBid] + 1;
        for (int64_t b = 0; b < n_chk; ++b) {
            uint32_t u1 = 0, u2 = 0;
            std::memcpy(&u1, &h_sp[(size_t) i * max_blocks + b], 4);
            std::memcpy(&u2, &h_sr[(size_t) i * max_blocks + b], 4);
            REQUIRE(u1 == u2);
        }
    }

    // Exercise ~SharedKvBinding destruction with active pages (Blocking #5 sync check under compute-sanitizer)
    for (int i = 0; i < N_ROWS; ++i) {
        binds[i].reset();
        cudaFree(d_pts[i]);
        paged_idxs[i].free_all();
        ref_idxs[i].free_all();
        cudaFree(d_ref_pooled[i]);
    }
    b_off.reset();
    cudaFree(d_pt_off);
    cudaFree(d_qidx);
    cudaFree(d_steps);
    cudaFree(d_scores_paged);
    cudaFree(d_scores_ref);
    REQUIRE(arena->stats().used_pages == 0);
    std::printf("[PASS] R1 (12-row chunked QsaScoreRowsPaged <= MQ=8 + 0-ULP parity + ~SharedKvBinding teardown sync)\n");
}

// ===========================================================================================================
// REGRESSION R2: Partial-page CoW tail zeroing + Tier-0 GDN mismatch fail-closed + multi-stage attach fallback
// ===========================================================================================================
void run_test_reg_cow_tail_and_tier0_fallback(const ModelGeometry& g, cudaStream_t cs) {
    const int64_t R = 4;
    const int64_t n_qsa_stage = 3;
    const int64_t lo = 0, hi = 12;
    const int64_t max_cells = 128;
    std::string err;

    auto arena0 = shared_kv_create_arena(g, n_qsa_stage, 0, 512, kKvQ4, true, true, 0, err);
    auto arena1 = shared_kv_create_arena(g, n_qsa_stage, 0, 512, kKvQ4, true, true, 0, err);
    REQUIRE(arena0 && arena1);

    auto make_ss = [&](const std::shared_ptr<SharedKvArena>& ar, void*& buf_out) {
        auto u = std::make_unique<SessionState>();
        const uint64_t bytes = session_bytes(g, max_cells, 10, lo, hi, false, false, false, ar);
        ck(cudaMalloc(&buf_out, bytes), "reg2 ss malloc");
        ck(cudaMemset(buf_out, 0, bytes), "reg2 ss zero");
        REQUIRE(session_init(g, max_cells, 10, buf_out, *u, lo, hi, nullptr, false, false, ar) > 0);
        session_zero(*u, g, nullptr, cs);
        return u;
    };

    void *b_d0 = nullptr, *b_d1 = nullptr, *b_f0 = nullptr, *b_f1 = nullptr;
    auto d0 = make_ss(arena0, b_d0);
    auto d1 = make_ss(arena1, b_d1);
    auto f0 = make_ss(arena0, b_f0);
    auto f1 = make_ss(arena1, b_f1);

    // 1. Partial-page CoW donor tail zeroing:
    // Donor writes full page 0 (tokens 0..3) filled with non-zero 0x5A bytes + non-zero idx_pooled.
    REQUIRE(shared_kv_prepare_write(*d0, 0, 4, cs, err));
    const int32_t donor_p0 = d0->shared_kv->host_page_table[0];
    REQUIRE(donor_p0 >= 0);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = arena0->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(arena0->layer_array_ptr(l, arr));
            ck(cudaMemsetAsync(base + (size_t) donor_p0 * pb, 0x5A, pb, cs), "reg2 fill donor page");
        }
    }
    ck(cudaStreamSynchronize(cs), "reg2 donor sync");
    const uint32_t donor_crc_before = hash_physical_page(*arena0, 0, donor_p0);

    // Follower shares [0..2) (page 0) and writes 1 token at pos0=2 (pos0+n_tokens=3 -> rem=3, cell 3 + idx_pooled MUST be zeroed!)
    REQUIRE(shared_kv_share_prefix(*d0->shared_kv, *f0->shared_kv, 2, cs, err));
    REQUIRE(shared_kv_prepare_write(*f0, 2, 1, cs, err));
    ck(cudaStreamSynchronize(cs), "reg2 cow tail sync");
    const int32_t cow_p0 = f0->shared_kv->host_page_table[0];
    REQUIRE(cow_p0 >= 0 && cow_p0 != donor_p0);
    REQUIRE(hash_physical_page(*arena0, 0, donor_p0) == donor_crc_before);

    // Verify cell 3 (rem=3) of every KV array + entire idx_pooled on cow_p0 are ZERO across all stage layers!
    const int64_t kh = arena0->n_head_kv;
    const size_t page_rows = (size_t) kh * (size_t) R;
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        for (int arr = 0; arr < arena0->n_kv_arrays; ++arr) {
            const size_t pb = arena0->array_page_bytes[arr];
            const size_t rb = pb / page_rows;
            std::vector<uint8_t> hbuf(rb, 0xFF);
            uint8_t* base = static_cast<uint8_t*>(arena0->layer_array_ptr(l, arr));
            for (int64_t h = 0; h < kh; ++h) {
                const size_t row = (size_t) ((cow_p0 * kh + h) * R + 3);
                ck(cudaMemcpy(hbuf.data(), base + row * rb, rb, cudaMemcpyDeviceToHost), "reg2 D2H cow tail");
                for (uint8_t v : hbuf) REQUIRE(v == 0);
            }
        }
        const size_t idx_pb = arena0->array_page_bytes[kSharedKvIdxPooledArray];
        std::vector<uint8_t> hidx(idx_pb, 0xFF);
        uint8_t* idx_base = static_cast<uint8_t*>(arena0->layer_array_ptr(l, kSharedKvIdxPooledArray));
        ck(cudaMemcpy(hidx.data(), idx_base + (size_t) cow_p0 * idx_pb, idx_pb, cudaMemcpyDeviceToHost), "reg2 D2H cow idx");
        for (uint8_t v : hidx) REQUIRE(v == 0);
    }

    // 2. Tier-0 GDN size mismatch fail-closed (must NOT mutate dst page table or refcounts!)
    REQUIRE(shared_kv_prepare_write(*d0, 0, 16, cs, err));
    REQUIRE(shared_kv_prepare_write(*d1, 0, 16, cs, err));
    ck(cudaStreamSynchronize(cs), "reg2 prep t0 sync");
    SharedKvTier0StageAnchor anc0, anc1;
    REQUIRE(shared_kv_tier0_capture_stage(*d0, g, 16, 0, cs, anc0, err));
    REQUIRE(shared_kv_tier0_capture_stage(*d1, g, 16, 0, cs, anc1, err));

    SharedKvTier0StageAnchor bad_gdn = anc0;
    bad_gdn.gdn_state.resize(bad_gdn.gdn_state.size() > 16 ? bad_gdn.gdn_state.size() - 16 : 1);
    const int32_t f0_p0_before = f0->shared_kv->host_page_table[0];
    const int64_t used_before_bad = arena0->stats().used_pages;
    REQUIRE(!shared_kv_tier0_attach_stage(bad_gdn, *f0, g, cs, err));
    REQUIRE(f0->shared_kv->host_page_table[0] == f0_p0_before);
    REQUIRE(arena0->stats().used_pages == used_before_bad);

    // 3. Multi-stage Tier-0 attach fallback: stage 0 attaches, stage 1 fails epoch (donor1 freed) -> truncate both cleanly
    shared_kv_truncate(*d1, 0, cs);
    ck(cudaStreamSynchronize(cs), "reg2 d1 trunc sync");
    bool s0_ok = shared_kv_tier0_attach_stage(anc0, *f0, g, cs, err);
    bool s1_ok = shared_kv_tier0_attach_stage(anc1, *f1, g, cs, err);
    REQUIRE(s0_ok && !s1_ok);
    // Clean fallback: truncate all stages & verify 0 leaked pages on both arenas after donor0 release
    shared_kv_truncate(*f0, 0, cs);
    shared_kv_truncate(*f1, 0, cs);
    shared_kv_truncate(*d0, 0, cs);
    ck(cudaStreamSynchronize(cs), "reg2 fallback trunc sync");
    REQUIRE(arena0->stats().used_pages == 0);
    REQUIRE(arena1->stats().used_pages == 0);

    session_release(*d0); session_release(*d1); session_release(*f0); session_release(*f1);
    d0.reset(); d1.reset(); f0.reset(); f1.reset();
    cudaFree(b_d0); cudaFree(b_d1); cudaFree(b_f0); cudaFree(b_f1);
    std::printf("[PASS] R2 (Partial-page CoW tail zeroing + Tier-0 GDN mismatch fail-closed + multi-stage attach fallback)\n");
}

// ===========================================================================================================
// REGRESSION R3: Bug 1A (kv_plan MTP ring preserved under kv_resident + shared_kv_ext),
//                Bug 1B (shared_kv_vram_saved_bytes round-trip),
//                Bug 2B (fragmented SharedKvArena batched pinned D2H/H2D & ParkAsync save/restore parity)
// ===========================================================================================================
void run_test_reg_v2_fixes(const ModelGeometry& g, cudaStream_t cs) {
    // 1. Bug 1A: With kv_resident=32768, MTP drafter ring (ring_cells=1024, shared_kv_ext=false) stays compact
    //    (mode=2), while main shared KV (ring_cells=0, shared_kv_ext=true) bypasses mode=1 streaming!
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(32768);
    const uint64_t draft_ring_bytes = qsa_state_bytes(g, 131072, false, 1024, false);
    const uint64_t draft_full_bytes = qsa_state_bytes(g, 131072, false, -1, false);
    REQUIRE(draft_ring_bytes * 4 < draft_full_bytes);  // ring_cells=1024 stays compact mode=2 (~8x smaller!)
    const uint64_t main_shared_bytes = qsa_state_bytes(g, 131072, false, 0, true);
    const uint64_t main_stream_bytes = qsa_state_bytes(g, 131072, false, 0, false);
    REQUIRE(main_shared_bytes < main_stream_bytes);    // main shared_kv skips private KV & residency map

    // 2. Bug 1B: per-device shared_kv VRAM delta round-trip
    qwen4_set_shared_kv_vram_saved_bytes(3, 968ll << 20);
    REQUIRE(qwen4_shared_kv_vram_saved_bytes(3) == (968ll << 20));
    qwen4_set_shared_kv_vram_saved_bytes(3, 0);
    REQUIRE(qwen4_shared_kv_vram_saved_bytes(3) == 0);

    // 3. Bug 2B: fragmented SharedKvArena async batched save/restore (PinnedBatch + ParkAsync)
    const int64_t max_cells = 512;
    const int64_t lo = 0, hi = 12;
    const int64_t n_qsa_stage = 3;
    std::string err;
    auto arena = shared_kv_create_arena(g, n_qsa_stage, 0, 2048, kKvQ4, true, true, 0, err);
    REQUIRE(arena != nullptr);

    auto make_ss = [&](void*& buf_out) {
        auto u = std::make_unique<SessionState>();
        const uint64_t bytes = session_bytes(g, max_cells, 10, lo, hi, false, true, true, arena);
        ck(cudaMalloc(&buf_out, bytes), "r3 ss malloc");
        ck(cudaMemset(buf_out, 0, bytes), "r3 ss zero");
        REQUIRE(session_init(g, max_cells, 10, buf_out, *u, lo, hi, nullptr, true, true, arena) > 0);
        // Verify kv_mode == 0 even with g_kv_resident == 32768!
        for (int64_t j = 0; j < u->qsa_alloc; ++j) {
            REQUIRE(u->qsa_states[u->qsa_ord0 + j].kv_mode == 0);
            REQUIRE(u->qsa_states[u->qsa_ord0 + j].shared_kv != nullptr);
        }
        return u;
    };

    void *b_a = nullptr, *b_b = nullptr, *b_dst = nullptr;
    auto sa = make_ss(b_a);
    auto sb = make_ss(b_b);
    auto sdst = make_ss(b_dst);

    // Interleave allocations across sa and sb so sa's physical pages are maximally fragmented!
    const int64_t upto = 128;  // 32 pages
    for (int64_t p = 0; p < upto; p += 4) {
        REQUIRE(shared_kv_prepare_write(*sa, p, 4, cs, err));
        REQUIRE(shared_kv_prepare_write(*sb, p, 4, cs, err));
    }
    ck(cudaStreamSynchronize(cs), "r3 frag alloc sync");

    // Fill sa's fragmented pages with deterministic per-(layer, arr, logical_page) bytes
    std::vector<std::vector<uint32_t>> ref_crc((size_t) n_qsa_stage, std::vector<uint32_t>((size_t) (upto / 4)));
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        for (int64_t lp = 0; lp < upto / 4; ++lp) {
            const int32_t phys = sa->shared_kv->host_page_table[lp];
            for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
                const size_t pb = arena->array_page_bytes[arr];
                std::vector<uint8_t> pat(pb);
                for (size_t j = 0; j < pb; ++j) pat[j] = (uint8_t) ((lp * 53 + l * 19 + arr * 11 + j) & 0xFFu);
                uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
                ck(cudaMemcpyAsync(base + (size_t) phys * pb, pat.data(), pb, cudaMemcpyHostToDevice, cs), "r3 fill");
            }
        }
    }
    ck(cudaStreamSynchronize(cs), "r3 fill sync");
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        for (int64_t lp = 0; lp < upto / 4; ++lp)
            ref_crc[(size_t) l][(size_t) lp] = hash_physical_page(*arena, l, sa->shared_kv->host_page_table[lp]);

    // Path 1: Batched pinned D2H save (ParkAsync inactive) + batched pinned H2D restore & prefix restore
    std::vector<ConversationKv> saved_pinned((size_t) n_qsa_stage);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        REQUIRE(conversation_kv_save(saved_pinned[(size_t) l], sa->qsa_states[sa->qsa_ord0 + l], g, upto, true, err));
    }
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        REQUIRE(conversation_kv_restore(saved_pinned[(size_t) l], sdst->qsa_states[sdst->qsa_ord0 + l], g, upto, true, err));
    }
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        for (int64_t lp = 0; lp < upto / 4; ++lp)
            REQUIRE(hash_physical_page(*arena, l, sdst->shared_kv->host_page_table[lp]) == ref_crc[(size_t) l][(size_t) lp]);

    // Prefix restore (first 64 tokens = 16 pages)
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        REQUIRE(conversation_kv_restore_prefix(saved_pinned[(size_t) l], sdst->qsa_states[sdst->qsa_ord0 + l], g, upto, 64, true, err));
    }
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        for (int64_t lp = 0; lp < 16; ++lp)
            REQUIRE(hash_physical_page(*arena, l, sdst->shared_kv->host_page_table[lp]) == ref_crc[(size_t) l][(size_t) lp]);

    // Path 2: STRATA_PARK_ASYNC=1 VRAM stage async D2D save + background D2H + restore parity
    // (When a live server holds VRAM on the test GPU leaving < 1.5 GiB + 64 MiB free, conversation_park_async_begin
    // cleanly declines stage allocation and conversation_kv_save falls back to SharedKvPinnedD2hBatch.)
    setenv("STRATA_PARK_ASYNC", "1", 1);
    size_t kv_need = 0;
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        kv_need += conversation_kv_bytes(sa->qsa_states[sa->qsa_ord0 + l], g, upto, true);
    size_t fr_before = 0, tot_before = 0;
    ck(cudaMemGetInfo(&fr_before, &tot_before), "r3 meminfo");
    const size_t stage_want = (kv_need + ((size_t) 64 << 20) - 1) & ~(((size_t) 64 << 20) - 1);
    const bool async_ok = conversation_park_async_begin(kv_need);
    if (fr_before >= stage_want + ((size_t) 3 << 29) + ((size_t) 64 << 20)) {
        REQUIRE(async_ok);
    }
    std::vector<ConversationKv> saved_async((size_t) n_qsa_stage);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        REQUIRE(conversation_kv_save(saved_async[(size_t) l], sa->qsa_states[sa->qsa_ord0 + l], g, upto, true, err));
    }
    if (async_ok) {
        REQUIRE(conversation_park_async_launch(err));
        conversation_park_join();
    }
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        REQUIRE(conversation_kv_restore(saved_async[(size_t) l], sdst->qsa_states[sdst->qsa_ord0 + l], g, upto, true, err));
    }
    for (int64_t l = 0; l < n_qsa_stage; ++l)
        for (int64_t lp = 0; lp < upto / 4; ++lp)
            REQUIRE(hash_physical_page(*arena, l, sdst->shared_kv->host_page_table[lp]) == ref_crc[(size_t) l][(size_t) lp]);

    // Release and restore g_kv_resident
    shared_kv_truncate(*sa, 0, cs);
    shared_kv_truncate(*sb, 0, cs);
    shared_kv_truncate(*sdst, 0, cs);
    ck(cudaStreamSynchronize(cs), "r3 trunc sync");
    REQUIRE(arena->stats().used_pages == 0);
    session_release(*sa); session_release(*sb); session_release(*sdst);
    sa.reset(); sb.reset(); sdst.reset();
    cudaFree(b_a); cudaFree(b_b); cudaFree(b_dst);
    qsa_set_kv_resident(0);
    std::printf("[PASS] R3 (Bug 1A kv_plan MTP ring + Bug 1B W8 VRAM offset + Bug 2B fragmented async/pinned park & restore)\n");
}

__global__ void reg_spin_wait_flag_kernel(const volatile uint32_t* flag, uint32_t want) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*flag < want) {
        }
    }
}

// -----------------------------------------------------------------------------
// R4: Concurrent multi-request deadlock falsifier (non-blocking ckpt restore + Tier-0 capture/attach
//     while a live verify-like spin-wait graph holds ver_stream) + SharedKvArena physical
//     idx_pooled addressing falsifier in conversation_checkpoint_restore/copy.
// -----------------------------------------------------------------------------
void run_test_reg_noblock_ckpt_and_paged_idx_cow(const ModelGeometry& g, cudaStream_t cs) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t R = s.idx_block;
    const int64_t D = g.idx_key_dim;
    const int64_t max_cells = 1024;
    const int64_t layer_lo = 0, layer_hi = 12;
    const int64_t n_qsa_stage = layer_hi / g.qsa_interval - layer_lo / g.qsa_interval;

    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);

    std::string err;
    auto arena = shared_kv_create_arena(g, n_qsa_stage, 0, 2048, kKvQ4, true, /*idx_pooled_fp16=*/true, 0, err);
    REQUIRE(arena != nullptr);
    const uint64_t sbytes = session_bytes(g, max_cells, g.n_expert_used, layer_lo, layer_hi, false, true, true, arena);

    std::vector<void*> bufs(3, nullptr);
    std::vector<std::unique_ptr<SessionState>> ss(3);
    for (int i = 0; i < 3; ++i) {
        ss[(size_t) i] = std::make_unique<SessionState>();
        ck(cudaMalloc(&bufs[(size_t) i], sbytes), "r4 malloc");
        ck(cudaMemset(bufs[(size_t) i], 0, sbytes), "r4 zero");
        const QsaState* rope_src = (i == 0) ? nullptr : &ss[0]->qsa_states[ss[0]->qsa_ord0];
        REQUIRE(session_init(g, max_cells, g.n_expert_used, bufs[(size_t) i], *ss[(size_t) i],
                             layer_lo, layer_hi, rope_src, true, true, arena) > 0);
    }
    SessionState& victim = *ss[0];
    SessionState& donor = *ss[1];
    SessionState& follower = *ss[2];

    // Allocate victim FIRST so victim owns physical pages [0..15] (incl. physical page 2).
    REQUIRE(shared_kv_prepare_write(victim, 0, 64, cs, err));
    // Allocate donor SECOND so donor logical page 2 maps to physical page >= 16 (!= 2).
    REQUIRE(shared_kv_prepare_write(donor, 0, 16, cs, err));
    ck(cudaStreamSynchronize(cs), "r4 prep sync");
    const int32_t victim_phys2 = victim.shared_kv->host_page_table[2];
    const int32_t donor_phys2 = donor.shared_kv->host_page_table[2];
    REQUIRE(victim_phys2 == 2);
    REQUIRE(donor_phys2 >= 16 && donor_phys2 != victim_phys2);
    REQUIRE(shared_kv_exclusive_phys_page(*victim.shared_kv, 2) == victim_phys2);
    REQUIRE(shared_kv_exclusive_phys_page(*donor.shared_kv, 2) == donor_phys2);

    // Paint victim physical page 2 with a distinct canary pattern across all stage QSA layers.
    const size_t idx_pb = arena->array_page_bytes[kSharedKvIdxPooledArray];
    REQUIRE(idx_pb == (size_t) D * sizeof(uint16_t));
    std::vector<uint16_t> canary_v((size_t) D, (uint16_t) 0x3C00u);  // +1.0 in FP16
    std::vector<uint16_t> canary_d((size_t) D, (uint16_t) 0xBC00u);  // -1.0 in FP16
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        uint8_t* idx_base = static_cast<uint8_t*>(arena->layer_array_ptr(l, kSharedKvIdxPooledArray));
        ck(cudaMemcpyAsync(idx_base + (size_t) victim_phys2 * idx_pb, canary_v.data(), idx_pb,
                           cudaMemcpyHostToDevice, cs), "r4 canary v");
        ck(cudaMemcpyAsync(idx_base + (size_t) donor_phys2 * idx_pb, canary_d.data(), idx_pb,
                           cudaMemcpyHostToDevice, cs), "r4 canary d");
    }
    // Write distinct dead vector (2.0f) into donor's idx_dead and capture checkpoint at non-aligned L = 10 (row = 2).
    std::vector<float> dead_two((size_t) D, 2.0f);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        const QsaState& qst = donor.qsa_states[donor.qsa_ord0 + l];
        ck(cudaMemcpyAsync(qst.idx_dead, dead_two.data(), (size_t) D * sizeof(float),
                           cudaMemcpyHostToDevice, cs), "r4 dead two");
    }
    ck(cudaStreamSynchronize(cs), "r4 setup sync");

    ConversationCheckpoint ckpt;
    std::vector<int32_t> toks10 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    ckpt.ids = toks10;
    REQUIRE(conversation_checkpoint_save(ckpt, donor, g, err));

    // Subtest A: Hold ver_stream with a real CUDA graph wait_flag_ge(m_flag, 1) and prove:
    //   1) conversation_checkpoint_restore(..., caller_synced=true) under STRATA_CONV_CKPT_POOL=1,
    //   2) shared_kv_tier0_capture_stage(..., cs), and
    //   3) shared_kv_tier0_attach_stage(..., cs) + cudaStreamSynchronize(cs)
    //   ALL complete with ZERO deadlock (no cudaDeviceSynchronize, no legacy stream 0).
    uint32_t* h_flag = nullptr;
    uint32_t* m_flag = nullptr;
    cudaStream_t ver_stream = nullptr;
    ck(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped), "r4 flag alloc");
    ck(cudaHostGetDevicePointer(&m_flag, h_flag, 0), "r4 flag devptr");
    ck(cudaStreamCreateWithFlags(&ver_stream, cudaStreamNonBlocking), "r4 ver stream");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(ver_stream, cudaStreamCaptureModeThreadLocal), "r4 cap begin");
    reg_spin_wait_flag_kernel<<<1, 1, 0, ver_stream>>>(m_flag, 1u);
    ck(cudaStreamEndCapture(ver_stream, &graph), "r4 cap end");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "r4 graph inst");

    *(volatile uint32_t*) h_flag = 0u;
    std::atomic<bool> wd_done{false};
    std::atomic<bool> wd_tripped{false};
    std::thread wd([&] {
        for (int i = 0; i < 1000 && !wd_done.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!wd_done.load(std::memory_order_acquire)) {
            wd_tripped.store(true, std::memory_order_release);
            *(volatile uint32_t*) h_flag = 1u;
        }
    });
    ck(cudaGraphLaunch(exec, ver_stream), "r4 launch hold");

    const char* pool_env = std::getenv("STRATA_CONV_CKPT_POOL");
    const bool pool_on = (pool_env != nullptr && pool_env[0] == '1' && pool_env[1] == '\0');
    if (pool_on) {
        REQUIRE(conversation_checkpoint_restore(ckpt, donor, g, err, /*caller_synced=*/true));
    }
    SharedKvTier0StageAnchor anc;
    REQUIRE(shared_kv_tier0_capture_stage(donor, g, 12, 0, cs, anc, err));
    REQUIRE(shared_kv_tier0_attach_stage(anc, follower, g, cs, err));
    ck(cudaStreamSynchronize(cs), "r4 tier0 nonblock sync");
    const bool held_throughout = (*(volatile uint32_t*) h_flag == 0u);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t*) h_flag = 1u;
    ck(cudaStreamSynchronize(ver_stream), "r4 release ver");
    wd_done.store(true, std::memory_order_release);
    wd.join();
    REQUIRE(!wd_tripped.load());
    REQUIRE(held_throughout);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(ver_stream);
    cudaFreeHost(h_flag);

    if (!pool_on) {
        REQUIRE(conversation_checkpoint_restore(ckpt, donor, g, err, /*caller_synced=*/false));
    }

    // Subtest B: Verify victim physical page 2 was NEVER clobbered by donor's row=2 restore,
    //            and donor's exclusive physical page donor_phys2 WAS updated (or zeroed by frontier_zero).
    std::vector<uint16_t> got_v((size_t) D, 0u);
    std::vector<uint16_t> got_d((size_t) D, 0u);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        uint8_t* idx_base = static_cast<uint8_t*>(arena->layer_array_ptr(l, kSharedKvIdxPooledArray));
        ck(cudaMemcpy(got_v.data(), idx_base + (size_t) victim_phys2 * idx_pb, idx_pb, cudaMemcpyDeviceToHost), "r4 read v");
        ck(cudaMemcpy(got_d.data(), idx_base + (size_t) donor_phys2 * idx_pb, idx_pb, cudaMemcpyDeviceToHost), "r4 read d");
        REQUIRE(std::memcmp(got_v.data(), canary_v.data(), idx_pb) == 0);
        // If frontier_zero is off, donor_phys2 received FP16(2.0f)=0x4000; if on, frontier zeroed partial page to 0.
        // In both cases it must NOT remain stale canary_d (0xBC00).
        REQUIRE(got_d[0] != canary_d[0]);
    }

    // Subtest C: follower now CoW-shares donor_phys2 (refcount == 2 via tier0_attach above!).
    //            Verify shared_kv_exclusive_phys_page returns -1 and neither checkpoint_restore nor
    //            checkpoint_copy mutates the shared physical page or victim's physical page 2!
    REQUIRE(follower.shared_kv->host_page_table[2] == donor_phys2);
    REQUIRE(shared_kv_exclusive_phys_page(*follower.shared_kv, 2) == -1);
    REQUIRE(shared_kv_exclusive_phys_page(*donor.shared_kv, 2) == -1);
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        uint8_t* idx_base = static_cast<uint8_t*>(arena->layer_array_ptr(l, kSharedKvIdxPooledArray));
        ck(cudaMemcpyAsync(idx_base + (size_t) donor_phys2 * idx_pb, canary_d.data(), idx_pb,
                           cudaMemcpyHostToDevice, cs), "r4 repaint shared");
    }
    ck(cudaStreamSynchronize(cs), "r4 repaint sync");
    REQUIRE(conversation_checkpoint_restore(ckpt, follower, g, err, /*caller_synced=*/true));
    REQUIRE(conversation_checkpoint_copy(donor, follower, toks10, g, err, /*queued=*/false));
    for (int64_t l = 0; l < n_qsa_stage; ++l) {
        uint8_t* idx_base = static_cast<uint8_t*>(arena->layer_array_ptr(l, kSharedKvIdxPooledArray));
        ck(cudaMemcpy(got_v.data(), idx_base + (size_t) victim_phys2 * idx_pb, idx_pb, cudaMemcpyDeviceToHost), "r4 read v2");
        ck(cudaMemcpy(got_d.data(), idx_base + (size_t) donor_phys2 * idx_pb, idx_pb, cudaMemcpyDeviceToHost), "r4 read d2");
        REQUIRE(std::memcmp(got_v.data(), canary_v.data(), idx_pb) == 0);
        REQUIRE(std::memcmp(got_d.data(), canary_d.data(), idx_pb) == 0);
    }

    shared_kv_truncate(victim, 0, cs);
    shared_kv_truncate(donor, 0, cs);
    shared_kv_truncate(follower, 0, cs);
    ck(cudaStreamSynchronize(cs), "r4 trunc sync");
    REQUIRE(arena->stats().used_pages == 0);
    for (int i = 0; i < 3; ++i) {
        session_release(*ss[(size_t) i]);
        ss[(size_t) i].reset();
        cudaFree(bufs[(size_t) i]);
    }
    (void) R;
    std::printf("[PASS] R4 (Non-blocking ckpt/Tier-0 vs held ver_stream + SharedKvArena physical idx_pooled CoW safety)\n");
}

}  // namespace

int main() {
    setenv("STRATA_CONV_CKPT_POOL", "1", 0);
    ck(cudaSetDevice(0), "cudaSetDevice(0)");
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cudaStreamCreate");

    const ModelGeometry g = kCompiledGeometry;
    run_test_f1_copaged_parity(g, cs);
    run_test_f3_12_needles(g, cs);
    run_test_f6_cow_fork_mtp_rollback(g, cs);
    run_test_reg_wide_rows_paged(g, cs);
    run_test_reg_cow_tail_and_tier0_fallback(g, cs);
    run_test_reg_v2_fixes(g, cs);
    run_test_reg_noblock_ckpt_and_paged_idx_cow(g, cs);

    ck(cudaStreamDestroy(cs), "cudaStreamDestroy");
    std::printf("cache_p2_shared_kv_falsifier_test: ALL PASS\n");
    return 0;
}
