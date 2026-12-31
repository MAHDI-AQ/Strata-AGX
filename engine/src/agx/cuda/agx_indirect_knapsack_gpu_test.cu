// src/agx/cuda/agx_indirect_knapsack_gpu_test.cu - Mandatory Dual-Canary Cross-Slot 0-ULP Parity
// & Racecheck Test for indirect-knapsack Double-Buffered IndirectSlotMapDesc[kMaxGroups][2] Single-Graph Knapsack
// and Rank 5A Shared-Indexer TileB R=2 Packing.
//
// Run on dedicated CUDA2 GPU under compute-sanitizer:
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool memcheck ./agx_indirect_knapsack_gpu_test
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool racecheck ./agx_indirect_knapsack_gpu_test

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_decode_prep_fused.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/ple_history_rewind.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                                             \
    do {                                                                                             \
        const cudaError_t _e = (expr);                                                               \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,            \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

#define EXPECT(cond, msg)                                                                            \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

uint16_t f32_to_f16_bits(float x) {
    const __half h = __float2half(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void fill_f32(std::vector<float>& v, SplitMix64& rng, float lo = -0.5f, float hi = 0.5f) {
    for (float& x : v) x = rng.next_f32(lo, hi);
}

void fill_poison(std::vector<uint8_t>& v, uint32_t pat) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<uint8_t>((pat >> ((i & 3u) * 8u)) & 0xFFu);
    }
}

void expect_dev_eq(const void* a, const void* b, size_t bytes, const char* label) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CUDA_CHECK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
        for (size_t i = 0; i < bytes; ++i) {
            if (ha[i] != hb[i]) {
                std::fprintf(stderr, "0-ULP MISMATCH [%s] first differing byte at %zu: got 0x%02x vs ref 0x%02x\n",
                             label, i, ha[i], hb[i]);
                if (bytes >= 4 && (i & ~3ull) + 4 <= bytes) {
                    float fa = 0.0f, fb = 0.0f;
                    std::memcpy(&fa, ha.data() + (i & ~3ull), 4);
                    std::memcpy(&fb, hb.data() + (i & ~3ull), 4);
                    std::fprintf(stderr, "  as float[%zu]: got %.9g vs ref %.9g (diff=%.9g)\n",
                                 (i & ~3ull) / 4, fa, fb, fa - fb);
                }
                std::exit(1);
            }
        }
    }
}

void expect_canary_untouched(const void* dev_ptr, const std::vector<uint8_t>& sentinel, const char* label) {
    std::vector<uint8_t> got(sentinel.size());
    CUDA_CHECK(cudaMemcpy(got.data(), dev_ptr, sentinel.size(), cudaMemcpyDeviceToHost));
    if (std::memcmp(got.data(), sentinel.data(), sentinel.size()) != 0) {
        std::fprintf(stderr, "CANARY CORRUPTION [%s] — untouched slot was modified!\n", label);
        std::exit(1);
    }
}

// =================================================================================================
// Test 1: Host Descriptor Packing, Rank 5A TileB Pairing & Heterogeneous Knapsack Stealing
// =================================================================================================
void test_host_contracts() {
    using namespace strata::agx;
    IndirectSlotMapDesc d{};

    // Heterogeneous (4,3,3,2,2,2) across 6 slots
    const int wA[16] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5};
    EXPECT(populate_indirect_slot_map_desc(d, wA, 16, 8, 1u), "populate wA");
    EXPECT(d.S == 16 && d.n_runs == 6, "wA S=16 n_runs=6");
    // Pair count: 4->2, 3->2, 3->2, 2->1, 2->1, 2->1 => 9 pairs (vs 16 per-row)
    EXPECT(d.n_idx_pairs == 9, "wA Rank 5A TileB R=2 pair count == 9");
    EXPECT(d.pair_slot[0] == 0 && d.pair_q0[0] == 0 && d.pair_q1[0] == 1, "pair 0");
    EXPECT(d.pair_slot[1] == 0 && d.pair_q0[1] == 2 && d.pair_q1[1] == 3, "pair 1");
    EXPECT(d.pair_slot[3] == 1 && d.pair_q0[3] == 6 && d.pair_q1[3] == -1, "odd-tail pair 3");

    // Non-contiguous duplicate slot MUST fail closed
    const int bad_dup[4] = {0, 1, 0, 2};
    EXPECT(!populate_indirect_slot_map_desc(d, bad_dup, 4, 8, 2u), "duplicate non-contiguous rejected");

    // Out-of-range slot MUST fail closed
    const int bad_oob[2] = {0, 8};
    EXPECT(!populate_indirect_slot_map_desc(d, bad_oob, 2, 8, 3u), "OOB slot rejected");

    // Knapsack <think> stealing: 2 confused slots (p1=0.22, 0.30 < 0.35 -> d=0) donate rows to
    // high-confidence siblings & SAM slot strictly within T_cap=16 (0 pad rows).
    KnapsackSlotInput ki[6]{};
    // Slot 0: <think> p1=0.22
    ki[0].active = true; ki[0].room = 3; ki[0].mtp_avail = 3;
    ki[0].mtp_p[0] = 0.22f; ki[0].mtp_p[1] = 0.20f; ki[0].mtp_p[2] = 0.15f;
    // Slot 1: <think> p1=0.30
    ki[1].active = true; ki[1].room = 3; ki[1].mtp_avail = 3;
    ki[1].mtp_p[0] = 0.30f; ki[1].mtp_p[1] = 0.25f; ki[1].mtp_p[2] = 0.20f;
    // Slot 2: SAM confident hit (3 drafts)
    ki[2].active = true; ki[2].room = 3; ki[2].sam_hit = true; ki[2].sam_n = 3;
    // Slot 3: High-confidence code slot (p1=0.92, p2=0.88, p3=0.82 -> cum 0.92, 0.81, 0.66)
    ki[3].active = true; ki[3].room = 3; ki[3].mtp_avail = 3;
    ki[3].mtp_p[0] = 0.92f; ki[3].mtp_p[1] = 0.88f; ki[3].mtp_p[2] = 0.82f;
    // Slot 4: High-confidence prose (p1=0.85, p2=0.78, p3=0.60 -> cum 0.85, 0.66, 0.40 < 0.435)
    ki[4].active = true; ki[4].room = 3; ki[4].mtp_avail = 3;
    ki[4].mtp_p[0] = 0.85f; ki[4].mtp_p[1] = 0.78f; ki[4].mtp_p[2] = 0.60f;
    // Slot 5: Medium-high (p1=0.80, p2=0.72, p3=0.75 -> cum 0.80, 0.576, 0.432 < 0.435)
    ki[5].active = true; ki[5].room = 3; ki[5].mtp_avail = 3;
    ki[5].mtp_p[0] = 0.80f; ki[5].mtp_p[1] = 0.72f; ki[5].mtp_p[2] = 0.75f;

    const KnapsackGroupPlan kp = plan_indirect_knapsack_group(ki, 6, 16, 4);
    EXPECT(kp.slots[0].draft_count == 0, "<think> slot 0 stays d=0");
    EXPECT(kp.slots[1].draft_count == 0, "<think> slot 1 stays d=0");
    EXPECT(kp.slots[2].use_sam && kp.slots[2].draft_count == 3, "SAM slot 2 steals d=3");
    EXPECT(!kp.slots[3].use_sam && kp.slots[3].draft_count == 3, "high-p1 slot 3 steals d=3");
    EXPECT(kp.slots[4].draft_count == 2, "slot 4 gets d=2");
    EXPECT(kp.slots[5].draft_count == 2, "slot 5 gets d=2");
    EXPECT(kp.total_rows == 16, "knapsack fills T=16 exactly with 0 pad rows");

    // Pass 2 Single-Graph Target-S Top-Up: mostly low-p <think> group still awards high-p siblings
    // d=2..3 first, then tops up strictly to target_S={6, 8, 12, 16} with real drafts (0 capture thrash).
    KnapsackSlotInput low_k[6]{};
    const float lp[6][3] = {
        {0.20f, 0.20f, 0.20f}, {0.25f, 0.20f, 0.20f}, {0.30f, 0.20f, 0.20f},
        {0.32f, 0.25f, 0.20f}, {0.72f, 0.65f, 0.50f}, {0.80f, 0.70f, 0.55f},
    };
    for (int i = 0; i < 6; ++i) {
        low_k[i].active = true; low_k[i].room = 3; low_k[i].mtp_avail = 3;
        for (int j = 0; j < 3; ++j) low_k[i].mtp_p[j] = lp[i][j];
    }
    const KnapsackGroupPlan kp_top16 = plan_indirect_knapsack_group(low_k, 6, 16, 4);
    EXPECT(kp_top16.total_rows == 16, "Pass 2 locks low-p group to target_S=16");
    EXPECT(kp_top16.slots[4].draft_count == 3 && kp_top16.slots[5].draft_count == 3,
           "high-p slots get d=3 before low-p slots get remaining rows");
    EXPECT(kp_top16.slots[0].draft_count == 1 && kp_top16.slots[3].draft_count == 1,
           "low-p slots absorb remaining real drafts to eliminate S={7..15} capture thrash");
    const KnapsackGroupPlan kp_top12 = plan_indirect_knapsack_group(low_k, 6, 12, 4);
    EXPECT(kp_top12.total_rows == 12 && kp_top12.slots[5].draft_count == 3 && kp_top12.slots[4].draft_count == 2,
           "Pass 2 locks t_cap=12 group to target_S=12 while preserving high-p priority");

    // Coarse bucket ladder {6, 8, 12, 16} & no artificial inflation below 6
    KnapsackSlotInput b14[6]{};
    for (int i = 0; i < 6; ++i) {
        b14[i].active = true; b14[i].room = (i < 4) ? 2 : 0; b14[i].mtp_avail = 2;
        b14[i].mtp_p[0] = 0.90f; b14[i].mtp_p[1] = 0.85f;
    }
    EXPECT(plan_indirect_knapsack_group(b14, 6, 16, 4).total_rows == 12, "max_reachable=14 snaps to target_S=12");
    b14[4].active = false; b14[5].active = false; b14[3].room = 0;  // 4 anchors + 3*2 = 10
    EXPECT(plan_indirect_knapsack_group(b14, 6, 16, 4).total_rows == 8, "max_reachable=10 snaps to target_S=8");
    b14[2].active = false;  // 3 anchors + 2*2 = 7
    EXPECT(plan_indirect_knapsack_group(b14, 6, 16, 4).total_rows == 6, "max_reachable=7 snaps to target_S=6");
    b14[3].active = false; b14[1].room = 1;  // 2 anchors + 2 + 1 = 5
    EXPECT(plan_indirect_knapsack_group(b14, 6, 16, 4).total_rows == 5, "max_reachable=5 stays 5 (no inflation)");

    // Monotonic IndirectSlotTableDev epoch counter contract (prevents UAF on ring release/realloc)
    const uint64_t ep0 = indirect_slot_table_epoch_agx();
    indirect_slot_table_bump_epoch_agx();
    const uint64_t ep1 = indirect_slot_table_epoch_agx();
    indirect_slot_table_bump_epoch_agx();
    const uint64_t ep2 = indirect_slot_table_epoch_agx();
    EXPECT(ep0 >= 1ull && ep1 > ep0 && ep2 > ep1, "indirect slot table epoch is strictly monotonic");

    std::printf("[PASS] Test 1: Host IndirectSlotMapDesc + Rank 5A TileB pairing + <think> knapsack + epoch\n");
}

// =================================================================================================
// Per-slot GPU state mirror (identical clone for Indirect vs Direct Reference + Poisoned Canaries)
// =================================================================================================
struct SlotBank {
    static constexpr int kSlots = 8;      // slots 0..5 active across waves; slots 6..7 poisoned canaries.
    static constexpr int kS = 16;         // single captured graph width T=16
    static constexpr int kPleN = strata::core::kCompiledGeometry.n_embd;   // 2560
    static constexpr int kPleH = strata::core::kCompiledGeometry.hc;       // 4
    static constexpr int kPleD = kPleN * kPleH;                            // 10240
    static constexpr int kPleHist = 9;
    static constexpr int kGdnS = 128;
    static constexpr int kGdnHk = 4;
    static constexpr int kGdnHv = 8;
    static constexpr int kGdnC = 2 * kGdnS * kGdnHk + kGdnS * kGdnHv;      // 2048
    static constexpr int kGdnZv = kGdnS * kGdnHv;                          // 1024
    static constexpr uint64_t kGdnStateFloats = static_cast<uint64_t>(kGdnS) * kGdnHv * kGdnS;  // 131072
    static constexpr uint64_t kGdnConvFloats  = static_cast<uint64_t>(kGdnC) * 3u;
    static constexpr uint64_t kGdnFloats      = kGdnStateFloats + kGdnConvFloats;
    static constexpr int kIdxDim = 128;
    static constexpr int kIdxHeads = 4;
    static constexpr int kIdxBlock = 4;
    static constexpr int kMaxCells = 128;
    static constexpr int kMaxBlocks = kMaxCells / kIdxBlock + 1;           // 33
    static constexpr int kTailFloats = (kIdxBlock - 1) * kIdxDim;          // 384
    static constexpr int kPageSize = 64;
    static constexpr int kNPages = kMaxCells / kPageSize;                  // 2
    static constexpr int kNHead = static_cast<int>(strata::core::kCompiledGeometry.n_head);
    static constexpr int kNKv   = static_cast<int>(strata::core::kCompiledGeometry.n_head_kv);
    static constexpr int kHd    = static_cast<int>(strata::core::kCompiledGeometry.head_dim);
    static constexpr int kKvQ4BytesPerCell = kNKv * (kHd / 32) * 18;

    float* ple_hist[kSlots]{};
    float* ple_prev[kSlots]{};
    float* gdn_state[kSlots]{};
    strata::agx::GdnDeltaLogLayerL8* gdn_dl_ring[kSlots]{};
    float* idx_tail[kSlots]{};
    float* idx_dead[kSlots]{};
    float* idx_pooled[kSlots]{};
    int32_t* idx_bpos[kSlots]{};
    uint8_t* k_q4[kSlots]{};
    uint8_t* v_q4[kSlots]{};
    int32_t* page_table[kSlots]{};
    int32_t* commitd = nullptr;
    float* tail_snap_b = nullptr;

    void alloc(int cb_stride) {
        const size_t ple_sz = static_cast<size_t>(kPleD) * kPleHist * sizeof(float);
        const size_t gdn_sz = static_cast<size_t>(kGdnFloats) * sizeof(float);
        const size_t tail_sz = static_cast<size_t>(kTailFloats) * sizeof(float);
        const size_t dead_sz = static_cast<size_t>(kIdxDim) * sizeof(float);
        const size_t pool_sz = static_cast<size_t>(kMaxBlocks) * kIdxDim * sizeof(float);
        const size_t kv_sz = static_cast<size_t>(kMaxCells) * kKvQ4BytesPerCell;
        for (int b = 0; b < kSlots; ++b) {
            CUDA_CHECK(cudaMalloc(&ple_hist[b], ple_sz));
            CUDA_CHECK(cudaMalloc(&ple_prev[b], ple_sz));
            CUDA_CHECK(cudaMalloc(&gdn_state[b], gdn_sz));
            CUDA_CHECK(cudaMalloc(&gdn_dl_ring[b], sizeof(strata::agx::GdnDeltaLogLayerL8)));
            CUDA_CHECK(cudaMalloc(&idx_tail[b], tail_sz));
            CUDA_CHECK(cudaMalloc(&idx_dead[b], dead_sz));
            CUDA_CHECK(cudaMalloc(&idx_pooled[b], pool_sz));
            CUDA_CHECK(cudaMalloc(&idx_bpos[b], sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&k_q4[b], kv_sz));
            CUDA_CHECK(cudaMalloc(&v_q4[b], kv_sz));
            CUDA_CHECK(cudaMalloc(&page_table[b], static_cast<size_t>(kNPages) * sizeof(int32_t)));
        }
        CUDA_CHECK(cudaMalloc(&commitd, static_cast<size_t>(kSlots) * cb_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&tail_snap_b, static_cast<size_t>(kSlots) * kTailFloats * sizeof(float)));
    }

    void free_all() {
        for (int b = 0; b < kSlots; ++b) {
            cudaFree(ple_hist[b]); cudaFree(ple_prev[b]);
            cudaFree(gdn_state[b]); cudaFree(gdn_dl_ring[b]);
            cudaFree(idx_tail[b]); cudaFree(idx_dead[b]);
            cudaFree(idx_pooled[b]); cudaFree(idx_bpos[b]);
            cudaFree(k_q4[b]); cudaFree(v_q4[b]); cudaFree(page_table[b]);
        }
        cudaFree(commitd);
        cudaFree(tail_snap_b);
    }

    strata::kernels::QsaAttnPools make_pools(int b) const {
        strata::kernels::QsaAttnPools p{};
        p.k_q4 = k_q4[b];
        p.v_q4 = v_q4[b];
        p.page_table = page_table[b];
        return p;
    }
};

// =================================================================================================
// Test 2 & 3: Dual-Canary Single-Captured T=16 Double-Buffered Graph + 3 Heterogeneous Waves + 6x1
// =================================================================================================
void test_gpu_dual_canary_0ulp() {
    using namespace strata::agx;
    using namespace strata::kernels;

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int cc = prop.major * 10 + prop.minor;
    std::printf("Running on GPU %d: %s (sm_%d)\n", dev, prop.name, cc);
    EXPECT(cc >= 80, "Requires Ampere sm_80+ or Ada sm_89+");

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int S = SlotBank::kS;
    constexpr int CB = 2 + S;
    constexpr int kPleN = SlotBank::kPleN;
    constexpr int kPleH = SlotBank::kPleH;
    constexpr int kPleD = SlotBank::kPleD;
    constexpr int kPleHist = SlotBank::kPleHist;
    constexpr int kGdnC = SlotBank::kGdnC;
    constexpr int kGdnHk = SlotBank::kGdnHk;
    constexpr int kGdnHv = SlotBank::kGdnHv;
    constexpr int kGdnZv = SlotBank::kGdnZv;
    constexpr int kGdnN = 256;  // n_embd for GDN a/b GEMV (divisible by 8)
    constexpr int kIdxDim = SlotBank::kIdxDim;
    constexpr int kIdxHeads = SlotBank::kIdxHeads;
    constexpr int kMaxBlocks = SlotBank::kMaxBlocks;
    constexpr int kTailFloats = SlotBank::kTailFloats;
    constexpr int kNHead = SlotBank::kNHead;
    constexpr int kNKv = SlotBank::kNKv;
    constexpr int kHd = SlotBank::kHd;
    constexpr int kCap = 64;
    constexpr float kEps = 1e-6f;

    QsaShapes qs{};
    qs.n_head = kNHead;
    qs.n_head_kv = kNKv;
    qs.head_dim = kHd;
    qs.n_rot = 64;
    qs.idx_n_head = kIdxHeads;
    qs.idx_dim = kIdxDim;
    qs.idx_block = SlotBank::kIdxBlock;
    qs.idx_top_k = 2048;
    qs.page_size = SlotBank::kPageSize;
    const RopeScaling rope_sc{};

    SlotBank ind{}, ref{};
    ind.alloc(CB);
    ref.alloc(CB);

    SplitMix64 rng(0x5767A6E20261227ull);

    // Initialize slots 0..5 with distinct deterministic data; slots 6..7 with POISON sentinels.
    const size_t ple_sz = static_cast<size_t>(kPleD) * kPleHist * sizeof(float);
    const size_t gdn_sz = static_cast<size_t>(SlotBank::kGdnFloats) * sizeof(float);
    const size_t tail_sz = static_cast<size_t>(kTailFloats) * sizeof(float);
    const size_t dead_sz = static_cast<size_t>(kIdxDim) * sizeof(float);
    const size_t pool_sz = static_cast<size_t>(kMaxBlocks) * kIdxDim * sizeof(float);
    const size_t kv_sz = static_cast<size_t>(SlotBank::kMaxCells) * SlotBank::kKvQ4BytesPerCell;

    std::vector<uint8_t> can_ple(ple_sz), can_gdn(gdn_sz), can_dl(sizeof(GdnDeltaLogLayerL8));
    std::vector<uint8_t> can_tail(tail_sz), can_dead(dead_sz), can_pool(pool_sz), can_bpos(4), can_kv(kv_sz);
    std::vector<uint8_t> can_snap(tail_sz), can_cm(static_cast<size_t>(CB) * 4u);
    fill_poison(can_ple, 0xDEADBEEFu);
    fill_poison(can_gdn, 0xA55A5AA5u);
    fill_poison(can_dl, 0xCAFEBABEu);
    fill_poison(can_tail, 0x55AA33CCu);
    fill_poison(can_dead, 0x13572468u);
    fill_poison(can_pool, 0xFEEDFACEu);
    fill_poison(can_bpos, 0x77777777u);
    fill_poison(can_kv, 0xBEEF0001u);
    fill_poison(can_snap, 0x12345678u);
    fill_poison(can_cm, 0x9ABCDEF0u);

    auto init_both = [&](void* a, void* b, const void* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(a, src, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b, src, n, cudaMemcpyHostToDevice));
    };

    for (int b = 0; b < SlotBank::kSlots; ++b) {
        const int32_t pt[SlotBank::kNPages] = {0, 1};
        init_both(ind.page_table[b], ref.page_table[b], pt, sizeof(pt));
        if (b >= 6) {
            // Poisoned canary slots 6 & 7
            init_both(ind.ple_hist[b], ref.ple_hist[b], can_ple.data(), ple_sz);
            init_both(ind.ple_prev[b], ref.ple_prev[b], can_ple.data(), ple_sz);
            init_both(ind.gdn_state[b], ref.gdn_state[b], can_gdn.data(), gdn_sz);
            init_both(ind.gdn_dl_ring[b], ref.gdn_dl_ring[b], can_dl.data(), can_dl.size());
            init_both(ind.idx_tail[b], ref.idx_tail[b], can_tail.data(), tail_sz);
            init_both(ind.idx_dead[b], ref.idx_dead[b], can_dead.data(), dead_sz);
            init_both(ind.idx_pooled[b], ref.idx_pooled[b], can_pool.data(), pool_sz);
            init_both(ind.idx_bpos[b], ref.idx_bpos[b], can_bpos.data(), 4);
            init_both(ind.k_q4[b], ref.k_q4[b], can_kv.data(), kv_sz);
            init_both(ind.v_q4[b], ref.v_q4[b], can_kv.data(), kv_sz);
            init_both(ind.tail_snap_b + static_cast<size_t>(b) * kTailFloats,
                      ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats, can_snap.data(), tail_sz);
            init_both(ind.commitd + static_cast<size_t>(b) * CB,
                      ref.commitd + static_cast<size_t>(b) * CB, can_cm.data(), can_cm.size());
        } else {
            std::vector<float> hp(kPleD * kPleHist), hg(SlotBank::kGdnFloats);
            std::vector<float> ht(kTailFloats), hd(kIdxDim), hpl(kMaxBlocks * kIdxDim);
            fill_f32(hp, rng, -0.3f, 0.3f);
            fill_f32(hg, rng, -0.2f, 0.2f);
            fill_f32(ht, rng, -0.4f, 0.4f);
            fill_f32(hd, rng, -0.4f, 0.4f);
            fill_f32(hpl, rng, -0.4f, 0.4f);
            init_both(ind.ple_hist[b], ref.ple_hist[b], hp.data(), ple_sz);
            CUDA_CHECK(cudaMemset(ind.ple_prev[b], 0, ple_sz));
            CUDA_CHECK(cudaMemset(ref.ple_prev[b], 0, ple_sz));
            init_both(ind.gdn_state[b], ref.gdn_state[b], hg.data(), gdn_sz);
            CUDA_CHECK(cudaMemset(ind.gdn_dl_ring[b], 0, sizeof(GdnDeltaLogLayerL8)));
            CUDA_CHECK(cudaMemset(ref.gdn_dl_ring[b], 0, sizeof(GdnDeltaLogLayerL8)));
            init_both(ind.idx_tail[b], ref.idx_tail[b], ht.data(), tail_sz);
            init_both(ind.idx_dead[b], ref.idx_dead[b], hd.data(), dead_sz);
            init_both(ind.idx_pooled[b], ref.idx_pooled[b], hpl.data(), pool_sz);
            const int32_t bp0 = 28;
            init_both(ind.idx_bpos[b], ref.idx_bpos[b], &bp0, 4);
            std::vector<uint8_t> hkv(kv_sz);
            for (size_t i = 0; i < kv_sz; ++i) hkv[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            // Make valid fp16 scales (0x3400 = 0.25) so attention scores stay finite
            for (size_t off = 0; off + 18 <= kv_sz; off += 18) { hkv[off] = 0x00; hkv[off + 1] = 0x34; }
            init_both(ind.k_q4[b], ref.k_q4[b], hkv.data(), kv_sz);
            init_both(ind.v_q4[b], ref.v_q4[b], hkv.data(), kv_sz);
            CUDA_CHECK(cudaMemset(ind.tail_snap_b + static_cast<size_t>(b) * kTailFloats, 0, tail_sz));
            CUDA_CHECK(cudaMemset(ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats, 0, tail_sz));
            CUDA_CHECK(cudaMemset(ind.commitd + static_cast<size_t>(b) * CB, 0, static_cast<size_t>(CB) * 4u));
            CUDA_CHECK(cudaMemset(ref.commitd + static_cast<size_t>(b) * CB, 0, static_cast<size_t>(CB) * 4u));
        }
    }

    // Shared immutable weights + window inputs (allocated once, same inputs fed to ind & ref)
    float *d_ple_pk = nullptr, *d_ple_pk_ref = nullptr, *d_ple_val = nullptr, *d_ple_nk = nullptr, *d_ple_nq = nullptr, *d_ple_nc = nullptr;
    uint16_t* d_ple_cw = nullptr;
    float *d_ple_hd_ind = nullptr, *d_ple_hd_ref = nullptr, *d_ple_hd_init = nullptr;
    float *d_ple_snap_ind = nullptr, *d_ple_snap_ref = nullptr, *d_ple_gs = nullptr;
    float *d_ple_qn_ref = nullptr, *d_ple_gt_ref = nullptr, *d_ple_pg_ref = nullptr;

    float *d_gdn_qkv = nullptr, *d_gdn_cw = nullptr, *d_gdn_x = nullptr, *d_gdn_dt = nullptr, *d_gdn_a = nullptr;
    uint16_t *d_gdn_wa = nullptr, *d_gdn_wb = nullptr;
    float *d_gdn_z = nullptr, *d_gdn_gam = nullptr;
    float *d_gdn_h_ind = nullptr, *d_gdn_h_ref = nullptr;
    float *d_gdn_gate_ind = nullptr, *d_gdn_gate_ref = nullptr;
    float *d_gdn_beta_ind = nullptr, *d_gdn_beta_ref = nullptr;
    float *d_gdn_y_ind = nullptr, *d_gdn_y_ref = nullptr;
    uint8_t *d_gdn_xq_ind = nullptr, *d_gdn_xq_ref = nullptr;

    float *d_idx_raw = nullptr, *d_idx_gam = nullptr, *d_idx_q = nullptr;
    float *d_scores_ind = nullptr, *d_scores_ref = nullptr;
    float *d_kcur = nullptr, *d_vcur = nullptr, *d_qcur = nullptr;
    int32_t *d_steps = nullptr, *d_sel = nullptr, *d_one = nullptr;
    float *d_attn_sc_ind = nullptr, *d_attn_sc_ref = nullptr;
    float *d_attn_ind = nullptr, *d_attn_ref = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ple_pk, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_pk_ref, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_val, static_cast<size_t>(S) * kPleN * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_nk, static_cast<size_t>(kPleD) * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_nq, static_cast<size_t>(kPleD) * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_nc, static_cast<size_t>(kPleD) * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_cw, static_cast<size_t>(kPleD) * 4 * 2));
    CUDA_CHECK(cudaMalloc(&d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_hd_ind, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_hd_ref, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_snap_ind, static_cast<size_t>(S) * kPleD * kPleHist * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_snap_ref, static_cast<size_t>(S) * kPleD * kPleHist * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_gs, static_cast<size_t>(S) * kPleH * 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_qn_ref, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_gt_ref, static_cast<size_t>(S) * kPleD * 4));
    CUDA_CHECK(cudaMalloc(&d_ple_pg_ref, static_cast<size_t>(S) * kPleH * 4));

    CUDA_CHECK(cudaMalloc(&d_gdn_qkv, static_cast<size_t>(S) * kGdnC * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_cw, static_cast<size_t>(kGdnC) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_x, static_cast<size_t>(S) * kGdnN * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_wa, static_cast<size_t>(kGdnHv) * kGdnN * 2));
    CUDA_CHECK(cudaMalloc(&d_gdn_wb, static_cast<size_t>(kGdnHv) * kGdnN * 2));
    CUDA_CHECK(cudaMalloc(&d_gdn_dt, static_cast<size_t>(kGdnHv) * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_a, static_cast<size_t>(kGdnHv) * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_z, static_cast<size_t>(S) * kGdnZv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_gam, static_cast<size_t>(SlotBank::kGdnS) * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_h_ind, static_cast<size_t>(S) * kGdnC * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_h_ref, static_cast<size_t>(S) * kGdnC * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_gate_ind, static_cast<size_t>(S) * kGdnHv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_gate_ref, static_cast<size_t>(S) * kGdnHv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_beta_ind, static_cast<size_t>(S) * kGdnHv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_beta_ref, static_cast<size_t>(S) * kGdnHv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_y_ind, static_cast<size_t>(S) * kGdnZv * 4));
    CUDA_CHECK(cudaMalloc(&d_gdn_y_ref, static_cast<size_t>(S) * kGdnZv * 4));
    const size_t xq_bytes = static_cast<size_t>(S) * (kGdnZv / 32) * 36;
    CUDA_CHECK(cudaMalloc(&d_gdn_xq_ind, xq_bytes));
    CUDA_CHECK(cudaMalloc(&d_gdn_xq_ref, xq_bytes));

    CUDA_CHECK(cudaMalloc(&d_idx_raw, static_cast<size_t>(S) * kIdxDim * 4));
    CUDA_CHECK(cudaMalloc(&d_idx_gam, static_cast<size_t>(kIdxDim) * 4));
    CUDA_CHECK(cudaMalloc(&d_idx_q, static_cast<size_t>(S) * kIdxHeads * kIdxDim * 4));
    CUDA_CHECK(cudaMalloc(&d_scores_ind, static_cast<size_t>(S) * kMaxBlocks * 4));
    CUDA_CHECK(cudaMalloc(&d_scores_ref, static_cast<size_t>(S) * kMaxBlocks * 4));
    CUDA_CHECK(cudaMalloc(&d_kcur, static_cast<size_t>(S) * kNKv * kHd * 4));
    CUDA_CHECK(cudaMalloc(&d_vcur, static_cast<size_t>(S) * kNKv * kHd * 4));
    CUDA_CHECK(cudaMalloc(&d_qcur, static_cast<size_t>(S) * kNHead * kHd * 4));
    CUDA_CHECK(cudaMalloc(&d_steps, static_cast<size_t>(S) * kStepCount * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, static_cast<size_t>(S) * kCap * 4));
    CUDA_CHECK(cudaMalloc(&d_one, 4));
    const int32_t h_one = 1;
    CUDA_CHECK(cudaMemcpy(d_one, &h_one, 4, cudaMemcpyHostToDevice));
    const int64_t attn_sc_f = qsa_decode_attn_scratch_floats(kCap, qs);
    CUDA_CHECK(cudaMalloc(&d_attn_sc_ind, static_cast<size_t>(S) * attn_sc_f * 4));
    CUDA_CHECK(cudaMalloc(&d_attn_sc_ref, static_cast<size_t>(S) * attn_sc_f * 4));
    CUDA_CHECK(cudaMalloc(&d_attn_ind, static_cast<size_t>(S) * kNHead * kHd * 4));
    CUDA_CHECK(cudaMalloc(&d_attn_ref, static_cast<size_t>(S) * kNHead * kHd * 4));

    auto upload_rand_f32 = [&](float* d, size_t n, float lo, float hi) {
        std::vector<float> h(n);
        fill_f32(h, rng, lo, hi);
        CUDA_CHECK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    };
    upload_rand_f32(d_ple_pk, S * kPleD, -0.5f, 0.5f);
    upload_rand_f32(d_ple_val, S * kPleN, -0.5f, 0.5f);
    upload_rand_f32(d_ple_nk, kPleD, 0.5f, 1.5f);
    upload_rand_f32(d_ple_nq, kPleD, 0.5f, 1.5f);
    upload_rand_f32(d_ple_nc, kPleD, 0.5f, 1.5f);
    upload_rand_f32(d_ple_hd_init, S * kPleD, -0.5f, 0.5f);
    {
        std::vector<uint16_t> hcw(kPleD * 4);
        for (auto& u : hcw) u = f32_to_f16_bits(rng.next_f32(-0.4f, 0.4f));
        CUDA_CHECK(cudaMemcpy(d_ple_cw, hcw.data(), hcw.size() * 2, cudaMemcpyHostToDevice));
    }
    upload_rand_f32(d_gdn_qkv, S * kGdnC, -0.5f, 0.5f);
    upload_rand_f32(d_gdn_cw, kGdnC * 4, -0.3f, 0.3f);
    upload_rand_f32(d_gdn_x, S * kGdnN, -0.5f, 0.5f);
    upload_rand_f32(d_gdn_dt, kGdnHv, -0.2f, 0.2f);
    upload_rand_f32(d_gdn_a, kGdnHv, -1.0f, -0.1f);
    upload_rand_f32(d_gdn_z, S * kGdnZv, -0.5f, 0.5f);
    upload_rand_f32(d_gdn_gam, SlotBank::kGdnS, 0.5f, 1.5f);
    {
        std::vector<uint16_t> hwa(kGdnHv * kGdnN), hwb(kGdnHv * kGdnN);
        for (auto& u : hwa) u = f32_to_bf16_bits(rng.next_f32(-0.3f, 0.3f));
        for (auto& u : hwb) u = f32_to_bf16_bits(rng.next_f32(-0.3f, 0.3f));
        CUDA_CHECK(cudaMemcpy(d_gdn_wa, hwa.data(), hwa.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_wb, hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice));
    }
    upload_rand_f32(d_idx_raw, S * kIdxDim, -0.5f, 0.5f);
    upload_rand_f32(d_idx_gam, kIdxDim, 0.5f, 1.5f);
    upload_rand_f32(d_idx_q, S * kIdxHeads * kIdxDim, -0.5f, 0.5f);
    upload_rand_f32(d_kcur, S * kNKv * kHd, -0.5f, 0.5f);
    upload_rand_f32(d_vcur, S * kNKv * kHd, -0.5f, 0.5f);
    upload_rand_f32(d_qcur, S * kNHead * kHd, -0.5f, 0.5f);
    {
        std::vector<int32_t> hsel(S * kCap);
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < kCap; ++i) hsel[t * kCap + i] = (i < 32) ? i : -1;
        }
        CUDA_CHECK(cudaMemcpy(d_sel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
    }

    // Stream-ordered single device VRAM IndirectSlotMapDesc (`d_desc`, 320 B collapsed per gid)
    // staged from double-buffered pinned host `h_desc[2]` + mapped commit staging + static IndirectSlotTableDev
    IndirectSlotMapDesc* h_desc = nullptr;
    IndirectSlotMapDesc* d_desc = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_desc, 2 * sizeof(IndirectSlotMapDesc), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_desc, sizeof(IndirectSlotMapDesc)));
    CUDA_CHECK(cudaMemset(d_desc, 0, sizeof(IndirectSlotMapDesc)));

    int32_t* h_commitd = nullptr;
    int32_t* m_commitd = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_commitd, static_cast<size_t>(SlotBank::kSlots) * CB * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&m_commitd, h_commitd, 0));
    std::memset(h_commitd, 0, static_cast<size_t>(SlotBank::kSlots) * CB * 4);
    for (int b = 6; b < 8; ++b) {
        std::memcpy(h_commitd + static_cast<size_t>(b) * CB, can_cm.data(), can_cm.size());
    }

    IndirectSlotTableDev h_tbl{};
    h_tbl.n_slots = SlotBank::kSlots;
    h_tbl.n_qsa_stage = 1;
    h_tbl.n_gdn_stage = 1;
    h_tbl.qsa_zs_mode = 0;
    h_tbl.qsa_kv_mode = 2;
    h_tbl.ple_rewind_active = 0;
    h_tbl.gdn_deltalog_active = 0;
    h_tbl.gdn_floats = SlotBank::kGdnFloats;
    h_tbl.gdn_conv_off = SlotBank::kGdnStateFloats;
    for (int b = 0; b < SlotBank::kSlots; ++b) {
        h_tbl.ple_hist[b] = ind.ple_hist[b];
        h_tbl.ple_prev[b] = ind.ple_prev[b];
        h_tbl.gdn_state_base[b] = ind.gdn_state[b];
        h_tbl.gdn_deltalog_ring[b] = ind.gdn_dl_ring[b];
        h_tbl.qsa[0].idx_tail[b] = ind.idx_tail[b];
        h_tbl.qsa[0].idx_dead[b] = ind.idx_dead[b];
        h_tbl.qsa[0].idx_pooled[b] = ind.idx_pooled[b];
        h_tbl.qsa[0].idx_block_pos[b] = ind.idx_bpos[b];
        h_tbl.qsa[0].page_table[b] = nullptr;
        h_tbl.qsa[0].k_q4[b] = ind.k_q4[b];
        h_tbl.qsa[0].v_q4[b] = ind.v_q4[b];
        h_tbl.qsa[0].kv_page_table[b] = ind.page_table[b];
        h_tbl.qsa[0].max_cells[b] = SlotBank::kMaxCells;
        h_tbl.qsa[0].total_pages[b] = 0;
        h_tbl.qsa[0].attn_pools[b] = ind.make_pools(b);
    }
    IndirectSlotTableDev* d_tbl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tbl, sizeof(IndirectSlotTableDev)));
    CUDA_CHECK(cudaMemcpy(d_tbl, &h_tbl, sizeof(IndirectSlotTableDev), cudaMemcpyHostToDevice));

    QsaAttnPools* d_row_pools = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row_pools, S * sizeof(QsaAttnPools)));

    // Build IndirectCommitMegaParamAgx (reused identically for buf 0 and buf 1)
    IndirectCommitMegaParamAgx cm_p{};
    cm_p.qkv_base = d_gdn_qkv;
    cm_p.h_base = d_gdn_h_ind;
    cm_p.gate_base = d_gdn_gate_ind;
    cm_p.beta_base = d_gdn_beta_ind;
    cm_p.idx_raw_base = d_idx_raw;
    cm_p.ple_hist_src = d_ple_snap_ind;
    cm_p.tail_snap_b = ind.tail_snap_b;
    cm_p.commit_dst_base = ind.commitd;
    cm_p.commit_src_base = m_commitd;
    cm_p.gdn_floats = SlotBank::kGdnFloats;
    cm_p.gdn_conv_off = SlotBank::kGdnStateFloats;
    cm_p.gdn_layer_rows = S;
    cm_p.qsa_layer_rows = S;
    cm_p.commit_stride = CB;
    cm_p.nQ_b = 1;
    cm_p.idx_block = SlotBank::kIdxBlock;
    cm_p.idx_key_dim = kIdxDim;
    cm_p.idx_rot_dim = 64;
    cm_p.page_size = SlotBank::kPageSize;
    cm_p.ple_hist_floats = static_cast<int64_t>(kPleD) * kPleHist;
    cm_p.hbase = 0;
    cm_p.max_runs = S;
    cm_p.eps = kEps;
    const auto rka = rope_sc.kernel_args(64);
    cm_p.rope_freq_base = static_cast<float>(rope_sc.freq_base);
    cm_p.rope_freq_scale = rka.freq_scale;
    cm_p.rope_corr_low = rka.corr_low;
    cm_p.rope_corr_high = rka.corr_high;
    cm_p.rope_ext_factor = rka.ext_factor;
    cm_p.rope_attn_factor = rka.attn_factor;
    cm_p.conv_channels = kGdnC;
    cm_p.h_k = kGdnHk;
    cm_p.h_v = kGdnHv;
    cm_p.n_gdn = 1;
    cm_p.n_qsa = 1;
    cm_p.has_ple = 1;
    cm_p.mirror_commit = 1;
    cm_p.qsa_wikn[0] = d_idx_gam;

    // Capture ONE single exec_graph + ONE single dcommit_graph bound to collapsed d_desc / d_row_pools.
    // (Proves 2x fewer CUDA graphs with buf dropped from both bkey and dkey.)
    cudaGraphExec_t exec_g = nullptr, dcom_g = nullptr;
    {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        EXPECT(cuda::materialize_indirect_qsa_pools_agx(d_desc, d_tbl, d_row_pools, 1, S, st), "mat pools");
        EXPECT(cuda::try_ple_postops_indirect_agx(
                   d_desc, d_tbl, d_ple_pk, d_ple_hd_ind, d_ple_val,
                   d_ple_nk, d_ple_nq, d_ple_nc, d_ple_cw, S, d_ple_snap_ind,
                   /*keep_rows=*/false, /*rewind=*/false, cc, st, d_ple_gs), "ple ind");
        EXPECT(cuda::try_gdn_decode_prep_fused_indirect_agx(
                   d_desc, d_tbl, 0, SlotBank::kGdnFloats, SlotBank::kGdnStateFloats,
                   d_gdn_qkv, d_gdn_cw, d_gdn_h_ind, kGdnC, 2 * kGdnHk, kEps, /*commit=*/false, /*run_ab=*/true,
                   d_gdn_x, d_gdn_wa, d_gdn_wb, d_gdn_dt, d_gdn_a, d_gdn_gate_ind, d_gdn_beta_ind,
                   kGdnN, kGdnHv, S, st), "gdn prep ind");
        EXPECT(cuda::try_gdn_groups_w64_indirect_agx(
                   d_desc, d_tbl, 0, SlotBank::kGdnFloats,
                   d_gdn_h_ind, kGdnC, d_gdn_gate_ind, d_gdn_beta_ind, d_gdn_z, d_gdn_gam,
                   kEps, d_gdn_y_ind, kGdnHk, kGdnHv, S, /*keep_rows=*/false, d_one, d_gdn_xq_ind, st), "gdn rec ind");
        EXPECT(cuda::qsa_idx_snap_indirect_agx(
                   d_desc, d_tbl, 0, 1, kTailFloats, ind.tail_snap_b, S, st), "idx snap ind");
        EXPECT(cuda::try_qsa_indexer_append_fp32_indirect_agx(
                   d_desc, d_tbl, 0, S, d_idx_raw, d_steps + kStepPos, kStepCount,
                   d_idx_gam, kEps, qs, rope_sc, st), "idx append ind");
        EXPECT(cuda::qsa_block_scores_indirect_tileb_agx(
                   d_desc, d_tbl, 0, d_idx_q, d_steps, S, kMaxBlocks, qs, d_scores_ind, st), "idx scores tileb");
        EXPECT(cuda::try_kv_append_q4_indirect_agx(
                   d_desc, d_tbl, 0, S, d_steps, kStepCount, d_kcur, d_vcur, kNKv * kHd,
                   kNKv, kHd, SlotBank::kPageSize, st), "kv append q4 ind");
        EXPECT(qsa_decode_attn_slots_indirect(
                   d_qcur, d_row_pools, 2, false, d_sel, d_steps, kCap, qs,
                   d_attn_sc_ind, d_attn_ind, S, st), "qsa attn ind");
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec_g, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));

        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        EXPECT(cuda::try_commit_mega_indirect_agx(cm_p, d_desc, d_tbl, st), "commit mega ind");
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&dcom_g, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }

    // 3 distinct heterogeneous waves (A -> buf 0, B -> buf 1, C -> buf 0) with permuted slots + odd-tail.
    struct Wave {
        const char* name;
        int buf;
        int rows[S];
        int keep_by_slot[SlotBank::kSlots];
        int base_pos[SlotBank::kSlots];
    };
    const Wave waves[3] = {
        {"WaveA(4,3,3,2,2,2) buf=0", 0,
         {0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5},
         {2, 3, 1, 2, 1, 2, 0, 0},
         {30, 31, 32, 33, 34, 35, 0, 0}},
        {"WaveB(1,4,1,4,3,3 permuted) buf=1", 1,
         {5, 3, 3, 3, 3, 0, 4, 4, 4, 4, 2, 2, 2, 1, 1, 1},
         {1, 2, 2, 3, 2, 1, 0, 0},
         {32, 34, 33, 35, 35, 37, 0, 0}},
        {"WaveC(3,3,3,4,3 odd-tail, slot3 idle) buf=0", 0,
         {4, 4, 4, 2, 2, 2, 5, 5, 5, 0, 0, 0, 0, 1, 1, 1},
         {3, 2, 1, 0, 2, 3, 0, 0},
         {33, 36, 35, 38, 37, 38, 0, 0}},
    };

    for (int wi = 0; wi < 3; ++wi) {
        const Wave& w = waves[wi];
        // Reset per-wave inputs (hidden, scores & steps)
        CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ind, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ref, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_scores_ind, 0, static_cast<size_t>(S) * kMaxBlocks * 4, st));
        CUDA_CHECK(cudaMemsetAsync(d_scores_ref, 0, static_cast<size_t>(S) * kMaxBlocks * 4, st));
        std::vector<int32_t> hsteps(S * kStepCount, 0);
        int slot_off[SlotBank::kSlots]{};
        for (int t = 0; t < S; ++t) {
            const int b = w.rows[t];
            const int64_t pos = w.base_pos[b] + slot_off[b]++;
            qsa_step_fill(hsteps.data() + t * kStepCount, pos, qs);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_steps, hsteps.data(), hsteps.size() * 4, cudaMemcpyHostToDevice, st));

        // Stage into pinned h_desc[w.buf] and stream-copy 320 B -> single collapsed d_desc on `st`!
        EXPECT(populate_indirect_slot_map_desc(h_desc[w.buf], w.rows, S, SlotBank::kSlots, static_cast<uint32_t>(wi + 1)),
               "populate wave desc");
        CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc + w.buf, sizeof(IndirectSlotMapDesc),
                                   cudaMemcpyHostToDevice, st));
        // Populate mapped commit staging for active slots
        int run_first[S]{}, run_ntok[S]{}, run_slot[S]{}, n_runs = 0;
        for (int t = 0; t < S;) {
            const int first = t;
            const int b = w.rows[first];
            while (t < S && w.rows[t] == b) ++t;
            run_slot[n_runs] = b;
            run_first[n_runs] = first;
            run_ntok[n_runs] = t - first;
            const int kp = w.keep_by_slot[b];
            int32_t* c = h_commitd + static_cast<size_t>(b) * CB;
            c[0] = kp;
            c[1] = kp - 1;
            for (int j = 0; j < S; ++j) c[2 + j] = (j < kp) ? (w.base_pos[b] + j) : -1;
            ++n_runs;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // Snapshot untouched slot 3 on Wave C to prove it isn't touched either.
        std::vector<uint8_t> slot3_gdn_before;
        if (wi == 2) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            slot3_gdn_before.resize(gdn_sz);
            CUDA_CHECK(cudaMemcpy(slot3_gdn_before.data(), ind.gdn_state[3], gdn_sz, cudaMemcpyDeviceToHost));
        }

        // Launch the SINGLE collapsed indirect exec + dcommit graph.
        CUDA_CHECK(cudaGraphLaunch(exec_g, st));
        CUDA_CHECK(cudaGraphLaunch(dcom_g, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Run direct baked-pointer reference kernels for this wave's exact slot partition.
        {
            // Copy d_ple_pk -> d_ple_pk_ref because native_ple_postops_slot_batch RMS-normalizes key in-place.
            CUDA_CHECK(cudaMemcpyAsync(d_ple_pk_ref, d_ple_pk, static_cast<size_t>(S) * kPleD * 4,
                                       cudaMemcpyDeviceToDevice, st));
            float* hists[S]{};
            for (int t = 0; t < S; ++t) hists[t] = ref.ple_hist[w.rows[t]];
            PleWeights pw{};
            pw.norm_key = d_ple_nk; pw.norm_query = d_ple_nq; pw.norm_conv = d_ple_nc; pw.conv1d_f16 = d_ple_cw;
            native_ple_postops_slot_batch(d_ple_pk_ref, d_ple_hd_ref, d_ple_val, hists, pw,
                                          d_ple_qn_ref, d_ple_gt_ref, d_ple_pg_ref, S, d_ple_snap_ref, st);
        }
        {
            GdnConvGroups cg{};
            GdnGroups gg{};
            QsaIndexerAppendGroups iag{};
            QsaScoreGroups sg{};
            QsaAttnSlotPools ap{};
            for (int r = 0; r < n_runs; ++r) {
                const int b = run_slot[r];
                cg.conv[r] = ref.gdn_state[b] + SlotBank::kGdnStateFloats;
                cg.first[r] = run_first[r]; cg.ntok[r] = run_ntok[r];
                gg.state[r] = ref.gdn_state[b];
                gg.first[r] = run_first[r]; gg.ntok[r] = run_ntok[r]; gg.keep[r] = nullptr;
                iag.group[r].buffers = QsaIndexerBuffers{ref.idx_tail[b], ref.idx_dead[b], ref.idx_pooled[b], ref.idx_bpos[b]};
                iag.group[r].max_cells = SlotBank::kMaxCells;
                iag.group[r].first = run_first[r]; iag.group[r].ntok = run_ntok[r];
                sg.pooled[r] = ref.idx_pooled[b]; sg.dead[r] = ref.idx_dead[b];
                sg.first[r] = run_first[r]; sg.ntok[r] = run_ntok[r];
                CUDA_CHECK(cudaMemcpyAsync(ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats,
                                           ref.idx_tail[b], tail_sz, cudaMemcpyDeviceToDevice, st));
                kv_append_q4_steps(ref.k_q4[b], ref.v_q4[b], ref.page_table[b],
                                   d_steps + run_first[r] * kStepCount, kStepCount, run_ntok[r],
                                   d_kcur + run_first[r] * kNKv * kHd, d_vcur + run_first[r] * kNKv * kHd, qs, st);
            }
            cg.n = gg.n = iag.ng = sg.ng = n_runs;
            for (int t = 0; t < S; ++t) ap.p[t] = ref.make_pools(w.rows[t]);
            EXPECT(cuda::gdn_decode_prep_fused_groups(
                       cg, d_gdn_qkv, d_gdn_cw, d_gdn_h_ref, kGdnC, 2 * kGdnHk, kEps, false,
                       d_gdn_x, d_gdn_wa, d_gdn_wb, d_gdn_dt, d_gdn_a, d_gdn_gate_ref, d_gdn_beta_ref,
                       kGdnN, kGdnHv, S, st), "gdn prep ref");
            EXPECT(cuda::gdn_step_norm_groups_w64_cs_direct_agx(
                       gg, d_gdn_h_ref, kGdnC, d_gdn_gate_ref, d_gdn_beta_ref, d_gdn_z, d_gdn_gam,
                       kEps, d_gdn_y_ref, kGdnHk, kGdnHv, false, st, false, d_gdn_xq_ref), "gdn rec ref");
            native_qsa_indexer_append_groups(d_idx_raw, d_steps + kStepPos, kStepCount,
                                             d_idx_gam, kEps, iag, qs, rope_sc, st);
            EXPECT(qsa_block_scores_slot_groups(sg, d_idx_q, d_steps, kMaxBlocks, qs, d_scores_ref, st), "scores ref");
            EXPECT(qsa_decode_attn_slots(d_qcur, ap, d_sel, d_steps, kCap, qs, d_attn_sc_ref, d_attn_ref, S, st), "attn ref");

            // Reference commit_mega_stage_direct_agx
            cuda::CommitMegaParamAgx ref_cm{};
            ref_cm.qkv_base = d_gdn_qkv; ref_cm.h_base = d_gdn_h_ref;
            ref_cm.gate_base = d_gdn_gate_ref; ref_cm.beta_base = d_gdn_beta_ref;
            ref_cm.idx_raw_base = d_idx_raw; ref_cm.ple_hist_src = d_ple_snap_ref;
            ref_cm.gdn_floats = SlotBank::kGdnFloats; ref_cm.gdn_conv_off = SlotBank::kGdnStateFloats;
            ref_cm.gdn_layer_rows = S; ref_cm.qsa_layer_rows = S;
            ref_cm.idx_block = SlotBank::kIdxBlock; ref_cm.idx_key_dim = kIdxDim;
            ref_cm.idx_rot_dim = 64; ref_cm.page_size = SlotBank::kPageSize;
            ref_cm.ple_hist_floats = static_cast<int64_t>(kPleD) * kPleHist;
            ref_cm.eps = kEps;
            ref_cm.rope_freq_base = cm_p.rope_freq_base; ref_cm.rope_freq_scale = cm_p.rope_freq_scale;
            ref_cm.rope_corr_low = cm_p.rope_corr_low; ref_cm.rope_corr_high = cm_p.rope_corr_high;
            ref_cm.rope_ext_factor = cm_p.rope_ext_factor; ref_cm.rope_attn_factor = cm_p.rope_attn_factor;
            ref_cm.conv_channels = kGdnC; ref_cm.h_k = kGdnHk; ref_cm.h_v = kGdnHv;
            ref_cm.n_gdn = 1; ref_cm.n_qsa = 1; ref_cm.n_runs = n_runs;
            ref_cm.n_qsa_entries = n_runs;
            ref_cm.has_ple = 1; ref_cm.mirror_commit = 1; ref_cm.commit_stride = CB;
            ref_cm.qsa_wikn[0] = d_idx_gam;
            for (int r = 0; r < n_runs; ++r) {
                const int b = run_slot[r];
                auto& rr = ref_cm.runs[r];
                rr.gdn_state_base = ref.gdn_state[b];
                rr.ple_hist_dst = ref.ple_hist[b];
                rr.ple_row_off = run_first[r];
                rr.commit_dst = ref.commitd + static_cast<size_t>(b) * CB;
                rr.commit_src = m_commitd + static_cast<size_t>(b) * CB;
                rr.first = run_first[r]; rr.ntok = run_ntok[r];
                auto& qe = ref_cm.qsa[r];
                qe.tail = ref.idx_tail[b]; qe.dead = ref.idx_dead[b];
                qe.pooled = ref.idx_pooled[b]; qe.block_pos = ref.idx_bpos[b];
                qe.tail_src = ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats;
                qe.max_cells = SlotBank::kMaxCells;
                qe.qsa_layer = 0;
                qe.run_idx = static_cast<int16_t>(r);
            }
            EXPECT(cuda::commit_mega_stage_direct_agx(ref_cm, st), "commit mega ref");
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Assert EXACT 0-ULP (memcmp == 0) across ALL outputs & committed states.
        expect_dev_eq(d_ple_hd_ind, d_ple_hd_ref, static_cast<size_t>(S) * kPleD * 4, "PLE hidden");
        expect_dev_eq(d_ple_snap_ind, d_ple_snap_ref, static_cast<size_t>(S) * kPleD * kPleHist * 4, "PLE snap");
        expect_dev_eq(d_gdn_h_ind, d_gdn_h_ref, static_cast<size_t>(S) * kGdnC * 4, "GDN prep h");
        expect_dev_eq(d_gdn_gate_ind, d_gdn_gate_ref, static_cast<size_t>(S) * kGdnHv * 4, "GDN prep gate");
        expect_dev_eq(d_gdn_beta_ind, d_gdn_beta_ref, static_cast<size_t>(S) * kGdnHv * 4, "GDN prep beta");
        expect_dev_eq(d_gdn_y_ind, d_gdn_y_ref, static_cast<size_t>(S) * kGdnZv * 4, "GDN rec y");
        expect_dev_eq(d_gdn_xq_ind, d_gdn_xq_ref, xq_bytes, "GDN rec xq");
        expect_dev_eq(d_scores_ind, d_scores_ref, static_cast<size_t>(S) * kMaxBlocks * 4, "QSA TileB scores");
        expect_dev_eq(d_attn_ind, d_attn_ref, static_cast<size_t>(S) * kNHead * kHd * 4, "QSA indirect attn");

        for (int b = 0; b < 6; ++b) {
            expect_dev_eq(ind.ple_hist[b], ref.ple_hist[b], ple_sz, "slot ple_hist committed");
            expect_dev_eq(ind.gdn_state[b], ref.gdn_state[b], gdn_sz, "slot gdn_state committed");
            expect_dev_eq(ind.idx_tail[b], ref.idx_tail[b], tail_sz, "slot idx_tail committed");
            expect_dev_eq(ind.idx_dead[b], ref.idx_dead[b], dead_sz, "slot idx_dead committed");
            expect_dev_eq(ind.idx_pooled[b], ref.idx_pooled[b], pool_sz, "slot idx_pooled committed");
            expect_dev_eq(ind.idx_bpos[b], ref.idx_bpos[b], 4, "slot idx_bpos committed");
            expect_dev_eq(ind.k_q4[b], ref.k_q4[b], kv_sz, "slot k_q4");
            expect_dev_eq(ind.v_q4[b], ref.v_q4[b], kv_sz, "slot v_q4");
            expect_dev_eq(ind.tail_snap_b + static_cast<size_t>(b) * kTailFloats,
                          ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats, tail_sz, "slot tail_snap_b");
            expect_dev_eq(ind.commitd + static_cast<size_t>(b) * CB,
                          ref.commitd + static_cast<size_t>(b) * CB, static_cast<size_t>(CB) * 4u, "slot commitd");
        }
        if (wi == 2) {
            expect_canary_untouched(ind.gdn_state[3], slot3_gdn_before, "WaveC idle slot 3 gdn_state");
        }
        // Assert BOTH poisoned canary slots 6 & 7 have ZERO bytes modified.
        for (int c = 6; c < 8; ++c) {
            expect_canary_untouched(ind.ple_hist[c], can_ple, "canary ple_hist");
            expect_canary_untouched(ind.ple_prev[c], can_ple, "canary ple_prev");
            expect_canary_untouched(ind.gdn_state[c], can_gdn, "canary gdn_state");
            expect_canary_untouched(ind.gdn_dl_ring[c], can_dl, "canary gdn_dl_ring");
            expect_canary_untouched(ind.idx_tail[c], can_tail, "canary idx_tail");
            expect_canary_untouched(ind.idx_dead[c], can_dead, "canary idx_dead");
            expect_canary_untouched(ind.idx_pooled[c], can_pool, "canary idx_pooled");
            expect_canary_untouched(ind.idx_bpos[c], can_bpos, "canary idx_bpos");
            expect_canary_untouched(ind.k_q4[c], can_kv, "canary k_q4");
            expect_canary_untouched(ind.v_q4[c], can_kv, "canary v_q4");
            expect_canary_untouched(ind.tail_snap_b + static_cast<size_t>(c) * kTailFloats, can_snap, "canary tail_snap");
            expect_canary_untouched(ind.commitd + static_cast<size_t>(c) * CB, can_cm, "canary commitd");
        }
        std::printf("[PASS] %s: 0-ULP exact across ALL 14 consumer sites + dual canaries untouched\n", w.name);
    }

    // Test 3: DeltaLog Split-4 Indirect Verify + 4B Indirect Ring Commit + PLE Rewind Indirect Commit.
    {
        // Reset active slots 0..5 DeltaLog rings to 0, sync ref == ind, and run WaveA through DeltaLog Split-4 + PLE rewind.
        const Wave& w = waves[0];
        for (int b = 0; b < 6; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(ref.ple_hist[b], ind.ple_hist[b], ple_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.ple_prev[b], ind.ple_hist[b], ple_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.gdn_state[b], ind.gdn_state[b], gdn_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemsetAsync(ind.gdn_dl_ring[b], 0, sizeof(GdnDeltaLogLayerL8), st));
            CUDA_CHECK(cudaMemsetAsync(ref.gdn_dl_ring[b], 0, sizeof(GdnDeltaLogLayerL8), st));
        }
        EXPECT(populate_indirect_slot_map_desc(h_desc[0], w.rows, S, SlotBank::kSlots, 99u), "populate dl wave");
        CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc, sizeof(IndirectSlotMapDesc), cudaMemcpyHostToDevice, st));
        int run_first[S]{}, run_ntok[S]{}, run_slot[S]{}, n_runs = 0;
        for (int t = 0; t < S;) {
            const int first = t;
            const int b = w.rows[first];
            while (t < S && w.rows[t] == b) ++t;
            run_slot[n_runs] = b;
            run_first[n_runs] = first;
            run_ntok[n_runs] = t - first;
            const int kp = w.keep_by_slot[b];
            int32_t* c = h_commitd + static_cast<size_t>(b) * CB;
            c[0] = kp;
            c[1] = kp - 1;
            for (int j = 0; j < S; ++j) c[2 + j] = (j < kp) ? (w.base_pos[b] + j) : -1;
            ++n_runs;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ind, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ref, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4, cudaMemcpyDeviceToDevice, st));

        // Indirect path (exact production order: verify -> commit_mega mirror+DeltaLog -> PLE rewind commit)
        EXPECT(cuda::try_ple_postops_indirect_agx(
                   d_desc, d_tbl, d_ple_pk, d_ple_hd_ind, d_ple_val,
                   d_ple_nk, d_ple_nq, d_ple_nc, d_ple_cw, S, d_ple_snap_ind,
                   /*keep_rows=*/false, /*rewind=*/true, cc, st, d_ple_gs), "ple rewind ind");
        EXPECT(cuda::try_gdn_deltalog_split4_verify_indirect_agx(
                   d_desc, d_tbl, 0, SlotBank::kGdnFloats,
                   d_gdn_h_ind, kGdnC, d_gdn_gate_ind, d_gdn_beta_ind, d_gdn_z, d_gdn_gam,
                   kEps, d_gdn_y_ind, kGdnHk, kGdnHv, S, /*keep_rows=*/false, d_gdn_xq_ind, st), "deltalog verify ind");
        IndirectCommitMegaParamAgx dl_cm = cm_p;
        dl_cm.n_qsa = 0; dl_cm.has_ple = 0;
        dl_cm.gdn_deltalog_mode = 1; dl_cm.gdn_deltalog_ring_m = kGdnDeltaLogM;
        EXPECT(cuda::try_commit_mega_indirect_agx(dl_cm, d_desc, d_tbl, st), "deltalog commit ind");
        EXPECT(cuda::try_ple_history_rewind_commit_indirect_agx(
                   d_desc, d_tbl, d_ple_snap_ind, ind.commitd, CB, S, kPleD, st), "ple rewind commit ind");

        // Direct reference oracle for DeltaLog Split-4 + 4B commit + PLE history rewind commit
        GdnDeltaLogGroupsL8 dl_ref{};
        PleRewindGroupsAgx rw_ref{};
        for (int r = 0; r < n_runs; ++r) {
            const int b = run_slot[r];
            dl_ref.state[r] = ref.gdn_state[b];
            dl_ref.ring[r]  = static_cast<GdnDeltaLogLayerL8*>(ref.gdn_dl_ring[b]);
            dl_ref.keep[r]  = ind.commitd + static_cast<size_t>(b) * CB;
            dl_ref.first[r] = run_first[r];
            dl_ref.ntok[r]  = run_ntok[r];
            rw_ref.dst_hist[r]  = ref.ple_hist[b];
            rw_ref.prev_hist[r] = ref.ple_prev[b];
            rw_ref.keep_ptr[r]  = ind.commitd + static_cast<size_t>(b) * CB;
            rw_ref.first_row[r] = static_cast<int16_t>(run_first[r]);
            rw_ref.run_len[r]   = static_cast<int16_t>(run_ntok[r]);
        }
        dl_ref.n = n_runs;
        rw_ref.n_groups = n_runs;
        EXPECT(cuda::gdn_deltalog_split4_verify_groups(
                   dl_ref, d_gdn_h_ind, kGdnC, d_gdn_gate_ind, d_gdn_beta_ind, d_gdn_z, d_gdn_gam,
                   kEps, d_gdn_y_ref, kGdnHk, kGdnHv, /*self_commit=*/false, d_gdn_xq_ref, st), "deltalog verify ref");
        EXPECT(cuda::gdn_deltalog_split4_commit_groups(dl_ref, 1, st), "deltalog commit ref");
        EXPECT(cuda::try_ple_history_rewind_commit_groups_agx(rw_ref, d_ple_snap_ind, kPleD, st), "ple rewind commit ref");
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Verify 0-ULP DeltaLog y/xq, ring head_len == keep_by_slot[b], 0-ULP PLE prev/rewind, and canaries untouched.
        expect_dev_eq(d_gdn_y_ind, d_gdn_y_ref, static_cast<size_t>(S) * kGdnZv * 4, "Test3 DeltaLog y");
        expect_dev_eq(d_gdn_xq_ind, d_gdn_xq_ref, xq_bytes, "Test3 DeltaLog xq");
        for (int b = 0; b < 6; ++b) {
            int32_t hdr[4]{}, hdr_ref[4]{};
            CUDA_CHECK(cudaMemcpy(hdr, ind.gdn_dl_ring[b], sizeof(hdr), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdr_ref, ref.gdn_dl_ring[b], sizeof(hdr_ref), cudaMemcpyDeviceToHost));
            EXPECT(hdr[0] == w.keep_by_slot[b] && hdr_ref[0] == w.keep_by_slot[b], "DeltaLog ring head_len == keep");
            expect_dev_eq(ind.ple_prev[b], ref.ple_prev[b], ple_sz, "Test3 ple_prev");
            expect_dev_eq(ind.ple_hist[b], ref.ple_hist[b], ple_sz, "Test3 ple_hist rewind");
        }
        for (int c = 6; c < 8; ++c) {
            expect_canary_untouched(ind.gdn_dl_ring[c], can_dl, "Test3 canary gdn_dl_ring");
            expect_canary_untouched(ind.ple_hist[c], can_ple, "Test3 canary ple_hist");
            expect_canary_untouched(ind.ple_prev[c], can_ple, "Test3 canary ple_prev");
            expect_canary_untouched(ind.gdn_state[c], can_gdn, "Test3 canary gdn_state");
        }
        std::printf("[PASS] Test 3: DeltaLog Split-4 indirect verify + 4B commit + PLE rewind indirect 0-ULP + canaries\n");
    }

    // Test 4: Back-to-back pipelined single-d_desc_active[gid] zero-sync serialization & 0-ULP race proof.
    // Queues WaveA (all 6 slots incl. slot 3) -> dcom_g -> IMMEDIATELY overwrites the SAME d_desc & d_row_pools
    // with WaveC (permuted runs, slot 3 IDLE) -> exec_g -> dcom_g on stream `st` with ZERO host sync between
    // waves, then proves exact 0-ULP (memcmp==0) parity vs sequential direct reference across all 6 active slots
    // + zero bytes modified in poisoned canary slots 6 & 7. Any race between WaveC's H2D overwrite of d_desc and
    // WaveA's dcom_g (or d_row_pools overwrite) immediately corrupts slot 3 and/or permuted runs 0,1,2,4,5.
    {
        // Sync ind -> ref across all 6 active slots before back-to-back comparison.
        for (int b = 0; b < 6; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(ref.ple_hist[b], ind.ple_hist[b], ple_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.gdn_state[b], ind.gdn_state[b], gdn_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.idx_tail[b], ind.idx_tail[b], tail_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.idx_dead[b], ind.idx_dead[b], dead_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.idx_pooled[b], ind.idx_pooled[b], pool_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.idx_bpos[b], ind.idx_bpos[b], 4, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.k_q4[b], ind.k_q4[b], kv_sz, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref.v_q4[b], ind.v_q4[b], kv_sz, cudaMemcpyDeviceToDevice, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Common valid keep counts for BOTH WaveA (run lengths 4,3,3,2,2,2) & WaveC (4,3,3,0,3,3).
        const int pipe_keep[6] = {2, 2, 1, 2, 2, 2};
        const int pipe_pos0 = 36;
        for (int b = 0; b < 6; ++b) {
            int32_t* c = h_commitd + static_cast<size_t>(b) * CB;
            c[0] = pipe_keep[b];
            c[1] = pipe_keep[b] - 1;
            for (int j = 0; j < S; ++j) c[2 + j] = (j < pipe_keep[b]) ? (pipe_pos0 + j) : -1;
        }
        const Wave* pipe_waves[2] = {&waves[0], &waves[2]};
        std::vector<int32_t> hsteps_pipe[2];
        int32_t* d_steps_pipe[2] = {nullptr, nullptr};
        for (int pi = 0; pi < 2; ++pi) {
            hsteps_pipe[pi].assign(S * kStepCount, 0);
            int slot_off[SlotBank::kSlots]{};
            for (int t = 0; t < S; ++t) {
                const int b = pipe_waves[pi]->rows[t];
                qsa_step_fill(hsteps_pipe[pi].data() + t * kStepCount, pipe_pos0 + slot_off[b]++, qs);
            }
            CUDA_CHECK(cudaMalloc(&d_steps_pipe[pi], hsteps_pipe[pi].size() * 4));
            CUDA_CHECK(cudaMemcpy(d_steps_pipe[pi], hsteps_pipe[pi].data(), hsteps_pipe[pi].size() * 4,
                                  cudaMemcpyHostToDevice));
            EXPECT(populate_indirect_slot_map_desc(h_desc[pi], pipe_waves[pi]->rows, S, SlotBank::kSlots,
                                                   static_cast<uint32_t>(200 + pi)), "populate pipe desc");
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // Enqueue BOTH waves back-to-back onto single stream `st` with ZERO host sync.
        // (Uses D2D d_steps_pipe + pinned h_desc[0..1] so cudaMemcpyAsync NEVER triggers pageable host sync.)
        for (int pi = 0; pi < 2; ++pi) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ind, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4,
                                       cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemsetAsync(d_scores_ind, 0, static_cast<size_t>(S) * kMaxBlocks * 4, st));
            CUDA_CHECK(cudaMemcpyAsync(d_steps, d_steps_pipe[pi], hsteps_pipe[pi].size() * 4,
                                       cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc + pi, sizeof(IndirectSlotMapDesc),
                                       cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaGraphLaunch(exec_g, st));
            CUDA_CHECK(cudaGraphLaunch(dcom_g, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int pi = 0; pi < 2; ++pi) cudaFree(d_steps_pipe[pi]);

        // Run sequential direct baked-pointer reference for WaveA then WaveC to verify exact 0-ULP.
        // Copy d_ple_pk -> d_ple_pk_ref before each ref wave because native_ple_postops_slot_batch
        // RMS-normalizes `key` in-place (whereas try_ple_postops_indirect_agx takes const projected_key).
        for (int pi = 0; pi < 2; ++pi) {
            const Wave& w = *pipe_waves[pi];
            CUDA_CHECK(cudaMemcpyAsync(d_ple_pk_ref, d_ple_pk, static_cast<size_t>(S) * kPleD * 4,
                                       cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_hd_ref, d_ple_hd_init, static_cast<size_t>(S) * kPleD * 4,
                                       cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemsetAsync(d_scores_ref, 0, static_cast<size_t>(S) * kMaxBlocks * 4, st));
            CUDA_CHECK(cudaMemcpyAsync(d_steps, hsteps_pipe[pi].data(), hsteps_pipe[pi].size() * 4,
                                       cudaMemcpyHostToDevice, st));
            int run_first[S]{}, run_ntok[S]{}, run_slot[S]{}, n_runs = 0;
            for (int t = 0; t < S;) {
                const int first = t, b = w.rows[first];
                while (t < S && w.rows[t] == b) ++t;
                run_slot[n_runs] = b; run_first[n_runs] = first; run_ntok[n_runs] = t - first;
                ++n_runs;
            }
            float* hists[S]{};
            for (int t = 0; t < S; ++t) hists[t] = ref.ple_hist[w.rows[t]];
            PleWeights pw{};
            pw.norm_key = d_ple_nk; pw.norm_query = d_ple_nq; pw.norm_conv = d_ple_nc; pw.conv1d_f16 = d_ple_cw;
            native_ple_postops_slot_batch(d_ple_pk_ref, d_ple_hd_ref, d_ple_val, hists, pw,
                                          d_ple_qn_ref, d_ple_gt_ref, d_ple_pg_ref, S, d_ple_snap_ref, st);
            GdnConvGroups cg{}; GdnGroups gg{}; QsaIndexerAppendGroups iag{};
            QsaScoreGroups sg{}; QsaAttnSlotPools ap{};
            for (int r = 0; r < n_runs; ++r) {
                const int b = run_slot[r];
                cg.conv[r] = ref.gdn_state[b] + SlotBank::kGdnStateFloats;
                cg.first[r] = run_first[r]; cg.ntok[r] = run_ntok[r];
                gg.state[r] = ref.gdn_state[b];
                gg.first[r] = run_first[r]; gg.ntok[r] = run_ntok[r]; gg.keep[r] = nullptr;
                iag.group[r].buffers = QsaIndexerBuffers{ref.idx_tail[b], ref.idx_dead[b], ref.idx_pooled[b], ref.idx_bpos[b]};
                iag.group[r].max_cells = SlotBank::kMaxCells;
                iag.group[r].first = run_first[r]; iag.group[r].ntok = run_ntok[r];
                sg.pooled[r] = ref.idx_pooled[b]; sg.dead[r] = ref.idx_dead[b];
                sg.first[r] = run_first[r]; sg.ntok[r] = run_ntok[r];
                CUDA_CHECK(cudaMemcpyAsync(ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats,
                                           ref.idx_tail[b], tail_sz, cudaMemcpyDeviceToDevice, st));
                kv_append_q4_steps(ref.k_q4[b], ref.v_q4[b], ref.page_table[b],
                                   d_steps + run_first[r] * kStepCount, kStepCount, run_ntok[r],
                                   d_kcur + run_first[r] * kNKv * kHd, d_vcur + run_first[r] * kNKv * kHd, qs, st);
            }
            cg.n = gg.n = iag.ng = sg.ng = n_runs;
            for (int t = 0; t < S; ++t) ap.p[t] = ref.make_pools(w.rows[t]);
            EXPECT(cuda::gdn_decode_prep_fused_groups(
                       cg, d_gdn_qkv, d_gdn_cw, d_gdn_h_ref, kGdnC, 2 * kGdnHk, kEps, false,
                       d_gdn_x, d_gdn_wa, d_gdn_wb, d_gdn_dt, d_gdn_a, d_gdn_gate_ref, d_gdn_beta_ref,
                       kGdnN, kGdnHv, S, st), "Test4 gdn prep ref");
            EXPECT(cuda::gdn_step_norm_groups_w64_cs_direct_agx(
                       gg, d_gdn_h_ref, kGdnC, d_gdn_gate_ref, d_gdn_beta_ref, d_gdn_z, d_gdn_gam,
                       kEps, d_gdn_y_ref, kGdnHk, kGdnHv, false, st, false, d_gdn_xq_ref), "Test4 gdn rec ref");
            native_qsa_indexer_append_groups(d_idx_raw, d_steps + kStepPos, kStepCount,
                                             d_idx_gam, kEps, iag, qs, rope_sc, st);
            EXPECT(qsa_block_scores_slot_groups(sg, d_idx_q, d_steps, kMaxBlocks, qs, d_scores_ref, st), "Test4 scores ref");
            EXPECT(qsa_decode_attn_slots(d_qcur, ap, d_sel, d_steps, kCap, qs, d_attn_sc_ref, d_attn_ref, S, st), "Test4 attn ref");
            cuda::CommitMegaParamAgx ref_cm{};
            ref_cm.qkv_base = d_gdn_qkv; ref_cm.h_base = d_gdn_h_ref;
            ref_cm.gate_base = d_gdn_gate_ref; ref_cm.beta_base = d_gdn_beta_ref;
            ref_cm.idx_raw_base = d_idx_raw; ref_cm.ple_hist_src = d_ple_snap_ref;
            ref_cm.gdn_floats = SlotBank::kGdnFloats; ref_cm.gdn_conv_off = SlotBank::kGdnStateFloats;
            ref_cm.gdn_layer_rows = S; ref_cm.qsa_layer_rows = S;
            ref_cm.idx_block = SlotBank::kIdxBlock; ref_cm.idx_key_dim = kIdxDim;
            ref_cm.idx_rot_dim = 64; ref_cm.page_size = SlotBank::kPageSize;
            ref_cm.ple_hist_floats = static_cast<int64_t>(kPleD) * kPleHist;
            ref_cm.eps = kEps;
            ref_cm.rope_freq_base = cm_p.rope_freq_base; ref_cm.rope_freq_scale = cm_p.rope_freq_scale;
            ref_cm.rope_corr_low = cm_p.rope_corr_low; ref_cm.rope_corr_high = cm_p.rope_corr_high;
            ref_cm.rope_ext_factor = cm_p.rope_ext_factor; ref_cm.rope_attn_factor = cm_p.rope_attn_factor;
            ref_cm.conv_channels = kGdnC; ref_cm.h_k = kGdnHk; ref_cm.h_v = kGdnHv;
            ref_cm.n_gdn = 1; ref_cm.n_qsa = 1; ref_cm.n_runs = n_runs;
            ref_cm.n_qsa_entries = n_runs;
            ref_cm.has_ple = 1; ref_cm.mirror_commit = 1; ref_cm.commit_stride = CB;
            ref_cm.qsa_wikn[0] = d_idx_gam;
            for (int r = 0; r < n_runs; ++r) {
                const int b = run_slot[r];
                auto& rr = ref_cm.runs[r];
                rr.gdn_state_base = ref.gdn_state[b];
                rr.ple_hist_dst = ref.ple_hist[b];
                rr.ple_row_off = run_first[r];
                rr.commit_dst = ref.commitd + static_cast<size_t>(b) * CB;
                rr.commit_src = m_commitd + static_cast<size_t>(b) * CB;
                rr.first = run_first[r]; rr.ntok = run_ntok[r];
                auto& qe = ref_cm.qsa[r];
                qe.tail = ref.idx_tail[b]; qe.dead = ref.idx_dead[b];
                qe.pooled = ref.idx_pooled[b]; qe.block_pos = ref.idx_bpos[b];
                qe.tail_src = ref.tail_snap_b + static_cast<size_t>(b) * kTailFloats;
                qe.max_cells = SlotBank::kMaxCells;
                qe.qsa_layer = 0;
                qe.run_idx = static_cast<int16_t>(r);
            }
            EXPECT(cuda::commit_mega_stage_direct_agx(ref_cm, st), "Test4 commit mega ref");
            CUDA_CHECK(cudaStreamSynchronize(st));
        }

        for (int b = 0; b < 6; ++b) {
            expect_dev_eq(ind.ple_hist[b], ref.ple_hist[b], ple_sz, "Test4 pipelined ple_hist");
            expect_dev_eq(ind.gdn_state[b], ref.gdn_state[b], gdn_sz, "Test4 pipelined gdn_state");
            expect_dev_eq(ind.idx_tail[b], ref.idx_tail[b], tail_sz, "Test4 pipelined idx_tail");
            expect_dev_eq(ind.idx_dead[b], ref.idx_dead[b], dead_sz, "Test4 pipelined idx_dead");
            expect_dev_eq(ind.idx_pooled[b], ref.idx_pooled[b], pool_sz, "Test4 pipelined idx_pooled");
            expect_dev_eq(ind.idx_bpos[b], ref.idx_bpos[b], 4, "Test4 pipelined idx_bpos");
            expect_dev_eq(ind.k_q4[b], ref.k_q4[b], kv_sz, "Test4 pipelined k_q4");
            expect_dev_eq(ind.v_q4[b], ref.v_q4[b], kv_sz, "Test4 pipelined v_q4");
        }
        for (int c = 6; c < 8; ++c) {
            expect_canary_untouched(ind.gdn_state[c], can_gdn, "Test4 canary gdn_state");
            expect_canary_untouched(ind.ple_hist[c], can_ple, "Test4 canary ple_hist");
            expect_canary_untouched(ind.idx_tail[c], can_tail, "Test4 canary idx_tail");
            expect_canary_untouched(ind.idx_pooled[c], can_pool, "Test4 canary idx_pooled");
        }
        std::printf("[PASS] Test 4: Back-to-back single-d_desc_active[gid] WaveA->WaveC zero-sync 0-ULP + racecheck proof\n");
    }

    // Test 5: keep_rows=true (6x1) in-place advance vs direct 6x1 (verify 6x1 never corrupts canaries)
    {
        const int r6x1[6] = {0, 1, 2, 3, 4, 5};
        EXPECT(populate_indirect_slot_map_desc(h_desc[0], r6x1, 6, SlotBank::kSlots, 300u), "populate 6x1");
        CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc, sizeof(IndirectSlotMapDesc), cudaMemcpyHostToDevice, st));
        // Sync ind -> ref before 6x1 comparison
        for (int b = 0; b < 6; ++b) {
            CUDA_CHECK(cudaMemcpy(ref.ple_hist[b], ind.ple_hist[b], ple_sz, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(ref.gdn_state[b], ind.gdn_state[b], gdn_sz, cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_ple_hd_ind, d_ple_hd_init, 6 * kPleD * 4, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_ple_hd_ref, d_ple_hd_init, 6 * kPleD * 4, cudaMemcpyDeviceToDevice));
        EXPECT(cuda::try_ple_postops_indirect_agx(
                   d_desc, d_tbl, d_ple_pk, d_ple_hd_ind, d_ple_val,
                   d_ple_nk, d_ple_nq, d_ple_nc, d_ple_cw, 6, nullptr,
                   /*keep_rows=*/true, /*rewind=*/false, cc, st, d_ple_gs), "ple 6x1 ind");
        EXPECT(cuda::try_gdn_decode_prep_fused_indirect_agx(
                   d_desc, d_tbl, 0, SlotBank::kGdnFloats, SlotBank::kGdnStateFloats,
                   d_gdn_qkv, d_gdn_cw, d_gdn_h_ind, kGdnC, 2 * kGdnHk, kEps, /*commit=*/true, /*run_ab=*/true,
                   d_gdn_x, d_gdn_wa, d_gdn_wb, d_gdn_dt, d_gdn_a, d_gdn_gate_ind, d_gdn_beta_ind,
                   kGdnN, kGdnHv, 6, st), "gdn prep 6x1 ind");
        EXPECT(cuda::try_gdn_groups_w64_indirect_agx(
                   d_desc, d_tbl, 0, SlotBank::kGdnFloats,
                   d_gdn_h_ind, kGdnC, d_gdn_gate_ind, d_gdn_beta_ind, d_gdn_z, d_gdn_gam,
                   kEps, d_gdn_y_ind, kGdnHk, kGdnHv, 6, /*keep_rows=*/true, d_one, nullptr, st), "gdn rec 6x1 ind");

        float* hists6[6]{};
        GdnConvGroups cg6{}; GdnGroups gg6{};
        for (int b = 0; b < 6; ++b) {
            hists6[b] = ref.ple_hist[b];
            cg6.conv[b] = ref.gdn_state[b] + SlotBank::kGdnStateFloats;
            cg6.first[b] = b; cg6.ntok[b] = 1;
            gg6.state[b] = ref.gdn_state[b];
            gg6.first[b] = b; gg6.ntok[b] = 1; gg6.keep[b] = d_one;
        }
        cg6.n = gg6.n = 6;
        PleWeights pw{};
        pw.norm_key = d_ple_nk; pw.norm_query = d_ple_nq; pw.norm_conv = d_ple_nc; pw.conv1d_f16 = d_ple_cw;
        CUDA_CHECK(cudaMemcpyAsync(d_ple_pk_ref, d_ple_pk, 6 * kPleD * 4, cudaMemcpyDeviceToDevice, st));
        native_ple_postops_slot_batch(d_ple_pk_ref, d_ple_hd_ref, d_ple_val, hists6, pw,
                                      d_ple_qn_ref, d_ple_gt_ref, d_ple_pg_ref, 6, nullptr, st);
        EXPECT(cuda::gdn_decode_prep_fused_groups(
                   cg6, d_gdn_qkv, d_gdn_cw, d_gdn_h_ref, kGdnC, 2 * kGdnHk, kEps, true,
                   d_gdn_x, d_gdn_wa, d_gdn_wb, d_gdn_dt, d_gdn_a, d_gdn_gate_ref, d_gdn_beta_ref,
                   kGdnN, kGdnHv, 6, st), "gdn prep 6x1 ref");
        EXPECT(cuda::gdn_step_norm_groups_w64_cs_direct_agx(
                   gg6, d_gdn_h_ref, kGdnC, d_gdn_gate_ref, d_gdn_beta_ref, d_gdn_z, d_gdn_gam,
                   kEps, d_gdn_y_ref, kGdnHk, kGdnHv, true, st, false, nullptr), "gdn rec 6x1 ref");
        CUDA_CHECK(cudaStreamSynchronize(st));

        expect_dev_eq(d_ple_hd_ind, d_ple_hd_ref, 6 * kPleD * 4, "6x1 PLE hidden");
        expect_dev_eq(d_gdn_y_ind, d_gdn_y_ref, 6 * kGdnZv * 4, "6x1 GDN y");
        for (int b = 0; b < 6; ++b) {
            expect_dev_eq(ind.ple_hist[b], ref.ple_hist[b], ple_sz, "6x1 ple_hist");
            expect_dev_eq(ind.gdn_state[b], ref.gdn_state[b], gdn_sz, "6x1 gdn_state");
        }
        for (int c = 6; c < 8; ++c) {
            expect_canary_untouched(ind.ple_hist[c], can_ple, "6x1 canary ple_hist");
            expect_canary_untouched(ind.gdn_state[c], can_gdn, "6x1 canary gdn_state");
        }
        std::printf("[PASS] Test 5: keep_rows=true (6x1) in-place 0-ULP parity + canaries untouched\n");
    }

    // Cleanup
    cudaGraphExecDestroy(exec_g);
    cudaGraphExecDestroy(dcom_g);
    cudaFree(d_row_pools);
    cudaFree(d_tbl);
    cudaFree(d_desc);
    cudaFreeHost(h_desc);
    cudaFreeHost(h_commitd);
    cudaFree(d_ple_pk); cudaFree(d_ple_pk_ref); cudaFree(d_ple_val); cudaFree(d_ple_nk); cudaFree(d_ple_nq); cudaFree(d_ple_nc);
    cudaFree(d_ple_cw); cudaFree(d_ple_hd_init); cudaFree(d_ple_hd_ind); cudaFree(d_ple_hd_ref);
    cudaFree(d_ple_snap_ind); cudaFree(d_ple_snap_ref); cudaFree(d_ple_gs);
    cudaFree(d_ple_qn_ref); cudaFree(d_ple_gt_ref); cudaFree(d_ple_pg_ref);
    cudaFree(d_gdn_qkv); cudaFree(d_gdn_cw); cudaFree(d_gdn_x); cudaFree(d_gdn_wa); cudaFree(d_gdn_wb);
    cudaFree(d_gdn_dt); cudaFree(d_gdn_a); cudaFree(d_gdn_z); cudaFree(d_gdn_gam);
    cudaFree(d_gdn_h_ind); cudaFree(d_gdn_h_ref); cudaFree(d_gdn_gate_ind); cudaFree(d_gdn_gate_ref);
    cudaFree(d_gdn_beta_ind); cudaFree(d_gdn_beta_ref); cudaFree(d_gdn_y_ind); cudaFree(d_gdn_y_ref);
    cudaFree(d_gdn_xq_ind); cudaFree(d_gdn_xq_ref);
    cudaFree(d_idx_raw); cudaFree(d_idx_gam); cudaFree(d_idx_q);
    cudaFree(d_scores_ind); cudaFree(d_scores_ref);
    cudaFree(d_kcur); cudaFree(d_vcur); cudaFree(d_qcur);
    cudaFree(d_steps); cudaFree(d_sel); cudaFree(d_one);
    cudaFree(d_attn_sc_ind); cudaFree(d_attn_sc_ref); cudaFree(d_attn_ind); cudaFree(d_attn_ref);
    ind.free_all();
    ref.free_all();
    cudaStreamDestroy(st);
}

void set_env_portable(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

// =================================================================================================
// Test 6: 24-Slot Indirect M-RoPE Decoupled Regression (qsa_zs_mode=1 INT8 & qsa_zs_mode=0 FP32)
// =================================================================================================
// Verifies 8-element (`kMropeSlotStride == 8`) slot-record striding across all 24 slots (`b=0..23`)
// in ONE simultaneous indirect grid launch for:
//   - Subtest 6A (Pure-Text): all 24 slots have `mdelta=0, bnd_cell=-1`; omitting `<< 3` causes
//     `b=1, 9, 17` to read neighbor `bnd_cell=-1` as `mdelta=-1`, shifting RoPE angles by -1.
//   - Subtest 6B (Mixed Vision+Text): distinct Vision `mdelta` + 3D boundary `(bt,bh,bw)` overrides
//     on multiple slots `b >= 1` interleaved with pure-text slots (`b=8` aliases slot 1 and `b=16`
//     aliases slot 2 without `<< 3`), proving zero cross-slot leakage and 0-ULP parity vs per-slot
//     ground-truth M-RoPE tables across both indirect append and indirect commit kernels.
void test_gpu_mrope_decoupled_indirect_multislot_24() {
    using namespace strata::agx;
    using namespace strata::kernels;

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int kSlots24    = 24;
    constexpr int kIdxDim     = 128;
    constexpr int kIdxHeads   = 4;
    constexpr int kIdxBlock   = 4;
    constexpr int kMaxCells   = 256;
    constexpr int kMaxBlocks  = kMaxCells / kIdxBlock + 1;  // 65
    constexpr int kTailFloats = (kIdxBlock - 1) * kIdxDim;  // 384
    constexpr int kCB         = 2 + 4;                      // [keep, ple_idx, pos0..pos3]
    constexpr float kEps      = 1e-6f;
    const size_t tail_sz      = static_cast<size_t>(kTailFloats) * sizeof(float);
    const size_t dead_sz      = static_cast<size_t>(kIdxDim) * sizeof(float);
    const size_t pool_fp32_sz = static_cast<size_t>(kMaxBlocks) * kIdxDim * sizeof(float);
    const size_t pool_zs_sz   = static_cast<size_t>(kMaxBlocks) * sizeof(QsaZsInt8Row);

    QsaShapes qs{};
    qs.n_head = static_cast<int>(strata::core::kCompiledGeometry.n_head);
    qs.n_head_kv = static_cast<int>(strata::core::kCompiledGeometry.n_head_kv);
    qs.head_dim = static_cast<int>(strata::core::kCompiledGeometry.head_dim);
    qs.n_rot = 64;
    qs.idx_n_head = kIdxHeads;
    qs.idx_dim = kIdxDim;
    qs.idx_block = kIdxBlock;
    qs.idx_top_k = 2048;
    qs.page_size = 64;
    const RopeScaling rope_sc{};
    const auto rka = rope_sc.kernel_args(64);

    SplitMix64 rng(0x4D524F50453234ULL);

    // Distinct per-slot initial tail/dead/raw inputs so every slot exercises unique activations.
    std::vector<std::vector<float>> h_tail0(kSlots24, std::vector<float>(kTailFloats));
    std::vector<std::vector<float>> h_dead0(kSlots24, std::vector<float>(kIdxDim));
    std::vector<float> h_raw(static_cast<size_t>(kSlots24) * kIdxDim);
    std::vector<float> h_gamma(kIdxDim);
    fill_f32(h_raw, rng, -0.75f, 0.75f);
    fill_f32(h_gamma, rng, 0.5f, 1.5f);
    for (int b = 0; b < kSlots24; ++b) {
        fill_f32(h_tail0[b], rng, -0.6f, 0.6f);
        fill_f32(h_dead0[b], rng, -0.4f, 0.4f);
    }

    // Slot b completes block `10 + (b % 4)` (block_cell = 40, 44, 48, 52; pos = block_cell + 3).
    std::vector<int32_t> h_pos(kSlots24, 0);
    std::vector<int32_t> h_block_cell(kSlots24, 0);
    for (int b = 0; b < kSlots24; ++b) {
        h_block_cell[b] = 40 + 4 * (b % 4);
        h_pos[b] = h_block_cell[b] + (kIdxBlock - 1);
    }

    float *d_raw = nullptr, *d_gamma = nullptr;
    int32_t *d_pos = nullptr;
    float *d_tail_snap = nullptr;
    int32_t *h_commit = nullptr, *m_commit = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tail_snap, static_cast<size_t>(kSlots24) * tail_sz));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaHostAlloc(&h_commit, static_cast<size_t>(kSlots24) * kCB * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&m_commit, h_commit, 0));
    std::memset(h_commit, 0, static_cast<size_t>(kSlots24) * kCB * sizeof(int32_t));
    for (int b = 0; b < kSlots24; ++b) {
        int32_t* cb = h_commit + static_cast<size_t>(b) * kCB;
        cb[0] = 1;
        cb[1] = 0;
        cb[2] = h_pos[b];
        cb[3] = -1;
        cb[4] = -1;
        cb[5] = -1;
        CUDA_CHECK(cudaMemcpy(d_tail_snap + static_cast<size_t>(b) * kTailFloats,
                              h_tail0[b].data(), tail_sz, cudaMemcpyHostToDevice));
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // Allocate 24-slot indirect bank + 24-slot reference bank + per-slot ground-truth M-RoPE tables.
    float *ind_tail[kSlots24]{}, *ind_dead[kSlots24]{}, *ind_pool[kSlots24]{};
    int32_t *ind_bpos[kSlots24]{};
    float *ref_tail[kSlots24]{}, *ref_dead[kSlots24]{}, *ref_pool[kSlots24]{};
    int32_t *ref_bpos[kSlots24]{};
    int32_t *d_mrope_slot[kSlots24]{};
    for (int b = 0; b < kSlots24; ++b) {
        CUDA_CHECK(cudaMalloc(&ind_tail[b], tail_sz));
        CUDA_CHECK(cudaMalloc(&ind_dead[b], dead_sz));
        CUDA_CHECK(cudaMalloc(&ind_pool[b], pool_fp32_sz));
        CUDA_CHECK(cudaMalloc(&ind_bpos[b], sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&ref_tail[b], tail_sz));
        CUDA_CHECK(cudaMalloc(&ref_dead[b], dead_sz));
        CUDA_CHECK(cudaMalloc(&ref_pool[b], pool_fp32_sz));
        CUDA_CHECK(cudaMalloc(&ref_bpos[b], sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mrope_slot[b], static_cast<size_t>(kMaxCells) * 3u * sizeof(int32_t)));
    }

    // Build single 24-slot IndirectSlotMapDesc (all 24 slots live concurrently: b = 0..23).
    int rows24[kSlots24]{};
    for (int b = 0; b < kSlots24; ++b) rows24[b] = b;
    IndirectSlotMapDesc h_desc{};
    EXPECT(populate_indirect_slot_map_desc(h_desc, rows24, kSlots24, kSlots24, 601u), "populate 24-slot desc");
    EXPECT(h_desc.n_runs == kSlots24, "24-slot desc n_runs == 24");
    IndirectSlotMapDesc* d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, sizeof(IndirectSlotMapDesc)));
    CUDA_CHECK(cudaMemcpy(d_desc, &h_desc, sizeof(IndirectSlotMapDesc), cudaMemcpyHostToDevice));

    IndirectSlotTableDev h_tbl{};
    h_tbl.n_slots = kSlots24;
    h_tbl.n_qsa_stage = 1;
    h_tbl.n_gdn_stage = 0;
    for (int b = 0; b < kSlots24; ++b) {
        h_tbl.qsa[0].idx_tail[b] = ind_tail[b];
        h_tbl.qsa[0].idx_dead[b] = ind_dead[b];
        h_tbl.qsa[0].idx_pooled[b] = ind_pool[b];
        h_tbl.qsa[0].idx_block_pos[b] = ind_bpos[b];
        h_tbl.qsa[0].page_table[b] = nullptr;
        h_tbl.qsa[0].max_cells[b] = kMaxCells;
        h_tbl.qsa[0].total_pages[b] = 0;
    }
    IndirectSlotTableDev* d_tbl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tbl, sizeof(IndirectSlotTableDev)));
    CUDA_CHECK(cudaMemcpy(d_tbl, &h_tbl, sizeof(IndirectSlotTableDev), cudaMemcpyHostToDevice));

    auto reset_slot_buffers = [&](bool poison_ind_tail) {
        const int32_t bp0 = 0;
        for (int b = 0; b < kSlots24; ++b) {
            if (poison_ind_tail) {
                CUDA_CHECK(cudaMemsetAsync(ind_tail[b], 0x5A, tail_sz, st));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(ind_tail[b], h_tail0[b].data(), tail_sz, cudaMemcpyHostToDevice, st));
            }
            CUDA_CHECK(cudaMemcpyAsync(ref_tail[b], h_tail0[b].data(), tail_sz, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ind_dead[b], h_dead0[b].data(), dead_sz, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref_dead[b], h_dead0[b].data(), dead_sz, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemsetAsync(ind_pool[b], 0, pool_fp32_sz, st));
            CUDA_CHECK(cudaMemsetAsync(ref_pool[b], 0, pool_fp32_sz, st));
            CUDA_CHECK(cudaMemcpyAsync(ind_bpos[b], &bp0, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ref_bpos[b], &bp0, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
    };

    struct SlotMropeCfg {
        int32_t delta = 0;
        int32_t bnd_cell = -1;
        int32_t bt = 0;
        int32_t bh = 0;
        int32_t bw = 0;
    };

    // Pure-text (6A) and Mixed Vision+Text (6B) scenarios across all 24 slots.
    SlotMropeCfg pure_text_cfg[kSlots24]{};
    SlotMropeCfg mixed_cfg[kSlots24]{};
    // Distinct Vision deltas & 3D boundary overrides on multiple slots b >= 1;
    // b=8 (text) aliases slot 1 and b=16 (text) aliases slot 2 if << 3 is omitted.
    mixed_cfg[1]  = {-24, -1,  0,  0,  0};
    mixed_cfg[2]  = {-16, 48, 22, 29, 35};
    mixed_cfg[7]  = {-32, -1,  0,  0,  0};
    mixed_cfg[11] = {-20, 52, 19, 25, 31};
    mixed_cfg[17] = {-28, -1,  0,  0,  0};
    mixed_cfg[23] = {-14, -1,  0,  0,  0};

    // Capture pure-text slot 1 pooled block for negative-control firing proof (Vision != Text).
    std::vector<uint8_t> text_slot1_zs_pool(pool_zs_sz, 0);
    std::vector<uint8_t> text_slot1_fp32_pool(pool_fp32_sz, 0);

    // Register all 24 indirect pooled buffers once so mrope_decoupled_delta_base_dev_ptr_agx() is non-null.
    mrope_decoupled_reset_for_tests_agx();
    for (int b = 0; b < kSlots24; ++b) {
        mrope_decoupled_register_pooled_slot_agx(ind_pool[b], b, dev);
    }

    auto run_scenario = [&](const char* scenario_name, const SlotMropeCfg cfg[kSlots24], bool is_mixed) {
        // Upload per-slot ground-truth M-RoPE tables for reference verification.
        std::vector<int32_t> h_mt(static_cast<size_t>(kMaxCells) * 3u, 0);
        for (int b = 0; b < kSlots24; ++b) {
            for (int c = 0; c < kMaxCells; ++c) {
                const int32_t p = (c + cfg[b].delta > 0) ? (c + cfg[b].delta) : 0;
                h_mt[static_cast<size_t>(c) * 3u + 0u] = p;
                h_mt[static_cast<size_t>(c) * 3u + 1u] = p;
                h_mt[static_cast<size_t>(c) * 3u + 2u] = p;
            }
            if (cfg[b].bnd_cell >= 0 && cfg[b].bnd_cell < kMaxCells) {
                h_mt[static_cast<size_t>(cfg[b].bnd_cell) * 3u + 0u] = cfg[b].bt;
                h_mt[static_cast<size_t>(cfg[b].bnd_cell) * 3u + 1u] = cfg[b].bh;
                h_mt[static_cast<size_t>(cfg[b].bnd_cell) * 3u + 2u] = cfg[b].bw;
            }
            CUDA_CHECK(cudaMemcpy(d_mrope_slot[b], h_mt.data(), h_mt.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice));
        }

        for (int zs_mode : {kQsaZsInt8KGrp32, kQsaZsOff}) {
            const size_t cmp_pool_sz = (zs_mode == kQsaZsInt8KGrp32) ? pool_zs_sz : pool_fp32_sz;
            const char* mode_tag = (zs_mode == kQsaZsInt8KGrp32) ? "qsa_zs_mode=1(INT8)" : "qsa_zs_mode=0(FP32)";

            if (zs_mode == kQsaZsInt8KGrp32) {
                for (int b = 0; b < kSlots24; ++b) {
                    cuda::qsa_zs_register_inplace(ref_pool[b], kMaxBlocks, dev, kQsaZsInt8KGrp32);
                }
            }

            // Two passes per mode: pass=0 tests indirect APPEND, pass=1 tests indirect COMMIT (with tail restore).
            for (int pass = 0; pass < 2; ++pass) {
                const bool is_commit = (pass == 1);
                reset_slot_buffers(/*poison_ind_tail=*/is_commit);

                // 1) Ground-truth reference per slot using explicit per-slot d_mrope_slot[b] table.
                set_env_portable("STRATA_MROPE_DECOUPLED_PREFILL", "0");
                set_env_portable("STRATA_QSA_INDEXER_TC_ZEROSHADOW", zs_mode == kQsaZsInt8KGrp32 ? "1" : "0");
                reset_env_for_tests();
                for (int b = 0; b < kSlots24; ++b) {
                    mrope_table_set(d_mrope_slot[b]);
                    QsaIndexerBuffers rb{ref_tail[b], ref_dead[b], ref_pool[b], ref_bpos[b]};
                    native_qsa_indexer_append_steps(
                        d_raw + static_cast<size_t>(b) * kIdxDim, d_pos + b, 1, 1, 0,
                        d_gamma, kEps, rb, qs, kMaxCells, rope_sc, st);
                }
                CUDA_CHECK(cudaStreamSynchronize(st));

                // 2) Decoupled indirect launch across ALL 24 slots simultaneously (mrope_table == nullptr).
                mrope_table_set(nullptr);
                set_env_portable("STRATA_MROPE_DECOUPLED_PREFILL", "1");
                set_env_portable("STRATA_QSA_INDEXER_TC_ZEROSHADOW", zs_mode == kQsaZsInt8KGrp32 ? "1" : "0");
                reset_env_for_tests();
                for (int b = 0; b < kSlots24; ++b) {
                    mrope_decoupled_set_slot_delta_agx(b, cfg[b].delta);
                    if (cfg[b].bnd_cell >= 0) {
                        mrope_decoupled_set_slot_boundary_agx(b, cfg[b].bnd_cell, cfg[b].bt, cfg[b].bh, cfg[b].bw);
                    } else {
                        mrope_decoupled_set_slot_boundary_agx(b, -1, 0, 0, 0);
                    }
                }
                EXPECT(mrope_decoupled_delta_base_dev_ptr_agx(dev) != nullptr, "mdelta_base must be non-null");

                if (zs_mode == kQsaZsInt8KGrp32) {
                    if (!is_commit) {
                        EXPECT(cuda::try_qsa_zs_append_indirect_agx(
                                   d_desc, d_tbl, 0, kQsaZsInt8KGrp32, kSlots24,
                                   d_raw, d_pos, 1, d_gamma, kEps, qs, rope_sc, st),
                               "24-slot qsa_zs_append_indirect");
                    } else {
                        EXPECT(cuda::try_qsa_zs_commit_indirect_agx(
                                   d_desc, d_tbl, 0, kQsaZsInt8KGrp32, kSlots24, 1, kCB,
                                   d_raw, d_tail_snap, m_commit, d_gamma, kEps, qs, rope_sc, st),
                               "24-slot qsa_zs_commit_indirect");
                    }
                } else {
                    if (!is_commit) {
                        EXPECT(cuda::try_qsa_indexer_append_fp32_indirect_agx(
                                   d_desc, d_tbl, 0, kSlots24,
                                   d_raw, d_pos, 1, d_gamma, kEps, qs, rope_sc, st),
                               "24-slot qsa_fp32_append_indirect");
                    } else {
                        IndirectCommitMegaParamAgx cm_q{};
                        cm_q.idx_raw_base = d_raw;
                        cm_q.tail_snap_b = d_tail_snap;
                        cm_q.commit_src_base = m_commit;
                        cm_q.qsa_layer_rows = kSlots24;
                        cm_q.commit_stride = kCB;
                        cm_q.nQ_b = 1;
                        cm_q.idx_block = kIdxBlock;
                        cm_q.idx_key_dim = kIdxDim;
                        cm_q.idx_rot_dim = 64;
                        cm_q.page_size = qs.page_size;
                        cm_q.max_runs = kSlots24;
                        cm_q.eps = kEps;
                        cm_q.rope_freq_base = static_cast<float>(rope_sc.freq_base);
                        cm_q.rope_freq_scale = rka.freq_scale;
                        cm_q.rope_corr_low = rka.corr_low;
                        cm_q.rope_corr_high = rka.corr_high;
                        cm_q.rope_ext_factor = rka.ext_factor;
                        cm_q.rope_attn_factor = rka.attn_factor;
                        cm_q.n_gdn = 0;
                        cm_q.n_qsa = 1;
                        cm_q.has_ple = 0;
                        cm_q.mirror_commit = 0;
                        cm_q.qsa_wikn[0] = d_gamma;
                        EXPECT(cuda::try_commit_mega_indirect_agx(cm_q, d_desc, d_tbl, st),
                               "24-slot commit_mega_indirect FP32 QSA");
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(st));

                // 3) Assert exact 0-ULP (memcmp == 0) across ALL 24 slots and exact logical block_pos.
                for (int b = 0; b < kSlots24; ++b) {
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "%s %s %s slot=%d pooled",
                                  scenario_name, mode_tag, is_commit ? "commit" : "append", b);
                    expect_dev_eq(ind_pool[b], ref_pool[b], cmp_pool_sz, lbl);
                    expect_dev_eq(ind_tail[b], ref_tail[b], tail_sz, "24-slot tail");
                    expect_dev_eq(ind_dead[b], ref_dead[b], dead_sz, "24-slot dead");
                    int32_t bp_ind = -1, bp_ref = -1;
                    CUDA_CHECK(cudaMemcpy(&bp_ind, ind_bpos[b], sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&bp_ref, ref_bpos[b], sizeof(int32_t), cudaMemcpyDeviceToHost));
                    EXPECT(bp_ind == bp_ref && bp_ind == h_block_cell[b],
                           "24-slot block_pos must equal logical block_cell (unshifted by mdelta)");
                }

                // 4) Negative-control firing proof: record pure-text slot 1 output and assert Mixed
                //    Vision slot 1 (delta=-24) produces strictly distinct rotated pooled keys.
                if (!is_commit) {
                    if (!is_mixed) {
                        if (zs_mode == kQsaZsInt8KGrp32) {
                            CUDA_CHECK(cudaMemcpy(text_slot1_zs_pool.data(), ind_pool[1], pool_zs_sz,
                                                  cudaMemcpyDeviceToHost));
                        } else {
                            CUDA_CHECK(cudaMemcpy(text_slot1_fp32_pool.data(), ind_pool[1], pool_fp32_sz,
                                                  cudaMemcpyDeviceToHost));
                        }
                    } else {
                        std::vector<uint8_t> vis_s1(cmp_pool_sz, 0);
                        CUDA_CHECK(cudaMemcpy(vis_s1.data(), ind_pool[1], cmp_pool_sz, cudaMemcpyDeviceToHost));
                        const auto& base_s1 =
                            (zs_mode == kQsaZsInt8KGrp32) ? text_slot1_zs_pool : text_slot1_fp32_pool;
                        EXPECT(std::memcmp(vis_s1.data(), base_s1.data(), cmp_pool_sz) != 0,
                               "Vision slot 1 M-RoPE offset must alter rotated pooled key vs pure-text baseline");
                    }
                }
            }

            if (zs_mode == kQsaZsInt8KGrp32) {
                for (int b = 0; b < kSlots24; ++b) {
                    cuda::qsa_zs_unregister_inplace(ref_pool[b]);
                }
            }
        }
    };

    run_scenario("PureText24", pure_text_cfg, /*is_mixed=*/false);
    run_scenario("MixedVisionText24", mixed_cfg, /*is_mixed=*/true);

    // Clean teardown of global test state & GPU allocations.
    for (int b = 0; b < kSlots24; ++b) {
        mrope_decoupled_unregister_pooled_agx(ind_pool[b]);
    }
    mrope_decoupled_reset_for_tests_agx();
    mrope_table_set(nullptr);
    set_env_portable("STRATA_MROPE_DECOUPLED_PREFILL", "0");
    set_env_portable("STRATA_QSA_INDEXER_TC_ZEROSHADOW", "0");
    reset_env_for_tests();

    for (int b = 0; b < kSlots24; ++b) {
        cudaFree(ind_tail[b]); cudaFree(ind_dead[b]); cudaFree(ind_pool[b]); cudaFree(ind_bpos[b]);
        cudaFree(ref_tail[b]); cudaFree(ref_dead[b]); cudaFree(ref_pool[b]); cudaFree(ref_bpos[b]);
        cudaFree(d_mrope_slot[b]);
    }
    cudaFree(d_tbl);
    cudaFree(d_desc);
    cudaFreeHost(h_commit);
    cudaFree(d_tail_snap);
    cudaFree(d_pos);
    cudaFree(d_gamma);
    cudaFree(d_raw);
    cudaStreamDestroy(st);

    std::printf("[PASS] Test 6: 24-slot (b=0..23) M-RoPE decoupled indirect QSA (PureText + MixedVisionText, "
                "ZS-INT8 + FP32 commit_mega, append+commit) 0-ULP + zero cross-slot leakage\n");
}

}  // namespace

int main() {
    test_host_contracts();
    test_gpu_dual_canary_0ulp();
    test_gpu_mrope_decoupled_indirect_multislot_24();
    std::printf("ALL agx_indirect_knapsack_gpu_test CHECKS PASSED (0-ULP + dual canaries clean)\n");
    return 0;
}
