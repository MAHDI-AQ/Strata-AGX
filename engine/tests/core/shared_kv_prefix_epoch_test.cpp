// Unit test for Breakthrough #7b: SharedKvPool prefix_epoch vs tail pt_epoch split
// (STRATA_SHARED_KV_PREFIX_EPOCH=1, default 0).
//
// Proves:
//   1. Default STRATA_SHARED_KV_PREFIX_EPOCH=0 preserves legacy pt_epoch behavior.
//   2. Under STRATA_SHARED_KV_PREFIX_EPOCH=1:
//      - 0 unnecessary prefix_len_cache invalidations across 100 tail-token appends across 4 slots
//        (25 new 4-token tail pages per slot -> pt_epoch advances >= 25x, prefix_epoch stays flat,
//        prefix_len_cache_misses == 1, prefix_len_cache_hits == 100).
//      - 0 unnecessary invalidations on tail-only MTP proposal trims (release_from strictly above
//        cow_safe_prefix_pages releasing only exclusive refcount==1 tail pages).
//      - Immediate invalidation + accurate recomputation on:
//        * prefix mutation / CoW split inside [0, cow_safe_prefix_pages)
//        * prefix truncation / shared-page eviction via shared_kv_release_from
//        * full slot eviction via shared_kv_release_from(0)
//        * shared_kv_share_prefix / shared_kv_clone_prefix
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/batch_meta.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#ifndef STRATA_Q4_OPT
int main() {
    std::printf("SKIP: shared_kv_prefix_epoch_test (STRATA_Q4_OPT not defined)\n");
    return 77;
}
#else

namespace {

#define REQUIRE(cond, msg)                                                                            \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);                        \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

#define CK(call)                                                                                      \
    do {                                                                                              \
        cudaError_t _e = (call);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                                     \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

void set_env_flag(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

strata::core::ModelGeometry make_small_geometry() {
    strata::core::ModelGeometry g{};
    g.n_embd = 256;
    g.n_layers = 4;
    g.qsa_interval = 2;
    g.n_head = 4;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    return g;
}

}  // namespace

int main() {
    using namespace strata::core;
    using namespace strata::kernels;

    // Default MUST be 0 when unset.
    set_env_flag("STRATA_SHARED_KV_PREFIX_EPOCH", nullptr);
    REQUIRE(!shared_kv_prefix_epoch_enabled(), "STRATA_SHARED_KV_PREFIX_EPOCH must default to 0");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: shared_kv_prefix_epoch_test (no CUDA device)\n");
        return 77;
    }
    CK(cudaSetDevice(0));

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    const ModelGeometry g = make_small_geometry();
    constexpr int64_t kPoolCells = 8192;  // 2048 physical 4-token pages (~5 MiB VRAM)
    constexpr int64_t kMaxPages = 1024;
    constexpr int64_t kPrefixPages = 256;
    constexpr int64_t kPrefixTokens = kPrefixPages * 4;  // 1024 tokens
    constexpr int kSlots = 4;

    std::string err;
    auto arena = shared_kv_create_arena(g, /*n_qsa_layers=*/1, /*qsa_ord0=*/0, kPoolCells,
                                        kKvQ4, /*kv_rot=*/false, /*idx_pooled_fp16=*/true, /*device=*/0, err);
    REQUIRE(arena != nullptr, ("shared_kv_create_arena failed: " + err).c_str());

    std::vector<int32_t*> dev_pts(kSlots, nullptr);
    std::vector<SessionState> sessions(kSlots);
    std::vector<SessionState*> slot_ptrs(kSlots, nullptr);
    for (int i = 0; i < kSlots; ++i) {
        CK(cudaMalloc((void**) &dev_pts[(size_t) i], (size_t) kMaxPages * sizeof(int32_t)));
        sessions[(size_t) i].shared_kv = shared_kv_create_binding(arena, dev_pts[(size_t) i], kMaxPages, err);
        REQUIRE(sessions[(size_t) i].shared_kv != nullptr, ("shared_kv_create_binding failed: " + err).c_str());
        slot_ptrs[(size_t) i] = &sessions[(size_t) i];
    }

    // Seed slot 0 with 1024-token (256-page) prefix, then CoW-share to slots 1, 2, 3.
    REQUIRE(shared_kv_prepare_write(*sessions[0].shared_kv, 0, kPrefixTokens, cs, err), err.c_str());
    for (int i = 1; i < kSlots; ++i) {
        REQUIRE(shared_kv_share_prefix(*sessions[0].shared_kv, *sessions[(size_t) i].shared_kv, kPrefixTokens, cs, err),
                err.c_str());
    }
    CK(cudaStreamSynchronize(cs));

    auto run_dedup = [&](const int64_t* row_pos, int n_active, BatchStepMeta& m) {
        m = {};
        m.n_runs = n_active;
        for (int i = 0; i < n_active; ++i) {
            m.run_slot[i] = i;
            m.run_first[i] = i;
            m.run_ntok[i] = 1;
        }
        shared_kv_fill_prefix_dedup_meta(slot_ptrs, row_pos, m, /*min_blocks=*/64);
    };

    // -------------------------------------------------------------------------
    // 1. STRATA_SHARED_KV_PREFIX_EPOCH=1: 0 unnecessary invalidations across 100 tail-token appends
    // -------------------------------------------------------------------------
    set_env_flag("STRATA_SHARED_KV_PREFIX_EPOCH", "1");
    REQUIRE(shared_kv_prefix_epoch_enabled(), "STRATA_SHARED_KV_PREFIX_EPOCH=1 failed to enable");

    arena->prefix_len_cache_hits = 0;
    arena->prefix_len_cache_misses = 0;

    int64_t pos[kSlots] = {kPrefixTokens, kPrefixTokens, kPrefixTokens, kPrefixTokens};
    uint64_t init_prefix_epoch[kSlots] = {};
    uint64_t init_pt_epoch[kSlots] = {};
    for (int i = 0; i < kSlots; ++i) {
        init_prefix_epoch[i] = sessions[(size_t) i].shared_kv->prefix_epoch;
        init_pt_epoch[i] = sessions[(size_t) i].shared_kv->pt_epoch;
    }

    BatchStepMeta meta{};
    run_dedup(pos, kSlots, meta);
    REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_shared_blocks[0] == kPrefixPages,
            "initial shared prefix must be 256 pages");
    REQUIRE(arena->prefix_len_cache_misses == 1 && arena->prefix_len_cache_hits == 0,
            "initial lookup should be 1 cold miss");

    // Append 100 tail tokens on every slot (25 new 4-token tail pages per slot = 100 tail pages!).
    for (int step = 0; step < 100; ++step) {
        for (int i = 0; i < kSlots; ++i) {
            REQUIRE(shared_kv_prepare_write(*sessions[(size_t) i].shared_kv, pos[i], 1, cs, err), err.c_str());
            ++pos[i];
        }
        run_dedup(pos, kSlots, meta);
        REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_shared_blocks[0] == kPrefixPages,
                "shared prefix must remain 256 pages during tail decode");
    }
    CK(cudaStreamSynchronize(cs));

    REQUIRE(arena->prefix_len_cache_misses == 1,
            "expected 0 unnecessary prefix_len_cache invalidations across 100 tail-token appends");
    REQUIRE(arena->prefix_len_cache_hits == 100,
            "expected 100/100 prefix_len_cache hits across 100 tail-token appends");
    for (int i = 0; i < kSlots; ++i) {
        REQUIRE(sessions[(size_t) i].shared_kv->pt_epoch >= init_pt_epoch[i] + 25,
                "tail pt_epoch must advance on every new 4-token tail page");
        REQUIRE(sessions[(size_t) i].shared_kv->prefix_epoch == init_prefix_epoch[i],
                "prefix_epoch must stay unchanged across exclusive tail-token appends");
    }

    // -------------------------------------------------------------------------
    // 2. Tail-only MTP proposal trim (strictly above cow_safe_prefix_pages, exclusive tail pages)
    //    must also cause 0 unnecessary cache invalidations!
    // -------------------------------------------------------------------------
    shared_kv_release_from(*sessions[0].shared_kv, kPrefixPages + 10, cs);
    pos[0] = (kPrefixPages + 10) * 4;
    run_dedup(pos, kSlots, meta);
    REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_shared_blocks[0] == kPrefixPages,
            "tail-only trim must keep 256 shared prefix pages");
    REQUIRE(arena->prefix_len_cache_misses == 1 && arena->prefix_len_cache_hits == 101,
            "tail-only trim must not invalidate prefix_len_cache");
    REQUIRE(sessions[0].shared_kv->prefix_epoch == init_prefix_epoch[0],
            "tail-only trim must not bump prefix_epoch");

    // -------------------------------------------------------------------------
    // 3. Immediate invalidation on prefix mutation / CoW split inside [0, cow_safe_prefix_pages)
    // -------------------------------------------------------------------------
    const uint64_t pe1_before = sessions[1].shared_kv->prefix_epoch;
    const uint64_t a_epoch_before = arena->prefix_cache_epoch;
    // Rewrite page 128 (token 512) inside slot 1's shared prefix -> triggers CoW split & clamp!
    REQUIRE(shared_kv_prepare_write(*sessions[1].shared_kv, 128 * 4, 1, cs, err), err.c_str());
    REQUIRE(sessions[1].shared_kv->prefix_epoch == pe1_before + 1,
            "prefix mutation/CoW must immediately bump binding prefix_epoch");
    REQUIRE(arena->prefix_cache_epoch == a_epoch_before + 1,
            "prefix mutation/CoW must immediately bump arena prefix_cache_epoch");
    run_dedup(pos, kSlots, meta);
    REQUIRE(arena->prefix_len_cache_misses == 2,
            "prefix mutation must immediately invalidate prefix_len_cache");
    REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_shared_blocks[0] == 128,
            "recomputed shared prefix after slot 1 page-128 mutation must be 128 pages");

    // -------------------------------------------------------------------------
    // 4. Immediate invalidation on prefix truncation / shared-page eviction
    // -------------------------------------------------------------------------
    const uint64_t pe2_before = sessions[2].shared_kv->prefix_epoch;
    const uint64_t a_epoch_before2 = arena->prefix_cache_epoch;
    shared_kv_release_from(*sessions[2].shared_kv, 64, cs);
    pos[2] = 64 * 4;
    REQUIRE(sessions[2].shared_kv->prefix_epoch == pe2_before + 1,
            "prefix truncation/eviction must immediately bump binding prefix_epoch");
    REQUIRE(arena->prefix_cache_epoch == a_epoch_before2 + 1,
            "prefix truncation/eviction must immediately bump arena prefix_cache_epoch");
    run_dedup(pos, kSlots, meta);
    REQUIRE(arena->prefix_len_cache_misses == 3,
            "prefix truncation must immediately invalidate prefix_len_cache");
    REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_shared_blocks[0] == 64,
            "recomputed shared prefix after slot 2 truncate(64) must be 64 pages");

    // -------------------------------------------------------------------------
    // 5. Immediate invalidation on full eviction & clone_prefix
    // -------------------------------------------------------------------------
    const uint64_t pe3_before = sessions[3].shared_kv->prefix_epoch;
    shared_kv_release_from(*sessions[3].shared_kv, 0, cs);
    pos[3] = 0;
    REQUIRE(sessions[3].shared_kv->prefix_epoch == pe3_before + 1,
            "full slot eviction must immediately bump prefix_epoch");
    run_dedup(pos, kSlots, meta);
    REQUIRE(arena->prefix_len_cache_misses == 4,
            "full slot eviction must immediately invalidate prefix_len_cache");
    REQUIRE(meta.n_prefix_groups == 1 && meta.pgrp_n_rows[0] == 3,
            "evicted slot 3 must leave prefix group cleanly");

    // Re-share to slot 3 then clone_prefix -> both must bump prefix_epoch immediately.
    const uint64_t pe3_pre_share = sessions[3].shared_kv->prefix_epoch;
    REQUIRE(shared_kv_share_prefix(*sessions[0].shared_kv, *sessions[3].shared_kv, kPrefixTokens, cs, err), err.c_str());
    REQUIRE(sessions[3].shared_kv->prefix_epoch == pe3_pre_share + 1, "share_prefix must bump prefix_epoch");
    const uint64_t pe3_pre_clone = sessions[3].shared_kv->prefix_epoch;
    REQUIRE(shared_kv_clone_prefix(*sessions[0].shared_kv, *sessions[3].shared_kv, kPrefixTokens, cs, err), err.c_str());
    REQUIRE(sessions[3].shared_kv->prefix_epoch == pe3_pre_clone + 1, "clone_prefix must bump prefix_epoch");

    // -------------------------------------------------------------------------
    // 6. Verify default=0 preserves legacy pt_epoch invalidation behavior
    // -------------------------------------------------------------------------
    set_env_flag("STRATA_SHARED_KV_PREFIX_EPOCH", "0");
    REQUIRE(!shared_kv_prefix_epoch_enabled(), "STRATA_SHARED_KV_PREFIX_EPOCH=0 must disable split");
    REQUIRE(shared_kv_share_prefix(*sessions[0].shared_kv, *sessions[1].shared_kv, kPrefixTokens, cs, err), err.c_str());
    pos[0] = kPrefixTokens + 40;
    pos[1] = kPrefixTokens;
    const uint64_t miss_before_legacy = arena->prefix_len_cache_misses;
    run_dedup(pos, 2, meta);
    REQUIRE(arena->prefix_len_cache_misses == miss_before_legacy + 1, "legacy cold miss");
    // Append 8 tokens on slot 1 (2 new tail pages) -> legacy pt_epoch MUST miss on each new page!
    for (int step = 0; step < 8; ++step) {
        REQUIRE(shared_kv_prepare_write(*sessions[1].shared_kv, pos[1], 1, cs, err), err.c_str());
        ++pos[1];
        run_dedup(pos, 2, meta);
    }
    REQUIRE(arena->prefix_len_cache_misses >= miss_before_legacy + 3,
            "default=0 legacy pt_epoch path should miss on tail page allocations");

    CK(cudaStreamSynchronize(cs));
    for (int i = 0; i < kSlots; ++i) sessions[(size_t) i].shared_kv.reset();
    for (int i = 0; i < kSlots; ++i) CK(cudaFree(dev_pts[(size_t) i]));
    CK(cudaStreamDestroy(cs));

    std::printf("PASS: shared_kv_prefix_epoch_test (0 invalidations / 100 tail tokens + immediate prefix mutation/eviction invalidation)\n");
    return 0;
}
#endif
