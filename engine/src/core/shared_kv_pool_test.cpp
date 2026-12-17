// src/core/shared_kv_pool_test.cpp - Pure-CPU unit tests for SharedKvPageCore, CoW, Tier-0 epochs, and eviction.
#include "strata/core/shared_kv_plan.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/shared_kv_pool.hpp"
#endif

#include <cstdio>

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::core;

int main() {
    std::string err;

    // 1. Basic allocation, fresh_pages tracking, and release
    {
        SharedKvPageCore core;
        core.init(16, 4);
        std::vector<int32_t> pt(20, -1);
        int64_t active = 0;

        auto r1 = core.prepare_write(pt.data(), 20, active, 0, 10, err);
        REQUIRE(r1.ok);
        REQUIRE(active == 3);
        REQUIRE(core.used_pages == 3);
        REQUIRE(r1.fresh_pages.size() == 3);
        REQUIRE(r1.cow_copies.empty());
        REQUIRE(pt[0] == 0 && pt[1] == 1 && pt[2] == 2);

        // Coalesce fresh runs
        std::vector<SharedKvPhysRun> runs;
        shared_kv_coalesce_phys_runs(r1.fresh_pages, runs);
        REQUIRE(runs.size() == 1 && runs[0].phys_start == 0 && runs[0].count == 3);

        // Atomic OOM: ask for 14 pages when only 13 free -> must NOT mutate pt or refcounts
        auto r_oom = core.prepare_write(pt.data(), 20, active, 12, 56, err);
        REQUIRE(!r_oom.ok);
        REQUIRE(shared_kv_is_pool_oom_error(err));
        REQUIRE(core.used_pages == 3);
        REQUIRE(active == 3);
        REQUIRE(pt[3] == -1);
    }

    // 2. Prefix CoW sharing + non-4-aligned partial-head CoW split + original page integrity
    {
        SharedKvPageCore core;
        core.init(32, 4);
        std::vector<int32_t> pt0(16, -1), pt1(16, -1);
        int64_t act0 = 0, act1 = 0;

        auto r0 = core.prepare_write(pt0.data(), 16, act0, 0, 10, err);  // pages 0, 1, 2 (tokens 0..9)
        REQUIRE(r0.ok);
        int64_t n_shared = 0;
        REQUIRE(core.share_prefix(pt0.data(), 16, pt1.data(), 16, act1, 10, n_shared, err));
        REQUIRE(n_shared == 3 && act1 == 3);
        REQUIRE(core.refcount[(size_t) pt0[2]] == 2u);
        const int32_t shared_p2 = pt0[2];

        // Slot 1 writes 1 token at pos0=10 (non-4-aligned T*+2 inside page 2): MUST CoW-copy page 2
        // and request zeroing tail cell [3] past pos0 + n_tokens = 11!
        auto rcow = core.prepare_write(pt1.data(), 16, act1, 10, 1, err);
        REQUIRE(rcow.ok);
        REQUIRE(rcow.cow_copies.size() == 1);
        REQUIRE(rcow.cow_copies[0].src == shared_p2);
        REQUIRE(rcow.cow_copies[0].dst == pt1[2]);
        REQUIRE(rcow.cow_copies[0].zero_tail_from == 3);
        REQUIRE(pt1[2] != shared_p2);
        REQUIRE(pt0[2] == shared_p2);
        REQUIRE(core.refcount[(size_t) shared_p2] == 1u);
        REQUIRE(core.refcount[(size_t) pt1[2]] == 1u);

        // Release both -> 0 leaked pages
        core.release_from(pt0.data(), act0, 0);
        core.release_from(pt1.data(), act1, 0);
        REQUIRE(core.used_pages == 0);
        REQUIRE(core.free_pages() == 32);
    }

    // 3. Tier-0 H_k page_gen epoch validation: valid attach, rewind invalidation, free invalidation
    {
        SharedKvPageCore core;
        core.init(32, 4);
        std::vector<int32_t> pt0(16, -1), pt1(16, -1), pt2(16, -1);
        int64_t act0 = 0, act1 = 0, act2 = 0;

        REQUIRE(core.prepare_write(pt0.data(), 16, act0, 0, 16, err).ok);
        std::vector<int32_t> snap_phys;
        std::vector<uint64_t> snap_gen;
        REQUIRE(core.snapshot_pages(pt0.data(), 16, 16, snap_phys, snap_gen, err));
        REQUIRE(snap_phys.size() == 4);

        // Slot 1 attaches while Slot 0 holds pages -> HIT (refcount becomes 2)
        int64_t attached = 0;
        REQUIRE(core.attach_snapshot_pages(snap_phys, snap_gen, pt1.data(), 16, act1, attached, err));
        REQUIRE(attached == 4 && act1 == 4);
        for (int i = 0; i < 4; ++i) REQUIRE(core.refcount[(size_t) snap_phys[(size_t) i]] == 2u);

        // Release Slot 1, then Slot 0 rewinds and overwrites pos=4 in place (refcount==1):
        // page_gen MUST bump so Slot 2 cannot attach mutated pages!
        core.release_from(pt1.data(), act1, 0);
        REQUIRE(core.prepare_write(pt0.data(), 16, act0, 4, 4, err).ok);
        REQUIRE(!core.attach_snapshot_pages(snap_phys, snap_gen, pt2.data(), 16, act2, attached, err));
        REQUIRE(core.tier0_attach_misses == 1);

        // Fresh snapshot after overwrite, then free Slot 0 -> attach must miss cleanly!
        REQUIRE(core.snapshot_pages(pt0.data(), 16, 16, snap_phys, snap_gen, err));
        core.release_from(pt0.data(), act0, 0);
        REQUIRE(!core.attach_snapshot_pages(snap_phys, snap_gen, pt2.data(), 16, act2, attached, err));
        REQUIRE(core.used_pages == 0);
    }

    // 4. Eviction order, active victim, and proposal trimming
    {
        std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, false, true,  false, 10, 8, 0, 8},
            {1, false, false, false, 20, 4, 0, 4},
            {2, false, true,  false,  5, 8, 0, 8},
            {3, true,  true,  false,  1, 8, 2, 4},
        };
        auto order = shared_kv_pick_evict_order(cands, -1);
        REQUIRE(order.size() == 3);
        REQUIRE(order[0] == 1);  // uncached first
        REQUIRE(order[1] == 2);  // oldest cached LRU
        REQUIRE(order[2] == 0);

        int rows[5] = {0, 0, 0, 1, 2};
        int64_t pos[5] = {10, 11, 12, 20, 30};
        int trimmed_slot = -1;
        int64_t trimmed_keep = -1;
        shared_kv_trim_proposals(rows, pos, 5, [&](int b, int64_t keep) {
            trimmed_slot = b;
            trimmed_keep = keep;
        });
        REQUIRE(trimmed_slot == 0 && trimmed_keep == 11);
    }

#ifdef STRATA_Q4_OPT
    // 5. SharedKvTier0Index strict total-byte cap (default 1024 MiB), LRU eviction, and evict_to_budget()
    {
        SharedKvTier0Index def_idx;
        REQUIRE(def_idx.max_bytes() == (uint64_t(1024) << 20));
        REQUIRE(def_idx.total_bytes() == 0);

        auto make_tier0_entry = [](uint64_t key, int64_t toks, uint64_t tick, size_t gdn_bytes) {
            SharedKvTier0Entry ent;
            ent.merkle_key64 = key;
            ent.prefix_tokens = toks;
            ent.last_tick = tick;
            SharedKvTier0StageAnchor anc;
            anc.device = 0;
            anc.prefix_tokens = toks;
            anc.gdn_state.assign(gdn_bytes, 0x5A);
            ent.stages.push_back(std::move(anc));
            return ent;
        };

        // Strict 10 MiB byte cap with 4 MiB entries -> holds at most 2 entries (8 MiB <= 10 MiB).
        const uint64_t cap_10m = uint64_t(10) << 20;
        const size_t entry_4m = size_t(4) << 20;
        SharedKvTier0Index idx(64, cap_10m);
        idx.put(make_tier0_entry(101, 16384, 1, entry_4m));
        idx.put(make_tier0_entry(102, 32768, 2, entry_4m));
        REQUIRE(idx.size() == 2);
        REQUIRE(idx.total_bytes() == 2ULL * entry_4m);
        REQUIRE(idx.total_bytes() <= cap_10m);

        // Touch key 101 so key 102 becomes oldest LRU, then insert 103 -> MUST evict 102, keep 101 & 103!
        SharedKvTier0Entry got;
        REQUIRE(idx.find_copy(101, 5, got) && got.prefix_tokens == 16384);
        idx.put(make_tier0_entry(103, 49152, 6, entry_4m));
        REQUIRE(idx.size() == 2);
        REQUIRE(idx.total_bytes() <= cap_10m);
        REQUIRE(idx.contains(101) && idx.contains(103) && !idx.contains(102));

        // Oversized entry (> cap_10m) MUST be refused without blowing budget or corrupting existing entries.
        idx.put(make_tier0_entry(104, 65536, 7, size_t(12) << 20));
        REQUIRE(!idx.contains(104));
        REQUIRE(idx.size() == 2 && idx.total_bytes() == 2ULL * entry_4m);

        // evict_to_budget(4 MiB) evicts oldest (101, tick=5) and leaves 103 (4 MiB <= 4 MiB).
        const uint64_t freed1 = idx.evict_to_budget(entry_4m);
        REQUIRE(freed1 == entry_4m);
        REQUIRE(idx.size() == 1 && idx.total_bytes() == entry_4m);
        REQUIRE(!idx.contains(101) && idx.contains(103));

        // evict_to_budget(0) frees all remaining entries (simulating conv_floor_evict pressure recovery).
        const uint64_t freed2 = idx.evict_to_budget(0);
        REQUIRE(freed2 == entry_4m);
        REQUIRE(idx.size() == 0 && idx.total_bytes() == 0);
    }
#endif

    std::printf("shared_kv_pool_test: ALL PASS\n");
    return 0;
}
