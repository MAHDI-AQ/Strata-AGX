// src/agx/tests/agx_radix_cow_kv_test.cpp - Offline CPU Verification Suite for Zero-Copy Shared-Prefix Radix-COW KV Pool.
//
// Strictly CPU-only (zero GPU device calls; runs cleanly under CUDA_VISIBLE_DEVICES="").
// Verifies:
//   Suite 1: 24-slot & 12-slot fanout sharing 32K prefix -> 1x physical pages (23x & 11x savings) + concurrent commit dedup.
//   Suite 2: Sub-page Copy-on-Write isolation on divergence & partial tail (< page_tokens copied) + refcount==1 detach safety.
//   Suite 3: LoRA-epoch, kv_format, kv_rot, and idx_pooled namespace isolation + active/cached epoch invalidation.
//   Suite 4: Leaf-first unreferenced LRU eviction ring under pool pressure, resurrection, and atomic OOM rollback.
//   Suite 5: Zero page leaks on abort/drop/truncate + 2,000-op 24-slot randomized chaos invariant audit.
//   Suite 6: GDN checkpoint boundary alignment cap (`max_align_tokens`).
//   Suite 7: Exact VRAM savings analytics for 24x32K and 12x32K deployments across FP16/INT8/K8V4/Q4_0 + idx_pooled + MTP.
//   Suite 8: Opt-in gate STRATA_KV_RADIX_COW (default=0 untouched vs =1 active) & SharedKvArenaExt runtime hooks.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/radix_cow_kv_pool.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

// Test-only CPU stubs for SharedKvArena/SharedKvBinding destructors so this standalone unit test
// links directly against radix_cow_kv_pool_agx.cpp + env.cpp without pulling in GPU kernel libraries.
namespace strata::core {
SharedKvArena::~SharedKvArena() = default;
SharedKvBinding::~SharedKvBinding() {
    delete[] host_page_table;
    host_page_table = nullptr;
}
}  // namespace strata::core

namespace {

using namespace strata::agx;
using namespace strata::core;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// Simulated physical paged KV memory matching `[page][kv_head][page_size][cell_words]` layout so we can
// verify bitwise-exact KV bytes and sub-page CoW copies (< page_tokens) with zero GPU dependency.
struct SimKvMemory {
    static constexpr int64_t kHeads = 2;
    static constexpr int64_t kPageSize = 4;
    static constexpr int64_t kWordsPerCell = 2;  // stores {token_id, pos ^ (head << 24) ^ salt}
    static constexpr uint32_t kPoison = 0xDEADBEEFu;

    int64_t total_pages = 0;
    std::vector<uint32_t> data;       // [total_pages * kHeads * kPageSize * kWordsPerCell]
    std::vector<uint32_t> idx_pooled; // [total_pages]

    void init(int64_t n_pages) {
        total_pages = n_pages;
        data.assign(static_cast<size_t>(n_pages * kHeads * kPageSize * kWordsPerCell), kPoison);
        idx_pooled.assign(static_cast<size_t>(n_pages), kPoison);
    }

    size_t cell_offset(int32_t phys, int64_t h, int64_t cell_in_page) const noexcept {
        return static_cast<size_t>(((static_cast<int64_t>(phys) * kHeads + h) * kPageSize + cell_in_page) * kWordsPerCell);
    }

    void poison_page(int32_t phys) {
        for (int64_t h = 0; h < kHeads; ++h) {
            for (int64_t c = 0; c < kPageSize; ++c) {
                const size_t off = cell_offset(phys, h, c);
                data[off + 0] = kPoison;
                data[off + 1] = kPoison;
            }
        }
        idx_pooled[static_cast<size_t>(phys)] = kPoison;
    }

    // Mirrors copy_physical_page_subslice_d2d: copies strictly [0 .. cc.copy_tokens - 1] per KV head.
    void apply_cow_copy(const RadixCowCopy& cc) {
        poison_page(cc.dst_phys);
        const int64_t keep = std::min<int64_t>(cc.copy_tokens, kPageSize);
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t dst_off = cell_offset(cc.dst_phys, h, 0);
            const size_t src_off = cell_offset(cc.src_phys, h, 0);
            if (keep > 0) {
                std::memcpy(&data[dst_off], &data[src_off],
                            static_cast<size_t>(keep * kWordsPerCell) * sizeof(uint32_t));
            }
        }
        if (cc.copy_idx_pooled) {
            idx_pooled[static_cast<size_t>(cc.dst_phys)] = idx_pooled[static_cast<size_t>(cc.src_phys)];
        }
    }

    void write_token(const int32_t* pt, int64_t pos, int32_t token_id, uint32_t salt = 0x13579BDFu) {
        const int32_t phys = pt[pos / kPageSize];
        const int64_t c = pos % kPageSize;
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t off = cell_offset(phys, h, c);
            data[off + 0] = static_cast<uint32_t>(token_id);
            data[off + 1] = static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(h) << 24) ^ salt;
        }
        if (pos == 0 || c == kPageSize - 1) {
            idx_pooled[static_cast<size_t>(phys)] = static_cast<uint32_t>(token_id) ^ static_cast<uint32_t>(pos / kPageSize);
        }
    }

    bool verify_token(const int32_t* pt, int64_t pos, int32_t expected_token, uint32_t salt = 0x13579BDFu) const {
        const int32_t phys = pt[pos / kPageSize];
        if (phys < 0 || phys >= total_pages) return false;
        const int64_t c = pos % kPageSize;
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t off = cell_offset(phys, h, c);
            if (data[off + 0] != static_cast<uint32_t>(expected_token)) return false;
            if (data[off + 1] != (static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(h) << 24) ^ salt)) return false;
        }
        return true;
    }

    bool cell_is_poison(int32_t phys, int64_t c) const {
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t off = cell_offset(phys, h, c);
            if (data[off + 0] != kPoison || data[off + 1] != kPoison) return false;
        }
        return true;
    }
};

bool verify_inv(const RadixCowKvPool& radix, const SharedKvPageCore& core, const char* where) {
    std::string why;
    const bool ok = radix.verify_invariants(core, &why);
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] invariant broken at %s: %s\n", where, why.c_str());
        ++g_failures;
    }
    return ok;
}

// =================================================================================================
// Suite 1: 24-Slot & 12-Slot 32K Prefix Fanout (23x / 11x Page Savings) + Concurrent Commit Dedup
// =================================================================================================
void test_suite_1_fanout_and_dedup() {
    constexpr int64_t kPrefixTokens = 32768;             // 32K shared [system + tools + repo]
    constexpr int64_t kPrefixPages = kPrefixTokens / 4;  // 8,192 pages
    constexpr int64_t kSuffixTokens = 512;               // 128 private pages per slot
    constexpr int64_t kSuffixPages = kSuffixTokens / 4;
    constexpr int64_t kMaxPages = kPrefixPages + kSuffixPages + 64;
    constexpr int kSlots24 = 24;
    // Pool holds 1x shared prefix + 24x private suffixes + small headroom (would OOM 14x over if duplicated!).
    constexpr int64_t kPoolPages = kPrefixPages + kSlots24 * kSuffixPages + 256;

    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);
    SimKvMemory kv;
    kv.init(kPoolPages);

    const RadixNamespace ns{1u, strata::kernels::kKvInt8, false, true};
    std::vector<int32_t> shared_prefix(static_cast<size_t>(kPrefixTokens));
    for (int64_t i = 0; i < kPrefixTokens; ++i) {
        shared_prefix[static_cast<size_t>(i)] = static_cast<int32_t>(1000 + (i * 37) % 100000);
    }

    std::vector<std::vector<int32_t>> pts(kSlots24, std::vector<int32_t>(static_cast<size_t>(kMaxPages), -1));
    std::vector<int64_t> active(kSlots24, 0);
    std::string err;

    // Slot 0 prefills and commits the 32K prefix.
    auto prep0 = radix.prepare_write(core, pts[0].data(), kMaxPages, active[0], 0, kPrefixTokens, err);
    check(prep0.ok && core.used_pages == kPrefixPages, "S1: slot 0 allocates 8,192 pages for 32K prefix");
    for (int64_t i = 0; i < kPrefixTokens; ++i) kv.write_token(pts[0].data(), i, shared_prefix[static_cast<size_t>(i)]);
    auto cm0 = radix.commit_prefix(core, pts[0].data(), kMaxPages, active[0], shared_prefix.data(), kPrefixTokens, ns);
    check(cm0.registered_pages == kPrefixPages && cm0.dedup_rebound_pages == 0,
          "S1: slot 0 commits all 8,192 prefix pages into radix registry");
    verify_inv(radix, core, "S1 after slot 0 commit");

    // Slots 1..23 attach the exact same 32K prefix with ZERO physical allocations and ZERO copies!
    for (int s = 1; s < kSlots24; ++s) {
        auto m = radix.attach_prefix(core, pts[s].data(), kMaxPages, active[s],
                                     shared_prefix.data(), kPrefixTokens, ns);
        check(m.matched_pages == kPrefixPages && m.matched_tokens == kPrefixTokens && m.resurrected_from_lru == 0,
              "S1: fresh slot matches full 32K (8,192 pages) zero-copy");
    }
    check(core.used_pages == kPrefixPages,
          "S1: 24 slots sharing 32K prefix occupy strictly 1x physical pages (8,192 vs 196,608 = 23x savings!)");

    bool all_aliased_ref24 = true;
    for (int64_t p = 0; p < kPrefixPages; ++p) {
        const int32_t canon = pts[0][static_cast<size_t>(p)];
        if (core.refcount[static_cast<size_t>(canon)] != static_cast<uint32_t>(kSlots24)) {
            all_aliased_ref24 = false;
            break;
        }
        for (int s = 1; s < kSlots24; ++s) {
            if (pts[s][static_cast<size_t>(p)] != canon) {
                all_aliased_ref24 = false;
                break;
            }
        }
    }
    check(all_aliased_ref24, "S1: all 24 slots alias identical physical page IDs with refcount == 24");

    // Every slot now appends its own unique 512-token task suffix starting at pos=32768.
    std::vector<std::vector<int32_t>> suffixes(kSlots24, std::vector<int32_t>(static_cast<size_t>(kSuffixTokens)));
    for (int s = 0; s < kSlots24; ++s) {
        for (int64_t i = 0; i < kSuffixTokens; ++i) {
            suffixes[s][static_cast<size_t>(i)] = 200000 + s * 4096 + static_cast<int32_t>(i);
        }
        auto pr = radix.prepare_write(core, pts[s].data(), kMaxPages, active[s], kPrefixTokens, kSuffixTokens, err);
        check(pr.ok && pr.cow_copies.empty(), "S1: aligned per-slot suffix write succeeds with 0 CoW copies");
        for (int64_t i = 0; i < kSuffixTokens; ++i) {
            kv.write_token(pts[s].data(), kPrefixTokens + i, suffixes[s][static_cast<size_t>(i)]);
        }
    }
    check(core.used_pages == kPrefixPages + kSlots24 * kSuffixPages,
          "S1: total physical pages == 1x shared 32K (8,192) + 24x private 512-tok suffixes (3,072) = 11,264");

    // Verify bitwise-exact KV readback across sampled prefix + full suffix positions on all 24 slots.
    bool kv_ok = true;
    for (int s = 0; s < kSlots24 && kv_ok; ++s) {
        for (int64_t i = 0; i < kPrefixTokens; i += 257) {
            kv_ok = kv_ok && kv.verify_token(pts[s].data(), i, shared_prefix[static_cast<size_t>(i)]);
        }
        for (int64_t i = 0; i < kSuffixTokens; ++i) {
            kv_ok = kv_ok && kv.verify_token(pts[s].data(), kPrefixTokens + i, suffixes[s][static_cast<size_t>(i)]);
        }
    }
    check(kv_ok, "S1: bitwise-exact KV readback across all 24 concurrent slots (shared prefix + private suffixes)");
    verify_inv(radix, core, "S1 after 24-slot suffixes");

    // Release slots 12..23 -> verify 12-slot regime stays at refcount == 12 on all 8,192 prefix pages!
    for (int s = 12; s < kSlots24; ++s) {
        radix.release_from(core, pts[s].data(), active[s], 0);
    }
    check(core.used_pages == kPrefixPages + 12 * kSuffixPages,
          "S1: 12-slot regime holds 1x shared 32K + 12x private suffixes (11x prefix savings)");
    check(core.refcount[static_cast<size_t>(pts[0][0])] == 12u &&
          core.refcount[static_cast<size_t>(pts[0][kPrefixPages - 1])] == 12u,
          "S1: 12 remaining slots hold refcount == 12 on shared prefix");

    // Release all remaining slots -> shared prefix enters LRU ring; private uncommitted suffixes freed!
    for (int s = 0; s < 12; ++s) {
        radix.release_from(core, pts[s].data(), active[s], 0);
    }
    check(radix.cached_unreferenced_pages() == kPrefixPages &&
          core.used_pages == kPrefixPages &&
          radix.reclaimable_free_pages(core) == kPoolPages,
          "S1: releasing all 24 slots frees all private suffixes and retains 8,192 prefix pages in LRU ring");
    verify_inv(radix, core, "S1 after releasing all 24 slots");

    // Concurrent cold-prefill / snapshot-restore deduplication via commit_prefix:
    // Clear LRU first, then allocate two disjoint 4K prefixes independently and coalesce on commit.
    check(radix.clear_all_unreferenced(core) == kPrefixPages && core.used_pages == 0,
          "S1: clear_all_unreferenced reclaims 100% of pages");
    constexpr int64_t kDedupToks = 4096;
    constexpr int64_t kDedupPages = kDedupToks / 4;
    auto pa = radix.prepare_write(core, pts[0].data(), kMaxPages, active[0], 0, kDedupToks, err);
    auto pb = radix.prepare_write(core, pts[1].data(), kMaxPages, active[1], 0, kDedupToks, err);
    check(pa.ok && pb.ok && core.used_pages == 2 * kDedupPages, "S1: concurrent cold prefills allocate 2x pages");
    for (int64_t i = 0; i < kDedupToks; ++i) {
        kv.write_token(pts[0].data(), i, shared_prefix[static_cast<size_t>(i)]);
        kv.write_token(pts[1].data(), i, shared_prefix[static_cast<size_t>(i)]);
    }
    auto ca = radix.commit_prefix(core, pts[0].data(), kMaxPages, active[0], shared_prefix.data(), kDedupToks, ns);
    auto cb = radix.commit_prefix(core, pts[1].data(), kMaxPages, active[1], shared_prefix.data(), kDedupToks, ns);
    check(ca.registered_pages == kDedupPages &&
          cb.dedup_rebound_pages == kDedupPages &&
          cb.freed_duplicate_pages == kDedupPages &&
          core.used_pages == kDedupPages &&
          cb.dirty_lo == 0 && cb.dirty_hi == kDedupPages - 1,
          "S1: commit_prefix coalesces duplicate cold-prefill pages to 1x and frees all 1,024 duplicates");
    radix.release_from(core, pts[0].data(), active[0], 0);
    radix.release_from(core, pts[1].data(), active[1], 0);
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "S1: 0 leaked pages at end of suite");
    verify_inv(radix, core, "S1 end");
    std::printf("[Suite 1: 24-Slot/12-Slot 32K Fanout (23x/11x Savings) + Commit Dedup] -> PASS\n");
}

// =================================================================================================
// Suite 2: Sub-Page Copy-on-Write Isolation (< page_tokens) + Refcount==1 Stale Detach Safety
// =================================================================================================
void test_suite_2_cow_isolation_and_subpage_slice() {
    constexpr int64_t kPoolPages = 64;
    constexpr int64_t kMaxPages = 32;
    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);
    SimKvMemory kv;
    kv.init(kPoolPages);

    const RadixNamespace ns{7u, strata::kernels::kKvInt8, false, true};
    std::vector<int32_t> pt0(kMaxPages, -1), pt1(kMaxPages, -1), pt2(kMaxPages, -1);
    int64_t act0 = 0, act1 = 0, act2 = 0;
    std::string err;

    // Slot 0 writes 34 tokens (8 full pages [0..7] + partial tail page 8 with 2 tokens [32, 33]).
    std::vector<int32_t> toks0(34);
    for (int i = 0; i < 34; ++i) toks0[static_cast<size_t>(i)] = 500 + i;
    auto p0 = radix.prepare_write(core, pt0.data(), kMaxPages, act0, 0, 34, err);
    check(p0.ok && act0 == 9 && core.used_pages == 9, "S2: slot 0 allocates 9 pages for 34 tokens");
    for (int i = 0; i < 34; ++i) kv.write_token(pt0.data(), i, toks0[static_cast<size_t>(i)]);
    auto c0 = radix.commit_prefix(core, pt0.data(), kMaxPages, act0, toks0.data(), 34, ns);
    check(c0.registered_pages == 8 && !radix.is_indexed(pt0[8]),
          "S2: commit_prefix indexes 8 full pages [0..7] and leaves partial tail page 8 unindexed");

    // Slot 1 shares all 34 tokens via share_prefix (pages 0..8 refcount==2); Slot 2 attaches 32 via radix.
    int64_t sh_pages = 0;
    check(radix.share_prefix(core, pt0.data(), kMaxPages, pt1.data(), kMaxPages, act1, 34, sh_pages, err) &&
          sh_pages == 9 && core.refcount[static_cast<size_t>(pt0[8])] == 2u,
          "S2: slot 1 shares all 9 pages (including partial tail page 8, refcount==2)");
    auto m2 = radix.attach_prefix(core, pt2.data(), kMaxPages, act2, toks0.data(), 34, ns);
    check(m2.matched_pages == 8 && core.refcount[static_cast<size_t>(pt0[3])] == 3u,
          "S2: slot 2 attaches 8 full pages (refcount==3 on pages 0..7)");

    // (a) Partial-tail divergence on Slot 1 at pos0=34 (34 % 4 == 2 < 4, logical page p=8 > 0):
    //     Must copy ONLY 2 prefix cells (< page_tokens=4) per KV head AND preserve idx_pooled for p > 0!
    const int32_t shared_tail_phys = pt0[8];
    kv.idx_pooled[static_cast<size_t>(shared_tail_phys)] = 0xCAFEBABEu;
    auto d1 = radix.prepare_write(core, pt1.data(), kMaxPages, act1, 34, 2, err);
    check(d1.ok && d1.cow_copies.size() == 1 &&
          d1.cow_copies[0].src_phys == shared_tail_phys &&
          d1.cow_copies[0].dst_phys == pt1[8] &&
          d1.cow_copies[0].dst_phys != shared_tail_phys &&
          d1.cow_copies[0].copy_tokens == 2 &&
          d1.cow_copies[0].copy_idx_pooled,
          "S2: partial-tail diverge at pos=34 (p=8 > 0) emits sub-page CoW with copy_tokens==2 AND copy_idx_pooled==true");
    kv.apply_cow_copy(d1.cow_copies[0]);
    check(kv.idx_pooled[static_cast<size_t>(pt1[8])] == 0xCAFEBABEu,
          "S2: sub-page CoW preserves idx_pooled bitwise on p > 0 split");
    check(kv.cell_is_poison(pt1[8], 2) && kv.cell_is_poison(pt1[8], 3),
          "S2: sub-page CoW strictly skips copying cells [2, 3] past divergence point");
    kv.write_token(pt1.data(), 34, 9034);
    kv.write_token(pt1.data(), 35, 9035);
    // Slot 0 keeps writing its OWN divergent tokens at 34, 35 on its now-exclusive page 8!
    auto d0 = radix.prepare_write(core, pt0.data(), kMaxPages, act0, 34, 2, err);
    check(d0.ok && d0.cow_copies.empty() && pt0[8] == shared_tail_phys,
          "S2: slot 0 now owns page 8 exclusively (refcount==1, 0 allocs, 0 copies)");
    kv.write_token(pt0.data(), 34, 8034);
    kv.write_token(pt0.data(), 35, 8035);
    check(kv.verify_token(pt0.data(), 32, 532) && kv.verify_token(pt0.data(), 33, 533) &&
          kv.verify_token(pt0.data(), 34, 8034) && kv.verify_token(pt0.data(), 35, 8035) &&
          kv.verify_token(pt1.data(), 32, 532) && kv.verify_token(pt1.data(), 33, 533) &&
          kv.verify_token(pt1.data(), 34, 9034) && kv.verify_token(pt1.data(), 35, 9035),
          "S2: slot 0 and slot 1 are bitwise isolated on page 8 while preserving shared cells [32, 33]");

    // (b) Mid-prefix rewind divergence on Slot 2 at pos0=13 (13 % 4 == 1), writing 7 tokens [13..19] (pages 3 & 4):
    //     Page 3 -> sub-page CoW (copy_tokens==1); Page 4 -> aligned causal overwrite (0 bytes copied!).
    const int32_t old_p3 = pt2[3], old_p4 = pt2[4];
    auto d2 = radix.prepare_write(core, pt2.data(), kMaxPages, act2, 13, 7, err);
    check(d2.ok && d2.cow_copies.size() == 1 &&
          d2.cow_copies[0].logical_page == 3 &&
          d2.cow_copies[0].copy_tokens == 1 &&
          pt2[3] != old_p3 && pt2[4] != old_p4 &&
          core.refcount[static_cast<size_t>(old_p3)] == 2u &&
          core.refcount[static_cast<size_t>(old_p4)] == 2u,
          "S2: rewind at pos=13 triggers 1-token CoW on page 3 and 0-copy split on page 4");
    kv.apply_cow_copy(d2.cow_copies[0]);
    for (int i = 13; i < 20; ++i) kv.write_token(pt2.data(), i, 7000 + i);
    bool iso_ok = kv.verify_token(pt2.data(), 12, 512);
    for (int i = 13; i < 20; ++i) iso_ok = iso_ok && kv.verify_token(pt2.data(), i, 7000 + i);
    for (int i = 0; i < 32; ++i) {
        iso_ok = iso_ok && kv.verify_token(pt0.data(), i, 500 + i) && kv.verify_token(pt1.data(), i, 500 + i);
    }
    check(iso_ok, "S2: slots 0 & 1 remain 100% bitwise intact after slot 2 diverges mid-prefix");

    // (c) Exclusive owner (refcount == 1) mutating a radix-indexed page in place MUST detach stale hash!
    radix.release_from(core, pt1.data(), act1, 0);
    radix.release_from(core, pt2.data(), act2, 0);
    check(core.refcount[static_cast<size_t>(pt0[0])] == 1u && radix.is_indexed(pt0[0]),
          "S2: slot 0 is sole live owner of radix-indexed page 0");
    const int32_t orig_p0 = pt0[0];
    auto ow0 = radix.prepare_write(core, pt0.data(), kMaxPages, act0, 0, 4, err);
    check(ow0.ok && pt0[0] == orig_p0 && !radix.is_indexed(orig_p0),
          "S2: in-place mutation of refcount==1 radix page reuses page AND detaches stale hash");
    auto stale_probe = radix.probe_prefix(toks0.data(), 32, ns);
    check(stale_probe.matched_pages == 0,
          "S2: fresh probe for overwritten prefix gets 0 hits (zero stale KV corruption!)");

    radix.release_from(core, pt0.data(), act0, 0);
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "S2: 0 leaks after teardown");
    verify_inv(radix, core, "S2 end");
    std::printf("[Suite 2: Sub-Page CoW Isolation (< page_tokens) + Refcount==1 Detach Safety] -> PASS\n");
}

// =================================================================================================
// Suite 3: LoRA-Epoch, KV-Format, Rotation & idx_pooled Namespace Isolation + Epoch Invalidation
// =================================================================================================
void test_suite_3_lora_and_format_isolation() {
    constexpr int64_t kPoolPages = 128;
    constexpr int64_t kMaxPages = 64;
    constexpr int64_t kTokens = 64;  // 16 pages
    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);

    std::vector<int32_t> toks(kTokens);
    for (int i = 0; i < kTokens; ++i) toks[static_cast<size_t>(i)] = 4200 + i;

    const RadixNamespace ns_lora1{100u, strata::kernels::kKvInt8, false, true};
    const RadixNamespace ns_vision_bypass{0u, strata::kernels::kKvInt8, false, true};
    const RadixNamespace ns_lora2{200u, strata::kernels::kKvInt8, false, true};
    const RadixNamespace ns_fp16{100u, strata::kernels::kKvF16, false, true};
    const RadixNamespace ns_q4{100u, strata::kernels::kKvQ4, true, true};
    const RadixNamespace ns_rot{100u, strata::kernels::kKvInt8, true, true};
    const RadixNamespace ns_noidx{100u, strata::kernels::kKvInt8, false, false};

    std::vector<int32_t> ptA(kMaxPages, -1), ptB(kMaxPages, -1), ptC(kMaxPages, -1);
    int64_t actA = 0, actB = 0, actC = 0;
    std::string err;

    check(radix.prepare_write(core, ptA.data(), kMaxPages, actA, 0, kTokens, err).ok, "S3: alloc slot A");
    check(radix.commit_prefix(core, ptA.data(), kMaxPages, actA, toks.data(), kTokens, ns_lora1).registered_pages == 16,
          "S3: commit 16 pages under lora_epoch=100 INT8");

    // Cross-namespace probes MUST return 0 hits!
    check(radix.probe_prefix(toks.data(), kTokens, ns_vision_bypass).matched_pages == 0,
          "S3: vision lora_scale=0.0 (epoch=0) NEVER aliases lora_epoch=100 KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_lora2).matched_pages == 0,
          "S3: lora_epoch=200 NEVER aliases lora_epoch=100 KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_fp16).matched_pages == 0,
          "S3: FP16 NEVER aliases INT8 KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_q4).matched_pages == 0,
          "S3: Q4_0 NEVER aliases INT8 KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_rot).matched_pages == 0,
          "S3: kv_rot=true NEVER aliases kv_rot=false KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_noidx).matched_pages == 0,
          "S3: idx_pooled=false NEVER aliases idx_pooled=true KV");
    check(radix.probe_prefix(toks.data(), kTokens, ns_lora1).matched_pages == 16,
          "S3: exact matching namespace hits all 16 pages");

    // Commit a second independent prefix under lora_epoch=200, plus an unreferenced cached prefix under epoch=100.
    std::vector<int32_t> toks2 = toks;
    toks2[0] = 9999;
    check(radix.prepare_write(core, ptB.data(), kMaxPages, actB, 0, kTokens, err).ok, "S3: alloc slot B");
    check(radix.commit_prefix(core, ptB.data(), kMaxPages, actB, toks2.data(), kTokens, ns_lora1).registered_pages == 16,
          "S3: commit second epoch=100 branch");
    radix.release_from(core, ptB.data(), actB, 0);  // 16 unreferenced cached pages in epoch=100!

    check(radix.prepare_write(core, ptC.data(), kMaxPages, actC, 0, kTokens, err).ok, "S3: alloc slot C");
    check(radix.commit_prefix(core, ptC.data(), kMaxPages, actC, toks.data(), kTokens, ns_lora2).registered_pages == 16,
          "S3: commit epoch=200 branch");
    radix.release_from(core, ptC.data(), actC, 0);  // 16 unreferenced cached pages in epoch=200!

    // Invalidate lora_epoch=100 while slot A is still active on epoch=100!
    const int64_t inv = radix.invalidate_lora_epoch(core, 100u);
    check(inv == 32 && radix.cached_unreferenced_pages() == 16,
          "S3: invalidate_lora_epoch(100) frees 16 unreferenced epoch=100 pages and detaches 16 active pages");
    check(radix.probe_prefix(toks.data(), kTokens, ns_lora1).matched_pages == 0 &&
          radix.probe_prefix(toks2.data(), kTokens, ns_lora1).matched_pages == 0 &&
          radix.probe_prefix(toks.data(), kTokens, ns_lora2).matched_pages == 16,
          "S3: epoch=100 fully unindexed while epoch=200 stays 100% cached");

    // Slot A finishes and releases -> its 16 detached pages return directly to free_list (not LRU!).
    radix.release_from(core, ptA.data(), actA, 0);
    check(radix.cached_unreferenced_pages() == 16 && core.free_pages() == kPoolPages - 16,
          "S3: releasing invalidated active slot returns pages straight to free_list");
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "S3: 0 leaks");
    verify_inv(radix, core, "S3 end");
    std::printf("[Suite 3: LoRA-Epoch & Format Namespace Isolation + Invalidation] -> PASS\n");
}

// =================================================================================================
// Suite 4: Leaf-First LRU Eviction Ring Under Pressure, Resurrection & Atomic OOM Rollback
// =================================================================================================
void test_suite_4_lru_eviction_and_atomic_oom() {
    constexpr int64_t kPoolPages = 32;
    constexpr int64_t kMaxPages = 32;
    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);

    const RadixNamespace ns{1u, strata::kernels::kKvInt8, false, false};
    std::vector<int32_t> ptA(kMaxPages, -1), ptB(kMaxPages, -1), ptC(kMaxPages, -1);
    int64_t actA = 0, actB = 0, actC = 0;
    std::string err;

    // Commit a 16-page linear prefix [0..15] then release -> enters leaf-first LRU ring!
    std::vector<int32_t> prefX(64);
    for (int i = 0; i < 64; ++i) prefX[static_cast<size_t>(i)] = 100 + i;
    check(radix.prepare_write(core, ptA.data(), kMaxPages, actA, 0, 64, err).ok, "S4: alloc prefX");
    check(radix.commit_prefix(core, ptA.data(), kMaxPages, actA, prefX.data(), 64, ns).registered_pages == 16,
          "S4: commit 16 pages of prefX");
    radix.release_from(core, ptA.data(), actA, 0);
    check(radix.cached_unreferenced_pages() == 16 && core.free_pages() == 16 &&
          radix.reclaimable_free_pages(core) == 32,
          "S4: 16 pages in LRU ring, 16 free, 32 total reclaimable");
    verify_inv(radix, core, "S4 after release prefX");

    // Leaf-first eviction: evicting 6 pages MUST evict deepest tail [10..15] and preserve root [0..9]!
    check(radix.evict_lru_unreferenced(core, 6) == 6, "S4: evict 6 unreferenced pages");
    verify_inv(radix, core, "S4 after evicting 6 leaves");
    auto res_m = radix.attach_prefix(core, ptB.data(), kMaxPages, actB, prefX.data(), 64, ns);
    check(res_m.matched_pages == 10 && res_m.resurrected_from_lru == 10 &&
          radix.cached_unreferenced_pages() == 0,
          "S4: leaf-first eviction preserved shallow root [0..9] and resurrected all 10 pages zero-copy!");

    // Release ptB back to LRU (10 pages cached, 22 free), then commit Prefix Y (18 pages) and release (28 cached, 4 free).
    radix.release_from(core, ptB.data(), actB, 0);
    std::vector<int32_t> prefY(72);
    for (int i = 0; i < 72; ++i) prefY[static_cast<size_t>(i)] = 5000 + i;
    check(radix.prepare_write(core, ptC.data(), kMaxPages, actC, 0, 72, err).ok, "S4: alloc prefY (18 pages)");
    check(radix.commit_prefix(core, ptC.data(), kMaxPages, actC, prefY.data(), 72, ns).registered_pages == 18,
          "S4: commit 18 pages of prefY");
    radix.release_from(core, ptC.data(), actC, 0);
    check(radix.cached_unreferenced_pages() == 28 && core.free_pages() == 4, "S4: 28 cached, 4 free");

    // Demand 24 pages in prepare_write -> only 4 free, MUST auto-evict 20 LRU pages before allocating!
    auto big_p = radix.prepare_write(core, ptA.data(), kMaxPages, actA, 0, 96, err);
    check(big_p.ok && big_p.evicted_pages == 20 && actA == 24 &&
          radix.cached_unreferenced_pages() == 8 && core.free_pages() == 0,
          "S4: prepare_write auto-evicts 20 LRU pages under pressure without OOM!");
    verify_inv(radix, core, "S4 after auto-evict");

    // Now 24 active + 8 cached = 32 total. Request 9 more pages on ptB -> MUST fail atomically with 0 leaks!
    const int64_t cached_before = radix.cached_unreferenced_pages();
    const int64_t used_before = core.used_pages;
    const int64_t free_before = core.free_pages();
    auto oom_p = radix.prepare_write(core, ptB.data(), kMaxPages, actB, 0, 36, err);
    check(!oom_p.ok && shared_kv_is_pool_oom_error(err) &&
          radix.cached_unreferenced_pages() == cached_before &&
          core.used_pages == used_before && core.free_pages() == free_before && actB == 0,
          "S4: atomic OOM leaves LRU ring, free_list, and page_table completely untouched");

    // Requesting 8 pages (exact remaining LRU capacity) succeeds!
    auto exact_p = radix.prepare_write(core, ptB.data(), kMaxPages, actB, 0, 32, err);
    check(exact_p.ok && exact_p.evicted_pages == 8 && core.used_pages == 32 &&
          radix.cached_unreferenced_pages() == 0,
          "S4: exact-fit request evicts remaining 8 LRU pages and succeeds");

    radix.release_from(core, ptA.data(), actA, 0);
    radix.release_from(core, ptB.data(), actB, 0);
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "S4: 0 leaks");
    verify_inv(radix, core, "S4 end");
    std::printf("[Suite 4: Leaf-First LRU Eviction, Resurrection & Atomic OOM] -> PASS\n");
}

// =================================================================================================
// Suite 5: 2,000-Op 24-Slot Randomized Chaos Fuzz (Zero Leaks, 100% Bitwise KV & Invariants)
// =================================================================================================
void test_suite_5_chaos_fuzz_24_slots() {
    constexpr int kSlots = 24;
    constexpr int64_t kPoolPages = 192;
    constexpr int64_t kMaxPages = 48;
    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);
    SimKvMemory kv;
    kv.init(kPoolPages);

    std::mt19937 rng(2026122515u);
    // 3 shared system/repo prefixes of 48 tokens (12 pages) each.
    std::vector<std::vector<int32_t>> base_prefixes(3, std::vector<int32_t>(48));
    for (int b = 0; b < 3; ++b) {
        for (int i = 0; i < 48; ++i) base_prefixes[b][static_cast<size_t>(i)] = 10000 * (b + 1) + i;
    }

    struct SlotModel {
        std::vector<int32_t> pt;
        int64_t active = 0;
        std::vector<int32_t> toks;
        uint64_t epoch = 1u;
    };
    std::vector<SlotModel> slots(kSlots);
    for (auto& sl : slots) sl.pt.assign(kMaxPages, -1);

    std::string err;
    uint64_t ops_ok = 0;
    for (int step = 0; step < 2000; ++step) {
        const int s = static_cast<int>(rng() % kSlots);
        SlotModel& sl = slots[static_cast<size_t>(s)];
        const int action = static_cast<int>(rng() % 100);

        if (action < 25) {
            // Fresh request with shared prefix + random suffix: attach_prefix then append!
            const uint64_t ep = (rng() % 3 == 0) ? 2u : 1u;
            const RadixNamespace ns{ep, strata::kernels::kKvInt8, false, true};
            const auto& base = base_prefixes[rng() % 3];
            std::vector<int32_t> req = base;
            const int extra = 1 + static_cast<int>(rng() % 32);
            for (int i = 0; i < extra; ++i) req.push_back(static_cast<int32_t>(50000 + (rng() % 500)));

            auto m = radix.attach_prefix(core, sl.pt.data(), kMaxPages, sl.active,
                                         req.data(), static_cast<int64_t>(req.size()), ns);
            sl.epoch = ep;
            if (m.matched_tokens > 0) {
                sl.toks.assign(req.begin(), req.begin() + m.matched_tokens);
            } else {
                radix.release_from(core, sl.pt.data(), sl.active, 0);
                sl.toks.clear();
            }
            const int64_t pos0 = static_cast<int64_t>(sl.toks.size());
            const int64_t rem = static_cast<int64_t>(req.size()) - pos0;
            if (rem > 0) {
                auto pr = radix.prepare_write(core, sl.pt.data(), kMaxPages, sl.active, pos0, rem, err);
                if (pr.ok) {
                    for (const auto& cc : pr.cow_copies) kv.apply_cow_copy(cc);
                    for (int64_t i = 0; i < rem; ++i) {
                        kv.write_token(sl.pt.data(), pos0 + i, req[static_cast<size_t>(pos0 + i)], static_cast<uint32_t>(ep));
                    }
                    sl.toks = req;
                    (void) radix.commit_prefix(core, sl.pt.data(), kMaxPages, sl.active,
                                               sl.toks.data(), static_cast<int64_t>(sl.toks.size()), ns);
                }
            }
        } else if (action < 50 && !sl.toks.empty()) {
            // Diverge / decode append (including non-aligned partial-tail writes!).
            const int64_t cur = static_cast<int64_t>(sl.toks.size());
            const int64_t diverge_at = (rng() % 3 == 0 && cur > 5) ? static_cast<int64_t>(rng() % static_cast<size_t>(cur)) : cur;
            const int64_t add = 1 + static_cast<int64_t>(rng() % 7);
            if (diverge_at + add <= kMaxPages * 4) {
                auto pr = radix.prepare_write(core, sl.pt.data(), kMaxPages, sl.active, diverge_at, add, err);
                if (pr.ok) {
                    for (const auto& cc : pr.cow_copies) kv.apply_cow_copy(cc);
                    sl.toks.resize(static_cast<size_t>(diverge_at + add));
                    for (int64_t i = 0; i < add; ++i) {
                        const int32_t tok = static_cast<int32_t>(80000 + (rng() % 1000));
                        sl.toks[static_cast<size_t>(diverge_at + i)] = tok;
                        kv.write_token(sl.pt.data(), diverge_at + i, tok, static_cast<uint32_t>(sl.epoch));
                    }
                    // Truncate logical pages past the new length after rewind.
                    const int64_t keep_pages = (diverge_at + add + 3) / 4;
                    radix.release_from(core, sl.pt.data(), sl.active, keep_pages);
                    const RadixNamespace ns{sl.epoch, strata::kernels::kKvInt8, false, true};
                    (void) radix.commit_prefix(core, sl.pt.data(), kMaxPages, sl.active,
                                               sl.toks.data(), static_cast<int64_t>(sl.toks.size()), ns);
                }
            }
        } else if (action < 65) {
            // Explicit share_prefix from another non-empty slot.
            const int src = static_cast<int>(rng() % kSlots);
            if (src != s && !slots[static_cast<size_t>(src)].toks.empty()) {
                const auto& sr = slots[static_cast<size_t>(src)];
                const int64_t upto = 1 + static_cast<int64_t>(rng() % sr.toks.size());
                int64_t np = 0;
                if (radix.share_prefix(core, sr.pt.data(), kMaxPages, sl.pt.data(), kMaxPages, sl.active, upto, np, err)) {
                    sl.toks.assign(sr.toks.begin(), sr.toks.begin() + upto);
                    sl.epoch = sr.epoch;
                }
            }
        } else if (action < 85) {
            // Abort / drop slot (or partial truncate).
            if (rng() % 2 == 0) {
                radix.release_from(core, sl.pt.data(), sl.active, 0);
                sl.toks.clear();
            } else if (!sl.toks.empty()) {
                const int64_t keep_p = static_cast<int64_t>(rng() % static_cast<size_t>(sl.active + 1));
                radix.release_from(core, sl.pt.data(), sl.active, keep_p);
                if (static_cast<int64_t>(sl.toks.size()) > keep_p * 4) {
                    sl.toks.resize(static_cast<size_t>(keep_p * 4));
                }
            }
        } else if (action < 93) {
            // Explicit LRU pressure reclaim.
            (void) radix.evict_lru_unreferenced(core, 1 + static_cast<int64_t>(rng() % 16));
        } else {
            // LoRA epoch invalidation storm.
            (void) radix.invalidate_lora_epoch(core, (rng() % 2 == 0) ? 1u : 2u);
        }

        // Verify bitwise KV integrity on the touched slot + full structural invariants every step!
        for (size_t i = 0; i < sl.toks.size(); ++i) {
            if (!kv.verify_token(sl.pt.data(), static_cast<int64_t>(i), sl.toks[i], static_cast<uint32_t>(sl.epoch))) {
                std::fprintf(stderr, "  [FAIL] S5 step=%d slot=%d pos=%zu KV mismatch!\n", step, s, i);
                ++g_failures;
                return;
            }
        }
        if (!verify_inv(radix, core, "S5 chaos step")) return;
        ++ops_ok;
    }

    // Abort/drop all 24 slots and clear LRU -> MUST recover 100% of physical pages with 0 leaks!
    for (auto& sl : slots) {
        radix.release_from(core, sl.pt.data(), sl.active, 0);
        sl.toks.clear();
    }
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages &&
          radix.cached_unreferenced_pages() == 0 && radix.indexed_pages() == 0,
          "S5: 2,000-op 24-slot chaos fuzz finishes with 0 leaked pages and 100% clean pool");
    verify_inv(radix, core, "S5 end");
    std::printf("[Suite 5: 24-Slot Chaos Fuzz (%llu steps, 0 KV corruption, 0 leaks)] -> PASS\n",
                static_cast<unsigned long long>(ops_ok));
}

// =================================================================================================
// Suite 6: GDN Checkpoint Boundary Alignment Cap (`max_align_tokens`)
// =================================================================================================
void test_suite_6_gdn_boundary_alignment() {
    constexpr int64_t kPoolPages = 64;
    constexpr int64_t kMaxPages = 64;
    SharedKvPageCore core;
    core.init(kPoolPages, 4);
    RadixCowKvPool radix;
    radix.init(kPoolPages, 4);
    const RadixNamespace ns{1u, strata::kernels::kKvInt8, false, true};

    std::vector<int32_t> toks(128);
    for (int i = 0; i < 128; ++i) toks[static_cast<size_t>(i)] = 300 + i;
    std::vector<int32_t> pt0(kMaxPages, -1), pt1(kMaxPages, -1);
    int64_t act0 = 0, act1 = 0;
    std::string err;

    check(radix.prepare_write(core, pt0.data(), kMaxPages, act0, 0, 128, err).ok, "S6: alloc 32 pages");
    check(radix.commit_prefix(core, pt0.data(), kMaxPages, act0, toks.data(), 128, ns).registered_pages == 32,
          "S6: commit 32 pages (128 tokens)");

    // Suppose last reversible GDN checkpoint sits at token 64 (not 128): attach_prefix MUST stop at 64!
    auto m = radix.attach_prefix(core, pt1.data(), kMaxPages, act1, toks.data(), 128, ns, /*max_align_tokens=*/64);
    check(m.matched_pages == 16 && m.matched_tokens == 64 && act1 == 16,
          "S6: max_align_tokens=64 caps QSA attach cleanly to GDN checkpoint boundary");
    radix.release_from(core, pt0.data(), act0, 0);
    radix.release_from(core, pt1.data(), act1, 0);
    radix.clear_all_unreferenced(core);
    check(core.used_pages == 0, "S6: 0 leaks");
    std::printf("[Suite 6: GDN Checkpoint Boundary Cap (max_align_tokens)] -> PASS\n");
}

// =================================================================================================
// Suite 7: Exact VRAM Savings Analytics (24x32K & 12x32K Across All 4 KV Formats + idx_pooled + MTP)
// =================================================================================================
void test_suite_7_vram_savings_analytics() {
    // q4_lite (10 trunk QSA layers, 2 KV heads, head_dim=256, page_size=4, idx_dim=128)
    constexpr int64_t kQsaLayers = 10;
    constexpr int64_t kPrefix32K = 32768;

    const auto r24_i8 = compute_radix_vram_savings(kQsaLayers, 24, kPrefix32K, strata::kernels::kKvInt8, false);
    const auto r24_i8_idx = compute_radix_vram_savings(kQsaLayers, 24, kPrefix32K, strata::kernels::kKvInt8, true);
    const auto r12_i8 = compute_radix_vram_savings(kQsaLayers, 12, kPrefix32K, strata::kernels::kKvInt8, false);
    const auto r12_i8_idx = compute_radix_vram_savings(kQsaLayers, 12, kPrefix32K, strata::kernels::kKvInt8, true);
    const auto r24_f16 = compute_radix_vram_savings(kQsaLayers, 24, kPrefix32K, strata::kernels::kKvF16, true);
    const auto r24_hyb = compute_radix_vram_savings(kQsaLayers, 24, kPrefix32K, strata::kernels::kKvHybrid, true);
    const auto r24_q4  = compute_radix_vram_savings(kQsaLayers, 24, kPrefix32K, strata::kernels::kKvQ4, true);
    const auto r24_mtp = compute_radix_vram_savings(1, 24, kPrefix32K, strata::kernels::kKvInt8, false);

    constexpr uint64_t MiB = 1024ull * 1024ull;
    // INT8: 4,224 B/page/layer * 8,192 pages * 10 layers = 330 MiB/copy; +idx (512 B) = 370 MiB/copy.
    check(r24_i8.bytes_per_page_per_layer == 4224ull &&
          r24_i8.single_copy_kv_bytes == 330ull * MiB &&
          r24_i8.saved_kv_bytes == 7590ull * MiB,
          "S7: 24x32K INT8 KV-only saves exactly 7,590 MiB (7.412 GiB)");
    check(r24_i8_idx.idx_bytes_per_page_per_layer == 512ull &&
          r24_i8_idx.single_copy_total_bytes == 370ull * MiB &&
          r24_i8_idx.saved_total_bytes == 8510ull * MiB,
          "S7: 24x32K INT8 + idx_pooled saves exactly 8,510 MiB (8.311 GiB)");
    check(r12_i8.saved_kv_bytes == 3630ull * MiB &&
          r12_i8_idx.saved_total_bytes == 4070ull * MiB,
          "S7: 12x32K INT8 saves 3,630 MiB KV-only / 4,070 MiB with idx_pooled");
    check(r24_f16.bytes_per_page_per_layer == 8192ull && r24_f16.saved_total_bytes == 15640ull * MiB,
          "S7: 24x32K FP16 + idx_pooled saves exactly 15,640 MiB (15.273 GiB)");
    check(r24_hyb.bytes_per_page_per_layer == 3264ull && r24_hyb.saved_total_bytes == 6785ull * MiB,
          "S7: 24x32K Hybrid K8V4 + idx_pooled saves exactly 6,785 MiB (6.626 GiB)");
    check(r24_q4.bytes_per_page_per_layer == 2304ull && r24_q4.saved_total_bytes == 5060ull * MiB,
          "S7: 24x32K Q4_0 + idx_pooled saves exactly 5,060 MiB (4.941 GiB)");
    check(r24_mtp.saved_kv_bytes == 759ull * MiB,
          "S7: 24x32K blk.40 MTP 1-layer INT8 saves an additional 759 MiB");

    std::printf("[Suite 7: Exact VRAM Savings (24x32K INT8+idx: %.1f MiB / %.3f GiB; 12x32K: %.1f MiB / %.3f GiB)] -> PASS\n",
                static_cast<double>(r24_i8_idx.saved_total_bytes) / static_cast<double>(MiB),
                static_cast<double>(r24_i8_idx.saved_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(r12_i8_idx.saved_total_bytes) / static_cast<double>(MiB),
                static_cast<double>(r12_i8_idx.saved_total_bytes) / (1024.0 * 1024.0 * 1024.0));
}

// =================================================================================================
// Suite 8: Opt-In Gate STRATA_KV_RADIX_COW (default=0 Untouched vs =1 Active) & Runtime Hooks
// =================================================================================================
void test_suite_8_env_gate_and_arena_hooks() {
    // (a) Default OFF (unset and =0): completely untouched!
    set_env_var("STRATA_KV_RADIX_COW", nullptr);
    reset_env_for_tests();
    check(!kv_radix_cow_enabled_agx(), "S8: STRATA_KV_RADIX_COW defaults to OFF when unset");

    auto arena_off = std::make_shared<SharedKvArena>();
    arena_off->total_pages = 32;
    arena_off->page_size = 4;
    arena_off->kv_format = strata::kernels::kKvInt8;
    arena_off->core.init(32, 4);
    shared_kv_arena_on_init_agx(*arena_off);
    check(!shared_kv_radix_active_agx(*arena_off) && shared_kv_arena_reclaimable_agx(*arena_off) == 0,
          "S8: unset env allocates 0 Radix-COW sidecar state on SharedKvArena");

    SharedKvBinding b_off;
    b_off.arena = arena_off;
    b_off.max_pages = 16;
    b_off.host_page_table = new int32_t[16];
    std::fill_n(b_off.host_page_table, 16, -1);
    check(!shared_kv_radix_release_from_agx(*arena_off, b_off, 0),
          "S8: release_from hook returns false when default=0 (falls through to upstream)");

    set_env_var("STRATA_KV_RADIX_COW", "0");
    reset_env_for_tests();
    check(!kv_radix_cow_enabled_agx(), "S8: STRATA_KV_RADIX_COW=0 stays OFF");

    // (b) Explicit opt-in STRATA_KV_RADIX_COW=1: full SharedKvArenaExt runtime hooks on CPU!
    set_env_var("STRATA_KV_RADIX_COW", "1");
    reset_env_for_tests();
    check(kv_radix_cow_enabled_agx(), "S8: STRATA_KV_RADIX_COW=1 activates cleanly");

    auto arena_on = std::make_shared<SharedKvArena>();
    arena_on->total_pages = 32;
    arena_on->page_size = 4;
    arena_on->kv_format = strata::kernels::kKvInt8;
    arena_on->idx_pooled_enabled = true;
    arena_on->core.init(32, 4);
    shared_kv_arena_on_init_agx(*arena_on);
    check(shared_kv_radix_active_agx(*arena_on), "S8: SharedKvArenaExt initialized under STRATA_KV_RADIX_COW=1");

    SharedKvBinding b0, b1;
    b0.arena = arena_on; b0.max_pages = 16; b0.host_page_table = new int32_t[16]; std::fill_n(b0.host_page_table, 16, -1);
    b1.arena = arena_on; b1.max_pages = 16; b1.host_page_table = new int32_t[16]; std::fill_n(b1.host_page_table, 16, -1);
    shared_kv_on_bind_agx(b0.agx_, 16);
    shared_kv_on_bind_agx(b1.agx_, 16);

    std::vector<int32_t> toks(32);
    for (int i = 0; i < 32; ++i) toks[static_cast<size_t>(i)] = 700 + i;
    std::string err;
    check(shared_kv_radix_prepare_write_agx(b0, 0, 32, nullptr, err) && b0.active_pages == 8,
          "S8: hook prepare_write allocates 8 pages for b0");
    RadixCowCommitResult cm{};
    check(shared_kv_radix_commit_prefix_agx(b0, toks.data(), 32, 42u, nullptr, cm, err) && cm.registered_pages == 8,
          "S8: hook commit_prefix registers 8 pages");
    RadixCowMatchResult mt{};
    check(shared_kv_radix_attach_prefix_agx(b1, toks.data(), 32, 42u, nullptr, mt, err) &&
          mt.matched_pages == 8 && arena_on->core.used_pages == 8,
          "S8: hook attach_prefix zero-copy shares all 8 pages with b1");

    // session_release hook returns b0 & b1 cleanly; 8 pages move into LRU ring (reclaimable==8).
    session_on_release_shared_kv_agx(b0);
    session_on_release_shared_kv_agx(b1);
    check(b0.active_pages == 0 && b1.active_pages == 0 &&
          shared_kv_arena_reclaimable_agx(*arena_on) == 8 &&
          arena_on->core.free_pages() == 24,
          "S8: session_on_release_shared_kv_agx moves 8 zero-ref prefix pages into LRU ring");

    // Reclaim hook pulls pages back from LRU ring before OOM.
    {
        std::lock_guard<std::mutex> lk(arena_on->mu);
        const int64_t rec = shared_kv_radix_reclaim_for_agx(*arena_on, 30);
        check(rec == 6 && arena_on->core.free_pages() == 30 && shared_kv_arena_reclaimable_agx(*arena_on) == 2,
              "S8: shared_kv_radix_reclaim_for_agx reclaims exact 6 needed pages");
    }
    check(shared_kv_radix_invalidate_lora_epoch_agx(*arena_on, 42u) == 2 &&
          arena_on->core.used_pages == 0 && arena_on->core.free_pages() == 32,
          "S8: invalidate_lora_epoch hook cleans remaining 2 cached pages -> 0 leaks");

    set_env_var("STRATA_KV_RADIX_COW", nullptr);
    reset_env_for_tests();
    std::printf("[Suite 8: Opt-In STRATA_KV_RADIX_COW Gate (default=0 vs =1) & Arena Hooks] -> PASS\n");
}

// =================================================================================================
// Suite 9: Regression Gate (p>0 idx_pooled, clone_prefix Radix Safety, Deferred Commit Free,
//          Capture-Guard Fail-Closed, Session Release Epoch Invalidation, Ascending Free-List)
// =================================================================================================
void test_suite_9_hardening_regressions() {
    set_env_var("STRATA_KV_RADIX_COW", "1");
    set_env_var("STRATA_SHARED_KV_PREFIX_EPOCH", "1");
    reset_env_for_tests();

    // (a) clone_prefix radix safety: target holds committed radix-indexed pages; clone_prefix MUST release
    //     them via RadixCowKvPool (moving them to LRU, never leaving indexed pages in free_list).
    {
        constexpr int64_t kPoolPages = 64;
        constexpr int64_t kMaxPages = 32;
        auto arena = std::make_shared<SharedKvArena>();
        arena->total_pages = kPoolPages;
        arena->page_size = 4;
        arena->kv_format = strata::kernels::kKvQ4;
        arena->idx_pooled_enabled = true;
        arena->core.init(kPoolPages, 4);
        shared_kv_arena_on_init_agx(*arena);
        RadixCowKvPool* radix = shared_kv_arena_radix_pool_agx(*arena);
        check(radix != nullptr, "S9: radix pool accessor active");

        SharedKvBinding b0, b1;
        b0.arena = arena; b0.max_pages = kMaxPages; b0.host_page_table = new int32_t[kMaxPages]; std::fill_n(b0.host_page_table, kMaxPages, -1);
        b1.arena = arena; b1.max_pages = kMaxPages; b1.host_page_table = new int32_t[kMaxPages]; std::fill_n(b1.host_page_table, kMaxPages, -1);
        shared_kv_on_bind_agx(b0.agx_, kMaxPages);
        shared_kv_on_bind_agx(b1.agx_, kMaxPages);

        std::vector<int32_t> toksA(32), toksB(32);
        for (int i = 0; i < 32; ++i) { toksA[static_cast<size_t>(i)] = 100 + i; toksB[static_cast<size_t>(i)] = 900 + i; }
        std::string err;
        RadixCowCommitResult cm0{}, cm1{};
        check(shared_kv_radix_prepare_write_agx(b0, 0, 32, nullptr, err), "S9: b0 prepare_write");
        check(shared_kv_radix_commit_prefix_agx(b0, toksA.data(), 32, 1u, nullptr, cm0, err) && cm0.registered_pages == 8,
              "S9: b0 commit 8 pages");
        check(shared_kv_radix_prepare_write_agx(b1, 0, 32, nullptr, err), "S9: b1 prepare_write");
        check(shared_kv_radix_commit_prefix_agx(b1, toksB.data(), 32, 1u, nullptr, cm1, err) && cm1.registered_pages == 8,
              "S9: b1 commit 8 pages");

        // Now clone b0 -> b1: b1's 8 previously committed pages MUST move cleanly to LRU, 0 invariant violations!
        check(shared_kv_radix_clone_prefix_agx(b0, b1, 32, nullptr, err) && b1.active_pages == 8,
              "S9: shared_kv_radix_clone_prefix_agx succeeds");
        verify_inv(*radix, arena->core, "S9 after clone_prefix");
        check(radix->cached_unreferenced_pages() == 8,
              "S9: clone_prefix moved b1's 8 old indexed pages into LRU ring instead of corrupting free_list");
        bool all_disjoint = true;
        for (int p = 0; p < 8; ++p) {
            if (b0.host_page_table[p] == b1.host_page_table[p] || arena->core.refcount[static_cast<size_t>(b1.host_page_table[p])] != 1u) {
                all_disjoint = false;
            }
        }
        check(all_disjoint, "S9: cloned target holds disjoint exclusive physical pages");

        // (b) session_on_release_shared_kv_agx bumps prefix/pt epoch cleanly!
        const uint64_t ep_before = shared_kv_effective_epoch_agx(b0.agx_, 0u);
        session_on_release_shared_kv_agx(b0);
        const uint64_t ep_after = shared_kv_effective_epoch_agx(b0.agx_, 0u);
        check(ep_after > ep_before, "S9: session_on_release_shared_kv_agx invalidates prefix_epoch");
        session_on_release_shared_kv_agx(b1);
        radix->clear_all_unreferenced(arena->core);
        check(arena->core.used_pages == 0, "S9(a,b): 0 leaked pages");
    }

    // (c) commit_prefix deferred duplicate free prevents async UAF until upload finishes.
    {
        constexpr int64_t kPoolPages = 64;
        constexpr int64_t kMaxPages = 32;
        SharedKvPageCore core;
        core.init(kPoolPages, 4);
        RadixCowKvPool radix;
        radix.init(kPoolPages, 4);
        const RadixNamespace ns{5u, strata::kernels::kKvQ4, true, true};

        std::vector<int32_t> pt0(kMaxPages, -1), pt1(kMaxPages, -1);
        int64_t act0 = 0, act1 = 0;
        std::vector<int32_t> toks(64);
        for (int i = 0; i < 64; ++i) toks[static_cast<size_t>(i)] = 3000 + i;
        std::string err;

        check(radix.prepare_write(core, pt0.data(), kMaxPages, act0, 0, 64, err).ok, "S9c: alloc pt0");
        check(radix.prepare_write(core, pt1.data(), kMaxPages, act1, 0, 64, err).ok, "S9c: alloc pt1");
        std::vector<int32_t> orig_pt1(pt1.begin(), pt1.begin() + 16);

        auto c0 = radix.commit_prefix(core, pt0.data(), kMaxPages, act0, toks.data(), 64, ns, true);
        check(c0.registered_pages == 16 && c0.deferred_free_pages.empty(), "S9c: first commit registers 16 pages");

        auto c1 = radix.commit_prefix(core, pt1.data(), kMaxPages, act1, toks.data(), 64, ns, true);
        check(c1.dedup_rebound_pages == 16 &&
              c1.deferred_free_pages.size() == 16u &&
              c1.freed_duplicate_pages == 0 &&
              core.used_pages == 32,
              "S9c: deferred commit holds duplicate phys pages pinned (refcount==1, NOT in free_list) until H2D upload finishes");
        bool all_pinned = true;
        for (int32_t dp : orig_pt1) {
            if (core.refcount[static_cast<size_t>(dp)] != 1u) all_pinned = false;
        }
        check(all_pinned, "S9c: every duplicate phys page retains refcount==1 mid-flight");
        verify_inv(radix, core, "S9c mid-flight before H2D upload completes");

        // Now simulate H2D upload completion and finalize deferred frees!
        const int64_t freed = radix.finalize_deferred_frees(core, c1.deferred_free_pages);
        check(freed == 16 && c1.deferred_free_pages.empty() && core.used_pages == 16 && core.free_pages() == kPoolPages - 16,
              "S9c: finalize_deferred_frees returns all 16 duplicates to free_list post-upload");
        verify_inv(radix, core, "S9c after finalize_deferred_frees");

        radix.release_from(core, pt0.data(), act0, 0);
        radix.release_from(core, pt1.data(), act1, 0);
        radix.clear_all_unreferenced(core);
        check(core.used_pages == 0, "S9c: 0 leaked pages");
    }

    // (d) Capture-guard fail-closed: exclusive unindexed write passes; shared/unmapped/commit/share fail closed!
    {
        constexpr int64_t kPoolPages = 32;
        constexpr int64_t kMaxPages = 16;
        auto arena = std::make_shared<SharedKvArena>();
        arena->total_pages = kPoolPages;
        arena->page_size = 4;
        arena->kv_format = strata::kernels::kKvQ4;
        arena->core.init(kPoolPages, 4);
        shared_kv_arena_on_init_agx(*arena);
        RadixCowKvPool* radix = shared_kv_arena_radix_pool_agx(*arena);

        SharedKvBinding b0, b1;
        b0.arena = arena; b0.max_pages = kMaxPages; b0.host_page_table = new int32_t[kMaxPages]; std::fill_n(b0.host_page_table, kMaxPages, -1);
        b1.arena = arena; b1.max_pages = kMaxPages; b1.host_page_table = new int32_t[kMaxPages]; std::fill_n(b1.host_page_table, kMaxPages, -1);
        shared_kv_on_bind_agx(b0.agx_, kMaxPages);
        shared_kv_on_bind_agx(b1.agx_, kMaxPages);

        std::string err;
        std::vector<int32_t> toks(16, 42);
        check(shared_kv_radix_prepare_write_agx(b0, 0, 16, nullptr, err), "S9d: pre-allocate b0 pages");

        shared_kv_radix_set_test_capturing_agx(true);
        // Exclusive unindexed pages in b0 MUST succeed inside capture (O(1) zero-mutation fast path)!
        check(shared_kv_radix_prepare_write_agx(b0, 0, 16, nullptr, err),
              "S9d: exclusive unindexed prepare_write succeeds inside CUDA graph capture");
        // Unmapped pages in b1, share_prefix, clone_prefix, attach_prefix, commit_prefix MUST fail closed!
        check(!shared_kv_radix_prepare_write_agx(b1, 0, 16, nullptr, err),
              "S9d: mutating prepare_write fails closed during capture");
        check(!shared_kv_radix_share_prefix_agx(b0, b1, 16, nullptr, err),
              "S9d: share_prefix fails closed during capture");
        check(!shared_kv_radix_clone_prefix_agx(b0, b1, 16, nullptr, err),
              "S9d: clone_prefix fails closed during capture");
        RadixCowMatchResult mr{};
        check(!shared_kv_radix_attach_prefix_agx(b1, toks.data(), 16, 1u, nullptr, mr, err),
              "S9d: attach_prefix fails closed during capture");
        RadixCowCommitResult cm{};
        check(!shared_kv_radix_commit_prefix_agx(b0, toks.data(), 16, 1u, nullptr, cm, err),
              "S9d: commit_prefix fails closed during capture");
        check(radix->stats(arena->core).capture_blocked == 5u && b1.active_pages == 0,
              "S9d: capture_blocked==5 and zero state mutation during capture");
        shared_kv_radix_set_test_capturing_agx(false);

        session_on_release_shared_kv_agx(b0);
        session_on_release_shared_kv_agx(b1);
        check(arena->core.used_pages == 0, "S9d: 0 leaks");
    }

    // (e) Ascending free-list locality: scrambled frees/evictions compact into strictly ascending physical runs!
    {
        constexpr int64_t kPoolPages = 64;
        constexpr int64_t kMaxPages = 64;
        SharedKvPageCore core;
        core.init(kPoolPages, 4);
        RadixCowKvPool radix;
        radix.init(kPoolPages, 4);
        // Deliberately scramble free_list order.
        std::mt19937 rng(987654321u);
        std::vector<int32_t> ptA(kMaxPages, -1), ptB(kMaxPages, -1);
        int64_t actA = 0, actB = 0;
        std::string err;
        check(radix.prepare_write(core, ptA.data(), kMaxPages, actA, 0, 128, err).ok, "S9e: alloc 32 pages");
        // Scramble released pages by alternating release order.
        std::shuffle(ptA.begin(), ptA.begin() + 32, rng);
        radix.release_from(core, ptA.data(), actA, 0);
        // Next bulk prepare_write MUST sort free_list descending so popped pages are strictly ascending!
        check(radix.prepare_write(core, ptB.data(), kMaxPages, actB, 0, 128, err).ok, "S9e: re-alloc 32 pages");
        std::vector<SharedKvPageRun> runs;
        check(shared_kv_coalesce_runs(ptB.data(), 32, runs, err) && runs.size() == 1u &&
              runs[0].phys_start == 0 && runs[0].count == 32,
              "S9e: ascending free-list locality coalesces 32 reallocated pages into 1 contiguous run [0..31]");
        radix.release_from(core, ptB.data(), actB, 0);
        check(core.used_pages == 0, "S9e: 0 leaks");
    }

    set_env_var("STRATA_KV_RADIX_COW", nullptr);
    set_env_var("STRATA_SHARED_KV_PREFIX_EPOCH", nullptr);
    reset_env_for_tests();
    std::printf("[Suite 9: Hardening Regressions (p>0 idx_pooled, clone_prefix, deferred free, capture guard, ascending locality)] -> PASS\n");
}

}  // namespace

int main() {
    std::printf("=== agx_radix_cow_kv_test (Offline CPU Zero-Copy Shared-Prefix Radix-COW KV Suite) ===\n");
    test_suite_1_fanout_and_dedup();
    test_suite_2_cow_isolation_and_subpage_slice();
    test_suite_3_lora_and_format_isolation();
    test_suite_4_lru_eviction_and_atomic_oom();
    test_suite_5_chaos_fuzz_24_slots();
    test_suite_6_gdn_boundary_alignment();
    test_suite_7_vram_savings_analytics();
    test_suite_8_env_gate_and_arena_hooks();
    test_suite_9_hardening_regressions();
    std::printf("\n=== agx_radix_cow_kv_test: %s (failures=%d) ===\n",
                g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
