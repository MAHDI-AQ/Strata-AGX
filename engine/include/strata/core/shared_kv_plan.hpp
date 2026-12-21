// include/strata/core/shared_kv_plan.hpp - Pure-CPU refcounted paged KV, CoW, and Tier-0 epoch state machine.
//
// Shared by shared_kv_pool.cpp (GPU runtime) and shared_kv_pool_test.cpp (CPU unit tests).
// Guarantees atomic allocation (no partial leak/desync on page exhaustion), O(1) prefix sharing via
// refcount++, lazy Copy-on-Write split detection on non-page-aligned boundaries, per-page monotonic
// generation epochs for Tier-0 Merkle H_k validation without pinning leaks, and fresh-page tracking
// for zero-bleed / pre-poisoned-tail safety.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct SharedKvCowCopy {
    int32_t src = -1;
    int32_t dst = -1;
    int64_t zero_tail_from = 0;  // When > 0 (< page_size), zero KV tail [zero_tail_from..page_size) + idx_pooled on dst
};

struct SharedKvPrepareResult {
    bool ok = false;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    std::vector<SharedKvCowCopy> cow_copies;
    std::vector<int32_t> fresh_pages;  // Newly allocated physical pages needing zero-cleanse before partial use
#ifdef STRATA_Q4_OPT
    bool had_shared_split = false;     // True if any written logical page split a shared (refcount > 1) physical page
#endif
};

struct SharedKvPageRun {
    int64_t logical_start = 0;
    int32_t phys_start = 0;
    int64_t count = 0;
};

struct SharedKvCopyRun {
    int32_t src_start = 0;
    int32_t dst_start = 0;
    int64_t count = 0;
};

struct SharedKvPhysRun {
    int32_t phys_start = 0;
    int64_t count = 0;
};

/// Pure-CPU refcounted physical page allocator (caller holds external mutex if shared across threads).
struct SharedKvPageCore {
    int64_t total_pages = 0;
    int64_t page_size = 4;
    std::vector<uint32_t> refcount;
    std::vector<uint64_t> page_gen;  // Monotonic generation bumped on every write or free (refcount -> 0)
    std::vector<int32_t> free_list;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t tier0_attach_hits = 0;
    uint64_t tier0_attach_pages = 0;
    uint64_t tier0_attach_misses = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;

    void init(int64_t n_pages, int64_t ps = 4) {
        total_pages = n_pages > 0 ? n_pages : 0;
        page_size = ps > 0 ? ps : 4;
        refcount.assign((size_t) total_pages, 0u);
        page_gen.assign((size_t) total_pages, 1ull);
        free_list.resize((size_t) total_pages);
        // Stack pops from back: place 0 at back so first allocations hand out 0, 1, 2, ...
        for (int64_t i = 0; i < total_pages; ++i)
            free_list[(size_t) i] = (int32_t) (total_pages - 1 - i);
        used_pages = 0;
        peak_used_pages = 0;
        alloc_ops = 0;
        free_ops = 0;
        cow_page_copies = 0;
        prefix_share_calls = 0;
        prefix_shared_pages = 0;
        tier0_attach_hits = 0;
        tier0_attach_pages = 0;
        tier0_attach_misses = 0;
        evict_ops = 0;
        evicted_pages = 0;
    }

    int64_t free_pages() const { return (int64_t) free_list.size(); }

    /// Exact number of physical pages `prepare_write` would need for [pos0, pos0 + n_tokens), or -1 if invalid/OOB.
    int64_t estimate_write_pages(const int32_t* host_pt, int64_t max_pages, int64_t pos0, int64_t n_tokens) const {
        if (n_tokens <= 0) return 0;
        if (pos0 < 0 || host_pt == nullptr) return -1;
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages) return -1;
        int64_t need = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || refcount[(size_t) phys] != 1u) ++need;
        }
        return need;
    }

    /// Count of pages in [0, active_pages) currently owned exclusively (refcount == 1) by `host_pt`.
    int64_t exclusive_pages(const int32_t* host_pt, int64_t active_pages) const {
        if (host_pt == nullptr || active_pages <= 0) return 0;
        int64_t owned = 0;
        for (int64_t p = 0; p < active_pages; ++p) {
            const int32_t phys = host_pt[p];
            if (phys >= 0 && (size_t) phys < refcount.size() && refcount[(size_t) phys] == 1u) ++owned;
        }
        return owned;
    }

    void release_from(int32_t* host_pt, int64_t& active_pages, int64_t first_logical_page) {
        if (host_pt == nullptr) return;
        if (first_logical_page < 0) first_logical_page = 0;
        if (first_logical_page >= active_pages) return;
#ifdef STRATA_Q4_OPT
        // Push freed pages in descending logical order onto LIFO free_list so pop_back() hands
        // recycled pages back in ascending physical order, preserving 1-run coalescing for D2H snapshots.
        for (int64_t p = active_pages - 1; p >= first_logical_page; --p) {
#else
        for (int64_t p = first_logical_page; p < active_pages; ++p) {
#endif
            const int32_t phys = host_pt[p];
            if (phys >= 0) {
                if (refcount[(size_t) phys] > 0) {
                    --refcount[(size_t) phys];
                    if (refcount[(size_t) phys] == 0) {
                        ++page_gen[(size_t) phys];
                        free_list.push_back(phys);
                        --used_pages;
                        ++free_ops;
                    }
                }
                host_pt[p] = -1;
            }
        }
        active_pages = first_logical_page;
    }

    /// Atomic prepare_write: verifies sufficient free pages up front before mutating refcounts or host_pt.
    /// Bumps `page_gen[phys]` on every target page written (even exclusive in-place writes) so any
    /// Tier-0 Merkle snapshot referencing a rewound/overwritten page is invalidated atomically.
    SharedKvPrepareResult prepare_write(int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                        int64_t pos0, int64_t n_tokens, std::string& err) {
        SharedKvPrepareResult res{};
        res.dirty_lo = max_pages;
        res.dirty_hi = -1;
        if (n_tokens <= 0) {
            res.ok = true;
            return res;
        }
        if (pos0 < 0 || host_pt == nullptr) {
            err = "shared_kv_pool: negative pos0 or null page_table";
            return res;
        }
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages) {
            err = "shared_kv_pool: logical page out of range";
            return res;
        }
        int64_t need_alloc = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || refcount[(size_t) phys] != 1u) ++need_alloc;
        }
        if (need_alloc == 0) {
            for (int64_t p = p0; p <= p1; ++p) {
                const int32_t phys = host_pt[p];
                if (phys >= 0) ++page_gen[(size_t) phys];
            }
            res.ok = true;
            return res;
        }
        if ((int64_t) free_list.size() < need_alloc) {
            err = "shared_kv_pool: out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + " used, need " + std::to_string(need_alloc) +
                  "; increase STRATA_SHARED_KV_CELLS)";
            return res;
        }
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t old_phys = host_pt[p];
            if (old_phys >= 0 && refcount[(size_t) old_phys] == 1u) {
                ++page_gen[(size_t) old_phys];
                continue;
            }
            const int32_t new_phys = free_list.back();
            free_list.pop_back();
            refcount[(size_t) new_phys] = 1u;
            ++page_gen[(size_t) new_phys];
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            if (old_phys >= 0) {
#ifdef STRATA_Q4_OPT
                res.had_shared_split = true;
#endif
                const bool partial_head = (p == p0) && ((pos0 % page_size) != 0);
                const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % page_size) != 0);
                if (partial_head || partial_tail) {
                    const int64_t tail_rem = (p == p1) ? ((pos0 + n_tokens) % page_size) : 0;
                    res.cow_copies.push_back({old_phys, new_phys, tail_rem});
                    ++cow_page_copies;
                } else {
                    res.fresh_pages.push_back(new_phys);
                }
                if (refcount[(size_t) old_phys] > 0) {
                    --refcount[(size_t) old_phys];
                    if (refcount[(size_t) old_phys] == 0) {
                        ++page_gen[(size_t) old_phys];
                        free_list.push_back(old_phys);
                        --used_pages;
                        ++free_ops;
                    }
                }
            } else {
                res.fresh_pages.push_back(new_phys);
            }
            host_pt[p] = new_phys;
            if (p < res.dirty_lo) res.dirty_lo = p;
            if (p > res.dirty_hi) res.dirty_hi = p;
        }
        if (p1 + 1 > active_pages) active_pages = p1 + 1;
        res.ok = true;
        return res;
    }

    bool share_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells, int64_t& n_pages_out, std::string& err) {
        n_pages_out = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages_out > from_max || n_pages_out > to_max) {
            err = "shared_kv_pool: share_prefix page count exceeds max_pages";
            return false;
        }
        for (int64_t p = 0; p < n_pages_out; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: share_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
        }
        // Increment source refcounts first so shared pages never drop to 0 during target release.
        for (int64_t p = 0; p < n_pages_out; ++p) ++refcount[(size_t) from_pt[p]];
        release_from(to_pt, to_active, 0);
        for (int64_t p = 0; p < n_pages_out; ++p) to_pt[p] = from_pt[p];
        to_active = n_pages_out;
        ++prefix_share_calls;
        prefix_shared_pages += (uint64_t) n_pages_out;
        return true;
    }

    /// Snapshot [0, n_pages) physical page IDs and their current generation epochs for Tier-0 H_k indexing.
    bool snapshot_pages(const int32_t* host_pt, int64_t max_pages, int64_t upto_cells,
                        std::vector<int32_t>& phys_out, std::vector<uint64_t>& gen_out, std::string& err) const {
        const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages <= 0 || n_pages > max_pages || host_pt == nullptr) {
            err = "shared_kv_pool: snapshot_pages invalid extent";
            return false;
        }
        phys_out.resize((size_t) n_pages);
        gen_out.resize((size_t) n_pages);
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || (size_t) phys >= refcount.size() || refcount[(size_t) phys] == 0u) {
                err = "shared_kv_pool: snapshot_pages encountered unmapped page " + std::to_string(p);
                return false;
            }
            phys_out[(size_t) p] = phys;
            gen_out[(size_t) p] = page_gen[(size_t) phys];
        }
        return true;
    }

#ifdef STRATA_Q4_OPT
    /// Pin [0, ceil(upto_cells / page_size)) physical pages (refcount++ under caller's arena mutex)
    /// so post-TTFT async D2H reads an immutable snapshot while subsequent writes CoW-copy any shared
    /// boundary page cleanly. O(n_pages) pure CPU, 0 B extra VRAM.
    bool pin_pages(const int32_t* host_pt, int64_t max_pages, int64_t upto_cells,
                   std::vector<int32_t>& out_phys, std::string& err) {
        out_phys.clear();
        const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages <= 0) return true;
        if (host_pt == nullptr || n_pages > max_pages) {
            err = "shared_kv_pool: pin_pages invalid extent";
            return false;
        }
        // Validate every page before mutating refcounts (atomic all-or-nothing).
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || (size_t) phys >= refcount.size() || refcount[(size_t) phys] == 0u) {
                err = "shared_kv_pool: pin_pages encountered unmapped page " + std::to_string(p);
                return false;
            }
        }
        out_phys.resize((size_t) n_pages);
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t phys = host_pt[p];
            ++refcount[(size_t) phys];
            out_phys[(size_t) p] = phys;
        }
        return true;
    }

    /// Release physical pages previously pinned by pin_pages() under caller's arena mutex.
    /// Any CoW-orphaned page whose refcount drops to 0 has its page_gen bumped and returns to free_list.
    void unpin_pages(const std::vector<int32_t>& phys_pages) noexcept {
        for (const int32_t phys : phys_pages) {
            if (phys < 0 || (size_t) phys >= refcount.size() || refcount[(size_t) phys] == 0u) continue;
            if (--refcount[(size_t) phys] == 0u) {
                ++page_gen[(size_t) phys];
                free_list.push_back(phys);
                if (used_pages > 0) --used_pages;
                ++free_ops;
            }
        }
    }
#endif

    /// Atomically validate that every page in `phys_pages` is still live (refcount > 0) with the exact
    /// recorded generation `page_gens`, then attach `to_pt[0..n_pages)` via refcount++ (0 QSA H2D bytes).
    bool attach_snapshot_pages(const std::vector<int32_t>& phys_pages, const std::vector<uint64_t>& page_gens,
                               int32_t* to_pt, int64_t to_max, int64_t& to_active, int64_t& n_pages_out,
                               std::string& err) {
        const int64_t n_pages = (int64_t) phys_pages.size();
        n_pages_out = 0;
        if (n_pages <= 0 || phys_pages.size() != page_gens.size() || n_pages > to_max || to_pt == nullptr) {
            ++tier0_attach_misses;
            err = "shared_kv_pool: tier0 attach invalid extent";
            return false;
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t phys = phys_pages[(size_t) p];
            if (phys < 0 || (size_t) phys >= refcount.size() ||
                refcount[(size_t) phys] == 0u || page_gen[(size_t) phys] != page_gens[(size_t) p]) {
                ++tier0_attach_misses;
                return false;
            }
        }
        // Increment target refcounts before releasing old target pages so overlapping pages stay pinned.
        for (int64_t p = 0; p < n_pages; ++p) ++refcount[(size_t) phys_pages[(size_t) p]];
        release_from(to_pt, to_active, 0);
        for (int64_t p = 0; p < n_pages; ++p) to_pt[p] = phys_pages[(size_t) p];
        to_active = n_pages;
        n_pages_out = n_pages;
        ++tier0_attach_hits;
        tier0_attach_pages += (uint64_t) n_pages;
        return true;
    }

    bool clone_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells,
                      std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages, std::string& err) {
        const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages > from_max || n_pages > to_max) {
            err = "shared_kv_pool: clone_prefix page count exceeds max_pages";
            return false;
        }
        src_pages.resize((size_t) n_pages);
        dst_pages.resize((size_t) n_pages);
        for (int64_t p = 0; p < n_pages; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: clone_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
            src_pages[(size_t) p] = from_pt[p];
        }
        release_from(to_pt, to_active, 0);
        if ((int64_t) free_list.size() < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + ", need " + std::to_string(n_pages) + ")";
            return false;
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t np = free_list.back();
            free_list.pop_back();
            refcount[(size_t) np] = 1u;
            ++page_gen[(size_t) np];
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            to_pt[p] = np;
            dst_pages[(size_t) p] = np;
        }
        to_active = n_pages;
        return true;
    }
};

/// Coalesce contiguous runs in a page table (for save/restore transfers).
inline bool shared_kv_coalesce_runs(const int32_t* host_pt, int64_t n_pages,
                                    std::vector<SharedKvPageRun>& runs, std::string& err) {
    runs.clear();
    for (int64_t p = 0; p < n_pages;) {
        const int32_t phys0 = host_pt[p];
        if (phys0 < 0) {
            err = "shared_kv_pool: encountered unmapped logical page " + std::to_string(p);
            return false;
        }
        int64_t run = 1;
        while (p + run < n_pages && host_pt[p + run] == phys0 + (int32_t) run) ++run;
        runs.push_back({p, phys0, run});
        p += run;
    }
    return true;
}

/// Coalesce contiguous src/dst runs where both physical indices advance by +1 (for D2D clone).
inline void shared_kv_coalesce_copy_runs(const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                                         std::vector<SharedKvCopyRun>& runs) {
    runs.clear();
    const int64_t n = (int64_t) src.size();
    for (int64_t p = 0; p < n;) {
        int64_t run = 1;
        while (p + run < n && src[(size_t) (p + run)] == src[(size_t) (p + run - 1)] + 1 &&
               dst[(size_t) (p + run)] == dst[(size_t) (p + run - 1)] + 1) {
            ++run;
        }
        runs.push_back({src[(size_t) p], dst[(size_t) p], run});
        p += run;
    }
}

/// Coalesce sorted physical page IDs into contiguous runs (for batched zero-cleanse on fresh pages).
inline void shared_kv_coalesce_phys_runs(std::vector<int32_t> pages, std::vector<SharedKvPhysRun>& runs) {
    runs.clear();
    if (pages.empty()) return;
    std::sort(pages.begin(), pages.end());
    const size_t n = pages.size();
    for (size_t i = 0; i < n;) {
        const int32_t p0 = pages[i];
        size_t j = i + 1;
        while (j < n && (pages[j] == pages[j - 1] || pages[j] == pages[j - 1] + 1)) ++j;
        const int64_t cnt = (int64_t) (pages[j - 1] - p0) + 1;
        runs.push_back({p0, cnt});
        i = j;
    }
}

/// Minimum footprint at BGEN handoff. Both copies round up separately.
struct SharedKvAdmission {
    SharedKvAdmission(int64_t max_new, bool cow) : clone(max_new > 1 && !cow) {}
    const bool clone;
    static int64_t prefix_pages(int64_t tokens, int64_t page_size) {
        return tokens > 0 ? 1 + (tokens - 1) / page_size : 0;
    }
    int64_t pages(int64_t tokens, int64_t page_size) const {
        const int64_t n = prefix_pages(tokens, page_size);
        return clone ? 2 * n : n;
    }

    static bool protect_follower(uint64_t tick, uint64_t reclaim_after, bool can_sync) {
        return !can_sync || tick <= reclaim_after;
    }

    template<class Fits, class Reclaim>
    bool before_piece(bool co_tried, Fits fits, Reclaim reclaim) const {
        if (!clone || !co_tried) return true;
        int64_t need = 0;
        if (fits(need) || need <= 0) return true;
        return reclaim(need);
    }

    template<class Segment>
    bool co_read_fits(int64_t tokens, int64_t page_size, int64_t available, int64_t main_need,
                      const std::vector<Segment>& segments) const {
        if (!clone) return true;
        if (main_need < 0) return false;
        available -= main_need + prefix_pages(tokens, page_size);
        for (size_t i = 1; i < segments.size(); ++i)
            available -= prefix_pages(segments[i].n, page_size);
        return available >= 0;
    }
};

struct SharedKvMainUse {
    explicit SharedKvMainUse(bool& in_use) : flag(in_use) { flag = true; }
    ~SharedKvMainUse() { flag = false; }
    SharedKvMainUse(const SharedKvMainUse&) = delete;
    SharedKvMainUse& operator=(const SharedKvMainUse&) = delete;
private:
    bool& flag;
};

/// Slot snapshot passed to pure-CPU LRU idle-slot eviction & active-victim planners.
struct SharedKvSlotEvictCandidate {
    int slot = -1;
    bool active = false;
    bool cached = false;
    bool protected_slot = false;
    uint64_t last_used = 0;
    int64_t held_pages = 0;
    int64_t need_pages = 0;
    int64_t exclusive_pages = 0;
};

inline std::vector<int> shared_kv_pick_evict_order(const std::vector<SharedKvSlotEvictCandidate>& candidates,
                                                   int prefer_slot = -1) {
    std::vector<SharedKvSlotEvictCandidate> eligible;
    eligible.reserve(candidates.size());
    for (const SharedKvSlotEvictCandidate& c : candidates) {
        if (c.slot < 0 || c.active || c.protected_slot || c.held_pages <= 0) continue;
        eligible.push_back(c);
    }
    std::sort(eligible.begin(), eligible.end(),
              [prefer_slot](const SharedKvSlotEvictCandidate& a, const SharedKvSlotEvictCandidate& b) {
                  if (a.cached != b.cached) return !a.cached;
                  const bool pa = (prefer_slot >= 0 && a.slot == prefer_slot);
                  const bool pb = (prefer_slot >= 0 && b.slot == prefer_slot);
                  if (pa != pb) return pa;
                  if (a.last_used != b.last_used) return a.last_used < b.last_used;
                  if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
                  return a.slot < b.slot;
              });
    std::vector<int> order;
    order.reserve(eligible.size());
    for (const SharedKvSlotEvictCandidate& c : eligible) order.push_back(c.slot);
    return order;
}

inline bool shared_kv_retry_without_drafts(int rows, int active, int64_t deficit, bool raced_oom) {
    return rows > active && (deficit > 0 || raced_oom);
}

inline int shared_kv_pick_active_victim(const std::vector<SharedKvSlotEvictCandidate>& candidates,
                                        int64_t deficit = 0) {
    const SharedKvSlotEvictCandidate* best = nullptr;
    auto better = [deficit](const SharedKvSlotEvictCandidate& a, const SharedKvSlotEvictCandidate& b) {
        const bool a_need = a.need_pages > 0;
        const bool b_need = b.need_pages > 0;
        if (a_need != b_need) return a_need;
        if (deficit > 0) {
            const bool a_solves = (a.need_pages + a.exclusive_pages) >= deficit;
            const bool b_solves = (b.need_pages + b.exclusive_pages) >= deficit;
            if (a_solves != b_solves) return a_solves;
        }
        if (a.need_pages != b.need_pages) return a.need_pages > b.need_pages;
        const bool a_excl = a.exclusive_pages > 0;
        const bool b_excl = b.exclusive_pages > 0;
        if (a_excl != b_excl) return a_excl;
        if (a.last_used != b.last_used) return a.last_used > b.last_used;
        if (a.exclusive_pages != b.exclusive_pages) return a.exclusive_pages > b.exclusive_pages;
        if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
        return a.slot > b.slot;
    };
    for (const SharedKvSlotEvictCandidate& c : candidates) {
        if (c.slot < 0 || !c.active) continue;
        if (c.need_pages <= 0 && c.exclusive_pages <= 0 && c.held_pages <= 0) continue;
        if (best == nullptr || better(c, *best)) best = &c;
    }
    return best != nullptr ? best->slot : -1;
}

template<class Snapshot>
inline int shared_kv_pick_window_victim(const int* rows, int count, int64_t deficit, Snapshot snapshot) {
    std::vector<SharedKvSlotEvictCandidate> owners;
    for (int t = 0; t < count;) {
        const int first = t, b = rows[t];
        while (t < count && rows[t] == b) ++t;
        const auto c = snapshot(b, first, t - first);
        if (c.active && c.need_pages > 0) owners.push_back(c);
    }
    return shared_kv_pick_active_victim(owners, deficit);
}

template<class Trim>
inline void shared_kv_trim_proposals(const int* rows, const int64_t* pos, int count, Trim trim) {
    for (int t = 0; t < count;) {
        const int first = t, b = rows[t];
        while (t < count && rows[t] == b) ++t;
        if (t - first > 1) trim(b, pos[first] + 1);
    }
}

inline bool shared_kv_is_pool_oom_error(const std::string& err) {
    return err.find("shared_kv_pool: out of physical pages") != std::string::npos ||
           err.find("shared_kv_pool: clone_prefix out of physical pages") != std::string::npos;
}

/// Default cell capacity for SharedKvArena.
/// Under Strata-AGX (`agx_opt = true`, STRATA_Q4_OPT), preserves the 8,388,608-cell (2,097,152-page)
/// cap so `--batch 16 --max-context 524288` allocates full 10,240 / 15,360 MiB arenas even with CoW on.
/// Under upstream (`agx_opt = false`, flash_next), preserves upstream #9057's 2x/4x multiplier.
inline int64_t shared_kv_default_pool_cells(int64_t batch, int64_t max_context, int64_t env_cells,
                                            bool prefix_cow, bool agx_opt) {
    if (max_context <= 0) return 0;
    if (env_cells > 0) return std::max<int64_t>(env_cells, max_context);
    const int64_t slots = std::max<int64_t>(batch + 1, 1);
    if (agx_opt) {
        return std::min<int64_t>(slots * max_context, 8388608LL);
    }
    const int64_t mult = prefix_cow ? 2 : std::min<int64_t>(slots, 4);
    return std::min<int64_t>(slots * max_context, max_context * mult);
}

/// Net physical VRAM saved by SharedKvPool across main + `n_slots` batch sessions minus the stage arena.
/// Rounds each independent `cudaMalloc` up to CUDA's 2 MiB physical allocation granularity so W8 parity
/// accounting (`parity_kW8`) matches actual `cudaMemGetInfo` deltas when per-session page-table sharing
/// crosses a 2 MiB boundary.
inline int64_t shared_kv_cuda_vram_saved_bytes(uint64_t base_main, uint64_t opt_main,
                                               uint64_t base_slot, uint64_t opt_slot,
                                               int64_t n_slots, uint64_t arena_bytes,
                                               uint64_t alloc_granularity = (2ULL << 20)) {
    auto round_up = [alloc_granularity](uint64_t b) -> uint64_t {
        if (alloc_granularity <= 1 || b == 0) return b;
        return ((b + alloc_granularity - 1) / alloc_granularity) * alloc_granularity;
    };
    const uint64_t bm = round_up(base_main);
    const uint64_t om = round_up(opt_main);
    const uint64_t bs = round_up(base_slot);
    const uint64_t os = round_up(opt_slot);
    const uint64_t ar = round_up(arena_bytes);
    const int64_t dm = (bm >= om) ? (int64_t) (bm - om) : -(int64_t) (om - bm);
    const int64_t ds = (bs >= os) ? (int64_t) (bs - os) : -(int64_t) (os - bs);
    return dm + n_slots * ds - (int64_t) ar;
}

}  // namespace strata::core
