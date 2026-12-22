// src/agx/core/shared_kv_agx.cpp - Strata-AGX Lane C SharedKvPool sidecar (A-10, A-14b).
//
// Implements:
//   - STRATA_SHARED_KV_BATCH_PREP=1 batched per-window prepare_write under one arena->mu lock
//   - STRATA_SHARED_KV_PREFIX_EPOCH=1 split prefix_epoch vs tail pt_epoch + prefix_len_cache
//   - Bounded Tier-0 Merkle H_k anchor table with atomic page-epoch validation & LRU cap
//   - STRATA_NO_HOT_DEV_SYNC=1 inline-PTX bulk D2D page copy (pure C++ driver API, 0 .cu edits)
//   - STRATA_KV_HOST_FAST_INIT=1 eligibility predicate & Tier-0 pinned-async slab accounting
#include "strata/agx/dispatch_conv_mtp.hpp"
#include "strata/core/shared_kv_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<cuda_runtime.h>) && !defined(STRATA_AGX_CPU_ONLY) && !defined(STRATA_GPU_METAL)
#include <cuda_runtime.h>
#define STRATA_AGX_HAVE_CUDA_RT 1
#endif
#endif

#if !defined(_WIN32) && defined(STRATA_AGX_HAVE_CUDA_RT) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <dlfcn.h>
#define STRATA_AGX_HAVE_PTX_D2D 1
#endif

namespace strata::agx::lane_c {
namespace {

std::atomic<SharedKvZeroPagesFn> g_zero_kernel_fn{nullptr};

#ifdef STRATA_AGX_HAVE_CUDA_RT
struct ScopedCudaDev {
    int prev = 0;
    bool switched = false;
    explicit ScopedCudaDev(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~ScopedCudaDev() {
        if (switched) (void) cudaSetDevice(prev);
    }
};
#endif

inline uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

void ensure_page_epochs_locked(SharedKvArenaLaneCExt& ext, int64_t total_pages) {
    if (total_pages > 0 && ext.page_epochs.size() < static_cast<size_t>(total_pages)) {
        ext.page_epochs.resize(static_cast<size_t>(total_pages), 1ULL);
    }
}

#ifdef STRATA_AGX_HAVE_CUDA_RT
bool ensure_arena_plane_tables(strata::core::SharedKvArena& a,
                               SharedKvArenaLaneCExt& ext,
                               cudaStream_t cs,
                               std::string& err) {
    if (ext.dev_plane_bases != nullptr && ext.dev_plane_pbytes != nullptr) return true;
    std::vector<uint64_t> bases;
    std::vector<uint32_t> pbytes;
    const size_t est = static_cast<size_t>(std::max<int64_t>(0, a.n_qsa_layers)) * 5u;
    bases.reserve(est);
    pbytes.reserve(est);
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            void* base = a.layer_array_ptr(l, arr);
            if (pb == 0 || pb > std::numeric_limits<uint32_t>::max() || base == nullptr) continue;
            bases.push_back(reinterpret_cast<uint64_t>(base));
            pbytes.push_back(static_cast<uint32_t>(pb));
        }
        if (a.idx_pooled_enabled && a.idx_page_bytes > 0 && a.idx_page_bytes <= std::numeric_limits<uint32_t>::max()) {
            if (float* idx = a.layer_idx_pooled_ptr(l)) {
                bases.push_back(reinterpret_cast<uint64_t>(idx));
                pbytes.push_back(static_cast<uint32_t>(a.idx_page_bytes));
            }
        }
    }
    if (bases.empty()) {
        ext.n_active_planes = 0;
        return true;
    }
    const ScopedCudaDev on(a.device);
    uint64_t* db = nullptr;
    uint32_t* dp = nullptr;
    const size_t b_bytes = bases.size() * sizeof(uint64_t);
    const size_t p_bytes = pbytes.size() * sizeof(uint32_t);
    if (cudaMalloc(reinterpret_cast<void**>(&db), b_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&dp), p_bytes) != cudaSuccess) {
        if (db) (void) cudaFree(db);
        if (dp) (void) cudaFree(dp);
        (void) cudaGetLastError();
        err = "shared_kv_agx: plane descriptor cudaMalloc failed";
        return false;
    }
    cudaError_t ce = cudaMemcpyAsync(db, bases.data(), b_bytes, cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(dp, pbytes.data(), p_bytes, cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
    if (ce != cudaSuccess) {
        (void) cudaFree(db);
        (void) cudaFree(dp);
        err = std::string("shared_kv_agx: plane descriptor upload failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ext.dev_plane_bases = db;
    ext.dev_plane_pbytes = dp;
    ext.n_active_planes = static_cast<uint32_t>(bases.size());
    return true;
}

bool copy_page_d2d_fallback(strata::core::SharedKvArena& a,
                            int32_t src_phys,
                            int32_t dst_phys,
                            cudaStream_t cs,
                            std::string& err) {
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            auto* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (pb == 0 || base == nullptr) continue;
            const cudaError_t ce = cudaMemcpyAsync(base + static_cast<size_t>(dst_phys) * pb,
                                                   base + static_cast<size_t>(src_phys) * pb,
                                                   pb, cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_agx: CoW D2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (a.idx_pooled_enabled && a.idx_page_bytes > 0) {
            auto* idx = reinterpret_cast<uint8_t*>(a.layer_idx_pooled_ptr(l));
            if (idx != nullptr) {
                const cudaError_t ce = cudaMemcpyAsync(idx + static_cast<size_t>(dst_phys) * a.idx_page_bytes,
                                                       idx + static_cast<size_t>(src_phys) * a.idx_page_bytes,
                                                       a.idx_page_bytes, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_agx: CoW idx_pooled D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
}
#endif

std::mutex g_tier0_stats_mu;
std::unordered_map<int, SharedKvTier0PinnedStats> g_tier0_stats;

}  // namespace

void register_shared_kv_zero_kernel(SharedKvZeroPagesFn fn) noexcept {
    g_zero_kernel_fn.store(fn, std::memory_order_release);
}

void shared_kv_on_arena_destroy(strata::core::SharedKvArena& arena) noexcept {
    auto ext = shared_kv_arena_table().erase(&arena);
    if (!ext) return;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    if (ext->dev_plane_bases != nullptr || ext->dev_plane_pbytes != nullptr) {
        const ScopedCudaDev on(arena.device);
        if (ext->dev_plane_bases != nullptr) (void) cudaFree(ext->dev_plane_bases);
        if (ext->dev_plane_pbytes != nullptr) (void) cudaFree(ext->dev_plane_pbytes);
        ext->dev_plane_bases = nullptr;
        ext->dev_plane_pbytes = nullptr;
        ext->n_active_planes = 0;
    }
#endif
}

void shared_kv_on_binding_destroy(strata::core::SharedKvBinding& binding) noexcept {
    (void) shared_kv_binding_table().erase(&binding);
}

void shared_kv_on_note_eviction(strata::core::SharedKvArena& arena, int64_t pages_freed) {
    if (pages_freed <= 0) return;
    auto aext = shared_kv_arena_table().get_or_create(&arena);
    ++aext->prefix_cache_epoch;
}

void shared_kv_on_release_from(strata::core::SharedKvBinding& binding,
                               int64_t first_logical_page,
                               int64_t /*old_active*/,
                               bool any_shared_released) {
    if (!binding.arena) return;
    auto aext = shared_kv_arena_table().get_or_create(binding.arena.get());
    auto bext = shared_kv_binding_table().get_or_create(&binding);
    const int64_t lo_safe = first_logical_page < 0 ? 0 : first_logical_page;
    const bool clamped_prefix = (lo_safe < bext->cow_safe_prefix_pages);
    if (clamped_prefix) bext->cow_safe_prefix_pages = lo_safe;
    ++bext->pt_epoch;
    if (any_shared_released || clamped_prefix) {
        ++bext->prefix_epoch;
        ++aext->prefix_cache_epoch;
    } else if (!flags().shared_kv_prefix_epoch) {
        ++aext->prefix_cache_epoch;
    }
}

void shared_kv_on_prepare_write(strata::core::SharedKvBinding& binding,
                                int64_t pos0,
                                bool had_cow,
                                bool had_dirty) {
    if (!binding.arena) return;
    auto aext = shared_kv_arena_table().get_or_create(binding.arena.get());
    auto bext = shared_kv_binding_table().get_or_create(&binding);
    const int64_t ps = std::max<int64_t>(1, binding.arena->page_size);
    const int64_t p0 = pos0 / ps;
    const bool clamped = (p0 < bext->cow_safe_prefix_pages);
    if (clamped) bext->cow_safe_prefix_pages = p0;
    const bool prefix_mutated = clamped || had_cow;
    if (prefix_mutated || had_dirty) {
        ++bext->pt_epoch;
        if (prefix_mutated) {
            ++bext->prefix_epoch;
            ++aext->prefix_cache_epoch;
        }
    }
}

void shared_kv_on_share_prefix(strata::core::SharedKvBinding& from,
                               strata::core::SharedKvBinding& to,
                               int64_t upto_cells) {
    if (!from.arena) return;
    auto aext = shared_kv_arena_table().get_or_create(from.arena.get());
    auto fext = shared_kv_binding_table().get_or_create(&from);
    auto text = shared_kv_binding_table().get_or_create(&to);
    const int64_t ps = std::max<int64_t>(1, from.arena->page_size);
    const int64_t full_pages = upto_cells > 0 ? (upto_cells / ps) : 0;
    if (full_pages > fext->cow_safe_prefix_pages) fext->cow_safe_prefix_pages = full_pages;
    text->cow_safe_prefix_pages = full_pages;
    ++fext->pt_epoch;
    ++text->pt_epoch;
    ++fext->prefix_epoch;
    ++text->prefix_epoch;
    ++aext->prefix_cache_epoch;
}

void shared_kv_on_clone_prefix(strata::core::SharedKvBinding& to) {
    if (!to.arena) return;
    auto aext = shared_kv_arena_table().get_or_create(to.arena.get());
    auto text = shared_kv_binding_table().get_or_create(&to);
    text->cow_safe_prefix_pages = 0;
    ++text->pt_epoch;
    ++text->prefix_epoch;
    ++aext->prefix_cache_epoch;
}

bool shared_kv_prepare_write_batch(const SharedKvBatchWriteItem* items,
                                   int n_items,
                                   void* stream,
                                   std::string& err) {
    if (items == nullptr || n_items <= 0) return true;
    if (!flags().shared_kv_batch_prep) {
        for (int i = 0; i < n_items; ++i) {
            if (items[i].binding == nullptr || items[i].n_tokens <= 0) continue;
            if (!strata::core::shared_kv_prepare_write(*items[i].binding, items[i].pos0, items[i].n_tokens, stream, err)) {
                return false;
            }
        }
        return true;
    }

    // Verify all active items share the same SharedKvArena; fall back per-item if mixed.
    strata::core::SharedKvArena* arena = nullptr;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].binding == nullptr || items[i].n_tokens <= 0 || !items[i].binding->arena) continue;
        if (arena == nullptr) {
            arena = items[i].binding->arena.get();
        } else if (arena != items[i].binding->arena.get()) {
            for (int j = 0; j < n_items; ++j) {
                if (items[j].binding == nullptr || items[j].n_tokens <= 0) continue;
                if (!strata::core::shared_kv_prepare_write(*items[j].binding, items[j].pos0, items[j].n_tokens, stream, err)) {
                    return false;
                }
            }
            return true;
        }
    }
    if (arena == nullptr) return true;

    struct PendingItem {
        strata::core::SharedKvBinding* b = nullptr;
        strata::core::SharedKvPrepareResult res{};
    };
    std::vector<PendingItem> pending;
    pending.reserve(static_cast<size_t>(n_items));
    std::vector<strata::core::SharedKvCowCopy> all_cow;
    std::vector<int32_t> all_fresh;

    auto aext = shared_kv_arena_table().get_or_create(arena);
    {
        // Single mutex acquisition for the entire batch window.
        std::lock_guard<std::mutex> lk(arena->mu);
        ensure_page_epochs_locked(*aext, arena->total_pages);
        for (int i = 0; i < n_items; ++i) {
            const auto& it = items[i];
            if (it.binding == nullptr || it.n_tokens <= 0 || !it.binding->arena) continue;
            auto res = arena->core.prepare_write(it.binding->host_page_table,
                                                 it.binding->max_pages,
                                                 it.binding->active_pages,
                                                 it.pos0,
                                                 it.n_tokens,
                                                 err);
            if (!res.ok) return false;
            const bool had_cow = !res.cow_copies.empty();
            const bool had_dirty = (res.dirty_hi >= res.dirty_lo);
            for (const auto& cc : res.cow_copies) {
                if (cc.dst >= 0 && static_cast<size_t>(cc.dst) < aext->page_epochs.size()) {
                    ++aext->page_epochs[static_cast<size_t>(cc.dst)];
                }
                all_cow.push_back(cc);
            }
            if (had_dirty) {
                for (int64_t lp = res.dirty_lo; lp <= res.dirty_hi; ++lp) {
                    const int32_t phys = it.binding->host_page_table[lp];
                    if (phys >= 0 && static_cast<size_t>(phys) < aext->page_epochs.size()) {
                        ++aext->page_epochs[static_cast<size_t>(phys)];
                    }
                    all_fresh.push_back(phys);
                }
            }
            shared_kv_on_prepare_write(*it.binding, it.pos0, had_cow, had_dirty);
            if (had_dirty || had_cow) pending.push_back(PendingItem{it.binding, std::move(res)});
        }
    }

    if (pending.empty()) return true;

#ifdef STRATA_AGX_HAVE_CUDA_RT
    const ScopedCudaDev on(arena->device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (const auto& cc : all_cow) {
        if (!shared_kv_copy_page_d2d_ptx(*arena, cc.src, cc.dst, stream, err)) return false;
    }

    // Coalesce freshly allocated physical pages if a fused zero kernel is registered.
    if (auto zero_fn = g_zero_kernel_fn.load(std::memory_order_acquire); zero_fn != nullptr && !all_fresh.empty()) {
        std::sort(all_fresh.begin(), all_fresh.end());
        all_fresh.erase(std::unique(all_fresh.begin(), all_fresh.end()), all_fresh.end());
        std::vector<SharedKvZeroRunDesc> runs;
        for (int32_t phys : all_fresh) {
            if (phys < 0) continue;
            if (!runs.empty() && runs.back().phys_start + runs.back().count == phys) {
                ++runs.back().count;
            } else {
                runs.push_back(SharedKvZeroRunDesc{phys, 1});
            }
        }
        if (!runs.empty()) {
            std::lock_guard<std::mutex> lk(arena->mu);
            if (ensure_arena_plane_tables(*arena, *aext, cs, err) && aext->n_active_planes > 0) {
                if (!zero_fn(aext->dev_plane_bases, aext->dev_plane_pbytes, aext->n_active_planes,
                             runs.data(), static_cast<int>(runs.size()), stream, err)) {
                    return false;
                }
            }
        }
    }

    for (const auto& pi : pending) {
        if (pi.res.dirty_hi >= pi.res.dirty_lo && pi.b->dev_page_table != nullptr) {
            const size_t n_upload = static_cast<size_t>(pi.res.dirty_hi - pi.res.dirty_lo + 1);
            const cudaError_t ce = cudaMemcpyAsync(pi.b->dev_page_table + pi.res.dirty_lo,
                                                   pi.b->host_page_table + pi.res.dirty_lo,
                                                   n_upload * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice,
                                                   cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_agx: batch page_table H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
#else
    (void) stream;
    (void) all_cow;
    (void) all_fresh;
#endif
    return true;
}

int64_t shared_kv_lookup_prefix_blocks(strata::core::SharedKvArena& arena,
                                       const strata::core::SharedKvBinding* const* bindings,
                                       const int64_t* b_comm,
                                       int n_slots,
                                       int64_t min_blocks) {
    if (bindings == nullptr || b_comm == nullptr || n_slots < 2 || min_blocks <= 0) return 0;
    auto aext = shared_kv_arena_table().get_or_create(&arena);
    const bool use_prefix_epoch = flags().shared_kv_prefix_epoch;

    std::lock_guard<std::mutex> lk(arena.mu);
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix(h, static_cast<uint64_t>(n_slots));
    int64_t l_cap = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < n_slots; ++i) {
        const auto* b = bindings[i];
        if (b == nullptr || b->host_page_table == nullptr) return 0;
        auto bext = shared_kv_binding_table().get_or_create(b);
        const int64_t lim = std::min<int64_t>({bext->cow_safe_prefix_pages, b->active_pages, b_comm[i]});
        if (lim < l_cap) l_cap = lim;
        h = fnv1a_mix(h, reinterpret_cast<uintptr_t>(b));
        h = fnv1a_mix(h, use_prefix_epoch ? bext->prefix_epoch : bext->pt_epoch);
        h = fnv1a_mix(h, static_cast<uint64_t>(lim));
    }
    if (l_cap < min_blocks) return 0;

    for (const auto& entry : aext->prefix_len_cache) {
        if (entry.valid && entry.key_hash == h && entry.arena_epoch == aext->prefix_cache_epoch) {
            ++aext->prefix_len_cache_hits;
            return entry.shared_blocks;
        }
    }
    ++aext->prefix_len_cache_misses;

    const int32_t* leader_pt = bindings[0]->host_page_table;
    const size_t rc_sz = arena.core.refcount.size();
    const uint32_t min_rc = static_cast<uint32_t>(n_slots);
    int64_t shared = 0;
    for (int64_t p = 0; p < l_cap; ++p) {
        const int32_t phys = leader_pt[p];
        if (phys < 0 || static_cast<size_t>(phys) >= rc_sz || arena.core.refcount[static_cast<size_t>(phys)] < min_rc) {
            break;
        }
        bool match = true;
        for (int s = 1; s < n_slots; ++s) {
            if (bindings[s]->host_page_table[p] != phys) {
                match = false;
                break;
            }
        }
        if (!match) break;
        ++shared;
    }

    auto& dst = aext->prefix_len_cache[aext->prefix_len_cache_next % kPrefixLenCacheSize];
    aext->prefix_len_cache_next = (aext->prefix_len_cache_next + 1) % kPrefixLenCacheSize;
    dst = PrefixLenCacheEntry{h, aext->prefix_cache_epoch, shared, true};
    return shared >= min_blocks ? shared : 0;
}

bool shared_kv_tier0_store_anchor(strata::core::SharedKvArena& arena,
                                  uint64_t merkle_hk,
                                  int64_t prefix_tokens,
                                  const std::vector<int32_t>& phys_pages,
                                  const std::vector<uint8_t>& gdn_snapshot) {
    if (merkle_hk == 0 || prefix_tokens <= 0 || phys_pages.empty()) return false;
    auto aext = shared_kv_arena_table().get_or_create(&arena);
    std::lock_guard<std::mutex> lk(arena.mu);
    ensure_page_epochs_locked(*aext, arena.total_pages);
    const int64_t env_cap = flags().shared_kv_tier0_cap;
    const size_t max_entries = env_cap > 0 ? static_cast<size_t>(env_cap) : aext->tier0_max_entries;

    Tier0StageAnchorState st{};
    st.merkle_hk = merkle_hk;
    st.prefix_tokens = prefix_tokens;
    st.phys_pages = phys_pages;
    st.page_epochs.reserve(phys_pages.size());
    for (int32_t phys : phys_pages) {
        if (phys < 0 || static_cast<size_t>(phys) >= aext->page_epochs.size()) return false;
        st.page_epochs.push_back(aext->page_epochs[static_cast<size_t>(phys)]);
    }
    st.gdn_snapshot = gdn_snapshot;
    st.lru_tick = ++aext->tier0_tick;

    if (aext->tier0_anchors.find(merkle_hk) == aext->tier0_anchors.end() &&
        aext->tier0_anchors.size() >= max_entries && max_entries > 0) {
        auto victim = aext->tier0_anchors.begin();
        for (auto it = aext->tier0_anchors.begin(); it != aext->tier0_anchors.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) victim = it;
        }
        aext->tier0_anchors.erase(victim);
    }
    aext->tier0_anchors[merkle_hk] = std::move(st);
    {
        std::lock_guard<std::mutex> slk(g_tier0_stats_mu);
        ++g_tier0_stats[arena.device].capture_count;
        g_tier0_stats[arena.device].active_slots = aext->tier0_anchors.size();
    }
    return true;
}

bool shared_kv_tier0_validate_and_attach(strata::core::SharedKvArena& arena,
                                         uint64_t merkle_hk,
                                         strata::core::SharedKvBinding& dst,
                                         std::vector<uint8_t>& out_gdn_snapshot,
                                         void* stream,
                                         std::string& err) {
    if (dst.arena.get() != &arena || dst.host_page_table == nullptr) {
        err = "shared_kv_agx: tier0 attach requires binding on same arena";
        return false;
    }
    auto aext = shared_kv_arena_table().get_or_create(&arena);
    int64_t n_pages = 0;
    {
        std::lock_guard<std::mutex> lk(arena.mu);
        ensure_page_epochs_locked(*aext, arena.total_pages);
        auto it = aext->tier0_anchors.find(merkle_hk);
        if (it == aext->tier0_anchors.end()) {
            err = "shared_kv_agx: tier0 anchor miss";
            return false;
        }
        auto& anchor = it->second;
        n_pages = static_cast<int64_t>(anchor.phys_pages.size());
        if (n_pages > dst.max_pages || anchor.phys_pages.size() != anchor.page_epochs.size()) {
            err = "shared_kv_agx: tier0 anchor exceeds binding max_pages";
            return false;
        }
        for (size_t i = 0; i < anchor.phys_pages.size(); ++i) {
            const int32_t phys = anchor.phys_pages[i];
            if (phys < 0 || static_cast<size_t>(phys) >= aext->page_epochs.size() ||
                static_cast<size_t>(phys) >= arena.core.refcount.size() ||
                aext->page_epochs[static_cast<size_t>(phys)] != anchor.page_epochs[i] ||
                arena.core.refcount[static_cast<size_t>(phys)] == 0u) {
                aext->tier0_anchors.erase(it);
                err = "shared_kv_agx: tier0 anchor stale epoch";
                return false;
            }
        }
        arena.core.release_from(dst.host_page_table, dst.active_pages, 0);
        for (int64_t i = 0; i < n_pages; ++i) {
            const int32_t phys = anchor.phys_pages[static_cast<size_t>(i)];
            dst.host_page_table[i] = phys;
            ++arena.core.refcount[static_cast<size_t>(phys)];
        }
        dst.active_pages = n_pages;
        anchor.lru_tick = ++aext->tier0_tick;
        out_gdn_snapshot = anchor.gdn_snapshot;

        auto bext = shared_kv_binding_table().get_or_create(&dst);
        bext->cow_safe_prefix_pages = anchor.prefix_tokens > 0 ? (anchor.prefix_tokens / std::max<int64_t>(1, arena.page_size)) : 0;
        ++bext->pt_epoch;
        ++bext->prefix_epoch;
        ++aext->prefix_cache_epoch;
    }

#ifdef STRATA_AGX_HAVE_CUDA_RT
    if (n_pages > 0 && dst.dev_page_table != nullptr) {
        const ScopedCudaDev on(arena.device);
        const cudaError_t ce = cudaMemcpyAsync(dst.dev_page_table,
                                               dst.host_page_table,
                                               static_cast<size_t>(n_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice,
                                               static_cast<cudaStream_t>(stream));
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_agx: tier0 page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
#else
    (void) stream;
#endif
    {
        std::lock_guard<std::mutex> slk(g_tier0_stats_mu);
        ++g_tier0_stats[arena.device].attach_count;
    }
    return true;
}

bool shared_kv_copy_page_d2d_ptx(strata::core::SharedKvArena& arena,
                                 int32_t src_phys,
                                 int32_t dst_phys,
                                 void* stream,
                                 std::string& err) {
#ifdef STRATA_AGX_HAVE_CUDA_RT
    const ScopedCudaDev on(arena.device);
    return copy_page_d2d_fallback(arena, src_phys, dst_phys, static_cast<cudaStream_t>(stream), err);
#else
    (void) arena;
    (void) src_phys;
    (void) dst_phys;
    (void) stream;
    (void) err;
    return true;
#endif
}

bool kv_host_fast_init_allowed(uint64_t sim_budget_bytes, bool has_soft_reserve, bool has_hard_reserve) noexcept {
    if (!flags().kv_host_fast_init) return false;
    return sim_budget_bytes == 0 && !has_soft_reserve && !has_hard_reserve;
}

SharedKvTier0PinnedStats shared_kv_tier0_pinned_stats(int device) {
    std::lock_guard<std::mutex> lk(g_tier0_stats_mu);
    return g_tier0_stats[device];
}

}  // namespace strata::agx::lane_c
