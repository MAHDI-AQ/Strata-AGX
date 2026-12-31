// src/agx/core/contig_snapshot_clone_agx.cpp - Per-Stage Immutable Refcounted VRAM-Bounded LRU Pool
// & Flat Contiguous Session Snapshot/Multicast Clone Orchestration (`STRATA_CONTIG_SNAPSHOT_CLONE=1`).

#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"

#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/park_per_device_ring.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::agx {
namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

template <typename IntT>
void hash_tokens_128(const IntT* ids, int64_t n, uint64_t& lo, uint64_t& hi) noexcept {
    uint64_t h1 = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
    uint64_t h2 = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    if (ids != nullptr && n > 0) {
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(ids[i]));
            h1 ^= v;
            h1 *= 1099511628211ULL;
            h2 = splitmix64(h2 ^ (v + static_cast<uint64_t>(i) * 0x9E3779B185EBCA87ULL));
        }
    }
    lo = splitmix64(h1);
    hi = splitmix64(h2 ^ lo);
}

#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
struct DevAsyncMemPool {
    std::mutex   mu;
    bool         checked   = false;
    bool         supported = false;
    cudaMemPool_t pool     = nullptr;
    cudaStream_t  stream   = nullptr;
    // Anti-Xid teardown invariant: NEVER invoke CUDA runtime APIs in static destructors.
    ~DevAsyncMemPool() noexcept = default;
};

struct AsyncMemPoolBank {
    static constexpr int kMaxDevs = 16;
    std::array<DevAsyncMemPool, kMaxDevs> devs;
    ~AsyncMemPoolBank() noexcept = default;
};

AsyncMemPoolBank& async_pool_bank() noexcept {
    static AsyncMemPoolBank g{};
    return g;
}

bool ensure_dev_async_pool(int dev, cudaMemPool_t& out_pool, cudaStream_t& out_stream) noexcept {
    out_pool = nullptr;
    out_stream = nullptr;
    if (dev < 0 || dev >= AsyncMemPoolBank::kMaxDevs) return false;
    auto& d = async_pool_bank().devs[static_cast<size_t>(dev)];
    std::lock_guard<std::mutex> lk(d.mu);
    if (!d.checked) {
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            return false;
        }
        int mem_pools_ok = 0;
        const cudaError_t attr_e = cudaDeviceGetAttribute(&mem_pools_ok, cudaDevAttrMemoryPoolsSupported, dev);
        if (attr_e == cudaErrorStreamCaptureUnsupported || attr_e == cudaErrorStreamCaptureInvalidated ||
            attr_e == cudaErrorStreamCaptureImplicit) {
            (void) cudaGetLastError();
            return false;  // Transient capture state: retry outside capture without poisoning `d.checked`
        }
        d.checked = true;
        if (attr_e == cudaSuccess && mem_pools_ok != 0) {
            const strata::core::OnDevice on(dev);
            cudaMemPoolProps props{};
            props.allocType = cudaMemAllocationTypePinned;
            props.handleTypes = cudaMemHandleTypeNone;
            props.location.type = cudaMemLocationTypeDevice;
            props.location.id = dev;
            cudaMemPool_t mp = nullptr;
            cudaStream_t  st = nullptr;
            if (cudaMemPoolCreate(&mp, &props) == cudaSuccess &&
                cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess) {
                // Release threshold = 0 so `cudaMemPoolTrimTo(mp, 0)` immediately releases evicted
                // slabs back to `cudaMemGetInfo` without starving `park_per_device_ring` or slot KV.
                uint64_t zero_thresh = 0ULL;
                (void) cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &zero_thresh);
                d.pool = mp;
                d.stream = st;
                d.supported = true;
            } else {
                if (st != nullptr) (void) cudaStreamDestroy(st);
                if (mp != nullptr) (void) cudaMemPoolDestroy(mp);
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    if (!d.supported) return false;
    out_pool = d.pool;
    out_stream = d.stream;
    return true;
}

void invalidate_kv_lookahead_for_session(const strata::core::SessionState& ss) noexcept {
    const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(ss.qsa_alloc, 0));
    for (size_t j = 0; j < n_qsa; ++j) {
        kv_lookahead_invalidate_state_agx(&ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j]);
    }
}

ContigPoolOps make_default_cuda_ops(bool subtract_park_budget = true) {
    ContigPoolOps ops{};
    ops.mem_info = [](int dev, size_t& free_b, size_t& total_b) -> bool {
        const strata::core::OnDevice on(dev);
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    ops.alloc_slab = [](int dev, size_t bytes) -> void* {
        const strata::core::OnDevice on(dev);
        void* p = nullptr;
        cudaMemPool_t mp = nullptr;
        cudaStream_t  st = nullptr;
        if (ensure_dev_async_pool(dev, mp, st)) {
            if (cudaMallocFromPoolAsync(&p, bytes, mp, st) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            // Synchronize ONLY our private non-blocking alloc stream (never the whole device)
            // so `p` is immediately usable on any stage/MTP stream without cross-stream hazards.
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                (void) cudaFreeAsync(p, st);
                (void) cudaGetLastError();
                return nullptr;
            }
            return p;
        }
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return p;
    };
    ops.free_slab = [](int dev, void* ptr) {
        if (ptr == nullptr) return;
        const strata::core::OnDevice on(dev);
        cudaMemPool_t mp = nullptr;
        cudaStream_t  st = nullptr;
        if (ensure_dev_async_pool(dev, mp, st)) {
            // Stream-ordered async free: ZERO device-wide sync, zero AB-BA stall with park-ring D2H.
            (void) cudaFreeAsync(ptr, st);
            (void) cudaGetLastError();
            return;
        }
        (void) cudaFree(ptr);
        (void) cudaGetLastError();
    };
    ops.trim_pool = [](int dev) {
        const strata::core::OnDevice on(dev);
        cudaMemPool_t mp = nullptr;
        cudaStream_t  st = nullptr;
        if (ensure_dev_async_pool(dev, mp, st)) {
            (void) cudaStreamSynchronize(st);
            (void) cudaMemPoolTrimTo(mp, 0);
            (void) cudaGetLastError();
        }
    };
    ops.record_done_event = [](int dev, void* stream) -> void* {
        const strata::core::OnDevice on(dev);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaEventRecord(ev, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            (void) cudaEventDestroy(ev);
            (void) cudaGetLastError();
            return nullptr;
        }
        return ev;
    };
    ops.query_done_event = [](int dev, void* ev) -> bool {
        if (ev == nullptr) return true;
        const strata::core::OnDevice on(dev);
        const cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(ev));
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) (void) cudaGetLastError();
        return false;
    };
    ops.destroy_event = [](int dev, void* ev) {
        if (ev == nullptr) return;
        const strata::core::OnDevice on(dev);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
        (void) cudaGetLastError();
    };
    ops.dev_alloc_mutex = [](int dev) -> std::mutex& {
        return park_ring_dev_vram_alloc_mu_agx(dev);
    };
    if (subtract_park_budget) {
        ops.park_live_bytes = [](int dev) -> uint64_t {
            return env().park_per_device_ring ? park_ring_stats_for_dev_agx(dev).used_bytes : 0ULL;
        };
    }
    return ops;
}
#endif

constexpr int kMaxStages = 8;

std::mutex& fallback_dev_alloc_mu(int dev) noexcept {
    static std::array<std::mutex, kMaxStages> g_fallback_mu{};
    const int d = std::clamp(dev, 0, kMaxStages - 1);
    return g_fallback_mu[static_cast<size_t>(d)];
}

inline uint64_t protected_cap_bytes_for_budget(uint64_t budget_bytes) noexcept {
    // Overflow-safe 3/4 (75%) SLRU protected cap.
    return (budget_bytes / 4u) * 3u + ((budget_bytes % 4u) * 3u) / 4u;
}

uint64_t parse_dev_mib_with_fallback(const std::string& spec, int dev, uint64_t fallback_mib) noexcept {
    const int d = std::max(0, dev);
    if (spec.empty()) return fallback_mib;
    std::vector<uint64_t> vals;
    const char* p = spec.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        char* ep = nullptr;
        const long long v = std::strtoll(p, &ep, 10);
        if (ep == p) {
            while (*p != '\0' && *p != ',') ++p;
        } else {
            vals.push_back(v > 0 ? static_cast<uint64_t>(v) : 0ULL);
            p = ep;
        }
        if (*p == ',') ++p;
    }
    if (vals.empty()) return fallback_mib;
    const size_t idx = std::min<size_t>(static_cast<size_t>(d), vals.size() - 1u);
    return vals[idx];
}

uint64_t parse_park_ring_floor_mib_for_dev(const std::string& spec, int dev) noexcept {
    static constexpr uint64_t kDefaultParkFloor[4] = {600ULL, 600ULL, 600ULL, 600ULL};
    const int d = std::max(0, dev);
    const uint64_t fallback = kDefaultParkFloor[std::min<size_t>(static_cast<size_t>(d), 3u)];
    return parse_dev_mib_with_fallback(spec, d, fallback);
}

}  // namespace

uint64_t contig_parse_park_floor_mib_agx(const std::string& spec, int dev) noexcept {
    return parse_park_ring_floor_mib_for_dev(spec, dev);
}

uint64_t contig_parse_dev_mib_agx(const std::string& spec, int dev, uint64_t fallback_mib) noexcept {
    return parse_dev_mib_with_fallback(spec, dev, fallback_mib);
}

void contig_prefix_hash128_i32(const int32_t* ids, int64_t n, uint64_t& lo, uint64_t& hi) noexcept {
    hash_tokens_128(ids, n, lo, hi);
}

void contig_prefix_hash128_i64(const int64_t* ids, int64_t n, uint64_t& lo, uint64_t& hi) noexcept {
    hash_tokens_128(ids, n, lo, hi);
}

bool contig_compute_image_prefix_key_agx(const std::vector<ContigImageSpan>& spans,
                                         int64_t prefix_len,
                                         uint64_t& out_image_key_hash) noexcept {
    out_image_key_hash = 0;
    if (prefix_len <= 0 || spans.empty()) return true;
    uint64_t h = 0;
    bool any = false;
    for (const auto& sp : spans) {
        if (sp.start < 0 || sp.count <= 0) return false;
        const int64_t end = sp.start + sp.count;
        if (sp.start >= prefix_len) continue;
        // Reject mid-image-span partial matches fail-closed.
        if (end > prefix_len) return false;
        if (!any) {
            h = 0x243F6A8885A308D3ULL;
            any = true;
        }
        h = splitmix64(h ^ static_cast<uint64_t>(sp.start));
        h = splitmix64(h ^ (static_cast<uint64_t>(sp.count) * 0x9E3779B97F4A7C15ULL));
        h = splitmix64(h ^ sp.image_digest);
        h = splitmix64(h ^ (sp.preprocess_hash * 0xBF58476D1CE4E5B9ULL));
        h = splitmix64(h ^ (static_cast<uint64_t>(sp.encoder_rev) * 0x94D049BB133111EBULL));
    }
    out_image_key_hash = any ? (h == 0 ? 1ULL : h) : 0ULL;
    return true;
}

bool contig_build_image_spans_agx(const int64_t* ids,
                                  int64_t n,
                                  int64_t image_pad_id,
                                  const int64_t* img_starts,
                                  const uint64_t* img_hashes,
                                  size_t n_imgs,
                                  const int32_t* mrope_host,
                                  int64_t mrope_cells,
                                  uint32_t encoder_rev,
                                  std::vector<ContigImageSpan>& out_spans) noexcept {
    out_spans.clear();
    if (n_imgs == 0) return true;
    if (ids == nullptr || n <= 0 || img_starts == nullptr || img_hashes == nullptr) return false;
    out_spans.reserve(n_imgs);
    for (size_t k = 0; k < n_imgs; ++k) {
        const int64_t st = img_starts[k];
        if (st < 0 || st >= n || ids[st] != image_pad_id) {
            out_spans.clear();
            return false;
        }
        int64_t lim = n;
        if (k + 1u < n_imgs && img_starts[k + 1u] > st && img_starts[k + 1u] < lim) {
            lim = img_starts[k + 1u];
        }
        int64_t end = st;
        while (end < lim && ids[end] == image_pad_id) ++end;
        const int64_t cnt = end - st;
        if (cnt <= 0) {
            out_spans.clear();
            return false;
        }
        uint64_t ph = splitmix64(static_cast<uint64_t>(cnt) ^ 0xA0761D6478BD642FULL);
        if (mrope_host != nullptr && end <= mrope_cells) {
            for (int64_t c = st; c < end; ++c) {
                const size_t off = static_cast<size_t>(c) * 3u;
                const uint64_t pack =
                    (static_cast<uint64_t>(static_cast<uint32_t>(mrope_host[off])) << 42) ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(mrope_host[off + 1u])) << 21) ^
                    static_cast<uint64_t>(static_cast<uint32_t>(mrope_host[off + 2u]));
                ph = splitmix64(ph ^ pack);
            }
        }
        ContigImageSpan sp{};
        sp.start = st;
        sp.count = cnt;
        sp.image_digest = img_hashes[k];
        sp.preprocess_hash = ph;
        sp.encoder_rev = encoder_rev;
        out_spans.push_back(sp);
    }
    return true;
}

bool contig_compute_slab_layout(const uint64_t* region_bytes, int n_regions, ContigSlabLayout& out) noexcept {
    out = {};
    if (region_bytes == nullptr || n_regions <= 0 || n_regions > kContigMaxRegions) return false;
    uint64_t off = 0;
    for (int i = 0; i < n_regions; ++i) {
        const uint64_t sz = region_bytes[i];
        if (sz > UINT64_MAX - kContigRegionAlign || off > UINT64_MAX - sz) return false;
        out.offsets[i] = off;
        out.sizes[i] = sz;
        if (sz > 0) {
            const uint64_t aligned = (sz + (kContigRegionAlign - 1u)) & ~(static_cast<uint64_t>(kContigRegionAlign) - 1u);
            if (off > UINT64_MAX - aligned) return false;
            off += aligned;
        }
    }
    out.n_regions = n_regions;
    out.total_bytes = off;
    return true;
}

int64_t contig_find_shared_prefix_len_agx(const int64_t* const* seqs,
                                          const int64_t* lens,
                                          int count,
                                          int64_t idx_block,
                                          int64_t min_prefix) noexcept {
    if (seqs == nullptr || lens == nullptr || count < 2) return 0;
    const int64_t blk = std::max<int64_t>(1, idx_block);
    int64_t min_len = lens[0];
    for (int i = 0; i < count; ++i) {
        if (seqs[i] == nullptr || lens[i] <= 1) return 0;
        min_len = std::min(min_len, lens[i]);
    }
    // Strictly leave at least 1 trailing token for decode/last-prompt evaluation (`< min_len - 1`).
    const int64_t max_pfx = min_len - 1;
    if (max_pfx < min_prefix) return 0;
    int64_t lcp = 0;
    while (lcp < max_pfx) {
        const int64_t tok = seqs[0][lcp];
        bool same = true;
        for (int i = 1; i < count; ++i) {
            if (seqs[i][lcp] != tok) {
                same = false;
                break;
            }
        }
        if (!same) break;
        ++lcp;
    }
    // Align down to QSA indexer block boundary (`idx_block = 4`) so pooled blocks align cleanly.
    const int64_t aligned = (lcp / blk) * blk;
    return (aligned >= min_prefix) ? aligned : 0;
}

// =================================================================================================
// ContigSnapshotPool implementation
// =================================================================================================

ContigSnapshotPool::ContigSnapshotPool(uint64_t budget_bytes, uint64_t min_free_bytes, ContigPoolOps ops)
    : ops_(std::move(ops)), budget_bytes_(budget_bytes), min_free_bytes_(min_free_bytes) {
#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
    if (!ops_.alloc_slab) {
        ops_ = make_default_cuda_ops();
    }
#endif
}

ContigSnapshotPool::~ContigSnapshotPool() {
    // Anti-Xid teardown invariant: static/global pools must NOT invoke CUDA runtime frees during
    // `__cxa_finalize` when cudart may already be unloading. Call `clear(false)` explicitly in tests.
    if (ops_.free_slab) {
#ifdef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
        clear(/*skip_cuda_free=*/false);
#else
        clear(/*skip_cuda_free=*/true);
#endif
    }
}

void ContigSnapshotPool::configure(uint64_t budget_bytes, uint64_t min_free_bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    budget_bytes_ = budget_bytes;
    min_free_bytes_ = min_free_bytes;
    enforce_protected_cap_locked();
}

void ContigSnapshotPool::destroy_entry_locked(ContigSnapshotEntry* e, bool skip_cuda_free) noexcept {
    if (e == nullptr) return;
    if (e->is_protected) {
        if (protected_bytes_ >= e->layout.total_bytes) protected_bytes_ -= e->layout.total_bytes;
        else protected_bytes_ = 0;
        e->is_protected = false;
    }
    if (e->slab_ptr != nullptr) {
        if (used_bytes_ >= e->layout.total_bytes) {
            used_bytes_ -= e->layout.total_bytes;
        } else {
            used_bytes_ = 0;
        }
        if (!skip_cuda_free && ops_.free_slab) {
            ops_.free_slab(e->device, e->slab_ptr);
        }
        e->slab_ptr = nullptr;
    }
}

void ContigSnapshotPool::poll_completed_locked() noexcept {
    size_t write_i = 0;
    for (size_t i = 0; i < inflight_.size(); ++i) {
        auto& pin = inflight_[i];
        const bool done = (!ops_.query_done_event || pin.ev == nullptr)
                              ? true
                              : ops_.query_done_event(pin.dev, pin.ev);
        if (done) {
            if (pin.ev != nullptr && ops_.destroy_event) {
                ops_.destroy_event(pin.dev, pin.ev);
            }
            if (pin.entry != nullptr && pin.entry->refcount > 0) {
                --pin.entry->refcount;
            }
        } else {
            if (write_i != i) inflight_[write_i] = pin;
            ++write_i;
        }
    }
    inflight_.resize(write_i);

    // Free any invalidated/orphaned entries whose async readers have now drained to refcount == 0.
    size_t keep_o = 0;
    for (size_t i = 0; i < orphaned_.size(); ++i) {
        if (orphaned_[i]->refcount == 0) {
            const int d = orphaned_[i]->device;
            destroy_entry_locked(orphaned_[i].get(), /*skip_cuda_free=*/false);
            if (ops_.trim_pool) ops_.trim_pool(d);
        } else {
            if (keep_o != i) orphaned_[keep_o] = std::move(orphaned_[i]);
            ++keep_o;
        }
    }
    orphaned_.resize(keep_o);
}

void ContigSnapshotPool::enforce_protected_cap_locked() noexcept {
    const uint64_t prot_cap = protected_cap_bytes_for_budget(budget_bytes_);
    while (protected_bytes_ > prot_cap) {
        ContigSnapshotEntry* oldest = nullptr;
        for (auto& kv : map_) {
            auto* e = kv.second.get();
            if (!e->is_protected) continue;
            if (oldest == nullptr || e->lru_tick < oldest->lru_tick) oldest = e;
        }
        if (oldest == nullptr) {
            protected_bytes_ = 0;
            break;
        }
        oldest->is_protected = false;
        if (protected_bytes_ >= oldest->layout.total_bytes) protected_bytes_ -= oldest->layout.total_bytes;
        else protected_bytes_ = 0;
        ++slru_demotions_;
    }
}

void ContigSnapshotPool::promote_to_protected_locked(ContigSnapshotEntry* e) noexcept {
    if (e == nullptr || e->is_protected) return;
    const uint64_t prot_cap = protected_cap_bytes_for_budget(budget_bytes_);
    // Never let a single oversized entry monopolize > 75% of the pool budget.
    if (e->layout.total_bytes > prot_cap) return;
    e->is_protected = true;
    protected_bytes_ += e->layout.total_bytes;
    ++slru_promotions_;
    enforce_protected_cap_locked();
}

bool ContigSnapshotPool::evict_lru_one_locked(int dev) noexcept {
    // 2-segment Protected 75% SLRU eviction:
    //   Pass 0: ALWAYS evict oldest unreferenced Probationary (`!is_protected`) entry first
    //           so 1-off prompt endings never evict hot multi-hit shared-cohort prefixes.
    //   Pass 1: Only if no Probationary victim exists, fall back to oldest unreferenced Protected.
    for (int pass = 0; pass < 2; ++pass) {
        const bool want_protected = (pass == 1);
        ContigSnapshotEntry* victim = nullptr;
        auto victim_it = map_.end();
        for (auto it = map_.begin(); it != map_.end(); ++it) {
            auto* e = it->second.get();
            if (e->refcount != 0) continue;
            if (e->is_protected != want_protected) continue;
            if (dev >= 0 && e->device != dev) continue;
            if (victim == nullptr || e->lru_tick < victim->lru_tick) {
                victim = e;
                victim_it = it;
            }
        }
        if (victim != nullptr) {
            destroy_entry_locked(victim, /*skip_cuda_free=*/false);
            map_.erase(victim_it);
            ++evictions_;
            return true;
        }
    }
    return false;
}

ContigSnapshotEntry* ContigSnapshotPool::acquire(const ContigSnapshotKey& key) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    poll_completed_locked();
    auto it = map_.find(key);
    if (it == map_.end()) {
        ++misses_;
        return nullptr;
    }
    auto* e = it->second.get();
    e->lru_tick = ++lru_clock_;
    ++e->hit_count;
    ++e->refcount;
    ++hits_;
    // Promote multi-hit shared prefix into Protected 75% SLRU segment.
    promote_to_protected_locked(e);
    return e;
}

ContigSnapshotEntry* ContigSnapshotPool::create_pinned(const ContigSnapshotKey& key,
                                                       const ContigSlabLayout& layout,
                                                       const int32_t ple_prev[2],
                                                       bool& already_existed,
                                                       int32_t mrope_delta) noexcept {
    already_existed = false;
    if (layout.total_bytes == 0) {
        return nullptr;
    }

    // Serialize VRAM floor queries, trims, and allocations per device with the shared park-ring
    // allocation mutex strictly OUTSIDE `mu_` (lock order DAG: `dev_alloc_mu[dev]` -> `mu_`,
    // never nesting `r.mu` inside `mu_`).
    std::mutex& alloc_mu = ops_.dev_alloc_mutex
        ? ops_.dev_alloc_mutex(key.device)
        : fallback_dev_alloc_mu(key.device);
    std::lock_guard<std::mutex> alk(alloc_mu);
    const uint64_t live_park_b = ops_.park_live_bytes ? ops_.park_live_bytes(key.device) : 0ULL;

    std::lock_guard<std::mutex> lk(mu_);
    poll_completed_locked();
    if (budget_bytes_ == 0 || layout.total_bytes > budget_bytes_) {
        return nullptr;
    }
    auto existing = map_.find(key);
    if (existing != map_.end()) {
        already_existed = true;
        auto* e = existing->second.get();
        e->lru_tick = ++lru_clock_;
        ++e->hit_count;
        ++e->refcount;
        promote_to_protected_locked(e);
        return e;
    }

    // Subtract live park-ring VRAM slabs on `key.device` before growing this pool so combined
    // snapshot + park-ring allocations respect the device budget without thrashing the floor.
    const uint64_t eff_budget_b = (budget_bytes_ > live_park_b) ? (budget_bytes_ - live_park_b) : 0ULL;
    if (layout.total_bytes > eff_budget_b) {
        ++vram_floor_skips_;
        return nullptr;
    }

    // Evict unreferenced LRU entries until effective budget can hold `layout.total_bytes`.
    bool evicted_budget = false;
    while (used_bytes_ > eff_budget_b - layout.total_bytes) {
        if (!evict_lru_one_locked(key.device)) {
            if (!evict_lru_one_locked(-1)) return nullptr;
        }
        evicted_budget = true;
    }
    if (evicted_budget && ops_.trim_pool) {
        ops_.trim_pool(key.device);
    }

    // Hard per-device free VRAM floor guard (protects peer stages & active slot KV).
    if (ops_.mem_info) {
        size_t free_b = 0, total_b = 0;
        if (!ops_.mem_info(key.device, free_b, total_b)) {
            ++vram_floor_skips_;
            return nullptr;
        }
        while (static_cast<uint64_t>(free_b) < min_free_bytes_ ||
               (static_cast<uint64_t>(free_b) - min_free_bytes_) < layout.total_bytes) {
            if (!evict_lru_one_locked(key.device)) {
                ++vram_floor_skips_;
                return nullptr;
            }
            if (ops_.trim_pool) ops_.trim_pool(key.device);
            if (!ops_.mem_info(key.device, free_b, total_b)) {
                ++vram_floor_skips_;
                return nullptr;
            }
        }
    }

    if (!ops_.alloc_slab) return nullptr;
    void* slab = ops_.alloc_slab(key.device, static_cast<size_t>(layout.total_bytes));
    if (slab == nullptr) {
        ++vram_floor_skips_;
        return nullptr;
    }

    auto entry = std::make_unique<ContigSnapshotEntry>();
    entry->key = key;
    entry->slab_ptr = slab;
    entry->layout = layout;
    entry->ple_prev[0] = ple_prev[0];
    entry->ple_prev[1] = ple_prev[1];
    entry->mrope_delta = mrope_delta;
    entry->device = key.device;
    entry->lru_tick = ++lru_clock_;
    entry->hit_count = 0;
    entry->is_protected = false;
    entry->refcount = 1;

    auto* raw = entry.get();
    used_bytes_ += layout.total_bytes;
    map_.emplace(key, std::move(entry));
    ++inserts_;
    return raw;
}

void ContigSnapshotPool::release_sync(ContigSnapshotEntry* entry, bool discard_on_fail) noexcept {
    if (entry == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (entry->refcount > 0) --entry->refcount;
    if (discard_on_fail) {
        auto it = map_.find(entry->key);
        if (it != map_.end() && it->second.get() == entry) {
            if (entry->is_protected) {
                if (protected_bytes_ >= entry->layout.total_bytes) protected_bytes_ -= entry->layout.total_bytes;
                else protected_bytes_ = 0;
                entry->is_protected = false;
            }
            if (entry->refcount == 0) {
                destroy_entry_locked(entry, /*skip_cuda_free=*/false);
                map_.erase(it);
            } else {
                entry->evict_pending = true;
                orphaned_.push_back(std::move(it->second));
                map_.erase(it);
            }
        }
    }
    poll_completed_locked();
}

void ContigSnapshotPool::release_async(ContigSnapshotEntry* entry, void* stream) noexcept {
    if (entry == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    void* ev = (ops_.record_done_event) ? ops_.record_done_event(entry->device, stream) : nullptr;
    if (ev != nullptr) {
        inflight_.push_back(InflightPin{entry, entry->device, ev});
    } else if (entry->refcount > 0) {
        --entry->refcount;
    }
    poll_completed_locked();
}

void ContigSnapshotPool::note_clone(int fanout) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    ++clone_ops_;
    if (fanout > 0) clone_fanout_sum_ += static_cast<uint64_t>(fanout);
}

void ContigSnapshotPool::poll_completed() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    poll_completed_locked();
}

size_t ContigSnapshotPool::invalidate_lora_epoch(uint64_t stale_lora_epoch) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    poll_completed_locked();
    size_t removed = 0;
    for (auto it = map_.begin(); it != map_.end();) {
        if (it->first.lora_epoch == stale_lora_epoch) {
            auto* e = it->second.get();
            if (e->is_protected) {
                if (protected_bytes_ >= e->layout.total_bytes) protected_bytes_ -= e->layout.total_bytes;
                else protected_bytes_ = 0;
                e->is_protected = false;
            }
            if (e->refcount == 0) {
                destroy_entry_locked(e, /*skip_cuda_free=*/false);
            } else {
                e->evict_pending = true;
                orphaned_.push_back(std::move(it->second));
            }
            it = map_.erase(it);
            ++removed;
            ++lora_invalidations_;
        } else {
            ++it;
        }
    }
    if (ops_.trim_pool && removed > 0) {
        // Trim any device pool that freed slabs on LoRA epoch switch so VRAM returns promptly.
        for (int d = 0; d < 8; ++d) ops_.trim_pool(d);
    }
    return removed;
}

size_t ContigSnapshotPool::invalidate_except_lora_epoch(uint64_t active_lora_epoch) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    poll_completed_locked();
    size_t removed = 0;
    for (auto it = map_.begin(); it != map_.end();) {
        if (it->first.lora_epoch != active_lora_epoch) {
            auto* e = it->second.get();
            if (e->is_protected) {
                if (protected_bytes_ >= e->layout.total_bytes) protected_bytes_ -= e->layout.total_bytes;
                else protected_bytes_ = 0;
                e->is_protected = false;
            }
            if (e->refcount == 0) {
                destroy_entry_locked(e, /*skip_cuda_free=*/false);
            } else {
                e->evict_pending = true;
                orphaned_.push_back(std::move(it->second));
            }
            it = map_.erase(it);
            ++removed;
            ++lora_invalidations_;
        } else {
            ++it;
        }
    }
    if (ops_.trim_pool && removed > 0) {
        for (int d = 0; d < 8; ++d) ops_.trim_pool(d);
    }
    return removed;
}

void ContigSnapshotPool::clear(bool skip_cuda_free) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& pin : inflight_) {
        if (pin.ev != nullptr && !skip_cuda_free && ops_.destroy_event) {
            ops_.destroy_event(pin.dev, pin.ev);
        }
    }
    inflight_.clear();
    for (auto& kv : map_) {
        destroy_entry_locked(kv.second.get(), skip_cuda_free);
    }
    map_.clear();
    for (auto& o : orphaned_) {
        destroy_entry_locked(o.get(), skip_cuda_free);
    }
    orphaned_.clear();
    used_bytes_ = 0;
    protected_bytes_ = 0;
}

ContigPoolStats ContigSnapshotPool::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    ContigPoolStats s{};
    s.used_bytes = used_bytes_;
    s.protected_bytes = protected_bytes_;
    s.budget_bytes = budget_bytes_;
    s.min_free_bytes = min_free_bytes_;
    s.entries = map_.size();
    uint64_t prot_n = 0;
    for (const auto& kv : map_) {
        if (kv.second->is_protected) ++prot_n;
    }
    s.protected_entries = prot_n;
    s.hits = hits_;
    s.misses = misses_;
    s.inserts = inserts_;
    s.evictions = evictions_;
    s.slru_promotions = slru_promotions_;
    s.slru_demotions = slru_demotions_;
    s.vram_floor_skips = vram_floor_skips_;
    s.lora_invalidations = lora_invalidations_;
    s.clone_ops = clone_ops_;
    s.clone_fanout_sum = clone_fanout_sum_;
    return s;
}

// =================================================================================================
// Bounded MTP Pool Cap, Park-Ring VRAM Floor Harmony, Natural-Boundary Prefix Trie & Clustering
// =================================================================================================

uint64_t contig_snapshot_pool_budget_bytes_for_dev_agx(int device) noexcept {
    constexpr uint64_t kMaxPoolMib = 65536ULL;
    const uint64_t fallback_mib = env().contig_snapshot_pool_mib;
    uint64_t mib = fallback_mib;
    if (const char* raw = std::getenv("STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV")) {
        if (raw[0] != '\0') {
            mib = parse_dev_mib_with_fallback(raw, device, fallback_mib);
        }
    }
    return std::min<uint64_t>(mib, kMaxPoolMib) << 20;
}

uint64_t contig_snapshot_mtp_pool_budget_bytes_agx(int device) noexcept {
    constexpr uint64_t kMaxMtpPoolMib = 128ULL;
    constexpr uint64_t kMaxMtpPoolBytes = kMaxMtpPoolMib << 20;
    const uint64_t base_bytes = contig_snapshot_pool_budget_bytes_for_dev_agx(device);
    if (base_bytes == 0ULL) return 0ULL;
    if (const char* raw = std::getenv("STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB")) {
        if (raw[0] != '\0') {
            char* ep = nullptr;
            const unsigned long long v = std::strtoull(raw, &ep, 10);
            if (ep != raw && *ep == '\0') {
                return std::min<uint64_t>(static_cast<uint64_t>(v), kMaxMtpPoolMib) << 20;
            }
        }
    }
    return std::min<uint64_t>(base_bytes, kMaxMtpPoolBytes);
}

uint64_t contig_snapshot_effective_min_free_bytes_agx(int device) noexcept {
    constexpr uint64_t kMaxFloorMib = 65536ULL;
    const uint64_t fallback_mib = env().contig_snapshot_min_free_mib;
    uint64_t mib = fallback_mib;
    if (const char* raw = std::getenv("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV")) {
        if (raw[0] != '\0') {
            mib = parse_dev_mib_with_fallback(raw, device, fallback_mib);
        }
    }
    uint64_t floor_b = std::min<uint64_t>(mib, kMaxFloorMib) << 20;
    if (env().park_per_device_ring) {
#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
        const uint64_t park_b = park_ring_floor_bytes_for_dev_agx(device);
#else
        static constexpr uint64_t kParkRingDefaultFloorMib[4] = {600ULL, 512ULL, 600ULL, 600ULL};
        const int d = std::max(0, device);
        const uint64_t park_fallback = kParkRingDefaultFloorMib[std::min<size_t>(static_cast<size_t>(d), 3u)];
        const uint64_t park_mib = parse_dev_mib_with_fallback(env().park_ring_floor_mib_by_dev, d, park_fallback);
        const uint64_t park_b = std::min<uint64_t>(park_mib, 16384ULL) << 20;
#endif
        floor_b = std::max<uint64_t>(floor_b, park_b);
    }
    return floor_b;
}

ContigPrefixTrie::ContigPrefixTrie(size_t max_entries) noexcept
    : root_(std::make_unique<Node>()), max_entries_(std::max<size_t>(1u, max_entries)) {}

void ContigPrefixTrie::insert_vec_locked(const std::vector<int32_t>& seq,
                                         uint64_t lora_epoch,
                                         uint64_t image_key_hash) noexcept {
    if (seq.empty() || !root_) return;
    const int64_t plen = static_cast<int64_t>(seq.size());
    uint64_t h_lo = 0, h_hi = 0;
    contig_prefix_hash128_i32(seq.data(), plen, h_lo, h_hi);
    const TermKey tk{lora_epoch, image_key_hash};

    Node* cur = root_.get();
    size_t pos = 0;
    while (pos < seq.size()) {
        const int32_t first_tok = seq[pos];
        auto it = cur->children.find(first_tok);
        if (it == cur->children.end()) {
            auto leaf = std::make_unique<Node>();
            leaf->edge.assign(seq.begin() + static_cast<std::ptrdiff_t>(pos), seq.end());
            cur->children.emplace(first_tok, std::move(leaf));
            cur = cur->children[first_tok].get();
            pos = seq.size();
            break;
        }
        Node* child = it->second.get();
        const size_t elen = child->edge.size();
        const size_t rem = seq.size() - pos;
        const size_t lim = std::min(elen, rem);
        size_t k = 0;
        while (k < lim && child->edge[k] == seq[pos + k]) ++k;
        if (k == elen) {
            cur = child;
            pos += elen;
            continue;
        }
        // Split `child` edge at `k`: [0..k) stays in `mid`, [k..elen) moves under `mid`.
        auto mid = std::make_unique<Node>();
        mid->edge.assign(child->edge.begin(), child->edge.begin() + static_cast<std::ptrdiff_t>(k));
        std::unique_ptr<Node> moved_child = std::move(it->second);
        moved_child->edge.erase(moved_child->edge.begin(),
                                moved_child->edge.begin() + static_cast<std::ptrdiff_t>(k));
        const int32_t split_tok = moved_child->edge[0];
        mid->children.emplace(split_tok, std::move(moved_child));
        Node* mid_raw = mid.get();
        it->second = std::move(mid);
        pos += k;
        if (pos == seq.size()) {
            cur = mid_raw;
            break;
        }
        auto leaf = std::make_unique<Node>();
        leaf->edge.assign(seq.begin() + static_cast<std::ptrdiff_t>(pos), seq.end());
        const int32_t rem_tok = leaf->edge[0];
        Node* leaf_raw = leaf.get();
        mid_raw->children.emplace(rem_tok, std::move(leaf));
        cur = leaf_raw;
        pos = seq.size();
        break;
    }

    for (auto& tm : cur->terms) {
        if (tm.tk == tk) {
            tm.prefix_len = plen;
            tm.hash_lo = h_lo;
            tm.hash_hi = h_hi;
            tm.lru_tick = ++lru_clock_;
            return;
        }
    }
    cur->terms.push_back(TermMeta{tk, plen, h_lo, h_hi, ++lru_clock_});
    ++n_entries_;
    // Evict only after inserting cur's terminal so prune_empty_locked() cannot free or compress cur.
    // The new entry carries the strictly largest lru_tick and max_entries_ >= 1, so it is never the victim.
    while (n_entries_ > max_entries_) {
        const size_t before = n_entries_;
        evict_oldest_locked();
        if (n_entries_ >= before) break;
    }
}

bool ContigPrefixTrie::prune_empty_locked(Node* n) noexcept {
    if (n == nullptr) return true;
    for (auto it = n->children.begin(); it != n->children.end();) {
        if (prune_empty_locked(it->second.get())) {
            it = n->children.erase(it);
        } else {
            ++it;
        }
    }
    // Compress single-child non-terminal internal nodes (never compress root).
    if (n != root_.get() && n->terms.empty() && n->children.size() == 1u) {
        auto only = std::move(n->children.begin()->second);
        n->children.clear();
        n->edge.insert(n->edge.end(), only->edge.begin(), only->edge.end());
        n->terms = std::move(only->terms);
        n->children = std::move(only->children);
    }
    return (n != root_.get()) && n->terms.empty() && n->children.empty();
}

void ContigPrefixTrie::evict_oldest_locked() noexcept {
    if (!root_ || n_entries_ == 0) return;
    Node* victim_node = nullptr;
    size_t victim_idx = 0;
    uint64_t best_tick = UINT64_MAX;
    std::vector<Node*> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
        Node* u = stack.back();
        stack.pop_back();
        for (size_t i = 0; i < u->terms.size(); ++i) {
            if (u->terms[i].lru_tick < best_tick) {
                best_tick = u->terms[i].lru_tick;
                victim_node = u;
                victim_idx = i;
            }
        }
        for (auto& kv : u->children) stack.push_back(kv.second.get());
    }
    if (victim_node != nullptr) {
        victim_node->terms.erase(victim_node->terms.begin() + static_cast<std::ptrdiff_t>(victim_idx));
        --n_entries_;
        (void) prune_empty_locked(root_.get());
    }
}

void ContigPrefixTrie::insert_i64(const int64_t* ids, int64_t prefix_len, uint64_t lora_epoch,
                                  uint64_t image_key_hash) noexcept {
    if (ids == nullptr || prefix_len <= 0) return;
    std::vector<int32_t> seq(static_cast<size_t>(prefix_len));
    for (int64_t i = 0; i < prefix_len; ++i) seq[static_cast<size_t>(i)] = static_cast<int32_t>(ids[i]);
    std::lock_guard<std::mutex> lk(mu_);
    insert_vec_locked(seq, lora_epoch, image_key_hash);
}

void ContigPrefixTrie::insert_i32(const int32_t* ids, int64_t prefix_len, uint64_t lora_epoch,
                                  uint64_t image_key_hash) noexcept {
    if (ids == nullptr || prefix_len <= 0) return;
    std::vector<int32_t> seq(ids, ids + static_cast<size_t>(prefix_len));
    std::lock_guard<std::mutex> lk(mu_);
    insert_vec_locked(seq, lora_epoch, image_key_hash);
}

std::vector<ContigPrefixMatch> ContigPrefixTrie::find_matches_descending_i64(
    const int64_t* ids, int64_t max_prefix_len, uint64_t lora_epoch,
    uint64_t image_key_hash) const noexcept {
    std::vector<ContigPrefixMatch> out;
    if (ids == nullptr || max_prefix_len <= 0) return out;
    std::lock_guard<std::mutex> lk(mu_);
    if (!root_ || n_entries_ == 0) return out;
    const TermKey tk{lora_epoch, image_key_hash};
    const Node* cur = root_.get();
    int64_t pos = 0;
    while (pos < max_prefix_len) {
        const int32_t tok = static_cast<int32_t>(ids[pos]);
        auto it = cur->children.find(tok);
        if (it == cur->children.end()) break;
        const Node* child = it->second.get();
        const int64_t elen = static_cast<int64_t>(child->edge.size());
        if (pos + elen > max_prefix_len) break;
        bool eq = true;
        for (int64_t k = 0; k < elen; ++k) {
            if (static_cast<int32_t>(ids[pos + k]) != child->edge[static_cast<size_t>(k)]) {
                eq = false;
                break;
            }
        }
        if (!eq) break;
        pos += elen;
        cur = child;
        for (const auto& tm : cur->terms) {
            if (tm.tk == tk && tm.prefix_len == pos) {
                out.push_back(ContigPrefixMatch{tm.prefix_len, tm.hash_lo, tm.hash_hi});
                break;
            }
        }
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<ContigPrefixMatch> ContigPrefixTrie::find_matches_descending_i32(
    const int32_t* ids, int64_t max_prefix_len, uint64_t lora_epoch,
    uint64_t image_key_hash) const noexcept {
    std::vector<ContigPrefixMatch> out;
    if (ids == nullptr || max_prefix_len <= 0) return out;
    std::lock_guard<std::mutex> lk(mu_);
    if (!root_ || n_entries_ == 0) return out;
    const TermKey tk{lora_epoch, image_key_hash};
    const Node* cur = root_.get();
    int64_t pos = 0;
    while (pos < max_prefix_len) {
        const int32_t tok = ids[pos];
        auto it = cur->children.find(tok);
        if (it == cur->children.end()) break;
        const Node* child = it->second.get();
        const int64_t elen = static_cast<int64_t>(child->edge.size());
        if (pos + elen > max_prefix_len) break;
        if (std::memcmp(ids + pos, child->edge.data(), static_cast<size_t>(elen) * sizeof(int32_t)) != 0) {
            break;
        }
        pos += elen;
        cur = child;
        for (const auto& tm : cur->terms) {
            if (tm.tk == tk && tm.prefix_len == pos) {
                out.push_back(ContigPrefixMatch{tm.prefix_len, tm.hash_lo, tm.hash_hi});
                break;
            }
        }
    }
    std::reverse(out.begin(), out.end());
    return out;
}

bool ContigPrefixTrie::erase_by_hash(int64_t prefix_len, uint64_t hash_lo, uint64_t hash_hi,
                                     uint64_t lora_epoch, uint64_t image_key_hash) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!root_ || n_entries_ == 0) return false;
    const TermKey tk{lora_epoch, image_key_hash};
    bool erased = false;
    std::vector<Node*> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
        Node* u = stack.back();
        stack.pop_back();
        for (auto it = u->terms.begin(); it != u->terms.end();) {
            if (it->tk == tk && it->prefix_len == prefix_len &&
                it->hash_lo == hash_lo && it->hash_hi == hash_hi) {
                it = u->terms.erase(it);
                --n_entries_;
                erased = true;
            } else {
                ++it;
            }
        }
        for (auto& kv : u->children) stack.push_back(kv.second.get());
    }
    if (erased) (void) prune_empty_locked(root_.get());
    return erased;
}

size_t ContigPrefixTrie::invalidate_except_lora_epoch(uint64_t active_lora_epoch) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!root_ || n_entries_ == 0) return 0;
    size_t removed = 0;
    std::vector<Node*> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
        Node* u = stack.back();
        stack.pop_back();
        for (auto it = u->terms.begin(); it != u->terms.end();) {
            if (it->tk.lora_epoch != active_lora_epoch) {
                it = u->terms.erase(it);
                --n_entries_;
                ++removed;
            } else {
                ++it;
            }
        }
        for (auto& kv : u->children) stack.push_back(kv.second.get());
    }
    if (removed > 0) (void) prune_empty_locked(root_.get());
    return removed;
}

void ContigPrefixTrie::clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    root_ = std::make_unique<Node>();
    n_entries_ = 0;
}

size_t ContigPrefixTrie::size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return n_entries_;
}

ContigPrefixTrie& contig_prefix_trie_agx() noexcept {
    static ContigPrefixTrie g_trie(128u);
    return g_trie;
}

std::vector<ContigPrefixCluster> contig_cluster_prefixes_agx(const int64_t* const* seqs,
                                                             const int64_t* lens,
                                                             const int64_t* base_pfxs,
                                                             int count,
                                                             int64_t idx_block,
                                                             int64_t min_prefix) noexcept {
    std::vector<ContigPrefixCluster> clusters;
    if (seqs == nullptr || lens == nullptr || count < 2) return clusters;
    const int64_t blk = std::max<int64_t>(1, idx_block);
    auto align_up_blk = [&](int64_t v) noexcept -> int64_t {
        const int64_t cl = std::max<int64_t>(blk, v);
        return ((cl + blk - 1) / blk) * blk;
    };
    const int64_t min_root = align_up_blk(min_prefix);
    // Incremental extensions on top of an existing `base_pfx > 0` (e.g. `from_ckpt` at 24,576 ->
    // shared_len 27,008, delta = 2,432) use a clean `idx_block`-aligned delta floor capped at 256
    // tokens (NOT `min_prefix` if configured large like 4096) so checkpointed cohorts cluster immediately.
    const int64_t min_inc_delta = align_up_blk(std::min<int64_t>(min_prefix, int64_t{256}));

    struct BucketKey {
        int64_t  base_pfx = 0;
        uint64_t h_lo     = 0;
        uint64_t h_hi     = 0;
        bool operator==(const BucketKey& o) const noexcept {
            return base_pfx == o.base_pfx && h_lo == o.h_lo && h_hi == o.h_hi;
        }
    };
    struct BucketKeyHash {
        size_t operator()(const BucketKey& k) const noexcept {
            uint64_t h = k.h_lo ^ (k.h_hi * 0x9E3779B97F4A7C15ULL);
            h ^= static_cast<uint64_t>(k.base_pfx) * 0xBF58476D1CE4E5B9ULL;
            return static_cast<size_t>(splitmix64(h));
        }
    };

    // Preserve deterministic arrival order of buckets.
    std::unordered_map<BucketKey, size_t, BucketKeyHash> bmap;
    std::vector<std::vector<int>> buckets;
    std::vector<int64_t> bucket_bases;

    for (int i = 0; i < count; ++i) {
        const int64_t bp = (base_pfxs != nullptr) ? std::max<int64_t>(0, base_pfxs[i]) : 0;
        const int64_t req_delta = (bp > 0) ? min_inc_delta : min_root;
        const int64_t req_total = std::max<int64_t>(min_root, bp + req_delta);
        if (seqs[i] == nullptr || lens[i] - 1 < req_total) continue;
        // Hash full prefix [0 .. req_total) so tickets from unrelated branches at the same `bp`
        // never collide into one bucket.
        uint64_t lo = 0, hi = 0;
        contig_prefix_hash128_i64(seqs[i], req_total, lo, hi);
        const BucketKey bk{bp, lo, hi};
        auto it = bmap.find(bk);
        if (it == bmap.end()) {
            const size_t bi = buckets.size();
            bmap.emplace(bk, bi);
            buckets.push_back({i});
            bucket_bases.push_back(bp);
        } else {
            buckets[it->second].push_back(i);
        }
    }

    for (size_t bi = 0; bi < buckets.size(); ++bi) {
        auto& members = buckets[bi];
        if (members.size() < 2u) continue;
        const int64_t bp = bucket_bases[bi];
        const int64_t req_delta = (bp > 0) ? min_inc_delta : min_root;
        const int64_t req_total = std::max<int64_t>(min_root, bp + req_delta);
        int64_t min_len = lens[members[0]];
        for (int idx : members) min_len = std::min(min_len, lens[idx]);
        const int64_t max_pfx = min_len - 1;  // strictly leave >= 1 trailing token
        if (max_pfx < req_total) continue;
        int64_t lcp = 0;
        while (lcp < max_pfx) {
            const int64_t tok = seqs[members[0]][lcp];
            bool same = true;
            for (size_t m = 1; m < members.size(); ++m) {
                if (seqs[members[m]][lcp] != tok) {
                    same = false;
                    break;
                }
            }
            if (!same) break;
            ++lcp;
        }
        const int64_t aligned = (lcp / blk) * blk;
        if (aligned < req_total) continue;
        ContigPrefixCluster cl{};
        cl.member_indices = std::move(members);
        cl.base_pfx = bp;
        cl.shared_len = aligned;
        clusters.push_back(std::move(cl));
    }
    // Process higher `base_pfx` clusters FIRST so mixed checkpointed + cold cohorts pay only
    // the cheap incremental delta once and let lower-base/cold sibling clusters hit VRAM pool fast path.
    std::stable_sort(clusters.begin(), clusters.end(),
                     [](const ContigPrefixCluster& a, const ContigPrefixCluster& b) {
                         if (a.base_pfx != b.base_pfx) return a.base_pfx > b.base_pfx;
                         return a.member_indices.size() > b.member_indices.size();
                     });
    return clusters;
}

std::vector<ContigVisionPrefixCluster> contig_cluster_vision_prefixes_agx(
    const int64_t* const* seqs,
    const int64_t* lens,
    const int64_t* base_pfxs,
    const std::vector<ContigImageSpan>* const* spans,
    const uint8_t* delta_clean,
    int count,
    int64_t idx_block,
    int64_t min_prefix) noexcept {
    std::vector<ContigVisionPrefixCluster> clusters;
    if (seqs == nullptr || lens == nullptr || spans == nullptr || delta_clean == nullptr || count < 2) {
        return clusters;
    }
    const int64_t blk = std::max<int64_t>(1, idx_block);
    auto align_up_blk = [&](int64_t v) noexcept -> int64_t {
        const int64_t cl = std::max<int64_t>(blk, v);
        return ((cl + blk - 1) / blk) * blk;
    };
    const int64_t min_root = align_up_blk(min_prefix);
    const int64_t min_inc_delta = align_up_blk(std::min<int64_t>(min_prefix, int64_t{256}));

    auto span_eq = [](const ContigImageSpan& a, const ContigImageSpan& b) noexcept -> bool {
        return a.start == b.start && a.count == b.count &&
               a.image_digest == b.image_digest &&
               a.preprocess_hash == b.preprocess_hash &&
               a.encoder_rev == b.encoder_rev;
    };

    struct VisBucketKey {
        int64_t  base_pfx  = 0;
        int64_t  req_total = 0;
        uint64_t h_lo      = 0;
        uint64_t h_hi      = 0;
        uint64_t img_hash  = 0;
        bool operator==(const VisBucketKey& o) const noexcept {
            return base_pfx == o.base_pfx && req_total == o.req_total &&
                   h_lo == o.h_lo && h_hi == o.h_hi && img_hash == o.img_hash;
        }
    };
    struct VisBucketKeyHash {
        size_t operator()(const VisBucketKey& k) const noexcept {
            uint64_t h = k.h_lo ^ (k.h_hi * 0x9E3779B97F4A7C15ULL);
            h ^= static_cast<uint64_t>(k.base_pfx) * 0xBF58476D1CE4E5B9ULL;
            h ^= static_cast<uint64_t>(k.req_total) * 0x94D049BB133111EBULL;
            h ^= k.img_hash * 0xD6E8FEB86659FD93ULL;
            return static_cast<size_t>(splitmix64(h));
        }
    };

    std::unordered_map<VisBucketKey, size_t, VisBucketKeyHash> bmap;
    std::vector<std::vector<int>> buckets;
    std::vector<int64_t> bucket_bases;
    std::vector<int64_t> bucket_req_totals;

    for (int i = 0; i < count; ++i) {
        if (seqs[i] == nullptr || spans[i] == nullptr || spans[i]->empty() || delta_clean[i] == 0) {
            continue;
        }
        const auto& sp_vec = *spans[i];
        if (sp_vec[0].start < 0 || sp_vec[0].count <= 0) continue;
        const int64_t first_img_end = sp_vec[0].start + sp_vec[0].count;
        const int64_t bp = (base_pfxs != nullptr) ? std::max<int64_t>(0, base_pfxs[i]) : 0;
        const int64_t req_delta = (bp > 0) ? min_inc_delta : min_root;
        int64_t req_total = std::max<int64_t>(min_root, std::max<int64_t>(bp + req_delta, align_up_blk(first_img_end)));
        // Advance past any image span that `req_total` would cut mid-image.
        for (const auto& sp : sp_vec) {
            if (sp.start < 0 || sp.count <= 0) {
                req_total = -1;
                break;
            }
            const int64_t sp_end = sp.start + sp.count;
            if (sp.start < req_total && req_total < sp_end) {
                req_total = align_up_blk(sp_end);
            }
        }
        if (req_total <= 0 || lens[i] - 1 < req_total) continue;
        uint64_t req_img_hash = 0;
        if (!contig_compute_image_prefix_key_agx(sp_vec, req_total, req_img_hash) || req_img_hash == 0) {
            continue;
        }
        uint64_t lo = 0, hi = 0;
        contig_prefix_hash128_i64(seqs[i], req_total, lo, hi);
        const VisBucketKey bk{bp, req_total, lo, hi, req_img_hash};
        auto it = bmap.find(bk);
        if (it == bmap.end()) {
            const size_t bi = buckets.size();
            bmap.emplace(bk, bi);
            buckets.push_back({i});
            bucket_bases.push_back(bp);
            bucket_req_totals.push_back(req_total);
        } else {
            buckets[it->second].push_back(i);
        }
    }

    for (size_t bi = 0; bi < buckets.size(); ++bi) {
        auto& members = buckets[bi];
        if (members.size() < 2u) continue;
        const int64_t bp = bucket_bases[bi];
        const int64_t req_total = bucket_req_totals[bi];
        int64_t min_len = lens[members[0]];
        for (int idx : members) min_len = std::min(min_len, lens[idx]);
        const int64_t max_pfx = min_len - 1;
        if (max_pfx < req_total) continue;

        int64_t lcp = 0;
        while (lcp < max_pfx) {
            const int64_t tok = seqs[members[0]][lcp];
            bool same = true;
            for (size_t m = 1; m < members.size(); ++m) {
                if (seqs[members[m]][lcp] != tok) {
                    same = false;
                    break;
                }
            }
            if (!same) break;
            ++lcp;
        }
        int64_t cand_L = (lcp / blk) * blk;
        if (cand_L < req_total) continue;

        // Clamp `cand_L` strictly before any mid-image cut or diverging image span across all members
        // (protects multi-image prompts where `<|image_pad|>` token IDs match across differing frames).
        const auto& sp0 = *spans[members[0]];
        size_t matched_spans = 0;
        for (size_t si = 0; si < sp0.size(); ++si) {
            if (sp0[si].start >= cand_L) break;
            const int64_t sp_end = sp0[si].start + sp0[si].count;
            bool span_ok = (sp_end <= cand_L);
            for (size_t m = 1; span_ok && m < members.size(); ++m) {
                const auto& spm = *spans[members[m]];
                if (si >= spm.size() || !span_eq(sp0[si], spm[si])) {
                    span_ok = false;
                }
            }
            if (!span_ok) {
                cand_L = (sp0[si].start / blk) * blk;
                break;
            }
            matched_spans = si + 1u;
        }
        // Also ensure no peer has an extra image span starting before `cand_L`.
        for (size_t m = 1; m < members.size(); ++m) {
            const auto& spm = *spans[members[m]];
            if (matched_spans < spm.size() && spm[matched_spans].start < cand_L) {
                cand_L = (spm[matched_spans].start / blk) * blk;
            }
        }
        if (cand_L < req_total) continue;

        // Final fail-closed verification: every member produces the EXACT same non-zero `image_key_hash`.
        uint64_t shared_img_hash = 0;
        if (!contig_compute_image_prefix_key_agx(sp0, cand_L, shared_img_hash) || shared_img_hash == 0) {
            continue;
        }
        bool all_img_match = true;
        for (size_t m = 1; m < members.size(); ++m) {
            uint64_t mh = 0;
            if (!contig_compute_image_prefix_key_agx(*spans[members[m]], cand_L, mh) ||
                mh != shared_img_hash) {
                all_img_match = false;
                break;
            }
        }
        if (!all_img_match) continue;

        ContigVisionPrefixCluster cl{};
        cl.member_indices = std::move(members);
        cl.base_pfx = bp;
        cl.shared_len = cand_L;
        cl.image_key_hash = shared_img_hash;
        clusters.push_back(std::move(cl));
    }

    std::stable_sort(clusters.begin(), clusters.end(),
                     [](const ContigVisionPrefixCluster& a, const ContigVisionPrefixCluster& b) {
                         if (a.base_pfx != b.base_pfx) return a.base_pfx > b.base_pfx;
                         return a.member_indices.size() > b.member_indices.size();
                     });
    return clusters;
}

int contig_pick_cluster_leader_index_agx(const int* member_mtp_devs,
                                         int count,
                                         int last_dev_pfx) noexcept {
    if (member_mtp_devs == nullptr || count <= 0) return 0;
    for (int i = 0; i < count; ++i) {
        if (member_mtp_devs[i] == last_dev_pfx) return i;
    }
    return 0;
}

// =================================================================================================
// Global Stage & MTP Pool Registries (CPU-testable for non-identity stage->device mappings)
// =================================================================================================

namespace {

struct StagePoolBank {
    std::array<std::unique_ptr<ContigSnapshotPool>, kMaxStages> pools;
    std::array<int, kMaxStages> bound_dev = {-1, -1, -1, -1, -1, -1, -1, -1};
    std::mutex mu;
    ~StagePoolBank() noexcept = default;
};

StagePoolBank& stage_bank() noexcept {
    static StagePoolBank g{};
    return g;
}

StagePoolBank& mtp_bank() noexcept {
    static StagePoolBank g{};
    return g;
}

}  // namespace

ContigSnapshotPool& contig_snapshot_stage_pool_agx(int stage_idx, int device) noexcept {
    const int idx = std::clamp(stage_idx, 0, kMaxStages - 1);
    auto& bank = stage_bank();
    std::lock_guard<std::mutex> lk(bank.mu);
    const size_t slot = static_cast<size_t>(idx);
    if (device >= 0) {
        const uint64_t budget_b = contig_snapshot_pool_budget_bytes_for_dev_agx(device);
        const uint64_t min_free_b = contig_snapshot_effective_min_free_bytes_agx(device);
        if (!bank.pools[slot]) {
            bank.pools[slot] = std::make_unique<ContigSnapshotPool>(budget_b, min_free_b);
            bank.bound_dev[slot] = device;
        } else if (bank.bound_dev[slot] != device) {
            bank.pools[slot]->configure(budget_b, min_free_b);
            bank.bound_dev[slot] = device;
        }
    } else if (!bank.pools[slot]) {
        int init_dev = idx;
#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0) {
            init_dev = cur_dev;
        } else {
            (void) cudaGetLastError();
        }
#endif
        const uint64_t budget_b = contig_snapshot_pool_budget_bytes_for_dev_agx(init_dev);
        const uint64_t min_free_b = contig_snapshot_effective_min_free_bytes_agx(init_dev);
        bank.pools[slot] = std::make_unique<ContigSnapshotPool>(budget_b, min_free_b);
        bank.bound_dev[slot] = -1;  // Re-binds on first call supplying explicit owning CUDA device.
    }
    return *bank.pools[slot];
}

ContigSnapshotPool& contig_snapshot_mtp_pool_agx(int device) noexcept {
    const int real_dev = std::max(0, device);
    const int idx = std::clamp(real_dev, 0, kMaxStages - 1);
    auto& bank = mtp_bank();
    std::lock_guard<std::mutex> lk(bank.mu);
    const size_t slot = static_cast<size_t>(idx);
    if (!bank.pools[slot]) {
        // Strictly cap per-device MTP pool at <= 128 MiB (avoid oversizing single-layer draft KV pool).
        const uint64_t budget_b = contig_snapshot_mtp_pool_budget_bytes_agx(real_dev);
        const uint64_t min_free_b = contig_snapshot_effective_min_free_bytes_agx(real_dev);
#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
        bank.pools[slot] = std::make_unique<ContigSnapshotPool>(
            budget_b, min_free_b, make_default_cuda_ops(/*subtract_park_budget=*/false));
#else
        bank.pools[slot] = std::make_unique<ContigSnapshotPool>(budget_b, min_free_b);
#endif
        bank.bound_dev[slot] = real_dev;
    }
    return *bank.pools[slot];
}

void contig_snapshot_reset_stage_pools_for_tests_agx() noexcept {
    {
        auto& sb = stage_bank();
        std::lock_guard<std::mutex> lk(sb.mu);
        for (size_t i = 0; i < sb.pools.size(); ++i) {
            sb.pools[i].reset();
            sb.bound_dev[i] = -1;
        }
    }
    {
        auto& mb = mtp_bank();
        std::lock_guard<std::mutex> lk(mb.mu);
        for (size_t i = 0; i < mb.pools.size(); ++i) {
            mb.pools[i].reset();
            mb.bound_dev[i] = -1;
        }
    }
}

// =================================================================================================
// SessionState Integration (disabled in CPU standalone test builds)
// =================================================================================================
#ifndef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE

namespace {

bool peer_access_available(int src_dev, int dst_dev) noexcept {
    if (src_dev == dst_dev) return true;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, dst_dev, src_dev) != cudaSuccess || can == 0) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool contig_extract_mtp_qsa_regions_agx(const strata::core::QsaState& st,
                                        const strata::core::ModelGeometry& draft_g,
                                        int64_t upto,
                                        ContigMtpLayoutInfo& out,
                                        std::string& err) noexcept {
    out = {};
    if (upto <= 0 || upto > st.max_cells) return false;
    if (st.shared_kv != nullptr || st.idx_pooled_shared || st.kv_mode != 0 ||
        st.idx_pooled_q8 != nullptr || st.idx_pooled_f16 || st.kv_ring_cells > 0) {
        return false;
    }
    std::array<uint64_t, 5> parts{};
    if (!strata::core::conversation_kv_part_sizes(st, draft_g, upto, /*include_index=*/false, parts, err)) {
        err.clear();
        return false;
    }
    out.kv_format = st.kv_hybrid ? 3u : (st.kv_q4 ? 2u : (st.kv_int8 ? 1u : 0u));
    out.kv_rot = st.kv_rot ? 1u : 0u;

    auto push = [&](void* ptr, uint64_t bytes) -> bool {
        if (bytes == 0ULL) return true;
        if (ptr == nullptr || out.n_regions >= kContigMtpMaxRegions) return false;
        out.ptrs[out.n_regions] = ptr;
        out.bytes[out.n_regions] = bytes;
        ++out.n_regions;
        return true;
    };

    void* k_ptr = st.kv_hybrid ? static_cast<void*>(st.k_q)
                : (st.kv_q4    ? static_cast<void*>(st.k_q4)
                : (st.kv_int8  ? static_cast<void*>(st.k_q)
                               : static_cast<void*>(st.k_pool)));
    void* v_ptr = st.kv_hybrid ? static_cast<void*>(st.v_q4)
                : (st.kv_q4    ? static_cast<void*>(st.v_q4)
                : (st.kv_int8  ? static_cast<void*>(st.v_q)
                               : static_cast<void*>(st.v_pool)));
    void* ks_ptr = (st.kv_hybrid || st.kv_int8) ? static_cast<void*>(st.k_scale) : nullptr;
    void* vs_ptr = st.kv_int8 ? static_cast<void*>(st.v_scale) : nullptr;

    if (!push(k_ptr, parts[0])) return false;
    if (!push(v_ptr, parts[1])) return false;
    if (!push(ks_ptr, parts[2])) return false;
    if (!push(vs_ptr, parts[3])) return false;
    return out.n_regions > 0;
}

bool contig_snapshot_try_restore_multicast_mtp_agx(int device,
                                                   const int64_t* ids,
                                                   int64_t prefix_len,
                                                   uint64_t lora_epoch,
                                                   strata::core::QsaState* const* dsts,
                                                   int n_dst,
                                                   const strata::core::ModelGeometry& draft_g,
                                                   void* stream,
                                                   std::string& err) noexcept {
    const int64_t mtp_upto = contig_mtp_prefix_cells_agx(prefix_len);
    if (!env().contig_snapshot_clone || !env().contig_snapshot_mtp || ids == nullptr ||
        prefix_len < std::max<int64_t>(2, env().contig_snapshot_min_prefix) || mtp_upto <= 0 ||
        dsts == nullptr || n_dst <= 0 || n_dst > kContigMaxFanout) {
        return false;
    }
    ContigMtpLayoutInfo d0{};
    if (dsts[0] == nullptr || !contig_extract_mtp_qsa_regions_agx(*dsts[0], draft_g, mtp_upto, d0, err)) {
        return false;
    }

    ContigSnapshotKey key{};
    contig_prefix_hash128_i64(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.kv_format = d0.kv_format;
    key.kv_rot = d0.kv_rot;
    key.has_mtp_kv = 1u;
    key.stage_idx = 0xFFFFu;
    key.device = device;

    auto& pool = contig_snapshot_mtp_pool_agx(device);
    ContigSnapshotEntry* entry = pool.acquire(key);
    if (entry == nullptr) return false;
    if (entry->layout.n_regions != d0.n_regions) {
        pool.release_sync(entry);
        return false;
    }

    ContigCopyRegion regs[kContigMtpMaxRegions]{};
    for (int r = 0; r < d0.n_regions; ++r) {
        if (entry->layout.sizes[r] != d0.bytes[r]) {
            pool.release_sync(entry);
            return false;
        }
        regs[r].src = entry->region_ptr(r);
        regs[r].dsts[0] = d0.ptrs[r];
        regs[r].bytes = d0.bytes[r];
    }
    for (int d = 1; d < n_dst; ++d) {
        ContigMtpLayoutInfo di{};
        if (dsts[d] == nullptr || !contig_extract_mtp_qsa_regions_agx(*dsts[d], draft_g, mtp_upto, di, err) ||
            di.n_regions != d0.n_regions || di.kv_format != d0.kv_format || di.kv_rot != d0.kv_rot) {
            pool.release_sync(entry);
            return false;
        }
        for (int r = 0; r < d0.n_regions; ++r) {
            if (di.bytes[r] != d0.bytes[r]) {
                pool.release_sync(entry);
                return false;
            }
            regs[r].dsts[d] = di.ptrs[r];
        }
    }

    const strata::core::OnDevice on(device);
    // Zero destination MTP states before restoring strictly [0..shared_L - 1) so
    // cell `shared_L - 1` never carries stale cross-session KV or leader-suffix poisoning.
    for (int d = 0; d < n_dst; ++d) {
        strata::core::qsa_state_zero(*dsts[d], draft_g, stream);
        kv_lookahead_invalidate_state_agx(dsts[d]);
    }
    const bool ok = cuda::contig_snapshot_multicast_copy_cuda(
        regs, d0.n_regions, n_dst, env().contig_snapshot_stream_st, device, stream);
    if (!ok) {
        pool.release_sync(entry);
        err = "contig_snapshot_mtp: restore multicast failed";
        return false;
    }
    pool.note_clone(n_dst);
    pool.release_async(entry, stream);
    return true;
}

bool contig_snapshot_capture_and_multicast_mtp_agx(int device,
                                                   const int64_t* ids,
                                                   int64_t prefix_len,
                                                   uint64_t lora_epoch,
                                                   const strata::core::QsaState& src,
                                                   strata::core::QsaState* const* peers,
                                                   int n_peers,
                                                   const strata::core::ModelGeometry& draft_g,
                                                   void* stream,
                                                   std::string& err) noexcept {
    const int64_t mtp_upto = contig_mtp_prefix_cells_agx(prefix_len);
    if (!env().contig_snapshot_clone || !env().contig_snapshot_mtp || ids == nullptr ||
        prefix_len < std::max<int64_t>(2, env().contig_snapshot_min_prefix) || mtp_upto <= 0) {
        return false;
    }
    ContigMtpLayoutInfo src_info{};
    if (!contig_extract_mtp_qsa_regions_agx(src, draft_g, mtp_upto, src_info, err)) return false;

    ContigSlabLayout slab_layout{};
    if (!contig_compute_slab_layout(src_info.bytes, src_info.n_regions, slab_layout)) return false;

    const int32_t ple_prev[2] = {-1, -1};
    ContigSnapshotKey key{};
    contig_prefix_hash128_i64(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.kv_format = src_info.kv_format;
    key.kv_rot = src_info.kv_rot;
    key.has_mtp_kv = 1u;
    key.stage_idx = 0xFFFFu;
    key.device = device;

    auto& pool = contig_snapshot_mtp_pool_agx(device);
    (void) pool.invalidate_except_lora_epoch(lora_epoch);

    bool existed = false;
    ContigSnapshotEntry* entry = pool.create_pinned(key, slab_layout, ple_prev, existed);
    const strata::core::OnDevice on(device);
    auto zero_peers = [&]() {
        if (peers == nullptr || n_peers <= 0) return;
        for (int p = 0; p < n_peers; ++p) {
            if (peers[p] != nullptr) {
                strata::core::qsa_state_zero(*peers[p], draft_g, stream);
                kv_lookahead_invalidate_state_agx(peers[p]);
            }
        }
    };
    if (entry != nullptr) {
        if (!existed) {
            ContigCopyRegion regs[kContigMtpMaxRegions]{};
            for (int r = 0; r < src_info.n_regions; ++r) {
                regs[r].src = src_info.ptrs[r];
                regs[r].dsts[0] = const_cast<void*>(entry->region_ptr(r));
                regs[r].bytes = src_info.bytes[r];
            }
            int fanout = 1;
            const bool fuse_peers = (peers != nullptr && n_peers > 0 && (1 + n_peers) <= kContigMaxFanout);
            if (fuse_peers) {
                for (int p = 0; p < n_peers; ++p) {
                    ContigMtpLayoutInfo pi{};
                    if (peers[p] == nullptr || !contig_extract_mtp_qsa_regions_agx(*peers[p], draft_g, mtp_upto, pi, err) ||
                        pi.n_regions != src_info.n_regions) {
                        pool.release_sync(entry, /*discard_on_fail=*/true);
                        return false;
                    }
                    for (int r = 0; r < src_info.n_regions; ++r) {
                        if (pi.bytes[r] != src_info.bytes[r]) {
                            pool.release_sync(entry, /*discard_on_fail=*/true);
                            return false;
                        }
                        regs[r].dsts[1 + p] = pi.ptrs[r];
                    }
                }
                fanout = 1 + n_peers;
                zero_peers();
            }
            if (!cuda::contig_snapshot_multicast_copy_cuda(
                    regs, src_info.n_regions, fanout, env().contig_snapshot_stream_st, device, stream)) {
                pool.release_sync(entry, /*discard_on_fail=*/true);
                err = "contig_snapshot_mtp: capture multicast failed";
                return false;
            }
            if (fuse_peers) {
                pool.note_clone(n_peers);
                pool.release_async(entry, stream);
                return true;
            }
            if (peers == nullptr || n_peers <= 0) {
                pool.release_async(entry, stream);
                return true;
            }
        }
        if (peers != nullptr && n_peers > 0) {
            ContigCopyRegion regs[kContigMtpMaxRegions]{};
            for (int r = 0; r < src_info.n_regions; ++r) {
                regs[r].src = entry->region_ptr(r);
                regs[r].bytes = src_info.bytes[r];
            }
            for (int p = 0; p < n_peers; ++p) {
                ContigMtpLayoutInfo pi{};
                if (peers[p] == nullptr || !contig_extract_mtp_qsa_regions_agx(*peers[p], draft_g, mtp_upto, pi, err) ||
                    pi.n_regions != src_info.n_regions) {
                    pool.release_sync(entry);
                    return false;
                }
                for (int r = 0; r < src_info.n_regions; ++r) {
                    if (pi.bytes[r] != src_info.bytes[r]) {
                        pool.release_sync(entry);
                        return false;
                    }
                    regs[r].dsts[p] = pi.ptrs[r];
                }
            }
            zero_peers();
            if (!cuda::contig_snapshot_multicast_copy_cuda(
                    regs, src_info.n_regions, n_peers, env().contig_snapshot_stream_st, device, stream)) {
                pool.release_sync(entry);
                err = "contig_snapshot_mtp: peer multicast failed";
                return false;
            }
            pool.note_clone(n_peers);
        }
        pool.release_async(entry, stream);
        return true;
    }

    // Pool allocation declined (VRAM floor active): still multicast directly from src -> peers.
    if (peers != nullptr && n_peers > 0 && n_peers <= kContigMaxFanout) {
        ContigCopyRegion regs[kContigMtpMaxRegions]{};
        for (int r = 0; r < src_info.n_regions; ++r) {
            regs[r].src = src_info.ptrs[r];
            regs[r].bytes = src_info.bytes[r];
        }
        for (int p = 0; p < n_peers; ++p) {
            ContigMtpLayoutInfo pi{};
            if (peers[p] == nullptr || !contig_extract_mtp_qsa_regions_agx(*peers[p], draft_g, mtp_upto, pi, err) ||
                pi.n_regions != src_info.n_regions) {
                return false;
            }
            for (int r = 0; r < src_info.n_regions; ++r) {
                if (pi.bytes[r] != src_info.bytes[r]) return false;
                regs[r].dsts[p] = pi.ptrs[r];
            }
        }
        zero_peers();
        if (!cuda::contig_snapshot_multicast_copy_cuda(
                regs, src_info.n_regions, n_peers, env().contig_snapshot_stream_st, device, stream)) {
            err = "contig_snapshot_mtp: direct multicast fallback failed";
            return false;
        }
    }
    return true;
}

bool contig_snapshot_p2p_copy_mtp_to_peer_agx(int src_dev,
                                              const strata::core::QsaState& src,
                                              int dst_dev,
                                              strata::core::QsaState& dst_rep,
                                              strata::core::QsaState* const* dst_peers_rest,
                                              int n_rest,
                                              const int64_t* ids,
                                              int64_t prefix_len,
                                              uint64_t lora_epoch,
                                              const strata::core::ModelGeometry& draft_g,
                                              void* dst_stream,
                                              std::string& err) noexcept {
    const int64_t mtp_upto = contig_mtp_prefix_cells_agx(prefix_len);
    if (!env().contig_snapshot_clone || !env().contig_snapshot_mtp || ids == nullptr ||
        prefix_len < std::max<int64_t>(2, env().contig_snapshot_min_prefix) || mtp_upto <= 0) {
        return false;
    }
    ContigMtpLayoutInfo src_info{}, rep_info{};
    if (!contig_extract_mtp_qsa_regions_agx(src, draft_g, mtp_upto, src_info, err) ||
        !contig_extract_mtp_qsa_regions_agx(dst_rep, draft_g, mtp_upto, rep_info, err) ||
        src_info.n_regions != rep_info.n_regions ||
        src_info.kv_format != rep_info.kv_format ||
        src_info.kv_rot != rep_info.kv_rot) {
        return false;
    }
    for (int r = 0; r < src_info.n_regions; ++r) {
        if (src_info.bytes[r] != rep_info.bytes[r]) return false;
    }
    const strata::core::OnDevice on(dst_dev);
    const cudaStream_t cs = static_cast<cudaStream_t>(dst_stream);
    strata::core::qsa_state_zero(dst_rep, draft_g, dst_stream);
    kv_lookahead_invalidate_state_agx(&dst_rep);
    for (int r = 0; r < src_info.n_regions; ++r) {
        if (src_info.bytes[r] == 0ULL) continue;
        if (cudaMemcpyPeerAsync(rep_info.ptrs[r], dst_dev, src_info.ptrs[r], src_dev,
                                static_cast<size_t>(src_info.bytes[r]), cs) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "contig_snapshot_mtp: cudaMemcpyPeerAsync failed";
            return false;
        }
    }
    // Cache immutable MTP snapshot on `dst_dev` (<= 128 MiB cap) & locally multicast to remaining peers on `dst_dev`.
    return contig_snapshot_capture_and_multicast_mtp_agx(
        dst_dev, ids, prefix_len, lora_epoch, dst_rep, dst_peers_rest, n_rest, draft_g, dst_stream, err);
}

bool contig_snapshot_try_restore_mtp_from_peer_pool_agx(int src_dev,
                                                        int dst_dev,
                                                        const int64_t* ids,
                                                        int64_t prefix_len,
                                                        uint64_t lora_epoch,
                                                        strata::core::QsaState* const* dsts,
                                                        int n_dst,
                                                        const strata::core::ModelGeometry& draft_g,
                                                        void* dst_stream,
                                                        std::string& err) noexcept {
    const int64_t mtp_upto = contig_mtp_prefix_cells_agx(prefix_len);
    if (!env().contig_snapshot_clone || !env().contig_snapshot_mtp || ids == nullptr ||
        prefix_len < std::max<int64_t>(2, env().contig_snapshot_min_prefix) || mtp_upto <= 0 ||
        dsts == nullptr || n_dst <= 0 || n_dst > kContigMaxFanout || dsts[0] == nullptr) {
        return false;
    }
    ContigMtpLayoutInfo d0{};
    if (!contig_extract_mtp_qsa_regions_agx(*dsts[0], draft_g, mtp_upto, d0, err)) return false;

    ContigSnapshotKey key{};
    contig_prefix_hash128_i64(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.kv_format = d0.kv_format;
    key.kv_rot = d0.kv_rot;
    key.has_mtp_kv = 1u;
    key.stage_idx = 0xFFFFu;
    key.device = src_dev;

    auto& src_pool = contig_snapshot_mtp_pool_agx(src_dev);
    ContigSnapshotEntry* entry = src_pool.acquire(key);
    if (entry == nullptr) return false;
    if (entry->layout.n_regions != d0.n_regions) {
        src_pool.release_sync(entry);
        return false;
    }
    for (int r = 0; r < d0.n_regions; ++r) {
        if (entry->layout.sizes[r] != d0.bytes[r]) {
            src_pool.release_sync(entry);
            return false;
        }
    }

    const strata::core::OnDevice on(dst_dev);
    const cudaStream_t cs = static_cast<cudaStream_t>(dst_stream);
    strata::core::qsa_state_zero(*dsts[0], draft_g, dst_stream);
    kv_lookahead_invalidate_state_agx(dsts[0]);
    bool p2p_ok = true;
    for (int r = 0; r < d0.n_regions; ++r) {
        if (d0.bytes[r] == 0ULL) continue;
        if (cudaMemcpyPeerAsync(d0.ptrs[r], dst_dev, entry->region_ptr(r), src_dev,
                                static_cast<size_t>(d0.bytes[r]), cs) != cudaSuccess) {
            (void) cudaGetLastError();
            p2p_ok = false;
            break;
        }
    }
    if (p2p_ok && cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        p2p_ok = false;
    }
    // Release `entry` strictly AFTER `dst_stream` completed reading `src_dev`'s immutable slab.
    src_pool.release_sync(entry);
    if (!p2p_ok) {
        err = "contig_snapshot_mtp: peer pool cudaMemcpyPeerAsync failed";
        return false;
    }
    return contig_snapshot_capture_and_multicast_mtp_agx(
        dst_dev, ids, prefix_len, lora_epoch, *dsts[0],
        (n_dst > 1) ? &dsts[1] : nullptr, n_dst - 1, draft_g, dst_stream, err);
}

bool contig_extract_session_regions_agx(const strata::core::SessionState& ss,
                                        const strata::core::ModelGeometry& g,
                                        int64_t upto,
                                        ContigSessionLayoutInfo& out,
                                        std::string& err) noexcept {
    out = {};
    if (upto <= 0 || ss.meta_only || ss.shared_kv != nullptr || ss.gdn_defer != nullptr) return false;
    if (env().gdn_cow_fork || (gdn_replay_ssm_or_state16_active_agx() && !gdn_deltalog_split4_enabled_agx())) return false;
    if (upto > ss.max_cells) return false;

    strata::core::ConversationStateSizes z{};
    if (!strata::core::conversation_session_sizes(g, ss, z, err)) {
        err.clear();
        return false;
    }

    auto push = [&](void* ptr, uint64_t bytes) -> bool {
        if (bytes == 0ULL) return true;
        if (ptr == nullptr || out.n_regions >= kContigMaxRegions) return false;
        out.ptrs[out.n_regions] = ptr;
        out.bytes[out.n_regions] = bytes;
        ++out.n_regions;
        return true;
    };

    if (z.gdn > 0 && !push(ss.gdn_state, static_cast<uint64_t>(z.gdn))) return false;
    if (ss.ple_hist != nullptr && z.ple > 0 && !push(ss.ple_hist, static_cast<uint64_t>(z.ple))) return false;

    if (env().qsa_indexer_tc_zeroshadow == 0 &&
        (env().qsa_indexer_tc != 0 || env().vulcan_qsa_coarse_s4 != 0)) {
        // Fail closed when external QSA indexer shadows are active (Zero-Shadow off):
        // upstream conversation_snapshot.cpp resyncs both qsa_indexer_tc & qsa_coarse_s4 shadows.
        return false;
    }

    const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(ss.qsa_alloc, 0));
    auto push_host = [&](const strata::core::QsaState& st, void* dev_alias, uint64_t bytes) -> bool {
        if (bytes == 0ULL) return true;
        if (dev_alias == nullptr || out.n_host_regions >= kContigMaxRegions) return false;
        void* cpu_ptr = nullptr;
        if (st.host_cpu_base != nullptr && st.host_device_base != nullptr && st.host_allocation_bytes > 0u) {
            const uintptr_t alias = reinterpret_cast<uintptr_t>(dev_alias);
            const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_device_base);
            if (alias < base || (alias - base) > st.host_allocation_bytes ||
                bytes > static_cast<uint64_t>(st.host_allocation_bytes - (alias - base))) {
                return false;
            }
            cpu_ptr = st.host_cpu_base + (alias - base);
        }
        out.host_cpu_ptrs[out.n_host_regions] = cpu_ptr;
        out.host_dev_ptrs[out.n_host_regions] = dev_alias;
        out.host_bytes[out.n_host_regions] = bytes;
        ++out.n_host_regions;
        return true;
    };

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cur_dev = 0;
    }
    const uint64_t eff_min_free_mib = contig_snapshot_effective_min_free_bytes_agx(cur_dev) >> 20;
    const uint64_t eff_pool_mib = contig_snapshot_pool_budget_bytes_for_dev_agx(cur_dev) >> 20;

    bool set_meta = false;
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        // Support flat contiguous VRAM private slots (`kv_mode==0`) AND WDDM streamed KV
        // (`kv_mode==1`) ONLY with explicit `st.host` mirror + `min_free_mib >= 1350 && pool_mib <= 512`.
        if (st.shared_kv != nullptr || st.idx_pooled_shared ||
            (st.kv_mode != 0 && st.kv_mode != 1) ||
            st.idx_pooled_q8 != nullptr || st.idx_pooled_f16 || st.kv_ring_cells > 0) {
            return false;
        }
        if (st.kv_mode == 1) {
            const auto& m = st.map;
            const bool map_valid = (m.n_blocks == st.n_pages && m.n_slots == st.n_slots &&
                                    m.n_slots > 0 && m.page_table != nullptr && m.slot_block != nullptr &&
                                    m.slot_stamp != nullptr && m.slot_ref != nullptr &&
                                    m.ctl != nullptr && m.miss_block != nullptr && m.miss_slot != nullptr);
            if (!contig_kv_mode1_policy_ok_agx(eff_min_free_mib, eff_pool_mib, st.host.present(), map_valid)) {
                return false;
            }
        }
        std::array<uint64_t, 5> parts{};
        if (!strata::core::conversation_kv_part_sizes(st, g, upto, /*index=*/true, parts, err)) {
            err.clear();
            return false;
        }
        if (!set_meta) {
            out.kv_format = st.kv_hybrid ? 3u : (st.kv_q4 ? 2u : (st.kv_int8 ? 1u : 0u));
            out.kv_rot = st.kv_rot ? 1u : 0u;
            const int zs_tag = qsa_indexer_tc_snapshot_tag_agx(st.idx_pooled);
            out.zs_mode = (zs_tag > 0) ? static_cast<uint8_t>(zs_tag & 0xFF) : 0u;
            out.kv_mode = static_cast<uint8_t>(st.kv_mode);
            set_meta = true;
        } else if (out.kv_mode != static_cast<uint8_t>(st.kv_mode)) {
            return false;
        }
        if (st.kv_mode == 0) {
            void* k_ptr = st.kv_hybrid ? static_cast<void*>(st.k_q)
                        : (st.kv_q4    ? static_cast<void*>(st.k_q4)
                        : (st.kv_int8  ? static_cast<void*>(st.k_q)
                                       : static_cast<void*>(st.k_pool)));
            void* v_ptr = st.kv_hybrid ? static_cast<void*>(st.v_q4)
                        : (st.kv_q4    ? static_cast<void*>(st.v_q4)
                        : (st.kv_int8  ? static_cast<void*>(st.v_q)
                                       : static_cast<void*>(st.v_pool)));
            void* ks_ptr = (st.kv_hybrid || st.kv_int8) ? static_cast<void*>(st.k_scale) : nullptr;
            void* vs_ptr = st.kv_int8 ? static_cast<void*>(st.v_scale) : nullptr;

            if (!push(k_ptr, parts[0])) return false;
            if (!push(v_ptr, parts[1])) return false;
            if (!push(ks_ptr, parts[2])) return false;
            if (!push(vs_ptr, parts[3])) return false;
        } else {
            // `kv_mode==1`: authoritative KV lives in `st.host.*` (explicit host mirror sync +
            // `kv_stream_reset` on restore/clone; 0 B extra GPU VRAM for KV pool).
            void* hk_ptr = st.kv_hybrid ? static_cast<void*>(st.host.k_q)
                         : (st.kv_q4    ? static_cast<void*>(st.host.k_q4)
                         : (st.kv_int8  ? static_cast<void*>(st.host.k_q)
                                        : static_cast<void*>(st.host.k_pool)));
            void* hv_ptr = st.kv_hybrid ? static_cast<void*>(st.host.v_q4)
                         : (st.kv_q4    ? static_cast<void*>(st.host.v_q4)
                         : (st.kv_int8  ? static_cast<void*>(st.host.v_q)
                                        : static_cast<void*>(st.host.v_pool)));
            void* hks_ptr = (st.kv_hybrid || st.kv_int8) ? static_cast<void*>(st.host.k_scale) : nullptr;
            void* hvs_ptr = st.kv_int8 ? static_cast<void*>(st.host.v_scale) : nullptr;

            if (!push_host(st, hk_ptr, parts[0])) return false;
            if (!push_host(st, hv_ptr, parts[1])) return false;
            if (!push_host(st, hks_ptr, parts[2])) return false;
            if (!push_host(st, hvs_ptr, parts[3])) return false;
        }
        if (!push(st.idx_pooled, parts[4])) return false;
        if (!push(st.idx_tail, static_cast<uint64_t>(z.tail))) return false;
        if (!push(st.idx_dead, static_cast<uint64_t>(z.dead))) return false;
        if (!push(st.idx_block_pos, static_cast<uint64_t>(z.block_pos))) return false;
    }
    return out.n_regions > 0;
}

namespace {

inline bool contig_copy_host_region_read_agx(const void* cpu_ptr, const void* dev_ptr,
                                             void* dst_cpu, uint64_t bytes) noexcept {
    if (bytes == 0ULL) return true;
    if (dst_cpu == nullptr) return false;
    if (cpu_ptr != nullptr) {
        std::memcpy(dst_cpu, cpu_ptr, static_cast<size_t>(bytes));
        return true;
    }
    if (dev_ptr == nullptr) return false;
    if (cudaMemcpy(dst_cpu, dev_ptr, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

inline bool contig_copy_host_region_write_agx(void* dst_cpu_ptr, void* dst_dev_ptr,
                                              const void* src_cpu, uint64_t bytes) noexcept {
    if (bytes == 0ULL) return true;
    if (src_cpu == nullptr) return false;
    if (dst_cpu_ptr != nullptr) {
        std::memcpy(dst_cpu_ptr, src_cpu, static_cast<size_t>(bytes));
        return true;
    }
    if (dst_dev_ptr == nullptr) return false;
    if (cudaMemcpy(dst_dev_ptr, src_cpu, static_cast<size_t>(bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

inline bool contig_sync_host_mirror_from_src_agx(const ContigSessionLayoutInfo& src_info,
                                                 const ContigSessionLayoutInfo* dst_infos,
                                                 int n_dst,
                                                 ContigSnapshotEntry* opt_entry,
                                                 int src_device,
                                                 void* stream,
                                                 std::string& err) noexcept {
    if (src_info.n_host_regions <= 0) return true;
    for (int d = 0; d < n_dst; ++d) {
        if (dst_infos[d].n_host_regions != src_info.n_host_regions) return false;
        for (int r = 0; r < src_info.n_host_regions; ++r) {
            if (dst_infos[d].host_bytes[r] != src_info.host_bytes[r]) return false;
        }
    }
    // Synchronize `stream` so all GPU `kv_append`/`kv_unstage_to_host` writes into `src.st.host`
    // are globally visible on the host CPU before mirroring to pool / peers.
    {
        const strata::core::OnDevice on_s(src_device);
        const cudaError_t se = (stream != nullptr) ? cudaStreamSynchronize(static_cast<cudaStream_t>(stream))
                                                   : cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            (void) cudaGetLastError();
            err = "contig_snapshot_clone: kv_mode==1 host mirror sync failed";
            return false;
        }
    }
    ContigSlabLayout hlay{};
    if (!contig_compute_slab_layout(src_info.host_bytes, src_info.n_host_regions, hlay)) return false;

    std::vector<uint8_t> scratch_buf;
    uint8_t* staging = nullptr;
    if (opt_entry != nullptr) {
        try {
            opt_entry->host_kv_blob.resize(static_cast<size_t>(hlay.total_bytes));
            opt_entry->host_layout = hlay;
            staging = opt_entry->host_kv_blob.data();
        } catch (...) {
            err = "contig_snapshot_clone: kv_mode==1 host mirror alloc failed";
            return false;
        }
    }

    for (int r = 0; r < src_info.n_host_regions; ++r) {
        const uint64_t nb = src_info.host_bytes[r];
        if (nb == 0ULL) continue;
        const void* src_cpu = src_info.host_cpu_ptrs[r];
        if (staging != nullptr) {
            uint8_t* slot_dst = staging + hlay.offsets[r];
            if (!contig_copy_host_region_read_agx(src_cpu, src_info.host_dev_ptrs[r], slot_dst, nb)) {
                err = "contig_snapshot_clone: kv_mode==1 host mirror capture read failed";
                return false;
            }
            src_cpu = slot_dst;
        } else if (src_cpu == nullptr) {
            try {
                if (scratch_buf.size() < static_cast<size_t>(nb)) scratch_buf.resize(static_cast<size_t>(nb));
            } catch (...) {
                return false;
            }
            if (!contig_copy_host_region_read_agx(nullptr, src_info.host_dev_ptrs[r], scratch_buf.data(), nb)) {
                err = "contig_snapshot_clone: kv_mode==1 host mirror read failed";
                return false;
            }
            src_cpu = scratch_buf.data();
        }
        for (int d = 0; d < n_dst; ++d) {
            if (!contig_copy_host_region_write_agx(dst_infos[d].host_cpu_ptrs[r],
                                                   dst_infos[d].host_dev_ptrs[r], src_cpu, nb)) {
                err = "contig_snapshot_clone: kv_mode==1 host mirror peer write failed";
                return false;
            }
        }
    }
    return true;
}

inline bool contig_sync_host_mirror_from_entry_agx(const ContigSnapshotEntry& entry,
                                                   const ContigSessionLayoutInfo* dst_infos,
                                                   int n_dst,
                                                   std::string& err) noexcept {
    if (n_dst <= 0 || dst_infos[0].n_host_regions <= 0) return true;
    const int nh = dst_infos[0].n_host_regions;
    if (entry.host_layout.n_regions != nh || entry.host_kv_blob.empty()) return false;
    for (int r = 0; r < nh; ++r) {
        const uint64_t nb = dst_infos[0].host_bytes[r];
        if (entry.host_layout.sizes[r] != nb) return false;
        const void* src_cpu = entry.host_region_ptr(r);
        if (nb > 0ULL && src_cpu == nullptr) return false;
        for (int d = 0; d < n_dst; ++d) {
            if (dst_infos[d].n_host_regions != nh || dst_infos[d].host_bytes[r] != nb) return false;
            if (!contig_copy_host_region_write_agx(dst_infos[d].host_cpu_ptrs[r],
                                                   dst_infos[d].host_dev_ptrs[r], src_cpu, nb)) {
                err = "contig_snapshot_clone: kv_mode==1 host mirror restore write failed";
                return false;
            }
        }
    }
    return true;
}

inline void contig_reset_stream_maps_for_session_agx(strata::core::SessionState& ss, void* stream) noexcept {
    const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(ss.qsa_alloc, 0));
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        if (st.kv_mode == 1) {
            strata::kernels::kv_stream_reset(st.map, stream);
        }
    }
}

}  // namespace

bool contig_snapshot_try_clone_session_agx(const strata::core::SessionState& from,
                                           strata::core::SessionState& to,
                                           const strata::core::ModelGeometry& g,
                                           int64_t upto,
                                           const int32_t* ids,
                                           int64_t ids_len,
                                           int device,
                                           void* stream,
                                           std::string& err) noexcept {
    if (!env().contig_snapshot_clone || upto <= 0) return false;
    ContigSessionLayoutInfo src_info{}, dst_info{};
    if (!contig_extract_session_regions_agx(from, g, upto, src_info, err) ||
        !contig_extract_session_regions_agx(to, g, upto, dst_info, err)) {
        return false;
    }
    if (src_info.n_regions != dst_info.n_regions ||
        src_info.kv_format != dst_info.kv_format ||
        src_info.kv_rot != dst_info.kv_rot ||
        src_info.zs_mode != dst_info.zs_mode ||
        src_info.kv_mode != dst_info.kv_mode ||
        src_info.n_host_regions != dst_info.n_host_regions) {
        return false;
    }
    ContigCopyRegion regs[kContigMaxRegions]{};
    for (int r = 0; r < src_info.n_regions; ++r) {
        if (src_info.bytes[r] != dst_info.bytes[r]) return false;
        regs[r].src = src_info.ptrs[r];
        regs[r].dsts[0] = dst_info.ptrs[r];
        regs[r].bytes = src_info.bytes[r];
    }
    const strata::core::OnDevice on(device);
    if (src_info.kv_mode == 1 &&
        !contig_sync_host_mirror_from_src_agx(src_info, &dst_info, 1, nullptr, device, stream, err)) {
        return false;
    }
    if (gdn_deltalog_split4_enabled_agx()) {
        // Materialize pending DeltaLog rank-1 updates into `from.gdn_state` BEFORE D2D clone,
        // and reset `to`'s ring metadata so `to` starts clean with head_len=0 after receiving `gdn_state`.
        from.flush_gdn_deferred(stream);
        (void) to.reset_gdn_deferred(stream);
    }
    if (!cuda::contig_snapshot_multicast_copy_cuda(
            regs, src_info.n_regions, /*fanout=*/1, env().contig_snapshot_stream_st, device, stream)) {
        err = "contig_snapshot_clone: 1-to-1 fused copy failed";
        return false;
    }
    if (dst_info.kv_mode == 1) contig_reset_stream_maps_for_session_agx(to, stream);
    static std::atomic<bool> s_logged_contig_clone{false};
    if (!s_logged_contig_clone.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] contig_snapshot_clone: active (regions=%d)\n", src_info.n_regions);
    }
    if (ids != nullptr && ids_len >= upto) {
        to.ple_prev[0] = (upto >= 2) ? ids[upto - 2] : -1;
        to.ple_prev[1] = (upto >= 1) ? ids[upto - 1] : -1;
    } else {
        to.ple_prev[0] = from.ple_prev[0];
        to.ple_prev[1] = from.ple_prev[1];
    }
    invalidate_kv_lookahead_for_session(to);
    return true;
}

bool contig_snapshot_multicast_from_session_agx(const strata::core::SessionState& src,
                                                int src_device,
                                                strata::core::SessionState* const* dsts,
                                                int n_dst,
                                                int dst_device,
                                                const strata::core::ModelGeometry& g,
                                                int64_t upto,
                                                const int32_t ple_prev[2],
                                                void* stream,
                                                std::string& err) noexcept {
    if (dsts == nullptr || n_dst <= 0 || n_dst > kContigMaxFanout || upto <= 0) return false;
    ContigSessionLayoutInfo src_info{};
    if (!contig_extract_session_regions_agx(src, g, upto, src_info, err)) return false;

    ContigCopyRegion regs[kContigMaxRegions]{};
    for (int r = 0; r < src_info.n_regions; ++r) {
        regs[r].src = src_info.ptrs[r];
        regs[r].bytes = src_info.bytes[r];
    }
    std::vector<ContigSessionLayoutInfo> dst_infos(static_cast<size_t>(n_dst));
    for (int d = 0; d < n_dst; ++d) {
        if (dsts[d] == nullptr) return false;
        ContigSessionLayoutInfo& di = dst_infos[static_cast<size_t>(d)];
        if (!contig_extract_session_regions_agx(*dsts[d], g, upto, di, err)) return false;
        if (di.n_regions != src_info.n_regions || di.kv_format != src_info.kv_format ||
            di.kv_rot != src_info.kv_rot || di.zs_mode != src_info.zs_mode ||
            di.kv_mode != src_info.kv_mode || di.n_host_regions != src_info.n_host_regions) {
            return false;
        }
        for (int r = 0; r < src_info.n_regions; ++r) {
            if (di.bytes[r] != src_info.bytes[r]) return false;
            regs[r].dsts[d] = di.ptrs[r];
        }
    }

    const strata::core::OnDevice on(dst_device);
    if (src_info.kv_mode == 1 &&
        !contig_sync_host_mirror_from_src_agx(src_info, dst_infos.data(), n_dst, nullptr, src_device, stream, err)) {
        return false;
    }
    if (gdn_deltalog_split4_enabled_agx()) {
        if (src_device == dst_device) {
            src.flush_gdn_deferred(stream);
        } else {
            const strata::core::OnDevice on_src(src_device);
            src.flush_gdn_deferred(nullptr);
            (void) cudaDeviceSynchronize();
        }
        for (int d = 0; d < n_dst; ++d) (void) dsts[d]->reset_gdn_deferred(stream);
    }
    if (src_device == dst_device || peer_access_available(src_device, dst_device)) {
        if (!cuda::contig_snapshot_multicast_copy_cuda(
                regs, src_info.n_regions, n_dst, env().contig_snapshot_stream_st, dst_device, stream)) {
            err = "contig_snapshot_clone: multicast D2D kernel failed";
            return false;
        }
    } else {
        // Non-P2P cross-device fallback: cudaMemcpyPeerAsync for each region to dst 0, then local 1->(N-1) multicast.
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        for (int r = 0; r < src_info.n_regions; ++r) {
            if (regs[r].bytes == 0) continue;
            if (cudaMemcpyPeerAsync(regs[r].dsts[0], dst_device, regs[r].src, src_device,
                                    static_cast<size_t>(regs[r].bytes), cs) != cudaSuccess) {
                err = "contig_snapshot_clone: cudaMemcpyPeerAsync fallback failed";
                (void) cudaGetLastError();
                return false;
            }
        }
        if (n_dst > 1) {
            ContigCopyRegion local_regs[kContigMaxRegions]{};
            for (int r = 0; r < src_info.n_regions; ++r) {
                local_regs[r].src = regs[r].dsts[0];
                local_regs[r].bytes = regs[r].bytes;
                for (int d = 1; d < n_dst; ++d) local_regs[r].dsts[d - 1] = regs[r].dsts[d];
            }
            if (!cuda::contig_snapshot_multicast_copy_cuda(
                    local_regs, src_info.n_regions, n_dst - 1, env().contig_snapshot_stream_st, dst_device, stream)) {
                err = "contig_snapshot_clone: local peer fanout after P2P fallback failed";
                return false;
            }
        }
    }

    for (int d = 0; d < n_dst; ++d) {
        if (src_info.kv_mode == 1) contig_reset_stream_maps_for_session_agx(*dsts[d], stream);
        dsts[d]->ple_prev[0] = ple_prev[0];
        dsts[d]->ple_prev[1] = ple_prev[1];
        invalidate_kv_lookahead_for_session(*dsts[d]);
    }
    return true;
}

bool contig_snapshot_try_restore_multicast_agx(int stage_idx,
                                               int device,
                                               const int64_t* ids,
                                               int64_t prefix_len,
                                               uint64_t lora_epoch,
                                               strata::core::SessionState* const* dsts,
                                               int n_dst,
                                               const strata::core::ModelGeometry& g,
                                               void* stream,
                                               std::string& err,
                                               uint64_t image_key_hash,
                                               int32_t* out_mrope_delta) noexcept {
    if (!env().contig_snapshot_clone || ids == nullptr || prefix_len < env().contig_snapshot_min_prefix ||
        dsts == nullptr || n_dst <= 0 || n_dst > kContigMaxFanout) {
        return false;
    }
    std::vector<ContigSessionLayoutInfo> dst_infos(static_cast<size_t>(n_dst));
    ContigSessionLayoutInfo& d0 = dst_infos[0];
    if (dsts[0] == nullptr || !contig_extract_session_regions_agx(*dsts[0], g, prefix_len, d0, err)) return false;

    ContigSnapshotKey key{};
    contig_prefix_hash128_i64(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.image_key_hash = image_key_hash;
    key.kv_format = d0.kv_format;
    key.kv_rot = d0.kv_rot;
    key.zs_mode = d0.zs_mode;
    key.kv_mode = d0.kv_mode;
    key.stage_idx = static_cast<uint32_t>(std::max(0, stage_idx));
    key.device = device;

    auto& pool = contig_snapshot_stage_pool_agx(stage_idx, device);
    ContigSnapshotEntry* entry = pool.acquire(key);
    if (entry == nullptr) return false;

    if (entry->layout.n_regions != d0.n_regions) {
        pool.release_sync(entry);
        return false;
    }

    ContigCopyRegion regs[kContigMaxRegions]{};
    for (int r = 0; r < d0.n_regions; ++r) {
        if (entry->layout.sizes[r] != d0.bytes[r]) {
            pool.release_sync(entry);
            return false;
        }
        regs[r].src = entry->region_ptr(r);
        regs[r].dsts[0] = d0.ptrs[r];
        regs[r].bytes = d0.bytes[r];
    }
    for (int d = 1; d < n_dst; ++d) {
        ContigSessionLayoutInfo& di = dst_infos[static_cast<size_t>(d)];
        if (dsts[d] == nullptr || !contig_extract_session_regions_agx(*dsts[d], g, prefix_len, di, err) ||
            di.n_regions != d0.n_regions || di.kv_format != d0.kv_format ||
            di.kv_rot != d0.kv_rot || di.zs_mode != d0.zs_mode ||
            di.kv_mode != d0.kv_mode || di.n_host_regions != d0.n_host_regions) {
            pool.release_sync(entry);
            return false;
        }
        for (int r = 0; r < d0.n_regions; ++r) {
            if (di.bytes[r] != d0.bytes[r]) {
                pool.release_sync(entry);
                return false;
            }
            regs[r].dsts[d] = di.ptrs[r];
        }
    }

    const strata::core::OnDevice on(device);
    if (d0.kv_mode == 1 &&
        !contig_sync_host_mirror_from_entry_agx(*entry, dst_infos.data(), n_dst, err)) {
        pool.release_sync(entry);
        return false;
    }
    if (gdn_deltalog_split4_enabled_agx()) {
        for (int d = 0; d < n_dst; ++d) (void) dsts[d]->reset_gdn_deferred(stream);
    }
    const bool ok = cuda::contig_snapshot_multicast_copy_cuda(
        regs, d0.n_regions, n_dst, env().contig_snapshot_stream_st, device, stream);
    if (!ok) {
        pool.release_sync(entry);
        err = "contig_snapshot_clone: pool restore multicast failed";
        return false;
    }
    for (int d = 0; d < n_dst; ++d) {
        if (d0.kv_mode == 1) contig_reset_stream_maps_for_session_agx(*dsts[d], stream);
        dsts[d]->ple_prev[0] = entry->ple_prev[0];
        dsts[d]->ple_prev[1] = entry->ple_prev[1];
        invalidate_kv_lookahead_for_session(*dsts[d]);
    }
    if (out_mrope_delta != nullptr) *out_mrope_delta = entry->mrope_delta;
    pool.note_clone(n_dst);
    pool.release_async(entry, stream);
    return true;
}

bool contig_snapshot_try_restore_single_i32_agx(int stage_idx,
                                                int device,
                                                const int32_t* ids,
                                                int64_t prefix_len,
                                                uint64_t lora_epoch,
                                                strata::core::SessionState& dst,
                                                const strata::core::ModelGeometry& g,
                                                void* stream,
                                                std::string& err,
                                                uint64_t image_key_hash,
                                                int32_t* out_mrope_delta) noexcept {
    if (!env().contig_snapshot_clone || ids == nullptr || prefix_len < env().contig_snapshot_min_prefix) return false;
    ContigSessionLayoutInfo d0{};
    if (!contig_extract_session_regions_agx(dst, g, prefix_len, d0, err)) return false;

    ContigSnapshotKey key{};
    contig_prefix_hash128_i32(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.image_key_hash = image_key_hash;
    key.kv_format = d0.kv_format;
    key.kv_rot = d0.kv_rot;
    key.zs_mode = d0.zs_mode;
    key.kv_mode = d0.kv_mode;
    key.stage_idx = static_cast<uint32_t>(std::max(0, stage_idx));
    key.device = device;

    auto& pool = contig_snapshot_stage_pool_agx(stage_idx, device);
    ContigSnapshotEntry* entry = pool.acquire(key);
    if (entry == nullptr) return false;

    if (entry->layout.n_regions != d0.n_regions) {
        pool.release_sync(entry);
        return false;
    }
    ContigCopyRegion regs[kContigMaxRegions]{};
    for (int r = 0; r < d0.n_regions; ++r) {
        if (entry->layout.sizes[r] != d0.bytes[r]) {
            pool.release_sync(entry);
            return false;
        }
        regs[r].src = entry->region_ptr(r);
        regs[r].dsts[0] = d0.ptrs[r];
        regs[r].bytes = d0.bytes[r];
    }
    const strata::core::OnDevice on(device);
    if (d0.kv_mode == 1 &&
        !contig_sync_host_mirror_from_entry_agx(*entry, &d0, 1, err)) {
        pool.release_sync(entry);
        return false;
    }
    if (gdn_deltalog_split4_enabled_agx()) {
        (void) dst.reset_gdn_deferred(stream);
    }
    const bool ok = cuda::contig_snapshot_multicast_copy_cuda(
        regs, d0.n_regions, /*fanout=*/1, env().contig_snapshot_stream_st, device, stream);
    if (!ok) {
        pool.release_sync(entry);
        err = "contig_snapshot_clone: pool single restore failed";
        return false;
    }
    if (d0.kv_mode == 1) contig_reset_stream_maps_for_session_agx(dst, stream);
    dst.ple_prev[0] = entry->ple_prev[0];
    dst.ple_prev[1] = entry->ple_prev[1];
    invalidate_kv_lookahead_for_session(dst);
    if (out_mrope_delta != nullptr) *out_mrope_delta = entry->mrope_delta;
    pool.note_clone(1);
    pool.release_async(entry, stream);
    return true;
}

bool contig_snapshot_capture_and_multicast_agx(int stage_idx,
                                               int device,
                                               const int64_t* ids,
                                               int64_t prefix_len,
                                               uint64_t lora_epoch,
                                               const strata::core::SessionState& src,
                                               strata::core::SessionState* const* peers,
                                               int n_peers,
                                               const strata::core::ModelGeometry& g,
                                               void* stream,
                                               std::string& err,
                                               uint64_t image_key_hash,
                                               int32_t mrope_delta) noexcept {
    if (!env().contig_snapshot_clone || ids == nullptr || prefix_len < env().contig_snapshot_min_prefix) return false;
    if (n_peers < 0 || n_peers > kContigMaxFanout) return false;
    ContigSessionLayoutInfo src_info{};
    if (!contig_extract_session_regions_agx(src, g, prefix_len, src_info, err)) return false;

    ContigSlabLayout slab_layout{};
    if (!contig_compute_slab_layout(src_info.bytes, src_info.n_regions, slab_layout)) return false;

    const int32_t ple_prev[2] = {
        (prefix_len >= 2) ? static_cast<int32_t>(ids[prefix_len - 2]) : -1,
        (prefix_len >= 1) ? static_cast<int32_t>(ids[prefix_len - 1]) : -1,
    };

    ContigSnapshotKey key{};
    contig_prefix_hash128_i64(ids, prefix_len, key.prefix_hash_lo, key.prefix_hash_hi);
    key.prefix_len = prefix_len;
    key.lora_epoch = lora_epoch;
    key.image_key_hash = image_key_hash;
    key.kv_format = src_info.kv_format;
    key.kv_rot = src_info.kv_rot;
    key.zs_mode = src_info.zs_mode;
    key.kv_mode = src_info.kv_mode;
    key.stage_idx = static_cast<uint32_t>(std::max(0, stage_idx));
    key.device = device;

    auto& pool = contig_snapshot_stage_pool_agx(stage_idx, device);
    if (src_info.kv_mode == 1) {
        // Enforce WDDM DXGI wall (>= 1350 MiB free & <= 512 MiB pool) on the live pool instance.
        const auto pst = pool.stats();
        const uint64_t safe_budget = std::min<uint64_t>(pst.budget_bytes, kContigKvMode1MaxPoolMib << 20);
        const uint64_t safe_floor = std::max<uint64_t>(pst.min_free_bytes, kContigKvMode1MinFreeMib << 20);
        if (safe_budget != pst.budget_bytes || safe_floor != pst.min_free_bytes) {
            pool.configure(safe_budget, safe_floor);
        }
    }
    // Keep only current LoRA epoch snapshots hot in pool (O(1) stale LoRA invalidation).
    (void) pool.invalidate_except_lora_epoch(lora_epoch);

    std::vector<ContigSessionLayoutInfo> peer_infos;
    if (peers != nullptr && n_peers > 0) {
        peer_infos.resize(static_cast<size_t>(n_peers));
        for (int p = 0; p < n_peers; ++p) {
            if (peers[p] == nullptr ||
                !contig_extract_session_regions_agx(*peers[p], g, prefix_len, peer_infos[static_cast<size_t>(p)], err) ||
                peer_infos[static_cast<size_t>(p)].n_regions != src_info.n_regions ||
                peer_infos[static_cast<size_t>(p)].kv_format != src_info.kv_format ||
                peer_infos[static_cast<size_t>(p)].kv_rot != src_info.kv_rot ||
                peer_infos[static_cast<size_t>(p)].zs_mode != src_info.zs_mode ||
                peer_infos[static_cast<size_t>(p)].kv_mode != src_info.kv_mode ||
                peer_infos[static_cast<size_t>(p)].n_host_regions != src_info.n_host_regions) {
                return false;
            }
            for (int r = 0; r < src_info.n_regions; ++r) {
                if (peer_infos[static_cast<size_t>(p)].bytes[r] != src_info.bytes[r]) return false;
            }
        }
    }

    bool existed = false;
    ContigSnapshotEntry* entry = pool.create_pinned(key, slab_layout, ple_prev, existed, mrope_delta);

    const strata::core::OnDevice on(device);
    if (entry != nullptr) {
        if (!existed) {
            if (src_info.kv_mode == 1) {
                if (!contig_sync_host_mirror_from_src_agx(
                        src_info,
                        peer_infos.empty() ? nullptr : peer_infos.data(),
                        static_cast<int>(peer_infos.size()),
                        entry, device, stream, err)) {
                    pool.release_sync(entry, /*discard_on_fail=*/true);
                    return false;
                }
            }
            // Single-launch 1-to-(1 + n_peers) multicast directly from `src` into BOTH the immutable pool
            // slab AND all peer slots simultaneously when `1 + n_peers <= kContigMaxFanout`, or into the
            // slab first then 1-to-n_peers from the immutable slab.
            ContigCopyRegion regs[kContigMaxRegions]{};
            for (int r = 0; r < src_info.n_regions; ++r) {
                regs[r].src = src_info.ptrs[r];
                regs[r].dsts[0] = const_cast<void*>(entry->region_ptr(r));
                regs[r].bytes = src_info.bytes[r];
            }
            int fanout = 1;
            const bool fuse_peers = (peers != nullptr && n_peers > 0 && (1 + n_peers) <= kContigMaxFanout);
            if (fuse_peers) {
                for (int p = 0; p < n_peers; ++p) {
                    const ContigSessionLayoutInfo& pi = peer_infos[static_cast<size_t>(p)];
                    for (int r = 0; r < src_info.n_regions; ++r) {
                        regs[r].dsts[1 + p] = pi.ptrs[r];
                    }
                }
                fanout = 1 + n_peers;
            }
            if (gdn_deltalog_split4_enabled_agx()) {
                src.flush_gdn_deferred(stream);
                if (fuse_peers) {
                    for (int p = 0; p < n_peers; ++p) (void) peers[p]->reset_gdn_deferred(stream);
                }
            }
            if (!cuda::contig_snapshot_multicast_copy_cuda(
                    regs, src_info.n_regions, fanout, env().contig_snapshot_stream_st, device, stream)) {
                pool.release_sync(entry, /*discard_on_fail=*/true);
                err = "contig_snapshot_clone: capture multicast failed";
                return false;
            }
            if (fuse_peers) {
                for (int p = 0; p < n_peers; ++p) {
                    if (src_info.kv_mode == 1) contig_reset_stream_maps_for_session_agx(*peers[p], stream);
                    peers[p]->ple_prev[0] = ple_prev[0];
                    peers[p]->ple_prev[1] = ple_prev[1];
                    invalidate_kv_lookahead_for_session(*peers[p]);
                }
                pool.note_clone(n_peers);
                pool.release_async(entry, stream);
                return true;
            }
            // If n_peers == 0, just release async; if n_peers >= kContigMaxFanout, fan out from immutable entry below.
            if (peers == nullptr || n_peers <= 0) {
                pool.release_async(entry, stream);
                return true;
            }
        }
        // Snapshot already existed (or n_peers exceeded fused fanout): multicast from immutable pool slab.
        if (peers != nullptr && n_peers > 0) {
            if (existed && src_info.kv_mode == 1 &&
                !contig_sync_host_mirror_from_entry_agx(*entry, peer_infos.data(), n_peers, err)) {
                pool.release_sync(entry);
                return false;
            }
            ContigCopyRegion regs[kContigMaxRegions]{};
            for (int r = 0; r < src_info.n_regions; ++r) {
                regs[r].src = entry->region_ptr(r);
                regs[r].bytes = src_info.bytes[r];
            }
            for (int p = 0; p < n_peers; ++p) {
                const ContigSessionLayoutInfo& pi = peer_infos[static_cast<size_t>(p)];
                for (int r = 0; r < src_info.n_regions; ++r) {
                    regs[r].dsts[p] = pi.ptrs[r];
                }
            }
            if (gdn_deltalog_split4_enabled_agx()) {
                for (int p = 0; p < n_peers; ++p) (void) peers[p]->reset_gdn_deferred(stream);
            }
            if (!cuda::contig_snapshot_multicast_copy_cuda(
                    regs, src_info.n_regions, n_peers, env().contig_snapshot_stream_st, device, stream)) {
                pool.release_sync(entry);
                err = "contig_snapshot_clone: peer multicast from existing snapshot failed";
                return false;
            }
            for (int p = 0; p < n_peers; ++p) {
                if (src_info.kv_mode == 1) contig_reset_stream_maps_for_session_agx(*peers[p], stream);
                peers[p]->ple_prev[0] = ple_prev[0];
                peers[p]->ple_prev[1] = ple_prev[1];
                invalidate_kv_lookahead_for_session(*peers[p]);
            }
            pool.note_clone(n_peers);
        }
        pool.release_async(entry, stream);
        return true;
    }

    // Pool allocation declined (e.g. free VRAM floor active):
    // still multicast directly from `src` to `peers` (zero VRAM overhead) so shared-prefix prefill is still saved.
    if (peers != nullptr && n_peers > 0) {
        return contig_snapshot_multicast_from_session_agx(
            src, device, peers, n_peers, device, g, prefix_len, ple_prev, stream, err);
    }
    return true;
}

#endif  // !STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE

bool contig_snapshot_sync_stream_agx(int device, void* stream) noexcept {
#ifdef STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE
    (void) device;
    (void) stream;
    return true;
#else
    const strata::core::OnDevice on(device);
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#endif
}

}  // namespace strata::agx
