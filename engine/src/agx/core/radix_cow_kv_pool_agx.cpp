// src/agx/core/radix_cow_kv_pool_agx.cpp - Zero-Copy Shared-Prefix Radix-COW Paged KV Pool sidecar.
//
// Opt-in via STRATA_KV_RADIX_COW=1 (default=0). Keeps upstream SharedKvPool byte-identical when off.

#include "strata/agx/radix_cow_kv_pool.hpp"

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <vector>

namespace strata::agx {

namespace {

inline constexpr uint64_t kRadixPackStageMaxBytes = 8ull << 20;      // 8 MiB bounded staging slice
inline constexpr uint64_t kRadixMinFreeVramHeadroom = 700ull << 20;  // 700 MiB headroom floor

std::atomic<bool> g_test_capturing{false};

inline bool radix_stream_is_capturing(void* stream) noexcept {
    if (g_test_capturing.load(std::memory_order_acquire)) return true;
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    return cuda::radix_cow_stream_is_capturing(stream);
#else
    (void) stream;
    return false;
#endif
}

inline uint64_t rotl64(uint64_t x, int b) noexcept {
    return (x << b) | (x >> (64 - b));
}

// 4-word SipHash-inspired ARX permutation (deterministic across all platforms, zero deps).
struct Sponge256 {
    uint64_t v0 = 0x736f6d6570736575ull;
    uint64_t v1 = 0x646f72616e646f6dull;
    uint64_t v2 = 0x6c7967656e657261ull;
    uint64_t v3 = 0x7465646279746573ull;

    inline void round() noexcept {
        v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
        v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
        v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
        v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
    }

    inline void absorb(uint64_t m) noexcept {
        v3 ^= m;
        round();
        round();
        v0 ^= m;
    }

    inline RadixHash128 finalize() noexcept {
        v2 ^= 0xeeull;
        round();
        round();
        round();
        round();
        const uint64_t lo = v0 ^ v1 ^ v2 ^ v3;
        v1 ^= 0xddull;
        round();
        round();
        round();
        round();
        const uint64_t hi = v0 ^ v1 ^ v2 ^ v3;
        return RadixHash128{lo, hi};
    }
};

inline uint64_t pack_ns_flags(const RadixNamespace& ns) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(ns.kv_format)) & 0xffffffffull) |
           (ns.kv_rot ? (1ull << 32) : 0ull) |
           (ns.idx_pooled ? (1ull << 33) : 0ull);
}

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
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

void* arena_layer_array_ptr(const strata::core::SharedKvArena& a, int64_t local_layer, int array_idx) noexcept {
    if (local_layer < 0 || local_layer >= static_cast<int64_t>(a.layers.size())) return nullptr;
    const strata::core::SharedKvLayer& ly = a.layers[static_cast<size_t>(local_layer)];
    if (a.kv_format == strata::kernels::kKvHybrid) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q4;
        if (array_idx == 2) return ly.k_scale;
        return nullptr;
    }
    if (a.kv_format == strata::kernels::kKvQ4) {
        if (array_idx == 0) return ly.k_q4;
        if (array_idx == 1) return ly.v_q4;
        return nullptr;
    }
    if (a.kv_format == strata::kernels::kKvInt8) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q;
        if (array_idx == 2) return ly.k_scale;
        if (array_idx == 3) return ly.v_scale;
        return nullptr;
    }
    if (array_idx == 0) return ly.k_pool;
    if (array_idx == 1) return ly.v_pool;
    return nullptr;
}

float* arena_layer_idx_ptr(const strata::core::SharedKvArena& a, int64_t local_layer) noexcept {
    if (!a.idx_pooled_enabled || local_layer < 0 || local_layer >= static_cast<int64_t>(a.idx_pooled.size())) {
        return nullptr;
    }
    return a.idx_pooled[static_cast<size_t>(local_layer)];
}

// Live registry of radix-enabled arenas so LoRA epoch invalidations propagate automatically.
struct LiveRadixArenaRegistry {
    std::mutex mu;
    std::vector<strata::core::SharedKvArena*> arenas;

    static LiveRadixArenaRegistry& instance() {
        static LiveRadixArenaRegistry reg;
        return reg;
    }

    void add(strata::core::SharedKvArena* a) {
        if (a == nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (std::find(arenas.begin(), arenas.end(), a) == arenas.end()) {
            arenas.push_back(a);
        }
    }

    void remove(strata::core::SharedKvArena* a) {
        if (a == nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        arenas.erase(std::remove(arenas.begin(), arenas.end(), a), arenas.end());
    }
};

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
// Single-launch batched GPU sub-page / full-page CoW copy across all layers, arrays, and idx_pooled.
bool copy_physical_pages_batched_d2d(const strata::core::SharedKvArena& a,
                                     const std::vector<RadixCowCopy>& copies,
                                     cudaStream_t cs,
                                     uint64_t& launches_out,
                                     std::string& err) {
    if (copies.empty()) return true;
    const size_t n_heads = static_cast<size_t>(std::max<int64_t>(a.n_head_kv, 1));
    const size_t ps = static_cast<size_t>(std::max<int64_t>(a.page_size, 1));

    struct PlaneInfo {
        void* base = nullptr;
        uint32_t page_bytes = 0;
        uint32_t head_stride = 0;
        uint32_t cell_bytes = 0;
        uint8_t is_idx = 0;
    };
    std::vector<PlaneInfo> planes;
    planes.reserve(static_cast<size_t>(a.n_qsa_layers) * static_cast<size_t>(a.n_arrays + 1));

    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            void* base = arena_layer_array_ptr(a, l, arr);
            if (pb == 0 || base == nullptr) continue;
            PlaneInfo pi{};
            pi.base = base;
            pi.page_bytes = static_cast<uint32_t>(pb);
            if ((pb % (n_heads * ps)) == 0) {
                pi.head_stride = static_cast<uint32_t>(pb / n_heads);
                pi.cell_bytes = static_cast<uint32_t>(pi.head_stride / ps);
            }
            pi.is_idx = 0u;
            planes.push_back(pi);
        }
        if (a.idx_pooled_enabled) {
            void* idx_base = static_cast<void*>(arena_layer_idx_ptr(a, l));
            const size_t ib = a.idx_page_bytes;
            if (idx_base != nullptr && ib > 0) {
                PlaneInfo pi{};
                pi.base = idx_base;
                pi.page_bytes = static_cast<uint32_t>(ib);
                pi.head_stride = static_cast<uint32_t>(ib);
                pi.cell_bytes = 0u;
                pi.is_idx = 1u;
                planes.push_back(pi);
            }
        }
    }
    if (planes.empty()) return true;

    for (size_t p_off = 0; p_off < planes.size(); p_off += static_cast<size_t>(kRadixCowMaxPlanes)) {
        const size_t np = std::min<size_t>(static_cast<size_t>(kRadixCowMaxPlanes), planes.size() - p_off);
        for (size_t c_off = 0; c_off < copies.size(); c_off += static_cast<size_t>(kRadixCowMaxSubpageCopies)) {
            const size_t nc = std::min<size_t>(static_cast<size_t>(kRadixCowMaxSubpageCopies), copies.size() - c_off);
            RadixCowSubpageBatchDesc desc{};
            desc.n_planes = static_cast<int32_t>(np);
            desc.n_copies = static_cast<int32_t>(nc);
            desc.n_heads = static_cast<int32_t>(n_heads);
            desc.page_size = static_cast<int32_t>(ps);
            for (size_t i = 0; i < np; ++i) {
                desc.plane_base[i] = planes[p_off + i].base;
                desc.plane_page_bytes[i] = planes[p_off + i].page_bytes;
                desc.plane_head_stride[i] = planes[p_off + i].head_stride;
                desc.plane_cell_bytes[i] = planes[p_off + i].cell_bytes;
                desc.plane_is_idx[i] = planes[p_off + i].is_idx;
            }
            for (size_t j = 0; j < nc; ++j) {
                const RadixCowCopy& cc = copies[c_off + j];
                desc.src_phys[j] = cc.src_phys;
                desc.dst_phys[j] = cc.dst_phys;
                desc.copy_tokens[j] = static_cast<uint16_t>(std::max<int32_t>(0, cc.copy_tokens));
                desc.copy_idx[j] = cc.copy_idx_pooled ? 1u : 0u;
            }
            if (!cuda::radix_cow_copy_subpage_batch_cuda(desc, static_cast<void*>(cs))) {
                err = "radix_cow_kv_pool: batched GPU sub-page CoW kernel launch failed";
                return false;
            }
            ++launches_out;
        }
    }
    return true;
}

bool clone_physical_pages_batched_d2d(const strata::core::SharedKvArena& a,
                                      const int32_t* d_src_pages,
                                      const int32_t* d_dst_pages,
                                      int32_t n_pages,
                                      cudaStream_t cs,
                                      std::string& err) {
    if (n_pages <= 0) return true;
    struct PlaneEntry {
        void* base = nullptr;
        uint32_t page_bytes = 0;
    };
    std::vector<PlaneEntry> planes;
    planes.reserve(static_cast<size_t>(a.n_qsa_layers) * static_cast<size_t>(a.n_arrays + 1));
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            void* base = arena_layer_array_ptr(a, l, arr);
            if (pb > 0 && base != nullptr) {
                planes.push_back(PlaneEntry{base, static_cast<uint32_t>(pb)});
            }
        }
        if (a.idx_pooled_enabled) {
            void* idx_base = static_cast<void*>(arena_layer_idx_ptr(a, l));
            const size_t ib = a.idx_page_bytes;
            if (idx_base != nullptr && ib > 0) {
                planes.push_back(PlaneEntry{idx_base, static_cast<uint32_t>(ib)});
            }
        }
    }
    for (size_t off = 0; off < planes.size(); off += static_cast<size_t>(kRadixCowMaxPlanes)) {
        const size_t np = std::min<size_t>(static_cast<size_t>(kRadixCowMaxPlanes), planes.size() - off);
        RadixKvPlaneTable tab{};
        tab.n_planes = static_cast<int32_t>(np);
        for (size_t i = 0; i < np; ++i) {
            tab.pool_base[i] = planes[off + i].base;
            tab.page_bytes[i] = planes[off + i].page_bytes;
        }
        if (!cuda::radix_kv_clone_pages_cuda(tab, d_src_pages, d_dst_pages, n_pages, static_cast<void*>(cs))) {
            err = "radix_cow_kv_pool: batched GPU scattered page clone launch failed";
            return false;
        }
    }
    return true;
}
#endif  // !STRATA_RADIX_COW_CPU_STANDALONE

}  // namespace

// =================================================================================================
// Rolling 128-Bit Content Hash & Exact VRAM Savings Analytics
// =================================================================================================

RadixHash128 radix_root_hash(const RadixNamespace& ns, int64_t page_tokens) noexcept {
    Sponge256 sp;
    sp.absorb(0x52414449584b5631ull);  // "RADIXKV1" domain separator
    sp.absorb(ns.lora_epoch);
    sp.absorb(pack_ns_flags(ns));
    sp.absorb(static_cast<uint64_t>(page_tokens));
    return sp.finalize();
}

RadixHash128 radix_next_page_hash(const RadixHash128& parent, const int32_t* page_toks,
                                  int64_t page_tokens, int64_t logical_page,
                                  const RadixNamespace& ns) noexcept {
    Sponge256 sp;
    sp.absorb(parent.lo);
    sp.absorb(parent.hi);
    sp.absorb(ns.lora_epoch);
    sp.absorb(pack_ns_flags(ns) ^ (static_cast<uint64_t>(logical_page) * 0x9e3779b97f4a7c15ull));
    sp.absorb(static_cast<uint64_t>(page_tokens));
    if (page_toks != nullptr && page_tokens > 0) {
        int64_t i = 0;
        for (; i + 1 < page_tokens; i += 2) {
            const uint64_t lo32 = static_cast<uint32_t>(page_toks[i]);
            const uint64_t hi32 = static_cast<uint32_t>(page_toks[i + 1]);
            sp.absorb(lo32 | (hi32 << 32));
        }
        if (i < page_tokens) {
            sp.absorb(static_cast<uint64_t>(static_cast<uint32_t>(page_toks[i])) | (1ull << 63));
        }
    }
    return sp.finalize();
}

RadixVramSavingsReport compute_radix_vram_savings(int64_t n_qsa_layers, int64_t n_slots,
                                                  int64_t shared_prefix_tokens, int32_t kv_format,
                                                  bool idx_pooled_enabled, int64_t page_tokens,
                                                  int64_t n_head_kv, int64_t head_dim,
                                                  int64_t idx_dim) noexcept {
    RadixVramSavingsReport r{};
    if (n_qsa_layers <= 0 || n_slots <= 0 || shared_prefix_tokens <= 0 || page_tokens <= 0 ||
        n_head_kv <= 0 || head_dim <= 0) {
        return r;
    }
    r.n_qsa_layers = n_qsa_layers;
    r.n_slots = n_slots;
    r.shared_prefix_tokens = shared_prefix_tokens;
    r.page_tokens = page_tokens;
    r.pages_per_slot = shared_prefix_tokens / page_tokens;

    const uint64_t page_rows = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(page_tokens);
    const uint64_t q8_codes = page_rows * static_cast<uint64_t>(head_dim);
    const uint64_t q8_scales = page_rows * static_cast<uint64_t>(head_dim / strata::kernels::KV_Q8_GROUP) * 2ull;
    const uint64_t q4_bytes = page_rows * static_cast<uint64_t>(strata::kernels::kv_q4_bytes_per_head(static_cast<int>(head_dim)));
    const uint64_t f16_bytes = page_rows * static_cast<uint64_t>(head_dim) * 2ull;

    if (kv_format == strata::kernels::kKvHybrid) {
        r.bytes_per_page_per_layer = q8_codes + q4_bytes + q8_scales;
    } else if (kv_format == strata::kernels::kKvQ4) {
        r.bytes_per_page_per_layer = 2ull * q4_bytes;
    } else if (kv_format == strata::kernels::kKvInt8) {
        r.bytes_per_page_per_layer = 2ull * q8_codes + 2ull * q8_scales;
    } else {
        r.bytes_per_page_per_layer = 2ull * f16_bytes;
    }
    r.idx_bytes_per_page_per_layer = idx_pooled_enabled ? (static_cast<uint64_t>(idx_dim) * sizeof(float)) : 0ull;

    const uint64_t pages = static_cast<uint64_t>(r.pages_per_slot);
    const uint64_t layers = static_cast<uint64_t>(n_qsa_layers);
    const uint64_t slots = static_cast<uint64_t>(n_slots);

    r.single_copy_kv_bytes = layers * pages * r.bytes_per_page_per_layer;
    r.single_copy_total_bytes = layers * pages * (r.bytes_per_page_per_layer + r.idx_bytes_per_page_per_layer);
    r.naive_kv_bytes = slots * r.single_copy_kv_bytes;
    r.naive_total_bytes = slots * r.single_copy_total_bytes;
    r.radix_kv_bytes = r.single_copy_kv_bytes;
    r.radix_total_bytes = r.single_copy_total_bytes;
    r.saved_kv_bytes = r.naive_kv_bytes - r.radix_kv_bytes;
    r.saved_total_bytes = r.naive_total_bytes - r.radix_total_bytes;
    r.page_reduction_factor = (pages > 0) ? static_cast<double>(slots) : 1.0;
    return r;
}

// =================================================================================================
// RadixCowKvPool Core Implementation
// =================================================================================================

void RadixCowKvPool::init(int64_t total_pages, int64_t page_tokens) {
    total_pages_ = total_pages > 0 ? total_pages : 0;
    page_tokens_ = page_tokens > 0 ? page_tokens : 4;
    cached_unreferenced_pages_ = 0;
    leaf_lru_count_ = 0;
    nonleaf_lru_count_ = 0;
    leaf_lru_head_ = -1;
    leaf_lru_tail_ = -1;
    nonleaf_lru_head_ = -1;
    nonleaf_lru_tail_ = -1;
    touch_clock_ = 0;
    free_list_unsorted_ = false;

    phys_meta_.clear();
    phys_meta_.resize(static_cast<size_t>(total_pages_));
    hash_to_phys_.clear();
    if (total_pages_ > 0) {
        hash_to_phys_.reserve(static_cast<size_t>(std::min<int64_t>(total_pages_, 65536)));
    }

    prefix_attach_calls_ = 0;
    prefix_hit_pages_ = 0;
    prefix_resurrected_pages_ = 0;
    commit_calls_ = 0;
    commit_registered_pages_ = 0;
    commit_dedup_rebound_pages_ = 0;
    cow_splits_ = 0;
    cow_subpage_copies_ = 0;
    cow_fullpage_copies_ = 0;
    cow_zero_copy_splits_ = 0;
    cow_tokens_copied_ = 0;
    cow_tokens_skipped_ = 0;
    lru_evictions_ = 0;
    lora_epoch_invalidations_ = 0;
    capture_blocked_ = 0;
    batched_cow_launches_ = 0;
    clone_prefix_calls_ = 0;
}

bool RadixCowKvPool::is_indexed(int32_t phys) const noexcept {
    if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) return false;
    return phys_meta_[static_cast<size_t>(phys)].indexed;
}

bool RadixCowKvPool::tokens_equal(const PhysMeta& m, const int32_t* tok) const noexcept {
    if (tok == nullptr) return false;
    if (page_tokens_ <= kInlineMaxTokens) {
        for (int64_t i = 0; i < page_tokens_; ++i) {
            if (m.inline_tokens[i] != tok[i]) return false;
        }
        return true;
    }
    if (static_cast<int64_t>(m.overflow_tokens.size()) != page_tokens_) return false;
    return std::memcmp(m.overflow_tokens.data(), tok, static_cast<size_t>(page_tokens_) * sizeof(int32_t)) == 0;
}

void RadixCowKvPool::store_tokens(PhysMeta& m, const int32_t* tok) {
    if (page_tokens_ <= kInlineMaxTokens) {
        for (int64_t i = 0; i < page_tokens_; ++i) m.inline_tokens[i] = tok[i];
        m.overflow_tokens.clear();
    } else {
        m.overflow_tokens.assign(tok, tok + page_tokens_);
    }
}

int32_t RadixCowKvPool::find_exact_phys(const RadixHash128& h, const RadixHash128& parent_h,
                                        int64_t logical_page, const RadixNamespace& ns,
                                        const int32_t* tok) const noexcept {
    auto it = hash_to_phys_.find(h);
    if (it == hash_to_phys_.end()) return -1;
    for (int32_t phys : it->second) {
        if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) continue;
        const PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
        if (!m.indexed) continue;
        if (m.logical_page == logical_page && m.ns == ns && m.parent_hash == parent_h && tokens_equal(m, tok)) {
            return phys;
        }
    }
    return -1;
}

void RadixCowKvPool::lru_link_tail(int32_t phys, LruList which) noexcept {
    PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
    if (m.lru_list == which) return;
    if (m.lru_list != LruList::None) lru_unlink(phys);

    int32_t& head = (which == LruList::Leaf) ? leaf_lru_head_ : nonleaf_lru_head_;
    int32_t& tail = (which == LruList::Leaf) ? leaf_lru_tail_ : nonleaf_lru_tail_;
    int64_t& cnt = (which == LruList::Leaf) ? leaf_lru_count_ : nonleaf_lru_count_;

    m.lru_prev = tail;
    m.lru_next = -1;
    if (tail >= 0) {
        phys_meta_[static_cast<size_t>(tail)].lru_next = phys;
    } else {
        head = phys;
    }
    tail = phys;
    m.lru_list = which;
    m.last_touch_tick = ++touch_clock_;
    ++cnt;
    ++cached_unreferenced_pages_;
}

void RadixCowKvPool::lru_unlink(int32_t phys) noexcept {
    PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
    if (m.lru_list == LruList::None) return;

    int32_t& head = (m.lru_list == LruList::Leaf) ? leaf_lru_head_ : nonleaf_lru_head_;
    int32_t& tail = (m.lru_list == LruList::Leaf) ? leaf_lru_tail_ : nonleaf_lru_tail_;
    int64_t& cnt = (m.lru_list == LruList::Leaf) ? leaf_lru_count_ : nonleaf_lru_count_;

    if (m.lru_prev >= 0) {
        phys_meta_[static_cast<size_t>(m.lru_prev)].lru_next = m.lru_next;
    } else {
        head = m.lru_next;
    }
    if (m.lru_next >= 0) {
        phys_meta_[static_cast<size_t>(m.lru_next)].lru_prev = m.lru_prev;
    } else {
        tail = m.lru_prev;
    }
    m.lru_prev = -1;
    m.lru_next = -1;
    m.lru_list = LruList::None;
    --cnt;
    --cached_unreferenced_pages_;
}

void RadixCowKvPool::enter_lru_if_unreferenced(int32_t phys) noexcept {
    PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
    if (!m.indexed) return;
    const LruList want = (m.children_count == 0) ? LruList::Leaf : LruList::NonLeaf;
    lru_link_tail(phys, want);
}

void RadixCowKvPool::resurrect_from_lru(int32_t phys) noexcept {
    if (phys_meta_[static_cast<size_t>(phys)].lru_list != LruList::None) {
        lru_unlink(phys);
    }
    phys_meta_[static_cast<size_t>(phys)].last_touch_tick = ++touch_clock_;
}

void RadixCowKvPool::on_parent_child_added(int32_t parent_phys, uint64_t parent_gen) noexcept {
    if (parent_phys < 0 || static_cast<int64_t>(parent_phys) >= total_pages_) return;
    PhysMeta& pm = phys_meta_[static_cast<size_t>(parent_phys)];
    if (!pm.indexed || pm.gen != parent_gen) return;
    ++pm.children_count;
    if (pm.lru_list == LruList::Leaf) {
        lru_link_tail(parent_phys, LruList::NonLeaf);
    }
}

void RadixCowKvPool::on_parent_child_removed(int32_t parent_phys, uint64_t parent_gen) noexcept {
    if (parent_phys < 0 || static_cast<int64_t>(parent_phys) >= total_pages_) return;
    PhysMeta& pm = phys_meta_[static_cast<size_t>(parent_phys)];
    if (!pm.indexed || pm.gen != parent_gen) return;
    if (pm.children_count > 0) --pm.children_count;
    if (pm.children_count == 0 && pm.lru_list == LruList::NonLeaf) {
        lru_link_tail(parent_phys, LruList::Leaf);
    }
}

void RadixCowKvPool::ensure_free_list_ascending(strata::core::SharedKvPageCore& core) {
    if (!free_list_unsorted_) return;
    if (core.free_list.size() > 1u) {
        // Stack pops from back(): descending order hands out ascending physical page IDs (0, 1, 2, ...).
        std::sort(core.free_list.begin(), core.free_list.end(), std::greater<int32_t>());
    }
    free_list_unsorted_ = false;
}

void RadixCowKvPool::detach_indexed_phys(int32_t phys) noexcept {
    if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) return;
    PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
    if (!m.indexed) return;

    if (m.lru_list != LruList::None) {
        lru_unlink(phys);
    }
    auto it = hash_to_phys_.find(m.hash);
    if (it != hash_to_phys_.end()) {
        auto& vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), phys), vec.end());
        if (vec.empty()) hash_to_phys_.erase(it);
    }

    const int32_t p_phys = m.parent_phys;
    const uint64_t p_gen = m.parent_gen;

    m.indexed = false;
    m.hash = {};
    m.parent_hash = {};
    m.ns = {};
    m.logical_page = -1;
    m.parent_phys = -1;
    m.parent_gen = 0;
    m.children_count = 0;
    ++m.gen;
    m.overflow_tokens.clear();

    on_parent_child_removed(p_phys, p_gen);
}

RadixCowMatchResult RadixCowKvPool::probe_prefix(const int32_t* tokens, int64_t n_tokens,
                                                 const RadixNamespace& ns,
                                                 int64_t max_align_tokens) const noexcept {
    RadixCowMatchResult res{};
    if (tokens == nullptr || n_tokens < page_tokens_ || total_pages_ <= 0) return res;
    int64_t eff_tokens = n_tokens;
    if (max_align_tokens >= 0 && max_align_tokens < eff_tokens) eff_tokens = max_align_tokens;
    const int64_t full_pages = eff_tokens / page_tokens_;
    if (full_pages <= 0) return res;

    RadixHash128 h = radix_root_hash(ns, page_tokens_);
    res.deepest_hash = h;
    for (int64_t p = 0; p < full_pages; ++p) {
        const int32_t* slice = tokens + p * page_tokens_;
        const RadixHash128 next_h = radix_next_page_hash(h, slice, page_tokens_, p, ns);
        const int32_t phys = find_exact_phys(next_h, h, p, ns, slice);
        if (phys < 0) break;
        h = next_h;
        res.matched_pages = p + 1;
        res.matched_tokens = (p + 1) * page_tokens_;
        res.deepest_hash = h;
    }
    return res;
}

RadixCowMatchResult RadixCowKvPool::attach_prefix(strata::core::SharedKvPageCore& core,
                                                  int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                                  const int32_t* tokens, int64_t n_tokens,
                                                  const RadixNamespace& ns,
                                                  int64_t max_align_tokens) {
    ++prefix_attach_calls_;
    RadixCowMatchResult res{};
    if (host_pt == nullptr || max_pages <= 0 || tokens == nullptr || n_tokens < page_tokens_ || total_pages_ <= 0) {
        return res;
    }
    int64_t eff_tokens = n_tokens;
    if (max_align_tokens >= 0 && max_align_tokens < eff_tokens) eff_tokens = max_align_tokens;
    const int64_t full_pages = std::min<int64_t>(eff_tokens / page_tokens_, max_pages);
    if (full_pages <= 0) return res;

    std::vector<int32_t> matched_phys;
    matched_phys.reserve(static_cast<size_t>(std::min<int64_t>(full_pages, 1024)));

    RadixHash128 h = radix_root_hash(ns, page_tokens_);
    res.deepest_hash = h;
    for (int64_t p = 0; p < full_pages; ++p) {
        const int32_t* slice = tokens + p * page_tokens_;
        const RadixHash128 next_h = radix_next_page_hash(h, slice, page_tokens_, p, ns);
        const int32_t phys = find_exact_phys(next_h, h, p, ns, slice);
        if (phys < 0) break;
        matched_phys.push_back(phys);
        h = next_h;
        res.deepest_hash = h;
    }

    const int64_t n_match = static_cast<int64_t>(matched_phys.size());
    if (n_match <= 0) return res;

    for (int64_t p = 0; p < n_match; ++p) {
        const int32_t phys = matched_phys[static_cast<size_t>(p)];
        if (core.refcount[static_cast<size_t>(phys)] == 0u) {
            resurrect_from_lru(phys);
            ++res.resurrected_from_lru;
            ++prefix_resurrected_pages_;
        } else {
            phys_meta_[static_cast<size_t>(phys)].last_touch_tick = ++touch_clock_;
        }
        ++core.refcount[static_cast<size_t>(phys)];
    }

    release_from(core, host_pt, active_pages, 0);

    for (int64_t p = 0; p < n_match; ++p) {
        host_pt[p] = matched_phys[static_cast<size_t>(p)];
    }
    active_pages = n_match;
    res.matched_pages = n_match;
    res.matched_tokens = n_match * page_tokens_;
    prefix_hit_pages_ += static_cast<uint64_t>(n_match);
    ++core.prefix_share_calls;
    core.prefix_shared_pages += static_cast<uint64_t>(n_match);
    return res;
}

RadixCowCommitResult RadixCowKvPool::commit_prefix(strata::core::SharedKvPageCore& core,
                                                   int32_t* host_pt, int64_t max_pages, int64_t active_pages,
                                                   const int32_t* tokens, int64_t n_tokens,
                                                   const RadixNamespace& ns,
                                                   bool defer_duplicate_frees) {
    ++commit_calls_;
    RadixCowCommitResult res{};
    res.dirty_lo = max_pages;
    res.dirty_hi = -1;
    if (host_pt == nullptr || tokens == nullptr || n_tokens < page_tokens_ || total_pages_ <= 0) {
        return res;
    }
    const int64_t full_pages = std::min<int64_t>({n_tokens / page_tokens_, max_pages, active_pages});
    if (full_pages <= 0) return res;

    RadixHash128 h = radix_root_hash(ns, page_tokens_);
    res.deepest_hash = h;
    int32_t parent_phys = -1;
    uint64_t parent_gen = 0;

    for (int64_t p = 0; p < full_pages; ++p) {
        const int32_t phys = host_pt[p];
        if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) break;

        const int32_t* slice = tokens + p * page_tokens_;
        const RadixHash128 next_h = radix_next_page_hash(h, slice, page_tokens_, p, ns);
        const int32_t existing = find_exact_phys(next_h, h, p, ns, slice);

        if (existing >= 0) {
            if (existing != phys) {
                if (core.refcount[static_cast<size_t>(existing)] == 0u) {
                    resurrect_from_lru(existing);
                    ++prefix_resurrected_pages_;
                } else {
                    phys_meta_[static_cast<size_t>(existing)].last_touch_tick = ++touch_clock_;
                }
                ++core.refcount[static_cast<size_t>(existing)];

                if (core.refcount[static_cast<size_t>(phys)] > 0u) {
                    if (defer_duplicate_frees && core.refcount[static_cast<size_t>(phys)] == 1u) {
                        // Hold refcount == 1 until dev_page_table H2D upload completes on GPU (prevents async UAF).
                        res.deferred_free_pages.push_back(phys);
                    } else {
                        --core.refcount[static_cast<size_t>(phys)];
                        if (core.refcount[static_cast<size_t>(phys)] == 0u) {
                            if (phys_meta_[static_cast<size_t>(phys)].indexed) {
                                enter_lru_if_unreferenced(phys);
                            } else {
                                core.free_list.push_back(phys);
                                free_list_unsorted_ = true;
                                --core.used_pages;
                                ++core.free_ops;
                                ++res.freed_duplicate_pages;
                            }
                        }
                    }
                }
                host_pt[p] = existing;
                if (p < res.dirty_lo) res.dirty_lo = p;
                if (p > res.dirty_hi) res.dirty_hi = p;
                ++res.dedup_rebound_pages;
                ++commit_dedup_rebound_pages_;
            } else {
                phys_meta_[static_cast<size_t>(existing)].last_touch_tick = ++touch_clock_;
            }
            parent_phys = existing;
            parent_gen = phys_meta_[static_cast<size_t>(existing)].gen;
            h = next_h;
            res.deepest_hash = h;
            continue;
        }

        PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
        if (!m.indexed) {
            m.indexed = true;
            m.hash = next_h;
            m.parent_hash = h;
            m.ns = ns;
            m.logical_page = p;
            m.parent_phys = parent_phys;
            m.parent_gen = parent_gen;
            m.children_count = 0;
            m.last_touch_tick = ++touch_clock_;
            store_tokens(m, slice);
            hash_to_phys_[next_h].push_back(phys);
            on_parent_child_added(parent_phys, parent_gen);
            ++res.registered_pages;
            ++commit_registered_pages_;
            parent_phys = phys;
            parent_gen = m.gen;
        } else {
            break;
        }
        h = next_h;
        res.deepest_hash = h;
    }
    return res;
}

int64_t RadixCowKvPool::finalize_deferred_frees(strata::core::SharedKvPageCore& core,
                                                std::vector<int32_t>& deferred_pages) {
    int64_t freed = 0;
    for (int32_t phys : deferred_pages) {
        if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) continue;
        if (core.refcount[static_cast<size_t>(phys)] > 0u) {
            --core.refcount[static_cast<size_t>(phys)];
            if (core.refcount[static_cast<size_t>(phys)] == 0u) {
                if (phys_meta_[static_cast<size_t>(phys)].indexed) {
                    enter_lru_if_unreferenced(phys);
                } else {
                    core.free_list.push_back(phys);
                    free_list_unsorted_ = true;
                    --core.used_pages;
                    ++core.free_ops;
                    ++freed;
                }
            }
        }
    }
    deferred_pages.clear();
    return freed;
}

bool RadixCowKvPool::prepare_write_needs_mutation(const strata::core::SharedKvPageCore& core,
                                                  const int32_t* host_pt, int64_t max_pages,
                                                  int64_t pos0, int64_t n_tokens) const noexcept {
    if (n_tokens <= 0) return false;
    if (pos0 < 0 || host_pt == nullptr) return true;
    const int64_t p0 = pos0 / page_tokens_;
    const int64_t p1 = (pos0 + n_tokens - 1) / page_tokens_;
    if (p1 >= max_pages) return true;
    for (int64_t p = p0; p <= p1; ++p) {
        const int32_t phys = host_pt[p];
        if (phys < 0 || static_cast<int64_t>(phys) >= total_pages_) return true;
        if (core.refcount[static_cast<size_t>(phys)] != 1u) return true;
        if (phys_meta_[static_cast<size_t>(phys)].indexed) return true;
    }
    return false;
}

RadixCowPrepareResult RadixCowKvPool::prepare_write(strata::core::SharedKvPageCore& core,
                                                    int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                                    int64_t pos0, int64_t n_tokens, std::string& err,
                                                    bool preserve_suffix) {
    RadixCowPrepareResult res{};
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
    const int64_t p0 = pos0 / page_tokens_;
    const int64_t p1 = (pos0 + n_tokens - 1) / page_tokens_;
    if (p1 >= max_pages) {
        err = "shared_kv_pool: logical page out of range";
        return res;
    }

    int64_t need_alloc = 0;
    for (int64_t p = p0; p <= p1; ++p) {
        const int32_t phys = host_pt[p];
        if (phys < 0 || core.refcount[static_cast<size_t>(phys)] != 1u) ++need_alloc;
    }

    if (need_alloc > 0 && core.free_pages() < need_alloc) {
        if (reclaimable_free_pages(core) < need_alloc) {
            err = "shared_kv_pool: out of physical pages (" +
                  std::to_string(core.used_pages - cached_unreferenced_pages_) + "/" +
                  std::to_string(core.total_pages) + " active, " +
                  std::to_string(cached_unreferenced_pages_) + " cached, need " +
                  std::to_string(need_alloc) + "; increase STRATA_SHARED_KV_CELLS)";
            return res;
        }
        res.evicted_pages = evict_lru_unreferenced(core, need_alloc - core.free_pages());
        if (core.free_pages() < need_alloc) {
            err = "shared_kv_pool: out of physical pages after LRU reclaim";
            return res;
        }
    }

    if (need_alloc >= 2) {
        ensure_free_list_ascending(core);
    }

    for (int64_t p = p0; p <= p1; ++p) {
        const int32_t old_phys = host_pt[p];
        if (old_phys >= 0 && core.refcount[static_cast<size_t>(old_phys)] == 1u) {
            if (phys_meta_[static_cast<size_t>(old_phys)].indexed) {
                detach_indexed_phys(old_phys);
            }
            continue;
        }

        const int32_t new_phys = core.free_list.back();
        core.free_list.pop_back();
        core.refcount[static_cast<size_t>(new_phys)] = 1u;
        ++core.used_pages;
        if (core.used_pages > core.peak_used_pages) core.peak_used_pages = core.used_pages;
        ++core.alloc_ops;

        if (old_phys >= 0) {
            ++cow_splits_;
            const int64_t head_keep = (p == p0) ? (pos0 % page_tokens_) : 0;
            const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % page_tokens_) != 0);

            if (head_keep > 0 && !(preserve_suffix && partial_tail)) {
                // Sub-page prefix-only CoW copy: copy strictly [0 .. head_keep - 1] per KV head
                // and ALWAYS preserve idx_pooled for all p >= 0 (fixes p > 0 idx_pooled drop).
                res.cow_copies.push_back(RadixCowCopy{
                    old_phys, new_phys, p, static_cast<int32_t>(head_keep), /*copy_idx_pooled=*/true});
                ++cow_subpage_copies_;
                cow_tokens_copied_ += static_cast<uint64_t>(head_keep);
                cow_tokens_skipped_ += static_cast<uint64_t>(page_tokens_ - head_keep);
                ++core.cow_page_copies;
            } else if (preserve_suffix && (head_keep > 0 || partial_tail)) {
                res.cow_copies.push_back(RadixCowCopy{
                    old_phys, new_phys, p, static_cast<int32_t>(page_tokens_), /*copy_idx_pooled=*/true});
                ++cow_fullpage_copies_;
                cow_tokens_copied_ += static_cast<uint64_t>(page_tokens_);
                ++core.cow_page_copies;
            } else {
                ++cow_zero_copy_splits_;
                cow_tokens_skipped_ += static_cast<uint64_t>(page_tokens_);
            }
            if (core.refcount[static_cast<size_t>(old_phys)] > 0u) {
                --core.refcount[static_cast<size_t>(old_phys)];
                if (core.refcount[static_cast<size_t>(old_phys)] == 0u) {
                    if (phys_meta_[static_cast<size_t>(old_phys)].indexed) {
                        enter_lru_if_unreferenced(old_phys);
                    } else {
                        core.free_list.push_back(old_phys);
                        free_list_unsorted_ = true;
                        --core.used_pages;
                        ++core.free_ops;
                    }
                }
            }
        }

        host_pt[p] = new_phys;
        if (p < res.dirty_lo) res.dirty_lo = p;
        if (p > res.dirty_hi) res.dirty_hi = p;
    }

    if (p1 + 1 > active_pages) active_pages = p1 + 1;
    res.ok = true;
    return res;
}

bool RadixCowKvPool::share_prefix(strata::core::SharedKvPageCore& core,
                                  const int32_t* from_pt, int64_t from_max,
                                  int32_t* to_pt, int64_t to_max, int64_t& to_active,
                                  int64_t upto_cells, int64_t& n_pages_out, std::string& err) {
    n_pages_out = upto_cells > 0 ? (upto_cells + page_tokens_ - 1) / page_tokens_ : 0;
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
    for (int64_t p = 0; p < n_pages_out; ++p) {
        const int32_t phys = from_pt[p];
        if (core.refcount[static_cast<size_t>(phys)] == 0u) {
            resurrect_from_lru(phys);
        }
        ++core.refcount[static_cast<size_t>(phys)];
    }
    release_from(core, to_pt, to_active, 0);
    for (int64_t p = 0; p < n_pages_out; ++p) to_pt[p] = from_pt[p];
    to_active = n_pages_out;
    ++core.prefix_share_calls;
    core.prefix_shared_pages += static_cast<uint64_t>(n_pages_out);
    return true;
}

bool RadixCowKvPool::clone_prefix(strata::core::SharedKvPageCore& core,
                                  const int32_t* from_pt, int64_t from_max,
                                  int32_t* to_pt, int64_t to_max, int64_t& to_active,
                                  int64_t upto_cells,
                                  std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages,
                                  std::string& err) {
    ++clone_prefix_calls_;
    const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_tokens_ - 1) / page_tokens_ : 0;
    if (n_pages > from_max || n_pages > to_max) {
        err = "shared_kv_pool: clone_prefix page count exceeds max_pages";
        return false;
    }
    if (from_pt == to_pt) {
        src_pages.clear();
        dst_pages.clear();
        return true;
    }
    src_pages.resize(static_cast<size_t>(n_pages));
    dst_pages.resize(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p) {
        if (from_pt[p] < 0 || static_cast<int64_t>(from_pt[p]) >= total_pages_) {
            err = "shared_kv_pool: clone_prefix encountered unmapped source page " + std::to_string(p);
            src_pages.clear();
            dst_pages.clear();
            return false;
        }
        src_pages[static_cast<size_t>(p)] = from_pt[p];
    }

    // Properly release target's previous pages through RadixCowKvPool (NEVER bypass via core.release_from).
    release_from(core, to_pt, to_active, 0);

    if (n_pages > 0 && core.free_pages() < n_pages) {
        if (reclaimable_free_pages(core) < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages (" +
                  std::to_string(core.used_pages - cached_unreferenced_pages_) + "/" +
                  std::to_string(core.total_pages) + ", need " + std::to_string(n_pages) + ")";
            src_pages.clear();
            dst_pages.clear();
            return false;
        }
        (void) evict_lru_unreferenced(core, n_pages - core.free_pages());
        if (core.free_pages() < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages after LRU reclaim";
            src_pages.clear();
            dst_pages.clear();
            return false;
        }
    }

    if (n_pages >= 2) {
        ensure_free_list_ascending(core);
    }

    for (int64_t p = 0; p < n_pages; ++p) {
        const int32_t np = core.free_list.back();
        core.free_list.pop_back();
        core.refcount[static_cast<size_t>(np)] = 1u;
        ++core.used_pages;
        if (core.used_pages > core.peak_used_pages) core.peak_used_pages = core.used_pages;
        ++core.alloc_ops;
        to_pt[p] = np;
        dst_pages[static_cast<size_t>(p)] = np;
    }
    to_active = n_pages;
    return true;
}

void RadixCowKvPool::release_from(strata::core::SharedKvPageCore& core,
                                  int32_t* host_pt, int64_t& active_pages, int64_t first_logical_page) {
    if (host_pt == nullptr) return;
    if (first_logical_page < 0) first_logical_page = 0;
    if (first_logical_page >= active_pages) return;

    for (int64_t p = active_pages - 1; p >= first_logical_page; --p) {
        const int32_t phys = host_pt[p];
        if (phys >= 0 && static_cast<int64_t>(phys) < total_pages_) {
            if (core.refcount[static_cast<size_t>(phys)] > 0u) {
                --core.refcount[static_cast<size_t>(phys)];
                if (core.refcount[static_cast<size_t>(phys)] == 0u) {
                    if (phys_meta_[static_cast<size_t>(phys)].indexed) {
                        enter_lru_if_unreferenced(phys);
                    } else {
                        core.free_list.push_back(phys);
                        free_list_unsorted_ = true;
                        --core.used_pages;
                        ++core.free_ops;
                    }
                }
            }
            host_pt[p] = -1;
        }
    }
    active_pages = first_logical_page;
}

int64_t RadixCowKvPool::evict_lru_unreferenced(strata::core::SharedKvPageCore& core, int64_t target_pages) {
    if (target_pages <= 0 || cached_unreferenced_pages_ <= 0) return 0;
    int64_t evicted = 0;
    while (evicted < target_pages && cached_unreferenced_pages_ > 0) {
        const int32_t victim = (leaf_lru_head_ >= 0) ? leaf_lru_head_ : nonleaf_lru_head_;
        if (victim < 0) break;
        detach_indexed_phys(victim);
        core.free_list.push_back(victim);
        free_list_unsorted_ = true;
        --core.used_pages;
        ++core.free_ops;
        ++core.evicted_pages;
        ++lru_evictions_;
        ++evicted;
    }
    if (evicted > 0) ++core.evict_ops;
    return evicted;
}

int64_t RadixCowKvPool::invalidate_lora_epoch(strata::core::SharedKvPageCore& core, uint64_t lora_epoch) {
    int64_t invalidated = 0;
    for (int32_t phys = 0; phys < static_cast<int32_t>(total_pages_); ++phys) {
        PhysMeta& m = phys_meta_[static_cast<size_t>(phys)];
        if (!m.indexed || m.ns.lora_epoch != lora_epoch) continue;
        const bool was_unref = (core.refcount[static_cast<size_t>(phys)] == 0u);
        detach_indexed_phys(phys);
        if (was_unref) {
            core.free_list.push_back(phys);
            free_list_unsorted_ = true;
            --core.used_pages;
            ++core.free_ops;
            ++core.evicted_pages;
        }
        ++invalidated;
    }
    if (invalidated > 0) ++lora_epoch_invalidations_;
    return invalidated;
}

RadixCowStats RadixCowKvPool::stats(const strata::core::SharedKvPageCore& core) const noexcept {
    RadixCowStats s{};
    s.total_pages = total_pages_;
    s.page_tokens = page_tokens_;
    int64_t idx_cnt = 0;
    int64_t act_sh = 0;
    for (int64_t p = 0; p < total_pages_; ++p) {
        if (phys_meta_[static_cast<size_t>(p)].indexed) {
            ++idx_cnt;
            if (core.refcount[static_cast<size_t>(p)] > 0u) ++act_sh;
        }
    }
    s.indexed_pages = idx_cnt;
    s.active_shared_pages = act_sh;
    s.cached_unreferenced_pages = cached_unreferenced_pages_;
    s.leaf_evictable_pages = leaf_lru_count_;
    s.prefix_attach_calls = prefix_attach_calls_;
    s.prefix_hit_pages = prefix_hit_pages_;
    s.prefix_resurrected_pages = prefix_resurrected_pages_;
    s.commit_calls = commit_calls_;
    s.commit_registered_pages = commit_registered_pages_;
    s.commit_dedup_rebound_pages = commit_dedup_rebound_pages_;
    s.cow_splits = cow_splits_;
    s.cow_subpage_copies = cow_subpage_copies_;
    s.cow_fullpage_copies = cow_fullpage_copies_;
    s.cow_zero_copy_splits = cow_zero_copy_splits_;
    s.cow_tokens_copied = cow_tokens_copied_;
    s.cow_tokens_skipped = cow_tokens_skipped_;
    s.lru_evictions = lru_evictions_;
    s.lora_epoch_invalidations = lora_epoch_invalidations_;
    s.capture_blocked = capture_blocked_;
    s.batched_cow_launches = batched_cow_launches_;
    s.clone_prefix_calls = clone_prefix_calls_;
    return s;
}

bool RadixCowKvPool::verify_invariants(const strata::core::SharedKvPageCore& core, std::string* reason) const {
    auto fail = [&](const std::string& msg) {
        if (reason != nullptr) *reason = msg;
        return false;
    };
    if (core.total_pages != total_pages_ || core.page_size != page_tokens_) {
        return fail("core/radix geometry mismatch");
    }
    if (core.used_pages + static_cast<int64_t>(core.free_list.size()) != total_pages_) {
        return fail("page conservation violated: used + free != total");
    }
    std::vector<uint8_t> in_free(static_cast<size_t>(total_pages_), 0);
    for (int32_t p : core.free_list) {
        if (p < 0 || static_cast<int64_t>(p) >= total_pages_) return fail("OOB phys in free_list");
        if (in_free[static_cast<size_t>(p)]) return fail("duplicate phys in free_list");
        in_free[static_cast<size_t>(p)] = 1;
        if (core.refcount[static_cast<size_t>(p)] != 0u) return fail("free_list page has nonzero refcount");
        if (phys_meta_[static_cast<size_t>(p)].indexed) return fail("free_list page still indexed");
        if (phys_meta_[static_cast<size_t>(p)].lru_list != LruList::None) return fail("free_list page in LRU");
    }

    auto check_list = [&](int32_t head, int32_t tail, int64_t expected_cnt, LruList which) -> bool {
        int64_t seen = 0;
        int32_t prev = -1;
        for (int32_t cur = head; cur >= 0;) {
            if (cur >= total_pages_) return false;
            const PhysMeta& m = phys_meta_[static_cast<size_t>(cur)];
            if (m.lru_list != which || m.lru_prev != prev) return false;
            if (!m.indexed || core.refcount[static_cast<size_t>(cur)] != 0u) return false;
            if (which == LruList::Leaf && m.children_count != 0u) return false;
            if (which == LruList::NonLeaf && m.children_count == 0u) return false;
            prev = cur;
            cur = m.lru_next;
            if (++seen > total_pages_) return false;
        }
        return seen == expected_cnt && prev == tail;
    };
    if (!check_list(leaf_lru_head_, leaf_lru_tail_, leaf_lru_count_, LruList::Leaf)) {
        return fail("leaf LRU list broken");
    }
    if (!check_list(nonleaf_lru_head_, nonleaf_lru_tail_, nonleaf_lru_count_, LruList::NonLeaf)) {
        return fail("nonleaf LRU list broken");
    }
    if (leaf_lru_count_ + nonleaf_lru_count_ != cached_unreferenced_pages_) {
        return fail("LRU counts do not sum to cached_unreferenced_pages");
    }

    std::vector<uint32_t> expected_children(static_cast<size_t>(total_pages_), 0u);
    int64_t total_indexed = 0;
    int64_t total_unref_indexed = 0;
    for (int32_t p = 0; p < static_cast<int32_t>(total_pages_); ++p) {
        const PhysMeta& m = phys_meta_[static_cast<size_t>(p)];
        if (m.indexed) {
            ++total_indexed;
            if (core.refcount[static_cast<size_t>(p)] == 0u) {
                ++total_unref_indexed;
                if (m.lru_list == LruList::None) return fail("unref indexed page missing from LRU");
            } else if (m.lru_list != LruList::None) {
                return fail("referenced page still in LRU");
            }
            if (m.parent_phys >= 0 && static_cast<int64_t>(m.parent_phys) < total_pages_) {
                const PhysMeta& pm = phys_meta_[static_cast<size_t>(m.parent_phys)];
                if (pm.indexed && pm.gen == m.parent_gen) {
                    ++expected_children[static_cast<size_t>(m.parent_phys)];
                }
            }
        } else if (m.lru_list != LruList::None) {
            return fail("unindexed page in LRU");
        }
    }
    if (total_unref_indexed != cached_unreferenced_pages_) {
        return fail("cached_unreferenced_pages count mismatch");
    }
    for (int32_t p = 0; p < static_cast<int32_t>(total_pages_); ++p) {
        if (phys_meta_[static_cast<size_t>(p)].indexed &&
            phys_meta_[static_cast<size_t>(p)].children_count != expected_children[static_cast<size_t>(p)]) {
            return fail("children_count mismatch");
        }
    }
    int64_t map_entries = 0;
    for (const auto& kv : hash_to_phys_) {
        for (int32_t p : kv.second) {
            if (p < 0 || static_cast<int64_t>(p) >= total_pages_ || !phys_meta_[static_cast<size_t>(p)].indexed ||
                phys_meta_[static_cast<size_t>(p)].hash != kv.first) {
                return fail("hash_to_phys stale entry");
            }
            ++map_entries;
        }
    }
    if (map_entries != total_indexed) {
        return fail("hash_to_phys cardinality mismatch");
    }
    return true;
}

// =================================================================================================
// SharedKvArenaExt Sidecar Binding & Runtime Hooks
// =================================================================================================

struct SharedKvArenaExt {
    RadixCowKvPool radix;
    strata::core::SharedKvArena* owner_arena = nullptr;
    int device = 0;
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    std::mutex sync_mu;
    cudaEvent_t cow_ready_event = nullptr;
    cudaStream_t last_cow_stream = nullptr;
    bool has_cow_event = false;
    cudaEvent_t upload_done_event = nullptr;
    cudaStream_t pack_stream = nullptr;
    void* pack_stage_buf = nullptr;
    size_t pack_stage_bytes = 0;
#endif

    ~SharedKvArenaExt() {
        LiveRadixArenaRegistry::instance().remove(owner_arena);
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            cow_ready_event = nullptr;
            upload_done_event = nullptr;
            pack_stream = nullptr;
            pack_stage_buf = nullptr;
            pack_stage_bytes = 0;
            return;
        }
        const ScopedCudaDev on(device);
        if (pack_stream != nullptr) {
            (void) cudaStreamSynchronize(pack_stream);
        }
        if (cow_ready_event != nullptr) {
            (void) cudaEventDestroy(cow_ready_event);
            cow_ready_event = nullptr;
        }
        if (upload_done_event != nullptr) {
            (void) cudaEventDestroy(upload_done_event);
            upload_done_event = nullptr;
        }
        if (pack_stream != nullptr) {
            (void) cudaStreamDestroy(pack_stream);
            pack_stream = nullptr;
        }
        if (pack_stage_buf != nullptr) {
            (void) cudaFree(pack_stage_buf);
            pack_stage_buf = nullptr;
            pack_stage_bytes = 0;
        }
        (void) cudaGetLastError();
#endif
    }

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    bool wait_cow_fence_locked(cudaStream_t cs) noexcept {
        if (has_cow_event && cow_ready_event != nullptr && last_cow_stream != cs) {
            if (cudaStreamWaitEvent(cs, cow_ready_event, 0u) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    bool record_cow_fence_locked(cudaStream_t cs) noexcept {
        if (cow_ready_event == nullptr) {
            if (cudaEventCreateWithFlags(&cow_ready_event, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                cow_ready_event = nullptr;
                return false;
            }
        }
        if (cudaEventRecord(cow_ready_event, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        last_cow_stream = cs;
        has_cow_event = true;
        return true;
    }

    bool wait_upload_done_locked(cudaStream_t cs) noexcept {
        if (upload_done_event == nullptr) {
            if (cudaEventCreateWithFlags(&upload_done_event, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                upload_done_event = nullptr;
                return cudaStreamSynchronize(cs) == cudaSuccess;
            }
        }
        if (cudaEventRecord(upload_done_event, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return cudaStreamSynchronize(cs) == cudaSuccess;
        }
        const cudaError_t se = cudaEventSynchronize(upload_done_event);
        if (se != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    void* ensure_pack_stage_locked(size_t want_bytes, size_t& granted_bytes) noexcept {
        granted_bytes = 0;
        const size_t target = std::min<size_t>(want_bytes, static_cast<size_t>(kRadixPackStageMaxBytes));
        if (target == 0u) return nullptr;
        if (pack_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&pack_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                pack_stream = nullptr;
                return nullptr;
            }
        }
        if (pack_stage_buf != nullptr && pack_stage_bytes >= target) {
            granted_bytes = pack_stage_bytes;
            return pack_stage_buf;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        const uint64_t need_extra = (target > pack_stage_bytes) ? (target - pack_stage_bytes) : 0ull;
        if (static_cast<uint64_t>(free_b) < need_extra + kRadixMinFreeVramHeadroom) {
            if (pack_stage_buf != nullptr) {
                granted_bytes = pack_stage_bytes;
                return pack_stage_buf;
            }
            return nullptr;
        }
        if (pack_stage_buf != nullptr) {
            (void) cudaStreamSynchronize(pack_stream);
            (void) cudaFree(pack_stage_buf);
            pack_stage_buf = nullptr;
            pack_stage_bytes = 0;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, target) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        pack_stage_buf = p;
        pack_stage_bytes = target;
        granted_bytes = pack_stage_bytes;
        return pack_stage_buf;
    }
#endif
};

template <>
void ExtDeleter<SharedKvArenaExt>::operator()(SharedKvArenaExt* p) const noexcept {
    delete p;
}

bool kv_radix_cow_enabled_agx() noexcept {
    return env().kv_radix_cow;
}

void shared_kv_radix_set_test_capturing_agx(bool capturing) noexcept {
    g_test_capturing.store(capturing, std::memory_order_release);
}

RadixCowKvPool* shared_kv_arena_radix_pool_agx(strata::core::SharedKvArena& arena) noexcept {
    return arena.agx_ ? &arena.agx_->radix : nullptr;
}

void shared_kv_arena_on_init_agx(strata::core::SharedKvArena& arena) {
    if (!env().kv_radix_cow) return;
    if (!arena.agx_) arena.agx_.reset(new SharedKvArenaExt());
    arena.agx_->owner_arena = &arena;
    arena.agx_->device = arena.device;
    arena.agx_->radix.init(arena.total_pages, arena.page_size);
    LiveRadixArenaRegistry::instance().add(&arena);
}

bool shared_kv_radix_active_agx(const strata::core::SharedKvArena& arena) noexcept {
    return static_cast<bool>(arena.agx_);
}

int64_t shared_kv_arena_reclaimable_agx(const strata::core::SharedKvArena& arena) noexcept {
    if (!arena.agx_) return 0;
    return arena.agx_->radix.cached_unreferenced_pages();
}

bool shared_kv_radix_release_from_agx(strata::core::SharedKvArena& arena,
                                      strata::core::SharedKvBinding& b,
                                      int64_t first_logical_page) {
    if (!arena.agx_) return false;
    arena.agx_->radix.release_from(arena.core, b.host_page_table, b.active_pages, first_logical_page);
    return true;
}

int64_t shared_kv_radix_reclaim_for_agx(strata::core::SharedKvArena& arena, int64_t need_pages) {
    if (!arena.agx_ || need_pages <= 0) return 0;
    const int64_t avail = arena.core.free_pages();
    if (avail >= need_pages) return 0;
    return arena.agx_->radix.evict_lru_unreferenced(arena.core, need_pages - avail);
}

bool shared_kv_radix_prepare_write_agx(strata::core::SharedKvBinding& b, int64_t pos0, int64_t n_tokens,
                                       void* stream, std::string& err) {
    if (n_tokens <= 0 || !b.arena || !b.arena->agx_) return true;
    strata::core::SharedKvArena& a = *b.arena;
    RadixCowPrepareResult res;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!a.agx_->radix.prepare_write_needs_mutation(a.core, b.host_page_table, b.max_pages, pos0, n_tokens)) {
            return true;  // O(1) exclusive fast path (capture-safe)
        }
        if (radix_stream_is_capturing(stream)) {
            a.agx_->radix.note_capture_blocked();
            err = "radix_cow_kv_pool: prepare_write mutation blocked during CUDA graph capture";
            return false;
        }
        res = a.agx_->radix.prepare_write(a.core, b.host_page_table, b.max_pages, b.active_pages,
                                          pos0, n_tokens, err, /*preserve_suffix=*/false);
    }
    if (!res.ok) return false;
    if (res.dirty_hi < res.dirty_lo && res.cow_copies.empty()) return true;
    if (b.dev_page_table == nullptr) return true;

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    const ScopedCudaDev on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
    (void) a.agx_->wait_cow_fence_locked(cs);
    if (!res.cow_copies.empty()) {
        uint64_t launches = 0;
        if (!copy_physical_pages_batched_d2d(a, res.cow_copies, cs, launches, err)) return false;
        if (launches > 0) {
            std::lock_guard<std::mutex> lk(a.mu);
            for (uint64_t i = 0; i < launches; ++i) a.agx_->radix.note_batched_cow_launch();
        }
    }
    if (res.dirty_hi >= res.dirty_lo) {
        const size_t n_upload = static_cast<size_t>(res.dirty_hi - res.dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + res.dirty_lo, b.host_page_table + res.dirty_lo,
                                               n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("radix_cow_kv_pool: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    (void) a.agx_->record_cow_fence_locked(cs);
#endif
    return true;
}

bool shared_kv_radix_share_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena || !from.arena->agx_) {
        err = "radix_cow_kv_pool: share_prefix requires bindings on the same radix-enabled arena";
        return false;
    }
    if (&from == &to) return true;
    strata::core::SharedKvArena& a = *from.arena;
    int64_t n_pages = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (radix_stream_is_capturing(stream)) {
            a.agx_->radix.note_capture_blocked();
            err = "radix_cow_kv_pool: share_prefix blocked during CUDA graph capture";
            return false;
        }
        if (!a.agx_->radix.share_prefix(a.core, from.host_page_table, from.max_pages,
                                        to.host_page_table, to.max_pages, to.active_pages,
                                        upto_cells, n_pages, err)) {
            return false;
        }
    }
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (n_pages > 0 && to.dev_page_table != nullptr) {
        const ScopedCudaDev on(a.device);
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        (void) a.agx_->wait_cow_fence_locked(cs);
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               static_cast<size_t>(n_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("radix_cow_kv_pool: share_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
        (void) a.agx_->record_cow_fence_locked(cs);
    }
#endif
    shared_kv_note_prefix_mutation_agx(to.agx_, true);
    return true;
}

bool shared_kv_radix_clone_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena || !from.arena->agx_) {
        err = "radix_cow_kv_pool: clone_prefix requires bindings on the same radix-enabled arena";
        return false;
    }
    if (&from == &to) return true;
    strata::core::SharedKvArena& a = *from.arena;
    std::vector<int32_t> src_pages, dst_pages;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (radix_stream_is_capturing(stream)) {
            a.agx_->radix.note_capture_blocked();
            err = "radix_cow_kv_pool: clone_prefix blocked during CUDA graph capture";
            return false;
        }
        if (!a.agx_->radix.clone_prefix(a.core, from.host_page_table, from.max_pages,
                                        to.host_page_table, to.max_pages, to.active_pages,
                                        upto_cells, src_pages, dst_pages, err)) {
            return false;
        }
    }
    const int64_t n_pages = static_cast<int64_t>(src_pages.size());
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (n_pages > 0 && from.dev_page_table != nullptr && to.dev_page_table != nullptr) {
        const ScopedCudaDev on(a.device);
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        (void) a.agx_->wait_cow_fence_locked(cs);
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               static_cast<size_t>(n_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("radix_cow_kv_pool: clone_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!clone_physical_pages_batched_d2d(a, from.dev_page_table, to.dev_page_table,
                                              static_cast<int32_t>(n_pages), cs, err)) {
            return false;
        }
        (void) a.agx_->record_cow_fence_locked(cs);
    }
#endif
    shared_kv_note_prefix_mutation_agx(to.agx_, true);
    return true;
}

bool shared_kv_radix_attach_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowMatchResult& out,
                                       std::string& err, int64_t max_align_tokens) {
    out = RadixCowMatchResult{};
    if (!b.arena || !b.arena->agx_) return true;
    strata::core::SharedKvArena& a = *b.arena;
    const RadixNamespace ns{lora_epoch, a.kv_format, a.kv_rot, a.idx_pooled_enabled};
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (radix_stream_is_capturing(stream)) {
            a.agx_->radix.note_capture_blocked();
            err = "radix_cow_kv_pool: attach_prefix blocked during CUDA graph capture";
            return false;
        }
        out = a.agx_->radix.attach_prefix(a.core, b.host_page_table, b.max_pages, b.active_pages,
                                          tokens, n_tokens, ns, max_align_tokens);
    }
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (out.matched_pages > 0 && b.dev_page_table != nullptr) {
        const ScopedCudaDev on(a.device);
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        (void) a.agx_->wait_cow_fence_locked(cs);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table, b.host_page_table,
                                               static_cast<size_t>(out.matched_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("radix_cow_kv_pool: attach_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
        (void) a.agx_->record_cow_fence_locked(cs);
    }
#endif
    if (out.matched_pages > 0) {
        shared_kv_note_prefix_mutation_agx(b.agx_, true);
    }
    return true;
}

bool shared_kv_radix_commit_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowCommitResult& out,
                                       std::string& err) {
    out = RadixCowCommitResult{};
    if (!b.arena || !b.arena->agx_) return true;
    strata::core::SharedKvArena& a = *b.arena;
    const RadixNamespace ns{lora_epoch, a.kv_format, a.kv_rot, a.idx_pooled_enabled};
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (radix_stream_is_capturing(stream)) {
            a.agx_->radix.note_capture_blocked();
            err = "radix_cow_kv_pool: commit_prefix blocked during CUDA graph capture";
            return false;
        }
        out = a.agx_->radix.commit_prefix(a.core, b.host_page_table, b.max_pages, b.active_pages,
                                          tokens, n_tokens, ns, /*defer_duplicate_frees=*/true);
    }
    bool upload_ok = true;
#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (out.dirty_hi >= out.dirty_lo && b.dev_page_table != nullptr) {
        const ScopedCudaDev on(a.device);
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        (void) a.agx_->wait_cow_fence_locked(cs);
        const size_t n_upload = static_cast<size_t>(out.dirty_hi - out.dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + out.dirty_lo, b.host_page_table + out.dirty_lo,
                                               n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("radix_cow_kv_pool: commit_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            upload_ok = false;
        } else {
            (void) a.agx_->record_cow_fence_locked(cs);
            // Wait for dev_page_table H2D completion BEFORE returning duplicate phys pages to free_list.
            if (!out.deferred_free_pages.empty()) {
                if (!a.agx_->wait_upload_done_locked(cs)) {
                    err = "radix_cow_kv_pool: commit_prefix upload sync failed";
                    upload_ok = false;
                }
            }
        }
    }
#endif
    // Gate deferred frees strictly on `upload_ok == true` so GPU dev_page_table never UAFs freed pages.
    if (upload_ok && !out.deferred_free_pages.empty()) {
        std::lock_guard<std::mutex> lk(a.mu);
        out.freed_duplicate_pages += a.agx_->radix.finalize_deferred_frees(a.core, out.deferred_free_pages);
    }
    if (!upload_ok) return false;
    if (out.dirty_hi >= out.dirty_lo) {
        shared_kv_note_prefix_mutation_agx(b.agx_, true);
    }
    return true;
}

namespace {

bool radix_save_plane_impl(const strata::core::SharedKvBinding& b, void* pool_base, size_t pb, int64_t n_pages,
                           const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                           std::string& err) {
    if (pb == 0u || pool_base == nullptr || n_pages <= 0) return true;
    std::vector<strata::core::SharedKvPageRun> runs;
    if (!strata::core::shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (runs.size() > 4u && b.arena && b.arena->agx_ && b.dev_page_table != nullptr) {
        strata::core::SharedKvArena& a = *b.arena;
        const ScopedCudaDev on(a.device);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        size_t stage_bytes = 0;
        void* stage = a.agx_->ensure_pack_stage_locked(static_cast<size_t>(n_pages) * pb, stage_bytes);
        if (stage != nullptr && stage_bytes >= pb && a.agx_->pack_stream != nullptr) {
            const int64_t chunk_pages = std::max<int64_t>(1, static_cast<int64_t>(stage_bytes / pb));
            (void) a.agx_->wait_cow_fence_locked(a.agx_->pack_stream);
            for (int64_t p0 = 0; p0 < n_pages; p0 += chunk_pages) {
                const int64_t cnt = std::min<int64_t>(chunk_pages, n_pages - p0);
                RadixKvPlaneTable tab{};
                tab.n_planes = 1;
                tab.pool_base[0] = pool_base;
                tab.flat_base[0] = stage;
                tab.page_bytes[0] = static_cast<uint32_t>(pb);
                if (!cuda::radix_kv_pack_unpack_cuda(tab, b.dev_page_table + p0, static_cast<int32_t>(cnt),
                                                     /*unpack=*/false, static_cast<void*>(a.agx_->pack_stream))) {
                    err = "radix_cow_kv_pool: GPU gather kernel launch failed";
                    return false;
                }
                const cudaError_t se = cudaStreamSynchronize(a.agx_->pack_stream);
                if (se != cudaSuccess) {
                    err = std::string("radix_cow_kv_pool: GPU gather sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
                if (!emit(static_cast<size_t>(p0) * pb, stage, static_cast<size_t>(cnt) * pb)) return false;
            }
            return true;
        }
    }
#endif
    const uint8_t* base = static_cast<const uint8_t*>(pool_base);
    for (const strata::core::SharedKvPageRun& r : runs) {
        if (!emit(static_cast<size_t>(r.logical_start) * pb,
                  base + static_cast<size_t>(r.phys_start) * pb,
                  static_cast<size_t>(r.count) * pb)) {
            return false;
        }
    }
    return true;
}

bool radix_restore_plane_impl(const strata::core::SharedKvBinding& b, void* pool_base, size_t pb, int64_t n_pages,
                              const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                              std::string& err) {
    if (pb == 0u || pool_base == nullptr || n_pages <= 0) return true;
    std::vector<strata::core::SharedKvPageRun> runs;
    if (!strata::core::shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;

#ifndef STRATA_RADIX_COW_CPU_STANDALONE
    if (runs.size() > 4u && b.arena && b.arena->agx_ && b.dev_page_table != nullptr) {
        strata::core::SharedKvArena& a = *b.arena;
        const ScopedCudaDev on(a.device);
        std::lock_guard<std::mutex> slk(a.agx_->sync_mu);
        size_t stage_bytes = 0;
        void* stage = a.agx_->ensure_pack_stage_locked(static_cast<size_t>(n_pages) * pb, stage_bytes);
        if (stage != nullptr && stage_bytes >= pb && a.agx_->pack_stream != nullptr) {
            const int64_t chunk_pages = std::max<int64_t>(1, static_cast<int64_t>(stage_bytes / pb));
            (void) a.agx_->wait_cow_fence_locked(a.agx_->pack_stream);
            for (int64_t p0 = 0; p0 < n_pages; p0 += chunk_pages) {
                const int64_t cnt = std::min<int64_t>(chunk_pages, n_pages - p0);
                if (!fill(static_cast<size_t>(p0) * pb, stage, static_cast<size_t>(cnt) * pb)) return false;
                RadixKvPlaneTable tab{};
                tab.n_planes = 1;
                tab.pool_base[0] = pool_base;
                tab.flat_base[0] = stage;
                tab.page_bytes[0] = static_cast<uint32_t>(pb);
                if (!cuda::radix_kv_pack_unpack_cuda(tab, b.dev_page_table + p0, static_cast<int32_t>(cnt),
                                                     /*unpack=*/true, static_cast<void*>(a.agx_->pack_stream))) {
                    err = "radix_cow_kv_pool: GPU scatter kernel launch failed";
                    return false;
                }
                const cudaError_t se = cudaStreamSynchronize(a.agx_->pack_stream);
                if (se != cudaSuccess) {
                    err = std::string("radix_cow_kv_pool: GPU scatter sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            (void) a.agx_->record_cow_fence_locked(a.agx_->pack_stream);
            return true;
        }
    }
#endif
    uint8_t* base = static_cast<uint8_t*>(pool_base);
    for (const strata::core::SharedKvPageRun& r : runs) {
        if (!fill(static_cast<size_t>(r.logical_start) * pb,
                  base + static_cast<size_t>(r.phys_start) * pb,
                  static_cast<size_t>(r.count) * pb)) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool shared_kv_radix_save_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= b.arena->n_arrays) return true;
    const strata::core::SharedKvArena& a = *b.arena;
    return radix_save_plane_impl(b, arena_layer_array_ptr(a, local_layer, array_idx),
                                 a.array_page_bytes[array_idx], n_pages, emit, err);
}

bool shared_kv_radix_restore_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= b.arena->n_arrays) return true;
    const strata::core::SharedKvArena& a = *b.arena;
    return radix_restore_plane_impl(b, arena_layer_array_ptr(a, local_layer, array_idx),
                                    a.array_page_bytes[array_idx], n_pages, fill, err);
}

bool shared_kv_radix_save_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err) {
    if (!b.arena || !b.arena->idx_pooled_enabled || n_completed_blocks <= 0) return true;
    const strata::core::SharedKvArena& a = *b.arena;
    return radix_save_plane_impl(b, static_cast<void*>(arena_layer_idx_ptr(a, local_layer)),
                                 a.idx_page_bytes, n_completed_blocks, emit, err);
}

bool shared_kv_radix_restore_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err) {
    if (!b.arena || !b.arena->idx_pooled_enabled || n_completed_blocks <= 0) return true;
    const strata::core::SharedKvArena& a = *b.arena;
    return radix_restore_plane_impl(b, static_cast<void*>(arena_layer_idx_ptr(a, local_layer)),
                                    a.idx_page_bytes, n_completed_blocks, fill, err);
}

int64_t shared_kv_radix_invalidate_lora_epoch_agx(strata::core::SharedKvArena& arena, uint64_t lora_epoch) {
    if (!arena.agx_) return 0;
    std::lock_guard<std::mutex> lk(arena.mu);
    return arena.agx_->radix.invalidate_lora_epoch(arena.core, lora_epoch);
}

int64_t shared_kv_radix_invalidate_all_arenas_lora_epoch_agx(uint64_t lora_epoch) {
    auto& reg = LiveRadixArenaRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    int64_t total = 0;
    for (strata::core::SharedKvArena* a : reg.arenas) {
        if (a != nullptr) {
            total += shared_kv_radix_invalidate_lora_epoch_agx(*a, lora_epoch);
        }
    }
    return total;
}

void session_on_release_shared_kv_agx(strata::core::SharedKvBinding& b) {
    if (!b.arena || !b.arena->agx_ || b.host_page_table == nullptr) return;
    strata::core::SharedKvArena& a = *b.arena;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        a.agx_->radix.release_from(a.core, b.host_page_table, b.active_pages, 0);
    }
    shared_kv_on_release_agx(b.agx_, &b, 0);
}

}  // namespace strata::agx
