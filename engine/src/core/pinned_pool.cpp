#include "strata/core/pinned_pool.hpp"

#ifdef STRATA_Q4_OPT

#include "strata/core/pin_budget.hpp"

#include <algorithm>
#include <cstring>

namespace strata::core {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kMaxPooledRequest = 2u << 20;  // 2 MiB; larger buffers bypass pool

inline size_t align_up(size_t n) {
    if (n == 0) return kAlign;
    return (n + kAlign - 1u) & ~(kAlign - 1u);
}
}  // namespace

PinnedPool& PinnedPool::global() {
    static PinnedPool instance;
    return instance;
}

bool PinnedPool::add_slab_locked(size_t bytes, unsigned int flags) {
    const size_t cap = align_up(bytes);
    void* h = nullptr;
    const unsigned int eff_flags = flags | cudaHostAllocMapped | cudaHostAllocPortable;
    if (host_alloc_guarded(&h, cap, eff_flags) != cudaSuccess || h == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess || d == nullptr) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(h);
        return false;
    }
    std::memset(h, 0, cap);
    slabs_.push_back(Slab{static_cast<uint8_t*>(h), static_cast<uint8_t*>(d), cap, 0});
    return true;
}

bool PinnedPool::prewarm(size_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (prewarmed_ && !slabs_.empty()) return true;
    const size_t target = std::max<size_t>(bytes, 1u << 20);
    if (!add_slab_locked(target, cudaHostAllocMapped | cudaHostAllocPortable)) return false;
    prewarmed_ = true;
    return true;
}

cudaError_t PinnedPool::alloc(void** host_out, size_t bytes, unsigned int flags, void** dev_out) {
    if (host_out == nullptr) return cudaErrorInvalidValue;
    *host_out = nullptr;
    if (dev_out != nullptr) *dev_out = nullptr;
    const size_t need = align_up(bytes);
    if (need > kMaxPooledRequest) {
        void* h = nullptr;
        const cudaError_t e = host_alloc_guarded(&h, bytes, flags);
        if (e != cudaSuccess) return e;
        std::memset(h, 0, bytes);
        if (dev_out != nullptr) {
            const cudaError_t de = cudaHostGetDevicePointer(dev_out, h, 0);
            if (de != cudaSuccess) {
                (void) cudaFreeHost(h);
                return de;
            }
        }
        *host_out = h;
        return cudaSuccess;
    }

    std::lock_guard<std::mutex> lk(mu_);
    // 1. Reuse best-fit block from free list (0 CUDA API calls).
    size_t best_idx = free_list_.size();
    for (size_t i = 0; i < free_list_.size(); ++i) {
        const Block& b = free_list_[i];
        if (b.size >= need && b.size <= need * 2u) {
            if (best_idx == free_list_.size() || b.size < free_list_[best_idx].size) {
                best_idx = i;
            }
        }
    }
    if (best_idx < free_list_.size()) {
        Block blk = free_list_[best_idx];
        free_list_[best_idx] = free_list_.back();
        free_list_.pop_back();
        std::memset(blk.host, 0, bytes);
        live_[blk.host] = blk;
        ++pool_hits_;
        *host_out = blk.host;
        if (dev_out != nullptr) *dev_out = blk.dev;
        return cudaSuccess;
    }

    // 2. Bump-carve from an existing slab (0 CUDA API calls).
    for (Slab& s : slabs_) {
        if (s.used + need <= s.cap) {
            Block blk{s.host_base + s.used, s.dev_base + s.used, need};
            s.used += need;
            std::memset(blk.host, 0, bytes);
            live_[blk.host] = blk;
            ++pool_hits_;
            *host_out = blk.host;
            if (dev_out != nullptr) *dev_out = blk.dev;
            return cudaSuccess;
        }
    }

    // 3. Grow pool with a fresh 4 MiB slab.
    const size_t grow = std::max<size_t>(4u << 20, need * 4u);
    if (!add_slab_locked(grow, flags)) {
        return cudaErrorMemoryAllocation;
    }
    if (prewarmed_) ++overflow_allocs_;
    prewarmed_ = true;
    Slab& s = slabs_.back();
    Block blk{s.host_base + s.used, s.dev_base + s.used, need};
    s.used += need;
    std::memset(blk.host, 0, bytes);
    live_[blk.host] = blk;
    *host_out = blk.host;
    if (dev_out != nullptr) *dev_out = blk.dev;
    return cudaSuccess;
}

bool PinnedPool::free_or_cuda_free(void* ptr) {
    if (ptr == nullptr) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(ptr);
        if (it != live_.end()) {
            free_list_.push_back(it->second);
            live_.erase(it);
            return true;
        }
        // Check if ptr lies inside any slab (defensive against double-free).
        const auto* u = static_cast<const uint8_t*>(ptr);
        for (const Slab& s : slabs_) {
            if (u >= s.host_base && u < s.host_base + s.cap) return true;
        }
    }
    (void) cudaFreeHost(ptr);
    return false;
}

bool PinnedPool::owns(const void* ptr) const {
    if (ptr == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const auto* u = static_cast<const uint8_t*>(ptr);
    for (const Slab& s : slabs_) {
        if (u >= s.host_base && u < s.host_base + s.cap) return true;
    }
    return false;
}

uint64_t PinnedPool::pool_hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pool_hits_;
}

uint64_t PinnedPool::overflow_allocs() const {
    std::lock_guard<std::mutex> lk(mu_);
    return overflow_allocs_;
}

size_t PinnedPool::slab_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t tot = 0;
    for (const Slab& s : slabs_) tot += s.cap;
    return tot;
}

size_t PinnedPool::used_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t tot = 0;
    for (const Slab& s : slabs_) tot += s.used;
    return tot;
}

void PinnedPool::reset_for_test() {
    std::lock_guard<std::mutex> lk(mu_);
    for (Slab& s : slabs_) {
        if (s.host_base != nullptr) (void) cudaFreeHost(s.host_base);
    }
    slabs_.clear();
    free_list_.clear();
    live_.clear();
    pool_hits_ = 0;
    overflow_allocs_ = 0;
    prewarmed_ = false;
}

}  // namespace strata::core

#endif  // STRATA_Q4_OPT
