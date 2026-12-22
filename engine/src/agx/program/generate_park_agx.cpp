// src/agx/program/generate_park_agx.cpp - Strata-AGX Lane C Floor-Evict, Fast-Init & Park sidecar.
//
// Implements:
//   - A-14b: conv_floor_evict pressure recovery & STRATA_KV_HOST_FAST_INIT routing predicate
#include "strata/agx/dispatch_conv_mtp.hpp"
#include "strata/core/conversation_cache.hpp"

namespace strata::agx::lane_c {

ParkFloorEvictResult generate_conv_floor_evict(strata::core::ConversationCache& cache,
                                               uint64_t extra_bytes_needed,
                                               uint64_t ram_floor_bytes) {
    ParkFloorEvictResult res{};
    if (!flags().conv_floor_evict && extra_bytes_needed == 0) return res;

    // Bounded loop: evict oldest evictable entries until either extra_bytes_needed is reclaimed
    // or cache has no further evictable entries (preserving pinned bases and guarded donors).
    const size_t target = static_cast<size_t>(extra_bytes_needed + ram_floor_bytes);
    const size_t max_iters = cache.size() + 1;
    for (size_t iter = 0; iter < max_iters && res.bytes_freed < target; ++iter) {
        const size_t next_b = cache.oldest_evictable_bytes();
        if (next_b == 0) break;
        if (!cache.evict_oldest()) break;
        ++res.entries_evicted;
        res.bytes_freed += next_b;
    }
    return res;
}

bool generate_should_route_kv_host_fast_init(int64_t prompt_tokens,
                                             int64_t kv_resident_tokens,
                                             bool nvme_hydrated) noexcept {
    if (!flags().kv_host_fast_init) return false;
    return nvme_hydrated && kv_resident_tokens > 0 && prompt_tokens > kv_resident_tokens;
}

}  // namespace strata::agx::lane_c
