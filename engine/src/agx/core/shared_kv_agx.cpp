// src/agx/core/shared_kv_agx.cpp - SharedKvPool sidecar (`batch_prep` + `prefix_epoch`).

#include "strata/agx/core_hooks.hpp"

namespace strata::agx {

struct SharedKvExt {
    uint64_t pt_epoch = 0;
    uint64_t prefix_epoch = 0;
    int64_t max_pages = 0;
    int64_t cow_safe_prefix_pages = 0;
};

template <>
void ExtDeleter<SharedKvExt>::operator()(SharedKvExt* p) const noexcept {
    delete p;
}

void shared_kv_on_bind_agx(ExtPtr<SharedKvExt>& ext, int64_t max_pages) {
    if (!ext) ext.reset(new SharedKvExt());
    ext->max_pages = max_pages;
    ext->pt_epoch = 1;
    ext->prefix_epoch = 1;
    ext->cow_safe_prefix_pages = 0;
}

void shared_kv_note_prefix_mutation_agx(ExtPtr<SharedKvExt>& ext, bool shared_prefix_changed) noexcept {
    if (!ext) return;
    ++ext->pt_epoch;
    if (shared_prefix_changed) {
        ++ext->prefix_epoch;
    }
}

void shared_kv_on_release_agx(ExtPtr<SharedKvExt>& ext, const void* binding_ptr, int64_t first_logical_page) noexcept {
    if (ext) {
        ++ext->pt_epoch;
        if (first_logical_page <= 0) ++ext->prefix_epoch;
    }
    kv_lookahead_invalidate_shared_kv_agx(binding_ptr, first_logical_page);
}

uint64_t shared_kv_effective_epoch_agx(const ExtPtr<SharedKvExt>& ext, uint64_t fallback_pt_epoch) noexcept {
    if (!ext) return fallback_pt_epoch;
    return env().shared_kv_prefix_epoch ? ext->prefix_epoch : ext->pt_epoch;
}

bool shared_kv_batch_prep_enabled_agx() noexcept {
    return env().shared_kv_batch_prep;
}

}  // namespace strata::agx
