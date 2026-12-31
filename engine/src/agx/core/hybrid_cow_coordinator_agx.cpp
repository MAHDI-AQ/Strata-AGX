// src/agx/core/hybrid_cow_coordinator_agx.cpp - Crash-Safe Unified KV (Radix-COW) + GDN (COW Fork)
// Lifecycle Coordinator implementation.

#include "strata/agx/hybrid_cow_coordinator.hpp"

#include "strata/agx/core_hooks.hpp"
#include "strata/core/shared_kv_pool.hpp"

#include <algorithm>
#include <mutex>

namespace strata::agx {

int32_t* HybridCowCoordinator::SlotRecord::host_pt() const noexcept {
    return kv_binding ? kv_binding->host_page_table : kv_host_pt;
}

int64_t HybridCowCoordinator::SlotRecord::max_pages() const noexcept {
    return kv_binding ? kv_binding->max_pages : kv_max_pages;
}

int64_t& HybridCowCoordinator::SlotRecord::active_pages() noexcept {
    if (kv_binding) return kv_binding->active_pages;
    return kv_active_ext ? *kv_active_ext : kv_active_local;
}

int64_t HybridCowCoordinator::SlotRecord::active_pages_const() const noexcept {
    if (kv_binding) return kv_binding->active_pages;
    return kv_active_ext ? *kv_active_ext : kv_active_local;
}

HybridCowCoordinator::HybridCowCoordinator(GdnCowForkPool* gdn_pool,
                                           RadixCowKvPool* kv_radix,
                                           strata::core::SharedKvPageCore* kv_core,
                                           strata::core::SharedKvArena* kv_arena,
                                           HybridCowCallbacks callbacks)
    : gdn_pool_(gdn_pool),
      kv_radix_(kv_radix),
      kv_core_(kv_core),
      kv_arena_(kv_arena),
      callbacks_(std::move(callbacks)) {}

bool HybridCowCoordinator::check_capturing(void* stream) const noexcept {
    if (callbacks_.is_capturing && callbacks_.is_capturing(stream)) return true;
#if !defined(STRATA_GDN_COW_CPU_STANDALONE) && !defined(STRATA_RADIX_COW_CPU_STANDALONE)
    if (cuda::radix_cow_stream_is_capturing(stream)) return true;
#endif
    return false;
}

void HybridCowCoordinator::release_kv_locked(SlotRecord& sl) {
    if (sl.kv_binding != nullptr && kv_arena_ != nullptr) {
        session_on_release_shared_kv_agx(*sl.kv_binding);
    } else if (kv_radix_ != nullptr && kv_core_ != nullptr && sl.host_pt() != nullptr) {
        if (kv_arena_ != nullptr) {
            std::lock_guard<std::mutex> alk(kv_arena_->mu);
            kv_radix_->release_from(*kv_core_, sl.host_pt(), sl.active_pages(), 0);
        } else {
            kv_radix_->release_from(*kv_core_, sl.host_pt(), sl.active_pages(), 0);
        }
    }
    sl.aligned_tokens = 0;
}

bool HybridCowCoordinator::register_slot(const HybridSlotBinding& desc, std::string& err) {
    if (desc.slot_id < 0) {
        err = "hybrid_cow: invalid slot_id";
        return false;
    }
    if (gdn_pool_ == nullptr || kv_radix_ == nullptr || kv_core_ == nullptr) {
        err = "hybrid_cow: coordinator missing pool pointer";
        return false;
    }
    if (desc.kv_binding == nullptr && (desc.kv_host_pt == nullptr || desc.kv_max_pages <= 0)) {
        err = "hybrid_cow: missing KV page table binding";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (slots_.find(desc.slot_id) != slots_.end()) {
        return true;
    }

    const bool gdn_ok = desc.gdn_pinned_home
        ? gdn_pool_->register_slot(desc.slot_id, desc.gdn_home_base, desc.gdn_n_layers,
                                   desc.gdn_layer_bytes, desc.device, /*pinned_home=*/true)
        : gdn_pool_->register_pool_slot(desc.slot_id, desc.gdn_n_layers, desc.gdn_layer_bytes, desc.device);
    if (!gdn_ok) {
        err = "hybrid_cow: GDN slot registration failed";
        return false;
    }

    SlotRecord rec{};
    rec.slot_id = desc.slot_id;
    rec.kv_binding = desc.kv_binding;
    rec.kv_host_pt = desc.kv_host_pt;
    rec.kv_max_pages = desc.kv_max_pages;
    rec.kv_active_ext = desc.kv_active_pages_ptr;
    rec.kv_active_local = 0;
    slots_.emplace(desc.slot_id, rec);
    return true;
}

bool HybridCowCoordinator::joint_attach_and_fork(int32_t src_slot,
                                                 int32_t dst_slot,
                                                 const int32_t* tokens,
                                                 int64_t n_tokens,
                                                 int64_t gdn_checkpoint_tokens,
                                                 const RadixNamespace& ns,
                                                 void* stream,
                                                 HybridForkResult& out,
                                                 std::string& err) {
    out = HybridForkResult{};
    if (gdn_pool_ == nullptr || kv_radix_ == nullptr || kv_core_ == nullptr) {
        err = "hybrid_cow: uninitialized coordinator";
        return false;
    }
    if (src_slot == dst_slot) {
        out.ok = true;
        return true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto src_it = slots_.find(src_slot);
    auto dst_it = slots_.find(dst_slot);
    if (src_it == slots_.end() || dst_it == slots_.end()) {
        err = "hybrid_cow: unregistered src or dst slot";
        return false;
    }
    if (check_capturing(stream)) {
        kv_radix_->note_capture_blocked();
        ++stats_.joint_forks_rolled_back;
        err = "hybrid_cow: joint_attach_and_fork blocked during CUDA graph capture";
        return false;
    }

    SlotRecord& src = src_it->second;
    SlotRecord& dst = dst_it->second;

    // Enforce strict GDN checkpoint alignment: NEVER attach KV past non-reversible GDN boundary.
    int64_t max_align = n_tokens;
    if (gdn_checkpoint_tokens >= 0 && gdn_checkpoint_tokens < max_align) {
        max_align = gdn_checkpoint_tokens;
    }
    if (max_align < 0) max_align = 0;

    // Step 1: Attach KV prefix via Radix content-addressed attach (or explicit share_prefix for partial tail).
    const int64_t ps = std::max<int64_t>(kv_radix_->page_tokens(), 1);
    const int64_t full_aligned_pages = max_align / ps;
    const bool has_partial_tail = (max_align % ps) != 0;

    bool kv_attached = false;
    if (max_align > 0) {
        if (!has_partial_tail && tokens != nullptr && full_aligned_pages > 0) {
            RadixCowMatchResult mr{};
            if (dst.kv_binding != nullptr && kv_arena_ != nullptr) {
                if (!shared_kv_radix_attach_prefix_agx(*dst.kv_binding, tokens, n_tokens, ns.lora_epoch,
                                                       stream, mr, err, max_align)) {
                    ++stats_.joint_forks_rolled_back;
                    return false;
                }
            } else {
                if (kv_arena_ != nullptr) {
                    std::lock_guard<std::mutex> alk(kv_arena_->mu);
                    mr = kv_radix_->attach_prefix(*kv_core_, dst.host_pt(), dst.max_pages(), dst.active_pages(),
                                                  tokens, n_tokens, ns, max_align);
                } else {
                    mr = kv_radix_->attach_prefix(*kv_core_, dst.host_pt(), dst.max_pages(), dst.active_pages(),
                                                  tokens, n_tokens, ns, max_align);
                }
                if (mr.matched_pages > 0 && callbacks_.upload_kv_pt) {
                    if (!callbacks_.upload_kv_pt(dst_slot, 0, mr.matched_pages - 1, stream, err)) {
                        release_kv_locked(dst);
                        ++stats_.joint_forks_rolled_back;
                        return false;
                    }
                }
            }
            if (mr.matched_pages == full_aligned_pages) {
                kv_attached = true;
                out.used_radix_attach = true;
                out.matched_kv_pages = mr.matched_pages;
                out.resurrected_kv_pages = mr.resurrected_from_lru;
                out.deepest_hash = mr.deepest_hash;
                out.aligned_tokens = mr.matched_tokens;
            }
        }

        // Fall back to zero-copy explicit share_prefix from src_slot when a partial tail or uncommitted
        // pages exist up to `max_align` (still 0 KV bytes copied).
        if (!kv_attached) {
            int64_t n_shared = 0;
            if (src.kv_binding != nullptr && dst.kv_binding != nullptr && kv_arena_ != nullptr) {
                if (!shared_kv_radix_share_prefix_agx(*src.kv_binding, *dst.kv_binding, max_align, stream, err)) {
                    release_kv_locked(dst);
                    ++stats_.joint_forks_rolled_back;
                    return false;
                }
                n_shared = dst.kv_binding->active_pages;
            } else {
                bool shared_ok = false;
                if (kv_arena_ != nullptr) {
                    std::lock_guard<std::mutex> alk(kv_arena_->mu);
                    shared_ok = kv_radix_->share_prefix(*kv_core_, src.host_pt(), src.max_pages(),
                                                        dst.host_pt(), dst.max_pages(), dst.active_pages(),
                                                        max_align, n_shared, err);
                } else {
                    shared_ok = kv_radix_->share_prefix(*kv_core_, src.host_pt(), src.max_pages(),
                                                        dst.host_pt(), dst.max_pages(), dst.active_pages(),
                                                        max_align, n_shared, err);
                }
                if (!shared_ok) {
                    release_kv_locked(dst);
                    ++stats_.joint_forks_rolled_back;
                    return false;
                }
                if (n_shared > 0 && callbacks_.upload_kv_pt) {
                    if (!callbacks_.upload_kv_pt(dst_slot, 0, n_shared - 1, stream, err)) {
                        release_kv_locked(dst);
                        ++stats_.joint_forks_rolled_back;
                        return false;
                    }
                }
            }
            kv_attached = true;
            out.used_explicit_share = true;
            out.matched_kv_pages = n_shared;
            out.aligned_tokens = max_align;
        }
    } else {
        release_kv_locked(dst);
        out.aligned_tokens = 0;
    }

    // Step 2: O(1) GPU Copy-on-Write GDN fork (0 bytes copied).
    // On ANY failure, atomically roll back dst's KV pages so ZERO dangling refs survive.
    if (!gdn_pool_->fork_session(src_slot, dst_slot, stream)) {
        release_kv_locked(dst);
        ++stats_.joint_forks_rolled_back;
        err = "hybrid_cow: GDN fork_session failed (KV rolled back atomically)";
        out = HybridForkResult{};
        return false;
    }

    dst.aligned_tokens = out.aligned_tokens;
    dst.lora_epoch = ns.lora_epoch;
    out.ok = true;
    ++stats_.joint_forks_ok;
    return true;
}

bool HybridCowCoordinator::joint_prepare_write(int32_t slot_id,
                                               int64_t pos0,
                                               int64_t n_tokens,
                                               void* stream,
                                               HybridWriteResult& out,
                                               std::string& err) {
    out = HybridWriteResult{};
    if (gdn_pool_ == nullptr || kv_radix_ == nullptr || kv_core_ == nullptr) {
        err = "hybrid_cow: uninitialized coordinator";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        err = "hybrid_cow: unregistered slot_id";
        return false;
    }
    SlotRecord& sl = it->second;

    const bool gdn_shared = gdn_pool_->is_any_layer_shared(slot_id);
    bool kv_needs_mut = false;
    if (n_tokens > 0) {
        if (kv_arena_ != nullptr) {
            std::lock_guard<std::mutex> alk(kv_arena_->mu);
            kv_needs_mut = kv_radix_->prepare_write_needs_mutation(*kv_core_, sl.host_pt(), sl.max_pages(), pos0, n_tokens);
        } else {
            kv_needs_mut = kv_radix_->prepare_write_needs_mutation(*kv_core_, sl.host_pt(), sl.max_pages(), pos0, n_tokens);
        }
    }

    // Capture guard: fast O(1) pass if BOTH GDN and KV are already exclusive; fail closed before mutating either.
    if ((gdn_shared || kv_needs_mut) && check_capturing(stream)) {
        kv_radix_->note_capture_blocked();
        ++stats_.joint_prepare_writes_blocked;
        err = "hybrid_cow: joint_prepare_write mutation blocked during CUDA graph capture";
        return false;
    }

    // Step 1: Materialize ALL GDN layers into exclusive writable ownership (single-launch uint4 kernel).
    if (!gdn_pool_->ensure_all_writable(slot_id, stream)) {
        ++stats_.joint_prepare_writes_blocked;
        err = "hybrid_cow: GDN ensure_all_writable failed";
        return false;
    }
    out.gdn_materialized = gdn_shared;

    // Step 2: Materialize KV pages (+ idx_pooled) into exclusive writable ownership.
    if (n_tokens > 0) {
        if (sl.kv_binding != nullptr && kv_arena_ != nullptr) {
            if (!shared_kv_radix_prepare_write_agx(*sl.kv_binding, pos0, n_tokens, stream, err)) {
                ++stats_.joint_prepare_writes_blocked;
                return false;
            }
            out.kv_mutated = kv_needs_mut;
        } else {
            RadixCowPrepareResult pr{};
            if (kv_arena_ != nullptr) {
                std::lock_guard<std::mutex> alk(kv_arena_->mu);
                pr = kv_radix_->prepare_write(
                    *kv_core_, sl.host_pt(), sl.max_pages(), sl.active_pages(), pos0, n_tokens, err, false);
            } else {
                pr = kv_radix_->prepare_write(
                    *kv_core_, sl.host_pt(), sl.max_pages(), sl.active_pages(), pos0, n_tokens, err, false);
            }
            if (!pr.ok) {
                ++stats_.joint_prepare_writes_blocked;
                return false;
            }
            if (!pr.cow_copies.empty() && callbacks_.apply_kv_cow) {
                if (!callbacks_.apply_kv_cow(pr.cow_copies, stream, err)) {
                    ++stats_.joint_prepare_writes_blocked;
                    return false;
                }
            }
            if (pr.dirty_hi >= pr.dirty_lo && callbacks_.upload_kv_pt) {
                if (!callbacks_.upload_kv_pt(slot_id, pr.dirty_lo, pr.dirty_hi, stream, err)) {
                    ++stats_.joint_prepare_writes_blocked;
                    return false;
                }
            }
            out.kv_mutated = kv_needs_mut;
            out.kv_dirty_lo = pr.dirty_lo;
            out.kv_dirty_hi = pr.dirty_hi;
            out.kv_evicted_pages = pr.evicted_pages;
            out.kv_cow_copies = std::move(pr.cow_copies);
        }
    }

    out.ok = true;
    ++stats_.joint_prepare_writes_ok;
    return true;
}

bool HybridCowCoordinator::joint_commit_prefix(int32_t slot_id,
                                               const int32_t* tokens,
                                               int64_t n_tokens,
                                               const RadixNamespace& ns,
                                               void* stream,
                                               RadixCowCommitResult& out,
                                               std::string& err) {
    out = RadixCowCommitResult{};
    if (kv_radix_ == nullptr || kv_core_ == nullptr) {
        err = "hybrid_cow: uninitialized coordinator";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        err = "hybrid_cow: unregistered slot_id";
        return false;
    }
    if (check_capturing(stream)) {
        kv_radix_->note_capture_blocked();
        err = "hybrid_cow: joint_commit_prefix blocked during CUDA graph capture";
        return false;
    }

    SlotRecord& sl = it->second;
    if (sl.kv_binding != nullptr && kv_arena_ != nullptr) {
        if (!shared_kv_radix_commit_prefix_agx(*sl.kv_binding, tokens, n_tokens, ns.lora_epoch, stream, out, err)) {
            return false;
        }
    } else {
        std::unique_lock<std::mutex> alk;
        if (kv_arena_ != nullptr) alk = std::unique_lock<std::mutex>(kv_arena_->mu);
        out = kv_radix_->commit_prefix(*kv_core_, sl.host_pt(), sl.max_pages(), sl.active_pages_const(),
                                       tokens, n_tokens, ns, /*defer_duplicate_frees=*/true);
        if (alk.owns_lock()) alk.unlock();
        if (out.dirty_hi >= out.dirty_lo && callbacks_.upload_kv_pt) {
            if (!callbacks_.upload_kv_pt(slot_id, out.dirty_lo, out.dirty_hi, stream, err)) {
                // Keep deferred duplicate pages pinned: GPU page tables were not updated, so freeing now risks GPU UAF.
                return false;
            }
        }
        if (!out.deferred_free_pages.empty()) {
            if (kv_arena_ != nullptr) {
                std::lock_guard<std::mutex> alk2(kv_arena_->mu);
                out.freed_duplicate_pages += kv_radix_->finalize_deferred_frees(*kv_core_, out.deferred_free_pages);
            } else {
                out.freed_duplicate_pages += kv_radix_->finalize_deferred_frees(*kv_core_, out.deferred_free_pages);
            }
        }
    }

    sl.lora_epoch = ns.lora_epoch;
    ++stats_.joint_commits_ok;
    return true;
}

bool HybridCowCoordinator::joint_release_slot(int32_t slot_id, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    release_kv_locked(it->second);
    const bool gdn_ok = (gdn_pool_ != nullptr) ? gdn_pool_->release_slot(slot_id, stream) : true;
    ++stats_.joint_releases;
    return gdn_ok;
}

bool HybridCowCoordinator::joint_unregister_slot(int32_t slot_id, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    release_kv_locked(it->second);
    const bool gdn_ok = (gdn_pool_ != nullptr) ? gdn_pool_->unregister_slot(slot_id, stream) : true;
    slots_.erase(it);
    ++stats_.joint_unregisters;
    return gdn_ok;
}

int64_t HybridCowCoordinator::joint_invalidate_lora_epoch(uint64_t lora_epoch) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    if (kv_arena_ != nullptr) {
        n = shared_kv_radix_invalidate_lora_epoch_agx(*kv_arena_, lora_epoch);
    } else if (kv_radix_ != nullptr && kv_core_ != nullptr) {
        n = kv_radix_->invalidate_lora_epoch(*kv_core_, lora_epoch);
    }
    if (n > 0) ++stats_.lora_invalidations;
    return n;
}

bool HybridCowCoordinator::verify_invariants(std::string* reason) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (kv_radix_ != nullptr && kv_core_ != nullptr) {
        if (kv_arena_ != nullptr) {
            std::lock_guard<std::mutex> alk(kv_arena_->mu);
            if (!kv_radix_->verify_invariants(*kv_core_, reason)) return false;
        } else {
            if (!kv_radix_->verify_invariants(*kv_core_, reason)) return false;
        }
    }
    if (gdn_pool_ != nullptr) {
        for (const auto& kv : slots_) {
            if (!gdn_pool_->has_slot(kv.first)) {
                if (reason != nullptr) *reason = "hybrid_cow: registered slot missing from GdnCowForkPool";
                return false;
            }
        }
    }
    return true;
}

bool HybridCowCoordinator::has_slot(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return slots_.find(slot_id) != slots_.end();
}

int64_t HybridCowCoordinator::slot_active_kv_pages(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    return (it != slots_.end()) ? it->second.active_pages_const() : 0;
}

int64_t HybridCowCoordinator::slot_aligned_tokens(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    return (it != slots_.end()) ? it->second.aligned_tokens : 0;
}

HybridCowStats HybridCowCoordinator::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

}  // namespace strata::agx
