// src/agx/core/tp4_head_epilogue_bcast_agx.cpp - Thread-safe registry for sharded LM-head
// epilogue BAR1-P2P Q8_1 broadcast bindings and one-shot capture-time completion receipts.
//
// Pure C++ translation unit (zero CUDA header dependency) linked into `strata_core` so Verifier,
// sharded LM-head dispatchers, CUDA parity tests, and standalone CPU unit tests share one registry.

#include "strata/agx/tp4_head_p2p.hpp"

#include <algorithm>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

struct PendingEpilogueBcastReceipt {
    int                         master_device = -1;
    const void*                 owner_key     = nullptr;
    void*                       stream        = nullptr;
    const void*                 xq_ptr        = nullptr;
    int                         h0            = 0;
    int                         T             = 0;
    Tp4HeadEpilogueBcastConsumed info{};
};

struct EpilogueBcastRegistry {
    std::mutex                                mu;
    std::vector<Tp4HeadEpilogueBcastBinding>  bindings;
    std::vector<PendingEpilogueBcastReceipt>  pending;
};

EpilogueBcastRegistry& registry() noexcept {
    static EpilogueBcastRegistry r;
    return r;
}

bool binding_valid(const Tp4HeadEpilogueBcastBinding& b) noexcept {
    if (b.master_device < 0 || b.max_t <= 0 || b.q8_row_bytes != 2304) return false;
    if (b.n_peers < 0 || b.n_peers > 3) return false;
    if (b.n_sem < 0 || b.n_sem > 3) return false;
    return true;
}

}  // namespace

void tp4_head_bind_epilogue_bcast_agx(const Tp4HeadEpilogueBcastBinding& binding) noexcept {
    if (!binding_valid(binding)) return;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    // Clear any stale pending receipts for the same (master_device, owner_key) before updating binding.
    reg.pending.erase(
        std::remove_if(reg.pending.begin(), reg.pending.end(),
                       [&](const PendingEpilogueBcastReceipt& p) {
                           return p.master_device == binding.master_device &&
                                  (binding.owner_key == nullptr || p.owner_key == binding.owner_key);
                       }),
        reg.pending.end());
    for (auto& existing : reg.bindings) {
        if (existing.master_device == binding.master_device &&
            existing.owner_key == binding.owner_key) {
            existing = binding;
            return;
        }
    }
    reg.bindings.push_back(binding);
}

void tp4_head_unbind_epilogue_bcast_agx(int master_device, const void* owner_key) noexcept {
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.bindings.erase(
        std::remove_if(reg.bindings.begin(), reg.bindings.end(),
                       [&](const Tp4HeadEpilogueBcastBinding& b) {
                           return b.master_device == master_device &&
                                  (owner_key == nullptr || b.owner_key == owner_key);
                       }),
        reg.bindings.end());
    reg.pending.erase(
        std::remove_if(reg.pending.begin(), reg.pending.end(),
                       [&](const PendingEpilogueBcastReceipt& p) {
                           return p.master_device == master_device &&
                                  (owner_key == nullptr || p.owner_key == owner_key);
                       }),
        reg.pending.end());
}

void tp4_head_reset_epilogue_bcast_pending_agx(int master_device) noexcept {
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.pending.erase(
        std::remove_if(reg.pending.begin(), reg.pending.end(),
                       [&](const PendingEpilogueBcastReceipt& p) {
                           return p.master_device == master_device;
                       }),
        reg.pending.end());
}

bool tp4_head_lookup_epilogue_bcast_agx(int master_device, const void* owner_key,
                                        Tp4HeadEpilogueBcastBinding& out) noexcept {
    if (master_device < 0) return false;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    // Exact (master_device, owner_key) match first.
    for (const auto& b : reg.bindings) {
        if (b.master_device == master_device && b.owner_key == owner_key) {
            out = b;
            return true;
        }
    }
    // Wildcard fallback (binding.owner_key == nullptr) ONLY when caller passes non-null owner_key
    // (when caller passes owner_key == nullptr, exact match above already matched any wildcard binding
    // while keeping non-wildcard bindings strictly isolated!).
    if (owner_key != nullptr) {
        for (const auto& b : reg.bindings) {
            if (b.master_device == master_device && b.owner_key == nullptr) {
                out = b;
                return true;
            }
        }
    }
    return false;
}

void tp4_head_note_epilogue_bcast_done_agx(int master_device, const void* owner_key,
                                           void* stream, const void* xq_ptr, int h0, int T,
                                           const Tp4HeadEpilogueBcastConsumed& info) noexcept {
    if (master_device < 0 || T <= 0 || h0 < 0) return;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& p : reg.pending) {
        if (p.master_device == master_device && p.stream == stream && p.owner_key == owner_key) {
            p.xq_ptr = xq_ptr;
            p.h0     = h0;
            p.T      = T;
            p.info   = info;
            return;
        }
    }
    PendingEpilogueBcastReceipt r{};
    r.master_device = master_device;
    r.owner_key     = owner_key;
    r.stream        = stream;
    r.xq_ptr        = xq_ptr;
    r.h0            = h0;
    r.T             = T;
    r.info          = info;
    reg.pending.push_back(r);
}

bool tp4_head_consume_epilogue_bcast_done_agx(int master_device, void* stream, const void* xq_ptr,
                                              int h0, int T,
                                              Tp4HeadEpilogueBcastConsumed* out,
                                              const void* owner_key) noexcept {
    if (out != nullptr) *out = Tp4HeadEpilogueBcastConsumed{};
    if (master_device < 0 || T <= 0 || h0 < 0) return false;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto it = reg.pending.begin(); it != reg.pending.end(); ++it) {
        const bool owner_ok = (owner_key == nullptr || it->owner_key == nullptr || it->owner_key == owner_key);
        if (it->master_device == master_device &&
            it->stream == stream &&
            it->xq_ptr == xq_ptr &&
            it->h0 == h0 &&
            it->T == T &&
            owner_ok) {
            if (out != nullptr) *out = it->info;
            reg.pending.erase(it);
            return true;
        }
    }
    return false;
}

}  // namespace strata::agx
