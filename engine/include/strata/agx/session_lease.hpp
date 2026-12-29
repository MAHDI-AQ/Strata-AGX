#pragma once
// include/strata/agx/session_lease.hpp - C++ 3-Tier SessionLeaseRegistry (VRAM -> Host RAM -> NVMe).
//
// Mirrors `terminal/serve/agx/nvme_tier.py::SessionLeaseRegistry` for the AGX sidecar runtime:
//   - Tier 1: Hot VRAM (slot lease, default 600s TTL)
//   - Tier 2: Warm Host RAM (displaced/expired VRAM leases remain warm in RAM)
//   - Tier 3: Cold Persistent NVMe (delta v2 shards, guarded by non-stalling TbwWriteGovernor)

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::agx {

enum class LeaseTier : uint8_t {
    Vram = 0,
    HostRam = 1,
    Nvme = 2,
};

struct SessionLease {
    std::string session_id;
    std::string session_key;
    LeaseTier tier = LeaseTier::Vram;
    int slot = -1;
    uint64_t held_tokens = 0;
    uint64_t nvme_clean_tokens = 0;
    uint64_t expires_s = 0;
    uint64_t last_access_s = 0;
    bool hydrating = false;
};

class SessionLeaseRegistry {
public:
    explicit SessionLeaseRegistry(uint64_t vram_ttl_s = 600, uint64_t ram_ttl_s = 1800, uint64_t nvme_ttl_s = 86400)
        : vram_ttl_s_(vram_ttl_s), ram_ttl_s_(ram_ttl_s), nvme_ttl_s_(nvme_ttl_s) {}

    void acquire_vram(const std::string& session_id, const std::string& session_key,
                      int slot, uint64_t held_tokens, uint64_t now_s) {
        if (session_id.empty() || slot < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        // Demote any prior session holding this slot to Warm Host RAM.
        for (auto& kv : leases_) {
            if (kv.first != session_id && kv.second.tier == LeaseTier::Vram && kv.second.slot == slot) {
                kv.second.tier = LeaseTier::HostRam;
                kv.second.slot = -1;
                kv.second.expires_s = now_s + ram_ttl_s_;
            }
        }
        auto& l = leases_[session_id];
        l.session_id = session_id;
        if (!session_key.empty()) l.session_key = session_key;
        l.tier = LeaseTier::Vram;
        l.slot = slot;
        l.held_tokens = held_tokens;
        l.expires_s = now_s + vram_ttl_s_;
        l.last_access_s = now_s;
        if (!l.session_key.empty()) key_to_sid_[l.session_key] = session_id;
    }

    bool demote_to_ram(const std::string& session_id, uint64_t now_s) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = leases_.find(session_id);
        if (it == leases_.end()) return false;
        it->second.tier = LeaseTier::HostRam;
        it->second.slot = -1;
        it->second.expires_s = now_s + ram_ttl_s_;
        it->second.last_access_s = now_s;
        return true;
    }

    bool demote_to_nvme(const std::string& session_id, uint64_t clean_tokens, uint64_t now_s) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = leases_.find(session_id);
        if (it == leases_.end()) return false;
        it->second.tier = LeaseTier::Nvme;
        it->second.slot = -1;
        if (clean_tokens > it->second.nvme_clean_tokens) it->second.nvme_clean_tokens = clean_tokens;
        it->second.expires_s = now_s + nvme_ttl_s_;
        it->second.last_access_s = now_s;
        return true;
    }

    std::optional<SessionLease> get(const std::string& session_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = leases_.find(session_id);
        if (it == leases_.end()) return std::nullopt;
        return it->second;
    }

    bool drop(const std::string& key_or_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = leases_.find(key_or_id);
        if (it != leases_.end()) {
            if (!it->second.session_key.empty()) key_to_sid_.erase(it->second.session_key);
            leases_.erase(it);
            return true;
        }
        auto kit = key_to_sid_.find(key_or_id);
        if (kit != key_to_sid_.end()) {
            leases_.erase(kit->second);
            key_to_sid_.erase(kit);
            return true;
        }
        return false;
    }

    void mark_hydrating(const std::string& session_key, bool active) {
        if (session_key.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (active) hydrating_keys_.insert(session_key);
        else hydrating_keys_.erase(session_key);
    }

    std::vector<std::string> active_nvme_keys(uint64_t now_s) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::unordered_set<std::string> out(hydrating_keys_.begin(), hydrating_keys_.end());
        for (const auto& kv : leases_) {
            const auto& l = kv.second;
            if (l.tier == LeaseTier::Vram || (l.tier == LeaseTier::HostRam && l.expires_s > now_s)) {
                out.insert(l.session_key.empty() ? l.session_id : l.session_key);
            }
        }
        return std::vector<std::string>(out.begin(), out.end());
    }

    size_t cleanup_expired(uint64_t now_s) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t transitioned = 0;
        for (auto it = leases_.begin(); it != leases_.end();) {
            auto& l = it->second;
            if (l.expires_s > now_s) {
                ++it;
                continue;
            }
            if (l.tier == LeaseTier::Vram) {
                l.tier = LeaseTier::HostRam;
                l.slot = -1;
                l.expires_s = now_s + ram_ttl_s_;
                ++transitioned;
                ++it;
            } else if (l.tier == LeaseTier::HostRam) {
                l.tier = LeaseTier::Nvme;
                l.slot = -1;
                l.expires_s = now_s + nvme_ttl_s_;
                ++transitioned;
                ++it;
            } else {
                if (!l.session_key.empty()) key_to_sid_.erase(l.session_key);
                it = leases_.erase(it);
                ++transitioned;
            }
        }
        return transitioned;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        leases_.clear();
        key_to_sid_.clear();
        hydrating_keys_.clear();
    }

    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return leases_.size();
    }

private:
    uint64_t vram_ttl_s_;
    uint64_t ram_ttl_s_;
    uint64_t nvme_ttl_s_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, SessionLease> leases_;
    std::unordered_map<std::string, std::string> key_to_sid_;
    std::unordered_set<std::string> hydrating_keys_;
};

}  // namespace strata::agx
