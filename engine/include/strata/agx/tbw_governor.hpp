#pragma once
// include/strata/agx/tbw_governor.hpp - Rolling 24h NVMe TBW Governor with Pre-Check & Backoff Fix.
//
// Hardened NVMe TBW write governor with pre-commit TBW reservation +
// exponential backoff so `!DELTA_V2` O_DIRECT commits never exceed daily write budgets or thrash
// NVMe queues under sustained 36-slot session churn.

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace strata::agx {

class TbwWriteGovernor {
public:
    enum class Regime : uint8_t { Green = 0, Soft = 1, Hard = 2 };

    struct Config {
        uint64_t soft_bytes_per_day       = 150ULL * 1000ULL * 1000ULL * 1000ULL;  // 150 GB/day
        uint64_t hard_bytes_per_day       = 300ULL * 1000ULL * 1000ULL * 1000ULL;  // 300 GB/day
        uint64_t hard_base_trickle_per_day = 20ULL * 1000ULL * 1000ULL * 1000ULL;  // 20 GB/day base trickle
        uint64_t base_min_tokens          = 2048;
        uint64_t hard_base_min_tokens     = 8192;
        uint64_t leaf_min_tokens_green    = 2048;
        uint16_t leaf_min_hits_green      = 1;
        uint64_t leaf_min_tokens_soft     = 8192;
        uint16_t leaf_min_hits_soft       = 2;
        uint64_t soft_leaf_pace_bps       = 128ULL << 20;                          // 128 MiB/s soft throttle
        uint64_t base_backoff_ms          = 50;                                    // initial backoff on saturation
        uint64_t max_backoff_ms           = 5000;                                  // capped backoff (5s)

        static Config for_endurance_93gb() noexcept {
            Config c{};
            c.soft_bytes_per_day = 75ULL * 1000ULL * 1000ULL * 1000ULL;            // 75 GB/day soft
            c.hard_bytes_per_day = 93ULL * 1000ULL * 1000ULL * 1000ULL;            // 93 GB/day hard (endurance cap)
            c.hard_base_trickle_per_day = 8ULL * 1000ULL * 1000ULL * 1000ULL;      // 8 GB/day base trickle
            return c;
        }

        static bool idle_shadow_sync_from_env() noexcept {
            const char* v = std::getenv("STRATA_NVME_IDLE_SHADOW_SYNC");
            if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_IDLE_SHADOW_SYNC");
            if (v == nullptr || v[0] == '\0') return false;
            return v[0] == '1' && v[1] == '\0';
        }

        static Config from_env() noexcept {
            Config c{};
            auto parse_pos_u64 = [](const char* s, uint64_t& out) noexcept -> bool {
                if (s == nullptr || s[0] == '\0') return false;
                while (*s == ' ' || *s == '\t') ++s;
                if (*s == '-' || *s == '\0') return false;
                char* end = nullptr;
                errno = 0;
                const unsigned long long v = std::strtoull(s, &end, 10);
                if (end == s || errno == ERANGE || v == 0ULL) return false;
                out = static_cast<uint64_t>(v);
                return true;
            };
            constexpr uint64_t kMaxGb  = UINT64_MAX / 1000000000ULL;
            constexpr uint64_t kMaxGib = UINT64_MAX >> 30;
            if (const char* prof = std::getenv("STRATA_NVME_TBW_PROFILE"); prof && std::strcmp(prof, "endurance_93gb") == 0) {
                c = for_endurance_93gb();
            }
            const char* soft_v = std::getenv("STRATA_NVME_TBW_SOFT_GB");
            if (soft_v == nullptr || soft_v[0] == '\0') soft_v = std::getenv("STRATA_TBW_SOFT_GB_DAY");
            uint64_t parsed = 0;
            if (parse_pos_u64(soft_v, parsed)) {
                c.soft_bytes_per_day = (parsed > kMaxGb) ? UINT64_MAX : (parsed * 1000000000ULL);
            }
            if (parse_pos_u64(std::getenv("STRATA_NVME_TBW_HARD_GB"), parsed)) {
                c.hard_bytes_per_day = (parsed > kMaxGb) ? UINT64_MAX : (parsed * 1000000000ULL);
            } else if (parse_pos_u64(std::getenv("STRATA_NVME_DAILY_BUDGET_GIB"), parsed)) {
                c.hard_bytes_per_day = (parsed > kMaxGib) ? UINT64_MAX : (parsed << 30);
            }
            if (c.soft_bytes_per_day > c.hard_bytes_per_day) c.soft_bytes_per_day = c.hard_bytes_per_day;
            return c;
        }
    };

    struct PreCheckDecision {
        bool allowed = false;
        bool ram_only_fallback = false;
        bool reserved_as_hard_base = false;
        Regime regime = Regime::Green;
        uint64_t backoff_ms = 0;
        const char* reason = "ok";
    };

    TbwWriteGovernor() : cfg_(Config::from_env()) {}
    explicit TbwWriteGovernor(const Config& cfg) : cfg_(cfg) {}

    static uint64_t steady_seconds_now() noexcept {
        using namespace std::chrono;
        return static_cast<uint64_t>(duration_cast<seconds>(steady_clock::now().time_since_epoch()).count());
    }

    Config config() const noexcept { std::lock_guard<std::mutex> lk(mu_); return cfg_; }
    void set_config(const Config& cfg) noexcept { std::lock_guard<std::mutex> lk(mu_); cfg_ = cfg; }
    void reset_for_tests() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        buckets_ = {};
        reserved_bytes_ = 0;
        reserved_hard_base_bytes_ = 0;
        denied_count_ = 0;
        consecutive_denials_ = 0;
        cfg_ = Config::from_env();
    }
    void set_force_ram_only_path(std::string p) { std::lock_guard<std::mutex> lk(mu_); force_ram_only_path_ = std::move(p); }

    bool force_ram_only_active() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return force_ram_only_active_locked();
    }

    uint64_t rolling_24h_bytes(uint64_t now_s = 0) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return rolling_24h_bytes_locked(now_s);
    }

    uint64_t reserved_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return reserved_bytes_;
    }

    uint64_t denied_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return denied_count_;
    }

    Regime regime(uint64_t now_s = 0) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return regime_locked(now_s);
    }

    /// Pre-check + atomic reservation with exponential backoff fix for `!DELTA_V2` writes.
    /// Rejects writes BEFORE opening/writing O_DIRECT shards when daily TBW budget + in-flight
    /// reservations would cross Hard limit or when backoff cooldown is active.
    PreCheckDecision pre_check_and_reserve(bool is_base, uint64_t tokens, uint16_t hits,
                                           uint64_t est_bytes, uint64_t now_s = 0) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (now_s == 0) now_s = steady_seconds_now();
        PreCheckDecision d{};
        if (force_ram_only_active_locked()) {
            d.allowed = false;
            d.ram_only_fallback = true;
            d.regime = Regime::Hard;
            d.backoff_ms = cfg_.max_backoff_ms;
            d.reason = "force_ram_only";
            ++denied_count_;
            ++consecutive_denials_;
            return d;
        }
        const uint64_t used = rolling_24h_bytes_locked(now_s);
        const uint64_t used_plus_res = (reserved_bytes_ > UINT64_MAX - used) ? UINT64_MAX : (used + reserved_bytes_);
        const uint64_t projected = (est_bytes > UINT64_MAX - used_plus_res) ? UINT64_MAX : (used_plus_res + est_bytes);
        d.regime = (projected >= cfg_.hard_bytes_per_day)
                       ? Regime::Hard
                       : ((projected >= cfg_.soft_bytes_per_day) ? Regime::Soft : Regime::Green);
        if (d.regime == Regime::Hard) {
            const uint64_t hard_base_used = rolling_24h_hard_base_locked(now_s);
            const uint64_t hb_plus_res =
                (reserved_hard_base_bytes_ > UINT64_MAX - hard_base_used)
                    ? UINT64_MAX
                    : (hard_base_used + reserved_hard_base_bytes_);
            const uint64_t hard_base_proj =
                (est_bytes > UINT64_MAX - hb_plus_res) ? UINT64_MAX : (hb_plus_res + est_bytes);
            if (!is_base || tokens < cfg_.hard_base_min_tokens ||
                hard_base_proj > cfg_.hard_base_trickle_per_day) {
                d.allowed = false;
                d.ram_only_fallback = true;
                d.backoff_ms = compute_backoff_ms_locked();
                d.reason = "tbw_hard_cap";
                ++denied_count_;
                ++consecutive_denials_;
                return d;
            }
        } else if (d.regime == Regime::Soft) {
            if (is_base && tokens < cfg_.base_min_tokens) {
                d.allowed = false;
                d.reason = "below_base_min_tokens";
                return d;
            }
            if (!is_base && (tokens < cfg_.leaf_min_tokens_soft || hits < cfg_.leaf_min_hits_soft)) {
                d.allowed = false;
                d.ram_only_fallback = true;
                d.backoff_ms = compute_backoff_ms_locked();
                d.reason = "tbw_soft_filter";
                ++denied_count_;
                ++consecutive_denials_;
                return d;
            }
            if (!is_base && cfg_.soft_leaf_pace_bps > 0) {
                const uint64_t pace_ms = (est_bytes > UINT64_MAX / 1000ULL)
                                             ? cfg_.max_backoff_ms
                                             : ((est_bytes * uint64_t(1000)) / cfg_.soft_leaf_pace_bps);
                d.backoff_ms = cfg_.max_backoff_ms < pace_ms ? cfg_.max_backoff_ms : pace_ms;
            }
        } else {
            if (is_base && tokens < cfg_.base_min_tokens) {
                d.allowed = false;
                d.reason = "below_base_min_tokens";
                return d;
            }
            if (!is_base && (tokens < cfg_.leaf_min_tokens_green || hits < cfg_.leaf_min_hits_green)) {
                d.allowed = false;
                d.reason = "below_leaf_min_tokens";
                return d;
            }
        }
        reserved_bytes_ = (est_bytes > UINT64_MAX - reserved_bytes_) ? UINT64_MAX : (reserved_bytes_ + est_bytes);
        if (d.regime == Regime::Hard && is_base) {
            d.reserved_as_hard_base = true;
            reserved_hard_base_bytes_ =
                (est_bytes > UINT64_MAX - reserved_hard_base_bytes_)
                    ? UINT64_MAX
                    : (reserved_hard_base_bytes_ + est_bytes);
        }
        consecutive_denials_ = 0;
        d.allowed = true;
        d.reason = "ok";
        return d;
    }

    void commit_reservation(uint64_t reserved_est, uint64_t actual_written, bool is_base,
                            uint64_t now_s = 0, bool reserved_as_hard_base = false) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t used = rolling_24h_bytes_locked(now_s);
        const bool in_hard = (regime_locked(now_s) == Regime::Hard) ||
                             (actual_written >= cfg_.hard_bytes_per_day) ||
                             (used >= cfg_.hard_bytes_per_day - actual_written);
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
        if (reserved_as_hard_base) {
            reserved_hard_base_bytes_ =
                (reserved_hard_base_bytes_ >= reserved_est) ? (reserved_hard_base_bytes_ - reserved_est) : 0ULL;
        }
        if (reserved_hard_base_bytes_ > reserved_bytes_) reserved_hard_base_bytes_ = reserved_bytes_;
        if (actual_written > 0) record_write_locked(actual_written, is_base, in_hard, now_s);
    }

    void release_reservation(uint64_t reserved_est, bool reserved_as_hard_base = false) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
        if (reserved_as_hard_base) {
            reserved_hard_base_bytes_ =
                (reserved_hard_base_bytes_ >= reserved_est) ? (reserved_hard_base_bytes_ - reserved_est) : 0ULL;
        }
        if (reserved_hard_base_bytes_ > reserved_bytes_) reserved_hard_base_bytes_ = reserved_bytes_;
    }

private:
    static constexpr uint64_t kHourOffset = 24ULL;
    struct HourBucket {
        uint64_t hour = UINT64_MAX;
        uint64_t bytes = 0;
        uint64_t hard_base_bytes = 0;
    };

    uint64_t rolling_24h_bytes_locked(uint64_t now_s) const noexcept {
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        uint64_t sum = 0;
        for (size_t i = 0; i < 24; ++i) {
            if (cur_hr >= buckets_[i].hour && (cur_hr - buckets_[i].hour) < 24ULL) {
                sum = (buckets_[i].bytes > UINT64_MAX - sum) ? UINT64_MAX : (sum + buckets_[i].bytes);
            }
        }
        return sum;
    }

    uint64_t rolling_24h_hard_base_locked(uint64_t now_s) const noexcept {
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        uint64_t sum = 0;
        for (size_t i = 0; i < 24; ++i) {
            if (cur_hr >= buckets_[i].hour && (cur_hr - buckets_[i].hour) < 24ULL) {
                sum = (buckets_[i].hard_base_bytes > UINT64_MAX - sum)
                          ? UINT64_MAX
                          : (sum + buckets_[i].hard_base_bytes);
            }
        }
        return sum;
    }

    bool force_ram_only_active_locked() const noexcept {
#if !defined(_WIN32)
        if (!force_ram_only_path_.empty() && ::access(force_ram_only_path_.c_str(), F_OK) == 0) return true;
#endif
        return false;
    }

    Regime regime_locked(uint64_t now_s) const noexcept {
        if (force_ram_only_active_locked()) return Regime::Hard;
        const uint64_t used_base = rolling_24h_bytes_locked(now_s);
        const uint64_t used = (reserved_bytes_ > UINT64_MAX - used_base) ? UINT64_MAX : (used_base + reserved_bytes_);
        if (used >= cfg_.hard_bytes_per_day) return Regime::Hard;
        if (used >= cfg_.soft_bytes_per_day) return Regime::Soft;
        return Regime::Green;
    }

    uint64_t compute_backoff_ms_locked() const noexcept {
        const uint32_t shift = consecutive_denials_ < 8u ? consecutive_denials_ : 8u;
        const uint64_t delay = (cfg_.base_backoff_ms > (UINT64_MAX >> shift))
                                   ? UINT64_MAX
                                   : (cfg_.base_backoff_ms << shift);
        return delay < cfg_.max_backoff_ms ? delay : cfg_.max_backoff_ms;
    }

    void record_write_locked(uint64_t bytes, bool is_base, bool in_hard, uint64_t now_s) noexcept {
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        auto& b = buckets_[cur_hr % 24ULL];
        if (b.hour != cur_hr) {
            b.hour = cur_hr;
            b.bytes = 0;
            b.hard_base_bytes = 0;
        }
        b.bytes = (bytes > UINT64_MAX - b.bytes) ? UINT64_MAX : (b.bytes + bytes);
        if (is_base && in_hard) {
            b.hard_base_bytes = (bytes > UINT64_MAX - b.hard_base_bytes) ? UINT64_MAX : (b.hard_base_bytes + bytes);
        }
    }

    mutable std::mutex mu_;
    Config cfg_;
    std::array<HourBucket, 24> buckets_{};
    std::string force_ram_only_path_ = "/run/nvme-tbw-watchdog/force_ram_only";
    uint64_t reserved_bytes_ = 0;
    uint64_t reserved_hard_base_bytes_ = 0;
    uint64_t denied_count_ = 0;
    uint32_t consecutive_denials_ = 0;
};

inline TbwWriteGovernor& global_tbw_governor() {
    static TbwWriteGovernor gov;
    return gov;
}

}  // namespace strata::agx
