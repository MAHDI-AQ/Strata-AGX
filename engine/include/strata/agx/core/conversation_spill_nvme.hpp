// include/strata/agx/core/conversation_spill_nvme.hpp - Strata-AGX NVMe v2 STRSESS sidecar.
//
// Isolated from upstream engine/include/strata/core/conversation_spill.hpp so future upstream
// merges stay zero-conflict. Implements:
//   - STRSESS\x02 4 KiB-aligned multi-stage container header & Stage-0-first O_DIRECT streaming hydrate
//   - TbwWriteGovernor (150 GB/d soft, 200 GB/d hard, optional STRATA_NVME_DAILY_BUDGET_GIB; 0 ms stall)
//   - COMPAT01 namespace isolation (byte-for-byte identical to terminal/serve/nvme_reaper.py)
//   - FlatCacheRingTable bounded ring index & NvmeReaper (.shard.lock flock-safe orphan/quota cleanup)
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::agx::nvme {

inline constexpr char kStrSessV2Magic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x02'};
inline constexpr uint32_t kStrSessV2Version = 2u;
inline constexpr uint32_t kStrSessV2HeaderBytes = 4096u;
inline constexpr size_t kDirectAlignBytes = 4096u;
inline constexpr size_t kDefaultStreamSlabBytes = 32ULL << 20;  // 32 MiB O_DIRECT slab

// ============================================================================
// Self-contained SHA-256 (for COMPAT01 namespace key) & IEEE CRC32
// ============================================================================

namespace detail {

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = k + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };

    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64 <= len) {
        compress(p + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 9 <= 64) ? 1 : 2;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) tail[len_off + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    compress(tail);
    if (pad_blocks == 2) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return out;
}

inline std::string hex_encode(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
        out[i * 2 + 0] = kHex[(p[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[p[i] & 0xFu];
    }
    return out;
}

inline uint32_t crc32_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> tab = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t h = crc ^ 0xFFFFFFFFu;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) h = tab[(h ^ p[i]) & 0xFFu] ^ (h >> 8);
    return h ^ 0xFFFFFFFFu;
}

inline uint64_t steady_seconds_now() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

}  // namespace detail

// ============================================================================
// COMPAT01 Namespace Isolation (byte-for-byte identical to nvme_reaper.py)
// ============================================================================

/// SHA-256("strata-compat-v1\0" || LE64(model_fp) || LE64(compat_config_fp))[:16].
inline std::string compat01_key_hex16(uint64_t model_fp, uint64_t compat_config_fp) {
    uint8_t payload[17 + 8 + 8];
    static constexpr char kDomain[17] = "strata-compat-v1";  // includes trailing NUL
    std::memcpy(payload, kDomain, 17);
    for (int i = 0; i < 8; ++i) {
        payload[17 + i] = static_cast<uint8_t>((model_fp >> (i * 8)) & 0xFFu);
        payload[25 + i] = static_cast<uint8_t>((compat_config_fp >> (i * 8)) & 0xFFu);
    }
    const auto digest = detail::sha256_bytes(payload, sizeof(payload));
    return detail::hex_encode(digest.data(), 8);
}

inline std::filesystem::path compat01_namespace_dir(const std::filesystem::path& root,
                                                    uint64_t model_fp,
                                                    uint64_t compat_config_fp) {
    return root / ("compat01-" + compat01_key_hex16(model_fp, compat_config_fp));
}

// ============================================================================
// FlatCacheRingTable & Non-Stalling TbwWriteGovernor (150 GB/d soft, 200 GB/d hard)
// ============================================================================

enum class NvmeWriteReason : uint8_t {
    IdleShadow = 0,
    Base = 1,
    Eviction = 2,
    Shutdown = 3,
};

struct FlatCacheRingEntry {
    uint64_t key_hash = 0;
    uint64_t bytes = 0;
    uint64_t tokens = 0;
    uint64_t last_access_s = 0;
    uint32_t hits = 0;
    bool pinned = false;
    bool valid = false;
};

class FlatCacheRingTable {
public:
    explicit FlatCacheRingTable(size_t capacity = 256) : entries_(std::max<size_t>(1, capacity)) {}

    size_t capacity() const noexcept { return entries_.size(); }
    size_t live_count() const noexcept { return live_count_; }

    void touch_or_insert(uint64_t key_hash, uint64_t bytes, uint64_t tokens, bool pinned, uint64_t now_s = 0) {
        if (now_s == 0) now_s = detail::steady_seconds_now();
        for (auto& e : entries_) {
            if (e.valid && e.key_hash == key_hash) {
                e.bytes = bytes;
                e.tokens = tokens;
                e.last_access_s = now_s;
                e.pinned = e.pinned || pinned;
                ++e.hits;
                return;
            }
        }
        size_t victim = cursor_;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const size_t idx = (cursor_ + i) % entries_.size();
            if (!entries_[idx].valid) {
                victim = idx;
                break;
            }
            if (!entries_[idx].pinned && entries_[idx].last_access_s < entries_[victim].last_access_s) {
                victim = idx;
            }
        }
        if (!entries_[victim].valid) ++live_count_;
        entries_[victim] = FlatCacheRingEntry{key_hash, bytes, tokens, now_s, 1u, pinned, true};
        cursor_ = (victim + 1) % entries_.size();
    }

    const FlatCacheRingEntry* find(uint64_t key_hash) const noexcept {
        for (const auto& e : entries_) {
            if (e.valid && e.key_hash == key_hash) return &e;
        }
        return nullptr;
    }

    bool erase(uint64_t key_hash) noexcept {
        for (auto& e : entries_) {
            if (e.valid && e.key_hash == key_hash) {
                e.valid = false;
                if (live_count_ > 0) --live_count_;
                return true;
            }
        }
        return false;
    }

private:
    std::vector<FlatCacheRingEntry> entries_;
    size_t cursor_ = 0;
    size_t live_count_ = 0;
};

class TbwWriteGovernor {
public:
    enum class Regime : uint8_t { Green = 0, Soft = 1, Hard = 2 };

    struct Config {
        uint64_t soft_bytes_per_day = 150ULL * 1000ULL * 1000ULL * 1000ULL;
        uint64_t hard_bytes_per_day = 200ULL * 1000ULL * 1000ULL * 1000ULL;
        uint64_t hard_base_trickle_per_day = 16ULL * 1000ULL * 1000ULL * 1000ULL;
        uint64_t daily_budget_bytes = 0ULL;
        uint64_t base_min_tokens = 4096;
        uint64_t hard_base_min_tokens = 8192;
        uint64_t leaf_min_tokens_green = 12288;
        uint64_t leaf_min_tokens_soft = 32768;
        uint16_t leaf_min_hits_green = 2;
        uint16_t leaf_min_hits_soft = 3;

        static Config from_env() noexcept {
            Config c{};
            if (const char* sv = std::getenv("STRATA_TBW_SOFT_GB_DAY"); sv != nullptr && sv[0] != '\0') {
                const long long gb = std::atoll(sv);
                if (gb > 0) c.soft_bytes_per_day = static_cast<uint64_t>(gb) * 1000ULL * 1000ULL * 1000ULL;
            }
            if (const char* hv = std::getenv("STRATA_TBW_HARD_GB_DAY"); hv != nullptr && hv[0] != '\0') {
                const long long gb = std::atoll(hv);
                if (gb > 0) c.hard_bytes_per_day = static_cast<uint64_t>(gb) * 1000ULL * 1000ULL * 1000ULL;
            }
            if (const char* db = std::getenv("STRATA_NVME_DAILY_BUDGET_GIB"); db != nullptr && db[0] != '\0') {
                const long long gib = std::atoll(db);
                if (gib > 0) {
                    c.daily_budget_bytes = static_cast<uint64_t>(gib) << 30;
                    c.hard_bytes_per_day = c.daily_budget_bytes;
                    c.soft_bytes_per_day = (c.daily_budget_bytes * 85ULL) / 100ULL;
                }
            }
            if (c.hard_bytes_per_day < c.soft_bytes_per_day) c.hard_bytes_per_day = c.soft_bytes_per_day;
            return c;
        }
    };

    TbwWriteGovernor() : cfg_(Config{}) {}
    explicit TbwWriteGovernor(const Config& cfg) : cfg_(cfg) {}

    static bool force_ram_only_active() noexcept {
        const char* v = std::getenv("STRATA_NVME_FORCE_RAM_ONLY");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }

    const Config& config() const noexcept { return cfg_; }
    uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    uint64_t paused_count() const noexcept { return paused_count_; }

    uint64_t rolling_24h_bytes(uint64_t now_s = 0) const noexcept {
        if (now_s == 0) now_s = detail::steady_seconds_now();
        const uint64_t cutoff = (now_s > 86400ULL) ? (now_s - 86400ULL) : 0ULL;
        uint64_t sum = 0;
        for (const auto& b : buckets_) {
            if (b.hour_bucket * 3600ULL >= cutoff) sum += b.bytes;
        }
        return sum;
    }

    Regime regime(uint64_t now_s = 0) const noexcept {
        const uint64_t used = rolling_24h_bytes(now_s) + reserved_bytes_;
        if (used >= cfg_.hard_bytes_per_day) return Regime::Hard;
        if (used >= cfg_.soft_bytes_per_day) return Regime::Soft;
        return Regime::Green;
    }

    bool allow_write(bool is_base, uint64_t tokens, uint16_t hits, uint64_t est_bytes, uint64_t now_s = 0) const noexcept {
        if (force_ram_only_active()) return false;
        if (now_s == 0) now_s = detail::steady_seconds_now();
        const Regime r = regime(now_s);
        if (r == Regime::Hard) {
            if (!is_base || tokens < cfg_.hard_base_min_tokens) return false;
            return (hard_base_bytes_ + est_bytes) <= cfg_.hard_base_trickle_per_day;
        }
        if (r == Regime::Soft) {
            if (is_base) return tokens >= cfg_.base_min_tokens;
            return tokens >= cfg_.leaf_min_tokens_soft && hits >= cfg_.leaf_min_hits_soft;
        }
        if (is_base) return tokens >= cfg_.base_min_tokens;
        return tokens >= cfg_.leaf_min_tokens_green && hits >= cfg_.leaf_min_hits_green;
    }

    bool try_reserve(NvmeWriteReason reason,
                     uint64_t est_bytes,
                     uint64_t tokens,
                     uint16_t hits,
                     bool delta_v2_on,
                     bool speculative_base,
                     uint64_t now_s = 0) noexcept {
        if (now_s == 0) now_s = detail::steady_seconds_now();
        const bool force_ram = force_ram_only_active();
        if (reason == NvmeWriteReason::Shutdown) {
            const char* resp = std::getenv("STRATA_NVME_SHUTDOWN_RESPECT_FORCE_RAM_ONLY");
            if (force_ram && resp != nullptr && resp[0] == '1' && resp[1] == '\0') {
                ++paused_count_;
                return false;
            }
            reserved_bytes_ += est_bytes;
            return true;
        }
        if (force_ram) {
            ++paused_count_;
            return false;
        }
        const bool is_base = (reason == NvmeWriteReason::Base);
        const bool evicting = (reason == NvmeWriteReason::Eviction);
        if (cfg_.daily_budget_bytes > 0) {
            if (evicting) {
                reserved_bytes_ += est_bytes;
                return true;
            }
            const uint64_t used_plus_res = rolling_24h_bytes(now_s) + reserved_bytes_;
            if (used_plus_res > cfg_.daily_budget_bytes || est_bytes > (cfg_.daily_budget_bytes - used_plus_res)) {
                ++paused_count_;
                return false;
            }
            if (reason == NvmeWriteReason::IdleShadow && used_plus_res >= cfg_.soft_bytes_per_day) {
                ++paused_count_;
                return false;
            }
        }
        const Regime r = regime(now_s);
        if (r == Regime::Hard) {
            if (!is_base || !allow_write(true, tokens, hits, est_bytes, now_s)) {
                ++paused_count_;
                return false;
            }
        } else if (r == Regime::Soft) {
            if (!is_base && !evicting) {
                ++paused_count_;
                return false;
            }
            if ((delta_v2_on || speculative_base) && !allow_write(is_base, tokens, hits, est_bytes, now_s)) {
                ++paused_count_;
                return false;
            }
        } else if ((delta_v2_on || (is_base && speculative_base)) && !evicting) {
            if (!allow_write(is_base, tokens, hits, est_bytes, now_s)) {
                ++paused_count_;
                return false;
            }
        }
        reserved_bytes_ += est_bytes;
        return true;
    }

    void commit_bytes(uint64_t reserved_est, uint64_t actual_bytes, bool is_base = false, uint64_t now_s = 0) noexcept {
        if (now_s == 0) now_s = detail::steady_seconds_now();
        const bool was_hard = (regime(now_s) == Regime::Hard);
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
        const uint64_t hour = now_s / 3600ULL;
        Bucket& b = buckets_[hour % buckets_.size()];
        if (b.hour_bucket != hour) {
            b.hour_bucket = hour;
            b.bytes = 0;
        }
        b.bytes += actual_bytes;
        if (is_base && was_hard) hard_base_bytes_ += actual_bytes;
    }

    void release_reservation(uint64_t reserved_est) noexcept {
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
    }

private:
    struct Bucket {
        uint64_t hour_bucket = 0;
        uint64_t bytes = 0;
    };
    Config cfg_{};
    std::array<Bucket, 24> buckets_{};
    uint64_t reserved_bytes_ = 0;
    uint64_t hard_base_bytes_ = 0;
    uint64_t paused_count_ = 0;
};

// ============================================================================
// O_DIRECT Double-Buffered Slab Ring & Streaming STRSESS\x02 Reader
// ============================================================================

struct StreamHydrateHostPinHooks {
    void* (*alloc_pinned)(size_t bytes) = nullptr;
    void (*free_pinned)(void* ptr) = nullptr;
};

inline StreamHydrateHostPinHooks& stream_hydrate_host_pin_hooks() noexcept {
    static StreamHydrateHostPinHooks hooks{};
    return hooks;
}

class StreamDirectSlabRing {
public:
    StreamDirectSlabRing() = default;
    ~StreamDirectSlabRing() { reset(); }
    StreamDirectSlabRing(const StreamDirectSlabRing&) = delete;
    StreamDirectSlabRing& operator=(const StreamDirectSlabRing&) = delete;

    bool init(size_t slab_bytes, size_t n_slabs = 2) {
        reset();
        const size_t aligned = ((std::max<size_t>(kDirectAlignBytes, slab_bytes) + kDirectAlignBytes - 1) /
                                kDirectAlignBytes) * kDirectAlignBytes;
        slab_bytes_ = aligned;
        slabs_.reserve(n_slabs);
        auto& hooks = stream_hydrate_host_pin_hooks();
        for (size_t i = 0; i < n_slabs; ++i) {
            void* p = nullptr;
            bool pinned = false;
            if (hooks.alloc_pinned != nullptr) {
                p = hooks.alloc_pinned(aligned);
                if (p != nullptr) pinned = true;
            }
            if (p == nullptr) {
#if defined(_WIN32)
                p = _aligned_malloc(aligned, kDirectAlignBytes);
#else
                if (::posix_memalign(&p, kDirectAlignBytes, aligned) != 0) p = nullptr;
#endif
            }
            if (p == nullptr) {
                reset();
                return false;
            }
            slabs_.push_back(Slab{static_cast<uint8_t*>(p), pinned});
        }
        return true;
    }

    void reset() noexcept {
        auto& hooks = stream_hydrate_host_pin_hooks();
        for (auto& s : slabs_) {
            if (!s.ptr) continue;
            if (s.pinned && hooks.free_pinned != nullptr) {
                hooks.free_pinned(s.ptr);
            } else {
#if defined(_WIN32)
                _aligned_free(s.ptr);
#else
                std::free(s.ptr);
#endif
            }
        }
        slabs_.clear();
        slab_bytes_ = 0;
    }

    size_t slab_bytes() const noexcept { return slab_bytes_; }
    size_t count() const noexcept { return slabs_.size(); }
    uint8_t* slab(size_t idx) noexcept { return idx < slabs_.size() ? slabs_[idx].ptr : nullptr; }

private:
    struct Slab {
        uint8_t* ptr = nullptr;
        bool pinned = false;
    };
    std::vector<Slab> slabs_;
    size_t slab_bytes_ = 0;
};

struct StrSessV2Header {
    uint32_t version = 0;
    uint32_t header_bytes = 0;
    uint64_t model_fp = 0;
    uint64_t config_fp = 0;
    uint64_t payload_bytes = 0;
    uint32_t n_stages = 0;
    uint32_t header_crc32 = 0;
};

inline bool parse_strsess_v2_header(const void* buf, size_t len, StrSessV2Header& out, std::string& err) noexcept {
    if (buf == nullptr || len < 48) {
        err = "strsess v2: header buffer too small";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(buf);
    if (std::memcmp(p, kStrSessV2Magic, 8) != 0) {
        err = "strsess v2: bad magic";
        return false;
    }
    std::memcpy(&out.version, p + 8, 4);
    std::memcpy(&out.header_bytes, p + 12, 4);
    std::memcpy(&out.model_fp, p + 16, 8);
    std::memcpy(&out.config_fp, p + 24, 8);
    std::memcpy(&out.payload_bytes, p + 32, 8);
    std::memcpy(&out.n_stages, p + 40, 4);
    std::memcpy(&out.header_crc32, p + 44, 4);
    if (out.version != kStrSessV2Version || out.header_bytes != kStrSessV2HeaderBytes) {
        err = "strsess v2: unsupported version or header size";
        return false;
    }
    if (out.header_crc32 != 0) {
        const uint32_t calc = detail::crc32_update(0u, p, 44);
        if (calc != out.header_crc32) {
            err = "strsess v2: header CRC mismatch";
            return false;
        }
    }
    return true;
}

inline void encode_strsess_v2_header(uint8_t out_4k[kStrSessV2HeaderBytes],
                                     uint64_t model_fp,
                                     uint64_t config_fp,
                                     uint64_t payload_bytes,
                                     uint32_t n_stages) noexcept {
    std::memset(out_4k, 0, kStrSessV2HeaderBytes);
    std::memcpy(out_4k + 0, kStrSessV2Magic, 8);
    std::memcpy(out_4k + 8, &kStrSessV2Version, 4);
    std::memcpy(out_4k + 12, &kStrSessV2HeaderBytes, 4);
    std::memcpy(out_4k + 16, &model_fp, 8);
    std::memcpy(out_4k + 24, &config_fp, 8);
    std::memcpy(out_4k + 32, &payload_bytes, 8);
    std::memcpy(out_4k + 40, &n_stages, 4);
    const uint32_t crc = detail::crc32_update(0u, out_4k, 44);
    std::memcpy(out_4k + 44, &crc, 4);
}

/// Bounded streaming O_DIRECT reader for STRSESS\x02 payloads (<= slab_bytes host RAM peak).
inline bool stream_read_v2_payload(const std::filesystem::path& path,
                                   StreamDirectSlabRing& ring,
                                   StrSessV2Header& out_hdr,
                                   const std::function<bool(uint64_t payload_off, const uint8_t* data, size_t n)>& on_chunk,
                                   std::string& err) {
    if (ring.count() == 0 || ring.slab_bytes() < kStrSessV2HeaderBytes) {
        if (!ring.init(kDefaultStreamSlabBytes, 2)) {
            err = "strsess v2: slab ring init failed";
            return false;
        }
    }
#if !defined(_WIN32)
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    bool direct = (fd >= 0);
    if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "strsess v2: open failed";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kStrSessV2HeaderBytes)) {
        ::close(fd);
        err = "strsess v2: file too small";
        return false;
    }
    uint8_t* const hdr_slab = ring.slab(0);
    const ssize_t hr = ::pread(fd, hdr_slab, kStrSessV2HeaderBytes, 0);
    if (hr != static_cast<ssize_t>(kStrSessV2HeaderBytes) || !parse_strsess_v2_header(hdr_slab, kStrSessV2HeaderBytes, out_hdr, err)) {
        ::close(fd);
        return false;
    }
    uint64_t off = 0;
    size_t slab_idx = 0;
    const size_t chunk_cap = ring.slab_bytes();
    while (off < out_hdr.payload_bytes) {
        const uint64_t rem = out_hdr.payload_bytes - off;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, chunk_cap));
        const size_t read_sz = direct
            ? ((want + kDirectAlignBytes - 1) / kDirectAlignBytes) * kDirectAlignBytes
            : want;
        uint8_t* const buf = ring.slab(slab_idx % ring.count());
        const ssize_t got = ::pread(fd, buf, read_sz, static_cast<off_t>(kStrSessV2HeaderBytes + off));
        if (got < static_cast<ssize_t>(want)) {
            ::close(fd);
            err = "strsess v2: short payload read";
            return false;
        }
        if (!on_chunk(off, buf, want)) {
            ::close(fd);
            return false;
        }
        off += want;
        ++slab_idx;
    }
    ::close(fd);
    return true;
#else
    FILE* fp = std::fopen(path.string().c_str(), "rb");
    if (!fp) {
        err = "strsess v2: fopen failed";
        return false;
    }
    uint8_t* const hdr_slab = ring.slab(0);
    if (std::fread(hdr_slab, 1, kStrSessV2HeaderBytes, fp) != kStrSessV2HeaderBytes ||
        !parse_strsess_v2_header(hdr_slab, kStrSessV2HeaderBytes, out_hdr, err)) {
        std::fclose(fp);
        return false;
    }
    uint64_t off = 0;
    size_t slab_idx = 0;
    while (off < out_hdr.payload_bytes) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(out_hdr.payload_bytes - off, ring.slab_bytes()));
        uint8_t* const buf = ring.slab(slab_idx % ring.count());
        if (std::fread(buf, 1, want, fp) != want) {
            std::fclose(fp);
            err = "strsess v2: short payload read";
            return false;
        }
        if (!on_chunk(off, buf, want)) {
            std::fclose(fp);
            return false;
        }
        off += want;
        ++slab_idx;
    }
    std::fclose(fp);
    return true;
#endif
}

// ============================================================================
// NvmeReaper: flock-guarded orphan .tmp & quota-capped LRU cleanup
// ============================================================================

struct ReapResult {
    size_t orphans_removed = 0;
    size_t lru_removed = 0;
    uint64_t bytes_reclaimed = 0;
};

inline ReapResult reap_nvme_namespace(const std::filesystem::path& ns_dir, uint64_t max_bytes) {
    ReapResult res{};
    std::error_code ec;
    if (!std::filesystem::exists(ns_dir, ec)) return res;

#if !defined(_WIN32)
    const std::filesystem::path lock_path = ns_dir / ".shard.lock";
    const int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lfd >= 0) (void) ::flock(lfd, LOCK_EX);
#endif
    struct FileRec {
        std::filesystem::path path;
        uint64_t size = 0;
        std::filesystem::file_time_type mtime{};
    };
    std::vector<FileRec> files;
    uint64_t total_bytes = 0;
    for (const auto& entry : std::filesystem::directory_iterator(ns_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name == ".shard.lock") continue;
        const uint64_t sz = entry.file_size(ec);
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
            if (std::filesystem::remove(entry.path(), ec)) {
                ++res.orphans_removed;
                res.bytes_reclaimed += sz;
            }
            continue;
        }
        total_bytes += sz;
        files.push_back(FileRec{entry.path(), sz, entry.last_write_time(ec)});
    }
    if (max_bytes > 0 && total_bytes > max_bytes) {
        std::sort(files.begin(), files.end(), [](const FileRec& a, const FileRec& b) {
            return a.mtime < b.mtime;
        });
        for (const auto& f : files) {
            if (total_bytes <= max_bytes) break;
            if (std::filesystem::remove(f.path, ec)) {
                total_bytes = (total_bytes >= f.size) ? (total_bytes - f.size) : 0;
                ++res.lru_removed;
                res.bytes_reclaimed += f.size;
            }
        }
    }
#if !defined(_WIN32)
    if (lfd >= 0) {
        (void) ::flock(lfd, LOCK_UN);
        ::close(lfd);
    }
#endif
    return res;
}

}  // namespace strata::agx::nvme
