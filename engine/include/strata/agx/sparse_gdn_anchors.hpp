#pragma once
// include/strata/agx/sparse_gdn_anchors.hpp
// Zero-ULP SuffixReplay Global Sparse GDN Recurrent-State Anchor Table (K_anchor = 4096).
//
// Decouples non-reversible recurrent states (z.gdn + z.ple + ple_prev[2] + z.tails + z.dead +
// z.block_pos) from positionally linear QSA KV, keyed by SHA-256 over:
//   token_ids[0..L_anchor) || image_keys[0..L_anchor) || geom[18] || cvec || cvec_digest ||
//   loop_key || lora_key || n_stages || stage_layout_hash
//
// Hard invariants (strict KL = 0.0, opt-in STRATA_SPARSE_GDN_ANCHORS=1, default 0):
//   1. Natural chunk-boundary snapping ONLY (K_anchor = 4096, multiple of idx_block=4 & chunk=2048;
//      NEVER splits a chunk mid-way).
//   2. Lossless Fp32ExpSplitLz4 (mode=2) ONLY (16T parallel via NvmeLz4WorkerPool; FP8/BF16 banned).
//   3. All 5 recurrent states saved & restored bit-exact (z.gdn, z.ple + ple_prev[2], z.tails,
//      z.dead, z.block_pos) plus per-layer qsa_indexer_tc_snapshot_tag_agx verification.
//   4. Host RAM safety cap (STRATA_GDN_ANCHOR_MAX_MIB) + host RAM floor auto-eviction
//      (STRATA_GDN_ANCHOR_HOST_RAM_FLOOR_MIB) with LRU reclamation and glibc malloc_trim.
//   5. Atomic stages_done == P multi-stage PP publication latch (readers never see partial anchors).
//   6. Export anchor prefix keys into /health 256 B Bloom cache_digest (and evict on reclamation).

#include "strata/agx/gdn_compress.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/nvme_lz4_stream.hpp"
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::agx {

inline constexpr int64_t kSparseGdnAnchorDefaultStride = 4096;
inline constexpr int64_t kSparseGdnAnchorChunkAlign    = 2048;
inline constexpr uint32_t kSparseGdnAnchorMagic        = 0x414E4447u;  // "GDNA"
inline constexpr uint8_t  kSparseGdnAnchorCodecVer     = 1u;
inline constexpr uint8_t  kSparseGdnAnchorLosslessMode =
    static_cast<uint8_t>(strata::core::GdnCompressMode::Fp32ExpSplitLz4);  // mode == 2 ONLY
inline constexpr uint32_t kSparseGdnAnchorMaxStripes   = 64u;
inline constexpr size_t   kSparseGdnAnchorMinStripeBytes = size_t(256) << 10;  // 256 KiB per stripe

namespace anchor_detail {

// Self-contained FIPS 180-4 streaming SHA-256 (zero external deps, zero heap allocations).
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_bits_ = 0ULL;
        buf_len_ = 0u;
    }

    void update(const void* data, size_t len) noexcept {
        if (data == nullptr || len == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        if (buf_len_ > 0u) {
            const size_t need = 64u - buf_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (len >= 64u) {
            compress(p);
            p += 64u;
            len -= 64u;
        }
        if (len > 0u) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_u8(uint8_t v) noexcept { update(&v, 1u); }

    void update_u32_le(uint32_t v) noexcept {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        update(b, sizeof(b));
    }

    void update_i32_le(int32_t v) noexcept { update_u32_le(static_cast<uint32_t>(v)); }

    void update_u64_le(uint64_t v) noexcept {
        uint8_t b[8] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
            static_cast<uint8_t>((v >> 32) & 0xFFu),
            static_cast<uint8_t>((v >> 40) & 0xFFu),
            static_cast<uint8_t>((v >> 48) & 0xFFu),
            static_cast<uint8_t>((v >> 56) & 0xFFu),
        };
        update(b, sizeof(b));
    }

    void update_i64_le(int64_t v) noexcept { update_u64_le(static_cast<uint64_t>(v)); }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t bits = total_bits_;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0u;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4u + 1u] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4u + 2u] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[i * 4u + 3u] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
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
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8) |
                   static_cast<uint32_t>(block[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bits_ = 0ULL;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
};

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }
inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

inline bool read_u8(const uint8_t* p, size_t n, size_t& off, uint8_t& v) noexcept {
    if (off + 1u > n) return false;
    v = p[off++];
    return true;
}
inline bool read_u32(const uint8_t* p, size_t n, size_t& off, uint32_t& v) noexcept {
    if (off + 4u > n) return false;
    v = static_cast<uint32_t>(p[off]) |
        (static_cast<uint32_t>(p[off + 1u]) << 8) |
        (static_cast<uint32_t>(p[off + 2u]) << 16) |
        (static_cast<uint32_t>(p[off + 3u]) << 24);
    off += 4u;
    return true;
}
inline bool read_u64(const uint8_t* p, size_t n, size_t& off, uint64_t& v) noexcept {
    if (off + 8u > n) return false;
    v = 0ULL;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[off + static_cast<size_t>(i)]) << (i * 8);
    off += 8u;
    return true;
}

inline int64_t gcd_i64(int64_t a, int64_t b) noexcept {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        const int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

inline int64_t lcm_i64(int64_t a, int64_t b) noexcept {
    if (a <= 0) a = 1;
    if (b <= 0) b = 1;
    return (a / gcd_i64(a, b)) * b;
}

inline std::optional<uint64_t> probe_meminfo_kib(const char* prefix) noexcept {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return std::nullopt;
    std::string line;
    const size_t plen = std::strlen(prefix);
    while (std::getline(f, line)) {
        if (line.size() > plen && std::memcmp(line.data(), prefix, plen) == 0) {
            const char* p = line.c_str() + plen;
            while (*p == ' ' || *p == '\t') ++p;
            char* endp = nullptr;
            const unsigned long long kib = std::strtoull(p, &endp, 10);
            if (endp != p) return static_cast<uint64_t>(kib) * 1024ULL;
            return std::nullopt;
        }
    }
    return std::nullopt;
#else
    (void) prefix;
    return std::nullopt;
#endif
}

inline std::optional<uint64_t> probe_total_host_ram_bytes() noexcept {
#if defined(__linux__)
    return probe_meminfo_kib("MemTotal:");
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) != 0) return static_cast<uint64_t>(st.ullTotalPhys);
    return std::nullopt;
#else
    return std::nullopt;
#endif
}

inline std::optional<uint64_t> probe_available_host_ram_bytes() noexcept {
#if defined(__linux__)
    return probe_meminfo_kib("MemAvailable:");
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) != 0) return static_cast<uint64_t>(st.ullAvailPhys);
    return std::nullopt;
#else
    return std::nullopt;
#endif
}

}  // namespace anchor_detail

// =================================================================================================
// 1. Chunk-Boundary Snapping Helpers (K_anchor = 4096, NEVER split a chunk mid-way)
// =================================================================================================

inline int64_t sparse_gdn_anchor_align_stride(int64_t stride,
                                              int64_t idx_block = 4,
                                              int64_t chunk_align = kSparseGdnAnchorChunkAlign) noexcept {
    const int64_t base_align = anchor_detail::lcm_i64(
        idx_block > 0 ? idx_block : 4,
        chunk_align > 0 ? chunk_align : kSparseGdnAnchorChunkAlign);
    if (stride <= 0) stride = kSparseGdnAnchorDefaultStride;
    if (stride < base_align) return base_align;
    return ((stride + base_align - 1) / base_align) * base_align;
}

inline bool sparse_gdn_anchor_is_boundary(int64_t done,
                                          int64_t stride = kSparseGdnAnchorDefaultStride,
                                          int64_t idx_block = 4,
                                          int64_t chunk_align = kSparseGdnAnchorChunkAlign) noexcept {
    if (done <= 0) return false;
    const int64_t s = sparse_gdn_anchor_align_stride(stride, idx_block, chunk_align);
    const int64_t ib = idx_block > 0 ? idx_block : 4;
    const int64_t ca = chunk_align > 0 ? chunk_align : kSparseGdnAnchorChunkAlign;
    return (done % s) == 0 && (done % ib) == 0 && (done % ca) == 0;
}

inline int64_t sparse_gdn_anchor_snap_down(int64_t max_tokens,
                                           int64_t stride = kSparseGdnAnchorDefaultStride,
                                           int64_t idx_block = 4,
                                           int64_t chunk_align = kSparseGdnAnchorChunkAlign) noexcept {
    if (max_tokens <= 0) return 0;
    const int64_t s = sparse_gdn_anchor_align_stride(stride, idx_block, chunk_align);
    return (max_tokens / s) * s;
}

inline bool sparse_gdn_anchor_has_boundary_in_range(int64_t pos0, int64_t n,
                                                    int64_t stride = kSparseGdnAnchorDefaultStride,
                                                    int64_t idx_block = 4,
                                                    int64_t chunk_align = kSparseGdnAnchorChunkAlign) noexcept {
    if (pos0 < 0 || n <= 0) return false;
    const int64_t s = sparse_gdn_anchor_align_stride(stride, idx_block, chunk_align);
    const int64_t first = ((pos0 / s) + 1) * s;
    return first <= (pos0 + n);
}

// =================================================================================================
// 2. Opt-In Environment Configuration (Default OFF, ZERO env.hpp edits)
// =================================================================================================

inline bool sparse_gdn_anchors_enabled_env() noexcept {
    const char* v = std::getenv("STRATA_SPARSE_GDN_ANCHORS");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline int64_t sparse_gdn_anchor_stride_env() noexcept {
    if (const char* v = std::getenv("STRATA_GDN_ANCHOR_STRIDE"); v != nullptr && *v != '\0') {
        const long long raw = std::atoll(v);
        if (raw > 0) return sparse_gdn_anchor_align_stride(static_cast<int64_t>(raw));
    }
    return kSparseGdnAnchorDefaultStride;
}

inline size_t sparse_gdn_anchor_max_bytes_env() noexcept {
    if (const char* v = std::getenv("STRATA_GDN_ANCHOR_MAX_MIB"); v != nullptr && *v != '\0') {
        const long long mib = std::atoll(v);
        if (mib <= 0) return 0u;
        constexpr uint64_t kMaxMib = static_cast<uint64_t>(SIZE_MAX >> 20);
        const uint64_t clamped = std::min<uint64_t>(static_cast<uint64_t>(mib), kMaxMib);
        return static_cast<size_t>(clamped) << 20;
    }
    // Conservative low-RAM default (1024 MiB) for <=96 GiB hosts (e.g., 80 GiB WSL2);
    // 8192 MiB for high-RAM multi-GPU servers (>96 GiB).
    const auto tot = anchor_detail::probe_total_host_ram_bytes();
    if (tot && *tot > (96ULL << 30)) return size_t(8192) << 20;
    return size_t(1024) << 20;
}

inline size_t sparse_gdn_anchor_host_ram_floor_bytes_env() noexcept {
    if (const char* v = std::getenv("STRATA_GDN_ANCHOR_HOST_RAM_FLOOR_MIB"); v != nullptr && *v != '\0') {
        const long long mib = std::atoll(v);
        if (mib <= 0) return 0u;
        constexpr uint64_t kMaxMib = static_cast<uint64_t>(SIZE_MAX >> 20);
        const uint64_t clamped = std::min<uint64_t>(static_cast<uint64_t>(mib), kMaxMib);
        return static_cast<size_t>(clamped) << 20;
    }
    const auto tot = anchor_detail::probe_total_host_ram_bytes();
    if (tot && *tot > (96ULL << 30)) return size_t(8192) << 20;
    return size_t(4096) << 20;
}

inline uint32_t sparse_gdn_anchor_lz4_threads_env() noexcept {
    if (const char* v = std::getenv("STRATA_GDN_ANCHOR_LZ4_THREADS"); v != nullptr && *v != '\0') {
        const long long t = std::atoll(v);
        if (t > 0) return static_cast<uint32_t>(std::min<long long>(t, 16));
    }
    return strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count();
}

struct SparseGdnAnchorConfig {
    int64_t stride_tokens = kSparseGdnAnchorDefaultStride;
    size_t max_bytes = size_t(1024) << 20;
    size_t host_ram_floor_bytes = size_t(4096) << 20;
    uint32_t lz4_threads = 0u;  // 0 = auto up to 16T
    uint64_t ram_probe_interval_ms = 50ULL;

    static SparseGdnAnchorConfig from_env() noexcept {
        SparseGdnAnchorConfig c{};
        c.stride_tokens = sparse_gdn_anchor_stride_env();
        c.max_bytes = sparse_gdn_anchor_max_bytes_env();
        c.host_ram_floor_bytes = sparse_gdn_anchor_host_ram_floor_bytes_env();
        c.lz4_threads = sparse_gdn_anchor_lz4_threads_env();
        return c;
    }
};

inline void sparse_gdn_anchors_log_banner_once_agx(const SparseGdnAnchorConfig& cfg) noexcept {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) return;
    std::fprintf(stderr,
                 "[strata-agx] sparse_gdn_anchors: active (stride=%lld, max_mib=%zu, "
                 "host_ram_floor_mib=%zu, codec=Fp32ExpSplitLz4_mode2, lz4_threads=%u)\n",
                 static_cast<long long>(cfg.stride_tokens),
                 cfg.max_bytes >> 20,
                 cfg.host_ram_floor_bytes >> 20,
                 cfg.lz4_threads == 0u ? strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count() : cfg.lz4_threads);
}

// =================================================================================================
// 3. Cryptographic SHA-256 Anchor Keying
// =================================================================================================

struct SparseGdnAnchorKey {
    std::array<uint8_t, 32> sha256{};

    bool operator==(const SparseGdnAnchorKey& o) const noexcept { return sha256 == o.sha256; }
    bool operator!=(const SparseGdnAnchorKey& o) const noexcept { return sha256 != o.sha256; }

    std::string to_hex() const {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (size_t i = 0; i < 32u; ++i) {
            out[i * 2u + 0u] = kHex[(sha256[i] >> 4) & 0x0Fu];
            out[i * 2u + 1u] = kHex[sha256[i] & 0x0Fu];
        }
        return out;
    }

    std::string bloom_key() const {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(24u);
        out.append("gdn_anc_");
        for (size_t i = 0; i < 8u; ++i) {
            out.push_back(kHex[(sha256[i] >> 4) & 0x0Fu]);
            out.push_back(kHex[sha256[i] & 0x0Fu]);
        }
        return out;
    }
};

struct SparseGdnAnchorKeyHash {
    size_t operator()(const SparseGdnAnchorKey& k) const noexcept {
        uint64_t v = 0ULL;
        std::memcpy(&v, k.sha256.data(), sizeof(v));
        return static_cast<size_t>(v);
    }
};

struct SparseGdnStageLayoutDesc {
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
    int64_t gdn_alloc = 0;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
    bool has_ple = false;
};

inline uint64_t compute_stage_layout_hash(const std::vector<SparseGdnStageLayoutDesc>& stages) noexcept {
    uint64_t h = UINT64_C(14695981039346656037) ^ static_cast<uint64_t>(stages.size());
    auto mix = [&](uint64_t v) noexcept { h ^= v; h *= UINT64_C(1099511628211); };
    for (const auto& s : stages) {
        mix(static_cast<uint64_t>(s.layer_lo));
        mix(static_cast<uint64_t>(s.layer_hi));
        mix(static_cast<uint64_t>(s.gdn_alloc));
        mix(static_cast<uint64_t>(s.qsa_ord0));
        mix(static_cast<uint64_t>(s.qsa_alloc));
        mix(s.has_ple ? 1ULL : 0ULL);
    }
    return h;
}

template <typename TokenT>
inline SparseGdnAnchorKey compute_sparse_gdn_anchor_key(
    const TokenT* token_ids,
    size_t n_tokens,
    const std::vector<strata::core::ConversationImageKey>& images,
    const std::array<int64_t, 18>& geom,
    bool cvec_enabled,
    uint64_t cvec_digest,
    uint64_t loop_key,
    uint64_t lora_key,
    uint32_t n_stages,
    uint64_t stage_layout_hash) noexcept {
    anchor_detail::Sha256 sha;
    static constexpr char kDomain[] = "STRATA_GDN_ANCHOR_V1";
    sha.update(kDomain, sizeof(kDomain));
    sha.update_u64_le(static_cast<uint64_t>(n_tokens));
    for (size_t i = 0; i < n_tokens; ++i) {
        sha.update_i32_le(static_cast<int32_t>(token_ids[i]));
    }
    uint64_t n_imgs = 0ULL;
    for (const auto& img : images) {
        if (img.start >= 0 && static_cast<uint64_t>(img.start) < n_tokens) ++n_imgs;
    }
    sha.update_u64_le(n_imgs);
    for (const auto& img : images) {
        if (img.start >= 0 && static_cast<uint64_t>(img.start) < n_tokens) {
            sha.update_i64_le(img.start);
            sha.update_u64_le(img.hash);
        }
    }
    for (int64_t gv : geom) sha.update_i64_le(gv);
    sha.update_u8(cvec_enabled ? 1u : 0u);
    sha.update_u64_le(cvec_enabled ? cvec_digest : 0ULL);
    sha.update_u64_le(loop_key);
    sha.update_u64_le(lora_key);
    sha.update_u32_le(n_stages);
    sha.update_u64_le(stage_layout_hash);
    SparseGdnAnchorKey k{};
    k.sha256 = sha.finalize();
    return k;
}

template <typename TokenT>
inline std::string sparse_gdn_anchor_token_bloom_key(const TokenT* token_ids, size_t n_tokens) {
    if (token_ids == nullptr || n_tokens == 0u) return {};
    if constexpr (std::is_same_v<TokenT, int32_t>) {
        return strata::core::SharedKvTier0Index::token_prefix_key_hex(token_ids, n_tokens);
    } else {
        // Same FNV-1a sampled hash as SharedKvTier0Index::token_prefix_key_hex without full copy.
        uint64_t h = UINT64_C(14695981039346656037) ^ static_cast<uint64_t>(n_tokens);
        auto mix = [&](uint64_t v) noexcept { h ^= v; h *= UINT64_C(1099511628211); };
        const size_t head = n_tokens < 64u ? n_tokens : 64u;
        for (size_t i = 0; i < head; ++i) mix(static_cast<uint32_t>(static_cast<int32_t>(token_ids[i])));
        const size_t tail_start = n_tokens > 64u ? (n_tokens - 64u) : head;
        if (tail_start > head) {
            const size_t span = tail_start - head;
            const size_t step = span > 64u ? (span / 64u) : 1u;
            for (size_t i = head, p = 0; i < tail_start && p < 64u; i += step, ++p) {
                mix(static_cast<uint32_t>(static_cast<int32_t>(token_ids[i])));
            }
        }
        for (size_t i = tail_start; i < n_tokens; ++i) {
            mix(static_cast<uint32_t>(static_cast<int32_t>(token_ids[i])));
        }
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "tok_%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }
}

// =================================================================================================
// 4. 16T Parallel Lossless Fp32ExpSplitLz4 (mode=2 ONLY) Multi-Stripe GDN Codec
// =================================================================================================

struct SparseGdnStripeDesc {
    uint64_t raw_offset = 0ULL;
    uint64_t raw_bytes = 0ULL;
    uint64_t stored_offset = 0ULL;
    uint64_t stored_bytes = 0ULL;
    uint8_t compressed = 0u;  // 1 = GDN1 Fp32ExpSplitLz4 mode=2, 0 = raw FP32
};

inline bool sparse_anchor_parse_gdn_header(const uint8_t* blob, size_t blob_bytes,
                                           size_t expected_raw_bytes,
                                           std::vector<SparseGdnStripeDesc>& stripes_out,
                                           std::string& error) {
    stripes_out.clear();
    if (blob == nullptr || blob_bytes < 18u) {
        error = "sparse_gdn_anchor: truncated GDNA header";
        return false;
    }
    size_t off = 0u;
    uint32_t magic = 0u, stripe_count = 0u;
    uint8_t ver = 0u, mode = 0u;
    uint64_t total_raw = 0ULL;
    if (!anchor_detail::read_u32(blob, blob_bytes, off, magic) || magic != kSparseGdnAnchorMagic) {
        error = "sparse_gdn_anchor: invalid GDNA magic";
        return false;
    }
    if (!anchor_detail::read_u8(blob, blob_bytes, off, ver) || ver != kSparseGdnAnchorCodecVer) {
        error = "sparse_gdn_anchor: unsupported GDNA codec version";
        return false;
    }
    if (!anchor_detail::read_u8(blob, blob_bytes, off, mode) || mode != kSparseGdnAnchorLosslessMode) {
        error = "sparse_gdn_anchor: non-lossless codec mode rejected (Fp32ExpSplitLz4 mode=2 required)";
        return false;
    }
    if (!anchor_detail::read_u32(blob, blob_bytes, off, stripe_count) ||
        stripe_count == 0u || stripe_count > kSparseGdnAnchorMaxStripes) {
        error = "sparse_gdn_anchor: invalid GDNA stripe count";
        return false;
    }
    if (!anchor_detail::read_u64(blob, blob_bytes, off, total_raw) ||
        total_raw != static_cast<uint64_t>(expected_raw_bytes) ||
        (total_raw % sizeof(float)) != 0ULL) {
        error = "sparse_gdn_anchor: GDNA raw byte count mismatch";
        return false;
    }
    const size_t entry_bytes = 33u;
    if (off + static_cast<size_t>(stripe_count) * entry_bytes > blob_bytes) {
        error = "sparse_gdn_anchor: truncated GDNA stripe directory";
        return false;
    }
    stripes_out.resize(stripe_count);
    uint64_t raw_cursor = 0ULL;
    for (uint32_t s = 0u; s < stripe_count; ++s) {
        auto& d = stripes_out[s];
        if (!anchor_detail::read_u64(blob, blob_bytes, off, d.raw_offset) ||
            !anchor_detail::read_u64(blob, blob_bytes, off, d.raw_bytes) ||
            !anchor_detail::read_u64(blob, blob_bytes, off, d.stored_offset) ||
            !anchor_detail::read_u64(blob, blob_bytes, off, d.stored_bytes) ||
            !anchor_detail::read_u8(blob, blob_bytes, off, d.compressed)) {
            error = "sparse_gdn_anchor: malformed GDNA stripe descriptor";
            return false;
        }
        if (d.raw_offset != raw_cursor || d.raw_bytes == 0ULL || (d.raw_bytes % sizeof(float)) != 0ULL ||
            d.raw_bytes > (total_raw - raw_cursor)) {
            error = "sparse_gdn_anchor: non-contiguous or out-of-range GDNA stripe range";
            return false;
        }
        if (d.stored_offset > blob_bytes || d.stored_bytes > (blob_bytes - d.stored_offset)) {
            error = "sparse_gdn_anchor: GDNA stripe payload out of bounds";
            return false;
        }
        if (d.compressed == 0u) {
            if (d.stored_bytes != d.raw_bytes) {
                error = "sparse_gdn_anchor: raw stripe byte length mismatch";
                return false;
            }
        } else if (d.compressed == 1u) {
            if (!strata::core::gdn_l2_validate_blob(
                    blob + d.stored_offset, static_cast<size_t>(d.stored_bytes), static_cast<size_t>(d.raw_bytes))) {
                error = "sparse_gdn_anchor: invalid GDN1 lossless mode=2 stripe header";
                return false;
            }
        } else {
            error = "sparse_gdn_anchor: unknown stripe compression flag";
            return false;
        }
        raw_cursor += d.raw_bytes;
    }
    if (raw_cursor != total_raw) {
        error = "sparse_gdn_anchor: GDNA stripes do not cover total_raw_bytes";
        return false;
    }
    return true;
}

/// Compress raw FP32 GDN buffer into multi-stripe lossless `Fp32ExpSplitLz4` (`mode=2`) container
/// across up to 16T via `NvmeLz4WorkerPool`. Returns true iff compressed container is strictly
/// smaller than `raw_bytes` (0% expansion auto-bypass otherwise, keeping exact raw FP32).
inline bool sparse_anchor_compress_gdn_lossless(const uint8_t* raw, size_t raw_bytes,
                                                uint32_t lz4_threads,
                                                std::vector<uint8_t>& out_blob,
                                                std::string& error) {
    out_blob.clear();
    if (raw == nullptr || raw_bytes < 4096u || (raw_bytes % sizeof(float)) != 0u) {
        error = "sparse_anchor_compress_gdn_lossless: invalid raw FP32 buffer";
        return false;
    }
    const uint32_t req_t = (lz4_threads == 0u)
        ? strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count()
        : std::min<uint32_t>(lz4_threads, 16u);
    uint32_t n_stripes = static_cast<uint32_t>(raw_bytes / kSparseGdnAnchorMinStripeBytes);
    if (n_stripes < 1u) n_stripes = 1u;
    if (n_stripes > req_t && req_t > 0u) n_stripes = req_t;
    if (n_stripes > kSparseGdnAnchorMaxStripes) n_stripes = kSparseGdnAnchorMaxStripes;

    const size_t total_floats = raw_bytes / sizeof(float);
    const size_t floats_per = (total_floats + n_stripes - 1u) / n_stripes;
    struct StripeWork {
        size_t raw_off = 0u;
        size_t raw_len = 0u;
        std::vector<uint8_t> comp;
        bool compressed = false;
    };
    std::vector<StripeWork> works;
    works.reserve(n_stripes);
    for (size_t f0 = 0u; f0 < total_floats; f0 += floats_per) {
        const size_t fn = std::min(floats_per, total_floats - f0);
        works.push_back({f0 * sizeof(float), fn * sizeof(float), {}, false});
    }
    const uint32_t actual_stripes = static_cast<uint32_t>(works.size());

    strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::instance().parallel_for(
        actual_stripes, req_t, [&](uint32_t s) {
            auto& w = works[s];
            std::string serr;
            if (strata::core::gdn_l2_compress_raw_bytes(raw + w.raw_off, w.raw_len, w.comp, serr) &&
                w.comp.size() < w.raw_len) {
                w.compressed = true;
            } else {
                w.comp.clear();
                w.compressed = false;
            }
        });

    const size_t header_bytes = 18u + static_cast<size_t>(actual_stripes) * 33u;
    size_t payload_bytes = 0u;
    for (const auto& w : works) {
        payload_bytes += w.compressed ? w.comp.size() : w.raw_len;
    }
    if (header_bytes + payload_bytes >= raw_bytes) {
        error = "sparse_anchor_compress_gdn_lossless: incompressible bypass";
        return false;
    }

    out_blob.reserve(header_bytes + payload_bytes);
    anchor_detail::append_u32(out_blob, kSparseGdnAnchorMagic);
    anchor_detail::append_u8(out_blob, kSparseGdnAnchorCodecVer);
    anchor_detail::append_u8(out_blob, kSparseGdnAnchorLosslessMode);
    anchor_detail::append_u32(out_blob, actual_stripes);
    anchor_detail::append_u64(out_blob, static_cast<uint64_t>(raw_bytes));

    uint64_t stored_off = static_cast<uint64_t>(header_bytes);
    for (const auto& w : works) {
        const uint64_t slen = static_cast<uint64_t>(w.compressed ? w.comp.size() : w.raw_len);
        anchor_detail::append_u64(out_blob, static_cast<uint64_t>(w.raw_off));
        anchor_detail::append_u64(out_blob, static_cast<uint64_t>(w.raw_len));
        anchor_detail::append_u64(out_blob, stored_off);
        anchor_detail::append_u64(out_blob, slen);
        anchor_detail::append_u8(out_blob, w.compressed ? 1u : 0u);
        stored_off += slen;
    }
    for (const auto& w : works) {
        if (w.compressed) {
            out_blob.insert(out_blob.end(), w.comp.begin(), w.comp.end());
        } else {
            out_blob.insert(out_blob.end(), raw + w.raw_off, raw + w.raw_off + w.raw_len);
        }
    }
    return true;
}

/// Decompress a multi-stripe lossless `Fp32ExpSplitLz4` (`mode=2`) GDNA blob (or single GDN1 blob)
/// in parallel across up to 16T via `NvmeLz4WorkerPool`. Strictly bit-exact (`memcmp == 0`).
inline bool sparse_anchor_decompress_gdn_lossless(const uint8_t* blob, size_t blob_bytes,
                                                  size_t expected_raw_bytes,
                                                  uint32_t lz4_threads,
                                                  std::vector<uint8_t>& out_raw,
                                                  std::string& error) {
    out_raw.clear();
    if (expected_raw_bytes == 0u) return true;
    if (blob == nullptr || blob_bytes < 18u) {
        error = "sparse_anchor_decompress_gdn_lossless: empty/truncated blob";
        return false;
    }
    // Support both multi-stripe GDNA and legacy single-stripe GDN1 lossless mode=2.
    uint32_t magic = 0u;
    size_t probe_off = 0u;
    (void) anchor_detail::read_u32(blob, blob_bytes, probe_off, magic);
    if (magic == strata::core::GdnCompressedBlob::kMagic) {
        return strata::core::gdn_l2_decompress_raw_bytes(blob, blob_bytes, expected_raw_bytes, out_raw, error);
    }

    std::vector<SparseGdnStripeDesc> stripes;
    if (!sparse_anchor_parse_gdn_header(blob, blob_bytes, expected_raw_bytes, stripes, error)) {
        return false;
    }

    out_raw.resize(expected_raw_bytes);
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    const uint32_t req_t = (lz4_threads == 0u)
        ? strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count()
        : std::min<uint32_t>(lz4_threads, 16u);

    strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::instance().parallel_for(
        static_cast<uint32_t>(stripes.size()), req_t, [&](uint32_t s) {
            if (failed.load(std::memory_order_acquire)) return;
            const auto& d = stripes[s];
            const uint8_t* src = blob + d.stored_offset;
            uint8_t* dst = out_raw.data() + d.raw_offset;
            if (d.compressed == 0u) {
                std::memcpy(dst, src, static_cast<size_t>(d.raw_bytes));
                return;
            }
            std::vector<uint8_t> tmp;
            std::string serr;
            if (!strata::core::gdn_l2_decompress_raw_bytes(
                    src, static_cast<size_t>(d.stored_bytes), static_cast<size_t>(d.raw_bytes), tmp, serr) ||
                tmp.size() != static_cast<size_t>(d.raw_bytes)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = serr.empty() ? "GDNA stripe decompress failed" : serr;
                }
                return;
            }
            std::memcpy(dst, tmp.data(), tmp.size());
        });

    if (failed.load(std::memory_order_acquire)) {
        out_raw.clear();
        error = first_err.empty() ? "sparse_anchor_decompress_gdn_lossless failed" : first_err;
        return false;
    }
    return true;
}

// =================================================================================================
// 5. All-5-States Anchor Payload & Global Table with Atomic stages_done == P Latch
// =================================================================================================

struct SparseGdnAnchorStagePayload {
    uint32_t stage_idx = 0u;
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
    int64_t gdn_alloc = 0;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
    bool has_ple = false;

    // ALL 5 recurrent states:
    //   (1) z.gdn (lossless Fp32ExpSplitLz4 mode=2 when gdn_compressed==true, else raw FP32)
    //   (2) z.ple + ple_prev[2]
    //   (3) z.tails
    //   (4) z.dead
    //   (5) z.block_pos
    size_t gdn_raw_bytes = 0u;
    bool gdn_compressed = false;
    std::vector<uint8_t> gdn_blob;
    std::vector<uint8_t> ple;
    std::array<int32_t, 2> ple_prev{-1, -1};
    std::vector<uint8_t> tails;
    std::vector<uint8_t> dead;
    std::vector<uint8_t> block_pos;

    // Per-owned-QSA-layer qsa_indexer_tc_snapshot_tag_agx recorded at capture, verified on restore.
    std::vector<int> qsa_zs_tags;

    size_t stored_bytes() const noexcept {
        return gdn_blob.size() + ple.size() + tails.size() + dead.size() + block_pos.size() +
               qsa_zs_tags.size() * sizeof(int) + sizeof(SparseGdnAnchorStagePayload);
    }

    size_t raw_state_bytes() const noexcept {
        return gdn_raw_bytes + ple.size() + tails.size() + dead.size() + block_pos.size();
    }
};

struct SparseGdnAnchorEntry {
    SparseGdnAnchorKey key{};
    int64_t anchor_tokens = 0;
    std::string bloom_key;
    std::string tok_bloom_key;
    std::vector<SparseGdnAnchorStagePayload> stages;
    size_t total_bytes = 0u;
    size_t total_raw_bytes = 0u;
    uint64_t created_seq = 0ULL;
    bool from_packed_prefill = false;

    /// Decompress all `P` stages' GDN states in ONE 16T parallel pass across all stripes.
    bool decompress_all_stages(uint32_t lz4_threads,
                               std::vector<std::vector<uint8_t>>& gdn_out,
                               std::string& error) const {
        const size_t P = stages.size();
        gdn_out.assign(P, {});
        struct FlatTask {
            size_t stage = 0u;
            const uint8_t* src = nullptr;
            size_t src_bytes = 0u;
            size_t raw_off = 0u;
            size_t raw_bytes = 0u;
            uint8_t compressed = 0u;
        };
        std::vector<FlatTask> tasks;
        for (size_t s = 0u; s < P; ++s) {
            const auto& st = stages[s];
            if (st.gdn_raw_bytes == 0u) continue;
            gdn_out[s].resize(st.gdn_raw_bytes);
            if (!st.gdn_compressed) {
                if (st.gdn_blob.size() != st.gdn_raw_bytes) {
                    error = "sparse_gdn_anchor: raw GDN payload byte mismatch";
                    gdn_out.clear();
                    return false;
                }
                tasks.push_back({s, st.gdn_blob.data(), st.gdn_blob.size(), 0u, st.gdn_raw_bytes, 0u});
                continue;
            }
            uint32_t magic = 0u;
            size_t probe = 0u;
            if (st.gdn_blob.size() >= 4u) (void) anchor_detail::read_u32(st.gdn_blob.data(), st.gdn_blob.size(), probe, magic);
            if (magic == strata::core::GdnCompressedBlob::kMagic) {
                tasks.push_back({s, st.gdn_blob.data(), st.gdn_blob.size(), 0u, st.gdn_raw_bytes, 1u});
                continue;
            }
            std::vector<SparseGdnStripeDesc> stripes;
            if (!sparse_anchor_parse_gdn_header(st.gdn_blob.data(), st.gdn_blob.size(), st.gdn_raw_bytes, stripes, error)) {
                gdn_out.clear();
                return false;
            }
            for (const auto& d : stripes) {
                tasks.push_back({
                    s,
                    st.gdn_blob.data() + d.stored_offset,
                    static_cast<size_t>(d.stored_bytes),
                    static_cast<size_t>(d.raw_offset),
                    static_cast<size_t>(d.raw_bytes),
                    d.compressed,
                });
            }
        }
        if (tasks.empty()) return true;

        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string first_err;
        const uint32_t req_t = (lz4_threads == 0u)
            ? strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count()
            : std::min<uint32_t>(lz4_threads, 16u);

        strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::instance().parallel_for(
            static_cast<uint32_t>(tasks.size()), req_t, [&](uint32_t ti) {
                if (failed.load(std::memory_order_acquire)) return;
                const auto& t = tasks[ti];
                uint8_t* dst = gdn_out[t.stage].data() + t.raw_off;
                if (t.compressed == 0u) {
                    std::memcpy(dst, t.src, t.raw_bytes);
                    return;
                }
                std::vector<uint8_t> tmp;
                std::string serr;
                if (!strata::core::gdn_l2_decompress_raw_bytes(t.src, t.src_bytes, t.raw_bytes, tmp, serr) ||
                    tmp.size() != t.raw_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = serr.empty() ? "parallel GDNA decompress failed" : serr;
                    }
                    return;
                }
                std::memcpy(dst, tmp.data(), tmp.size());
            });

        if (failed.load(std::memory_order_acquire)) {
            gdn_out.clear();
            error = first_err.empty() ? "sparse_gdn_anchor: decompress_all_stages failed" : first_err;
            return false;
        }
        return true;
    }
};

enum class SparseAnchorSubmitResult {
    Invalid = 0,
    AlreadyPresent,
    Staged,
    Published,
    RejectedBudget,
    RejectedRamFloor,
};

struct SparseGdnAnchorStats {
    size_t entries = 0u;
    size_t pending_groups = 0u;
    size_t used_bytes = 0u;
    size_t max_bytes = 0u;
    size_t host_ram_floor_bytes = 0u;
    uint64_t captures = 0ULL;
    uint64_t staged_commits = 0ULL;
    uint64_t packed_seg_captures = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t restore_hits = 0ULL;
    uint64_t evictions_lru = 0ULL;
    uint64_t evictions_ram_floor = 0ULL;
    uint64_t rejects_budget = 0ULL;
    uint64_t rejects_ram_floor = 0ULL;
    uint64_t rejects_kv_integrity = 0ULL;
    uint64_t rejects_zs_tag = 0ULL;
    uint64_t rejects_cow_fork = 0ULL;
    uint64_t bloom_exports = 0ULL;
};

class SparseGdnAnchorTable {
public:
    static constexpr size_t kMaxPendingGroups = 64u;

    using AvailRamFn = std::function<std::optional<uint64_t>()>;
    using BloomKeyFn = std::function<void(const std::string&)>;

    explicit SparseGdnAnchorTable(SparseGdnAnchorConfig cfg = SparseGdnAnchorConfig::from_env())
        : cfg_(cfg),
          avail_ram_fn_(anchor_detail::probe_available_host_ram_bytes) {}

    void reconfigure(const SparseGdnAnchorConfig& cfg) {
        std::vector<std::pair<std::string, std::string>> evicted_keys;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cfg_ = cfg;
            evict_to_max_bytes_locked(0u, evicted_keys);
        }
        notify_evictions(evicted_keys);
    }

    SparseGdnAnchorConfig config() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    void set_avail_ram_probe(AvailRamFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        avail_ram_fn_ = fn ? std::move(fn) : AvailRamFn(anchor_detail::probe_available_host_ram_bytes);
        last_ram_probe_ms_ = 0ULL;
    }

    void set_bloom_hooks(BloomKeyFn on_register, BloomKeyFn on_evict) {
        std::lock_guard<std::mutex> lk(mu_);
        bloom_register_fn_ = std::move(on_register);
        bloom_evict_fn_ = std::move(on_evict);
    }

    bool contains(const SparseGdnAnchorKey& key) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return committed_.find(key) != committed_.end();
    }

    /// O(1) lookup by SHA-256 key. Promotes hit to MRU. Returns immutable shared_ptr safe to use lock-free.
    std::shared_ptr<const SparseGdnAnchorEntry> lookup(const SparseGdnAnchorKey& key) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = committed_.find(key);
        if (it == committed_.end()) {
            misses_.fetch_add(1ULL, std::memory_order_relaxed);
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        hits_.fetch_add(1ULL, std::memory_order_relaxed);
        return it->second.entry;
    }

    /// Submit one stage (`stage_idx` in `0..expected_stages-1`) of a multi-stage anchor.
    /// Compresses `payload.gdn_blob` with lossless 16T `Fp32ExpSplitLz4` (`mode=2`) off-lock.
    /// Atomically publishes ONLY when `stages_done == expected_stages` (all `P` stages present).
    SparseAnchorSubmitResult submit_stage(
        const SparseGdnAnchorKey& key,
        int64_t anchor_tokens,
        uint32_t stage_idx,
        uint32_t expected_stages,
        const std::string& tok_bloom_key,
        SparseGdnAnchorStagePayload payload,
        bool from_packed_prefill = false) {
        if (expected_stages == 0u || stage_idx >= expected_stages || anchor_tokens <= 0) {
            return SparseAnchorSubmitResult::Invalid;
        }
        uint32_t lz4_threads = 0u;
        size_t max_bytes = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (committed_.find(key) != committed_.end()) {
                return SparseAnchorSubmitResult::AlreadyPresent;
            }
            lz4_threads = cfg_.lz4_threads;
            max_bytes = cfg_.max_bytes;
        }
        if (max_bytes == 0u) {
            rejects_budget_.fetch_add(1ULL, std::memory_order_relaxed);
            return SparseAnchorSubmitResult::RejectedBudget;
        }

        // Lossless Fp32ExpSplitLz4 (mode=2 ONLY) compression off-lock before touching table state.
        payload.stage_idx = stage_idx;
        if (!payload.gdn_compressed && payload.gdn_raw_bytes >= 4096u &&
            payload.gdn_blob.size() == payload.gdn_raw_bytes &&
            (payload.gdn_raw_bytes % sizeof(float)) == 0u) {
            std::vector<uint8_t> comp;
            std::string cerr;
            if (sparse_anchor_compress_gdn_lossless(
                    payload.gdn_blob.data(), payload.gdn_blob.size(), lz4_threads, comp, cerr)) {
                payload.gdn_blob = std::move(comp);
                payload.gdn_blob.shrink_to_fit();
                payload.gdn_compressed = true;
            }
        } else if (payload.gdn_compressed) {
            // Strict guard: verify any pre-compressed blob is strictly lossless mode=2.
            std::vector<SparseGdnStripeDesc> check_stripes;
            std::string verr;
            uint32_t magic = 0u;
            size_t poff = 0u;
            if (payload.gdn_blob.size() >= 4u) {
                (void) anchor_detail::read_u32(payload.gdn_blob.data(), payload.gdn_blob.size(), poff, magic);
            }
            const bool valid_lossless = (magic == strata::core::GdnCompressedBlob::kMagic)
                ? strata::core::gdn_l2_validate_blob(
                      payload.gdn_blob.data(), payload.gdn_blob.size(), payload.gdn_raw_bytes)
                : sparse_anchor_parse_gdn_header(
                      payload.gdn_blob.data(), payload.gdn_blob.size(), payload.gdn_raw_bytes, check_stripes, verr);
            if (!valid_lossless) {
                return SparseAnchorSubmitResult::Invalid;
            }
        }

        captures_.fetch_add(1ULL, std::memory_order_relaxed);
        if (from_packed_prefill) {
            packed_seg_captures_.fetch_add(1ULL, std::memory_order_relaxed);
        }

        // Fast-path for single-stage (P == 1): publish directly without staging map churn.
        if (expected_stages == 1u) {
            auto entry = std::make_shared<SparseGdnAnchorEntry>();
            entry->key = key;
            entry->anchor_tokens = anchor_tokens;
            entry->bloom_key = key.bloom_key();
            entry->tok_bloom_key = tok_bloom_key;
            entry->from_packed_prefill = from_packed_prefill;
            entry->stages.resize(1u);
            entry->stages[0] = std::move(payload);
            entry->total_bytes = entry->stages[0].stored_bytes();
            entry->total_raw_bytes = entry->stages[0].raw_state_bytes();
            return publish_entry(std::move(entry));
        }

        // Multi-stage PP2/PP4 atomic publication latch: stages_done == P.
        std::shared_ptr<SparseGdnAnchorEntry> ready_entry;
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            auto& grp = staging_[key];
            if (!grp || grp->expected_stages != expected_stages || grp->anchor_tokens != anchor_tokens ||
                grp->aborted.load(std::memory_order_acquire)) {
                grp = std::make_shared<PendingGroup>();
                grp->key = key;
                grp->anchor_tokens = anchor_tokens;
                grp->tok_bloom_key = tok_bloom_key;
                grp->expected_stages = expected_stages;
                grp->from_packed_prefill = from_packed_prefill;
                grp->stage_present.assign(expected_stages, 0u);
                grp->stages.resize(expected_stages);
                grp->created_seq = ++pending_seq_;
            }
            if (grp->stage_present[stage_idx] == 0u) {
                grp->stages[stage_idx] = std::move(payload);
                grp->stage_present[stage_idx] = 1u;
                const uint32_t done_now = grp->stages_done.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                if (done_now == grp->expected_stages && !grp->aborted.load(std::memory_order_acquire)) {
                    bool all_ok = true;
                    for (uint8_t p : grp->stage_present) {
                        if (p == 0u) { all_ok = false; break; }
                    }
                    if (all_ok) {
                        grp->published.store(true, std::memory_order_release);
                        ready_entry = std::make_shared<SparseGdnAnchorEntry>();
                        ready_entry->key = grp->key;
                        ready_entry->anchor_tokens = grp->anchor_tokens;
                        ready_entry->bloom_key = grp->key.bloom_key();
                        ready_entry->tok_bloom_key = grp->tok_bloom_key;
                        ready_entry->from_packed_prefill = grp->from_packed_prefill;
                        ready_entry->stages = std::move(grp->stages);
                        size_t tb = 0u, trb = 0u;
                        for (const auto& s : ready_entry->stages) {
                            tb += s.stored_bytes();
                            trb += s.raw_state_bytes();
                        }
                        ready_entry->total_bytes = tb;
                        ready_entry->total_raw_bytes = trb;
                    }
                    staging_.erase(key);
                }
            }
            // Bound incomplete staging groups so cancelled/failed prefills never leak host RAM.
            while (staging_.size() > kMaxPendingGroups) {
                auto oldest = staging_.begin();
                for (auto it = staging_.begin(); it != staging_.end(); ++it) {
                    if (it->second->created_seq < oldest->second->created_seq) oldest = it;
                }
                if (oldest != staging_.end()) {
                    oldest->second->aborted.store(true, std::memory_order_release);
                    staging_.erase(oldest);
                } else {
                    break;
                }
            }
        }

        if (!ready_entry) {
            return SparseAnchorSubmitResult::Staged;
        }
        return publish_entry(std::move(ready_entry));
    }

    /// Abort any incomplete pending multi-stage group for `key` (e.g., on cancelled prefill).
    void abort_pending(const SparseGdnAnchorKey& key) noexcept {
        std::lock_guard<std::mutex> lk(staging_mu_);
        auto it = staging_.find(key);
        if (it != staging_.end()) {
            it->second->aborted.store(true, std::memory_order_release);
            staging_.erase(it);
        }
    }

    /// Clear all incomplete pending staging groups (e.g., on request cancel/error).
    size_t clear_pending() noexcept {
        std::lock_guard<std::mutex> lk(staging_mu_);
        const size_t n = staging_.size();
        for (auto& kv : staging_) kv.second->aborted.store(true, std::memory_order_release);
        staging_.clear();
        return n;
    }

    /// Evict LRU anchors to reclaim at least `target_free_bytes`. Returns bytes freed.
    size_t evict_bytes(size_t target_free_bytes, bool ram_floor_reason = false) {
        if (target_free_bytes == 0u) return 0u;
        size_t freed = 0u;
        std::vector<std::pair<std::string, std::string>> evicted_keys;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (freed < target_free_bytes && !lru_.empty()) {
                freed += evict_one_lru_locked(ram_floor_reason, evicted_keys);
            }
        }
        if (freed > 0u) (void) strata::core::release_free_heap();
        notify_evictions(evicted_keys);
        return freed;
    }

    /// Proactively enforce `STRATA_GDN_ANCHOR_HOST_RAM_FLOOR_MIB` via LRU eviction. Returns bytes freed.
    size_t enforce_host_ram_floor(bool force_probe = false) {
        size_t freed = 0u;
        std::vector<std::pair<std::string, std::string>> evicted_keys;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cfg_.host_ram_floor_bytes == 0u || lru_.empty()) return 0u;
            const auto avail = query_avail_ram_locked(force_probe);
            if (!avail || *avail >= cfg_.host_ram_floor_bytes) return 0u;
            const size_t deficit = static_cast<size_t>(cfg_.host_ram_floor_bytes - *avail);
            while (freed < deficit && !lru_.empty()) {
                freed += evict_one_lru_locked(/*ram_floor=*/true, evicted_keys);
            }
        }
        if (freed > 0u) (void) strata::core::release_free_heap();
        notify_evictions(evicted_keys);
        return freed;
    }

    void clear() {
        std::vector<std::pair<std::string, std::string>> evicted_keys;
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            staging_.clear();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& kv : committed_) {
                evicted_keys.emplace_back(kv.second.entry->bloom_key, kv.second.entry->tok_bloom_key);
            }
            committed_.clear();
            lru_.clear();
            used_bytes_ = 0u;
        }
        (void) strata::core::release_free_heap();
        notify_evictions(evicted_keys);
    }

    void record_restore_hit() noexcept { restore_hits_.fetch_add(1ULL, std::memory_order_relaxed); }
    void record_kv_integrity_reject() noexcept { rejects_kv_integrity_.fetch_add(1ULL, std::memory_order_relaxed); }
    void record_zs_tag_reject() noexcept { rejects_zs_tag_.fetch_add(1ULL, std::memory_order_relaxed); }
    void record_cow_fork_reject() noexcept { rejects_cow_fork_.fetch_add(1ULL, std::memory_order_relaxed); }

    SparseGdnAnchorStats stats() const noexcept {
        SparseGdnAnchorStats st{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            st.entries = committed_.size();
            st.used_bytes = used_bytes_;
            st.max_bytes = cfg_.max_bytes;
            st.host_ram_floor_bytes = cfg_.host_ram_floor_bytes;
        }
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            st.pending_groups = staging_.size();
        }
        st.captures = captures_.load(std::memory_order_relaxed);
        st.staged_commits = staged_commits_.load(std::memory_order_relaxed);
        st.packed_seg_captures = packed_seg_captures_.load(std::memory_order_relaxed);
        st.hits = hits_.load(std::memory_order_relaxed);
        st.misses = misses_.load(std::memory_order_relaxed);
        st.restore_hits = restore_hits_.load(std::memory_order_relaxed);
        st.evictions_lru = evictions_lru_.load(std::memory_order_relaxed);
        st.evictions_ram_floor = evictions_ram_floor_.load(std::memory_order_relaxed);
        st.rejects_budget = rejects_budget_.load(std::memory_order_relaxed);
        st.rejects_ram_floor = rejects_ram_floor_.load(std::memory_order_relaxed);
        st.rejects_kv_integrity = rejects_kv_integrity_.load(std::memory_order_relaxed);
        st.rejects_zs_tag = rejects_zs_tag_.load(std::memory_order_relaxed);
        st.rejects_cow_fork = rejects_cow_fork_.load(std::memory_order_relaxed);
        st.bloom_exports = bloom_exports_.load(std::memory_order_relaxed);
        return st;
    }

private:
    struct PendingGroup {
        SparseGdnAnchorKey key{};
        int64_t anchor_tokens = 0;
        std::string tok_bloom_key;
        uint32_t expected_stages = 0u;
        bool from_packed_prefill = false;
        std::atomic<uint32_t> stages_done{0u};
        std::atomic<bool> aborted{false};
        std::atomic<bool> published{false};
        std::vector<uint8_t> stage_present;
        std::vector<SparseGdnAnchorStagePayload> stages;
        uint64_t created_seq = 0ULL;
    };

    struct CommittedSlot {
        std::shared_ptr<const SparseGdnAnchorEntry> entry;
        std::list<SparseGdnAnchorKey>::iterator lru_it;
    };

    static uint64_t steady_ms_now() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    std::optional<uint64_t> query_avail_ram_locked(bool force_probe) noexcept {
        if (!avail_ram_fn_) return std::nullopt;
        const uint64_t now_ms = steady_ms_now();
        if (!force_probe && cfg_.ram_probe_interval_ms > 0ULL && last_ram_probe_ms_ > 0ULL &&
            (now_ms - last_ram_probe_ms_) < cfg_.ram_probe_interval_ms) {
            return cached_avail_ram_;
        }
        cached_avail_ram_ = avail_ram_fn_();
        last_ram_probe_ms_ = now_ms;
        return cached_avail_ram_;
    }

    size_t evict_one_lru_locked(bool ram_floor, std::vector<std::pair<std::string, std::string>>& evicted_keys) {
        if (lru_.empty()) return 0u;
        const SparseGdnAnchorKey victim_key = lru_.back();
        lru_.pop_back();
        auto it = committed_.find(victim_key);
        if (it == committed_.end()) return 0u;
        const size_t bytes = it->second.entry->total_bytes;
        evicted_keys.emplace_back(it->second.entry->bloom_key, it->second.entry->tok_bloom_key);
        committed_.erase(it);
        used_bytes_ = (used_bytes_ >= bytes) ? (used_bytes_ - bytes) : 0u;
        if (ram_floor) {
            evictions_ram_floor_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            evictions_lru_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return bytes;
    }

    void evict_to_max_bytes_locked(size_t incoming_bytes,
                                   std::vector<std::pair<std::string, std::string>>& evicted_keys) {
        while (used_bytes_ + incoming_bytes > cfg_.max_bytes && !lru_.empty()) {
            (void) evict_one_lru_locked(/*ram_floor=*/false, evicted_keys);
        }
    }

    void notify_evictions(const std::vector<std::pair<std::string, std::string>>& evicted_keys) {
        if (evicted_keys.empty()) return;
        BloomKeyFn fn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn = bloom_evict_fn_;
        }
        if (!fn) return;
        for (const auto& pair : evicted_keys) {
            if (!pair.first.empty()) fn(pair.first);
            if (!pair.second.empty()) fn(pair.second);
        }
    }

    SparseAnchorSubmitResult publish_entry(std::shared_ptr<SparseGdnAnchorEntry> entry) {
        if (!entry) return SparseAnchorSubmitResult::Invalid;
        const size_t need_bytes = entry->total_bytes;
        std::vector<std::pair<std::string, std::string>> evicted_keys;
        BloomKeyFn reg_fn;
        std::string bkey;
        std::string tkey;
        bool evicted_for_floor = false;
        SparseAnchorSubmitResult res = SparseAnchorSubmitResult::Published;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (committed_.find(entry->key) != committed_.end()) {
                return SparseAnchorSubmitResult::AlreadyPresent;
            }
            if (cfg_.max_bytes == 0u || need_bytes > cfg_.max_bytes) {
                rejects_budget_.fetch_add(1ULL, std::memory_order_relaxed);
                return SparseAnchorSubmitResult::RejectedBudget;
            }

            // 1. Enforce hard byte budget (STRATA_GDN_ANCHOR_MAX_MIB).
            evict_to_max_bytes_locked(need_bytes, evicted_keys);

            // 2. Enforce host RAM floor (STRATA_GDN_ANCHOR_HOST_RAM_FLOOR_MIB) so VmSwap stays < 512 MiB.
            if (cfg_.host_ram_floor_bytes > 0u) {
                const auto avail = query_avail_ram_locked(/*force_probe=*/true);
                if (avail) {
                    const uint64_t required = static_cast<uint64_t>(cfg_.host_ram_floor_bytes) +
                                              static_cast<uint64_t>(need_bytes);
                    if (*avail < required) {
                        const uint64_t deficit = required - *avail;
                        uint64_t freed = 0ULL;
                        while (freed < deficit && !lru_.empty()) {
                            freed += static_cast<uint64_t>(evict_one_lru_locked(/*ram_floor=*/true, evicted_keys));
                            evicted_for_floor = true;
                        }
                        if (*avail + freed < required) {
                            rejects_ram_floor_.fetch_add(1ULL, std::memory_order_relaxed);
                            res = SparseAnchorSubmitResult::RejectedRamFloor;
                        }
                    }
                }
            }

            if (res == SparseAnchorSubmitResult::Published) {
                entry->created_seq = ++commit_seq_;
                const SparseGdnAnchorKey entry_key = entry->key;
                bkey = entry->bloom_key;
                tkey = entry->tok_bloom_key;
                lru_.push_front(entry_key);
                committed_.emplace(entry_key, CommittedSlot{std::move(entry), lru_.begin()});
                used_bytes_ += need_bytes;
                staged_commits_.fetch_add(1ULL, std::memory_order_relaxed);
                reg_fn = bloom_register_fn_;
            }
        }

        if (evicted_for_floor || !evicted_keys.empty()) {
            (void) strata::core::release_free_heap();
            notify_evictions(evicted_keys);
        }
        if (res == SparseAnchorSubmitResult::Published && reg_fn) {
            if (!bkey.empty()) reg_fn(bkey);
            if (!tkey.empty()) reg_fn(tkey);
            bloom_exports_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return res;
    }

    mutable std::mutex mu_;
    SparseGdnAnchorConfig cfg_{};
    AvailRamFn avail_ram_fn_;
    BloomKeyFn bloom_register_fn_;
    BloomKeyFn bloom_evict_fn_;
    std::optional<uint64_t> cached_avail_ram_;
    uint64_t last_ram_probe_ms_ = 0ULL;
    uint64_t commit_seq_ = 0ULL;
    size_t used_bytes_ = 0u;
    std::list<SparseGdnAnchorKey> lru_;
    std::unordered_map<SparseGdnAnchorKey, CommittedSlot, SparseGdnAnchorKeyHash> committed_;

    mutable std::mutex staging_mu_;
    uint64_t pending_seq_ = 0ULL;
    std::unordered_map<SparseGdnAnchorKey, std::shared_ptr<PendingGroup>, SparseGdnAnchorKeyHash> staging_;

    std::atomic<uint64_t> captures_{0ULL};
    std::atomic<uint64_t> staged_commits_{0ULL};
    std::atomic<uint64_t> packed_seg_captures_{0ULL};
    std::atomic<uint64_t> hits_{0ULL};
    std::atomic<uint64_t> misses_{0ULL};
    std::atomic<uint64_t> restore_hits_{0ULL};
    std::atomic<uint64_t> evictions_lru_{0ULL};
    std::atomic<uint64_t> evictions_ram_floor_{0ULL};
    std::atomic<uint64_t> rejects_budget_{0ULL};
    std::atomic<uint64_t> rejects_ram_floor_{0ULL};
    std::atomic<uint64_t> rejects_kv_integrity_{0ULL};
    std::atomic<uint64_t> rejects_zs_tag_{0ULL};
    std::atomic<uint64_t> rejects_cow_fork_{0ULL};
    std::atomic<uint64_t> bloom_exports_{0ULL};
};

// =================================================================================================
// 6. Packed Multi-Segment Anchor Dispatch Helper (Shared by prefill.cpp & CPU Unit Tests)
// =================================================================================================

/// Given a list of packed slices (each having `.seg_idx`, `.pos0`, `.n`), computes the last slice
/// index for each distinct `seg_idx` and invokes `cb(slice_index, seg_idx, done_tokens)` ONLY for
/// segments whose final slice in this super-batch lands on an exact natural anchor boundary
/// (`done_tokens % stride == 0`, multiple of `idx_block=4` & `chunk=2048` — NEVER mid-chunk).
template <typename SliceVecT, typename FnT>
inline bool sparse_gdn_anchor_dispatch_packed_slices(
    const SliceVecT& slices,
    int64_t stride,
    int64_t idx_block,
    FnT&& cb) {
    if (slices.empty()) return true;
    size_t max_seg = 0u;
    for (const auto& sl : slices) {
        if (sl.seg_idx > max_seg) max_seg = sl.seg_idx;
    }
    std::vector<int64_t> last_idx(max_seg + 1u, -1);
    for (size_t i = 0u; i < slices.size(); ++i) {
        last_idx[slices[i].seg_idx] = static_cast<int64_t>(i);
    }
    for (size_t i = 0u; i < slices.size(); ++i) {
        const auto& sl = slices[i];
        if (last_idx[sl.seg_idx] != static_cast<int64_t>(i)) continue;
        const int64_t done = sl.pos0 + sl.n;
        if (!sparse_gdn_anchor_is_boundary(done, stride, idx_block)) continue;
        if (!cb(i, sl.seg_idx, done)) return false;
    }
    return true;
}

}  // namespace strata::agx
