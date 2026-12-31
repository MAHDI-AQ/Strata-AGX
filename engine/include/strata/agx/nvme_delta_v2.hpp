#pragma once
// Phase 1A NVMe v2 Append/Delta Store (STRATA_NVME_DELTA_V2=1, opt-in default 0, under STRATA_Q4_OPT):
// Extends STRSESS\x02 O_DIRECT store (~450 LOC, does NOT port 15k LOC #9605..#9613):
// - 64-token (400 KiB = 100 x 4 KiB blocks for Qwen4 10L QSA) stage-then-layer chunk-major O_DIRECT append deltas
//   (<session>.qsa.delta) — zero CPU token-major scatter/transpose.
// - Two pre-allocated 48 MiB (4 KiB-aligned) O_DIRECT Ping-Pong GDN+tail slots (<session>.gdn.slots: Slot 0, Slot 1)
//   carrying BF16+Exp-Split LZ4 (or lossless FP32 Exp-Split LZ4 fallback) + exact FP32 conv4 + 15 KiB st.idx_tail
//   + <64-tok QSA remainder + token IDs + [commit_seq, t_leaf, parent_base_key, model_fp, config_fp, crc32c].
// - Atomic rollback to Slot ((n-1) & 1) on torn/cancelled write CRC mismatch.
// - Cancel-on-resume atomic check between every 64-tok chunk + #9000 progress_beat() on every chunk write.
#include "strata/agx/gdn_compress.hpp"
#include "strata/agx/nvme_lz4_stream.hpp"
#include "strata/core/progress.hpp"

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
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

/// Opt-in Delta V3 append-only QSA+pooled + compact GDN tail switch (default OFF under STRATA_Q4_OPT).
inline bool nvme_delta_v3_enabled() noexcept {
#ifdef STRATA_Q4_OPT
    const char* v = std::getenv("STRATA_NVME_DELTA_V3");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
#else
    return false;
#endif
}

/// Opt-in Phase 1A NVMe V2/V3 append/delta store switch (default OFF under STRATA_Q4_OPT).
inline bool nvme_delta_v2_enabled() noexcept {
#ifdef STRATA_Q4_OPT
    const char* v2 = std::getenv("STRATA_NVME_DELTA_V2");
    if (v2 != nullptr && v2[0] == '1' && v2[1] == '\0') return true;
    return nvme_delta_v3_enabled();
#else
    return false;
#endif
}

inline constexpr uint32_t kDeltaV2AlignBytes      = 4096u;
inline constexpr uint64_t kDeltaV2SlabBytes       = 64ULL << 20;     // 64 MiB per streaming slab (2x64 MiB = 128 MiB)
inline constexpr uint32_t kDeltaV2QsaChunkTokens  = 64u;
inline constexpr uint32_t kDeltaV2QsaChunkBytesQ4 = 64u * 6400u;     // 409,600 B = 400 KiB = 100 x 4 KiB blocks
inline constexpr uint64_t kDeltaV2Slot68Mib             = 68ULL << 20;  // 68 MiB lossless FP32 GDN+tail stride
inline constexpr uint64_t kDeltaV2Slot48Mib             = 48ULL << 20;  // legacy 48 MiB on-disk stride compat
#ifdef STRATA_Q4_OPT
inline constexpr uint64_t kDeltaV2PingPongSlotDef = kDeltaV2Slot68Mib;  // 68 MiB per slot (fits 63.95 MiB lossless FP32 GDN+conv4+tail + margin)
inline constexpr uint64_t kDeltaV3PingPongSlotDef = 128ULL << 20;       // 128 MiB per slot (Delta V3 default; avoids resize on 512K ctx)
inline constexpr uint64_t kDeltaV2LegacyPingPongSlotDef = kDeltaV2Slot48Mib;
#else
inline constexpr uint64_t kDeltaV2PingPongSlotDef = kDeltaV2Slot48Mib;  // 48 MiB per slot (96 MiB total: Slot 0 + Slot 1)
inline constexpr uint64_t kDeltaV3PingPongSlotDef = 128ULL << 20;
inline constexpr uint64_t kDeltaV2LegacyPingPongSlotDef = kDeltaV2Slot48Mib;
#endif
inline constexpr uint32_t kDeltaV2SlotHeaderBytes = 4096u;           // 4 KiB-aligned slot header
inline constexpr uint32_t kQsaDeltaFlagIncludesPooled = 1u;
inline constexpr uint32_t kFlagLz4Compressed          = 1u << 1;     // Ping-Pong slot or .qsa.delta LZ4 stream active
inline constexpr uint32_t kFlagQsaLz4Framed           = 1u << 2;     // Ping-Pong slot tracks LZ4-framed .qsa.delta cursor
inline constexpr uint32_t kFlagLz4Fp32Shuffle         = 1u << 3;     // AVX2 FP32 byte-plane shuffle pre-filter active
inline constexpr uint32_t kSlotFlagsKnownMask =
    kFlagLz4Compressed | kFlagQsaLz4Framed | kFlagLz4Fp32Shuffle;
inline constexpr uint32_t kQsaLz4BatchMagic           = 0x34425351u; // "QSB4"
inline constexpr size_t   kQsaDeltaHeaderV2Size       = 128u;
inline constexpr size_t   kPingPongGdnHeaderV2Size    = 192u;

/// Configurable Ping-Pong slot stride (STRATA_NVME_DELTA_SLOT_MIB, default 128 MiB for V3 / 68 MiB for V2).
inline uint64_t nvme_delta_slot_bytes_default() noexcept {
#ifdef STRATA_Q4_OPT
    if (const char* v = std::getenv("STRATA_NVME_DELTA_SLOT_MIB"); v != nullptr && v[0] != '\0') {
        const long long mib = std::atoll(v);
        if (mib > 0) {
            const uint64_t raw = static_cast<uint64_t>(mib) << 20;
            return std::max<uint64_t>(raw, static_cast<uint64_t>(kDeltaV2SlotHeaderBytes) * 2ULL);
        }
    }
    return nvme_delta_v3_enabled() ? kDeltaV3PingPongSlotDef : kDeltaV2PingPongSlotDef;
#else
    return kDeltaV2PingPongSlotDef;
#endif
}

/// Unpinned intermediate checkpoints retained inside Delta V3 .gdn.slots (default 1 = deepest + any pinned; 0 = all).
inline int nvme_delta_keep_ckpts() noexcept {
#ifdef STRATA_Q4_OPT
    if (const char* v = std::getenv("STRATA_NVME_DELTA_KEEP_CKPTS"); v != nullptr && v[0] != '\0') {
        const int n = std::atoi(v);
        return n >= 0 ? n : 1;
    }
    return 1;
#else
    return 0;
#endif
}

namespace delta_v2_detail {

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    return nvme_lz4_crc32c_update(crc, data, len);
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return nvme_lz4_crc32c_update(0u, data, len);
}

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, unsigned n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t pos = 0;
    while (pos + 64 <= len) {
        compress(data + pos);
        pos += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    compress(tail);
    if (pad_len == 128u) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return out;
}

/// Compute lowercase 16-hex compatibility namespace key matching `nvme_reaper.py::compute_cache_compat_key_hex16`.
inline std::string compat_key_hex16(uint64_t model_fp, uint64_t config_fp) {
    static constexpr char kDomain[17] = "strata-compat-v1";
    uint8_t payload[17 + 16]{};
    std::memcpy(payload, kDomain, 17);  // includes trailing NUL byte
    for (int i = 0; i < 8; ++i) {
        payload[17 + i] = static_cast<uint8_t>((model_fp >> (i * 8)) & 0xFFu);
        payload[25 + i] = static_cast<uint8_t>((config_fp >> (i * 8)) & 0xFFu);
    }
    const auto digest = sha256_bytes(payload, sizeof(payload));
    char hex[17]{};
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", static_cast<unsigned>(digest[static_cast<size_t>(i)]));
    }
    return std::string(hex, 16);
}

inline size_t align_up_4k(size_t n) noexcept {
    return (n + kDeltaV2AlignBytes - 1) & ~size_t(kDeltaV2AlignBytes - 1);
}

struct Aligned4KBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    Aligned4KBuf() = default;
    explicit Aligned4KBuf(size_t n) { alloc(n); }
    ~Aligned4KBuf() { reset(); }
    Aligned4KBuf(const Aligned4KBuf&) = delete;
    Aligned4KBuf& operator=(const Aligned4KBuf&) = delete;
    Aligned4KBuf(Aligned4KBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    Aligned4KBuf& operator=(Aligned4KBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0; }
        return *this;
    }
    bool alloc(size_t n) {
        reset();
        const size_t sz = std::max<size_t>(kDeltaV2AlignBytes, align_up_4k(n));
#if !defined(_WIN32)
        void* p = nullptr;
        if (::posix_memalign(&p, kDeltaV2AlignBytes, sz) != 0 || !p) return false;
        ptr = static_cast<uint8_t*>(p);
#else
        ptr = static_cast<uint8_t*>(_aligned_malloc(sz, kDeltaV2AlignBytes));
        if (!ptr) return false;
#endif
        cap = sz;
        return true;
    }
    void reset() noexcept {
        if (ptr) {
#if !defined(_WIN32)
            std::free(ptr);
#else
            _aligned_free(ptr);
#endif
        }
        ptr = nullptr;
        cap = 0;
    }
};

struct StreamingSlabPair {
    Aligned4KBuf slabs[2];
    size_t slab_bytes = 0;

    bool init(size_t per_slab_bytes = static_cast<size_t>(kDeltaV2SlabBytes)) {
        const size_t sz = std::max<size_t>(kDeltaV2AlignBytes, align_up_4k(per_slab_bytes));
        if (!slabs[0].alloc(sz) || !slabs[1].alloc(sz)) {
            slabs[0].reset();
            slabs[1].reset();
            slab_bytes = 0;
            return false;
        }
        slab_bytes = sz;
        return true;
    }
    uint8_t* data(size_t idx) noexcept { return slabs[idx & 1u].ptr; }
    const uint8_t* data(size_t idx) const noexcept { return slabs[idx & 1u].ptr; }
    bool ready() const noexcept { return slabs[0].ptr != nullptr && slabs[1].ptr != nullptr && slab_bytes > 0; }
};

#if !defined(_WIN32)
/// Inode-identity guard: verify opened fd still matches path inode/dev under .shard.lock (prevents reaper races).
inline bool verify_fd_inode_matches_path(int fd, const std::string& path) noexcept {
    if (fd < 0 || path.empty()) return false;
    struct stat st_fd{};
    struct stat st_path{};
    if (::fstat(fd, &st_fd) != 0 || ::stat(path.c_str(), &st_path) != 0) return false;
    return st_fd.st_ino == st_path.st_ino && st_fd.st_dev == st_path.st_dev;
}

/// LRU mtime guard: explicitly bump mtime on cache hit so ext4 noatime LRU remains accurate.
inline void touch_mtime_now(int fd, const std::string& path) noexcept {
    if (fd >= 0 && ::futimens(fd, nullptr) == 0) return;
    if (!path.empty()) (void) ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
}

inline int open_odirect_rw(const std::string& path, bool create, bool& used_direct) noexcept {
    int base = O_RDWR | O_CLOEXEC | (create ? O_CREAT : 0);
    int fd = -1;
#ifdef O_DIRECT
    fd = ::open(path.c_str(), base | O_DIRECT, 0600);
    if (fd >= 0) { used_direct = true; return fd; }
    if (errno != EINVAL && errno != EOPNOTSUPP) return -1;
#endif
    used_direct = false;
    return ::open(path.c_str(), base, 0600);
}

inline int open_odirect_ro(const std::string& path, bool& used_direct) noexcept {
    int base = O_RDONLY | O_CLOEXEC;
    int fd = -1;
#ifdef O_DIRECT
    fd = ::open(path.c_str(), base | O_DIRECT);
    if (fd >= 0) { used_direct = true; return fd; }
    if (errno != EINVAL && errno != EOPNOTSUPP) return -1;
#endif
    used_direct = false;
    return ::open(path.c_str(), base);
}

inline bool pwrite_all(int fd, const void* buf, size_t n, uint64_t off, std::string& err) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("delta_v2 pwrite failed: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) { err = "delta_v2 pwrite returned 0"; return false; }
        done += static_cast<size_t>(w);
    }
    return true;
}

inline bool pread_all(int fd, void* buf, size_t n, uint64_t off, std::string& err) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("delta_v2 pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) { err = "delta_v2 pread EOF"; return false; }
        done += static_cast<size_t>(r);
    }
    return true;
}

struct ScopedShardLock {
    int fd = -1;
    explicit ScopedShardLock(const std::string& lock_path, bool shared = false) noexcept {
        if (lock_path.empty()) return;
        fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd >= 0) (void) ::flock(fd, shared ? LOCK_SH : LOCK_EX);
    }
    ~ScopedShardLock() {
        if (fd >= 0) {
            (void) ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
    ScopedShardLock(const ScopedShardLock&) = delete;
    ScopedShardLock& operator=(const ScopedShardLock&) = delete;
};
#endif

}  // namespace delta_v2_detail

/// 4 KiB-aligned header placed at offset 0 of `<session>.qsa.delta` (chunks start at offset 4096).
struct alignas(64) QsaDeltaFileHeader {
    char magic[8];                // "STRQSA02" (v2) or "STRQSA03" (v3)
    uint32_t version;             // 2 or 3
    uint32_t flags;               // bit 0: kQsaDeltaFlagIncludesPooled
    uint64_t qsa_chunk_bytes;     // exact byte size of each 64-tok chunk (4 KiB multiple)
    uint64_t model_fp;            // provenance binding
    uint64_t config_fp;           // provenance binding
    std::array<uint8_t, 32> session_key{};
    uint32_t header_crc32c;       // CRC32C over header bytes with header_crc32c == 0
    uint32_t reserved;
    // Delta V3 extended fields (fit inside original 128-byte alignas(64) footprint; 0 on V2 files):
    uint64_t prefix64_hash64;     // prefix64 token hash for fast post-restart append verification
    uint32_t idx_block;           // QSA indexer block stride (e.g. 4 for Qwen4)
    uint32_t v3_flags;            // reserved V3 metadata flags
};
static_assert(sizeof(QsaDeltaFileHeader) == kQsaDeltaHeaderV2Size,
              "QsaDeltaFileHeader must keep 128-byte V2/V3 wire size");

/// 64-byte header at the start of each 4 KiB-aligned LZ4-framed batch in `<session>.qsa.delta`
/// (used only when QsaDeltaFileHeader::flags has kFlagLz4Compressed set).
struct alignas(16) QsaLz4BatchHeader {
    uint32_t magic;            // kQsaLz4BatchMagic ("QSB4")
    uint32_t flags;            // bit 1 = kFlagLz4Compressed (1 = NLV1 stream, 0 = raw auto-bypass)
    uint64_t first_chunk_idx;  // exact starting chunk index
    uint32_t chunk_count;      // number of 64-tok QSA chunks in this batch
    uint32_t chunk_bytes;      // == qsa_chunk_bytes
    uint32_t raw_bytes;        // == chunk_count * chunk_bytes
    uint32_t stored_bytes;     // exact payload bytes immediately following 64-byte header
    uint32_t frame_bytes;      // align_up_4k(sizeof(QsaLz4BatchHeader) + stored_bytes)
    uint32_t payload_crc32c;   // CRC32C over stored_bytes on-disk payload
    uint32_t raw_crc32c;       // CRC32C over uncompressed raw_bytes
    uint32_t header_crc32c;    // CRC32C over header with header_crc32c == 0
    uint32_t reserved[4]{};    // explicit zero padding to 64 bytes
};
static_assert(sizeof(QsaLz4BatchHeader) == 64, "QsaLz4BatchHeader must be exactly 64 bytes");

/// 4 KiB-aligned header placed at the start of each Ping-Pong GDN+tail slot (Slot 0 @ 0, Slot 1 @ slot_bytes).
struct alignas(64) PingPongGdnSlotHeader {
    char magic[8];                // "STRGDN02" (v2) or "STRGDN03" (v3)
    uint32_t version;             // 2 or 3
    uint32_t gdn_mode;            // GdnCompressMode
    uint64_t commit_seq;          // monotonic 1, 2, 3... -> written to Slot (commit_seq & 1)
    uint64_t t_leaf;              // total token length at this commit
    uint64_t committed_qsa_chunks;// number of full 64-tok QSA chunks committed in .qsa.delta
    uint64_t qsa_chunk_bytes;     // exact byte size of each 64-tok stage-then-layer chunk
    uint64_t model_fp;            // provenance binding (#9484)
    uint64_t config_fp;           // provenance binding (#9484)
    uint64_t gdn_payload_bytes;   // uncompressed GDN payload section bytes
    uint64_t idx_tail_bytes;      // uncompressed stage metadata + pruned checkpoints + KV stride table
    uint64_t qsa_tail_bytes;      // uncompressed <64-tok QSA (+ <16-row pooled in V3) remainder bytes
    uint64_t tokens_bytes;        // uncompressed int32_t token IDs bytes
    uint64_t total_payload_bytes; // on-disk payload bytes [4096 .. 4096 + total_payload_bytes) (== sum when uncompressed; compressed stream bytes when kFlagLz4Compressed)
    uint64_t slot_bytes;          // stride between Slot 0 and Slot 1
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> parent_base_key{};
    uint32_t qsa_crc32c;          // cumulative CRC32C over committed .qsa.delta chunks [0 .. committed_qsa_chunks)
    uint32_t payload_crc32c;      // CRC32C over the contiguous on-disk payload [4096 .. 4096 + total_payload_bytes)
    uint32_t header_crc32c;       // CRC32C over header bytes with header_crc32c == 0
    uint32_t slot_flags;          // 0 on legacy uncompressed slots; kFlagLz4Compressed / kFlagQsaLz4Framed / kFlagLz4Fp32Shuffle
    // Delta V3 / extended fields (offset 192..255; legacy V2 slot_flags==0 CRC covers [0..192);
    // V3 or any slot with slot_flags!=0 covers all 256 bytes):
    uint64_t prefix64_hash64;           // prefix64 token hash for single-4K-read post-restart recovery
    uint32_t idx_block;                 // QSA indexer block stride
    uint32_t v3_flags;                  // bit 0 = kQsaDeltaFlagIncludesPooled
    uint64_t committed_prefix_hash64;   // hash over ALL committed QSA chunk tokens [0 .. committed_qsa_chunks * 64)
    uint64_t committed_qsa_file_bytes;  // exact byte cursor in LZ4-framed .qsa.delta (0 when unframed)
    uint8_t reserved_v3[32]{};          // explicit zero padding to 256 bytes (deterministic CRC coverage)
};
static_assert(offsetof(PingPongGdnSlotHeader, slot_flags) == 188,
              "PingPongGdnSlotHeader slot_flags offset must remain at 188 bytes");
static_assert(offsetof(PingPongGdnSlotHeader, prefix64_hash64) == kPingPongGdnHeaderV2Size,
              "PingPongGdnSlotHeader V2 prefix layout must remain at 192 bytes");
static_assert(offsetof(PingPongGdnSlotHeader, committed_prefix_hash64) == 208,
              "PingPongGdnSlotHeader committed_prefix_hash64 offset must remain at 208 bytes");
static_assert(offsetof(PingPongGdnSlotHeader, committed_qsa_file_bytes) == 216,
              "PingPongGdnSlotHeader committed_qsa_file_bytes offset must remain at 216 bytes");
static_assert(sizeof(PingPongGdnSlotHeader) == 256,
              "PingPongGdnSlotHeader must be exactly 256 bytes with no implicit tail padding");
static_assert(sizeof(PingPongGdnSlotHeader) <= kDeltaV2SlotHeaderBytes,
              "PingPongGdnSlotHeader must fit inside 4 KiB header page");

namespace delta_v2_detail {

inline bool is_valid_qsa_magic_ver(const QsaDeltaFileHeader& qh) noexcept {
    return (std::memcmp(qh.magic, "STRQSA02", 8) == 0 && qh.version == 2u) ||
           (std::memcmp(qh.magic, "STRQSA03", 8) == 0 && qh.version == 3u);
}
inline size_t qsa_header_crc_size(const QsaDeltaFileHeader& qh) noexcept {
    return qh.version == 2u ? kQsaDeltaHeaderV2Size : sizeof(QsaDeltaFileHeader);
}
inline bool is_valid_gdn_magic_ver(const PingPongGdnSlotHeader& h) noexcept {
    return (std::memcmp(h.magic, "STRGDN02", 8) == 0 && h.version == 2u) ||
           (std::memcmp(h.magic, "STRGDN03", 8) == 0 && h.version == 3u);
}
inline size_t gdn_header_crc_size(const PingPongGdnSlotHeader& h) noexcept {
    return (h.version == 2u && h.slot_flags == 0u) ? kPingPongGdnHeaderV2Size : sizeof(PingPongGdnSlotHeader);
}

}  // namespace delta_v2_detail

struct DeltaV2CommitRequest {
    std::string base_path_prefix;        // produces <prefix>.qsa.delta and <prefix>.gdn.slots
    std::string shard_lock_path;         // optional .shard.lock serialized with nvme_reaper.py
    uint64_t commit_seq = 1;             // monotonic sequence (Slot = commit_seq & 1)
    uint64_t t_leaf = 0;                 // total token count
    uint64_t already_committed_chunks = 0; // prior committed 64-tok QSA chunk count (append only delta)
    uint64_t qsa_chunk_bytes = kDeltaV2QsaChunkBytesQ4; // 400 KiB (multiple of 4 KiB)
    uint64_t slot_bytes = kDeltaV2PingPongSlotDef;      // stride (multiple of 4 KiB)
    uint64_t model_fp = 0;
    uint64_t config_fp = 0;
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> parent_base_key{};
    GdnCompressMode gdn_mode = GdnCompressMode::Bf16ExpSplitLz4;
    bool use_v3 = false;                 // true -> emit STRQSA03/STRGDN03 with prefix64_hash64 + pooled chunking
    uint32_t qsa_flags = 0;              // kQsaDeltaFlagIncludesPooled when pooled rows are chunked
    uint64_t prefix64_hash64 = 0;
    uint64_t committed_prefix_hash64 = 0;
    uint32_t idx_block = 0;
    uint32_t v3_flags = 0;

    // Legacy non-streaming delta chunks [already_committed_chunks .. total_chunks)
    const std::vector<const uint8_t*>* delta_qsa_chunks = nullptr;

    // Delta V3 zero-copy 4 MiB streaming chunk packer: packs chunk `chunk_idx` (absolute chunk index)
    // into `dst_aligned` (size `chunk_bytes`, zero-padded). Used when non-empty.
    uint64_t delta_chunk_count = 0;
    std::function<bool(uint64_t chunk_idx, uint8_t* dst_aligned, size_t chunk_bytes)> pack_delta_chunk;

    // Ping-Pong slot payloads:
    const uint8_t* gdn_payload = nullptr;
    size_t gdn_payload_bytes = 0;
    const uint8_t* idx_tail = nullptr;
    size_t idx_tail_bytes = 0;
    const uint8_t* qsa_tail = nullptr;
    size_t qsa_tail_bytes = 0;
    const int32_t* token_ids = nullptr;
    size_t token_count = 0;

    // Optional running CRC32C over already_committed_chunks (if !has_prev_qsa_crc32c, recovered from prior slot header)
    uint32_t prev_qsa_crc32c = 0;
    bool has_prev_qsa_crc32c = false;

    // Cancel-on-resume atomics (#9521) checked between every 4 MiB batch & before Ping-Pong commit
    std::atomic<bool>* cancel = nullptr;
    std::atomic<bool>* cancel2 = nullptr;
    int64_t deadline_steady_ns = 0;  // optional steady_clock nanosecond deadline (0 = none)
    bool durable = true;

    // Optional streaming LZ4 control (-1 = follow STRATA_NVME_LZ4 env default 0; 0 = off; 1 = on)
    int lz4_override = -1;
    uint32_t lz4_threads = 0;        // 0 = auto worker pool
};

struct DeltaV2CommitResult {
    bool ok = false;
    bool cancelled = false;
    bool used_direct = false;
    bool gdn_lz4_compressed = false;
    bool qsa_lz4_compressed = false;
    uint32_t slot_written = 0;
    uint32_t qsa_crc32c = 0;
    uint64_t slot_bytes_used = 0;
    uint64_t qsa_chunks_appended = 0;
    uint64_t bytes_written_qsa = 0;
    uint64_t bytes_written_gdn = 0;
    uint64_t gdn_uncompressed_bytes = 0;
    uint64_t gdn_compressed_bytes = 0;
    uint64_t qsa_uncompressed_bytes = 0;
    uint64_t qsa_compressed_bytes = 0;
    std::string error;
};

struct DeltaV2RestoreResult {
    bool ok = false;
    bool used_direct = false;
    bool rolled_back_to_prev_slot = false;
    bool compat_mismatch = false;
    bool gdn_lz4_compressed = false;
    bool qsa_lz4_compressed = false;
    uint32_t format_version = 2;
    uint32_t slot_used = 0;
    uint32_t qsa_crc32c = 0;
    uint64_t commit_seq = 0;
    uint64_t t_leaf = 0;
    uint64_t committed_qsa_chunks = 0;
    uint64_t qsa_chunk_bytes = 0;
    uint64_t slot_bytes = 0;
    uint64_t bytes_read = 0;
    uint64_t gdn_compressed_bytes = 0;
    uint64_t gdn_uncompressed_bytes = 0;
    uint64_t prefix64_hash64 = 0;
    uint64_t committed_prefix_hash64 = 0;
    uint32_t idx_block = 0;
    uint32_t v3_flags = 0;
    GdnCompressMode gdn_mode = GdnCompressMode::None;
    std::array<uint8_t, 32> parent_base_key{};
    std::vector<uint8_t> gdn_payload;
    std::vector<uint8_t> idx_tail;
    std::vector<uint8_t> qsa_tail;
    std::vector<int32_t> token_ids;
    std::vector<uint8_t> qsa_chunks_flat;  // empty when streaming on_qsa_chunk callback is used
    std::string error;
};

inline bool delta_v2_is_cancelled(const std::atomic<bool>* c1, const std::atomic<bool>* c2,
                                  int64_t deadline_steady_ns = 0) noexcept {
    if ((c1 && c1->load(std::memory_order_acquire)) || (c2 && c2->load(std::memory_order_acquire))) {
        return true;
    }
    if (deadline_steady_ns > 0 &&
        std::chrono::steady_clock::now().time_since_epoch().count() >= deadline_steady_ns) {
        return true;
    }
    return false;
}

inline bool delta_v2_validate_slot_geometry(const PingPongGdnSlotHeader& h) noexcept {
    if (h.slot_bytes < kDeltaV2SlotHeaderBytes * 2 || (h.slot_bytes % kDeltaV2AlignBytes) != 0) return false;
    if ((h.tokens_bytes % sizeof(int32_t)) != 0) return false;
    if (h.total_payload_bytes > h.slot_bytes - kDeltaV2SlotHeaderBytes) return false;
    if ((h.slot_flags & ~kSlotFlagsKnownMask) != 0u) return false;
    const bool lz4_slot = (h.slot_flags & kFlagLz4Compressed) != 0u;
    if (!lz4_slot) {
        if ((h.slot_flags & kFlagLz4Fp32Shuffle) != 0u) return false;
        if (h.gdn_payload_bytes > h.total_payload_bytes) return false;
        uint64_t sum = h.gdn_payload_bytes;
        if (h.idx_tail_bytes > h.total_payload_bytes - sum) return false;
        sum += h.idx_tail_bytes;
        if (h.qsa_tail_bytes > h.total_payload_bytes - sum) return false;
        sum += h.qsa_tail_bytes;
        if (h.tokens_bytes != h.total_payload_bytes - sum) return false;
    } else {
        if (h.total_payload_bytes == 0u) return false;
        constexpr uint64_t kMaxUncompressedSlotBytes = uint64_t(4) << 30;
        uint64_t sum = h.gdn_payload_bytes;
        if (sum > kMaxUncompressedSlotBytes) return false;
        if (h.idx_tail_bytes > kMaxUncompressedSlotBytes - sum) return false;
        sum += h.idx_tail_bytes;
        if (h.qsa_tail_bytes > kMaxUncompressedSlotBytes - sum) return false;
        sum += h.qsa_tail_bytes;
        if (h.tokens_bytes > kMaxUncompressedSlotBytes - sum) return false;
        sum += h.tokens_bytes;
        if (sum == 0u) return false;
    }
    if (h.committed_qsa_chunks > 0) {
        constexpr uint64_t kMaxQsaChunkBytes = uint64_t(64) << 20;
        if (h.qsa_chunk_bytes == 0 || (h.qsa_chunk_bytes % kDeltaV2AlignBytes) != 0 ||
            h.qsa_chunk_bytes > kMaxQsaChunkBytes) {
            return false;
        }
        if (h.committed_qsa_chunks > (UINT64_MAX - kDeltaV2SlotHeaderBytes) / h.qsa_chunk_bytes) {
            return false;
        }
        if ((h.slot_flags & kFlagQsaLz4Framed) != 0u) {
            if (h.committed_qsa_file_bytes < kDeltaV2SlotHeaderBytes ||
                (h.committed_qsa_file_bytes % kDeltaV2AlignBytes) != 0u) {
                return false;
            }
        }
    }
    return true;
}

/// Append delta 64-tok QSA chunks (O_DIRECT) and commit Ping-Pong GDN+tail Slot (commit_seq & 1).
inline DeltaV2CommitResult nvme_delta_v2_commit(const DeltaV2CommitRequest& req) {
    DeltaV2CommitResult res;
#if defined(_WIN32)
    res.error = "nvme_delta_v2 requires POSIX O_DIRECT";
    return res;
#else
    if (req.base_path_prefix.empty() || req.commit_seq == 0) {
        res.error = "nvme_delta_v2_commit: invalid prefix or commit_seq";
        return res;
    }
    constexpr uint64_t kMaxCommitQsaChunkBytes = uint64_t(64) << 20;
    if (req.qsa_chunk_bytes == 0 || (req.qsa_chunk_bytes % kDeltaV2AlignBytes) != 0 ||
        req.qsa_chunk_bytes > kMaxCommitQsaChunkBytes) {
        res.error = "nvme_delta_v2_commit: qsa_chunk_bytes must be 4 KiB aligned and <= 64 MiB";
        return res;
    }
    if (req.slot_bytes < kDeltaV2SlotHeaderBytes * 2 || (req.slot_bytes % kDeltaV2AlignBytes) != 0) {
        res.error = "nvme_delta_v2_commit: slot_bytes must be 4 KiB aligned";
        return res;
    }
    if ((req.gdn_payload_bytes > 0 && req.gdn_payload == nullptr) ||
        (req.idx_tail_bytes > 0 && req.idx_tail == nullptr) ||
        (req.qsa_tail_bytes > 0 && req.qsa_tail == nullptr) ||
        (req.token_count > 0 && req.token_ids == nullptr)) {
        res.error = "nvme_delta_v2_commit: non-zero payload section with null pointer";
        return res;
    }
    if (req.token_count > (SIZE_MAX / sizeof(int32_t))) {
        res.error = "nvme_delta_v2_commit: token_count overflow";
        return res;
    }
    const size_t tokens_bytes = req.token_count * sizeof(int32_t);
    const uint64_t total_uncompressed =
        uint64_t(req.gdn_payload_bytes) + uint64_t(req.idx_tail_bytes) +
        uint64_t(req.qsa_tail_bytes) + uint64_t(tokens_bytes);
    const bool lz4_active = (req.lz4_override > 0) || (req.lz4_override < 0 && nvme_lz4_enabled());

    // Opt-in STRATA_NVME_LZ4=1: pre-compress Ping-Pong slot payload with AVX2 FP32 byte-plane shuffle +
    // RFC LZ4 streaming blocks (auto-bypasses to raw with 0% expansion when compressed >= 92% of raw).
    bool slot_use_lz4 = false;
    bool slot_used_fp32_shuffle = false;
    std::vector<uint8_t> compressed_slot_payload;
    uint64_t total_payload = total_uncompressed;
    if (lz4_active && total_uncompressed >= kNvmeLz4MinCompressBytes) {
        const uint32_t gdn_magic = (req.gdn_payload_bytes >= 4u && req.gdn_payload != nullptr)
            ? nvme_lz4_detail::load_u32_le(req.gdn_payload)
            : 0u;
        const bool gdn_already_compressed = gdn_is_lossless_blob_magic(gdn_magic);
        const NvmeLz4Filter gdn_filter = gdn_already_compressed ? NvmeLz4Filter::None : NvmeLz4Filter::Fp32ByteShuffle;
        const NvmeLz4SectionRef secs[4] = {
            {req.gdn_payload, req.gdn_payload_bytes, gdn_filter},
            {req.idx_tail, req.idx_tail_bytes, NvmeLz4Filter::None},
            {req.qsa_tail, req.qsa_tail_bytes, NvmeLz4Filter::None},
            {reinterpret_cast<const uint8_t*>(req.token_ids), tokens_bytes, NvmeLz4Filter::Fp32ByteShuffle},
        };
        const auto cres = nvme_lz4_compress_sections(
            secs, 4, compressed_slot_payload, kNvmeLz4DefaultBlockBytes,
            req.lz4_threads, kNvmeLz4BypassThresholdPct, /*compute_body_crc=*/false);
        if (cres.ok && !cres.bypassed && !compressed_slot_payload.empty() &&
            compressed_slot_payload.size() < total_uncompressed) {
            slot_use_lz4 = true;
            slot_used_fp32_shuffle = (req.gdn_payload_bytes >= 128u && gdn_filter == NvmeLz4Filter::Fp32ByteShuffle) ||
                                     (tokens_bytes >= 128u);
            total_payload = compressed_slot_payload.size();
        }
    }
    res.gdn_lz4_compressed = slot_use_lz4;
    res.gdn_uncompressed_bytes = total_uncompressed;
    res.gdn_compressed_bytes = total_payload;

    if (total_payload > req.slot_bytes - kDeltaV2SlotHeaderBytes ||
        total_payload > static_cast<uint64_t>(SIZE_MAX - kDeltaV2AlignBytes)) {
        res.error = "nvme_delta_v2_commit: GDN+tail payload exceeds ping-pong slot size";
        return res;
    }
    const uint64_t aligned_payload = delta_v2_detail::align_up_4k(static_cast<size_t>(total_payload));
    if (aligned_payload > req.slot_bytes - kDeltaV2SlotHeaderBytes) {
        res.error = "nvme_delta_v2_commit: GDN+tail payload exceeds ping-pong slot size";
        return res;
    }
    const uint64_t slot_write_bytes = kDeltaV2SlotHeaderBytes + aligned_payload;

    delta_v2_detail::ScopedShardLock shard_lk(req.shard_lock_path);

    const std::string qsa_path = req.base_path_prefix + ".qsa.delta";
    const std::string gdn_path = req.base_path_prefix + ".gdn.slots";

    // Discover existing .gdn.slots stride and both valid Ping-Pong slot headers ONCE before Step 1.
    // Shared by both running_qsa_crc recovery and Step 2 atomic resize preservation so resized files
    // (eff_slot_bytes != req.slot_bytes) never miss Slot 1 or corrupt running_qsa_crc.
    uint64_t existing_slot_bytes = 0;
    bool slot_valid[2] = {false, false};
    uint64_t slot_off_found[2] = {0, 0};
    PingPongGdnSlotHeader slot_hdr_found[2]{};
    {
        struct stat est{};
        if (::stat(gdn_path.c_str(), &est) == 0 && static_cast<uint64_t>(est.st_size) >= kDeltaV2SlotHeaderBytes * 2) {
            const uint64_t fsz = static_cast<uint64_t>(est.st_size);
            bool ro_direct = false;
            int ro_fd = delta_v2_detail::open_odirect_ro(gdn_path, ro_direct);
            if (ro_fd >= 0) {
                if (delta_v2_detail::verify_fd_inode_matches_path(ro_fd, gdn_path)) {
                    delta_v2_detail::Aligned4KBuf hb(kDeltaV2SlotHeaderBytes);
                    std::string perr;
                    auto try_read_slot = [&](uint32_t si, uint64_t off) -> bool {
                        if (!hb.ptr || off + kDeltaV2SlotHeaderBytes > fsz) return false;
                        if (!delta_v2_detail::pread_all(ro_fd, hb.ptr, kDeltaV2SlotHeaderBytes, off, perr)) return false;
                        PingPongGdnSlotHeader h0{};
                        std::memcpy(&h0, hb.ptr, sizeof(h0));
                        const uint32_t scrc = h0.header_crc32c;
                        h0.header_crc32c = 0;
                        if (delta_v2_detail::is_valid_gdn_magic_ver(h0) && h0.commit_seq > 0 &&
                            delta_v2_detail::crc32c(&h0, delta_v2_detail::gdn_header_crc_size(h0)) == scrc &&
                            delta_v2_validate_slot_geometry(h0)) {
                            h0.header_crc32c = scrc;
                            if (existing_slot_bytes == 0) existing_slot_bytes = h0.slot_bytes;
                            slot_valid[si] = true;
                            slot_off_found[si] = off;
                            slot_hdr_found[si] = h0;
                            return true;
                        }
                        return false;
                    };
                    (void) try_read_slot(0, 0);
                    const uint64_t half = fsz / 2ULL;
                    std::array<uint64_t, 6> s1_cands = {
                        existing_slot_bytes,
                        (half >= kDeltaV2SlotHeaderBytes * 2 && (half % kDeltaV2AlignBytes) == 0) ? half : 0ULL,
                        req.slot_bytes,
                        kDeltaV3PingPongSlotDef,
                        kDeltaV2PingPongSlotDef,
#ifdef STRATA_Q4_OPT
                        kDeltaV2LegacyPingPongSlotDef
#else
                        0ULL
#endif
                    };
                    for (size_t ci = 0; ci < s1_cands.size() && !slot_valid[1]; ++ci) {
                        const uint64_t cand = s1_cands[ci];
                        if (cand < kDeltaV2SlotHeaderBytes * 2 || (cand % kDeltaV2AlignBytes) != 0) continue;
                        bool dup = false;
                        for (size_t pi = 0; pi < ci; ++pi) {
                            if (s1_cands[pi] == cand) { dup = true; break; }
                        }
                        if (dup) continue;
                        (void) try_read_slot(1, cand);
                    }
                }
                ::close(ro_fd);
            }
            if (existing_slot_bytes == 0 && (fsz % (2ULL * kDeltaV2AlignBytes)) == 0) {
                existing_slot_bytes = fsz / 2ULL;
            }
        }
    }

    // Choose surviving previous valid slot for atomic resize preservation (preferring slot_idx ^ 1).
    const uint32_t target_slot_idx = static_cast<uint32_t>(req.commit_seq & 1ULL);
    bool prev_valid = false;
    uint64_t prev_off = 0;
    PingPongGdnSlotHeader prev_hdr{};
    for (uint32_t si = 0; si < 2; ++si) {
        if (!slot_valid[si]) continue;
        const bool is_other = (static_cast<uint32_t>(slot_hdr_found[si].commit_seq & 1ULL) != target_slot_idx);
        const bool prev_is_other = prev_valid && (static_cast<uint32_t>(prev_hdr.commit_seq & 1ULL) != target_slot_idx);
        if (!prev_valid || (is_other && !prev_is_other) ||
            (is_other == prev_is_other && slot_hdr_found[si].commit_seq > prev_hdr.commit_seq)) {
            prev_valid = true;
            prev_off = slot_off_found[si];
            prev_hdr = slot_hdr_found[si];
        }
    }

    // Recover running CRC32C and LZ4-framed .qsa.delta append cursor of already_committed_chunks
    // from discovered slots. Fail CLOSED if already_committed_chunks > 0 and no matching prior slot
    // header can supply the seed CRC (or LZ4-framed file cursor).
    uint32_t running_qsa_crc = req.has_prev_qsa_crc32c ? req.prev_qsa_crc32c : 0u;
    bool prev_qsa_lz4_framed = false;
    uint64_t prev_qsa_file_cursor = 0;
    if (req.already_committed_chunks > 0) {
        bool recovered_prev = false;
        uint64_t best_seq = 0;
        for (uint32_t si = 0; si < 2; ++si) {
            if (!slot_valid[si]) continue;
            const auto& ph = slot_hdr_found[si];
            if (ph.committed_qsa_chunks == req.already_committed_chunks &&
                ph.qsa_chunk_bytes == req.qsa_chunk_bytes &&
                ph.model_fp == req.model_fp &&
                ph.config_fp == req.config_fp &&
                ph.session_key == req.session_key &&
                (!recovered_prev || ph.commit_seq >= best_seq)) {
                best_seq = ph.commit_seq;
                if (!req.has_prev_qsa_crc32c) running_qsa_crc = ph.qsa_crc32c;
                prev_qsa_lz4_framed = (ph.slot_flags & kFlagQsaLz4Framed) != 0u;
                prev_qsa_file_cursor = ph.committed_qsa_file_bytes;
                recovered_prev = true;
            }
        }
        if (!req.has_prev_qsa_crc32c && !recovered_prev) {
            res.error = "nvme_delta_v2_commit: failed to recover prior qsa_crc32c for already_committed_chunks";
            return res;
        }
    }

    // Step 1: Append ONLY new 64-tok QSA (+ pooled in V3) chunks [already_committed_chunks .. end) via O_DIRECT
    // in coalesced 4 MiB batches, preceded by a 4 KiB-aligned QsaDeltaFileHeader at offset 0.
    // When STRATA_NVME_LZ4=1 and batches compress < 92%, emits 4 KiB-aligned LZ4 batch frames;
    // incompressible payloads auto-bypass cleanly to legacy raw format (0% expansion).
    uint64_t total_chunks = req.already_committed_chunks;
    bool qsa_use_lz4_framed = false;
    uint64_t qsa_file_cursor = 0;
    const bool use_streaming = static_cast<bool>(req.pack_delta_chunk) && req.delta_chunk_count > 0;
    const uint64_t n_new_chunks = use_streaming
        ? req.delta_chunk_count
        : (req.delta_qsa_chunks ? static_cast<uint64_t>(req.delta_qsa_chunks->size()) : 0ULL);
    if (n_new_chunks > 0) {
        bool qsa_direct = false;
        int qfd = delta_v2_detail::open_odirect_rw(qsa_path, true, qsa_direct);
        if (qfd < 0) {
            res.error = std::string("nvme_delta_v2_commit open qsa.delta failed: ") + std::strerror(errno);
            return res;
        }
        res.used_direct = qsa_direct;

        delta_v2_detail::Aligned4KBuf qhdr_buf(kDeltaV2SlotHeaderBytes);
        if (!qhdr_buf.ptr) {
            ::close(qfd);
            res.error = "nvme_delta_v2_commit: aligned QSA header alloc failed";
            return res;
        }

        auto write_qsa_file_header = [&](bool with_lz4_flag) -> bool {
            std::memset(qhdr_buf.ptr, 0, kDeltaV2SlotHeaderBytes);
            QsaDeltaFileHeader qh{};
            std::memcpy(qh.magic, req.use_v3 ? "STRQSA03" : "STRQSA02", 8);
            qh.version = req.use_v3 ? 3u : 2u;
            qh.flags = req.qsa_flags | (with_lz4_flag ? kFlagLz4Compressed : 0u);
            qh.qsa_chunk_bytes = req.qsa_chunk_bytes;
            qh.model_fp = req.model_fp;
            qh.config_fp = req.config_fp;
            qh.session_key = req.session_key;
            qh.prefix64_hash64 = req.use_v3 ? req.prefix64_hash64 : 0ULL;
            qh.idx_block = req.use_v3 ? req.idx_block : 0u;
            qh.v3_flags = req.use_v3 ? req.v3_flags : 0u;
            qh.header_crc32c = 0;
            qh.header_crc32c = delta_v2_detail::crc32c(&qh, delta_v2_detail::qsa_header_crc_size(qh));
            std::memcpy(qhdr_buf.ptr, &qh, sizeof(qh));
            if (!delta_v2_detail::pwrite_all(qfd, qhdr_buf.ptr, kDeltaV2SlotHeaderBytes, 0, res.error)) {
                return false;
            }
            res.bytes_written_qsa += kDeltaV2SlotHeaderBytes;
            return true;
        };

        bool qsa_hdr_written = false;
        if (req.already_committed_chunks == 0) {
            if (!lz4_active) {
                if (!write_qsa_file_header(false)) {
                    ::close(qfd);
                    return res;
                }
                qsa_hdr_written = true;
            }
        } else {
            if (req.already_committed_chunks > (UINT64_MAX - kDeltaV2SlotHeaderBytes) / req.qsa_chunk_bytes) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: qsa.delta offset overflow";
                return res;
            }
            struct stat qst{};
            if (::fstat(qfd, &qst) != 0 || !delta_v2_detail::verify_fd_inode_matches_path(qfd, qsa_path) ||
                static_cast<uint64_t>(qst.st_size) < kDeltaV2SlotHeaderBytes) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: existing qsa.delta truncated or inode mismatch";
                return res;
            }
            if (!delta_v2_detail::pread_all(qfd, qhdr_buf.ptr, kDeltaV2SlotHeaderBytes, 0, res.error)) {
                ::close(qfd);
                return res;
            }
            QsaDeltaFileHeader qh{};
            std::memcpy(&qh, qhdr_buf.ptr, sizeof(qh));
            const uint32_t saved_qcrc = qh.header_crc32c;
            qh.header_crc32c = 0;
            if (!delta_v2_detail::is_valid_qsa_magic_ver(qh) ||
                delta_v2_detail::crc32c(&qh, delta_v2_detail::qsa_header_crc_size(qh)) != saved_qcrc ||
                qh.qsa_chunk_bytes != req.qsa_chunk_bytes ||
                qh.model_fp != req.model_fp || qh.config_fp != req.config_fp ||
                qh.session_key != req.session_key ||
                (req.use_v3 && qh.version == 3u &&
                 (qh.flags & ~kFlagLz4Compressed) != (req.qsa_flags & ~kFlagLz4Compressed))) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: existing qsa.delta header integrity/key mismatch";
                return res;
            }
            qsa_use_lz4_framed = (qh.flags & kFlagLz4Compressed) != 0u;
            if (qsa_use_lz4_framed) {
                if (!prev_qsa_lz4_framed || prev_qsa_file_cursor < kDeltaV2SlotHeaderBytes ||
                    (prev_qsa_file_cursor % kDeltaV2AlignBytes) != 0u ||
                    static_cast<uint64_t>(qst.st_size) < prev_qsa_file_cursor) {
                    ::close(qfd);
                    res.error = "nvme_delta_v2_commit: existing LZ4 qsa.delta cursor unrecoverable or truncated";
                    return res;
                }
                qsa_file_cursor = prev_qsa_file_cursor;
            } else {
                const uint64_t need_qsa_sz = kDeltaV2SlotHeaderBytes + req.already_committed_chunks * req.qsa_chunk_bytes;
                if (static_cast<uint64_t>(qst.st_size) < need_qsa_sz) {
                    ::close(qfd);
                    res.error = "nvme_delta_v2_commit: existing qsa.delta truncated below committed_chunks";
                    return res;
                }
            }
            qsa_hdr_written = true;
        }

        const size_t chunk_sz = static_cast<size_t>(req.qsa_chunk_bytes);
        const size_t chunks_per_batch = std::max<size_t>(1, (size_t(4) << 20) / chunk_sz);
        const size_t batch_cap_bytes = chunks_per_batch * chunk_sz;
        delta_v2_detail::Aligned4KBuf batch_buf(batch_cap_bytes);
        if (!batch_buf.ptr) {
            ::close(qfd);
            res.error = "nvme_delta_v2_commit: aligned 4 MiB QSA batch alloc failed";
            return res;
        }

        delta_v2_detail::Aligned4KBuf frame_buf;
        std::vector<uint8_t> qsa_comp;

        uint64_t written_chunks = 0;
        while (written_chunks < n_new_chunks) {
            if (delta_v2_is_cancelled(req.cancel, req.cancel2, req.deadline_steady_ns)) {
                ::close(qfd);
                res.cancelled = true;
                res.error = "cancelled";
                return res;
            }
            const size_t cur_batch = static_cast<size_t>(
                std::min<uint64_t>(chunks_per_batch, n_new_chunks - written_chunks));
            const size_t batch_bytes = cur_batch * chunk_sz;
            const uint64_t batch_first_ci = req.already_committed_chunks + written_chunks;
            for (size_t bi = 0; bi < cur_batch; ++bi) {
                const uint64_t rel_i = written_chunks + bi;
                const uint64_t abs_ci = req.already_committed_chunks + rel_i;
                uint8_t* dst = batch_buf.ptr + bi * chunk_sz;
                if (use_streaming) {
                    std::memset(dst, 0, chunk_sz);
                    if (!req.pack_delta_chunk(abs_ci, dst, chunk_sz)) {
                        ::close(qfd);
                        res.error = "nvme_delta_v2_commit: pack_delta_chunk callback failed";
                        return res;
                    }
                } else {
                    const uint8_t* src_chunk = (*req.delta_qsa_chunks)[static_cast<size_t>(rel_i)];
                    if (!src_chunk) {
                        ::close(qfd);
                        res.error = "nvme_delta_v2_commit: null delta QSA chunk pointer";
                        return res;
                    }
                    std::memcpy(dst, src_chunk, chunk_sz);
                }
            }

            const bool try_compress_batch = lz4_active && (!qsa_hdr_written || qsa_use_lz4_framed);
            bool batch_compressed = false;
            size_t comp_frame_bytes = 0;
            if (try_compress_batch) {
                const auto qres = nvme_lz4_compress(
                    batch_buf.ptr, batch_bytes, qsa_comp, NvmeLz4Filter::None,
                    kNvmeLz4DefaultBlockBytes, req.lz4_threads, kNvmeLz4BypassThresholdPct,
                    /*compute_body_crc=*/false);
                if (qres.ok && !qres.bypassed && !qsa_comp.empty()) {
                    const size_t fsz = delta_v2_detail::align_up_4k(sizeof(QsaLz4BatchHeader) + qsa_comp.size());
                    if (fsz < (batch_bytes * kNvmeLz4BypassThresholdPct) / 100ULL) {
                        batch_compressed = true;
                        comp_frame_bytes = fsz;
                    }
                }
            }

            if (!qsa_hdr_written) {
                // First batch of a brand-new .qsa.delta: auto-bypass to legacy raw file (0% expansion)
                // when incompressible, otherwise emit LZ4-framed header + frames.
                qsa_use_lz4_framed = batch_compressed;
                if (!write_qsa_file_header(qsa_use_lz4_framed)) {
                    ::close(qfd);
                    return res;
                }
                qsa_file_cursor = kDeltaV2SlotHeaderBytes;
                qsa_hdr_written = true;
            }

            if (!qsa_use_lz4_framed) {
                const uint64_t file_off = kDeltaV2SlotHeaderBytes + batch_first_ci * req.qsa_chunk_bytes;
                if (!delta_v2_detail::pwrite_all(qfd, batch_buf.ptr, batch_bytes, file_off, res.error)) {
                    ::close(qfd);
                    return res;
                }
                res.bytes_written_qsa += batch_bytes;
                res.qsa_uncompressed_bytes += batch_bytes;
                res.qsa_compressed_bytes += batch_bytes;
            } else {
                const uint8_t* pay_ptr = batch_compressed ? qsa_comp.data() : batch_buf.ptr;
                const size_t pay_len = batch_compressed ? qsa_comp.size() : batch_bytes;
                const size_t frame_len = batch_compressed
                    ? comp_frame_bytes
                    : delta_v2_detail::align_up_4k(sizeof(QsaLz4BatchHeader) + pay_len);
                if (frame_buf.cap < frame_len) {
                    if (!frame_buf.alloc(frame_len)) {
                        ::close(qfd);
                        res.error = "nvme_delta_v2_commit: aligned LZ4 QSA frame alloc failed";
                        return res;
                    }
                }
                std::memset(frame_buf.ptr, 0, frame_len);
                std::memcpy(frame_buf.ptr + sizeof(QsaLz4BatchHeader), pay_ptr, pay_len);

                QsaLz4BatchHeader bh{};
                bh.magic = kQsaLz4BatchMagic;
                bh.flags = batch_compressed ? kFlagLz4Compressed : 0u;
                bh.first_chunk_idx = batch_first_ci;
                bh.chunk_count = static_cast<uint32_t>(cur_batch);
                bh.chunk_bytes = static_cast<uint32_t>(req.qsa_chunk_bytes);
                bh.raw_bytes = static_cast<uint32_t>(batch_bytes);
                bh.stored_bytes = static_cast<uint32_t>(pay_len);
                bh.frame_bytes = static_cast<uint32_t>(frame_len);
                bh.payload_crc32c = delta_v2_detail::crc32c(pay_ptr, pay_len);
                bh.raw_crc32c = delta_v2_detail::crc32c(batch_buf.ptr, batch_bytes);
                bh.header_crc32c = 0u;
                bh.header_crc32c = delta_v2_detail::crc32c(&bh, sizeof(bh));
                std::memcpy(frame_buf.ptr, &bh, sizeof(bh));

                if (!delta_v2_detail::pwrite_all(qfd, frame_buf.ptr, frame_len, qsa_file_cursor, res.error)) {
                    ::close(qfd);
                    return res;
                }
                qsa_file_cursor += frame_len;
                res.bytes_written_qsa += frame_len;
                res.qsa_uncompressed_bytes += batch_bytes;
                res.qsa_compressed_bytes += frame_len;
                if (batch_compressed) res.qsa_lz4_compressed = true;
            }

            running_qsa_crc = delta_v2_detail::crc32c_update(running_qsa_crc, batch_buf.ptr, batch_bytes);
            res.qsa_chunks_appended += cur_batch;
            total_chunks += cur_batch;
            written_chunks += cur_batch;
            strata::core::progress_beat();  // #9000: write-progress beat on every <= 4 MiB batch.
        }
        if (req.already_committed_chunks == 0) {
            const uint64_t qsa_exact = qsa_use_lz4_framed
                ? qsa_file_cursor
                : (kDeltaV2SlotHeaderBytes + total_chunks * req.qsa_chunk_bytes);
            if (::ftruncate(qfd, static_cast<off_t>(qsa_exact)) != 0) {
                res.error = std::string("nvme_delta_v2_commit ftruncate qsa.delta failed: ") + std::strerror(errno);
                ::close(qfd);
                return res;
            }
        }
        if (req.durable && ::fdatasync(qfd) != 0) {
            res.error = std::string("nvme_delta_v2_commit fdatasync qsa.delta failed: ") + std::strerror(errno);
            ::close(qfd);
            return res;
        }
        ::close(qfd);
    } else if (req.already_committed_chunks > 0) {
        if (req.already_committed_chunks > (UINT64_MAX - kDeltaV2SlotHeaderBytes) / req.qsa_chunk_bytes) {
            res.error = "nvme_delta_v2_commit: qsa.delta offset overflow";
            return res;
        }
        struct stat qst{};
        const uint64_t need_qsa_sz = prev_qsa_lz4_framed
            ? prev_qsa_file_cursor
            : (kDeltaV2SlotHeaderBytes + req.already_committed_chunks * req.qsa_chunk_bytes);
        if (need_qsa_sz < kDeltaV2SlotHeaderBytes || ::stat(qsa_path.c_str(), &qst) != 0 ||
            static_cast<uint64_t>(qst.st_size) < need_qsa_sz) {
            res.error = "nvme_delta_v2_commit: existing qsa.delta truncated below committed_chunks";
            return res;
        }
        if (prev_qsa_lz4_framed) {
            qsa_use_lz4_framed = true;
            qsa_file_cursor = prev_qsa_file_cursor;
        }
    }

    if (delta_v2_is_cancelled(req.cancel, req.cancel2, req.deadline_steady_ns)) {
        res.cancelled = true;
        res.error = "cancelled";
        return res;
    }

    // Step 2: Keep slot_bytes fixed per .gdn.slots file using the stride discovered above;
    // on atomic resize, preserve the surviving previous valid slot ((n-1) & 1) at the new stride.
    const bool need_atomic_resize = (existing_slot_bytes > 0 && slot_write_bytes > existing_slot_bytes);
    uint64_t eff_slot_bytes = req.slot_bytes;
    if (existing_slot_bytes >= kDeltaV2SlotHeaderBytes * 2) {
        if (!need_atomic_resize) {
            eff_slot_bytes = existing_slot_bytes;
        } else {
            const uint64_t grown = delta_v2_detail::align_up_4k(static_cast<size_t>(slot_write_bytes) + (size_t(1) << 20));
            eff_slot_bytes = std::max<uint64_t>(req.slot_bytes, grown);
        }
    }

    const std::string target_gdn_path = need_atomic_resize
        ? (gdn_path + ".resize." + std::to_string(::getpid()) + ".tmp")
        : gdn_path;
    if (need_atomic_resize) (void) ::unlink(target_gdn_path.c_str());

    bool gdn_direct = false;
    int gfd = delta_v2_detail::open_odirect_rw(target_gdn_path, true, gdn_direct);
    if (gfd < 0) {
        res.error = std::string("nvme_delta_v2_commit open gdn.slots failed: ") + std::strerror(errno);
        return res;
    }
    res.used_direct = res.used_direct || gdn_direct;

    auto cleanup_tmp_on_fail = [&]() {
        if (gfd >= 0) { ::close(gfd); gfd = -1; }
        if (need_atomic_resize) (void) ::unlink(target_gdn_path.c_str());
    };

    // Ensure pre-allocated 2 * eff_slot_bytes file size once.
    struct stat st{};
    const uint64_t total_slots_bytes = eff_slot_bytes * 2ULL;
    if (::fstat(gfd, &st) == 0 && static_cast<uint64_t>(st.st_size) != total_slots_bytes) {
        if (need_atomic_resize || static_cast<uint64_t>(st.st_size) < total_slots_bytes) {
            if (::ftruncate(gfd, static_cast<off_t>(total_slots_bytes)) != 0) {
                cleanup_tmp_on_fail();
                res.error = std::string("nvme_delta_v2_commit ftruncate failed: ") + std::strerror(errno);
                return res;
            }
        }
    }

    const uint32_t slot_idx = static_cast<uint32_t>(req.commit_seq & 1ULL);
    const uint64_t slot_off = uint64_t(slot_idx) * eff_slot_bytes;

    // On atomic resize, preserve the surviving previous valid slot in the resized file
    // so rollback to Slot ((n-1) & 1) continues to work if a later write or slot is corrupted.
    if (need_atomic_resize && prev_valid) {
        const uint32_t prev_slot_idx = static_cast<uint32_t>(prev_hdr.commit_seq & 1ULL);
        if (prev_slot_idx != slot_idx &&
            kDeltaV2SlotHeaderBytes + prev_hdr.total_payload_bytes <= eff_slot_bytes) {
            bool ro_direct = false;
            int old_fd = delta_v2_detail::open_odirect_ro(gdn_path, ro_direct);
            if (old_fd >= 0) {
                const size_t prev_pay_aligned = delta_v2_detail::align_up_4k(static_cast<size_t>(prev_hdr.total_payload_bytes));
                const size_t prev_total_aligned = kDeltaV2SlotHeaderBytes + prev_pay_aligned;
                delta_v2_detail::Aligned4KBuf pcopy(prev_total_aligned);
                std::string perr;
                if (pcopy.ptr) {
                    std::memset(pcopy.ptr, 0, prev_total_aligned);
                    bool read_ok = (prev_pay_aligned == 0) ||
                        delta_v2_detail::pread_all(old_fd, pcopy.ptr + kDeltaV2SlotHeaderBytes,
                                                   prev_pay_aligned, prev_off + kDeltaV2SlotHeaderBytes, perr);
                    if (read_ok) {
                        const uint32_t calc_pcrc = prev_hdr.total_payload_bytes > 0
                            ? delta_v2_detail::crc32c(pcopy.ptr + kDeltaV2SlotHeaderBytes,
                                                      static_cast<size_t>(prev_hdr.total_payload_bytes))
                            : delta_v2_detail::crc32c(nullptr, 0);
                        if (calc_pcrc == prev_hdr.payload_crc32c) {
                            PingPongGdnSlotHeader updated_prev = prev_hdr;
                            updated_prev.slot_bytes = eff_slot_bytes;
                            std::memset(updated_prev.reserved_v3, 0, sizeof(updated_prev.reserved_v3));
                            updated_prev.header_crc32c = 0;
                            updated_prev.header_crc32c = delta_v2_detail::crc32c(
                                &updated_prev, delta_v2_detail::gdn_header_crc_size(updated_prev));
                            std::memcpy(pcopy.ptr, &updated_prev, sizeof(updated_prev));
                            const uint64_t prev_dst_off = uint64_t(prev_slot_idx) * eff_slot_bytes;
                            constexpr size_t kCopyStep = size_t(4) << 20;
                            for (size_t coff = 0; coff < prev_total_aligned; coff += kCopyStep) {
                                if (delta_v2_is_cancelled(req.cancel, req.cancel2, req.deadline_steady_ns)) {
                                    ::close(old_fd);
                                    cleanup_tmp_on_fail();
                                    res.cancelled = true;
                                    res.error = "cancelled";
                                    return res;
                                }
                                const size_t cchunk = std::min<size_t>(kCopyStep, prev_total_aligned - coff);
                                if (!delta_v2_detail::pwrite_all(gfd, pcopy.ptr + coff, cchunk,
                                                                 prev_dst_off + coff, perr)) {
                                    ::close(old_fd);
                                    cleanup_tmp_on_fail();
                                    res.error = "nvme_delta_v2_commit: resize prev-slot preserve failed: " + perr;
                                    return res;
                                }
                                strata::core::progress_beat();
                            }
                        }
                    }
                }
                ::close(old_fd);
            }
        }
    }

    delta_v2_detail::Aligned4KBuf slot_buf(static_cast<size_t>(slot_write_bytes));
    if (!slot_buf.ptr) {
        cleanup_tmp_on_fail();
        res.error = "nvme_delta_v2_commit: aligned ping-pong buffer alloc failed";
        return res;
    }
    std::memset(slot_buf.ptr, 0, static_cast<size_t>(slot_write_bytes));

    // Pack payload right after 4 KiB header (compressed stream when slot_use_lz4, else raw 4 sections)
    if (slot_use_lz4) {
        std::memcpy(slot_buf.ptr + kDeltaV2SlotHeaderBytes, compressed_slot_payload.data(),
                    compressed_slot_payload.size());
    } else {
        size_t pay_at = kDeltaV2SlotHeaderBytes;
        if (req.gdn_payload_bytes && req.gdn_payload) {
            std::memcpy(slot_buf.ptr + pay_at, req.gdn_payload, req.gdn_payload_bytes);
            pay_at += req.gdn_payload_bytes;
        }
        if (req.idx_tail_bytes && req.idx_tail) {
            std::memcpy(slot_buf.ptr + pay_at, req.idx_tail, req.idx_tail_bytes);
            pay_at += req.idx_tail_bytes;
        }
        if (req.qsa_tail_bytes && req.qsa_tail) {
            std::memcpy(slot_buf.ptr + pay_at, req.qsa_tail, req.qsa_tail_bytes);
            pay_at += req.qsa_tail_bytes;
        }
        if (tokens_bytes && req.token_ids) {
            std::memcpy(slot_buf.ptr + pay_at, req.token_ids, tokens_bytes);
            pay_at += tokens_bytes;
        }
    }

    PingPongGdnSlotHeader hdr{};
    std::memcpy(hdr.magic, req.use_v3 ? "STRGDN03" : "STRGDN02", 8);
    hdr.version = req.use_v3 ? 3u : 2u;
    hdr.gdn_mode = static_cast<uint32_t>(req.gdn_mode);
    hdr.commit_seq = req.commit_seq;
    hdr.t_leaf = req.t_leaf;
    hdr.committed_qsa_chunks = total_chunks;
    hdr.qsa_chunk_bytes = req.qsa_chunk_bytes;
    hdr.model_fp = req.model_fp;
    hdr.config_fp = req.config_fp;
    hdr.gdn_payload_bytes = req.gdn_payload_bytes;
    hdr.idx_tail_bytes = req.idx_tail_bytes;
    hdr.qsa_tail_bytes = req.qsa_tail_bytes;
    hdr.tokens_bytes = tokens_bytes;
    hdr.total_payload_bytes = total_payload;
    hdr.slot_bytes = eff_slot_bytes;
    hdr.session_key = req.session_key;
    hdr.parent_base_key = req.parent_base_key;
    hdr.qsa_crc32c = running_qsa_crc;
    hdr.payload_crc32c = delta_v2_detail::crc32c(slot_buf.ptr + kDeltaV2SlotHeaderBytes, static_cast<size_t>(total_payload));
    hdr.slot_flags = (slot_use_lz4 ? (kFlagLz4Compressed | (slot_used_fp32_shuffle ? kFlagLz4Fp32Shuffle : 0u)) : 0u) |
                     (qsa_use_lz4_framed ? kFlagQsaLz4Framed : 0u);
    hdr.prefix64_hash64 = req.use_v3 ? req.prefix64_hash64 : 0ULL;
    hdr.idx_block = req.use_v3 ? req.idx_block : 0u;
    hdr.v3_flags = req.use_v3 ? req.v3_flags : 0u;
    hdr.committed_prefix_hash64 = req.use_v3 ? req.committed_prefix_hash64 : 0ULL;
    hdr.committed_qsa_file_bytes = qsa_use_lz4_framed ? qsa_file_cursor : 0ULL;
    std::memset(hdr.reserved_v3, 0, sizeof(hdr.reserved_v3));
    hdr.header_crc32c = 0;
    hdr.header_crc32c = delta_v2_detail::crc32c(&hdr, delta_v2_detail::gdn_header_crc_size(hdr));
    std::memcpy(slot_buf.ptr, &hdr, sizeof(hdr));

    // Write in bounded 4 MiB chunks checking cancel-on-resume & beating watchdog (#9000)
    constexpr size_t kWriteStep = size_t(4) << 20;
    size_t woff = 0;
    while (woff < slot_write_bytes) {
        if (delta_v2_is_cancelled(req.cancel, req.cancel2, req.deadline_steady_ns)) {
            cleanup_tmp_on_fail();
            res.cancelled = true;
            res.error = "cancelled";
            return res;
        }
        const size_t chunk = std::min<size_t>(kWriteStep, static_cast<size_t>(slot_write_bytes - woff));
        if (!delta_v2_detail::pwrite_all(gfd, slot_buf.ptr + woff, chunk, slot_off + woff, res.error)) {
            cleanup_tmp_on_fail();
            return res;
        }
        woff += chunk;
        res.bytes_written_gdn += chunk;
        strata::core::progress_beat();
    }

    if (req.durable && ::fdatasync(gfd) != 0) {
        res.error = std::string("nvme_delta_v2_commit fdatasync gdn.slots failed: ") + std::strerror(errno);
        cleanup_tmp_on_fail();
        return res;
    }
    ::close(gfd);
    gfd = -1;

    if (need_atomic_resize) {
        if (::rename(target_gdn_path.c_str(), gdn_path.c_str()) != 0) {
            res.error = std::string("nvme_delta_v2_commit rename resized gdn.slots failed: ") + std::strerror(errno);
            (void) ::unlink(target_gdn_path.c_str());
            return res;
        }
        if (req.durable) {
            const std::filesystem::path parent = std::filesystem::path(gdn_path).parent_path();
            if (!parent.empty()) {
                int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
                if (dfd >= 0) { (void) ::fsync(dfd); ::close(dfd); }
            }
        }
    }

    res.ok = true;
    res.slot_written = slot_idx;
    res.qsa_crc32c = running_qsa_crc;
    res.slot_bytes_used = eff_slot_bytes;
    return res;
#endif
}

/// Fast header probe of the newest CRC-valid Ping-Pong slot (under shared shard lock if supplied).
inline bool nvme_delta_v2_probe(const std::string& base_path_prefix,
                                uint64_t expected_model_fp,
                                uint64_t expected_config_fp,
                                const std::array<uint8_t, 32>* expected_session_key,
                                PingPongGdnSlotHeader& out_hdr,
                                std::string& error,
                                uint64_t slot_bytes_hint = kDeltaV2PingPongSlotDef,
                                const std::string& shard_lock_path = "",
                                bool* out_compat_mismatch = nullptr) {
    if (out_compat_mismatch) *out_compat_mismatch = false;
#if defined(_WIN32)
    (void) base_path_prefix; (void) expected_model_fp; (void) expected_config_fp;
    (void) expected_session_key; (void) out_hdr; (void) slot_bytes_hint; (void) shard_lock_path;
    error = "nvme_delta_v2 requires POSIX O_DIRECT";
    return false;
#else
    delta_v2_detail::ScopedShardLock shard_lk(shard_lock_path, true);
    const std::string gdn_path = base_path_prefix + ".gdn.slots";
    bool gdn_direct = false;
    int gfd = delta_v2_detail::open_odirect_ro(gdn_path, gdn_direct);
    if (gfd < 0) {
        error = std::string("nvme_delta_v2_probe open failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(gfd, &st) != 0 || !delta_v2_detail::verify_fd_inode_matches_path(gfd, gdn_path) ||
        static_cast<uint64_t>(st.st_size) < kDeltaV2SlotHeaderBytes * 2) {
        ::close(gfd);
        error = "nvme_delta_v2_probe: gdn.slots too small or inode mismatch";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    delta_v2_detail::Aligned4KBuf hdr_buf(kDeltaV2SlotHeaderBytes);
    if (!hdr_buf.ptr) { ::close(gfd); error = "alloc failed"; return false; }

    PingPongGdnSlotHeader best{};
    bool found = false;
    bool saw_compat_mismatch = false;
    uint64_t observed_stride = 0;
    auto probe_at = [&](uint64_t off) -> bool {
        if (off + kDeltaV2SlotHeaderBytes > file_size) return false;
        std::string perr;
        if (!delta_v2_detail::pread_all(gfd, hdr_buf.ptr, kDeltaV2SlotHeaderBytes, off, perr)) return false;
        PingPongGdnSlotHeader h{};
        std::memcpy(&h, hdr_buf.ptr, sizeof(h));
        if (!delta_v2_detail::is_valid_gdn_magic_ver(h) || h.commit_seq == 0) return false;
        const uint32_t scrc = h.header_crc32c;
        h.header_crc32c = 0;
        if (delta_v2_detail::crc32c(&h, delta_v2_detail::gdn_header_crc_size(h)) != scrc) return false;
        if (h.slot_bytes >= kDeltaV2SlotHeaderBytes * 2 && (h.slot_bytes % kDeltaV2AlignBytes) == 0) {
            if (observed_stride == 0) observed_stride = h.slot_bytes;
        }
        if ((expected_model_fp != 0 && h.model_fp != expected_model_fp) ||
            (expected_config_fp != 0 && h.config_fp != expected_config_fp)) {
            saw_compat_mismatch = true;
            return false;
        }
        if (expected_session_key != nullptr && h.session_key != *expected_session_key) return false;
        if (!delta_v2_validate_slot_geometry(h)) return false;
        if (!found || h.commit_seq > best.commit_seq) { best = h; found = true; }
        return true;
    };
    const bool s0 = probe_at(0);
    if (observed_stride >= kDeltaV2SlotHeaderBytes * 2) {
        (void) probe_at(observed_stride);
    } else if (!s0) {
        const uint64_t half = file_size / 2ULL;
        bool s1 = false;
        if (half >= kDeltaV2SlotHeaderBytes * 2 && (half % kDeltaV2AlignBytes) == 0) {
            s1 = probe_at(half);
        }
        if (!s1 && slot_bytes_hint >= kDeltaV2SlotHeaderBytes * 2 &&
            (slot_bytes_hint % kDeltaV2AlignBytes) == 0 && slot_bytes_hint != half) {
            s1 = probe_at(slot_bytes_hint);
        }
        if (!s1 && kDeltaV3PingPongSlotDef != half && kDeltaV3PingPongSlotDef != slot_bytes_hint) {
            s1 = probe_at(kDeltaV3PingPongSlotDef);
        }
        if (!s1 && kDeltaV2Slot68Mib != half && kDeltaV2Slot68Mib != slot_bytes_hint) {
            s1 = probe_at(kDeltaV2Slot68Mib);
        }
        if (!s1 && kDeltaV2Slot48Mib != half && kDeltaV2Slot48Mib != slot_bytes_hint) {
            (void) probe_at(kDeltaV2Slot48Mib);
        }
    }
    if (!found) {
        ::close(gfd);
        if (out_compat_mismatch) *out_compat_mismatch = saw_compat_mismatch;
        error = saw_compat_mismatch
            ? "nvme_delta_v2_probe: model/config fingerprint mismatch"
            : "nvme_delta_v2_probe: no valid slot header";
        return false;
    }
    delta_v2_detail::touch_mtime_now(gfd, gdn_path);  // Explicitly refresh mtime on cache hit under noatime
    ::close(gfd);
    out_hdr = best;
    return true;
#endif
}

/// Restore the latest CRC-valid Ping-Pong GDN+tail slot (atomically rolling back to Slot ((n-1) & 1)
/// if the newest slot was torn/corrupted by a crash or cancel-on-resume) plus its committed 64-tok QSA chunks.
/// When `on_qsa_chunk` is provided, `.qsa.delta` is streamed in 4 MiB batches with O(1) RAM overhead.
inline DeltaV2RestoreResult nvme_delta_v2_restore(
    const std::string& base_path_prefix,
    uint64_t expected_model_fp,
    uint64_t expected_config_fp,
    const std::array<uint8_t, 32>* expected_session_key = nullptr,
    uint64_t slot_bytes_hint = kDeltaV2PingPongSlotDef,
    std::atomic<bool>* cancel = nullptr,
    const std::string& shard_lock_path = "",
    const std::function<bool(const DeltaV2RestoreResult&)>& on_meta_ready = {},
    const std::function<bool(uint64_t chunk_idx, const uint8_t* data, size_t chunk_bytes)>& on_qsa_chunk = {}) {
    DeltaV2RestoreResult res;
#if defined(_WIN32)
    (void) base_path_prefix; (void) expected_model_fp; (void) expected_config_fp;
    (void) expected_session_key; (void) slot_bytes_hint; (void) cancel; (void) shard_lock_path;
    (void) on_meta_ready; (void) on_qsa_chunk;
    res.error = "nvme_delta_v2 requires POSIX O_DIRECT";
    return res;
#else
    delta_v2_detail::ScopedShardLock shard_lk(shard_lock_path, true);
    const std::string qsa_path = base_path_prefix + ".qsa.delta";
    const std::string gdn_path = base_path_prefix + ".gdn.slots";

    bool gdn_direct = false;
    int gfd = delta_v2_detail::open_odirect_ro(gdn_path, gdn_direct);
    if (gfd < 0) {
        res.error = std::string("nvme_delta_v2_restore open gdn.slots failed: ") + std::strerror(errno);
        return res;
    }
    res.used_direct = gdn_direct;

    struct stat st{};
    if (::fstat(gfd, &st) != 0 || !delta_v2_detail::verify_fd_inode_matches_path(gfd, gdn_path) ||
        static_cast<uint64_t>(st.st_size) < kDeltaV2SlotHeaderBytes * 2) {
        ::close(gfd);
        res.error = "nvme_delta_v2_restore: gdn.slots too small or inode mismatch";
        return res;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    // Probe both Slot 0 (offset 0) and Slot 1 (offset slot_stride) headers.
    struct Candidate {
        uint32_t slot = 0;
        uint64_t off = 0;
        PingPongGdnSlotHeader hdr{};
        bool hdr_valid = false;
    };
    Candidate cands[2];
    delta_v2_detail::Aligned4KBuf hdr_buf(kDeltaV2SlotHeaderBytes);
    if (!hdr_buf.ptr) { ::close(gfd); res.error = "alloc failed"; return res; }

    bool saw_compat_mismatch = false;
    uint64_t observed_stride = 0;
    auto probe_slot = [&](uint32_t idx, uint64_t off) {
        cands[idx].slot = idx;
        cands[idx].off = off;
        if (off + kDeltaV2SlotHeaderBytes > file_size) return;
        std::string perr;
        if (!delta_v2_detail::pread_all(gfd, hdr_buf.ptr, kDeltaV2SlotHeaderBytes, off, perr)) return;
        PingPongGdnSlotHeader h{};
        std::memcpy(&h, hdr_buf.ptr, sizeof(h));
        if (!delta_v2_detail::is_valid_gdn_magic_ver(h) || h.commit_seq == 0) return;
        const uint32_t saved_crc = h.header_crc32c;
        h.header_crc32c = 0;
        if (delta_v2_detail::crc32c(&h, delta_v2_detail::gdn_header_crc_size(h)) != saved_crc) return;
        if (h.slot_bytes >= kDeltaV2SlotHeaderBytes * 2 && (h.slot_bytes % kDeltaV2AlignBytes) == 0) {
            if (observed_stride == 0) observed_stride = h.slot_bytes;
        }
        if ((expected_model_fp != 0 && h.model_fp != expected_model_fp) ||
            (expected_config_fp != 0 && h.config_fp != expected_config_fp)) {
            saw_compat_mismatch = true;
            return;
        }
        if (expected_session_key != nullptr && h.session_key != *expected_session_key) return;
        if (!delta_v2_validate_slot_geometry(h)) return;
        cands[idx].hdr = h;
        cands[idx].hdr_valid = true;
    };

    probe_slot(0, 0);
    if (observed_stride >= kDeltaV2SlotHeaderBytes * 2) {
        probe_slot(1, observed_stride);
    } else {
        const uint64_t half = file_size / 2ULL;
        if (half >= kDeltaV2SlotHeaderBytes * 2 && (half % kDeltaV2AlignBytes) == 0) {
            probe_slot(1, half);
        }
        if (!cands[1].hdr_valid && slot_bytes_hint >= kDeltaV2SlotHeaderBytes * 2 &&
            (slot_bytes_hint % kDeltaV2AlignBytes) == 0 && slot_bytes_hint != half) {
            probe_slot(1, slot_bytes_hint);
        }
        if (!cands[1].hdr_valid && kDeltaV3PingPongSlotDef != half && kDeltaV3PingPongSlotDef != slot_bytes_hint) {
            probe_slot(1, kDeltaV3PingPongSlotDef);
        }
        if (!cands[1].hdr_valid && kDeltaV2Slot68Mib != half && kDeltaV2Slot68Mib != slot_bytes_hint) {
            probe_slot(1, kDeltaV2Slot68Mib);
        }
        if (!cands[1].hdr_valid && kDeltaV2Slot48Mib != half && kDeltaV2Slot48Mib != slot_bytes_hint) {
            probe_slot(1, kDeltaV2Slot48Mib);
        }
    }

    // Order candidates highest commit_seq first; verify BOTH GDN slot payload CRC AND QSA delta
    // chunks/CRC inside the candidate loop so any QSA truncation or CRC mismatch cleanly rolls back
    // to the previous valid Ping-Pong slot.
    int order[2] = {0, 1};
    if (cands[1].hdr_valid && (!cands[0].hdr_valid || cands[1].hdr.commit_seq > cands[0].hdr.commit_seq)) {
        order[0] = 1;
        order[1] = 0;
    }

    bool any_higher_corrupt = false;
    std::string last_err;

    for (int oi = 0; oi < 2; ++oi) {
        const Candidate& c = cands[order[oi]];
        if (!c.hdr_valid) {
            if (oi == 0) any_higher_corrupt = true;
            continue;
        }
        uint64_t cand_bytes_read = 0;
        const size_t read_len = delta_v2_detail::align_up_4k(static_cast<size_t>(c.hdr.total_payload_bytes));
        delta_v2_detail::Aligned4KBuf pbuf;
        if (read_len > 0) {
            if (c.off + kDeltaV2SlotHeaderBytes + read_len > file_size) {
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: gdn.slots payload truncated";
                continue;
            }
            if (!pbuf.alloc(read_len)) { ::close(gfd); res.error = "alloc failed"; return res; }
            std::string rerr;
            if (!delta_v2_detail::pread_all(gfd, pbuf.ptr, read_len, c.off + kDeltaV2SlotHeaderBytes, rerr)) {
                any_higher_corrupt = true;
                last_err = std::move(rerr);
                continue;
            }
            const uint32_t pcrc = delta_v2_detail::crc32c(pbuf.ptr, static_cast<size_t>(c.hdr.total_payload_bytes));
            if (pcrc != c.hdr.payload_crc32c) {
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: gdn.slots payload CRC32C mismatch";
                continue;
            }
            cand_bytes_read += kDeltaV2SlotHeaderBytes + read_len;
        } else {
            if (c.hdr.payload_crc32c != delta_v2_detail::crc32c(nullptr, 0)) {
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: empty payload CRC32C mismatch";
                continue;
            }
            cand_bytes_read += kDeltaV2SlotHeaderBytes;
        }

        const bool slot_is_lz4 = (c.hdr.slot_flags & kFlagLz4Compressed) != 0u;
        const uint64_t expected_uncompressed =
            c.hdr.gdn_payload_bytes + c.hdr.idx_tail_bytes + c.hdr.qsa_tail_bytes + c.hdr.tokens_bytes;

        DeltaV2RestoreResult cand_res;
        cand_res.used_direct = gdn_direct;
        cand_res.rolled_back_to_prev_slot = any_higher_corrupt && (order[oi] == order[1] || !cands[order[0]].hdr_valid);
        cand_res.gdn_lz4_compressed = slot_is_lz4;
        cand_res.format_version = c.hdr.version;
        cand_res.slot_used = c.slot;
        cand_res.qsa_crc32c = c.hdr.qsa_crc32c;
        cand_res.commit_seq = c.hdr.commit_seq;
        cand_res.t_leaf = c.hdr.t_leaf;
        cand_res.committed_qsa_chunks = c.hdr.committed_qsa_chunks;
        cand_res.qsa_chunk_bytes = c.hdr.qsa_chunk_bytes;
        cand_res.slot_bytes = c.hdr.slot_bytes;
        cand_res.bytes_read = cand_bytes_read;
        cand_res.gdn_compressed_bytes = c.hdr.total_payload_bytes;
        cand_res.gdn_uncompressed_bytes = expected_uncompressed;
        cand_res.prefix64_hash64 = c.hdr.version >= 3u ? c.hdr.prefix64_hash64 : 0ULL;
        cand_res.committed_prefix_hash64 = c.hdr.version >= 3u ? c.hdr.committed_prefix_hash64 : 0ULL;
        cand_res.idx_block = c.hdr.version >= 3u ? c.hdr.idx_block : 0u;
        cand_res.v3_flags = c.hdr.version >= 3u ? c.hdr.v3_flags : 0u;
        cand_res.gdn_mode = static_cast<GdnCompressMode>(c.hdr.gdn_mode);
        cand_res.parent_base_key = c.hdr.parent_base_key;

        cand_res.gdn_payload.resize(static_cast<size_t>(c.hdr.gdn_payload_bytes));
        cand_res.idx_tail.resize(static_cast<size_t>(c.hdr.idx_tail_bytes));
        cand_res.qsa_tail.resize(static_cast<size_t>(c.hdr.qsa_tail_bytes));
        cand_res.token_ids.resize(static_cast<size_t>(c.hdr.tokens_bytes / sizeof(int32_t)));

        if (slot_is_lz4) {
            const NvmeLz4MutSectionRef dst_secs[4] = {
                {cand_res.gdn_payload.data(), cand_res.gdn_payload.size()},
                {cand_res.idx_tail.data(), cand_res.idx_tail.size()},
                {cand_res.qsa_tail.data(), cand_res.qsa_tail.size()},
                {reinterpret_cast<uint8_t*>(cand_res.token_ids.data()), static_cast<size_t>(c.hdr.tokens_bytes)},
            };
            std::string derr;
            if (!nvme_lz4_decompress_sections(pbuf.ptr, static_cast<size_t>(c.hdr.total_payload_bytes),
                                              dst_secs, 4, 0, &derr)) {
                any_higher_corrupt = true;
                last_err = derr.empty() ? "nvme_delta_v2_restore: LZ4 slot stream decompress failed" : std::move(derr);
                continue;
            }
        } else if (c.hdr.total_payload_bytes > 0u) {
            size_t off = 0;
            if (c.hdr.gdn_payload_bytes) {
                std::memcpy(cand_res.gdn_payload.data(), pbuf.ptr + off, static_cast<size_t>(c.hdr.gdn_payload_bytes));
                off += static_cast<size_t>(c.hdr.gdn_payload_bytes);
            }
            if (c.hdr.idx_tail_bytes) {
                std::memcpy(cand_res.idx_tail.data(), pbuf.ptr + off, static_cast<size_t>(c.hdr.idx_tail_bytes));
                off += static_cast<size_t>(c.hdr.idx_tail_bytes);
            }
            if (c.hdr.qsa_tail_bytes) {
                std::memcpy(cand_res.qsa_tail.data(), pbuf.ptr + off, static_cast<size_t>(c.hdr.qsa_tail_bytes));
                off += static_cast<size_t>(c.hdr.qsa_tail_bytes);
            }
            if (c.hdr.tokens_bytes) {
                std::memcpy(cand_res.token_ids.data(), pbuf.ptr + off, static_cast<size_t>(c.hdr.tokens_bytes));
            }
        }
        pbuf.reset();

        // Step 2: Validate QsaDeltaFileHeader and stream committed 64-tok QSA chunks inside the rollback loop.
        int qfd = -1;
        if (c.hdr.committed_qsa_chunks > 0) {
            if (!delta_v2_validate_slot_geometry(c.hdr)) {
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: invalid qsa_chunk_bytes or committed_qsa_chunks";
                continue;
            }
            bool qsa_direct = false;
            qfd = delta_v2_detail::open_odirect_ro(qsa_path, qsa_direct);
            if (qfd < 0) {
                any_higher_corrupt = true;
                last_err = std::string("nvme_delta_v2_restore open qsa.delta failed: ") + std::strerror(errno);
                continue;
            }
            struct stat qst{};
            const bool slot_expects_qsa_lz4 = (c.hdr.slot_flags & kFlagQsaLz4Framed) != 0u;
            const uint64_t need_qsa_file = slot_expects_qsa_lz4
                ? c.hdr.committed_qsa_file_bytes
                : (kDeltaV2SlotHeaderBytes + c.hdr.committed_qsa_chunks * c.hdr.qsa_chunk_bytes);
            if (::fstat(qfd, &qst) != 0 || !delta_v2_detail::verify_fd_inode_matches_path(qfd, qsa_path) ||
                static_cast<uint64_t>(qst.st_size) < need_qsa_file) {
                ::close(qfd);
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: qsa.delta truncated or inode mismatch";
                continue;
            }
            const uint64_t qsa_file_size = static_cast<uint64_t>(qst.st_size);
            delta_v2_detail::Aligned4KBuf qhdr_buf(kDeltaV2SlotHeaderBytes);
            if (!qhdr_buf.ptr) { ::close(qfd); ::close(gfd); res.error = "alloc failed"; return res; }
            std::string qerr;
            if (!delta_v2_detail::pread_all(qfd, qhdr_buf.ptr, kDeltaV2SlotHeaderBytes, 0, qerr)) {
                ::close(qfd);
                any_higher_corrupt = true;
                last_err = std::move(qerr);
                continue;
            }
            QsaDeltaFileHeader qh{};
            std::memcpy(&qh, qhdr_buf.ptr, sizeof(qh));
            const uint32_t saved_qcrc = qh.header_crc32c;
            qh.header_crc32c = 0;
            const bool qsa_file_is_lz4 = (qh.flags & kFlagLz4Compressed) != 0u;
            if (!delta_v2_detail::is_valid_qsa_magic_ver(qh) ||
                delta_v2_detail::crc32c(&qh, delta_v2_detail::qsa_header_crc_size(qh)) != saved_qcrc ||
                qh.qsa_chunk_bytes != c.hdr.qsa_chunk_bytes ||
                qh.model_fp != c.hdr.model_fp || qh.config_fp != c.hdr.config_fp ||
                qh.session_key != c.hdr.session_key ||
                qsa_file_is_lz4 != slot_expects_qsa_lz4) {
                ::close(qfd);
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: qsa.delta header magic/CRC/key/flag validation failed";
                continue;
            }
            cand_res.bytes_read += kDeltaV2SlotHeaderBytes;
            cand_res.qsa_lz4_compressed = qsa_file_is_lz4;

            const size_t chunk_sz = static_cast<size_t>(c.hdr.qsa_chunk_bytes);
            if (chunk_sz == 0) {
                ::close(qfd);
                any_higher_corrupt = true;
                last_err = "nvme_delta_v2_restore: zero qsa_chunk_bytes";
                continue;
            }
            if (on_qsa_chunk && on_meta_ready) {
                if (!on_meta_ready(cand_res)) {
                    ::close(qfd);
                    ::close(gfd);
                    if (cand_res.error.empty()) cand_res.error = "nvme_delta_v2_restore: metadata callback rejected slot";
                    return cand_res;
                }
            }
            if (!on_qsa_chunk) {
                const uint64_t need_bytes = c.hdr.committed_qsa_chunks * c.hdr.qsa_chunk_bytes;
                if (need_bytes > (uint64_t(16) << 30)) {
                    ::close(qfd);
                    ::close(gfd);
                    res.error = "nvme_delta_v2_restore: flat QSA restore exceeds limit";
                    return res;
                }
                cand_res.qsa_chunks_flat.resize(static_cast<size_t>(need_bytes));
            }

            uint32_t calc_qsa_crc = 0u;
            uint64_t ci = 0;
            bool qsa_ok = true;

            if (!qsa_file_is_lz4) {
                const size_t chunks_per_batch = std::max<size_t>(1, (size_t(4) << 20) / chunk_sz);
                delta_v2_detail::Aligned4KBuf cbuf(chunks_per_batch * chunk_sz);
                if (!cbuf.ptr) { ::close(qfd); ::close(gfd); res.error = "alloc failed"; return res; }

                while (ci < c.hdr.committed_qsa_chunks) {
                    if (delta_v2_is_cancelled(cancel, nullptr)) {
                        ::close(qfd);
                        ::close(gfd);
                        res.error = "cancelled";
                        return res;
                    }
                    const size_t cur_batch = static_cast<size_t>(
                        std::min<uint64_t>(chunks_per_batch, c.hdr.committed_qsa_chunks - ci));
                    const size_t batch_bytes = cur_batch * chunk_sz;
                    if (!delta_v2_detail::pread_all(qfd, cbuf.ptr, batch_bytes,
                                                    kDeltaV2SlotHeaderBytes + ci * c.hdr.qsa_chunk_bytes, qerr)) {
                        qsa_ok = false;
                        last_err = std::move(qerr);
                        break;
                    }
                    calc_qsa_crc = delta_v2_detail::crc32c_update(calc_qsa_crc, cbuf.ptr, batch_bytes);
                    if (on_qsa_chunk) {
                        for (size_t bi = 0; bi < cur_batch; ++bi) {
                            if (!on_qsa_chunk(ci + bi, cbuf.ptr + bi * chunk_sz, chunk_sz)) {
                                ::close(qfd);
                                ::close(gfd);
                                res.error = "nvme_delta_v2_restore: streaming chunk unpack failed";
                                return res;
                            }
                        }
                    } else {
                        std::memcpy(cand_res.qsa_chunks_flat.data() + ci * c.hdr.qsa_chunk_bytes, cbuf.ptr, batch_bytes);
                    }
                    cand_res.bytes_read += batch_bytes;
                    ci += cur_batch;
                    strata::core::progress_beat();
                }
            } else {
                // LZ4-framed 4 KiB-aligned QSA batches: verify batch header CRC, on-disk compressed
                // payload CRC32C, strict LZ4 decompression bounds, and uncompressed raw CRC32C.
                delta_v2_detail::Aligned4KBuf page_buf(kDeltaV2SlotHeaderBytes);
                delta_v2_detail::Aligned4KBuf frame_buf;
                std::vector<uint8_t> raw_stage;
                if (!page_buf.ptr) { ::close(qfd); ::close(gfd); res.error = "alloc failed"; return res; }
                uint64_t frame_off = kDeltaV2SlotHeaderBytes;

                while (ci < c.hdr.committed_qsa_chunks) {
                    if (delta_v2_is_cancelled(cancel, nullptr)) {
                        ::close(qfd);
                        ::close(gfd);
                        res.error = "cancelled";
                        return res;
                    }
                    if (frame_off + kDeltaV2SlotHeaderBytes > qsa_file_size) {
                        qsa_ok = false;
                        last_err = "nvme_delta_v2_restore: LZ4 QSA batch header truncated";
                        break;
                    }
                    if (!delta_v2_detail::pread_all(qfd, page_buf.ptr, kDeltaV2SlotHeaderBytes, frame_off, qerr)) {
                        qsa_ok = false;
                        last_err = std::move(qerr);
                        break;
                    }
                    QsaLz4BatchHeader bh{};
                    std::memcpy(&bh, page_buf.ptr, sizeof(bh));
                    const uint32_t saved_bh_crc = bh.header_crc32c;
                    bh.header_crc32c = 0u;
                    const bool bh_ok =
                        bh.magic == kQsaLz4BatchMagic &&
                        (bh.flags & ~kFlagLz4Compressed) == 0u &&
                        delta_v2_detail::crc32c(&bh, sizeof(bh)) == saved_bh_crc &&
                        bh.first_chunk_idx == ci &&
                        bh.chunk_count > 0u &&
                        bh.chunk_count <= c.hdr.committed_qsa_chunks - ci &&
                        bh.chunk_bytes == c.hdr.qsa_chunk_bytes &&
                        static_cast<uint64_t>(bh.chunk_count) * static_cast<uint64_t>(bh.chunk_bytes) ==
                            static_cast<uint64_t>(bh.raw_bytes) &&
                        bh.stored_bytes > 0u &&
                        bh.frame_bytes == delta_v2_detail::align_up_4k(sizeof(QsaLz4BatchHeader) + bh.stored_bytes) &&
                        bh.frame_bytes <= qsa_file_size - frame_off;
                    if (!bh_ok) {
                        qsa_ok = false;
                        last_err = "nvme_delta_v2_restore: LZ4 QSA batch header invalid or truncated";
                        break;
                    }

                    const uint8_t* pay_src = nullptr;
                    if (bh.frame_bytes == kDeltaV2SlotHeaderBytes) {
                        pay_src = page_buf.ptr + sizeof(QsaLz4BatchHeader);
                    } else {
                        if (frame_buf.cap < bh.frame_bytes) {
                            if (!frame_buf.alloc(bh.frame_bytes)) {
                                ::close(qfd);
                                ::close(gfd);
                                res.error = "alloc failed";
                                return res;
                            }
                        }
                        std::memcpy(frame_buf.ptr, page_buf.ptr, kDeltaV2SlotHeaderBytes);
                        if (!delta_v2_detail::pread_all(qfd, frame_buf.ptr + kDeltaV2SlotHeaderBytes,
                                                        bh.frame_bytes - kDeltaV2SlotHeaderBytes,
                                                        frame_off + kDeltaV2SlotHeaderBytes, qerr)) {
                            qsa_ok = false;
                            last_err = std::move(qerr);
                            break;
                        }
                        pay_src = frame_buf.ptr + sizeof(QsaLz4BatchHeader);
                    }

                    if (delta_v2_detail::crc32c(pay_src, bh.stored_bytes) != bh.payload_crc32c) {
                        qsa_ok = false;
                        last_err = "nvme_delta_v2_restore: LZ4 QSA compressed payload CRC32C mismatch";
                        break;
                    }

                    uint8_t* raw_dst = nullptr;
                    if (!on_qsa_chunk) {
                        raw_dst = cand_res.qsa_chunks_flat.data() + ci * c.hdr.qsa_chunk_bytes;
                    } else {
                        if (raw_stage.size() < bh.raw_bytes) raw_stage.resize(bh.raw_bytes);
                        raw_dst = raw_stage.data();
                    }

                    if ((bh.flags & kFlagLz4Compressed) != 0u) {
                        std::string derr;
                        if (!nvme_lz4_decompress(pay_src, bh.stored_bytes, raw_dst, bh.raw_bytes, 0, &derr)) {
                            qsa_ok = false;
                            last_err = derr.empty() ? "nvme_delta_v2_restore: LZ4 QSA decompress failed" : std::move(derr);
                            break;
                        }
                    } else {
                        if (bh.stored_bytes != bh.raw_bytes) {
                            qsa_ok = false;
                            last_err = "nvme_delta_v2_restore: raw QSA batch length mismatch";
                            break;
                        }
                        std::memcpy(raw_dst, pay_src, bh.raw_bytes);
                    }

                    if (delta_v2_detail::crc32c(raw_dst, bh.raw_bytes) != bh.raw_crc32c) {
                        qsa_ok = false;
                        last_err = "nvme_delta_v2_restore: QSA uncompressed CRC32C mismatch";
                        break;
                    }
                    calc_qsa_crc = delta_v2_detail::crc32c_update(calc_qsa_crc, raw_dst, bh.raw_bytes);

                    if (on_qsa_chunk) {
                        for (size_t bi = 0; bi < bh.chunk_count; ++bi) {
                            if (!on_qsa_chunk(ci + bi, raw_dst + bi * chunk_sz, chunk_sz)) {
                                ::close(qfd);
                                ::close(gfd);
                                res.error = "nvme_delta_v2_restore: streaming chunk unpack failed";
                                return res;
                            }
                        }
                    }

                    cand_res.bytes_read += bh.frame_bytes;
                    frame_off += bh.frame_bytes;
                    ci += bh.chunk_count;
                    strata::core::progress_beat();
                }

                if (qsa_ok && c.hdr.committed_qsa_file_bytes > 0u && frame_off != c.hdr.committed_qsa_file_bytes) {
                    qsa_ok = false;
                    last_err = "nvme_delta_v2_restore: LZ4 QSA file cursor mismatch";
                }
            }

            if (!qsa_ok || calc_qsa_crc != c.hdr.qsa_crc32c) {
                ::close(qfd);
                any_higher_corrupt = true;
                if (qsa_ok) last_err = "nvme_delta_v2_restore: qsa.delta payload CRC32C mismatch";
                continue;
            }
            if (!on_qsa_chunk && on_meta_ready) {
                if (!on_meta_ready(cand_res)) {
                    ::close(qfd);
                    ::close(gfd);
                    if (cand_res.error.empty()) cand_res.error = "nvme_delta_v2_restore: metadata callback rejected slot";
                    return cand_res;
                }
            }
            delta_v2_detail::touch_mtime_now(qfd, qsa_path);  // Explicitly refresh mtime on QSA delta hit under noatime
            ::close(qfd);
        } else if (on_meta_ready) {
            if (!on_meta_ready(cand_res)) {
                ::close(gfd);
                if (cand_res.error.empty()) cand_res.error = "nvme_delta_v2_restore: metadata callback rejected slot";
                return cand_res;
            }
        }

        delta_v2_detail::touch_mtime_now(gfd, gdn_path);  // Explicitly refresh mtime on restore hit under noatime
        ::close(gfd);
        cand_res.ok = true;
        return cand_res;
    }

    ::close(gfd);
    res.compat_mismatch = saw_compat_mismatch;
    res.error = !last_err.empty()
        ? last_err
        : (saw_compat_mismatch
               ? "nvme_delta_v2_restore: model/config fingerprint mismatch"
               : "nvme_delta_v2_restore: no CRC-valid ping-pong slot found");
    return res;
#endif
}

}  // namespace strata::core

#ifdef STRATA_AGX_EXT
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/merkle_cursor.hpp"

namespace strata::agx {

/// Versioned V2 session stub (`STRSESS\x02`, 128 B) written to `conv-<serial>.session` instead of a
/// multi-hundred-MiB uncompressed V1 (`STRSESS\x01`) copy, eliminating V1/V2 double-write TBW while
/// preserving 100% cold-boot read fallback for pre-existing V1 (`STRSESS\x01`) session files.
inline constexpr char kDeltaV2SessionStubMagic[8]   = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x02'};
inline constexpr char kDeltaV2SessionStubEnd[8]     = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x02'};
inline constexpr char kSessionV1Magic[8]            = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
inline constexpr uint32_t kDeltaV2SessionStubVer    = 2u;
inline constexpr uint32_t kDeltaV2MetaBlobMagic     = 0x314D5847u;  // "GXM1"

struct alignas(8) DeltaV2SessionStub {
    char     magic[8]{};          // "STRSESS\x02"
    uint32_t version = 0;         // 2
    uint32_t flags = 0;           // bit 0: has_qsa_delta, bit 1: gdn_compressed
    uint64_t model_fp = 0;
    uint64_t config_fp = 0;
    uint64_t serial = 0;
    uint64_t v2_disk_bytes = 0;   // exact on-disk size of agx_v2/s_<serial>.{gdn.slots,qsa.delta}
    uint64_t qsa_chunks = 0;
    uint64_t qsa_chunk_bytes = 0;
    uint64_t slot_bytes = 0;
    uint64_t token_count = 0;
    uint8_t  key_sha256[32]{};
    uint32_t header_crc32c = 0;   // CRC32C over bytes [0..112) with header_crc32c == 0
    uint32_t reserved = 0;
    char     end_magic[8]{};      // "STRSEND\x02"
};
static_assert(sizeof(DeltaV2SessionStub) == 128u, "DeltaV2SessionStub must be exactly 128 bytes");

namespace nvme_bridge_detail {

inline std::string serial_key_hex(uint64_t serial) {
    char key_hex[32]{};
    std::snprintf(key_hex, sizeof(key_hex), "s_%016llx", static_cast<unsigned long long>(serial));
    return std::string(key_hex);
}

inline std::filesystem::path v2_prefix_path(const std::filesystem::path& spill_dir, uint64_t serial) {
    return spill_dir / "agx_v2" / serial_key_hex(serial);
}

inline uint64_t v2_disk_bytes_on_disk(const std::filesystem::path& spill_dir, uint64_t serial) noexcept {
    std::error_code ec;
    const std::string pfx = v2_prefix_path(spill_dir, serial).string();
    uint64_t total = 0;
    const uint64_t gdn_sz = std::filesystem::file_size(pfx + ".gdn.slots", ec);
    if (!ec) total += gdn_sz;
    ec.clear();
    const uint64_t qsa_sz = std::filesystem::file_size(pfx + ".qsa.delta", ec);
    if (!ec) total += qsa_sz;
    return total;
}

inline void v2_remove_files_for_serial(const std::filesystem::path& spill_dir, uint64_t serial) noexcept {
    try {
#if !defined(_WIN32)
        const std::string lock_path = (spill_dir / "agx_v2" / ".shard.lock").string();
        strata::core::delta_v2_detail::ScopedShardLock shard_lk(lock_path);
#endif
        std::error_code ec;
        const std::string pfx = v2_prefix_path(spill_dir, serial).string();
        std::filesystem::remove(pfx + ".gdn.slots", ec);
        ec.clear();
        std::filesystem::remove(pfx + ".qsa.delta", ec);
    } catch (...) {
    }
}

inline bool write_stub_atomic(const std::filesystem::path& session_path, const DeltaV2SessionStub& stub,
                              std::string& error) {
    const std::filesystem::path tmp = session_path.string() + ".v2.tmp";
    std::FILE* fp = std::fopen(tmp.string().c_str(), "wb");
    if (!fp) {
        error = "delta_v2 stub open failed: " + tmp.string();
        return false;
    }
    const bool ok = std::fwrite(&stub, 1, sizeof(stub), fp) == sizeof(stub);
    if (std::fclose(fp) != 0 || !ok) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        error = "delta_v2 stub write failed";
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, session_path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        error = "delta_v2 stub rename failed: " + ec.message();
        return false;
    }
    return true;
}

/// Peek magic of `session_path`. Sets `is_v2_out=false` for V1 (`STRSESS\x01`) files so callers fall
/// cleanly into V1 `session_file_read`. For `STRSESS\x02`, validates CRC32C, end marker, and identity.
inline bool try_read_stub(const std::filesystem::path& session_path,
                          uint64_t expected_model_fp, uint64_t expected_config_fp,
                          DeltaV2SessionStub& out, bool& is_v2_out, std::string& error) {
    is_v2_out = false;
    out = {};
    std::FILE* fp = std::fopen(session_path.string().c_str(), "rb");
    if (!fp) return false;
    char magic[8]{};
    const size_t nr_m = std::fread(magic, 1, 8, fp);
    if (nr_m != 8 || std::memcmp(magic, kDeltaV2SessionStubMagic, 8) != 0) {
        std::fclose(fp);
        return false;  // Not STRSESS\x02 (e.g. V1 STRSESS\x01) -> caller uses V1 fallback
    }
    is_v2_out = true;
    DeltaV2SessionStub s{};
    std::memcpy(s.magic, magic, 8);
    const size_t nr_rest = std::fread(reinterpret_cast<uint8_t*>(&s) + 8, 1, sizeof(s) - 8, fp);
    std::fclose(fp);
    if (nr_rest != sizeof(s) - 8) {
        error = "delta_v2 stub truncated";
        return false;
    }
    if (s.version != kDeltaV2SessionStubVer ||
        std::memcmp(s.end_magic, kDeltaV2SessionStubEnd, 8) != 0) {
        error = "delta_v2 stub version or trailer mismatch";
        return false;
    }
    const uint32_t saved_crc = s.header_crc32c;
    s.header_crc32c = 0;
    const uint32_t calc_crc = strata::core::delta_v2_detail::crc32c(&s, offsetof(DeltaV2SessionStub, header_crc32c));
    s.header_crc32c = saved_crc;
    if (calc_crc != saved_crc) {
        error = "delta_v2 stub CRC32C mismatch";
        return false;
    }
    if ((expected_model_fp != 0 && s.model_fp != expected_model_fp) ||
        (expected_config_fp != 0 && s.config_fp != expected_config_fp)) {
        error = "delta_v2 stub model/config fingerprint mismatch";
        return false;
    }
    out = s;
    return true;
}

inline bool is_v2_stub_file(const std::filesystem::path& session_path) noexcept {
    std::FILE* fp = std::fopen(session_path.string().c_str(), "rb");
    if (!fp) return false;
    char magic[8]{};
    const bool ok = (std::fread(magic, 1, 8, fp) == 8) &&
                    (std::memcmp(magic, kDeltaV2SessionStubMagic, 8) == 0);
    std::fclose(fp);
    return ok;
}

template <class T>
inline void meta_put_pod(std::vector<uint8_t>& buf, const T& v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

inline void meta_put_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    meta_put_pod<uint64_t>(buf, static_cast<uint64_t>(n));
    if (n > 0) {
        const size_t off = buf.size();
        buf.resize(off + n);
        std::memcpy(buf.data() + off, p, n);
    }
}

template <class T>
inline void meta_put_vec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
    meta_put_pod<uint64_t>(buf, static_cast<uint64_t>(v.size()));
    if (!v.empty()) {
        const size_t nb = v.size() * sizeof(T);
        const size_t off = buf.size();
        buf.resize(off + nb);
        std::memcpy(buf.data() + off, v.data(), nb);
    }
}

struct MetaReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;
    bool ok = true;

    template <class T>
    bool pod(T& out) noexcept {
        if (!ok || pos > len || sizeof(T) > len - pos) { ok = false; return false; }
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    template <class T>
    bool vec(std::vector<T>& out, uint64_t max_elems = UINT64_MAX) {
        uint64_t n = 0;
        if (!pod(n) || n > max_elems) { ok = false; return false; }
        if (n > (len - pos) / std::max<size_t>(1u, sizeof(T))) { ok = false; return false; }
        out.resize(static_cast<size_t>(n));
        if (n > 0) {
            const size_t nb = static_cast<size_t>(n) * sizeof(T);
            std::memcpy(out.data(), data + pos, nb);
            pos += nb;
        }
        return true;
    }
};

struct KvPartSpan {
    size_t stage_idx = 0;    // 0 = root stage, 1..N = stage_images[stage_idx - 1]
    size_t layer_idx = 0;
    int part_idx = 0;        // 0=k, 1=v, 2=k_scale, 3=v_scale, 4=pooled
    uint64_t global_off = 0;
    uint64_t bytes = 0;
};

template <typename SavedConvT>
inline const SavedConvT& stage_conv_const(const SavedConvT& img, size_t stage_idx) noexcept {
    return stage_idx == 0u ? img : img.stage_images[stage_idx - 1u];
}

template <typename SavedConvT>
inline SavedConvT& stage_conv_mut(SavedConvT& img, size_t stage_idx) noexcept {
    return stage_idx == 0u ? img : img.stage_images[stage_idx - 1u];
}

template <typename KvT>
inline const auto& kv_part_const(const KvT& kv, int part) noexcept {
    switch (part) {
        case 0: return kv.k;
        case 1: return kv.v;
        case 2: return kv.k_scale;
        case 3: return kv.v_scale;
        default: return kv.pooled;
    }
}

template <typename KvT>
inline auto& kv_part_mut(KvT& kv, int part) noexcept {
    switch (part) {
        case 0: return kv.k;
        case 1: return kv.v;
        case 2: return kv.k_scale;
        case 3: return kv.v_scale;
        default: return kv.pooled;
    }
}

template <typename SavedConvT>
inline uint64_t build_kv_spans(const SavedConvT& img, std::vector<KvPartSpan>& spans) {
    spans.clear();
    uint64_t total = 0;
    const size_t total_stages = 1u + img.stage_images.size();
    for (size_t s = 0; s < total_stages; ++s) {
        const auto& sc = stage_conv_const(img, s);
        for (size_t l = 0; l < sc.kv.size(); ++l) {
            for (int p = 0; p < 5; ++p) {
                const uint64_t sz = static_cast<uint64_t>(kv_part_const(sc.kv[l], p).size());
                if (sz > 0) {
                    spans.push_back(KvPartSpan{s, l, p, total, sz});
                    total += sz;
                }
            }
        }
    }
    return total;
}

template <typename SavedConvT>
inline bool read_kv_range(const SavedConvT& img, const std::vector<KvPartSpan>& spans,
                          uint64_t offset, uint8_t* dst, size_t count) {
    size_t done = 0;
    uint64_t cur = offset;
    auto it = std::upper_bound(spans.begin(), spans.end(), cur, [](uint64_t off, const KvPartSpan& sp) {
        return off < sp.global_off + sp.bytes;
    });
    while (done < count && it != spans.end()) {
        if (cur < it->global_off) return false;
        const uint64_t local_off = cur - it->global_off;
        const size_t take = static_cast<size_t>(std::min<uint64_t>(count - done, it->bytes - local_off));
        const auto& sc = stage_conv_const(img, it->stage_idx);
        if (!kv_part_const(sc.kv[it->layer_idx], it->part_idx).read(dst + done, static_cast<size_t>(local_off), take)) {
            return false;
        }
        done += take;
        cur += take;
        if (cur >= it->global_off + it->bytes) ++it;
    }
    return done == count;
}

template <typename SavedConvT>
inline bool write_kv_range(SavedConvT& img, const std::vector<KvPartSpan>& spans,
                           uint64_t offset, const uint8_t* src, size_t count) {
    size_t done = 0;
    uint64_t cur = offset;
    auto it = std::upper_bound(spans.begin(), spans.end(), cur, [](uint64_t off, const KvPartSpan& sp) {
        return off < sp.global_off + sp.bytes;
    });
    while (done < count && it != spans.end()) {
        if (cur < it->global_off) return false;
        const uint64_t local_off = cur - it->global_off;
        const size_t take = static_cast<size_t>(std::min<uint64_t>(count - done, it->bytes - local_off));
        auto& sc = stage_conv_mut(img, it->stage_idx);
        auto& buf = kv_part_mut(sc.kv[it->layer_idx], it->part_idx);
        size_t copied = 0;
        const bool ok = buf.visit(static_cast<size_t>(local_off), take, [&](uint8_t* p, size_t n, size_t) {
            std::memcpy(p, src + done + copied, n);
            copied += n;
            return true;
        });
        if (!ok || copied != take) return false;
        done += take;
        cur += take;
        if (cur >= it->global_off + it->bytes) ++it;
    }
    return done == count;
}

template <typename CkptT>
inline const std::vector<uint8_t>& resolve_ckpt_gdn_raw(const CkptT& c, std::vector<uint8_t>& scratch, bool& ok_out) {
    ok_out = true;
    const auto& src = c.shared_payload ? c.shared_payload->gdn : c.gdn;
    if (!c.gdn_l2_compressed) return src;
    std::string derr;
    if (!strata::core::gdn_l2_decompress_raw_bytes(src.data(), src.size(), c.gdn_uncompressed_bytes, scratch, derr)) {
        ok_out = false;
        return src;
    }
    return scratch;
}

template <typename SavedConvT>
inline bool serialize_stage_meta_body(const SavedConvT& sc, std::vector<uint8_t>& out, std::string& error) {
    // live imgs + non-gdn running state (live.ids is in token_ids, live.gdn is in gdn_payload)
    meta_put_pod<uint64_t>(out, static_cast<uint64_t>(sc.live.imgs.size()));
    for (const auto& k : sc.live.imgs) {
        meta_put_pod<int64_t>(out, k.start);
        meta_put_pod<uint64_t>(out, k.hash);
    }
    const auto& lple = sc.live.shared_payload ? sc.live.shared_payload->ple : sc.live.ple;
    const auto& ltails = sc.live.shared_payload ? sc.live.shared_payload->tails : sc.live.tails;
    const auto& ldead = sc.live.shared_payload ? sc.live.shared_payload->dead : sc.live.dead;
    const auto& lbpos = sc.live.shared_payload ? sc.live.shared_payload->block_pos : sc.live.block_pos;
    meta_put_vec(out, lple);
    meta_put_vec(out, ltails);
    meta_put_vec(out, ldead);
    meta_put_vec(out, lbpos);

    // checkpoints
    meta_put_pod<uint64_t>(out, static_cast<uint64_t>(sc.checkpoints.size()));
    std::vector<uint8_t> ckpt_gdn_scratch;
    for (const auto& c : sc.checkpoints) {
        meta_put_vec(out, c.ids);
        meta_put_pod<uint64_t>(out, static_cast<uint64_t>(c.imgs.size()));
        for (const auto& k : c.imgs) {
            meta_put_pod<int64_t>(out, k.start);
            meta_put_pod<uint64_t>(out, k.hash);
        }
        bool gdn_ok = true;
        const auto& cgdn = resolve_ckpt_gdn_raw(c, ckpt_gdn_scratch, gdn_ok);
        if (!gdn_ok) {
            error = "delta_v2 serialize_meta_blob: failed to materialize L2 compressed checkpoint GDN";
            return false;
        }
        const auto& cple = c.shared_payload ? c.shared_payload->ple : c.ple;
        const auto& ctails = c.shared_payload ? c.shared_payload->tails : c.tails;
        const auto& cdead = c.shared_payload ? c.shared_payload->dead : c.dead;
        const auto& cbpos = c.shared_payload ? c.shared_payload->block_pos : c.block_pos;
        meta_put_vec(out, cgdn);
        meta_put_vec(out, cple);
        meta_put_vec(out, ctails);
        meta_put_vec(out, cdead);
        meta_put_vec(out, cbpos);
        meta_put_pod<uint64_t>(out, c.used);
        meta_put_pod<uint8_t>(out, c.pinned ? 1u : 0u);
    }

    // KV layer metadata table (data itself is stored as real QSA chunks in .qsa.delta + qsa_tail)
    meta_put_pod<uint64_t>(out, static_cast<uint64_t>(sc.kv.size()));
    for (const auto& k : sc.kv) {
        meta_put_pod<int64_t>(out, static_cast<int64_t>(k.format));
        meta_put_pod<int64_t>(out, k.cells);
        meta_put_pod<int64_t>(out, k.heads);
        meta_put_pod<int64_t>(out, k.head_dim);
        meta_put_pod<int64_t>(out, k.page_size);
        meta_put_pod<int64_t>(out, k.pooled_rows);
        meta_put_pod<int64_t>(out, k.idx_dim);
        for (int p = 0; p < 5; ++p) {
            meta_put_pod<uint64_t>(out, static_cast<uint64_t>(kv_part_const(k, p).size()));
        }
    }
    return true;
}

template <typename SavedConvT>
inline bool serialize_meta_blob(const SavedConvT& img, uint64_t qsa_total_bytes, uint64_t qsa_chunk_bytes,
                                uint64_t qsa_full_chunks, uint64_t qsa_tail_bytes,
                                std::vector<uint8_t>& out, std::string& error,
                                const std::vector<uint64_t>* stage_gdn_bytes = nullptr) {
    const bool multi_stage = !img.stage_images.empty();
    out.clear();
    meta_put_pod<uint32_t>(out, kDeltaV2MetaBlobMagic);
    meta_put_pod<uint32_t>(out, multi_stage ? 2u : 1u);  // v1 = single-stage, v2 = multi-stage PP2/PP4
    for (int64_t g : img.geometry) meta_put_pod<int64_t>(out, g);
    meta_put_pod<int64_t>(out, img.layer_lo);
    meta_put_pod<int64_t>(out, img.layer_hi);
    meta_put_pod<uint8_t>(out, img.cvec ? 1u : 0u);
    meta_put_pod<uint8_t>(out, img.live.pinned ? 1u : 0u);
    meta_put_pod<uint16_t>(out, 0u);
    meta_put_pod<uint32_t>(out, 0u);
#ifdef STRATA_WITH_LOOP
    meta_put_pod<uint64_t>(out, img.loop_key);
#else
    meta_put_pod<uint64_t>(out, 0ULL);
#endif
    meta_put_pod<uint64_t>(out, img.live.used);
    meta_put_pod<uint64_t>(out, qsa_total_bytes);
    meta_put_pod<uint64_t>(out, qsa_chunk_bytes);
    meta_put_pod<uint64_t>(out, qsa_full_chunks);
    meta_put_pod<uint64_t>(out, qsa_tail_bytes);

    if (!serialize_stage_meta_body(img, out, error)) return false;

    if (multi_stage) {
        const size_t n_stages = img.stage_images.size();
        if (!stage_gdn_bytes || stage_gdn_bytes->size() != 1u + n_stages) {
            error = "delta_v2 serialize_meta_blob: stage_gdn_bytes size mismatch";
            return false;
        }
        meta_put_pod<uint64_t>(out, (*stage_gdn_bytes)[0]);
        meta_put_pod<uint64_t>(out, static_cast<uint64_t>(n_stages));
        for (size_t k = 0; k < n_stages; ++k) {
            const auto& st = img.stage_images[k];
            meta_put_pod<uint64_t>(out, (*stage_gdn_bytes)[k + 1u]);
            for (int64_t g : st.geometry) meta_put_pod<int64_t>(out, g);
            meta_put_pod<int64_t>(out, st.layer_lo);
            meta_put_pod<int64_t>(out, st.layer_hi);
            meta_put_pod<uint8_t>(out, st.cvec ? 1u : 0u);
            meta_put_pod<uint8_t>(out, st.live.pinned ? 1u : 0u);
            meta_put_pod<uint16_t>(out, 0u);
            meta_put_pod<uint32_t>(out, 0u);
#ifdef STRATA_WITH_LOOP
            meta_put_pod<uint64_t>(out, st.loop_key);
#else
            meta_put_pod<uint64_t>(out, 0ULL);
#endif
            meta_put_pod<uint64_t>(out, st.live.used);
            if (!serialize_stage_meta_body(st, out, error)) return false;
        }
    }
    return true;
}

template <typename SavedConvT, typename LimitsT>
inline bool deserialize_stage_meta_body(MetaReader& rd,
                                        const LimitsT* limits,
                                        size_t stage_idx,
                                        SavedConvT& sc,
                                        std::vector<KvPartSpan>& spans_out,
                                        uint64_t& computed_total,
                                        std::string& error) {
    const uint64_t max_tok = limits ? limits->max_tokens : UINT64_MAX;
    uint64_t n_limgs = 0;
    if (!rd.pod(n_limgs) || n_limgs > max_tok) {
        error = "delta_v2 restore: invalid live image count";
        return false;
    }
    sc.live.imgs.resize(static_cast<size_t>(n_limgs));
    for (auto& k : sc.live.imgs) {
        if (!rd.pod(k.start) || !rd.pod(k.hash)) { error = "delta_v2 restore: truncated live imgs"; return false; }
    }
    const uint64_t max_gdn   = limits ? limits->max_state_bytes[0] : UINT64_MAX;
    const uint64_t max_ple   = limits ? limits->max_state_bytes[1] : UINT64_MAX;
    const uint64_t max_tails = limits ? limits->max_state_bytes[2] : UINT64_MAX;
    const uint64_t max_dead  = limits ? limits->max_state_bytes[3] : UINT64_MAX;
    const uint64_t max_bpos  = limits ? limits->max_state_bytes[4] : UINT64_MAX;
    if (!rd.vec(sc.live.ple, max_ple) || !rd.vec(sc.live.tails, max_tails) ||
        !rd.vec(sc.live.dead, max_dead) || !rd.vec(sc.live.block_pos, max_bpos)) {
        error = "delta_v2 restore: live running state exceeds limits or truncated";
        return false;
    }

    uint64_t n_ckpts = 0;
    const uint64_t max_ckpts = limits ? limits->max_checkpoints : UINT64_MAX;
    if (!rd.pod(n_ckpts) || n_ckpts > max_ckpts) {
        error = "delta_v2 restore: checkpoint count exceeds limit";
        return false;
    }
    sc.checkpoints.resize(static_cast<size_t>(n_ckpts));
    for (auto& c : sc.checkpoints) {
        c.shared_payload.reset();
        c.gdn_l2_compressed = false;
        c.gdn_uncompressed_bytes = 0;
        if (!rd.vec(c.ids, max_tok)) { error = "delta_v2 restore: checkpoint ids error"; return false; }
        uint64_t n_ci = 0;
        if (!rd.pod(n_ci) || n_ci > max_tok) { error = "delta_v2 restore: checkpoint imgs count error"; return false; }
        c.imgs.resize(static_cast<size_t>(n_ci));
        for (auto& k : c.imgs) {
            if (!rd.pod(k.start) || !rd.pod(k.hash)) { error = "delta_v2 restore: checkpoint imgs truncated"; return false; }
        }
        uint8_t cp_pin = 0;
        if (!rd.vec(c.gdn, max_gdn) || !rd.vec(c.ple, max_ple) || !rd.vec(c.tails, max_tails) ||
            !rd.vec(c.dead, max_dead) || !rd.vec(c.block_pos, max_bpos) ||
            !rd.pod(c.used) || !rd.pod(cp_pin)) {
            error = "delta_v2 restore: checkpoint state truncated or exceeds limit";
            return false;
        }
        c.pinned = (cp_pin != 0u);
    }

    uint64_t n_kv = 0;
    constexpr uint64_t kHardMaxKvLayers = 256ULL;
    constexpr uint64_t kHardMaxKvPartBytes = uint64_t(4) << 30;    // 4 GiB per part cap when limits==nullptr
    constexpr uint64_t kHardMaxTotalKvBytes = uint64_t(64) << 30;  // 64 GiB total cap when limits==nullptr
    const uint64_t max_kv_layers = limits ? limits->max_kv_layers : kHardMaxKvLayers;
    if (!rd.pod(n_kv) || n_kv > max_kv_layers) {
        error = "delta_v2 restore: KV layer count exceeds limit";
        return false;
    }
    sc.kv.resize(static_cast<size_t>(n_kv));
    for (size_t l = 0; l < sc.kv.size(); ++l) {
        auto& k = sc.kv[l];
        int64_t fmt = 0;
        if (!rd.pod(fmt) || !rd.pod(k.cells) || !rd.pod(k.heads) || !rd.pod(k.head_dim) ||
            !rd.pod(k.page_size) || !rd.pod(k.pooled_rows) || !rd.pod(k.idx_dim)) {
            error = "delta_v2 restore: KV layer descriptor truncated";
            return false;
        }
        k.format = static_cast<int>(fmt);
        for (int p = 0; p < 5; ++p) {
            uint64_t psz = 0;
            if (!rd.pod(psz)) { error = "delta_v2 restore: KV part size truncated"; return false; }
            if (limits && l < limits->max_kv_bytes.size()) {
                if (psz > limits->max_kv_bytes[l][static_cast<size_t>(p)]) {
                    error = "delta_v2 restore: KV part size exceeds runtime limit";
                    return false;
                }
            } else if (psz > kHardMaxKvPartBytes) {
                error = "delta_v2 restore: KV part size exceeds hard safety cap";
                return false;
            }
            if (psz > UINT64_MAX - computed_total ||
                (!limits && computed_total + psz > kHardMaxTotalKvBytes)) {
                error = "delta_v2 restore: total KV allocation exceeds safety cap";
                return false;
            }
            if (psz > 0) {
                kv_part_mut(k, p).resize_for_overwrite(static_cast<size_t>(psz));
                spans_out.push_back(KvPartSpan{stage_idx, l, p, computed_total, psz});
                computed_total += psz;
            }
        }
    }
    return true;
}

template <typename SavedConvT, typename LimitsT>
inline bool deserialize_meta_and_alloc_kv(const std::vector<uint8_t>& blob,
                                          const LimitsT* limits,
                                          SavedConvT& img,
                                          std::vector<KvPartSpan>& spans_out,
                                          uint64_t& qsa_total_out,
                                          uint64_t& qsa_chunk_bytes_out,
                                          uint64_t& qsa_full_chunks_out,
                                          uint64_t& qsa_tail_bytes_out,
                                          std::string& error,
                                          const std::vector<LimitsT>* stage_limits = nullptr,
                                          std::vector<uint64_t>* stage_gdn_bytes_out = nullptr) {
    MetaReader rd{blob.data(), blob.size(), 0, true};
    uint32_t magic = 0, ver = 0;
    if (!rd.pod(magic) || magic != kDeltaV2MetaBlobMagic || !rd.pod(ver) || (ver != 1u && ver != 2u)) {
        error = "delta_v2 restore: invalid metadata blob magic/version";
        return false;
    }
    for (auto& g : img.geometry) {
        if (!rd.pod(g)) { error = "delta_v2 restore: truncated geometry"; return false; }
    }
    if (limits && limits->geometry && *limits->geometry != img.geometry) {
        error = "delta_v2 restore: geometry mismatch";
        return false;
    }
    uint8_t cvec_u8 = 0, pinned_u8 = 0;
    uint16_t pad16 = 0;
    uint32_t pad32 = 0;
    uint64_t loop_key_u64 = 0;
    if (!rd.pod(img.layer_lo) || !rd.pod(img.layer_hi) || !rd.pod(cvec_u8) || !rd.pod(pinned_u8) ||
        !rd.pod(pad16) || !rd.pod(pad32) || !rd.pod(loop_key_u64) || !rd.pod(img.live.used) ||
        !rd.pod(qsa_total_out) || !rd.pod(qsa_chunk_bytes_out) || !rd.pod(qsa_full_chunks_out) ||
        !rd.pod(qsa_tail_bytes_out)) {
        error = "delta_v2 restore: truncated header metadata";
        return false;
    }
    (void) pad16; (void) pad32;
    if (limits && limits->layer_range &&
        (limits->layer_range->first != img.layer_lo || limits->layer_range->second != img.layer_hi)) {
        error = "delta_v2 restore: layer range mismatch";
        return false;
    }
    img.cvec = (cvec_u8 != 0u);
    img.live.pinned = (pinned_u8 != 0u);
    img.live.shared_payload.reset();
    img.live.gdn_l2_compressed = false;
    img.live.gdn_uncompressed_bytes = 0;
#ifdef STRATA_WITH_LOOP
    img.loop_key = loop_key_u64;
#else
    (void) loop_key_u64;
#endif

    spans_out.clear();
    if (stage_gdn_bytes_out) stage_gdn_bytes_out->clear();
    uint64_t computed_total = 0;
    if (!deserialize_stage_meta_body(rd, limits, 0u, img, spans_out, computed_total, error)) {
        return false;
    }

    if (ver == 1u) {
        if (stage_limits && !stage_limits->empty()) {
            error = "delta_v2 restore: single-stage snapshot cannot restore into multi-stage runtime";
            return false;
        }
    } else {
        uint64_t stage0_gdn_b = 0, n_stages = 0;
        if (!rd.pod(stage0_gdn_b) || !rd.pod(n_stages) || n_stages == 0u || n_stages > 32u) {
            error = "delta_v2 restore: invalid multi-stage header";
            return false;
        }
        if (stage_limits && stage_limits->size() != static_cast<size_t>(n_stages)) {
            error = "delta_v2 restore: multi-stage count mismatch vs runtime";
            return false;
        }
        if (stage_gdn_bytes_out) {
            stage_gdn_bytes_out->reserve(static_cast<size_t>(n_stages) + 1u);
            stage_gdn_bytes_out->push_back(stage0_gdn_b);
        }
        img.stage_images.resize(static_cast<size_t>(n_stages));
        for (size_t k = 0; k < img.stage_images.size(); ++k) {
            auto& st = img.stage_images[k];
            const LimitsT* st_lim = (stage_limits && k < stage_limits->size()) ? &(*stage_limits)[k] : nullptr;
            uint64_t st_gdn_b = 0;
            if (!rd.pod(st_gdn_b)) { error = "delta_v2 restore: truncated stage gdn len"; return false; }
            if (stage_gdn_bytes_out) stage_gdn_bytes_out->push_back(st_gdn_b);
            for (auto& g : st.geometry) {
                if (!rd.pod(g)) { error = "delta_v2 restore: truncated stage geometry"; return false; }
            }
            if (st_lim && st_lim->geometry && *st_lim->geometry != st.geometry) {
                error = "delta_v2 restore: stage geometry mismatch";
                return false;
            }
            uint8_t scvec = 0, spin = 0;
            uint16_t sp16 = 0;
            uint32_t sp32 = 0;
            uint64_t sloop = 0;
            if (!rd.pod(st.layer_lo) || !rd.pod(st.layer_hi) || !rd.pod(scvec) || !rd.pod(spin) ||
                !rd.pod(sp16) || !rd.pod(sp32) || !rd.pod(sloop) || !rd.pod(st.live.used)) {
                error = "delta_v2 restore: truncated stage header";
                return false;
            }
            (void) sp16; (void) sp32;
            if (st_lim && st_lim->layer_range &&
                (st_lim->layer_range->first != st.layer_lo || st_lim->layer_range->second != st.layer_hi)) {
                error = "delta_v2 restore: stage layer range mismatch";
                return false;
            }
            st.cvec = (scvec != 0u);
            st.live.pinned = (spin != 0u);
            st.live.shared_payload.reset();
            st.live.gdn_l2_compressed = false;
            st.live.gdn_uncompressed_bytes = 0;
#ifdef STRATA_WITH_LOOP
            st.loop_key = sloop;
#else
            (void) sloop;
#endif
            if (!deserialize_stage_meta_body(rd, st_lim, k + 1u, st, spans_out, computed_total, error)) {
                return false;
            }
        }
    }

    if (computed_total != qsa_total_out) {
        error = "delta_v2 restore: QSA byte sum mismatch";
        return false;
    }
    if (qsa_full_chunks_out > 0 &&
        (qsa_chunk_bytes_out == 0 || qsa_full_chunks_out * qsa_chunk_bytes_out + qsa_tail_bytes_out != qsa_total_out)) {
        error = "delta_v2 restore: QSA chunk/tail math mismatch";
        return false;
    }
    if (qsa_full_chunks_out == 0 && qsa_tail_bytes_out != qsa_total_out) {
        error = "delta_v2 restore: QSA tail-only math mismatch";
        return false;
    }
    return rd.pos == rd.len;
}

}  // namespace nvme_bridge_detail

/// Strictly READ-ONLY Merkle prefix lookup for int64 prompt buffers on BGEND resume (never calls observe()).
inline size_t conv_bgend_merkle_lookup_i64_agx(const int64_t* req_ids, size_t req_n) noexcept {
    if (!env().merkle_cursor && !conv_nvme_persist_enabled_agx()) return 0;
    const auto res = conv_merkle_ring_agx().lookup_i64(req_ids, req_n);
    return res.hit ? res.match.lcp_tokens : 0;
}

/// Full zero-copy Delta V2 save of a `SavedConversation` with REAL QSA chunks streamed into
/// `<spill_dir>/agx_v2/s_<serial>.qsa.delta` + Ping-Pong `.gdn.slots` (NO V1 double-write).
template <typename PathT, typename IdentityT, typename SavedConvT>
inline bool conv_nvme_save_saved_conv_v2_agx(const PathT& spill_dir,
                                             uint64_t serial,
                                             const IdentityT& id,
                                             const SavedConvT& img,
                                             bool durable,
                                             uint64_t& actual_bytes_out,
                                             uint64_t& qsa_chunks_out,
                                             uint64_t& qsa_chunk_bytes_out,
                                             uint64_t& slot_bytes_out,
                                             std::string& error,
                                             uint64_t chunk_bytes_override = 0u) {
    actual_bytes_out = 0;
    qsa_chunks_out = 0;
    qsa_chunk_bytes_out = 0;
    slot_bytes_out = 0;
    if (!conv_nvme_delta_v2_enabled_agx()) {
        error = "nvme_delta_v2_disabled";
        return false;
    }
    const std::filesystem::path sdir(spill_dir);
    if (sdir.empty() || img.live.ids.empty()) {
        error = "delta_v2 save: empty spill_dir or live ids";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path v2_dir = sdir / "agx_v2";
    std::filesystem::create_directories(v2_dir, ec);
    if (ec) {
        error = "delta_v2 save: cannot create agx_v2 dir: " + ec.message();
        return false;
    }

    const std::string key_hex = nvme_bridge_detail::serial_key_hex(serial);
    const std::string prefix = (v2_dir / key_hex).string();
    const std::string lock_path = (v2_dir / ".shard.lock").string();
    const auto key_bytes = strata::core::delta_v2_detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(key_hex.data()), key_hex.size());

    // Build real zero-copy QSA chunk spans over all SavedConversation::kv buffers.
    std::vector<nvme_bridge_detail::KvPartSpan> kv_spans;
    const uint64_t total_qsa_bytes = nvme_bridge_detail::build_kv_spans(img, kv_spans);
    const uint64_t chunk_sz = (chunk_bytes_override >= strata::core::kDeltaV2AlignBytes &&
                               (chunk_bytes_override % strata::core::kDeltaV2AlignBytes) == 0u)
        ? chunk_bytes_override
        : uint64_t(strata::core::kDeltaV2QsaChunkBytesQ4);
    const uint64_t n_full_chunks = total_qsa_bytes / chunk_sz;
    const uint64_t tail_bytes = total_qsa_bytes % chunk_sz;

    std::vector<uint8_t> qsa_tail(static_cast<size_t>(tail_bytes));
    if (tail_bytes > 0) {
        if (!nvme_bridge_detail::read_kv_range(img, kv_spans, n_full_chunks * chunk_sz,
                                               qsa_tail.data(), static_cast<size_t>(tail_bytes))) {
            error = "delta_v2 save: failed to pack qsa_tail";
            return false;
        }
    }

    // Materialize live GDN payload across stage 0 (and stage_images[0..N-1] for PP2/PP4).
    const bool multi_stage = !img.stage_images.empty();
    std::vector<uint8_t> combined_gdn;
    std::vector<uint64_t> stage_gdn_bytes;
    const uint8_t* gdn_ptr = nullptr;
    size_t gdn_len = 0;
    bool live_gdn_is_compressed = false;
    if (!multi_stage) {
        const auto& live_gdn_ref = img.live.shared_payload ? img.live.shared_payload->gdn : img.live.gdn;
        if (img.live.gdn_l2_compressed) {
            if (!strata::core::gdn_l2_validate_blob(
                    live_gdn_ref.data(), live_gdn_ref.size(), img.live.gdn_uncompressed_bytes)) {
                error = "delta_v2 save: invalid L2 compressed GDN blob (expected NLV1/GDN1/GDNA)";
                return false;
            }
            live_gdn_is_compressed = true;
        }
        gdn_ptr = live_gdn_ref.empty() ? nullptr : live_gdn_ref.data();
        gdn_len = live_gdn_ref.size();
    } else {
        const size_t total_stages = 1u + img.stage_images.size();
        stage_gdn_bytes.reserve(total_stages);
        size_t sum_gdn = 0;
        for (size_t s = 0; s < total_stages; ++s) {
            const auto& sc = nvme_bridge_detail::stage_conv_const(img, s);
            const auto& raw_ref = sc.live.shared_payload ? sc.live.shared_payload->gdn : sc.live.gdn;
            size_t stage_raw_sz = raw_ref.size();
            if (sc.live.gdn_l2_compressed) {
                if (!strata::core::gdn_l2_validate_blob(
                        raw_ref.data(), raw_ref.size(), sc.live.gdn_uncompressed_bytes)) {
                    error = "delta_v2 save: invalid multi-stage L2 compressed GDN blob";
                    return false;
                }
                stage_raw_sz = sc.live.gdn_uncompressed_bytes;
            }
            stage_gdn_bytes.push_back(static_cast<uint64_t>(stage_raw_sz));
            sum_gdn += stage_raw_sz;
        }
        combined_gdn.resize(sum_gdn);
        size_t write_off = 0;
        for (size_t s = 0; s < total_stages; ++s) {
            const auto& sc = nvme_bridge_detail::stage_conv_const(img, s);
            const auto& raw_ref = sc.live.shared_payload ? sc.live.shared_payload->gdn : sc.live.gdn;
            const size_t stage_raw_sz = static_cast<size_t>(stage_gdn_bytes[s]);
            if (stage_raw_sz > 0u) {
                if (sc.live.gdn_l2_compressed) {
                    std::string derr;
                    if (!strata::core::gdn_l2_decompress_into_bytes(
                            raw_ref.data(), raw_ref.size(), combined_gdn.data() + write_off,
                            stage_raw_sz, derr, /*max_threads=*/0u)) {
                        error = "delta_v2 save: failed to unpack multi-stage L2 compressed GDN: " + derr;
                        return false;
                    }
                } else {
                    std::memcpy(combined_gdn.data() + write_off, raw_ref.data(), stage_raw_sz);
                }
                write_off += stage_raw_sz;
            }
        }
        gdn_ptr = combined_gdn.empty() ? nullptr : combined_gdn.data();
        gdn_len = combined_gdn.size();
    }

    std::vector<uint8_t> meta_blob;
    if (!nvme_bridge_detail::serialize_meta_blob(img, total_qsa_bytes, chunk_sz, n_full_chunks,
                                                 tail_bytes, meta_blob, error,
                                                 multi_stage ? &stage_gdn_bytes : nullptr)) {
        return false;
    }

    const uint64_t tokens_bytes = static_cast<uint64_t>(img.live.ids.size()) * sizeof(int32_t);
    const uint64_t slot_payload_uncomp =
        static_cast<uint64_t>(gdn_len) + static_cast<uint64_t>(meta_blob.size()) +
        static_cast<uint64_t>(qsa_tail.size()) + tokens_bytes;
    const uint64_t min_slot_need = strata::core::delta_v2_detail::align_up_4k(
        static_cast<size_t>(slot_payload_uncomp + strata::core::kDeltaV2SlotHeaderBytes + (1ULL << 20)));
    const uint64_t eff_slot_bytes = std::max<uint64_t>(strata::core::nvme_delta_slot_bytes_default(), min_slot_need);
    const uint64_t est_bytes = slot_payload_uncomp + total_qsa_bytes + strata::core::kDeltaV2SlotHeaderBytes;

    uint64_t backoff_ms = 0;
    const char* why = nullptr;
    bool reserved_as_hard_base = false;
    if (!conv_delta_v2_precheck_tbw_agx(/*is_base=*/true, static_cast<uint64_t>(img.live.ids.size()),
                                        /*hits=*/1, est_bytes, backoff_ms, &why, &reserved_as_hard_base)) {
        (void) backoff_ms;
        error = why ? why : "tbw_hard_cap";
        return false;
    }

    strata::core::DeltaV2CommitRequest req{};
    req.base_path_prefix = prefix;
    req.shard_lock_path = lock_path;
    req.commit_seq = 1u;
    req.t_leaf = static_cast<uint64_t>(img.live.ids.size());
    req.already_committed_chunks = 0u;
    req.qsa_chunk_bytes = chunk_sz;
    req.slot_bytes = eff_slot_bytes;
    req.model_fp = id.model;
    req.config_fp = id.config;
    req.session_key = key_bytes;
    req.use_v3 = env().nvme_delta_v3;
    req.gdn_mode = live_gdn_is_compressed ? strata::core::GdnCompressMode::Fp32ExpSplitLz4
                                          : strata::core::GdnCompressMode::None;
    req.delta_chunk_count = n_full_chunks;
    if (n_full_chunks > 0) {
        req.pack_delta_chunk = [&](uint64_t chunk_idx, uint8_t* dst_aligned, size_t cbytes) -> bool {
            return nvme_bridge_detail::read_kv_range(img, kv_spans, chunk_idx * cbytes, dst_aligned, cbytes);
        };
    }
    req.gdn_payload = gdn_ptr;
    req.gdn_payload_bytes = gdn_len;
    req.idx_tail = meta_blob.empty() ? nullptr : meta_blob.data();
    req.idx_tail_bytes = meta_blob.size();
    req.qsa_tail = qsa_tail.empty() ? nullptr : qsa_tail.data();
    req.qsa_tail_bytes = qsa_tail.size();
    req.token_ids = img.live.ids.data();
    req.token_count = img.live.ids.size();
    req.durable = durable;

    const auto res = strata::core::nvme_delta_v2_commit(req);
    if (!res.ok) {
        conv_delta_v2_release_tbw_agx(est_bytes, reserved_as_hard_base);
        error = res.error;
        return false;
    }

    const uint64_t actual = res.bytes_written_qsa + res.bytes_written_gdn;
    conv_delta_v2_commit_tbw_agx(est_bytes, actual, /*is_base=*/true, reserved_as_hard_base);
    if (id.model != 0 || id.config != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(id.model, id.config));
    }
    // Always register into live Bloom index (zero byte-cap rejection on 500 MiB+ multi-stage snapshots).
    conv_tier0_index_agx().register_cache_key(key_hex);
    const std::string tok_key = strata::core::SharedKvTier0Index::token_prefix_key_hex(
        img.live.ids.data(), img.live.ids.size());
    if (!tok_key.empty()) conv_tier0_index_agx().register_cache_key(tok_key);
    (void) conv_tier0_index_agx().insert(key_hex, static_cast<size_t>(std::max<uint64_t>(actual, 1u)), false);
    conv_merkle_ring_agx().observe(img.live.ids.data(), img.live.ids.size(), serial);

    actual_bytes_out = nvme_bridge_detail::v2_disk_bytes_on_disk(sdir, serial);
    if (actual_bytes_out == 0) actual_bytes_out = actual;
    qsa_chunks_out = n_full_chunks;
    qsa_chunk_bytes_out = chunk_sz;
    slot_bytes_out = eff_slot_bytes;
    return true;
}

/// Full zero-copy Delta V2 restore into `SavedConversation& img` (NO `(void)img` discard).
/// Supports both single-stage (v1 meta) and multi-stage PP2/PP4 `stage_images` (v2 meta).
template <typename PathT, typename IdentityT, typename SavedConvT, typename LimitsT = void>
inline bool conv_nvme_restore_saved_conv_v2_agx(const PathT& spill_dir,
                                                uint64_t serial,
                                                const IdentityT& id,
                                                SavedConvT& img_out,
                                                std::string& error,
                                                uint64_t slot_bytes_hint = 0u,
                                                const LimitsT* limits = nullptr,
                                                size_t* bytes_read_out = nullptr,
                                                const std::vector<LimitsT>* stage_limits = nullptr) {
    const std::filesystem::path sdir(spill_dir);
    if (sdir.empty()) {
        error = "delta_v2 restore: empty spill_dir";
        return false;
    }
    if (id.model != 0 || id.config != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(id.model, id.config));
    }
    const std::string key_hex = nvme_bridge_detail::serial_key_hex(serial);
    const std::filesystem::path v2_dir = sdir / "agx_v2";
    const std::string prefix = (v2_dir / key_hex).string();
    const std::string lock_path = (v2_dir / ".shard.lock").string();
    const auto key_bytes = strata::core::delta_v2_detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(key_hex.data()), key_hex.size());

    SavedConvT parsed{};
    std::vector<nvme_bridge_detail::KvPartSpan> kv_spans;
    std::vector<uint64_t> stage_gdn_bytes;
    uint64_t qsa_total = 0, qsa_chunk_sz = 0, qsa_full_chunks = 0, qsa_tail_sz = 0;
    std::string meta_err;

    auto on_meta = [&](const strata::core::DeltaV2RestoreResult& cand) -> bool {
        parsed = SavedConvT{};
        kv_spans.clear();
        stage_gdn_bytes.clear();
        meta_err.clear();
        if constexpr (std::is_void_v<LimitsT>) {
            struct DummyLimits {
                std::optional<std::array<int64_t, 18>> geometry;
                std::optional<std::pair<int64_t, int64_t>> layer_range;
                uint64_t max_tokens = UINT64_MAX;
                uint64_t max_checkpoints = UINT64_MAX;
                uint64_t max_kv_layers = UINT64_MAX;
                std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
                std::vector<std::array<uint64_t, 5>> max_kv_bytes;
            };
            const DummyLimits* no_lim = nullptr;
            const std::vector<DummyLimits>* no_slim = nullptr;
            if (!nvme_bridge_detail::deserialize_meta_and_alloc_kv(
                    cand.idx_tail, no_lim, parsed, kv_spans, qsa_total, qsa_chunk_sz,
                    qsa_full_chunks, qsa_tail_sz, meta_err, no_slim, &stage_gdn_bytes)) {
                return false;
            }
        } else {
            if (!nvme_bridge_detail::deserialize_meta_and_alloc_kv(
                    cand.idx_tail, limits, parsed, kv_spans, qsa_total, qsa_chunk_sz,
                    qsa_full_chunks, qsa_tail_sz, meta_err, stage_limits, &stage_gdn_bytes)) {
                return false;
            }
            if (limits && cand.token_ids.size() > limits->max_tokens) {
                meta_err = "delta_v2 restore: token count exceeds runtime limit";
                return false;
            }
        }
        if (cand.committed_qsa_chunks != qsa_full_chunks || cand.qsa_tail.size() != qsa_tail_sz) {
            meta_err = "delta_v2 restore: QSA chunk/tail count mismatch vs slot header";
            return false;
        }
        return true;
    };

    auto on_chunk = [&](uint64_t chunk_idx, const uint8_t* data, size_t cbytes) -> bool {
        if (chunk_idx >= qsa_full_chunks || cbytes != qsa_chunk_sz) return false;
        return nvme_bridge_detail::write_kv_range(parsed, kv_spans, chunk_idx * cbytes, data, cbytes);
    };

    const uint64_t eff_hint = slot_bytes_hint > 0 ? slot_bytes_hint : strata::core::nvme_delta_slot_bytes_default();
    const auto rr = strata::core::nvme_delta_v2_restore(
        prefix, id.model, id.config, &key_bytes, eff_hint, nullptr, lock_path, on_meta, on_chunk);
    if (!rr.ok) {
        error = !meta_err.empty() ? meta_err : rr.error;
        return false;
    }

    // Apply QSA tail (< chunk_sz) into the final bytes of img.kv (and stage_images).
    if (qsa_tail_sz > 0) {
        if (!nvme_bridge_detail::write_kv_range(parsed, kv_spans, qsa_full_chunks * qsa_chunk_sz,
                                                rr.qsa_tail.data(), static_cast<size_t>(qsa_tail_sz))) {
            error = "delta_v2 restore: failed to unpack qsa_tail";
            return false;
        }
    }

    // Apply live token_ids and GDN payload (single-stage or multi-stage PP2/PP4 slice).
    parsed.live.ids = rr.token_ids;
    if (parsed.stage_images.empty()) {
        if (rr.gdn_mode == strata::core::GdnCompressMode::Fp32ExpSplitLz4) {
            const uint32_t gdn_magic = (rr.gdn_payload.size() >= 4u)
                ? strata::core::gdn_detail::load_u32_le(rr.gdn_payload.data())
                : 0u;
            size_t expected_gdn_raw = 0u;
            if (!strata::core::gdn_is_lossless_blob_magic(gdn_magic) ||
                !strata::core::gdn_l2_inspect_uncompressed_bytes(
                    rr.gdn_payload.data(), rr.gdn_payload.size(), expected_gdn_raw)) {
                error = "delta_v2 restore: invalid lossless GDN header (expected NLV1/GDN1/GDNA)";
                return false;
            }
            if constexpr (!std::is_void_v<LimitsT>) {
                if (limits && expected_gdn_raw > limits->max_state_bytes[0]) {
                    error = "delta_v2 restore: decompressed live GDN bytes exceed runtime limit";
                    return false;
                }
            }
            std::string derr;
            if (!strata::core::gdn_l2_decompress_raw_bytes(
                    rr.gdn_payload.data(), rr.gdn_payload.size(), expected_gdn_raw,
                    parsed.live.gdn, derr, /*max_threads=*/0u)) {
                error = "delta_v2 restore: lossless GDN decompress failed: " + derr;
                return false;
            }
        } else {
            parsed.live.gdn = rr.gdn_payload;
        }
        if constexpr (!std::is_void_v<LimitsT>) {
            if (limits && parsed.live.gdn.size() > limits->max_state_bytes[0]) {
                error = "delta_v2 restore: live GDN bytes exceed runtime limit";
                return false;
            }
        }
    } else {
        const size_t total_stages = 1u + parsed.stage_images.size();
        if (stage_gdn_bytes.size() != total_stages) {
            error = "delta_v2 restore: missing multi-stage GDN partition sizes";
            return false;
        }
        uint64_t expected_sum = 0;
        for (uint64_t b : stage_gdn_bytes) {
            if (b > std::numeric_limits<uint64_t>::max() - expected_sum) {
                error = "delta_v2 restore: multi-stage GDN byte sum overflow";
                return false;
            }
            expected_sum += b;
        }
        if (expected_sum != static_cast<uint64_t>(rr.gdn_payload.size())) {
            error = "delta_v2 restore: multi-stage GDN payload size mismatch";
            return false;
        }
        size_t off = 0;
        for (size_t s = 0; s < total_stages; ++s) {
            auto& sc = nvme_bridge_detail::stage_conv_mut(parsed, s);
            const uint64_t sb64 = stage_gdn_bytes[s];
            if (sb64 > static_cast<uint64_t>(rr.gdn_payload.size() - off)) {
                error = "delta_v2 restore: multi-stage GDN slice out of bounds";
                return false;
            }
            const size_t sb = static_cast<size_t>(sb64);
            if constexpr (!std::is_void_v<LimitsT>) {
                const LimitsT* slim = (s == 0u)
                    ? limits
                    : ((stage_limits && (s - 1u) < stage_limits->size()) ? &(*stage_limits)[s - 1u] : nullptr);
                if (slim && sb > slim->max_state_bytes[0]) {
                    error = "delta_v2 restore: stage live GDN bytes exceed runtime limit";
                    return false;
                }
            }
            sc.live.gdn.resize(sb);
            if (sb > 0u) std::memcpy(sc.live.gdn.data(), rr.gdn_payload.data() + off, sb);
            off += sb;
            if (s > 0u) sc.live.ids = rr.token_ids;
        }
    }

    img_out = std::move(parsed);
    if (bytes_read_out) *bytes_read_out = static_cast<size_t>(rr.bytes_read);
    return true;
}

/// Primary single-write Delta V2 NVMe offload writer called directly by `ConversationSpill::put`:
/// writes Delta V2 `.gdn.slots` + `.qsa.delta` ONCE + a 128 B `STRSESS\x02` stub at `session_path`,
/// bypassing the multi-hundred-MiB uncompressed V1 (`STRSESS\x01`) write completely.
template <typename PathT, typename IdentityT, typename SavedConvT>
inline bool conv_nvme_spill_write_v2_agx(const PathT& spill_dir,
                                         uint64_t serial,
                                         const PathT& session_path,
                                         const SavedConvT& img,
                                         const IdentityT& id,
                                         size_t& bytes_written_out,
                                         std::string& error,
                                         bool durable = true,
                                         uint64_t chunk_bytes_override = 0u) {
    bytes_written_out = 0;
    uint64_t v2_disk_bytes = 0, qsa_chunks = 0, qsa_chunk_bytes = 0, slot_bytes = 0;
    if (!conv_nvme_save_saved_conv_v2_agx(spill_dir, serial, id, img, durable,
                                          v2_disk_bytes, qsa_chunks, qsa_chunk_bytes, slot_bytes,
                                          error, chunk_bytes_override)) {
        return false;
    }
    const std::string key_hex = nvme_bridge_detail::serial_key_hex(serial);
    const auto key_bytes = strata::core::delta_v2_detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(key_hex.data()), key_hex.size());
    DeltaV2SessionStub stub{};
    std::memcpy(stub.magic, kDeltaV2SessionStubMagic, 8);
    stub.version = kDeltaV2SessionStubVer;
    stub.flags = (qsa_chunks > 0 ? 1u : 0u) |
                 (img.live.gdn_l2_compressed ? 2u : 0u) |
                 (!img.stage_images.empty() ? 4u : 0u);
    stub.model_fp = id.model;
    stub.config_fp = id.config;
    stub.serial = serial;
    stub.v2_disk_bytes = v2_disk_bytes;
    stub.qsa_chunks = qsa_chunks;
    stub.qsa_chunk_bytes = qsa_chunk_bytes;
    stub.slot_bytes = slot_bytes;
    stub.token_count = static_cast<uint64_t>(img.live.ids.size());
    std::memcpy(stub.key_sha256, key_bytes.data(), 32);
    std::memcpy(stub.end_magic, kDeltaV2SessionStubEnd, 8);
    stub.reserved = static_cast<uint32_t>(img.stage_images.size());
    stub.header_crc32c = 0;
    stub.header_crc32c = strata::core::delta_v2_detail::crc32c(&stub, offsetof(DeltaV2SessionStub, header_crc32c));

    if (!nvme_bridge_detail::write_stub_atomic(std::filesystem::path(session_path), stub, error)) {
        nvme_bridge_detail::v2_remove_files_for_serial(std::filesystem::path(spill_dir), serial);
        return false;
    }
    bytes_written_out = static_cast<size_t>(sizeof(stub) + v2_disk_bytes);
    return true;
}

/// Primary Delta V2 NVMe offload reader called by `ConversationSpill::take_serial`:
/// checks `session_path` magic; returns `is_v2_out=false` for V1 (`STRSESS\x01`) files so V1 read fallback
/// executes untouched. For V2 (`STRSESS\x02`), restores the full `SavedConversation` (single or multi-stage).
template <typename PathT, typename IdentityT, typename LimitsT, typename SavedConvT>
inline bool conv_nvme_spill_read_v2_agx(const PathT& spill_dir,
                                        const PathT& session_path,
                                        const IdentityT& id,
                                        const LimitsT& limits,
                                        SavedConvT& out,
                                        size_t& bytes_read_out,
                                        bool& is_v2_out,
                                        std::string& error,
                                        const std::vector<LimitsT>* stage_limits = nullptr) {
    bytes_read_out = 0;
    DeltaV2SessionStub stub{};
    if (!nvme_bridge_detail::try_read_stub(std::filesystem::path(session_path), id.model, id.config,
                                           stub, is_v2_out, error)) {
        return false;
    }
    if (limits.admit) {
        std::string why;
        const uint64_t est_ram = stub.v2_disk_bytes + (uint64_t(16) << 20);
        if (!limits.admit(est_ram, why)) {
            error = "delta_v2 restore: " + why;
            return false;
        }
    }
    return conv_nvme_restore_saved_conv_v2_agx(
        spill_dir, stub.serial, id, out, error, stub.slot_bytes, &limits, &bytes_read_out, stage_limits);
}

/// Cold-boot adoption hook: registers adopted persistent SSD entries into `conv_tier0_index_agx()`
/// so `/health` immediately serves a non-zero 256 B Bloom `cache_digest` + `cache_epoch > 0` + `compat_key`.
template <typename IdentityT>
inline void conv_nvme_on_spill_adopted_agx(uint64_t serial, const IdentityT& id,
                                           const std::vector<int32_t>& live_ids) {
    if (id.model != 0 || id.config != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(id.model, id.config));
    }
    const uint64_t local_ser = serial & 0xFFFFFFFFULL;
    conv_tier0_index_agx().register_cache_key(nvme_bridge_detail::serial_key_hex(local_ser));
    const std::string tok_key = strata::core::SharedKvTier0Index::token_prefix_key_hex(
        live_ids.data(), live_ids.size());
    if (!tok_key.empty()) conv_tier0_index_agx().register_cache_key(tok_key);
}

/// Spill eviction/drop hook: removes evicted key from live Bloom and appends to `evicted_keys`.
inline void conv_nvme_on_spill_dropped_agx(uint64_t serial, const std::vector<int32_t>& live_ids) {
    const uint64_t local_ser = serial & 0xFFFFFFFFULL;
    (void) conv_tier0_index_agx().evict_cache_key(nvme_bridge_detail::serial_key_hex(local_ser), true);
    const std::string tok_key = strata::core::SharedKvTier0Index::token_prefix_key_hex(
        live_ids.data(), live_ids.size());
    if (!tok_key.empty()) (void) conv_tier0_index_agx().evict_cache_key(tok_key, true);
}

/// L2 RAM cache park hook: reflects parked L2 snapshots in `cache_digest` + `cache_epoch`.
inline void conv_nvme_on_l2_parked_agx(uint64_t serial, const std::vector<int32_t>& live_ids) {
    char kbuf[32]{};
    std::snprintf(kbuf, sizeof(kbuf), "l2_%016llx", static_cast<unsigned long long>(serial));
    conv_tier0_index_agx().register_cache_key(std::string(kbuf));
    const std::string tok_key = strata::core::SharedKvTier0Index::token_prefix_key_hex(
        live_ids.data(), live_ids.size());
    if (!tok_key.empty()) conv_tier0_index_agx().register_cache_key(tok_key);
}

/// Spill-save bridge hook called after `spill.put()` succeeds in `generate.cpp`.
/// When `spill.put()` already wrote a single V2 (`STRSESS\x02`) entry, skips any redundant write (zero double-write).
/// When called directly (or on V1-only persist), records TBW/Tier0/Merkle and writes real QSA chunks if V2 enabled.
template <typename PathT, typename IdentityT, typename SavedConvT>
inline bool conv_nvme_on_spill_saved_agx(const PathT& spill_dir, uint64_t serial, const IdentityT& id,
                                         const SavedConvT& img, bool foreground) {
    if (!conv_nvme_persist_enabled_agx()) {
        conv_delta_v2_commit_tbw_agx(img.bytes(), img.bytes(), true);
        return true;
    }
    const std::filesystem::path sdir(spill_dir);
    const std::filesystem::path sess_file = sdir / ("conv-" + std::to_string(serial) + ".session");
    if (conv_nvme_delta_v2_enabled_agx() && nvme_bridge_detail::is_v2_stub_file(sess_file)) {
        // Already committed ONCE inside ConversationSpill::put via conv_nvme_spill_write_v2_agx (no V1 double-write).
        return true;
    }
    if (conv_nvme_delta_v2_enabled_agx() && !sdir.empty() && !img.live.ids.empty()) {
        uint64_t actual = 0, qchunks = 0, qchunk_b = 0, sbytes = 0;
        std::string v2_err;
        return conv_nvme_save_saved_conv_v2_agx(
            sdir, serial, id, img, foreground, actual, qchunks, qchunk_b, sbytes, v2_err);
    }
    // V1-only persistence telemetry update.
    conv_delta_v2_commit_tbw_agx(img.bytes(), img.bytes(), true);
    if (id.model != 0 || id.config != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(id.model, id.config));
    }
    const std::string key_hex = nvme_bridge_detail::serial_key_hex(serial);
    (void) conv_tier0_index_agx().insert(key_hex, img.bytes(), false);
    if (!img.live.ids.empty()) {
        conv_merkle_ring_agx().observe(img.live.ids.data(), img.live.ids.size(), serial);
    }
    return true;
}

/// Spill-restore bridge hook: restores the full V2 image (GDN + metadata + checkpoints + real QSA chunks)
/// directly into `img` when needed (removing the legacy `(void)img` discard bug).
template <typename PathT, typename IdentityT, typename SavedConvT>
inline bool conv_nvme_on_spill_restored_agx(const PathT& spill_dir, uint64_t serial, const IdentityT& id,
                                            SavedConvT& img, bool force_apply = false) {
    if (!conv_nvme_persist_enabled_agx()) return false;
    if (id.model != 0 || id.config != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(id.model, id.config));
    }
    if (!conv_nvme_delta_v2_enabled_agx() || std::filesystem::path(spill_dir).empty()) return false;
    if (!force_apply && !img.live.ids.empty()) {
        // Already restored directly into `img` by ConversationSpill::take_serial (STRSESS\x02 or V1 fallback).
        return true;
    }
    std::string v2_err;
    return conv_nvme_restore_saved_conv_v2_agx(spill_dir, serial, id, img, v2_err);
}

}  // namespace strata::agx
#endif
