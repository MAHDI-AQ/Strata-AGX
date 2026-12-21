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
#include "strata/core/gdn_compress.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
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
inline constexpr uint32_t kDeltaV2QsaChunkTokens  = 64u;
inline constexpr uint32_t kDeltaV2QsaChunkBytesQ4 = 64u * 6400u;     // 409,600 B = 400 KiB = 100 x 4 KiB blocks
#ifdef STRATA_Q4_OPT
inline constexpr uint64_t kDeltaV2PingPongSlotDef = 68ULL << 20;     // 68 MiB per slot (fits 63.95 MiB lossless FP32 GDN+conv4+tail + margin)
inline constexpr uint64_t kDeltaV3PingPongSlotDef = 128ULL << 20;    // 128 MiB per slot (Delta V3 default; avoids resize on 512K ctx)
inline constexpr uint64_t kDeltaV2LegacyPingPongSlotDef = 48ULL << 20; // legacy on-disk 48 MiB stride compat
#else
inline constexpr uint64_t kDeltaV2PingPongSlotDef = 48ULL << 20;     // 48 MiB per slot (96 MiB total: Slot 0 + Slot 1)
inline constexpr uint64_t kDeltaV3PingPongSlotDef = 128ULL << 20;
#endif
inline constexpr uint32_t kDeltaV2SlotHeaderBytes = 4096u;           // 4 KiB-aligned slot header
inline constexpr uint32_t kQsaDeltaFlagIncludesPooled = 1u;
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
    static const std::array<uint32_t, 256> kTbl = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc = kTbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0u, data, len);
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

#if !defined(_WIN32)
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
    uint64_t gdn_payload_bytes;   // compressed GDN blob bytes (S + FP32 conv4)
    uint64_t idx_tail_bytes;      // stage metadata + pruned checkpoints + KV stride table
    uint64_t qsa_tail_bytes;      // <64-tok QSA (+ <16-row pooled in V3) remainder bytes
    uint64_t tokens_bytes;        // int32_t token IDs bytes
    uint64_t total_payload_bytes; // sum of 4 payload sections above
    uint64_t slot_bytes;          // stride between Slot 0 and Slot 1
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> parent_base_key{};
    uint32_t qsa_crc32c;          // cumulative CRC32C over committed .qsa.delta chunks [0 .. committed_qsa_chunks)
    uint32_t payload_crc32c;      // CRC32C over the contiguous payload [4096 .. 4096 + total_payload_bytes)
    uint32_t header_crc32c;       // CRC32C over header bytes with header_crc32c == 0
    uint32_t reserved;
    // Delta V3 extended fields (offset 192..255; legacy V2 CRC covers bytes [0..192)):
    uint64_t prefix64_hash64;           // prefix64 token hash for single-4K-read post-restart recovery
    uint32_t idx_block;                 // QSA indexer block stride
    uint32_t v3_flags;                  // bit 0 = kQsaDeltaFlagIncludesPooled
    uint64_t committed_prefix_hash64;   // hash over ALL committed QSA chunk tokens [0 .. committed_qsa_chunks * 64)
    uint8_t reserved_v3[40]{};          // explicit zero padding to 256 bytes (deterministic CRC coverage)
};
static_assert(offsetof(PingPongGdnSlotHeader, prefix64_hash64) == kPingPongGdnHeaderV2Size,
              "PingPongGdnSlotHeader V2 prefix layout must remain at 192 bytes");
static_assert(offsetof(PingPongGdnSlotHeader, committed_prefix_hash64) == 208,
              "PingPongGdnSlotHeader committed_prefix_hash64 offset must remain at 208 bytes");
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
    return h.version == 2u ? kPingPongGdnHeaderV2Size : sizeof(PingPongGdnSlotHeader);
}

}  // namespace delta_v2_detail

struct DeltaV2CommitRequest {
    std::string base_path_prefix;        // produces <prefix>.qsa.delta and <prefix>.gdn.slots
    std::string shard_lock_path;         // optional .shard.lock serialized with nvme_reaper.py
    uint64_t commit_seq = 1;             // monotonic sequence (Slot = commit_seq & 1)
    uint64_t t_leaf = 0;                 // total token count
    uint64_t already_committed_chunks = 0; // prior committed 64-tok QSA chunk count (append only delta!)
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
};

struct DeltaV2CommitResult {
    bool ok = false;
    bool cancelled = false;
    bool used_direct = false;
    uint32_t slot_written = 0;
    uint32_t qsa_crc32c = 0;
    uint64_t slot_bytes_used = 0;
    uint64_t qsa_chunks_appended = 0;
    uint64_t bytes_written_qsa = 0;
    uint64_t bytes_written_gdn = 0;
    std::string error;
};

struct DeltaV2RestoreResult {
    bool ok = false;
    bool rolled_back_to_prev_slot = false;
    bool compat_mismatch = false;
    uint32_t format_version = 2;
    uint32_t slot_used = 0;
    uint32_t qsa_crc32c = 0;
    uint64_t commit_seq = 0;
    uint64_t t_leaf = 0;
    uint64_t committed_qsa_chunks = 0;
    uint64_t qsa_chunk_bytes = 0;
    uint64_t slot_bytes = 0;
    uint64_t bytes_read = 0;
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
    if (h.gdn_payload_bytes > h.total_payload_bytes) return false;
    uint64_t sum = h.gdn_payload_bytes;
    if (h.idx_tail_bytes > h.total_payload_bytes - sum) return false;
    sum += h.idx_tail_bytes;
    if (h.qsa_tail_bytes > h.total_payload_bytes - sum) return false;
    sum += h.qsa_tail_bytes;
    if (h.tokens_bytes != h.total_payload_bytes - sum) return false;
    if (h.total_payload_bytes > h.slot_bytes - kDeltaV2SlotHeaderBytes) return false;
    if (h.committed_qsa_chunks > 0) {
        constexpr uint64_t kMaxQsaChunkBytes = uint64_t(64) << 20;
        if (h.qsa_chunk_bytes == 0 || (h.qsa_chunk_bytes % kDeltaV2AlignBytes) != 0 ||
            h.qsa_chunk_bytes > kMaxQsaChunkBytes) {
            return false;
        }
        if (h.committed_qsa_chunks > (UINT64_MAX - kDeltaV2SlotHeaderBytes) / h.qsa_chunk_bytes) {
            return false;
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
    if (req.qsa_chunk_bytes == 0 || (req.qsa_chunk_bytes % kDeltaV2AlignBytes) != 0) {
        res.error = "nvme_delta_v2_commit: qsa_chunk_bytes must be 4 KiB aligned";
        return res;
    }
    if (req.slot_bytes < kDeltaV2SlotHeaderBytes * 2 || (req.slot_bytes % kDeltaV2AlignBytes) != 0) {
        res.error = "nvme_delta_v2_commit: slot_bytes must be 4 KiB aligned";
        return res;
    }
    const size_t tokens_bytes = req.token_count * sizeof(int32_t);
    const uint64_t total_payload =
        uint64_t(req.gdn_payload_bytes) + uint64_t(req.idx_tail_bytes) +
        uint64_t(req.qsa_tail_bytes) + uint64_t(tokens_bytes);
    const uint64_t slot_write_bytes = kDeltaV2SlotHeaderBytes + delta_v2_detail::align_up_4k(static_cast<size_t>(total_payload));
    if (slot_write_bytes > req.slot_bytes) {
        res.error = "nvme_delta_v2_commit: GDN+tail payload exceeds ping-pong slot size";
        return res;
    }

    delta_v2_detail::ScopedShardLock shard_lk(req.shard_lock_path);

    const std::string qsa_path = req.base_path_prefix + ".qsa.delta";
    const std::string gdn_path = req.base_path_prefix + ".gdn.slots";

    // Recover running CRC32C of already_committed_chunks when caller did not supply it explicitly.
    uint32_t running_qsa_crc = req.has_prev_qsa_crc32c ? req.prev_qsa_crc32c : 0u;
    if (req.already_committed_chunks > 0 && !req.has_prev_qsa_crc32c) {
        bool pdir = false;
        int pfd = delta_v2_detail::open_odirect_ro(gdn_path, pdir);
        if (pfd >= 0) {
            delta_v2_detail::Aligned4KBuf phbuf(kDeltaV2SlotHeaderBytes);
            struct stat pst{};
            if (phbuf.ptr && ::fstat(pfd, &pst) == 0) {
                const uint64_t psz = static_cast<uint64_t>(pst.st_size);
                uint64_t best_seq = 0;
                for (uint32_t si = 0; si < 2; ++si) {
                    const uint64_t poff = uint64_t(si) * req.slot_bytes;
                    if (poff + kDeltaV2SlotHeaderBytes > psz) continue;
                    std::string perr;
                    if (!delta_v2_detail::pread_all(pfd, phbuf.ptr, kDeltaV2SlotHeaderBytes, poff, perr)) continue;
                    PingPongGdnSlotHeader ph{};
                    std::memcpy(&ph, phbuf.ptr, sizeof(ph));
                    if (!delta_v2_detail::is_valid_gdn_magic_ver(ph) || ph.commit_seq == 0) continue;
                    const uint32_t scrc = ph.header_crc32c;
                    ph.header_crc32c = 0;
                    if (delta_v2_detail::crc32c(&ph, delta_v2_detail::gdn_header_crc_size(ph)) != scrc) continue;
                    if (ph.committed_qsa_chunks == req.already_committed_chunks && ph.commit_seq >= best_seq) {
                        best_seq = ph.commit_seq;
                        running_qsa_crc = ph.qsa_crc32c;
                    }
                }
            }
            ::close(pfd);
        }
    }

    // Step 1: Append ONLY new 64-tok QSA (+ pooled in V3) chunks [already_committed_chunks .. end) via O_DIRECT
    // in coalesced 4 MiB batches, preceded by a 4 KiB-aligned QsaDeltaFileHeader at offset 0.
    uint64_t total_chunks = req.already_committed_chunks;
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
        if (req.already_committed_chunks == 0) {
            std::memset(qhdr_buf.ptr, 0, kDeltaV2SlotHeaderBytes);
            QsaDeltaFileHeader qh{};
            std::memcpy(qh.magic, req.use_v3 ? "STRQSA03" : "STRQSA02", 8);
            qh.version = req.use_v3 ? 3u : 2u;
            qh.flags = req.qsa_flags;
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
                ::close(qfd);
                return res;
            }
            res.bytes_written_qsa += kDeltaV2SlotHeaderBytes;
        } else {
            if (req.already_committed_chunks > (UINT64_MAX - kDeltaV2SlotHeaderBytes) / req.qsa_chunk_bytes) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: qsa.delta offset overflow";
                return res;
            }
            struct stat qst{};
            const uint64_t need_qsa_sz = kDeltaV2SlotHeaderBytes + req.already_committed_chunks * req.qsa_chunk_bytes;
            if (::fstat(qfd, &qst) != 0 || static_cast<uint64_t>(qst.st_size) < need_qsa_sz) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: existing qsa.delta truncated below committed_chunks";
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
                (req.use_v3 && qh.version == 3u && qh.flags != req.qsa_flags)) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: existing qsa.delta header integrity/key mismatch";
                return res;
            }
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
            const uint64_t file_off = kDeltaV2SlotHeaderBytes +
                                      (req.already_committed_chunks + written_chunks) * req.qsa_chunk_bytes;
            if (!delta_v2_detail::pwrite_all(qfd, batch_buf.ptr, batch_bytes, file_off, res.error)) {
                ::close(qfd);
                return res;
            }
            running_qsa_crc = delta_v2_detail::crc32c_update(running_qsa_crc, batch_buf.ptr, batch_bytes);
            res.qsa_chunks_appended += cur_batch;
            res.bytes_written_qsa += batch_bytes;
            total_chunks += cur_batch;
            written_chunks += cur_batch;
            strata::core::progress_beat();  // #9000: write-progress beat on every <= 4 MiB batch!
        }
        if (req.already_committed_chunks == 0) {
            const uint64_t qsa_exact = kDeltaV2SlotHeaderBytes + total_chunks * req.qsa_chunk_bytes;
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
        const uint64_t need_qsa_sz = kDeltaV2SlotHeaderBytes + req.already_committed_chunks * req.qsa_chunk_bytes;
        if (::stat(qsa_path.c_str(), &qst) != 0 || static_cast<uint64_t>(qst.st_size) < need_qsa_sz) {
            res.error = "nvme_delta_v2_commit: existing qsa.delta truncated below committed_chunks";
            return res;
        }
    }

    if (delta_v2_is_cancelled(req.cancel, req.cancel2, req.deadline_steady_ns)) {
        res.cancelled = true;
        res.error = "cancelled";
        return res;
    }

    // Step 2: Keep slot_bytes fixed per .gdn.slots file; on atomic resize, preserve the surviving
    // previous valid slot ((n-1) & 1) at the new stride so atomic rollback survives resize!
    uint64_t existing_slot_bytes = 0;
    bool prev_valid = false;
    uint64_t prev_off = 0;
    PingPongGdnSlotHeader prev_hdr{};
    {
        struct stat est{};
        if (::stat(gdn_path.c_str(), &est) == 0 && static_cast<uint64_t>(est.st_size) >= kDeltaV2SlotHeaderBytes * 2) {
            const uint64_t fsz = static_cast<uint64_t>(est.st_size);
            bool ro_direct = false;
            int ro_fd = delta_v2_detail::open_odirect_ro(gdn_path, ro_direct);
            if (ro_fd >= 0) {
                delta_v2_detail::Aligned4KBuf hb(kDeltaV2SlotHeaderBytes);
                std::string perr;
                auto try_read_slot = [&](uint64_t off) -> bool {
                    if (!hb.ptr || off + kDeltaV2SlotHeaderBytes > fsz) return false;
                    if (!delta_v2_detail::pread_all(ro_fd, hb.ptr, kDeltaV2SlotHeaderBytes, off, perr)) return false;
                    PingPongGdnSlotHeader h0{};
                    std::memcpy(&h0, hb.ptr, sizeof(h0));
                    const uint32_t scrc = h0.header_crc32c;
                    h0.header_crc32c = 0;
                    if (delta_v2_detail::is_valid_gdn_magic_ver(h0) && h0.commit_seq > 0 &&
                        delta_v2_detail::crc32c(&h0, delta_v2_detail::gdn_header_crc_size(h0)) == scrc &&
                        h0.slot_bytes >= kDeltaV2SlotHeaderBytes * 2 &&
                        (h0.slot_bytes % kDeltaV2AlignBytes) == 0) {
                        if (existing_slot_bytes == 0) existing_slot_bytes = h0.slot_bytes;
                        if (!prev_valid || h0.commit_seq > prev_hdr.commit_seq) {
                            h0.header_crc32c = scrc;
                            prev_hdr = h0;
                            prev_off = off;
                            prev_valid = true;
                        }
                        return true;
                    }
                    return false;
                };
                const bool s0 = try_read_slot(0);
                if (s0 && existing_slot_bytes >= kDeltaV2SlotHeaderBytes * 2) {
                    (void) try_read_slot(existing_slot_bytes);
                } else {
                    const uint64_t half = fsz / 2ULL;
                    bool got = false;
                    if (half >= kDeltaV2SlotHeaderBytes * 2 && (half % kDeltaV2AlignBytes) == 0) {
                        got = try_read_slot(half);
                    }
                    if (!got && kDeltaV3PingPongSlotDef != half) {
                        got = try_read_slot(kDeltaV3PingPongSlotDef);
                    }
#ifdef STRATA_Q4_OPT
                    if (!got && kDeltaV2LegacyPingPongSlotDef != half) {
                        (void) try_read_slot(kDeltaV2LegacyPingPongSlotDef);
                    }
#else
                    (void) got;
#endif
                }
                ::close(ro_fd);
            }
            if (existing_slot_bytes == 0 && (fsz % (2ULL * kDeltaV2AlignBytes)) == 0) {
                existing_slot_bytes = fsz / 2ULL;
            }
        }
    }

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

    // Pack payload right after 4 KiB header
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
    hdr.prefix64_hash64 = req.use_v3 ? req.prefix64_hash64 : 0ULL;
    hdr.idx_block = req.use_v3 ? req.idx_block : 0u;
    hdr.v3_flags = req.use_v3 ? req.v3_flags : 0u;
    hdr.committed_prefix_hash64 = req.use_v3 ? req.committed_prefix_hash64 : 0ULL;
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
    if (::fstat(gfd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kDeltaV2SlotHeaderBytes * 2) {
        ::close(gfd);
        error = "nvme_delta_v2_probe: gdn.slots too small";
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
#ifdef STRATA_Q4_OPT
        if (!s1 && kDeltaV2LegacyPingPongSlotDef != half && kDeltaV2LegacyPingPongSlotDef != slot_bytes_hint) {
            (void) probe_at(kDeltaV2LegacyPingPongSlotDef);
        }
#endif
    }
    ::close(gfd);
    if (!found) {
        if (out_compat_mismatch) *out_compat_mismatch = saw_compat_mismatch;
        error = saw_compat_mismatch
            ? "nvme_delta_v2_probe: model/config fingerprint mismatch"
            : "nvme_delta_v2_probe: no valid slot header";
        return false;
    }
    out_hdr = best;
    return true;
#endif
}

/// Restore the latest CRC-valid Ping-Pong GDN+tail slot (atomically rolling back to Slot ((n-1) & 1)
/// if the newest slot was torn/corrupted by a crash or cancel-on-resume) plus its committed 64-tok QSA chunks.
/// When `on_qsa_chunk` is provided, `.qsa.delta` is streamed in 4 MiB batches with O(1) RAM overhead!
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

    struct stat st{};
    if (::fstat(gfd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kDeltaV2SlotHeaderBytes * 2) {
        ::close(gfd);
        res.error = "nvme_delta_v2_restore: gdn.slots too small";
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
#ifdef STRATA_Q4_OPT
        if (!cands[1].hdr_valid && kDeltaV2LegacyPingPongSlotDef != half &&
            kDeltaV2LegacyPingPongSlotDef != slot_bytes_hint) {
            probe_slot(1, kDeltaV2LegacyPingPongSlotDef);
        }
#endif
    }

    // Order candidates highest commit_seq first; if highest fails payload CRC, roll back to previous slot!
    int order[2] = {0, 1};
    if (cands[1].hdr_valid && (!cands[0].hdr_valid || cands[1].hdr.commit_seq > cands[0].hdr.commit_seq)) {
        order[0] = 1;
        order[1] = 0;
    }

    bool any_higher_corrupt = false;
    int chosen = -1;
    std::vector<uint8_t> payload_raw;

    for (int oi = 0; oi < 2; ++oi) {
        const Candidate& c = cands[order[oi]];
        if (!c.hdr_valid) {
            if (oi == 0) any_higher_corrupt = true;
            continue;
        }
        const size_t read_len = delta_v2_detail::align_up_4k(static_cast<size_t>(c.hdr.total_payload_bytes));
        if (read_len > 0) {
            if (c.off + kDeltaV2SlotHeaderBytes + read_len > file_size) {
                any_higher_corrupt = true;
                continue;
            }
            delta_v2_detail::Aligned4KBuf pbuf(read_len);
            if (!pbuf.ptr) { ::close(gfd); res.error = "alloc failed"; return res; }
            std::string rerr;
            if (!delta_v2_detail::pread_all(gfd, pbuf.ptr, read_len, c.off + kDeltaV2SlotHeaderBytes, rerr)) {
                any_higher_corrupt = true;
                continue;
            }
            const uint32_t pcrc = delta_v2_detail::crc32c(pbuf.ptr, static_cast<size_t>(c.hdr.total_payload_bytes));
            if (pcrc != c.hdr.payload_crc32c) {
                any_higher_corrupt = true;
                continue;
            }
            payload_raw.assign(pbuf.ptr, pbuf.ptr + c.hdr.total_payload_bytes);
            res.bytes_read += kDeltaV2SlotHeaderBytes + read_len;
        } else {
            if (c.hdr.payload_crc32c != delta_v2_detail::crc32c(nullptr, 0)) {
                any_higher_corrupt = true;
                continue;
            }
            payload_raw.clear();
            res.bytes_read += kDeltaV2SlotHeaderBytes;
        }
        chosen = order[oi];
        break;
    }
    ::close(gfd);

    if (chosen < 0) {
        res.compat_mismatch = saw_compat_mismatch;
        res.error = saw_compat_mismatch
            ? "nvme_delta_v2_restore: model/config fingerprint mismatch"
            : "nvme_delta_v2_restore: no CRC-valid ping-pong slot found";
        return res;
    }

    const Candidate& win = cands[chosen];
    res.rolled_back_to_prev_slot = any_higher_corrupt && (chosen == order[1] || !cands[order[0]].hdr_valid);
    res.format_version = win.hdr.version;
    res.slot_used = win.slot;
    res.qsa_crc32c = win.hdr.qsa_crc32c;
    res.commit_seq = win.hdr.commit_seq;
    res.t_leaf = win.hdr.t_leaf;
    res.committed_qsa_chunks = win.hdr.committed_qsa_chunks;
    res.qsa_chunk_bytes = win.hdr.qsa_chunk_bytes;
    res.slot_bytes = win.hdr.slot_bytes;
    res.prefix64_hash64 = win.hdr.version >= 3u ? win.hdr.prefix64_hash64 : 0ULL;
    res.committed_prefix_hash64 = win.hdr.version >= 3u ? win.hdr.committed_prefix_hash64 : 0ULL;
    res.idx_block = win.hdr.version >= 3u ? win.hdr.idx_block : 0u;
    res.v3_flags = win.hdr.version >= 3u ? win.hdr.v3_flags : 0u;
    res.gdn_mode = static_cast<GdnCompressMode>(win.hdr.gdn_mode);
    res.parent_base_key = win.hdr.parent_base_key;

    size_t off = 0;
    res.gdn_payload.assign(payload_raw.data() + off, payload_raw.data() + off + win.hdr.gdn_payload_bytes);
    off += static_cast<size_t>(win.hdr.gdn_payload_bytes);
    res.idx_tail.assign(payload_raw.data() + off, payload_raw.data() + off + win.hdr.idx_tail_bytes);
    off += static_cast<size_t>(win.hdr.idx_tail_bytes);
    res.qsa_tail.assign(payload_raw.data() + off, payload_raw.data() + off + win.hdr.qsa_tail_bytes);
    off += static_cast<size_t>(win.hdr.qsa_tail_bytes);
    res.token_ids.resize(static_cast<size_t>(win.hdr.tokens_bytes / sizeof(int32_t)));
    if (win.hdr.tokens_bytes) std::memcpy(res.token_ids.data(), payload_raw.data() + off, static_cast<size_t>(win.hdr.tokens_bytes));

    if (on_meta_ready) {
        if (!on_meta_ready(res)) {
            if (res.error.empty()) res.error = "nvme_delta_v2_restore: metadata callback rejected slot";
            return res;
        }
    }

    // Step 2: Validate QsaDeltaFileHeader (STRQSA02 or STRQSA03) and stream committed 64-tok QSA chunks
    // [0 .. committed_qsa_chunks) via O_DIRECT in <= 4 MiB batches with full CRC32C verification.
    if (win.hdr.committed_qsa_chunks > 0) {
        if (!delta_v2_validate_slot_geometry(win.hdr)) {
            res.error = "nvme_delta_v2_restore: invalid qsa_chunk_bytes or committed_qsa_chunks";
            return res;
        }
        bool qsa_direct = false;
        int qfd = delta_v2_detail::open_odirect_ro(qsa_path, qsa_direct);
        if (qfd < 0) {
            res.error = std::string("nvme_delta_v2_restore open qsa.delta failed: ") + std::strerror(errno);
            return res;
        }
        struct stat qst{};
        const uint64_t need_qsa_file = kDeltaV2SlotHeaderBytes + win.hdr.committed_qsa_chunks * win.hdr.qsa_chunk_bytes;
        if (::fstat(qfd, &qst) != 0 || static_cast<uint64_t>(qst.st_size) < need_qsa_file) {
            ::close(qfd);
            res.error = "nvme_delta_v2_restore: qsa.delta truncated below committed_qsa_chunks";
            return res;
        }
        delta_v2_detail::Aligned4KBuf qhdr_buf(kDeltaV2SlotHeaderBytes);
        if (!qhdr_buf.ptr) { ::close(qfd); res.error = "alloc failed"; return res; }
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
            qh.qsa_chunk_bytes != win.hdr.qsa_chunk_bytes ||
            qh.model_fp != win.hdr.model_fp || qh.config_fp != win.hdr.config_fp ||
            qh.session_key != win.hdr.session_key) {
            ::close(qfd);
            res.error = "nvme_delta_v2_restore: qsa.delta header magic/CRC/key validation failed";
            return res;
        }
        res.bytes_read += kDeltaV2SlotHeaderBytes;

        const size_t chunk_sz = static_cast<size_t>(win.hdr.qsa_chunk_bytes);
        if (chunk_sz == 0) {
            ::close(qfd);
            res.error = "nvme_delta_v2_restore: zero qsa_chunk_bytes";
            return res;
        }
        if (!on_qsa_chunk) {
            const uint64_t need_bytes = win.hdr.committed_qsa_chunks * win.hdr.qsa_chunk_bytes;
            if (need_bytes > (uint64_t(16) << 30)) {
                ::close(qfd);
                res.error = "nvme_delta_v2_restore: flat QSA restore exceeds limit";
                return res;
            }
            res.qsa_chunks_flat.resize(static_cast<size_t>(need_bytes));
        }
        const size_t chunks_per_batch = std::max<size_t>(1, (size_t(4) << 20) / chunk_sz);
        delta_v2_detail::Aligned4KBuf cbuf(chunks_per_batch * chunk_sz);
        if (!cbuf.ptr) { ::close(qfd); res.error = "alloc failed"; return res; }

        uint32_t calc_qsa_crc = 0u;
        uint64_t ci = 0;
        while (ci < win.hdr.committed_qsa_chunks) {
            if (delta_v2_is_cancelled(cancel, nullptr)) {
                ::close(qfd);
                res.qsa_chunks_flat.clear();
                res.error = "cancelled";
                return res;
            }
            const size_t cur_batch = static_cast<size_t>(
                std::min<uint64_t>(chunks_per_batch, win.hdr.committed_qsa_chunks - ci));
            const size_t batch_bytes = cur_batch * chunk_sz;
            if (!delta_v2_detail::pread_all(qfd, cbuf.ptr, batch_bytes,
                                            kDeltaV2SlotHeaderBytes + ci * win.hdr.qsa_chunk_bytes, res.error)) {
                ::close(qfd);
                res.qsa_chunks_flat.clear();
                return res;
            }
            calc_qsa_crc = delta_v2_detail::crc32c_update(calc_qsa_crc, cbuf.ptr, batch_bytes);
            if (on_qsa_chunk) {
                for (size_t bi = 0; bi < cur_batch; ++bi) {
                    if (!on_qsa_chunk(ci + bi, cbuf.ptr + bi * chunk_sz, chunk_sz)) {
                        ::close(qfd);
                        res.error = "nvme_delta_v2_restore: streaming chunk unpack failed";
                        return res;
                    }
                }
            } else {
                std::memcpy(res.qsa_chunks_flat.data() + ci * win.hdr.qsa_chunk_bytes, cbuf.ptr, batch_bytes);
            }
            res.bytes_read += batch_bytes;
            ci += cur_batch;
            strata::core::progress_beat();
        }
        ::close(qfd);
        if (calc_qsa_crc != win.hdr.qsa_crc32c) {
            res.qsa_chunks_flat.clear();
            res.error = "nvme_delta_v2_restore: qsa.delta payload CRC32C mismatch";
            return res;
        }
    }

    res.ok = true;
    return res;
#endif
}

}  // namespace strata::core
