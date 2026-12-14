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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

/// Opt-in Phase 1A NVMe V2 append/delta store switch (default OFF under STRATA_Q4_OPT).
inline bool nvme_delta_v2_enabled() {
#ifdef STRATA_Q4_OPT
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NVME_DELTA_V2");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
#else
    return false;
#endif
}

/// Opt-in #9521 direct bounce-ring streaming spill switch (default OFF under STRATA_Q4_OPT).
inline bool spill_stream_enabled() {
#ifdef STRATA_Q4_OPT
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SPILL_STREAM");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
#else
    return false;
#endif
}

inline constexpr uint32_t kDeltaV2AlignBytes      = 4096u;
inline constexpr uint32_t kDeltaV2QsaChunkTokens  = 64u;
inline constexpr uint32_t kDeltaV2QsaChunkBytesQ4 = 64u * 6400u;     // 409,600 B = 400 KiB = 100 x 4 KiB blocks
inline constexpr uint64_t kDeltaV2PingPongSlotDef = 48ULL << 20;     // 48 MiB per slot (96 MiB total: Slot 0 + Slot 1)
inline constexpr uint32_t kDeltaV2SlotHeaderBytes = 4096u;           // 4 KiB-aligned slot header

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
    explicit ScopedShardLock(const std::string& lock_path) noexcept {
        if (lock_path.empty()) return;
        fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd >= 0) (void) ::flock(fd, LOCK_EX);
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

/// 4 KiB-aligned header placed at the start of each 48 MiB Ping-Pong GDN+tail slot (Slot 0 @ 0, Slot 1 @ slot_bytes).
struct alignas(64) PingPongGdnSlotHeader {
    char magic[8];                // "STRGDN02"
    uint32_t version;             // 2
    uint32_t gdn_mode;            // GdnCompressMode
    uint64_t commit_seq;          // monotonic 1, 2, 3... -> written to Slot (commit_seq & 1)
    uint64_t t_leaf;              // total token length at this commit
    uint64_t committed_qsa_chunks;// number of full 64-tok QSA chunks committed in .qsa.delta
    uint64_t qsa_chunk_bytes;     // exact byte size of each 64-tok stage-then-layer chunk (400 KiB for Qwen4)
    uint64_t model_fp;            // provenance binding (#9484)
    uint64_t config_fp;           // provenance binding (#9484)
    uint64_t gdn_payload_bytes;   // compressed GDN blob bytes (S + FP32 conv4)
    uint64_t idx_tail_bytes;      // exact st.idx_tail bytes (15 KiB for Qwen4 L % 4 unpooled tail)
    uint64_t qsa_tail_bytes;      // <64-tok QSA remainder bytes
    uint64_t tokens_bytes;        // int32_t token IDs bytes
    uint64_t total_payload_bytes; // sum of 4 payload sections above
    uint64_t slot_bytes;          // stride between Slot 0 and Slot 1 (default 48 MiB)
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> parent_base_key{};
    uint32_t payload_crc32c;      // CRC32C over the contiguous payload [4096 .. 4096 + total_payload_bytes)
    uint32_t header_crc32c;       // CRC32C over header bytes with header_crc32c == 0
};

struct DeltaV2CommitRequest {
    std::string base_path_prefix;        // produces <prefix>.qsa.delta and <prefix>.gdn.slots
    std::string shard_lock_path;         // optional .shard.lock serialized with nvme_reaper.py
    uint64_t commit_seq = 1;             // monotonic sequence (Slot = commit_seq & 1)
    uint64_t t_leaf = 0;                 // total token count
    uint64_t already_committed_chunks = 0; // prior committed 64-tok QSA chunk count (append only delta!)
    uint64_t qsa_chunk_bytes = kDeltaV2QsaChunkBytesQ4; // 400 KiB (multiple of 4 KiB)
    uint64_t slot_bytes = kDeltaV2PingPongSlotDef;      // 48 MiB (multiple of 4 KiB)
    uint64_t model_fp = 0;
    uint64_t config_fp = 0;
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> parent_base_key{};
    GdnCompressMode gdn_mode = GdnCompressMode::Bf16ExpSplitLz4;

    // Delta QSA chunks [already_committed_chunks .. total_chunks): each element is a contiguous
    // stage-then-layer chunk of exact size `qsa_chunk_bytes`.
    const std::vector<const uint8_t*>* delta_qsa_chunks = nullptr;

    // Ping-Pong slot payloads:
    const uint8_t* gdn_payload = nullptr;
    size_t gdn_payload_bytes = 0;
    const uint8_t* idx_tail = nullptr;
    size_t idx_tail_bytes = 0;
    const uint8_t* qsa_tail = nullptr;
    size_t qsa_tail_bytes = 0;
    const int32_t* token_ids = nullptr;
    size_t token_count = 0;

    // Cancel-on-resume atomics (#9521) checked between every 64-tok chunk & before Ping-Pong commit
    std::atomic<bool>* cancel = nullptr;
    std::atomic<bool>* cancel2 = nullptr;
    bool durable = true;
};

struct DeltaV2CommitResult {
    bool ok = false;
    bool cancelled = false;
    bool used_direct = false;
    uint32_t slot_written = 0;
    uint64_t qsa_chunks_appended = 0;
    uint64_t bytes_written_qsa = 0;
    uint64_t bytes_written_gdn = 0;
    std::string error;
};

struct DeltaV2RestoreResult {
    bool ok = false;
    bool rolled_back_to_prev_slot = false;
    uint32_t slot_used = 0;
    uint64_t commit_seq = 0;
    uint64_t t_leaf = 0;
    uint64_t committed_qsa_chunks = 0;
    uint64_t qsa_chunk_bytes = 0;
    uint64_t bytes_read = 0;
    GdnCompressMode gdn_mode = GdnCompressMode::None;
    std::array<uint8_t, 32> parent_base_key{};
    std::vector<uint8_t> gdn_payload;
    std::vector<uint8_t> idx_tail;
    std::vector<uint8_t> qsa_tail;
    std::vector<int32_t> token_ids;
    std::vector<uint8_t> qsa_chunks_flat;  // committed_qsa_chunks * qsa_chunk_bytes
    std::string error;
};

inline bool delta_v2_is_cancelled(const std::atomic<bool>* c1, const std::atomic<bool>* c2) noexcept {
    return (c1 && c1->load(std::memory_order_acquire)) || (c2 && c2->load(std::memory_order_acquire));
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

    // Step 1: Append ONLY new 64-tok QSA chunks [already_committed_chunks .. end) via O_DIRECT.
    uint64_t total_chunks = req.already_committed_chunks;
    if (req.delta_qsa_chunks && !req.delta_qsa_chunks->empty()) {
        bool qsa_direct = false;
        int qfd = delta_v2_detail::open_odirect_rw(qsa_path, true, qsa_direct);
        if (qfd < 0) {
            res.error = std::string("nvme_delta_v2_commit open qsa.delta failed: ") + std::strerror(errno);
            return res;
        }
        res.used_direct = qsa_direct;
        delta_v2_detail::Aligned4KBuf chunk_buf(static_cast<size_t>(req.qsa_chunk_bytes));
        if (!chunk_buf.ptr) {
            ::close(qfd);
            res.error = "nvme_delta_v2_commit: aligned QSA chunk alloc failed";
            return res;
        }

        for (size_t i = 0; i < req.delta_qsa_chunks->size(); ++i) {
            if (delta_v2_is_cancelled(req.cancel, req.cancel2)) {
                ::close(qfd);
                res.cancelled = true;
                res.error = "cancelled";
                return res;
            }
            const uint8_t* src_chunk = (*req.delta_qsa_chunks)[i];
            if (!src_chunk) {
                ::close(qfd);
                res.error = "nvme_delta_v2_commit: null delta QSA chunk pointer";
                return res;
            }
            std::memcpy(chunk_buf.ptr, src_chunk, static_cast<size_t>(req.qsa_chunk_bytes));
            const uint64_t file_off = (req.already_committed_chunks + i) * req.qsa_chunk_bytes;
            if (!delta_v2_detail::pwrite_all(qfd, chunk_buf.ptr, static_cast<size_t>(req.qsa_chunk_bytes), file_off, res.error)) {
                ::close(qfd);
                return res;
            }
            ++res.qsa_chunks_appended;
            res.bytes_written_qsa += req.qsa_chunk_bytes;
            ++total_chunks;
            strata::core::progress_beat();  // #9000: write-progress beat on every 64-tok chunk!
        }
        if (req.durable) (void) ::fdatasync(qfd);
        ::close(qfd);
    }

    if (delta_v2_is_cancelled(req.cancel, req.cancel2)) {
        res.cancelled = true;
        res.error = "cancelled";
        return res;
    }

    // Step 2: Write Ping-Pong GDN+tail Slot (commit_seq & 1) in one 4 KiB-aligned O_DIRECT transfer.
    bool gdn_direct = false;
    int gfd = delta_v2_detail::open_odirect_rw(gdn_path, true, gdn_direct);
    if (gfd < 0) {
        res.error = std::string("nvme_delta_v2_commit open gdn.slots failed: ") + std::strerror(errno);
        return res;
    }
    res.used_direct = res.used_direct || gdn_direct;

    // Ensure pre-allocated 2 * slot_bytes file size once.
    struct stat st{};
    const uint64_t total_slots_bytes = req.slot_bytes * 2ULL;
    if (::fstat(gfd, &st) == 0 && static_cast<uint64_t>(st.st_size) < total_slots_bytes) {
        if (::ftruncate(gfd, static_cast<off_t>(total_slots_bytes)) != 0) {
            ::close(gfd);
            res.error = std::string("nvme_delta_v2_commit ftruncate failed: ") + std::strerror(errno);
            return res;
        }
    }

    delta_v2_detail::Aligned4KBuf slot_buf(static_cast<size_t>(slot_write_bytes));
    if (!slot_buf.ptr) {
        ::close(gfd);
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
    std::memcpy(hdr.magic, "STRGDN02", 8);
    hdr.version = 2;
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
    hdr.slot_bytes = req.slot_bytes;
    hdr.session_key = req.session_key;
    hdr.parent_base_key = req.parent_base_key;
    hdr.payload_crc32c = delta_v2_detail::crc32c(slot_buf.ptr + kDeltaV2SlotHeaderBytes, static_cast<size_t>(total_payload));
    hdr.header_crc32c = 0;
    hdr.header_crc32c = delta_v2_detail::crc32c(&hdr, sizeof(hdr));
    std::memcpy(slot_buf.ptr, &hdr, sizeof(hdr));

    const uint32_t slot_idx = static_cast<uint32_t>(req.commit_seq & 1ULL);
    const uint64_t slot_off = uint64_t(slot_idx) * req.slot_bytes;

    // Write in bounded 4 MiB chunks checking cancel-on-resume & beating watchdog (#9000)
    constexpr size_t kWriteStep = size_t(4) << 20;
    size_t woff = 0;
    while (woff < slot_write_bytes) {
        if (delta_v2_is_cancelled(req.cancel, req.cancel2)) {
            ::close(gfd);
            res.cancelled = true;
            res.error = "cancelled";
            return res;
        }
        const size_t chunk = std::min<size_t>(kWriteStep, static_cast<size_t>(slot_write_bytes - woff));
        if (!delta_v2_detail::pwrite_all(gfd, slot_buf.ptr + woff, chunk, slot_off + woff, res.error)) {
            ::close(gfd);
            return res;
        }
        woff += chunk;
        res.bytes_written_gdn += chunk;
        strata::core::progress_beat();
    }

    if (req.durable) (void) ::fdatasync(gfd);
    ::close(gfd);

    res.ok = true;
    res.slot_written = slot_idx;
    return res;
#endif
}

/// Restore the latest CRC-valid Ping-Pong GDN+tail slot (atomically rolling back to Slot ((n-1) & 1)
/// if the newest slot was torn/corrupted by a crash or cancel-on-resume) plus its committed 64-tok QSA chunks.
inline DeltaV2RestoreResult nvme_delta_v2_restore(const std::string& base_path_prefix,
                                                  uint64_t expected_model_fp,
                                                  uint64_t expected_config_fp,
                                                  const std::array<uint8_t, 32>* expected_session_key = nullptr,
                                                  uint64_t slot_bytes_hint = kDeltaV2PingPongSlotDef,
                                                  std::atomic<bool>* cancel = nullptr) {
    DeltaV2RestoreResult res;
#if defined(_WIN32)
    res.error = "nvme_delta_v2 requires POSIX O_DIRECT";
    return res;
#else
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

    auto probe_slot = [&](uint32_t idx, uint64_t off) {
        cands[idx].slot = idx;
        cands[idx].off = off;
        if (off + kDeltaV2SlotHeaderBytes > file_size) return;
        std::string perr;
        if (!delta_v2_detail::pread_all(gfd, hdr_buf.ptr, kDeltaV2SlotHeaderBytes, off, perr)) return;
        PingPongGdnSlotHeader h{};
        std::memcpy(&h, hdr_buf.ptr, sizeof(h));
        if (std::memcmp(h.magic, "STRGDN02", 8) != 0 || h.version != 2 || h.commit_seq == 0) return;
        const uint32_t saved_crc = h.header_crc32c;
        h.header_crc32c = 0;
        if (delta_v2_detail::crc32c(&h, sizeof(h)) != saved_crc) return;
        if (expected_model_fp != 0 && h.model_fp != expected_model_fp) return;
        if (expected_config_fp != 0 && h.config_fp != expected_config_fp) return;
        if (expected_session_key != nullptr && h.session_key != *expected_session_key) return;
        if (h.gdn_payload_bytes + h.idx_tail_bytes + h.qsa_tail_bytes + h.tokens_bytes != h.total_payload_bytes) return;
        if (kDeltaV2SlotHeaderBytes + h.total_payload_bytes > h.slot_bytes) return;
        cands[idx].hdr = h;
        cands[idx].hdr_valid = true;
    };

    probe_slot(0, 0);
    const uint64_t stride = (cands[0].hdr_valid && cands[0].hdr.slot_bytes >= kDeltaV2SlotHeaderBytes * 2)
                                ? cands[0].hdr.slot_bytes
                                : (file_size >= slot_bytes_hint * 2 ? slot_bytes_hint : (file_size / 2));
    if (stride >= kDeltaV2SlotHeaderBytes && (stride % kDeltaV2AlignBytes) == 0) {
        probe_slot(1, stride);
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
        res.error = "nvme_delta_v2_restore: no CRC-valid ping-pong slot found";
        return res;
    }

    const Candidate& win = cands[chosen];
    res.rolled_back_to_prev_slot = any_higher_corrupt && (chosen == order[1] || !cands[order[0]].hdr_valid);
    res.slot_used = win.slot;
    res.commit_seq = win.hdr.commit_seq;
    res.t_leaf = win.hdr.t_leaf;
    res.committed_qsa_chunks = win.hdr.committed_qsa_chunks;
    res.qsa_chunk_bytes = win.hdr.qsa_chunk_bytes;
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

    // Step 2: Read committed 64-tok QSA chunks [0 .. committed_qsa_chunks) via O_DIRECT.
    if (win.hdr.committed_qsa_chunks > 0) {
        bool qsa_direct = false;
        int qfd = delta_v2_detail::open_odirect_ro(qsa_path, qsa_direct);
        if (qfd < 0) {
            res.error = std::string("nvme_delta_v2_restore open qsa.delta failed: ") + std::strerror(errno);
            return res;
        }
        const uint64_t need_bytes = win.hdr.committed_qsa_chunks * win.hdr.qsa_chunk_bytes;
        res.qsa_chunks_flat.resize(static_cast<size_t>(need_bytes));
        delta_v2_detail::Aligned4KBuf cbuf(static_cast<size_t>(win.hdr.qsa_chunk_bytes));
        if (!cbuf.ptr) { ::close(qfd); res.error = "alloc failed"; return res; }
        for (uint64_t ci = 0; ci < win.hdr.committed_qsa_chunks; ++ci) {
            if (delta_v2_is_cancelled(cancel, nullptr)) {
                ::close(qfd);
                res.error = "cancelled";
                return res;
            }
            if (!delta_v2_detail::pread_all(qfd, cbuf.ptr, static_cast<size_t>(win.hdr.qsa_chunk_bytes),
                                            ci * win.hdr.qsa_chunk_bytes, res.error)) {
                ::close(qfd);
                return res;
            }
            std::memcpy(res.qsa_chunks_flat.data() + ci * win.hdr.qsa_chunk_bytes, cbuf.ptr,
                        static_cast<size_t>(win.hdr.qsa_chunk_bytes));
            res.bytes_read += win.hdr.qsa_chunk_bytes;
            strata::core::progress_beat();
        }
        ::close(qfd);
    }

    res.ok = true;
    return res;
#endif
}

}  // namespace strata::core
