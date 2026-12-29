#pragma once
// include/strata/agx/shm_token_ring.hpp - Lock-free SPSC shared-memory token IPC ring.
//
// Cacheline-isolated (64 B aligned head/tail atomics) single-producer single-consumer
// shared-memory ring carrying compact 24 B fixed-size token records from `strata-host` C++
// directly to Python `memoryview` / `struct.unpack_from` in batch.
//
// Features:
//   - POSIX `shm_open` primary backing with Linux `memfd_create` fallback.
//   - Zero pipe syscalls on the hot path; adaptive spin + `eventfd` / cross-process `futex`
//     wake when consumer is idle (Dekker store-load ordering prevents lost wakeups).
//   - Local cached head/tail cursors to eliminate cross-core cacheline bouncing.
//   - Fail-closed fallback on Windows, unset env (`STRATA_SHM_TOKEN_RING=0` default), or
//     header/ABI mismatch.
//   - RAII + idempotent `unlink_shm()` + `atexit` cleanup guaranteeing zero `/dev/shm` leaks.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace strata::agx {

inline constexpr uint32_t kShmTokenRingMagic = 0x47525453u;  // "STRG" little-endian
inline constexpr uint32_t kShmTokenRingVersion = 1u;
inline constexpr uint32_t kShmTokenRingHeaderBytes = 256u;
inline constexpr uint32_t kShmTokenRingRecordBytes = 24u;
inline constexpr uint32_t kShmTokenRingDefaultCapacity = 65536u;
inline constexpr uint32_t kShmTokenRingMinCapacity = 64u;
inline constexpr uint32_t kShmTokenRingMaxCapacity = (1u << 20);  // 1,048,576 entries (~24 MiB)

enum ShmTokenFlag : uint32_t {
    kShmFlagToken      = 1u << 0,  // Standard emitted token (slot_id >= 0 batch, -1 solo)
    kShmFlagHasLogprob = 1u << 1,  // logprob_f32 carries valid log-probability
    kShmFlagEos        = 1u << 2,  // Token matched EOS / stop condition
    kShmFlagSlotDone   = 1u << 3,  // Slot completion marker
    kShmFlagNonfinite  = 1u << 4,  // Slot ended due to non-finite logits
    kShmFlagFlushHint  = 1u << 5,  // End of verify window / burst: flush downstream SSE immediately
    kShmFlagBatchEnd   = 1u << 6,  // End of multi-slot batch group emission
};

enum ShmHeaderFlag : uint32_t {
    kShmHdrHasEventfd  = 1u << 0,
    kShmHdrMemfdBacked = 1u << 1,
    kShmHdrFutexWake   = 1u << 2,
};

enum class ShmRingBackend : uint8_t {
    None = 0,
    PosixShm = 1,
    Memfd = 2,
};

/// Compact 24-byte wire record shared with Python `struct.Struct("<iiIfQ")`.
struct alignas(8) ShmTokenRecord {
    int32_t  slot_id;      // [0..3]   batch slot index (0..N-1), or -1 for solo/control
    int32_t  tok_id;       // [4..7]   emitted vocabulary token id
    uint32_t flags;        // [8..11]  ShmTokenFlag bitmask
    float    logprob_f32;  // [12..15] token logprob (0.0f if !(flags & kShmFlagHasLogprob))
    uint64_t seq_no;       // [16..23] strictly monotonic 1-based global sequence number
};

static_assert(sizeof(ShmTokenRecord) == kShmTokenRingRecordBytes,
              "ShmTokenRecord must be exactly 24 bytes (Python <iiIfQ)");
static_assert(alignof(ShmTokenRecord) == 8, "ShmTokenRecord must be 8-byte aligned");
static_assert(std::is_trivially_copyable_v<ShmTokenRecord>,
              "ShmTokenRecord must be trivially copyable");
static_assert(offsetof(ShmTokenRecord, slot_id) == 0);
static_assert(offsetof(ShmTokenRecord, tok_id) == 4);
static_assert(offsetof(ShmTokenRecord, flags) == 8);
static_assert(offsetof(ShmTokenRecord, logprob_f32) == 12);
static_assert(offsetof(ShmTokenRecord, seq_no) == 16);

/// 256-byte cacheline-isolated ring control block (4 x 64 B cachelines).
///   CL0 [0..63]   : immutable static metadata (magic, version, capacity, mask, pids)
///   CL1 [64..127] : producer-owned hot cursors (`head`, `producer_seq`, `producer_closed`)
///   CL2 [128..191]: consumer-owned hot cursors (`tail`, `consumer_sleeping`, `futex_word`)
///   CL3 [192..255]: relaxed telemetry counters
struct alignas(64) ShmTokenRingHeader {
    // ---- Cacheline 0: Immutable metadata (offset 0..63) ----
    uint32_t magic;
    uint32_t version;
    uint32_t capacity;
    uint32_t mask;
    uint32_t record_size;
    uint32_t header_size;
    uint32_t producer_pid;
    uint32_t consumer_pid;
    uint64_t created_ns;
    uint32_t flags;
    uint32_t reserved0[5];

    // ---- Cacheline 1: Producer-owned hot cacheline (offset 64..127) ----
    alignas(64) std::atomic<uint64_t> head;
    std::atomic<uint64_t> producer_seq;
    std::atomic<uint64_t> dropped_or_fallback;
    std::atomic<uint32_t> producer_closed;
    std::atomic<uint32_t> producer_wake_count;
    uint8_t pad1[32];

    // ---- Cacheline 2: Consumer-owned hot cacheline (offset 128..191) ----
    alignas(64) std::atomic<uint64_t> tail;
    std::atomic<uint32_t> consumer_sleeping;
    std::atomic<uint32_t> futex_word;
    std::atomic<uint32_t> consumer_closed;
    uint32_t reserved2;
    std::atomic<uint64_t> consumer_batches;
    uint8_t pad2[32];

    // ---- Cacheline 3: Counters & stats (offset 192..255) ----
    alignas(64) std::atomic<uint64_t> producer_backpressure_waits;
    std::atomic<uint64_t> producer_tokens_written;
    std::atomic<uint64_t> consumer_tokens_read;
    uint8_t pad3[40];
};

static_assert(std::atomic<uint64_t>::is_always_lock_free, "uint64_t atomics must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "uint32_t atomics must be lock-free");
static_assert(sizeof(std::atomic<uint64_t>) == 8);
static_assert(sizeof(std::atomic<uint32_t>) == 4);
static_assert(sizeof(ShmTokenRingHeader) == kShmTokenRingHeaderBytes,
              "ShmTokenRingHeader must be exactly 256 bytes (4 cachelines)");
static_assert(offsetof(ShmTokenRingHeader, head) == 64, "head must sit on cacheline 1 (64 B)");
static_assert(offsetof(ShmTokenRingHeader, producer_closed) == 88);
static_assert(offsetof(ShmTokenRingHeader, tail) == 128, "tail must sit on cacheline 2 (128 B)");
static_assert(offsetof(ShmTokenRingHeader, consumer_sleeping) == 136);
static_assert(offsetof(ShmTokenRingHeader, futex_word) == 140);
static_assert(offsetof(ShmTokenRingHeader, consumer_closed) == 144);
static_assert(offsetof(ShmTokenRingHeader, producer_backpressure_waits) == 192,
              "stats must sit on cacheline 3 (192 B)");

/// Lock-free SPSC shared-memory token ring handle (producer or consumer).
class ShmTokenRing {
public:
    ShmTokenRing() noexcept = default;
    ~ShmTokenRing() noexcept;

    ShmTokenRing(const ShmTokenRing&) = delete;
    ShmTokenRing& operator=(const ShmTokenRing&) = delete;

    ShmTokenRing(ShmTokenRing&& other) noexcept;
    ShmTokenRing& operator=(ShmTokenRing&& other) noexcept;

    /// True on platforms supporting POSIX shared memory / memfd (false on Windows).
    static bool is_supported() noexcept;

    /// Round/validate power-of-two capacity into [kShmTokenRingMinCapacity, kShmTokenRingMaxCapacity].
    static uint32_t sanitize_capacity(uint32_t requested) noexcept;

    /// Total mmap byte size for header + `capacity` records.
    static size_t region_bytes(uint32_t capacity) noexcept;

    /// Create a new POSIX `/dev/shm` ring (optionally falling back to `memfd_create` on failure).
    bool create_shm(const std::string& shm_name,
                    uint32_t capacity,
                    bool use_eventfd,
                    bool allow_memfd_fallback,
                    std::string& err);

    /// Create an anonymous Linux `memfd_create` ring (zero `/dev/shm` footprint).
    bool create_memfd(uint32_t capacity,
                      bool use_eventfd,
                      bool inheritable_fds,
                      std::string& err);

    /// Attach to an existing POSIX `/dev/shm` ring created by peer (`server.py` or test).
    bool attach_shm(const std::string& shm_name,
                    int event_fd,
                    bool as_producer,
                    std::string& err);

    /// Attach to an already-open shared memory / memfd file descriptor.
    bool attach_fd(int shm_fd,
                   int event_fd,
                   bool take_fd_ownership,
                   bool as_producer,
                   std::string& err);

    /// Fail-closed attachment driven by environment:
    ///   - Requires `STRATA_SHM_TOKEN_RING=1` (opt-in, default 0).
    ///   - Checks `STRATA_SHM_TOKEN_RING_FD` first (memfd / inherited fd), then `STRATA_SHM_TOKEN_RING_NAME`.
    ///   - Optional `STRATA_SHM_TOKEN_RING_EVENTFD` for kernel eventfd wakeup.
    bool open_from_env(std::string& err);

    /// Push a single token record into the ring (SPSC producer only).
    /// Returns false only if ring is closed, consumer closed, or backpressure timed out.
    bool push(int32_t slot_id,
              int32_t tok_id,
              uint32_t flags = kShmFlagToken,
              float logprob_f32 = 0.0f,
              uint32_t backpressure_timeout_ms = 5000u) noexcept;

    /// Push a batch of records with a single release-store commit and conditional wake.
    /// Records with `seq_no == 0` are automatically stamped with strictly monotonic sequence numbers.
    size_t push_batch(const ShmTokenRecord* records,
                      size_t count,
                      uint32_t backpressure_timeout_ms = 5000u) noexcept;

    /// Non-blocking zero-syscall batch drain (SPSC consumer only).
    size_t pop_batch(ShmTokenRecord* out, size_t max_count) noexcept;

    /// Adaptive spin + kernel `eventfd`/`futex` wait batch drain (zero lost wakeups).
    size_t pop_batch_wait(ShmTokenRecord* out,
                          size_t max_count,
                          uint32_t spin_iters = 128u,
                          uint32_t wait_timeout_ms = 50u) noexcept;

    /// Signal clean producer EOF and wake any sleeping consumer.
    void mark_producer_closed() noexcept;

    /// Signal clean consumer shutdown (unblocks producer backpressure waits).
    void mark_consumer_closed() noexcept;

    /// Idempotently unlink `/dev/shm/<name>` so the backing file disappears while mappings stay live.
    bool unlink_shm() noexcept;

    /// Unmap, close owned FDs, and unlink POSIX shm if still owned.
    void close() noexcept;

    bool is_open() const noexcept { return hdr_ != nullptr && records_ != nullptr; }
    ShmRingBackend backend() const noexcept { return backend_; }
    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t mask() const noexcept { return mask_; }
    const std::string& shm_name() const noexcept { return shm_name_; }
    int shm_fd() const noexcept { return shm_fd_; }
    int event_fd() const noexcept { return event_fd_; }
    uint64_t available() const noexcept;
    bool producer_closed() const noexcept;
    bool consumer_closed() const noexcept;
    const ShmTokenRingHeader* header() const noexcept { return hdr_; }

private:
    void wake_consumer() noexcept;
    bool wait_for_data(uint64_t observed_tail, uint32_t wait_timeout_ms) noexcept;
    bool map_and_validate(int fd, bool initialize, uint32_t capacity, uint32_t hdr_flags,
                          bool as_producer, std::string& err);

    void* map_ptr_ = nullptr;
    size_t map_bytes_ = 0;
    ShmTokenRingHeader* hdr_ = nullptr;
    ShmTokenRecord* records_ = nullptr;
    uint32_t capacity_ = 0;
    uint32_t mask_ = 0;
    uint64_t cached_head_ = 0;
    uint64_t cached_tail_ = 0;
    uint64_t next_seq_ = 0;
    int shm_fd_ = -1;
    int event_fd_ = -1;
    bool owns_shm_fd_ = false;
    bool owns_event_fd_ = false;
    bool owns_shm_name_ = false;
    bool is_producer_ = false;
    ShmRingBackend backend_ = ShmRingBackend::None;
    std::string shm_name_;
};

/// Process-lifetime `--serve` integration helpers (used by minimal <=5-line hooks in generate.cpp).
/// Opt-in via `STRATA_SHM_TOKEN_RING=1` (`default=0`).
bool shm_token_ring_serve_init_agx() noexcept;
bool shm_token_ring_emit_bt_agx(int32_t slot_id,
                                int32_t tok_id,
                                uint32_t flags = kShmFlagToken,
                                float logprob_f32 = 0.0f) noexcept;
void shm_token_ring_serve_shutdown_agx() noexcept;
bool shm_token_ring_serve_active_agx() noexcept;

}  // namespace strata::agx
