#pragma once
// include/strata/agx/shm_grammar_mask.hpp - Lock-free zero-copy shared-memory grammar bitmask pool.
//
// Eliminates per-step base64 encoding/decoding and multi-megabyte ASCII pipe traffic during
// constrained decoding (`STRATA_SHM_GRAMMAR_MASK=1`, default 0 = byte-identical stdio `MQ`/`MK`/`MKN`).
//
// Binary ABI (shared bit-for-bit with `terminal/serve/agx/shm_grammar_mask.py`):
//   - Global header (`256 B`, 4 x 64 B cachelines, `magic = 0x4B534D57u`):
//       CL0 [0..63]   : immutable pool geometry (`max_slots`, `max_rows_per_slot`, `vocab_size`,
//                       `words_per_row`, `row_stride_bytes`, `slot_ctrl_offset`, `slab_offset`,
//                       `total_bytes`, `server_pid`, `engine_pid`, `flags`)
//       CL1 [64..127] : server-owned lifecycle & telemetry atomics
//       CL2 [128..191]: engine-owned lifecycle & telemetry atomics
//       CL3 [192..255]: reserved
//   - Per-slot cacheline-split control block (`128 B`, 2 x 64 B cachelines, `ShmGrammarSlotCtrl[max_slots]`):
//       CL0 [0..63]   : server-owned (`published_seq` release-stored LAST, `req_gen`, `phase`,
//                       `num_rows`, `active_buf`, `n_cut_ids`, `cut_ids[8]`)
//       CL1 [64..127] : engine-owned (`consumed_seq` release-stored after copy/H2D stage,
//                       `engine_req_gen`, `draft_count`, `engine_flags`, `draft_ids[10]`)
//   - Double-buffered (`buf in {0, 1}`) bitmask slab at `slab_offset`:
//       Each row is `words_per_row * 4 B` (rounded to a 64 B cacheline multiple; e.g., 248,320 vocab ->
//       7,760 uint32 words = 31,040 B = 485 x 64 B). Every row starts on a 64 B boundary.
//
// Safety invariants:
//   - Strict `req_gen` validation on every consume prevents recycled-slot mask leakage.
//   - POSIX `shm_open` (`0600`) + immediate `shm_unlink()` once peer attaches (+ Linux `memfd_create`
//     fallback); fail-closed on Windows or ABI mismatch -> byte-identical stdio fallback.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::agx {

inline constexpr uint32_t kShmGrammarMaskMagic          = 0x4B534D57u;  // "WMSK" little-endian
inline constexpr uint32_t kShmGrammarMaskVersion        = 1u;
inline constexpr uint32_t kShmGrammarMaskHeaderBytes    = 256u;
inline constexpr uint32_t kShmGrammarMaskSlotCtrlBytes  = 128u;
inline constexpr uint32_t kShmGrammarMaskDefaultSlots   = 64u;
inline constexpr uint32_t kShmGrammarMaskMaxSlotsCap    = 64u;
inline constexpr uint32_t kShmGrammarMaskDefaultRows    = 8u;
inline constexpr uint32_t kShmGrammarMaskMaxRowsCap     = 32u;
inline constexpr uint32_t kShmGrammarMaskDefaultVocab   = 248320u;
inline constexpr uint32_t kShmGrammarMaskMaxCutIds      = 8u;
inline constexpr uint32_t kShmGrammarMaskMaxDraftIds    = 10u;

enum ShmGrammarMaskPhase : uint32_t {
    kShmMaskPhaseFree    = 0u,  // Unconstrained ("MF")
    kShmMaskPhaseMasked  = 1u,  // Bitmask active ("MK" / "MKN", num_rows >= 1)
    kShmMaskPhaseCutOnly = 2u,  // Free with cut token IDs ("MF cut=...")
    kShmMaskPhaseError   = 3u,  // Fail-closed error / cancelled
};

enum ShmGrammarMaskHdrFlag : uint32_t {
    kShmMaskHdrMemfdBacked = 1u << 0,
};

enum class ShmGrammarMaskBackend : uint8_t {
    None     = 0,
    PosixShm = 1,
    Memfd    = 2,
};

/// 256-byte cacheline-isolated pool header (4 x 64 B cachelines).
struct alignas(64) ShmGrammarMaskHeader {
    // ---- Cacheline 0 [0..63]: Immutable pool geometry ----
    uint32_t magic;
    uint32_t version;
    uint32_t max_slots;
    uint32_t max_rows_per_slot;
    uint32_t vocab_size;
    uint32_t words_per_row;
    uint32_t row_stride_bytes;
    uint32_t slot_ctrl_offset;
    uint64_t slab_offset;
    uint64_t total_bytes;
    uint32_t server_pid;
    uint32_t engine_pid;
    uint32_t flags;
    uint32_t reserved0;

    // ---- Cacheline 1 [64..127]: Server-owned lifecycle & counters ----
    alignas(64) std::atomic<uint32_t> server_closed;
    std::atomic<uint32_t> reserved_s0;
    std::atomic<uint64_t> server_exchanges;
    std::atomic<uint64_t> server_errors;
    uint8_t pad1[40];

    // ---- Cacheline 2 [128..191]: Engine-owned lifecycle & counters ----
    alignas(64) std::atomic<uint32_t> engine_closed;
    std::atomic<uint32_t> reserved_e0;
    std::atomic<uint64_t> engine_exchanges;
    std::atomic<uint64_t> stale_gen_drops;
    std::atomic<uint64_t> fallbacks;
    uint8_t pad2[32];

    // ---- Cacheline 3 [192..255]: Reserved ----
    alignas(64) uint8_t pad3[64];
};

static_assert(std::atomic<uint64_t>::is_always_lock_free, "uint64_t atomics must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "uint32_t atomics must be lock-free");
static_assert(sizeof(ShmGrammarMaskHeader) == kShmGrammarMaskHeaderBytes,
              "ShmGrammarMaskHeader must be exactly 256 bytes");
static_assert(offsetof(ShmGrammarMaskHeader, slab_offset) == 32);
static_assert(offsetof(ShmGrammarMaskHeader, total_bytes) == 40);
static_assert(offsetof(ShmGrammarMaskHeader, server_pid) == 48);
static_assert(offsetof(ShmGrammarMaskHeader, engine_pid) == 52);
static_assert(offsetof(ShmGrammarMaskHeader, flags) == 56);
static_assert(offsetof(ShmGrammarMaskHeader, server_closed) == 64);
static_assert(offsetof(ShmGrammarMaskHeader, engine_closed) == 128);
static_assert(offsetof(ShmGrammarMaskHeader, stale_gen_drops) == 144);
static_assert(offsetof(ShmGrammarMaskHeader, pad3) == 192);

/// 128-byte cacheline-split per-slot control block (CL0 server-owned, CL1 engine-owned).
struct alignas(64) ShmGrammarSlotCtrl {
    // ---- Cacheline 0 [0..63]: Server-owned publication block ----
    std::atomic<uint64_t> published_seq;
    uint64_t req_gen;
    uint32_t phase;
    uint32_t num_rows;
    uint32_t active_buf;
    uint32_t n_cut_ids;
    int32_t  cut_ids[kShmGrammarMaskMaxCutIds];

    // ---- Cacheline 1 [64..127]: Engine-owned query & consumption block ----
    alignas(64) std::atomic<uint64_t> consumed_seq;
    uint64_t engine_req_gen;
    uint32_t draft_count;
    uint32_t engine_flags;
    int32_t  draft_ids[kShmGrammarMaskMaxDraftIds];
};

static_assert(sizeof(ShmGrammarSlotCtrl) == kShmGrammarMaskSlotCtrlBytes,
              "ShmGrammarSlotCtrl must be exactly 128 bytes");
static_assert(offsetof(ShmGrammarSlotCtrl, published_seq) == 0);
static_assert(offsetof(ShmGrammarSlotCtrl, req_gen) == 8);
static_assert(offsetof(ShmGrammarSlotCtrl, phase) == 16);
static_assert(offsetof(ShmGrammarSlotCtrl, num_rows) == 20);
static_assert(offsetof(ShmGrammarSlotCtrl, active_buf) == 24);
static_assert(offsetof(ShmGrammarSlotCtrl, n_cut_ids) == 28);
static_assert(offsetof(ShmGrammarSlotCtrl, cut_ids) == 32);
static_assert(offsetof(ShmGrammarSlotCtrl, consumed_seq) == 64);
static_assert(offsetof(ShmGrammarSlotCtrl, engine_req_gen) == 72);
static_assert(offsetof(ShmGrammarSlotCtrl, draft_count) == 80);
static_assert(offsetof(ShmGrammarSlotCtrl, engine_flags) == 84);
static_assert(offsetof(ShmGrammarSlotCtrl, draft_ids) == 88);

/// Parsed result of a zero-copy slot consume operation.
struct ShmGrammarSlotView {
    uint32_t        phase = kShmMaskPhaseFree;
    uint32_t        num_rows = 0;
    uint32_t        active_buf = 0;
    uint32_t        words_per_row = 0;
    uint32_t        row_stride_bytes = 0;
    uint64_t        seq = 0;
    const uint32_t* rows_ptr = nullptr;  // Contiguous [num_rows * words_per_row] in SHM when phase==MASKED
    uint32_t        n_cut_ids = 0;
    int32_t         cut_ids[kShmGrammarMaskMaxCutIds]{};
};

/// Zero-dependency structural adapter matching `Bm64BatchSlotMaskView` field-for-field
/// (`rows_ptr`, `num_rows`, `words_per_row`, `row_stride_words`) with zero cross-header coupling.
template <typename Bm64ViewT>
inline void shm_grammar_fill_bm64_view_agx(const ShmGrammarSlotView& src, Bm64ViewT& dst) noexcept {
    const bool on = (src.phase == kShmMaskPhaseMasked && src.rows_ptr != nullptr &&
                     src.num_rows > 0u && src.words_per_row > 0u);
    const uint32_t stride_words =
        (src.row_stride_bytes >= src.words_per_row * static_cast<uint32_t>(sizeof(uint32_t)))
            ? (src.row_stride_bytes / static_cast<uint32_t>(sizeof(uint32_t)))
            : src.words_per_row;
    dst.rows_ptr         = on ? src.rows_ptr : nullptr;
    dst.num_rows         = on ? static_cast<int32_t>(src.num_rows) : 0;
    dst.words_per_row    = on ? static_cast<int64_t>(src.words_per_row) : 0;
    dst.row_stride_words = on ? static_cast<int64_t>(stride_words) : 0;
}

/// Per-slot batch query input for Phase-B `MQB`/`MKB` multi-slot exchange.
struct ShmBatchSlotQuery {
    uint32_t       slot = 0;
    uint64_t       req_gen = 0;
    const int32_t* draft_ids = nullptr;
    uint32_t       draft_count = 0;
    uint32_t       engine_flags = 0;
};

/// Per-slot batch mask result returned by `shm_grammar_mask_exchange_batch_agx`.
struct ShmBatchSlotMaskResult {
    uint32_t           slot = 0;
    uint64_t           req_gen = 0;
    uint64_t           seq = 0;
    ShmGrammarSlotView view{};
};

/// Parsed wire reply `MKS <slot> <req_gen> <seq>`.
struct ShmMksReply {
    uint32_t slot = 0;
    uint64_t req_gen = 0;
    uint64_t seq = 0;
};

/// Parsed wire reply `MKB <gid> <n> <slot0>:<seq0> ...` (or compact `MKB <gid> <batch_seq>`).
struct ShmMkbEntry {
    uint32_t slot = 0;
    uint64_t seq = 0;
};

struct ShmMkbReply {
    uint32_t                 gid = 0;
    bool                     compact_batch_seq = false;
    uint64_t                 batch_seq = 0;
    std::vector<ShmMkbEntry> entries;
};

/// Shared-memory grammar bitmask pool handle (engine client or test server peer).
class ShmGrammarMaskPool {
public:
    ShmGrammarMaskPool() noexcept = default;
    ~ShmGrammarMaskPool() noexcept;

    ShmGrammarMaskPool(const ShmGrammarMaskPool&) = delete;
    ShmGrammarMaskPool& operator=(const ShmGrammarMaskPool&) = delete;

    ShmGrammarMaskPool(ShmGrammarMaskPool&& other) noexcept;
    ShmGrammarMaskPool& operator=(ShmGrammarMaskPool&& other) noexcept;

    static bool is_supported() noexcept;
    static uint32_t aligned_words_per_row(uint32_t vocab_size) noexcept;
    static uint32_t sanitize_max_slots(uint32_t requested) noexcept;
    static uint32_t sanitize_max_rows(uint32_t requested) noexcept;
    static uint64_t compute_slab_offset(uint32_t max_slots) noexcept;
    static uint64_t compute_total_bytes(uint32_t max_slots, uint32_t max_rows, uint32_t vocab_size) noexcept;

    /// Create a new POSIX `/dev/shm` pool (optionally falling back to Linux `memfd_create`).
    bool create_shm(const std::string& shm_name,
                    uint32_t max_slots,
                    uint32_t max_rows,
                    uint32_t vocab_size,
                    bool allow_memfd_fallback,
                    std::string& err);

    /// Create an anonymous Linux `memfd_create` pool (zero `/dev/shm` footprint).
    bool create_memfd(uint32_t max_slots,
                      uint32_t max_rows,
                      uint32_t vocab_size,
                      bool inheritable_fd,
                      std::string& err);

    /// Attach to an existing POSIX `/dev/shm` pool created by the Python server.
    bool attach_shm(const std::string& shm_name, bool as_engine, std::string& err);

    /// Attach to an already-open shared memory / memfd descriptor.
    bool attach_fd(int shm_fd, bool take_fd_ownership, bool as_engine, std::string& err);

    /// Fail-closed environment attachment:
    ///   - Requires `STRATA_SHM_GRAMMAR_MASK=1` (default 0).
    ///   - Checks `STRATA_SHM_GRAMMAR_MASK_FD` first, then `STRATA_SHM_GRAMMAR_MASK_NAME`.
    ///   - Validates header geometry (including `vocab_size >= expected_vocab` if `expected_vocab > 0`).
    bool open_from_env(uint32_t expected_vocab, std::string& err);

    /// Engine-side query preparation: writes `engine_req_gen` + up to `kShmGrammarMaskMaxDraftIds`
    /// speculative draft IDs (`window[1..T-1]`) into `slot` CL1.
    bool write_engine_query(uint32_t slot,
                            uint64_t req_gen,
                            const int32_t* draft_ids,
                            uint32_t draft_count,
                            uint32_t engine_flags = 0u) noexcept;

    /// Server/test-side publication helper: writes bitmasks into inactive ping-pong buffer `buf ^ 1`,
    /// stamps `req_gen`/`phase`/`num_rows`/`active_buf`/`cut_ids`, and release-stores `published_seq`.
    bool publish_slot(uint32_t slot,
                      uint64_t req_gen,
                      uint32_t phase,
                      const uint32_t* rows_words,
                      uint32_t num_rows,
                      const int32_t* cut_ids,
                      uint32_t n_cut_ids,
                      uint64_t& out_seq) noexcept;

    /// Engine-side fail-closed acquire & validation of published slot state (ZERO allocation).
    /// Caller MUST call `ack_consumed(slot, view.seq)` after reading `view.rows_ptr` (e.g. after copy/H2D).
    bool acquire_published_slot(uint32_t slot,
                                uint64_t expected_req_gen,
                                uint64_t expected_seq,
                                ShmGrammarSlotView& out_view,
                                std::string& err) noexcept;

    /// Release-store `consumed_seq = seq` on `slot` CL1 so server can safely reuse that ping-pong buffer.
    void ack_consumed(uint32_t slot, uint64_t seq) noexcept;

    /// Direct pointer to `(slot, buf, row)` bitmask words (64-byte aligned, `words_per_row` uint32s).
    uint32_t*       mutable_row_ptr(uint32_t slot, uint32_t buf, uint32_t row) noexcept;
    const uint32_t* row_ptr(uint32_t slot, uint32_t buf, uint32_t row) const noexcept;

    ShmGrammarSlotCtrl*       slot_ctrl(uint32_t slot) noexcept;
    const ShmGrammarSlotCtrl* slot_ctrl(uint32_t slot) const noexcept;

    bool unlink_shm() noexcept;
    void close() noexcept;

    bool is_open() const noexcept { return hdr_ != nullptr && ctrls_ != nullptr && slab_ != nullptr; }
    ShmGrammarMaskBackend backend() const noexcept { return backend_; }
    uint32_t max_slots() const noexcept { return max_slots_; }
    uint32_t max_rows_per_slot() const noexcept { return max_rows_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t words_per_row() const noexcept { return words_per_row_; }
    uint32_t row_stride_bytes() const noexcept { return row_stride_bytes_; }
    const std::string& shm_name() const noexcept { return shm_name_; }
    int shm_fd() const noexcept { return shm_fd_; }
    const ShmGrammarMaskHeader* header() const noexcept { return hdr_; }

private:
    bool map_and_validate(int fd,
                          bool initialize,
                          uint32_t max_slots,
                          uint32_t max_rows,
                          uint32_t vocab_size,
                          uint32_t hdr_flags,
                          bool as_engine,
                          std::string& err);

    void*                 map_ptr_ = nullptr;
    size_t                map_bytes_ = 0;
    ShmGrammarMaskHeader* hdr_ = nullptr;
    ShmGrammarSlotCtrl*   ctrls_ = nullptr;
    uint8_t*              slab_ = nullptr;
    uint32_t              max_slots_ = 0;
    uint32_t              max_rows_ = 0;
    uint32_t              vocab_size_ = 0;
    uint32_t              words_per_row_ = 0;
    uint32_t              row_stride_bytes_ = 0;
    int                   shm_fd_ = -1;
    bool                  owns_shm_fd_ = false;
    bool                  owns_shm_name_ = false;
    bool                  is_engine_ = false;
    ShmGrammarMaskBackend backend_ = ShmGrammarMaskBackend::None;
    std::string           shm_name_;
};

/// Wire codecs for Phase A (`MQS`/`MKS`) and Phase B (`MQB`/`MKB`) signaling lines.
std::string format_mqs_line_agx(uint32_t slot, uint64_t req_gen, int window_t);
bool        parse_mks_reply_agx(const std::string& line, ShmMksReply& out, std::string& err);

std::string format_mqb_line_agx(uint32_t gid, const std::vector<std::pair<uint32_t, uint64_t>>& slot_gens);
bool        parse_mkb_reply_agx(const std::string& line, ShmMkbReply& out, std::string& err);

// =================================================================================================
// Serve-mode process singleton hooks (`generate.cpp` <= 5-line hooks, default=0 -> zero overhead)
// =================================================================================================

/// Attach shared-memory grammar bitmask pool during `strata --serve` startup if
/// `STRATA_SHM_GRAMMAR_MASK=1`. Prints `INFO shm_grammar_mask=1 ...` on success.
bool shm_grammar_mask_serve_init_agx(int64_t model_vocab_size) noexcept;

/// True iff the shared-memory grammar bitmask pool is attached and active.
bool shm_grammar_mask_serve_active_agx() noexcept;

/// Clean shutdown helper (registered via `atexit` on successful serve init).
void shm_grammar_mask_serve_shutdown_agx() noexcept;

/// Solo `GEN` mask exchange drop-in (`generate.cpp` `if (req_mask)` block).
/// Writes drafts into slot 0 CL1, emits `MQS 0 <req_gen> <T>\n`, reads reply via `next_line`,
/// validates `MKS` (or gracefully parses legacy `MF`/`MK`/`MKN` reply), fills `gm_on`/`gm_rows`/
/// `gm_words`/`gm_cut`, and stamps `consumed_seq`.
/// Returns `true` when the exchange succeeded cleanly; returns `false` with `cancelled = true`
/// and `finish = "cancel"` on EOF/STOP/protocol error, or `false` with `cancelled = false`
/// to fall back to stdio `MQ`.
bool shm_grammar_mask_exchange_solo_agx(
    const int32_t* window,
    int& T,
    const std::function<bool(std::string&)>& next_line,
    const std::atomic<bool>& stop_req,
    bool& gm_on,
    int& gm_rows,
    std::vector<uint32_t>& gm_words,
    std::vector<int32_t>& gm_cut,
    const char*& finish,
    bool& cancelled,
    int& mq_asked) noexcept;

/// Phase-B batch `MQB`/`MKB` exchange across an explicit `ShmGrammarMaskPool`.
/// Fails closed if any query has `draft_count > kShmGrammarMaskMaxDraftIds` (10), if slot is out
/// of range, if ping-pong unconsumed depth exceeds 1, or if `MKB` reply fails validation.
/// Caller MUST invoke `shm_grammar_mask_ack_batch_agx` strictly AFTER H2D staging consumes `results`.
bool shm_grammar_mask_exchange_batch_pool_agx(
    ShmGrammarMaskPool& pool,
    uint32_t gid,
    const ShmBatchSlotQuery* queries,
    size_t n_queries,
    const std::function<bool(const std::string&)>& send_line,
    const std::function<bool(std::string&)>& next_line,
    std::vector<ShmBatchSlotMaskResult>& results,
    std::string& err) noexcept;

/// Serve-singleton convenience wrapper for `shm_grammar_mask_exchange_batch_pool_agx` (writes to stdout).
bool shm_grammar_mask_exchange_batch_agx(
    uint32_t gid,
    const ShmBatchSlotQuery* queries,
    size_t n_queries,
    const std::function<bool(std::string&)>& next_line,
    std::vector<ShmBatchSlotMaskResult>& results,
    std::string& err) noexcept;

/// Stamp `consumed_seq = seq` on each slot CL1 strictly AFTER H2D mask staging completes.
void shm_grammar_mask_ack_batch_pool_agx(
    ShmGrammarMaskPool& pool,
    const std::vector<ShmBatchSlotMaskResult>& results) noexcept;

void shm_grammar_mask_ack_batch_agx(
    const std::vector<ShmBatchSlotMaskResult>& results) noexcept;

}  // namespace strata::agx
