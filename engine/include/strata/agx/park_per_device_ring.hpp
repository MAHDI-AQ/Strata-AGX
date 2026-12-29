#pragma once
// include/strata/agx/park_per_device_ring.hpp - Opt-in Per-Device Async Park & Checkpoint VRAM Ring
// (`STRATA_PARK_PER_DEVICE_RING=1`, default=0).
//
// Eliminates cross-GPU singleton thrash in upstream `CkptAsync`/`ParkAsync` (where switching stages
// between devices destroys/recreates VRAM stages, pinned host buffers, and streams on every park)
// and replaces the hardcoded 1,536 MiB free-VRAM floor with per-device configurable budgets & floors
// (`STRATA_PARK_RING_MIB_BY_DEV`, `STRATA_PARK_RING_FLOOR_MIB_BY_DEV`, default floor "600,1200,600,600"):
//   - Independent mutex, `cudaStreamNonBlocking` `d2h_stream`, and reusable `2 x 4 MiB` pinned bounce
//     buffers per device (`kParkRingMaxDevs = 8`) — ZERO per-park `cudaHostRegister` churn!
//   - Evicts LRU victims BEFORE allocating/copying so free VRAM never dips below the per-device floor.
//   - Monotonic `(tag, slot_gen_id)` slot identities + active reader refcount so D2D ring-hit restores
//     run via unified fused `uint4` 1-to-1 copy (~60 us) WITHOUT joining background D2H threads!
//   - Fences `d2h_stream` on `d2d_done_ev` (`cudaEventDisableTiming`) and coalesces adjacent D2H spans
//     into contiguous `<= 4 MiB` DMA transfers.
//   - Bounded KV reset helper zeroes only `[0, written_pos)` instead of full `max_cells`.
//   - Anti-Xid teardown invariant: ZERO CUDA API calls in static destructors (explicit release API).

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr int    kParkRingMaxDevs    = 8;
inline constexpr size_t kParkRingPieceBytes = size_t{4} << 20;  // 4 MiB ping-pong pinned bounce

/// Parse a comma-separated per-device MiB list (e.g. "512,256,256,512" or "600,1200,600,600").
/// If `spec` is empty, uses `defaults[dev]` (clamped to last element if `dev >= defaults.size()`).
/// If `spec` has fewer entries than `dev + 1`, repeats its last entry.
uint64_t park_ring_parse_dev_mib_agx(const std::string& spec,
                                     int dev,
                                     const uint64_t* defaults,
                                     size_t n_defaults) noexcept;

/// Effective VRAM ring budget (bytes) for `dev` from `STRATA_PARK_RING_MIB_BY_DEV` (default 256 MiB/dev).
uint64_t park_ring_budget_bytes_for_dev_agx(int dev) noexcept;

/// Effective free VRAM safety floor (bytes) for `dev` from `STRATA_PARK_RING_FLOOR_MIB_BY_DEV`
/// (default "600,1200,600,600" MiB — protects protected GPU1 >= 1,200 MiB, unlocks Stage-2 @ 600 MiB).
uint64_t park_ring_floor_bytes_for_dev_agx(int dev) noexcept;

/// Contiguous host D2H span scheduled from a parked VRAM ring slot.
struct ParkD2hSpan {
    uint8_t* dst = nullptr;
    size_t   src_offset = 0;
    size_t   bytes = 0;
};

/// Coalesced DMA run: one `cudaMemcpyAsync` covering `[src_offset, src_offset + total_bytes)` into
/// the 4 MiB pinned bounce buffer, fanned out via fast host `std::memcpy` to `pieces`.
struct ParkCoalescedRun {
    size_t src_offset = 0;
    size_t total_bytes = 0;
    struct Piece {
        uint8_t* dst = nullptr;
        size_t   bounce_offset = 0;
        size_t   bytes = 0;
    };
    std::vector<Piece> pieces;
};

/// Merge adjacent/contiguous `ParkD2hSpan` items into `<= max_piece_bytes` coalesced DMA runs.
std::vector<ParkCoalescedRun> park_ring_coalesce_d2h_runs_agx(const std::vector<ParkD2hSpan>& spans,
                                                              size_t max_piece_bytes = kParkRingPieceBytes);

/// Per-device ring telemetry snapshot (for tests & diagnostics).
struct ParkDevRingStats {
    uint64_t budget_bytes = 0;
    uint64_t floor_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t active_slots = 0;
    uint64_t ring_hits = 0;
    uint64_t ring_misses = 0;
    uint64_t evictions = 0;
    uint64_t floor_skips = 0;
    uint64_t d2h_launches = 0;
    uint64_t d2h_coalesced_runs = 0;
    uint64_t bounce_allocs = 0;  // MUST stay <= 1 per device across infinite parks (0 churn!)
    uint64_t slot_gen_bumps = 0;
};

/// Injectable ops for deterministic CPU unit testing of per-device floors, eviction-before-copy,
/// `(tag, slot_gen_id)` ABA safety, and cross-device concurrency without a GPU.
struct ParkRingMockOps {
    std::function<bool(int dev, size_t& free_b, size_t& total_b)> mem_info;
    std::function<void*(int dev, size_t bytes)>                   alloc_vram;
    std::function<void(int dev, void* ptr)>                       free_vram;
    std::function<void(int dev, void* dst, const void* src, size_t n)> copy_d2d;
    std::function<void(int dev, void* host_dst, const void* dev_src, size_t n)> copy_d2h;
};

/// Install/clear mock ops for CPU unit tests (pass empty `ParkRingMockOps{}` to restore real CUDA ops).
void park_ring_set_mock_ops_for_tests_agx(ParkRingMockOps ops);

/// Override the thread-local simulated current device index when mock ops are installed in tests.
void park_ring_set_mock_cur_dev_for_tests_agx(int dev) noexcept;

// =================================================================================================
// 1. Per-Device Checkpoint (`conversation_state.cpp`) Ring Hooks
// =================================================================================================

/// Join in-flight per-device checkpoint D2H copy writing `only` (or all devices if `only == nullptr`).
/// Returns true if all joined copies succeeded.
bool park_ring_ckpt_join_agx(const void* only) noexcept;

/// Join in-flight checkpoint D2H copy on the CURRENT device ONLY (never blocks peer GPUs!).
bool park_ring_ckpt_join_cur_dev_agx(const void* only = nullptr) noexcept;

/// Save GDN checkpoint `dev_src[0..n)` on `dev` into a per-device VRAM ring slot (fenced via
/// `d2d_done_ev` -> `d2h_stream`), launch coalesced 4 MiB ping-pong D2H into `host_dst`, and return
/// a unique non-zero `out_tag` encoding `(dev, slot_gen_id)` for fast D2D ring-hit restores!
/// Returns true when handled (caller skips upstream singleton `CkptAsync` and sets `staged = true`).
bool park_ring_ckpt_save_gdn_agx(int dev,
                                 uint8_t* host_dst,
                                 const void* dev_src,
                                 size_t n,
                                 uint64_t& out_tag,
                                 std::string& err,
                                 void* src_stream = nullptr) noexcept;

/// Current-device wrapper for `conversation_state.cpp` (resolves `cudaGetDevice` internally).
bool park_ring_ckpt_save_cur_dev_gdn_agx(uint8_t* host_dst,
                                         const void* dev_src,
                                         size_t n,
                                         uint64_t& out_tag,
                                         std::string& err,
                                         void* src_stream = nullptr) noexcept;

/// Fast D2D ring-hit restore for a GDN checkpoint tagged with `dev_tag` on `dev`.
/// Runs WITHOUT joining background D2H threads (pins slot reader refcount across D2D copy!).
/// Returns `1` on ring hit + restore OK, `0` on ring miss (caller joins & restores from host),
/// `-1` on hard CUDA error (`err` populated).
int park_ring_ckpt_restore_gdn_agx(int dev,
                                   uint64_t dev_tag,
                                   void* dev_dst,
                                   size_t n,
                                   std::string& err) noexcept;

/// Current-device wrapper for `conversation_state.cpp`.
int park_ring_ckpt_restore_cur_dev_gdn_agx(uint64_t dev_tag,
                                           void* dev_dst,
                                           size_t n,
                                           std::string& err) noexcept;

// =================================================================================================
// 2. Per-Device KV Snapshot (`conversation_snapshot.cpp`) Ring Hooks
// =================================================================================================

/// Begin a per-device async KV park of `need` total bytes on `dev` (evicts victims BEFORE alloc,
/// enforces `park_ring_floor_bytes_for_dev_agx(dev)`). Returns true if ring slot acquired.
bool park_ring_kv_begin_agx(int dev, size_t need) noexcept;
bool park_ring_kv_begin_cur_dev_agx(size_t need) noexcept;

/// Allocate a unique per-layer `image.dev_tag` inside the active KV park transaction on the current
/// device (0 if no ring transaction is active on this device).
uint64_t park_ring_kv_next_img_tag_cur_dev_agx() noexcept;

/// Stage one KV layer part (`part_idx` in `0..4`: K, V, K_scale, V_scale, idx_pooled) into the
/// active per-device ring slot on `dev`, queueing only `[keep_bytes, size_bytes)` for async D2H.
/// Returns `1` if handled into ring slot, `0` if ring not active/fit, `-1` on hard error.
int park_ring_kv_stage_part_agx(int dev,
                                uint64_t img_tag,
                                size_t part_idx,
                                const void* dev_src,
                                size_t size_bytes,
                                size_t keep_bytes,
                                const std::vector<ParkD2hSpan>& host_targets,
                                std::string& err) noexcept;

/// Current active CUDA device index (0 in standalone CPU tests, -1 on CUDA error).
int park_ring_current_device_agx() noexcept;

/// Thin `ConversationBuffer` staging helper for `conversation_snapshot.cpp`: resizes `buf` for
/// overwrite, collects `[keep_bytes, size_bytes)` spans, and queues into the current device's ring.
/// Returns `1` if handled, `0` if ring inactive / host-resident / does not fit, `-1` on hard error.
template <typename ConvBufT>
inline int park_ring_kv_stage_buf_cur_dev_agx(uint64_t img_tag,
                                              size_t part_idx,
                                              const void* dev_src,
                                              bool src_on_device,
                                              size_t size_bytes,
                                              size_t keep_bytes,
                                              ConvBufT& buf,
                                              std::string& err) noexcept {
    if (!src_on_device || img_tag == 0 || size_bytes == 0 || dev_src == nullptr) return 0;
    int dev = 0;
    const int cur = park_ring_current_device_agx();
    if (cur < 0) return 0;
    dev = cur;
    std::vector<ParkD2hSpan> spans;
    if (size_bytes > keep_bytes) {
        buf.resize_for_overwrite(size_bytes);
        if (!buf.visit(keep_bytes, size_bytes - keep_bytes, [&](uint8_t* p, size_t n, size_t at) {
                spans.push_back({p, at, n});
                return true;
            })) {
            err = "park ring kv stage: buffer visit failed";
            return -1;
        }
    } else {
        buf.resize_for_overwrite(size_bytes);
    }
    return park_ring_kv_stage_part_agx(dev, img_tag, part_idx, dev_src, size_bytes, keep_bytes, spans, err);
}

/// Flush batched D2D copies into the active ring slot (via unified fused `uint4` kernel when
/// available!), fence `d2h_stream` on `d2d_done_ev`, and launch coalesced 4 MiB ping-pong D2H!
bool park_ring_kv_launch_agx(int dev, std::string& err, void* src_stream = nullptr) noexcept;
bool park_ring_kv_launch_cur_dev_agx(std::string& err, void* src_stream = nullptr) noexcept;

/// Abandon an active uncommitted KV park on `dev` cleanly without leaking its slot.
void park_ring_kv_abandon_agx(int dev) noexcept;
void park_ring_kv_abandon_cur_dev_agx() noexcept;

/// Join in-flight KV D2H background copies (`dev < 0` joins all devices; `dev >= 0` joins only `dev`).
bool park_ring_kv_join_agx(int dev = -1) noexcept;

/// Join in-flight KV D2H copy on the CURRENT device ONLY (never blocks peer GPUs!).
bool park_ring_kv_join_cur_dev_agx() noexcept;

/// Join in-flight KV D2H copy strictly for the owning device encoded inside `slot_tag`!
bool park_ring_kv_join_for_tag_agx(uint64_t slot_tag) noexcept;

/// Quiesce any in-flight background park/checkpoint D2H on `dev` ONLY (O(1) atomic fast-path when
/// idle; waits for BOTH pending futures AND active `d2h_busy` / `active_d2h` workers so concurrent
/// joins can never return while `d2h_stream` is still inside CUDA).
void park_ring_quiesce_device_agx(int dev) noexcept;

/// Quiesce any in-flight background park/checkpoint D2H across ALL devices (O(1) single global
/// atomic fast-path when idle: ~1 ns). Used strictly on cold CUDA graph capture/instantiation/
/// eviction paths so NVIDIA driver process-wide graph locks NEVER contend with peer-device
/// `d2h_stream` / `cudaEventBlockingSync` workers!
void park_ring_quiesce_all_devices_agx() noexcept;

/// Total count of currently active background park/checkpoint D2H workers across all devices.
uint32_t park_ring_total_active_d2h_agx() noexcept;

/// Return the unique non-zero slot tag for the most recently begun KV park on `dev` (0 if none).
uint64_t park_ring_kv_slot_tag_agx(int dev) noexcept;
uint64_t park_ring_kv_slot_tag_cur_dev_agx() noexcept;

/// True iff `img_tag` is currently live (resident & non-evicted) in `dev`'s KV ring!
bool park_ring_kv_has_tag_agx(int dev, uint64_t img_tag) noexcept;
bool park_ring_kv_has_tag_cur_dev_agx(uint64_t img_tag) noexcept;

/// Single-launch unified fused `uint4` 1-to-1 D2D ring-hit restore of all 5 KV parts for `img_tag`
/// on `dev` WITHOUT joining background D2H threads!
/// Returns `1` on ring hit + restore OK, `0` on ring miss, `-1` on hard CUDA error.
int park_ring_kv_restore_agx(int dev,
                             uint64_t img_tag,
                             const std::array<void*, 5>& dst,
                             const std::array<size_t, 5>& sizes,
                             std::string& err) noexcept;
int park_ring_kv_restore_cur_dev_agx(uint64_t img_tag,
                                     const std::array<void*, 5>& dst,
                                     const std::array<size_t, 5>& sizes,
                                     std::string& err) noexcept;

/// Release a live KV ring slot by `slot_tag` (marks reusable; waits only if its own D2H/readers active).
void park_ring_kv_release_tag_agx(uint64_t slot_tag) noexcept;

/// Bounded KV reset helper: zeroes ONLY `[0, written_pos)` cells of a flat contiguous KV buffer
/// (clamped to `max_cells`) on `stream` instead of wiping full `max_cells` capacity!
bool park_ring_bounded_kv_zero_agx(int dev,
                                   void* dev_buf,
                                   int64_t written_pos,
                                   int64_t max_cells,
                                   size_t bytes_per_cell,
                                   void* stream) noexcept;

/// Query stats for device `dev` (combines ckpt + kv rings on `dev`).
ParkDevRingStats park_ring_stats_for_dev_agx(int dev) noexcept;

/// Explicit Anti-Xid teardown (frees all VRAM slots, pinned bounce buffers, streams & events).
/// Safe to call before shutdown or at the end of unit tests; NEVER invoked from static destructors!
size_t park_per_device_ring_release_all_agx() noexcept;

}  // namespace strata::agx
