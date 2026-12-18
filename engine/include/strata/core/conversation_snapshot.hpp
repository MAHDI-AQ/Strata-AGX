#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <string>
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <array>
#include <memory>
#endif

namespace strata::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr,
                          int bounce_slot = 0);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
// K21: no CUDA calls or destination writes. Whether a retained K/V image still holds the reusable prefix the
// new layout's kept extent needs (every part's live size >= keep, extent-independent geometry unchanged).
// False (with `why`) means eviction / pool reclaim / a re-carved state lost the prefix: the caller degrades to
// a full cold re-park (unchanged_tokens = 0) instead of a fatal "missing reusable prefix".
bool conversation_kv_prefix_reusable(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                     int64_t upto, bool include_index, int64_t unchanged_tokens, std::string& why);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);
// conversation_kv_save(from) + conversation_kv_restore(to) without a host image, for two states of the same layout.
// The copies are complete on return; the residency refresh is queued on the legacy stream like the restore's.
// `queued`: the copies are only queued on the private copy stream, the refresh is ordered after them on the device,
// and the caller synchronizes the device before it reads or writes either state.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error, bool queued = false,
                          int64_t from_token = 0);
// The first `upto` tokens of an image captured at `captured` tokens: the leading bytes of each buffer (cells come
// first in the identity layout, as conversation_kv_save takes them), the image untouched.  Cells and indexer rows
// past `upto` in the restored pages hold the image's later tokens until a request writes them, as after a whole
// restore followed by a rewind to a checkpoint.
bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);
// Disk save without a host copy: the layer's authoritative K/V as a streamed source (same bytes and metadata as
// conversation_kv_save).  Caller synchronizes the device first and keeps the state untouched while it is read.
bool conversation_kv_source(SessionKvSource& source, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, std::string& error);
// The bytes of each K/V part (k, v, k_scale, v_scale, pooled) a snapshot of `upto` tokens holds: no state read.
bool conversation_kv_part_sizes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                                std::array<uint64_t, 5>& sizes, std::string& error);
// Disk sessions: the read limits this session can ever restore - its geometry and layer range, at most
// min(max_tokens, its cells) tokens, `max_checkpoints` checkpoints, the exact running-state sizes and the K/V part
// sizes at that many tokens - so session_file_read refuses an oversized or foreign file before it allocates.
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& session, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error);
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& session, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve (#216): `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
#ifdef STRATA_Q4_OPT
/// Stream-ordered checkpoint save (zero cudaDeviceSynchronize()):
/// waits for `compute_stream` on the device's non-blocking copy stream via a non-timing CUDA event
/// (preventing torn-GDN races without freezing other active streams), saves the checkpoint, and
/// optionally records `done_event` on the copy stream.
bool conversation_checkpoint_save_after_stream(ConversationCheckpoint& checkpoint, const SessionState& session,
                                               const ModelGeometry& g, void* compute_stream,
                                               void* done_event, std::string& error);
#endif
void conversation_checkpoint_prefault(ConversationCheckpoint& checkpoint);
/// STRATA_CKPT_ASYNC=1 (CUDA, opt-in): conversation_checkpoint_save copies the GDN state into a device staging buffer
/// and moves it into the checkpoint's host vector on a background thread (the PCIe copy overlaps what follows: the
/// rest of the prompt, the reply).  This waits for that copy; every reader of a checkpoint's bytes calls it first
/// (restore, snapshot save / restore, the parked copies, the session file, the serve loop at each request).  No-op
/// when nothing is in flight.
/// `only` (non-null): wait only when the copy in flight is into that checkpoint's GDN bytes.
void conversation_checkpoint_join(const void* only = nullptr);
/// STRATA_PARK_ASYNC: waits until the last parked image's K/V has landed in its host buffers (no-op otherwise); the
/// readers of a parked image's K/V call it first, and the image itself before it frees them (SavedConversation::pending).
void conversation_park_join();
void conversation_park_join_device(int dev);
/// STRATA_PARK_ASYNC=1 (CUDA, opt-in): between begin and launch, conversation_kv_save copies the device K/V device to
/// device into a VRAM stage (only while 1.5 GB of VRAM stays free beside it; else as before) and records where it
/// goes; launch moves the stage into the host buffers on a background thread (4 MiB pieces through two pinned
/// buffers), so the next prompt starts at once.  conversation_park_join (above) waits for it.
/// begin: false when it is off (the saves then copy as before); `need` is the K/V bytes the saves will copy.
bool conversation_park_async_begin(size_t need);
/// The recorded copies start (the device copies into the stage have landed when it returns); false: a copy failed.
bool conversation_park_async_launch(std::string& error);
/// Abandons a begun park that was not launched (the error paths): nothing was queued to the background.
void conversation_park_async_abandon();
/// STRATA_PARK_VRAM_MIB=N (with STRATA_PARK_ASYNC): a park also keeps the whole K/V of its image in VRAM, in a slot
/// of its own taken at begin while the slots' total stays within N MiB (and 1.5 GB of VRAM stays free), so a restore
/// of that image copies device to device from the slot (conversation_kv_restore / _prefix) instead of host to
/// device, and does not wait for the background copy.  The slot lives as long as the image and its K/V layers
/// (SavedConversation::pending, ConversationKv::pending).  Default 0: off.
/// The tag of the begun park's slot (0: none); kept until the next begin, for the tokens.
uint64_t conversation_park_slot_tag();
/// Frees the slot under `tag` (no-op for 0 or a slot already gone); the caller joined the copy that reads it.
void conversation_park_slot_release(uint64_t tag);
/// VRAM pressure: joins the background copy, then frees every slot and the stage.  Returns the bytes freed (0, and
/// nothing is touched, while STRATA_PARK_VRAM_MIB is unset).
size_t conversation_park_vram_release_all();
/// conversation_park_join, unless every K/V layer of `image` has its slot (the restore then reads no host buffer
/// the background copy could still be filling; a layer that falls back to the host joins for itself).
void conversation_park_join_for(const SavedConversation& image);
/// White-box / diagnostic counter: incremented whenever parallel stage/slot park binds a mismatched worker CUDA
/// device, rejects a non-device / cross-device / out-of-extent source pointer, or falls back from stage/slot DMA
/// to deterministic host-staged copying.
uint64_t conversation_snapshot_stage_guard_hits() noexcept;
void conversation_snapshot_reset_stage_guard_hits() noexcept;
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error,
                                     bool caller_synced = false);
// conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) of `ids` without a host image, for two
// sessions carved alike on the same device; the caller synchronizes the device before (as for the restore).
// `queued`: the copies are only queued (the private copy stream), and the caller synchronizes the device after too.
bool conversation_sync_copy_stream(std::string& error);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool conversation_record_copy_event(void* ev, std::string& error);
bool conversation_wait_copy_event(void* ev, std::string& error);
#endif

bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued = false);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0;
#endif
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
// Disk save without capturing the K/V on the host: `meta` gets everything but the K/V (running state copied,
// checkpoints as given by the view), `sources` one streamed source per QSA layer then the draft.  Caller has
// synchronized and must not run the session until the file is written.
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& session,
                                   const ModelGeometry& g, const QsaState& draft, std::string& error);
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& session,
                                   const ModelGeometry& g, const QsaState* draft, std::string& error);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
/// #2409: true when a restore (or a copy) on CUDA device `device` from the calling thread creates no copy stream: this
/// thread has one for the card or a finished thread left one in the pool. A restore writes into buffers that exist
/// already; a new stream is the one thing it can allocate (see program/conv_cache.hpp restore_fits).
bool conversation_copy_stream_ready(int device);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
/// PF-7 (STRATA_QWEN4_PF_POOL_BARRIERS=1): pre-create non-blocking copy streams & events in the
/// process-wide CopyHandlePool for `device` at init so worker/checkpoint threads never call
/// cudaStreamCreateWithFlags mid-prefill.
void conversation_prewarm_copy_handles(int device, int count);
#endif
// Prepared only for an exclusive, host-authoritative whole-session take.
// The incoming image remains untouched until all ranges and allocations pass.
struct ConversationKvSwapLayer {
    const QsaState* state = nullptr;
    ConversationKv* image = nullptr;
    std::array<uint8_t*, 4> active{};
    std::array<size_t, 5> active_bytes{}, incoming_bytes{};
    int format = 0;
    int64_t cells = 0, pooled_rows = 0, page_size = 0;
    ConversationBuffer pooled;
};
struct ConversationSwapPlan {
    std::vector<ConversationKvSwapLayer> layers;
    size_t image_bytes = 0, held_bytes = 0, additional_bytes = 0;
    // Conservative bytes not necessarily reflected in the final RAM sample.
    size_t final_additional_bytes = 0;
};
// The two estimates count shared incoming segments only once, including their
// actual capacity and the temporary directory needed for any growth.
bool conversation_snapshot_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                        const ConversationView& active, const SessionState& session,
                                        const ModelGeometry& g, const QsaState* draft, size_t block_bytes,
                                        std::string& error);
enum class ConversationSwap { unavailable, swapped, transfer_failed };
// The ready callback checks plan.final_additional_bytes against the latest RAM
// sample, as well as the image and held sizes against the cache budget.
// unavailable leaves the incoming image readable and permits the original
// park/restore path. transfer_failed must end the request/process, never retry.
ConversationSwap conversation_snapshot_swap(ConversationSwapPlan& plan, SavedConversation& incoming,
                                            SavedConversation& outgoing, const ConversationView& active,
                                            SessionState& session, const ModelGeometry& g, size_t block_bytes,
                                            const std::function<bool(size_t, size_t)>& ready, std::string& error);

// Internal K/V half of the whole-session operation; the state half owns the
// allocation, synchronization, rollback and running-state restore.
bool conversation_kv_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                  const SessionState& session, const ModelGeometry& g,
                                  const QsaState* draft, int64_t active_tokens, std::string& error);
bool conversation_kv_swap_reserve(ConversationSwapPlan& plan, uint8_t* scratch, size_t block_bytes,
                                  bool& transfer_failed, std::string& error);
void conversation_kv_swap_rollback(ConversationSwapPlan& plan);
bool conversation_kv_swap_exchange(ConversationSwapPlan& plan, const ModelGeometry& g,
                                   int64_t incoming_tokens, uint8_t* scratch, size_t block_bytes,
                                   bool& written, std::string& error);
void conversation_kv_swap_publish(ConversationSwapPlan& plan, SavedConversation& incoming,
                                 SavedConversation& outgoing, const ModelGeometry& g);

enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);
// The K/V of the image's first `upto` tokens (main layers and the draft layer), not its running state: the caller
// mounts a checkpoint taken at `upto`.  For a checkpoint of a parked conversation that a new conversation starts
// with, while the parked one stays where it is (ConversationCache::borrows).  Same failure contract as above.
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
// `storage` (optional, STRATA_CKPT_POOL): dropped checkpoints whose vectors the image's running state and checkpoint
// copies go into (their pages are in: no fresh pages to fault); the ones not used are left in it.
// `moved` (optional): checkpoints the caller drops after this, moved into the image after the copies of the view's
// (the image holds the same checkpoints as with all of them in the view; nothing is copied for these)
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr,
                                std::vector<ConversationCheckpoint>* storage = nullptr,
                                std::vector<ConversationCheckpoint>* moved = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error);
#ifdef STRATA_Q4_OPT
// Opt-in (STRATA_QWEN4_PF_PREALLOC_HOST=1): pre-allocate the per-GPU pinned DMA staging ring at init so
// active prefill chunks do not stall on 2x 17ms cudaHostAlloc calls on the first checkpoint save.
bool prealloc_device_dma_ring(int dev);
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
/// Opt-in (STRATA_QWEN4_PF_CKPT_ASYNC_D2H=1, default 0): per-stage asynchronous checkpoint capture.
/// Owns a persistent VRAM shadow buffer, pinned host staging buffer, low-priority non-blocking copy stream,
/// and two events so each pipeline stage snapshots GDN + small QSA/PLE running state via D2D on its compute
/// stream and streams <= 4 MiB D2H slices on its private copy stream without draining the compute stream or
/// contending on the global CkptAsync mutex.
struct AsyncStageCheckpointPart {
    ConversationCheckpoint ckpt;
    size_t gdn_bytes = 0;
    size_t ple_bytes = 0;
    size_t tail_bytes = 0;
    size_t dead_bytes = 0;
    size_t block_pos_bytes = 0;
    size_t small_offset = 0;
    bool materialized = false;
    bool ok = false;
};

class AsyncStageCheckpointCapturer {
public:
    AsyncStageCheckpointCapturer();
    ~AsyncStageCheckpointCapturer();
    AsyncStageCheckpointCapturer(const AsyncStageCheckpointCapturer&) = delete;
    AsyncStageCheckpointCapturer& operator=(const AsyncStageCheckpointCapturer&) = delete;

    /// Non-blocking D2D snapshot on `compute_stream` + <= 4 MiB sliced D2H on private low-priority copy stream.
    /// Never calls cudaStreamSynchronize(compute_stream). If VRAM/pinned allocation cannot fit cleanly, sets
    /// `fallback_to_sync = true` and returns false so the caller falls back to the synchronous checkpoint path.
    bool capture_async(int device, void* compute_stream, const SessionState& ss, const ModelGeometry& g,
                       const std::vector<int32_t>& ids, std::shared_ptr<AsyncStageCheckpointPart>& out_part,
                       bool& fallback_to_sync, std::string& error);

    /// Wait ONLY for the non-blocking D2D snapshot event on compute_stream (never waits for D2H).
    /// Guarantees source SessionState can be safely mutated on another stream (e.g. Verifier) while
    /// sliced D2H continues asynchronously on the private copy stream.
    bool wait_snapshot_ready(std::string& error);

    /// Wait on this stage's D2H completion event (if still pending) and populate `part->ckpt` host vectors.
    bool materialize(const std::shared_ptr<AsyncStageCheckpointPart>& part, std::string& error);

    /// Wait for any in-flight D2H on this stage and discard unmaterialized pending state (cancellation/reset).
    void drain_and_discard();

    /// Discard only if `part` is still this capturer's in-flight pending part (safe for shared K-pool reuse).
    void discard_if_pending(const std::shared_ptr<AsyncStageCheckpointPart>& part);

    /// Set minimum free VRAM reserve (bytes) required before allocating staging buffers (clamped >= 32 MiB).
    void set_min_free_vram_bytes(size_t bytes);

    /// True while an unmaterialized capture is in flight on this capturer.
    bool has_pending() const;

    /// True while VRAM shadow / pinned host staging buffers are currently allocated.
    bool is_allocated() const;

    /// Currently allocated staging buffer size in bytes (0 before first capture and 0 after release()).
    size_t allocated_bytes() const;

    /// Drain in-flight D2H and free VRAM shadow, pinned host buffer, copy stream, and CUDA events.
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct SharedKvBasePin;

/// 18-element runtime geometry key matching SavedConversation::geometry.
inline std::array<int64_t, 18> conversation_geometry_key(const ModelGeometry& g) noexcept {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

/// Bit-exact QSA KV save from a SharedKvBasePin using double-buffered 2x4 MiB pinned D2H (0 B extra VRAM).
/// Waits on pin.ready_event via cudaStreamWaitEvent (non-blocking w.r.t. compute_stream).
bool conversation_kv_save_from_pin(ConversationKv& image, const SharedKvBasePin& pin, int64_t local_layer,
                                   const QsaState& st_meta, const ModelGeometry& g, int64_t upto, bool index,
                                   std::string& error);

/// Save all owned QSA layers of one stage from a single SharedKvBasePin over one continuous
/// double-buffered 2x4 MiB pinned D2H pipeline (zero inter-layer stall, 0 B extra VRAM).
bool conversation_kv_save_stage_from_pin(std::vector<ConversationKv>& out_kv, const SharedKvBasePin& pin,
                                         const SessionState& ss_meta, const ModelGeometry& g, int64_t upto,
                                         bool index, std::string& error);

/// Zero-VRAM async capture descriptor for contiguous draft QsaState (`mtp.kv_state()`, index=false).
/// At capture time, copies any single partial boundary page (<= 4 KiB) asynchronously into a pinned host
/// tail buffer on `compute_stream` and records `ready_event` (zero host sync, 0 B extra VRAM). The
/// background D2H streams immutable complete pages [0..whole_cells) via double-buffered 2x4 MiB slabs
/// and splices the pre-captured boundary page for bit-exact parity with synchronous conversation_kv_save.
struct DraftKvAsyncCapture {
    int device = -1;
    int64_t upto = 0;
    int format = 0;
    int64_t cells = 0;
    int64_t heads = 0;
    int64_t head_dim = 0;
    int64_t page_size = 0;
    int64_t idx_dim = 0;
    std::array<const void*, 4> src_ptrs{};
    std::array<size_t, 4> total_bytes{};
    std::array<size_t, 4> prefix_bytes{};
    std::array<size_t, 4> tail_bytes{};
    std::array<size_t, 4> tail_offsets{};
    void* ready_event = nullptr;     // cudaEvent_t recorded on compute_stream
    uint8_t* pinned_tail = nullptr;  // 0..16 KiB pinned host buffer (owned by this capture)
    size_t pinned_tail_bytes = 0;

    DraftKvAsyncCapture() = default;
    DraftKvAsyncCapture(DraftKvAsyncCapture&& o) noexcept;
    DraftKvAsyncCapture& operator=(DraftKvAsyncCapture&& o) noexcept;
    DraftKvAsyncCapture(const DraftKvAsyncCapture&) = delete;
    DraftKvAsyncCapture& operator=(const DraftKvAsyncCapture&) = delete;
    ~DraftKvAsyncCapture() { release(); }

    void release() noexcept;
};

/// Enqueue non-blocking partial-page boundary D2H (<= 4 KiB) + record ready_event on compute_stream.
/// Returns false with `fallback_to_sync = true` if `st` is not contiguous device KV (kv_mode != 0 or shared_kv).
bool conversation_draft_kv_capture_begin(const QsaState& st, const ModelGeometry& g, int64_t upto,
                                         int device, void* compute_stream, DraftKvAsyncCapture& out,
                                         bool& fallback_to_sync, std::string& error);

/// Stream complete prefix pages + splice pre-captured boundary page into `image` using double-buffered
/// 2x4 MiB pinned D2H on a dedicated non-blocking stream (thread-safe, 0 B VRAM).
bool conversation_draft_kv_capture_finish(ConversationKv& image, DraftKvAsyncCapture& cap,
                                          std::string& error);
#endif

} // namespace strata::core
