// include/strata/agx/dispatch_conv_mtp.hpp - Lane C sidecar dispatch API.
//
// Called ONLY via 1-3 line `// AGX-HOOK:<id>` macros inside owned upstream files so that:
//   - When STRATA_AGX_EXT is undefined (`flash_next`), 0 bytes / 0 symbols change.
//   - All Lane C logic lives in `engine/src/agx/{core,program}/*_agx.cpp` with zero merge
//     conflicts against Lanes A, B, and D.
#pragma once

#include "strata/agx/env_conv_mtp.hpp"
#include "strata/agx/ext_conv_mtp.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct QsaState;
struct SessionState;
struct SharedKvArena;
struct SharedKvBinding;
struct SavedConversation;
class ConversationCache;
class MtpDrafter;
}  // namespace strata::core

namespace strata::agx::lane_c {

// ============================================================================
// 1. SharedKvPool Sidecar Dispatch (shared_kv_agx.cpp) — A-10, A-14b
// ============================================================================

struct SharedKvBatchWriteItem {
    strata::core::SharedKvBinding* binding = nullptr;
    int64_t pos0 = 0;
    int64_t n_tokens = 0;
};

struct SharedKvZeroRunDesc {
    int32_t phys_start = 0;
    int32_t count = 0;
};

/// Optional fused CUDA zeroing kernel hook (registered by Lane B / Phase 6 when available).
/// Returns true if the fused kernel handled the runs; false falls back to coalesced cudaMemsetAsync.
using SharedKvZeroPagesFn = bool (*)(const uint64_t* dev_plane_bases,
                                     const uint32_t* dev_plane_pbytes,
                                     uint32_t n_planes,
                                     const SharedKvZeroRunDesc* runs,
                                     int n_runs,
                                     void* stream,
                                     std::string& err);

void register_shared_kv_zero_kernel(SharedKvZeroPagesFn fn) noexcept;

/// Lifecycle hooks called from SharedKvArena / SharedKvBinding destructors and mutators.
void shared_kv_on_arena_destroy(strata::core::SharedKvArena& arena) noexcept;
void shared_kv_on_binding_destroy(strata::core::SharedKvBinding& binding) noexcept;
void shared_kv_on_note_eviction(strata::core::SharedKvArena& arena, int64_t pages_freed);
void shared_kv_on_release_from(strata::core::SharedKvBinding& binding,
                               int64_t first_logical_page,
                               int64_t old_active,
                               bool any_shared_released);
void shared_kv_on_prepare_write(strata::core::SharedKvBinding& binding,
                                int64_t pos0,
                                bool had_cow,
                                bool had_dirty);
void shared_kv_on_share_prefix(strata::core::SharedKvBinding& from,
                               strata::core::SharedKvBinding& to,
                               int64_t upto_cells);
void shared_kv_on_clone_prefix(strata::core::SharedKvBinding& to);

/// Opt-in (STRATA_SHARED_KV_BATCH_PREP=1): prepare multiple slot runs sharing an arena under a
/// single arena->mu acquisition with coalesced zeroing and page-table H2D updates.
bool shared_kv_prepare_write_batch(const SharedKvBatchWriteItem* items,
                                   int n_items,
                                   void* stream,
                                   std::string& err);

/// Query/compute longest verified CoW-safe shared prefix length across a slot group, caching
/// results keyed by prefix_epoch (STRATA_SHARED_KV_PREFIX_EPOCH=1) instead of tail pt_epoch.
int64_t shared_kv_lookup_prefix_blocks(strata::core::SharedKvArena& arena,
                                       const strata::core::SharedKvBinding* const* bindings,
                                       const int64_t* b_comm,
                                       int n_slots,
                                       int64_t min_blocks);

/// Bounded Tier-0 Merkle H_k anchor store with atomic page-epoch validation and LRU cap.
bool shared_kv_tier0_store_anchor(strata::core::SharedKvArena& arena,
                                  uint64_t merkle_hk,
                                  int64_t prefix_tokens,
                                  const std::vector<int32_t>& phys_pages,
                                  const std::vector<uint8_t>& gdn_snapshot);
bool shared_kv_tier0_validate_and_attach(strata::core::SharedKvArena& arena,
                                         uint64_t merkle_hk,
                                         strata::core::SharedKvBinding& dst,
                                         std::vector<uint8_t>& out_gdn_snapshot,
                                         void* stream,
                                         std::string& err);

/// Opt-in (STRATA_NO_HOT_DEV_SYNC=1): inline-PTX bulk D2D physical page copy across all planes.
bool shared_kv_copy_page_d2d_ptx(strata::core::SharedKvArena& arena,
                                 int32_t src_phys,
                                 int32_t dst_phys,
                                 void* stream,
                                 std::string& err);

/// Opt-in (STRATA_KV_HOST_FAST_INIT=1): fast-init eligibility predicate (A-14b).
bool kv_host_fast_init_allowed(uint64_t sim_budget_bytes, bool has_soft_reserve, bool has_hard_reserve) noexcept;

/// Per-device Tier-0 pinned-async slab accounting (STRATA_TIER0_PINNED_ASYNC=1).
SharedKvTier0PinnedStats shared_kv_tier0_pinned_stats(int device);

// ============================================================================
// 2. Conversation / NVMe v2 / WSL2 Safety / Merkle Sidecar (conv_cache_agx.cpp) — A-04, A-05, A-18, A-19
// ============================================================================

/// WSL2/WDDM (/dev/dxg) host alias translator (A-04): translates a device-mapped host alias
/// pointer carved from st.host_device_base back to its CPU virtual address st.host_cpu_base + off.
/// Returns nullptr if host backing is absent or [pool_ptr + at, pool_ptr + at + n) is out of bounds.
uint8_t* resolve_host_cpu_ptr(const strata::core::QsaState& st,
                              size_t part,
                              const void* pool_ptr,
                              size_t at,
                              size_t n) noexcept;

/// Memory safety hooks for ConversationBuffer::DefaultInit (A-05):
/// Enforces NO_MLOCK / NOHUGEPAGE and strictly forbids destructive madvise(MADV_DONTNEED) on heap slabs.
void conv_buffer_on_alloc(void* ptr, size_t bytes) noexcept;
void conv_buffer_on_dealloc(void* ptr, size_t bytes) noexcept;

/// ConversationCache lifecycle + safety hooks (A-04, A-19).
void conv_cache_on_destroy(const strata::core::ConversationCache& cache) noexcept;
void conv_cache_record_merkle(const strata::core::ConversationCache& cache,
                              uint64_t merkle_hk,
                              uint64_t serial,
                              size_t prefix_tokens,
                              bool ckpt_cow_shared);
bool conv_cache_lookup_merkle(const strata::core::ConversationCache& cache,
                              uint64_t merkle_hk,
                              uint64_t& out_serial);

/// BaseClone singleflight (A-19): coalesces concurrent identical cold-base builds.
/// Returns true if caller is the leader (must build & call complete), false if caller waited on leader.
bool base_clone_singleflight_acquire(const strata::core::ConversationCache& cache,
                                     uint64_t base_key,
                                     std::shared_ptr<BaseCloneFlight>& out_flight,
                                     uint64_t& out_result_serial,
                                     std::string& err);
void base_clone_singleflight_complete(const strata::core::ConversationCache& cache,
                                      uint64_t base_key,
                                      const std::shared_ptr<BaseCloneFlight>& flight,
                                      bool ok,
                                      uint64_t result_serial,
                                      const std::string& err);

/// STRSESS v2 container detection & COMPAT01 / TBW-governed dispatch hooks for conversation_file.cpp (A-18).
bool conv_file_is_v2_magic(const void* header_8b) noexcept;
bool conv_file_v2_write_allowed(size_t payload_bytes, std::string& reason);
void conv_file_v2_note_write(size_t payload_bytes);
uint64_t conv_file_compat01_namespace_hash(uint64_t model_fp, uint64_t config_fp, const char* compat_tag) noexcept;

/// Session CCD0 CPU affinity hooks for session.cpp (A-14a).
bool session_apply_host_ccd0_affinity() noexcept;
void session_restore_host_ccd0_affinity() noexcept;

// ============================================================================
// 3. Group-Distributed 2-Pool MTP & Xid 31 Eradication (mtp_agx.cpp) — B-06, B-10
// ============================================================================

/// Release persistent host-bounce pinned buffer & dedicated D2H stream/event under strict OnDevice (B-06).
void mtp_on_destroy(const strata::core::MtpDrafter& drafter) noexcept;

/// Stream-0 Xid 31 eradication (B-06): zero non-blocking arena on `stream` via cudaMemsetAsync + sync
/// instead of legacy stream-0 cudaMemset. Returns true if handled via async path.
bool mtp_memset_arena_async(const strata::core::MtpDrafter& drafter,
                            void* dev_ptr,
                            int value,
                            size_t bytes,
                            void* stream,
                            bool sync_after) noexcept;

/// Pre-allocate persistent portable pinned host-bounce buffer in MtpDrafter::reserve_prefill (B-06).
bool mtp_reserve_persistent_bounce(const strata::core::MtpDrafter& drafter,
                                   int64_t hc_x_embd,
                                   int64_t chunk_rows,
                                   std::string& err);

/// Cross-device prefill host bounce using persistent h_bounce_pin + dedicated non-blocking D2H stream (B-06).
bool mtp_prefill_host_bounce_transfer(const strata::core::MtpDrafter& drafter,
                                      int r_src_dev,
                                      int dst_dev,
                                      const float* r_src_dev_ptr,
                                      float* dst_dev_ptr,
                                      int64_t n_rows,
                                      int64_t row_floats,
                                      void* dst_stream,
                                      std::string& err);

/// Round-7b BADMIT + GROUP_DISTRIBUTED_MTP concurrency race fix (B-06, B-10):
/// Enqueue cudaStreamWaitEvent(cs, wait_ev, 0) strictly AFTER ensure_*_buffers() and capture_*_chain().
bool mtp_enqueue_wait_events_post_capture(const strata::core::MtpDrafter& drafter,
                                          void* cs_stream,
                                          void* const* wait_evs,
                                          int n_evs,
                                          std::string& err);

/// MTP opt-in feature predicates (B-10).
bool mtp_q4_shared_enabled() noexcept;
bool mtp_attn_chunk256_enabled() noexcept;
bool mtp_chain_wide_enabled() noexcept;
bool mtp_quad_fast_enabled() noexcept;

// ============================================================================
// 4. generate.cpp Program Sidecars (generate_*_agx.cpp) — A-08, A-09, A-13, A-14a, B-17
// ============================================================================

/// Startup initialization hook (generate_cli_agx.cpp):
/// Applies STRATA_THP_DISABLE (prctl), STRATA_HOST_CCD0_AFFINITY, PartialP2pMatrix probe, PrewarmVramGuard.
void generate_startup_init(int argc, char** argv);

/// Post-model-load hook (generate_cli_agx.cpp):
/// Applies STRATA_DROP_GGUF_PAGECACHE (posix_fadvise DONTNEED on non-PLE GGUF fds) and logs active Lane C flags.
void generate_post_load_init(const std::vector<int>& active_devices, const std::vector<int>& gguf_fds);

/// Shutdown hook (generate_cli_agx.cpp):
/// Restores CCD0 affinity, drains NVMe v2 reaper, resets PartialP2pMatrix.
void generate_shutdown_cleanup() noexcept;

/// Typed CLI option store backing all 15 AGX flags without dead setenv() shims.
struct AgxGenOpts {
    bool resident_experts_only = false;
    bool prefill_slim_workspace = false;
    bool skip_redundant_park = false;
    bool share_batch_rope = false;
    bool no_solo_buffers = false;
    std::string batch_mtp_mode;
    bool parallel_stage_checkpoints = false;
    bool concurrent_prefill = false;
    bool group_spread_mtp = false;
    bool distributed_mtp = false;
    bool handoff_fp8 = false;
    bool lm_head_fp8 = false;
    bool zero_dram_sampler = false;
    int park_keep_checkpoints = -1;
    std::string lora_spec;
};

const AgxGenOpts& agx_gen_opts() noexcept;
AgxGenOpts& agx_gen_opts_mut() noexcept;

/// Per-request NVMe/delta IPC metadata parsed from GEN/BGEN key=val headers.
struct AgxReqMeta {
    std::string nvme_key;
    int allow_nvme = 0;
    std::string base_key;
    std::string base_save_key;
    int64_t base_save_len = 0;
    int64_t tail_anchor = -1;
    int64_t pfx = 0;
    uint64_t pfx_hash = 0;
    bool has_pfx_hash = false;
};

void generate_reset_req_meta() noexcept;
AgxReqMeta& generate_cur_req_meta_mut() noexcept;
const AgxReqMeta& generate_cur_req_meta() noexcept;
bool generate_parse_agx_req_kv(const std::string& key, const std::string& val, AgxReqMeta& out) noexcept;
void generate_note_prompt_tokens_for_delta(int slot, const std::vector<int32_t>& ids, const AgxReqMeta& meta);
void generate_note_prompt_tokens_for_delta(int slot, const int32_t* ids, size_t n_ids, const AgxReqMeta& meta);

/// Binary Delta IPC framing predicate & CRC32 prefix check (generate_cli_agx.cpp — A-08).
bool generate_is_binary_ipc_line(const std::string& line) noexcept;
bool generate_rewrite_binary_ipc_line(std::string& line, std::string& buf, size_t& scanned, int fd);
/// Zero-CSV handoff: pops an `@<id>` binary token payload queued by generate_rewrite_binary_ipc_line().
/// Returns 1 on hit (`out` populated), 0 if `s` is not an `@<id>` handle (caller parses ASCII), -1 on error.
int generate_take_binary_ipc_tokens(const char* s, std::vector<int64_t>& out, std::string& err);
/// Re-stores binary tokens back into the zero-CSV side-table on safe BADMIT->BGEN fallback.
std::string generate_put_binary_ipc_tokens(const std::vector<int64_t>& ids);
/// Parsed metadata for a rewritten BADMIT BGBD->BGEN ticket line.
struct BadmitTicketMeta {
    int slot = -1;
    int64_t max_new = 0;
    int64_t pfx = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;
    bool ckpt = true;
    bool cvec = true;
    bool batch_eligible = true;
    std::string handle;
};
void generate_skip_orphan_bgbd(int count) noexcept;
bool generate_parse_badmit_header(const std::string& line,
                                  int max_batch_slots,
                                  std::vector<int>& slots_out,
                                  int& raw_cnt_out,
                                  std::string& err_out);
bool generate_parse_badmit_ticket_line(const std::string& line,
                                       int expected_slot,
                                       BadmitTicketMeta& out,
                                       std::string& err_out);
bool generate_handle_nvme_ipc_line(const std::string& line,
                                   size_t ram_slots = 0,
                                   size_t ram_bytes = 0,
                                   size_t ram_cap = 0,
                                   size_t evictions = 0,
                                   const char* evicted_keys = "none",
                                   int max_batch_slots = 8);
bool generate_parse_agx_flag(const std::string& arg, int argc, char** argv, int& i, int& rc_out);
bool generate_piped_mtp_wide_enabled() noexcept;
bool generate_batch_mtp_distributed_requested(bool base_dist_mtp) noexcept;
uint32_t generate_ipc_crc32_prefix(const int32_t* ids, size_t n) noexcept;
bool generate_decode_binary_delta_tokens(const int32_t* base_ids,
                                         size_t base_len,
                                         size_t prefix_len,
                                         uint32_t expected_prefix_crc32,
                                         const int32_t* delta_ids,
                                         size_t delta_len,
                                         std::vector<int32_t>& out_ids,
                                         std::string& err);

/// Critical single-GPU BADMIT draft_ready guard (c33e838f0) in generate_badmit_agx.cpp (A-09).
int generate_batch_mtp_extra_rows(bool batch_mtp, bool draft_ready) noexcept;

/// Piped grace stall threshold (ms) fixing c=1..4 adaptive depth=3 starvation (generate_badmit_agx.cpp — A-13a).
double generate_piped_grace_stall_threshold_ms(int n_act, int pm_drafts, bool adaptive_active) noexcept;

/// Concurrency-adaptive piped MTP draft count (977aa8f6c:piped_spec_cascade.hpp):
///   c_active <= 4 -> 3, c_active 5..8 -> 2, c_active >= 9 -> 1,
/// bounded by max_mtp_drafts and (group_cap / max(1, g_active)) - 1.
int generate_piped_mtp_adaptive_drafts(int c_active,
                                       int g_active,
                                       int base_pm_drafts,
                                       int max_mtp_drafts,
                                       int group_cap) noexcept;

/// Full piped speculation cascade schedule (4be7c9604:piped_spec_cascade.hpp):
///   c_active <= 4   -> pm_drafts = 3 (T=4), sam_k_suf = 5 (T=6)
///   c_active = 5..8 -> pm_drafts = 2 (T=3), sam_k_suf = 4 (T=5)
///   c_active >= 9   -> pm_drafts = 1 (T=2), sam_k_suf = 3 (T=4)
struct PipedSpecSchedule {
    int pm_drafts = 1;
    int sam_k_suf = 0;
    int max_slot_rows = 2;
};

PipedSpecSchedule generate_compute_piped_spec_schedule(int c_active,
                                                       int g_active,
                                                       int base_pm_drafts,
                                                       int max_mtp_drafts,
                                                       int max_suf_drafts,
                                                       int group_cap,
                                                       bool adaptive_depth_on,
                                                       bool ragged_suffix_on) noexcept;

/// Confidence gate for ragged Piped-Suffix: requires LCS >= max(6, min_lcs) and at least
/// min(min_chain_drafts, room) continuation tokens.
bool generate_is_confident_piped_sam_hit(int lk_n,
                                         int lk_m,
                                         int room,
                                         int min_chain_drafts,
                                         int min_lcs) noexcept;

/// Interactive scheduler slot selection: PICK_SLOT_GROUP_SPREAD + HRRN + INTERLEAVE_AGED (generate_badmit_agx.cpp — A-09).
struct InteractiveSlotCandidate {
    int slot = -1;
    int group = 0;
    bool active = false;
    bool ready = false;
    double wait_ms = 0.0;
    double est_service_ms = 1.0;
    uint64_t age_steps = 0;
};
int generate_pick_slot_interactive(const std::vector<InteractiveSlotCandidate>& candidates,
                                   int n_groups,
                                   int last_group,
                                   uint64_t step_tick);

/// BADMIT cohort admission budget check (generate_badmit_agx.cpp — A-09).
struct BadmitCohortBudget {
    int max_slots = 8;
    int64_t max_delta_tokens = 8704;
    int64_t max_context = 524288;
};
bool generate_badmit_admit_check(int cohort_slots,
                                 int64_t max_slot_delta,
                                 int64_t max_slot_total,
                                 const BadmitCohortBudget& budget,
                                 std::string& reason);

/// 528K Lazy SAM / O(1)-clear epoch table helper (generate_badmit_agx.cpp — A-13b).
class LazySam528kEpochTable {
public:
    static constexpr size_t kMaxTokens528K = 528384;
    static constexpr size_t kTableBits = 17;  // 131,072 slots
    static constexpr size_t kTableSize = size_t(1) << kTableBits;
    static constexpr size_t kTableMask = kTableSize - 1;

    LazySam528kEpochTable();
    void clear_o1() noexcept;
    void append(const int32_t* tokens, size_t n);
    void truncate_to(size_t new_len);
    int propose(int max_k, int32_t* out_tokens, int* out_match_len = nullptr) const;
    size_t size() const noexcept { return hist_.size(); }
    uint32_t epoch() const noexcept { return epoch_; }

private:
    struct Entry {
        uint64_t key = 0;
        uint32_t pos = 0;
        uint32_t epoch = 0;
    };
    std::vector<Entry> table_;
    std::vector<int32_t> hist_;
    uint32_t epoch_ = 1;
};

/// Park / floor-evict / NVMe v2 / BaseClone singleflight helpers (generate_park_agx.cpp — A-14b, A-18, A-19).
struct ParkFloorEvictResult {
    size_t entries_evicted = 0;
    size_t bytes_freed = 0;
};
ParkFloorEvictResult generate_conv_floor_evict(strata::core::ConversationCache& cache,
                                               uint64_t extra_bytes_needed,
                                               uint64_t ram_floor_bytes);
bool generate_should_route_kv_host_fast_init(int64_t prompt_tokens,
                                             int64_t kv_resident_tokens,
                                             bool nvme_hydrated) noexcept;

/// Group-Distributed 2-Pool MTP planner & staging helpers (generate_mtp_dist_agx.cpp — B-10).
struct MtpDistGroupConfig {
    int num_stages = 1;
    int batch_size = 0;
    int batch_groups = 1;
    int home_stage = 0;
    int peer_stage = 0;
    int home_dev = 0;
    int peer_dev = 0;
    bool draft_vocab_ok = false;
    bool peer_has_qsa = false;
    uint64_t peer_free_est_bytes = 0;
};

struct MtpDistPlacement {
    bool active = false;
    int home_dev = 0;
    int peer_dev = 0;
    int group_size = 1;
    const char* fallback_reason = nullptr;

    int device_for_group(int g) const noexcept {
        return (active && (g & 1)) ? peer_dev : home_dev;
    }
    int device_for_slot(int slot) const noexcept {
        const int g = (group_size > 0 && slot >= 0) ? (slot / group_size) : 0;
        return device_for_group(g);
    }
};

MtpDistPlacement generate_plan_group_distributed_mtp(const MtpDistGroupConfig& cfg) noexcept;

}  // namespace strata::agx::lane_c
